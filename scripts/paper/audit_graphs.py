#!/usr/bin/env python3
"""Audit the competition-provided code graphs (graphs/*.json) and embeddings (embeddings/*.npz) against ground truth
computed from the repository snapshots (snapshots/<instance_id>.tgz, read in memory, parsed with `ast`, never
extracted or executed).

Measurements (per repo and overall; see the module-level notes in the generated markdown for the exact rules):
  1. graph schema + fraction of AST definitions present as nodes (name-mapping rule below)
  2. recall of the graph's `calls` edges against an AST reference call graph, per call category; precision checks
  3. async vs sync definition coverage
  4. gold coverage (definitions changed by the gold patch) and how many have >=1 call edge
  5. embedding geometry + a usefulness test (does another gold definition sit in the top-10 cosine neighbours of
     the first?) vs random / same-file / BM25 baselines; graph hop distance between gold definitions
  6. function-level localization hit@1/5/10: BM25 (tools/locate.py, as scripts/eval_locate.py) vs graph expansion

Node-id mapping rule (reverse-engineered and verified against every graph; outcome counts in the output):
  class  C            -> modname(p) + "." + C                       (never prefixed by an outer class)
  def    f            -> modname(p) + "." + [cur + "."] + f
where modname strips a leading `src/` or `docs_src/` directory and a trailing `__init__` and joins with dots, and
`cur` is the builder's single "current class" slot: set to C when a class body is entered, cleared (not restored)
when it is left. Consequences: function scopes never appear in ids (a function nested in method C.m is `C.inner`);
a class nested anywhere is `mod.Inner`; after a nested class ends, the remaining methods of the outer class are
recorded at module level; distinct definitions can share one id (collision; the node text is one of them).
A few fastapi docs_src files are rooted one directory deeper; for them a module-suffix fallback is tried and accepted
only if the node text's header line (first non-decorator line, comments stripped) equals the definition's.
A definition is "present (name)" if a node with its id exists, "present (header-verified)" if additionally the node's
header line equals its own (so an async def sharing an id with a sync def is not header-verified).

Only aggregate statistics and per-task ranks are written (no competition source text).

Usage: .venv/bin/python -I scripts/paper/audit_graphs.py [--jobs 5] [--limit N]
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import multiprocessing as mp
import re
import sys
import tarfile
import time
import zlib
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "scripts"))
import locate  # noqa: E402
from eval_locate import changed_lines, gold_units  # noqa: E402

DATA = ROOT / "competition_description" / "competition_data"
SEED = 20261108
EMB_SAMPLE = 400
TOPK = 10
ALPHA = 0.5  # graph-expansion re-rank weight
N_SEED = 5   # BM25 seeds expanded through the graph
CATS = ["a_bare", "b_self", "c_module", "d_classattr", "e_super"]
CAT_DESC = {
    "a_bare": "f() / C() bare name -> closure-local def, same-module def, or imported repo name",
    "b_self": "self.m() / cls.m() -> method of the enclosing class or a repo base class",
    "c_module": "mod.f() / pkg.mod.C() through an imported repo module",
    "d_classattr": "C.m() where C resolves to a repo class (classmethod/staticmethod/unbound)",
    "e_super": "super().m() -> method of a repo base class",
}


# ----------------------------------------------------------------------------------------------- snapshot parsing
def modname(path: str) -> str:
    parts = path[:-3].split("/")
    if parts and parts[0] in ("src", "docs_src"):
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def is_lib(path: str) -> bool:
    return not (locate.TEST_RE.search(path) or locate.AUX_RE.search(path) or path.startswith("docs_src/")
                or "/" not in path.removeprefix("src/"))


class FileInfo:
    __slots__ = ("path", "mod", "is_pkg", "is_test", "lib", "tree", "lines", "top", "imports", "defs")

    def __init__(self, path, src, tree):
        self.path, self.tree = path, tree
        self.mod = modname(path)
        self.is_pkg = path.endswith("__init__.py")
        self.is_test = bool(locate.TEST_RE.search(path))
        self.lib = is_lib(path)
        self.lines = src.splitlines()
        self.top, self.imports, self.defs = {}, {}, []


def norm_header(line: str) -> str:
    return re.sub(r"\s+#.*$", "", line.strip())


def node_header(text: str) -> str:
    """First line of a node's text that is not a decorator, comment-stripped."""
    for ln in text.split("\n"):
        if ln.strip() and not ln.strip().startswith("@"):
            return norm_header(ln)
    return ""


class Def:
    __slots__ = ("fi", "node", "name", "qual", "gid", "fallback", "kind", "is_method", "parent", "children",
                 "header", "lineno", "calls", "callnames", "refnames", "bases")

    def __init__(self, fi, node, chain, cur_class):
        self.fi, self.node, self.name = fi, node, node.name
        self.parent = chain[-1] if chain else None
        self.qual = ".".join([d.name for d in chain] + [node.name])  # locate-style (all scopes)
        # graph-builder model: one "current class" slot (see module docstring)
        tail = [node.name] if isinstance(node, ast.ClassDef) or not cur_class else [cur_class, node.name]
        self.gid = ".".join([fi.mod] + tail if fi.mod else tail)
        # fallback: the module rooted deeper (drop leading package components), header-checked
        mparts = fi.mod.split(".") if fi.mod else []
        self.fallback = [".".join(mparts[k:] + tail) for k in range(1, len(mparts))]
        self.kind = ("class" if isinstance(node, ast.ClassDef) else
                     "async" if isinstance(node, ast.AsyncFunctionDef) else "func")
        self.is_method = self.parent is not None and self.parent.kind == "class"
        self.children = {}
        self.lineno = node.lineno
        self.header = norm_header(fi.lines[node.lineno - 1] if node.lineno - 1 < len(fi.lines) else "")
        self.calls = []
        self.callnames = set()
        self.refnames = set()
        self.bases = []


def read_snapshot(iid: str) -> dict[str, str]:
    """All .py files (minus SKIP_RE dirs) from the snapshot, streamed from the tgz in memory."""
    files = {}
    with tarfile.open(DATA / "snapshots" / f"{iid}.tgz", "r|gz") as tf:
        for m in tf:
            name = m.name[2:] if m.name.startswith("./") else m.name
            if m.isfile() and name.endswith(".py") and not name.startswith(".git/") and not locate.SKIP_RE.search(name):
                files[name] = tf.extractfile(m).read().decode("utf-8", "replace")
    return files


def own_nodes(node):
    """Descendants of a def's own body, not entering nested defs/classes (lambdas and comprehensions included)."""
    body = node.body
    stack = list(body)
    while stack:
        n = stack.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield n
        stack.extend(ast.iter_child_nodes(n))


class Repo:
    """AST model of one snapshot: definitions, import tables, a reference call graph."""

    def __init__(self, files: dict[str, str]):
        self.files: dict[str, FileInfo] = {}
        self.mods: dict[str, FileInfo] = {}
        self.parse_fail = 0
        for p, src in files.items():
            try:
                tree = ast.parse(src)
            except (SyntaxError, ValueError):
                self.parse_fail += 1
                continue
            fi = FileInfo(p, src, tree)
            self.files[p] = fi
            self.mods.setdefault(fi.mod, fi)
        self.prefixes = set()
        for m in self.mods:
            parts = m.split(".")
            for i in range(1, len(parts) + 1):
                self.prefixes.add(".".join(parts[:i]))
        self.defs: list[Def] = []
        for fi in self.files.values():
            self._collect(fi)
            self._imports(fi)
        self.by_pathqual = {}
        for d in self.defs:
            self.by_pathqual.setdefault((d.fi.path, d.qual), d)
        self.edges = []  # (caller Def, callee Def, cat, subtype)
        for d in self.defs:
            if d.kind != "class":
                self._calls(d)
            for n in own_nodes(d.node):
                if isinstance(n, ast.Call):
                    f = n.func
                    if isinstance(f, ast.Name):
                        d.callnames.add(f.id)
                    elif isinstance(f, ast.Attribute):
                        d.callnames.add(f.attr)
            # identifiers referenced anywhere in the def's own body or signature (decorators, annotations, defaults,
            # bases) -- used to explain graph edges that are not calls
            sig = list(d.node.decorator_list)
            if d.kind == "class":
                sig += d.node.bases + [k.value for k in d.node.keywords]
                for b in d.node.bases:
                    rb = self.resolve_expr(d.fi, d.parent, b)
                    if rb and rb[0] == "def" and rb[1].kind == "class":
                        d.bases.append(rb[1])
            else:
                sig += [d.node.args, d.node.returns] if d.node.returns else [d.node.args]
            for root in list(own_nodes(d.node)) + sig:
                for n in ast.walk(root):
                    if isinstance(n, ast.Name):
                        d.refnames.add(n.id)
                    elif isinstance(n, ast.Attribute):
                        d.refnames.add(n.attr)

    def _collect(self, fi):
        state = {"cur": None}  # the graph builder's single current-class slot: set on class entry, cleared on exit

        def visit(node, chain):
            for ch in ast.iter_child_nodes(node):
                if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    d = Def(fi, ch, chain, state["cur"])
                    (chain[-1].children if chain else fi.top)[ch.name] = d  # last binding wins
                    fi.defs.append(d)
                    self.defs.append(d)
                    if isinstance(ch, ast.ClassDef):
                        state["cur"] = ch.name
                        visit(ch, chain + [d])
                        state["cur"] = None
                    else:
                        visit(ch, chain + [d])
                else:
                    visit(ch, chain)
        visit(fi.tree, [])

    def _imports(self, fi):
        # every import anywhere in the file goes into one table (function-local imports included; approximation)
        base_pkg = fi.mod if fi.is_pkg else fi.mod.rpartition(".")[0]
        for n in ast.walk(fi.tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    if a.asname:
                        fi.imports[a.asname] = ("mod", a.name)
                    else:
                        fi.imports[a.name.split(".")[0]] = ("mod", a.name.split(".")[0])
            elif isinstance(n, ast.ImportFrom):
                if n.level:
                    pkg = base_pkg.split(".") if base_pkg else []
                    pkg = pkg[: len(pkg) - (n.level - 1)] if n.level > 1 else pkg
                    src = ".".join(pkg + ([n.module] if n.module else []))
                else:
                    src = n.module or ""
                for a in n.names:
                    if a.name != "*":
                        fi.imports[a.asname or a.name] = ("sym", src, a.name)

    # --- resolution helpers
    def resolve_import(self, entry, depth=0):
        if entry[0] == "mod":
            return ("mod", entry[1]) if entry[1] in self.prefixes else None
        return self.resolve_sym(entry[1], entry[2], depth)

    def resolve_sym(self, mod, name, depth=0):
        if depth > 6:
            return None
        full = f"{mod}.{name}" if mod else name
        if full in self.prefixes:
            return ("mod", full)
        fi = self.mods.get(mod)
        if fi is None:
            return None
        if name in fi.top:
            return ("def", fi.top[name])
        if name in fi.imports:
            return self.resolve_import(fi.imports[name], depth + 1)
        return None

    def resolve_name(self, fi, scope, name):
        a = scope
        while a is not None:
            if a.kind != "class" and name in a.children:
                return ("def", a.children[name]), "local"
            a = a.parent
        if name in fi.top:
            return ("def", fi.top[name]), "module"
        if name in fi.imports:
            r = self.resolve_import(fi.imports[name])
            return (r, "import") if r else (None, None)
        return None, None

    def resolve_expr(self, fi, scope, expr):
        chain = []
        while isinstance(expr, ast.Attribute):
            chain.append(expr.attr)
            expr = expr.value
        if not isinstance(expr, ast.Name):
            return None
        r, _ = self.resolve_name(fi, scope, expr.id)
        return self.walk(r, reversed(chain)) if r else None

    def walk(self, r, attrs):
        for x in attrs:
            if r is None:
                return None
            if r[0] == "mod":
                r = self.resolve_sym(r[1], x)
            elif r[1].kind == "class":
                m = self.member(r[1], x)
                r = ("def", m) if m else None
            else:
                return None
        return r

    def member(self, cls, name, depth=0, seen=None):
        seen = seen or set()
        if id(cls) in seen or depth > 8:
            return None
        seen.add(id(cls))
        if name in cls.children:
            return cls.children[name]
        for b in cls.node.bases:
            rb = self.resolve_expr(cls.fi, cls.parent, b)
            if rb and rb[0] == "def" and rb[1].kind == "class":
                m = self.member(rb[1], name, depth + 1, seen)
                if m:
                    return m
        return None

    def enclosing_class(self, d):
        a = d.parent
        while a is not None and a.kind != "class":
            a = a.parent
        return a

    def _calls(self, d):
        fi = d.fi
        for n in own_nodes(d.node):
            if not isinstance(n, ast.Call):
                continue
            f = n.func
            tgt = cat = sub = None
            if isinstance(f, ast.Name):
                r, how = self.resolve_name(fi, d, f.id)
                if r and r[0] == "def":
                    tgt, cat, sub = r[1], "a_bare", how
            elif isinstance(f, ast.Attribute):
                v = f.value
                if isinstance(v, ast.Name) and v.id in ("self", "cls"):
                    c = self.enclosing_class(d)
                    if c is not None:
                        m = self.member(c, f.attr)
                        if m:
                            tgt, cat = m, "b_self"
                elif isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "super":
                    c = self.enclosing_class(d)
                    if c is not None:
                        for b in c.node.bases:
                            rb = self.resolve_expr(c.fi, c.parent, b)
                            if rb and rb[0] == "def" and rb[1].kind == "class":
                                m = self.member(rb[1], f.attr)
                                if m:
                                    tgt, cat = m, "e_super"
                                    break
                else:
                    chain = [f.attr]
                    while isinstance(v, ast.Attribute):
                        chain.append(v.attr)
                        v = v.value
                    if isinstance(v, ast.Name) and v.id not in ("self", "cls"):
                        r, _ = self.resolve_name(fi, d, v.id)
                        if r:
                            kind0 = r[0] if r[0] == "mod" else r[1].kind
                            r2 = self.walk(r, reversed(chain))
                            if r2 and r2[0] == "def":
                                if kind0 == "mod":
                                    tgt, cat = r2[1], "c_module"
                                elif kind0 == "class":
                                    tgt, cat = r2[1], "d_classattr"
            if tgt is not None:
                d.calls.append((tgt, cat))
                self.edges.append((d, tgt, cat, sub))


# ------------------------------------------------------------------------------------------------- graph helpers
def load_graph(key):
    g = json.load(open(DATA / "graphs" / f"{key}.json"))
    edges = g.get("edges") or g.get("links") or []
    return g, edges


def undirected_adj(pairs):
    adj = defaultdict(set)
    for a, b in pairs:
        if a != b:
            adj[a].add(b)
            adj[b].add(a)
    return adj


def resolve_def(d: Def, nodes: set, text_first: dict, gid_count: Counter):
    """(graph node id or None, how). The id is returned whenever a node with the mapped name exists ("name-level"
    presence). `how`: primary = node text header equals this def's header; collision_other = the id is shared with
    other definitions and the node text is another one's; header_mismatch = unique id but header differs;
    fallback = class-context-lost id with matching header; missing = no node."""
    if d.gid in nodes:
        if text_first.get(d.gid) == d.header:
            return d.gid, "primary"
        return d.gid, ("collision_other" if gid_count[d.gid] > 1 else "header_mismatch")
    for fb in d.fallback:
        if fb in nodes and text_first.get(fb) == d.header:
            return fb, "fallback"
    return None, "missing"


STRICT = ("primary", "fallback")
CLASS_TEXT_RE = re.compile(r"(?:\s*@[^\n]*\n)*\s*class\s")


def bfs_dist(adj, start, targets, cap=6):
    if start not in adj:
        return None
    seen = {start}
    q = deque([(start, 0)])
    while q:
        u, k = q.popleft()
        if k >= cap:
            continue
        for v in adj[u]:
            if v in seen:
                continue
            if v in targets:
                return k + 1
            seen.add(v)
            q.append((v, k + 1))
    return None


def first_rank(order_keys, gold):
    for i, k in enumerate(order_keys):
        if k in gold:
            return i + 1
    return None


# ------------------------------------------------------------------------------------------------- per-task work
def work(args):
    task, key, do_graph = args
    t0 = time.time()
    iid = task["instance_id"]
    out = {"instance_id": iid, "repo": iid.split("_")[0], "graph_key": key}
    files = read_snapshot(iid)
    t_read = time.time() - t0
    R = Repo(files)
    g, gedges = load_graph(key)
    nodes = {n["id"] for n in g["nodes"]}
    text_first = {n["id"]: node_header(n.get("text") or "") for n in g["nodes"]}
    gid_count = Counter(d.gid for d in R.defs)
    res = {id(d): resolve_def(d, nodes, text_first, gid_count) for d in R.defs}
    pairs = {(e["source"], e["target"]) for e in gedges}
    upairs = {frozenset((a, b)) for a, b in pairs if a != b}
    adj = undirected_adj(pairs)
    # containment edges: Class <-> Class.member (stored by the builder as `calls`); class nodes found from node text
    cls_nodes = {n["id"] for n in g["nodes"] if CLASS_TEXT_RE.match(n.get("text") or "")}
    contain = {p for p in upairs if any(x in cls_nodes and y.startswith(x + ".") and "." not in y[len(x) + 1:]
                                        for x, y in (tuple(p), tuple(p)[::-1]))}
    adj_nc = undirected_adj(tuple(p) for p in upairs - contain)
    emb = np.load(DATA / "embeddings" / f"{key}.npz")
    ekeys = list(emb.keys())
    E = np.stack([emb[k] for k in ekeys]).astype(np.float32) if ekeys else np.zeros((0, 256), np.float32)
    eidx = {k: i for i, k in enumerate(ekeys)}
    norms = np.linalg.norm(E, axis=1)
    En = E / np.maximum(norms, 1e-12)[:, None]

    # ---------------- graph-level stats (once per graph file)
    if do_graph:
        G = {"n_nodes": len(g["nodes"]), "n_edge_records": len(gedges),
             "edge_types": dict(Counter(e.get("type") for e in gedges)),
             "n_directed_pairs": len(pairs), "n_undirected_pairs": len(upairs),
             "reciprocal_frac": (sum((b, a) in pairs for a, b in pairs) / len(pairs)) if pairs else None,
             "self_loops": sum(a == b for a, b in pairs), "multi_key_gt0": sum(1 for e in gedges if e.get("key", 0)),
             "name_eq_id": sum(n.get("name") == n["id"] for n in g["nodes"]),
             "repo_name_eq_key": g.get("graph", {}).get("repo_name") == key,
             "directed": g.get("directed"), "multigraph": g.get("multigraph"),
             "emb_keys_eq_nodes": set(ekeys) == nodes, "n_emb": len(ekeys),
             "parse_fail": R.parse_fail, "n_py_files": len(R.files)}
        # node accounting: which nodes are explained by some AST def
        mapped = defaultdict(set)
        for d in R.defs:
            r, how = res[id(d)]
            if r:
                mapped[r].add("test" if d.fi.is_test else "nontest")
        G["nodes_from_test"] = sum(1 for n in nodes if mapped.get(n) == {"test"})
        G["nodes_from_nontest"] = sum(1 for n in nodes if "nontest" in mapped.get(n, ()))
        G["nodes_unexplained"] = sum(1 for n in nodes if n not in mapped)
        # AST coverage
        cov = Counter()
        how_c = Counter()
        for d in R.defs:
            r, how = res[id(d)]
            scope = "test" if d.fi.is_test else "nontest"
            kind = d.kind if d.kind == "class" else (("async_" if d.kind == "async" else "") +
                                                     ("method" if d.is_method else
                                                      "nested" if d.parent is not None else "func"))
            for sc in [scope] + (["lib"] if d.fi.lib else []):
                cov[(sc, kind, "n")] += 1
                cov[(sc, kind, "present")] += how in STRICT
                cov[(sc, kind, "present_name")] += bool(r)
            if scope == "nontest":
                how_c[how] += 1
                how_c["raw_gid_in_nodes"] += d.gid in nodes
        G["coverage"] = {"|".join(k): v for k, v in cov.items()}
        G["mapping_how_nontest"] = dict(how_c)
        G["gid_collisions_nontest"] = sum(1 for gid, c in Counter(d.gid for d in R.defs if not d.fi.is_test).items()
                                          if c > 1)
        # degree base rate for nontest sync defs present
        present_nt = [res[id(d)][0] for d in R.defs if not d.fi.is_test and res[id(d)][0]]
        G["nontest_present_with_edge"] = sum(1 for x in present_nt if adj.get(x))
        G["nontest_present_with_nc_edge"] = sum(1 for x in present_nt if adj_nc.get(x))
        G["nontest_present"] = len(present_nt)
        # call-edge recall
        rec = Counter()
        seen = set()
        sub_c = Counter()
        for a, b, cat, sub in R.edges:
            if a.fi.is_test or b.fi.is_test:
                continue
            ga, gb = res[id(a)][0], res[id(b)][0]
            ka, kb = ga or a.gid, gb or b.gid
            if ka == kb:
                continue
            k = (ka, kb, cat)
            if k in seen:
                continue
            seen.add(k)
            both = bool(ga and gb)
            hit = both and frozenset((ga, gb)) in upairs
            rec[(cat, "n")] += 1
            rec[(cat, "both_nodes")] += both
            rec[(cat, "found")] += hit
            rec[(cat, "caller_async")] += a.kind == "async"
            if cat == "a_bare":
                sub_c[(sub, "n")] += 1
                sub_c[(sub, "both")] += both
                sub_c[(sub, "found")] += hit
        G["recall"] = {"|".join(k): v for k, v in rec.items()}
        G["recall_a_sub"] = {"|".join(k): v for k, v in sub_c.items()}
        # precision: graph pairs between nontest defs
        gid_defs = defaultdict(list)
        for d in R.defs:
            r = res[id(d)][0]
            if r:
                gid_defs[r].append(d)
        ref_pairs = set()
        for a, b, cat, sub in R.edges:
            ga, gb = res[id(a)][0], res[id(b)][0]
            if ga and gb and ga != gb:
                ref_pairs.add(frozenset((ga, gb)))
        prec = Counter()
        contain_pairs = contain
        G["containment_pairs_frac_all"] = len(contain) / len(upairs) if upairs else None
        for p in upairs:
            a, b = tuple(p)
            da, db = gid_defs.get(a), gid_defs.get(b)
            if not da or not db or any(x.fi.is_test for x in da + db):
                continue
            prec["n"] += 1
            na, nb = a.rsplit(".", 1)[-1], b.rsplit(".", 1)[-1]
            if p in contain_pairs:
                c = "containment"
            elif any(y in db for x in da for y in x.bases) or any(y in da for x in db for y in x.bases):
                c = "inheritance"
            elif p in ref_pairs:
                c = "resolved_call"
            elif any(nb in x.callnames for x in da) or any(na in x.callnames for x in db):
                c = "name_called"
            elif any(nb in x.refnames for x in da) or any(na in x.refnames for x in db):
                c = "name_referenced"
            else:
                c = "unexplained"
            prec[c] += 1
            prec["resolved_any"] += p in ref_pairs
        G["precision"] = dict(prec)
        # name-ambiguity probe: for resolved nontest b_self edges that are missing, does the graph link the caller to
        # some other node with the same terminal name?
        last_index = defaultdict(set)
        for n in nodes:
            last_index[n.rsplit(".", 1)[-1]].add(n)
        amb = Counter()
        for a, b, cat, sub in R.edges:
            if a.fi.is_test or b.fi.is_test:
                continue
            ga, gb = res[id(a)][0], res[id(b)][0]
            if not (ga and gb) or ga == gb:
                continue
            if frozenset((ga, gb)) in upairs:
                continue
            others = last_index[gb.rsplit(".", 1)[-1]] - {gb}
            amb[(cat, "missing")] += 1
            amb[(cat, "linked_to_same_name_other")] += any(frozenset((ga, o)) in upairs for o in others)
        G["missing_edge_same_name_other"] = {"|".join(k): v for k, v in amb.items()}
        # embeddings geometry
        rng = np.random.default_rng([SEED, zlib.crc32(key.encode())])
        idx = rng.choice(len(ekeys), size=min(EMB_SAMPLE, len(ekeys)), replace=False) if ekeys else []
        S = En[idx]
        C = S @ S.T
        iu = np.triu_indices(len(idx), 1)
        vals = C[iu]
        mu = E.mean(axis=0)
        Sc = E[idx] - mu
        Sc = Sc / np.maximum(np.linalg.norm(Sc, axis=1), 1e-12)[:, None]
        vals_c = (Sc @ Sc.T)[iu]
        _, inv_s, cnt_s = np.unique(E[idx], axis=0, return_inverse=True, return_counts=True)
        uniq, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        groups = defaultdict(list)
        for i, gi in enumerate(inv):
            if cnt[gi] > 1:
                groups[gi].append(ekeys[i])
        ntext = {n["id"]: n.get("text") or "" for n in g["nodes"]}
        same_text = sum(1 for v in groups.values() if len({ntext.get(k) for k in v}) == 1)
        # identical text but different vectors
        by_text = defaultdict(set)
        for k in ekeys:
            by_text[ntext.get(k)].add(int(inv[eidx[k]]))
        G["emb"] = {"sample_n": len(idx), "pair_q25": float(np.quantile(vals, .25)) if len(vals) else None,
                    "pair_median": float(np.median(vals)) if len(vals) else None,
                    "pair_q75": float(np.quantile(vals, .75)) if len(vals) else None,
                    "pair_median_centered": float(np.median(vals_c)) if len(vals) else None,
                    "sample_dup_excess": int(len(idx) - len(cnt_s)),
                    "sample_in_dup_groups": int(sum(c for c in cnt_s if c > 1)),
                    "full_n": len(ekeys), "full_dup_excess": int(len(ekeys) - len(uniq)),
                    "full_in_dup_groups": int(sum(len(v) for v in groups.values())),
                    "full_dup_groups": len(groups), "full_dup_groups_same_text": same_text,
                    "same_text_texts_with_multiple_vectors": sum(1 for v in by_text.values() if len(v) > 1),
                    "norm_mean": float(norms.mean()) if len(norms) else None,
                    "norm_std": float(norms.std()) if len(norms) else None}
        out["graph"] = G

    # ---------------- task-level: gold, localization, embedding usefulness, hops
    nontest_files = {p: s for p, s in files.items() if not locate.TEST_RE.search(p)}
    units = locate.build_index(".", files=nontest_files)
    lines_by_file = changed_lines(task["patch"])
    src_lines = {p: s for p, s in lines_by_file.items() if not locate.TEST_RE.search(p)}
    gold, spans = gold_units(units, src_lines)
    ukey = lambda u: (u.path, u.qual)  # noqa: E731
    unit_gid = {}
    for u in units:
        if u.kind != "module":
            d = R.by_pathqual.get(ukey(u))
            if d is not None and res[id(d)][0]:
                unit_gid[ukey(u)] = res[id(d)][0]
    gid_units = defaultdict(list)
    for k, gname in unit_gid.items():
        gid_units[gname].append(k)
    T = {"n_units": len(units), "n_gold_units": len(gold)}
    gdefs = []
    for k in sorted(gold, key=lambda k: (k[0], next((u.start for u in units if ukey(u) == k), 0))):
        if k[1] == "<module>":
            continue
        d = R.by_pathqual.get(k)
        gdefs.append((k, d))
    T["gold_defs"] = len(gdefs)
    T["gold_module_units"] = len(gold) - len(gdefs)
    T["gold_defs_unmatched_ast"] = sum(1 for _, d in gdefs if d is None)
    T["gold_async"] = sum(1 for _, d in gdefs if d is not None and d.kind == "async")
    T["gold_in_graph"] = sum(1 for _, d in gdefs if d is not None and res[id(d)][0])
    T["gold_in_graph_strict"] = sum(1 for _, d in gdefs if d is not None and res[id(d)][1] in STRICT)
    T["gold_with_nc_edge"] = sum(1 for _, d in gdefs if d is not None and res[id(d)][0] and
                                 adj_nc.get(res[id(d)][0]))
    T["gold_in_graph_async"] = sum(1 for _, d in gdefs if d is not None and d.kind == "async" and res[id(d)][0])
    T["gold_with_edge"] = sum(1 for _, d in gdefs if d is not None and res[id(d)][0] and adj.get(res[id(d)][0]))
    T["gold_in_emb"] = sum(1 for _, d in gdefs if d is not None and res[id(d)][0] in eidx)
    # reference call graph adjacency (undirected, over graph ids where mapped, else raw gid)
    rkey = lambda d: res[id(d)][0] or d.gid  # noqa: E731
    radj = undirected_adj((rkey(a), rkey(b)) for a, b, _, _ in R.edges)
    T["gold_with_ref_edge"] = sum(1 for _, d in gdefs if d is not None and radj.get(rkey(d)))

    # localization
    ranked = locate.rank(units, task["problem_statement"])
    base = [ukey(u) for _, u in ranked]
    score = {}
    for s, u in ranked:
        score.setdefault(ukey(u), s)

    def dedup(seq):
        seen, o = set(), []
        for x in seq:
            if x not in seen:
                seen.add(x)
                o.append(x)
        return o

    base = dedup(base)
    seeds = base[:N_SEED]

    def expand(adjm):
        nb_of = {}
        for k in seeds:
            gname = unit_gid.get(k)
            nb = []
            if gname:
                for n in adjm.get(gname, ()):
                    nb += gid_units.get(n, [])
            nb_of[k] = nb
        # V1 append: seeds, then their neighbours (by parent rank, then own BM25 score), then the rest of BM25
        v1 = list(seeds)
        for k in seeds:
            v1 += sorted(nb_of[k], key=lambda x: -score.get(x, 0.0))
        v1 = dedup(v1 + base)
        # V2 re-rank: s(u) + ALPHA * max BM25 score of a seed adjacent to u
        bonus = {}
        for k in seeds:
            for x in nb_of[k]:
                if x != k:
                    bonus[x] = max(bonus.get(x, 0.0), score.get(k, 0.0))
        pos = {k: i for i, k in enumerate(base)}
        cand = set(base) | set(bonus)
        v2 = sorted(cand, key=lambda x: (-(score.get(x, 0.0) + ALPHA * bonus.get(x, 0.0)), pos.get(x, 1e9), x))
        n_added10 = len([x for x in v1[:10] if x not in base[:10]])
        return v1, v2, n_added10

    gv1, gv2, gadd = expand(adj)
    ref_by_gid = defaultdict(set)
    for a, b in ((rkey(a), rkey(b)) for a, b, _, _ in R.edges):
        if a != b:
            ref_by_gid[a].add(b)
            ref_by_gid[b].add(a)
    # for the AST variant, units without a graph node (e.g. async defs) are keyed by their raw id
    unit_gid_saved, gid_units_saved = dict(unit_gid), {k: list(v) for k, v in gid_units.items()}
    for u in units:
        if u.kind != "module" and ukey(u) not in unit_gid:
            d = R.by_pathqual.get(ukey(u))
            if d is not None:
                unit_gid[ukey(u)] = d.gid
                gid_units[d.gid].append(ukey(u))
    av1, av2, aadd = expand(ref_by_gid)
    unit_gid, gid_units = unit_gid_saved, defaultdict(list, gid_units_saved)
    T["loc"] = {"bm25": first_rank(base, gold), "graph_append": first_rank(gv1, gold),
                "graph_rerank": first_rank(gv2, gold), "ast_append": first_rank(av1, gold),
                "ast_rerank": first_rank(av2, gold), "graph_added_in_top10": gadd, "ast_added_in_top10": aadd}
    T["new_file_only"] = bool(src_lines) and all(p not in nontest_files for p in src_lines)

    # embedding usefulness
    gg = []  # distinct gold graph ids present in embeddings, ordered by (path, line)
    gg_def = {}
    for k, d in gdefs:
        if d is None:
            continue
        r = res[id(d)][0]
        if r and r in eidx and r not in gg_def:
            gg.append(r)
            gg_def[r] = (k, d)
    T["n_gold_emb_distinct"] = len(gg)
    if len(gg) >= 2:
        nt_mask = np.zeros(len(ekeys), bool)
        nt_gids = {res[id(d)][0] for d in R.defs if not d.fi.is_test and res[id(d)][0]}
        for i, k in enumerate(ekeys):
            nt_mask[i] = k in nt_gids
        units_by_key = {}
        for u in units:
            units_by_key.setdefault(ukey(u), u)
        n_all = len(ekeys)

        def rand_p(n_cand, m):
            if n_cand <= TOPK:
                return 1.0 if m else 0.0
            return 1.0 - math.comb(n_cand - m, TOPK) / math.comb(n_cand, TOPK)

        def evaluate(anchor):
            targets = set(gg) - {anchor}
            k_anchor, d_anchor = gg_def[anchor]
            sims = En @ En[eidx[anchor]]
            sims[eidx[anchor]] = -np.inf
            top = [ekeys[i] for i in np.argsort(-sims, kind="stable")[:TOPK]]
            sims_nt = np.where(nt_mask, sims, -np.inf)
            top_nt = [ekeys[i] for i in np.argsort(-sims_nt, kind="stable")[:TOPK]]
            # same file: 10 nearest defs by line distance (distinct graph ids, present in graph)
            sf = []
            for d in sorted(d_anchor.fi.defs, key=lambda x: (abs(x.lineno - d_anchor.lineno), x.lineno)):
                r = res[id(d)][0]
                if r and r != anchor and r not in sf:
                    sf.append(r)
                if len(sf) >= TOPK:
                    break
            # BM25 with the anchor's source text as query
            ua = units_by_key.get(k_anchor)
            qtext = ua.raw if ua is not None else ""
            bm = []
            for s, u in locate.rank(units, qtext):
                r = unit_gid.get(ukey(u))
                if r and r != anchor and r not in bm:
                    bm.append(r)
                if len(bm) >= TOPK:
                    break
            hops = bfs_dist(adj, anchor, targets)
            hops_nc = bfs_dist(adj_nc, anchor, targets)
            rk_anchor = rkey(d_anchor)
            rtargets = {rkey(gg_def[t][1]) for t in targets}
            rhops = bfs_dist(radj, rk_anchor, rtargets)
            same_file_target = any(gg_def[t][1].fi is d_anchor.fi for t in targets)
            return {"emb": bool(targets & set(top)), "emb_nontest": bool(targets & set(top_nt)),
                    "random_p": rand_p(n_all - 1, len(targets)),
                    "random_nontest_p": rand_p(int(nt_mask.sum()) - (1 if nt_mask[eidx[anchor]] else 0),
                                               len(targets & nt_gids)),
                    "same_file": bool(targets & set(sf)), "bm25": bool(targets & set(bm)),
                    "graph_hops": hops, "graph_hops_nc": hops_nc, "ast_hops": rhops, "target_in_same_file": same_file_target,
                    "anchor_cos_to_targets_max": float(max(sims[eidx[t]] for t in targets))}

        first = evaluate(gg[0])
        alls = [evaluate(a) for a in gg]
        T["useful_first"] = first
        T["useful_all"] = alls
    T["secs"] = round(time.time() - t0, 1)
    T["secs_read"] = round(t_read, 1)
    out["task"] = T
    return out


# ------------------------------------------------------------------------------------------------- aggregation
def pct(a, b):
    return f"{100.0 * a / b:.1f}%" if b else "-"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "runs" / "paper" / "audit_graphs.json"))
    ap.add_argument("--table", default=str(ROOT / "paper" / "tables" / "graph_audit.md"))
    a = ap.parse_args()
    t_all = time.time()
    tasks = [json.loads(l) for l in open(DATA / "tasks.jsonl")]
    tasks.sort(key=lambda r: r["instance_id"])
    if a.limit:
        tasks = tasks[: a.limit]
    graph_files = sorted(p.stem for p in (DATA / "graphs").glob("*.json"))
    emb_files = sorted(p.stem for p in (DATA / "embeddings").glob("*.npz"))
    keys = {}
    jobs = []
    seen_keys = set()
    unmatched = []
    for r in tasks:
        key = f"{r['repo'].split('/')[-1]}_{r['base_commit']}"
        if key not in graph_files:
            unmatched.append(r["instance_id"])
            continue
        keys[r["instance_id"]] = key
        jobs.append((r, key, key not in seen_keys))
        seen_keys.add(key)
    mapping_info = {"rule": "graph file = <repo basename>_<base_commit>.json (embeddings same stem)",
                    "n_tasks": len(tasks), "n_graph_files": len(graph_files), "n_emb_files": len(emb_files),
                    "tasks_matched": len(jobs), "tasks_unmatched": unmatched,
                    "graph_files_unused": sorted(set(graph_files) - seen_keys) if not a.limit else None,
                    "graph_files_shared_by_tasks": {k: v for k, v in Counter(keys.values()).items() if v > 1}}
    print(f"[audit] {len(jobs)} tasks, {len(seen_keys)} graphs, unmatched tasks {unmatched}", flush=True)
    results = []
    with mp.Pool(a.jobs, maxtasksperchild=8) as pool:
        for i, res in enumerate(pool.imap_unordered(work, jobs)):
            results.append(res)
            T = res["task"]
            print(f"[{i + 1:3}/{len(jobs)}] {res['instance_id']:18} {T['secs']:5.1f}s (read {T['secs_read']}s) "
                  f"gold_defs {T['gold_defs']} in_graph {T['gold_in_graph']} bm25@ {T['loc']['bm25']} "
                  f"graph@ {T['loc']['graph_append']} [{time.time() - t_all:.0f}s]", flush=True)
    results.sort(key=lambda r: r["instance_id"])
    repos = sorted({r["repo"] for r in results})
    groups = [(rp, [r for r in results if r["repo"] == rp]) for rp in repos] + [("ALL", results)]

    summary = {"meta": {"seed": SEED, "emb_sample": EMB_SAMPLE, "topk": TOPK, "alpha": ALPHA, "n_seed": N_SEED,
                        "categories": CAT_DESC, "runtime_s": None, "code": "scripts/paper/audit_graphs.py"},
               "mapping": mapping_info, "by_repo": {}}
    for name, rs in groups:
        gs = [r["graph"] for r in rs if "graph" in r]
        ts = [r["task"] for r in rs]
        S = {"n_tasks": len(ts), "n_graphs": len(gs)}
        if gs:
            S["nodes_median"] = float(np.median([g["n_nodes"] for g in gs]))
            S["nodes_total"] = sum(g["n_nodes"] for g in gs)
            S["edge_records_median"] = float(np.median([g["n_edge_records"] for g in gs]))
            et = Counter()
            for g in gs:
                et.update(g["edge_types"])
            S["edge_types_total"] = dict(et)
            S["undirected_pairs_median"] = float(np.median([g["n_undirected_pairs"] for g in gs]))
            S["reciprocal_frac_min"] = min(g["reciprocal_frac"] for g in gs if g["reciprocal_frac"] is not None)
            S["self_loops_total"] = sum(g["self_loops"] for g in gs)
            S["name_eq_id_all"] = all(g["name_eq_id"] == g["n_nodes"] for g in gs)
            S["repo_name_eq_key_all"] = all(g["repo_name_eq_key"] for g in gs)
            S["emb_keys_eq_nodes_all"] = all(g["emb_keys_eq_nodes"] for g in gs)
            S["parse_fail_total"] = sum(g["parse_fail"] for g in gs)
            S["containment_pairs_frac_median"] = float(np.median([g["containment_pairs_frac_all"] for g in gs]))
            for f in ("nodes_from_test", "nodes_from_nontest", "nodes_unexplained", "nontest_present",
                      "nontest_present_with_edge", "nontest_present_with_nc_edge", "gid_collisions_nontest"):
                S[f] = sum(g[f] for g in gs)
            cov = Counter()
            how = Counter()
            rec = Counter()
            sub = Counter()
            prec = Counter()
            amb = Counter()
            for g in gs:
                cov.update(g["coverage"])
                how.update(g["mapping_how_nontest"])
                rec.update(g["recall"])
                sub.update(g["recall_a_sub"])
                prec.update(g["precision"])
                amb.update(g["missing_edge_same_name_other"])
            S["coverage"] = dict(cov)
            S["mapping_how_nontest"] = dict(how)
            S["recall"] = dict(rec)
            S["recall_a_sub"] = dict(sub)
            S["precision"] = dict(prec)
            S["missing_edge_same_name_other"] = dict(amb)
            em = [g["emb"] for g in gs]
            S["emb"] = {"pair_median_med": float(np.median([e["pair_median"] for e in em])),
                        "pair_q25_med": float(np.median([e["pair_q25"] for e in em])),
                        "pair_q75_med": float(np.median([e["pair_q75"] for e in em])),
                        "pair_median_centered_med": float(np.median([e["pair_median_centered"] for e in em])),
                        "sample_dup_excess_mean": float(np.mean([e["sample_dup_excess"] for e in em])),
                        "sample_in_dup_groups_mean": float(np.mean([e["sample_in_dup_groups"] for e in em])),
                        "full_dup_excess_frac": sum(e["full_dup_excess"] for e in em) / sum(e["full_n"] for e in em),
                        "full_in_dup_groups_frac": sum(e["full_in_dup_groups"] for e in em) /
                        sum(e["full_n"] for e in em),
                        "full_dup_groups": sum(e["full_dup_groups"] for e in em),
                        "full_dup_groups_same_text": sum(e["full_dup_groups_same_text"] for e in em),
                        "same_text_texts_with_multiple_vectors": sum(e["same_text_texts_with_multiple_vectors"]
                                                                     for e in em),
                        "norm_mean_med": float(np.median([e["norm_mean"] for e in em]))}
        # task-level
        for f in ("gold_defs", "gold_module_units", "gold_defs_unmatched_ast", "gold_async", "gold_in_graph",
                  "gold_in_graph_strict", "gold_in_graph_async", "gold_with_edge", "gold_with_nc_edge", "gold_in_emb",
                  "gold_with_ref_edge"):
            S[f] = sum(t[f] for t in ts)
        S["tasks_all_gold_in_graph"] = sum(1 for t in ts if t["gold_defs"] and t["gold_in_graph"] == t["gold_defs"])
        S["tasks_with_gold_defs"] = sum(1 for t in ts if t["gold_defs"])
        S["new_file_only"] = sum(1 for t in ts if t["new_file_only"])
        loc = {}
        for m in ("bm25", "graph_append", "graph_rerank", "ast_append", "ast_rerank"):
            loc[m] = {f"hit@{k}": sum(1 for t in ts if t["loc"][m] is not None and t["loc"][m] <= k) for k in (1, 5, 10)}
        loc["graph_added_in_top10_mean"] = float(np.mean([t["loc"]["graph_added_in_top10"] for t in ts]))
        loc["ast_added_in_top10_mean"] = float(np.mean([t["loc"]["ast_added_in_top10"] for t in ts]))
        # paired: tasks where graph_append hit@10 and bm25 did not, and vice versa
        loc["graph_append_gain10"] = sum(1 for t in ts if (t["loc"]["graph_append"] or 99) <= 10 < (t["loc"]["bm25"] or 99))
        loc["graph_append_loss10"] = sum(1 for t in ts if (t["loc"]["bm25"] or 99) <= 10 < (t["loc"]["graph_append"] or 99))
        loc["ast_append_gain10"] = sum(1 for t in ts if (t["loc"]["ast_append"] or 99) <= 10 < (t["loc"]["bm25"] or 99))
        loc["ast_append_loss10"] = sum(1 for t in ts if (t["loc"]["bm25"] or 99) <= 10 < (t["loc"]["ast_append"] or 99))
        S["loc"] = loc
        uf = [t["useful_first"] for t in ts if "useful_first" in t]
        ua = [x for t in ts if "useful_all" in t for x in t["useful_all"]]
        U = {"n_tasks_eligible": len(uf), "n_anchors_all": len(ua)}
        for lab, arr in (("first", uf), ("all", ua)):
            if not arr:
                continue
            U[lab] = {"emb": sum(x["emb"] for x in arr), "emb_nontest": sum(x["emb_nontest"] for x in arr),
                      "random_expected": round(sum(x["random_p"] for x in arr), 2),
                      "random_nontest_expected": round(sum(x["random_nontest_p"] for x in arr), 2),
                      "same_file": sum(x["same_file"] for x in arr), "bm25": sum(x["bm25"] for x in arr),
                      "target_in_same_file": sum(x["target_in_same_file"] for x in arr),
                      "graph_hops": dict(sorted(Counter(str(x["graph_hops"]) for x in arr).items())),
                      "graph_hops_nc": dict(sorted(Counter(str(x["graph_hops_nc"]) for x in arr).items())),
                      "ast_hops": dict(sorted(Counter(str(x["ast_hops"]) for x in arr).items())),
                      "anchor_cos_to_targets_max_median": float(np.median([x["anchor_cos_to_targets_max"]
                                                                           for x in arr]))}
        S["useful"] = U
        summary["by_repo"][name] = S
    summary["per_task"] = [{"instance_id": r["instance_id"], "graph_key": r["graph_key"],
                            **{k: v for k, v in r["task"].items() if k not in ("useful_all",)}} for r in results]
    summary["per_graph"] = [{"graph_key": r["graph_key"], **{k: v for k, v in r["graph"].items()
                                                              if k in ("n_nodes", "n_edge_records", "n_undirected_pairs",
                                                                       "reciprocal_frac", "emb")}}
                            for r in results if "graph" in r]
    summary["meta"]["runtime_s"] = round(time.time() - t_all, 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(summary, indent=1, sort_keys=False))
    md = render_md(summary, groups_names=[n for n, _ in groups])
    Path(a.table).parent.mkdir(parents=True, exist_ok=True)
    Path(a.table).write_text(md)
    print(md)
    print(f"[audit] wrote {a.out} and {a.table} in {summary['meta']['runtime_s']}s")
    return 0


def render_md(s, groups_names):
    B = s["by_repo"]
    L = ["# Audit of the competition code graphs and embeddings",
         "",
         f"Generated by `scripts/paper/audit_graphs.py` (seed {s['meta']['seed']}); numbers in "
         "`runs/paper/audit_graphs.json`. Tasks: the 129 public tasks; graph-level rows count each distinct graph "
         f"file once ({s['mapping']['n_graph_files']} files; "
         f"{len(s['mapping']['graph_files_shared_by_tasks'])} are shared by two tasks with the same base commit). "
         "Graph file for a task = `<repo>_<base_commit>.json`; "
         f"unmatched tasks: {len(s['mapping']['tasks_unmatched'])}.",
         "",
         "Node-id rule (reverse-engineered, verified per graph): class `C` -> `modname(path).C`; def `f` -> "
         "`modname(path).[cur.]f`, where modname drops a leading `src/` or `docs_src/` and a trailing `__init__`, "
         "and `cur` is the builder's single current-class slot (set on entering a class body, cleared on leaving it). "
         "So function scopes never appear (a function nested in method `C.m` is `C.inner`), nested classes are "
         "`mod.Inner`, methods after a nested class fall to module level, and distinct definitions can share an id. "
         "Module-suffix fallback (a few fastapi docs_src files) accepted only with a header-line match. "
         "Present (name) = a node with the id exists; header-verified = the node's first non-decorator line equals "
         "the definition's own header. Non-test = not matching `locate.TEST_RE`; lib = non-test and not "
         "scripts/examples/docs/benchmarks/tools/docs_src or a top-level file.",
         ""]
    L += ["## 1. Schema and definition coverage", "",
          "| repo | graphs | median nodes | median edge records | edge types | reciprocal | non-test sync func | "
          "sync method | nested func | class | async (all) | lib async |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def cv(S, sc, kinds):
        c = S["coverage"]
        n = sum(c.get(f"{sc}|{k}|n", 0) for k in kinds)
        p = sum(c.get(f"{sc}|{k}|present", 0) for k in kinds)
        q = sum(c.get(f"{sc}|{k}|present_name", 0) for k in kinds)
        return f"{p}/{n} ({pct(p, n)}; name {pct(q, n)})"

    for name in groups_names:
        S = B[name]
        if "coverage" not in S:
            continue
        et = ", ".join(f"{k}: {v}" for k, v in S["edge_types_total"].items())
        L.append(f"| {name} | {S['n_graphs']} | {S['nodes_median']:.0f} | {S['edge_records_median']:.0f} | {et} | "
                 f"{S['reciprocal_frac_min']:.3f} (min) | {cv(S, 'nontest', ['func'])} | {cv(S, 'nontest', ['method'])} | "
                 f"{cv(S, 'nontest', ['nested'])} | {cv(S, 'nontest', ['class'])} | "
                 f"{cv(S, 'nontest', ['async_func', 'async_method', 'async_nested'])} | "
                 f"{cv(S, 'lib', ['async_func', 'async_method', 'async_nested'])} |")
    A = B["ALL"]
    h = A["mapping_how_nontest"]
    L += ["", "Cells: header-verified present / n (%; `name` = a node with the mapped id exists, even if its text "
          "is another definition sharing the id).", "",
          f"Mapping outcome over all non-test definitions (pooled over graphs): primary {h.get('primary', 0)}, "
          f"fallback {h.get('fallback', 0)}, id shared with another definition whose text the node holds "
          f"{h.get('collision_other', 0)}, unique id but header differs {h.get('header_mismatch', 0)}, "
          f"missing {h.get('missing', 0)}. Graph nodes not explained by any AST definition: "
          f"{A['nodes_unexplained']} of {A['nodes_total']}; nodes from test files {A['nodes_from_test']}, non-test "
          f"{A['nodes_from_nontest']}. Node `name` == `id` for every node: {A['name_eq_id_all']}; npz keys == node ids: "
          f"{A['emb_keys_eq_nodes_all']}. Edge records are stored in both directions "
          f"(min reciprocity {A['reciprocal_frac_min']:.3f}), so edge direction carries no caller/callee information. "
          f"Median share of undirected pairs that are Class<->Class.member containment: "
          f"{100 * A['containment_pairs_frac_median']:.1f}%.",
          ""]
    L += ["## 2. Call-edge recall against an AST reference call graph (non-test caller and callee)", "",
          "Recall = reference edges whose endpoint pair is linked in the graph (either direction). "
          "`given nodes` restricts to edges whose both endpoints exist as graph nodes.", "",
          "| repo | " + " | ".join(f"{c} n / recall / given nodes" for c in CATS) + " |",
          "|---|" + "---|" * len(CATS)]
    for name in groups_names:
        S = B[name]
        if "recall" not in S:
            continue
        r = S["recall"]
        cells = []
        for c in CATS:
            n, bn, f = r.get(f"{c}|n", 0), r.get(f"{c}|both_nodes", 0), r.get(f"{c}|found", 0)
            cells.append(f"{n} / {pct(f, n)} / {pct(f, bn)}")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += [""] + [f"- `{c}`: {d}" for c, d in CAT_DESC.items()]
    sub = A["recall_a_sub"]
    L += ["", "`a_bare` by resolution: " + ", ".join(
        f"{k} {sub.get(k + '|found', 0)}/{sub.get(k + '|both', 0)} ({pct(sub.get(k + '|found', 0), sub.get(k + '|both', 0))})"
        for k in ("local", "module", "import")) + " (found / both endpoints are nodes).", ""]
    PC = ["containment", "inheritance", "resolved_call", "name_called", "name_referenced", "unexplained"]
    L += ["What the graph's `calls` pairs are (undirected pairs, both endpoints non-test definitions; first matching "
          "class in this order): containment = Class<->Class.member; inheritance = class<->repo base class; "
          "resolved_call = in the AST reference call graph; name_called = one side calls a name equal to the other's "
          "terminal name; name_referenced = the name appears anywhere in the other's body/signature "
          "(annotations, decorators, defaults, `Depends(f)`); unexplained = none of these.", "",
          "| repo | pairs | " + " | ".join(PC) + " |", "|---|---|" + "---|" * len(PC)]
    for name in groups_names:
        S = B[name]
        if "precision" not in S:
            continue
        p = S["precision"]
        L.append(f"| {name} | {p.get('n', 0)} | " + " | ".join(pct(p.get(c, 0), p.get('n', 0)) for c in PC) + " |")
    amb = A["missing_edge_same_name_other"]
    L += ["", "Missing reference edges (endpoints present) where the graph instead links the caller to another node "
          "with the callee's terminal name: " + ", ".join(
              f"{c} {amb.get(c + '|linked_to_same_name_other', 0)}/{amb.get(c + '|missing', 0)}" for c in CATS) + ".",
          ""]
    L += ["## 3-4. Gold coverage (definitions changed by the gold patch, pooled over tasks)", "",
          "| repo | tasks | gold defs | async | in graph (name) | in graph (header-verified) | >=1 graph edge | "
          ">=1 non-containment edge | >=1 AST reference call edge | base rate non-test nodes: >=1 edge / "
          ">=1 non-containment edge | tasks with all gold defs in graph |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in groups_names:
        S = B[name]
        L.append(f"| {name} | {S['n_tasks']} | {S['gold_defs']} | {S['gold_async']} | "
                 f"{S['gold_in_graph']} ({pct(S['gold_in_graph'], S['gold_defs'])}) | "
                 f"{S['gold_in_graph_strict']} ({pct(S['gold_in_graph_strict'], S['gold_defs'])}) | "
                 f"{S['gold_with_edge']} ({pct(S['gold_with_edge'], S['gold_defs'])}) | "
                 f"{S['gold_with_nc_edge']} ({pct(S['gold_with_nc_edge'], S['gold_defs'])}) | "
                 f"{S['gold_with_ref_edge']} ({pct(S['gold_with_ref_edge'], S['gold_defs'])}) | "
                 f"{pct(S.get('nontest_present_with_edge', 0), S.get('nontest_present', 0))} / "
                 f"{pct(S.get('nontest_present_with_nc_edge', 0), S.get('nontest_present', 0))} | "
                 f"{S['tasks_all_gold_in_graph']}/{S['tasks_with_gold_defs']} |")
    L += ["", f"Gold units that are module-level code (not a definition) are excluded: {A['gold_module_units']}. "
          f"Gold definitions not found in the AST model: {A['gold_defs_unmatched_ast']}. "
          f"Async gold defs present in graph: {A['gold_in_graph_async']}.", ""]
    L += ["## 5. Embedding geometry and usefulness", "",
          f"Pairwise cosine over a seeded sample of up to {s['meta']['emb_sample']} vectors per file "
          "(median over files of the per-file statistic).", "",
          "| repo | median cos | IQR | median cos (mean-centred) | dup vectors in sample (mean excess / in groups) | "
          "dup excess (full) | dup groups with identical text |", "|---|---|---|---|---|---|---|"]
    for name in groups_names:
        S = B[name]
        if "emb" not in S:
            continue
        e = S["emb"]
        L.append(f"| {name} | {e['pair_median_med']:.3f} | {e['pair_q25_med']:.3f}-{e['pair_q75_med']:.3f} | "
                 f"{e['pair_median_centered_med']:.3f} | {e['sample_dup_excess_mean']:.1f} / "
                 f"{e['sample_in_dup_groups_mean']:.1f} | {100 * e['full_dup_excess_frac']:.1f}% | "
                 f"{e['full_dup_groups_same_text']}/{e['full_dup_groups']} |")
    L += ["", "Hops: undirected shortest path (cap 6) from the anchor to the nearest other gold definition; "
          "`none` = unreachable within 6 or anchor has no edge.", "",
          "Usefulness: tasks with >=2 distinct gold definitions present in the embeddings. Anchor = first gold "
          "definition (path, line); hit = another such gold definition in the method's top-10 (anchor excluded). "
          "`all` uses every gold definition as anchor. Random = exact expected hits for a uniform top-10. "
          "Same file = 10 definitions nearest by line in the anchor's file. BM25 = tools/locate.py over non-test "
          "code with the anchor's source as the query.", "",
          "| repo | anchors | emb (all nodes) | emb (non-test nodes) | random | random (non-test) | same file | BM25 | "
          "a target is in anchor's file | graph hops 1/2/3+/none | graph hops w/o containment | "
          "AST-ref hops 1/2/3+/none |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def hops(hd):
        one = hd.get("1", 0)
        two = hd.get("2", 0)
        none = hd.get("None", 0)
        more = sum(v for k, v in hd.items()) - one - two - none
        return f"{one}/{two}/{more}/{none}"

    for name in groups_names:
        U = B[name]["useful"]
        for lab in ("first", "all"):
            if lab not in U:
                continue
            x = U[lab]
            n = U["n_tasks_eligible"] if lab == "first" else U["n_anchors_all"]
            L.append(f"| {name} ({lab}) | {n} | {x['emb']} | {x['emb_nontest']} | {x['random_expected']} | "
                     f"{x['random_nontest_expected']} | {x['same_file']} | {x['bm25']} | {x['target_in_same_file']} | "
                     f"{hops(x['graph_hops'])} | {hops(x['graph_hops_nc'])} | {hops(x['ast_hops'])} |")
    L += ["", "## 6. Localization (function-level exact, gold units as in scripts/eval_locate.py)", "",
          f"Graph expansion: BM25 top-{s['meta']['n_seed']} seeds; `append` = seeds, then their graph neighbours "
          "(callers/callees, either direction) in seed order sorted by own BM25 score, then the remaining BM25 list; "
          f"`rerank` = BM25 score + {s['meta']['alpha']} x max BM25 score of an adjacent seed. `ast` = the same with "
          "the AST reference call graph instead of the provided graph.", "",
          "| repo | tasks | BM25 @1/5/10 | graph append @1/5/10 | graph rerank @1/5/10 | AST append @1/5/10 | "
          "AST rerank @1/5/10 | graph append gain/loss @10 | AST append gain/loss @10 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name in groups_names:
        S = B[name]
        lc = S["loc"]
        f = lambda m: "/".join(str(lc[m][f"hit@{k}"]) for k in (1, 5, 10))  # noqa: E731
        L.append(f"| {name} | {S['n_tasks']} | {f('bm25')} | {f('graph_append')} | {f('graph_rerank')} | "
                 f"{f('ast_append')} | {f('ast_rerank')} | +{lc['graph_append_gain10']}/-{lc['graph_append_loss10']} | "
                 f"+{lc['ast_append_gain10']}/-{lc['ast_append_loss10']} |")
    L += ["", f"Tasks whose gold source change is only in new files (unreachable for any index of existing code): "
          f"{A['new_file_only']}.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    raise SystemExit(main())
