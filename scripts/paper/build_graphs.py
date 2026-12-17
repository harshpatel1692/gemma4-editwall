#!/usr/bin/env python3
"""Build a typed, directed code graph per task snapshot (the fix for the gaps the audit found in the provided graphs).

Nodes: every function / async function / method / class in non-test and test .py files, id = "<path>::<qualname>"
(qualname keeps all scopes, so nested defs and overloads stay distinct by line), with kind, path, line range.
Edges (directed, typed): calls (subtype bare|self|module|classattr|super, from scripts/paper/audit_graphs.Repo),
contains (class -> member, def -> nested def), inherits (class -> repo base class).
Output: <out>/<instance_id>.json  {"instance_id", "repo", "base_commit", "nodes": [...], "edges": [...]}
plus <out>/graph_stats.json.  Stdlib + numpy (via audit_graphs import); nothing is executed, tars read in memory.

Usage: .venv/bin/python -I scripts/paper/build_graphs.py --tasks /tmp/pool_verified.jsonl --snapshots /tmp/poolsnaps --out release/graphs
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "paper"))
sys.path.insert(0, str(ROOT / "tools"))
import locate  # noqa: E402
from audit_graphs import Repo  # noqa: E402

SUB = {"a_bare": "bare", "b_self": "self", "c_module": "module", "d_classattr": "classattr", "e_super": "super"}


def read(tgz: Path) -> dict[str, str]:
    files = {}
    with tarfile.open(tgz, "r|gz") as tf:
        for m in tf:
            name = m.name[2:] if m.name.startswith("./") else m.name
            if m.isfile() and name.endswith(".py") and not name.startswith(".git/") and not locate.SKIP_RE.search(name):
                files[name] = tf.extractfile(m).read().decode("utf-8", "replace")
    return files


def build(args):
    row, snaps, out = args
    t0 = time.time()
    repo = Repo(read(Path(snaps) / f"{row['instance_id']}.tgz"))
    nid = {}
    nodes = []
    for d in repo.defs:
        i = f"{d.fi.path}::{d.qual}"
        if i in nid.values():
            i = f"{i}@{d.lineno}"
        nid[id(d)] = i
        nodes.append({"id": i, "kind": {"func": "method" if d.is_method else "function", "async": "async_method" if d.is_method else "async_function", "class": "class"}[d.kind],
                      "path": d.fi.path, "qualname": d.qual, "module": d.fi.mod, "test": d.fi.is_test,
                      "line": d.lineno, "end_line": getattr(d.node, "end_lineno", d.lineno)})
    edges, seen = [], set()
    def add(s, t, typ, sub=None):
        k = (s, t, typ, sub)
        if k not in seen:
            seen.add(k); edges.append({"source": s, "target": t, "type": typ, **({"subtype": sub} if sub else {})})
    for d in repo.defs:
        for ch in d.children.values():
            add(nid[id(d)], nid[id(ch)], "contains")
        for b in d.bases:
            add(nid[id(d)], nid[id(b)], "inherits")
    for caller, callee, cat, _ in repo.edges:
        add(nid[id(caller)], nid[id(callee)], "calls", SUB[cat])
    g = {"instance_id": row["instance_id"], "repo": row["repo"], "base_commit": row["base_commit"],
         "schema": "g4-paper-graph-v1", "nodes": nodes, "edges": edges}
    (Path(out) / f"{row['instance_id']}.json").write_text(json.dumps(g, separators=(",", ":")))
    c = Counter((e["type"], e.get("subtype")) for e in edges)
    return {"instance_id": row["instance_id"], "nodes": len(nodes), "async_nodes": sum(n["kind"].startswith("async") for n in nodes),
            "edges": {f"{a}{'/' + b if b else ''}": v for (a, b), v in c.items()}, "secs": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True); ap.add_argument("--snapshots", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(a.tasks)]
    stats = []
    with mp.Pool(a.jobs) as pool:
        for i, s in enumerate(pool.imap_unordered(build, [(r, a.snapshots, a.out) for r in rows]), 1):
            stats.append(s)
            if i % 25 == 0:
                print(f"{i}/{len(rows)}", flush=True)
    tot = Counter()
    for s in stats:
        tot.update(s["edges"]); tot["nodes"] += s["nodes"]; tot["async_nodes"] += s["async_nodes"]
    summary = {"tasks": len(stats), "totals": dict(tot), "per_task": sorted(stats, key=lambda s: s["instance_id"])}
    (Path(a.out) / "graph_stats.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["totals"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
