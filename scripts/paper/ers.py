#!/usr/bin/env python3
"""ERS - Edit ReSampling for small SWE agents: localize once, resample the edit many times, select with
test-time-only signals, grade with the unmodified competition grader.

  generate  (GPU side; any OpenAI-compatible endpoint, e.g. vLLM serving Gemma 4 E2B/E4B)
      For each task: region = the definition(s) the agent's own patch edited (pre-image lines -> innermost
      enclosing function/class, primary file); fallback BM25 top-1 (tools/locate.py); --loc gold uses the
      reference patch instead (oracle-location ablation). Samples N whole-region rewrites and M reproduction
      tests from the issue. Writes <out>/gen/<iid>.json.
  select    (CPU side; Docker sandbox built exactly like the harness's agent/verification containers)
      Builds candidate patches (agent patch + N rewrites), measures per candidate: applies, compiles, existing
      related tests (no new failures vs base), repro tests that fail on base and pass with the candidate,
      and cluster size (identical normalised rewrites). Picks one by a fixed lexicographic rule, then grades
      EVERY candidate with swegemma's verify_task (so oracle pass@N and signal ablations are offline).
      Hidden tests (test_patch) are used only by the grader, never for selection. Writes <out>/sel/<iid>.json.

Usage:
  python3 -I scripts/paper/ers.py generate --tasks T.jsonl --snapshots DIR --agent-runs runs/paper/grid/e4b_bf \
      --ids taskset.txt --base-url http://127.0.0.1:8000/v1 --model gemma-4-e4b-it-qat-w4a16-ct --out runs/ers/e4b
  .venv/bin/python -I scripts/paper/ers.py select --pool-root tasks/pools --tasks T.jsonl --out runs/ers/e4b
"""
from __future__ import annotations

import argparse
import asyncio
import concurrent.futures as cf
import difflib
import glob
import json
import os
import re
import sys
import tarfile
import tempfile
import textwrap
import time
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "scripts"))
import locate  # noqa: E402
from eval_locate import changed_lines  # noqa: E402

MAX_REGION_LINES = 160


# ------------------------------------------------------------------------------------------------ shared helpers
def read_files(tgz: Path, want: set[str] | None = None) -> dict[str, str]:
    out = {}
    with tarfile.open(tgz, "r|gz") as tf:
        for m in tf:
            name = m.name[2:] if m.name.startswith("./") else m.name
            if not m.isfile() or not name.endswith(".py") or name.startswith(".git/"):
                continue
            if want is not None and name not in want:
                if locate.SKIP_RE.search(name) or locate.TEST_RE.search(name):
                    continue
            out[name] = tf.extractfile(m).read().decode("utf-8", "replace")
    return out


def region_from_patch(patch: str, files: dict[str, str]):
    """Primary file = most changed pre-image lines; region = enclosing innermost def(s), merged if close."""
    cl = {f: ls for f, ls in changed_lines(patch).items() if f in files and not locate.TEST_RE.search(f)}
    cl = {f: ls for f, ls in cl.items() if ls}
    if not cl:
        return None
    path = max(cl, key=lambda f: len(cl[f]))
    units = [u for u in locate.index_file(path, files[path]) if u.kind != "module"]
    hit = []
    for ln in sorted(cl[path]):
        inside = [u for u in units if u.start <= ln <= u.end]
        if inside:
            hit.append(min(inside, key=lambda u: u.end - u.start))
    lines = src_lines(files[path])
    if hit:
        s, e = min(u.start for u in hit), max(u.end for u in hit)
        if e - s + 1 > MAX_REGION_LINES:  # too wide: keep the unit with most changed lines
            best = Counter((u.start, u.end) for u in hit).most_common(1)[0][0]
            s, e = best
    else:  # module-level change: window around the changed lines
        s, e = max(1, min(cl[path]) - 15), min(len(lines), max(cl[path]) + 15)
    if e - s + 1 > MAX_REGION_LINES:
        e = s + MAX_REGION_LINES - 1
    return {"path": path, "start": s, "end": e, "code": "\n".join(lines[s - 1:e])}


def region_from_bm25(issue: str, files: dict[str, str]):
    units = locate.build_index("", files={p: s for p, s in files.items() if not locate.TEST_RE.search(p)})
    ranked = [u for _, u in locate.rank(units, issue) if u.kind != "module" and u.end - u.start + 1 <= MAX_REGION_LINES]
    if not ranked:
        return None
    u = ranked[0]
    lines = src_lines(files[u.path])
    return {"path": u.path, "start": u.start, "end": u.end, "code": "\n".join(lines[u.start - 1:u.end])}


def module_of(path: str) -> str:
    parts = path[:-3].split("/")
    if parts[0] == "src":
        parts = parts[1:]
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def extract_code(text: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.S)
    return blocks[-1].rstrip("\n") if blocks else None


def reindent(code: str, original: str) -> str:
    ind = re.match(r"\s*", original.splitlines()[0]).group(0) if original.strip() else ""
    body = textwrap.dedent(code)
    return "\n".join((ind + l) if l.strip() else "" for l in body.splitlines())


def src_lines(text: str) -> list[str]:
    """Lines split on '\\n' only, as git does (str.splitlines also splits on \\x0c, \\x1c-\\x1e, \\u2028 ... and would shift
    line numbers against git/ast). A trailing '\\n' does not start an extra empty line."""
    parts = text.split("\n")
    return parts[:-1] if parts and parts[-1] == "" else parts


def make_patch(path: str, src: str, start: int, end: int, new_code: str) -> str:
    """Unified diff replacing lines start..end (1-based, inclusive) of src with new_code. Preserves a missing final
    newline and emits git's '\\ No newline at end of file' marker (difflib does not, so such patches were corrupt)."""
    lines = [l + "\n" for l in src_lines(src)]
    if lines and not src.endswith("\n"):
        lines[-1] = lines[-1][:-1]
    new_mid = [l + "\n" for l in src_lines(new_code)]
    new = lines[: start - 1] + new_mid + lines[end:]
    if end >= len(lines) and new and lines and not lines[-1].endswith("\n"):  # region reached EOF: keep "no final newline"
        new[-1] = new[-1].rstrip("\n")
    out = []
    for l in difflib.unified_diff(lines, new, fromfile=f"a/{path}", tofile=f"b/{path}"):
        out.append(l if l.endswith("\n") else l + "\n\\ No newline at end of file\n")
    body = "".join(out)
    return f"diff --git a/{path} b/{path}\n{body}" if body else ""


def norm(code: str) -> str:
    return "\n".join(l.rstrip() for l in textwrap.dedent(code).splitlines() if l.strip() and not l.strip().startswith("#"))


# ------------------------------------------------------------------------------------------------------ generate
EDIT_SYS = ("You are an expert Python developer fixing a GitHub issue. You are shown the code region that must change. "
            "Reply with one or more SEARCH/REPLACE edits and nothing else, in exactly this format:\n"
            "<<<<<<< SEARCH\n<lines copied exactly from the region>\n=======\n<replacement lines>\n>>>>>>> REPLACE\n"
            "Each SEARCH block must copy contiguous lines of the region verbatim, including indentation, and be just "
            "long enough to be unique. Make the smallest change that fixes the issue.")
TEST_SYS = ("You are an expert Python developer. Write a minimal pytest test file that reproduces the GitHub issue. "
            "Import the REAL code under test from its package (import path given) and call it; never mock, copy or "
            "re-implement the code under test. The test must fail on the current code with an assertion error and pass "
            "once the issue is fixed. No network, no new dependencies. Answer with ONE ```python code block.")


def parse_edits(text: str) -> list[tuple[str, str]]:
    return [(m.group(1), m.group(2)) for m in re.finditer(
        r"<<<<<<< ?SEARCH\n(.*?)\n?=======\n(.*?)\n?>>>>>>> ?REPLACE", text or "", re.S)]


def apply_edits(region: str, edits: list[tuple[str, str]]) -> str | None:
    """Apply SEARCH/REPLACE edits to the region text: exact match first, then whitespace-insensitive line match."""
    out = region
    for old, new in edits:
        exact = _line_anchored(out, old) if old else []
        if len(exact) == 1:  # exact match covering whole lines only ("x = 1" must not match inside "x = 10")
            i = exact[0]
            out = out[:i] + new + out[i + len(old):]; continue
        ol = [l.strip() for l in old.split("\n") if l.strip()]
        rl = out.split("\n")
        if not ol:
            return None
        hits = [i for i in range(len(rl) - len(ol) + 1) if [x.strip() for x in rl[i:i + len(ol)]] == ol]
        # tolerate blank lines inside the block by matching on non-empty lines
        if len(hits) != 1:
            nz = [(i, l.strip()) for i, l in enumerate(rl) if l.strip()]
            hits2 = [k for k in range(len(nz) - len(ol) + 1) if [x for _, x in nz[k:k + len(ol)]] == ol]
            if len(hits2) != 1:
                return None
            i0, i1 = nz[hits2[0]][0], nz[hits2[0] + len(ol) - 1][0] + 1
        else:
            i0, i1 = hits[0], hits[0] + len(ol)
        nl = _rebase_indent(new.split("\n") if new else [], [l for l in rl[i0:i1] if l.strip()],
                            [l for l in old.split("\n") if l.strip()])
        if nl is None:
            return None
        out = "\n".join(rl[:i0] + nl + rl[i1:])
    return out


def _indent(l: str) -> str:
    return l[: len(l) - len(l.lstrip(" \t"))]


def _rebase_indent(new_lines: list[str], file_lines: list[str], search_lines: list[str]) -> list[str] | None:
    """Shift the replacement by the indentation offset between the model's SEARCH lines and the file lines they matched
    (aligned in order, non-blank only). The first pair is ignored when there are others (models often copy the first
    SEARCH line without its indentation); the most common remaining offset wins."""
    deltas = Counter()
    pairs = list(zip(file_lines, search_lines))
    if len(pairs) > 1:  # the first SEARCH line is the one models most often copy without its indentation
        pairs = pairs[1:]
    for fl, sl in pairs:
        fi, si = _indent(fl), _indent(sl)
        if fi.startswith(si):
            deltas[fi[len(si):]] += 1  # positive offset: the characters to add
        elif si.startswith(fi):
            deltas[-(len(si) - len(fi))] += 1  # negative offset: number of characters to drop
    if not deltas:
        return None  # tabs vs spaces: cannot rebase safely
    d = deltas.most_common(1)[0][0]
    if d == "" or d == 0:
        return new_lines
    if isinstance(d, str):
        return [(d + l) if l.strip() else l for l in new_lines]
    k = -d
    return [l[min(k, len(_indent(l))):] if l.strip() else l for l in new_lines]


def _line_anchored(text: str, old: str) -> list[int]:
    """Start offsets where `old` occurs in `text` beginning at a line start and ending at a line end."""
    hits, i = [], text.find(old)
    while i >= 0:
        j = i + len(old)
        if (i == 0 or text[i - 1] == "\n") and (j == len(text) or text[j] == "\n" or old.endswith("\n")):
            hits.append(i)
        i = text.find(old, i + 1)
    return hits


def candidate_region(raw: str, region: str) -> str | None:
    """New region text from a model answer: SEARCH/REPLACE edits, else a full rewrite starting with the region header."""
    ed = parse_edits(raw)
    if ed:
        return apply_edits(region, ed)
    code = extract_code(raw)
    if not code:
        return None
    first = lambda t: next((l.strip() for l in t.splitlines() if l.strip()), "")  # noqa: E731
    return reindent(code, region) if first(code) == first(region) else None


def chat_full(base_url: str, model: str, system: str, user: str, n: int, max_tokens: int, temperature: float):
    body = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "n": n, "max_tokens": max_tokens, "temperature": temperature, "top_p": 0.95, "top_k": 64}
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("OPENAI_API_KEY", "x")})
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    return [c["message"].get("content") or "" for c in d["choices"]], d.get("usage", {}), \
        [c["message"].get("reasoning_content") or c["message"].get("reasoning") or "" for c in d["choices"]]


def graph_context(tgz: Path, reg: dict, max_lines: int = 220) -> str:
    """Graph-RAG for the edit: source of the region's callees (self./super()/module calls included), a few callers,
    and existing test functions that call it, retrieved from an AST call graph (scripts/paper/audit_graphs.Repo)."""
    sys.path.insert(0, str(ROOT / "scripts" / "paper"))
    from audit_graphs import Repo  # noqa: E402
    files = {}
    with tarfile.open(tgz, "r|gz") as tf:
        for m in tf:
            n = m.name[2:] if m.name.startswith("./") else m.name
            if m.isfile() and n.endswith(".py") and not n.startswith(".git/") and not locate.SKIP_RE.search(n):
                files[n] = tf.extractfile(m).read().decode("utf-8", "replace")
    repo = Repo(files)
    end = lambda d: getattr(d.node, "end_lineno", d.lineno)  # noqa: E731
    inside = {id(d) for d in repo.defs if d.fi.path == reg["path"] and d.lineno >= reg["start"] and end(d) <= reg["end"]}
    if not inside:  # region smaller than a def: the innermost def containing it
        cont = [d for d in repo.defs if d.fi.path == reg["path"] and d.lineno <= reg["start"] and end(d) >= reg["end"]]
        if cont:
            inside = {id(min(cont, key=lambda d: end(d) - d.lineno))}
    rank = {"b_self": 0, "e_super": 0, "d_classattr": 1, "a_bare": 2, "c_module": 2}
    callees, callers, tests = [], [], []
    for a, b, cat, _ in repo.edges:
        if id(a) in inside and id(b) not in inside and not b.fi.is_test:
            callees.append((rank.get(cat, 3), b))
        elif id(b) in inside and id(a) not in inside:
            (tests if a.fi.is_test else callers).append((0, a))
    def uniq(xs, k):
        seen, out = set(), []
        for _, d in sorted(xs, key=lambda t: t[0]):
            key = (d.fi.path, d.lineno)
            if key not in seen:
                seen.add(key); out.append(d)
            if len(out) == k:
                break
        return out
    parts, budget = [], max_lines
    for title, ds, cap in (("called by the region", uniq(callees, 6), 30), ("existing test that calls it", uniq(tests, 2), 30),
                           ("caller of the region", uniq(callers, 3), 20)):
        for d in ds:
            lines = d.fi.lines[d.lineno - 1: end(d)]
            if d.kind == "class":  # header + method signatures, not the docstring
                lines = [lines[0]] + [d.fi.lines[c.lineno - 1] for c in sorted(d.children.values(), key=lambda c: c.lineno)
                                      if c.lineno - 1 < len(d.fi.lines)]
            if len(lines) > cap:
                lines = lines[:cap] + ["    ..."]
            if budget - len(lines) < 0:
                break
            budget -= len(lines)
            parts.append(f"# {title}: {d.fi.path}:{d.lineno} {d.qual}\n" + "\n".join(lines))
    return "\n\n".join(parts)


def chat(base_url, model, system, user, n, max_tokens, temperature):
    c, u, _ = chat_full(base_url, model, system, user, n, max_tokens, temperature)
    return c, u


def chat_messages(base_url, model, messages, n, max_tokens, temperature):
    body = {"model": model, "messages": messages, "n": n, "max_tokens": max_tokens, "temperature": temperature,
            "top_p": 0.95, "top_k": 64}
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("OPENAI_API_KEY", "x")})
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    return [c["message"].get("content") or "" for c in d["choices"]]


PASS_TEST_SYS = ("You are an expert Python developer. Write a minimal pytest test file that reproduces the scenario in the "
                 "GitHub issue and PASSES on the CURRENT code by asserting the current (buggy) behaviour exactly as the code "
                 "behaves now. Import the REAL code under test from its package (import path given) and call it; never mock, "
                 "copy or re-implement it. No network, no new dependencies. Answer with ONE ```python code block.")
FLIP_MSG = ("Now change ONLY the assertion(s) so the test checks the CORRECT behaviour the issue asks for: it must fail on "
            "the current code and pass once the issue is fixed. Keep everything else identical. Answer with the full test "
            "file in ONE ```python code block.")
HYP_SYS = ("You are an expert Python developer diagnosing a GitHub issue. List {k} DISTINCT, specific root-cause hypotheses "
           "for why the shown code region produces the issue. Each hypothesis is one line, names the exact condition, "
           "branch or expression to change and how. Number them 1..{k}. No code.")


def test_template(files, reg) -> str:
    """One existing test function that mentions a definition in the region, as a style/import template (<= 40 lines)."""
    names = set(re.findall(r"^\s*(?:async\s+)?def\s+(\w+)|^\s*class\s+(\w+)", reg["code"], re.M))
    names = {x for t in names for x in t if x and not x.startswith("_")}
    for p, src in sorted(files.items()):
        if not locate.TEST_RE.search(p):
            continue
        for m in re.finditer(r"^def (test_\w+)\(.*?(?=^def |\Z)", src, re.M | re.S):
            if any(re.search(rf"\b{re.escape(n)}\b", m.group(0)) for n in names):
                imports = "\n".join(l for l in src.splitlines() if re.match(r"(from \S+ import|import )", l))[:800]
                body = "\n".join(m.group(0).splitlines()[:40])
                return f"# {p}\n{imports}\n\n{body}"
    return ""


def gen_v6(row, a):
    """v6 candidates for one task: hypothesis-conditioned edits + plain thinking edits + AssertFlip tests."""
    iid = row["instance_id"]
    out = Path(a.out) / "gen" / f"{iid}.json"
    if out.exists():
        return iid, "cached"
    files = read_files(Path(a.snapshots) / f"{iid}.tgz")
    ap_ = agent_patch(Path(a.agent_runs), iid) if a.agent_runs else ""
    reg, src = region_from_patch(ap_, files), "agent"
    if reg is None:
        reg, src = region_from_bm25(row["problem_statement"], files), "bm25"
    if reg is None:
        out.write_text(json.dumps({"instance_id": iid, "error": "no region"})); return iid, "no region"
    issue = row["problem_statement"][:6000]
    region_txt = f"Region, {reg['path']} lines {reg['start']}-{reg['end']}:\n```python\n{reg['code']}\n```\n"
    th = "<|think|>"
    t0 = time.time()
    hyp_raw = chat(a.base_url, a.model, th + HYP_SYS.format(k=a.k_hyp), f"Issue:\n{issue}\n\n{region_txt}", 1, a.max_tokens, a.temperature)[0][0]
    hyps = [h.strip() for h in re.findall(r"^\s*\d+[.)]\s*(.+)$", hyp_raw, re.M)][: a.k_hyp]
    edits_hyp = []
    base_user = f"Issue:\n{issue}\n\n{region_txt}"
    for h in hyps:
        e, _ = chat(a.base_url, a.model, th + EDIT_SYS, base_user + f"\nRoot cause to fix (hypothesis): {h}\nGive the SEARCH/REPLACE edit(s) that fix the issue.", a.n_per_hyp, a.max_tokens, a.temperature)
        edits_hyp += e
    plain, _ = chat(a.base_url, a.model, th + EDIT_SYS, base_user + "\nGive the SEARCH/REPLACE edit(s) that fix the issue.", a.n_plain, a.max_tokens, a.temperature) if a.n_plain else ([], {})
    tmpl = test_template(files, reg)
    tuser = (f"Issue:\n{issue}\n\nRelevant code in {reg['path']} (import path: `{module_of(reg['path'])}`):\n```python\n{reg['code']}\n```\n"
             + (f"An existing test in this repository, for style and imports:\n```python\n{tmpl}\n```\n" if tmpl else "")
             + "Write the test file.")
    pre = chat(a.base_url, a.model, th + PASS_TEST_SYS, tuser, a.m_flip, a.max_tokens, a.temperature)[0] if a.m_flip else []
    flipped = []
    for t in pre:
        msgs = [{"role": "system", "content": th + PASS_TEST_SYS}, {"role": "user", "content": tuser},
                {"role": "assistant", "content": t}, {"role": "user", "content": FLIP_MSG}]
        flipped += chat_messages(a.base_url, a.model, msgs, 1, a.max_tokens, a.temperature)
    rec = {"instance_id": iid, "region": reg, "region_source": src, "agent_patch": ap_, "hypotheses": hyps, "hyp_raw": hyp_raw,
           "edits_hyp": edits_hyp, "edits_v6": plain, "tests_v6": flipped, "tests_v6_pre": pre, "test_template": bool(tmpl),
           "secs": round(time.time() - t0, 1), "model": a.model, "version": 6}
    out.write_text(json.dumps(rec))
    return iid, f"{len(hyps)} hyps, {len(edits_hyp)}+{len(plain)} edits, {len(flipped)} tests, {rec['secs']}s"


FILE_SYS = ("You are an expert Python developer fixing a GitHub issue. You see the file to change (or the relevant parts of it) "
            "and, when available, what actually happens when the issue's example is run on the current code. Find the root "
            "cause and make the smallest correct change; the fix may need more than one place in this file (e.g. an import "
            "and a function). Reply with one or more SEARCH/REPLACE edits and nothing else, in exactly this format:\n"
            "<<<<<<< SEARCH\n<lines copied exactly from the file>\n=======\n<replacement lines>\n>>>>>>> REPLACE\n"
            "Each SEARCH block must copy contiguous lines of the file verbatim, including indentation, and be unique.")


def file_view(text: str, reg: dict, max_full: int = 400) -> str:
    lines = src_lines(text)
    if len(lines) <= max_full:
        return text
    head = "\n".join(l for l in lines[:120] if re.match(r"(from \S+ import|import |\S+ = )", l))
    sigs = "\n".join(f"{i + 1}: {l.strip()}" for i, l in enumerate(lines) if re.match(r"\s*(async\s+)?def |\s*class ", l))
    lo, hi = max(0, reg["start"] - 80), min(len(lines), reg["end"] + 80)
    return (f"# imports / module constants\n{head}\n\n# definitions in this file (line: signature)\n{sigs}\n\n"
            f"# lines {lo + 1}-{hi}\n" + "\n".join(lines[lo:hi]))


def gen_v7(row, a):
    """v7: execution-grounded, file-level edits (thinking): issue + observed behaviour of the issue's own example + file view."""
    iid = row["instance_id"]
    out = Path(a.out) / "gen" / f"{iid}.json"
    if out.exists():
        return iid, "cached"
    files = read_files(Path(a.snapshots) / f"{iid}.tgz")
    ap_ = agent_patch(Path(a.agent_runs), iid) if a.agent_runs else ""
    reg, src = region_from_patch(ap_, files), "agent"
    if reg is None:
        reg, src = region_from_bm25(row["problem_statement"], files), "bm25"
    if reg is None:
        out.write_text(json.dumps({"instance_id": iid, "error": "no region"})); return iid, "no region"
    obs = ""
    op = Path(a.repro_dir) / f"{iid}.json" if a.repro_dir else None
    if op and op.exists():
        o = json.loads(op.read_text())
        for r_ in o.get("runs", [])[:2]:
            obs += f"Running this example from the issue on the CURRENT code:\n```python\n{r_['snippet'][:1200]}\n```\nprints (exit code {r_['exit']}):\n```\n{r_['output'][-1200:]}\n```\n"
    text = files[reg["path"]]
    user = (f"Issue:\n{row['problem_statement'][:6000]}\n\n" + (obs + "\n" if obs else "")
            + f"File {reg['path']} (the agent's attention is on lines {reg['start']}-{reg['end']}):\n```python\n{file_view(text, reg)}\n```\n"
            + "Give the SEARCH/REPLACE edit(s) that fix the issue.")
    t0 = time.time()
    edits, _ = chat(a.base_url, a.model, "<|think|>" + FILE_SYS, user, a.n, a.max_tokens, a.temperature)
    rec = {"instance_id": iid, "region": reg, "region_source": src, "agent_patch": ap_, "edits_file": edits, "file_path": reg["path"],
           "repro_obs_used": bool(obs), "secs": round(time.time() - t0, 1), "model": a.model, "version": 7}
    out.write_text(json.dumps(rec))
    return iid, f"{len(edits)} file-level edits, obs={bool(obs)}, {rec['secs']}s"


def cmd_gen_v7(a):
    (Path(a.out) / "gen").mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(a.tasks)]
    if a.ids:
        keep = set(open(a.ids).read().split()); rows = [r for r in rows if r["instance_id"] in keep]
    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        for iid, msg in ex.map(lambda r: gen_v7(r, a), rows):
            print(iid, msg, flush=True)


def cmd_gen_v6(a):
    (Path(a.out) / "gen").mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(a.tasks)]
    if a.ids:
        keep = set(open(a.ids).read().split()); rows = [r for r in rows if r["instance_id"] in keep]
    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        for iid, msg in ex.map(lambda r: gen_v6(r, a), rows):
            print(iid, msg, flush=True)


def agent_patch(agent_runs: Path, iid: str) -> str:
    for p in sorted(glob.glob(str(agent_runs / "*" / "patches" / f"{iid}.patch"))):
        return open(p).read()
    return ""


def gen_one(row, a):
    iid = row["instance_id"]
    out = Path(a.out) / "gen" / f"{iid}.json"
    if out.exists():
        return iid, "cached"
    files = read_files(Path(a.snapshots) / f"{iid}.tgz")
    ap_ = agent_patch(Path(a.agent_runs), iid) if a.agent_runs else ""
    src = "gold" if a.loc == "gold" else "agent"
    reg = region_from_patch(row["patch"] if a.loc == "gold" else ap_, files)
    if reg is None:
        reg, src = region_from_bm25(row["problem_statement"], files), "bm25"
    if reg is None:
        out.write_text(json.dumps({"instance_id": iid, "error": "no region"})); return iid, "no region"
    flines = src_lines(files[reg["path"]])
    head = "\n".join(l for l in flines[: min(len(flines), reg["start"] - 1)]
                     if re.match(r"(from \S+ import|import )", l))[:3000]  # names in scope
    encl = next((flines[i] for i in range(reg["start"] - 2, -1, -1)
                 if re.match(r"class \w", flines[i]) and not flines[i].startswith(" ")), "") if reg["code"].startswith((" ", "\t")) else ""
    ctx = (f"Imports at the top of {reg['path']}:\n```python\n{head}\n```\n" if head else "") + \
          (f"The region is inside: `{encl.strip()}`\n" if encl else "")
    gctx = graph_context(Path(a.snapshots) / f"{iid}.tgz", reg) if getattr(a, "context", "none") == "graph" else ""
    if gctx:
        ctx += f"Related code retrieved from the repository's call graph:\n```python\n{gctx}\n```\n"
    user_e = (f"Issue:\n{row['problem_statement'][:6000]}\n\n{ctx}Region to rewrite, {reg['path']} lines "
              f"{reg['start']}-{reg['end']}:\n```python\n{reg['code']}\n```\nGive the SEARCH/REPLACE edit(s) that fix the issue.")
    user_t = (f"Issue:\n{row['problem_statement'][:6000]}\n\nRelevant code in {reg['path']} (import path: "
              f"`{module_of(reg['path'])}`):\n```python\n{reg['code']}\n```\nWrite the reproduction test file.")
    t0 = time.time()
    th = "<|think|>" if a.think else ""  # Gemma 4: thinking is switched on by this token at the start of the system prompt
    edits, ue, rs = chat_full(a.base_url, a.model, th + EDIT_SYS, user_e, a.n, a.max_tokens, a.temperature)
    edits_reasoning = rs if getattr(a, "keep_reasoning", False) else []
    tests, ut = chat(a.base_url, getattr(a, "test_model", None) or a.model, th + TEST_SYS, user_t, a.m, a.max_tokens, a.temperature) if a.m else ([], {})
    rec = {"instance_id": iid, "region": reg, "region_source": src, "agent_patch": ap_, "edits_raw": edits,
           "tests_raw": tests, "usage": {"edit": ue, "test": ut}, "secs": round(time.time() - t0, 1), "model": a.model, "think": bool(a.think), "n": a.n, "m": a.m,
           "context": getattr(a, "context", "none"), "graph_context_lines": gctx.count("\n") + 1 if gctx else 0,
           "system_edit": th + EDIT_SYS, "prompt_edit": user_e, "edits_reasoning": edits_reasoning}
    out.write_text(json.dumps(rec))
    return iid, f"{src} {len(edits)} edits {len(tests)} tests {rec['secs']}s"


def cmd_generate(a):
    (Path(a.out) / "gen").mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(a.tasks)]
    if a.ids:
        keep = set(open(a.ids).read().split()); rows = [r for r in rows if r["instance_id"] in keep]
    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        for iid, msg in ex.map(lambda r: gen_one(r, a), rows):
            print(iid, msg, flush=True)


# -------------------------------------------------------------------------------------------------------- select
async def run(docker, cid, cmd, timeout=180):
    from swegemma.sandbox import sandbox_exec
    r = await sandbox_exec(docker, cid, cmd, timeout=timeout)
    return getattr(r, "exit_code", 1), (getattr(r, "stdout", "") or "") + (getattr(r, "stderr", "") or "")


def fingerprint(out: str) -> str:
    """Behavioural signature of one pytest run: PASS, or exception type + normalised first assertion/error line."""
    if "passed" in out and "failed" not in out and " error" not in out:
        return "PASS"
    m = re.search(r"^E\s+(\w+(?:Error|Exception|Exit|Warning)?)[: ]?(.{0,120})", out, re.M)
    if not m:
        m2 = re.search(r"(\w+Error|\w+Exception)", out)
        return "FAIL:" + (m2.group(1) if m2 else "?")
    msg = re.sub(r"0x[0-9a-f]+|\d+(\.\d+)?|'[^']{40,}'", "#", m.group(2))
    return f"FAIL:{m.group(1)}:{msg.strip()}"


def test_outcomes(out: str) -> dict[str, bool]:
    """Per-test-function outcomes from `pytest -rA` output."""
    res = {}
    for st, tid in re.findall(r"^(PASSED|FAILED|ERROR) (\S+)", out, re.M):
        res[tid] = st == "PASSED"
    return res


def related_tests(files: dict[str, str], path: str) -> list[str]:
    mod = module_of(path)
    leaf = mod.split(".")[-1]
    hits = [p for p, s in files.items() if locate.TEST_RE.search(p) and re.search(r"(^|/)test_[^/]*\.py$|_test\.py$", p) and (mod in s or re.search(rf"\b{re.escape(leaf)}\b", s))]
    hits.sort(key=lambda p: (leaf not in p, len(p)))
    return hits[:3]


def parse_repro(out: str, n: int) -> list[tuple[bool, str, str]]:
    """Per repro file test_ers_{j}.py (one batched pytest run): (all its tests PASSED, behavioural signature, error excerpt).
    A file with no summary line (not collected, run killed) counts as failed."""
    res_ = []
    for j in range(n):
        f = f"test_ers_{j}.py"
        st = re.findall(rf"^(PASSED|FAILED|ERROR) \S*/{re.escape(f)}(?:::\S*)?\b", out, re.M)
        errs = [l for l in out.splitlines() if re.search(rf"(^|/){re.escape(f)}\b", l) and
                ("Error" in l or "assert" in l or "Exception" in l)]
        ok = bool(st) and all(x == "PASSED" for x in st)
        sig = "PASS" if ok else ("FAIL:" + re.sub(r"0x[0-9a-f]+|\d+(\.\d+)?", "#", errs[0].split(f, 1)[-1][:160]) if errs else "FAIL:?")
        res_.append((ok, sig, "\n".join(errs[:6])[-1200:]))
    return res_


def pytest_counts(out: str) -> tuple[int, int]:
    """(passed, failed + errors) from pytest's final summary line ("3 passed, 1 failed, 2 errors in 0.4s")."""
    summ = [l for l in out.splitlines() if re.search(r"\b\d+ (passed|failed|errors?|skipped|deselected|xfailed|xpassed)\b", l)
            and re.search(r" in [\d.]+s", l) and not re.match(r"(PASSED|FAILED|ERROR) ", l)]
    if not summ:
        return 0, 0
    last = summ[-1]
    p = sum(int(x) for x in re.findall(r"(\d+) passed", last))
    f = sum(int(x) for x in re.findall(r"(\d+) (?:failed|errors?)\b", last))
    return p, f


AGENT_TESTFILES: dict[str, list[str]] = {}
GRADE_ONLY = False
# 2: repro tests run with --continue-on-collection-errors (v1 batched runs lost all signal when one file failed to import)
# 3: related-test gate counts collection errors + per-test p2p; no output truncation; line-anchored SEARCH, indent
#    rebasing from SEARCH, EOF-newline-safe patches (candidate patches can change -> regraded where they do)
SEL_VERSION = 3
EDIT_KEYS = ("edits_raw", "edits_raw2", "refine_raw", "edits_think", "edits_hyp", "edits_v6", "edits_file")


def gen_candidates(gen, reg, src):
    """(label, patch, new_region) for the agent patch, first-round edits (ers*), extra edits (m*), revisions (r*)."""
    cands = []
    if gen.get("agent_patch", "").strip():
        cands.append(("agent", gen["agent_patch"], None))
    seen_patch = {c[1] for c in cands}
    for cfg, patch in sorted((gen.get("agent_patches") or {}).items()):  # other agent configurations (v4 pool)
        if patch.strip() and patch not in seen_patch:
            seen_patch.add(patch); cands.append((f"a_{cfg}", patch, None))
    usable = 0
    fpath = gen.get("file_path") or reg["path"]
    for k, raw in enumerate(gen.get("edits_file", [])):  # v7: SEARCH/REPLACE anywhere in the file
        ed = parse_edits(raw)
        new_file = apply_edits(src, ed) if ed and fpath == reg["path"] else None
        if new_file is not None and new_file != src:
            usable += 1
            p = make_patch(reg["path"], src, 1, len(src_lines(src)), new_file)
            if p:
                cands.append((f"f{k}", p, new_file))  # third field: the whole new FILE for f* (region text for others)
    for key, pre in (("edits_raw", "ers"), ("edits_raw2", "m"), ("refine_raw", "r"), ("edits_think", "t"), ("edits_hyp", "h"), ("edits_v6", "p")):
        for k, raw in enumerate(gen.get(key, [])):
            new = candidate_region(raw, reg["code"])
            if new is not None and new != reg["code"]:
                usable += 1
                p = make_patch(reg["path"], src, reg["start"], reg["end"], new)
                if p:
                    cands.append((f"{pre}{k}", p, new))
    return cands, usable


async def select_one(row, gen, cfg, sem, prior=None):
    from swegemma.harness.container_setup import extract_snapshot, setup_container_wheels, setup_container_workspace
    from swegemma.harness.verification import verify_task
    from swegemma.models import Task
    from swegemma.sandbox import ContainerConfig, ContainerManager, sandbox_start, sandbox_stop
    import hashlib
    iid = row["instance_id"]
    snap = cfg.snapshots_dir / f"{iid}.tgz"
    reg = gen["region"]
    src = read_files(snap, want={reg["path"]})[reg["path"]]
    cands, usable = gen_candidates(gen, reg, src)
    tests = [t for t in (extract_code(x) for x in gen.get("tests_raw", []) + gen.get("tests_raw2", []) + gen.get("tests_think", []) + gen.get("tests_v6", [])) if t]
    allfiles = read_files(snap)
    rel = [f for f in AGENT_TESTFILES.get(iid, []) if f in allfiles] + related_tests(allfiles, reg["path"])
    rel = list(dict.fromkeys(rel))[:5]
    res = {"instance_id": iid, "region_source": gen["region_source"], "n_cands": len(cands), "n_tests": len(tests),
           "edits_usable": usable, "edits_total": sum(len(gen.get(k, [])) for k in EDIT_KEYS),
           "related_tests": rel, "agent_testfiles": AGENT_TESTFILES.get(iid, []), "cands": []}
    if not GRADE_ONLY:  # grade-only records carry no sandbox signals: never mark them as current selections
        res["sel_version"] = SEL_VERSION
    if GRADE_ONLY:  # training-data grading: only the unmodified grader's verdict per candidate (no sandbox signals)
        task = Task(**{k: row[k] for k in ("instance_id", "repo", "base_commit", "problem_statement", "patch", "test_patch")},
                    hints_text="", created_at=row.get("created_at", ""))
        async with sem:
            for label, patch, _ in cands:
                c = {"label": label, "patch_sha": hashlib.sha1(patch.encode()).hexdigest(), "applies": True}
                vdocker = ContainerManager(ContainerConfig(image="swebench-sandbox:latest", network_mode="none"))
                r = await verify_task(vdocker, cfg, task, snap, agent_patch=patch, start_time=time.perf_counter())
                c["resolved"] = bool(r.resolved); res["cands"].append(c)
        return res
    # reuse only real grader verdicts (a candidate that did not apply was set resolved=False without grading)
    prior_grades = {c.get("patch_sha"): c.get("resolved") for c in (prior or {}).get("cands", [])
                    if c.get("patch_sha") and (c.get("applies") or GRADE_ONLY or "applies" not in c)}
    # v2 results predate patch hashes: same gen + same parser => same labels and patches for agent/ers* candidates
    prior_by_label = {c["label"]: c.get("resolved") for c in (prior or {}).get("cands", [])
                      if not c.get("patch_sha") and (c["label"] == "agent" or c["label"].startswith("ers"))}
    async with sem:
        docker = ContainerManager(ContainerConfig(image="swebench-sandbox:latest", network_mode="none"))
        cid = await sandbox_start(docker)
        try:
            await asyncio.to_thread(setup_container_wheels, docker, cid, cfg)
            await asyncio.to_thread(extract_snapshot, docker, cid, snap)
            await asyncio.to_thread(setup_container_workspace, docker, cid, row["repo"], config=cfg)
            for j, t in enumerate(tests):  # repro tests live outside tests/ so they never collide with hidden ones
                with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
                    f.write(t); hp = f.name
                await asyncio.to_thread(docker.copy_to, cid, Path(hp), "/tmp/")
                await run(docker, cid, f"mkdir -p /tmp/ers && mv /tmp/{Path(hp).name} /tmp/ers/test_ers_{j}.py")
            async def repro_all():
                """All repro test files in ONE pytest run; per-file (passed, fingerprint, output excerpt)."""
                if not tests:
                    return []
                # --continue-on-collection-errors: without it ONE uncollectable model-written file (bad import/syntax)
                # interrupts the whole run and every file reads as failed (wiped the signal on 98/100 tasks at 32 tests)
                _, out = await run(docker, cid, "cd /workspace && PYTHONDONTWRITEBYTECODE=1 timeout 300 python -m pytest -q -rpfE --tb=line -p no:cacheprovider "
                                   "--continue-on-collection-errors --timeout=20 /tmp/ers/ 2>&1 | tail -4000", 330)
                return parse_repro(out, len(tests))
            base = await repro_all()
            res["base_repro_pass"] = [b[0] for b in base]
            res["base_repro_sig"] = [b[1] for b in base]
            res["base_repro_assert"] = [("AssertionError" in b[1] or "assert " in b[1]) and not b[0] for b in base]
            # -rpfE: one PASSED/FAILED/ERROR line per test without the captured-output sections of -rA; no short tail (the
            # summary lists passes first, so truncation silently dropped base-passing tests); collection errors must count
            # as failures (an import-breaking candidate used to read as "0 failed" and pass the gate)
            rel_cmd = ("cd /workspace && PYTHONDONTWRITEBYTECODE=1 timeout 150 python -m pytest -q -rpfE -p no:cacheprovider --continue-on-collection-errors "
                       + " ".join(rel) + " 2>&1 | grep -E '^(PASSED|FAILED|ERROR) |[0-9]+ (passed|failed|errors?)' | tail -20000") if rel else None
            if rel_cmd:
                _, bo = await run(docker, cid, rel_cmd, 200)
                res["base_related"] = pytest_counts(bo)
                res["base_related_tests"] = test_outcomes(bo)
            else:
                res["base_related"] = (0, 0)
            # identical-behaviour clusters on the normalised resulting FILE, so region and file-level edits are comparable
            ckeys = [None if new is None else norm(new if label.startswith("f") else
                     "\n".join(src_lines(src)[: reg["start"] - 1] + src_lines(new) + src_lines(src)[reg["end"]:]))
                     for label, _, new in cands]
            for ci, (label, patch, new) in enumerate(cands):
                c = {"label": label, "patch_sha": hashlib.sha1(patch.encode()).hexdigest(),
                     "patch_len": sum(1 for l in patch.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---")))}
                with tempfile.NamedTemporaryFile("w", suffix=".patch", delete=False) as f:
                    f.write(patch if patch.endswith("\n") else patch + "\n"); hp = f.name
                await asyncio.to_thread(docker.copy_to, cid, Path(hp), "/tmp/")
                code, out = await run(docker, cid, f"cd /workspace && git apply --whitespace=nowarn /tmp/{Path(hp).name} 2>&1")
                c["applies"] = code == 0
                if c["applies"]:
                    code, out = await run(docker, cid, f"cd /workspace && python -c \"import sys; compile(open(sys.argv[1], 'rb').read(), sys.argv[1], 'exec')\" {reg['path']} 2>&1")
                    c["compiles"] = code == 0
                    vec, tail, sig = [], "", []
                    for j, (ok, sg, o) in enumerate(await repro_all()):
                        vec.append(ok); sig.append(sg)
                        if not ok and not res["base_repro_pass"][j] and not tail:
                            tail = f"Reproduction test {j} still fails:\n{o}"
                    c["repro_vec"] = vec
                    c["repro_sig"] = sig
                    c["repro_flips"] = sum(v and not b for v, b in zip(vec, res["base_repro_pass"]))
                    if rel_cmd:
                        _, ro = await run(docker, cid, rel_cmd, 200)
                        c["related"] = pytest_counts(ro)
                        to = test_outcomes(ro); bt = res.get("base_related_tests", {})
                        c["p2p"] = [sum(1 for t, v in bt.items() if v and to.get(t, False)), sum(1 for v in bt.values() if v)]
                        if c["related"][1] > res["base_related"][1]:
                            tail = f"Existing tests now fail ({' '.join(rel)}):\n{ro[-1200:]}\n" + tail
                    else:
                        c["related"] = (0, 0)
                    c["fail_tail"] = tail[-2000:]
                # reset; also drop the edited module's bytecode so the next candidate can never run this one's .pyc
                # (pyc validity is mtime-in-seconds + size; same-length one-character edits written within a second collide)
                pyc = f"{Path(reg['path']).parent}/__pycache__/{Path(reg['path']).stem}.*.pyc"
                await run(docker, cid, f"cd /workspace && git checkout -q -- . && git clean -qfd -e '*.pyc' && rm -f {pyc}")
                c["cluster"] = ckeys.count(ckeys[ci]) if ckeys[ci] is not None else 0
                res["cands"].append(c)
        finally:
            await sandbox_stop(docker, cid)
        # grade every candidate with the unmodified grader (hidden tests used here only); reuse earlier grades
        task = Task(**{k: row[k] for k in ("instance_id", "repo", "base_commit", "problem_statement", "patch", "test_patch")},
                    hints_text="", created_at=row.get("created_at", ""))
        for (label, patch, _), c in zip(cands, res["cands"]):
            if not c.get("applies"):
                c["resolved"] = False; continue
            if c["patch_sha"] in prior_grades and prior_grades[c["patch_sha"]] is not None:
                c["resolved"] = prior_grades[c["patch_sha"]]; c["grade_cached"] = True; continue
            if prior_by_label.get(label) is not None:
                c["resolved"] = prior_by_label[label]; c["grade_cached"] = True; continue
            vdocker = ContainerManager(ContainerConfig(image="swebench-sandbox:latest", network_mode="none"))
            r = await verify_task(vdocker, cfg, task, snap, agent_patch=patch, start_time=time.perf_counter())
            c["resolved"] = bool(r.resolved)
    return res


def rel_ok(c, res):
    """Related existing tests: no more failures/errors than on base, and (when per-test outcomes exist) every test that
    passed on base still passes - a candidate that breaks collection of a test file loses those tests' passes."""
    if c.get("related", (0, 0))[1] > res.get("base_related", (0, 0))[1]:
        return False
    p2p = c.get("p2p")
    return not (p2p and p2p[1] and p2p[0] < p2p[1])


def codet_pick(res, pool=None):
    """CodeT-style dual agreement over valid repro tests (fail on base, pass for >=1 candidate), among candidates that
    compile and add no failures to existing related tests. Fallback: agent patch, then largest identical cluster."""
    cs = [c for c in res["cands"] if (pool is None or pool(c)) and c.get("applies") and c.get("compiles") and rel_ok(c, res)]
    if not cs:
        cs = [c for c in res["cands"] if (pool is None or pool(c)) and c.get("applies") and c.get("compiles")]
    if not cs:
        return None
    base = res.get("base_repro_pass", [])
    valid = [j for j in range(len(base)) if not base[j] and any((c.get("repro_vec") or [False] * len(base))[j] for c in cs)]
    if valid:
        groups = {}
        for c in cs:
            key = frozenset(j for j in valid if (c.get("repro_vec") or [False] * len(base))[j])
            groups.setdefault(key, []).append(c)
        best = max(groups.items(), key=lambda kv: (len(kv[0]) * len(kv[1]), len(kv[0])))
        if best[0]:
            g = best[1]
            return (next((c for c in g if c["label"] == "agent"), None) or max(g, key=lambda c: c.get("cluster", 0)))["label"]
    ag = next((c for c in cs if c["label"] == "agent"), None) or next((c for c in cs if c["label"].startswith("a_")), None)
    return (ag or max(cs, key=lambda c: c.get("cluster", 0)))["label"]


def _gated(res):
    cs = [c for c in res["cands"] if c.get("applies") and c.get("compiles") and rel_ok(c, res)]
    return cs or [c for c in res["cands"] if c.get("applies") and c.get("compiles")]


def _diff_len(c):
    return c.get("patch_len", 10 ** 6)


def mbr_scores(res, cs):
    """MBR-Exec: agreement of behavioural fingerprints with the other candidates, over tests whose outcome varies."""
    k = max((len(c.get("repro_sig") or []) for c in cs), default=0)
    var = [j for j in range(k) if len({(c.get("repro_sig") or [""] * k)[j] for c in cs}) > 1]
    sc = {}
    for c in cs:
        s1 = c.get("repro_sig") or [""] * k
        sc[c["label"]] = sum(1 for j in var for d in cs if d is not c and (d.get("repro_sig") or [""] * k)[j] == s1[j])
    return sc


def kimi_score(res, c):
    """Kimi-Dev style: fraction of valid fail-to-pass tests passed + fraction of base-passing related tests still passing."""
    base = res.get("base_repro_pass", [])
    vec = c.get("repro_vec") or [False] * len(base)
    f = [j for j in range(len(base)) if not base[j]]
    fp = sum(vec[j] for j in f) / len(f) if f else 0.0
    p2p = c.get("p2p") or [0, 0]
    return fp + (p2p[0] / p2p[1] if p2p[1] else 1.0)


def choose(res, rule="full"):
    if rule in ("mbr", "kimi", "combo") and res["cands"]:
        cs = _gated(res)
        if not cs:
            return res["cands"][0]["label"]
        if rule == "mbr":
            sc = mbr_scores(res, cs)
            return max(cs, key=lambda c: (sc[c["label"]], c.get("cluster", 0), c["label"] == "agent", -_diff_len(c)))["label"]
        if rule == "kimi":
            return max(cs, key=lambda c: (round(kimi_score(res, c), 6), c.get("cluster", 0), c["label"] == "agent", -_diff_len(c)))["label"]
        # combo: CodeT group score, then MBR agreement, then patch vote (cluster), then shorter diff
        base = res.get("base_repro_pass", [])
        valid = [j for j in range(len(base)) if not base[j] and any((c.get("repro_vec") or [False] * len(base))[j] for c in cs)]
        key_of = lambda c: frozenset(j for j in valid if (c.get("repro_vec") or [False] * len(base))[j])  # noqa: E731
        groups = {}
        for c in cs:
            groups.setdefault(key_of(c), []).append(c)
        gscore = {k: len(k) * len(v) for k, v in groups.items()}
        sc = mbr_scores(res, cs)
        return max(cs, key=lambda c: (gscore[key_of(c)], sc[c["label"]], c.get("cluster", 0), -_diff_len(c)))["label"]
    return choose_old(res, rule)


def choose_old(res, rule="full"):
    """Fixed selection rules (test-time signals only). Returns the chosen candidate's label."""
    if not res["cands"]:
        return None
    if rule == "codet":
        return codet_pick(res)
    if rule == "codet_round1":  # first-round candidates only (agent + ers*), for the v3 ablation
        return codet_pick(res, pool=lambda c: c["label"] == "agent" or c["label"].startswith("ers"))
    def key(c):
        if not c.get("applies") or not c.get("compiles", False):
            return (-1,)
        ok = 1 if rel_ok(c, res) else 0
        parts = {"full": (ok, c.get("repro_flips", 0), c.get("cluster", 0), c["label"] == "agent"),
                 "full_agentfirst": (ok, c.get("repro_flips", 0), c["label"] == "agent", c.get("cluster", 0)),
                 "repro": (c.get("repro_flips", 0), c["label"] == "agent"),
                 "related": (ok, c["label"] == "agent"),
                 "vote": (c.get("cluster", 0), c["label"] == "agent"),
                 "agent": (c["label"] == "agent",)}[rule]
        return (1,) + parts
    return max(res["cands"], key=key)["label"]


async def amain_select(a):
    from adk_submission import ModelRegistry
    from swegemma.config import EvalConfig
    rows = {json.loads(l)["instance_id"]: json.loads(l) for l in open(a.tasks)}
    gens = [json.loads(open(p).read()) for p in sorted(glob.glob(str(Path(a.out) / "gen" / "*.json")))]
    gens = [g for g in gens if "region" in g]
    (Path(a.out) / "sel").mkdir(parents=True, exist_ok=True)
    global GRADE_ONLY
    GRADE_ONLY = a.grade_only
    import zlib
    si, sk = (int(x) for x in a.shard.split("/"))
    gens = [g for g in gens if zlib.crc32(g["instance_id"].encode()) % sk == si]  # BEFORE grouping (was after: no-op)
    by_pool = {}
    for g in gens:
        repo = rows[g["instance_id"]]["repo"].replace("/", "__")
        by_pool.setdefault(repo, []).append(g)
    if a.agent_testfiles and Path(a.agent_testfiles).exists():
        AGENT_TESTFILES.update(json.load(open(a.agent_testfiles)))
    sem = asyncio.Semaphore(a.concurrency)
    for pool, gs in sorted(by_pool.items()):
        pdir = Path(a.pool_root) / pool
        cache = pdir.resolve() / ".sp_cache"; cache.mkdir(exist_ok=True); tempfile.tempdir = str(cache)
        cfg = EvalConfig(tasks_path=pdir / "tasks.jsonl", snapshots_dir=pdir / "snapshots", results_dir=Path(a.out) / "verify",
                         submission_dir=pdir, models=ModelRegistry(), sandbox="docker", verification_timeout_seconds=300,
                         wheels_dir=pdir / "wheels")
        def stale(g):
            sp = Path(a.out) / "sel" / f"{g['instance_id']}.json"
            if not sp.exists():
                return True
            try:
                prev = json.loads(sp.read_text())
            except ValueError:
                return True
            return (prev.get("gen_version") != g.get("version", 1) or a.reselect
                    or (not GRADE_ONLY and prev.get("sel_version", 1) < SEL_VERSION))
        todo = [g for g in gs if stale(g)]
        async def one(g):
            sp = Path(a.out) / "sel" / f"{g['instance_id']}.json"
            try:
                prior = json.loads(sp.read_text()) if sp.exists() else None
            except ValueError:
                prior = None
            try:
                r = await select_one(rows[g["instance_id"]], g, cfg, sem, prior)
            except Exception as e:  # noqa: BLE001
                r = {"instance_id": g["instance_id"], "error": str(e)[:300], "cands": []}
            r["gen_version"] = g.get("version", 1)
            tmp = sp.with_suffix(".tmp"); tmp.write_text(json.dumps(r)); tmp.replace(sp)  # atomic
            print(g["instance_id"], "codet", choose(r, "codet") if r["cands"] else None,
                  "resolved_any", any(c.get("resolved") for c in r["cands"]), flush=True)
        bs = max(1, 2 * a.concurrency)  # batches: starting every task at once exhausted file descriptors on 344 tasks
        for i in range(0, len(todo), bs):
            await asyncio.gather(*(one(g) for g in todo[i:i + bs]))


REFINE_SYS = EDIT_SYS + (" You are also shown a previous attempt and the test output after applying it; the attempt "
                         "is wrong or incomplete. Write corrected edits against the ORIGINAL region.")


def refine_one(row, a):
    iid = row["instance_id"]
    gp = Path(a.out) / "gen" / f"{iid}.json"
    sp = Path(a.out) / "sel" / f"{iid}.json"
    if not gp.exists() or not sp.exists():
        return iid, "missing gen/sel"
    gen, sel = json.loads(gp.read_text()), json.loads(sp.read_text())
    if gen.get("version", 1) >= 2:
        return iid, "cached"
    if "region" not in gen:
        return iid, "no region"
    reg = gen["region"]
    src = read_files(Path(a.snapshots) / f"{iid}.tgz", want={reg["path"]})[reg["path"]]
    cands, _ = gen_candidates(gen, reg, src)
    byl = {c["label"]: c for c in sel.get("cands", [])}
    # revise the best-scoring candidates that still show a failure (test-time signals only)
    ranked = sorted((x for x in cands if byl.get(x[0], {}).get("compiles") and byl[x[0]].get("fail_tail")),
                    key=lambda x: (rel_ok(byl[x[0]], sel), byl[x[0]].get("repro_flips", 0), byl[x[0]].get("cluster", 0)), reverse=True)
    seen, picks = set(), []
    for lab, patch, new in ranked:
        k = norm(new) if new else patch
        if k not in seen:
            seen.add(k); picks.append((lab, patch, byl[lab]["fail_tail"]))
        if len(picks) == a.top:
            break
    th = "<|think|>" if a.think else ""
    head = f"Issue:\n{row['problem_statement'][:6000]}\n\nRegion to fix, {reg['path']} lines {reg['start']}-{reg['end']}:\n```python\n{reg['code']}\n```\n"
    t0 = time.time(); refine_raw, usage = [], {}
    for lab, patch, tail in picks:
        user = head + f"\nPrevious attempt (diff):\n```diff\n{patch[-3000:]}\n```\nTest output after applying it:\n```\n{tail[-1800:]}\n```\nGive corrected SEARCH/REPLACE edit(s) for the original region."
        outs, usage = chat(a.base_url, a.model, th + REFINE_SYS, user, a.k, a.max_tokens, a.temperature)
        refine_raw += outs
    user_e = head + "\nGive the SEARCH/REPLACE edit(s) that fix the issue."
    extra, _ = chat(a.base_url, a.model, th + EDIT_SYS, user_e, a.n2, a.max_tokens, a.temperature) if a.n2 else ([], {})
    user_t = (f"Issue:\n{row['problem_statement'][:6000]}\n\nRelevant code in {reg['path']} (import path: "
              f"`{module_of(reg['path'])}`):\n```python\n{reg['code']}\n```\nWrite the reproduction test file.")
    tests2, _ = chat(a.base_url, a.model, th + TEST_SYS, user_t, a.m2, a.max_tokens, a.temperature) if a.m2 else ([], {})
    gen.update({"refine_raw": refine_raw, "refine_from": [p[0] for p in picks], "edits_raw2": extra, "tests_raw2": tests2,
                "version": 2, "secs_refine": round(time.time() - t0, 1)})
    gp.write_text(json.dumps(gen))
    return iid, f"refined {len(picks)} -> {len(refine_raw)} + {len(extra)} edits, {len(tests2)} tests, {gen['secs_refine']}s"


def cmd_refine(a):
    rows = [json.loads(l) for l in open(a.tasks)]
    if a.ids:
        keep = set(open(a.ids).read().split()); rows = [r for r in rows if r["instance_id"] in keep]
    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        for iid, msg in ex.map(lambda r: refine_one(r, a), rows):
            print(iid, msg, flush=True)


def cmd_report(a):
    sels = [json.loads(open(p).read()) for p in sorted(glob.glob(str(Path(a.out) / "sel" / "*.json")))]
    out = {"n": len(sels)}
    for rule in ("agent", "related", "repro", "vote", "full", "full_agentfirst", "codet", "codet_round1", "mbr", "kimi", "combo"):
        out[rule] = sum(next((c.get("resolved", False) for c in s["cands"] if c["label"] == choose(s, rule)), False) for s in sels)
    out["oracle_any"] = sum(any(c.get("resolved") for c in s["cands"]) for s in sels)
    out["oracle_ers_only"] = sum(any(c.get("resolved") for c in s["cands"] if c["label"] != "agent") for s in sels)
    out["errors"] = sum(1 for s in sels if s.get("error"))
    out["sel_versions"] = dict(Counter(str(s.get("sel_version")) for s in sels))
    print(json.dumps(out, indent=1))
    (Path(a.out) / "report.json").write_text(json.dumps(out, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("generate")
    g.add_argument("--tasks", required=True); g.add_argument("--snapshots", required=True); g.add_argument("--out", required=True)
    g.add_argument("--ids"); g.add_argument("--agent-runs"); g.add_argument("--loc", choices=["agent", "gold"], default="agent")
    g.add_argument("--base-url", default="http://127.0.0.1:8000/v1"); g.add_argument("--model", required=True)
    g.add_argument("--n", type=int, default=8); g.add_argument("--m", type=int, default=4)
    g.add_argument("--max-tokens", type=int, default=4096); g.add_argument("--temperature", type=float, default=1.0)
    g.add_argument("--concurrency", type=int, default=4); g.add_argument("--think", action="store_true")
    g.add_argument("--context", choices=["none", "graph"], default="none")
    g.add_argument("--keep-reasoning", action="store_true", help="store the thinking text of each edit (self-distillation)")
    g.add_argument("--test-model", help="model for reproduction tests (default: --model); lets an edit adapter be isolated")
    s = sp.add_parser("select")
    s.add_argument("--tasks", required=True); s.add_argument("--pool-root", default=str(ROOT / "tasks" / "pools"))
    s.add_argument("--out", required=True); s.add_argument("--concurrency", type=int, default=4)
    s.add_argument("--agent-testfiles"); s.add_argument("--reselect", action="store_true")
    s.add_argument("--grade-only", action="store_true"); s.add_argument("--shard", default="0/1", help="i/k: tasks with crc32(id) %% k == i")
    v = sp.add_parser("gen6")
    v.add_argument("--tasks", required=True); v.add_argument("--snapshots", required=True); v.add_argument("--out", required=True)
    v.add_argument("--ids"); v.add_argument("--agent-runs"); v.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    v.add_argument("--model", required=True); v.add_argument("--k-hyp", type=int, default=5); v.add_argument("--n-per-hyp", type=int, default=2)
    v.add_argument("--n-plain", type=int, default=6); v.add_argument("--m-flip", type=int, default=16)
    v.add_argument("--max-tokens", type=int, default=8192); v.add_argument("--temperature", type=float, default=1.0)
    v.add_argument("--concurrency", type=int, default=4)
    w = sp.add_parser("gen7")
    w.add_argument("--tasks", required=True); w.add_argument("--snapshots", required=True); w.add_argument("--out", required=True)
    w.add_argument("--ids"); w.add_argument("--agent-runs"); w.add_argument("--repro-dir"); w.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    w.add_argument("--model", required=True); w.add_argument("--n", type=int, default=8)
    w.add_argument("--max-tokens", type=int, default=8192); w.add_argument("--temperature", type=float, default=1.0)
    w.add_argument("--concurrency", type=int, default=4)
    f = sp.add_parser("refine")
    f.add_argument("--tasks", required=True); f.add_argument("--snapshots", required=True); f.add_argument("--out", required=True)
    f.add_argument("--ids"); f.add_argument("--base-url", default="http://127.0.0.1:8000/v1"); f.add_argument("--model", required=True)
    f.add_argument("--top", type=int, default=2); f.add_argument("--k", type=int, default=4)
    f.add_argument("--n2", type=int, default=8); f.add_argument("--m2", type=int, default=4)
    f.add_argument("--max-tokens", type=int, default=4096); f.add_argument("--temperature", type=float, default=1.0)
    f.add_argument("--concurrency", type=int, default=4); f.add_argument("--think", action="store_true")
    r = sp.add_parser("report"); r.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "generate":
        cmd_generate(a)
    elif a.cmd == "gen7":
        cmd_gen_v7(a)
    elif a.cmd == "gen6":
        cmd_gen_v6(a)
    elif a.cmd == "refine":
        cmd_refine(a)
    elif a.cmd == "select":
        asyncio.run(amain_select(a))
    else:
        cmd_report(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
