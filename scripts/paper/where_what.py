#!/usr/bin/env python3
"""Where vs what: for every unresolved agent attempt that produced a patch, did the model edit the right place?
Levels (pre-image lines from scripts/eval_locate.changed_lines; units from tools/locate.index_file on the snapshot):
  wrong file | right file, other definition | right definition (an innermost unit the gold patch also changes).
Also: did the agent run any test before submitting (pytest/python -m pytest/unittest in run_command), from traces.
Usage: python3 -I scripts/paper/where_what.py [--grid runs/paper/grid] [--tasks /tmp/pool_verified.jsonl] [--snaps /tmp/poolsnaps]"""
import argparse, glob, json, re, sys, tarfile
from collections import Counter, defaultdict
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "tools")); sys.path.insert(0, str(R / "scripts"))
import locate  # noqa: E402
from eval_locate import changed_lines  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--grid", default=str(R / "runs/paper/grid"))
ap.add_argument("--tasks", help="verified.jsonl (default: all tasks/pools/*/verified.jsonl)")
ap.add_argument("--snaps", help="snapshot dir (default: tasks/pools/*/snapshots)")
a = ap.parse_args()
gold = {json.loads(l)["instance_id"]: json.loads(l) for f in ([a.tasks] if a.tasks else glob.glob(str(R / "tasks/pools/*/verified.jsonl")))
        for l in open(f)}
SNAPS = {Path(p).stem: Path(p) for p in glob.glob(str(Path(a.snaps) / "*.tgz") if a.snaps else str(R / "tasks/pools/*/snapshots/*.tgz"))}
_cache = {}
def units_for(iid, paths):
    key = (iid, tuple(sorted(paths)))
    if key in _cache: return _cache[key]
    files = {}
    with tarfile.open(SNAPS[iid], "r|gz") as tf:
        for m in tf:
            n = m.name[2:] if m.name.startswith("./") else m.name
            if m.isfile() and n in paths: files[n] = tf.extractfile(m).read().decode("utf-8", "replace")
    us = [u for p, s in files.items() for u in locate.index_file(p, s)]
    _cache[key] = us; return us
def touched_units(patch, units):
    """Innermost definitions a patch changes, per file; module level only when no definition in that file changes."""
    out = set()
    for p, ls in changed_lines(patch).items():
        fu = [u for u in units if u.path == p]
        defs, mod = set(), set()
        for ln in ls:
            inside = [u for u in fu if u.start <= ln <= u.end]
            if inside:
                u = min(inside, key=lambda u: (u.kind == "module", u.end - u.start))
                (mod if u.kind == "module" else defs).add((p, u.qual))
        out |= defs or mod
    return out
def ran_tests(trace_path):
    """True if any run_command the agent issued runs tests or a reproduction script (not the prompt text)."""
    try: d = json.load(open(trace_path))
    except (OSError, ValueError): return None
    cmds = [tc.get("arguments", {}).get("command", "") for st in d.get("steps", []) for tc in (st.get("tool_calls") or [])
            if tc.get("function_name") == "run_command"]
    return any(runs_code(c) for c in cmds)
def runs_code(c):
    """Runs tests (pytest / unittest as a command) or executes code (a .py script, or python -c that does not just
    write files). 'pip install pytest', 'cat pytest.ini' or a python -c file-writer do not count."""
    lead = r"(^|[;&|(]\s*)(\w+=\S*\s+)*(timeout\s+\S+\s+)?"  # pytest must BE the command, not an argument
    if re.search(lead + r"(python[0-9.]*\s+-m\s+)?(pytest|py\.test)(\s|$)", c) or re.search(r"python[0-9.]*\s+-m\s+unittest", c):
        return True
    if re.search(r"python[0-9.]*\s+(?!-m\b)(-u\s+)?\S+\.py\b", c):
        return True
    m = re.search(r"python[0-9.]*\s+-c\s+(.*)", c, re.S)
    return bool(m) and not re.search(r"open\([^)]*['\"][wa]['\"]|\.write\(|write_text\(", m.group(1))
res_all = {}
for d in sorted(Path(a.grid).iterdir()):
    if not d.is_dir() or d.name.startswith(("smoke", "_", "ers")): continue
    rows = {}
    for f in d.glob("*/task_results.jsonl"):
        for l in f.open():
            if l.strip(): x = json.loads(l); rows[x["instance_id"]] = (x, f.parent)
    c = Counter(); tests = Counter()
    for iid, (x, p) in rows.items():
        tp = p / "traces" / f"trace_{iid}.json"
        rt = ran_tests(tp)
        if rt is not None: tests[("resolved" if x["resolved"] else "unresolved", rt)] += 1
        if x["resolved"] or not x["agent_patch_size"]: continue
        pp = p / "patches" / f"{iid}.patch"
        if not pp.exists(): c["patch file missing"] += 1; continue
        ap_ = pp.read_text(); gp = gold[iid]["patch"]
        af = {f for f in changed_lines(ap_) if not locate.TEST_RE.search(f)}; gf = set(changed_lines(gp))
        if not af: c["only tests / new files"] += 1; continue
        if not (af & gf): c["wrong file"] += 1; continue
        us = units_for(iid, af | gf)
        c["right definition" if touched_units(ap_, us) & touched_units(gp, us) else "right file, other definition"] += 1
    n = sum(c.values())
    res_all[d.name] = {"failed_with_patch": n, **c, "right_definition_share": round(c["right definition"] / n, 3) if n else None,
                       "ran_tests": {f"{k[0]}_{'yes' if k[1] else 'no'}": v for k, v in tests.items()}}
(R / "paper/results/where_what.json").write_text(json.dumps(res_all, indent=1))
md = ["# Where vs what: unresolved attempts that produced a patch", "", "| run | failed w/ patch | wrong file | right file, other def | **right definition** | share | ran a test (unresolved) |", "|---|---|---|---|---|---|---|"]
for k, v in res_all.items():
    rt = v["ran_tests"]; ru = rt.get("unresolved_yes", 0); rn = rt.get("unresolved_no", 0)
    md.append(f"| {k} | {v['failed_with_patch']} | {v.get('wrong file', 0)} | {v.get('right file, other definition', 0)} | **{v.get('right definition', 0)}** | {v['right_definition_share']} | {ru}/{ru + rn} |")
(R / "paper/tables/where_what.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
