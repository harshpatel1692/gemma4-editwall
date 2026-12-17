#!/usr/bin/env python3
"""Per-task failure anatomy for pool100 (E4B by default): best outcome over every attempt we have (all agent configs,
every ERS candidate), the structure of the reference fix, whether ERS's single region can express it, and whether the
hidden tests need names that appear nowhere in the code or the issue. Writes paper/results/failure_anatomy_<m>.json
and paper/tables/failure_anatomy_<m>.md. Usage: python3 -I scripts/paper/failure_anatomy.py [e4b|e2b]"""
import glob, json, re, sys, tarfile
from collections import Counter, defaultdict
from pathlib import Path
R = Path(__file__).resolve().parents[2]; G = R / "runs/paper/grid"
sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R / "tools")); sys.path.insert(0, str(R / "scripts/paper"))
import locate  # noqa: E402
from eval_locate import changed_lines  # noqa: E402
import ers  # noqa: E402
m = sys.argv[1] if len(sys.argv) > 1 else "e4b"
ids = (R / "infra/aws/paper/tasksets/pool100.txt").read_text().split()
rows = {json.loads(l)["instance_id"]: json.loads(l) for f in glob.glob(str(R / "tasks/pools/*/verified.jsonl")) for l in open(f)}
SNAPS = {Path(p).stem: p for p in glob.glob(str(R / "tasks/pools/*/snapshots/*.tgz"))}
# --- best outcome over everything
agent_solved = defaultdict(set)
for d in glob.glob(str(G / f"{m}_*")):
    for f in glob.glob(d + "/*/task_results.jsonl"):
        for l in open(f):
            x = json.loads(l)
            if x["resolved"]: agent_solved[x["instance_id"]].add(Path(d).name)
pool_any, picked = defaultdict(bool), {}
for run in [f"ers_{m}_v4", f"ers_{m}_agent", f"ers_{m}_think", f"ers_{m}_graph", f"ers_{m}_gold", f"ers_{m}_sft", f"ers_{m}_sft2", f"ers_{m}_v6"]:
    for p in glob.glob(str(G / run / "sel/*.json")):
        s = json.load(open(p)); i = s["instance_id"]
        if any(c.get("resolved") for c in s["cands"]): pool_any[i] = True
        if run == f"ers_{m}_v4":
            lab = ers.choose(s, "codet"); picked[i] = next((c.get("resolved", False) for c in s["cands"] if c["label"] == lab), False)
def snapshot_text(iid):
    out = {}
    with tarfile.open(SNAPS[iid], "r|gz") as tf:
        for mm in tf:
            n = mm.name[2:] if mm.name.startswith("./") else mm.name
            if mm.isfile() and n.endswith(".py") and not n.startswith(".git/"):
                out[n] = tf.extractfile(mm).read().decode("utf-8", "replace")
    return out
def hunks(patch):
    hs = []
    for f, ls in changed_lines(patch).items():
        if locate.TEST_RE.search(f): continue
        ls = sorted(ls); grp = []
        for x in ls:
            if grp and x - grp[-1] > 15: hs.append((f, grp)); grp = []
            grp.append(x)
        if grp: hs.append((f, grp))
        if not ls: hs.append((f, []))  # new file
    return hs
res = []
for iid in ids:
    r = rows[iid]; files = snapshot_text(iid)
    src = "\n".join(files.values())
    hs = hunks(r["patch"]); gold_files = sorted({f for f, _ in hs})
    new_files = [f for f in gold_files if f not in files]
    gold_lines = sum(1 for l in r["patch"].splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---")))
    # names the hidden tests use that exist nowhere in the base code or the issue
    t_add = "\n".join(l[1:] for l in r["test_patch"].splitlines() if l.startswith("+") and not l.startswith("+++"))
    used = set(re.findall(r"\.(\w+)\(|\bimport (\w+)|from \S+ import ([\w, ]+)|\b(\w+)\(", t_add))
    names = {x.strip() for t in used for y in t for x in y.split(",") if x.strip()}
    names = {n for n in names if len(n) > 3 and not n.startswith(("test", "assert", "_")) and n not in ("self", "pytest", "raises", "fixture", "mark", "parametrize", "print", "isinstance", "len", "str", "list", "dict", "type", "range", "open")}
    unguessable = sorted(n for n in names if not re.search(rf"\b{re.escape(n)}\b", src) and n not in r["problem_statement"]
                         and re.search(rf"\b{re.escape(n)}\b", r["patch"]))
    # does the agent's ERS region cover every gold hunk?
    g = None
    gp = G / f"ers_{m}_agent" / "gen" / f"{iid}.json"
    if gp.exists(): g = json.load(open(gp))
    covered = None
    if g and "region" in g:
        reg = g["region"]
        covered = all(f == reg["path"] and all(reg["start"] <= x <= reg["end"] for x in ls) and ls for f, ls in hs)
    best = "picked" if picked.get(iid) else ("solved, not picked" if (pool_any.get(iid) or agent_solved.get(iid)) else "never solved")
    res.append({"iid": iid, "repo": r["repo"].split("/")[1], "best": best, "agent_cfgs_solved": sorted(agent_solved.get(iid, [])),
                "gold_files": len(gold_files), "gold_hunks": len(hs), "gold_lines": gold_lines, "new_file": bool(new_files),
                "ers_region_covers_gold": covered, "unguessable_names": unguessable[:5], "issue_words": len(r["problem_statement"].split())})
(R / f"paper/results/failure_anatomy_{m}.json").write_text(json.dumps(res, indent=1))
def frac(sub, key):
    return f"{sum(1 for x in sub if x['best'] != 'never solved')}/{len(sub)}"
cats = [("all tasks", lambda x: True),
        ("single file, single hunk", lambda x: x["gold_files"] == 1 and x["gold_hunks"] == 1 and not x["new_file"]),
        ("single file, 2+ hunks", lambda x: x["gold_files"] == 1 and x["gold_hunks"] > 1 and not x["new_file"]),
        ("2+ files", lambda x: x["gold_files"] > 1),
        ("adds a new file", lambda x: x["new_file"]),
        ("ERS region covers all gold hunks", lambda x: x["ers_region_covers_gold"] is True),
        ("ERS region misses some gold hunk", lambda x: x["ers_region_covers_gold"] is False),
        ("tests need a name absent from code+issue", lambda x: bool(x["unguessable_names"])),
        ("gold <= 10 changed lines", lambda x: x["gold_lines"] <= 10),
        ("gold 11-40 changed lines", lambda x: 10 < x["gold_lines"] <= 40),
        ("gold > 40 changed lines", lambda x: x["gold_lines"] > 40)]
md = [f"# Failure anatomy, {m.upper()} on pool100 (best over all attempts)", "", f"Outcome: {dict(Counter(x['best'] for x in res))}", "",
      "| subset | tasks | ever solved | ever-solved rate |", "|---|---|---|---|"]
for name, f in cats:
    sub = [x for x in res if f(x)]
    if sub:
        k = sum(1 for x in sub if x["best"] != "never solved")
        md.append(f"| {name} | {len(sub)} | {k} | {100 * k / len(sub):.0f}% |")
md += ["", "## Never-solved tasks", "", "| task | files | hunks | lines | region covers gold | unguessable names |", "|---|---|---|---|---|---|"]
for x in sorted(res, key=lambda x: (x["best"] != "never solved", x["repo"])):
    if x["best"] == "never solved":
        md.append(f"| {x['iid']} | {x['gold_files']} | {x['gold_hunks']} | {x['gold_lines']} | {x['ers_region_covers_gold']} | {', '.join(x['unguessable_names'][:3])} |")
(R / f"paper/tables/failure_anatomy_{m}.md").write_text("\n".join(md) + "\n")
print("\n".join(md[:20]))
