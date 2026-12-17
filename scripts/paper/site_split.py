#!/usr/bin/env python3
"""Is the single- vs multi-site split an artefact of the one-region edit generator? (paper, Section 7)

ERS's resampled edits rewrite one region, so they cannot write most multi-site fixes. This script splits the written
share (tasks with at least one correct candidate) by the structure of the reference fix, separately for
  - all candidates of the budget pool,
  - the patches of the five agent runs only (free-form patches that can touch any file and any number of places),
  - ERS's resampled edits only (one region),
and splits multi-site tasks into multi-file and single-file multi-block. It also repeats the split on the tasks whose
statement was not flagged by the leak check. Same definitions as budget.py (blocks = changed lines merged when at most
15 lines apart; test files excluded).

Usage: python scripts/paper/site_split.py --root data/results/ers_runs --tasks data/tasks.jsonl \
           --pool100 infra/aws/paper/tasksets/pool100.txt --leak paper/results/leak_check.json [--out paper/results/site_split.json]
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import budget  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("root", "tasks", "pool100", "leak"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--out")
a = ap.parse_args()
tasks = {json.loads(l)["instance_id"]: json.loads(l) for l in open(a.tasks)}
ids = Path(a.pool100).read_text().split()
flag = {i: bool(v) for i, v in json.load(open(a.leak))["flags"].items()}
st = {i: budget.sites(tasks[i]["patch"]) for i in ids}
kind = {i: ("single-site" if st[i][0] == 1 and st[i][1] == 1 else "multi-file" if st[i][0] > 1 else "single-file, several blocks") for i in ids}
SOURCES = {"all candidates": lambda c: True,
           "five agent runs only": lambda c: c["label"] == "agent" or c["label"].startswith("a_"),
           "resampled edits only": lambda c: not (c["label"] == "agent" or c["label"].startswith("a_"))}


def written(S, i, f):
    return any(c.get("resolved") and f(c) for c in S[i]["cands"])


out = {}
for model, run in budget.BUDGET.items():
    S = budget.load(a.root, run)
    out[model] = {"run": run}
    for subset_name, subset in (("all tasks", ids), ("not leak-flagged", [i for i in ids if not flag.get(i)])):
        res = {}
        for src, f in SOURCES.items():
            row = {}
            for grp in ("single-site", "multi-site", "multi-file", "single-file, several blocks"):
                sel = [i for i in subset if (kind[i] == grp if grp != "multi-site" else kind[i] != "single-site")]
                w = sum(written(S, i, f) for i in sel)
                row[grp] = {"tasks": len(sel), "written": w, "pct": round(100 * w / len(sel), 1) if sel else None}
            res[src] = row
        out[model][subset_name] = res
        for src, row in res.items():
            print(f"{model} {subset_name:17s} {src:22s} " + "  ".join(f"{g}: {r['written']}/{r['tasks']} ({r['pct']}%)" for g, r in row.items()))
if a.out:
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
