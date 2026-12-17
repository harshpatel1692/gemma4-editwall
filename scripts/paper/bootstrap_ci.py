#!/usr/bin/env python3
"""95% bootstrap confidence intervals (resampling the 100 test tasks) for the error budget and the single- vs
multi-site written shares (paper, Sections 4 and 7). Same bins and CodeT rule as budget.py.

Usage: python scripts/paper/bootstrap_ci.py --root data/results/ers_runs --tasks data/tasks.jsonl \
           --pool100 infra/aws/paper/tasksets/pool100.txt [--out paper/results/bootstrap_ci.json]
"""
import argparse, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import budget, ers  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--tasks", required=True); ap.add_argument("--pool100", required=True)
ap.add_argument("--n", type=int, default=10000); ap.add_argument("--out")
a = ap.parse_args()
tasks = {json.loads(l)["instance_id"]: json.loads(l) for l in open(a.tasks)}
ids = Path(a.pool100).read_text().split()
single = {i: (lambda s: s[0] == 1 and s[1] == 1)(budget.sites(tasks[i]["patch"])) for i in ids}
CELLS = ("agent", "added_by_selection", "written_not_picked", "never_written")


def ci(xs):
    xs = sorted(xs); return [xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]]


out = {}
for model, run in budget.BUDGET.items():
    S = budget.load(a.root, run)
    cat = {}
    for i in ids:
        ag = budget.solved(S[i], "agent"); pk = budget.solved(S[i], ers.choose(S[i], "codet")); wr = any(c.get("resolved") for c in S[i]["cands"])
        cat[i] = (ag, pk, wr)
    rng = random.Random(20261217)
    draws = {c: [] for c in CELLS}; ss, ms, diff = [], [], []
    for _ in range(a.n):
        smp = [rng.choice(ids) for _ in ids]
        ag = sum(cat[i][0] for i in smp); pk = sum(cat[i][1] for i in smp); wr = sum(cat[i][2] for i in smp)
        for c, v in zip(CELLS, (ag, pk - ag, wr - pk, len(smp) - wr)):
            draws[c].append(v)
        s1 = [i for i in smp if single[i]]; m1 = [i for i in smp if not single[i]]
        a1 = 100 * sum(cat[i][2] for i in s1) / len(s1); b1 = 100 * sum(cat[i][2] for i in m1) / len(m1)
        ss.append(a1); ms.append(b1); diff.append(a1 - b1)
    point = {c: v for c, v in zip(CELLS, (sum(cat[i][0] for i in ids), sum(cat[i][1] - cat[i][0] for i in ids),
                                          sum(cat[i][2] - cat[i][1] for i in ids), sum(1 - cat[i][2] for i in ids)))}
    sp = [i for i in ids if single[i]]; mp = [i for i in ids if not single[i]]
    out[model] = {"run": run, "resamples": a.n,
                  "budget": {c: {"point": point[c], "ci95": ci(draws[c])} for c in CELLS},
                  "written_pct_single_site": {"point": round(100 * sum(cat[i][2] for i in sp) / len(sp), 1), "ci95": [round(x, 1) for x in ci(ss)]},
                  "written_pct_multi_site": {"point": round(100 * sum(cat[i][2] for i in mp) / len(mp), 1), "ci95": [round(x, 1) for x in ci(ms)]},
                  "written_pct_difference": {"ci95": [round(x, 1) for x in ci(diff)]}}
    b = out[model]["budget"]
    print(f"{model}: " + ", ".join(f"{c} {b[c]['point']} [{b[c]['ci95'][0]}, {b[c]['ci95'][1]}]" for c in CELLS)
          + f"; written single {out[model]['written_pct_single_site']} multi {out[model]['written_pct_multi_site']} diff {out[model]['written_pct_difference']}")
if a.out:
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
