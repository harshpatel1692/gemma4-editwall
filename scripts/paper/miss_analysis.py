"""Why does CodeT miss solvable tasks? Classify every task where some candidate resolves but the CodeT pick does not.

Mirrors ers.codet_pick exactly (eligibility, valid tests, dual-agreement groups, tie-breaks) and assigns one cause:
  no_valid_test       no model-written reproduction test fails on base and passes for any eligible candidate
  correct_pass_none   valid tests exist but every correct eligible candidate passes none of them
  gate_removed        every correct candidate was removed by apply/compile/related-test gates
  wrong_group_wins    a group without a correct candidate scores strictly higher (tests x members)
  group_tie           the winning score is shared by several groups; the one chosen has no correct candidate
  within_group        the winning group mixes correct and wrong candidates; the tie-break picked a wrong one
"no useful test signal" in the paper = no_valid_test + correct_pass_none + within_group.

Usage: python3 -I scripts/paper/miss_analysis.py [--runs ers_e2b_v7 ers_e4b_v6] [--root runs/paper/grid]
"""
import argparse
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "paper"))
import ers  # noqa: E402

CAUSES = ("no_valid_test", "correct_pass_none", "gate_removed", "wrong_group_wins", "group_tie", "within_group")


def classify(res):
    """Return (cause, detail) for a record where oracle resolves but the CodeT pick does not; None if not a miss."""
    cands = res["cands"]
    if not any(c.get("resolved") for c in cands):
        return None
    pick = ers.codet_pick(res)
    if next((c.get("resolved", False) for c in cands if c["label"] == pick), False):
        return None
    cs = [c for c in cands if c.get("applies") and c.get("compiles") and ers.rel_ok(c, res)]
    if not cs:
        cs = [c for c in cands if c.get("applies") and c.get("compiles")]
    if not any(c.get("resolved") for c in cs):
        return "gate_removed", "no correct candidate survives the gates"
    base = res.get("base_repro_pass", [])
    vec = lambda c: (c.get("repro_vec") or [False] * len(base))  # noqa: E731
    valid = [j for j in range(len(base)) if not base[j] and any(vec(c)[j] for c in cs)]
    if not valid:
        return "no_valid_test", f"{len(base)} tests, none valid"
    groups = {}
    for c in cs:
        groups.setdefault(frozenset(j for j in valid if vec(c)[j]), []).append(c)
    score = {k: (len(k) * len(v), len(k)) for k, v in groups.items()}
    correct_keys = {k for k, v in groups.items() if any(c.get("resolved") for c in v)}
    if correct_keys == {frozenset()}:
        return "correct_pass_none", f"{len(valid)} valid tests, correct candidates pass none"
    best = max(score.values())
    best_correct = max(score[k] for k in correct_keys)
    if best_correct < best:
        return "wrong_group_wins", f"best {best} vs best correct {best_correct}"
    winners = [k for k, s in score.items() if s == best]
    chosen = max(groups.items(), key=lambda kv: (len(kv[0]) * len(kv[1]), len(kv[0])))[0]
    if chosen not in correct_keys:
        return "group_tie", f"{len(winners)} groups tied at {best}"
    return "within_group", f"winning group has {len(groups[chosen])} candidates, {sum(bool(c.get('resolved')) for c in groups[chosen])} correct"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["ers_e2b_v7", "ers_e4b_v6"])
    ap.add_argument("--root", default=str(ROOT / "runs" / "paper" / "grid"))
    ap.add_argument("--out", default=str(ROOT / "paper"))
    a = ap.parse_args()
    out = {}
    lines = ["# Why CodeT misses solvable tasks (oracle resolves, CodeT pick does not)", "",
             "| run | n | oracle | CodeT | misses | " + " | ".join(CAUSES) + " | no useful test signal |",
             "|---|---|---|---|---|" + "---|" * len(CAUSES) + "---|"]
    for run in a.runs:
        recs = {Path(p).stem: json.load(open(p)) for p in glob.glob(f"{a.root}/{run}/sel/*.json")}
        counts = {c: 0 for c in CAUSES}; per_task = {}
        oracle = sum(any(c.get("resolved") for c in r["cands"]) for r in recs.values())
        codet = 0
        for iid, r in sorted(recs.items()):
            pick = ers.codet_pick(r) if r["cands"] else None
            codet += next((c.get("resolved", False) for c in r["cands"] if c["label"] == pick), False)
            cl = classify(r) if r["cands"] else None
            if cl:
                counts[cl[0]] += 1; per_task[iid] = {"cause": cl[0], "detail": cl[1]}
        misses = sum(counts.values())
        nosig = counts["no_valid_test"] + counts["correct_pass_none"] + counts["within_group"]
        out[run] = {"n": len(recs), "oracle": oracle, "codet": codet, "misses": misses, "counts": counts,
                    "no_useful_test_signal": nosig, "tasks": per_task}
        lines.append(f"| {run} | {len(recs)} | {oracle} | {codet} | {misses} | " + " | ".join(str(counts[c]) for c in CAUSES) + f" | {nosig} |")
        print(f"{run}: n={len(recs)} oracle={oracle} codet={codet} misses={misses} {counts} no_useful_test_signal={nosig}")
    Path(a.out, "tables", "miss_analysis.md").write_text("\n".join(lines) + "\n")
    Path(a.out, "results", "miss_analysis.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
