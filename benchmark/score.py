#!/usr/bin/env python3
"""Patch-selection benchmark on the paper's graded candidates.

Each task record (results/ers_runs/<run>/sel/<instance_id>.json) lists candidate fixes with the signals a selector may
use at test time. A rule maps a record to one candidate label; the score is the number of tasks whose chosen candidate
the grader resolves. The rule never sees the grade: `resolved` and `grade_cached` are removed before it is called.

  python benchmark/score.py --run ers_e4b_v6 --run ers_e2b_v7                 # built-in rules
  python benchmark/score.py --run ers_e4b_v6 --rule benchmark/example_rule.py:pick   # your rule

Reference results (paper): CodeT 30/100 on ers_e4b_v6 (oracle 37), 16/100 on ers_e2b_v7 (oracle 31); the agent alone
solves 23 and 8.
"""
import argparse, copy, glob, importlib.util, json, math, os, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts/paper")); sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO / "tools"))
import ers  # noqa: E402

HIDDEN = ("resolved", "grade_cached")


def load(data, run):
    recs = {Path(p).stem: json.load(open(p)) for p in glob.glob(str(Path(data) / "results/ers_runs" / run / "sel/*.json"))}
    if not recs:
        raise SystemExit(f"no records for {run} under {data}/results/ers_runs (run `make data`)")
    return recs


def blind(rec):
    r = copy.deepcopy(rec)
    for c in r["cands"]:
        for k in HIDDEN:
            c.pop(k, None)
    return r


def solved(rec, label):
    return any(c["label"] == label and c.get("resolved") for c in rec["cands"])


def sign_p(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


BUILTIN = {
    "agent": lambda r: "agent" if any(c["label"] == "agent" for c in r["cands"]) else None,
    "codet": lambda r: ers.codet_pick(r),
    "full": lambda r: ers.choose(r, "full"),
    "combo": lambda r: ers.choose(r, "combo"),
    "kimi": lambda r: ers.choose(r, "kimi"),
    "mbr": lambda r: ers.choose(r, "mbr"),
}


def load_rule(spec):
    path, fn = spec.split(":")
    sp = importlib.util.spec_from_file_location("user_rule", path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return getattr(m, fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("DATA", str(REPO / "data")))
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--rule", action="append", default=[], help="a built-in rule name, or path.py:function (gets a record without grades, returns a label)")
    a = ap.parse_args()
    rules = dict(BUILTIN) if not a.rule else {"agent": BUILTIN["agent"]}
    for spec in a.rule:
        if spec in BUILTIN:
            rules[spec] = BUILTIN[spec]
        elif ":" in spec:
            rules[spec] = load_rule(spec)
        else:
            ap.error(f"--rule {spec!r}: give a built-in rule ({', '.join(BUILTIN)}) or path.py:function")
    for run in a.run:
        S = load(a.data, run); ids = sorted(S)
        oracle = sum(any(c.get("resolved") for c in S[i]["cands"]) for i in ids)
        base = [solved(S[i], "agent") for i in ids]
        print(f"\n{run}: {len(ids)} tasks, {sum(len(S[i]['cands']) for i in ids)} candidates, "
              f"oracle (some candidate correct) {oracle}")
        print(f"{'rule':40s} solved  +gained/-lost vs agent  sign p")
        for name, f in rules.items():
            got = [solved(S[i], f(blind(S[i]))) for i in ids]
            g = sum(x and not y for x, y in zip(got, base)); l = sum(y and not x for x, y in zip(got, base))
            print(f"{name:40s} {sum(got):6d}  +{g}/-{l}{'':16s} {sign_p(g, l):.3f}")


if __name__ == "__main__":
    main()
