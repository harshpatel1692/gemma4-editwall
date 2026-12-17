#!/usr/bin/env python3
"""Derive the few paper numbers that need the per-run files of the released dataset (agent runs, ERS generations and
graded candidates, task statements) and write them to paper/results/run_stats.json, which check_paper.py reads.

The released dataset (Hugging Face: harshpatel2898/sound-swe-tasks; Kaggle: harshpatel1692/sound-swe-tasks-small-agents)
has tasks.jsonl at its root and results/agent_runs/, results/ers_runs/ below it.
Usage: python3 -I paper/make_run_stats.py --release <dataset root> [--check]
  --check: recompute and compare with the shipped run_stats.json instead of overwriting it."""
import argparse, json, math, re, sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results/run_stats.json"


def agent_run(root, name):  # resolved flag per task of one agent run
    out = {}
    for f in sorted((root / "results/agent_runs" / name).glob("*/task_results.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                x = json.loads(line); out[x["instance_id"]] = bool(x["resolved"])
    return out


def sign_p(b, c):  # exact two-sided sign test on the discordant pairs
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def edit_share(root, run, pat, key):  # correct / sampled edits of one kind in one ERS run, in percent
    k = n = 0
    d = root / "results/ers_runs" / run
    for f in sorted((d / "sel").glob("*.json")):
        g = json.loads((d / "gen" / f.name).read_text())
        n += len(g.get(key, [])); k += sum(bool(c.get("resolved")) for c in json.loads(f.read_text())["cands"] if re.fullmatch(pat, c["label"]))
    return round(100 * k / n, 1)


def compute(root):
    runs = sorted(p.name for p in (root / "results/agent_runs").iterdir() if p.is_dir())
    res = {r: agent_run(root, r) for r in runs}
    t1, t1b = res["e4b_t1"], res["e4b_t1_s2"]; ids = sorted(set(t1) & set(t1b))
    b, c = sum(t1[i] and not t1b[i] for i in ids), sum(t1b[i] and not t1[i] for i in ids)
    tasks = [json.loads(l) for l in (root / "tasks.jsonl").read_text().splitlines() if l.strip()]
    return {
        "agent_resolved": {r: sum(v.values()) for r, v in res.items()},
        "e4b_t1_repeat": {"n": len(ids), "only_first": b, "only_second": c, "sign_p": round(sign_p(b, c), 4)},
        "edit_share_pct": {
            "graph_context": {m: {"without": edit_share(root, f"ers_{m}_agent", r"ers[0-9]+", "edits_raw"),
                                  "with": edit_share(root, f"ers_{m}_graph", r"ers[0-9]+", "edits_raw")} for m in ("e4b", "e2b")},
            "e4b_revision_vs_fresh": {"revised": edit_share(root, "ers_e4b_agent", r"r[0-9]+", "refine_raw"),
                                      "fresh": edit_share(root, "ers_e4b_agent", r"m[0-9]+", "edits_raw2")},
        },
        "tasks": {"n": len(tasks), "statement_from_issue": sum(t.get("statement_source") == "issue" for t in tasks)},
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--release", required=True, type=Path); ap.add_argument("--check", action="store_true")
    a = ap.parse_args(); new = compute(a.release)
    if a.check:
        old = json.loads(OUT.read_text()); ok = old == new
        print("run_stats.json matches the release" if ok else f"MISMATCH:\nshipped {old}\nrecomputed {new}"); sys.exit(0 if ok else 1)
    OUT.write_text(json.dumps(new, indent=1) + "\n"); print(json.dumps(new, indent=1))
