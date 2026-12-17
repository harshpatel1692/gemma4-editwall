#!/usr/bin/env python3
"""A learned selector over the test-time signals of the graded candidates (paper, Section 6 / Appendix F).

Question: how much of the 'written but not picked' gap can a selector trained on graded candidates recover, compared
with CodeT agreement? The selector sees only test-time signals (never `resolved` of the task it scores): a logistic
regression over per-candidate features, trained on other tasks (5-fold cross-validation grouped by task, repeated over
5 fold seeds) and, separately, on the other model's run (cross-model transfer: train on E2B's candidates, score E4B's,
and back; both runs cover the same 100 tasks, so this tests transfer across candidate distributions, not across tasks).

Usage: python scripts/paper/learned_selector.py --root data/results/ers_runs [--out paper/results/learned_selector.json]
Plain numpy; deterministic.
"""
import argparse, glob, json, math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import ers  # noqa: E402

RUNS = {"E4B": "ers_e4b_v6", "E2B": "ers_e2b_v7"}
SOURCES = ("agent", "a_", "ers", "m", "r", "t", "h", "p", "f")


def src(label):
    for s in SOURCES:
        if label == s or (label.startswith(s) and (s in ("agent", "a_") or label[len(s):].isdigit())):
            return s
    return "other"


def features(rec):
    """One row per candidate; only test-time signals."""
    cs = rec["cands"]
    base = rec.get("base_repro_pass", [])
    nb = len(base)
    valid = [j for j in range(nb) if not base[j] and any((c.get("repro_vec") or [False] * nb)[j] for c in cs)]
    gate = [c for c in cs if c.get("applies") and c.get("compiles") and ers.rel_ok(c, rec)]
    keyof = lambda c: frozenset(j for j in valid if (c.get("repro_vec") or [False] * nb)[j])  # noqa: E731
    groups = {}
    for c in gate:
        groups.setdefault(keyof(c), []).append(c)
    gmax = max((len(k) * len(v) for k, v in groups.items()), default=0) or 1
    mbr = ers.mbr_scores(rec, gate) if gate else {}
    mmax = max(mbr.values(), default=0) or 1
    n = len(cs)
    X = []
    for c in cs:
        vec = c.get("repro_vec") or [False] * nb
        ok = bool(c.get("applies") and c.get("compiles"))
        g = c in gate
        k = keyof(c) if g else frozenset()
        p2p = c.get("p2p") or [0, 0]
        s = src(c["label"])
        X.append([
            1.0,
            float(bool(c.get("applies"))), float(ok), float(g),
            (sum(vec[j] for j in valid) / len(valid)) if valid else 0.0,
            float(bool(valid)),
            (len(k) * len(groups.get(k, [])) / gmax) if g else 0.0,
            mbr.get(c["label"], 0) / mmax if g else 0.0,
            ers.kimi_score(rec, c) / 2.0 if ok else 0.0,
            c.get("cluster", 0) / n,
            (p2p[0] / p2p[1]) if p2p[1] else 1.0,
            math.log1p(c.get("patch_len", 0)) / 10.0,
        ] + [float(s == x) for x in SOURCES])
    return np.array(X), np.array([bool(c.get("resolved")) for c in cs], float)


def fit(X, y, l2=1.0, iters=500, lr=0.5):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) / len(y) + l2 * np.r_[0, w[1:]] / len(y)
        w -= lr * g
    return w


def load(root, run):
    recs = {Path(p).stem: json.load(open(p)) for p in glob.glob(str(Path(root) / run / "sel/*.json"))}
    return {i: (r, *features(r)) for i, r in recs.items() if r["cands"]}


def pick_score(D, ids, w):
    return sum(bool(D[i][2][int(np.argmax(D[i][1] @ w))]) for i in ids)


def sign_p(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out")
    a = ap.parse_args()
    D = {m: load(a.root, run) for m, run in RUNS.items()}
    out = {}
    for m, run in RUNS.items():
        S = D[m]; ids = sorted(S)
        codet = {i: any(c["label"] == ers.codet_pick(S[i][0]) and c.get("resolved") for c in S[i][0]["cands"]) for i in ids}
        agent = {i: any(c["label"] == "agent" and c.get("resolved") for c in S[i][0]["cands"]) for i in ids}
        oracle = sum(S[i][2].any() for i in ids)
        cv = []
        picks_seed0 = {}
        for seed in range(5):
            rng = np.random.default_rng(seed); perm = list(rng.permutation(ids)); folds = [perm[k::5] for k in range(5)]
            tot = 0
            for k in range(5):
                tr = [i for i in ids if i not in set(folds[k])]
                w = fit(np.vstack([S[i][1] for i in tr]), np.concatenate([S[i][2] for i in tr]))
                for i in folds[k]:
                    ok = bool(S[i][2][int(np.argmax(S[i][1] @ w))]); tot += ok
                    if seed == 0:
                        picks_seed0[i] = ok
            cv.append(tot)
        other = "E2B" if m == "E4B" else "E4B"
        w_x = fit(np.vstack([D[other][i][1] for i in D[other]]), np.concatenate([D[other][i][2] for i in D[other]]))
        xfer = pick_score(S, ids, w_x)
        g = sum(picks_seed0[i] and not codet[i] for i in ids); l = sum(codet[i] and not picks_seed0[i] for i in ids)
        out[m] = {"run": run, "tasks": len(ids), "agent": sum(agent.values()), "codet": sum(codet.values()), "oracle": int(oracle),
                  "learned_cv_by_seed": cv, "learned_cv_mean": float(np.mean(cv)), "learned_cv_min": int(min(cv)), "learned_cv_max": int(max(cv)),
                  "learned_cv_seed0_vs_codet": {"gained": g, "lost": l, "sign_p": sign_p(g, l)},
                  "learned_transfer_from_" + other: xfer}
        print(f"{m} ({run}): agent {out[m]['agent']}, CodeT {out[m]['codet']}, oracle {oracle}; learned (5-fold by task, 5 seeds) "
              f"{cv} mean {np.mean(cv):.1f}; seed 0 vs CodeT +{g}/-{l} (p={sign_p(g, l):.3f}); trained on {other} only: {xfer}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
