#!/usr/bin/env python3
"""ERS results table: per condition - agent baseline, selected (fixed test-time rules), oracle (any candidate),
rewrite pass@1, and matched agent-location vs gold-location comparisons. Reads runs/paper/grid/ers_*/sel/*.json.
Usage: python3 -I scripts/paper/ers_results.py"""
import glob, json, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts" / "paper")); import ers  # noqa: E402
G = R / "runs/paper/grid"
def load(n): return {json.loads(open(p).read())["instance_id"]: json.loads(open(p).read()) for p in glob.glob(str(G / n / "sel/*.json"))}
def solved(s, lab): return next((c.get("resolved", False) for c in s["cands"] if c["label"] == lab), False)
RAW_KEY = {"ers": "edits_raw", "m": "edits_raw2", "r": "refine_raw", "t": "edits_think", "h": "edits_hyp", "p": "edits_v6",
           "f": "edits_file"}
GEN = {}
def n_sampled(run, iid, rounds):
    """Edits SAMPLED for a task in the given rounds (incl. unparseable / non-applying ones), from the gen record."""
    if (run, iid) not in GEN:
        p = G / run / "gen" / f"{iid}.json"
        GEN[(run, iid)] = json.loads(p.read_text()) if p.exists() else {}
    g = GEN[(run, iid)]
    return sum(len(g.get(RAW_KEY[r], [])) for r in rounds)
def stats(S, ids, rounds=("ers",), run=None):
    rw = [c for i in ids for c in S[i]["cands"] if any(c["label"].startswith(r) for r in rounds)]
    sampled = sum(n_sampled(run, i, rounds) for i in ids) if run else 0
    own = lambda c: not (c["label"] == "agent" or c["label"].startswith("a_"))  # noqa: E731
    return {"n": len(ids),
            "selected_codet_own_edits": sum(solved(S[i], ers.codet_pick(S[i], pool=lambda c: c["label"] == "agent" or own(c)))
                                            for i in ids),
            "oracle_own_edits": sum(any(c.get("resolved") and own(c) for c in S[i]["cands"]) for i in ids),
            "rewrite_correct_per_sampled_pct": round(100 * sum(c.get("resolved", False) for c in rw) / sampled, 1) if sampled else None,
            "agent": sum(solved(S[i], "agent") for i in ids),
            "selected_full": sum(solved(S[i], ers.choose(S[i], "full")) for i in ids),
            "selected_codet": sum(solved(S[i], ers.choose(S[i], "codet")) for i in ids),
            "oracle_any": sum(any(c.get("resolved") for c in S[i]["cands"]) for i in ids),
            "rewrite_pass1": round(100 * sum(c.get("resolved", False) for c in rw) / max(1, len(rw)), 1),
            "candidates_per_task": round(sum(len(S[i]["cands"]) for i in ids) / max(1, len(ids)), 1)}
out, md = {}, ["# ERS results (pool100; resolved counts graded by the unmodified grader)", "",
               "| condition | n | agent alone | ERS selected (rule full) | ERS selected (CodeT) | CodeT, ERS own edits only | oracle any candidate | oracle own edits | correct % of usable edits | correct % of SAMPLED edits | cands/task |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
for d in sorted(G.glob("ers_*")):
    S = load(d.name)
    if not S: continue
    v3 = any(c["label"][:1] in ("r", "m") for s in S.values() for c in s["cands"])
    st = stats(S, sorted(S), rounds=("ers", "m", "r") if v3 else ("ers",), run=d.name)
    out[d.name] = st
    md.append(f"| {d.name}{' (v3)' if v3 else ''} | {st['n']} | {st['agent']} | {st['selected_full']} | {st['selected_codet']} | {st['selected_codet_own_edits']} | {st['oracle_any']} | {st['oracle_own_edits']} | {st['rewrite_pass1']} | {st['rewrite_correct_per_sampled_pct']} | {st['candidates_per_task']} |")
md += ["", "## Matched: rewrite at the agent's location vs at the reference fix's location (same tasks, first-round rewrites only)", "",
       "| model | n | agent | agent-loc selected | agent-loc oracle | agent-loc pass@1 % | gold-loc selected | gold-loc oracle | gold-loc pass@1 % |", "|---|---|---|---|---|---|---|---|---|"]
for m in ("e2b", "e4b"):
    A, Gd = load(f"ers_{m}_agent"), load(f"ers_{m}_gold")
    ids = sorted(set(A) & set(Gd))
    if not ids: continue
    def first(S): return {i: {**S[i], "cands": [c for c in S[i]["cands"] if c["label"] == "agent" or c["label"].startswith("ers")]} for i in ids}
    a, g = stats(first(A), ids), stats(first(Gd), ids)
    out[f"matched_{m}"] = {"agent_loc": a, "gold_loc": g}
    md.append(f"| {m} | {len(ids)} | {a['agent']} | {a['selected_full']} | {a['oracle_any']} | {a['rewrite_pass1']} | {g['selected_full']} | {g['oracle_any']} | {g['rewrite_pass1']} |")
md += ["", "## Stage ablation (oracle = any candidate in the pool resolves; selected = CodeT rule restricted to the pool)", "",
       "| condition | agent | + round-1 edits (8) | + fresh edits (8) | + revisions (8) | + other agent configs | + thinking edits |",
       "|---|---|---|---|---|---|---|"]
STAGES = [("agent", ("agent",)), ("r1", ("agent", "ers")), ("m", ("agent", "ers", "m")), ("r", ("agent", "ers", "m", "r")),
          ("a", ("agent", "ers", "m", "r", "a_")), ("t", ("agent", "ers", "m", "r", "a_", "t"))]
for d in sorted(G.glob("ers_*")):
    S = load(d.name)
    if not S or not any(c["label"][:1] in ("m", "r") for s in S.values() for c in s["cands"]): continue
    cells, prev = [], None
    for key, prefs in STAGES:
        pool = lambda c, p=prefs: any(c["label"] == x or (x != "agent" and c["label"].startswith(x)) for x in p)  # noqa: E731
        sizes = sum(sum(pool(c) for c in s["cands"]) for s in S.values())
        if prev is not None and sizes == prev: cells.append("-"); continue
        prev = sizes
        orc = sum(any(c.get("resolved") and pool(c) for c in s["cands"]) for s in S.values())
        sel = sum(solved(s, ers.codet_pick(s, pool=pool)) for s in S.values())
        cells.append(f"{sel} / {orc}")
        out.setdefault(d.name, {})[f"stage_{key}"] = {"selected": sel, "oracle": orc}
    md.append(f"| {d.name} | " + " | ".join(cells) + " |")
md.append("\nCells: selected / oracle, resolved tasks.")
(R / "paper/results/ers_results.json").write_text(json.dumps(out, indent=1))
(R / "paper/tables/ers_results.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
