"""An example selection rule: among candidates that apply and compile, prefer the one passing the most model-written
reproduction tests that fail on the unpatched code; break ties by cluster size (how many candidates made the same
patch), then prefer the agent's own patch. Run: python benchmark/score.py --run ers_e4b_v6 --rule benchmark/example_rule.py:pick
"""


def pick(rec):
    base = rec.get("base_repro_pass", [])
    fail_on_base = [j for j, ok in enumerate(base) if not ok]
    ok = [c for c in rec["cands"] if c.get("applies") and c.get("compiles")]
    if not ok:
        return rec["cands"][0]["label"] if rec["cands"] else None

    def score(c):
        vec = c.get("repro_vec") or []
        flips = sum(1 for j in fail_on_base if j < len(vec) and vec[j])
        return (flips, c.get("cluster", 0), c["label"] == "agent")

    return max(ok, key=score)["label"]
