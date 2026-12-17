#!/usr/bin/env python3
"""Why does reference-edit SFT lower per-edit correctness? Audit the saved first-round edits of the base model and the
two SFT adapters on the same 100 test tasks (non-thinking, same prompts): format/apply rate, no-op, near-copy,
distinct edits per prompt, edit size, and identifiers introduced by the edit that appear nowhere in the prompt.
Usage: python3 -I scripts/paper/sft_audit.py"""
import difflib, glob, json, re, statistics, sys, keyword, builtins
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts" / "paper")); import ers  # noqa: E402
G = R / "runs/paper/grid"
RUNS = [("base", "ers_e4b_agent"), ("SFT gentle", "ers_e4b_sft2"), ("SFT strong", "ers_e4b_sft"), ("SFT strong, changed-lines loss", "ers_e4b_sft5")]
BUILTIN = set(dir(builtins)) | set(keyword.kwlist)
def idents(t): return set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", t))
def load(run):
    out = {}
    for gp in glob.glob(str(G / run / "gen" / "*.json")):
        g = json.load(open(gp))
        if "region" not in g: continue
        sp = G / run / "sel" / Path(gp).name
        res = {c["label"]: c.get("resolved") for c in json.load(open(sp))["cands"]} if sp.exists() else {}
        out[g["instance_id"]] = (g, res)
    return out
data = {name: load(run) for name, run in RUNS}
ids = sorted(set.intersection(*(set(d) for d in data.values())))
rows, out = [], {}
for name, d in data.items():
    n = fmt = app = noop = near = 0; correct = []; dist = []; size = []; inv_ok = []; inv_bad = []
    for iid in ids:
        g, res = d[iid]; reg = g["region"]["code"]
        ctx = idents(reg) | idents(g.get("prompt_edit", "")) | idents(json.dumps(g.get("region", {}))) | BUILTIN
        regs = []
        for k, raw in enumerate(g["edits_raw"][:8]):
            n += 1; fmt += bool(ers.parse_edits(raw))
            new = ers.candidate_region(raw, reg)
            if new is None: continue
            if new == reg: noop += 1; continue
            app += 1; regs.append(ers.norm(new))
            sim = difflib.SequenceMatcher(None, reg, new).ratio(); near += sim > 0.995
            changed = [l for l in difflib.unified_diff(reg.splitlines(), new.splitlines(), lineterm="", n=0) if l[:1] in "+-" and not l.startswith(("+++", "---"))]
            size.append(len(changed))
            added = idents("\n".join(l[1:] for l in changed if l.startswith("+"))) - ctx
            ok = res.get(f"ers{k}")
            (inv_ok if ok else inv_bad).append(len(added) > 0)
            correct.append(bool(ok))
        dist.append(len(set(regs)))
    st = {"edits": n, "format_pct": round(100 * fmt / n, 1), "applies_pct": round(100 * app / n, 1), "noop": noop,
          "near_copy": near, "distinct_per_prompt": round(statistics.mean(dist), 2), "median_changed_lines": statistics.median(size) if size else 0,
          "correct_pct_of_all": round(100 * sum(correct) / n, 1),
          "invented_ident_pct_failed": round(100 * sum(inv_bad) / max(1, len(inv_bad)), 1),
          "invented_ident_pct_correct": round(100 * sum(inv_ok) / max(1, len(inv_ok)), 1)}
    out[name] = st
    rows.append(f"| {name} | {st['format_pct']} | {st['applies_pct']} | {st['noop']} | {st['distinct_per_prompt']} | {st['median_changed_lines']} | {st['correct_pct_of_all']} | {st['invented_ident_pct_failed']} | {st['invented_ident_pct_correct']} |")
md = [f"# SFT audit: first-round edits on {len(ids)} matched test tasks (8 per task, thinking off)", "",
      "| model | format % | applies % | no-op | distinct/prompt | median changed lines | correct % | failed edits introducing a new identifier % | correct edits introducing a new identifier % |",
      "|---|---|---|---|---|---|---|---|---|"] + rows
(R / "paper/results/sft_audit.json").write_text(json.dumps(out, indent=1)); (R / "paper/tables/sft_audit.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
