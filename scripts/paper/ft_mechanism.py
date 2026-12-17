#!/usr/bin/env python3
"""What fine-tuning changes about the edits (writeup Section 6.2): for each fixed-trainer arm and its matched base run,
the first-round edits on the 100 test tasks (8 per task) and the training targets.

Per run: usable edits (parse, apply, change the region), distinct usable edits per task, median edit size, share of
one- or two-line edits, share of failed / correct edits that introduce an identifier absent from the prompt, and the
median size of the correct edits. Per training set: median size of the target edits.
Edit size = changed lines: for each changed block of the line diff, the larger of lines removed and lines added, summed.

Usage: python3 -I scripts/paper/ft_mechanism.py [--root runs/paper/grid] [--train runs/paper/sft] [--no-write]
Release layout: --root results/ers_runs --train results/training_data --no-write"""
import argparse, builtins, difflib, glob, json, keyword, re, statistics, sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts" / "paper"))
import ers  # noqa: E402

RUNS = [("base, no reasoning", "ers_e4b_ft_base_nothink"), ("SFT on reference fixes", "ers_e4b_ft_gold"),
        ("SFT on own edits, reasoning stripped", "ers_e4b_ft_sd_nothink"), ("base, with reasoning", "ers_e4b_ft_base_think"),
        ("SFT on own edits with reasoning", "ers_e4b_ft_sd_think"), ("DPO on own graded edits", "ers_e4b_ft_dpo")]
TRAIN = [("reference fixes (SFT targets)", "edit_sft_v2.jsonl"), ("own correct edits (self-distillation targets)", "selfdistill_nothink_v2.jsonl")]
BUILTIN = set(dir(builtins)) | set(keyword.kwlist)


def idents(t):
    return set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", t))


def edit_size(old, new):
    """Changed lines: per changed block, max(lines removed, lines added)."""
    sm = difflib.SequenceMatcher(None, old.splitlines(), new.splitlines(), autojunk=False)
    return sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag != "equal")


def added_lines(old, new):
    sm = difflib.SequenceMatcher(None, old.splitlines(), new.splitlines(), autojunk=False)
    b = new.splitlines()
    return "\n".join(l for tag, _, _, j1, j2 in sm.get_opcodes() if tag != "equal" for l in b[j1:j2])


def audit_run(root, run):
    n = usable = 0; dist, size, size_ok, inv_ok, inv_bad = [], [], [], [], []
    tasks = 0
    for gp in sorted(glob.glob(str(root / run / "gen" / "*.json"))):
        g = json.load(open(gp))
        if "region" not in g:
            continue
        sp = root / run / "sel" / Path(gp).name
        res = {c["label"]: c.get("resolved") for c in json.load(open(sp))["cands"]} if sp.exists() else {}
        reg = g["region"]["code"]; tasks += 1
        ctx = idents(reg) | idents(g.get("prompt_edit", "")) | idents(json.dumps(g.get("region", {}))) | BUILTIN
        regs = []
        for k, raw in enumerate(g["edits_raw"][:8]):
            n += 1
            new = ers.candidate_region(raw, reg)
            if new is None or new == reg:
                continue
            usable += 1; regs.append(ers.norm(new)); s = edit_size(reg, new); size.append(s)
            ok = bool(res.get(f"ers{k}"))
            (inv_ok if ok else inv_bad).append(bool(idents(added_lines(reg, new)) - ctx))
            if ok:
                size_ok.append(s)
        dist.append(len(set(regs)))
    return {"tasks": tasks, "edits": n, "usable_pct": round(100 * usable / n, 1),
            "distinct_per_task": round(statistics.mean(dist), 2), "median_size": statistics.median(size),
            "one_two_line_pct": round(100 * sum(s <= 2 for s in size) / len(size), 1),
            "new_identifier_pct_failed": round(100 * sum(inv_bad) / max(1, len(inv_bad)), 1),
            "new_identifier_pct_correct": round(100 * sum(inv_ok) / max(1, len(inv_ok)), 1),
            "correct_pct_of_sampled": round(100 * len(size_ok) / n, 1),
            "median_size_correct": statistics.median(size_ok) if size_ok else None}


def audit_targets(path):
    size = []
    for l in open(path):
        r = json.loads(l)
        m = re.search(r"Region to rewrite, [^\n]*:\n```python\n(.*)\n```\nGive the SEARCH/REPLACE", r["messages"][-1]["content"], re.S)
        new = ers.candidate_region(r["target"], m.group(1)) if m else None
        if new is not None and new != m.group(1):
            size.append(edit_size(m.group(1), new))
    return {"examples": len(size), "median_size": statistics.median(size),
            "one_two_line_pct": round(100 * sum(s <= 2 for s in size) / len(size), 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(R / "runs/paper/grid")); ap.add_argument("--train", default=str(R / "runs/paper/sft"))
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    out = {"runs": {}, "targets": {}}
    md = ["# What fine-tuning changes about the edits (E4B, 100 test tasks, 8 first-round edits per task)", "",
          "Edit size = changed lines (per changed block, the larger of lines removed and lines added).", "",
          "| run | usable % | distinct edits / task | median edit size | 1-2-line edits % | failed edits with a new identifier % | correct edits with a new identifier % | correct % of sampled | median size of correct edits |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, run in RUNS:
        if not glob.glob(str(Path(a.root) / run / "gen" / "*.json")):
            continue
        s = out["runs"][run] = audit_run(Path(a.root), run)
        md.append(f"| {name} (`{run}`) | {s['usable_pct']} | {s['distinct_per_task']} | {s['median_size']} | {s['one_two_line_pct']} | "
                  f"{s['new_identifier_pct_failed']} | {s['new_identifier_pct_correct']} | {s['correct_pct_of_sampled']} | {s['median_size_correct']} |")
    md += ["", "## Training targets", "", "| training set | examples | median edit size | 1-2-line edits % |", "|---|---|---|---|"]
    for name, f in TRAIN:
        p = Path(a.train) / f
        if p.exists():
            s = out["targets"][f] = audit_targets(p)
            md.append(f"| {name} (`{f}`) | {s['examples']} | {s['median_size']} | {s['one_two_line_pct']} |")
    print("\n".join(md))
    if not a.no_write:
        (R / "paper/results/ft_mechanism.json").write_text(json.dumps(out, indent=1))
        (R / "paper/tables/ft_mechanism.md").write_text("\n".join(md) + "\n")
