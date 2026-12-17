#!/usr/bin/env python3
"""Classify why pool tasks are unsound after stage 4 (+ repair1) from verify reports. Writes
paper/tables/pool_funnel.md and paper/results/pool_funnel.json.  Usage: python3 -I scripts/paper/classify_failures.py"""
import json, re
from collections import Counter, defaultdict
from pathlib import Path
R = Path(__file__).resolve().parents[2]
CATS = [  # first match wins; patterns over the gold run's error lines + tail
    ("async plugin disabled by grader (-p no:anyio)", r"fixture 'anyio_backend|async def functions are not natively supported|anyio_backend"),
    ("missing module", r"No module named|ModuleNotFoundError"),
    ("missing repo file / submodule", r"FileNotFoundError|No such file or directory"),
    ("fixture / plugin missing", r"fixture '[^']+' not found"),
    ("test timeout", r"Timeout|timed out"),
    ("dependency version drift (import/attr/type errors)", r"ImportError|AttributeError|TypeError|DeprecationWarning|cannot import"),
    ("assertion failure (behaviour differs)", r"AssertionError|assert "),
]
def cat(g):
    text = "\n".join(g.get("elines") or []) + "\n" + (g.get("tail") or "")
    if g.get("exit") in (124, -1): return "test timeout"
    if g.get("exit") == 5: return "no tests collected"
    for name, pat in CATS:
        if re.search(pat, text): return name
    return "other"
funnel, causes = {}, defaultdict(Counter)
for pool in sorted((R / "tasks/pools").iterdir()):
    if not (pool / "verify_report.jsonl").exists(): continue
    first = {json.loads(l)["instance_id"]: json.loads(l) for l in (pool / "verify_report.jsonl").open()}
    rep1 = pool / "repair1" / "verify_report.jsonl"
    final = dict(first)
    if rep1.exists():
        final.update({json.loads(l)["instance_id"]: json.loads(l) for l in rep1.open()})
    n_cand = sum(1 for _ in (R / "tasks/candidates" / f"{pool.name}.jsonl").open())
    rejects = sum(1 for _ in (pool / "build_rejects.jsonl").open()) if (pool / "build_rejects.jsonl").exists() else 0
    c = Counter("keep" if r["keep"] else r["reason"] for r in final.values())
    funnel[pool.name] = {"candidates_all": n_cand, "built": len(first), "build_rejects": rejects,
                         "kept_stage4": sum(r["keep"] for r in first.values()), "kept_final": c["keep"],
                         "passes_without_fix": c["passes_without_fix"], "gold_fails": c["gold_fails"], "flaky": c["flaky"]}
    for r in final.values():
        if not r["keep"] and r["reason"] == "gold_fails":
            causes[pool.name][cat(r.get("gold", {}))] += 1
tot = Counter()
for v in funnel.values(): tot.update(v)
allc = Counter()
for v in causes.values(): allc.update(v)
(R / "paper/results").mkdir(exist_ok=True, parents=True)
(R / "paper/results/pool_funnel.json").write_text(json.dumps({"funnel": funnel, "total": dict(tot), "gold_fail_causes": {k: dict(v) for k, v in causes.items()}, "gold_fail_causes_total": dict(allc)}, indent=1))
md = ["# Pool funnel (16 repos)", "", "| repo | mined | built | kept stage 4 | kept after repair | passes w/o fix | gold fails | flaky |", "|---|---|---|---|---|---|---|---|"]
for k, v in funnel.items():
    md.append(f"| {k.split('__')[1]} | {v['candidates_all']} | {v['built']} | {v['kept_stage4']} | **{v['kept_final']}** | {v['passes_without_fix']} | {v['gold_fails']} | {v['flaky']} |")
md.append(f"| **total** | {tot['candidates_all']} | {tot['built']} | {tot['kept_stage4']} | **{tot['kept_final']}** | {tot['passes_without_fix']} | {tot['gold_fails']} | {tot['flaky']} |")
md += ["", "## Why the gold patch still fails (after repair)", "", "| cause | tasks |", "|---|---|"]
md += [f"| {k} | {n} |" for k, n in allc.most_common()]
(R / "paper/tables/pool_funnel.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
print({k: dict(v.most_common(3)) for k, v in causes.items()})
