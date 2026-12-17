#!/usr/bin/env python3
"""Small-model agent results on pool100: per-run outcome breakdown, paired comparisons vs each model's baseline,
per-repo resolve counts, and a GPU cost estimate. Reads <grid>/<run>/<repo>__p<ts>/task_results.jsonl (resumed
attempts are merged; the last record per task wins).
Usage: python3 -I scripts/paper/agent_report.py [--grid runs/paper/grid] [--price 0.45]"""
import argparse, json, math, statistics
from collections import Counter, defaultdict
from pathlib import Path

R = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(); ap.add_argument("--grid", default=str(R / "runs/paper/grid")); ap.add_argument("--price", type=float, default=0.45)
a = ap.parse_args()
LABEL = {"bf": "baseline (Budget-Fit, no graph tools)", "loc": "+ BM25 locate skill", "nothink": "thinking off",
         "t1": "temperature 1.0 (model card)", "long": "2x budget (16 min, 56 calls)"}

def outcome(x):
    e = x.get("error") or ""
    if x["resolved"]: return "resolved"
    if "ContextWindowExceeded" in e: return "context overflow (32K)"
    if "session timeout" in e: return "time limit"
    if "tool call budget" in e: return "tool-call cap"
    if "without calling submit_patch" in e and not x["agent_patch_size"]: return "no submit, no patch"
    if not x["agent_patch_size"]: return "empty patch"
    return "patch fails tests"

runs = {}
for d in sorted(Path(a.grid).iterdir()):
    if not d.is_dir() or d.name.startswith(("smoke", "_")): continue
    res = {}
    for f in sorted(d.glob("*/task_results.jsonl")):
        for l in f.open():
            if l.strip():
                x = json.loads(l); res[x["instance_id"]] = x
    if res: runs[d.name] = res
order = sorted(runs, key=lambda n: (n.split("_")[0], list(LABEL).index(n.split("_", 1)[1]) if n.split("_", 1)[1] in LABEL else 9))
cats = ["resolved", "patch fails tests", "empty patch", "no submit, no patch", "context overflow (32K)", "time limit", "tool-call cap"]
md = ["# Small models on pool100 (one 24 GB GPU, vLLM 0.19.1 scorer flags, concurrency 2)", "",
      "| run | config | n | " + " | ".join(cats) + " | median calls | median s |", "|" + "---|" * (len(cats) + 5)]
out = {"runs": {}}
for n in order:
    r = runs[n]; c = Counter(outcome(x) for x in r.values())
    cfg = LABEL.get(n.split("_", 1)[1], n)
    md.append(f"| {n} | {cfg} | {len(r)} | " + " | ".join(str(c[k]) for k in cats) +
              f" | {statistics.median(x['tool_calls'] for x in r.values()):.0f} | {statistics.median(x['duration_seconds'] for x in r.values()):.0f} |")
    out["runs"][n] = {"n": len(r), **{k: c[k] for k in cats},
                      "gpu_hours_est": round(sum(x["duration_seconds"] for x in r.values()) / 2 / 3600, 2)}

def sign_p(b, c):  # exact two-sided binomial test on discordant pairs
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
md += ["", "## Paired vs the same model's baseline (tasks done by both)", "", "| run | n common | baseline | run | only baseline | only run | sign-test p |", "|---|---|---|---|---|---|---|"]
for n in order:
    m, cfg = n.split("_", 1)
    base = runs.get(f"{m}_bf")
    if cfg == "bf" or not base: continue
    ids = sorted(set(base) & set(runs[n]))
    b = sum(base[i]["resolved"] and not runs[n][i]["resolved"] for i in ids)
    c = sum(runs[n][i]["resolved"] and not base[i]["resolved"] for i in ids)
    md.append(f"| {n} | {len(ids)} | {sum(base[i]['resolved'] for i in ids)} | {sum(runs[n][i]['resolved'] for i in ids)} | {b} | {c} | {sign_p(b, c):.2f} |")
    out["runs"][n]["paired"] = {"n": len(ids), "only_base": b, "only_run": c, "p": sign_p(b, c)}
md += ["", "## Resolved by any configuration (per model)", ""]
for m in sorted({n.split("_")[0] for n in runs}):
    ms = [n for n in runs if n.startswith(m + "_")]
    any_ = {i for n in ms for i, x in runs[n].items() if x["resolved"]}
    md.append(f"- {m}: {len(any_)} distinct tasks resolved across {len(ms)} configs")
    out[f"{m}_any"] = len(any_)
md += ["", "## Baseline resolved per repository", "", "| repo | n | " + " | ".join(f"{m}_bf" for m in ("e2b", "e4b") if f"{m}_bf" in runs) + " |", "|---|---|" + "---|" * sum(f"{m}_bf" in runs for m in ("e2b", "e4b"))]
by = defaultdict(lambda: defaultdict(int)); nrep = Counter()
for m in ("e2b", "e4b"):
    for i, x in runs.get(f"{m}_bf", {}).items():
        by[x["repo"]][m] += x["resolved"]
for i, x in runs.get("e4b_bf", runs.get("e2b_bf", {})).items(): nrep[x["repo"]] += 1
for repo in sorted(nrep):
    md.append(f"| {repo.split('/')[1]} | {nrep[repo]} | " + " | ".join(str(by[repo][m]) for m in ("e2b", "e4b") if f"{m}_bf" in runs) + " |")
gh = sum(v["gpu_hours_est"] for v in out["runs"].values())
md += ["", f"GPU time (sum of task durations / concurrency 2): {gh:.1f} h, about ${gh * a.price:.0f} at ${a.price}/h spot."]
(R / "paper/results").mkdir(parents=True, exist_ok=True)
(R / "paper/results/agent_results.json").write_text(json.dumps(out, indent=1))
(R / "paper/tables/agent_results.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
