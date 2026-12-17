#!/usr/bin/env python3
"""Tool-call efficiency of small-model agent runs, from ADK traces: calls per task, repeated identical calls,
whole-file reads vs ranged reads, unscoped vs scoped greps, observation sizes, prompt tokens at the last step, and how
context overflow relates to them. Usage: python3 -I scripts/paper/call_efficiency.py [runs...]"""
import glob, json, re, statistics as st, sys
from collections import Counter
from pathlib import Path
R = Path(__file__).resolve().parents[2]; G = R / "runs/paper/grid"
runs = sys.argv[1:] or ["e2b_bf", "e4b_bf"]
out = {}
for run in runs:
    res = {}
    for f in glob.glob(str(G / run / "*/task_results.jsonl")):
        for l in open(f):
            x = json.loads(l); res[x["instance_id"]] = x
    agg = Counter(); obs_chars = []; last_prompt = []; per_task_calls = []; dup_tasks = 0
    for tp in glob.glob(str(G / run / "*/traces/*.json")):
        iid = tp.split("trace_")[-1][:-5]
        try: d = json.load(open(tp))
        except Exception: continue
        calls = []; pt = 0
        for s in d.get("steps", []):
            for tc in s.get("tool_calls") or []:
                fn = tc.get("function_name"); a = tc.get("arguments", {}) or {}
                key = fn + ":" + json.dumps(a, sort_keys=True); calls.append(key)  # full arguments (a 300-char prefix over-counted dups)
                if fn == "read_file":
                    agg["read_file"] += 1
                    agg["read_ranged" if any(k in a for k in ("start_line", "end_line", "offset", "limit", "line_start")) else "read_whole"] += 1
                if fn == "run_command":
                    c = a.get("command", "")
                    if re.search(r"\b(grep|rg|ag)\b", c):
                        agg["grep"] += 1
                        agg["grep_unscoped" if re.search(r"grep\s+(-\w+\s+)*-r|grep -rn|grep -R", c) and not re.search(r"--include|\.py\b|src/|/\w+\.py", c) else "grep_scoped"] += 1
                    if re.search(r"\bcat\s+\S+\.py\b(?!.*\|)", c): agg["cat_whole_file"] += 1
                    if re.search(r"sed -n|head -n|awk 'NR", c): agg["ranged_shell_read"] += 1
            obs = s.get("observation")
            if obs: obs_chars.append(len(json.dumps(obs)))
            m = s.get("metrics") or {}
            if m.get("prompt_tokens"): pt = m["prompt_tokens"]
        c = Counter(calls); dup = sum(v - 1 for v in c.values() if v > 1)
        agg["calls"] += len(calls); agg["duplicate_calls"] += dup; dup_tasks += dup > 0
        per_task_calls.append(len(calls)); last_prompt.append(pt)
        if "ContextWindowExceeded" in (res.get(iid, {}).get("error") or ""): agg["overflow"] += 1
    n = len(per_task_calls)
    if not n: continue
    o = {"tasks": n, "median_calls": st.median(per_task_calls), "duplicate_call_share_pct": round(100 * agg["duplicate_calls"] / max(1, agg["calls"]), 1),
         "tasks_with_duplicates": dup_tasks, "read_whole_pct": round(100 * agg["read_whole"] / max(1, agg["read_file"]), 1),
         "grep_unscoped_pct": round(100 * agg["grep_unscoped"] / max(1, agg["grep"]), 1), "cat_whole_file": agg["cat_whole_file"],
         "ranged_shell_reads": agg["ranged_shell_read"], "median_observation_chars": st.median(obs_chars) if obs_chars else 0,
         "p90_observation_chars": sorted(obs_chars)[int(0.9 * len(obs_chars))] if obs_chars else 0,
         "median_final_prompt_tokens": st.median(last_prompt), "context_overflow": agg["overflow"]}
    out[run] = o; print(run, json.dumps(o))
(R / "paper/results/call_efficiency.json").write_text(json.dumps(out, indent=1))
