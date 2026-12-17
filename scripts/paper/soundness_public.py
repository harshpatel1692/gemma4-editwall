#!/usr/bin/env python3
"""Soundness funnel on the 129 public tasks + effect of the grading environment on an agent's score.
Reads the saved verification artifacts of the main-track runs (runs/verify_*, runs/kaggle_cpu/verify1,
runs/kaggle/s24_v1) and writes paper/tables/soundness_public.md + paper/results/soundness_public.json.
Usage: python3 -I scripts/paper/soundness_public.py"""
import json, re
from collections import Counter
from pathlib import Path

R = Path(__file__).resolve().parents[2]
def rep(p): return [json.loads(l) for l in (R / p).open()]
def reason(r):
    if r.get("keep"): return "keep"
    if r["empty"]["resolved"]: return "passes_without_fix"
    return "gold_fails" if not r.get("gold", {}).get("resolved") else "flaky"
out, rows = {}, []
for label, path, what in [
    ("V1 stale wheel cache", "runs/verify_public_all/verify_report.jsonl", "public wheels; swegemma's name-keyed unpacked-wheel tar reused from another wheels dir"),
    ("V2 public wheels, fresh cache", "runs/verify_public_all2/verify_report.jsonl", "repo's own released package in wheels/ shadows the editable workspace"),
]:
    c = Counter(reason(r) for r in rep(path)); out[label] = dict(c); rows.append((label, what, c))
v3 = Counter()
for repo in ("fastapi", "rich", "requests", "httpx"):
    for r in rep(f"runs/verify_eval/{repo}/verify_report.jsonl"): v3[reason(r)] += 1
out["V3 per-repo wheels"] = dict(v3); rows.append(("V3 per-repo wheels", "own distribution + starlette 1.x removed, test extras added", v3))
fix = Counter(reason(r) for repo in ("fastapi", "requests") for r in rep(f"runs/verify_eval_fix/{repo}/verify_report.jsonl"))
docker_sound = set((R / "evalsets/public_sound_v1.txt").read_text().split())
sub_sound = set((R / "evalsets/kaggle_sound_v1.txt").read_text().split())
out["V4 repair (+python-multipart, Flask/Werkzeug pins)"] = dict(fix)
kc = Counter(reason(r) for r in rep("runs/kaggle_cpu/verify1/verify_report.jsonl"))
out["subprocess backend (Kaggle env)"] = dict(kc)
out["docker_sound"], out["subprocess_sound"], out["overlap"] = len(docker_sound), len(sub_sound), len(docker_sound & sub_sound)
log = (R / "runs/kaggle/s24_v1/run.log").read_text()
raw = re.findall(r"task (\S+): resolved=(True|False)", log)
reg = [r for r in rep("runs/kaggle_cpu/verify1/agent_regrade.jsonl") if r["run"] == "s24_v1"]
s24 = set((R / "evalsets/kaggle24_v1.txt").read_text().split())
out["agent_s24"] = {"raw_resolved": sum(v == "True" for _, v in raw), "raw_n": len(raw),
                    "regraded_resolved": sum(r["resolved"] for r in reg), "sound_n": len(s24 & sub_sound),
                    "regraded_with_patch": len(reg)}
(R / "paper/results").mkdir(parents=True, exist_ok=True)
(R / "paper/results/soundness_public.json").write_text(json.dumps(out, indent=1))
md = ["# Soundness funnel, 129 public tasks (Docker backend unless noted)", "",
      "| stage | change | kept | gold fails | passes without fix |", "|---|---|---|---|---|"]
for label, what, c in rows:
    md.append(f"| {label} | {what} | {c['keep']} | {c['gold_fails']} | {c['passes_without_fix']} |")
md.append(f"| V4 targeted repair of 25 failures | python-multipart; Flask/Werkzeug pins | +{fix['keep']} | {fix['gold_fails']} | {fix['passes_without_fix']} |")
md += ["", f"Final: Docker-sound {len(docker_sound)}; subprocess-backend (Kaggle) sound {len(sub_sound)} "
       f"(kept {kc['keep']}, gold fails {kc['gold_fails']}, passes without fix {kc['passes_without_fix']}); overlap {len(docker_sound & sub_sound)}.",
       "", f"Agent (31B, harness v1) on 24 tasks graded in the unrepaired subprocess env: {out['agent_s24']['raw_resolved']}/{out['agent_s24']['raw_n']} resolved; "
       f"its patches re-graded in the repaired env: {out['agent_s24']['regraded_resolved']}/{out['agent_s24']['sound_n']} sound tasks."]
(R / "paper/tables/soundness_public.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
