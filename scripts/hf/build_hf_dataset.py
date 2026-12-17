#!/usr/bin/env python3
"""Build the Hugging Face dataset `sound-swe-tasks` from the released records.

Input: the release folder (same layout as the Kaggle dataset harshpatel1692/sound-swe-tasks-small-agents:
tasks.jsonl, task_reports.jsonl, wheels_lock/, graphs/, results/...).
Output: OUT/ with Parquet configs for the dataset viewer and raw/ = the release files byte for byte (minus code/,
which lives in the GitHub repo), plus a sha256 manifest.

Configs:
  tasks          444 verified tasks, splits train (344) / test (100)
  task_reports   all 1,142 built tasks with verification outcome and failure cause
  candidates     every graded candidate fix of the 19 Edit ReSampling runs, with its test-time signals and the grade
  agent_runs     the agent's per-task results and submitted patches (14 configurations on the 100 test tasks)
  sft / selfdistill / selfdistill_nothink / dpo   the fine-tuning data

Usage: python scripts/hf/build_hf_dataset.py RELEASE_DIR OUT_DIR [--no-graphs]
"""
import argparse, glob, hashlib, json, re, shutil, sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("release"); ap.add_argument("out"); ap.add_argument("--no-graphs", action="store_true")
a = ap.parse_args()
R, OUT = Path(a.release), Path(a.out)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ers  # noqa: E402  (candidate_region: the region text a resampled edit produces)

OUT.mkdir(parents=True, exist_ok=True)
DATA = OUT / "data"
DATA.mkdir(exist_ok=True)


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def write(name, rows, split=None):
    d = DATA / name
    d.mkdir(parents=True, exist_ok=True)
    t = pa.Table.from_pylist(rows)
    pq.write_table(t, d / f"{split or 'train'}.parquet", compression="zstd")
    print(f"{name}/{split or 'train'}: {len(rows)} rows")


TASKSETS = Path(__file__).resolve().parents[2] / "infra/aws/paper/tasksets"
test_ids = set(open(TASKSETS / "pool100.txt").read().split())
train_ids = set(open(TASKSETS / "train344.txt").read().split())

# tasks
tasks = jl(R / "tasks.jsonl")
assert len(tasks) == 444 and {t["instance_id"] for t in tasks} == test_ids | train_ids
write("tasks", [t for t in tasks if t["instance_id"] in train_ids], "train")
write("tasks", [t for t in tasks if t["instance_id"] in test_ids], "test")

# task reports
reps = jl(R / "task_reports.jsonl")
for r in reps:
    r["error_lines"] = [str(x) for x in r.get("error_lines") or []]
    r["missing_modules"] = [str(x) for x in r.get("missing_modules") or []]
write("task_reports", reps)

# candidates
SOURCE = [("agent", "agent patch"), ("a_", "other agent run"), ("ers", "resampled edit (first round)"),
          ("m", "resampled edit (fresh)"), ("r", "revised edit"), ("t", "reasoning edit"),
          ("h", "hypothesis-conditioned edit"), ("p", "plain edit (pool B)"), ("f", "whole-file edit")]
GENKEY = {"ers": "edits_raw", "m": "edits_raw2", "r": "refine_raw", "t": "edits_think", "h": "edits_hyp", "p": "edits_v6"}


def source(label):
    for pre, name in SOURCE:
        if label == pre or (label.startswith(pre) and (pre in ("a_", "agent") or label[len(pre):].isdigit())):
            return name
    return "other"


cand_rows = []
for run in sorted(p.name for p in (R / "results/ers_runs").iterdir() if (p / "sel").is_dir()):
    for f in sorted(glob.glob(str(R / "results/ers_runs" / run / "sel/*.json"))):
        s = json.load(open(f))
        iid = s["instance_id"]
        gp = R / "results/ers_runs" / run / "gen" / f"{iid}.json"
        g = json.load(open(gp)) if gp.exists() else {}
        reg = g.get("region") or {}
        for c in s["cands"]:
            lab = c["label"]
            patch = new_region = None
            if lab == "agent":
                patch = g.get("agent_patch")
            elif lab.startswith("a_"):
                patch = (g.get("agent_patches") or {}).get(lab[2:])
            else:
                m = re.fullmatch(r"(ers|m|r|t|h|p)(\d+)", lab)
                if m and reg.get("code") is not None:
                    raws = g.get(GENKEY[m.group(1)]) or []
                    k = int(m.group(2))
                    if k < len(raws):
                        new_region = ers.candidate_region(raws[k], reg["code"])
            cand_rows.append({
                "run": run, "instance_id": iid, "split": "test" if iid in test_ids else "train",
                "label": lab, "source": source(lab), "patch_sha": c.get("patch_sha"),
                "patch": patch, "new_region": new_region,
                "region_path": reg.get("path"), "region_start": reg.get("start"), "region_end": reg.get("end"),
                "region_source": s.get("region_source"),
                "applies": c.get("applies"), "compiles": c.get("compiles"),
                "repro_vec": [bool(x) for x in c.get("repro_vec") or []],
                "repro_flips": c.get("repro_flips"),
                "related": [int(x) for x in c.get("related") or []],
                "p2p": [int(x) for x in c.get("p2p") or []],
                "cluster": c.get("cluster"),
                "resolved": c.get("resolved"),
            })
write("candidates", cand_rows)

# agent runs
ag_rows = []
for cfg in sorted(p.name for p in (R / "results/agent_runs").iterdir() if p.is_dir()):
    for tr in sorted(glob.glob(str(R / "results/agent_runs" / cfg / "*/task_results.jsonl"))):
        for r in jl(tr):
            pp = Path(tr).parent / "patches" / f"{r['instance_id']}.patch"
            ag_rows.append({"config": cfg, "instance_id": r["instance_id"], "repo": r.get("repo"),
                            "resolved": r.get("resolved"), "patch": pp.read_text(encoding="utf-8") if pp.exists() else None,
                            "tool_calls": r.get("tool_calls"), "total_llm_calls": r.get("total_llm_calls"),
                            "duration_seconds": r.get("duration_seconds"), "error": r.get("error")})
write("agent_runs", ag_rows)

# training data (messages kept as JSON text: heterogeneous content)
TD = R / "results/training_data"
for name, fn in (("sft", "edit_sft_v2.jsonl"), ("selfdistill", "selfdistill_v2.jsonl"),
                 ("selfdistill_nothink", "selfdistill_nothink_v2.jsonl"), ("dpo", "pref_dpo_v2.jsonl")):
    rows = jl(TD / fn)
    for r in rows:
        r["messages"] = json.dumps(r["messages"], ensure_ascii=False)
    write(name, rows)

# raw files, byte-identical
RAW = OUT / "raw"
if RAW.exists():
    shutil.rmtree(RAW)
RAW.mkdir()
for item in sorted(R.iterdir()):
    if item.name in ("code", "dataset-metadata.json") or (a.no_graphs and item.name == "graphs"):
        continue
    (shutil.copytree if item.is_dir() else shutil.copy2)(item, RAW / item.name)
man = []
for p in sorted(RAW.rglob("*")):
    if p.is_file():
        man.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(RAW)}")
(OUT / "raw_sha256.txt").write_text("\n".join(man) + "\n")
print("raw files:", len(man))
