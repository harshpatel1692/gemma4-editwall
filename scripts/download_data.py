#!/usr/bin/env python3
"""Download the released data into ./data (the layout every script reads).

  python scripts/download_data.py                 # main dataset, raw files (650 MB): tasks, results, graphs, ...
  python scripts/download_data.py --no-graphs     # without the 444 call graphs (about 300 MB)
  python scripts/download_data.py --snapshots     # also the 444 repository snapshots (15 GB) into data/snapshots
  python scripts/download_data.py --snapshots --only click_2680,attrs_1172

Source: huggingface.co/datasets/harshpatel2898/sound-swe-tasks (+ -snapshots). The same files are on Kaggle as
harshpatel1692/sound-swe-tasks-small-agents (unzip it into ./data instead if you prefer).
"""
import argparse, shutil
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "harshpatel2898/sound-swe-tasks"
SNAPS = "harshpatel2898/sound-swe-tasks-snapshots"
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data"))
ap.add_argument("--no-graphs", action="store_true")
ap.add_argument("--snapshots", action="store_true")
ap.add_argument("--only", help="comma-separated instance ids (snapshots)")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
cache = out / ".hf"
allow = ["raw/*"]
ignore = ["raw/graphs/*"] if a.no_graphs else None
snapshot_download(REPO, repo_type="dataset", local_dir=cache, allow_patterns=allow, ignore_patterns=ignore)
for item in (cache / "raw").iterdir():
    dst = out / item.name
    if dst.exists():
        shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
    shutil.move(str(item), dst)
shutil.rmtree(cache)
print("data ->", out)
if a.snapshots:
    pats = [f"snapshots/{i}.tgz" for i in a.only.split(",")] if a.only else ["snapshots/*"]
    snapshot_download(SNAPS, repo_type="dataset", local_dir=out, allow_patterns=pats)
    print("snapshots ->", out / "snapshots")
