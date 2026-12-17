#!/usr/bin/env python3
"""Download the released data into ./data (the layout every script reads).

  python scripts/download_data.py                 # main dataset, raw files (650 MB): tasks, results, graphs, ...
  python scripts/download_data.py --no-graphs     # without the 444 call graphs (about 300 MB)
  python scripts/download_data.py --snapshots     # also the 444 repository snapshots (15 GB) into data/snapshots
  python scripts/download_data.py --snapshots --only click_2680,attrs_1172

  python scripts/download_data.py --source kaggle               # the same files from Kaggle (needs a Kaggle API token)
  python scripts/download_data.py --source kaggle --snapshots   # + snapshots from Kaggle

Sources (identical raw files):
  Hugging Face  huggingface.co/datasets/harshpatel2898/sound-swe-tasks          (+ sound-swe-tasks-snapshots)
  Kaggle        kaggle.com/datasets/harshpatel1692/sound-swe-tasks-small-agents (+ sound-swe-tasks-snapshots)
Kaggle needs `pip install kaggle six` and an API token (~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY).
"""
import argparse, shutil, subprocess, sys
from pathlib import Path

REPO = "harshpatel2898/sound-swe-tasks"
SNAPS = "harshpatel2898/sound-swe-tasks-snapshots"
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data"))
ap.add_argument("--no-graphs", action="store_true")
ap.add_argument("--snapshots", action="store_true")
ap.add_argument("--only", help="comma-separated instance ids (snapshots)")
ap.add_argument("--source", choices=["hf", "kaggle"], default="hf")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

if a.source == "kaggle":
    KG, KGS = "harshpatel1692/sound-swe-tasks-small-agents", "harshpatel1692/sound-swe-tasks-snapshots"

    def kaggle(*args):
        subprocess.run([sys.executable, "-m", "kaggle", *args], check=True)

    kaggle("datasets", "download", "-d", KG, "-p", str(out), "--unzip", "-q")
    for extra in ("code", "dataset-metadata.json"):  # the Kaggle copy also carries the code; this repo has it already
        x = out / extra
        if x.exists():
            shutil.rmtree(x) if x.is_dir() else x.unlink()
    if a.no_graphs:
        shutil.rmtree(out / "graphs", ignore_errors=True)
    print("data ->", out)
    if a.snapshots:
        snap = out / "snapshots"; snap.mkdir(exist_ok=True)
        if a.only:
            for i in a.only.split(","):
                kaggle("datasets", "download", "-d", KGS, "-f", f"{i}.tgz", "-p", str(snap), "-q")
        else:
            kaggle("datasets", "download", "-d", KGS, "-p", str(snap), "--unzip", "-q")
        print("snapshots ->", snap)
    sys.exit(0)

from huggingface_hub import snapshot_download  # noqa: E402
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
