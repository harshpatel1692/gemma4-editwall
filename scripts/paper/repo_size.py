#!/usr/bin/env python3
"""Repository size per task: non-test Python files and lines in each snapshot. Writes paper/results/repo_size.json
(pool tasks, per task) and, when the competition data is present locally, the aggregate medians of its 129 public
tasks (aggregates only; competition data is not redistributed).
Usage: python3 -I scripts/paper/repo_size.py"""
import glob, json, statistics as st, sys, tarfile
from pathlib import Path

R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "tools"))
import locate  # noqa: E402


def size(tgz):
    nf = nl = 0
    with tarfile.open(tgz, "r|gz") as tf:
        for m in tf:
            n = m.name[2:] if m.name.startswith("./") else m.name
            if m.isfile() and n.endswith(".py") and not n.startswith(".git/") and not locate.TEST_RE.search(n):
                nf += 1; nl += tf.extractfile(m).read().count(b"\n")
    return {"files": nf, "lines": nl}


out = {"pool": {Path(p).stem: size(p) for p in sorted(glob.glob(str(R / "tasks/pools/*/snapshots/*.tgz")))}}
verified = {json.loads(l)["instance_id"] for f in glob.glob(str(R / "tasks/pools/*/verified.jsonl")) for l in open(f)}
out["pool"] = {i: v for i, v in out["pool"].items() if i in verified}
pub = sorted(glob.glob(str(R / "competition_description/competition_data/snapshots/*.tgz")))
if pub:
    s = [size(p) for p in pub]
    out["competition_public"] = {"tasks": len(s), "median_files": st.median(x["files"] for x in s), "median_lines": st.median(x["lines"] for x in s)}
p100 = (R / "infra/aws/paper/tasksets/pool100.txt").read_text().split()
out["test_split"] = {"tasks": len(p100), "median_files": st.median(out["pool"][i]["files"] for i in p100),
                     "median_lines": st.median(out["pool"][i]["lines"] for i in p100)}
(R / "paper/results/repo_size.json").write_text(json.dumps(out, indent=1))
print({k: v for k, v in out.items() if k != "pool"}, "pool tasks:", len(out["pool"]))
