#!/usr/bin/env python3
"""Stratified sample of verified pool tasks (largest-remainder allocation, >=1 per repo, seed 20261108).
Usage: python3 -I scripts/paper/make_taskset.py N OUT.txt"""
import json, random, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]
n, out = int(sys.argv[1]), Path(sys.argv[2])
by = {p.name: [json.loads(l)["instance_id"] for l in (p / "verified.jsonl").open()]
      for p in sorted((R / "tasks/pools").iterdir()) if (p / "verified.jsonl").exists() and (p / "verified.jsonl").stat().st_size}
tot = sum(map(len, by.values()))
quota = {k: max(1, int(n * len(v) / tot)) for k, v in by.items()}
rem = sorted(by, key=lambda k: -(n * len(by[k]) / tot - int(n * len(by[k]) / tot)))
i = 0
while sum(quota.values()) < n:
    k = rem[i % len(rem)]
    if quota[k] < len(by[k]): quota[k] += 1
    i += 1
rng = random.Random(20261108)
ids = sorted(x for k, v in by.items() for x in rng.sample(sorted(v), min(quota[k], len(v))))
out.write_text("\n".join(ids) + "\n")
print(len(ids), {k.split("__")[1]: quota[k] for k in by})
