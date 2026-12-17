#!/usr/bin/env python3
"""ERS v6 pool = v5 pool + v6 generation (hypothesis-conditioned edits, plain thinking edits, AssertFlip tests).
Seeds sel/ from v5 (grade cache). Usage: python3 -I scripts/paper/ers_merge_v6.py e4b|e2b"""
import json, shutil, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]; G = R / "runs/paper/grid"
m = sys.argv[1]
v5, v6g, out = G / f"ers_{m}_v5", G / f"ers6_{m}", G / f"ers_{m}_v6"
(out / "gen").mkdir(parents=True, exist_ok=True); (out / "sel").mkdir(parents=True, exist_ok=True)
n = add = 0
for gp in sorted((v5 / "gen").glob("*.json")):
    g = json.loads(gp.read_text())
    if "region" not in g: continue
    x = v6g / "gen" / gp.name
    if x.exists():
        v = json.loads(x.read_text())
        if v.get("region") == g["region"]:
            g["edits_hyp"], g["edits_v6"], g["tests_v6"] = v.get("edits_hyp", []), v.get("edits_v6", []), v.get("tests_v6", [])
            g["hypotheses"] = v.get("hypotheses", []); add += 1
    g["version"] = 6
    (out / "gen" / gp.name).write_text(json.dumps(g))
    sp = G / f"ers_{m}_v4" / "sel" / gp.name  # complete grade cache (v5 selection was cut short by spot reclaims)
    if sp.exists(): shutil.copy2(sp, out / "sel" / gp.name)
    n += 1
print(f"{m}: {n} tasks, v6 fields added to {add} -> {out}")
