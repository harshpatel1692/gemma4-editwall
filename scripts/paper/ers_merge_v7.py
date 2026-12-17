#!/usr/bin/env python3
"""ERS v7 pool = v6 pool + v7 file-level, execution-grounded edits.
Seeds sel/ from v5 (grade cache). Usage: python3 -I scripts/paper/ers_merge_v7.py e4b|e2b"""
import json, shutil, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]; G = R / "runs/paper/grid"
m = sys.argv[1]
v5, v6g, out = G / f"ers_{m}_v6", G / f"ers7_{m}", G / f"ers_{m}_v7"
(out / "gen").mkdir(parents=True, exist_ok=True); (out / "sel").mkdir(parents=True, exist_ok=True)
n = add = 0
for gp in sorted((v5 / "gen").glob("*.json")):
    g = json.loads(gp.read_text())
    if "region" not in g: continue
    x = v6g / "gen" / gp.name
    if x.exists():
        v = json.loads(x.read_text())
        if v.get("file_path") == g["region"]["path"]:
            g["edits_file"], g["file_path"] = v.get("edits_file", []), v.get("file_path")
            add += 1
    g["version"] = 7
    (out / "gen" / gp.name).write_text(json.dumps(g))
    sp = G / f"ers_{m}_v6" / "sel" / gp.name
    if sp.exists(): shutil.copy2(sp, out / "sel" / gp.name)
    n += 1
print(f"{m}: {n} tasks, v6 fields added to {add} -> {out}")
