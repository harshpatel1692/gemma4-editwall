#!/usr/bin/env python3
"""Build the ERS v4 candidate pool per task: v3 generation (agent patch, edits, revisions, extra edits/tests) +
patches from every other agent configuration of the same model + thinking-mode edits/tests (E4B), without new
generation. Writes runs/paper/grid/ers_<m>_v4/gen/*.json and seeds sel/ with the v3 records (grade cache).
Usage: python3 -I scripts/paper/ers_merge_v4.py e4b|e2b [v5]   (v5: also adds ers_<m>_think8 thinking edits/tests, seeds sel from v4)"""
import glob, json, shutil, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]; G = R / "runs/paper/grid"
m = sys.argv[1]; ver = sys.argv[2] if len(sys.argv) > 2 else "v4"
v3, out = G / f"ers_{m}_agent", G / f"ers_{m}_{ver}"
prior_sel = G / f"ers_{m}_v4" / "sel" if ver == "v5" else v3 / "sel"
(out / "gen").mkdir(parents=True, exist_ok=True); (out / "sel").mkdir(parents=True, exist_ok=True)
def patch_of(run, iid):
    for p in sorted(glob.glob(str(G / run / "*" / "patches" / f"{iid}.patch")), reverse=True):  # latest resumed part first
        return open(p).read()
    return ""
cfgs = sorted({Path(d).name for d in glob.glob(str(G / f"{m}_*")) if Path(d).is_dir()} - {f"{m}_bf"})
think = G / f"ers_{m}_think" / "gen"
n = 0
for gp in sorted((v3 / "gen").glob("*.json")):
    g = json.loads(gp.read_text()); iid = g["instance_id"]
    if "region" not in g: continue
    g["agent_patches"] = {c[len(m) + 1:]: patch_of(c, iid) for c in cfgs}
    g["edits_think"], g["tests_think"] = [], []
    for tdir in [think] + ([G / f"ers_{m}_think8" / "gen"] if ver == "v5" else []):
        tp = tdir / gp.name
        if tp.exists():
            t = json.loads(tp.read_text())
            if t.get("region") == g["region"]:
                g["edits_think"] += t.get("edits_raw", []); g["tests_think"] += t.get("tests_raw", [])
    g["version"] = 5 if ver == "v5" else 4
    (out / "gen" / gp.name).write_text(json.dumps(g))
    sp = prior_sel / gp.name
    if sp.exists(): shutil.copy2(sp, out / "sel" / gp.name)
    n += 1
print(f"{m}: {n} tasks, agent configs {cfgs}, think edits {'yes' if think.exists() else 'no'} -> {out}")
