"""Real-data check (slow, not part of the unit suite): rebuild candidates from stored ERS generation records with the
local task snapshots, apply every candidate patch with real git, and compare the old and current ers.py.
Usage: .venv/bin/python -I tests/paper/check_real_patches.py RUN_DIR [N_TASKS] [OLD_ERS_PY]"""
import glob, importlib.util, json, random, subprocess, sys, tempfile
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts" / "paper")); sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R / "tools"))
import ers  # noqa: E402
run, n = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 40
old = None
if len(sys.argv) > 3:
    spec = importlib.util.spec_from_file_location("ers_old", sys.argv[3]); old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
snaps = {Path(p).stem: p for p in glob.glob(str(R / "tasks/pools/*/snapshots/*.tgz"))}
gens = sorted(glob.glob(str(run / "gen" / "*.json"))); random.Random(0).shuffle(gens)
st = {"tasks": 0, "cands": 0, "apply_fail": 0, "content_mismatch": 0, "old_only": 0, "new_only": 0, "patch_changed": 0, "same": 0}
bad = []
for gp in gens[:n]:
    g = json.load(open(gp)); iid = g["instance_id"]
    if "region" not in g or iid not in snaps: continue
    reg = g["region"]; src = ers.read_files(Path(snaps[iid]), want={reg["path"]})[reg["path"]]
    cands, _ = ers.gen_candidates(g, reg, src); st["tasks"] += 1
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); f = d / reg["path"]; f.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q"], cwd=d, check=True)
        for lab, patch, new in cands:
            if lab == "agent" or lab.startswith("a_"): continue
            st["cands"] += 1
            f.write_bytes(src.encode()); (d / "p.patch").write_text(patch)
            r = subprocess.run(["git", "apply", "--whitespace=nowarn", "p.patch"], cwd=d, capture_output=True, text=True)
            if r.returncode:
                st["apply_fail"] += 1; bad.append((iid, lab, r.stderr[:120])); continue
            if new is not None:
                lines = ers.src_lines(src)
                want = ers.src_lines(new) if lab.startswith("f") else lines[: reg["start"] - 1] + ers.src_lines(new) + lines[reg["end"]:]
                if ers.src_lines(f.read_bytes().decode()) != want:
                    st["content_mismatch"] += 1; bad.append((iid, lab, "content"))
    if old:
        oc, _ = old.gen_candidates(g, reg, src)
        o = {l: p for l, p, _ in oc}; nw = {l: p for l, p, _ in cands}
        st["old_only"] += len(set(o) - set(nw)); st["new_only"] += len(set(nw) - set(o))
        for l in set(o) & set(nw):
            st["patch_changed" if o[l] != nw[l] else "same"] += 1
print(json.dumps(st)); print(bad[:8])
