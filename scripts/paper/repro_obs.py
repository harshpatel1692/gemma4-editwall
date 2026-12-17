#!/usr/bin/env python3
"""Execution-grounded issue context: run the code snippets in each issue on the UNFIXED code, in a sandbox built like the
agent's (harness wheels, editable install, network off), and record what actually happens (stdout/stderr tail, exit code).
Output runs/paper/repro_obs/<iid>.json, consumed by ERS v7 prompts. Hidden tests are never used.
Usage: .venv/bin/python -I scripts/paper/repro_obs.py --ids infra/aws/paper/tasksets/pool100.txt [--concurrency 4]"""
import argparse, asyncio, json, re, sys, tempfile
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts" / "paper")); import ers  # noqa: E402

def blocks(t: str) -> list[str]:
    out = []
    for b in re.findall(r"```(?:python|py|pycon|python3)?\s*\n(.*?)```", t, re.S):
        if ">>>" in b:
            b = "\n".join(l[4:] if l.startswith((">>> ", "... ")) else "" for l in b.splitlines())
        if re.search(r"^\s*(import|from)\s+\w|\w+\(", b, re.M) and not re.search(r"^\s*(\$|pip |Traceback)", b, re.M):
            out.append(b.strip())
    return out[:2]

async def one(row, pool_root, sem):
    from adk_submission import ModelRegistry
    from swegemma.config import EvalConfig
    from swegemma.harness.container_setup import extract_snapshot, setup_container_wheels, setup_container_workspace
    from swegemma.sandbox import ContainerConfig, ContainerManager, sandbox_start, sandbox_stop
    iid = row["instance_id"]; bs = blocks(row["problem_statement"])
    out = {"instance_id": iid, "n_blocks": len(bs), "runs": []}
    if not bs:
        return out
    pdir = Path(pool_root) / row["repo"].replace("/", "__")
    cfg = EvalConfig(tasks_path=pdir / "tasks.jsonl", snapshots_dir=pdir / "snapshots", results_dir=Path("/tmp/repro_obs_res"),
                     submission_dir=pdir, models=ModelRegistry(), sandbox="docker", verification_timeout_seconds=300, wheels_dir=pdir / "wheels")
    snap = Path("/tmp/poolsnaps") / f"{iid}.tgz"
    async with sem:
        tempfile.tempdir = str((pdir / ".sp_cache").resolve())
        docker = ContainerManager(ContainerConfig(image="swebench-sandbox:latest", network_mode="none"))
        cid = await sandbox_start(docker)
        try:
            await asyncio.to_thread(setup_container_wheels, docker, cid, cfg)
            await asyncio.to_thread(extract_snapshot, docker, cid, snap)
            await asyncio.to_thread(setup_container_workspace, docker, cid, row["repo"], config=cfg)
            for j, b in enumerate(bs):
                with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
                    f.write(b); hp = f.name
                await asyncio.to_thread(docker.copy_to, cid, Path(hp), "/tmp/")
                code, o = await ers.run(docker, cid, f"cd /workspace && timeout 30 python /tmp/{Path(hp).name} 2>&1 | tail -40", 60)
                out["runs"].append({"snippet": b[:1500], "output": o[-1500:], "exit": code})
        except Exception as e:  # noqa: BLE001
            out["error"] = str(e)[:300]
        finally:
            await sandbox_stop(docker, cid)
    return out

async def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ids", required=True); ap.add_argument("--tasks", default="/tmp/pool_verified.jsonl")
    ap.add_argument("--pool-root", default=str(R / "tasks/pools")); ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out", default=str(R / "runs/paper/repro_obs")); a = ap.parse_args()
    ids = set(open(a.ids).read().split()); rows = [json.loads(l) for l in open(a.tasks) if json.loads(l)["instance_id"] in ids]
    Path(a.out).mkdir(parents=True, exist_ok=True); sem = asyncio.Semaphore(a.concurrency)
    async def go(r):
        p = Path(a.out) / f"{r['instance_id']}.json"
        if p.exists(): return
        res = await one(r, a.pool_root, sem); p.write_text(json.dumps(res))
        print(r["instance_id"], res["n_blocks"], [x["exit"] for x in res["runs"]], res.get("error", ""), flush=True)
    await asyncio.gather(*(go(r) for r in rows))

if __name__ == "__main__":
    asyncio.run(main())
