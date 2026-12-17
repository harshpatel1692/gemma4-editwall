#!/usr/bin/env python3
"""Stage 4 of the task-pool pipeline: keep only tasks the unmodified scorer can grade.

For each task in <pool>/tasks.jsonl, run swegemma's own `verify_task` (Container B: fresh snapshot, patch,
protected-file reset, test_patch, hermetic pytest + JUnit validation) in the air-gapped sandbox image:
  1. empty patch            -> must NOT resolve (fail-to-pass precondition)
  2. gold patch             -> must resolve
  3. gold patch, second run -> must resolve again (drops flaky tasks)
Writes <pool>/verified.jsonl (kept rows) and <pool>/verify_report.jsonl (one line per task with reasons).

Usage: .venv/bin/python -I tasks/verify_pool.py tasks/pools/pallets__click [--limit N] [--concurrency 2]
Also used on the public set to check the verifier itself: pass competition_description/competition_data.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import tempfile
import sys
import time
from pathlib import Path

from adk_submission import ModelRegistry
from swegemma.config import EvalConfig
from swegemma.harness.verification import verify_task
from swegemma.models import load_tasks
from swegemma.sandbox import ContainerConfig, ContainerManager


async def check(task, pool: Path, cfg: EvalConfig, sem: asyncio.Semaphore) -> dict:
    snap = pool / "snapshots" / f"{task.instance_id}.tgz"
    out = {"instance_id": task.instance_id}
    async with sem:
        mgr = ContainerManager(ContainerConfig(image="swebench-sandbox:latest", network_mode="none"))
        t0 = time.perf_counter()
        for label, patch in (("empty", ""), ("gold", task.patch), ("gold2", task.patch)):
            res = await verify_task(mgr, cfg, task, snap, agent_patch=patch, start_time=time.perf_counter())
            out[label] = {"resolved": bool(res.resolved), "exit": res.test_exit_code, "error": (res.error or "")[:300], "tail": (res.test_output or "")[-1500:],
                          "missing": sorted(set(re.findall(r"No module named '([^']+)'", res.test_output or ""))),
                          "elines": list(dict.fromkeys(re.findall(r"^E\s+(.{0,160})", res.test_output or "", re.M)))[:8]}
            if label == "empty" and res.resolved:
                break  # passes without the fix: unusable, skip gold runs
            if label == "gold" and not res.resolved:
                break
        out["secs"] = round(time.perf_counter() - t0, 1)
    out["keep"] = (not out["empty"]["resolved"]) and out.get("gold", {}).get("resolved", False) \
        and out.get("gold2", {}).get("resolved", False)
    if not out["keep"]:
        out["reason"] = ("passes_without_fix" if out["empty"]["resolved"]
                         else "gold_fails" if not out.get("gold", {}).get("resolved", False)
                         else "flaky")
    print(json.dumps({k: out[k] for k in ("instance_id", "keep", "secs")} | ({"reason": out["reason"]} if not out["keep"] else {})),
          flush=True)
    return out


async def amain(args: argparse.Namespace) -> int:
    pool = Path(args.pool)
    out_dir = Path(args.out) if args.out else pool
    out_dir.mkdir(parents=True, exist_ok=True)
    # swegemma caches the unpacked-wheels tar under tempfile.gettempdir() keyed only by name ("sp_base"), so a
    # stale tar from another wheels dir would be reused. Give each pool its own cache dir.
    cache = pool.resolve() / ".sp_cache"
    cache.mkdir(exist_ok=True)
    tempfile.tempdir = str(cache)
    tasks = load_tasks(pool / "tasks.jsonl")
    if args.task_ids:
        tasks = [t for t in tasks if t.instance_id in set(args.task_ids)]
    if args.limit:
        tasks = tasks[: args.limit]
    cfg = EvalConfig(
        tasks_path=pool / "tasks.jsonl",
        snapshots_dir=pool / "snapshots",
        results_dir=out_dir / "verify_results",
        submission_dir=pool,  # unused by verification
        models=ModelRegistry(),
        sandbox="docker",
        verification_timeout_seconds=300,
        wheels_dir=pool / "wheels" if (pool / "wheels").exists() else None,
    )
    sem = asyncio.Semaphore(args.concurrency)
    results = await asyncio.gather(*(check(t, pool, cfg, sem) for t in tasks))
    rows = {json.loads(l)["instance_id"]: l for l in (pool / "tasks.jsonl").open()}
    (out_dir / "verify_report.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    kept = [rows[r["instance_id"]] for r in results if r["keep"]]
    (out_dir / "verified.jsonl").write_text("".join(kept))
    print(f"kept {len(kept)}/{len(results)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pool")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--task-ids", nargs="*")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--out", help="where reports go (default: the pool dir)")
    return asyncio.run(amain(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
