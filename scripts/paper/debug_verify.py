#!/usr/bin/env python3
"""Print the full verification output of ONE task with the gold (or empty) patch. Debug aid for pool building.
Usage: .venv/bin/python -I scripts/paper/debug_verify.py POOL INSTANCE_ID [--empty]"""
import asyncio, sys, tempfile, time
from pathlib import Path
from adk_submission import ModelRegistry
from swegemma.config import EvalConfig
from swegemma.harness.verification import verify_task
from swegemma.models import load_tasks
from swegemma.sandbox import ContainerConfig, ContainerManager

pool, iid = Path(sys.argv[1]).resolve(), sys.argv[2]
(pool / ".sp_cache").mkdir(exist_ok=True); tempfile.tempdir = str(pool / ".sp_cache")
task = next(t for t in load_tasks(pool / "tasks.jsonl") if t.instance_id == iid)
cfg = EvalConfig(tasks_path=pool / "tasks.jsonl", snapshots_dir=pool / "snapshots", results_dir=Path("/tmp/dbg_results"),
                 submission_dir=pool, models=ModelRegistry(), sandbox="docker", verification_timeout_seconds=300,
                 wheels_dir=pool / "wheels")
mgr = ContainerManager(ContainerConfig(image="swebench-sandbox:latest", network_mode="none"))
res = asyncio.run(verify_task(mgr, cfg, task, pool / "snapshots" / f"{iid}.tgz",
                              agent_patch="" if "--empty" in sys.argv else task.patch, start_time=time.perf_counter()))
print("RESOLVED", res.resolved, "EXIT", res.test_exit_code, "ERROR", res.error)
print(res.test_output)
