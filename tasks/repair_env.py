#!/usr/bin/env python3
"""Stage 4b: environment-repair pass for a verified pool (the unmodified scorer harness stays unchanged).

For tasks whose gold patch failed in stage 4, add to <pool>/wheels:
  (1) the repo's PEP 517 build requirements ([build-system].requires of the newest snapshot). The harness installs
      the workspace with `pip install --no-index --no-build-isolation --no-deps -e /workspace 2>/dev/null || true`,
      so a missing build backend plugin (setuptools_scm, hatch-vcs, ...) silently leaves the package uninstalled
      and its pytest entry-point plugins unregistered;
  (2) every module reported missing (`No module named X`) in the stage-4 gold runs, mapped to a distribution name.
Downloads run inside the sandbox image (py3.13, network on), then the failed tasks are re-verified into
<pool>/repair1/ and <pool>/verified.jsonl is rewritten as the union.

Usage: .venv/bin/python -I tasks/repair_env.py tasks/pools/agronholm__anyio [--concurrency 4]
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tomllib
from pathlib import Path

MODULE_TO_DIST = {"yaml": "PyYAML", "dateutil": "python-dateutil", "pytest_asyncio": "pytest-asyncio",
                  "typing_extensions": "typing-extensions", "attr": "attrs", "PIL": "Pillow", "OpenSSL": "pyOpenSSL",
                  "jwt": "PyJWT", "magic": "python-magic", "multipart": "python-multipart", "dotenv": "python-dotenv"}


def build_requires(pool: Path, rows: list[dict]) -> list[str]:
    newest = max(rows, key=lambda r: r["created_at"])
    with tarfile.open(pool / "snapshots" / f"{newest['instance_id']}.tgz") as tf:
        try:
            data = tf.extractfile("./pyproject.toml").read()
        except KeyError:
            return []
    try:
        return list(tomllib.load(io.BytesIO(data)).get("build-system", {}).get("requires", []))
    except tomllib.TOMLDecodeError:
        return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pool")
    ap.add_argument("--concurrency", type=int, default=4)
    a = ap.parse_args()
    pool = Path(a.pool).resolve()
    rows = [json.loads(l) for l in (pool / "tasks.jsonl").open()]
    rep = [json.loads(l) for l in (pool / "verify_report.jsonl").open()]
    failed = [r for r in rep if r.get("reason") == "gold_fails"]
    if not failed:
        print(f"{pool.name}: nothing to repair"); return 0
    missing = sorted({m.split(".")[0] for r in failed for m in r.get("gold", {}).get("missing", [])})
    own = {r["repo"].split("/")[1].lower().replace("-", "_") for r in rows}
    dists = [MODULE_TO_DIST.get(m, m.replace("_", "-")) for m in missing if m.lower() not in own]
    breq = build_requires(pool, rows)
    pkgs = sorted(set(dists + breq))
    log = {"pool": pool.name, "failed": len(failed), "missing_modules": missing, "build_requires": breq, "added": []}
    if pkgs:
        before = {p.name for p in (pool / "wheels").glob("*.whl")}
        dl = subprocess.run(["docker", "run", "--rm", "-v", f"{pool / 'wheels'}:/out", "swebench-sandbox:latest", "bash", "-c",
                             " ; ".join(f"pip download -q --only-binary=:all: -d /out '{p}' || pip wheel -q -w /out '{p}'" for p in pkgs)],
                            capture_output=True, text=True)
        log["added"] = sorted({p.name for p in (pool / "wheels").glob("*.whl")} - before)
        log["download_errors"] = dl.stderr[-600:]
    shutil.rmtree(pool / ".sp_cache", ignore_errors=True)  # wheels changed: drop the name-keyed unpacked-wheels tar
    print(json.dumps(log), flush=True)
    (pool / "repair1_log.json").write_text(json.dumps(log, indent=1))
    ids = [r["instance_id"] for r in failed]
    subprocess.run([sys.executable, "-I", str(Path(__file__).with_name("verify_pool.py")), str(pool), "--concurrency",
                    str(a.concurrency), "--out", str(pool / "repair1"), "--task-ids", *ids], check=False)
    kept = {json.loads(l)["instance_id"] for l in (pool / "verified.jsonl").open()}
    kept |= {json.loads(l)["instance_id"] for l in (pool / "repair1" / "verified.jsonl").open()}
    (pool / "verified.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows if r["instance_id"] in kept))
    print(f"{pool.name}: kept {len(kept)}/{len(rows)} after repair1")
    return 0


if __name__ == "__main__":
    sys.exit(main())
