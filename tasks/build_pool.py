#!/usr/bin/env python3
"""Stage 3 of the task-pool pipeline: turn mined PR candidates for ONE repo into a harness-format pool.

For each candidate PR: fetch refs/pull/N/head, set base_commit = merge-base(baseRefOid, head), split the PR diff
into `patch` (non-test .py source files) and `test_patch` (test files), and write a snapshot .tgz that matches the
public ones (repo contents + .git rooted at ./, single branch `main` at base_commit, no future objects).
Then build a py3.13 wheels dir for the repo's runtime + test deps inside the sandbox image (network on).

Output: <pool>/{tasks.jsonl, snapshots/, wheels/, sandbox/setup.py}. Verification is a separate stage
(tasks/verify_pool.py). Runs locally with Docker; no paid compute.

Usage: python3 tasks/build_pool.py pallets/click --candidates tasks/candidates --out tasks/pools --limit 10
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMP = ROOT / "competition_description" / "competition_data"
TEST_RE = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")
SKIP_SRC_RE = re.compile(r"(^|/)(docs?|examples?|benchmarks?|scripts?|\.github)/")


def sh(cmd: list[str], cwd: Path | None = None, check: bool = True) -> str:
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}\n{res.stderr[-800:]}")
    return res.stdout


def split_diff(diff: str) -> tuple[str, str]:
    """Split a unified diff into (source patch, test patch); drop non-.py non-test files."""
    chunks = re.split(r"(?=^diff --git )", diff, flags=re.M)
    src, tests = [], []
    for ch in chunks:
        m = re.match(r"diff --git a/(\S+) b/(\S+)", ch)
        if not m:
            continue
        path = m.group(2)
        if TEST_RE.search(path):
            tests.append(ch)
        elif path.endswith(".py") and not SKIP_SRC_RE.search(path):
            src.append(ch)
    return "".join(src), "".join(tests)


def ensure_clone(repo: str, cache: Path) -> Path:
    d = (cache / repo.replace("/", "__")).resolve()
    if not d.exists():
        sh(["git", "clone", "--quiet", "--no-tags", f"https://github.com/{repo}.git", str(d)])
    return d


def build_snapshot(clone: Path, base: str, out_tgz: Path) -> None:
    try:
        build_snapshot_fastexport(clone, base, out_tgz)
    except RuntimeError as e:
        if "ident string" not in str(e):  # fast-import rejects malformed old author lines (e.g. werkzeug 2010)
            raise
        build_snapshot_clone(clone, base, out_tgz)


def build_snapshot_clone(clone: Path, base: str, out_tgz: Path) -> None:
    """Fallback: single-branch clone of a temp branch at `base` (same reachable history, original commit ids)."""
    tmp_branch = f"snap-{base[:12]}"
    sh(["git", "branch", "-f", tmp_branch, base], cwd=clone)
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td) / "ws"
        sh(["git", "clone", "--quiet", "--no-tags", "--single-branch", "--branch", tmp_branch, f"file://{clone}", str(ws)])
        sh(["git", "branch", "-m", tmp_branch, "main"], cwd=ws)
        sh(["git", "remote", "remove", "origin"], cwd=ws)
        sh(["git", "gc", "--quiet", "--prune=now"], cwd=ws)
        with tarfile.open(out_tgz, "w:gz") as tf:
            tf.add(ws, arcname=".")


def build_snapshot_fastexport(clone: Path, base: str, out_tgz: Path) -> None:
    """Fresh repo containing history up to `base` only, on branch main, archived from ./ like the public ones."""
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td) / "ws"
        sh(["git", "init", "--quiet", "-b", "main", str(ws)])
        export = subprocess.run(["git", "fast-export", "--reencode=yes", base], cwd=clone, capture_output=True)
        if export.returncode != 0:
            raise RuntimeError(export.stderr.decode()[-500:])
        # fast-export names the ref after the commit-ish; import then point main at the imported tip.
        imp = subprocess.run(["git", "fast-import", "--quiet", "--export-marks=marks"], cwd=ws, input=export.stdout,
                             capture_output=True)
        if imp.returncode != 0:
            raise RuntimeError(imp.stderr.decode()[-500:])
        tip = sh(["git", "for-each-ref", "--format=%(objectname)", "--count=1"], cwd=ws).strip()
        if not tip:  # unnamed ref: take the last mark
            tip = (ws / "marks").read_text().split()[-1]
        for ref in sh(["git", "for-each-ref", "--format=%(refname)"], cwd=ws).split():
            if ref != "refs/heads/main":
                sh(["git", "update-ref", "-d", ref], cwd=ws)
        sh(["git", "update-ref", "refs/heads/main", tip], cwd=ws)
        sh(["git", "checkout", "--quiet", "-f", "main"], cwd=ws)
        (ws / "marks").unlink(missing_ok=True)
        sh(["git", "gc", "--quiet", "--prune=now"], cwd=ws)
        with tarfile.open(out_tgz, "w:gz") as tf:
            tf.add(ws, arcname=".")


def prefetch(clone: Path, cands: list[dict]) -> None:
    """Fetch every PR head (and base commits not on a branch) once, before the parallel snapshot stage."""
    sh(["git", "fetch", "--quiet", "origin", "+refs/pull/*/head:refs/pr/*"], cwd=clone)
    have = set(sh(["git", "rev-list", "--all"], cwd=clone).split())
    for c in cands:
        if c["base_commit"] not in have:
            sh(["git", "fetch", "--quiet", "origin", c["base_commit"]], cwd=clone, check=False)


def build_task(repo: str, clone: Path, cand: dict, snap_dir: Path) -> dict | None:
    n = cand["number"]
    head = f"refs/pr/{n}"
    base = sh(["git", "merge-base", cand["base_commit"], head], cwd=clone).strip()
    patch, test_patch = split_diff(sh(["git", "diff", "--binary", base, head], cwd=clone))
    if not patch.strip() or not test_patch.strip():
        return None
    iid = f"{repo.split('/')[1].replace('-', '_').lower()}_{n}"
    build_snapshot(clone, base, snap_dir / f"{iid}.tgz")
    return {
        "instance_id": iid,
        "repo": repo,
        "base_commit": base,
        "patch": patch,
        "test_patch": test_patch,
        "problem_statement": cand["problem_statement"],
        "hints_text": "",
        "created_at": cand["created_at"],
    }


WHEEL_SCRIPT = r"""
set -e
cd /workspace
pip install -q -U pip >/dev/null
pip install -q -e . >/dev/null 2>&1 || true
for x in test tests testing dev; do pip install -q -e ".[$x]" >/dev/null 2>&1 && break || true; done
extras=$(python - <<'EOF2'
import tomllib
try: print(",".join(tomllib.load(open("pyproject.toml","rb"))["project"].get("optional-dependencies", {})))
except Exception: print("")
EOF2
)
[ -n "$extras" ] && { pip install -q -e ".[$extras]" >/dev/null 2>&1 || for x in ${extras//,/ }; do pip install -q -e ".[$x]" >/dev/null 2>&1 || true; done; }
for g in test tests testing dev; do pip install -q --group "$g" >/dev/null 2>&1 || true; done
for r in $(ls requirements*/*test*.txt requirements*test*.txt test*requirements*.txt requirements/tests*.in requirements.txt requirements-dev.txt requirements/dev*.txt 2>/dev/null); do
  pip install -q -r "$r" >/dev/null 2>&1 || true
done
pip install -q pytest >/dev/null 2>&1 || true
self=$(python - <<'EOF'
import tomllib,re
try: print(re.sub(r"[-_.]+","-",tomllib.load(open("pyproject.toml","rb"))["project"]["name"]).lower())
except Exception: print("")
EOF
)
pip freeze --exclude-editable | grep -v '^-e ' | grep -viE "^(${self:-__none__})==" > /tmp/req.txt || true
pip wheel -q --no-deps -w /out -r /tmp/req.txt
"""


def build_wheels(snapshot_tgz: Path, wheels_dir: Path) -> None:
    """Install the repo + test deps in the sandbox image (network on) and export them as wheels."""
    wheels_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        ws = Path(td) / "ws"
        ws.mkdir()
        with tarfile.open(snapshot_tgz) as tf:
            tf.extractall(ws, filter="fully_trusted")
        sh(["docker", "run", "--rm", "-v", f"{ws}:/workspace", "-v", f"{wheels_dir.resolve()}:/out",
            "swebench-sandbox:latest", "bash", "-c", WHEEL_SCRIPT])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--candidates", default="tasks/candidates")
    ap.add_argument("--out", default="tasks/pools")
    ap.add_argument("--cache", default="tasks/cache/repos")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--since", default="2023-06-01")
    ap.add_argument("--workers", type=int, default=4, help="parallel snapshot builds")
    ap.add_argument("--wheels-only", action="store_true", help="rebuild wheels/ for an existing pool (no snapshots)")
    args = ap.parse_args()

    cands = [json.loads(l) for l in (Path(args.candidates) / f"{args.repo.replace('/', '__')}.jsonl").open()]
    cands = [c for c in cands if c["created_at"][:10] >= args.since]
    if args.limit:
        cands = cands[: args.limit]
    pool = Path(args.out) / args.repo.replace("/", "__")
    snaps = pool / "snapshots"
    snaps.mkdir(parents=True, exist_ok=True)
    (pool / "sandbox").mkdir(exist_ok=True)
    shutil.copy(COMP / "sandbox" / "setup.py", pool / "sandbox" / "setup.py")
    if args.wheels_only:  # env-repair pass: rebuild wheels from the newest existing snapshot
        rows = [json.loads(l) for l in (pool / "tasks.jsonl").open()]
        newest = max(rows, key=lambda r: r["created_at"])
        old = pool / "wheels"
        if old.exists():
            shutil.move(str(old), str(pool / "wheels_v1"))
        build_wheels(snaps / f"{newest['instance_id']}.tgz", pool / "wheels")
        print(f"{args.repo}: wheels rebuilt, {len(list((pool / 'wheels').glob('*.whl')))} wheels -> {pool}")
        return 0
    clone = ensure_clone(args.repo, Path(args.cache))
    prefetch(clone, cands)

    def one(c: dict):
        try:
            return c, build_task(args.repo, clone, c, snaps), None
        except Exception as e:  # noqa: BLE001 - every failure becomes a reject record
            return c, None, f"build: {str(e)[:200]}"

    rows, rejects = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for c, row, err in ex.map(one, cands):
            if err or row is None:
                rejects.append({"number": c["number"], "reason": err or "empty src or test patch after split"})
                continue
            rows.append(row)
            print(f"built {row['instance_id']}", flush=True)
    (pool / "tasks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (pool / "build_rejects.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rejects))

    if rows:  # wheels from the newest snapshot; older tasks that break get filtered by verification
        newest = max(rows, key=lambda r: r["created_at"])
        build_wheels(snaps / f"{newest['instance_id']}.tgz", pool / "wheels")
    print(f"{args.repo}: {len(rows)} built, {len(rejects)} rejected, "
          f"{len(list((pool / 'wheels').glob('*.whl'))) if (pool / 'wheels').exists() else 0} wheels -> {pool}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
