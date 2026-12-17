#!/usr/bin/env python3
"""Stage 2 of the task-pool pipeline: list merged PRs that look like SWE tasks.

A candidate PR touches at least one non-test source .py file and at least one test file, stays small,
and was created on or after --since. Output: one JSON line per candidate in <out>/<owner>__<repo>.jsonl.
Uses the GitHub GraphQL API through the authenticated `gh` CLI. No compute spend.

Usage: python3 tasks/mine_prs.py --out tasks/candidates pallets/click pallets/werkzeug ...
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

QUERY = """
query($owner:String!, $name:String!, $cursor:String) {
  repository(owner:$owner, name:$name) {
    pullRequests(states:MERGED, first:50, after:$cursor, orderBy:{field:CREATED_AT, direction:DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number title body createdAt mergedAt baseRefOid headRefOid
        mergeCommit { oid }
        additions deletions changedFiles
        files(first:60) { nodes { path additions deletions } }
        closingIssuesReferences(first:3) { nodes { number title body } }
      }
    }
  }
}
"""

TEST_RE = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")
SKIP_SRC_RE = re.compile(r"(^|/)(docs?|examples?|benchmarks?|scripts?|\.github)/")


def classify(path: str) -> str:
    if TEST_RE.search(path):
        return "test"
    if path.endswith(".py") and not SKIP_SRC_RE.search(path):
        return "src"
    return "other"


def gh_graphql(owner: str, name: str, cursor: str | None) -> dict:
    cmd = ["gh", "api", "graphql", "-f", f"query={QUERY}", "-F", f"owner={owner}", "-F", f"name={name}"]
    if cursor:
        cmd += ["-F", f"cursor={cursor}"]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip()[:500])
    return json.loads(res.stdout)["data"]["repository"]["pullRequests"]


def keep(pr: dict, args: argparse.Namespace) -> dict | None:
    if pr["createdAt"][:10] < args.since:
        return None
    files = pr["files"]["nodes"] if pr.get("files") else []
    if not files or pr["changedFiles"] > len(files):
        return None  # truncated file list: too big anyway
    src = [f for f in files if classify(f["path"]) == "src"]
    tests = [f for f in files if classify(f["path"]) == "test" and f["path"].endswith(".py")]
    if not src or not tests:
        return None
    src_lines = sum(f["additions"] + f["deletions"] for f in src)
    if len(src) > args.max_src_files or src_lines > args.max_src_lines:
        return None
    issues = (pr.get("closingIssuesReferences") or {}).get("nodes") or []
    return {
        "number": pr["number"],
        "title": pr["title"],
        "created_at": pr["createdAt"],
        "base_commit": pr["baseRefOid"],
        "merge_commit": (pr.get("mergeCommit") or {}).get("oid"),
        "src_files": [f["path"] for f in src],
        "test_files": [f["path"] for f in tests],
        "src_lines": src_lines,
        "has_issue": bool(issues),
        "problem_statement": (
            "\n\n".join(f"{i['title']}\n\n{i['body'] or ''}".strip() for i in issues)
            if issues
            else f"{pr['title']}\n\n{pr['body'] or ''}".strip()
        ),
    }


def mine(repo: str, args: argparse.Namespace) -> tuple[int, list[dict]]:
    owner, name = repo.split("/", 1)
    cursor, seen, out = None, 0, []
    while True:
        page = gh_graphql(owner, name, cursor)
        stop = False
        for pr in page["nodes"]:
            seen += 1
            if pr["createdAt"][:10] < args.since:
                stop = True
                break
            if (c := keep(pr, args)) is not None:
                out.append(c)
        if stop or not page["pageInfo"]["hasNextPage"] or seen >= args.max_prs:
            return seen, out
        cursor = page["pageInfo"]["endCursor"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("repos", nargs="+", help="owner/name")
    ap.add_argument("--out", default="tasks/candidates")
    ap.add_argument("--since", default="2022-01-01")
    ap.add_argument("--max-prs", type=int, default=2000)
    ap.add_argument("--max-src-files", type=int, default=5)
    ap.add_argument("--max-src-lines", type=int, default=300)
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{'repo':40} {'merged PRs seen':>15} {'candidates':>10} {'with issue':>10}")
    for repo in args.repos:
        try:
            seen, cands = mine(repo, args)
        except Exception as e:  # keep going across repos
            print(f"{repo:40} ERROR {e}", file=sys.stderr)
            continue
        path = out_dir / f"{repo.replace('/', '__')}.jsonl"
        path.write_text("".join(json.dumps(c) + "\n" for c in cands))
        print(f"{repo:40} {seen:>15} {len(cands):>10} {sum(c['has_issue'] for c in cands):>10}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
