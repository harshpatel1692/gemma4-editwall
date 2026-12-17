#!/usr/bin/env python3
"""Offline check of tools/locate.py on the public tasks: does the code the reference fix changes rank near the top?

For each task: read the snapshot .tgz (no extraction, nothing executed), index its non-test .py files with locate,
rank against problem_statement, and compare with the gold units = innermost definitions containing the lines the
gold patch changes (pre-image line numbers; a pure insertion anchors to the line before it).
Reports function-level hit@1/5/10 (exact unit, and lenient = overlapping a gold line range in the same file),
file-level hit@1/3/5, per repo, and the number of tasks whose gold code is in a brand-new file (unreachable).

Usage: python3 -I scripts/eval_locate.py [--tasks competition_description/competition_data/tasks.jsonl]
       [--snapshots competition_description/competition_data/snapshots] [--ids evalsets/x.txt] [--out runs/locate_eval.jsonl]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import locate  # noqa: E402


def changed_lines(patch: str) -> dict[str, set[int]]:
    """Pre-image line numbers touched by a unified diff, per file (new files map to an empty set).
    Hunk bodies are consumed by the line counts in their @@ header, so file headers ("--- a/x", "+++ b/x") are never
    read as removed/added lines (the old parser recorded a phantom change at line 1 of every file via "+++"), and body
    lines that happen to start with "--"/"++" are never read as headers. An added line is attributed to the old line
    it is inserted before (max(1, old - 1) after the preceding context, as before)."""
    out: dict[str, set[int]] = defaultdict(set)
    path = None
    old = rem_old = rem_new = 0
    for line in patch.splitlines():
        if rem_old > 0 or rem_new > 0:  # inside a hunk body
            if line.startswith("\\"):
                continue
            tag = line[:1]
            if tag == "-":
                if path is not None:
                    out[path].add(old)
                old += 1; rem_old -= 1
            elif tag == "+":
                if path is not None:
                    out[path].add(max(1, old - 1))
                rem_new -= 1
            else:  # context (" " or an empty line from stripped trailing whitespace)
                old += 1; rem_old -= 1; rem_new -= 1
            continue
        if line.startswith("diff --git "):
            path = None
        elif line.startswith("--- "):
            p = line[4:].strip().split("\t")[0]
            path = None if p == "/dev/null" else re.sub(r"^a/", "", p)
            if path:
                out.setdefault(path, set())
        elif line.startswith("+++ "):
            if path is None:  # new file: unreachable for an index of existing code
                out.setdefault(re.sub(r"^b/", "", line[4:].strip().split("\t")[0]), set())
        elif line.startswith("@@"):
            m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
            if m:
                old = int(m.group(1))
                rem_old = int(m.group(2)) if m.group(2) is not None else 1
                rem_new = int(m.group(4)) if m.group(4) is not None else 1
                if rem_old == 0:  # pure insertion: "-N,0" means after line N
                    old += 1
    return out


def gold_units(units, lines_by_file):
    gold = set()
    spans = defaultdict(list)
    for path, lines in lines_by_file.items():
        file_units = [u for u in units if u.path == path]
        for ln in lines:
            inside = [u for u in file_units if u.start <= ln <= u.end]
            if inside:
                best = min(inside, key=lambda u: (u.kind == "module", u.end - u.start))
                gold.add((best.path, best.qual))
            spans[path].append(ln)
    return gold, spans


def main() -> int:
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[1] / "competition_description" / "competition_data"
    ap.add_argument("--tasks", default=str(root / "tasks.jsonl"))
    ap.add_argument("--snapshots", default=str(root / "snapshots"))
    ap.add_argument("--ids")
    ap.add_argument("--out", default="runs/locate_eval.jsonl")
    ap.add_argument("--query", choices=["full", "short"], default="full",
                    help="short = title line + code identifiers + quoted strings (what an agent would type)")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.tasks)]
    if a.ids:
        keep = set(open(a.ids).read().split())
        rows = [r for r in rows if r["instance_id"] in keep]
    results = []
    t_all = time.time()
    for r in rows:
        iid = r["instance_id"]
        t0 = time.time()
        files = {}
        with tarfile.open(Path(a.snapshots) / f"{iid}.tgz") as tf:
            for m in tf.getmembers():
                name = m.name[2:] if m.name.startswith("./") else m.name
                if m.isfile() and name.endswith(".py") and not name.startswith(".git/") \
                        and not locate.SKIP_RE.search(name) and not locate.TEST_RE.search(name):
                    files[name] = tf.extractfile(m).read().decode("utf-8", "replace")
        units = locate.build_index(".", files=files)
        t_index = time.time() - t0
        ps = r["problem_statement"]
        if a.query == "short":
            title = locate.clean_issue(ps).strip().splitlines()[0] if ps.strip() else ""
            extra = sorted(locate.code_idents(locate.clean_issue(ps)))[:12] + locate.quoted_strings(ps)[:2]
            ps = title + " " + " ".join(extra)
        ranked = locate.rank(units, ps)
        t_rank = time.time() - t0 - t_index
        lines_by_file = changed_lines(r["patch"])
        src_lines = {p: s for p, s in lines_by_file.items() if not locate.TEST_RE.search(p)}
        gold, spans = gold_units(units, src_lines)
        new_only = bool(src_lines) and all(p not in files for p in src_lines)
        rank_exact = next((i + 1 for i, (_, u) in enumerate(ranked) if (u.path, u.qual) in gold), None)
        rank_len = next((i + 1 for i, (_, u) in enumerate(ranked)
                         if any(u.path == p and any(u.start <= ln <= u.end for ln in lns) for p, lns in spans.items())),
                        None)
        fscore = Counter()
        for s, u in ranked[:40]:
            fscore[u.path] += s
        flist = [p for p, _ in fscore.most_common()]
        rank_file = next((i + 1 for i, p in enumerate(flist) if p in src_lines), None)
        rec = {"instance_id": iid, "repo": iid.split("_")[0], "n_units": len(units), "gold": sorted(map(list, gold)),
               "rank_exact": rank_exact, "rank_lenient": rank_len, "rank_file": rank_file, "new_file_only": new_only,
               "top5": [f"{u.path}:{u.qual}" for _, u in ranked[:5]], "secs_index": round(t_index, 2),
               "secs_rank": round(t_rank, 3)}
        results.append(rec)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(x) + "\n" for x in results))

    def report(name, rs):
        n = len(rs)
        if not n:
            return
        hit = lambda key, k: sum(1 for x in rs if x[key] is not None and x[key] <= k)
        print(f"{name:9} n={n:3}  function exact @1 {hit('rank_exact',1):3} @5 {hit('rank_exact',5):3} "
              f"@10 {hit('rank_exact',10):3} | lenient @5 {hit('rank_lenient',5):3} @10 {hit('rank_lenient',10):3} "
              f"| file @1 {hit('rank_file',1):3} @3 {hit('rank_file',3):3} @5 {hit('rank_file',5):3} "
              f"| gold in new file only {sum(x['new_file_only'] for x in rs)}")

    report("ALL", results)
    for repo in sorted({x["repo"] for x in results}):
        report(repo, [x for x in results if x["repo"] == repo])
    secs = sorted(x["secs_index"] + x["secs_rank"] for x in results)
    print(f"time per task (index+rank, host): median {secs[len(secs)//2]:.2f}s max {secs[-1]:.2f}s; "
          f"units median {sorted(x['n_units'] for x in results)[len(results)//2]}; total {time.time()-t_all:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
