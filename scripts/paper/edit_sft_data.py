#!/usr/bin/env python3
"""Edit-SFT data: one (prompt -> SEARCH/REPLACE edit) pair per verified task OUTSIDE the evaluation set.
Prompt = exactly the ERS edit prompt (system EDIT_SYS + issue + imports + enclosing class + region), region taken from
the reference patch; target = the reference patch's hunks inside the region as SEARCH/REPLACE blocks (3 context
lines), kept only if applying the target to the region reproduces the patched region exactly.
Usage: python3 -I scripts/paper/edit_sft_data.py --tasks /tmp/pool_verified.jsonl --snaps /tmp/poolsnaps \
         --exclude infra/aws/paper/tasksets/pool100.txt --out runs/paper/sft/edit_sft.jsonl"""
import argparse, json, random, re, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts" / "paper")); import ers  # noqa: E402

def hunks(patch, path):
    """[(old_start, old_lines, new_lines)] for one file of a unified diff (prefix-stripped lines)."""
    out, cur, infile = [], None, False
    for l in patch.splitlines():
        if l.startswith("diff --git"):
            infile = l.split(" b/")[-1] == path; cur = None; continue
        if not infile: continue
        m = re.match(r"@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@", l)
        if m:
            cur = [int(m.group(1)), [], []]; out.append(cur); continue
        if cur is None or l.startswith(("---", "+++")): continue
        if l.startswith("\\"): continue
        tag, body = l[:1], l[1:]
        if tag in (" ", "-"): cur[1].append(body)
        if tag in (" ", "+"): cur[2].append(body)
    return out

def hunks_raw(patch, path):
    """Per hunk: (old_start, [(tag, text)]) with tag in ' ', '-', '+'."""
    out, cur, infile = [], None, False
    for l in patch.splitlines():
        if l.startswith("diff --git"):
            infile = l.split(" b/")[-1] == path; cur = None; continue
        if not infile: continue
        m = re.match(r"@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@", l)
        if m:
            cur = [int(m.group(1)), []]; out.append(cur); continue
        if cur is None or l.startswith(("---", "+++", "\\")): continue
        cur[1].append((l[:1], l[1:]))
    return out


def trim(hs, start, end):
    """Drop context lines outside [start, end]; None if any changed line falls outside the region."""
    res = []
    for old_start, lines in hs:
        ln, tagged = old_start, []
        for tag, text in lines:
            tagged.append((ln, tag, text))
            if tag in (" ", "-"): ln += 1
        # '+' lines take the position of the next old line
        if any(t != " " and not (start <= l <= end + 1) for l, t, _ in tagged):
            return None
        while tagged and tagged[0][1] == " " and tagged[0][0] < start: tagged.pop(0)
        while tagged and tagged[-1][1] == " " and tagged[-1][0] > end: tagged.pop()
        if not any(t != " " for _, t, _ in tagged): continue
        first_old = next((l for l, t, _ in tagged if t in (" ", "-")), tagged[0][0])
        res.append((first_old, [x[2] for x in tagged if x[1] in (" ", "-")], [x[2] for x in tagged if x[1] in (" ", "+")]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True); ap.add_argument("--snaps", required=True)
    ap.add_argument("--exclude", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import testset_guard
    rows = [json.loads(l) for l in open(a.tasks)]
    # test IDs + every task (of THIS file or the verified pool) whose issue text equals a test task's
    excl = testset_guard.excluded_ids(Path(a.exclude), rows={**testset_guard.load_rows(), **{r["instance_id"]: r for r in rows}})
    rows = [r for r in rows if r["instance_id"] not in excl]
    stats = {"candidates": len(rows), "kept": 0, "no_region": 0, "hunk_outside_region": 0, "no_roundtrip": 0, "other_files": 0}
    out = []
    for r in rows:
        files = ers.read_files(Path(a.snaps) / f"{r['instance_id']}.tgz")
        reg = ers.region_from_patch(r["patch"], files)
        if reg is None:
            stats["no_region"] += 1; continue
        src_files = {f for f in ers.changed_lines(r["patch"]) if not ers.locate.TEST_RE.search(f)}
        if src_files != {reg["path"]}:
            stats["other_files"] += 1; continue
        hs = trim(hunks_raw(r["patch"], reg["path"]), reg["start"], reg["end"])
        if not hs:
            stats["hunk_outside_region"] += 1; continue
        target = "\n".join(f"<<<<<<< SEARCH\n" + "\n".join(h[1]) + "\n=======\n" + "\n".join(h[2]) + "\n>>>>>>> REPLACE" for h in hs)
        # round trip: target applied to the region == the region after the reference patch
        flines = ers.src_lines(files[reg["path"]])
        new_file = list(flines)
        for h in sorted(hs, key=lambda h: -h[0]):
            new_file[h[0] - 1: h[0] - 1 + len(h[1])] = h[2]
        delta = sum(len(h[2]) - len(h[1]) for h in hs)
        expect = "\n".join(new_file[reg["start"] - 1: reg["end"] + delta])
        got = ers.candidate_region(target, reg["code"])
        if got is None or got.rstrip() != expect.rstrip():
            stats["no_roundtrip"] += 1; continue
        # identical prompt construction to ers.gen_one (keep in sync)
        head = "\n".join(l for l in flines[: reg["start"] - 1] if re.match(r"(from \S+ import|import )", l))[:3000]
        encl = next((flines[i] for i in range(reg["start"] - 2, -1, -1) if re.match(r"class \w", flines[i]) and not flines[i].startswith(" ")), "") \
            if reg["code"].startswith((" ", "\t")) else ""
        ctx = (f"Imports at the top of {reg['path']}:\n```python\n{head}\n```\n" if head else "") + (f"The region is inside: `{encl.strip()}`\n" if encl else "")
        user = (f"Issue:\n{r['problem_statement'][:6000]}\n\n{ctx}Region to rewrite, {reg['path']} lines "
                f"{reg['start']}-{reg['end']}:\n```python\n{reg['code']}\n```\nGive the SEARCH/REPLACE edit(s) that fix the issue.")
        out.append({"instance_id": r["instance_id"], "repo": r["repo"], "messages": [{"role": "system", "content": ers.EDIT_SYS},
                    {"role": "user", "content": user}], "target": target})
        stats["kept"] += 1
    random.Random(20261109).shuffle(out)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(x) + "\n" for x in out))
    (Path(a.out).with_suffix(".stats.json")).write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))

if __name__ == "__main__":
    main()
