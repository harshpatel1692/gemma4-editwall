#!/usr/bin/env python3
"""Error budget tables for the writeup, recomputed from the graded candidate records (CodeT rule, no hidden tests).

1. Budget per model and candidate pool: solved by the agent / added by selection (net) / written but not picked /
   never written, with the paired sign test against the agent alone, and the same selection restricted to
   (a) the agent's patch + resampled edits and (b) the patches of the five agent runs only.
2. Budget split by the structure of the reference fix: single-site (one changed block in one non-test file; changed
   lines more than 15 lines apart are separate blocks) versus multi-site, and by changed-line count.
3. Finding: how often the resampling site (the agent's edit site, BM25 fallback) overlaps the reference fix, and what
   sampling at the reference site instead changes, split by whether the agent's site overlapped it.
4. The same single-site / multi-site split on the 344 training tasks, sampled at the reference site (E4B, 24 samples).
5. How many tasks have a valid reproduction test, alternative selection rules on the pre-specified run, the candidate
   counts of the release, and generation time.

Usage: python3 -I scripts/paper/budget.py [--root runs/paper/grid] [--tasks release/main/tasks.jsonl]
           [--pool100 infra/aws/paper/tasksets/pool100.txt] [--agents runs/paper/grid] [--no-write]
Release layout: --root results/ers_runs --tasks tasks.jsonl --pool100 code/infra/aws/paper/tasksets/pool100.txt
                --agents results/agent_runs --no-write"""
import argparse, glob, json, math, statistics as st, sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
for p in ("scripts/paper", "scripts", "tools"):
    sys.path.insert(0, str(R / p))
import ers  # noqa: E402
import locate  # noqa: E402
from eval_locate import changed_lines  # noqa: E402
from release_runs import ERS_RUNS  # noqa: E402

POOLS = [("E2B", "A", "ers_e2b_v4"), ("E2B", "B", "ers_e2b_v6"), ("E2B", "C", "ers_e2b_v7"),
         ("E4B", "A", "ers_e4b_v4"), ("E4B", "B", "ers_e4b_v6")]
BUDGET = {"E4B": "ers_e4b_v6", "E2B": "ers_e2b_v7"}  # the pools of Figure 1
RULES = ("codet", "full", "combo", "kimi", "mbr")


def load(root, run):
    return {Path(p).stem: json.load(open(p)) for p in glob.glob(str(Path(root) / run / "sel/*.json"))}


def solved(rec, label):
    return next((bool(c.get("resolved")) for c in rec["cands"] if c["label"] == label), False)


def sign_p(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def is_agent_run(c):
    return c["label"] == "agent" or c["label"].startswith("a_")


def own(c):  # the agent's patch and ERS's resampled edits (no patches of other agent runs)
    return not c["label"].startswith("a_")


def row(S, ids, pool=lambda c: True, rule="codet"):
    a = [solved(S[i], "agent") for i in ids]
    if rule == "codet":
        e = [solved(S[i], ers.codet_pick(S[i], pool=pool)) for i in ids]
    else:
        e = [solved(S[i], ers.choose(S[i], rule)) for i in ids]
    g = sum(y and not x for x, y in zip(a, e)); l = sum(x and not y for x, y in zip(a, e))
    orc = sum(any(c.get("resolved") and pool(c) for c in S[i]["cands"]) for i in ids)
    return {"n": len(ids), "agent": sum(a), "picked": sum(e), "gained": g, "lost": l, "p": round(sign_p(l, g), 4),
            "oracle": orc, "cands_per_task": round(st.mean(sum(1 for c in S[i]["cands"] if pool(c)) for i in ids), 1)}


def sites(patch):
    """(non-test files, changed blocks, changed lines) of a reference patch."""
    blocks = 0; files = set()
    for f, ls in changed_lines(patch).items():
        if locate.TEST_RE.search(f):
            continue
        files.add(f); ls = sorted(ls); prev = None
        for x in ls:
            if prev is None or x - prev > 15:
                blocks += 1
            prev = x
        if not ls:
            blocks += 1  # new file
    lines = sum(1 for l in patch.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---")))
    return len(files), blocks, lines


def ref_lines(patch):
    return {f: ls for f, ls in changed_lines(patch).items() if not locate.TEST_RE.search(f)}


def site_overlap(region, patch):
    """Where the resampling region lies relative to the reference fix."""
    ls = ref_lines(patch).get(region["path"])
    if ls is None:
        return "other file"
    return "overlaps the reference fix" if any(region["start"] <= x <= region["end"] for x in ls) else "same file, elsewhere"


def valid_test_tasks(S, ids):
    """Tasks with a reproduction test that fails on the original code and passes for some eligible candidate."""
    n = 0
    for i in ids:
        res = S[i]; cs = ers._gated(res); base = res.get("base_repro_pass", [])
        n += any(not base[j] and any((c.get("repro_vec") or [False] * len(base))[j] for c in cs) for j in range(len(base)))
    return n


def gen(root, run, iid):
    p = Path(root) / run / "gen" / f"{iid}.json"
    return json.load(open(p)) if p.exists() else {}


def own_edit_ok(rec):
    return any(c["label"].startswith("ers") and c.get("resolved") for c in rec["cands"])


def bins(S, ids):
    a = sum(solved(S[i], "agent") for i in ids)
    p = sum(solved(S[i], ers.choose(S[i], "codet")) for i in ids)
    o = sum(any(c.get("resolved") for c in S[i]["cands"]) for i in ids)
    return {"tasks": len(ids), "agent": a, "added_by_selection": p - a, "written_not_picked": o - p, "never_written": len(ids) - o,
            "written": o, "picked": p}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(R / "runs/paper/grid")); ap.add_argument("--tasks", default=str(R / "release/main/tasks.jsonl"))
    ap.add_argument("--pool100", default=str(R / "infra/aws/paper/tasksets/pool100.txt")); ap.add_argument("--agents", default=str(R / "runs/paper/grid"))
    ap.add_argument("--repo-size", default=str(R / "paper/results/repo_size.json")); ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    out = {"pools": {}, "structure": {}, "rules": {}, "counts": {}, "time": {}}
    md = ["# Error budget (100 test tasks; CodeT selection, no hidden tests)", "",
          "Pools: A = agent patch + 24 resampled edits + patches of 4 other agent runs; B = A + hypothesis-conditioned and",
          "reasoning edits with inverted tests; C = B + whole-file edits (E2B only). `resampled only` = agent patch + ERS's own",
          "edits; `agent runs only` = the patches of the five agent runs, no resampled edit. Tests are those of the pool.", "",
          "| model | pool | cands/task | agent | picked | +gained/-lost | sign p | oracle | never written | resampled only: picked (+g/-l, p) / oracle | agent runs only: picked (+g/-l, p) / oracle | tests/task | tasks with a valid test |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for model, pool, run in POOLS:
        S = load(a.root, run)
        if not S:
            continue
        ids = sorted(S); f = row(S, ids); o = row(S, ids, own); r5 = row(S, ids, is_agent_run)
        vt = valid_test_tasks(S, ids)
        out["pools"][run] = {"model": model, "pool": pool, "full": f, "resampled_only": o, "agent_runs_only": r5, "tasks_with_valid_test": vt,
                             "tests_per_task": round(st.mean(len(S[i].get("base_repro_pass", [])) for i in ids), 1)}
        md.append(f"| {model} | {pool} (`{run}`) | {f['cands_per_task']} | {f['agent']} | {f['picked']} | +{f['gained']}/-{f['lost']} | {f['p']:.3f} | {f['oracle']} | {f['n'] - f['oracle']} | "
                  f"{o['picked']} (+{o['gained']}/-{o['lost']}, {o['p']:.3f}) / {o['oracle']} | {r5['picked']} (+{r5['gained']}/-{r5['lost']}, {r5['p']:.3f}) / {r5['oracle']} | {out['pools'][run]['tests_per_task']} | {vt} |")
    # --- by structure of the reference fix
    tasks = {json.loads(l)["instance_id"]: json.loads(l) for l in open(a.tasks)}
    p100 = Path(a.pool100).read_text().split()
    S3 = {i: sites(tasks[i]["patch"]) for i in p100}
    groups = [("single-site fix (one block, one file)", lambda s: s[0] == 1 and s[1] == 1), ("multi-site fix (several blocks or files)", lambda s: not (s[0] == 1 and s[1] == 1)),
              ("at most 10 changed lines", lambda s: s[2] <= 10), ("11-40 changed lines", lambda s: 10 < s[2] <= 40), ("more than 40 changed lines", lambda s: s[2] > 40)]
    md += ["", "## Budget by the structure of the reference fix (pools of Figure 1: E4B pool B, E2B pool C)", "",
           "| model | reference fix | tasks | agent | added by selection (net) | written, not picked | never written | written % |", "|---|---|---|---|---|---|---|---|"]
    for model, run in BUDGET.items():
        S = load(a.root, run)
        if not S:
            continue
        out["structure"][model] = {}
        for name, f in [("all", lambda s: True)] + groups:
            b = bins(S, [i for i in p100 if f(S3[i])]); out["structure"][model][name] = b
            md.append(f"| {model} | {name} | {b['tasks']} | {b['agent']} | {b['added_by_selection']} | {b['written_not_picked']} | {b['never_written']} | {100 * b['written'] / b['tasks']:.0f} |")
    # --- finding: resampling site vs the reference fix, and sampling at the reference site instead
    out["find"] = {}
    md += ["", "## Finding: the resampling site (agent's edit site, BM25 fallback) relative to the reference fix", "",
           "| model | tasks | overlaps the reference fix | same file, elsewhere | other file | of the never-written tasks: overlaps / elsewhere / other file |", "|---|---|---|---|---|---|"]
    for model, run in BUDGET.items():
        S = load(a.root, run)
        if not S:
            continue
        ov = {i: site_overlap(gen(a.root, run, i)["region"], tasks[i]["patch"]) for i in p100}
        nw = [i for i in p100 if not any(c.get("resolved") for c in S[i]["cands"])]
        c = {k: sum(v == k for v in ov.values()) for k in ("overlaps the reference fix", "same file, elsewhere", "other file")}
        cn = {k: sum(ov[i] == k for i in nw) for k in c}
        out["find"][model] = {"site": c, "never_written": cn}
        md.append(f"| {model} | {len(p100)} | {c['overlaps the reference fix']} | {c['same file, elsewhere']} | {c['other file']} | "
                  f"{cn['overlaps the reference fix']} / {cn['same file, elsewhere']} / {cn['other file']} of {len(nw)} |")
    md += ["", "Sampling 8 edits at the reference fix's region instead of the agent's (same tasks, same sampler); tasks with a correct edit:", "",
           "| model | tasks | agent's site | reference site | agent's site overlapped the reference fix: tasks, correct at agent's site -> at reference site | agent's site missed it: tasks, correct at agent's site -> at reference site | correct per sampled edit, agent's site -> reference site |",
           "|---|---|---|---|---|---|---|"]
    for model, m in (("E2B", "e2b"), ("E4B", "e4b")):
        A, Gd = load(a.root, f"ers_{m}_agent"), load(a.root, f"ers_{m}_gold")
        ids = sorted(set(A) & set(Gd))
        if not ids:
            continue
        ov = {i: site_overlap(gen(a.root, f"ers_{m}_agent", i)["region"], tasks[i]["patch"]) == "overlaps the reference fix" for i in ids}
        hit = [i for i in ids if ov[i]]; miss = [i for i in ids if not ov[i]]
        rate = lambda run, S: 100 * sum(c["label"].startswith("ers") and bool(c.get("resolved")) for i in ids for c in S[i]["cands"]) / sum(len(gen(a.root, run, i).get("edits_raw", [])) for i in ids)  # noqa: E731
        d = out["find"].setdefault(model, {})
        d["reference_site"] = {"tasks": len(ids), "agent_site": sum(own_edit_ok(A[i]) for i in ids), "reference_site": sum(own_edit_ok(Gd[i]) for i in ids),
                               "overlapped": {"tasks": len(hit), "agent_site": sum(own_edit_ok(A[i]) for i in hit), "reference_site": sum(own_edit_ok(Gd[i]) for i in hit)},
                               "missed": {"tasks": len(miss), "agent_site": sum(own_edit_ok(A[i]) for i in miss), "reference_site": sum(own_edit_ok(Gd[i]) for i in miss)},
                               "per_edit_agent_site": round(rate(f"ers_{m}_agent", A), 1), "per_edit_reference_site": round(rate(f"ers_{m}_gold", Gd), 1)}
        r = d["reference_site"]
        md.append(f"| {model} | {r['tasks']} | {r['agent_site']} | {r['reference_site']} | {r['overlapped']['tasks']}: {r['overlapped']['agent_site']} -> {r['overlapped']['reference_site']} | "
                  f"{r['missed']['tasks']}: {r['missed']['agent_site']} -> {r['missed']['reference_site']} | {r['per_edit_agent_site']}% -> {r['per_edit_reference_site']}% |")
    # --- does finding get harder with repository size? (sizes from scripts/paper/repo_size.py, read from the snapshots)
    if Path(a.repo_size).exists():
        rs = json.load(open(a.repo_size)); sz = rs["pool"]
        out["repo_size"] = {k: v for k, v in rs.items() if k != "pool"}
        order = sorted(p100, key=lambda i: sz[i]["lines"]); thirds = [("smallest third", order[:33]), ("middle third", order[33:67]), ("largest third", order[67:])]
        md += ["", "## Repository size (non-test Python files and lines per snapshot)", "",
               f"Test split: median {rs['test_split']['median_files']} files, {rs['test_split']['median_lines']} lines."
               + (f" Competition public tasks (aggregate): median {rs['competition_public']['median_files']} files, {rs['competition_public']['median_lines']} lines." if "competition_public" in rs else ""), "",
               "| model | repositories | tasks | median files | resampling site overlaps the reference fix | written |", "|---|---|---|---|---|---|"]
        for model, run in BUDGET.items():
            S = load(a.root, run)
            if not S:
                continue
            out["repo_size"][model] = {}
            for name, sub in thirds:
                ov = sum(site_overlap(gen(a.root, run, i)["region"], tasks[i]["patch"]) == "overlaps the reference fix" for i in sub)
                wr = sum(any(c.get("resolved") for c in S[i]["cands"]) for i in sub)
                out["repo_size"][model][name] = {"tasks": len(sub), "median_files": st.median(sz[i]["files"] for i in sub), "site_overlaps": ov, "written": wr}
                md.append(f"| {model} | {name} | {len(sub)} | {st.median(sz[i]['files'] for i in sub)} | {ov} ({100 * ov / len(sub):.0f}%) | {wr} |")
    # --- the 344 training tasks, edits sampled at the reference site (E4B, two rounds, 24 samples with reasoning)
    tr = {}
    for run in ("ers_e4b_selfgen", "ers_e4b_selfgen2"):
        for i, s_ in load(a.root, run).items():
            tr[i] = tr.get(i, False) or any(c.get("resolved") for c in s_["cands"])
    if tr:
        ST = {i: sites(tasks[i]["patch"]) for i in tr}
        md += ["", "## Training tasks, edits sampled at the reference site (E4B, 24 samples with reasoning per task)", "",
               "| reference fix | tasks | with a correct edit | % |", "|---|---|---|---|"]
        out["train_reference_site"] = {}
        for name, f in [("all", lambda s: True)] + groups:
            sub = [i for i in tr if f(ST[i])]; k = sum(tr[i] for i in sub)
            out["train_reference_site"][name] = {"tasks": len(sub), "written": k}
            md.append(f"| {name} | {len(sub)} | {k} | {100 * k / len(sub):.0f} |")
    # --- alternative selection rules on the two budget pools (CodeT was fixed in advance; the others are sensitivity checks)
    md += ["", "## Selection rules on the budget pools (CodeT was recorded before E4B's pool-B run; the other four are sensitivity checks)", "",
           "| pool | rule | picked | +gained/-lost | sign p | written |", "|---|---|---|---|---|---|"]
    for model, run in BUDGET.items():
        S = load(a.root, run)
        if not S:
            continue
        out["rules"][model] = {}
        for rule in RULES:
            r = row(S, sorted(S), rule=rule); out["rules"][model][rule] = r
            md.append(f"| {model} (`{run}`) | {rule} | {r['picked']} | +{r['gained']}/-{r['lost']} | {r['p']:.3f} | {r['oracle']} |")
    # --- candidate counts over every released run
    recs = 0; grades = {}; nruns = 0
    for run in ERS_RUNS:
        S = load(a.root, run); nruns += bool(S)
        for i, s_ in S.items():
            for c in s_["cands"]:
                recs += 1
                if c.get("patch_sha"):
                    grades.setdefault((i, c["patch_sha"]), set()).add(bool(c.get("resolved")))
    out["counts"] = {"runs": nruns, "candidate_records": recs, "distinct_patches": len(grades),
                     "distinct_correct": sum(True in v for v in grades.values()), "graded_both_ways": sum(len(v) > 1 for v in grades.values())}
    md += ["", "## Released graded candidates", "", f"{nruns} runs, {recs:,} candidate records, {len(grades):,} distinct patches "
           f"({out['counts']['distinct_correct']} correct); distinct patches with conflicting grades across runs: {out['counts']['graded_both_ways']}."]
    # --- time
    md += ["", "## Generation time per task (seconds, mean)", "", "| model | 8 edits + 4 tests | + 8 revisions, 8 fresh edits, 4 tests | agent run (baseline; median / mean) | 4 other agent runs (sum of means) |", "|---|---|---|---|---|"]
    for model, m in (("E2B", "e2b"), ("E4B", "e4b")):
        gens = [json.load(open(p)) for p in glob.glob(str(Path(a.root) / f"ers_{m}_v4" / "gen/*.json"))]
        s1 = st.mean(g["secs"] for g in gens if g.get("secs") is not None); s2 = st.mean(g["secs_refine"] for g in gens if g.get("secs_refine") is not None)
        dur = {}
        for cfg in ("bf", "loc", "nothink", "t1", "long"):
            res = {}
            for f in sorted(glob.glob(str(Path(a.agents) / f"{m}_{cfg}" / "*/task_results.jsonl"))):
                for l in open(f):
                    if l.strip():
                        x = json.loads(l); res[x["instance_id"]] = x["duration_seconds"]
            dur[cfg] = list(res.values())
        others = sum(st.mean(dur[c]) for c in ("loc", "nothink", "t1", "long") if dur[c])
        out["time"][model] = {"edits8_tests4": round(s1, 1), "second_round": round(s2, 1), "agent_median": round(st.median(dur["bf"]), 1) if dur["bf"] else None,
                              "agent_mean": round(st.mean(dur["bf"]), 1) if dur["bf"] else None, "four_other_runs_mean_sum": round(others, 1)}
        t = out["time"][model]
        md.append(f"| {model} | {t['edits8_tests4']} | {t['second_round']} | {t['agent_median']} / {t['agent_mean']} | {t['four_other_runs_mean_sum']} |")
    print("\n".join(md))
    if not a.no_write:
        (R / "paper/results/budget.json").write_text(json.dumps(out, indent=1))
        (R / "paper/tables/budget.md").write_text("\n".join(md) + "\n")
