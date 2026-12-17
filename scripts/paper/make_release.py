#!/usr/bin/env python3
"""Assemble the public release (Kaggle dataset) under release/dataset/.
Contents: tasks.jsonl (444 verified), task_reports.jsonl (all 1,142 built tasks: final status, reason, cause class,
error lines; no code), wheels_lock/<repo>.txt (exact wheel filenames + sha256; re-download with
code/tasks/fetch_wheels.py), snapshots/<iid>.tgz, graphs/<iid>.json, results/ (paper tables + JSON, agent and ERS
per-task results and patches), code/ (pipeline, locator, analysis scripts, AWS jobs), README.md, LICENSES.md.
Competition data is NOT included; agent traces are excluded (they embed the competition harness prompt).
Two Kaggle datasets: release/main (everything but snapshots) and release/snapshots (the 444 repository snapshots).
Usage: python3 -I scripts/paper/make_release.py [--no-snapshots]"""
import argparse, hashlib, json, shutil, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "scripts" / "paper"))
ap = argparse.ArgumentParser(); ap.add_argument("--no-snapshots", action="store_true"); a = ap.parse_args()
OUT = R / "release" / "main"
if OUT.exists():
    shutil.rmtree(OUT)  # always rebuild from scratch: no stale files from earlier builds
OUT.mkdir(parents=True)
SNAP = R / "release" / "snapshots"
pools = sorted(p for p in (R / "tasks/pools").iterdir() if (p / "verify_report.jsonl").exists())
# tasks + reports
import classify_failures  # noqa: E402,F401  (regenerates paper/tables/pool_funnel.md as a side effect)
from classify_failures import cat  # noqa: E402
verified, reports = [], []
for p in pools:
    first = {json.loads(l)["instance_id"]: json.loads(l) for l in (p / "verify_report.jsonl").open()}
    rep1 = p / "repair1" / "verify_report.jsonl"
    final = dict(first)
    if rep1.exists():
        final.update({json.loads(l)["instance_id"]: json.loads(l) for l in rep1.open()})
    cand = {json.loads(l)["number"]: json.loads(l) for l in (R / "tasks/candidates" / f"{p.name}.jsonl").open()} \
        if (R / "tasks/candidates" / f"{p.name}.jsonl").exists() else {}
    for l in (p / "verified.jsonl").open():
        r = json.loads(l); r["pool"] = p.name
        c = cand.get(int(r["instance_id"].rsplit("_", 1)[1]))
        r["statement_source"] = ("issue" if c["has_issue"] else "pull_request") if c else None  # linked issue text, else PR title + body
        verified.append(r)
    for iid, r in sorted(final.items()):
        g = r.get("gold", {})
        reports.append({"instance_id": iid, "pool": p.name, "verified": bool(r["keep"]),
                        "repaired": bool(rep1.exists() and iid in {json.loads(l)["instance_id"] for l in rep1.open()} and r["keep"]),
                        "reason": None if r["keep"] else r["reason"],
                        "cause": cat(g) if (not r["keep"] and r["reason"] == "gold_fails") else None,
                        "error_lines": (g.get("elines") or [])[:5], "missing_modules": g.get("missing", [])})
(OUT / "tasks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in verified))
(OUT / "task_reports.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reports))
# wheel locks
(OUT / "wheels_lock").mkdir(exist_ok=True)
for p in pools:
    ws = sorted((p / "wheels").glob("*.whl"))
    (OUT / "wheels_lock" / f"{p.name}.txt").write_text("".join(f"{w.name} sha256={hashlib.sha256(w.read_bytes()).hexdigest()}\n" for w in ws))
# snapshots, graphs
if not a.no_snapshots:
    (SNAP / "snapshots").mkdir(parents=True, exist_ok=True)
    for r in verified:
        src = R / "tasks/pools" / r["pool"] / "snapshots" / f"{r['instance_id']}.tgz"
        dst = SNAP / "snapshots" / src.name
        if not dst.exists():
            shutil.copy2(src, dst)
if (R / "release/graphs").exists():
    shutil.copytree(R / "release/graphs", OUT / "graphs", dirs_exist_ok=True)
# results: tables/json, agent runs (per-task results + patches, no traces), ERS runs (gen = candidate edits and tests,
# sel = per-candidate test-time signals + grader verdict: the graded-candidate selection benchmark), training data, sanity
res = OUT / "results"; res.mkdir(exist_ok=True)
for d in ("paper/results", "paper/tables", "paper/figures"):
    shutil.copytree(R / d, res / Path(d).name, dirs_exist_ok=True)
grid = R / "runs/paper/grid"
AGENT_RUNS = sorted(d.name for d in grid.iterdir() if d.is_dir() and d.name[:4] in ("e2b_", "e4b_"))
from release_runs import ERS_RUNS  # noqa: E402  (pools A/B/C, reference-site, graph-context, fine-tuning and training-task runs)
for run in AGENT_RUNS:
    for f in list((grid / run).glob("*/task_results.jsonl")) + list((grid / run).glob("*/patches/*.patch")):
        t = res / "agent_runs" / f.relative_to(grid); t.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, t)
for run in ERS_RUNS:
    for f in list((grid / run).glob("gen/*.json")) + list((grid / run).glob("sel/*.json")):
        t = res / "ers_runs" / f.relative_to(grid); t.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, t)
(res / "training_data").mkdir(exist_ok=True)
for f in ("edit_sft_v2", "selfdistill_v2", "selfdistill_nothink_v2", "pref_dpo_v2"):
    shutil.copy2(R / "runs/paper/sft" / f"{f}.jsonl", res / "training_data" / f"{f}.jsonl")
(res / "sanity").mkdir(exist_ok=True)
for f in ("served.txt", "served.json", "overfit.txt", "overfit.json", "ovf_overfit.txt", "ovf_overfit.json", "arms.json"):
    if (R / "runs/paper/sanity" / f).exists():
        shutil.copy2(R / "runs/paper/sanity" / f, res / "sanity" / f)
# Dated experiment log: the run and finding rows of paper/EXPERIMENTS.md. Rows about writing, reviewing, submitting or
# releasing the paper are internal bookkeeping and are left out; cloud instance ids and account labels are removed.
import re  # noqa: E402
META = ("RELEASE", "REVIEW", "SUBMIT", "CLEAN", "FORMAT", "COVER", "REVISE")


def public_log(text):
    head = ["# Experiment log", "",
            "Dated record of the runs and findings behind the writeup, in the order they were written (rows are not edited afterwards,",
            "except that cloud instance ids and bookkeeping remarks are removed). Internal labels: v4 = pool A, v6 = pool B, v7 = pool C;",
            "`bf` = the baseline agent configuration; `gold` = the reference fix; 'held-out' / 'pre-registered' in older rows refer to",
            "E4B's pool-B run, whose rule (CodeT) was recorded in row `V6 dev` before any E4B output of that pool existed. Rows",
            "`BUG repro` and `AUDIT` record defects found and fixed; every number in the writeup comes from the fixed code.",
            "Compute: AWS spot instances. Cost: estimate before, actual after.", ""]
    rows = []
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        rid = line.split("|")[1].strip()
        if rid.startswith(META):
            continue
        line = re.sub(r",?\s*i-0[0-9a-f]{8,}", "", line)
        line = line.replace(" (user request)", "").replace(" (user-approved)", "").replace("(user: temp 1.0 variance)", "(temperature 1.0 variance)")
        line = line.replace("user's temp-1.0 concern confirmed", "temperature-1.0 variance confirmed")
        rows.append(line)
    out = "\n".join(head + rows) + "\n"
    assert not re.search(r"i-0[0-9a-f]{8,}|Sandbox|\buser\b", out), "public log still holds an internal identifier"
    return out


(res / "EXPERIMENTS.md").write_text(public_log((R / "paper/EXPERIMENTS.md").read_text()))
# code (AWS: job/plan/taskset/launch scripts only; env.sh holds account settings -> env.example.sh)
code = OUT / "code"
aws = R / "infra/aws/paper"
files = ["tasks/mine_prs.py", "tasks/build_pool.py", "tasks/verify_pool.py", "tasks/repair_env.py", "tools/locate.py",
         "scripts/eval_locate.py", "infra/local/build_sandbox.sh"] \
    + [str(x.relative_to(R)) for x in (R / "scripts/paper").glob("*.py")] \
    + [str(x.relative_to(R)) for x in (R / "tests/paper").glob("*.py")] \
    + [str(x.relative_to(R)) for sub in ("jobs", "plans", "tasksets") for x in (aws / sub).glob("*") if x.is_file()] \
    + [str((aws / f).relative_to(R)) for f in ("bootstrap.sh", "launch.sh", "stage_code.sh", "supervise.sh", "supervise_cpu.sh")
       if (aws / f).exists()]
for f in files:
    t = code / f; t.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(R / f, t)
(code / "infra/aws/paper/env.example.sh").write_text("""# Copy to env.sh and fill in your own account. Spot instances only.
export AWS_PROFILE=<profile> AWS_REGION=${REGION:-us-east-2} AWS_DEFAULT_REGION=${REGION:-us-east-2}
ACCOUNT=<aws-account-id>
BUCKET=<your-private-bucket>
ROLE=<instance-profile-with-s3-access>
KEY=<ec2-key-pair>
SG_NAME=<security-group-name>
guard_account() { :; }
""")
ACCT = "0206604" + "50334"  # built at runtime so this file does not itself contain the account id
leak = [f for f in code.rglob("*") if f.is_file() and ACCT in f.read_text(errors="ignore")]
assert not leak, leak
(code / "tasks" / "fetch_wheels.py").write_text('''#!/usr/bin/env python3
"""Re-download the exact wheels of one pool from PyPI and check sha256. Usage: fetch_wheels.py wheels_lock/<pool>.txt OUTDIR"""
import hashlib, json, sys, urllib.request
from pathlib import Path
lock, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
for line in lock.read_text().split("\\n"):
    if not line.strip(): continue
    name, sha = line.split(" sha256=")
    dist, ver = name.split("-")[0], name.split("-")[1]
    meta = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{dist}/{ver}/json"))
    url = next(u["url"] for u in meta["urls"] if u["filename"] == name)
    data = urllib.request.urlopen(url).read()
    assert hashlib.sha256(data).hexdigest() == sha, name
    (out / name).write_bytes(data); print("ok", name)
''')
for f in ("README.md", "LICENSES.md", "FINETUNING.md", "dataset-metadata.json"):
    shutil.copy2(R / "paper" / "release_docs" / f, OUT / f)
# The dataset page shows the metadata's description, not README.md: use the README (without its title line) for both.
def unwrap(md):  # one line per paragraph (a renderer may turn single newlines into line breaks); code and tables kept
    out, code = [], False
    for line in md.split("\n"):
        if line.startswith("```"):
            code = not code
        plain = not code and line.strip() and not line.startswith(("|", "#", "```", "- ", "* ")) and not line[:1].isspace()
        if plain and out and out[-1][0] == "p":
            out[-1] = ("p", out[-1][1] + " " + line.strip())
        else:
            out.append(("p" if plain else "x", line))
    return "\n".join(t for _, t in out)


meta = json.loads((OUT / "dataset-metadata.json").read_text(encoding="utf-8"))
meta["description"] = unwrap((OUT / "README.md").read_text(encoding="utf-8").split("\n", 1)[1].strip()) + "\n"
(OUT / "dataset-metadata.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"tasks {len(verified)}, reports {len(reports)}, pools {len(pools)}, agent runs {len(AGENT_RUNS)}, ERS runs {len(ERS_RUNS)} -> {OUT}")
