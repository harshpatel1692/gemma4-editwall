# Small Coding Agents Fail at the Edit, Not the Search - reproduction (CPU, 3 to 12 minutes)
# Recomputes from the released records: the error budget and its split by reference fix (Figure 1), the candidate-pool
# table with paired sign tests (Table 2), the reference-site and repository-size analyses (Sections 4.1 and 8), the miss causes
# (Table 3), the fine-tuning comparisons (Table 4) and what fine-tuning changes about the edits, and runs the unit tests.
# Numbers that need the competition's data, the snapshots or a GPU are not recomputed: they ship as result files with
# their scripts (see DATA.md). Data: huggingface.co/datasets/harshpatel2898/sound-swe-tasks (`make data`).
import glob, json, math, os, re, statistics as st, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def find_data():
    """The data root (tasks.jsonl, results/): $DATA, else ./data (make data), else a Kaggle input mount."""
    if os.environ.get("DATA"):
        return Path(os.environ["DATA"]).resolve()
    if (REPO / "data/tasks.jsonl").exists():
        return REPO / "data"
    hits = sorted(Path("/kaggle/input").glob("**/tasks.jsonl"), key=lambda p: len(p.parts)) if Path("/kaggle/input").exists() else []
    hits = [h.parent for h in hits if (h.parent / "results").exists()]
    if not hits:
        raise SystemExit("no data: run `make data` (downloads harshpatel2898/sound-swe-tasks into ./data) or set DATA=")
    return hits[0]


D = find_data()
print("data:", D)
CODE = REPO
for p in ("scripts/paper", "scripts", "tools"):
    sys.path.insert(0, str(CODE / p))
import ers  # noqa: E402  selection rules exactly as used in the paper

RUNS = D / "results/ers_runs"


def load(run):
    return {Path(p).stem: json.load(open(p)) for p in glob.glob(str(RUNS / run / "sel/*.json"))}


def gen(run, iid):
    p = RUNS / run / "gen" / f"{iid}.json"
    return json.load(open(p)) if p.exists() else {}


def solved(rec, label):
    return next((c.get("resolved", False) for c in rec["cands"] if c["label"] == label), False)


def sign_p(b, c):  # exact two-sided sign test on discordant pairs
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def agent_ok(rec):
    return any(c["label"] == "agent" and c.get("resolved") for c in rec["cands"])


def own(c):
    return not (c["label"] == "agent" or c["label"].startswith("a_"))


def ers_row(run):
    S = load(run); ids = sorted(S)
    a = [agent_ok(S[i]) for i in ids]
    e = [solved(S[i], ers.choose(S[i], "codet")) for i in ids]
    g = sum(y and not x for x, y in zip(a, e)); l = sum(x and not y for x, y in zip(a, e))
    orc = sum(any(c.get("resolved") for c in S[i]["cands"]) for i in ids)
    eo = sum(solved(S[i], ers.codet_pick(S[i], pool=lambda c: c["label"] == "agent" or own(c))) for i in ids)
    return dict(n=len(ids), agent=sum(a), codet=sum(e), gained=g, lost=l, p=sign_p(l, g), oracle=orc, codet_own=eo)


print("=" * 100, "\n1. Selection (CodeT, no hidden tests) vs the agent alone, paired over the same tasks\n")
for run, what in [("ers_e2b_v4", "E2B, pool A"), ("ers_e4b_v4", "E4B, pool A"), ("ers_e2b_v6", "E2B, pool B"),
                  ("ers_e4b_v6", "E4B, pool B (rule recorded before any E4B output of this pool)"),
                  ("ers_e2b_v7", "E2B, pool C")]:
    r = ers_row(run)
    print(f"{what:66s} agent {r['agent']:2d} -> ERS {r['codet']:2d} (+{r['gained']}/-{r['lost']}, sign p={r['p']:.3f}) "
          f"| ERS own edits only {r['codet_own']} | oracle {r['oracle']}")

print("\n2. Error budget (Figure 1): where 100 tasks go\n")
budget = {}
for name, run in [("E4B", "ers_e4b_v6"), ("E2B", "ers_e2b_v7")]:
    r = ers_row(run)
    budget[name] = [r["agent"], r["codet"] - r["agent"], r["oracle"] - r["codet"], r["n"] - r["oracle"]]
    print(f"{name}: solved by agent alone {budget[name][0]}, added by ERS (net) {budget[name][1]}, "
          f"correct fix generated but not picked {budget[name][2]}, no correct fix in any sample {budget[name][3]}")

print("\n3. Larger pools raise what is written (oracle), not what is picked (E2B, pools A, B, C)\n")
for run in ("ers_e2b_v4", "ers_e2b_v6", "ers_e2b_v7"):
    r = ers_row(run)
    print(f"{run}: oracle {r['oracle']}, CodeT-selected {r['codet']}, candidates/task "
          f"{st.mean(len(s['cands']) for s in load(run).values()):.0f}")

print("\n4. Fine-tuning the edit (Table 4; LoRA, fixed trainer) vs base runs with identical regions/code/sampling\n")
print("   (how each arm was trained and served: FINETUNING.md in the dataset; GPU needed, not rerun here)\n")
KEY = "edits_raw"


def per_task_rate(run, S, i):
    n = len(gen(run, i).get(KEY, []))
    return sum(1 for c in S[i]["cands"] if c["label"].startswith("ers") and c.get("resolved")) / n if n else 0.0


for base, arm, label in [("ers_e4b_ft_base_nothink", "ers_e4b_ft_gold", "SFT on reference fixes"),
                         ("ers_e4b_ft_base_nothink", "ers_e4b_ft_sd_nothink", "SFT on own edits, reasoning stripped"),
                         ("ers_e4b_ft_base_think", "ers_e4b_ft_sd_think", "SFT on own edits with reasoning"),
                         ("ers_e4b_ft_base_think", "ers_e4b_ft_dpo", "DPO on own graded edits")]:
    B, A = load(base), load(arm); ids = sorted(set(B) & set(A))
    pb = [per_task_rate(base, B, i) for i in ids]; pa = [per_task_rate(arm, A, i) for i in ids]
    up = sum(x > y for y, x in zip(pb, pa)); dn = sum(x < y for y, x in zip(pb, pa))
    cb = sum(solved(B[i], ers.choose(B[i], "codet")) for i in ids); ca = sum(solved(A[i], ers.choose(A[i], "codet")) for i in ids)
    wb, wa = (sum(any(c["label"].startswith("ers") and c.get("resolved") for c in S[i]["cands"]) for i in ids) for S in (B, A))
    p_ = sign_p(min(up, dn), max(up, dn))
    print(f"{label:38s} share of correct edits {100 * st.mean(pb):.1f}% -> {100 * st.mean(pa):.1f}% "
          f"(tasks better {up} / worse {dn}, {'p<0.001' if p_ < 0.001 else f'p={p_:.3f}'}) | tasks written {wb} -> {wa} "
          f"| CodeT-picked {cb} -> {ca}")

print("\n5. Where failed agent patches land (computed with snapshots; see scripts/paper/where_what.py)\n")
ww = json.load(open(D / "results/results/where_what.json"))
for k in ("e4b_bf", "e2b_bf"):
    v = ww[k]; n = v["failed_with_patch"]
    print(f"{k}: right definition {v.get('right definition', 0)}/{n}, right file other definition "
          f"{v.get('right file, other definition', 0)}, wrong file {v.get('wrong file', 0)}")

print("\n6. Figure 1")
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cols = ["#2a78d6", "#eb6834", "#1baf7a", "#d9d8d4"]
    labs = ["solved by the agent alone", "added by ERS selection", "correct fix generated, not picked", "no correct fix in any sample"]
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    for y, name in enumerate(["E4B", "E2B"]):
        left = 0
        for v, c in zip(budget[name], cols):
            ax.barh(y, v, left=left, color=c, edgecolor="white", linewidth=2)
            if v >= 4:
                ax.text(left + v / 2, y, str(v), ha="center", va="center", fontsize=9)
            left += v
    ax.set_yticks([0, 1], ["E4B", "E2B"]); ax.set_xlim(0, 100); ax.set_xlabel("tasks (of 100)")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in cols], labs, ncol=2, fontsize=8, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout(); fig.savefig("fig1_error_budget.png", dpi=150); print("saved fig1_error_budget.png")
except Exception as exc:  # noqa: BLE001
    print("plot skipped:", exc)

print("\n7. Unit tests (patch generation with real git, pytest-output parsing on real pytest, no hidden-result leakage in")
print("   any selection rule, label mapping, diff parsing vs ground truth)\n")
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(CODE / "tests/paper/test_ers.py"),
                    str(CODE / "tests/paper/test_changed_lines.py"), str(CODE / "tests/paper/test_budget.py")],
                   capture_output=True, text=True, cwd="/tmp")
print("\n".join(r.stdout.strip().splitlines()[-3:]))
print("(the suite has 523 tests: the 60 skipped here are randomized checks on repository snapshot files, which this")
print(" notebook does not mount; 11 more, in test_training_data.py and test_train_attention.py, need the model's")
print(" tokenizer and config and are not run here)")

print("\n8. Why a written fix is not picked (Table 3; scripts/paper/miss_analysis.py)\n")


def miss_cause(res):
    """Mirror of ers.codet_pick: one cause per task where some candidate resolves but the CodeT pick does not."""
    cands = res["cands"]
    if not cands or not any(c.get("resolved") for c in cands):
        return None
    if solved(res, ers.codet_pick(res)):
        return None
    cs = [c for c in cands if c.get("applies") and c.get("compiles") and ers.rel_ok(c, res)]
    cs = cs or [c for c in cands if c.get("applies") and c.get("compiles")]
    if not any(c.get("resolved") for c in cs):
        return "gate_removed"
    base = res.get("base_repro_pass", [])
    vec = lambda c: (c.get("repro_vec") or [False] * len(base))  # noqa: E731
    valid = [j for j in range(len(base)) if not base[j] and any(vec(c)[j] for c in cs)]
    if not valid:
        return "no_valid_test"
    groups = {}
    for c in cs:
        groups.setdefault(frozenset(j for j in valid if vec(c)[j]), []).append(c)
    score = {k: (len(k) * len(v), len(k)) for k, v in groups.items()}
    correct = {k for k, v in groups.items() if any(c.get("resolved") for c in v)}
    if correct == {frozenset()}:
        return "correct_pass_none"
    if max(score[k] for k in correct) < max(score.values()):
        return "wrong_group_wins"
    chosen = max(groups.items(), key=lambda kv: (len(kv[0]) * len(kv[1]), len(kv[0])))[0]
    return "within_group" if chosen in correct else "group_tie"


for run, what in [("ers_e2b_v7", "E2B, pool C"), ("ers_e4b_v6", "E4B, pool B")]:
    S = load(run); counts = {}
    for i in sorted(S):
        c = miss_cause(S[i])
        if c:
            counts[c] = counts.get(c, 0) + 1
    no_signal = sum(counts.get(k, 0) for k in ("no_valid_test", "correct_pass_none", "within_group"))
    print(f"{what:24s} misses {sum(counts.values()):2d}, no useful test signal {no_signal:2d}  {counts}")

print("\n8b. Agent runs on the 100 test tasks (Section 3.1, 4.2) and the task pool (Section 2), from the released records\n")


def agent_run(name):
    res = {}
    for f in sorted(glob.glob(str(D / "results/agent_runs" / name / "*/task_results.jsonl"))):
        for l in open(f):
            if l.strip():
                x = json.loads(l); res[x["instance_id"]] = bool(x["resolved"])
    return res


AR = {n_: agent_run(n_) for n_ in ("e4b_bf", "e4b_bf_s2", "e2b_bf", "e2b_bf_s2", "e4b_t1", "e4b_t1_s2", "e4b_loc", "e2b_loc", "e4b_long", "e2b_long")}
for a_, b_, what in [("e4b_bf", "e4b_bf_s2", "E4B baseline vs repeat run"), ("e2b_bf", "e2b_bf_s2", "E2B baseline vs repeat run"),
                     ("e4b_t1", "e4b_t1_s2", "E4B temperature 1.0, two identical runs"), ("e4b_bf", "e4b_loc", "E4B baseline vs + BM25 tool"),
                     ("e2b_bf", "e2b_loc", "E2B baseline vs + BM25 tool"), ("e4b_bf", "e4b_long", "E4B baseline vs doubled budget"),
                     ("e2b_bf", "e2b_long", "E2B baseline vs doubled budget")]:
    A_, B_ = AR[a_], AR[b_]; ids = sorted(set(A_) & set(B_))
    oa = sum(A_[i] and not B_[i] for i in ids); ob = sum(B_[i] and not A_[i] for i in ids)
    print(f"{what:42s} {sum(A_[i] for i in ids):2d} vs {sum(B_[i] for i in ids):2d} resolved | only first {oa}, only second {ob}, sign p={sign_p(min(oa, ob), max(oa, ob)):.3f}")
tasks_all = [json.loads(l) for l in open(D / "tasks.jsonl")]; reports = [json.loads(l) for l in open(D / "task_reports.jsonl")]
causes = {}
for r_ in reports:
    if r_.get("cause"):
        causes[r_["cause"]] = causes.get(r_["cause"], 0) + 1
src = [t_.get("statement_source") for t_ in tasks_all]
print(f"\npool: {len(reports)} built snapshots, {sum(r_['verified'] for r_ in reports)} verified tasks from {len({t_['repo'] for t_ in tasks_all})} repositories; "
      f"problem statement = linked issue for {100 * src.count('issue') / len(src):.0f}% of tasks")
print("why the reference patch still fails (top causes):", sorted(causes.items(), key=lambda kv: -kv[1])[:5])

print("\n8c. Other ways of sampling the edit (Sections 4.2 and 6.1): correct edits / sampled edits\n")


def edit_share(run, pat, key):
    S_ = load(run)
    n_ = sum(len(gen(run, i).get(key, [])) for i in S_)
    k_ = sum(bool(c.get("resolved")) for i in S_ for c in S_[i]["cands"] if re.fullmatch(pat, c["label"]))
    return f"{k_}/{n_} = {100 * k_ / n_:.1f}%"


for m_ in ("e4b", "e2b"):
    print(f"{m_.upper()} first 8 edits per task: plain prompt {edit_share(f'ers_{m_}_agent', r'ers[0-9]+', 'edits_raw')} | "
          f"with graph-retrieved callers, callees and tests {edit_share(f'ers_{m_}_graph', r'ers[0-9]+', 'edits_raw')}")
print(f"E4B revisions given the failing test output {edit_share('ers_e4b_agent', r'r[0-9]+', 'refine_raw')} | "
      f"fresh samples {edit_share('ers_e4b_agent', r'm[0-9]+', 'edits_raw2')}")

print("\n9. All tables behind Sections 4-6 (scripts/paper/budget.py): pools and candidate sources with sign tests,")
print("   budget by reference-fix structure, resampling site vs reference fix, reference-site sampling, repository size,")
print("   the 344 training tasks at the reference site, alternative rules, candidate counts, generation time\n")
POOL100 = CODE / "infra/aws/paper/tasksets/pool100.txt"
r = subprocess.run([sys.executable, str(CODE / "scripts/paper/budget.py"), "--root", str(RUNS), "--tasks", str(D / "tasks.jsonl"),
                    "--pool100", str(POOL100), "--agents", str(D / "results/agent_runs"),
                    "--repo-size", str(D / "results/results/repo_size.json"), "--no-write"], capture_output=True, text=True, cwd="/tmp")
print(r.stdout if r.returncode == 0 else r.stdout + r.stderr)

print("\n10. What fine-tuning changes about the edits (Section 6.2; scripts/paper/ft_mechanism.py)\n")
r = subprocess.run([sys.executable, str(CODE / "scripts/paper/ft_mechanism.py"), "--root", str(RUNS),
                    "--train", str(D / "results/training_data"), "--no-write"], capture_output=True, text=True, cwd="/tmp")
print(r.stdout if r.returncode == 0 else r.stdout + r.stderr)

print("\n11. Bootstrap 95% intervals for the budget and the single- vs multi-site split (arXiv version; scripts/paper/bootstrap_ci.py)\n")
r = subprocess.run([sys.executable, str(CODE / "scripts/paper/bootstrap_ci.py"), "--root", str(RUNS), "--tasks", str(D / "tasks.jsonl"),
                    "--pool100", str(POOL100)], capture_output=True, text=True, cwd="/tmp")
print(r.stdout if r.returncode == 0 else r.stdout + r.stderr)

print("\n12. A learned selector over the same test-time signals vs CodeT (arXiv version; scripts/paper/learned_selector.py)\n")
r = subprocess.run([sys.executable, str(CODE / "scripts/paper/learned_selector.py"), "--root", str(RUNS)],
                   capture_output=True, text=True, cwd="/tmp")
print(r.stdout if r.returncode == 0 else r.stdout + r.stderr)

print("\n13. The single- vs multi-site split by candidate source and on non-leak-flagged tasks (arXiv version; scripts/paper/site_split.py)\n")
r = subprocess.run([sys.executable, str(CODE / "scripts/paper/site_split.py"), "--root", str(RUNS), "--tasks", str(D / "tasks.jsonl"),
                    "--pool100", str(POOL100), "--leak", str(CODE / "paper/results/leak_check.json")], capture_output=True, text=True, cwd="/tmp")
print(r.stdout if r.returncode == 0 else r.stdout + r.stderr)
