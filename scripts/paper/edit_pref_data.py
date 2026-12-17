#!/usr/bin/env python3
"""Preference data from the model's OWN grader-checked thinking edits on NON-test tasks (ers_e4b_selfgen).
DPO: tasks with >=1 correct and >=1 incorrect edit -> up to --pairs-per-task (chosen=correct, rejected=incorrect).
KTO: every edit with reasoning, label = resolved, capped at --per-task-kto per task (half good at most).
Usage: python3 -I scripts/paper/edit_pref_data.py [--run ers_e4b_selfgen]"""
import argparse, json, random
from pathlib import Path
R = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(); ap.add_argument("--run", default="ers_e4b_selfgen", help="comma-separated runs")
ap.add_argument("--max-reasoning-chars", type=int, default=12000); ap.add_argument("--pairs-per-task", type=int, default=2)
ap.add_argument("--per-task-kto", type=int, default=4); a = ap.parse_args()
rng = random.Random(20261109)
import sys; sys.path.insert(0, str(R / "scripts" / "paper")); import testset_guard  # noqa: E401,E402
excl = testset_guard.excluded_ids()  # test IDs + tasks sharing a test task's issue text
dpo, kto, st = [], [], {"tasks": 0, "mixed": 0, "all_bad": 0, "all_good": 0, "excluded_test_overlap": 0}
by_task = {}
for run in a.run.split(","):  # comma-separated runs, pooled per task
    G = R / "runs/paper/grid" / run
    for sp in sorted((G / "sel").glob("*.json")):
        gp = G / "gen" / sp.name
        if gp.exists():
            by_task.setdefault(sp.stem, []).append((json.loads(sp.read_text()), json.loads(gp.read_text())))
for iid in sorted(by_task):
    if iid in excl:
        st["excluded_test_overlap"] += 1; continue
    good, bad, seen, msgs = [], [], set(), None
    for sel, gen in by_task[iid]:
        if sel.get("error") or "region" not in gen: continue
        msgs = msgs or [{"role": "system", "content": gen["system_edit"]}, {"role": "user", "content": gen["prompt_edit"]}]
        if [{"role": "system", "content": gen["system_edit"]}, {"role": "user", "content": gen["prompt_edit"]}] != msgs:
            continue  # pairs must share the exact prompt
        rs = gen.get("edits_reasoning") or []
        res = {c["label"]: bool(c.get("resolved")) for c in sel["cands"]}
        for k, ans in enumerate(gen["edits_raw"]):
            r_ = rs[k] if k < len(rs) else ""
            if not r_.strip() or len(r_) > a.max_reasoning_chars or ans.strip() in seen: continue
            seen.add(ans.strip())
            tgt = f"<|channel>thought\n{r_.strip()}\n<channel|>{ans.strip()}"
            (good if res.get(f"ers{k}") else bad).append((len(r_), tgt))
    if msgs is None: continue
    st["tasks"] += 1
    if good and bad:
        st["mixed"] += 1
        for g_, b_ in zip(sorted(good)[: a.pairs_per_task], rng.sample(bad, min(len(bad), a.pairs_per_task))):
            dpo.append({"instance_id": iid, "messages": msgs, "chosen": g_[1], "rejected": b_[1]})
    elif good: st["all_good"] += 1
    elif bad: st["all_bad"] += 1
    k_good = sorted(good)[: a.per_task_kto // 2]; k_bad = rng.sample(bad, min(len(bad), a.per_task_kto - len(k_good)))
    kto += [{"instance_id": iid, "messages": msgs, "target": t, "label": 1} for _, t in k_good]
    kto += [{"instance_id": iid, "messages": msgs, "target": t, "label": 0} for _, t in k_bad]
out = R / "runs/paper/sft"; out.mkdir(parents=True, exist_ok=True)
rng.shuffle(dpo); rng.shuffle(kto)
(out / "pref_dpo.jsonl").write_text("".join(json.dumps(x) + "\n" for x in dpo))
(out / "pref_kto.jsonl").write_text("".join(json.dumps(x) + "\n" for x in kto))
st.update(dpo_pairs=len(dpo), kto_rows=len(kto), kto_good=sum(x["label"] for x in kto)); print(json.dumps(st))
