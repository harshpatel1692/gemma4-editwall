#!/usr/bin/env python3
"""Self-distilled Edit-SFT data: the model's OWN grader-verified correct edits on non-test tasks, with its thinking.
Input: runs/paper/grid/ers_e4b_selfgen/{gen,sel}/*.json (edits sampled with thinking at the reference location; every
candidate graded by the unmodified grader). Output: one example per kept edit (<= 2 per task, shortest reasoning first),
messages = the exact generation prompt (system with <|think|>), raw_target = "<|channel>thought\\n{reasoning}\\n<channel|>{answer}".
Usage: python3 -I scripts/paper/edit_sft_selfdistill.py [--max-reasoning-chars 12000] [--per-task 2]"""
import argparse, glob, json, random
from pathlib import Path
R = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(); ap.add_argument("--run", default="ers_e4b_selfgen", help="comma-separated runs (pooled per task)")
ap.add_argument("--max-reasoning-chars", type=int, default=12000); ap.add_argument("--per-task", type=int, default=2)
ap.add_argument("--out", default=str(R / "runs/paper/sft/selfdistill.jsonl"))
ap.add_argument("--strip-thinking", action="store_true", help="own edits WITHOUT thinking (no <|think|> in system, answer-only target)")
a = ap.parse_args()
import sys; sys.path.insert(0, str(R / "scripts" / "paper")); import testset_guard  # noqa: E401,E402
excl = testset_guard.excluded_ids()  # test IDs + tasks sharing a test task's issue text
out, stats = [], {"tasks": 0, "tasks_with_correct": 0, "correct_edits": 0, "kept": 0, "no_reasoning": 0, "too_long": 0,
                  "excluded_test_overlap": 0}
by_task = {}
for run in a.run.split(","):
    G = R / "runs/paper/grid" / run
    for sp in sorted((G / "sel").glob("*.json")):
        gp = G / "gen" / sp.name
        if gp.exists():
            by_task.setdefault(sp.stem, []).append((json.loads(sp.read_text()), json.loads(gp.read_text())))
for iid in sorted(by_task):
    if iid in excl:
        stats["excluded_test_overlap"] += 1; continue
    stats["tasks"] += 1
    cand, seen, n_ok, gen = [], set(), 0, None
    for sel, gen_ in by_task[iid]:
        if sel.get("error") or "region" not in gen_: continue
        gen = gen_
        ok = [int(c["label"][3:]) for c in sel["cands"] if c["label"].startswith("ers") and c.get("resolved")]
        n_ok += len(ok)
        for k in ok:
            rs = (gen_.get("edits_reasoning") or [""] * len(gen_["edits_raw"]))[k]
            if not rs.strip(): stats["no_reasoning"] += 1; continue
            if len(rs) > a.max_reasoning_chars: stats["too_long"] += 1; continue
            ans = gen_["edits_raw"][k]
            if ans.strip() in seen: continue  # identical answers add nothing
            seen.add(ans.strip()); cand.append((len(rs), rs, ans, gen_))
    stats["correct_edits"] += n_ok; stats["tasks_with_correct"] += bool(n_ok)
    for _, rs, ans, gen in sorted(cand, key=lambda t: t[0])[: a.per_task]:
        if a.strip_thinking:
            out.append({"instance_id": iid, "messages": [{"role": "system", "content": gen["system_edit"].replace("<|think|>", "")},
                                                         {"role": "user", "content": gen["prompt_edit"]}], "target": ans.strip()})
        else:
            out.append({"instance_id": iid, "messages": [{"role": "system", "content": gen["system_edit"]},
                                                         {"role": "user", "content": gen["prompt_edit"]}],
                        "target": f"<|channel>thought\n{rs.strip()}\n<channel|>{ans.strip()}", "raw_target": True})
        stats["kept"] += 1
random.Random(20261109).shuffle(out)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text("".join(json.dumps(x) + "\n" for x in out))
print(json.dumps(stats))
