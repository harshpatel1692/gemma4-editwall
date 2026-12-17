#!/usr/bin/env python3
"""Check the numbers stated in paper/kaggle_writeup.md against the generated result files (paper/results/*.json).
Each check names the sentence fragment that must appear in the writeup, built from the JSON values, so a number that
drifts from its source fails here. Usage: python3 -I scripts/paper/check_writeup.py"""
import json, sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
T = (R / "paper/kaggle_writeup.md").read_text(encoding="utf-8").replace("\u00a0", " ")  # no-break spaces keep table cells on one line
B = json.load(open(R / "paper/results/budget.json")); W = json.load(open(R / "paper/results/where_what.json"))
M = json.load(open(R / "paper/results/miss_analysis.json")); F = json.load(open(R / "paper/results/ft_mechanism.json"))
RS = json.load(open(R / "paper/results/repo_size.json")); L = json.load(open(R / "paper/results/leak_check.json"))
SP = json.load(open(R / "paper/results/soundness_public.json")); AG = json.load(open(R / "paper/results/agent_results.json"))
P = {k: v for k, v in B["pools"].items()}; S = B["structure"]; FI = B["find"]
e4, e2 = S["E4B"]["all"], S["E2B"]["all"]
single, multi = "single-site fix (one block, one file)", "multi-site fix (several blocks or files)"
pair = lambda d: f"{d['picked']} / {d['oracle']}"  # noqa: E731
gl = lambda d: f"+{d['gained']}/−{d['lost']}"  # noqa: E731
FT = dict(l.split(" vs ")[0].split()[-1:] + [l] for l in (R / "paper/tables/ft_compare.txt").read_text().splitlines() if l.strip())
own = lambda arm: FT[arm].split("oracle own ")[1].strip().replace("->", "→")  # noqa: E731  tasks with a correct edit among 8 samples
RF = {m: FI[m]["reference_site"] for m in ("E4B", "E2B")}
pct = lambda a, b: round(100 * a / b)  # noqa: E731
alt = ("full", "combo", "kimi", "mbr")
NET = [P[r][k]["gained"] - P[r][k]["lost"] for r in P for k in ("full", "agent_runs_only")]  # net gain of every pool that holds the other agent runs


def agent_run(name):  # resolved flag per task of one agent run
    out = {}
    for f in sorted((R / "runs/paper/grid" / name).glob("*/task_results.jsonl")):
        for line in f.read_text().splitlines():
            if line.strip():
                x = json.loads(line); out[x["instance_id"]] = bool(x["resolved"])
    return out


def sign_p(b, c):  # exact two-sided sign test on the discordant pairs
    import math
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def edit_share(run, pat, key):  # correct / sampled edits of one kind in one ERS run, in percent
    import re
    k = n = 0
    for f in sorted((R / "runs/paper/grid" / run / "sel").glob("*.json")):
        g = json.loads((R / "runs/paper/grid" / run / "gen" / f.name).read_text())
        n += len(g.get(key, [])); k += sum(bool(c.get("resolved")) for c in json.loads(f.read_text())["cands"] if re.fullmatch(pat, c["label"]))
    return f"{100 * k / n:.1f}%"


T1, T1b = agent_run("e4b_t1"), agent_run("e4b_t1_s2"); _ids = sorted(set(T1) & set(T1b)); assert len(_ids) == 100
_p_t1 = sign_p(sum(T1[i] and not T1b[i] for i in _ids), sum(T1b[i] and not T1[i] for i in _ids))
assert all(B["pools"][r][k]["p"] <= 0.0313 for r in ("ers_e2b_v4", "ers_e4b_v4") for k in ("full", "agent_runs_only")) and P["ers_e2b_v4"]["resampled_only"]["p"] <= 0.0313
checks = [
    f"two identical E4B runs at temperature 1.0 resolve {sum(T1.values())} and {sum(T1b.values())} tasks, p = {_p_t1:.3f})",
    f"moves the share of correct edits from {edit_share('ers_e4b_agent', r'ers[0-9]+', 'edits_raw')} to {edit_share('ers_e4b_graph', r'ers[0-9]+', 'edits_raw')} (E4B) and "
    f"{edit_share('ers_e2b_agent', r'ers[0-9]+', 'edits_raw')} to {edit_share('ers_e2b_graph', r'ers[0-9]+', 'edits_raw')} (E2B)",
    f"(E4B: {edit_share('ers_e4b_agent', r'r[0-9]+', 'refine_raw')} of edits correct against {edit_share('ers_e4b_agent', r'm[0-9]+', 'edits_raw2')})",
    f"24 edits and 8 tests take about {round((B['time']['E4B']['edits8_tests4'] + B['time']['E4B']['second_round']) / 10) * 10} s per task on E4B "
    f"({round(B['time']['E2B']['edits8_tests4'] + B['time']['E2B']['second_round'])} s on E2B), four more agent runs about {round((B['time']['E4B']['four_other_runs_mean_sum'] + B['time']['E2B']['four_other_runs_mean_sum']) / 2 / 60)} minutes",
    # abstract
    f"the E4B agent solves {e4['agent']} tasks, test-time selection adds {e4['added_by_selection']}, another {e4['written_not_picked']} have a correct fix that selection misses among about {round(P['ers_e4b_v6']['full']['cands_per_task'])} candidates, and {e4['never_written']} have none (E2B, about {round(P['ers_e2b_v7']['full']['cands_per_task'])} candidates: {e2['agent']}, {e2['added_by_selection']}, {e2['written_not_picked']}, {e2['never_written']})",
    f"8 E4B samples include a correct edit on {RF['E4B']['reference_site']} of {RF['E4B']['tasks']} tasks, against {RF['E4B']['agent_site']} where the agent edited (E2B: {RF['E2B']['reference_site']} against {RF['E2B']['agent_site']} of {RF['E2B']['tasks']})",
    f"of {S['E2B'][single]['tasks']} single-site (one-block) fixes it writes",
    f"lifts E4B from {P['ers_e4b_v6']['full']['agent']} to {P['ers_e4b_v6']['full']['picked']} tasks, none lost",
    f"it writes {S['E2B'][single]['written']} against E4B's {S['E4B'][single]['written']} but picks {S['E2B'][single]['picked']} against {S['E4B'][single]['picked']}",
    f"tasks, none lost ({P['ers_e4b_v6']['resampled_only']['picked']} without other agent runs)",
    f"E4B writes a correct fix for {pct(S['E4B'][single]['written'], S['E4B'][single]['tasks'])}% of single-site tasks but {pct(S['E4B'][multi]['written'], S['E4B'][multi]['tasks'])}% of multi-site ones",
    f"{B['counts']['distinct_patches']:,} graded candidate patches",
    f"({B['counts']['distinct_patches']:,} distinct patches;",
    f"about {round(B['time']['E4B']['edits8_tests4'] + B['time']['E4B']['second_round'], -1):.0f} s per task on E4B ({round(B['time']['E2B']['edits8_tests4'] + B['time']['E2B']['second_round'] ):.0f} s on E2B)",
    f"E2B's selection gain is net ({P['ers_e2b_v7']['full']['gained']} gained, {P['ers_e2b_v7']['full']['lost']} lost)",
    # section 2
    f"{SP['V2 public wheels, fresh cache']['keep']} verify; after repairing the input-side failures of Table 1, {SP['docker_sound']}",
    f"{SP['V2 public wheels, fresh cache']['passes_without_fix']} of 129 public tasks pass with an empty patch",
    f"a stale cache verifies {SP['V1 stale wheel cache']['keep']} public tasks, a fresh one {SP['V2 public wheels, fresh cache']['keep']}",
    f"verdict differs from Docker's on {SP['docker_sound'] + SP['subprocess_sound'] - 2 * SP['overlap']} public tasks",
    # section 3
    f"E4B resolves {AG['runs']['e4b_bf']['resolved']} tasks and E2B {AG['runs']['e2b_bf']['resolved']}",
    # section 4
    f"overlaps the reference fix on {FI['E4B']['site']['overlaps the reference fix']} of 100 tasks for E4B and {FI['E2B']['site']['overlaps the reference fix']} for E2B",
    f"from {RF['E4B']['agent_site']} to {RF['E4B']['reference_site']} of {RF['E4B']['tasks']} for E4B ({100 - RF['E4B']['tasks']} tomlkit tasks not graded) and {RF['E2B']['agent_site']} to {RF['E2B']['reference_site']} of {RF['E2B']['tasks']} for E2B",
    f"a correct edit on {RF['E4B']['missed']['reference_site']} of {RF['E4B']['missed']['tasks']} tasks for E4B and {RF['E2B']['missed']['reference_site']} of {RF['E2B']['missed']['tasks']} for E2B (agent's site: {RF['E4B']['missed']['agent_site']} and {RF['E2B']['missed']['agent_site']})",
    f"{pct(RF['E4B']['tasks'] - RF['E4B']['reference_site'], RF['E4B']['tasks'])}% (E4B) and {pct(RF['E2B']['tasks'] - RF['E2B']['reference_site'], RF['E2B']['tasks'])}% (E2B) of tasks still get no correct edit",
    f"moves E4B from {AG['runs']['e4b_bf']['resolved']} to {AG['runs']['e4b_loc']['resolved']} and E2B from {AG['runs']['e2b_bf']['resolved']} to {AG['runs']['e2b_loc']['resolved']}",
    # table 2
    f"|Agent's patch |1 |{e2['agent']} / {e2['agent']} |{e4['agent']} / {e4['agent']}|",
    f"|+ 24 resampled edits (E4B: 28) |17–26 |{pair(P['ers_e2b_v4']['resampled_only'])} |{pair(P['ers_e4b_v4']['resampled_only'])}|",
    f"|Five agent runs' patches, no resampled edit |3–4 |{pair(P['ers_e2b_v4']['agent_runs_only'])} |{pair(P['ers_e4b_v4']['agent_runs_only'])}|",
    f"|A: 24–28 resampled edits + five agent runs |19–29 |{pair(P['ers_e2b_v4']['full'])} |{pair(P['ers_e4b_v4']['full'])}|",
    f"|40–51 |{pair(P['ers_e2b_v6']['full'])} |{pair(P['ers_e4b_v6']['full'])}|",
    f"|C: B + 8 whole-file edits |46 |{pair(P['ers_e2b_v7']['full'])} |not run|",
    # section 5 text
    f"resampled edits alone give {gl(P['ers_e2b_v4']['resampled_only'])} on E2B and {gl(P['ers_e4b_v4']['resampled_only'])} on E4B; five agent runs' patches alone {gl(P['ers_e2b_v4']['agent_runs_only'])} and {gl(P['ers_e4b_v4']['agent_runs_only'])}; both together (pool A) {gl(P['ers_e2b_v4']['full'])} and {gl(P['ers_e4b_v4']['full'])} (p < 0.05 except {gl(P['ers_e4b_v4']['resampled_only'])})",
    f"|B without other agent runs |{round(P['ers_e2b_v6']['resampled_only']['cands_per_task'])}–{round(P['ers_e4b_v6']['resampled_only']['cands_per_task'])} |{pair(P['ers_e2b_v6']['resampled_only'])} |{pair(P['ers_e4b_v6']['resampled_only'])}|",
    f"It takes E4B from {P['ers_e4b_v6']['full']['agent']} to {P['ers_e4b_v6']['full']['picked']} ({gl(P['ers_e4b_v6']['full'])}, p = 0.016), {P['ers_e4b_v6']['resampled_only']['picked']} without other agent runs",
    f"four alternative rules reach {min(B['rules']['E4B'][r]['picked'] for r in alt)}–{max(B['rules']['E4B'][r]['picked'] for r in alt)} and each loses three",
    f"E2B writes a correct fix for {P['ers_e2b_v4']['full']['oracle']}, {P['ers_e2b_v6']['full']['oracle']}, then {P['ers_e2b_v7']['full']['oracle']} tasks while it picks {P['ers_e2b_v4']['full']['picked']}, {P['ers_e2b_v6']['full']['picked']}, then {P['ers_e2b_v7']['full']['picked']}.",
    f"with {round(P['ers_e2b_v7']['tests_per_task'])} tests per task, only {P['ers_e2b_v7']['tasks_with_valid_test']} of 100 tasks have a valid one (E4B, {round(P['ers_e4b_v6']['tests_per_task'])} tests: {P['ers_e4b_v6']['tasks_with_valid_test']})",
    f"In {M['ers_e2b_v7']['no_useful_test_signal']} of {M['ers_e2b_v7']['misses']} misses on E2B and {M['ers_e4b_v6']['no_useful_test_signal']} of {M['ers_e4b_v6']['misses']} on E4B",
    f"pick no more than {max(B['rules']['E2B'][r]['picked'] for r in alt)} of E2B's {P['ers_e2b_v7']['full']['oracle']}",
    f"|No valid test |{M['ers_e2b_v7']['counts']['no_valid_test']} |{M['ers_e4b_v6']['counts']['no_valid_test']}|",
    f"|Correct candidates pass no valid test |{M['ers_e2b_v7']['counts']['correct_pass_none']} |{M['ers_e4b_v6']['counts']['correct_pass_none']}|",
    f"|Winning group mixes correct and wrong candidates |{M['ers_e2b_v7']['counts']['within_group']} |{M['ers_e4b_v6']['counts']['within_group']}|",
    f"|A group without a correct candidate scores higher |{M['ers_e2b_v7']['counts']['wrong_group_wins']} |{M['ers_e4b_v6']['counts']['wrong_group_wins']}|",
    f"|Related-test check removes every correct candidate |{M['ers_e2b_v7']['counts']['gate_removed']} |{M['ers_e4b_v6']['counts']['gate_removed']}|",
    # section 6
    f"For {e4['never_written']} (E4B) and {e2['never_written']} (E2B) of 100 tasks",
    f"({S['E4B'][single]['tasks']} tasks; Figure 1), E4B writes a correct fix for {S['E4B'][single]['written']} ({pct(S['E4B'][single]['written'], S['E4B'][single]['tasks'])}%) and E2B for {S['E2B'][single]['written']}; when it spans several blocks or files ({S['E4B'][multi]['tasks']} tasks), for {S['E4B'][multi]['written']} ({pct(S['E4B'][multi]['written'], S['E4B'][multi]['tasks'])}%) and {S['E2B'][multi]['written']}",
    f"(E4B solves {S['E4B'][single]['agent']} and {S['E4B'][multi]['agent']}; E2B {S['E2B'][single]['agent']} and {S['E2B'][multi]['agent']})",
    f"E2B writes {S['E2B'][single]['written']} and picks {S['E2B'][single]['picked']}, E4B writes {S['E4B'][single]['written']} and picks {S['E4B'][single]['picked']}",
    f"{B['train_reference_site'][single]['written']} of {B['train_reference_site'][single]['tasks']} single-site tasks ({pct(B['train_reference_site'][single]['written'], B['train_reference_site'][single]['tasks'])}%) and {B['train_reference_site'][multi]['written']} of {B['train_reference_site'][multi]['tasks']} multi-site tasks ({pct(B['train_reference_site'][multi]['written'], B['train_reference_site'][multi]['tasks'])}%)",
    f"|SFT on reference fixes (427 edits) |{F['runs']['ers_e4b_ft_base_nothink']['correct_pct_of_sampled']}% → {F['runs']['ers_e4b_ft_gold']['correct_pct_of_sampled']}% |{own('ers_e4b_ft_gold')}|",
    f"|SFT on own correct edits, reasoning stripped (481) |{F['runs']['ers_e4b_ft_base_nothink']['correct_pct_of_sampled']}% → {F['runs']['ers_e4b_ft_sd_nothink']['correct_pct_of_sampled']:.1f}% |{own('ers_e4b_ft_sd_nothink')}|",
    f"|SFT on own correct edits with reasoning (481) |{F['runs']['ers_e4b_ft_base_think']['correct_pct_of_sampled']}% → {F['runs']['ers_e4b_ft_sd_think']['correct_pct_of_sampled']}% |{own('ers_e4b_ft_sd_think')}|",
    f"|DPO on own graded edits (186 pairs) |{F['runs']['ers_e4b_ft_base_think']['correct_pct_of_sampled']}% → {F['runs']['ers_e4b_ft_dpo']['correct_pct_of_sampled']}% |{own('ers_e4b_ft_dpo')}|",
    f"reasoning raises the share of correct edits from {F['runs']['ers_e4b_ft_base_nothink']['correct_pct_of_sampled']}% to {F['runs']['ers_e4b_ft_base_think']['correct_pct_of_sampled']}%",
    f"(median {F['targets']['edit_sft_v2.jsonl']['median_size']:.0f} changed lines against {F['runs']['ers_e4b_ft_base_nothink']['median_size_correct']:.0f})",
    f"({F['runs']['ers_e4b_ft_base_nothink']['new_identifier_pct_failed']:.0f}% → {F['runs']['ers_e4b_ft_gold']['new_identifier_pct_failed']:.0f}% of failed edits)",
    f"(one- or two-line edits {F['runs']['ers_e4b_ft_base_nothink']['one_two_line_pct']:.0f}% → {F['runs']['ers_e4b_ft_sd_nothink']['one_two_line_pct']:.0f}%)",
    # limitations, conclusion
    f"(median {round(RS['test_split']['median_files'] + 0.01)} source files, against {RS['competition_public']['median_files']} for the competition's public tasks)",
    f"({100 - P['ers_e2b_v4']['full']['oracle']} tasks fell to {100 - P['ers_e2b_v7']['full']['oracle']} as E2B's pool grew)",
    f"({L['results']['e2b_flagged']['n']} tasks: E2B +{L['results']['e2b_flagged']['gained']} on pool A; the other {L['results']['e2b_unflagged']['n']}: +{L['results']['e2b_unflagged']['gained']})",
    f"returns {P['ers_e4b_v4']['resampled_only']['gained']} to {P['ers_e2b_v4']['resampled_only']['gained']} tasks, adding four more agent runs {min(NET)} to {max(NET)}",
]
bad = [c for c in checks if c not in T]
for c in bad:
    print("NOT FOUND IN WRITEUP:", c)
print(f"{len(checks) - len(bad)} of {len(checks)} number checks pass")
sys.exit(1 if bad else 0)
