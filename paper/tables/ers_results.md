# ERS results (pool100; resolved counts graded by the unmodified grader)

| condition | n | agent alone | ERS selected (rule full) | ERS selected (CodeT) | CodeT, ERS own edits only | oracle any candidate | oracle own edits | correct % of usable edits | correct % of SAMPLED edits | cands/task |
|---|---|---|---|---|---|---|---|---|---|---|
| ers_e2b_agent (v3) | 100 | 8 | 15 | 14 | 14 | 19 | 19 | 14.9 | 10.3 | 17.0 |
| ers_e2b_gold | 100 | 8 | 17 | 14 | 14 | 23 | 22 | 18.4 | None | 6.6 |
| ers_e2b_graph | 100 | 8 | 14 | 13 | 13 | 16 | 16 | 16.5 | None | 6.3 |
| ers_e2b_v4 (v3) | 100 | 8 | 18 | 18 | 14 | 24 | 19 | 15.0 | 10.3 | 19.1 |
| ers_e2b_v5 (v3) | 100 | 8 | 17 | 17 | 13 | 24 | 19 | 14.9 | 10.3 | 20.5 |
| ers_e2b_v6 (v3) | 100 | 8 | 15 | 15 | 13 | 28 | 24 | 14.9 | 10.3 | 40.2 |
| ers_e2b_v7 (v3) | 100 | 8 | 17 | 16 | 14 | 31 | 27 | 15.0 | 10.3 | 46.4 |
| ers_e4b_agent (v3) | 100 | 23 | 23 | 24 | 24 | 31 | 28 | 20.9 | 19.2 | 22.6 |
| ers_e4b_dpo | 100 | 24 | 25 | 26 | 26 | 31 | 28 | 24.1 | 23.0 | 8.5 |
| ers_e4b_ft_base_nothink | 100 | 23 | 25 | 26 | 26 | 30 | 27 | 21.9 | 20.2 | 8.3 |
| ers_e4b_ft_base_think | 100 | 24 | 25 | 26 | 26 | 32 | 30 | 24.3 | 23.2 | 8.5 |
| ers_e4b_ft_dpo | 100 | 24 | 26 | 26 | 26 | 30 | 27 | 24.4 | 23.4 | 8.6 |
| ers_e4b_ft_gold | 100 | 24 | 18 | 23 | 23 | 28 | 22 | 16.4 | 13.2 | 7.3 |
| ers_e4b_ft_sd_nothink | 100 | 23 | 24 | 26 | 26 | 29 | 24 | 20.5 | 18.0 | 7.9 |
| ers_e4b_ft_sd_think | 100 | 24 | 28 | 27 | 27 | 32 | 29 | 24.6 | 23.8 | 8.6 |
| ers_e4b_gold | 85 | 21 | 22 | 24 | 24 | 30 | 24 | 23.1 | None | 8.4 |
| ers_e4b_graph | 100 | 24 | 23 | 25 | 25 | 30 | 26 | 22.3 | None | 8.1 |
| ers_e4b_kto | 100 | 24 | 25 | 25 | 25 | 30 | 27 | 23.9 | 22.6 | 8.4 |
| ers_e4b_selfgen | 344 | 0 | 79 | 12 | 12 | 110 | 110 | 22.9 | 21.9 | 7.7 |
| ers_e4b_selfgen2 | 344 | 0 | 72 | 0 | 0 | 118 | 118 | 22.2 | 21.1 | 15.2 |
| ers_e4b_sft | 100 | 24 | 22 | 25 | 25 | 28 | 23 | 16.5 | 13.5 | 7.4 |
| ers_e4b_sft2 | 100 | 24 | 18 | 24 | 24 | 28 | 24 | 19.1 | 16.6 | 7.8 |
| ers_e4b_sft3 | 100 | 24 | 28 | 28 | 28 | 33 | 29 | 23.8 | 22.8 | 8.5 |
| ers_e4b_sft4 | 100 | 24 | 24 | 25 | 25 | 31 | 28 | 22.9 | 19.9 | 7.8 |
| ers_e4b_sft5 | 100 | 23 | 23 | 24 | 24 | 25 | 9 | 16.7 | 2.0 | 1.8 |
| ers_e4b_think | 100 | 24 | 26 | 25 | 25 | 28 | 24 | 27.7 | 22.2 | 4.1 |
| ers_e4b_v4 (v3) | 100 | 23 | 27 | 29 | 26 | 35 | 28 | 20.9 | 19.2 | 28.8 |
| ers_e4b_v5 (v3) | 100 | 23 | 26 | 28 | 25 | 35 | 28 | 20.9 | 19.2 | 29.1 |
| ers_e4b_v6 (v3) | 100 | 23 | 30 | 30 | 29 | 37 | 33 | 20.9 | 19.2 | 51.4 |

## Matched: rewrite at the agent's location vs at the reference fix's location (same tasks, first-round rewrites only)

| model | n | agent | agent-loc selected | agent-loc oracle | agent-loc pass@1 % | gold-loc selected | gold-loc oracle | gold-loc pass@1 % |
|---|---|---|---|---|---|---|---|---|
| e2b | 100 | 8 | 14 | 15 | 15.5 | 17 | 23 | 18.4 |
| e4b | 85 | 21 | 21 | 26 | 22.4 | 22 | 30 | 23.1 |

## Stage ablation (oracle = any candidate in the pool resolves; selected = CodeT rule restricted to the pool)

| condition | agent | + round-1 edits (8) | + fresh edits (8) | + revisions (8) | + other agent configs | + thinking edits |
|---|---|---|---|---|---|---|
| ers_e2b_agent | 8 / 8 | 13 / 15 | 14 / 18 | 14 / 19 | - | - |
| ers_e2b_v4 | 8 / 8 | 13 / 15 | 14 / 18 | 14 / 19 | 18 / 24 | - |
| ers_e2b_v5 | 8 / 8 | 12 / 15 | 13 / 18 | 13 / 19 | 17 / 24 | 17 / 24 |
| ers_e2b_v6 | 8 / 8 | 12 / 15 | 13 / 18 | 13 / 19 | 17 / 24 | 16 / 27 |
| ers_e2b_v7 | 8 / 8 | 12 / 15 | 13 / 18 | 13 / 19 | 17 / 24 | 16 / 27 |
| ers_e4b_agent | 23 / 23 | 24 / 30 | 24 / 30 | 24 / 31 | - | - |
| ers_e4b_v4 | 23 / 23 | 25 / 30 | 25 / 30 | 25 / 31 | 29 / 35 | 29 / 35 |
| ers_e4b_v5 | 23 / 23 | 25 / 30 | 25 / 30 | 25 / 31 | 28 / 35 | 28 / 35 |
| ers_e4b_v6 | 23 / 23 | 26 / 30 | 26 / 30 | 27 / 31 | 30 / 35 | 30 / 35 |

Cells: selected / oracle, resolved tasks.
