# Error budget (100 test tasks; CodeT selection, no hidden tests)

Pools: A = agent patch + 24 resampled edits + patches of 4 other agent runs; B = A + hypothesis-conditioned and
reasoning edits with inverted tests; C = B + whole-file edits (E2B only). `resampled only` = agent patch + ERS's own
edits; `agent runs only` = the patches of the five agent runs, no resampled edit. Tests are those of the pool.

| model | pool | cands/task | agent | picked | +gained/-lost | sign p | oracle | never written | resampled only: picked (+g/-l, p) / oracle | agent runs only: picked (+g/-l, p) / oracle | tests/task | tasks with a valid test |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E2B | A (`ers_e2b_v4`) | 19.1 | 8 | 18 | +10/-0 | 0.002 | 24 | 76 | 14 (+6/-0, 0.031) / 19 | 16 (+8/-0, 0.008) / 17 | 8 | 13 |
| E2B | B (`ers_e2b_v6`) | 40.2 | 8 | 15 | +8/-1 | 0.039 | 28 | 72 | 13 (+6/-1, 0.125) / 24 | 16 (+8/-0, 0.008) / 17 | 32 | 27 |
| E2B | C (`ers_e2b_v7`) | 46.4 | 8 | 16 | +9/-1 | 0.021 | 31 | 69 | 14 (+7/-1, 0.070) / 27 | 16 (+8/-0, 0.008) / 17 | 32 | 27 |
| E4B | A (`ers_e4b_v4`) | 28.8 | 23 | 29 | +6/-0 | 0.031 | 35 | 65 | 26 (+3/-0, 0.250) / 31 | 29 (+6/-0, 0.031) / 33 | 10.0 | 29 |
| E4B | B (`ers_e4b_v6`) | 51.4 | 23 | 30 | +7/-0 | 0.016 | 37 | 63 | 29 (+6/-0, 0.031) / 35 | 30 (+7/-0, 0.016) / 33 | 34.0 | 48 |

## Budget by the structure of the reference fix (pools of Figure 1: E4B pool B, E2B pool C)

| model | reference fix | tasks | agent | added by selection (net) | written, not picked | never written | written % |
|---|---|---|---|---|---|---|---|
| E4B | all | 100 | 23 | 7 | 7 | 63 | 37 |
| E4B | single-site fix (one block, one file) | 49 | 18 | 3 | 7 | 21 | 57 |
| E4B | multi-site fix (several blocks or files) | 51 | 5 | 4 | 0 | 42 | 18 |
| E4B | at most 10 changed lines | 41 | 17 | 4 | 6 | 14 | 66 |
| E4B | 11-40 changed lines | 33 | 4 | 2 | 1 | 26 | 21 |
| E4B | more than 40 changed lines | 26 | 2 | 1 | 0 | 23 | 12 |
| E2B | all | 100 | 8 | 8 | 15 | 69 | 31 |
| E2B | single-site fix (one block, one file) | 49 | 7 | 6 | 13 | 23 | 53 |
| E2B | multi-site fix (several blocks or files) | 51 | 1 | 2 | 2 | 46 | 10 |
| E2B | at most 10 changed lines | 41 | 7 | 6 | 11 | 17 | 59 |
| E2B | 11-40 changed lines | 33 | 0 | 1 | 4 | 28 | 15 |
| E2B | more than 40 changed lines | 26 | 1 | 1 | 0 | 24 | 8 |

## Finding: the resampling site (agent's edit site, BM25 fallback) relative to the reference fix

| model | tasks | overlaps the reference fix | same file, elsewhere | other file | of the never-written tasks: overlaps / elsewhere / other file |
|---|---|---|---|---|---|
| E4B | 100 | 61 | 23 | 16 | 31 / 19 / 13 of 63 |
| E2B | 100 | 50 | 25 | 25 | 29 / 19 / 21 of 69 |

Sampling 8 edits at the reference fix's region instead of the agent's (same tasks, same sampler); tasks with a correct edit:

| model | tasks | agent's site | reference site | agent's site overlapped the reference fix: tasks, correct at agent's site -> at reference site | agent's site missed it: tasks, correct at agent's site -> at reference site | correct per sampled edit, agent's site -> reference site |
|---|---|---|---|---|---|---|
| E2B | 100 | 15 | 22 | 50: 15 -> 14 | 50: 0 -> 8 | 11.2% -> 13.5% |
| E4B | 85 | 22 | 24 | 54: 20 -> 17 | 31: 2 -> 7 | 20.7% -> 21.8% |

## Repository size (non-test Python files and lines per snapshot)

Test split: median 31.5 files, 9592.5 lines. Competition public tasks (aggregate): median 506 files, 34761 lines.

| model | repositories | tasks | median files | resampling site overlaps the reference fix | written |
|---|---|---|---|---|---|
| E4B | smallest third | 33 | 14 | 19 (58%) | 13 |
| E4B | middle third | 34 | 31.5 | 18 (53%) | 9 |
| E4B | largest third | 33 | 106 | 24 (73%) | 15 |
| E2B | smallest third | 33 | 14 | 17 (52%) | 11 |
| E2B | middle third | 34 | 31.5 | 13 (38%) | 7 |
| E2B | largest third | 33 | 106 | 20 (61%) | 13 |

## Training tasks, edits sampled at the reference site (E4B, 24 samples with reasoning per task)

| reference fix | tasks | with a correct edit | % |
|---|---|---|---|
| all | 344 | 121 | 35 |
| single-site fix (one block, one file) | 139 | 86 | 62 |
| multi-site fix (several blocks or files) | 205 | 35 | 17 |
| at most 10 changed lines | 145 | 86 | 59 |
| 11-40 changed lines | 124 | 28 | 23 |
| more than 40 changed lines | 75 | 7 | 9 |

## Selection rules on the budget pools (CodeT was recorded before E4B's pool-B run; the other four are sensitivity checks)

| pool | rule | picked | +gained/-lost | sign p | written |
|---|---|---|---|---|---|
| E4B (`ers_e4b_v6`) | codet | 30 | +7/-0 | 0.016 | 37 |
| E4B (`ers_e4b_v6`) | full | 30 | +10/-3 | 0.092 | 37 |
| E4B (`ers_e4b_v6`) | combo | 29 | +9/-3 | 0.146 | 37 |
| E4B (`ers_e4b_v6`) | kimi | 29 | +9/-3 | 0.146 | 37 |
| E4B (`ers_e4b_v6`) | mbr | 26 | +6/-3 | 0.508 | 37 |
| E2B (`ers_e2b_v7`) | codet | 16 | +9/-1 | 0.021 | 31 |
| E2B (`ers_e2b_v7`) | full | 17 | +10/-1 | 0.012 | 31 |
| E2B (`ers_e2b_v7`) | combo | 18 | +11/-1 | 0.006 | 31 |
| E2B (`ers_e2b_v7`) | kimi | 17 | +10/-1 | 0.012 | 31 |
| E2B (`ers_e2b_v7`) | mbr | 16 | +9/-1 | 0.021 | 31 |

## Released graded candidates

19 runs, 38,141 candidate records, 13,829 distinct patches (1315 correct); distinct patches with conflicting grades across runs: 1.

## Generation time per task (seconds, mean)

| model | 8 edits + 4 tests | + 8 revisions, 8 fresh edits, 4 tests | agent run (baseline; median / mean) | 4 other agent runs (sum of means) |
|---|---|---|---|---|
| E2B | 33.0 | 92.1 | 132.2 / 167.7 | 543.1 |
| E4B | 27.0 | 41.8 | 121.1 / 134.8 | 647.7 |
