# Patch-selection benchmark

38,141 candidate fixes for software tasks, each with the signals available at test time and the grader's verdict.
The task: pick one candidate per task without looking at the verdict.

| run | tasks | agent alone | CodeT (paper) | oracle |
|---|---:|---:|---:|---:|
| `ers_e4b_v6` (pool B, Gemma 4 E4B) | 100 | 23 | 30 | 37 |
| `ers_e2b_v7` (pool C, Gemma 4 E2B) | 100 | 8 | 16 | 31 |

```bash
make data
python benchmark/score.py --run ers_e4b_v6 --run ers_e2b_v7                       # built-in rules
python benchmark/score.py --run ers_e4b_v6 --rule benchmark/example_rule.py:pick  # your rule
```

A rule is a function `record -> label`. The record (one task) has `cands` (per candidate: `label`, `applies`,
`compiles`, `repro_vec` = pass/fail on each model-written reproduction test, `repro_sig` = failure signature per test,
`repro_flips`, `related` = [failures, errors] of existing related tests, `p2p` = [still passing, passing on base],
`cluster` = candidates with the identical patch, `patch_len`), and task-level fields (`base_repro_pass`,
`base_related`, `n_tests`, `region_source`). `score.py` strips `resolved` before calling the rule.

These 100 tasks are the paper's test split and were used to develop its candidate sources; treat a new rule's score
as a test result once, and develop rules on other runs (for example `ers_e4b_v4`, `ers_e4b_selfgen` on the training
tasks) first. The same records are on Hugging Face as the `candidates` config of `harshpatel2898/sound-swe-tasks`.
