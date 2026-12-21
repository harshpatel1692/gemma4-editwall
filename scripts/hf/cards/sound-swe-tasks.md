---
license: apache-2.0
language:
- en
pretty_name: "Sound SWE Tasks for Small Agents (graded candidate fixes)"
size_categories:
- 10K<n<100K
task_categories:
- text-generation
tags:
- arxiv:2612.30224
- code
- software-engineering
- program-repair
- swe-bench
- coding-agents
- benchmark
- gemma
configs:
- config_name: tasks
  data_files:
  - split: train
    path: data/tasks/train.parquet
  - split: test
    path: data/tasks/test.parquet
- config_name: candidates
  data_files:
  - split: train
    path: data/candidates/train.parquet
- config_name: task_reports
  data_files:
  - split: train
    path: data/task_reports/train.parquet
- config_name: agent_runs
  data_files:
  - split: train
    path: data/agent_runs/train.parquet
- config_name: sft
  data_files:
  - split: train
    path: data/sft/train.parquet
- config_name: selfdistill
  data_files:
  - split: train
    path: data/selfdistill/train.parquet
- config_name: selfdistill_nothink
  data_files:
  - split: train
    path: data/selfdistill_nothink/train.parquet
- config_name: dpo
  data_files:
  - split: train
    path: data/dpo/train.parquet
---

# Sound SWE Tasks for Small Agents

Data for the paper **[Small Coding Agents Fail at the Edit, Not the Search](https://arxiv.org/abs/2612.30224)** (an error budget for Gemma 4 E2B and
E4B on grader-faithful software tasks). Code: [github.com/harshpatel1692/gemma4-editwall](https://github.com/harshpatel1692/gemma4-editwall) ·
Walkthrough: [gemma4-editwall.harshpatel.live](https://gemma4-editwall.harshpatel.live) ·
Repository snapshots: [harshpatel2898/sound-swe-tasks-snapshots](https://huggingface.co/datasets/harshpatel2898/sound-swe-tasks-snapshots) ·
LoRA adapters: [collection](https://huggingface.co/harshpatel2898).

It holds:

1. **444 Python software-engineering tasks** from 15 permissively licensed libraries. Each task fails without its
   reference fix and passes twice with it under the unmodified grader of the Gemma 4 Developer Agent competition.
2. **38,141 graded candidate fixes** from 19 runs of Gemma 4 E2B and E4B: every candidate carries the signals a
   selector may use at test time (applies, compiles, reproduction-test pass vector, related and pass-to-pass tests,
   cluster) and the true grade. This is a ready-made **patch-selection benchmark**.
3. The agents' own patches and results, the testbed funnel (1,142 built tasks and why 698 were rejected), typed call
   graphs, and the fine-tuning data (reference-edit SFT, self-distilled edits, DPO pairs).

No competition data is included.

## Quick start

```python
from datasets import load_dataset

tasks = load_dataset("harshpatel2898/sound-swe-tasks", "tasks")            # train 344 / test 100
cands = load_dataset("harshpatel2898/sound-swe-tasks", "candidates")["train"]
e4b = cands.filter(lambda r: r["run"] == "ers_e4b_v6")                      # pool B, E4B
print(e4b[0]["label"], e4b[0]["source"], e4b[0]["resolved"])
```

The raw release files (the format the code reads) are under `raw/`:

```bash
hf download harshpatel2898/sound-swe-tasks --repo-type dataset --include "raw/*" --local-dir data
```

## Configs

| config | rows | one row is |
|---|---:|---|
| `tasks` | 344 + 100 | a verified task: `instance_id`, `repo`, `base_commit`, `problem_statement`, `patch` (reference fix), `test_patch`, `statement_source` (`issue` for the linked issue, 47%; else `pull_request` title and body), `pool` |
| `task_reports` | 1,142 | a built task: `verified`, `repaired`, `reason` (`gold_fails`, `passes_without_fix`), `cause` class, first error lines, missing modules |
| `candidates` | 38,141 | a candidate fix of one task in one run: `run`, `label`, `source`, `patch` (agent patches) or `new_region` + `region_path/start/end` (resampled edits replace one region), `applies`, `compiles`, `repro_vec`, `repro_flips`, `related`, `p2p`, `cluster`, **`resolved`** (the grader's verdict) |
| `agent_runs` | 1,400 | one agent run on one test task: `config` (14 configurations of E2B/E4B, two with a second seed), `resolved`, `patch`, tool calls, LLM calls, duration |
| `sft` | 428 | ERS edit prompt -> reference SEARCH/REPLACE edit |
| `selfdistill` / `selfdistill_nothink` | 481 each | the model's own grader-verified correct edits, with / without the reasoning that produced them |
| `dpo` | 186 | prompt, chosen (correct own edit), rejected (incorrect own edit) |

`messages` in the training configs is JSON text (the chat in the competition's template order).
Candidate labels: `agent` = the agent's own patch; `a_*` = the patch of another agent run; `ers*`, `m*`, `r*` =
first-round, fresh and revised resampled edits; `t*`, `h*`, `p*`, `f*` = reasoning, hypothesis-conditioned, plain and
whole-file edits. The text of a whole-file edit (`f*`) needs the repository snapshot; rebuild it with
`ers.gen_candidates` from `raw/results/ers_runs/<run>/gen/`.

### Runs and the names used in the paper

| paper | `run` |
|---|---|
| pool A (agent patch, 24-28 resampled edits, patches of 4 other agent runs) | `ers_e2b_v4`, `ers_e4b_v4` |
| pool B (A + hypothesis-conditioned and reasoning edits, inverted tests) | `ers_e2b_v6`, `ers_e4b_v6` |
| pool C (B + whole-file edits, E2B only) | `ers_e2b_v7` |
| edits at the agent's site vs at the reference fix's site | `ers_*_agent`, `ers_*_gold` |
| graph-retrieved context in the edit prompt | `ers_*_graph` |
| fine-tuning arms and their matched base runs | `ers_e4b_ft_*` |
| 344 training tasks, 24 reasoning samples at the reference site | `ers_e4b_selfgen`, `ers_e4b_selfgen2` |

## The selection benchmark

Group `candidates` by (`run`, `instance_id`). A selector sees everything except `resolved` and picks one label per
task; the score is the number of tasks whose picked candidate is resolved. Baselines from the paper (CodeT-style
agreement with model-written reproduction tests): **30 / 100** on `ers_e4b_v6` (37 tasks have a correct candidate),
**16 / 100** on `ers_e2b_v7` (31). The GitHub repo has a scorer (`benchmark/`) and the rules used in the paper. Do not
read `resolved` in a rule; the tasks of a run are the paper's test split, so report results on them as test results
only once.

## How the tasks were built

1,923 merged fix-plus-test pull requests were mined from 16 libraries (none among the competition's four), built into repository snapshots with pinned wheels, and
verified with the competition's unmodified grader after one automatic environment-repair pass: a task is kept when
it fails with an empty patch and passes twice with the reference fix. 1,142 tasks were built; 444 from 15 libraries pass (`task_reports` records why the others failed, e.g.
the grader disables the anyio pytest plugin, so tests that need it cannot pass). Splits: `test` = the 100 tasks the
paper evaluates on (stratified by repository), `train` = the other 344; 8 training tasks whose issue text recurs in a
test task are excluded from the fine-tuning data.

## Known issues

- Problem statements were not audited; some tasks may be unsolvable from their text.
- In the E4B reference-site run (`ers_e4b_gold`) 15 tomlkit test tasks were not graded; the paper reports that
  analysis on 85 tasks.
- One distinct patch has conflicting grades across runs; `starlette_3720` is flaky (graded both ways once in 10,290).
- The libraries are small and mid-sized (median 31.5 source files) and popular; Gemma 4 may have seen them in training.

## Licenses

Annotations, results, candidate records and training data: Apache-2.0. Task texts (issues, pull requests, patches)
and code in the snapshots come from the repositories below, under their own licenses:

| repository | license | tasks |
|---|---|---:|
| pallets/click | BSD-3-Clause | 104 |
| python-poetry/tomlkit | MIT | 73 |
| pallets/werkzeug | BSD-3-Clause | 46 |
| python-attrs/attrs | MIT | 36 |
| marshmallow-code/marshmallow | MIT | 36 |
| jd/tenacity | Apache-2.0 | 34 |
| fastapi/typer | MIT | 32 |
| hynek/structlog | MIT or Apache-2.0 | 20 |
| Textualize/textual | MIT | 19 |
| pygments/pygments | BSD-2-Clause | 16 |
| pallets/jinja | BSD-3-Clause | 9 |
| executablebooks/markdown-it-py | MIT | 7 |
| encode/starlette | BSD-3-Clause | 6 |
| agronholm/anyio | MIT | 3 |
| python-jsonschema/jsonschema | MIT | 3 |

Model outputs were generated with Gemma 4 E2B/E4B (Apache-2.0).

## Citation

```bibtex
@misc{patel2026edit,
  title  = {Small Coding Agents Fail at the Edit, Not the Search: An Error Budget for Gemma 4 on Grader-Faithful Software Tasks},
  author = {Patel, Harsh},
  year   = {2026},
  eprint = {2612.30224},
  archivePrefix = {arXiv},
  primaryClass = {cs.SE},
  url    = {https://arxiv.org/abs/2612.30224}
}
```

The same raw files, in the version cited in the competition, are on Kaggle:
[harshpatel1692/sound-swe-tasks-small-agents](https://www.kaggle.com/datasets/harshpatel1692/sound-swe-tasks-small-agents) (snapshots: [harshpatel1692/sound-swe-tasks-snapshots](https://www.kaggle.com/datasets/harshpatel1692/sound-swe-tasks-snapshots)), with a
CPU [reproduction notebook](https://www.kaggle.com/code/harshpatel1692/fail-at-the-edit-not-the-search-reproduction).
