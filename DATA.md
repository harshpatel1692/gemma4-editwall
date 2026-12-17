# Data

`make data` downloads the release into `./data` (from [🤗 harshpatel2898/sound-swe-tasks](https://huggingface.co/datasets/harshpatel2898/sound-swe-tasks),
folder `raw/`; the same files as the Kaggle dataset `harshpatel1692/sound-swe-tasks-small-agents` minus `code/`, which is
this repository). `make snapshots` adds the 444 repository snapshots (15 GB) into `./data/snapshots`. On Hugging Face the
main tables are also available as Parquet configs for `datasets.load_dataset` (see the dataset card).

## Contents

| path | what |
|---|---|
| `tasks.jsonl` | 444 Python SWE tasks from 15 permissively licensed repositories, each failing without its fix and passing twice with it under the competition's unmodified grader (`instance_id`, `repo`, `base_commit`, `problem_statement`, `patch`, `test_patch`, `statement_source`, ...). The problem statement is the linked issue (`statement_source` = `issue`, 47% of tasks) or, when there is none, the pull-request title and body (`pull_request`); statements were not audited |
| `task_reports.jsonl` | all 1,142 built tasks: verified or not, failure reason and cause class (the testbed funnel) |
| `wheels_lock/<pool>.txt` | exact wheel files + sha256 per repository; `tasks/fetch_wheels.py` re-downloads them from PyPI |
| `graphs/<instance_id>.json` | typed, directed call graphs incl. `self.`/`super()` calls and async definitions |
| `results/agent_runs/<config>/` | Gemma 4 E2B/E4B agent runs on the 100-task test split: per-task `task_results.jsonl` and submitted `patches/` (traces omitted) |
| `results/ers_runs/<run>/gen/` | Edit ReSampling generations: candidate edits (raw model output), reproduction tests, region, prompts |
| `results/ers_runs/<run>/sel/` | **graded candidates**: per candidate the test-time signals (applies, compiles, related-test pass/fail, per reproduction test pass vector and failure signature, cluster size) and `resolved` = the unmodified grader's verdict |
| `results/training_data/` | fine-tuning data: reference-edit SFT, self-distilled edits (with/without reasoning), DPO pairs |
| `FINETUNING.md` (also in this repo) | how the SFT / self-distillation / DPO arms were run on E4B: data construction, trainer settings, the sliding-window mask fix, sanity checks, serving with LoRA, comparison |
| `results/sanity/` | training-forward vs served log-likelihood check and overfit test |
| `results/tables`, `results/results`, `results/figures` | every table and figure of the paper, and the JSON behind them (`tables/budget.md` holds most numbers of Sections 4-6) |
| `results/EXPERIMENTS.md` | dated experiment log, including the entry recording the selection rule before E4B's pool-B run, and the defects found and fixed |

Splits: `infra/aws/paper/tasksets/pool100.txt` (test, 100 tasks) and `train344.txt`.

## Runs and the names used in the writeup

| writeup | run folder under `results/ers_runs/` |
|---|---|
| pool A (agent patch, 24-28 resampled edits, patches of 4 other agent runs) | `ers_e2b_v4`, `ers_e4b_v4` |
| pool B (A + hypothesis-conditioned and reasoning edits, inverted tests) | `ers_e2b_v6`, `ers_e4b_v6` |
| pool C (B + whole-file edits, E2B only) | `ers_e2b_v7` |
| edits at the agent's site vs at the reference fix's site | `ers_*_agent`, `ers_*_gold` |
| graph-retrieved context in the edit prompt | `ers_*_graph` |
| fine-tuning arms and their matched base runs | `ers_e4b_ft_*` |
| 344 training tasks, 24 reasoning samples at the reference site | `ers_e4b_selfgen`, `ers_e4b_selfgen2` |

Candidate labels inside a `sel` record: `agent` = the agent's own patch; `a_*` = the patch of another agent run;
`ers*`, `m*`, `r*` = first-round, fresh and revised resampled edits; `t*`, `h*`, `p*`, `f*` = reasoning,
hypothesis-conditioned, plain (pool B) and whole-file edits.

## The graded-candidate selection benchmark

Each `sel/<instance_id>.json` holds the candidate patches of one task with everything a selector may use at test time
and the true outcome. A selector maps a record to one candidate label; score = how many tasks the chosen candidate
resolves. Baselines from the paper (`scripts/paper/ers.py:codet_pick`): CodeT 30/100 on `ers_e4b_v6` (37 tasks
have a correct candidate), 16/100 on `ers_e2b_v7` (31). Rules must not read `resolved`; `tests/paper/test_ers.py`
checks this for the built-in rules. Candidate patch text is reconstructed from `gen/` with `ers.gen_candidates`.

## Numbers not recomputed on CPU

| numbers | why | files |
|---|---|---|
| public-task rows of Table 1 | need the competition's data | `paper/tables/soundness_public.md`, `scripts/paper/soundness_public.py` |
| audit of the competition's code graphs | need the competition's data | `paper/tables/graph_audit.md`, `scripts/paper/audit_graphs.py` |
| repository sizes; where failed patches land | need the snapshots | `paper/results/repo_size.json`, `where_what.json`, `scripts/paper/repo_size.py`, `where_what.py` |
| train/serve log-likelihood check, overfit test, DPO pair accuracy | need a GPU | `paper/evidence/sanity/`, `FINETUNING.md` |
