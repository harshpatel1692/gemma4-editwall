<div align="center">

# Small Coding Agents Fail at the Edit, Not the Search

**An error budget for Gemma 4 E2B and E4B on grader-faithful software tasks**

[![arXiv](https://img.shields.io/badge/arXiv-2612.30224-b31b1b.svg)](https://arxiv.org/abs/2612.30224)
[![Paper PDF](https://img.shields.io/badge/paper-PDF-blue.svg)](paper/main.pdf)
[![Site](https://img.shields.io/badge/site-gemma4--editwall.harshpatel.live-0a7.svg)](https://gemma4-editwall.harshpatel.live)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-sound--swe--tasks-ffcc4d.svg)](https://huggingface.co/datasets/harshpatel2898/sound-swe-tasks)
[![Adapters](https://img.shields.io/badge/%F0%9F%A4%97%20LoRA-E4B%20adapters-ffcc4d.svg)](https://huggingface.co/harshpatel2898)
[![Kaggle dataset](https://img.shields.io/badge/Kaggle-dataset-20beff.svg)](https://www.kaggle.com/datasets/harshpatel1692/sound-swe-tasks-small-agents)
[![Kaggle](https://img.shields.io/badge/Kaggle-notebook-20beff.svg)](https://www.kaggle.com/code/harshpatel1692/fail-at-the-edit-not-the-search-reproduction)
[![License](https://img.shields.io/badge/license-Apache--2.0%20%2B%20CC--BY--4.0-lightgrey.svg)](LICENSE)

</div>

> Small local coding agents are expected to fail at navigation. Grading every candidate patch for 100 test tasks
> offline shows they mostly don't: they reach the right code, and then cannot write a correct change, above all when
> the fix spans more than one place.

A shorter version of this work won **[Overall Best Paper](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper/hackathon-winners)** in the Gemma 4 Developer Agent paper track on Kaggle (2026).
This repository has the full paper, all code, and a one-command CPU reproduction of every number.

## The result in three numbers

| finding | evidence |
|---|---|
| **The error budget.** Of 100 test tasks, the E4B agent solves 23; test-time selection adds 7; on 7 more a correct fix was written but not picked; **63 have no correct fix** among about 51 candidates (E2B: 8 / 8 / 15 / 69) | `scripts/paper/budget.py` -> `paper/tables/budget.md` |
| **Finding is the cheap part.** The site the agent edits overlaps the reference fix on 61 of 100 tasks (E4B); handed one region of the reference fix instead, 72% of tasks still get no correct edit | `paper/tables/budget.md`, `paper/results/budget.json` |
| **Writing is the wall.** E4B writes a correct fix for 57% of single-site tasks but 18% of multi-site ones (344 training tasks: 62% vs 17%); LoRA fine-tuning on a few hundred examples does not raise edit correctness (SFT on reference fixes: 20.2% -> 13.2% correct per sampled edit) | `paper/tables/budget.md`, `paper/tables/ft_compare.txt`, `FINETUNING.md` |

The site at **[gemma4-editwall.harshpatel.live](https://gemma4-editwall.harshpatel.live)** is a short interactive summary:
switch models, filter the 100 tasks, try selection rules on the graded candidates, and step through a worked example.

## Reproduce (CPU, a few minutes)

```bash
git clone https://github.com/harshpatel1692/gemma4-editwall && cd gemma4-editwall
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
make data        # 650 MB from huggingface.co/datasets/harshpatel2898/sound-swe-tasks into ./data
make reproduce   # the error budget, Tables 2-4, all Section 5-8 numbers, Figure 1
make test        # 452 unit tests on CPU
```

Without `make`: `python scripts/download_data.py`, `python scripts/reproduce.py`, `python -m pytest tests/paper`
(each Makefile target is one command; see `Makefile`).

The same files are on Kaggle: `pip install kaggle six`, put your Kaggle API token in `~/.kaggle/kaggle.json`, then
`python scripts/download_data.py --source kaggle`. Or run everything in the browser with the
[Kaggle notebook](https://www.kaggle.com/code/harshpatel1692/fail-at-the-edit-not-the-search-reproduction), no install.

Every number in the paper is checked against the result files by `make check`. What needs more than a CPU:

| tier | what | needs | how |
|---|---|---|---|
| 0 | every table, figure and number in the paper | CPU, `make data` | `make reproduce` |
| 1 | score your own patch-selection rule on 38,141 graded candidates | CPU | `make benchmark` / [`benchmark/`](benchmark/) |
| 2 | re-grade a candidate with the unmodified grader | Docker, the snapshots dataset, the competition's harness | [ENVIRONMENT.md](ENVIRONMENT.md#grading) |
| 3 | regenerate candidate edits (Edit ReSampling) | one 24-48 GB GPU, vLLM 0.19.1, Gemma 4 E2B/E4B | [ENVIRONMENT.md](ENVIRONMENT.md#generation) |
| 4 | train the four LoRA arms and run the sanity checks | one 48 GB GPU (24 GB with `--ple-cpu`) | [FINETUNING.md](FINETUNING.md) |
| 5 | rebuild the 444-task pool from GitHub | Docker, network, the competition's harness | [`tasks/`](tasks/) |

The agent runs themselves used the competition's harness and model serving stack, which are not redistributed; their
patches and per-task results are in the dataset (`agent_runs`).

## What is released

| artifact | where |
|---|---|
| 444 execution-verified Python tasks (train 344 / test 100), the testbed funnel of 1,142 built tasks, call graphs | [🤗 sound-swe-tasks](https://huggingface.co/datasets/harshpatel2898/sound-swe-tasks) (Parquet + raw files) · [Kaggle](https://www.kaggle.com/datasets/harshpatel1692/sound-swe-tasks-small-agents) (same raw files) |
| 38,141 graded candidate fixes with their test-time signals (a patch-selection benchmark) | same, config `candidates` |
| agent patches and results, fine-tuning data (SFT, self-distillation, DPO) | same, configs `agent_runs`, `sft`, `selfdistill`, `dpo` |
| repository snapshots of all 444 tasks (15 GB) | [🤗 sound-swe-tasks-snapshots](https://huggingface.co/datasets/harshpatel2898/sound-swe-tasks-snapshots) · [Kaggle](https://www.kaggle.com/datasets/harshpatel1692/sound-swe-tasks-snapshots) |
| the four E4B LoRA adapters of the fine-tuning study + an overfit sanity adapter | [🤗 harshpatel2898](https://huggingface.co/harshpatel2898) (`gemma-4-e4b-edit-lora-*`) |
| code: task mining and verification, BM25 locator, Edit ReSampling, selection rules, trainers, analysis | this repo |

## Repository layout

```
paper/            main.tex, main.pdf, figures/, tables/, results/ (JSON behind every table), evidence/ (GPU sanity outputs)
docs/             the summary site (static; served at gemma4-editwall.harshpatel.live)
scripts/paper/    Edit ReSampling (ers.py), selection rules, budget and analysis scripts, trainers (edit_sft_train.py, edit_pref_train.py)
scripts/          reproduce.py, download_data.py, hf/ (dataset and adapter card builders), site/ (site data)
benchmark/        the patch-selection benchmark: loader, baseline rules, scorer
tasks/            task-pool pipeline: mine PRs, build snapshots, fetch wheels, verify with the grader, repair
tools/            BM25 locator
tests/paper/      unit tests
infra/            cloud job scripts (spot instances; fill in env.example.sh)
FINETUNING.md     the SFT / self-distillation / DPO recipe on E4B
DATA.md           data layout and field reference
ENVIRONMENT.md    software, hardware and the competition harness
```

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

## License

Code, results and adapters: [Apache-2.0](LICENSE). Paper text and figures: [CC-BY-4.0](LICENSE-paper). Task texts
and snapshot code come from 15 open-source repositories under their own licenses ([LICENSES.md](LICENSES.md)).
Gemma is a model family by Google; this project is not affiliated with Google or Kaggle. See [NOTICE](NOTICE).
