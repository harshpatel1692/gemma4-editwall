# Environment

## CPU (Tier 0-1: reproduce, test, benchmark)

Python 3.10-3.14 with `requirements.txt` (numpy, matplotlib, pytest, huggingface_hub, pyarrow, pandas). The analysis
scripts themselves need only the standard library; matplotlib draws Figure 1. Tested on Ubuntu (WSL2) with Python
3.12 and 3.14, and on Kaggle's CPU notebook image. Runtime: `make reproduce` takes 1-12 minutes depending on disk speed.

## Grading

Every candidate in the dataset was graded by the **unmodified grader of the Gemma 4 Developer Agent competition**
(`swegemma` 0.2.11 with `adk-submission` 0.2.13, its air-gapped `swebench-sandbox` Docker image built from the
competition's `Dockerfile.public`, and the competition's wheelhouse). These are part of the competition's data and are
not redistributed here. To re-grade:

1. Accept the competition rules on Kaggle and download its data into `competition_description/competition_data/`
   (`kaggle competitions download -c gemma-4-developer-agent`).
2. Install the harness wheels from that folder into your environment and build the sandbox image:
   `bash infra/local/build_sandbox.sh` (Docker required).
3. Download the snapshots: `make snapshots` (15 GB; or single files, see DATA.md).
4. Grade: `python scripts/paper/ers.py select --tasks <tasks.jsonl> --pool-root <pools> --out <run> --grade-only`
   regrades every candidate of a run; `python tasks/verify_pool.py <pool>` checks tasks (empty patch fails, reference
   fix passes twice).

Grading conditions as used: fresh snapshot per candidate, injected wheels, no network, the protected-file reset and
JUnit validation of the harness, pytest run with `-p no:anyio` as the harness does.

## Generation

Edit ReSampling (`scripts/paper/ers.py generate | refine | gen6 | gen7`) talks to an OpenAI-compatible endpoint and
uses only the standard library. The paper served Gemma 4 with **vLLM 0.19.1** and the competition scorer's flags:

```bash
docker run --gpus all --ipc=host -p 8000:8000 -v /models:/models vllm/vllm-openai:v0.19.1 \
  --model /models/gemma-4-e4b-it-qat-w4a16-ct --served-model-name gemma-4-e4b-it-qat-w4a16-ct \
  --tool-call-parser gemma4 --reasoning-parser gemma4 --enable-auto-tool-choice \
  --max-model-len 32768 --dtype bfloat16 --gpu-memory-utilization 0.90 \
  --reasoning-config '{"reasoning_start_str": "<|channel>", "reasoning_end_str": "<channel|>"}' \
  --no-scheduler-reserve-full-isl
```

Checkpoints: `google/gemma-4-E2B-it-qat-w4a16-ct` and `google/gemma-4-E4B-it-qat-w4a16-ct` (the int4 QAT checkpoints the
competition serves; Apache-2.0). Serving LoRA on `Gemma4ForConditionalGeneration` needs the competition's vLLM 0.19.1
wheel installed over the stock image (the stock image rejects it). For E2B/E4B the stock image's transformers works;
the paper's training used transformers 5.13.1.

Example, pool A for E4B on the 100 test tasks:

```bash
python scripts/paper/ers.py generate --tasks data/tasks.jsonl --snapshots data/snapshots \
  --ids infra/aws/paper/tasksets/pool100.txt --agent-runs <agent run dir> \
  --model gemma-4-e4b-it-qat-w4a16-ct --n 8 --m 4 --out runs/ers_e4b_v4
python scripts/paper/ers.py refine ...   # revisions and fresh edits (see infra/aws/paper/plans/)
```

The exact settings of every run are in `infra/aws/paper/plans/*.txt` and `infra/aws/paper/jobs/*.sh`. Sampling on a
GPU is not bit-reproducible: a regenerated pool will differ candidate by candidate; compare totals, not individual
candidates.

## Hardware used

| step | hardware |
|---|---|
| task-pool build + verification | CPU spot instances, Docker |
| agent runs, E2B/E4B, 100 tasks | 1x NVIDIA L4 or A10G (24 GB) |
| Edit ReSampling generation | 1x L4 / A10G |
| grading of candidates | CPU, Docker |
| LoRA training + serving with an adapter | 1x L40S (48 GB; g6e.xlarge) |

Cloud job scripts (`infra/aws/paper/`) launch spot instances with a hard power-off; copy `env.example.sh` to `env.sh`
and fill in your own account, bucket, role, key and security group.
