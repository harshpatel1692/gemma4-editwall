# How the fine-tuning arms were run (Section 8 of the paper; Section 6.2 of the Kaggle version)

Everything below ran on Gemma 4 **E4B** (`gemma-4-e4b-it-qat-w4a16-ct`, the int4 QAT checkpoint the competition
serves). E2B was **not** fine-tuned: the paper's E2B numbers are base-model runs. The trainer dequantizes the packed
int4 weights and was written against the E4B layout; running it on E2B is untested.

All scripts are under `scripts/paper/`, job scripts under `infra/aws/paper/jobs/`, the exact per-arm settings
under `infra/aws/paper/plans/ft_*.txt`, the training sets under `data/results/training_data/`, and the generated,
graded edits of every arm under `data/results/ers_runs/ers_e4b_ft_*/`.

## 1. Training data

| file | rows | built by | what |
|---|---:|---|---|
| `edit_sft_v2.jsonl` | 428 (427 fit in 4,096 tokens) | `edit_sft_data.py` | one (ERS edit prompt -> reference SEARCH/REPLACE edit) pair per built non-test task whose reference hunks all fall inside one region and round-trip exactly (932 candidates: 238 hunks outside the region, 265 touch other files, 1 no region) |
| `selfdistill_v2.jsonl` | 481 | `edit_sft_selfdistill.py` | the model's **own** grader-verified correct edits with the reasoning that produced them (`raw_target` = thought channel + answer), at most 6 per task |
| `selfdistill_nothink_v2.jsonl` | 481 | `edit_sft_selfdistill.py --strip-thinking` | the same edits, reasoning removed, no `<|think|>` in the system prompt |
| `pref_dpo_v2.jsonl` | 186 pairs | `edit_pref_data.py` | chosen = a correct own edit, rejected = an incorrect own edit of the same prompt, at most 4 pairs per task |

Own edits come from two rounds of `ers.py generate --think` at the **reference** fix's region on the 344 training tasks
(24 thinking samples per task in total), every sample graded by the unmodified grader: 1,727 correct edits on 119 tasks.
`testset_guard.py` removes the 100 test tasks and 8 training tasks whose issue text recurs in a test task.
Prompts are byte-identical to the ERS edit prompt (`ers.EDIT_SYS` + issue + imports + enclosing class + region), so the
adapter is trained on exactly what it is served.

## 2. Trainer (`edit_sft_train.py`)

* Loads the served checkpoint, dequantizes the compressed-tensors int4 weights to bf16 (text stack only, vision tower
  dropped), keeps the per-layer embedding table on CPU with `--ple-cpu` on 24 GB GPUs.
* LoRA rank 16, alpha 16, dropout 0.05 on `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj`; adapter tensor
  names match vLLM's `model.language_model.layers.*` layout so the adapter serves with `--enable-lora`.
* Chat template rendered to text exactly as vLLM renders it; loss on completion tokens only (`--mask-changed`: only on
  the lines the edit changes; not used for the paper's arms). Final-logit soft-capping applied as in the model config.
* AdamW, weight decay 0, gradient accumulation 8, 5% warm-up then cosine, gradient clipping 1.0, seed 42.
  Validation split by task (`--val 25` examples); the adapter with the best validation loss is kept.
* **Sliding-window mask.** Gemma 4 has 35 sliding-window layers. Our first trainer registered a custom attention function
  without a mask builder, so those layers saw the full sequence in training but are windowed when served: per-token
  log-likelihoods differed by up to 0.48 nats between training and serving (`paper/evidence/sanity/served.txt`, column
  `|train-served|`). The fixed trainer builds the window mask; training and serving agree within 0.001 for the base
  model and every adapter. `tests/paper/test_train_attention.py` guards this. Every number in the paper comes from
  adapters trained after the fix.

Commands as run (inside `vllm/vllm-openai:v0.19.1` with `transformers==5.13.1 peft accelerate`, see `jobs/sft.sh`):

```
# SFT on reference fixes (ft_gold) and on own edits without reasoning (ft_sd_nothink)
python edit_sft_train.py --model /models/gemma-4-e4b-it-qat-w4a16-ct --data edit_sft_v2.jsonl \
    --out /work/sft --lr 1e-4 --alpha 16 --epochs 2 --max-len 4096 --val 25 [--ple-cpu]
# SFT on own edits with reasoning (ft_sd_think): same, --data selfdistill_v2.jsonl --max-len 8192
# DPO on own graded edits (ft_dpo)
python edit_pref_train.py --mode dpo --model /models/gemma-4-e4b-it-qat-w4a16-ct --data pref_dpo_v2.jsonl \
    --out /work/dpo --beta 0.1 --lr 2e-5 --epochs 3 --accum 4 --max-len 8192
```

`edit_pref_train.py` reuses the same base loading and LoRA setup; the reference policy is the initial adapter (B = 0),
scored once and cached; log-probabilities are summed over the whole completion (reasoning + answer); a small
likelihood anchor (0.2) on the chosen completion guards against collapse. The adapter after the last epoch is the one
served (held-out pair accuracy 0.53 before training, 0.79 after epoch 2, 0.68 after epoch 3). KTO is implemented (`--mode kto`) and was
run once with the pre-fix trainer (neutral, not in the paper).

## 3. Pipeline sanity (`sanity_lora.py`, `jobs/sanity.sh`)

Run before trusting any arm; results in `paper/evidence/sanity/`:

1. `trainfwd`: mean NLL of the completion tokens under the training forward, base vs adapter, on trained and held-out
   examples, saving the token ids.
2. `served`: the identical token ids scored by the served int4 model + adapter through vLLM `prompt_logprobs`.
   Training and serving must agree (`served.txt`).
3. `overfit`: sample edits for the adapter's own training prompts and count how often the sample reproduces the trained
   edit, adapter vs base (`overfit.txt`). A deliberate overfit run (52 short own edits, 8 epochs, `--save-last`) reproduces
   its training edits in 90% of samples against 15% for the base model (`ovf_overfit.txt`; per-sample records in
   `ovf_overfit.json`).

## 4. Serving and evaluation

* Serve with the competition's own vLLM 0.19.1 wheel (the stock image rejects LoRA on
  `Gemma4ForConditionalGeneration`) and the scorer's flags, plus
  `--enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules edit=/adapter`.
* Generate with the adapter for the edit step and the base model for the reproduction tests:
  `ers.py generate --model edit --test-model gemma-4-e4b-it-qat-w4a16-ct --n 8 --m 4` (thinking arms add
  `--think --max-tokens 8192`), on the 100 test tasks, same regions and agent patches as the matching base run
  (`ft_base_nothink` or `ft_base_think`, regenerated with the fixed code).
* Grade every candidate with the unmodified grader (`ers.py select`), then compare per task:
  `ft_compare.py ers_e4b_ft_base_nothink:ers_e4b_ft_gold ...` gives correct-per-sampled-edit with a paired sign test,
  usable rate, CodeT-selected and oracle (`paper/tables/ft_compare.txt`, Table 4). `ft_mechanism.py` produces the
  numbers on what fine-tuning changes about the edits (Section 8: edit size, identifiers absent from the prompt,
  distinct edits per task; `paper/tables/ft_mechanism.md`). `sft_audit.py` is the same analysis for the first,
  pre-fix adapters and is kept for the record.

Hardware and cost: one g6e.xlarge (48 GB) per arm for training, serving and generation; a 24 GB GPU trains with
`--ple-cpu` but vLLM with LoRA ran out of memory capturing CUDA graphs there. The three fixed-trainer arms plus the base
reruns cost about $8 of spot compute, the sanity checks about $3.
