#!/usr/bin/env python3
"""Stage the five E4B LoRA adapters of the paper as Hugging Face model repos (card + adapter + training log).

Usage: python scripts/hf/build_adapter_repos.py ADAPTERS_DIR OUT_DIR
ADAPTERS_DIR holds out_ft_gold/, out_ft_sd_nothink/, out_ft_sd_think/, out_ft_dpo/, out_ovf/ (each: adapter/, train_log.json).
Numbers in the cards come from paper/tables/ft_compare.txt (Table 4 of the paper) and paper/evidence/sanity/.
"""
import json, re, shutil, sys
from pathlib import Path

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
ROOT = Path(__file__).resolve().parents[2]
CMP = (ROOT / "paper/tables/ft_compare.txt").read_text()
BASE = "google/gemma-4-E4B-it-qat-w4a16-ct"
DS = "harshpatel2898/sound-swe-tasks"


def cmp_line(run):
    m = re.search(rf"^{run} vs (\S+) \(n=100\): correct/sampled ([\d.]+)% -> ([\d.]+)% \(tasks better (\d+) worse (\d+), p=([\d.]+)\)"
                  rf" \| usable (\d+)% -> (\d+)% \| CodeT (\d+) -> (\d+).*\| oracle own (\d+) -> (\d+)", CMP, re.M)
    assert m, run
    return m.groups()


ARMS = [
    ("out_ft_gold", "gemma-4-e4b-edit-lora-gold-sft", "ers_e4b_ft_gold", "sft",
     "supervised fine-tuning on reference fixes",
     "one (edit prompt -> reference SEARCH/REPLACE edit) pair per training task whose reference fix falls inside one region"),
    ("out_ft_sd_nothink", "gemma-4-e4b-edit-lora-selfdistill", "ers_e4b_ft_sd_nothink", "selfdistill_nothink",
     "self-distillation on its own correct edits, reasoning removed",
     "E4B's own grader-verified correct edits on the training tasks (at most 6 per task), reasoning stripped"),
    ("out_ft_sd_think", "gemma-4-e4b-edit-lora-selfdistill-think", "ers_e4b_ft_sd_think", "selfdistill",
     "self-distillation on its own correct edits with the reasoning that produced them",
     "E4B's own grader-verified correct edits on the training tasks (at most 6 per task), thought channel + answer"),
    ("out_ft_dpo", "gemma-4-e4b-edit-lora-dpo", "ers_e4b_ft_dpo", "dpo",
     "DPO on pairs of its own correct and incorrect edits",
     "chosen = a correct own edit, rejected = an incorrect own edit of the same prompt (at most 4 pairs per task)"),
]

CARD = """---
license: apache-2.0
base_model: {base}
library_name: peft
pipeline_tag: text-generation
datasets:
- {ds}
tags:
- arxiv:2612.30224
- lora
- peft
- gemma4
- code
- program-repair
- research
- negative-result
---

# {name}

A LoRA adapter for **Gemma 4 E4B** ({base}) trained by **{what}**, released with the paper
*Small Coding Agents Fail at the Edit, Not the Search* ([arXiv:2612.30224](https://arxiv.org/abs/2612.30224), [code](https://github.com/harshpatel1692/gemma4-editwall),
[walkthrough](https://gemma4-editwall.harshpatel.live), [data](https://huggingface.co/datasets/{ds})).

> **This adapter does not make E4B a better coder.** It is released so the paper's fine-tuning result can be checked
> and extended: on a few hundred examples, LoRA fine-tuning did not raise the rate of correct edits.

## Result (paper, Table 4)

Edit step only: given an issue and one code region, write a SEARCH/REPLACE edit. 100 test tasks, the same regions and
prompts as the matching base run (`{base_run}`), every sampled edit graded by the unmodified competition grader.

| | base E4B | this adapter |
|---|---:|---:|
| correct edits per sampled edit | {c0}% | {c1}% |
| tasks better / worse (paired sign test) | | {better} / {worse} (p {p}) |
| usable edits (apply and change the region) | {u0}% | {u1}% |
| tasks solved after test-time selection (CodeT) | {k0} | {k1} |
| tasks with at least one correct own edit | {o0} | {o1} |

## Training

- Data: {data} (`{ds}`, config `{cfg}`); {ntr} training and {nval} validation examples, split by task; the 100 test
  tasks and 8 training tasks whose issue text recurs in a test task are excluded.
- LoRA rank {r}, alpha {alpha}, dropout {drop}, on `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj` of the
  text stack; {opt}; max length {maxlen} tokens; seed 42. {sel}
- The int4 QAT checkpoint is dequantized to bf16 for training (vision tower dropped). The trainer builds Gemma 4's
  sliding-window attention mask so training and serving agree: per-token log-likelihoods match vLLM's within 0.001.
- Full recipe and the sanity checks: [FINETUNING.md](https://github.com/harshpatel1692/gemma4-editwall/blob/main/FINETUNING.md).
  `train_log.json` in this repo is the trainer's own log (arguments, loss history).

## Use

The paper served the adapter with vLLM 0.19.1 on the int4 checkpoint (the competition's vLLM wheel; the stock image
rejects LoRA on `Gemma4ForConditionalGeneration`):

```bash
vllm serve {base} --enable-lora --max-lora-rank 16 --max-loras 1 \\
    --lora-modules edit=<path to this repo>
```

The tensors use PEFT's standard names (`base_model.model.model.language_model.layers.*`), so `PeftModel.from_pretrained`
on the same base should load them; only the vLLM path was used for the paper's numbers.

## License

Apache-2.0, as Gemma 4 itself. Base model: [{base}](https://huggingface.co/{base}).
"""

OVF = """---
license: apache-2.0
base_model: {base}
library_name: peft
pipeline_tag: text-generation
tags:
- arxiv:2612.30224
- lora
- peft
- gemma4
- sanity-check
- research
---

# gemma-4-e4b-edit-lora-overfit-sanity

A **deliberately overfit** LoRA adapter for Gemma 4 E4B ({base}), released as a pipeline check for the paper
*Small Coding Agents Fail at the Edit, Not the Search* ([arXiv:2612.30224](https://arxiv.org/abs/2612.30224), [code](https://github.com/harshpatel1692/gemma4-editwall)).
Not for use as a model.

It was trained on 52 short edits of E4B's own for 8 epochs (lr 2e-4, rank 16, alpha 16, the last adapter kept). Served
through vLLM, it reproduces its trained edit in 90% of samples against 15% for the base model (4 samples per task;
`paper/evidence/sanity/ovf_overfit.txt` in the code repo). This shows the training-to-serving path transfers what an
adapter learns; the paper's real adapters were trained with the same code.

License: Apache-2.0.
"""


def stage(src, name):
    d = OUT / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for f in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copy2(src / "adapter" / f, d / f)
    shutil.copy2(src / "train_log.json", d / "train_log.json")
    return d


for folder, name, run, cfg, what, data in ARMS:
    src = SRC / folder
    log = json.load(open(src / "train_log.json")); a = log["args"]
    conf = json.load(open(src / "adapter" / "adapter_config.json"))
    base_run, c0, c1, better, worse, p, u0, u1, k0, k1, o0, o1 = cmp_line(run)
    if a.get("mode") == "dpo":
        opt = f"DPO (beta {a['beta']}), lr {a['lr']}, {a['epochs']} epochs, gradient accumulation {a['accum']}, reference = the initial adapter, log-probabilities summed over the whole completion, a 0.2 likelihood anchor on the chosen completion"
        sel = "The adapter after the last epoch is the one served (held-out pair accuracy 0.68)."
    else:
        opt = f"AdamW, lr {a['lr']}, {a['epochs']} epochs, gradient accumulation {a['accum']}, 5% warm-up then cosine, loss on completion tokens only"
        sel = "The adapter with the best validation loss is kept."
    d = stage(src, name)
    (d / "README.md").write_text(CARD.format(base=BASE, ds=DS, name=name, what=what, base_run=base_run, c0=c0, c1=c1,
                                             better=better, worse=worse, p=('< 0.001' if float(p) < 0.001 else f'= {p}'), u0=u0, u1=u1, k0=k0, k1=k1, o0=o0, o1=o1,
                                             data=data, cfg=cfg, ntr=log["n_train"], nval=log["n_val"], r=conf["r"],
                                             alpha=conf["lora_alpha"], drop=conf["lora_dropout"], opt=opt,
                                             maxlen=a["max_len"], sel=sel))
    print("staged", name)
d = stage(SRC / "out_ovf", "gemma-4-e4b-edit-lora-overfit-sanity")
(d / "README.md").write_text(OVF.format(base=BASE))
print("staged overfit-sanity")
