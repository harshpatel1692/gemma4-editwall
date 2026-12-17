#!/usr/bin/env python3
"""DPO / KTO on the edit step for Gemma 4 E4B (LoRA on the dequantized served checkpoint; reuses edit_sft_train).
Data (from scripts/paper/edit_pref_data.py), model's own thinking edits on NON-test tasks graded by the unmodified grader:
  DPO rows: {"messages", "chosen", "rejected"}      KTO rows: {"messages", "target", "label": 1|0}
Targets are in the emitted form "<|channel>thought\\n...\\n<channel|>ANSWER". Log-probabilities are summed over the ANSWER
tokens only (the SEARCH/REPLACE edit), the "focus on what changes" variant; the reference is the initial policy (LoRA B=0),
cached once. DPO adds a small likelihood anchor on the chosen answer (DPOP/RPO-style) against collapse.
Usage (inside the training image): python edit_pref_train.py --mode dpo|kto --model ... --data ... --out ...
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edit_sft_train import load_base, log, save_adapter, split_by_task  # noqa: E402

SCORE = "full"  # "full": log-prob of the whole completion (reasoning + answer); "answer": answer tokens only


def enc_pair(tok, messages, target, max_len):
    ptxt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    cut = target.find("<channel|>")
    pre = ptxt + (target[: cut + len("<channel|>")] if cut >= 0 else "")
    full = tok(ptxt + target + "<turn|>\n", add_special_tokens=False)["input_ids"]
    p0 = len(tok(ptxt, add_special_tokens=False)["input_ids"])
    a0 = len(tok(pre, add_special_tokens=False)["input_ids"])
    if len(full) > max_len or a0 >= len(full) - 1 or full[:p0] != tok(ptxt, add_special_tokens=False)["input_ids"]:
        return None
    return {"ids": full, "a0": a0 if SCORE == "answer" else p0}


def answer_logp(model, base, e, softcap, grad):
    ids = torch.tensor([e["ids"]], device="cuda")
    a0 = e["a0"]
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        h = model.base_model.model.model(input_ids=ids, use_cache=False).last_hidden_state[0, a0 - 1:-1]
        tgt = ids[0, a0:]
        W = base.lm_head.weight
        def lp(x, y):
            logits = F.linear(x, W)
            if softcap:
                logits = softcap * torch.tanh(logits / softcap)
            return -F.cross_entropy(logits.float(), y, reduction="sum")
        total = 0.0
        for i in range(0, len(tgt), 32):
            x, y = h[i:i + 32], tgt[i:i + 32]
            total = total + (checkpoint(lp, x, y, use_reentrant=False) if grad else lp(x, y))
    return total, len(tgt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dpo", "kto"], required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--beta", type=float, default=0.1); ap.add_argument("--anchor", type=float, default=0.2)
    ap.add_argument("--r", type=int, default=16); ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--accum", type=int, default=8); ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--val-frac", type=float, default=0.1); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--score", choices=["full", "answer"], default="full",
                    help="log-probs over the whole completion (default) or the answer tokens only (pre-2026-11-10 runs)")
    a = ap.parse_args()
    global SCORE
    SCORE = a.score
    random.seed(a.seed); torch.manual_seed(a.seed)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    rows = [json.loads(l) for l in open(a.data)]
    items = []
    for r in rows:
        if a.mode == "dpo":
            c, j = enc_pair(tok, r["messages"], r["chosen"], a.max_len), enc_pair(tok, r["messages"], r["rejected"], a.max_len)
            if c and j:
                items.append({"c": c, "j": j, "task": r.get("instance_id")})
        else:
            x = enc_pair(tok, r["messages"], r["target"], a.max_len)
            if x:
                items.append({"x": x, "label": int(r["label"]), "task": r.get("instance_id")})
    random.shuffle(items)
    nv = max(5, int(a.val_frac * len(items)))
    val, train = split_by_task(items, nv)  # whole tasks held out (rows of one task never straddle the split)
    log("data", mode=a.mode, rows=len(rows), kept=len(items), train=len(train), val=len(val),
        desirable=sum(i.get("label", 0) for i in items) if a.mode == "kto" else None)
    assert len(train) >= 20, "too few preference examples"
    base, cfg = load_base(Path(a.model))
    if torch.cuda.get_device_properties(0).total_memory < 40e9:  # 24 GB GPUs: per-layer embedding table on CPU
        import torch.nn as nn
        emb = base.model.embed_tokens_per_layer.to("cpu")
        class CpuLookup(nn.Module):
            def __init__(self, e):
                super().__init__(); self.e = [e]
            def forward(self, ids):
                return self.e[0](ids.to("cpu")).to("cuda")
        base.model.embed_tokens_per_layer = CpuLookup(emb); torch.cuda.empty_cache()
        log("ple_cpu")
    softcap = getattr(cfg, "final_logit_softcapping", None)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    model = get_peft_model(base, LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.eval()
    def ref(e):  # initial policy == base (LoRA B = 0): cache once
        return float(answer_logp(model, base, e, softcap, grad=False)[0])
    for it in items:
        for k in ("c", "j", "x"):
            if k in it:
                it[k]["ref"] = ref(it[k])
    log("ref_cached", n=len(items))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = math.ceil(len(train) * a.epochs / a.accum); warm = max(1, int(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    nd = sum(i.get("label", 0) for i in train); nu = len(train) - nd
    lam_d, lam_u = (1.0, nd / max(1, nu)) if a.mode == "kto" else (1.0, 1.0)  # balance desirable/undesirable mass
    z0 = 0.0
    def evaluate():
        model.eval(); acc = []; marg = []; rd = []; ru = []
        with torch.no_grad():
            for it in val:
                if a.mode == "dpo":
                    lc = float(answer_logp(model, base, it["c"], softcap, False)[0]); lj = float(answer_logp(model, base, it["j"], softcap, False)[0])
                    m = (lc - it["c"]["ref"]) - (lj - it["j"]["ref"]); marg.append(m); acc.append(m > 0)
                else:
                    r_ = float(answer_logp(model, base, it["x"], softcap, False)[0]) - it["x"]["ref"]
                    marg.append(r_ if it["label"] else -r_); acc.append((r_ > 0) == bool(it["label"]))
                    (rd if it["label"] else ru).append(r_)
        model.train()
        out = {"acc": sum(acc) / len(acc), "margin": sum(marg) / len(marg)}
        if a.mode == "kto":  # per-class mean reward: accuracy alone is meaningless when 80% of rows are undesirable
            out.update(reward_desirable=sum(rd) / max(1, len(rd)), reward_undesirable=sum(ru) / max(1, len(ru)))
        return out
    hist = [{"step": 0, **evaluate()}]; log("val0", **hist[0])
    model.train(); step = 0
    for ep in range(a.epochs):
        random.shuffle(train)
        for i, it in enumerate(train):
            if a.mode == "dpo":
                lc, nc = answer_logp(model, base, it["c"], softcap, True)
                lj, _ = answer_logp(model, base, it["j"], softcap, True)
                logits = a.beta * ((lc - it["c"]["ref"]) - (lj - it["j"]["ref"]))
                loss = -F.logsigmoid(logits) + a.anchor * (-lc / nc)
            else:
                lx, _ = answer_logp(model, base, it["x"], softcap, True)
                r_ = lx - it["x"]["ref"]
                # reference point: running mean of the implied reward over ALL rows (a KL proxy), clamped at use as in
                # KTO; the old code averaged max(0, r) per example, which pinned the reference near 0
                z0 = 0.9 * z0 + 0.1 * float(r_.detach())
                zr = max(0.0, z0)
                loss = lam_d * (1 - torch.sigmoid(a.beta * (r_ - zr))) if it["label"] else lam_u * (1 - torch.sigmoid(a.beta * (zr - r_)))
            (loss / a.accum).backward()
            if (i + 1) % a.accum == 0 or i == len(train) - 1:
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
                if step % 5 == 0:
                    log("train", step=step, of=steps, loss=round(float(loss), 4), gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
        hist.append({"step": step, "epoch": ep + 1, **evaluate()}); log("val", **hist[-1])
    save_adapter(model, Path(a.out) / "adapter", a.alpha, a.r)
    (Path(a.out) / "train_log.json").write_text(json.dumps({"args": vars(a), "history": hist, "n_train": len(train), "n_val": len(val)}, indent=1))
    log("done")


if __name__ == "__main__":
    main()
