#!/usr/bin/env python3
"""Edit-SFT trainer: LoRA on the exact served Gemma 4 E4B QAT checkpoint (packed int4 weights dequantized to bf16,
text stack only), supervised only on the assistant edit (SEARCH/REPLACE). Output: a PEFT adapter whose tensor names
match vLLM's multimodal Gemma 4 layout (model.language_model.layers.*), servable with --enable-lora.

Approach follows the public description in D. Gluzdov's Gemma 4 LoRA kit (Apache-2.0): compressed-tensors
PackedQuantizationCompressor for dequantization, query-chunked attention for the 512-dim global heads, chunked
soft-capped cross-entropy on target positions only. Written independently for this paper.

Runs inside the vLLM 0.19.1 + transformers 5.13.1 image with peft installed:
  python edit_sft_train.py --model /models/gemma-4-e4b-it-qat-w4a16-ct --data edit_sft.jsonl --out /work/sft
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

START = time.time()


def log(stage, **kw):
    print(json.dumps({"stage": stage, "s": round(time.time() - START, 1), **kw}), flush=True)


def chunked_attention(module, q, k, v, attention_mask, dropout=0.0, scaling=None, **kw):
    """SDPA for head_dim <= 256; query-chunked, checkpointed SDPA for the 512-dim global heads (memory)."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    if q.shape[-1] <= 256:
        return sdpa_attention_forward(module, q, k, v, attention_mask, dropout=dropout, scaling=scaling, **kw)
    if k.shape[1] != q.shape[1]:
        f = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(f, 1), v.repeat_interleave(f, 1)
    L = q.shape[-2]
    outs = []
    def attend(x, y, z, m):
        return F.scaled_dot_product_attention(x, y, z, attn_mask=m, dropout_p=0.0, is_causal=False, scale=scaling)
    for lo in range(0, L, 128):
        hi = min(lo + 128, L)
        if attention_mask is not None:
            m = attention_mask[:, :, lo:hi, :L]
        else:
            m = torch.arange(L, device=q.device)[None, None, None, :] <= torch.arange(lo, hi, device=q.device)[None, None, :, None]
        qs = q[:, :, lo:hi]
        outs.append(checkpoint(attend, qs, k, v, m, use_reentrant=False) if torch.is_grad_enabled() else attend(qs, k, v, m))
    return torch.cat(outs, dim=2).transpose(1, 2).contiguous(), None


def register_attention():
    """Register the chunked attention AND a mask builder under the same name. Without the mask registration,
    transformers' masking_utils returns attention_mask=None for unknown implementations ("custom attention without
    equivalent mask creation"), so the 35 sliding-window layers (window 512) silently ran FULL causal attention in
    training while vLLM serves them windowed: every adapter trained before 2026-11-10 was fitted to a different network."""
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
    AttentionInterface.register("g4chunk", chunked_attention)
    AttentionMaskInterface.register("g4chunk", sdpa_mask)


def load_base(model_dir: Path):
    from accelerate import init_empty_weights
    from compressed_tensors.compressors.pack_quantized import PackedQuantizationCompressor
    from compressed_tensors.quantization import QuantizationScheme
    from safetensors import safe_open
    from transformers import AttentionInterface, Gemma4ForCausalLM, Gemma4TextConfig
    raw = json.loads((model_dir / "config.json").read_text())
    cfg = Gemma4TextConfig(**raw["text_config"])
    register_attention()
    cfg._attn_implementation = "g4chunk"
    cfg.use_cache = False
    with init_empty_weights():
        base = Gemma4ForCausalLM(cfg)
    schemes = [QuantizationScheme(**g) for g in raw["quantization_config"]["config_groups"].values()]
    assert len(schemes) == 1
    n_deq = n_plain = 0
    with safe_open(str(model_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for name, p in list(base.named_parameters()):
            if name == "lm_head.weight":
                continue
            src = "model.language_model." + name.removeprefix("model.")
            parent, attr = name.rsplit(".", 1)
            if src in keys:
                w = f.get_tensor(src); n_plain += 1
            else:
                stem = src.removesuffix(".weight")
                state = {k.rsplit(".", 1)[-1]: f.get_tensor(k) for k in keys if k.startswith(stem + ".")}
                assert "weight_packed" in state, src
                w = PackedQuantizationCompressor.decompress(state, schemes[0])["weight"]; n_deq += 1
            assert tuple(w.shape) == tuple(p.shape), (name, w.shape, p.shape)
            setattr(base.get_submodule(parent), attr, nn.Parameter(w.to(torch.bfloat16).to("cuda"), requires_grad=False))
        base.lm_head.weight = base.model.embed_tokens.weight
        for name, buf in list(base.named_buffers()):
            src = "model.language_model." + name.removeprefix("model.")
            parent, attr = name.rsplit(".", 1)
            val = f.get_tensor(src) if src in keys else buf
            setattr(base.get_submodule(parent), attr, val.to("cuda"))
    assert all(not p.is_meta for p in base.parameters())
    base.requires_grad_(False)
    log("loaded", dequantized=n_deq, plain=n_plain, gb=round(torch.cuda.memory_allocated() / 1e9, 2))
    return base, cfg


def encode(tok, ex, max_len):
    """Render the chat template to text (exactly what vLLM serves), then tokenize; loss only on the completion."""
    ptxt = tok.apply_chat_template(ex["messages"], add_generation_prompt=True, tokenize=False)
    ftxt = tok.apply_chat_template(ex["messages"] + [{"role": "assistant", "content": ex["target"]}], tokenize=False)
    if ex.get("raw_target"):  # target already in the model's emitted form (thought channel + answer); the template would strip it
        ftxt = ptxt + ex["target"] + "<turn|>\n"
    elif not ftxt.startswith(ptxt):  # template renders the assistant turn differently: append target + end of turn
        eot = "<turn|>" if "<turn|>" in tok.get_vocab() else (tok.eos_token or "")
        ftxt = ptxt + ex["target"] + eot
    prompt = tok(ptxt, add_special_tokens=False)["input_ids"]
    enc_full = tok(ftxt, add_special_tokens=False, return_offsets_mapping=True)
    full = enc_full["input_ids"]
    if full[: len(prompt)] != prompt or len(full) > max_len or len(full) <= len(prompt):
        return None
    out = {"ids": list(full), "p": len(prompt)}
    if MASK_CHANGED:  # loss only on tokens of lines the edit adds/changes (not copied SEARCH lines or unchanged context)
        spans = changed_spans(ftxt, len(ptxt))
        w = [1 if any(a < e_ and b > s_ for s_, e_ in spans) else 0 for a, b in enc_full["offset_mapping"][len(prompt):]]
        if sum(w) == 0:
            return None
        out["w"] = w
    return out


MASK_CHANGED = False


def split_by_task(enc, n_val):
    """Hold out whole tasks (several examples of one task must not straddle train/val), in file order, until at least
    n_val examples are held out. Examples without a task id count as their own task."""
    order, by = [], {}
    for i, e in enumerate(enc):
        t = e.get("task") or f"_row{i}"
        if t not in by:
            by[t] = []; order.append(t)
        by[t].append(e)
    val, vt = [], set()
    for t in order:
        if len(val) >= n_val:
            break
        val += by[t]; vt.add(t)
    train = [e for t in order if t not in vt for e in by[t]]
    return val, train


def changed_spans(text: str, start: int) -> list[tuple[int, int]]:
    """Char spans (in text) of REPLACE lines that are not unchanged copies of a SEARCH line, for every block after start."""
    import difflib
    spans = []
    for m in re.finditer(r"<<<<<<< ?SEARCH\n(.*?)\n?=======\n(.*?)\n?>>>>>>> ?REPLACE", text[start:], re.S):
        old, new = m.group(1).splitlines(), m.group(2).splitlines()
        base = start + m.start(2)
        offs, pos = [], base
        for line in new:
            offs.append((pos, pos + len(line))); pos += len(line) + 1
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new).get_opcodes():
            if tag in ("replace", "insert"):
                spans += offs[j1:j2]
            elif tag == "delete":  # deletions: weight the marker so the model still learns to drop lines
                spans.append((base + (offs[j1][0] - base if j1 < len(offs) else 0), base + (offs[j1][0] - base if j1 < len(offs) else 0) + 1))
    # structure must always be learned (sft5 collapsed without it: no newlines, markers or stop token were ever
    # trained, so outputs ran on to max_tokens): changed lines incl. their newline, every marker line, and the tail
    # after the last REPLACE (end-of-turn token)
    spans = [(s_, e_ + 1) for s_, e_ in spans]
    last = start
    for m in re.finditer(r"<<<<<<< ?SEARCH\n|\n=======\n|\n?>>>>>>> ?REPLACE\n?", text[start:]):
        spans.append((start + m.start(), start + m.end())); last = start + m.end()
    spans.append((last, len(text)))
    return spans


def seq_loss(model, base, e, softcap, backward=False, denom=1.0):
    ids = torch.tensor([e["ids"]], device="cuda")
    p = e["p"]
    h = model.base_model.model.model(input_ids=ids, use_cache=False).last_hidden_state[0, p - 1:-1]
    target = ids[0, p:]
    wts = torch.tensor(e["w"], device="cuda", dtype=torch.float32) if "w" in e else None
    W = base.lm_head.weight
    def ce(x, y, wv):
        logits = F.linear(x, W)
        if softcap:
            logits = softcap * torch.tanh(logits / softcap)
        l = F.cross_entropy(logits.float(), y, reduction="none")
        return (l * wv).sum() if wv is not None else l.sum()
    total = 0.0
    for i in range(0, len(target), 32):
        x, y = h[i:i + 32], target[i:i + 32]
        wv = wts[i:i + 32] if wts is not None else None
        total = total + (checkpoint(ce, x, y, wv, use_reentrant=False) if backward else ce(x, y, wv))
    loss = total / (float(wts.sum()) if wts is not None else len(target))
    if backward:
        (loss / denom).backward()
    return float(loss.detach())


def save_adapter(model, out: Path, alpha, r):
    from safetensors.torch import load_file, save_file
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    t = load_file(str(out / "adapter_model.safetensors"))
    mapped = {k.replace("base_model.model.model.layers.", "base_model.model.model.language_model.layers."):
              v.to(torch.bfloat16).contiguous() for k, v in t.items()}
    save_file(mapped, str(out / "adapter_model.safetensors"))
    cfg = json.loads((out / "adapter_config.json").read_text())
    cfg["base_model_name_or_path"] = "google/gemma-4-E4B-it-qat-w4a16-ct"
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=1))
    log("saved", path=str(out), tensors=len(mapped), r=r, alpha=alpha)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--r", type=int, default=16); ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--accum", type=int, default=8); ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--val", type=int, default=25); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ple-cpu", action="store_true", help="keep the per-layer embedding table on CPU (24 GB GPUs)")
    ap.add_argument("--mask-changed", action="store_true", help="loss only on changed lines of SEARCH/REPLACE targets")
    ap.add_argument("--save-last", action="store_true", help="keep the final adapter, not the best-val one (overfit checks)")
    a = ap.parse_args()
    global MASK_CHANGED
    MASK_CHANGED = a.mask_changed
    random.seed(a.seed); torch.manual_seed(a.seed)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer
    mdir, out = Path(a.model), Path(a.out)
    tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)
    rows = [json.loads(l) for l in open(a.data)]
    enc = []
    for r in rows:
        e = encode(tok, r, a.max_len)
        if e:
            e["task"] = r.get("instance_id"); enc.append(e)
    log("data", rows=len(rows), kept=len(enc), median_len=sorted(len(e["ids"]) for e in enc)[len(enc) // 2],
        median_target=sorted(len(e["ids"]) - e["p"] for e in enc)[len(enc) // 2])
    assert len(enc) >= 50, "too few encodable examples"
    val, train = split_by_task(enc, a.val)
    log("split", val=len(val), train=len(train), val_tasks=len({e["task"] for e in val}),
        overlap_tasks=len({e["task"] for e in val} & {e["task"] for e in train}))
    base, cfg = load_base(mdir)
    if a.ple_cpu:  # 24 GB GPUs: the frozen per-layer embedding table (~5.6 GB bf16) stays on CPU; only looked-up rows move
        inner = base.model
        emb = inner.embed_tokens_per_layer.to("cpu")
        class CpuLookup(nn.Module):
            def __init__(self, e):
                super().__init__(); self.e = [e]  # list: keep it out of .parameters()/.to()
            def forward(self, ids):
                return self.e[0](ids.to("cpu")).to("cuda")
        inner.embed_tokens_per_layer = CpuLookup(emb)
        torch.cuda.empty_cache()
        log("ple_cpu", gb=round(torch.cuda.memory_allocated() / 1e9, 2))
    softcap = getattr(cfg, "final_logit_softcapping", None)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    model = get_peft_model(base, LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    log("lora", trainable=sum(p.numel() for p in params))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = math.ceil(len(train) * a.epochs / a.accum); warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    def evaluate():
        model.eval()
        with torch.no_grad():
            v = sum(seq_loss(model, base, e, softcap) for e in val) / len(val)
        model.train(); return v
    best, hist, step = evaluate(), [], 0
    log("val0", loss=best); hist.append({"step": 0, "val": best})
    save_adapter(model, out / "adapter", a.alpha, a.r)  # placeholder; replaced when val improves
    model.train()
    for ep in range(a.epochs):
        random.shuffle(train)
        for i, e in enumerate(train):
            tl = seq_loss(model, base, e, softcap, backward=True, denom=a.accum)
            if (i + 1) % a.accum == 0 or i == len(train) - 1:
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
                if step % 10 == 0:
                    log("train", step=step, of=steps, loss=round(tl, 4), lr=sched.get_last_lr()[0], gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
        v = evaluate(); hist.append({"step": step, "epoch": ep + 1, "val": v}); log("val", epoch=ep + 1, loss=v)
        if v < best and not a.save_last:
            best = v; save_adapter(model, out / "adapter", a.alpha, a.r)
    if a.save_last:
        save_adapter(model, out / "adapter", a.alpha, a.r)
    (out / "train_log.json").write_text(json.dumps({"args": vars(a), "history": hist, "best_val": best,
                                                     "n_train": len(train), "n_val": len(val)}, indent=1))
    log("done", best_val=best)


if __name__ == "__main__":
    main()
