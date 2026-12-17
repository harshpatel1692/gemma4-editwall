#!/usr/bin/env python3
"""LoRA pipeline sanity checks (the paper's fine-tuning arms all came out neutral; is the pipeline sound?).

  trainfwd  (inside the training image, GPU): per-example mean NLL of the completion tokens under the TRAINING forward
            (dequantized bf16 E4B, edit_sft_train.seq_loss), base vs each adapter, on examples the adapter was trained on
            ("train") and on its held-out split ("val"). Reconstructs each arm's exact split (encode -> first --val).
            Writes OUT/trainfwd.json incl. the token ids, so the served model can score the identical sequences.
  served    (host, vLLM running with every adapter as a LoRA module): the same token ids scored by the SERVED int4 model
            (+adapter) via prompt_logprobs. Step 2: training and serving must agree, base and adapter alike.
  overfit   (host, vLLM): sample edits for the arm's own training prompts, adapter vs base; how often the sample yields
            the same region as the trained target (normalised). Step 1: a working pipeline reproduces what it was
            trained on far more often than the base model does.

Arms spec (JSON list): [{"name","adapter","data","max_len","val","kind": "sft"|"dpo"|"kto"}].
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import re
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def rows_for(arm):
    """Training rows of an arm as SFT-style examples {messages, target, raw_target?} in the trainer's file order."""
    rows = [json.loads(l) for l in open(arm["data"])]
    if arm["kind"] == "dpo":
        return [{"instance_id": r.get("instance_id"), "messages": r["messages"], "target": r["chosen"], "rejected": r["rejected"],
                 "raw_target": True} for r in rows]
    if arm["kind"] == "kto":
        return [{"instance_id": r.get("instance_id"), "messages": r["messages"], "target": r["target"], "raw_target": True,
                 "label": r["label"]} for r in rows]
    return rows


def split_for(arm, tok, encode, k_train, seed=0):
    """(train_examples, val_examples) as the trainer saw them: SFT = encode filter then first `val` are validation.
    DPO/KTO trainers shuffle with their own seed; we only need 'seen in training' vs not, so for them every row whose
    position after the trainer's shuffle falls outside the val slice is 'train' - reproduced with the same RNG calls."""
    rows = rows_for(arm)
    if arm["kind"] == "sft":
        enc = [(r, e) for r, e in ((r, encode(tok, r, arm["max_len"])) for r in rows) if e]
        val, train = enc[: arm["val"]], enc[arm["val"]:]
    else:  # edit_pref_train: items built in file order (pairs/rows that encode), random.seed(42); random.shuffle(items)
        from edit_pref_train import enc_pair
        items = []
        for r in rows:  # same membership rule as the trainer: DPO keeps a pair only if chosen AND rejected encode
            x = enc_pair(tok, r["messages"], r["target"], arm["max_len"])
            if x and (arm["kind"] != "dpo" or enc_pair(tok, r["messages"], r["rejected"], arm["max_len"])):
                items.append((r, x))
        random.seed(42)
        random.shuffle(items)
        nv = max(5, int(0.1 * len(items)))
        val, train = items[:nv], items[nv:]
        if arm["kind"] == "kto":  # only desirable rows are meaningful targets to reproduce
            val = [t for t in val if t[0].get("label") == 1]; train = [t for t in train if t[0].get("label") == 1]
        # score with the SFT encoding (loss over the whole completion) for comparability with the served model
        val = [(r, encode(tok, r, arm["max_len"])) for r, _ in val]; train = [(r, encode(tok, r, arm["max_len"])) for r, _ in train]
        val = [t for t in val if t[1]]; train = [t for t in train if t[1]]
    rng = random.Random(seed)
    return rng.sample(train, min(k_train, len(train))), val


def cmd_trainfwd(a):
    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    import edit_sft_train as T
    arms = json.loads(Path(a.arms).read_text())
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    base, cfg = T.load_base(Path(a.model))
    softcap = getattr(cfg, "final_logit_softcapping", None)
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=16, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.eval()
    out = []
    for arm in arms:
        acfg = json.loads((Path(arm["adapter"]) / "adapter_config.json").read_text())
        sd = load_file(str(Path(arm["adapter"]) / "adapter_model.safetensors"))
        sd = {k.replace("base_model.model.model.language_model.layers.", "base_model.model.model.layers."): v for k, v in sd.items()}
        # scaling = alpha / r differs per arm: set it on every LoRA layer
        scale = acfg["lora_alpha"] / acfg["r"]
        res = set_peft_model_state_dict(model, sd)
        missing = [k for k in getattr(res, "missing_keys", []) if "lora_" in k]
        for m in model.modules():
            if hasattr(m, "scaling") and isinstance(m.scaling, dict) and "default" in m.scaling:
                m.scaling["default"] = scale
        n_lora = sum(1 for k in sd if "lora_" in k)
        T.log("adapter", arm=arm["name"], tensors=n_lora, missing_lora=len(missing), scale=scale)
        assert not missing, missing[:5]
        train, val = split_for(arm, tok, T.encode, a.k_train)
        for split, exs in (("train", train), ("val", val[: a.k_val])):
            for r, e in exs:
                with torch.no_grad():
                    la = T.seq_loss(model, base, e, softcap)
                    with model.disable_adapter():
                        lb = T.seq_loss(model, base, e, softcap)
                out.append({"arm": arm["name"], "split": split, "instance_id": r.get("instance_id"), "ids": e["ids"], "p": e["p"],
                            "nll_base": lb, "nll_adapter": la, "messages": r["messages"], "target": r["target"],
                            "raw_target": bool(r.get("raw_target"))})
        T.log("arm_done", arm=arm["name"], n=sum(1 for o in out if o["arm"] == arm["name"]))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"trainfwd{a.tag}.json").write_text(json.dumps(out))


def post(url, body, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def served_nll(base_url, model, ids, p):
    d = post(base_url + "/completions", {"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 1})
    pl = d["choices"][0]["prompt_logprobs"]
    lps = []
    for i in range(p, len(ids)):
        entry = pl[i] or {}
        tok = entry.get(str(ids[i])) or entry.get(ids[i])
        if tok is None:
            return None
        lps.append(tok["logprob"] if isinstance(tok, dict) else tok)
    return -sum(lps) / len(lps)


def cmd_served(a):
    recs = json.loads((Path(a.out) / "trainfwd.json").read_text())
    fx = Path(a.out) / "trainfwd_fixed.json"  # same examples scored by the fixed trainer (sliding-window mask registered)
    if fx.exists():
        fixed = json.loads(fx.read_text())
        for r, f in zip(recs, fixed):
            assert r["ids"] == f["ids"]
            r["nll_base_fixed"], r["nll_adapter_fixed"] = f["nll_base"], f["nll_adapter"]
    def one(r):
        r = dict(r)
        r["served_base"] = served_nll(a.base_url, a.base_model, r["ids"], r["p"])
        r["served_adapter"] = served_nll(a.base_url, r["arm"], r["ids"], r["p"])
        r.pop("ids"); r.pop("messages"); r.pop("target")
        return r
    with cf.ThreadPoolExecutor(a.concurrency) as ex:  # prompt_logprobs = full-vocab log_softmax per prompt token: keep low
        res = list(ex.map(one, recs))
    (Path(a.out) / "served.json").write_text(json.dumps(res))
    summarize_served(res)


def summarize_served(res):
    import statistics as st
    fixed = all("nll_base_fixed" in r for r in res)
    print("arm split n | trainfwd base adapter | served base adapter | |train-served| base adapter"
          + (" | FIXED trainer: base adapter, |fixed-served| base adapter" if fixed else ""))
    for arm in dict.fromkeys(r["arm"] for r in res):
        for split in ("train", "val"):
            xs = [r for r in res if r["arm"] == arm and r["split"] == split and r["served_base"] is not None and r["served_adapter"] is not None]
            if not xs:
                continue
            m = lambda k: st.mean(r[k] for r in xs)  # noqa: E731
            db = st.mean(abs(r["nll_base"] - r["served_base"]) for r in xs)
            da = st.mean(abs(r["nll_adapter"] - r["served_adapter"]) for r in xs)
            line = f"{arm} {split} {len(xs)} | {m('nll_base'):.3f} {m('nll_adapter'):.3f} | {m('served_base'):.3f} {m('served_adapter'):.3f} | {db:.3f} {da:.3f}"
            if fixed:
                fb = st.mean(abs(r["nll_base_fixed"] - r["served_base"]) for r in xs)
                fa = st.mean(abs(r["nll_adapter_fixed"] - r["served_adapter"]) for r in xs)
                line += f" | {m('nll_base_fixed'):.3f} {m('nll_adapter_fixed'):.3f}, {fb:.3f} {fa:.3f}"
            print(line)


REGION_RE = re.compile(r"Region to rewrite, \S+ lines \d+-\d+:\n```python\n(.*?)\n```\nGive the SEARCH/REPLACE", re.S)


def answer_of(target: str) -> str:
    return target.split("<channel|>", 1)[1] if "<channel|>" in target else target


def cmd_overfit(a):
    import ers
    recs = json.loads((Path(a.out) / a.records).read_text())
    def one(r):
        m = REGION_RE.search(r["messages"][-1]["content"])
        if not m:
            return None
        region = m.group(1)
        want = ers.candidate_region(answer_of(r["target"]), region)
        if want is None:
            return None
        o = {"arm": r["arm"], "split": r["split"], "instance_id": r["instance_id"]}
        for who, model in (("base", a.base_model), ("adapter", r["arm"])):
            d = post(a.base_url + "/chat/completions", {"model": model, "messages": r["messages"], "n": a.n,
                                                        "max_tokens": a.max_tokens, "temperature": 1.0, "top_p": 0.95, "top_k": 64})
            outs = [c["message"].get("content") or "" for c in d["choices"]]
            regs = [ers.candidate_region(x, region) for x in outs]
            o[f"{who}_usable"] = sum(1 for g in regs if g is not None and g != region)
            o[f"{who}_match"] = sum(1 for g in regs if g is not None and ers.norm(g) == ers.norm(want))
        return o
    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        res = [x for x in ex.map(one, recs) if x]
    (Path(a.out) / a.records.replace("trainfwd", "overfit").replace("records", "overfit")).write_text(json.dumps(res))
    print(f"arm split tasks | samples/task {a.n} | usable base adapter | reproduces trained edit base adapter")
    for arm in dict.fromkeys(r["arm"] for r in res):
        for split in ("train", "val"):
            xs = [r for r in res if r["arm"] == arm and r["split"] == split]
            if xs:
                N = len(xs) * a.n
                f = lambda k: 100 * sum(r[k] for r in xs) / N  # noqa: E731
                print(f"{arm} {split} {len(xs)} | {f('base_usable'):.0f}% {f('adapter_usable'):.0f}% | {f('base_match'):.0f}% {f('adapter_match'):.0f}%")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("trainfwd"); t.add_argument("--model", required=True); t.add_argument("--arms", required=True)
    t.add_argument("--out", required=True); t.add_argument("--k-train", type=int, default=24); t.add_argument("--k-val", type=int, default=15)
    t.add_argument("--tag", default="", help="output suffix: trainfwd{tag}.json")
    for name in ("served", "overfit"):
        s = sp.add_parser(name); s.add_argument("--out", required=True); s.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
        s.add_argument("--base-model", default="gemma-4-e4b-it-qat-w4a16-ct")
        s.add_argument("--n", type=int, default=4); s.add_argument("--max-tokens", type=int, default=8192)
        s.add_argument("--concurrency", type=int, default=8)
        s.add_argument("--records", default="trainfwd.json", help="overfit: records with arm/split/messages/target")
    a = ap.parse_args()
    {"trainfwd": cmd_trainfwd, "served": cmd_served, "overfit": cmd_overfit}[a.cmd](a)


if __name__ == "__main__":
    main()
