#!/bin/bash
# LoRA pipeline sanity (scripts/paper/sanity_lora.py): training-forward NLL (HF, dequantized) vs served NLL (vLLM int4 +
# LoRA) on identical token ids, and an overfit test (does each adapter reproduce edits it was trained on?).
# Usage (bootstrap): sanity.sh BUCKET PLAN   (PLAN unused)
B=$1; cd /work; mkdir -p logs runs/paper/sanity /models /adapters; export PATH=/root/.local/bin:/snap/bin:/usr/local/bin:$PATH
M=gemma-4-e4b-it-qat-w4a16-ct; O=runs/paper/sanity
s3sync() { aws s3 sync --quiet $O s3://$B/sanity/; cp /var/log/g4.log logs/sanity.log; aws s3 cp --quiet logs/sanity.log s3://$B/logs/sanity/$(hostname).log; }
( while true; do sleep 120; s3sync; done ) & SYNCER=$!
aws s3 sync --quiet s3://$B/models/$M /models/$M
for d in out out2 out3 out4 out_dpo out_kto; do aws s3 sync --quiet s3://$B/sft/$d/adapter /adapters/$d; done
mkdir -p runs/paper/sft; for f in edit_sft selfdistill selfdistill_nothink pref_dpo pref_kto; do aws s3 cp --quiet s3://$B/sft/$f.jsonl runs/paper/sft/; done
cat > $O/arms.json <<EOF
[{"name": "sft", "adapter": "/adapters/out", "data": "/work/runs/paper/sft/edit_sft.jsonl", "max_len": 4096, "val": 25, "kind": "sft"},
 {"name": "sft2", "adapter": "/adapters/out2", "data": "/work/runs/paper/sft/edit_sft.jsonl", "max_len": 4096, "val": 25, "kind": "sft"},
 {"name": "sft3", "adapter": "/adapters/out3", "data": "/work/runs/paper/sft/selfdistill.jsonl", "max_len": 8192, "val": 15, "kind": "sft"},
 {"name": "sft4", "adapter": "/adapters/out4", "data": "/work/runs/paper/sft/selfdistill_nothink.jsonl", "max_len": 4096, "val": 15, "kind": "sft"},
 {"name": "dpo", "adapter": "/adapters/out_dpo", "data": "/work/runs/paper/sft/pref_dpo.jsonl", "max_len": 8192, "val": 0, "kind": "dpo"},
 {"name": "kto", "adapter": "/adapters/out_kto", "data": "/work/runs/paper/sft/pref_kto.jsonl", "max_len": 8192, "val": 0, "kind": "kto"}]
EOF
docker pull -q vllm/vllm-openai:v0.19.1
printf 'FROM vllm/vllm-openai:v0.19.1\nRUN pip install -q transformers==5.13.1 peft accelerate\n' | docker build -q -t g4-sft -
# 1) training forward (GPU free at this point). trainfwd.json = the trainer as the adapters were trained (no
#    sliding-window mask: pre-2026-11-10 code); trainfwd_fixed.json = same examples, fixed trainer. Reuse if present.
aws s3 cp --quiet s3://$B/sanity/trainfwd.json $O/ 2>/dev/null; aws s3 cp --quiet s3://$B/sanity/trainfwd_fixed.json $O/ 2>/dev/null
for tag in "" _fixed; do
  [ -f $O/trainfwd$tag.json ] && continue
  [ -z "$tag" ] && { echo "TRAINFWD (old trainer) missing - cannot reproduce pre-fix code here"; continue; }
  echo TRAINFWD$tag START
  docker run --rm --gpus all --ipc=host --entrypoint python3 -v /work:/work -v /models:/models -v /adapters:/adapters g4-sft \
    /work/scripts/paper/sanity_lora.py trainfwd --model /models/$M --arms /work/$O/arms.json --out /work/$O --k-train 24 --k-val 15 --tag "$tag" 2>&1 \
    | tee logs/trainfwd$tag.log | grep -E '"stage"|Error|error|Traceback'
  [ -f $O/trainfwd$tag.json ] || { echo TRAINFWD_FAILED; tail -40 logs/trainfwd$tag.log; s3sync; kill $SYNCER; exit 1; }
  s3sync; echo TRAINFWD$tag DONE
done
# 2) serve base + every adapter with the scorer's vLLM build (the stock image rejects LoRA on Gemma4ForConditionalGeneration)
mkdir -p /tmp/offctx && aws s3 cp --quiet s3://$B/wheels/vllm-0.19.1-cp38-abi3-manylinux_2_31_x86_64.whl /tmp/offctx/
printf 'FROM vllm/vllm-openai:v0.19.1\nCOPY vllm-0.19.1-cp38-abi3-manylinux_2_31_x86_64.whl /tmp/\nRUN pip install -q --no-deps --force-reinstall /tmp/vllm-0.19.1-cp38-abi3-manylinux_2_31_x86_64.whl\nRUN pip install -q transformers==5.13.1\n' > /tmp/offctx/Dockerfile
docker build -q -t g4-vllm:official /tmp/offctx
docker run -d --name vllm --gpus all --ipc=host -p 8000:8000 -v /models:/models -v /adapters:/adapters g4-vllm:official \
  --model /models/$M --served-model-name $M --tool-call-parser gemma4 --reasoning-parser gemma4 --enable-auto-tool-choice \
  --max-model-len 32768 --dtype bfloat16 --gpu-memory-utilization 0.75 --max-num-batched-tokens 1024 --port 8000 \
  --reasoning-config '{"reasoning_start_str": "<|channel>", "reasoning_end_str": "<channel|>"}' --no-scheduler-reserve-full-isl \
  --enable-lora --max-lora-rank 16 --max-loras 2 \
  --lora-modules sft=/adapters/out sft2=/adapters/out2 sft3=/adapters/out3 sft4=/adapters/out4 dpo=/adapters/out_dpo kto=/adapters/out_kto
for i in $(seq 1 120); do curl -sf localhost:8000/v1/models | grep -q '"kto"' && break; sleep 10; done
curl -sf localhost:8000/v1/models >/dev/null || { echo SERVE_FAILED; docker logs vllm 2>&1 | grep -E "ERROR|Error" | head -30; docker logs vllm > logs/vllm.log 2>&1; aws s3 cp --quiet logs/vllm.log s3://$B/logs/sanity/vllm.log; s3sync; kill $SYNCER; exit 1; }
docker logs vllm 2>&1 | grep -i -E "lora|warn" | head -20 > $O/vllm_lora_lines.txt
echo SERVED_START
.venv/bin/python -I scripts/paper/sanity_lora.py served --out $O --concurrency 1 2>&1 | tee $O/served.txt
curl -sf localhost:8000/v1/models >/dev/null || { echo VLLM_DIED_IN_SERVED; docker logs vllm > logs/vllm.log 2>&1; aws s3 cp --quiet logs/vllm.log s3://$B/logs/sanity/vllm.log; s3sync; kill $SYNCER; exit 1; }
s3sync; echo SERVED_DONE
.venv/bin/python -I scripts/paper/sanity_lora.py overfit --out $O --n 4 --max-tokens 8192 --concurrency 12 2>&1 | tee $O/overfit.txt
docker logs vllm > logs/vllm.log 2>&1; aws s3 cp --quiet logs/vllm.log s3://$B/logs/sanity/vllm.log
s3sync; kill $SYNCER; echo SANITY_DONE; echo done | aws s3 cp - s3://$B/runs/_done/sanity
