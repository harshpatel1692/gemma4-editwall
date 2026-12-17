#!/bin/bash
# Edit-SFT: train a LoRA on E4B (edit step only), then ERS generation on pool100 with the adapter (tests by base).
# Usage (bootstrap): sft.sh BUCKET PLAN   (PLAN unused)
B=$1; cd /work; mkdir -p logs runs/paper/sft3 /models; export PATH=/root/.local/bin:/snap/bin:/usr/local/bin:$PATH
M=gemma-4-e4b-it-qat-w4a16-ct
s3sync() { aws s3 sync --quiet runs/paper/sft3 s3://$B/sft/out3/ --exclude '*.jsonl'; aws s3 sync --quiet runs/paper/ers_e4b_sft3 s3://$B/runs/ers_e4b_sft3 2>/dev/null; cp /var/log/g4.log logs/sft.log; aws s3 cp --quiet logs/sft.log s3://$B/logs/sft3/$(hostname).log; }
( while true; do sleep 120; s3sync; done ) & SYNCER=$!
aws s3 cp --quiet s3://$B/sft/selfdistill.jsonl runs/paper/sft3/edit_sft.jsonl
aws s3 sync --quiet s3://$B/models/$M /models/$M
docker pull -q vllm/vllm-openai:v0.19.1
printf 'FROM vllm/vllm-openai:v0.19.1\nRUN pip install -q transformers==5.13.1 peft accelerate\n' | docker build -q -t g4-sft -
aws s3 sync --quiet s3://$B/sft/out3/adapter runs/paper/sft3/adapter 2>/dev/null
if [ -f runs/paper/sft3/adapter/adapter_model.safetensors ] && [ -z "$SFT_RETRAIN" ]; then echo "TRAIN_SKIPPED (adapter from S3)"; else
echo TRAIN_START
docker run --rm --gpus all --ipc=host --entrypoint python3 -v /work:/work -v /models:/models g4-sft \
  /work/scripts/paper/edit_sft_train.py --model /models/$M --data /work/runs/paper/sft3/edit_sft.jsonl --out /work/runs/paper/sft3 $( [ $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1) -lt 40000 ] && echo --ple-cpu ) --lr 1e-4 --alpha 16 --epochs 2 --max-len 8192 --val 15 2>&1 | tee logs/train.log | grep -E '"stage"|Error|error' 
[ -f runs/paper/sft3/adapter/adapter_model.safetensors ] || { echo SFT_TRAIN_FAILED; tail -40 logs/train.log; s3sync; kill $SYNCER; exit 1; }
s3sync; echo TRAIN_DONE; fi
# serve with the scorer's own vLLM build (competition wheelhouse, 2026-10-12; sha256 73c69baf...): the stock image
# rejects LoRA on Gemma4ForConditionalGeneration
mkdir -p /tmp/offctx && aws s3 cp --quiet s3://$B/wheels/vllm-0.19.1-cp38-abi3-manylinux_2_31_x86_64.whl /tmp/offctx/
printf 'FROM vllm/vllm-openai:v0.19.1\nCOPY vllm-0.19.1-cp38-abi3-manylinux_2_31_x86_64.whl /tmp/\nRUN pip install -q --no-deps --force-reinstall /tmp/vllm-0.19.1-cp38-abi3-manylinux_2_31_x86_64.whl\nRUN pip install -q transformers==5.13.1\n' > /tmp/offctx/Dockerfile
docker build -q -t g4-vllm:official /tmp/offctx
# serve base + adapter (scorer flags + LoRA)
docker run -d --name vllm --gpus all --ipc=host -p 8000:8000 -v /models:/models -v /work/runs/paper/sft3/adapter:/adapter g4-vllm:official \
  --model /models/$M --served-model-name $M --tool-call-parser gemma4 --reasoning-parser gemma4 --enable-auto-tool-choice \
  --max-model-len 32768 --dtype bfloat16 --gpu-memory-utilization 0.90 --port 8000 \
  --reasoning-config '{"reasoning_start_str": "<|channel>", "reasoning_end_str": "<channel|>"}' --no-scheduler-reserve-full-isl \
  --enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules edit=/adapter
for i in $(seq 1 120); do curl -sf localhost:8000/v1/models | grep -q '"edit"' && break; sleep 10; done
curl -sf localhost:8000/v1/models || { echo SFT_SERVE_FAILED; docker logs vllm 2>&1 | grep -E "ERROR|Error|error" | head -40; docker logs vllm > logs/vllm_sft.log 2>&1; aws s3 cp --quiet logs/vllm_sft.log s3://$B/logs/sft3/vllm_sft.log; s3sync; kill $SYNCER; exit 1; }
# inputs for ERS: pool100 snapshots + task rows + baseline agent patches
mkdir -p /work/ers_snaps; : > /work/ers_tasks.jsonl
for t in $(cat infra/aws/paper/tasksets/pool100.txt); do
  r=${t%_*}; d=$(aws s3 ls s3://$B/pools/ | awk '{print $2}' | tr -d / | while read x; do [ "$(echo $x | sed 's/.*__//; s/-/_/g' | tr A-Z a-z)" = "$r" ] && echo $x; done | head -1)
  [ -f /work/ers_snaps/$t.tgz ] || aws s3 cp --quiet s3://$B/pools/$d/snapshots/$t.tgz /work/ers_snaps/
  aws s3 cp --quiet s3://$B/pools/$d/verified.jsonl - | grep "\"instance_id\": \"$t\"" >> /work/ers_tasks.jsonl
done
aws s3 sync --quiet s3://$B/runs/e4b_bf runs/paper/grid/e4b_bf --exclude '*' --include '*/patches/*'
.venv/bin/python -I scripts/paper/ers.py generate --tasks /work/ers_tasks.jsonl --snapshots /work/ers_snaps --ids infra/aws/paper/tasksets/pool100.txt \
  --model edit --test-model $M --agent-runs runs/paper/grid/e4b_bf --n 8 --m 4 --think --max-tokens 8192 --concurrency 4 --out runs/paper/ers_e4b_sft3 > logs/ers_sft.log 2>&1
echo "ERS_SFT_GEN $(ls runs/paper/ers_e4b_sft3/gen | wc -l)"
s3sync; kill $SYNCER; echo done | aws s3 cp - s3://$B/runs/_done/sft3; echo SFT_DONE
