#!/bin/bash
# End-to-end overfit check of the FIXED trainer: train hard on 52 short own edits (8 epochs, keep the last adapter),
# serve it with vLLM like every eval, and measure how often it reproduces the trained edits vs the base model.
B=$1; cd /work; mkdir -p logs runs/paper/sanity runs/paper/ovf /models; export PATH=/root/.local/bin:/snap/bin:/usr/local/bin:$PATH
M=gemma-4-e4b-it-qat-w4a16-ct; O=runs/paper/sanity
s3sync() { aws s3 sync --quiet $O s3://$B/sanity/ --exclude 'trainfwd*'; aws s3 sync --quiet runs/paper/ovf s3://$B/sft/out_ovf/; cp /var/log/g4.log logs/ovf.log; aws s3 cp --quiet logs/ovf.log s3://$B/logs/ovf/$(hostname).log; }
( while true; do sleep 120; s3sync; done ) & SYNCER=$!
aws s3 sync --quiet s3://$B/models/$M /models/$M
aws s3 cp --quiet s3://$B/sanity/ovf_data.jsonl $O/; aws s3 cp --quiet s3://$B/sanity/ovf_records.json $O/
docker pull -q vllm/vllm-openai:v0.19.1
printf 'FROM vllm/vllm-openai:v0.19.1\nRUN pip install -q transformers==5.13.1 peft accelerate\n' | docker build -q -t g4-sft -
echo TRAIN_START
docker run --rm --gpus all --ipc=host --entrypoint python3 -v /work:/work -v /models:/models g4-sft \
  /work/scripts/paper/edit_sft_train.py --model /models/$M --data /work/$O/ovf_data.jsonl --out /work/runs/paper/ovf \
  $( [ $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1) -lt 40000 ] && echo --ple-cpu ) \
  --lr 2e-4 --alpha 16 --epochs 8 --max-len 4096 --val 4 --save-last 2>&1 | tee logs/train.log | grep -E '"stage"|Error|error'
[ -f runs/paper/ovf/adapter/adapter_model.safetensors ] || { echo OVF_TRAIN_FAILED; tail -40 logs/train.log; s3sync; kill $SYNCER; exit 1; }
s3sync; echo TRAIN_DONE
mkdir -p /tmp/offctx && aws s3 cp --quiet s3://$B/wheels/vllm-0.19.1-cp38-abi3-manylinux_2_31_x86_64.whl /tmp/offctx/
printf 'FROM vllm/vllm-openai:v0.19.1\nCOPY vllm-0.19.1-cp38-abi3-manylinux_2_31_x86_64.whl /tmp/\nRUN pip install -q --no-deps --force-reinstall /tmp/vllm-0.19.1-cp38-abi3-manylinux_2_31_x86_64.whl\nRUN pip install -q transformers==5.13.1\n' > /tmp/offctx/Dockerfile
docker build -q -t g4-vllm:official /tmp/offctx
docker run -d --name vllm --gpus all --ipc=host -p 8000:8000 -v /models:/models -v /work/runs/paper/ovf/adapter:/adapter g4-vllm:official \
  --model /models/$M --served-model-name $M --tool-call-parser gemma4 --reasoning-parser gemma4 --enable-auto-tool-choice \
  --max-model-len 32768 --dtype bfloat16 --gpu-memory-utilization 0.85 --port 8000 \
  --reasoning-config '{"reasoning_start_str": "<|channel>", "reasoning_end_str": "<channel|>"}' --no-scheduler-reserve-full-isl \
  --enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules ovf=/adapter
for i in $(seq 1 120); do curl -sf localhost:8000/v1/models | grep -q '"ovf"' && break; sleep 10; done
curl -sf localhost:8000/v1/models >/dev/null || { echo SERVE_FAILED; docker logs vllm 2>&1 | grep -E "ERROR|Error" | head -30; s3sync; kill $SYNCER; exit 1; }
.venv/bin/python -I scripts/paper/sanity_lora.py overfit --out $O --records ovf_records.json --n 4 --max-tokens 2048 --concurrency 12 2>&1 | tee $O/ovf_overfit.txt
s3sync; kill $SYNCER; echo OVF_DONE; echo done | aws s3 cp - s3://$B/runs/_done/ovf
