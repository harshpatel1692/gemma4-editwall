#!/bin/bash
# Generic fine-tuning arm (fixed trainer, 2026-11-10): train (SFT / DPO / KTO / none) -> serve the adapter with the
# scorer's vLLM build -> ERS edit generation on pool100 at the agent's own locations (tests by the base model).
# Plan file infra/aws/paper/plans/ft_<ARM>.txt (shell syntax):
#   DATA=sft/<file>.jsonl  TRAINER=sft|dpo|kto|none  TARGS="..."  GEN="--think --n 8 ..."
# TRAINER=none evaluates the base model with the same code/regions/settings (the fair comparator).
# Usage (bootstrap JOB=ft-<ARM>): ft.sh BUCKET ARM
B=$1; ARM=$2; cd /work; mkdir -p logs runs/paper/ft_$ARM /models; export PATH=/root/.local/bin:/snap/bin:/usr/local/bin:$PATH
M=gemma-4-e4b-it-qat-w4a16-ct; O=runs/paper/ft_$ARM; E=runs/paper/ers_e4b_ft_$ARM
. infra/aws/paper/plans/ft_$ARM.txt
s3sync() { aws s3 sync --quiet $O s3://$B/sft/out_ft_$ARM/ --exclude '*.jsonl'; aws s3 sync --quiet $E s3://$B/runs/ers_e4b_ft_$ARM 2>/dev/null; cp /var/log/g4.log logs/ft.log; aws s3 cp --quiet logs/ft.log s3://$B/logs/ft_$ARM/$(hostname).log; }
( while true; do sleep 120; s3sync; done ) & SYNCER=$!
aws s3 sync --quiet s3://$B/models/$M /models/$M
docker pull -q vllm/vllm-openai:v0.19.1
if [ "$TRAINER" != none ]; then
  aws s3 cp --quiet s3://$B/$DATA $O/train.jsonl
  printf 'FROM vllm/vllm-openai:v0.19.1\nRUN pip install -q transformers==5.13.1 peft accelerate\n' | docker build -q -t g4-sft -
  aws s3 sync --quiet s3://$B/sft/out_ft_$ARM/adapter $O/adapter 2>/dev/null
  if [ -f $O/adapter/adapter_model.safetensors ] && [ -f $O/train_log.json ]; then echo "TRAIN_SKIPPED (finished adapter in S3)"; else
    echo TRAIN_START
    PLE=$( [ $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1) -lt 40000 ] && echo --ple-cpu )
    if [ "$TRAINER" = sft ]; then
      CMD="/work/scripts/paper/edit_sft_train.py --model /models/$M --data /work/$O/train.jsonl --out /work/$O $PLE $TARGS"
    else
      CMD="/work/scripts/paper/edit_pref_train.py --mode $TRAINER --model /models/$M --data /work/$O/train.jsonl --out /work/$O $TARGS"
    fi
    docker run --rm --gpus all --ipc=host --entrypoint python3 -v /work:/work -v /models:/models g4-sft $CMD 2>&1 | tee logs/train.log | grep -E '"stage"|Error|error'
    [ -f $O/adapter/adapter_model.safetensors ] && [ -f $O/train_log.json ] || { echo FT_TRAIN_FAILED; tail -40 logs/train.log; s3sync; kill $SYNCER; exit 1; }
    s3sync; echo TRAIN_DONE
  fi
fi
# serve (scorer flags; LoRA needs the official wheel; 0.85 leaves headroom for LoRA CUDA graphs)
mkdir -p /tmp/offctx && aws s3 cp --quiet s3://$B/wheels/vllm-0.19.1-cp38-abi3-manylinux_2_31_x86_64.whl /tmp/offctx/
printf 'FROM vllm/vllm-openai:v0.19.1\nCOPY vllm-0.19.1-cp38-abi3-manylinux_2_31_x86_64.whl /tmp/\nRUN pip install -q --no-deps --force-reinstall /tmp/vllm-0.19.1-cp38-abi3-manylinux_2_31_x86_64.whl\nRUN pip install -q transformers==5.13.1\n' > /tmp/offctx/Dockerfile
docker build -q -t g4-vllm:official /tmp/offctx
LORA=""; EM=$M
[ "$TRAINER" != none ] && { LORA="--enable-lora --max-lora-rank 16 --max-loras 1 --lora-modules edit=/adapter"; EM=edit; }
docker run -d --name vllm --gpus all --ipc=host -p 8000:8000 -v /models:/models -v /work/$O/adapter:/adapter g4-vllm:official \
  --model /models/$M --served-model-name $M --tool-call-parser gemma4 --reasoning-parser gemma4 --enable-auto-tool-choice \
  --max-model-len 32768 --dtype bfloat16 --gpu-memory-utilization 0.85 --port 8000 \
  --reasoning-config '{"reasoning_start_str": "<|channel>", "reasoning_end_str": "<channel|>"}' --no-scheduler-reserve-full-isl $LORA
for i in $(seq 1 120); do curl -sf localhost:8000/v1/models | grep -q "\"$EM\"" && break; sleep 10; done
curl -sf localhost:8000/v1/models >/dev/null || { echo FT_SERVE_FAILED; docker logs vllm 2>&1 | grep -E "ERROR|Error" | head -40; docker logs vllm > logs/vllm.log 2>&1; aws s3 cp --quiet logs/vllm.log s3://$B/logs/ft_$ARM/vllm.log; s3sync; kill $SYNCER; exit 1; }
# ERS inputs: pool100 snapshots + task rows + baseline agent patches (regions = the agent's own edit locations)
mkdir -p /work/ers_snaps; : > /work/ers_tasks.jsonl
for t in $(cat infra/aws/paper/tasksets/pool100.txt); do
  r=${t%_*}; d=$(aws s3 ls s3://$B/pools/ | awk '{print $2}' | tr -d / | while read x; do [ "$(echo $x | sed 's/.*__//; s/-/_/g' | tr A-Z a-z)" = "$r" ] && echo $x; done | head -1)
  [ -f /work/ers_snaps/$t.tgz ] || aws s3 cp --quiet s3://$B/pools/$d/snapshots/$t.tgz /work/ers_snaps/
  aws s3 cp --quiet s3://$B/pools/$d/verified.jsonl - | grep "\"instance_id\": \"$t\"" >> /work/ers_tasks.jsonl
done
aws s3 sync --quiet s3://$B/runs/e4b_bf runs/paper/grid/e4b_bf --exclude '*' --include '*/patches/*'
aws s3 sync --quiet s3://$B/runs/ers_e4b_ft_$ARM/gen $E/gen 2>/dev/null  # resume after a spot reclaim
.venv/bin/python -I scripts/paper/ers.py generate --tasks /work/ers_tasks.jsonl --snapshots /work/ers_snaps --ids infra/aws/paper/tasksets/pool100.txt \
  --model $EM --test-model $M --agent-runs runs/paper/grid/e4b_bf $GEN --concurrency 4 --out $E > logs/ers_ft.log 2>&1
N=$(ls $E/gen | wc -l); echo "FT_GEN $ARM $N"
s3sync; kill $SYNCER
[ "$N" -ge 100 ] && { echo done | aws s3 cp - s3://$B/runs/_done/ft_$ARM; echo FT_DONE; }
