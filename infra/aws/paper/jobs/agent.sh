#!/bin/bash
# Small-model agent runs on one GPU. Usage (from bootstrap): agent.sh BUCKET PLAN
# Plan file infra/aws/paper/plans/PLAN.txt, one run per line:
#   run_name  model  taskset  concurrency  make_variant-flags...
# taskset = infra/aws/paper/tasksets/<name>.txt (instance ids); tasks come from s3://B/pools/<repo>/ (built pools).
B=$1; PLAN=$2; cd /work; mkdir -p runs/paper logs /models
export PATH=/root/.local/bin:/snap/bin:/usr/local/bin:$PATH
s3sync() { aws s3 sync --quiet runs/paper s3://$B/runs/ --exclude '*/.sp_cache/*'; cp /var/log/g4.log logs/agent_$PLAN.log; aws s3 cp --quiet logs/agent_$PLAN.log s3://$B/logs/agent/agent_$PLAN.$(hostname).log; }
# resume: results of earlier (interrupted) attempts come back first; finished tasks are skipped below
for name in $(grep -v '^#' infra/aws/paper/plans/$PLAN.txt | awk 'NF{print $1}'); do aws s3 sync --quiet s3://$B/runs/$name runs/paper/$name; done
( while true; do sleep 120; s3sync; done ) & SYNCER=$!
# scorer env = vllm 0.19.1 + transformers 5.13.1 (Kaggle wheelhouse); the stock image's transformers lacks gemma4_unified (12B)
( docker pull -q vllm/vllm-openai:v0.19.1 && printf 'FROM vllm/vllm-openai:v0.19.1\nRUN pip install -q transformers==5.13.1\n' | docker build -q -t g4-vllm:tf5131 - ) &
PULL=$!
FAILED=0
fetch_model() {  # weights come only from the private bucket (uploaded from the local Kaggle download; no token on AWS)
  m=$1; [ -f /models/$m/config.json ] && return
  aws s3 sync --quiet s3://$B/models/$m /models/$m; [ -f /models/$m/config.json ] || { echo "MODEL_MISSING $m"; return 1; }
}
CUR=""
serve() {  # serve MODEL: (re)start vLLM with the scorer's flags, served under the bare model name
  m=$1; [ "$CUR" = "$m" ] && return; docker rm -f vllm >/dev/null 2>&1; fetch_model $m || return 1
  for i in $(seq 1 90); do docker image inspect g4-vllm:tf5131 >/dev/null 2>&1 && break; sleep 10; done  # build runs in the parent shell (not waitable from this loop subshell)
  extra=(); case $m in *12b*) extra=(--hf-overrides '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}');; esac
  docker run -d --name vllm --gpus all --ipc=host -p 8000:8000 -v /models:/models g4-vllm:tf5131 \
    --model /models/$m --served-model-name $m --tool-call-parser gemma4 --reasoning-parser gemma4 --enable-auto-tool-choice \
    --max-model-len 32768 --dtype bfloat16 --gpu-memory-utilization 0.90 --port 8000 \
    --reasoning-config '{"reasoning_start_str": "<|channel>", "reasoning_end_str": "<channel|>"}' \
    --no-scheduler-reserve-full-isl "${extra[@]}"  # = adk_submission.VllmServer defaults for gemma4 (scorer)
  for i in $(seq 1 120); do curl -sf localhost:8000/v1/models >/dev/null && break; sleep 10; done
  curl -sf localhost:8000/v1/models || { docker logs --tail 80 vllm; return 1; }
  docker logs vllm > logs/vllm_$m.log 2>&1; CUR=$m
  printf 'models:\n  %s:\n    path: openai/%s\n    api_base: http://127.0.0.1:8000/v1\n' $m $m > /tmp/models_$m.yaml
}
grep -v '^#' infra/aws/paper/plans/$PLAN.txt | while read -r name model taskset conc flags; do
  [ -z "$name" ] && continue
  echo "=== RUN $name $model $taskset c=$conc $flags $(date -u +%T)"
  serve $model || { echo "SERVE_FAILED $model"; FAILED=1; continue; }
  if [ "${name#ers7_}" != "$name" ]; then  # v7: execution-grounded, file-level edits
    mkdir -p /work/ers_snaps runs/paper/$name runs/paper/repro_obs; : > /work/ers_tasks.jsonl
    aws s3 sync --quiet s3://$B/repro_obs runs/paper/repro_obs
    for t in $(cat infra/aws/paper/tasksets/$taskset.txt); do
      r=${t%_*}; d=$(aws s3 ls s3://$B/pools/ | awk '{print $2}' | tr -d / | while read x; do [ "$(echo $x | sed 's/.*__//; s/-/_/g' | tr A-Z a-z)" = "$r" ] && echo $x; done | head -1)
      [ -f /work/ers_snaps/$t.tgz ] || aws s3 cp --quiet s3://$B/pools/$d/snapshots/$t.tgz /work/ers_snaps/
      aws s3 cp --quiet s3://$B/pools/$d/verified.jsonl - | grep "\"instance_id\": \"$t\"" >> /work/ers_tasks.jsonl
    done
    ar=$(echo "$flags" | grep -oE -- '--agent-runs [^ ]+' | awk '{print $2}')
    [ -n "$ar" ] && aws s3 sync --quiet s3://$B/runs/$(basename $ar) $ar --exclude '*' --include '*/patches/*'
    .venv/bin/python -I scripts/paper/ers.py gen7 --tasks /work/ers_tasks.jsonl --snapshots /work/ers_snaps --repro-dir runs/paper/repro_obs \
      --ids infra/aws/paper/tasksets/$taskset.txt --model $model --concurrency $conc --out runs/paper/$name $flags > logs/$name.log 2>&1
    echo "ERS7_GEN $name: $(ls runs/paper/$name/gen | wc -l) tasks"; s3sync; continue
  fi
  if [ "${name#ers6_}" != "$name" ]; then  # v6 generation: hypotheses + thinking edits + AssertFlip tests
    mkdir -p /work/ers_snaps runs/paper/$name; : > /work/ers_tasks.jsonl
    for t in $(cat infra/aws/paper/tasksets/$taskset.txt); do
      r=${t%_*}; d=$(aws s3 ls s3://$B/pools/ | awk '{print $2}' | tr -d / | while read x; do [ "$(echo $x | sed 's/.*__//; s/-/_/g' | tr A-Z a-z)" = "$r" ] && echo $x; done | head -1)
      [ -f /work/ers_snaps/$t.tgz ] || aws s3 cp --quiet s3://$B/pools/$d/snapshots/$t.tgz /work/ers_snaps/
      aws s3 cp --quiet s3://$B/pools/$d/verified.jsonl - | grep "\"instance_id\": \"$t\"" >> /work/ers_tasks.jsonl
    done
    ar=$(echo "$flags" | grep -oE -- '--agent-runs [^ ]+' | awk '{print $2}')
    [ -n "$ar" ] && aws s3 sync --quiet s3://$B/runs/$(basename $ar) $ar --exclude '*' --include '*/patches/*'
    .venv/bin/python -I scripts/paper/ers.py gen6 --tasks /work/ers_tasks.jsonl --snapshots /work/ers_snaps \
      --ids infra/aws/paper/tasksets/$taskset.txt --model $model --concurrency $conc --out runs/paper/$name $flags > logs/$name.log 2>&1
    echo "ERS6_GEN $name: $(ls runs/paper/$name/gen | wc -l) tasks"; s3sync; continue
  fi
  if [ "${name#ersr_}" != "$name" ]; then  # ERS refine round on an existing ERS run (needs its gen + sel)
    tgt=${name#ersr_}; mkdir -p /work/ers_snaps runs/paper/$tgt
    aws s3 sync --quiet s3://$B/runs/$tgt runs/paper/$tgt --exclude 'verify/*'
    for t in $(cat infra/aws/paper/tasksets/$taskset.txt); do
      r=${t%_*}; d=$(aws s3 ls s3://$B/pools/ | awk '{print $2}' | tr -d / | while read x; do [ "$(echo $x | sed 's/.*__//; s/-/_/g' | tr A-Z a-z)" = "$r" ] && echo $x; done | head -1)
      [ -f /work/ers_snaps/$t.tgz ] || aws s3 cp --quiet s3://$B/pools/$d/snapshots/$t.tgz /work/ers_snaps/
      [ -f /work/ers_tasks.jsonl ] || : > /work/ers_tasks.jsonl
      grep -q "\"$t\"" /work/ers_tasks.jsonl || aws s3 cp --quiet s3://$B/pools/$d/verified.jsonl - | grep "\"instance_id\": \"$t\"" >> /work/ers_tasks.jsonl
    done
    .venv/bin/python -I scripts/paper/ers.py refine --tasks /work/ers_tasks.jsonl --snapshots /work/ers_snaps \
      --ids infra/aws/paper/tasksets/$taskset.txt --model $model --concurrency $conc --out runs/paper/$tgt $flags > logs/$name.log 2>&1
    aws s3 sync --quiet runs/paper/$tgt/gen s3://$B/runs/$tgt/gen
    echo "ERS_REFINE $tgt: $(grep -c refined logs/$name.log) refined"; s3sync; continue
  fi
  if [ "${name#ers_}" != "$name" ]; then  # ERS generation: flags go to scripts/paper/ers.py generate
    mkdir -p /work/ers_snaps runs/paper/$name
    for t in $(cat infra/aws/paper/tasksets/$taskset.txt); do
      r=${t%_*}; d=$(aws s3 ls s3://$B/pools/ | awk '{print $2}' | tr -d / | while read x; do [ "$(echo $x | sed 's/.*__//; s/-/_/g' | tr A-Z a-z)" = "$r" ] && echo $x; done | head -1)
      [ -f /work/ers_snaps/$t.tgz ] || aws s3 cp --quiet s3://$B/pools/$d/snapshots/$t.tgz /work/ers_snaps/
      [ -f /work/ers_tasks.jsonl ] || : > /work/ers_tasks.jsonl
      grep -q "\"$t\"" /work/ers_tasks.jsonl || aws s3 cp --quiet s3://$B/pools/$d/verified.jsonl - | grep "\"instance_id\": \"$t\"" >> /work/ers_tasks.jsonl
    done
    ar=$(echo "$flags" | grep -oE -- '--agent-runs [^ ]+' | awk '{print $2}')
    [ -n "$ar" ] && aws s3 sync --quiet s3://$B/runs/$(basename $ar) $ar --exclude '*' --include '*/patches/*'
    .venv/bin/python -I scripts/paper/ers.py generate --tasks /work/ers_tasks.jsonl --snapshots /work/ers_snaps \
      --ids infra/aws/paper/tasksets/$taskset.txt --model $model --concurrency $conc --out runs/paper/$name $flags > logs/$name.log 2>&1
    echo "ERS_GEN $name: $(ls runs/paper/$name/gen | wc -l) tasks"; s3sync; continue
  fi
  V=/tmp/bundles/$name; .venv/bin/python -I scripts/paper/make_variant.py bundles/budget_fit $V --model $model $flags
  read -r TO CALLS MINS TURNS < <(.venv/bin/python -I -c "import yaml;e=yaml.safe_load(open('$V/eval_config.yaml'))['evaluation'];print(e['timeout_seconds'],e['max_tool_calls'],e['max_time_minutes'],e['max_turns'])")
  ids=$(cat infra/aws/paper/tasksets/$taskset.txt)
  for repo in $(for t in $ids; do echo ${t%_*}; done | sort -u); do
    P=$(ls -d tasks/pools/*__* 2>/dev/null | while read d; do [ "$(basename $d | sed 's/.*__//; s/-/_/g' | tr A-Z a-z)" = "$repo" ] && echo $d; done | head -1)
    if [ -z "$P" ]; then  # pull this repo's pool from S3 (without snapshots of other tasks is not possible cheaply; take all)
      d=$(aws s3 ls s3://$B/pools/ | awk '{print $2}' | tr -d / | while read x; do [ "$(echo $x | sed 's/.*__//; s/-/_/g' | tr A-Z a-z)" = "$repo" ] && echo $x; done | head -1)
      aws s3 sync --quiet s3://$B/pools/$d tasks/pools/$d --exclude 'snapshots/*'; P=tasks/pools/$d
    fi
    done_ids=$(cat runs/paper/$name/${repo}*/task_results.jsonl 2>/dev/null | python3 -c "import sys,json; print(' '.join(json.loads(l)['instance_id'] for l in sys.stdin if l.strip()))")
    rid=$(for t in $ids; do [ "${t%_*}" = "$repo" ] && ! echo " $done_ids " | grep -q " $t " && echo $t; done)
    [ -z "$rid" ] && { echo "skip $name/$repo (done)"; continue; }
    for t in $rid; do [ -f $P/snapshots/$t.tgz ] || aws s3 cp --quiet s3://$B/pools/$(basename $P)/snapshots/$t.tgz $P/snapshots/; done
    mkdir -p $P/.sp_cache
    TMPDIR=$PWD/$P/.sp_cache .venv/bin/swegemma eval --tasks $P/tasks.jsonl --snapshots-dir $P/snapshots --submission-dir $V \
      --results-dir runs/paper/$name/${repo}__p$(date +%s) --sandbox docker --models-yaml /tmp/models_$model.yaml \
      --timeout-seconds $TO --max-tool-calls $CALLS --max-time-minutes $MINS --max-turns $TURNS \
      --concurrency $conc --display quiet --task-ids $rid > logs/${name}_$repo.log 2>&1
    s3sync
  done
  cp -r $V runs/paper/$name/bundle; docker logs vllm > runs/paper/$name/vllm.log 2>&1
  .venv/bin/python -I scripts/summarize_run.py runs/paper/$name | tail -15
  s3sync
done
s3sync; kill $SYNCER; echo AGENT_DONE; [ $FAILED = 0 ] && echo done | aws s3 cp - s3://$B/runs/_done/$PLAN
