#!/bin/bash
# ERS selection + grading on CPU. Usage: erssel.sh BUCKET PLAN ; plan file lists ERS run names (one per line).
B=$1; PLAN=$2; ulimit -n 65536; cd /work; mkdir -p tasks/pools logs runs/paper; export PATH=/root/.local/bin:/snap/bin:/usr/local/bin:$PATH
# snapshots for every task the plan's runs contain (test set and/or training tasks), not just pool100
IDS=/work/sel_ids.txt; : > $IDS
for name in $(grep -v '^#' infra/aws/paper/plans/$PLAN.txt | awk 'NF{print $1}'); do
  aws s3 ls s3://$B/runs/$name/gen/ | awk '{print $4}' | sed 's/\.json$//' >> $IDS
done
sort -u -o $IDS $IDS; echo "tasks to select: $(wc -l < $IDS)"
for d in $(aws s3 ls s3://$B/pools/ | awk '{print $2}' | tr -d /); do
  aws s3 sync --quiet s3://$B/pools/$d tasks/pools/$d --exclude 'snapshots/*' --exclude '*/.sp_cache/*' --exclude 'repair1/*' --exclude 'wheels_v1/*'
  r=$(echo $d | sed 's/.*__//; s/-/_/g' | tr A-Z a-z)
  for t in $(grep "^${r}_[0-9]*$" $IDS); do aws s3 cp --quiet s3://$B/pools/$d/snapshots/$t.tgz tasks/pools/$d/snapshots/; done
done
cat tasks/pools/*/verified.jsonl > /work/verified_all.jsonl; echo PULLED $(wc -l < /work/verified_all.jsonl)
# upload ONLY files this box wrote: a plain `aws s3 sync` of the whole dir re-uploads this box's stale copies of records
# that a parallel shard has since rewritten (size differs -> upload) and clobbered half of a 4-shard run (2026-11-10)
touch /work/.sel_start; sleep 1
s3sync() {
  find runs/paper -path '*/sel/*.json' -newer /work/.sel_start | while read -r f; do aws s3 cp --quiet "$f" "s3://$B/runs/${f#runs/paper/}"; done
  find runs/paper -maxdepth 2 -name 'report*.json' -newer /work/.sel_start | while read -r f; do aws s3 cp --quiet "$f" "s3://$B/runs/${f#runs/paper/}"; done
  aws s3 sync --quiet logs s3://$B/logs/erssel/
}
SEL_CONC=$(( $(nproc) * 7 / 16 )); export SEL_CONC
( while true; do sleep 180; s3sync; done ) & SYNCER=$!
grep -v '^#' infra/aws/paper/plans/$PLAN.txt | awk 'NF' | while read -r name extra; do
  aws s3 sync --quiet s3://$B/runs/$name runs/paper/$name --exclude 'verify/*'
  m=$(echo $name | grep -oE 'e[24]b'); atf=infra/aws/paper/agent_testfiles_${m}_bf.json
  .venv/bin/python -I scripts/paper/ers.py select --tasks /work/verified_all.jsonl --pool-root tasks/pools --out runs/paper/$name \
    --concurrency ${SEL_CONC:-14} --agent-testfiles $atf $extra $( [ "${PLAN#sel_v3a_}" != "$PLAN" ] && echo --reselect ) > logs/sel_$name.log 2>&1
  .venv/bin/python -I scripts/paper/ers.py report --out runs/paper/$name > logs/report_$name.json 2>&1
  echo "SELECTED $name: $(tr -d '\n ' < logs/report_$name.json)"; s3sync
done
s3sync; kill $SYNCER; echo ERSSEL_DONE; echo done | aws s3 cp - s3://$B/runs/_done/$PLAN.$(date +%s); echo done | aws s3 cp - s3://$B/runs/_done/$PLAN
