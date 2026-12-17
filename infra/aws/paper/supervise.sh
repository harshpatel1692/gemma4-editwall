#!/usr/bin/env bash
# Keep one spot GPU box alive per plan until the plan's done marker exists (s3://B/runs/_done/PLAN).
# Relaunches after spot reclaims, cycling instance types / AZs / regions. Spot only. Usage: supervise.sh PLAN:HOURS ...
. "$(dirname "$0")/env.sh"; guard_account
D=$(dirname "$0"); STATE=/tmp/g4sup; mkdir -p $STATE
CANDS="us-east-1:g6.2xlarge us-west-2:g6.2xlarge us-west-2:g6.xlarge us-west-2:g5.2xlarge us-east-2:g6.xlarge us-east-1:g6.xlarge us-east-2:g6.2xlarge us-east-1:g6.2xlarge us-east-2:g5.xlarge us-east-1:g5.xlarge us-east-2:g5.2xlarge us-east-2:g6.4xlarge us-east-2:g6e.xlarge"
alive() {  # region:id -> 0 if pending/running
  local r=${1%%:*} id=${1#*:}; [ -n "$id" ] || return 1
  s=$(REGION=$r aws ec2 describe-instances --region $r --instance-ids $id --query 'Reservations[0].Instances[0].State.Name' --output text 2>/dev/null)
  [ "$s" = running ] || [ "$s" = pending ]; }
launch() {  # plan hours -> region:id or empty
  local plan=$1 h=$2
  for c in $CANDS; do r=${c%%:*}; t=${c#*:}
    for az in a b c d f; do
      out=$(REGION=$r GPU=1 bash $D/launch.sh agent-$plan $t $r$az $h 150 2>&1) || true
      id=$(echo "$out" | grep -oE '^i-[0-9a-f]+'); [ -n "$id" ] && { echo "$r:$id:$t"; return; }
    done; done; }
while true; do
  pending=0
  for spec in "$@"; do plan=${spec%%:*}; h=${spec#*:}
    aws s3 ls s3://$BUCKET/runs/_done/$plan >/dev/null 2>&1 && { [ -f $STATE/$plan.done ] || { echo "$(date -u +%T) $plan DONE"; touch $STATE/$plan.done; }; continue; }
    pending=1; cur=$(cat $STATE/$plan 2>/dev/null)
    alive "${cur%:*}" && continue
    [ -n "$cur" ] && echo "$(date -u +%T) $plan lost $cur"
    n=$(cat $STATE/$plan.n 2>/dev/null || echo 0); [ $n -ge 12 ] && { echo "$plan: too many relaunches"; continue; }
    new=$(launch $plan $h); [ -n "$new" ] || { echo "$(date -u +%T) $plan no capacity, retry later"; continue; }
    echo $new > $STATE/$plan; echo $((n+1)) > $STATE/$plan.n; echo "$(date -u +%T) $plan launched $new"
  done
  [ $pending = 0 ] && { echo ALL_DONE; break; }
  sleep 180
done
