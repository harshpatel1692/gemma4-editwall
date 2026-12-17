#!/usr/bin/env bash
# Keep one spot CPU selection box alive per plan until s3://B/runs/_done/PLAN exists (relaunch after reclaim). Usage: supervise_cpu.sh PLAN...
. "$(dirname "$0")/env.sh"; guard_account
D=$(dirname "$0")
alive() { [ -n "$(aws ec2 describe-instances --filters Name=tag:Name,Values=g4-paper-erssel-$1 Name=instance-state-name,Values=pending,running --query 'Reservations[].Instances[].InstanceId' --output text 2>/dev/null)" ]; }
declare -A N
while true; do
  pending=0
  for p in "$@"; do
    aws s3 ls s3://$BUCKET/runs/_done/$p >/dev/null 2>&1 && continue
    pending=1; alive $p && continue
    [ "${N[$p]:-0}" -ge 10 ] && { echo "$p: too many launches"; continue; }
    for t in ${TYPES:-c7i.8xlarge c7a.8xlarge m7i.8xlarge c6i.8xlarge}; do for az in ${AWS_REGION}a ${AWS_REGION}b ${AWS_REGION}c; do
      out=$(bash $D/launch.sh erssel-$p $t $az 5 200 2>&1) && { N[$p]=$(( ${N[$p]:-0} + 1 )); echo "$(date -u +%T) $p launched #${N[$p]} $out"; break 2; }
    done; done
  done
  [ $pending = 0 ] && { echo ALL_DONE; break; }
  sleep 180
done
