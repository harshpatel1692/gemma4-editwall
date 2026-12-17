#!/bin/bash
# Env-repair pass over all built pools (tasks/repair_env.py): pull pools from S3, repair + re-verify failed tasks,
# push reports back (snapshots unchanged), power off.
B=$1; cd /work; mkdir -p tasks/pools logs; export PATH=/root/.local/bin:/snap/bin:/usr/local/bin:$PATH
aws s3 sync --quiet s3://$B/pools/ tasks/pools/ --exclude '*/.sp_cache/*'
echo PULLED $(du -sh tasks/pools | cut -f1)
s3sync() { aws s3 sync --quiet tasks/pools s3://$B/pools/ --exclude '*/.sp_cache/*' --exclude '*/verify_results/*' --exclude '*/snapshots/*'; aws s3 sync --quiet logs s3://$B/logs/repair/; }
( while true; do sleep 300; s3sync; done ) & SYNCER=$!
ls -d tasks/pools/*/ | xargs -P 8 -I{} sh -c 'p={}; f=$(basename $p); .venv/bin/python -I tasks/repair_env.py $p --concurrency 4 > logs/repair_$f.log 2>&1; echo "REPAIRED $f: $(tail -1 logs/repair_$f.log)"'
s3sync; kill $SYNCER; echo REPAIR_DONE
