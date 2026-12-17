#!/bin/bash
# Build all 16 repo pools in parallel, then verify each (empty must fail, gold passes twice). Syncs to S3 as it goes.
B=$1; cd /work; mkdir -p tasks/pools logs
s3sync() { aws s3 sync --quiet tasks/pools s3://$B/pools/ --exclude '*/.sp_cache/*' --exclude '*/verify_results/*'; aws s3 sync --quiet logs s3://$B/logs/pool/; cp /var/log/g4.log logs/g4.log 2>/dev/null; }
( while true; do sleep 300; s3sync; done ) & SYNCER=$!
REPOS=$(ls tasks/candidates | sed 's/\.jsonl$//; s/__/\//')
echo "$REPOS" | xargs -P 8 -I{} sh -c 'r={}; f=$(echo $r | tr / _); .venv/bin/python -I tasks/build_pool.py $r --workers 6 > logs/build_$f.log 2>&1; echo "BUILT $r: $(tail -1 logs/build_$f.log)"'
s3sync; echo BUILD_DONE
ls -d tasks/pools/*/ | xargs -P 8 -I{} sh -c 'p={}; f=$(basename $p); .venv/bin/python -I tasks/verify_pool.py $p --concurrency 4 > logs/verify_$f.log 2>&1; echo "VERIFIED $f: $(tail -1 logs/verify_$f.log)"'
s3sync; kill $SYNCER; echo POOL_DONE
