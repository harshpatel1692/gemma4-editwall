#!/bin/bash
# Resume driver (2026-11-08 10:45): verify the 14 finished pools now; rebuild werkzeug (clone fallback) and
# textual (120 newest, snapshots ~300 MB each) in parallel; then verify those two. Sync; power off.
B=$1; cd /work; export PATH=/root/.local/bin:/snap/bin:/usr/local/bin:$PATH
s3sync() { aws s3 sync --quiet tasks/pools s3://$B/pools/ --exclude '*/.sp_cache/*' --exclude '*/verify_results/*'; aws s3 sync --quiet logs s3://$B/logs/pool/; }
( while true; do sleep 300; s3sync; done ) & SYNCER=$!
verify() { p=$1; f=$(basename $p); .venv/bin/python -I tasks/verify_pool.py $p --concurrency 4 > logs/verify_$f.log 2>&1; echo "VERIFIED $f: $(tail -1 logs/verify_$f.log)"; }
export -f verify
rm -rf tasks/pools/Textualize__textual tasks/pools/pallets__werkzeug
( .venv/bin/python -I tasks/build_pool.py pallets/werkzeug --workers 6 > logs/build_pallets_werkzeug.log 2>&1; echo "BUILT werkzeug: $(tail -1 logs/build_pallets_werkzeug.log)"
  .venv/bin/python -I tasks/build_pool.py Textualize/textual --workers 8 --limit 120 > logs/build_Textualize_textual.log 2>&1; echo "BUILT textual: $(tail -1 logs/build_Textualize_textual.log)" ) &
BUILDS=$!
ls -d tasks/pools/*/ | grep -vE 'textual|werkzeug' | xargs -P 6 -I{} bash -c 'verify {}'
wait $BUILDS; s3sync
ls -d tasks/pools/*/ | grep -E 'textual|werkzeug' | xargs -P 2 -I{} bash -c 'verify {}'
s3sync; kill $SYNCER; echo POOL_DONE
aws s3 cp /var/log/g4pool2.log s3://$B/logs/pool/g4pool2.log; shutdown -h now
