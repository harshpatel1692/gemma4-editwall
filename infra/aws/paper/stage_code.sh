#!/usr/bin/env bash
# Upload what the instance needs: repo HEAD (git archive), mined candidates, harness wheels, venv requirements,
# and the competition sandbox build context (Dockerfile + wheels + setup.py) to a PRIVATE bucket (Data Security rule).
set -euo pipefail
. "$(dirname "$0")/env.sh"; guard_account
R=$(git rev-parse --show-toplevel); T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
git -C "$R" archive --format=tar HEAD > "$T/code.tar"
tar -C "$R" -rf "$T/code.tar" tasks/candidates infra/wheels
C=$R/competition_description/competition_data
tar -C "$C" -czf "$T/comp_ctx.tgz" docker wheels sandbox
"$R/.venv/bin/python" -c "import importlib.metadata as m; print('\n'.join(sorted(f'{d.name}=={d.version}' for d in m.distributions())))" \
  | grep -viE '^(torch|torchvision|swegemma|adk-submission|adk-eval-core|google-adk|google-genai|nvidia-|triton)' > "$T/requirements.txt"
aws s3 cp --quiet "$T/code.tar" "s3://$BUCKET/code/code.tar"
aws s3 cp --quiet "$T/comp_ctx.tgz" "s3://$BUCKET/code/comp_ctx.tgz"
aws s3 cp --quiet "$T/requirements.txt" "s3://$BUCKET/code/requirements.txt"
echo "staged $(git -C "$R" rev-parse --short HEAD) -> s3://$BUCKET/code/"
