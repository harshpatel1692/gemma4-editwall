#!/bin/bash
# EC2 user-data (Ubuntu 24.04, Python 3.12). Installs docker + uv venv, builds swebench-sandbox, runs $JOB.
# Hard cost cap: the box powers off (=terminates) after MAX_HOURS no matter what.
set -x
BUCKET=__BUCKET__; JOB=__JOB__; MAX_HOURS=__MAXH__
shutdown -h +$((MAX_HOURS*60))
exec > /var/log/g4.log 2>&1
export DEBIAN_FRONTEND=noninteractive HOME=/root
apt-get update -q && apt-get install -yq git python3-venv unzip curl jq; command -v docker >/dev/null || apt-get install -yq docker.io
snap install aws-cli --classic || { curl -s https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip -o /tmp/a.zip && unzip -q /tmp/a.zip -d /tmp && /tmp/aws/install; }
export PATH=/snap/bin:/usr/local/bin:$PATH
systemctl enable --now docker
curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH=/root/.local/bin:$PATH
mkdir -p /work && cd /work
aws s3 cp s3://$BUCKET/code/code.tar . && tar xf code.tar && rm code.tar
mkdir -p competition_description/competition_data && aws s3 cp s3://$BUCKET/code/comp_ctx.tgz - | tar xz -C competition_description/competition_data
aws s3 cp s3://$BUCKET/code/requirements.txt /tmp/req.txt
uv venv -p python3.12 .venv && uv pip install -p .venv/bin/python -q --no-deps -r /tmp/req.txt && uv pip install -p .venv/bin/python -q --no-deps infra/wheels/*.whl  # mirrors the local venv exactly (it pins starlette 1.x past google-adk's bound)
bash infra/local/build_sandbox.sh
git config --global user.email g4@local; git config --global user.name g4
echo BOOTSTRAP_DONE
bash "infra/aws/paper/jobs/${JOB%%-*}.sh" "$BUCKET" "${JOB#*-}"
aws s3 cp /var/log/g4.log s3://$BUCKET/logs/$JOB/$(hostname).log
shutdown -h now
