#!/usr/bin/env bash
# Build swebench-sandbox:latest from the competition's public Dockerfile.
# The Dockerfile expects imp.py, telnetlib.py and wheels/ at the context root.
set -euo pipefail
C="$(cd "$(dirname "$0")/../.." && pwd)/competition_description/competition_data"
B="$(mktemp -d)"
trap 'rm -rf "$B"' EXIT
cp "$C/docker/Dockerfile.public" "$C/docker/imp.py" "$C/docker/telnetlib.py" "$B/"
cp -r "$C/wheels" "$B/wheels"
docker build -t swebench-sandbox:latest -f "$B/Dockerfile.public" "$B"
