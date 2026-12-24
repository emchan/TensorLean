#!/usr/bin/env bash
set -euo pipefail

# Builds the Task B Lean project (spir-v/lean, package SpirvFA) in Podman.
# Logs to spir-v/artifacts/spirvfa-build-<JOB_ID>.log
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-docker.io/library/ubuntu:24.04}"
OUT="$ROOT/spir-v/artifacts"
JOB_ID="${JOB_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
LOG="$OUT/spirvfa-build-${JOB_ID}.log"
mkdir -p "$OUT"

echo "==> SpirvFA lake build (podman)" | tee "$LOG"
echo "==> Log: $LOG" | tee -a "$LOG"

podman run --rm \
  -v "$ROOT/spir-v/lean:/src:ro,Z" \
  -v "$OUT:/out:Z" \
  "$IMAGE" bash -lc '
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update >/tmp/apt.log 2>&1
apt-get install -y curl git ca-certificates xz-utils >/tmp/apt2.log 2>&1
export HOME=/root
curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh -s -- -y --default-toolchain leanprover/lean4:v4.34.1 >/tmp/elan.log 2>&1
source "$HOME/.elan/env"
cp -r /src /work && cd /work
echo "--- toolchain ---"
lean --version
echo "--- lake build ---"
lake build
echo "SPIRVFA_BUILD_OK"
' 2>&1 | tee -a "$LOG"

echo "==> done: $LOG"
