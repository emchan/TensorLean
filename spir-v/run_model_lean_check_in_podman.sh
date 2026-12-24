#!/usr/bin/env bash
set -euo pipefail

# Runs Lean typecheck on spir-v/model/ggml_flash_attn_vulkan.lean in Podman.
# Writes logs under spir-v/artifacts/.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-docker.io/library/ubuntu:24.04}"
OUT="$ROOT/spir-v/artifacts"
JOB_ID="${JOB_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
LOG="$OUT/lean-model-check-${JOB_ID}.log"

mkdir -p "$OUT"

echo "==> Lean model check (podman)" | tee "$LOG"
echo "==> Image: $IMAGE" | tee -a "$LOG"
echo "==> Log: $LOG" | tee -a "$LOG"

podman run --rm \
  -v "$ROOT/spir-v/model:/work:ro,Z" \
  "$IMAGE" bash -lc '
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update >/tmp/apt.log 2>&1
apt-get install -y curl git ca-certificates xz-utils >/tmp/apt2.log 2>&1
export HOME=/root
curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh -s -- -y --default-toolchain leanprover/lean4:v4.34.1 >/tmp/elan.log 2>&1
source "$HOME/.elan/env"
cd /tmp
cp /work/ggml_flash_attn_vulkan.lean .
echo "--- lean version ---"
lean --version
echo "--- checking model ---"
lean ggml_flash_attn_vulkan.lean
echo "LEAN_CHECK_OK"
' 2>&1 | tee -a "$LOG"
