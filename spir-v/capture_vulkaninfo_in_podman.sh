#!/usr/bin/env bash
set -euo pipefail
# Capture vulkaninfo for both local GPUs (Intel UHD 630 + NVIDIA RTX 3060)
# into spir-v/references/gpu-vulkan/. Requires host /dev/dri and Vulkan ICDs.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/spir-v/references/gpu-vulkan"
IMAGE="${IMAGE:-docker.io/library/ubuntu:24.04}"
JOB_ID="${JOB_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$OUT"

echo "==> capturing vulkaninfo ($JOB_ID) into $OUT"

run_one() {
  local dev="$1" outname="$2"
  podman run --rm \
    --device "$dev" \
    -v /usr/share/vulkan/icd.d:/etc/vulkan/icd.d:ro \
    -v /usr/share/vulkan/explicit_layer.d:/etc/vulkan/explicit_layer.d:ro \
    -v "$OUT:/out:Z" \
    -e VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-}" \
    "$IMAGE" bash -lc "
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update >/tmp/apt.log 2>&1
apt-get install -y --no-install-recommends vulkan-tools >/tmp/apt2.log 2>&1 || apt-get install -y vulkan-tools >/tmp/apt2b.log 2>&1
echo '--- summary ($dev) ---'
vulkaninfo --summary > /out/${outname}-summary.txt 2>&1 || true
vulkaninfo --json   > /out/${outname}-json.txt 2>&1 || true
ls -lh /out/${outname}-* 2>/dev/null || true
"
}

run_one /dev/dri/renderD128 intel-uhd630 2>&1 | tail -12 || echo "intel capture failed"
run_one /dev/dri/renderD129 nvidia-rtx3060 2>&1 | tail -12 || echo "nvidia capture failed"

echo "==> done; files:"
ls -lh "$OUT" | tail -20
