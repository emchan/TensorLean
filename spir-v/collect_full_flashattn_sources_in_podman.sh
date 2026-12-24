#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-docker.io/library/alpine:3.20}"
OUT="$ROOT/spir-v/references/full"
mkdir -p "$OUT"

podman run --rm \
  -v "$OUT:/out:Z" \
  "$IMAGE" sh -lc '
set -eu
apk add --no-cache git >/tmp/apk.log 2>&1
cd /tmp
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git >/out/clone.log 2>&1 || git clone --depth 1 https://github.com/ggerganov/llama.cpp.git >/out/clone.log 2>&1
cd llama.cpp
for f in ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp \
         ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_base.comp \
         ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_cm1.comp \
         ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_cm2.comp \
         ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_split_k_reduce.comp; do
  if [ -f "$f" ]; then cp "$f" "/out/$(basename $f)"; fi
done
ls -la /out > /out/ls.txt
'
