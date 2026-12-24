#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-docker.io/library/alpine:3.20}"
OUT="$ROOT/spir-v/references"
mkdir -p "$OUT"

podman run --rm \
  -v "$ROOT:/src:ro,Z" \
  -v "$OUT:/out:Z" \
  "$IMAGE" sh -lc '
set -eu
apk add --no-cache git ripgrep python3 >/tmp/apk.log 2>&1

echo "# Reference collection (generated in podman)" > /out/manifest.md
echo >> /out/manifest.md
echo "- date: $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> /out/manifest.md
echo "- image: alpine:3.20" >> /out/manifest.md

# Collect TensorLean infra facts (read-only source)
cd /src
echo "\n## TensorLean infrastructure snapshot" >> /out/manifest.md
echo >> /out/manifest.md
echo "### Lean targets (lean/lakefile.toml)" >> /out/manifest.md
sed -n "1,120p" lean/lakefile.toml > /out/tensorlean-lean-lakefile.toml
echo "See tensorlean-lean-lakefile.toml" >> /out/manifest.md
echo "### Spec entry" >> /out/manifest.md
sed -n "1,120p" lean/Spec/SpecDefinition.lean > /out/tensorlean-SpecDefinition.lean
echo "See tensorlean-SpecDefinition.lean" >> /out/manifest.md
echo "### Semantics entry" >> /out/manifest.md
sed -n "1,120p" lean/PtxSemSemantics.lean > /out/tensorlean-PtxSemSemantics.lean
echo "See tensorlean-PtxSemSemantics.lean" >> /out/manifest.md
echo "### Frontend entry" >> /out/manifest.md
sed -n "1,120p" lean/Frontend.lean > /out/tensorlean-Frontend.lean
echo "See tensorlean-Frontend.lean" >> /out/manifest.md
echo "### Proof layout example" >> /out/manifest.md
find proofs/FA2/flash_fwd_kernel -maxdepth 2 -type f | sort | head -n 30 > /out/tensorlean-proof-layout-example.txt
echo "See tensorlean-proof-layout-example.txt" >> /out/manifest.md

# Clone ggml/llama.cpp shallowly to inspect flash-attention vulkan shaders
cd /tmp
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git >/out/llama-clone.log 2>&1 || git clone --depth 1 https://github.com/ggerganov/llama.cpp.git >/out/llama-clone.log 2>&1
cd llama.cpp

echo "\n## ggml/llama.cpp Vulkan flash-attention shaders" >> /out/manifest.md
find ggml/src/ggml-vulkan/vulkan-shaders -maxdepth 2 -type f | sort | rg "flash_attn|flashattn" > /out/llama-vulkan-flash-attn-files.txt || true
echo "See llama-vulkan-flash-attn-files.txt" >> /out/manifest.md

# Capture key shader headers/snippets for reference
for f in \
  ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp \
  ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_cm1.comp \
  ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_cm2.comp \
  ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_split_k_reduce.comp \
  ggml/src/ggml-vulkan/vulkan-shaders/flash_attn_base.comp; do
  if [ -f "$f" ]; then
    outname=$(echo "$f" | sed "s#/#__#g")
    sed -n "1,220p" "$f" > "/out/${outname}.txt"
  fi
done

# Also note generate-shaders script and any flash-attn related entries
rg -n "flash_attn" ggml/src/ggml-vulkan/vulkan-shaders/CMakeLists.txt > /out/llama-vulkan-flash-attn-cmake.txt 2>&1 || true
rg -n "flash_attn" ggml/src/ggml-vulkan/ggml-vulkan.cpp | head -n 80 > /out/llama-vulkan-flash-attn-cpp-refs.txt 2>&1 || true

echo "\n## Notes" >> /out/manifest.md
echo "This folder contains small reference snapshots only; full llama.cpp clone was not copied." >> /out/manifest.md
'
