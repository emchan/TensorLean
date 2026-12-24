#!/usr/bin/env bash
set -euo pipefail
# Compile captured ggml flash-attn GLSL sources to SPIR-V + disassembly inside Podman.
# Inputs:  spir-v/references/full/*.comp|.glsl
# Outputs: spir-v/references/spirv/<name>.spv, <name>.spvasm, compile command, sha256
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/spir-v/references/full"
OUT="$ROOT/spir-v/references/spirv"
IMAGE="${IMAGE:-docker.io/library/ubuntu:24.04}"
mkdir -p "$OUT"

podman run --rm \
  -v "$SRC:/src:ro,Z" \
  -v "$OUT:/out:Z" \
  "$IMAGE" bash -lc '
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update >/tmp/apt.log 2>&1
apt-get install -y --no-install-recommends glslang-tools spirv-tools >/tmp/apt2.log 2>&1
echo "--- tool versions ---"
glslangValidator --version | head -2
spirv-dis --version | head -2
cd /src
cp -r /src /work && cd /work

# Exact macro set for variant "flash_attn_f32_f16" (flash_attn.comp, fp16=true,
# f16acc=false) as emitted by ggml vulkan-shaders-gen.cpp process_shaders():
#   base_dict(fp16) = FLOAT_TYPE/float16_t, FLOAT_TYPEV2/f16vec2, FLOAT_TYPEV4/f16vec4,
#                     FLOAT16=1, FLOAT_TYPE_MAX=float16_t(65504.0)
#   fa_base_dict    += ACC_TYPE/float, ACC_TYPEV2/vec2, ACC_TYPEV4/vec4, DATA_A_IQ4_NL=1
#                     (f16acc=false -> no ACC_TYPE_MAX override, no ACC_F16)
#   + Q_TYPE/float, D_TYPE/float, D_TYPEV4/vec4
# HSK/HSV/Br/Bc/WorkGroupSize/SubGroupSize/D_split/row_split are SPIR-V spec constants
# (layout(constant_id=N)), not macros - their values come from the pipeline at dispatch.
DEFS="-DFLOAT_TYPE=float16_t -DFLOAT_TYPEV2=f16vec2 -DFLOAT_TYPEV4=f16vec4 -DFLOAT16=1 -DFLOAT_TYPE_MAX=float16_t(65504.0) -DACC_TYPE=float -DACC_TYPEV2=vec2 -DACC_TYPEV4=vec4 -DDATA_A_IQ4_NL=1 -DQ_TYPE=float -DD_TYPE=float -DD_TYPEV4=vec4"

# glslang requires GL_GOOGLE_include_directive to be requested; ggml build does this
# via its own driver. We wrap each shader so the include extension is enabled first.
# body copies: strip the leading "#version" line so the wrapper can declare it first
tail -n +2 flash_attn.comp > body_flash_attn.inc
tail -n +2 flash_attn_cm2.comp > body_flash_attn_cm2.inc
printf "%s\n" "#version 450" "#extension GL_GOOGLE_include_directive : require" "#include \"body_flash_attn.inc\"" > wrap_flash_attn.comp
printf "%s\n" "#version 450" "#extension GL_GOOGLE_include_directive : require" "#include \"body_flash_attn_cm2.inc\"" > wrap_flash_attn_cm2.comp

echo "--- compile flash_attn.comp (scalar) ---"
set +e
glslangValidator $DEFS -I. -V --target-env vulkan1.2 -o /out/flash_attn.spv wrap_flash_attn.comp > /out/flash_attn.compile.log 2>&1
rc=$?
set -e
echo "compile rc=$rc"
tail -20 /out/flash_attn.compile.log
if [ -f /out/flash_attn.spv ]; then
  spirv-dis /out/flash_attn.spv -o /out/flash_attn.spvasm
  sha256sum /out/flash_attn.spv /out/flash_attn.spvasm > /out/flash_attn.sha256
  echo "spv bytes: $(wc -c < /out/flash_attn.spv)"
  echo "spvasm lines: $(wc -l < /out/flash_attn.spvasm)"
fi

echo "--- compile flash_attn_cm2.comp (cooperative-matrix, NVIDIA) ---"
DEFS2="$DEFS -DKHR_COOPMAT=1"
set +e
glslangValidator $DEFS2 -I. -V --target-env vulkan1.3 -o /out/flash_attn_cm2.spv wrap_flash_attn_cm2.comp > /out/flash_attn_cm2.compile.log 2>&1
rc2=$?
set -e
echo "compile rc=$rc2"
tail -20 /out/flash_attn_cm2.compile.log
if [ -f /out/flash_attn_cm2.spv ]; then
  spirv-dis /out/flash_attn_cm2.spv -o /out/flash_attn_cm2.spvasm
  sha256sum /out/flash_attn_cm2.spv /out/flash_attn_cm2.spvasm > /out/flash_attn_cm2.sha256

echo "--- compile flash_attn_cm1.comp (cooperative-matrix v1, NVIDIA KHR) ---"
DEFS1="$DEFS -DKHR_COOPMAT=1"
set +e
tail -n +2 flash_attn_cm1.comp > body_flash_attn_cm1.inc
printf "%s\n" "#version 450" "#extension GL_GOOGLE_include_directive : require" "#include \"body_flash_attn_cm1.inc\"" > wrap_flash_attn_cm1.comp
glslangValidator $DEFS1 -I. -V --target-env vulkan1.3 -o /out/flash_attn_cm1.spv wrap_flash_attn_cm1.comp > /out/flash_attn_cm1.compile.log 2>&1
CM1_RC=$?
set -e
echo "cm1 glslang rc=$CM1_RC"
tail -n 12 /out/flash_attn_cm1.compile.log
echo "--- spirv-val (all variants) ---"
set +e
for f in flash_attn flash_attn_cm1 flash_attn_cm2; do
  if [ -f /out/$f.spv ]; then
    spirv-val /out/$f.spv > /out/$f.val.log 2>&1 && echo "$f: spirv-val PASS" || { echo "$f: spirv-val FAIL"; cat /out/$f.val.log; }
  fi
done
set -e

if [ -f /out/flash_attn_cm1.spv ]; then
  spirv-dis /out/flash_attn_cm1.spv -o /out/flash_attn_cm1.spvasm
  sha256sum /out/flash_attn_cm1.spv /out/flash_attn_cm1.spvasm > /out/flash_attn_cm1.sha256
  echo "cm1 spv bytes: $(wc -c < /out/flash_attn_cm1.spv)"
fi
  echo "spv bytes: $(wc -c < /out/flash_attn_cm2.spv)"
  echo "spvasm lines: $(wc -l < /out/flash_attn_cm2.spvasm)"
fi

ls -la /out
'
