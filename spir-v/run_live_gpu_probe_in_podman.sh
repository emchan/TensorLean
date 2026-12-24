#!/usr/bin/env bash
set -euo pipefail
# Live GPU runs of the emitted ggml flash-attention SPIR-V (Task B runtime
# confirmation): builds the Lean-model fixtures, then runs vulkan_fa_probe in
# Podman with both GPUs passed through, for every fixture row, and collects
# RESULT lines + O-buffer dumps under spir-v/live/out/.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LIVE="$ROOT/spir-v/live"
OUT="$LIVE/out"
IMAGE="${IMAGE:-docker.io/library/ubuntu:24.04}"
SPV_DIR="$ROOT/spir-v/references/spirv"
mkdir -p "$OUT"

python3 "$LIVE/mkfixtures.py" "$LIVE/fixtures"

# Same GPU/ICD passthrough pattern as collect_gpu_vulkan_info_in_podman.sh
# (proven: the vulkaninfo captures in references/gpu-vulkan came from it).
RUN_ARGS=(--rm -v "$LIVE:/live:Z" -v "$SPV_DIR:/spv:ro,Z" -v "$OUT:/out:Z")
for p in /usr/share/vulkan/icd.d /usr/share/vulkan/implicit_layer.d /etc/vulkan \
         /usr/share/glvnd /etc/glvnd /usr/lib/nvidia /usr/share/nvidia; do
  if [ -e "$p" ]; then RUN_ARGS+=(-v "$p:$p:ro"); fi
done
for p in /dev/dri /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia-modeset; do
  if [ -e "$p" ]; then RUN_ARGS+=(--device "$p:$p"); fi
done
for p in /usr/lib/x86_64-linux-gnu /usr/lib64 /lib/x86_64-linux-gnu; do
  if [ -d "$p" ]; then RUN_ARGS+=(-v "$p:$p:ro"); fi
done

# Compile on the host (gcc + libvulkan-dev are present); the container only
# executes the probe.  The container cannot apt-install while the host lib
# dirs are mounted read-only over /usr/lib/x86_64-linux-gnu (they are needed
# for the NVIDIA/Mesa Vulkan ICDs, same pattern as collect_gpu_vulkan_info).
gcc -O2 -o "$LIVE/probe" "$LIVE/vulkan_fa_probe.c" -lvulkan

podman run "${RUN_ARGS[@]}" \
  -e LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:/usr/lib64:/lib/x86_64-linux-gnu" \
  "$IMAGE" bash -lc '
set -uo pipefail
cd /live
./probe --list | tee /out/devices.txt

run_one() {  # gpu-substring spec-dir row spvname
  local gpu="$1" spec="$2" row="$3" spv="$4"
  local fx="/live/fixtures/$spec/$row"
  [ -d "$fx" ] || { echo "missing fixture $fx"; return 1; }
  local tag="${spec}__${row}"
  if ./probe --device "$gpu" --spv "/spv/$spv" --spec "$fx/spec.txt" \
       --push "$fx/push.bin" --q "$fx/q.bin" --k "$fx/k.bin" --v "$fx/v.bin" \
       --dispatch 1 1 1 --out "/out/${gpu// /_}__${tag}.bin" \
       > "/out/${gpu// /_}__${tag}.txt" 2>&1; then
    grep "^RESULT" "/out/${gpu// /_}__${tag}.txt" | sed "s/^/[$tag] /"
  else
    echo "[FAIL $tag]"; tail -3 "/out/${gpu// /_}__${tag}.txt"
  fi
}

echo "=== Intel UHD 630 x scalar shader (Intel spec constants) ==="
for row in canon row2 eq neg big frac huge tiny p1 p2 p3 p4 p5; do
  run_one "Intel" intel "$row" flash_attn.spv
done

echo "=== RTX 3060 x scalar shader (NVIDIA scalar spec constants) ==="
for row in canon row2 eq neg big frac huge tiny p1 p2 p3 p4 p5; do
  run_one "RTX" nvidia_scalar "$row" flash_attn.spv
done
echo "ALL_DONE"
' 2>&1 | tee "$OUT/live_run.log"
echo "==> outputs in $OUT"
