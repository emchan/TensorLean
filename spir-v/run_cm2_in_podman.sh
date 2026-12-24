#!/usr/bin/env bash
set -euo pipefail
# LIVE cm2 (FA_COOPMAT2 / tensor-core) campaign: run the emitted
# flash_attn_cm2.spv on the RTX 3060 with mkcm2.py fixtures and dump the
# full 64 KiB O buffer for comparison against live/cm2_model.py.
# Mount pattern copied from run_quant_in_podman.sh.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LIVE="$ROOT/spir-v/live"
OUT="$LIVE/out"
SPV="$ROOT/spir-v/references/spirv"
IMAGE="${IMAGE:-docker.io/library/ubuntu:24.04}"
mkdir -p "$OUT"

python3 "$LIVE/mkcm2.py"
gcc -O2 -o "$LIVE/probe" "$LIVE/vulkan_fa_probe.c" -lvulkan

RUN_ARGS=(--rm -v "$LIVE:/live:Z" -v "$SPV:/spv:ro,Z" -v "$OUT:/out:Z")
for p in /usr/share/vulkan/icd.d /usr/share/vulkan/implicit_layer.d /etc/vulkan \
         /usr/share/glvnd /etc/glvnd /usr/lib/nvidia /usr/share/nvidia; do
  [ -e "$p" ] && RUN_ARGS+=(-v "$p:$p:ro")
done
for p in /dev/dri /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia-modeset; do
  [ -e "$p" ] && RUN_ARGS+=(--device "$p:$p")
done
for p in /usr/lib/x86_64-linux-gnu /usr/lib64 /lib/x86_64-linux-gnu; do
  [ -d "$p" ] && RUN_ARGS+=(-v "$p:$p:ro")
done

podman run "${RUN_ARGS[@]}" -e LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:/usr/lib64:/lib/x86_64-linux-gnu" \
  "$IMAGE" bash -lc '
set -uo pipefail
cd /live
echo "=== devices ==="
./probe --list || true
run() { # out name dispatch extra...
  local out="$1" name="$2" disp="$3"; shift 3
  local fx="/live/fixtures/cm2/$name"
  ./probe --device RTX --spv /spv/flash_attn_cm2.spv --spec "$fx/spec.txt" \
    --push "$fx/push.bin" --q "$fx/q.bin" --k "$fx/k.bin" --v "$fx/v.bin" \
    --dispatch $disp --out "/out/$out" --dump 65536 "$@" 2>&1 \
    | grep -E "RESULT|FLAKY|CANARY|EXTENSIONS|FEATURES|FATAL" | tr "\n" " " | sed "s|^|${out%.bin} |"
  echo
}
echo "=== cm2 fixtures (RTX 3060) ==="
run cm2__basic.bin       basic   "1 1 1"
run cm2__vall.bin        vall    "1 1 1"
run cm2__qmark.bin       qmark   "1 1 1"
run cm2__n4.bin          n4      "1 1 1"
run cm2__n65.bin         n65     "2 1 1"
run cm2__kv128.bin       kv128   "1 1 1"
run cm2__kv100.bin       kv100   "1 1 1"
run cm2__kv100z.bin      kv100z  "1 1 1"
run cm2__head2.bin       head2   "1 2 1"
run cm2__sdot.bin        sdot    "1 1 1"
echo "=== quantized K/V (decode-func path) + degenerate split_kv=0 ==="
run cm2__q8k.bin         q8k     "1 1 1"
run cm2__q8kv.bin        q8kv    "1 1 1"
run cm2__kvsplit0.bin    kvsplit0 "1 1 1"
run cm2__batch2.bin      batch2  "1 1 2"
echo "=== race (300x) + canary on basic ==="
run cm2__basic_rep.bin   basic   "1 1 1" --repeat 300 --canary --canary-from 16384
echo "=== canary on n65 (N-tail; written extent = 65*64*4 = 16640 B) ==="
run cm2__n65_can.bin     n65     "2 1 1" --canary --canary-from 16640
echo DONE
' 2>&1 | tee "$OUT/cm2_run.log" | tail -40
