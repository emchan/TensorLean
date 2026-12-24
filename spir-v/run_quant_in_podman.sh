#!/usr/bin/env bash
set -euo pipefail
# 8-bit quantized (Q8_0) K/V live campaign: bit-exact Q8-vs-F16 equivalence,
# dequant-multiply rounding probe (qmult), and Q8 + irregular shapes -- on both
# GPUs, in Podman.  Companion to run_shape_async_in_podman.sh.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LIVE="$ROOT/spir-v/live"
OUT="$LIVE/out"
SPV="$ROOT/spir-v/references/spirv"
IMAGE="${IMAGE:-docker.io/library/ubuntu:24.04}"
mkdir -p "$OUT"

python3 "$LIVE/mkquant.py"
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
run() { # out spc fx push q k v dispatch gpu
  local out="$1" spc="$2" fx="$3" push="$4" q="$5" k="$6" v="$7" disp="$8" gpu="$9"
  ./probe --device "$gpu" --spv /spv/flash_attn.spv --spec "$fx" \
    --push "$push" --q "$q" --k "$k" --v "$v" \
    --dispatch $disp --out "/out/$out" 2>&1 \
    | grep -E "RESULT|FLAKY|CANARY" | tr "\n" " " | sed "s^|^[${out%.bin}] ^"; echo
}
echo "=== F16 baselines (fresh, 8192-byte dumps) ==="
for row in canon row2 frac neg vmult; do
  for g in Intel RTX; do
    spc=intel; [ "$g" = RTX ] && spc=nvidia_scalar
    fx="/live/fixtures/$spc/$row"
    run "f__${row}__${g}.bin" "$spc" "$fx/spec.txt" "$fx/push.bin" "$fx/q.bin" "$fx/k.bin" "$fx/v.bin" "1 1 1" "$g"
  done
done
echo "=== Q8_0 K/V matrix (4 rows + qmult rounding probe, 3 variants, 2 GPUs) ==="
for row in canon row2 frac neg qmult vmult; do
  for kv in k8v16 k16v8 k8v8; do
    fx="/live/fixtures/quant/$row/$kv"
    [ -d "$fx" ] || continue
    for g in Intel RTX; do
      spc=intel; [ "$g" = RTX ] && spc=nvidia_scalar
      run "q__${row}__${kv}__${g}.bin" "$spc" "$fx/spec_${spc}.txt" "$fx/push.bin" "$fx/q.bin" "$fx/k.bin" "$fx/v.bin" "1 1 1" "$g"
    done
  done
done
echo "=== Q8_0 + irregular shapes (N=5 tail, KV 31/33) ==="
for name in n5 kv31 kv33; do
  fx="/live/fixtures/quant/shapes/$name"
  [ -d "$fx" ] || continue
  disp="1 1 1"; [ "$name" = n5 ] && disp="2 1 1"
  for g in Intel RTX; do
    spc=intel; [ "$g" = RTX ] && spc=nvidia_scalar
    run "q__shapes__${name}__${g}.bin" "$spc" "$fx/spec_${spc}.txt" "$fx/push.bin" "$fx/q.bin" "$fx/k.bin" "$fx/v.bin" "$disp" "$g"
  done
done
echo DONE
' 2>&1 | tee "$OUT/quant_run.log" | tail -40
