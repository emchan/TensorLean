#!/usr/bin/env bash
set -euo pipefail
# Async-ordering (flakiness/race) + irregular-shape (N, KV tails) live tests
# for the emitted ggml flash-attention SPIR-V, on both GPUs, in Podman.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LIVE="$ROOT/spir-v/live"
OUT="$LIVE/out"
SPV="$ROOT/spir-v/references/spirv"
IMAGE="${IMAGE:-docker.io/library/ubuntu:24.04}"
mkdir -p "$OUT"

# ---- shape fixtures: push variants of the canon fixture -------------------
python3 - "$LIVE" <<'PYEOF'
import pathlib, struct, sys
live = pathlib.Path(sys.argv[1])
base = live / 'fixtures/intel/canon'
push = bytearray((base / 'push.bin').read_bytes())
assert len(push) == 128
def variant(name, field, value, is_float=False):
    d = live / 'fixtures/shapes' / name
    d.mkdir(parents=True, exist_ok=True)
    p = bytearray(push)
    off = field * 4
    p[off:off+4] = struct.pack('<f', float(value)) if is_float else struct.pack('<I', int(value))
    (d / 'push.bin').write_bytes(bytes(p))
    for f in ('spec.txt', 'q.bin', 'k.bin', 'v.bin'):
        (d / f).write_bytes((base / f).read_bytes())
    print(f'shape fixture {name}: field{field}={value}')
variant('n1', 0, 1); variant('n5', 0, 5)          # N, and ne1 follows:
variant('n1_ne1', 2, 1); variant('n5_ne1', 2, 5)
for kv in (1, 31, 32, 33, 64): variant(f'kv{kv}', 1, kv)
PYEOF
# ne1 must equal N: patch n1/n5 ne1 too
python3 - "$LIVE" <<'PYEOF'
import pathlib, struct, sys
live = pathlib.Path(sys.argv[1])
for name, ne1 in (('n1', 1), ('n5', 5)):
    d = live / 'fixtures/shapes' / name
    p = bytearray((d / 'push.bin').read_bytes())
    p[2*4:2*4+4] = struct.pack('<I', ne1)
    (d / 'push.bin').write_bytes(bytes(p))
PYEOF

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
run() { # gpu spc row dispatch extra...
  local gpu="$1" spc="$2" row="$3" disp="$4" extra="$5"
  local fx="/live/fixtures/$spc/$row"
  ./probe --device "$gpu" --spv /spv/flash_attn.spv --spec "$fx/spec.txt" \
    --push "$fx/push.bin" --q "$fx/q.bin" --k "$fx/k.bin" --v "$fx/v.bin" \
    --dispatch $disp $extra --out "/out/t__${spc}__${row}__${gpu}.bin" 2>&1 \
    | grep -E "RESULT|FLAKY|CANARY" | tr "\n" " " | sed "s^|^[$spc/$row/$gpu] ^"; echo
}
echo "=== ASYNC: repeat300 (same fixture, re-dispatch; FLAKY=1 would indicate race) ==="
run Intel  intel  canon  "1 1 1" "--repeat 300"
run RTX    nvidia_scalar canon "1 1 1" "--repeat 300"
echo "=== ASYNC+OOB: canary prefill, single run, CANARY_DIRTY>0 = out-of-bounds write ==="
run Intel  intel  canon  "1 1 1" "--canary"
run RTX    nvidia_scalar canon "1 1 1" "--canary"
echo "=== IRREGULAR N: N=1 and N=5 (tail rows; cell0 must equal the N=4 base) ==="
run Intel  shapes n1     "1 1 1" "--canary"
run Intel  shapes n5     "2 1 1" "--canary"
run RTX    shapes n5     "2 1 1" "--canary"
echo "=== IRREGULAR KV: bounds-off implies KV in {1,31,32} identical to base, 33/64 add a tile ==="
for kv in 1 31 32 33 64; do
  run Intel shapes "kv$kv" "1 1 1" ""
done
echo "=== IRREGULAR KV on NVIDIA (spot check) ==="
run RTX shapes kv33 "1 1 1" ""
echo DONE
' 2>&1 | tee "$OUT/shape_async_run.log" | tail -30
