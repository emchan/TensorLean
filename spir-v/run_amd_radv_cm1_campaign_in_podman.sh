#!/usr/bin/env bash
set -euo pipefail
# cm1 (KHR cooperative-matrix) campaign on the AMD Radeon 780M (RADV PHOENIX).
#
# Covers, on FA_COOPMAT1 (non-flip Br=16/Bc=64 and flip Br=64/Bc=32):
#   * canon golden anchor (must reproduce 0x3e46c000 = 0.194091796875,
#     the verified 2026-12-24 cm1try device output)
#   * B4 ragged-KV twins (does cm1 read K/V past KV, like FA_SCALAR?)
#   * Clamp=1 controls (bounds check must suppress any over-read)
#   * B5 malformed pushes (nek2/nev2 = 2 > neq2 = 1)
#   * Q8_0 vs F16 bit-identity
#   * tails: hsk=hsv=72 (non-flip), hsk=hsv=256 flip (Bc=16)
#   * O-buffer canary (DEADBEEF prefill; writes beyond the logical
#     N*HSV*4 region are reported as CANARY_DIRTY_BEYOND)
#   * per-case determinism (every case runs twice, plus a final canary)
#
# MESA=25 uses an ubuntu:24.04 container with the host Vulkan ICD/libs.
# MESA=23 uses the pinned Mesa 23.2.1 bugs-reproduced image.
# Env: MESA, WORK, SPV_DIR (corpus with flash_attn_f32_f16_cm1.spv and
# flash_attn_f32_f16_flip_cm1.spv), FORCE=1 to skip the GPU-idle gate.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KIT="${KIT:-$ROOT/spir-v/bugs-reproduced/kit}"
SPV_DIR="${SPV_DIR:-/home/opencode/build/shader-corpus}"
MESA="${MESA:-25}"
WORK="${WORK:-/tmp/opencode/amd-cm1-campaign/mesa$MESA}"
FORCE="${FORCE:-0}"
IMAGE23="${IMAGE23:-localhost/bugs-reproduced:latest}"
IMAGE25="${IMAGE25:-docker.io/library/ubuntu:24.04}"
ICD_DIR="${ICD_DIR:-/usr/share/vulkan/icd.d}"

case "$MESA" in
  23|25) ;;
  *) echo "unsupported MESA=$MESA (use 23 or 25)" >&2; exit 2 ;;
esac

# --- GPU-idle gate (concurrent GPU load has caused transient device loss) ----
BUSY="$(cat /sys/class/drm/card*/device/gpu_busy_percent 2>/dev/null | head -1 || true)"
if [ "$FORCE" != "1" ] && [ -n "$BUSY" ] && [ "$BUSY" -gt 10 ]; then
  echo "GPU busy (${BUSY}%); wait for idle or set FORCE=1" >&2
  exit 3
fi

# --- preflight: images / SPVs ----------------------------------------------
if [ "$MESA" = "23" ]; then
  podman image exists "$IMAGE23" || { echo "missing image $IMAGE23" >&2; exit 2; }
elif [ ! -d "$ICD_DIR" ]; then
  echo "missing ICD dir $ICD_DIR" >&2; exit 2
fi
for f in flash_attn_f32_f16_cm1.spv flash_attn_f32_f16_flip_cm1.spv; do
  [ -f "$SPV_DIR/$f" ] || { echo "missing $SPV_DIR/$f" >&2; exit 2; }
done

rm -rf "$WORK"
mkdir -p "$WORK/out"
gcc -O2 -o "$WORK/probe" "$KIT/vulkan_fa_probe.c" -lvulkan
python3 "$ROOT/spir-v/live/mkcm1fixtures.py" "$WORK/fx" > "$WORK/cases.txt"
cp "$SPV_DIR/flash_attn_f32_f16_cm1.spv" "$WORK/spv_nf.spv"
cp "$SPV_DIR/flash_attn_f32_f16_flip_cm1.spv" "$WORK/spv_f.spv"
tail -n +2 "$WORK/cases.txt" | sed 's/^  //' | grep -v '^$' > "$WORK/names.txt"

# --- run -------------------------------------------------------------------
cat > "$WORK/run.sh" <<'EOS'
#!/usr/bin/env bash
set -u
cd /work
# logical O bytes per case (N*HSV*4; tail_f_hsk256 is the full 64KiB buffer)
canary_from() {
  case "$1" in
    tail_f_hsk256) echo 65536 ;;
    canon_f|b4_f_*|q8_f|b5_f_*) echo 16384 ;;
    tail_nf_hsk72) echo 288 ;;
    *) echo 256 ;;
  esac
}
run_case() {
  local name="$1" pass="$2" mod spv cf rc
  case "$name" in *_nf*) mod=nf; spv=spv_nf.spv ;; *) mod=f; spv=spv_f.spv ;; esac
  cf="$(canary_from "$name")"
  timeout 10 ./probe --device AMD --spv "$spv" \
    --spec "fx/$name/spec.txt" --push "fx/$name/push.bin" \
    --q "fx/$name/q.bin" --k "fx/$name/k.bin" --v "fx/$name/v.bin" \
    --dispatch 1 1 1 --canary --canary-from "$cf" \
    --out "out/$pass/$name.bin" > "out/$pass/$name.log" 2>&1
  rc=$?
  echo -e "$pass\t$name\t$rc" >> runs.tsv
}
: > runs.tsv
while IFS= read -r name; do
  [ -n "$name" ] || continue
  mkdir -p out/1 out/2 out/3
  run_case "$name" 1
  run_case "$name" 2
done < names.txt
run_case canon_nf 3   # final canary after the B5 malformed-push cases
EOS
chmod +x "$WORK/run.sh"

if [ "$MESA" = "23" ]; then
  podman run --rm --device /dev/dri -v "$WORK:/work:Z" "$IMAGE23" bash /work/run.sh
else
  podman run --rm --device /dev/dri -v "$WORK:/work:Z" \
    -v "$ICD_DIR:/usr/share/vulkan/icd.d:ro" \
    -v /usr/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:ro \
    -v /usr/lib64:/usr/lib64:ro \
    -v /lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:ro \
    "$IMAGE25" bash /work/run.sh
fi

# --- analysis (host) --------------------------------------------------------
python3 "$ROOT/spir-v/live/cm1_analyze.py" "$WORK" "$MESA"

# cross-Mesa comparison
OTHER="/tmp/opencode/amd-cm1-campaign/mesa$([ "$MESA" = "23" ] && echo 25 || echo 23)/summary.tsv"
if [ -f "$OTHER" ]; then
  echo "== diff vs Mesa $([ "$MESA" = "23" ] && echo 25 || echo 23) =="
  diff <(cut -f1,4,5,8 "$WORK/summary.tsv") <(cut -f1,4,5,8 "$OTHER") && echo "SUMMARIES IDENTICAL" || true
fi
