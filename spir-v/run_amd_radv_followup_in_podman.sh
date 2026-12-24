#!/usr/bin/env bash
set -euo pipefail
# AMD Radeon 780M (RADV) follow-up campaign for the scalar ggml FA path.
#
# Runs in podman with the prebuilt `bugs-reproduced` image (Mesa 23.2.1 RADV)
# and exercises:
#   * B4 scalar twin fixtures (KV=100 vs marker/zero, plus KV=96/128 controls)
#   * B5 malformed-push division by zero (checks no device loss on RADV)
#   * Q8_0 K/V decode (F16 vs Q8 bit-identity) incl. rounding probes
#   * B2 22-row rounding sweep (RNE vs RTZ model)
#   * async repeat + canary, shape pushes
#
# Usage: spir-v/run_amd_radv_followup_in_podman.sh
# Env:   IMAGE=bugs-reproduced  WORK=/tmp/opencode/amd-radv-followup
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KIT="$ROOT/spir-v/bugs-reproduced/kit"
LIVE="$ROOT/spir-v/live"
IMAGE="${IMAGE:-bugs-reproduced}"
WORK="${WORK:-/tmp/opencode/amd-radv-followup}"

rm -rf "$WORK"
mkdir -p "$WORK/out"
cp -r "$KIT" "$WORK/kit"
cp "$LIVE/mkquant.py" "$WORK/mkquant.py"

python3 "$WORK/kit/mkfixtures.py" "$WORK/fixtures" >/dev/null
python3 - "$WORK" <<'PY'
import pathlib, struct, sys
work = pathlib.Path(sys.argv[1])
base = work / "fixtures/intel/canon"
push = bytearray((base / "push.bin").read_bytes())

def variant(name, patches):
    d = work / "fixtures/shapes" / name
    d.mkdir(parents=True, exist_ok=True)
    p = bytearray(push)
    for field, val in patches.items():
        p[field*4:field*4+4] = struct.pack("<I", int(val))
    (d / "push.bin").write_bytes(bytes(p))
    for f in ("spec.txt", "q.bin", "k.bin", "v.bin"):
        (d / f).write_bytes((base / f).read_bytes())

variant("n1", {0: 1, 2: 1})
variant("n5", {0: 5, 2: 5})
for kv in (1, 31, 32, 33, 64):
    variant(f"kv{kv}", {1: kv})

# B4: K/V columns are 16-byte (f16) cells in the scalar byte grid.
FLOAT_FIELDS = {23, 24, 25, 27, 28}
PUSH = list(struct.unpack("<32I", (base / "push.bin").read_bytes()))
def kvfixture(name, kv, split_kv, marker):
    d = work / "fixtures/kvbug" / name
    d.mkdir(parents=True, exist_ok=True)
    p = list(PUSH)
    p[1] = kv; p[6] = kv; p[30] = split_kv
    blob = b"".join(
        struct.pack("<f", struct.unpack("<f", struct.pack("<I", v))[0])
        if i in FLOAT_FIELDS else struct.pack("<I", v)
        for i, v in enumerate(p))
    (d / "push.bin").write_bytes(blob)
    for f in ("spec.txt", "q.bin"):
        (d / f).write_bytes((base / f).read_bytes())
    k = bytearray(4096); v = bytearray(4096)
    k[0:2] = struct.pack("<e", 2.0)
    if marker:
        for c in range(kv, 128):
            k[c*16:c*16+2] = struct.pack("<e", 30.0)
    v[0:2] = struct.pack("<e", 3.0)
    for c in range(1, 128):
        v[c*16:c*16+2] = struct.pack("<e", 1.0)
    (d / "k.bin").write_bytes(bytes(k)); (d / "v.bin").write_bytes(bytes(v))

for name, kv, sp, mk in [
    ("kv100", 100, 100, True), ("kv100z", 100, 100, False),
    ("kv100split32", 100, 32, True),
    ("kv96", 96, 96, True), ("kv96z", 96, 96, False),
    ("kv128", 128, 128, True), ("kv128z", 128, 128, False),
]:
    kvfixture(name, kv, sp, mk)

# B5: malformed head-broadcast pushes (neq2=1, nek2/nek3/nev2/nev3=2).
for name, field in [("bad_nek2", 7), ("bad_nek3", 8),
                    ("bad_nev2", 9), ("bad_nev3", 10)]:
    p = bytearray((base / "push.bin").read_bytes())
    p[field*4:field*4+4] = struct.pack("<I", 2)
    d = work / "fixtures/div" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "push.bin").write_bytes(bytes(p))
    for f in ("spec.txt", "q.bin", "k.bin", "v.bin"):
        (d / f).write_bytes((base / f).read_bytes())
PY
python3 "$WORK/mkquant.py" >/dev/null

gcc -O2 -o "$WORK/probe" "$WORK/kit/vulkan_fa_probe.c" -lvulkan

cat > "$WORK/run.sh" <<'EOS'
#!/usr/bin/env bash
set -u
cd /work
mkdir -p out
probe() { # tag spv spec push q k v disp extra...
  local tag="$1" spv="$2" fx="$3" disp="$4"; shift 4
  ./probe --device AMD --spv "$spv" --spec "$fx/spec.txt" \
    --push "$fx/push.bin" --q "$fx/q.bin" --k "$fx/k.bin" --v "$fx/v.bin" \
    --dispatch $disp --out "out/$tag.bin" "$@" >"out/$tag.log" 2>&1
  echo "$tag rc=$? $(grep -E 'RESULT|FATAL' "out/$tag.log" | head -1)"
}
for spc in intel nvidia_scalar; do
  for row in $(ls fixtures/$spc); do
    probe "${spc}__${row}" kit/flash_attn.spv "fixtures/$spc/$row" "1 1 1"
  done
done
for row in canon row2 frac neg vmult; do
  fx="fixtures/intel/$row"
  probe "f__${row}" kit/flash_attn.spv "$fx" "1 1 1"
done
for row in canon row2 frac neg qmult vmult; do
  for kv in k8v16 k16v8 k8v8; do
    fx="fixtures/quant/$row/$kv"; [ -d "$fx" ] || continue
    ./probe --device AMD --spv kit/flash_attn.spv --spec "$fx/spec_intel.txt" \
      --push "$fx/push.bin" --q "$fx/q.bin" --k "$fx/k.bin" --v "$fx/v.bin" \
      --dispatch 1 1 1 --out "out/q__${row}__${kv}.bin" >"out/q__${row}__${kv}.log" 2>&1
    echo "q__${row}__${kv} rc=$?"
  done
done
for name in n5 kv31 kv33; do
  fx="fixtures/quant/shapes/$name"; disp="1 1 1"; [ "$name" = n5 ] && disp="2 1 1"
  ./probe --device AMD --spv kit/flash_attn.spv --spec "$fx/spec_intel.txt" \
    --push "$fx/push.bin" --q "$fx/q.bin" --k "$fx/k.bin" --v "$fx/v.bin" \
    --dispatch $disp --out "out/q__shapes__${name}.bin" >"out/q__shapes__${name}.log" 2>&1
  echo "q__shapes__${name} rc=$?"
done
for name in n1 n5 kv1 kv31 kv32 kv33 kv64; do
  fx="fixtures/shapes/$name"; disp="1 1 1"; [ "$name" = n5 ] && disp="2 1 1"
  ./probe --device AMD --spv kit/flash_attn.spv --spec "$fx/spec.txt" \
    --push "$fx/push.bin" --q "$fx/q.bin" --k "$fx/k.bin" --v "$fx/v.bin" \
    --dispatch $disp --out "out/f16sh__${name}.bin" >"out/f16sh__${name}.log" 2>&1
  echo "f16sh__${name} rc=$?"
done
for name in kv100 kv100z kv100split32 kv96 kv96z kv128 kv128z; do
  fx="fixtures/kvbug/$name"
  ./probe --device AMD --spv kit/flash_attn.spv --spec "$fx/spec.txt" \
    --push "$fx/push.bin" --q "$fx/q.bin" --k "$fx/k.bin" --v "$fx/v.bin" \
    --dispatch 1 1 1 --out "out/kvbug__${name}.bin" >"out/kvbug__${name}.log" 2>&1
  echo "kvbug__${name} rc=$?"
done
for name in bad_nek2 bad_nek3 bad_nev2 bad_nev3; do
  fx="fixtures/div/$name"
  ./probe --device AMD --spv kit/flash_attn.spv --spec "$fx/spec.txt" \
    --push "$fx/push.bin" --q "$fx/q.bin" --k "$fx/k.bin" --v "$fx/v.bin" \
    --dispatch 1 1 1 --out "out/div__${name}.bin" >"out/div__${name}.log" 2>&1
  echo "div__${name} rc=$?"
done
fx=fixtures/intel/canon
./probe --device AMD --spv kit/flash_attn.spv --spec "$fx/spec.txt" --push "$fx/push.bin" \
  --q "$fx/q.bin" --k "$fx/k.bin" --v "$fx/v.bin" --dispatch 1 1 1 --repeat 300 --out out/async.bin 2>&1 | grep -E 'REPEAT|FLAKY'
./probe --device AMD --spv kit/flash_attn.spv --spec "$fx/spec.txt" --push "$fx/push.bin" \
  --q "$fx/q.bin" --k "$fx/k.bin" --v "$fx/v.bin" --dispatch 1 1 1 --canary --out out/canary.bin 2>&1 | grep -E 'CANARY'
EOS

podman run --rm --device /dev/dri -v "$WORK:/work:Z" "$IMAGE" bash /work/run.sh

python3 - "$WORK" <<'PY'
import importlib.util, pathlib, struct, sys
work = pathlib.Path(sys.argv[1])
out = work / "out"
spec = importlib.util.spec_from_file_location("sm", work / "kit/shader_model.py")
sm = importlib.util.module_from_spec(spec); spec.loader.exec_module(sm)
f = lambda p: struct.unpack("<f", p.read_bytes()[:4])[0]
ok = True
def chk(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    ok = ok and cond

# B2 rows
n_rne = n_rtz = tot = 0
for name, (sc, va) in sm.ROWS.items():
    p = out / f"intel__{name}.bin"
    if not p.exists(): continue
    d = sm.dev(p); rne = sm.shader_model(sc, va, False); rtz = sm.shader_model(sc, va, True)
    tot += 1; n_rne += (sm.bits(d) == sm.bits(rne)); n_rtz += (sm.bits(d) == sm.bits(rtz))
chk((n_rne, n_rtz, tot) == (19, 14, 22),
    f"B2 sweep matches model RNE {n_rne}/{tot}, RTZ {n_rtz}/{tot} (expect 19/14/22)")

# Quant bit-identity vs F16 baseline
qok = True
for row in ("canon", "row2", "frac", "neg", "vmult"):
    base = (out / f"f__{row}.bin").read_bytes()
    for kv in ("k8v16", "k16v8", "k8v8"):
        qok = qok and (out / f"q__{row}__{kv}.bin").read_bytes() == base
chk(qok, "Q8_0 scalar decode: 15/15 F16-vs-Q8 dumps bit-identical")
chk(f(out / "q__qmult__k8v8.bin") == 0.388671875, "qmult K-side negative control = 0.388671875")
for name in ("n5", "kv31", "kv33"):
    chk((out / f"q__shapes__{name}.bin").read_bytes() ==
        (out / f"f16sh__{name}.bin").read_bytes(), f"shape {name}: Q8 == F16 bit-exact")

# B4 twins/controls
v = {n: f(out / f"kvbug__{n}.bin") for n in
     ("kv100", "kv100z", "kv100split32", "kv96", "kv96z", "kv128", "kv128z")}
chk(v["kv100"] == 1.0 and v["kv100z"] == 1.060546875,
    f"B4 KV=100: marker={v['kv100']} zero={v['kv100z']} (past-KV read)")
chk(v["kv96"] == v["kv96z"] == 1.0810546875, "B4 control KV=96 (multiple of Bc) marker==zero")
chk(v["kv128"] == v["kv128z"] == 1.060546875, "B4 control KV=128 marker==zero")
chk(v["kv100split32"] == 1.228515625, "B4 control split_kv=32 sees tile0 only")

# B5 malformed pushes: no device loss and deterministic output
d = {n: struct.unpack("<I", (out / f"div__{n}.bin").read_bytes()[:4])[0]
     for n in ("bad_nek2", "bad_nek3", "bad_nev2", "bad_nev3")}
chk(d["bad_nek2"] == 0x3e000000 and d["bad_nek3"] == 0x3e000000 and
    d["bad_nev2"] == 0x3cea0000 and d["bad_nev3"] == 0x3cea0000,
    "B5 malformed pushes on RADV return deterministically (no device loss): " +
    ", ".join(f"{k}=0x{x:08x}" for k, x in d.items()))

print("ALL EXPECTATIONS MET" if ok else "SOME EXPECTATIONS FAILED")
sys.exit(0 if ok else 1)
PY
