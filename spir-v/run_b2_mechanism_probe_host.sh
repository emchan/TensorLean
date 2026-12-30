#!/usr/bin/env bash
set -euo pipefail
# B2 mechanism-decomposition probe (FINDINGS §8.15 residue: multiplicative vs
# additive vs Lf-side). The negative-d L-sweep (run_b2_ldiscriminating_sweep_host.sh)
# showed the device's effective Lfrcp is ALWAYS exactly RNE(r) or trunc(r) for
# r = 1/Lf_model (never a third value), but the RNE/TRUNC choice does not track
# `rel` monotonically within binades (e=-1: RRTTTTR, e=0: RRRRTRR, e=1: TRTTRRR).
#
# This script decouples the three suspect instructions of the normalize path and
# measures each as an explicit function of its input, on the real device:
# Probe channels (O buffer, binding 5; bytes [0,32768) = f32 member,
# [32768,65536) = f16 member; N = 4096 words per channel):
#   ch0   (f32 word idx)    : y = 1.0f/x  (OpFDiv %float, same form as the FA shader)
#   ch3   (f32 word N+idx)  : f32(f16mul(Of,f16(y)))  (OpVectorTimesScalar v4half;
#                              end-to-end check: for the family rows it must equal the
#                              real shader's fixture outputs)
#   convx (f16 half idx)    : f16(x)   -- stored AS f16: a widening store lets the
#   convy (f16 half N+idx)  : f16(y)      compiler fold the round-trip away (observed
#                                          on RADV 25; see FINDINGS), so conversion mode
#                                          must be read from f16-typed storage
#
# Input sets (each <= 4096 f32 per probe run):
#   fam     : the family Lf values (neg-d + pos-d sweeps) with their Of
#   midrecip: f32(1/m) for every f16-grid midpoint m in [2^-4, 2^4]
#   mid*    : every f16 midpoint (full f16 normal+subnormal range), chunked
#   nrm*    : every f16 normal+subnormal value (conversion sanity), chunked
#   famulp  : midpoint-1ulp / midpoint / midpoint+1ulp over [2^-3, 2^2]
#
# Env: DEVICE (default AMD), MESA=25 (host, default) | 23 (pinned container),
#      WORK (scratch), FORCE=1 skips the GPU-busy gate.
DEVICE="${DEVICE:-AMD}"
MESA="${MESA:-25}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KIT="${ROOT}/spir-v/bugs-reproduced/kit"
WORK="${WORK:-/tmp/opencode/b2-mech-mesa$MESA}"
FORCE="${FORCE:-0}"
IMAGE23="${IMAGE23:-localhost/bugs-reproduced:latest}"

case "$MESA" in 23|25) ;; *) echo "unsupported MESA=$MESA" >&2; exit 2 ;; esac

BUSY="$(cat /sys/class/drm/card*/device/gpu_busy_percent 2>/dev/null | head -1 || true)"
if [ "$FORCE" != "1" ] && [ -n "$BUSY" ] && [ "$BUSY" -gt 10 ]; then
  echo "GPU busy (${BUSY}%); wait for idle or set FORCE=1" >&2
  exit 3
fi

if [ "${SKIP_CLEAN:-0}" != "1" ]; then rm -rf "$WORK"; fi
mkdir -p "$WORK/in" "$WORK/out"
spirv-as --target-env vulkan1.2 -o "$WORK/probe_rcp.spv" "$KIT/probe_rcp.s"
spirv-val "$WORK/probe_rcp.spv"
gcc -O2 -o "$WORK/probe" "$KIT/vulkan_fa_probe.c" -lvulkan
head -c 128 /dev/zero > "$WORK/in/push.bin"
: > "$WORK/in/spec.txt"

# --- input generation ------------------------------------------------------
python3 - "$KIT" "$WORK" <<'PY'
import json, math, pathlib, struct, sys
kit = pathlib.Path(sys.argv[1]); work = pathlib.Path(sys.argv[2])
sys.path.insert(0, str(kit))
import shader_model as sm

C = sm.C
N = 4096                       # f32 words per channel; 4 channels = 16384 = BUF_SIZE/4

def f16_enum():
    """All finite f16 values (normals ef=1..30 x mantissa 0..1023, subnormals)."""
    vals = []
    for ef in range(1, 31):
        for m in range(1024):
            vals.append(struct.unpack("<e", struct.pack("<H", (ef << 10) | m))[0])
    for m in range(1, 1024):
        vals.append(struct.unpack("<e", struct.pack("<H", m))[0])
    return sorted(vals)

def fam_rows():
    """(Lf, Of, tag, name) for the fixture rows of both L-sweep families."""
    rows = []
    for tag, man in (("neg", "/tmp/opencode/b2-ld-sweep-mesa25/manifest.json"),
                     ("pos", "/tmp/opencode/amd-b2-sweep25/manifest.json")):
        p = pathlib.Path(man)
        if not p.exists():
            print(f"WARNING: {man} missing; family rows skipped", file=sys.stderr)
            continue
        for m in json.loads(p.read_text()):
            L = m["L"]
            if tag == "neg":
                term = sm.f16(sm.exp2f32(sm.f32(sm.f32(-m["dp"]) - C)))
                Of = sm.f16(term * 8.0)
            else:
                Of = 1.0
            rows.append((L, Of, tag, m["name"]))
    return rows

fam = fam_rows()

def write_run(name, xs, of=None):
    k = bytearray(65536); v = bytearray(65536)
    assert len(xs) <= N, (name, len(xs))
    for i, x in enumerate(xs):
        k[i*4:i*4+4] = struct.pack("<f", x)
        if of is not None:
            v[i*2:i*2+2] = struct.pack("<e", of[i])
    (work / "in" / f"{name}.k").write_bytes(bytes(k))
    (work / "in" / f"{name}.v").write_bytes(bytes(v))
    return len(xs)

def chunks(xs):
    return [xs[i:i+N] for i in range(0, len(xs), N)]

vals = f16_enum()
mids = [(a + b) / 2.0 for a, b in zip(vals, vals[1:])]          # exact in f32
counts = {}
counts["fam"] = write_run("fam", [x for x, _, _, _ in fam], [o for _, o, _, _ in fam])
for j, ch in enumerate(chunks([m for m in mids if 2.0**-4 <= m < 2.0**4])):
    counts[f"midrecip{j}"] = write_run(f"midrecip{j}", ch)
for j, ch in enumerate(chunks(mids)):
    counts[f"mid{j}"] = write_run(f"mid{j}", ch)
for j, ch in enumerate(chunks(vals)):
    counts[f"nrm{j}"] = write_run(f"nrm{j}", ch)
plus = []
for m in [m for m in mids if 2.0**-3 <= m < 2.0**2]:
    plus += [math.nextafter(m, 0.0), m, math.nextafter(m, math.inf)]
for j, ch in enumerate(chunks(plus)):
    counts[f"famulp{j}"] = write_run(f"famulp{j}", ch)

(work / "in" / "runs.json").write_text(json.dumps(counts, indent=2))
(work / "in" / "fam.json").write_text(json.dumps(
    [{"Lf": x, "Of": o, "tag": t, "name": n} for x, o, t, n in fam], indent=2))
print("input runs:", sorted(((k, v) for k, v in counts.items()), key=lambda t: t[0]))
PY

# --- run -------------------------------------------------------------------
cat > "$WORK/run.sh" <<'EOS'
#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
for k in in/*.k; do
  name="$(basename "$k" .k)"
  ./probe --device "$DEVICE" --spv probe_rcp.spv --spec in/spec.txt \
    --push in/push.bin --k "$k" --v "in/$name.v" \
    --dispatch 16 1 1 --dump 65536 --out "out/$name.bin" > "out/$name.log" 2>&1
  echo -e "$name\t$?" >> runs.tsv
done
EOS
chmod +x "$WORK/run.sh"
: > "$WORK/runs.tsv"
sed -i "s/\\\$DEVICE/$DEVICE/g" "$WORK/run.sh"

if [ "$MESA" = "23" ]; then
  podman run --rm --device /dev/dri -v "$WORK:/work:Z" "$IMAGE23" bash /work/run.sh
else
  bash "$WORK/run.sh"
fi

# --- analysis ----------------------------------------------------------------
python3 - "$WORK" "$MESA" <<'PY'
import json, math, pathlib, struct, sys
work = pathlib.Path(sys.argv[1]); mesa = sys.argv[2]
sys.path.insert(0, "/home/opencode/emchan/TensorLean/spir-v/bugs-reproduced/kit")
import shader_model as sm

N = 4096
counts = json.loads((work / "in" / "runs.json").read_text())
print(f"=== B2 mechanism probe, MESA={mesa} ===")

def loadb(name):
    f = work / "out" / (name + ".bin")
    return f.read_bytes() if f.exists() else None

def f32at(b, off): return struct.unpack("<f", b[off:off+4])[0]
def f16at(b, off): return struct.unpack("<e", b[off:off+2])[0]
def f32(x): return struct.unpack("<f", struct.pack("<f", x))[0]
def f16(x):
    try: return struct.unpack("<e", struct.pack("<e", x))[0]
    except OverflowError: return math.copysign(math.inf, x)
def bits(x): return struct.unpack("<I", struct.pack("<f", x))[0]
def f16bits(x): return struct.unpack("<H", struct.pack("<e", x))[0]

def xset(name):
    b = (work / "in" / (name + ".k")).read_bytes()
    n = counts[name]
    return [struct.unpack("<f", b[i:i+4])[0] for i in range(0, n*4, 4)]

# O-buffer layout: bytes [0,32768) = f32 member (words [0,N)=y=1/x, [N,2N)=ch3),
#                  bytes [32768,65536) = f16 member (halves [0,N)=convx=f16(x), [N,2N)=convy=f16(y))

# ---- 1. end-to-end family check (ch3 vs real shader fixture outputs) ----------
fam = json.loads((work / "in" / "fam.json").read_text())
fb = loadb("fam")
if fb:
    n_ok = n_bad = n_no = 0; bad_ex = []
    for i, row in enumerate(fam):
        p = f32at(fb, 4*(N + i))            # ch3 = f32(f16mul(Of,f16(y)))
        src = pathlib.Path(f"/tmp/opencode/{'b2-ld-sweep-mesa25' if row['tag']=='neg' else 'amd-b2-sweep25'}/out/{row['name']}.bin")
        if not src.exists():
            n_no += 1; continue
        if bits(p) == bits(f32at(src.read_bytes(), 0)): n_ok += 1
        else:
            n_bad += 1
            if len(bad_ex) < 6: bad_ex.append((row["tag"], row["name"], row["Lf"], row["Of"], p, f32at(src.read_bytes(), 0)))
    print(f"[1] end-to-end ch3 vs fixture outputs: match={n_ok} differ={n_bad} no-fixture={n_no}")
    for e in bad_ex: print("    BAD:", e)

    # ---- 2. division + conversion at the family points -------------------------
    n_div_ok = n_div_bad = 0; div_low = div_high = 0; div_bad_ex = []
    cls_convx = {"RNE": 0, "TRUNC": 0, "BOTH": 0, "NEITHER": 0}
    cls_convy = {"RNE": 0, "TRUNC": 0, "BOTH": 0, "NEITHER": 0}
    for i, row in enumerate(fam):
        x = row["Lf"]
        y_dev = f32at(fb, 4*i)               # ch0 = OpFDiv(1,x)
        y_model = f32(1.0 / x)
        if bits(y_dev) == bits(y_model): n_div_ok += 1
        else:
            n_div_bad += 1
            if y_dev < y_model: div_low += 1
            else: div_high += 1
            if len(div_bad_ex) < 5: div_bad_ex.append((row["tag"], x, y_dev, y_model))
        # conversion of the input: convx = f16(x), stored as f16
        cx = f16at(fb, 32768 + 2*i)
        rne_x, rtz_x = f16(x), sm.cast_f16(x, True)
        mx, mt = f16bits(cx) == f16bits(rne_x), f16bits(cx) == f16bits(rtz_x)
        cls_convx["BOTH" if mx and mt else "RNE" if mx else "TRUNC" if mt else "NEITHER"] += 1
        # conversion of the quotient: convy = f16(y_dev); classify vs RNE/RTZ of the
        # correctly-rounded reciprocal r = f32(1/x)
        cy = f16at(fb, 32768 + 2*(N + i))
        r = y_model
        rne_r, rtz_r = f16(r), sm.cast_f16(r, True)
        my, mt2 = f16bits(cy) == f16bits(rne_r), f16bits(cy) == f16bits(rtz_r)
        cls_convy["BOTH" if my and mt2 else "RNE" if my else "TRUNC" if mt2 else "NEITHER"] += 1
    print(f"[2] division 1/Lf at family points: exact={n_div_ok} differ={n_div_bad} (low={div_low} high={div_high}) {div_bad_ex if div_bad_ex else ''}")
    print(f"[2] convx=f16(x)   classification vs RNE/RTZ of x:   {cls_convx}")
    print(f"[2] convy=f16(y)   classification vs RNE/RTZ of r:   {cls_convy}")

# ---- 3. division accuracy over broad input sets -------------------------------
for name in sorted(counts):
    if name == "fam": continue
    xs = xset(name)
    b = loadb(name)
    if b is None:
        print(f"[3] {name}: MISSING OUTPUT"); continue
    n_ok = n_bad = 0; low = high = 0; ex = []
    for i, x in enumerate(xs):
        y_dev = f32at(b, 4*i)
        y_model = f32(1.0 / x)
        if bits(y_dev) == bits(y_model): n_ok += 1
        else:
            n_bad += 1
            if y_dev < y_model: low += 1
            else: high += 1
            if len(ex) < 3: ex.append((x, y_dev, y_model))
    print(f"[3] {name}: division exact={n_ok} differ={n_bad} (low={low} high={high}) {ex if ex else ''}")

# ---- 4. conversion rounding mode over input sets ------------------------------
for name in sorted(counts):
    b = loadb(name)
    if b is None or name == "fam": continue
    xs = xset(name)
    n_rne = n_tz = n_both = n_neither = 0; ex = []
    for i, x in enumerate(xs):
        cx = f16at(b, 32768 + 2*i)           # convx = f16(x) stored as f16
        rne, rtz = f16(x), sm.cast_f16(x, True)
        mr, mt = f16bits(cx) == f16bits(rne), f16bits(cx) == f16bits(rtz)
        if mr and mt: n_both += 1
        elif mr: n_rne += 1
        elif mt: n_tz += 1
        else:
            n_neither += 1
            if len(ex) < 3: ex.append((x, cx, rne, rtz))
    print(f"[4] {name}: convx RNE={n_rne} TRUNC={n_tz} BOTH={n_both} NEITHER={n_neither} {ex if ex else ''}")

# ---- 6. device OpExtInst Exp2 vs Python f32(2^x) ------------------------------
# The FA shader's Pf path uses OpExtInst Exp2 (GLSL.std.450). If the device's
# exp2 differs from Python's correctly-rounded f32(2^x), the shader's Pf values
# differ -> Lf differs -> the divided value differs. This is the one instruction
# in the pipeline never directly measured before.
# O-buffer member 2 (f32, byte offset 49152 = word 12288): e2[idx] = Exp2(x)
for name in sorted(counts):
    b = loadb(name)
    if b is None: continue
    xs = xset(name)
    n_exact = n_diff = n_ovf = 0; low = high = 0; ulps = []; ex = []
    for i, x in enumerate(xs):
        e_dev = f32at(b, 49152 + 4*i)       # member 2 word idx
        try:
            e_py  = sm.exp2f32(x)             # Python f32(2^x)
        except OverflowError:
            n_ovf += 1                         # 2^x beyond f32 range on both sides
            continue
        if bits(e_dev) == bits(e_py): n_exact += 1
        else:
            n_diff += 1
            if e_dev < e_py: low += 1
            else: high += 1
            # relative ulp distance in f32
            if e_py != 0:
                ulps.append(abs(bits(e_dev) - bits(e_py)))
            if len(ex) < 3: ex.append((x, e_dev, e_py))
    if n_diff > 0:
        print(f"[6] {name}: exp2 exact={n_exact} differ={n_diff} (low={low} high={high}) "
              f"overflow_skipped={n_ovf} max_ulp_dist={max(ulps) if ulps else 0} ex={ex}")
    else:
        print(f"[6] {name}: exp2 exact={n_exact} differ=0 overflow_skipped={n_ovf}  (device exp2 == Python f32(2^x))")

PY

# ---- cross-Mesa comparison (if the other Mesa's workdir exists) --------------
OTHER="23"; [ "$MESA" = "23" ] && OTHER="25"
OWORK="/tmp/opencode/b2-mech-mesa$OTHER"
if [ -d "$OWORK/out" ]; then
  python3 - "$WORK" "$OWORK" <<'PY'
import pathlib, sys
a, b = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
same = diff = onlya = 0
for f in sorted((a / "out").glob("*.bin")):
    g = b / "out" / f.name
    if not g.exists(): onlya += 1; continue
    if f.read_bytes() == g.read_bytes(): same += 1
    else: diff += 1
print(f"[5] cross-Mesa ({a.parent.name} vs {b.parent.name}): identical={same} differ={diff} only-in-a={onlya}")
PY
fi
