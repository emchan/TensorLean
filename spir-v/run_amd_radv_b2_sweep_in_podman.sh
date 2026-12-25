#!/usr/bin/env bash
set -euo pipefail
# AMD Radeon 780M (RADV) B2 root-cause sweep: Lf values whose exact
# f32(1/L) sits just above a f16 midpoint, so RNE and the observed
# RTZ-like conversion disagree.  Fixes each fixture (two scores [0,-d] with
# the scalar path's 31 zero-score slots) and compares device output against
# the RNE and RTZ model.
#
# MESA=23 uses the pinned Mesa 23.2.1 bugs-reproduced image.
# MESA=25 uses an ubuntu:24.04 container with the host Vulkan ICD/libs.
# Env: MESA, WORK, GGML_PROBE_GCC (default gcc), KIT (default kit).
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KIT="${KIT:-$ROOT/spir-v/bugs-reproduced/kit}"
MESA="${MESA:-23}"
WORK="${WORK:-/tmp/opencode/amd-b2-sweep}"
IMAGE23="${IMAGE23:-bugs-reproduced}"
IMAGE25="${IMAGE25:-docker.io/library/ubuntu:24.04}"
ICD_DIR="${ICD_DIR:-/usr/share/vulkan/icd.d}"

case "$MESA" in
  23|25) ;;
  *) echo "unsupported MESA=$MESA (use 23 or 25)" >&2; exit 2 ;;
esac

rm -rf "$WORK"
mkdir -p "$WORK/out"
cp -r "$KIT" "$WORK/kit"
gcc -O2 -o "$WORK/probe" "$KIT/vulkan_fa_probe.c" -lvulkan

python3 - "$KIT" "$WORK" <<'PY'
import contextlib
import io
import json
import pathlib
import struct
import sys

kit = pathlib.Path(sys.argv[1])
work = pathlib.Path(sys.argv[2])
sys.path.insert(0, str(kit))
import shader_model as sm
import mkfixtures as mf

C = sm.C
Pf0 = sm.f16(sm.exp2f32(sm.f32(-C)))
base = sm.f32(31 * Pf0)

# Collect distinct L values for which the exact f32(1/L) is above a f16
# midpoint (so RNE and the observed RTZ-like model disagree).
cands = []
seen = set()
for hb in range(0x0000, 0x4C00):
    d = struct.unpack("<e", struct.pack("<H", hb))[0]
    if not (0 < d < 20):
        continue
    p1 = sm.f16(sm.exp2f32(sm.f32(sm.f32(-d) - C)))
    if p1 == 0.0:
        continue
    L = sm.f32(base + p1)
    if L in seen:
        continue
    seen.add(L)
    r = sm.f32(1.0 / L)
    rne = sm.f16(r)
    rtz = sm.cast_f16(r, True)
    if rne == rtz:
        continue
    mid = (rne + rtz) / 2.0
    rel = (r - mid) / mid
    cands.append({"d": d, "L": L, "rel": abs(rel), "rel_dir": 1 if rne > rtz else -1})

cands.sort(key=lambda c: c["rel"])
picked = []
used = set()

def add(c):
    key = round(c["d"], 6)
    if key in used:
        return
    used.add(key)
    picked.append(c)

if any(abs(c["d"] - 2.0) < 1e-9 for c in cands):
    add(min((c for c in cands if abs(c["d"] - 2.0) < 1e-9), key=lambda c: c["rel"]))
for c in cands[:5]:
    add(c)
if len(cands) > 5:
    lo, hi = cands[5]["rel"], cands[-1]["rel"]
    for i in range(24):
        target = lo * (hi / lo) ** (i / 23.0)
        c = min((c for c in cands if c["rel"] >= target), key=lambda c: abs(c["rel"] - target), default=None)
        if c:
            add(c)
for c in cands[-4:]:
    add(c)
picked.sort(key=lambda c: -c["rel"])

fxroot = work / "fx"
man = []
for i, c in enumerate(picked):
    name = f"r{i:02d}_d{c['d']:.6g}_rel{c['rel']:.2e}".replace("+", "")
    tmp = work / f"tmp{i}"
    with contextlib.redirect_stdout(io.StringIO()):
        mf.write_fixture(tmp, name, [0, -c["d"]], [8, 0], mf.SPEC_INTEL)
    d = fxroot / name
    d.mkdir(parents=True)
    for f in ("push.bin", "spec.txt", "q.bin", "k.bin", "v.bin"):
        (d / f).write_bytes((tmp / name / f).read_bytes())
    sc, va = [0, -c["d"]], [8, 0]
    model_rne = sm.shader_model(sc, va, False)
    model_rtz = sm.shader_model(sc, va, True)
    man.append({
        "name": name,
        "d": c["d"],
        "L": c["L"],
        "rel": c["rel"],
        "model_rne_bits": sm.bits(model_rne),
        "model_rtz_bits": sm.bits(model_rtz),
    })
(work / "manifest.json").write_text(json.dumps(man, indent=2))
(work / "names.txt").write_text("".join(f"{m['name']}\n" for m in man))
PY

cat > "$WORK/run.sh" <<'EOS'
#!/usr/bin/env bash
set -u
cd /work
while IFS= read -r name; do
  ./probe --device AMD --spv kit/flash_attn.spv \
    --spec "fx/$name/spec.txt" --push "fx/$name/push.bin" \
    --q "fx/$name/q.bin" --k "fx/$name/k.bin" --v "fx/$name/v.bin" \
    --dispatch 1 1 1 --out "out/$name.bin" > "out/$name.log" 2>&1
done < names.txt
EOS

cat > "$WORK/analyze.py" <<'PY'
import json, pathlib, struct, sys
work = pathlib.Path(sys.argv[1])
man = json.loads((work / "manifest.json").read_text())
n_rne = n_rtz = 0
total = 0
anomalies = []
rows = []
for m in man:
    out = work / "out" / (m["name"] + ".bin")
    if not out.exists():
        anomalies.append((m["name"], "missing output"))
        continue
    dev = struct.unpack("<f", out.read_bytes()[:4])[0]
    dev_bits = struct.unpack("<I", struct.pack("<f", dev))[0]
    total += 1
    m_rne = dev_bits == m["model_rne_bits"]
    m_rtz = dev_bits == m["model_rtz_bits"]
    n_rne += m_rne
    n_rtz += m_rtz
    if not m_rne and not m_rtz:
        anomalies.append((m["name"], f"dev=0x{dev_bits:08x} rne=0x{m['model_rne_bits']:08x} rtz=0x{m['model_rtz_bits']:08x}"))
    rows.append((m["rel"], "RNE" if m_rne else ("RTZ" if m_rtz else "NEITHER"), dev_bits))
for rel, tag, db in sorted(rows, reverse=True):
    print(f"rel={rel:.3e} dev=0x{db:08x} {tag}")
print(f"\nmodel(RNE) matches {n_rne}/{total}; model(RTZ) matches {n_rtz}/{total}")
if anomalies:
    print("ANOMALIES:")
    for a in anomalies:
        print("  " + ", ".join(map(str, a)))
PY

if [ "$MESA" = "23" ]; then
  podman run --rm --device /dev/dri -v "$WORK:/work:Z" "$IMAGE23" bash /work/run.sh
elif [ "$MESA" = "25" ]; then
  podman run --rm --device /dev/dri -v "$WORK:/work:Z" \
    -v "$ICD_DIR:/usr/share/vulkan/icd.d:ro" \
    -v /usr/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:ro \
    -v /usr/lib64:/usr/lib64:ro \
    -v /lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:ro \
    "$IMAGE25" bash /work/run.sh
else
  echo "unsupported MESA=$MESA" >&2
  exit 2
fi

echo "== analysis (Mesa $MESA) =="
python3 "$WORK/analyze.py" "$WORK"
