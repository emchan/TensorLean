#!/usr/bin/env bash
set -euo pipefail
# B2 threshold sweep on an arbitrary Vulkan device — generalizes
# run_amd_radv_b2_sweep_in_podman.sh (Ellick Chan, 40f4e27) to any GPU visible
# on this host.  Fixture generation is copied verbatim from that script so the
# fixture set is identical across devices (deterministic Python over the same
# kit shader_model/mkfixtures).
#
# Method (same as the RADV sweep, FINDINGS §8.13): each fixture pins scores
# [0,-d], values [8,0] so Of = Pf0*8 = 1.0 exactly and the stored output IS
# the device's Lfrcp; `rel` is the relative distance of the exact f32(1/L)
# from the midpoint between the model's RNE and RTZ-like predictions
# (mid = (rne+rtz)/2), so the two models disagree exactly on rows with small
# rel.  The RADV sweep found one sharp
# threshold: rel >= 1.50e-4 -> RNE, rel <= 1.19e-4 -> truncation-like, with
# 2^-13 = 1.2207e-4 inside the gap.  This script answers the register's open
# B2 question: do Intel Mesa (ANV) and NVIDIA (proprietary) share it?
#
# Env: DEVICE (name substring; default "Intel"), TAG (label; default $DEVICE),
#      WORK (scratch; default /tmp/opencode/b2-sweep-<device>)
# Runs the probe natively on the host (no container needed: libvulkan + ICDs
# are present and the probe enumerates all devices).

DEVICE="${DEVICE:-Intel}"
TAG="${TAG:-$DEVICE}"
WORK="${WORK:-/tmp/opencode/b2-sweep-$(echo "$DEVICE" | tr -cd '[:alnum:]')}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KIT="${KIT:-$ROOT/spir-v/bugs-reproduced/kit}"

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
        "name": name, "d": c["d"], "L": c["L"], "rel": c["rel"],
        "model_rne_bits": sm.bits(model_rne),
        "model_rtz_bits": sm.bits(model_rtz),
    })
(work / "manifest.json").write_text(json.dumps(man, indent=2))
(work / "names.txt").write_text("".join(f"{m['name']}\n" for m in man))
print(f"generated {len(picked)} fixtures under {fxroot}")
PY

cat > "$WORK/run.sh" <<EOS
#!/usr/bin/env bash
set -u
cd "$WORK"
while IFS= read -r name; do
  ./probe --device "$DEVICE" --spv kit/flash_attn.spv \\
    --spec "fx/\$name/spec.txt" --push "fx/\$name/push.bin" \\
    --q "fx/\$name/q.bin" --k "fx/\$name/k.bin" --v "fx/\$name/v.bin" \\
    --dispatch 1 1 1 --out "out/\$name.bin" > "out/\$name.log" 2>&1
done < names.txt
EOS
chmod +x "$WORK/run.sh"

cat > "$WORK/analyze.py" <<'PY'
import json, pathlib, struct, sys
work = pathlib.Path(sys.argv[1])
tag = sys.argv[2] if len(sys.argv) > 2 else work.name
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
    rows.append((m["rel"], "RNE" if m_rne else ("TRUNC" if m_rtz else "NEITHER"), dev_bits))
rows.sort(reverse=True)
for rel, t, db in rows:
    print(f"rel={rel:.3e} dev=0x{db:08x} {t}")
print(f"\n[{tag}] model(RNE) matches {n_rne}/{total}; model(TRUNC) matches {n_rtz}/{total}")
trunc = [r for r, t, _ in rows if t == "TRUNC"]
rne = [r for r, t, _ in rows if t == "RNE"]
if trunc and rne:
    gap = (max(trunc), min(rne))
    inside = gap[0] < 1.2207e-4 < gap[1]
    print(f"[{tag}] truncation/RNE boundary gap: rel in [{gap[0]:.3e}, {gap[1]:.3e}]; 2^-13=1.2207e-4 inside gap: {inside}")
if anomalies:
    print("ANOMALIES:")
    for a in anomalies:
        print("  " + ", ".join(map(str, a)))
PY

echo "== running $TAG sweep ($DEVICE) =="
"$WORK/run.sh"
echo "== analysis ($TAG) =="
python3 "$WORK/analyze.py" "$WORK" "$TAG" | tee "$WORK/analysis.txt"
