#!/usr/bin/env bash
set -euo pipefail
# B2 discriminating test (FINDINGS §8.15 open residue): "sweep Lf itself around
# f16 midpoints" — decide whether the device's effective reciprocal of Lf is
# perturbed MULTIPLICATIVELY (~2^-13 relative, flat threshold in rel across f16
# binades) or ADDITIVELY (half-ulp, binade-dependent threshold in rel).
#
# Why the existing positive-d sweep cannot answer this: its family (scores
# [0,-d], d>0) is structurally pinned to ONE f16 binade of r=1/Lf — every d>0
# gives p1 = f16(exp2f32(-d-C)) <= 0.125, hence Lf <= 4 and r >= 0.25 (all 33
# §8.13 rows sit in binade e=-2). The mirror family used here — scores [0,+d'],
# d'>0 — inverts M = max(score)+C, so the 31 zero-score terms become
# term(d') = f16(exp2f32(-d'-C)) which falls 0.125 -> 0 as d' grows:
#   Lf = 31*term + 0.125  sweeps [0.125, 4]  =>  r = 1/Lf sweeps [0.25, 8]
# crossing f16 binades e = -2, -1, 0, 1, 2. Predictions:
#   multiplicative perturbation delta: threshold at rel ~ delta, FLAT in all bins
#   additive half-ulp perturbation:    threshold at rel ~ 2^-11/m (m = position
#                                      in binade), i.e. binade-dependent
#   Lf-side mechanism (f16 accumulation etc.): structure tracks term/Lf values
#
# Env: DEVICE (name substring; default AMD), MESA=25 (host, default) | 23
#      (pinned bugs-reproduced container), WORK (scratch), FORCE=1 skips gate.
DEVICE="${DEVICE:-AMD}"
MESA="${MESA:-25}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KIT="${ROOT}/spir-v/bugs-reproduced/kit"
WORK="${WORK:-/tmp/opencode/b2-ld-sweep-mesa$MESA}"
FORCE="${FORCE:-0}"
IMAGE23="${IMAGE23:-localhost/bugs-reproduced:latest}"

case "$MESA" in 23|25) ;; *) echo "unsupported MESA=$MESA" >&2; exit 2 ;; esac

BUSY="$(cat /sys/class/drm/card*/device/gpu_busy_percent 2>/dev/null | head -1 || true)"
if [ "$FORCE" != "1" ] && [ -n "$BUSY" ] && [ "$BUSY" -gt 10 ]; then
  echo "GPU busy (${BUSY}%); wait for idle or set FORCE=1" >&2
  exit 3
fi

rm -rf "$WORK"
mkdir -p "$WORK/out"
gcc -O2 -o "$WORK/probe" "$KIT/vulkan_fa_probe.c" -lvulkan
cp "$KIT/flash_attn.spv" "$WORK/flash_attn.spv"

# --- fixtures: negative-d family, log-spaced in rel per binade ----------------
python3 - "$KIT" "$WORK" <<'PY'
import contextlib, io, json, pathlib, struct, sys
kit = pathlib.Path(sys.argv[1]); work = pathlib.Path(sys.argv[2])
sys.path.insert(0, str(kit))
import shader_model as sm
import mkfixtures as mf

C = sm.C
# candidate generation: d' over f16 bit patterns, 0 < d' < 64 (term -> 0 by ~21)
cands, seen = [], set()
for hb in range(0x0001, 0x4C00):
    dp = struct.unpack("<e", struct.pack("<H", hb))[0]
    if not (0 < dp < 64):
        continue
    term = sm.f16(sm.exp2f32(sm.f32(sm.f32(-dp) - C)))
    L = sm.f32(sm.f32(31.0 * term) + 0.125)   # 31 zero-score slots + slot16 Pf0
    if L in seen:
        continue
    seen.add(L)
    r = sm.f32(1.0 / L)
    rne, rtz = sm.f16(r), sm.cast_f16(r, True)
    if rne == rtz:
        continue
    import math
    e = math.floor(math.log2(r))
    mid = (rne + rtz) / 2.0
    rel = (r - mid) / mid
    cands.append({"dp": dp, "L": L, "r": r, "rel": rel, "e": e})

# selection: per binade, 8 rows log-spaced in rel over [2^-16, 2^-10]
import math
picked = []
for e in (-2, -1, 0, 1, 2):
    pool = sorted((c for c in cands if c["e"] == e), key=lambda c: c["rel"])
    if not pool:
        continue
    lo, hi = 2.0**-16, 2.0**-10
    for i in range(8):
        target = lo * (hi / lo) ** (i / 7.0)
        c = min(pool, key=lambda c: abs(c["rel"] - target))
        if c not in picked:
            picked.append(c)
picked.sort(key=lambda c: (-c["e"], -c["rel"]))

fxroot = work / "fx"
man = []
for i, c in enumerate(picked):
    name = f"L{i:02d}_e{c['e']:+d}_d{c['dp']:.6g}_rel{c['rel']:.2e}".replace("+", "").replace("-", "m").replace(".", "p")
    tmp = work / f"tmp{i}"
    with contextlib.redirect_stdout(io.StringIO()):
        mf.write_fixture(tmp, name, [0, c["dp"]], [8, 0], mf.SPEC_INTEL)
    d = fxroot / name
    d.mkdir(parents=True, exist_ok=True)
    for f in ("push.bin", "spec.txt", "q.bin", "k.bin", "v.bin"):
        (d / f).write_bytes((tmp / name / f).read_bytes())
    rne = sm.shader_model([0, c["dp"]], [8, 0], False)
    rtz = sm.shader_model([0, c["dp"]], [8, 0], True)
    man.append({"name": name, "dp": c["dp"], "L": c["L"], "r": c["r"],
                "rel": c["rel"], "e": c["e"],
                "model_rne_bits": sm.bits(rne), "model_rtz_bits": sm.bits(rtz)})
(work / "manifest.json").write_text(json.dumps(man, indent=2))
(work / "names.txt").write_text("".join(f"{m['name']}\n" for m in man))
from collections import Counter
print(f"generated {len(picked)} fixtures; per binade: {dict(sorted(Counter(m['e'] for m in man).items()))}")
PY

# --- run -------------------------------------------------------------------
cat > "$WORK/run.sh" <<'EOS'
#!/usr/bin/env bash
set -u
cd "$(dirname "$0")"
while IFS= read -r name; do
  ./probe --device "$DEVICE" --spv flash_attn.spv \
    --spec "fx/$name/spec.txt" --push "fx/$name/push.bin" \
    --q "fx/$name/q.bin" --k "fx/$name/k.bin" --v "fx/$name/v.bin" \
    --dispatch 1 1 1 --out "out/$name.bin" > "out/$name.log" 2>&1
  echo -e "$name\t$?" >> runs.tsv
done < names.txt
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
python3 - "$WORK" <<'PY'
import json, pathlib, struct, sys
work = pathlib.Path(sys.argv[1])
man = {m["name"]: m for m in json.loads((work / "manifest.json").read_text())}
rows = []
for line in (work / "runs.tsv").read_text().splitlines():
    name, rc = line.split("\t")
    rc = int(rc)
    f = work / "out" / (name + ".bin")
    b = struct.unpack("<I", f.read_bytes()[:4])[0] if f.exists() and rc == 0 else None
    m = man[name]
    cls = "?" if b is None else ("RNE" if b == m["model_rne_bits"] else
          ("TRUNC" if b == m["model_rtz_bits"] else
           ("BOTH" if m["model_rne_bits"] == m["model_rtz_bits"] else "NEITHER")))
    rows.append((m["e"], m["rel"], m["dp"], m["L"], cls, b))
rows.sort(key=lambda t: (-t[0], -t[1]))
print("%3s %10s %10s %10s %7s" % ("e", "rel", "d'", "L", "cls"))
for e, rel, dp, L, cls, b in rows:
    print(f"{e:3d} {rel:10.3e} {dp:10.6g} {L:10.6g} {cls:>7s}")
from collections import Counter
print("\ncounts per binade:", dict(sorted(Counter((t[0], t[4]) for t in rows).items())))
# threshold estimate per binade: max rel seen TRUNC vs min rel seen RNE
for e in (-2, -1, 0, 1, 2):
    tr = [t[1] for t in rows if t[0] == e and t[4] == "TRUNC"]
    rn = [t[1] for t in rows if t[0] == e and t[4] == "RNE"]
    if tr and rn:
        print(f"binade e={e:2d}: TRUNC rel <= {max(tr):.3e}  <  RNE rel >= {min(rn):.3e}"
              f"   (gap contains 2^-13={2.0**-13:.3e}: {max(tr) <= 2.0**-13 <= min(rn)})")
    else:
        print(f"binade e={e:2d}: TRUNC={len(tr)} RNE={len(rn)} rows")
PY
