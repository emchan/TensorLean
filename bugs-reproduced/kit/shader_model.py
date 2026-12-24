#!/usr/bin/env python3
"""Bit-faithful Python model of ggml's emitted Vulkan flash-attention scalar
path (flash_attn.comp, f32acc variant), plus device-vs-model comparison.

Reproduces the emitted SPIR-V semantics exactly:
  * 32 KV slots (idx = c*cols_per_iter + col_tid, cols_per_iter = WorkGroupSize/
    D_split/row_split = 16, col_tid 0..15), dense fa_kv_index (KV_bounds_check
    off -> all slots active; K/V byte = idx*16),
  * M = max(score) + FATTN_KQ_MAX_OFFSET*LOG2E (f32), Pf = f16(exp2_f32(s - M)),
  * Lf f32 accumulation; Of is FLOAT_TYPEV4 = f16 (fma in f16),
  * normalize: Lfrcp = f32(1/Lf); half(Lfrcp) [OpFConvert]; Of *= half(Lfrcp)
    [OpVectorTimesScalar]; clamp +-65504; store widened to f32.

Device dumps: spir-v/live/out/*.bin (first word = O[row0][dim0]).

Findings reproduced by this file:
  * every device output lies exactly on the f16 grid (f32acc path stores
    f16-quantized values), and
  * the model matches the device bit-exactly on all rows EXCEPT the
    [0,-2]-score rows (neg, negswap, negv21), where the device behaves as if
    the f32->f16 conversion of Lfrcp truncated (RTZ) although IEEE/Vulkan
    require round-to-nearest-even, while ndisc*/disc* rows (including
    near-boundary positions .905, .99) confirm RNE elsewhere on the same
    instruction, on both GPUs.
"""
import struct, math, pathlib

def f32(x): return struct.unpack('<f', struct.pack('<f', x))[0]
def f16(x):
    try: return struct.unpack('<e', struct.pack('<e', x))[0]
    except OverflowError: return math.copysign(math.inf, x)
def exp2f32(x):
    if x < -150: return 0.0
    if x > 128: return math.inf
    return f32(2.0 ** x)

C = f32(2.99979591)          # FATTN_KQ_MAX_OFFSET * LOG2E (pins model to16/17 rows)

def cast_f16(L, rtz):
    """f32 -> f16 conversion of Lfrcp; rtz selects the anomalous behavior."""
    if L == 0: return 0.0
    if rtz:
        e = math.floor(math.log2(abs(L))); step = 2.0 ** (e - 10)
        return math.trunc(L / step) * step
    return f16(L)

def shader_model(scores, values, rtz=False):
    s = [0.0]*32; v = [0.0]*32
    for k, sc in enumerate(scores): s[0 if k == 0 else 16] = f32(float(sc))
    for k, vv in enumerate(values): v[0 if k == 0 else 16] = f16(vv)
    M = f32(max(s) + C)
    Pf = []; l = 0.0
    for i in range(32):
        p = f16(exp2f32(f32(s[i] - M))); Pf.append(p); l = f32(l + p)
    Of = 0.0
    for i in range(32):
        Of = f16(f16(Pf[i]) * f16(v[i]) + Of)
    if l == 0: return 0.0
    L = f32(f32(1.0) / l)
    return float(f16(f16(Of) * f16(cast_f16(L, rtz))))

def ref64(scores, values):
    s = [0.0]*32; v = [0.0]*32
    for k, sc in enumerate(scores): s[0 if k == 0 else 16] = float(sc)
    for k, vv in enumerate(values): v[0 if k == 0 else 16] = float(vv)
    m = max(s); w = [2.0**(x - m) for x in s]
    return sum(a*b for a, b in zip(w, v)) / sum(w)

def bits(x): return struct.unpack('<I', struct.pack('<f', x))[0]
def dev(path): return struct.unpack('<f', pathlib.Path(path).read_bytes()[:4])[0]

ROWS = {
 'canon': ((2,0),(3,1)), 'row2': ((5,-3),(2,4)), 'eq': ((4,4),(3,1)),
 'neg':   ((0,-2),(3,1)), 'big': ((10,0),(3,1)),
 'frac':  ((2,0),(1/3,1/7)), 'huge': ((6550,0),(3,1)), 'tiny': ((0,-145),(3,1)),
 'p1': ((2,0),(1,0)), 'p2': ((2,0),(0,1)), 'p3': ((0,0),(1,0)),
 'p4': ((2,0),(1,1)), 'p5': ((2,),(1,)),
 'disc1': ((0,1),(1,1)), 'disc2': ((0,1),(2,3)), 'disc3': ((5,2),(1,4)),
 'disc4': ((3,0),(4,4)),
 'ndisc1': ((-4,0),(1,1)), 'ndisc2': ((-4,0),(1,2)), 'ndisc3': ((-4,0),(1,3)),
 'negswap': ((0,-2),(1,3)), 'negv21': ((0,-2),(2,1)),
}
OUT = pathlib.Path(__file__).parent / 'out'

def find_dev(name):
    for pat in (f'Intel__intel__{name}.bin', f'd__{name}__Intel.bin',
                f'd__{name}__RTX.bin', f's__intel__{name}__Intel.bin'):
        p = OUT / pat
        if p.exists(): return dev(p)
    return None

def ulp_dist(a, b):
    ia, ib = bits(a), bits(b)
    return abs(ia - ib) if a*b >= 0 else None

if __name__ == '__main__':
    print(f"{'row':8s} {'device':>16s} {'model(RNE)':>16s} {'==dev':>6s} {'model(RTZ)':>16s} {'f64-correct':>14s} {'dev err(f32 ulps)':>18s}")
    n_rne = n_rtz = 0; total = 0
    for name, (sc, va) in ROWS.items():
        d = find_dev(name)
        if d is None:
            print(f"{name:8s} (no device dump)"); continue
        rne = shader_model(sc, va, False); rtz = shader_model(sc, va, True)
        ref = ref64(sc, va)
        m_rne = bits(d) == bits(rne); m_rtz = bits(d) == bits(rtz)
        n_rne += m_rne; n_rtz += m_rtz; total += 1
        u = ulp_dist(d, ref)
        verdict = "RNE" if m_rne and not m_rtz else ("RTZ" if m_rtz and not m_rne else ("BOTH" if m_rne else "NEITHER"))
        print(f"{name:8s} {d:16.9g} {rne:16.9g} {verdict:>6s} {rtz:16.9g} {ref:14.10g} {str(u):>18s}")
    print(f"\nmodel(RNE) matches {n_rne}/{total};  model(RTZ) matches {n_rtz}/{total}")
    off = []
    for f in OUT.glob('*.bin'):
        b = f.read_bytes()[:1024]
        for i in range(0, 1024, 4):
            w = struct.unpack('<f', b[i:i+4])[0]
            if w == 0.0: continue
            if bits(w) == 0xDEADBEEF: continue          # our test canary, not shader output
            if (bits(w) & 0x1FFF) != 0: off.append((f.name, i // 4, w))
    print("f16-grid check (all nonzero shader cells, canary excluded):",
          f"ALL ON GRID ({sum(1 for f in OUT.glob('*.bin') for _ in [0])} dumps)" if not off else f"OFF-GRID: {off[:5]}")
