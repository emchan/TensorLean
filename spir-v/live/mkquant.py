#!/usr/bin/env python3
"""8-bit (Q8_0) KV-cache fixtures for the live bug hunt.

Verified addressing model (flash_attn.comp / flash_attn_dequant.glsl):
  * dense fa_kv_index (Flags=0, bounds check off): kcol = lin = c*16 + col_tid
    in [0, 32)  -- all 32 KV columns visited (model + live runs agree),
  * slot' = d*D_split + d_tid in [0, HSK/D_split = 16)   (HSK=64, D_split=8),
  * F16 read:  data_kv4[kcol*nb11/4 + slot'] with fixture nb11 = 8
               -> byte = 16*kcol + 8*slot'   (the byte grid ALIASES kcol and
               slot': one cell is read at up to 8 (kcol,slot') positions),
  * Q8_0 read: coord = kcol*nb11*BLOCK_SIZE_K + 4*slot'  (BLOCK_SIZE_K = 32)
               -> ib = kcol*nb11 + slot'//8, iqs = 4*(slot'%8),
               -> elements iqs..iqs+3 = d * qs[iqs..iqs+3]  (FA_DEQUANT4_Q8_0,
                  f16 arithmetic; qs is int8 per element),
  * ggml-faithful nb11 = row_bytes/34 = ((64/32)*34)/34 = 2  ->
               ib = 2*kcol + slot'//8.  With slot' < 16 the map
               (kcol,slot') -> (ib,iqs) is injective: no block aliasing.

Fixture encoding (bit-exact equivalence with the F16 path):
  * every F16-nonzero cell (F16 bytes 0 and 256 -> (kcol,slot') = (0,0) and
    (kcol, 32-2*kcol) for kcol in 9..16) is placed in its own Q8 block:
    block d = f16(D), qs[iqs] = Q  (decoded value = D*Q, exact for Q=1),
  * qs[iqs+1..iqs+3] stay 0 so the decoded v4 = (T,0,0,0), matching the F16
    v4half window exactly (value in the first f16 only),
  * empty blocks stay zero -> decode 0, matching the F16 zeros.

Spec: FaTypeK/V = 8 (GGML_TYPE_Q8_0), FaBlockBytesK/V = 34.  Both intel and
nvidia_scalar spec files are emitted per fixture (Br/SubGroup/SHMEM_STAGING
differ; the quant fields are patched on top).

qmult row: K score_1 encoded as d = f16(1/3), qs = 3, so the device dequant
multiply f16(f16(1/3) * 3) lands EXACTLY on an f16 halfway point:
  RNE -> 1.0,  RTZ -> 0.99951171875.  Discriminates rounding of the Q8 decode.
"""
import struct, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent
FIX = ROOT / 'fixtures'
OUT = FIX / 'quant'

# push field indices (vk_flash_attn_push_constants order)
NB11, NB21, KV_FIELD, N_FIELD, NE1_FIELD = 17, 20, 1, 0, 2
SPEC_IDS = {'FaTypeK': 12, 'FaTypeV': 13, 'FaBlockBytesK': 14, 'FaBlockBytesV': 15}
SPCS = ('intel', 'nvidia_scalar')

# rows: name -> (K byte targets {byte: (D, qs)}, V byte targets {byte: value})
#   normal rows: D = f16(score), qs = 1  -> decode = score (exact)
def knorm(s0, s1):  return {0: (f16v(s0), 1), 256: (f16v(s1), 1)}
def vnorm(v0, v1):  return {0: (f16v(v0), 1), 256: (f16v(v1), 1)}

def f16v(x):
    try: return struct.unpack('<e', struct.pack('<e', float(x)))[0]
    except OverflowError: return float('inf')

DEC_RNE = f16v(f16v(1/3) * 3)      # 1.0 (ties-to-even at the halfway point)
DEC_RTZ = 0.99951171875            # what RTZ would produce (printed for contrast)
# V-side dequant probe: d = 33/64 (f16-exact), qs = 63 -> product 32.484375 is
# EXACTLY halfway between f16 32.46875 (mantissa odd) and 32.5 (even):
#   RNE -> 32.5,  RTZ -> 32.46875.  Unlike the K-side probe this difference
#   survives into O (P*V multiply + f16 output), discriminating the rounding
#   of FA_DEQUANT4_Q8_0's d*qs multiply.
VMID = 33 / 64

ROWS = {
    'canon': (knorm(2, 0),  vnorm(3, 1)),
    'row2':  (knorm(5, -3), vnorm(2, 4)),
    'frac':  (knorm(2, 0),  vnorm(1/3, 1/7)),
    'neg':   (knorm(0, -2), vnorm(3, 1)),
    # dequant-multiply rounding probes: qs = 3 at the halfway point (K side;
    # absorbed by the f16 exp2 of the softmax -- kept as a negative control),
    # and qs = 63 at a halfway point on the V side (observable in O).
    'qmult': ({0: (f16v(2), 1), 256: (f16v(1/3), 3)}, vnorm(3, 1)),
    'vmult': (knorm(2, 0), {0: (f16v(3), 1), 256: (f16v(VMID), 63)}),
}

def f16(x): return struct.pack('<e', float(x))

def cells_for_byte(B):
    """All (kcol, slot') whose F16 read lands on byte B (slot'<16, kcol<32)."""
    out = []
    for slot in range(16):
        if (B - 8 * slot) % 16 == 0:
            kcol = (B - 8 * slot) // 16
            if 0 <= kcol < 32:
                out.append((kcol, slot))
    return out

def place_q8(buf, targets, what):
    """targets: {f16-byte: (D, qs)} -> Q8 blocks (nb = 2, 34-byte blocks)."""
    for B, (D, Q) in targets.items():
        if D == 0.0 and Q == 0:
            continue
        for (kcol, slot) in cells_for_byte(B):
            ib = 2 * kcol + slot // 8
            e = 4 * (slot % 8)
            off = ib * 34
            assert bytes(buf[off:off+2]) in (b'\x00\x00', f16(D)), \
                f"{what}: block {ib} d-conflict"
            assert buf[off+2+e] in (0, Q), f"{what}: elem ({ib},{e}) conflict"
            buf[off:off+2] = f16(D)
            buf[off+2+e] = Q

def place_f16(buf, targets):
    for B, val in targets.items():
        if val == 0.0:
            continue
        buf[B:B+2] = f16(val)

def read_spec(path):
    spec = {}
    for line in path.read_text().splitlines():
        i, v = line.split(); spec[int(i)] = int(v)
    return spec

def patch_spec(spec, kq, vq):
    spec[SPEC_IDS['FaTypeK']] = 8 if kq else 1
    spec[SPEC_IDS['FaTypeV']] = 8 if vq else 1
    spec[SPEC_IDS['FaBlockBytesK']] = 34 if kq else 2
    spec[SPEC_IDS['FaBlockBytesV']] = 34 if vq else 2
    return spec

def write_variant(d, push_base, spec_base, k_targets, v_targets, kq, vq, q_bin):
    d.mkdir(parents=True, exist_ok=True)
    push = bytearray(push_base.read_bytes())
    push[NB11*4:NB11*4+4] = struct.pack('<I', 2 if kq else 8)
    push[NB21*4:NB21*4+4] = struct.pack('<I', 2 if vq else 8)
    (d / 'push.bin').write_bytes(bytes(push))
    for spc in SPCS:
        spec = patch_spec(read_spec(spec_base[spc]), kq, vq)
        (d / f'spec_{spc}.txt').write_text(
            ''.join(f'{i} {v}\n' for i, v in sorted(spec.items())))
    (d / 'q.bin').write_bytes(q_bin)
    k = bytearray(4096); v = bytearray(4096)
    if kq: place_q8(k, k_targets, f'{d.name}/K')
    else:  place_f16(k, {B: D * Q for B, (D, Q) in k_targets.items()})
    if vq: place_q8(v, v_targets, f'{d.name}/V')
    else:  place_f16(v, {B: D * Q for B, (D, Q) in v_targets.items()})
    (d / 'k.bin').write_bytes(bytes(k))
    (d / 'v.bin').write_bytes(bytes(v))

def main():
    push_base = FIX / 'intel/canon/push.bin'
    q_bin = (FIX / 'intel/canon/q.bin').read_bytes()
    spec_base = {spc: FIX / spc / 'canon' / 'spec.txt' for spc in SPCS}

    for row, (kt, vt) in ROWS.items():
        for kv in ('k8v16', 'k16v8', 'k8v8'):
            kq, vq = kv.startswith('k8'), kv.endswith('v8')
            if row == 'qmult' and not (kq and vq):
                continue                      # rounding probe only needs K side
            write_variant(OUT / row / kv, push_base, spec_base, kt, vt, kq, vq, q_bin)
            print(f'{row}/{kv}: K={"Q8_0" if kq else "F16"} V={"Q8_0" if vq else "F16"}')

    # Q8 + irregular shapes (canon scores/values, shape pushes)
    kt, vt = ROWS['canon']
    for name in ('n5', 'kv31', 'kv33'):
        sp = FIX / 'shapes' / name / 'push.bin'
        if not sp.exists():
            continue
        write_variant(OUT / 'shapes' / name, sp, spec_base, kt, vt, True, True, q_bin)
        print(f'shapes/{name}/k8v8: Q8 K+V (shape push)')

    print(f'qmult decode probe: f16(1/3)*3 -> RNE={DEC_RNE}  RTZ={DEC_RTZ}')
    print('quant fixtures under', OUT)

if __name__ == '__main__':
    main()
