#!/usr/bin/env python3
"""Bit-faithful model of the emitted flash_attn_cm2.spv (FA_COOPMAT2 path).

Reads a fixture directory produced by mkcm2.py (push.bin / spec.txt /
q.bin / k.bin / v.bin / fixture.json) and computes the expected O buffer
cells, following flash_attn_cm2.comp + flash_attn_base.glsl exactly:

  init_indices:   start_j=0, end_j=CEIL_DIV(min(KV,split_kv),Bc)  (k_num=1,
                   KV_INTERLEAVE off), Clamp=0 => KV_bounds_check OFF
  Q load:         byte = q_offset + 4*((i*Br+r)*nb01 + d); OOB row -> 0
                   (clamp Constant); Q' = f16(scale * Q_f32)
  K load (T):     byte = k_offset + 2*((j*Bc+c)*nb11 + d)   (clamp Undefined)
  S = MulAdd(Qf16, K_T, 0)        (OpCooperativeMatrixMulAddKHR, result float:
                   internal precision is IMPLEMENTATION-DEPENDENT per Vulkan
                   spec -> hypothesis --sacc {f32,f16})
  rowmax = reduceRowMax(S); rowmax += FATTN_KQ_MAX_OFFSET = f32(3.0f*0.6931f)
  M = max(rowmax, Mold)  (Mold init = bits 0xFEFFFFFF)
  P32 = exp(S - M) (f32 OpExp); P_A = f16(P32)
  rowsum = MulAdd(P_A, One, 0)     (hypothesis --racc {f32,f16})
  L = eM*L + rowsum,  eM = exp(Mold - M)
  O (f16!): O *= f16(eMdiag); O = MulAdd(P_A, V, O)
                   (O_TYPE = FLOAT_TYPE = half; hypothesis --oacc
                    {hw: f16 product + f16 add per term (tensor-core-like),
                     dot32: f32 mul/add chain rounded once to f16})
                   --oorder {seq,tree,rev} reduction order,
                   --oround {ne,up} rounding at each f16 step.
                   CHARACTERIZATION (RTX 3060, see FINDINGS "LIVE cm2 campaign"):
                   no single IEEE-f16 reduction (order x rounding) reproduces
                   every cell; tree+ne = 10/41280 residual cells, tree+up = 9,
                   all residuals <=2 f16-ulp and confined to softmax-peak rows -
                   exactly the "implementation-dependent order and internal
                   precision" the Vulkan spec allows for
                   OpCooperativeMatrixMulAddKHR.  Defaults: tree+ne.
  Ldiag = 1/L (f32, 0 if L==0); O_D = f32(Ldiag) * f32(O); no clamp
                   (ACC_TYPE_MAX undefined in this variant - verified in spvasm)
  store:  f32 index = o_offset + (i*Br+r)*HSV*ne1 + iq2*HSV + d,
          dropped if i*Br+r >= ne2 or d >= HSV or iq2 >= ne1 (clamp Constant)

Usage:
  cm2_model.py <fixture-dir> [--sacc f32|f16] [--racc f32|f16]
                         [--oacc hw|dot32] [--oorder seq|tree]
  cm2_model.py <fixture-dir> --compare <dump.bin> [same flags]
"""
import struct, sys, json, math, pathlib

def f32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]

def f16(x):
    try:
        return struct.unpack("<e", struct.pack("<e", float(x)))[0]
    except OverflowError:
        return math.inf if x > 0 else -math.inf

def bits32(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]

OFF = f32(f32(0.6931) * f32(3.0))          # FATTN_KQ_MAX_OFFSET
M_INIT = struct.unpack("<f", struct.pack("<I", 0xFEFFFFFF))[0]   # NEG_FLT_MAX_OVER_2

FLOAT_FIELDS = {23, 24, 25, 27, 28}

def read_fixture(d):
    d = pathlib.Path(d)
    meta = json.loads((d / "fixture.json").read_text())
    push = struct.unpack("<32I", (d / "push.bin").read_bytes())
    p = list(push)
    for i in FLOAT_FIELDS:
        p[i] = struct.unpack("<f", struct.pack("<I", push[i]))[0]
    spec = {}
    for line in (d / "spec.txt").read_text().splitlines():
        a, b = line.split()
        spec[int(a)] = int(b)
    q = (d / "q.bin").read_bytes()
    k = (d / "k.bin").read_bytes()
    v = (d / "v.bin").read_bytes()
    return meta, p, spec, q, k, v

def rd_f32(buf, byte):
    if byte + 4 > len(buf):
        return 0.0
    return struct.unpack("<f", buf[byte:byte + 4])[0]

def rd_f16(buf, byte):
    if byte + 2 > len(buf):
        return 0.0
    return struct.unpack("<e", buf[byte:byte + 2])[0]

def rnd16(x, mode="ne"):
    """Round f32 x to f16: 'ne' = IEEE nearest-even, 'up' = toward +inf."""
    if mode == "ne":
        return f16(x)
    import struct as _s
    n = f16(x)
    if f32(n) == x:
        return n
    bk = _s.unpack("<H", _s.pack("<e", n))[0]
    if f32(n) > x:
        return n            # nearest already on the toward-+inf side
    # step one encoding toward +inf (bits +1 for x>=0, bits -1 for x<0)
    return _s.unpack("<e", _s.pack("<H", bk + (1 if x >= 0 else -1)))[0]

def add_f16(a, b, mode="ne"):
    return rnd16(f32(a + b), mode)

def mul_f16(a, b, mode="ne"):
    return rnd16(f32(a * b), mode)

def sum_seq16(vals, mode="ne"):
    s = 0.0
    for x in vals:
        s = add_f16(s, x, mode)
    return s

def sum_tree16(vals, mode="ne"):
    cur = list(vals)
    while len(cur) > 1:
        nxt = []
        for i in range(0, len(cur) - 1, 2):
            nxt.append(add_f16(cur[i], cur[i + 1], mode))
        if len(cur) % 2:
            nxt.append(cur[-1])
        cur = nxt
    return cur[0]

def simulate(p, spec, q, k, v, dispatch, sacc="f32", racc="f32",
             oacc="hw", oorder="tree", oround="ne"):
    N, KV = p[0], p[1]
    ne1, ne2, ne3 = p[2], p[3], p[4]
    neq2, nek2, nek3, nev2, nev3 = p[5], p[7], p[8], p[9], p[10]
    nb01, nb02, nb03 = p[14], p[15], p[16]
    nb11, nb12, nb13 = p[17], p[18], p[19]
    nb21, nb22, nb23 = p[20], p[21], p[22]
    scale, gqa, split_kv, k_num = p[23], p[29], p[30], p[31]
    Br, Bc, HSK, HSV = spec[1], spec[2], spec[3], spec[4]
    HSK_pad = (HSK + 15) & ~15
    HSV_pad = (HSV + 15) & ~15
    dx, dy, dz = dispatch
    cells = {}   # f32 index -> value

    for iq3 in range(dz):
        for iq2 in range(dy):
            for i in range(dx):
                rk2 = neq2 // nek2 if nek2 else 1
                rk3 = ne3 // nek3 if nek3 else 1
                rv2 = neq2 // nev2 if nev2 else 1
                rv3 = ne3 // nev3 if nev3 else 1
                ik2, ik3 = iq2 // rk2, iq3 // rk3
                iv2, iv3 = iq2 // rv2, iq3 // rv3
                q_off = iq2 * nb02 + iq3 * nb03
                k_off = ik2 * nb12 + ik3 * nb13
                v_off = iv2 * nb22 + iv3 * nb23

                end_j = -(-min(KV, split_kv) // Bc)          # CEIL_DIV
                start_j = 0

                # Q tile: f16(scale * Q) with Constant-clamp rows >= N -> 0
                Qf = []
                for r in range(Br):
                    grow = i * Br + r
                    row = []
                    for d in range(HSK_pad):
                        if grow >= N or d >= HSK:
                            row.append(0.0)
                        else:
                            row.append(f16(f32(scale * rd_f32(q, q_off + 4 * (grow * nb01 + d)))))
                    Qf.append(row)

                O = [[0.0] * HSV_pad for _ in range(Br)]      # f16 matrix
                L = [[0.0] * Bc for _ in range(Br)]           # f32
                M = [[M_INIT] * Bc for _ in range(Br)]        # f32

                for j in range(start_j, end_j):
                    # K_T[d][c] (transpose view), V[c][d]
                    KT = [[rd_f16(k, k_off + 2 * (((j * Bc + c) * nb11) + d))
                           for c in range(Bc)] for d in range(HSK_pad)]
                    VV = [[rd_f16(v, v_off + 2 * (((j * Bc + c) * nb21) + d))
                           for c in range(Bc)] for d in range(HSV_pad)]

                    S = [[0.0] * Bc for _ in range(Br)]
                    for r in range(Br):
                        for c in range(Bc):
                            acc = 0.0
                            for d in range(HSK_pad):
                                prod = Qf[r][d] * KT[d][c]
                                if sacc == "f16":
                                    prod = f16(prod)
                                    acc = add_f16(acc, prod)
                                else:
                                    acc = f32(acc + f32(prod))
                            S[r][c] = acc

                    rowmax = [max(S[r]) for r in range(Br)]
                    Mold = [row[:] for row in M]
                    M = [[f32(max(f32(rowmax[r] + OFF), Mold[r][c]))
                          for c in range(Bc)] for r in range(Br)]

                    P32 = [[f32(math.exp(f32(S[r][c] - M[r][c]))) for c in range(Bc)]
                           for r in range(Br)]
                    P16 = [[f16(P32[r][c]) for c in range(Bc)] for r in range(Br)]

                    rowsum = []
                    for r in range(Br):
                        if racc == "f16":
                            rs = sum_seq16(P16[r]) if oorder == "seq" else sum_tree16(P16[r])
                            rs = f32(rs)
                        else:
                            rs = f32(sum(f32(x) for x in P16[r]))
                        rowsum.append(rs)

                    eM = [f32(math.exp(f32(Mold[r][0] - M[r][0]))) for r in range(Br)]

                    # L = eM*L + rowsum  (f32)
                    for r in range(Br):
                        for c in range(Bc):
                            L[r][c] = f32(f32(eM[r] * L[r][c]) + rowsum[r])

                    # O *= f16(eMdiag); O = MulAdd(P_A, V, O)  (f16 accumulator)
                    eM16 = [f16(eM[r]) for r in range(Br)]
                    for r in range(Br):
                        for d in range(HSV_pad):
                            o = mul_f16(O[r][d], eM16[r], oround)
                            if oacc == "dot32":
                                acc = f32(o)
                                for c in range(Bc):
                                    acc = f32(acc + f32(f32(P16[r][c]) * f32(VV[d][c])))
                                o = add_f16(acc, 0.0, oround)
                            else:
                                terms = [f32(P16[r][c] * VV[d][c]) for c in range(Bc)]
                                if oorder == "seq":
                                    for t in terms:
                                        o = add_f16(o, t, oround)
                                elif oorder == "rev":
                                    for t in reversed(terms):
                                        o = add_f16(o, t, oround)
                                else:
                                    # tree-reduce the terms, then one f16 add to (rescaled) O
                                    o = add_f16(o, sum_tree16(terms, oround) if terms else 0.0, oround)
                            O[r][d] = o

                # normalize + store
                for r in range(Br):
                    grow = i * Br + r
                    if grow >= ne2:
                        continue
                    Lr = L[r][0]
                    Ldiag = 0.0 if Lr == 0.0 else f32(f32(1.0) / f32(Lr))
                    for d in range(HSV):
                        if d >= HSV or iq2 >= ne1:
                            continue
                        od = f32(Ldiag * f32(O[r][d]))
                        # o_offset = gqa_iq1*ne1*HSV + iq3*ne2*ne1*HSV (comp:675)
                        idx = (iq3 * p[3] * ne1 * HSV) + grow * HSV * ne1 + iq2 * HSV + d
                        cells[idx] = od
    return cells

def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return 2
    fixture = args[0]
    opts = dict(sacc="f32", racc="f32", oacc="hw", oorder="tree", oround="ne")
    compare = None
    i = 1
    while i < len(args):
        if args[i] == "--compare":
            compare = args[i + 1]; i += 2
        elif args[i].startswith("--"):
            key = args[i][2:]
            opts[key] = args[i + 1]; i += 2
        else:
            i += 1
    meta, p, spec, q, k, v = read_fixture(fixture)
    cells = simulate(p, spec, q, k, v, tuple(meta["dispatch"]), **opts)

    if compare:
        dump = pathlib.Path(compare).read_bytes()
        bad = 0
        shown = 0
        for idx in sorted(cells):
            byte = idx * 4
            got = struct.unpack("<I", dump[byte:byte + 4])[0] if byte + 4 <= len(dump) else None
            exp = bits32(cells[idx])
            if got != exp:
                bad += 1
                if shown < 24:
                    print(f"  MISMATCH cell {idx} (row {idx // (meta['hsv'] * meta.get('n_head', 1))}"
                          f" d {idx % meta['hsv']}): device=0x{got:08x} ({got and struct.unpack('<f', struct.pack('<I', got))[0]:.9g})"
                          f" model=0x{exp:08x} ({cells[idx]:.9g})")
                    shown += 1
        nonzero = sum(1 for idx, val in cells.items()
                      if bits32(val) != 0 and idx * 4 + 4 <= len(dump)
                      and struct.unpack("<I", dump[idx * 4:idx * 4 + 4])[0] != 0)
        print(f"COMPARE {meta['name']}: {len(cells)} cells, {bad} mismatches "
              f"(opts={opts})")
        return 1 if bad else 0

    # prediction dump
    nz = [(i, val) for i, val in sorted(cells.items()) if val != 0.0]
    print(f"PREDICT {meta['name']}: {len(cells)} cells, {len(nz)} nonzero (opts={opts})")
    for i, val in nz[:20]:
        print(f"  cell {i}: {val!r} bits=0x{bits32(val):08x}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
