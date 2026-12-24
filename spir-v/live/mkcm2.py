#!/usr/bin/env python3
"""Build live-GPU fixtures for the *cm2* (FA_COOPMAT2, tensor-core) path.

Addressing laws derived from GLSL_NV_cooperative_matrix2.txt (spec text) +
the emitted flash_attn_cm2.spvasm + ggml-vulkan.cpp @ 0dc18390:

  Q load (flash_attn_cm2.comp:377): byte = q_offset + 4*((i*Br+r)*q_stride + d)
      q_offset = gqa_iq1*nb01*4 + iq2*nb02 + iq3*nb03   (buffer T = uchar)
      q_stride = p.nb01 (elements of float)   -> row stride = nb01*4 bytes
      rows r with i*Br+r >= N clamp to clampValue=0 (Q layout mode = Constant)
  K load (line 510, plain tensorViewTranspose): byte = k_offset + 2*((j*Bc+c)*k_stride + d)
      k_offset = ik2*nb12 + ik3*nb13 (bytes), k_stride = p.nb11 (f16 elements)
  V load (line 591): byte = v_offset + 2*((j*Bc+c)*v_stride + d), v_stride = p.nb21
  O store (line 686, gqa_ratio=1, k_num=1):
      f32 index = o_offset + (i*Br+r)*HSV*ne1 + iq2*HSV + d
      o_offset = gqa_iq1*ne1*HSV + iq3*ne2*ne1*HSV  (= 0 for our dispatch)
      discarded (clamp Constant) if i*Br+r >= ne2 or d >= HSV or iq2 >= ne1
      => push ne1 = dst ne[1] = n_heads, ne2 = dst ne[2] = N  (ggml asserts ne2 == N)

Loop bounds (flash_attn_base.glsl init_indices): k_num=1, KV_INTERLEAVE off ->
  start_j = 0, end_j = CEIL_DIV(min(KV, split_kv), Bc); Clamp=0 => KV_bounds_check
  OFF, so all end_j*Bc columns are active (production pushes split_kv = KV).

Spec constants: ids 0..17 from instance.json (Br=64 Bc=64 HSK=HSV=64 ...).

Usage: mkcm2.py [outdir]   (default spir-v/live/fixtures/cm2)
"""
import struct, pathlib, sys, json

FLOAT_FIELDS = {23, 24, 25, 27, 28}   # scale max_bias logit_softcap m0 m1

SPEC = {0: 128, 1: 64, 2: 64, 3: 64, 4: 64, 5: 0, 6: 0, 7: 0, 8: 32,
        9: 0, 10: 0, 11: 0, 12: 1, 13: 1, 14: 2, 15: 2, 16: 0, 17: 1}

BR = BC = HSK = HSV = 64
SCALE = 0.125


def f32(x):
    return struct.pack("<f", float(x))


def f16(x):
    return struct.pack("<e", float(x))


def pack_push(p):
    blob = b"".join(f32(v) if i in FLOAT_FIELDS else struct.pack("<I", int(v))
                    for i, v in enumerate(p))
    assert len(blob) == 128, len(blob)
    return blob


def make_push(N, KV, n_head, n_batch=1, split_kv=None, k_num=1, gqa=1,
              nek2=1, nek3=1, nev2=1, nev3=1):
    """32-field vk_flash_attn_push_constants for a contiguous Q/K/V/O set."""
    if split_kv is None:
        split_kv = KV          # ggml: split_kv = KV when split_k == 1
    HSKb, HSVb = HSK, HSV
    return [
        N, KV,                 # 0 N, 1 KV
        n_head, N, n_batch,    # 2 ne1=n_heads(dst), 3 ne2=N(dst), 4 ne3
        n_head,                # 5 neq2 (Q heads) -> dispatch y
        KV, nek2, nek3, nev2, nev3,  # 6 n_kv_cache=nek1, 7 nek2, 8 nek3, 9 nev2, 10 nev3
        0, 0, 0,               # 11..13 nem* (no mask)
        HSKb, N * HSKb * 4, N * HSKb * 4 * n_head,   # 14 nb01(elems) 15 nb02(B) 16 nb03(B)
        HSKb, KV * HSKb * 2, KV * HSKb * 2 * 1,      # 17 nb11(elems) 18 nb12(B) 19 nb13(B)
        HSVb, KV * HSVb * 2, KV * HSVb * 2 * 1,      # 20 nb21(elems) 21 nb22(B) 22 nb23(B)
        SCALE, 0.0, 0.0,       # 23 scale, 24 max_bias, 25 logit_softcap
        0, 0.0, 0.0,           # 26 mask_n_head_log2, 27 m0, 28 m1
        gqa, split_kv, k_num,  # 29 gqa_ratio, 30 split_kv, 31 k_num
    ]


def q_bytes(N, n_head, setter):
    """setter(f32array_view, row, dim, head) with row<N, dim<HSK, head<n_head."""
    import array
    a = array.array("f", bytes(4 * N * HSK * n_head))
    setter(a, N, n_head)
    return a.tobytes()


def k_bytes(KV, setter):
    import array
    # store as f16 via struct: build list then pack
    vals = [0.0] * (KV * HSK)
    setter(vals, KV)
    return b"".join(f16(v) for v in vals)


def v_bytes(KV, n_head_or_1, setter):
    vals = [0.0] * (KV * HSV)
    setter(vals, KV)
    return b"".join(f16(v) for v in vals)


FIXTURES = {}


def fixture(fn):
    FIXTURES[fn.__name__] = fn
    return fn


# ---------------------------------------------------------------- fixtures --

@fixture
def basic():
    """Q[0][0]=8 -> S[0,0]=2 (K[0][0]=2); V[0][0]=3, V[c>0][0]=1.
    Rows >0 have Q=0 -> uniform softmax -> exact prediction 8.25/8 = 1.03125.
    Row 0 exercises the P/L/O rounding chain."""
    def qset(a, N, nh):
        a[0] = 8.0
    def kset(v, KV):
        v[0] = 2.0            # col0 dim0
    def vset(v, KV):
        v[0] = 3.0
        for c in range(1, KV):
            v[c * HSV] = 1.0
    return dict(N=64, KV=64, n_head=1, dispatch=(1, 1, 1),
                q=qset, k=kset, v=vset,
                note="row0: S peak col0=2; rows>0 uniform; V col0=3 else 1")


@fixture
def vall():
    """Same Q/K as basic but V == 1 everywhere: output must be ~1.
    rows>0: O = L (f16 acc sum of 0.125x64) -> exactly 1.0
    row0: O = f16-acc sum vs L = f32-acc sum -> quantifies f16-O vs f32-L."""
    def qset(a, N, nh):
        a[0] = 8.0
    def kset(v, KV):
        v[0] = 2.0
    def vset(v, KV):
        for i in range(KV * HSV):
            v[i] = 1.0
    return dict(N=64, KV=64, n_head=1, dispatch=(1, 1, 1),
                q=qset, k=kset, v=vset,
                note="V==1: rows>0 must be exactly 1.0; row0 reveals O-f16 vs L-f32")


@fixture
def qmark():
    """Q markers at (r,d) = (0,0)=8, (3,5)=8, (63,63)=8 with K peaks at
    (col,dim) = (0,0)=2, (1,5)=4, (2,63)=8 and V[c][1] = c:
    O[row][1] reads out WHICH column the softmax peaked at -> pins Q and K
    row/col addressing on device."""
    def qset(a, N, nh):
        a[0 * HSK + 0] = 8.0
        a[3 * HSK + 5] = 8.0
        a[63 * HSK + 63] = 8.0
    def kset(v, KV):
        v[0 * HSK + 0] = 2.0
        v[1 * HSK + 5] = 4.0
        v[2 * HSK + 63] = 8.0
    def vset(v, KV):
        for c in range(KV):
            v[c * HSV + 0] = 3.0 if c == 0 else 1.0
            v[c * HSV + 1] = float(c)     # column marker dim1
    return dict(N=64, KV=64, n_head=1, dispatch=(1, 1, 1),
                q=qset, k=kset, v=vset,
                note="peaks: row0->col0, row3->col1, row63->col2; O[r,1]~peak col")


@fixture
def n4():
    """N=4 tail: rows 4..63 of tile 0 clamp Q=0 and their O stores are dropped."""
    def qset(a, N, nh):
        a[0] = 8.0
    def kset(v, KV):
        v[0] = 2.0
    def vset(v, KV):
        v[0] = 3.0
        for c in range(1, KV):
            v[c * HSV] = 1.0
    return dict(N=4, KV=64, n_head=1, dispatch=(1, 1, 1),
                q=qset, k=kset, v=vset, note="N<Br tail row guard")


@fixture
def n65():
    """N=65 -> dispatch x=2; tile1 row64 written, tile1 rows 65+ dropped.
    Q[64][0]=8 so row64 mirrors row0's peak; tile1 rows 1..63 are uniform."""
    def qset(a, N, nh):
        a[0] = 8.0
        a[64 * HSK + 0] = 8.0
    def kset(v, KV):
        v[0] = 2.0
    def vset(v, KV):
        v[0] = 3.0
        for c in range(1, KV):
            v[c * HSV] = 1.0
    return dict(N=65, KV=64, n_head=1, dispatch=(2, 1, 1),
                q=qset, k=kset, v=vset, note="N-tail second tile")


@fixture
def kv128():
    """KV=128, split_kv=128 -> TWO j tiles: online-softmax rescale path
    (tile1 row0 max=4 > tile0 max=2 -> M moves, eM=exp(-2))."""
    def qset(a, N, nh):
        a[0] = 8.0
    def kset(v, KV):
        v[0 * HSK + 0] = 2.0        # tile0 col0
        v[64 * HSK + 0] = 4.0       # tile1 col64 -> rowmax moves up
    def vset(v, KV):
        v[0] = 3.0
        for c in range(1, KV):
            v[c * HSV] = 1.0
    return dict(N=64, KV=128, n_head=1, dispatch=(1, 1, 1),
                q=qset, k=kset, v=vset, note="2-tile rescale (eM=exp(-2))")


@fixture
def kv100():
    """KV=100 (not a multiple of Bc): end_j=2 -> columns 100..127 read K rows
    100..127 which are OUTSIDE the logical K tensor (clamp mode Undefined!).
    Marker K[100..127][0] = 30: if it reaches the output, the shader reads
    past KV (bug evidence)."""
    def qset(a, N, nh):
        a[0] = 8.0
    def kset(v, KV):
        v[0] = 2.0
        for r in range(100, 128):
            v[r * HSK + 0] = 30.0
    def vset(v, KV):
        v[0] = 3.0
        for c in range(1, 128):
            v[c * HSV] = 1.0
    return dict(N=64, KV=100, n_head=1, dispatch=(1, 1, 1),
                q=qset, k=kset, v=vset, note="past-KV read marker (score 30)")


@fixture
def kv100z():
    """Twin of kv100 with the past-KV region zeroed: identical in-bounds data.
    kv100 != kv100z on device => columns >= KV are read."""
    def qset(a, N, nh):
        a[0] = 8.0
    def kset(v, KV):
        v[0] = 2.0
    def vset(v, KV):
        v[0] = 3.0
        for c in range(1, 128):
            v[c * HSV] = 1.0
    return dict(N=64, KV=100, n_head=1, dispatch=(1, 1, 1),
                q=qset, k=kset, v=vset, note="kv100 twin, past-KV zeroed")


@fixture
def head2():
    """n_head=2 (dispatch y=2): head1 Q[0][0]=16 -> S=4 vs head0 S=2 ->
    different outputs at cells +64 -> pins nb02 / iq2*HSV head addressing."""
    def qset(a, N, nh):
        a[0] = 8.0                                   # head0 row0
        a[0 * HSK + 0 + N * HSK * 1] = 16.0          # head1 row0 (dim0)
    def kset(v, KV):
        v[0] = 2.0
    def vset(v, KV):
        v[0] = 3.0
        for c in range(1, KV):
            v[c * HSV] = 1.0
    return dict(N=64, KV=64, n_head=2, dispatch=(1, 2, 1),
                q=qset, k=kset, v=vset, note="head addressing (nb02, iq2*HSV)")


@fixture
def sdot():
    """MulAdd precision probe: Q[0][d]=1/3 for all d; K[c][d]=1/7 (c even),
    1/5 (c odd).  S[c] = 64*f16(1/3)*f16(1/7 or 1/5): f16 vs f32 internal
    precision of OpCooperativeMatrixMulAddKHR shifts S, hence M and the
    weights.  V reveals the weight split (even c -> 3, odd c -> 1; dim1 = c)."""
    def qset(a, N, nh):
        for d in range(HSK):
            a[d] = 1.0 / 3.0
    def kset(v, KV):
        for c in range(KV):
            for d in range(HSK):
                v[c * HSK + d] = (1.0 / 7.0) if c % 2 == 0 else (1.0 / 5.0)
    def vset(v, KV):
        for c in range(KV):
            v[c * HSV + 0] = 3.0 if c % 2 == 0 else 1.0
            v[c * HSV + 1] = float(c)
    return dict(N=64, KV=64, n_head=1, dispatch=(1, 1, 1),
                q=qset, k=kset, v=vset, note="MulAdd internal-precision probe")


@fixture
def q8k():
    """Same logical problem as `basic` but K stored as **Q8_0 blocks**
    (FaTypeK=8, FaBlockBytesK=34): exercises the emitted decode-func
    `coopMatLoadTensorNV(... DecodeFunc)` site + the buffer_reference path.
    Expected: bit-identical output to `basic` (d*qs reproduces the f16 score
    exactly)."""
    def qset(a, N, nh):
        a[0] = 8.0
    def kset(v, KV):
        v[0] = 2.0            # col0 dim0 -> block(col0,b0): d=2, qs[0]=1
    def vset(v, KV):
        v[0] = 3.0
        for c in range(1, KV):
            v[c * HSV] = 1.0
    return dict(N=64, KV=64, n_head=1, dispatch=(1, 1, 1),
                q=qset, k=kset, v=vset, kq="q8_0",
                note="Q8_0 K via decode-func (expect == basic)")


@fixture
def q8kv():
    """`q8k` with **both** K and V quantized (FaTypeV=8, FaBlockBytesV=34,
    v push stride 2): also expect bit-identical output to `basic`."""
    def qset(a, N, nh):
        a[0] = 8.0
    def kset(v, KV):
        v[0] = 2.0
    def vset(v, KV):
        v[0] = 3.0
        for c in range(1, KV):
            v[c * HSV] = 1.0
    return dict(N=64, KV=64, n_head=1, dispatch=(1, 1, 1),
                q=qset, k=kset, v=vset, kq="q8_0", vq="q8_0",
                note="Q8_0 K and V (expect == basic)")


@fixture
def kvsplit0():
    """Degenerate config: split_kv = 0 makes end_j = ceil(min(KV,0)/Bc) = 0,
    so the KV loop never runs - predicted silent all-zero O (the documented
    `end_j = 0` trap, cm2 edition; production uses split_kv = KV)."""
    def qset(a, N, nh):
        a[0] = 8.0
    def kset(v, KV):
        v[0] = 2.0
    def vset(v, KV):
        v[0] = 3.0
        for c in range(1, KV):
            v[c * HSV] = 1.0
    return dict(N=64, KV=64, n_head=1, dispatch=(1, 1, 1), split_kv=0,
                q=qset, k=kset, v=vset, note="split_kv=0 -> silent zero")


@fixture
def batch2():
    """n_batch = 2 (dispatch z = 2): exercises the batch addressing -
    q_offset nb03, k/v_offset nb13/nb23 (ik3 = iq3 since nek3 = nev3 = 2)
    and the O `o_offset = iq3*ne2*ne1*HSV` batch term.  Batch 1 reads K
    score 4 (vs 2 in batch 0), so its row-0 output must differ while rows
    > 0 stay at the uniform 1.03125 in both batches."""
    def qset(a, N, nh):
        a[0] = 8.0                                   # batch 0, head 0, row 0
        a[N * HSK * nh + 0] = 8.0                    # batch 1 (dim-3 stride)
    def kset(v, KV):
        v[0] = 2.0                                   # batch 0 col0 dim0
        v[KV * HSK + 0] = 4.0                        # batch 1 col0 dim0
    def vset(v, KV):
        v[0] = 3.0
        v[KV * HSV] = 3.0
        for c in range(1, KV):
            v[c * HSV] = 1.0
            v[KV * HSV + c * HSV] = 1.0
    return dict(N=64, KV=64, n_head=1, n_batch=2, nek3=2, nev3=2,
                dispatch=(1, 1, 2), q=qset, k=kset, v=vset,
                note="batch addressing (nb03/nb13/nb23, iq3 O offset)")


# ------------------------------------------------------------------ writer --

def pack_q8_0(row_vals):
    """One Q8_0 row of 64 elements -> 2 blocks x 34 bytes
    (ggml block_q8_0: f16 d + int8 qs[32]).  The fixtures place at most one
    nonzero per block, encoded exactly as d = value, qs[i] = 1 (dequant
    reproduces the f16 value bit-exactly)."""
    out = bytearray()
    for b in range(2):
        blk = bytearray(34)
        nz = [(i, v) for i, v in enumerate(row_vals[b * 32:(b + 1) * 32]) if v != 0]
        if nz:
            assert len(nz) == 1, "mkcm2 q8 packer expects <=1 nonzero per block"
            i, v = nz[0]
            assert struct.unpack('<e', struct.pack('<e', v))[0] == v, \
                f"value {v} not f16-exact"
            blk[0:2] = struct.pack('<e', v)
            blk[2 + i] = 1     # int8 qs[i] = 1  ->  d * 1 = v
        out += blk
    return bytes(out)


def write_fixture(out: pathlib.Path, name: str, spec: dict):
    fn = FIXTURES[name]
    fx = fn()
    N, KV, nh = fx["N"], fx["KV"], fx["n_head"]
    disp = fx["dispatch"]
    d = out / name
    d.mkdir(parents=True, exist_ok=True)

    kq, vq = fx.get("kq"), fx.get("vq")
    spec = dict(spec)
    if kq == "q8_0":
        spec[12] = 8            # FaTypeK = GGML_TYPE_Q8_0
        spec[14] = 34           # FaBlockBytesK = sizeof(block_q8_0)
    if vq == "q8_0":
        spec[13] = 8            # FaTypeV
        spec[15] = 34           # FaBlockBytesV

    push = make_push(N, KV, nh, n_batch=fx.get("n_batch", 1),
                     split_kv=fx.get("split_kv"),
                     k_num=fx.get("k_num", 1),
                     nek3=fx.get("nek3", 1), nev3=fx.get("nev3", 1))
    if kq == "q8_0":            # direct-decode: strides in *blocks*
        push[17] = 2            # nb11 = 64 dims / 32 per block
        push[18] = KV * 2 * 34  # nb12 = head stride in bytes
    if vq == "q8_0":
        push[20] = 2            # nb21
        push[21] = KV * 2 * 34  # nb22
    (d / "push.bin").write_bytes(pack_push(push))
    (d / "spec.txt").write_text("".join(f"{k} {v}\n" for k, v in sorted(spec.items())))

    import array
    nb = fx.get("n_batch", 1)
    qa = array.array("f", bytes(4 * N * HSK * nh * nb))
    fx["q"](qa, N, nh)
    (d / "q.bin").write_bytes(qa.tobytes())

    # kv100/kv100z markers address K/V rows beyond KV: size buffers to 128 rows;
    # batched fixtures need nek3/nev3 copies of the whole K/V tensor
    kmax = max(KV, 128 if name.startswith("kv100") else KV)
    krows = kmax * fx.get("nek3", 1)
    kvals = [0.0] * (krows * HSK)
    fx["k"](kvals, KV)
    if kq == "q8_0":
        kb = b"".join(pack_q8_0(kvals[r * HSK:(r + 1) * HSK]) for r in range(krows))
    else:
        kb = b"".join(f16(v) for v in kvals)
    (d / "k.bin").write_bytes(kb)

    vrows = kmax * fx.get("nev3", 1)
    vvals = [0.0] * (vrows * HSV)
    fx["v"](vvals, KV)
    if vq == "q8_0":
        vb = b"".join(pack_q8_0(vvals[r * HSV:(r + 1) * HSV]) for r in range(vrows))
    else:
        vb = b"".join(f16(v) for v in vvals)
    (d / "v.bin").write_bytes(vb)

    meta = dict(name=name, N=N, KV=KV, n_head=nh, dispatch=list(disp),
                push=push, spec=spec, note=fx["note"],
                br=BR, bc=BC, hsk=HSK, hsv=HSV, scale=SCALE)
    (d / "fixture.json").write_text(json.dumps(meta, indent=1))
    print(f"{name}: N={N} KV={KV} heads={nh} dispatch={disp} -- {fx['note']}")
    return meta


def main():
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else
                       pathlib.Path(__file__).parent / "fixtures" / "cm2")
    only = sys.argv[2:] if len(sys.argv) > 2 else list(FIXTURES)
    for name in only:
        write_fixture(out, name, SPEC)
    print(f"wrote {len(only)} fixtures under {out}/")


if __name__ == "__main__":
    main()
