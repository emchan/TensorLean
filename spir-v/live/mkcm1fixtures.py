#!/usr/bin/env python3
"""cm1 (KHR cooperative-matrix) campaign fixtures for the AMD Radeon 780M
(Phoenix3 / RDNA3, UMA; RADV reports subgroupSize=64).

Spec constants follow ggml's get_fa_tuning_params_coopmat1 plus the RDNA3
dispatch path observed on the 780M (2026-12-24/25):
  * WG = 4*sgs = 256, row_split = 4, D_split = min(min(sgs,8), D_lsb/4)
  * non-flip: Br = 16 (N<64) / 32 (N>=64, UMA RDNA3 double_block_rows),
    Bc = 64
  * flip (N>=64): Br = 64, Bc = 32 (Bc = 16 when head >= 256)
  * Flags = 1024 (FA_FLAG_KV_INTERLEAVE, added on AMD_RDNA3; a no-op at
    k_num = 1) plus 64 (FLIP) for the flip module. Clamp = 0 for aligned
    shapes (ggml passes Clamp = !aligned); the campaign also probes Clamp=1.

Push layout (vk_flash_attn_push_constants, ggml-vulkan-push-constants.h;
ggml pushes nb01/nb11/nb21 as ELEMENT counts: nbk1/type_size):
  0 N, 1 KV, 2 ne1, 3 ne2, 4 ne3, 5 neq2, 6 n_kv_cache, 7 nek2, 8 nek3,
  9 nev2, 10 nev3, 11 nem1, 12 nem2, 13 nem3, 14 nb01, 15 nb02, 16 nb03,
  17 nb11, 18 nb12, 19 nb13, 20 nb21, 21 nb22, 22 nb23, 23 scale (f32),
  24 max_bias (f32), 25 logit_softcap (f32), 26 mask_n_head_log2,
  27 m0 (f32), 28 m1 (f32), 29 gqa_ratio, 30 split_kv, 31 k_num.

Verified layout model (2026-12-24 cm1try anchor, device output 0x3e46c000):
  * Q f32 row r at byte r*nb01*4 (q_stride = nb01 when gqa_ratio == 1)
  * K f16 token t at byte t*2*nb11 (k_stride = nb11; f16 -> nb11 = HSK,
    Q8_0 -> nb11 = HSK/32 blocks per row)
  * V f16 token t at byte t*2*nb21 (token-major; the verified anchor has
    V[0][0] = 3.0 and V[1][0] = 1.0)
  * Q8_0 block (34 B) = {f16 d; i16 qs[16]}; the dequant macro's
    qs[iqs/2]+unpack8 recovers standard Q8_0 semantics: element e =
    d * qs_byte[e] (f16 arithmetic, exact for the values used here).
  * dense fa_kv_index maps KV column c -> K/V row c; with Clamp = 0 the
    KV_bounds_check is off, so end_j = CEIL_DIV(KV, Bc) round-up reads
    columns >= KV (the B4 mechanism shared with FA_SCALAR/FA_COOPMAT2).
    This campaign measures whether FA_COOPMAT1 does the same on RADV.

Every case is a directory with spec.txt / push.bin / q.bin / k.bin / v.bin
consumed directly by kit/vulkan_fa_probe.c (which zero-fills 64 KiB
buffers, so minimal fixture files are fine).
"""
import pathlib
import struct
import sys

FLOAT_FIELDS = {23, 24, 25, 27, 28}
Q_PRESCALE = 67108864 / 12102203          # same constant as the scalar kit
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8                          # per kit/mkquant.py (device-verified)
K_MARKER = 30.0                               # f16-exact
V_MARKER = 7.0                                 # f16-exact


def f16(x):
    return struct.pack("<e", x)


def f32(x):
    return struct.pack("<f", x)


def push_words(over=None):
    w = [0] * 32
    w[0] = 1                      # N
    w[1] = 64                     # KV
    w[2] = w[3] = w[4] = 1        # ne1 ne2 ne3
    w[5] = 1                      # neq2
    w[6] = 64                     # n_kv_cache
    w[7] = w[8] = w[9] = w[10] = 1
    w[11] = w[12] = w[13] = 1
    w[14] = w[15] = w[16] = 64    # nb01..03 (Q row stride, f32 elems)
    w[17] = 64                    # nb11 K row stride (f16 elems)
    w[18] = w[19] = 4096
    w[20] = 64                    # nb21 V row stride
    w[21] = w[22] = 4096
    w[23] = 0.125                 # scale
    w[29] = 1                     # gqa_ratio
    w[30] = 64                    # split_kv
    w[31] = 1                     # k_num
    for k, v in (over or {}).items():
        w[int(k)] = v
    return w


def spec_words(br=16, bc=64, hsk=64, hsv=64, clamp=0, d_split=8, row_split=4,
               sgs=64, shmem=0, flags=1024, lim_occ=0, fak=GGML_TYPE_F16,
               fav=GGML_TYPE_F16, blk_k=2, blk_v=2, bias_bins=0, gqa_tok=1):
    return {0: 4 * sgs, 1: br, 2: bc, 3: hsk, 4: hsv, 5: clamp, 6: d_split,
            7: row_split, 8: sgs, 9: shmem, 10: flags, 11: lim_occ,
            12: fak, 13: fav, 14: blk_k, 15: blk_v, 16: bias_bins, 17: gqa_tok}


def write_case(out: pathlib.Path, name: str, spec: dict, push: list,
               q=b"", k=b"", v=b""):
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "spec.txt").write_text(
        "".join(f"{k} {v}\n" for k, v in sorted(spec.items())))
    blob = b"".join(f32(x) if i in FLOAT_FIELDS else struct.pack("<I", int(x))
                    for i, x in enumerate(push))
    assert len(blob) == 128, len(blob)
    (d / "push.bin").write_bytes(blob)
    (d / "q.bin").write_bytes(bytes(q))
    (d / "k.bin").write_bytes(bytes(k))
    (d / "v.bin").write_bytes(bytes(v))
    return d


# --- buffer builders ----------------------------------------------------

def q_rows(rows, stride_f32=64, val=Q_PRESCALE):
    """f32 Q buffer, `rows` rows of `stride_f32` f32; dim 0 of each row = val."""
    b = bytearray(max(64, rows * stride_f32 * 4))
    for r in range(rows):
        struct.pack_into("<f", b, r * stride_f32 * 4, val)
    return b


def k_tokens(tokens, stride_f16=64, elem0=None, marker=None, marker_from=None,
             marker_to=128):
    """f16 K buffer; token t element 0 = elem0[t] (or 0); optional marker in
    element 0 of tokens [marker_from, marker_to)."""
    b = bytearray(max(64, len(tokens) * 2 * stride_f16))
    for t, s in enumerate(tokens):
        if s is not None:
            struct.pack_into("<e", b, t * 2 * stride_f16, s)
    if marker is not None and marker_from is not None:
        for t in range(marker_from, min(marker_to, len(tokens))):
            struct.pack_into("<e", b, t * 2 * stride_f16, marker)
    return b


def v_rows(rows, stride_f16=64, elem0=None, marker=None,
           marker_from=None, marker_to=128):
    """f16 V buffer (token-major); token t element 0 = elem0[t] (or 0);
    optional marker in element 0 of tokens [marker_from, marker_to)."""
    b = bytearray(max(64, rows * 2 * stride_f16))
    for t in range(rows):
        if elem0 is not None and t < len(elem0) and elem0[t] is not None:
            struct.pack_into("<e", b, t * 2 * stride_f16, elem0[t])
    if marker is not None and marker_from is not None:
        for t in range(marker_from, min(marker_to, rows)):
            struct.pack_into("<e", b, t * 2 * stride_f16, marker)
    return b


def q8_blocks(values):
    """Q8_0 K/V buffer: block t = {f16 d=values[t]; i16 qs: qs[0]=1, rest 0}
    -> decoded element 0 = values[t], elements 1..31 = 0 (exact)."""
    b = bytearray()
    for val in values:
        blk = bytearray(34)
        struct.pack_into("<e", blk, 0, val)
        struct.pack_into("<h", blk, 2, 1)      # qs[0] = 1 (i16 view: bytes 01 00)
        b += blk
    return b


def main():
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1
                       else "/tmp/opencode/amd-cm1-campaign/fx")
    out.mkdir(parents=True, exist_ok=True)

    SP_NF = spec_words(br=16, bc=64)
    SP_F = spec_words(br=64, bc=32, flags=1024 | 64)

    # --- canonical anchors -------------------------------------------------
    # canon_nf mirrors the verified 2026-12-24 cm1try fixture byte-for-byte
    # (N=1, KV=64, K[0]=2, V[0][0]=3, V[1][0]=1, Q_PRESCALE, scale=0.125;
    # device golden 0x3e46c000 = 0.194091796875).
    push = push_words()
    write_case(out, "canon_nf", SP_NF, push,
               q=q_rows(1),
               k=k_tokens([2.0]),
               v=v_rows(2, elem0=[3.0, 1.0]))

    # canon_f: flip module, N=64 -> Br=64, Bc=32 (production flip shape).
    push = push_words({0: 64})
    write_case(out, "canon_f", SP_F, push,
               q=q_rows(64),
               k=k_tokens([2.0]),
               v=v_rows(2, elem0=[3.0, 1.0]))

    # --- B4 ragged-KV twins ------------------------------------------------
    # z: bytes past logical KV zero; mK: K element 0 of tokens >= KV = 30.0;
    # mV: V element 0 of tokens >= KV = 7.0.  If out(mK) != out(z) the module
    # reads K past KV; if out(mV) != out(z) it reads V past KV.
    for mod, sp, n in (("nf", SP_NF, 1), ("f", SP_F, 64)):
        for kv in (64, 96, 100, 113, 128):
            for variant in ("z", "mK", "mV"):
                name = f"b4_{mod}_kv{kv}_{variant}"
                push = push_words({0: n, 1: kv, 6: kv, 30: kv})
                km = K_MARKER if variant == "mK" else None
                vm = V_MARKER if variant == "mV" else None
                write_case(out, name, sp, push,
                          q=q_rows(n),
                          k=k_tokens([2.0] + [0.0] * (kv - 1) + [None] * (128 - kv),
                                     marker=km, marker_from=kv, marker_to=128),
                          v=v_rows(128, elem0=[3.0, 1.0] + [None] * 126,
                                   marker=vm, marker_from=kv, marker_to=128))
        # Clamp=1 control (bounds check on): over-read must vanish.
        for variant in ("z", "mK"):
            name = f"b4_{mod}_kv100_clamp1_{variant}"
            push = push_words({0: n, 1: 100, 6: 100, 30: 100})
            base = dict(br=16, bc=64) if mod == "nf" else dict(br=64, bc=32, flags=1024 | 64)
            sp1 = spec_words(**base)
            sp1[5] = 1
            km = K_MARKER if variant == "mK" else None
            write_case(out, name, sp1, push,
                      q=q_rows(n),
                      k=k_tokens([2.0] + [0.0] * 99 + [None] * 28,
                                 marker=km, marker_from=100, marker_to=128),
                      v=v_rows(128, elem0=[3.0, 1.0] + [None] * 126))

    # --- B5 malformed pushes (nek2/nev2 = 2 > neq2 = 1) ----------------------
    for mod, sp, n in (("nf", SP_NF, 1), ("f", SP_F, 64)):
        for field, fname in ((7, "nek2"), (8, "nek3"), (9, "nev2"), (10, "nev3")):
            push = push_words({0: n, field: 2})
            write_case(out, f"b5_{mod}_bad_{fname}", sp, push,
                      q=q_rows(1 if mod == "nf" else 64),
                      k=k_tokens([2.0]),
                      v=v_rows(2, elem0=[3.0, 1.0]))

    # --- Q8_0 K/V vs F16 (bit-identity expectation) ---------------------------
    # nb11 = nb21 = 2 blocks/row (ggml-faithful: nbk1/type_size = 64/34*... = 2)
    for mod, sp, n in (("nf", SP_NF, 1), ("f", SP_F, 64)):
        base = dict(br=16, bc=64) if mod == "nf" else dict(br=64, bc=32, flags=1024 | 64)
        sp8 = spec_words(**base, fak=GGML_TYPE_Q8_0, fav=GGML_TYPE_Q8_0,
                         blk_k=34, blk_v=34)
        push = push_words({0: n, 17: 2, 20: 2})
        # K: token 0 = {d=2.0, qs0=1} + zero block -> elements [2, 0x63],
        # matching the f16 canon K row.  V: tokens 0,1 = {3.0, qs0=1} and
        # {1.0, qs0=1} (+ zero second blocks) -> V[0][0]=3, V[1][0]=1,
        # matching the f16 canon V.
        kb = bytearray(q8_blocks([2.0]))          # 34 B; elements 1..31 = 0
        kb += bytearray(34)                        # second block zero
        vb = bytearray(q8_blocks([3.0, 0.0, 1.0, 0.0]))  # V tokens 0,1
        write_case(out, f"q8_{mod}", sp8, push,
                  q=q_rows(n),
                  k=kb, v=vb)

    # --- tails: hsk=hsv=72 non-flip (D_split=2); flip hsk=256 (Bc=16) --------
    sp = spec_words(br=16, bc=64, hsk=72, hsv=72, d_split=2)
    push = push_words({14: 72, 17: 72, 20: 72})
    write_case(out, "tail_nf_hsk72", sp, push,
              q=q_rows(1, stride_f32=72),
              k=k_tokens([2.0], stride_f16=72),
              v=v_rows(1, stride_f16=72, elem0=[3.0]))

    sp = spec_words(br=64, bc=16, hsk=256, hsv=256, d_split=8, flags=1024 | 64)
    push = push_words({0: 64, 14: 256, 17: 256, 20: 256})
    write_case(out, "tail_f_hsk256", sp, push,
              q=q_rows(64, stride_f32=256),
              k=k_tokens([2.0], stride_f16=256),
              v=v_rows(1, stride_f16=256, elem0=[3.0]))

    names = sorted(p.name for p in out.iterdir() if p.is_dir())
    print(f"wrote {len(names)} cases under {out}")
    for nm in names:
        print(" ", nm)


if __name__ == "__main__":
    main()
