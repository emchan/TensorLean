#!/usr/bin/env python3
"""Build live-GPU fixture directories from the Lean model's exact tables.

Every byte here is derived from the model (SpirvFA/Semantics.lean):
  * push:  `intelPushTableSplit1` field values (word addr 295+k = field k),
           packed as the real `vk_flash_attn_push_constants` struct
           (ggml-vulkan-push-constants.h), 128 bytes;
  * Q:     `bufferElem` binding 0 -> f32(67108864/12102203) at byte 0, else 0;
  * K/V:   `bufferElem` bindings 1/2 -> f16 score/value at byte tok*256, else 0;
  * spec:  `intelSpecOverrides` / `nvidiaScalarSpecOverrides` merged over the
           emitted `flash_attn.spv` OpSpecConstant defaults (SpecId table).

Usage: mkfixtures.py <outdir>   (writes one subdir per row below)
"""
import struct, pathlib, sys

# push fields in vk_flash_attn_push_constants order (ggml-vulkan-push-constants.h)
FLOAT_FIELDS = {23, 24, 25, 27, 28}   # scale, max_bias, logit_softcap, m0, m1
PUSH = [
    4, 4, 4, 1, 1, 1, 4, 1, 1, 1, 1, 1, 1, 1,      # N KV ne1 ne2 ne3 neq2 n_kv_cache nek2 nek3 nev2 nev3 nem1 nem2 nem3
    8, 32, 32, 8, 32, 32, 8, 32, 32,               # nb01..nb03 nb11..nb13 nb21..nb23
    0.125, 0.0, 0.0,                               # scale max_bias logit_softcap
    0, 0.0, 0.0,                                   # mask_n_head_log2 m0 m1
    1, 1, 1,                                       # gqa_ratio split_kv(split=1) k_num
]

# SpecId -> value: emitted defaults overridden by the instance lists
SPEC_INTEL = {0: 128, 1: 4, 2: 32, 3: 64, 4: 64, 5: 0, 6: 8, 7: 1, 8: 0,
              9: 0, 10: 0, 11: 0, 12: 1, 13: 1, 14: 2, 15: 2, 16: 0, 17: 1}
SPEC_NVIDIA_SCALAR = {**SPEC_INTEL, 1: 8, 8: 32, 9: 1}   # Br=8, SubGroup=32, SHMEM_STAGING=1

Q_PRESCALE = 67108864 / 12102203          # 8/L, the model's Q row-0 dim-0 value
ROWS = {
    # name: (scores[K], values[V])   -- model prediction comes from RunModel
    "canon": ([2, 0], [3, 1]),
    "row2":  ([5, -3], [2, 4]),
    "eq":    ([4, 4], [3, 1]),
    "neg":   ([0, -2], [3, 1]),
    "big":   ([10, 0], [3, 1]),
    "frac":  ([2, 0], ["1/3", "1/7"]),
    "huge":  ([6550, 0], [3, 1]),
    "tiny":  ([0, -145], [3, 1]),
    # -- diagnostic probes: correct softmax gives exactly 1.0 for all of these --
    "p1":    ([2, 0], [1, 0]),     # only V0 nonzero      -> 1.0 if normalized
    "p2":    ([2, 0], [0, 1]),     # only V1 nonzero      -> 1.0 if normalized
    "p3":    ([0, 0], [1, 0]),     # equal scores         -> 1.0
    "p4":    ([2, 0], [1, 1]),     # equal values         -> 1.0
    "p5":    ([2], [1]),           # single KV slot       -> 1.0
    # V-side dequant rounding probe: f16(32.484375) rounds RNE to 32.5
    # (the Q8 d*qs midpoint must reproduce this bit-exactly)
    "vmult": ([2, 0], [3, 32.484375]),

    # Diagnostic rows for the RNE/RTZ campaign (FINDINGS.md, BUGS.md B2):
    # discriminating score patterns that separate round-to-nearest-even from
    # round-toward-zero at the Lfrcp OpFConvert site.
    "disc1":  ([0, 1], [1, 1]),
    "disc2":  ([0, 1], [2, 3]),
    "disc3":  ([5, 2], [1, 4]),
    "disc4":  ([3, 0], [4, 4]),
    "ndisc1": ([-4, 0], [1, 1]),
    "ndisc2": ([-4, 0], [1, 2]),
    "ndisc3": ([-4, 0], [1, 3]),
    "negswap": ([0, -2], [1, 3]),
    "negv21": ([0, -2], [2, 1]),
}

def f32(x: float) -> bytes:
    return struct.pack("<f", x)

def f16(x: float) -> bytes:
    return struct.pack("<e", x)

def rat(s):
    if isinstance(s, str):
        a, b = s.split("/")
        return float(a) / float(b)
    return float(s)

def write_fixture(out: pathlib.Path, name: str, scores, values, spec):
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    # push: 32 fields x u32/f32 LE
    blob = b"".join(f32(v) if i in FLOAT_FIELDS else struct.pack("<I", int(v))
                    for i, v in enumerate(PUSH))
    assert len(blob) == 128, len(blob)
    (d / "push.bin").write_bytes(blob)
    # spec
    (d / "spec.txt").write_text(
        "".join(f"{k} {v}\n" for k, v in sorted(spec.items())))
    # Q: f32 prescale at byte 0, zeros elsewhere (4 KiB)
    q = bytearray(4096)
    q[0:4] = f32(Q_PRESCALE)
    (d / "q.bin").write_bytes(bytes(q))
    # K/V: value at byte tok*256 as f16, zeros elsewhere (4 KiB = 16 slots)
    k = bytearray(4096); v = bytearray(4096)
    for tok, s in enumerate(scores):
        k[tok * 256:tok * 256 + 2] = f16(float(s))
    for tok, x in enumerate(values):
        v[tok * 256:tok * 256 + 2] = f16(rat(x))
    (d / "k.bin").write_bytes(bytes(k))
    (d / "v.bin").write_bytes(bytes(v))
    print(f"{name}: scores={scores} values={values} K_f16={[f16(float(s)).hex() for s in scores]} "
          f"V_f16={[f16(rat(x)).hex() for x in values]}")

def main():
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "spir-v/live/fixtures")
    for name, (sc, va) in ROWS.items():
        write_fixture(out / "intel", name, sc, va, SPEC_INTEL)
        write_fixture(out / "nvidia_scalar", name, sc, va, SPEC_NVIDIA_SCALAR)
    print(f"wrote fixtures under {out}/{{intel,nvidia_scalar}}/<row>/")

if __name__ == "__main__":
    main()
