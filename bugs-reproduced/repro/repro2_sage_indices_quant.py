"""
Differential test 2: SageAttention index arithmetic + quantization scale logic
(ported to NumPy / pure python). Covers:

  A) causal triton kernel: OOB K_scale load when kv_len % 128 in [1,64]
     (STAGE-2 hi not clamped to kv_len)  -> upstream issue #418
  B) quant_per_block zero-scale (no epsilon): all-zero block -> 0/0 NaN
     -> int8 cast UB; and per-thread has epsilon, per-block does not.
  C) masked-lane garbage in tail block poisons tl.max(abs(x)) scale
     (Triton: other=None => undefined) -> upstream issue #423; quantified.
  D) MeanScaleKernel mean dilution: divides by ceil16(num_tokens) not
     num_tokens -> smooth_v mean biased when kv_len % 16 != 0.
  E) varlen causal: top-left alignment with qo_len != kv_len (no assert in
     varlen path) vs SDPA bottom-right semantics.
"""
import numpy as np
import math

print("A) causal STAGE-2 k_scale index vs allocated k_scale blocks")
bad = []
for kv in range(1, 1025):
    # causal kernel: qo == kv asserted; start_m in [0, cdiv(kv,128))
    # STAGE-2: lo = start_m*128, hi = (start_m+1)*128 (NOT clamped to kv)
    nblk = math.ceil(kv / 128)
    for start_m in range(nblk):
        lo, hi = start_m * 128, (start_m + 1) * 128
        for start_n in range(lo, hi, 64):
            idx = start_n // 64            # k_scale block index loaded (unmasked tl.load)
            if idx >= math.ceil(kv / 64):  # allocated blocks
                bad.append((kv, idx, math.ceil(kv, ) if False else math.ceil(kv / 64)))
                break
        else:
            continue
        break
kvs = sorted({b[0] for b in bad})
print("   kv_len values (1..1024) with OOB k_scale load: %d/1024" % len(kvs))
print("   e.g. %s" % kvs[:12])
print("   condition: kv%%128 in [1,64] -> %s"
      % all(kv % 128 in range(1, 65) for kv in kvs))
print("   includes common S=64: %s ; S=1000 (1000%%128=104): %s\n"
      % (64 in kvs, 1000 in kvs))

print("B) per-block quant zero-scale (no epsilon) vs per-thread (epsilon 1e-7)")
def quant_per_block(x, sm_scale=1.0):
    x = x.astype(np.float32) * sm_scale
    scale = np.max(np.abs(x)) / 127.0          # NO epsilon (quant_per_block.py:42)
    with np.errstate(divide="ignore", invalid="ignore"):
        qi = x / scale
        qi = qi + 0.5 * np.where(qi >= 0, 1, -1)
    # .to(tl.int8) of NaN is UB; numpy cast gives platform result:
    qi8 = qi.astype(np.int8)  # numpy: invalid cast -> implementation-defined
    return qi8, scale

def quant_per_thread(x):
    scale = np.max(np.abs(x)) / 127.0 + 1e-7   # quant_per_thread.py:41
    qi = x / scale
    qi = qi + 0.5 * np.where(qi >= 0, 1, -1)
    return qi.astype(np.int8), scale

zeros = np.zeros(8, np.float32)
q8, s = quant_per_block(zeros)
print("   per-block all-zero: scale=%g, int8 out=%s (cast of NaN, UB in CUDA)"
      % (s, q8))
q8t, st = quant_per_thread(zeros)
print("   per-thread all-zero: scale=%g, int8 out=%s (guarded by epsilon)\n"
      % (st, q8t))

# quant round-trip bound for normal data (checked clean)
x = np.random.default_rng(1).standard_normal(4096).astype(np.float32)
q8, s = quant_per_block(x)
err = np.abs(x - q8.astype(np.float32) * s)
print("   round-trip: max err %.4g <= scale/2=%.4g : %s\n"
      % (err.max(), s / 2, err.max() <= s / 2 + 1e-6))

print("C) tail block with undefined (garbage) masked lanes -> poisoned scale")
x_tail = np.random.default_rng(2).standard_normal(64).astype(np.float32)
x_tail[48:] = 0  # real length 48; lanes 48..63 are masked in tl.load
true_scale = np.max(np.abs(x_tail[:48])) / 127.0
for garbage in (0.0, 1e30, np.nan, -np.inf):
    lanes = x_tail.copy()
    lanes[48:] = garbage                      # other=None => undefined values
    scale_bad = np.max(np.abs(lanes)) / 127.0  # tl.max over undefined lanes
    print("   masked-lane value=%-6s -> scale=%s (true %.6g)"
          % (garbage, scale_bad, true_scale))
print("   => any non-zero garbage inflates scale, quantizes real data to ~0;\n"
      "      NaN/Inf garbage makes scale NaN -> int8 garbage (issue #423)\n")

print("D) MeanScaleKernel mean dilution (fused.cu:334,380)")
for L in (17, 31, 32, 33, 65, 100):
    fp8_padded = (L + 15) // 16 * 16
    true_mean = 1.0
    kernel_mean = true_mean * L / fp8_padded   # sum unchanged, divisor padded
    print("   kv_len=%3d: true mean %.4f, kernel mean %.4f (bias %.1f%%)"
          % (L, true_mean, kernel_mean, 100 * (1 - kernel_mean / true_mean)))

print("\nE) varlen causal top-left vs SDPA bottom-right (qo_len != kv_len)")
def causal_top_left(qo, kv):
    return np.tril(np.ones((qo, kv), bool), 0)          # Sage: offs_m >= offs_n

def causal_bottom_right(qo, kv):
    return np.tril(np.ones((qo, kv), bool), kv - qo)    # SDPA/FA convention

for (qo, kv) in ((1, 8), (4, 8), (8, 4)):
    tl, br = causal_top_left(qo, kv), causal_bottom_right(qo, kv)
    print("   qo=%d kv=%d: masks differ=%s | top-left row0 allows %d keys, "
          "bottom-right row0 allows %d keys"
          % (qo, kv, not np.array_equal(tl, br), tl[0].sum(), br[0].sum()))
print("   sageattention/triton/attn_qk_int8_per_block_causal_varlen.py has NO"
      "\n   qo_len==kv_len assert (the non-varlen causal kernel does: "
      "attn_qk_int8_per_block_causal.py:150)")
