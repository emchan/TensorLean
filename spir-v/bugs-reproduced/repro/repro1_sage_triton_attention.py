"""
Differential test 1: NumPy port of SageAttention's Triton attention forward
(sageattention/triton/attn_qk_int8_per_block.py) vs a reference softmax.

Demonstrates:
  A) Fully-masked row INSIDE a partially-masked tile: mask is silently
     IGNORED (finite -1e6 shift cancels in softmax) -> attends to keys that
     should be excluded.  (matches upstream issue #419)
  B) Float mask containing -inf in the first processed block -> NaN poisoning
     of online-softmax state (issue #419 first part).
  C) Rows that are NOT fully masked: results match reference (checked clean),
     including adversarial logits +/-100 (online-softmax exp2 path is
     overflow-safe).

Faithful port notes:
  - log2-domain online softmax (tl.math.exp2), l_i init 1.0, m_i init -inf.
  - bool mask additive: qk + where(mask, 0, -1.0e6); float mask: qk + mask.
  - masked tl.load => 0 (per Triton IR for our loads with explicit other=0
    in K/V; the mask value itself is explicit).
  - BLOCK_M=128 rows simulated as 1 program; BLOCK_N=64 loop.
"""
import numpy as np

NEG = -1.0e6
LOG2E = 1.4426950404475357  # used by Sage: sm_scale fused as *log2e, lse/1.44269504


def sage_inner(q, k_scale, v, kv_len, mask_block, float_mask):
    """Port of _attn_fwd_inner for stage=1 (lo=0..kv_len), one q block.
    q: [BM, D] fp32 (already dequantized-scale folded), k_scale: scalar per
    k-block (folded into qk), v: [BN, D] per block handled by caller loop.
    Here we loop like the kernel does.
    """
    BM, D = q.shape
    m_i = np.full(BM, -np.inf, np.float32)
    l_i = np.ones(BM, np.float32)
    acc = np.zeros((BM, D), np.float32)
    BLOCK_N = 64
    for start_n in range(0, kv_len, BLOCK_N):
        end = min(start_n + BLOCK_N, kv_len)
        k = np.zeros((BLOCK_N, D), np.float32)
        k[: end - start_n] = k_all[start_n:end]
        k_scale_b = k_scale[start_n // BLOCK_N]
        # Sage folds sm_scale * 1.44269504 (log2(e)) into q_scale, so qk here
        # is in log2 units and tl.math.exp2 is exact softmax.  k_scale_b
        # carries the (already log2e-fused) per-block scale for q in our tests.
        qk = (q @ k.T).astype(np.float32) * LOG2E * k_scale_b
        k_mask = np.zeros((BM, BLOCK_N), bool)
        k_mask[:, : end - start_n] = True
        if mask_block is not None:
            if mask_block.ndim == 2:  # [BM, kv_len] row-wise mask
                mb = mask_block[:, start_n : start_n + BLOCK_N]
            else:  # [kv_len] shared across rows
                mb = np.broadcast_to(
                    mask_block[start_n : start_n + BLOCK_N], (BM, BLOCK_N)
                )
            if float_mask:
                qk = qk + np.broadcast_to(mb, qk.shape).astype(np.float32)
            else:
                qk = qk + np.where(mb, 0.0, NEG).astype(np.float32)
        else:
            qk = qk + np.where(k_mask, 0.0, NEG).astype(np.float32)
        m_ij = np.maximum(m_i, qk.max(axis=1))
        qk = qk - m_ij[:, None]
        p = np.exp2(qk)  # fp32 exp2
        l_ij = p.sum(axis=1)
        alpha = np.exp2(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]
        v_b = np.zeros((BLOCK_N, D), np.float32)
        v_b[: end - start_n] = v_all[start_n:end]
        acc = acc + (p.astype(np.float32) @ v_b.astype(np.float32))
        m_i = m_ij
    return acc, l_i, m_i


def reference(q, k, v, attn_mask_bool=None, float_mask=None, neg= -np.inf):
    """Reference: softmax over logits with -inf masking; fully-masked row -> 0."""
    qk = (q @ k.T).astype(np.float64)
    if attn_mask_bool is not None:
        qk = np.where(attn_mask_bool, qk, neg)
    if float_mask is not None:
        qk = qk + float_mask
    qk = qk - qk.max(axis=1, keepdims=True)
    p = np.exp(qk)
    denom = p.sum(axis=1, keepdims=True)
    # flash/SDPA convention: fully-masked row -> output 0 (not NaN, not uniform)
    p = np.where(denom > 0, p / np.where(denom == 0, 1, denom), 0.0)
    return p @ v


rng = np.random.default_rng(0)
BM, D, kv_len = 128, 64, 128

# ---------------------------------------------------------------- case A
# bool mask: row 0 fully masked, rows 1..127 normal (padding-style row).
q = (rng.standard_normal((BM, D)) * 2).astype(np.float32)
k_all = (rng.standard_normal((kv_len, D)) * 2).astype(np.float32)
v_all = (rng.standard_normal((kv_len, D))).astype(np.float32)
k_scale = np.ones(kv_len // 64, np.float32)

mask = np.ones((kv_len,), bool)
mask[:] = True
mask[0:kv_len] = True  # rows 1.. attend all keys
row0 = np.zeros((BM, kv_len), bool)
row0[0, :] = False     # row0 masked everywhere
row0[1:, :] = True

acc, l_i, m_i = sage_inner(q, k_scale, v_all, kv_len, row0, float_mask=False)
sage_out = acc / l_i[:, None]
ref_out = reference(q, k_all, v_all, attn_mask_bool=row0)

r0_sage, r0_ref = sage_out[0], ref_out[0]
# What SHOULD row0 be? all-masked -> zeros. What Sage gives: softmax over the
# *original* logits (the -1e6 constant cancels) => attends everything.
qk0 = (q[0] @ k_all.T)
expected_if_mask_ignored = np.exp(qk0 - qk0.max()) / np.exp(qk0 - qk0.max()).sum() @ v_all
print("A) bool mask, row0 fully masked (same tile as valid rows):")
print("   reference (flash convention) row0 norm : %.6g" % np.linalg.norm(r0_ref))
print("   Sage       row0 norm                   : %.6g" % np.linalg.norm(r0_sage))
print("   == softmax(unmasked logits) row0?      : %s (max diff %.3g)"
      % (np.allclose(r0_sage, expected_if_mask_ignored, atol=0.15),
         np.abs(r0_sage - expected_if_mask_ignored).max()))
print("   => mask silently ignored for fully-masked rows: %s\n"
      % (not np.allclose(r0_sage, r0_ref, atol=1e-4)))

# rows not fully masked must match reference
acc, l_i, m_i = sage_inner(q, k_scale, v_all, kv_len, row0, float_mask=False)
sage_out = acc / l_i[:, None]
ok = np.allclose(sage_out[1:], ref_out[1:], atol=1e-4)
print("   partially-masked rows 1..127 match reference: %s (max diff %.3g)\n"
      % (ok, np.abs(sage_out[1:] - ref_out[1:]).max()))

# ---------------------------------------------------------------- case B
# float mask with -inf on row0 for the FIRST processed block only
fm = np.zeros((kv_len,), np.float32)  # broadcast over rows
fm_row = np.zeros((BM, kv_len), np.float32)
fm_row[0, :] = -np.inf  # row0 fully -inf
acc, l_i, m_i = sage_inner(q, k_scale, v_all, kv_len, fm_row, float_mask=True)
sage_out = acc / l_i[:, None]
print("B) float -inf mask, row0 fully masked:")
print("   Sage row0 contains NaN: %s ; row1 contains NaN: %s\n"
      % (np.isnan(sage_out[0]).any(), np.isnan(sage_out[1]).any()))

# ---------------------------------------------------------------- case C
# adversarial logits +/-100, no mask: online exp2 path must match reference
q2 = (rng.standard_normal((BM, D)) * 30).astype(np.float32)  # big logits
acc, l_i, m_i = sage_inner(q2, k_scale, v_all, kv_len, None, float_mask=False)
sage_out = acc / l_i[:, None]
ref_out = reference(q2, k_all, v_all)
print("C) no mask, logits ~ +/-100 (adversarial):")
print("   max abs diff vs reference: %.3g  (clean if < 1e-3)"
      % np.abs(sage_out - ref_out).max())

# all-equal rows / single-element row
q3 = np.ones((BM, D), np.float32)
acc, l_i, m_i = sage_inner(q3, k_scale, v_all, kv_len, None, float_mask=False)
sage_out = acc / l_i[:, None]
ref_out = reference(q3, k_all, v_all)
print("   all-equal q rows: max abs diff %.3g (clean if < 1e-3)"
      % np.abs(sage_out - ref_out).max())

# single-element kv (tail handling: kv_len=1 < BLOCK_N)
k_all = k_all[:1].copy()
v_all = v_all[:1].copy()
k_scale = np.ones(1, np.float32)
q4 = (rng.standard_normal((BM, D))).astype(np.float32)
acc, l_i, m_i = sage_inner(q4, k_scale, v_all, 1, None, float_mask=False)
sage_out = acc / l_i[:, None]
ref_out = reference(q4, k_all, v_all)
print("   kv_len=1 tail: max abs diff %.3g (clean if < 1e-3); finite: %s"
      % (np.abs(sage_out - ref_out).max(), np.isfinite(sage_out).all()))
