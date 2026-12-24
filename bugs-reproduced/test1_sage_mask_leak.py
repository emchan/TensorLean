#!/usr/bin/env python3
"""BUGS.md A1 — SageAttention mask bugs (Sage#419).

Two defects in sageattention/triton/attn_qk_int8_per_block.py:
  (a) boolean mask penalty is FINITE (-1.0e6), so it cancels in the online
      softmax: a fully-masked row inside a mixed tile attends to ALL keys
      (expected output: 0.0);
  (b) a float -inf additive mask hits (-inf) - (-inf) = NaN in the online
      softmax update and poisons the row (SDPA returns finite values).

Uses the direct Triton entry point (as upstream #419 does) because some
core.py dispatch branches do not forward attn_mask at all.
GPU required (NVIDIA). Markers: [REPRODUCED] / [NOT OBSERVED] / [SKIPPED].
"""
import sys
import torch
import torch.nn.functional as F

def main() -> int:
    if not torch.cuda.is_available():
        print("[SKIPPED] test1: no CUDA device")
        return 0
    import _sage_triton
    per_block_int8 = _sage_triton.load("quant_per_block").per_block_int8
    sage_fwd = _sage_triton.load("attn_qk_int8_per_block").forward

    torch.manual_seed(0)
    B, H, L, D = 1, 1, 128, 64
    q = torch.randn(B, H, L, D, device="cuda", dtype=torch.float16)
    k = torch.randn(B, H, L, D, device="cuda", dtype=torch.float16)
    v = torch.empty(B, H, L, D, device="cuda", dtype=torch.float16)
    v[:, :, :64, :] = 10.0    # block 0 values
    v[:, :, 64:, :] = -10.0   # block 1 values
    q_i8, q_s, k_i8, k_s = per_block_int8(q, k)
    reproduced = 0

    # (a) bool mask: row 1 all-False, row 0 all-True (defeats tile-level skip)
    bmask = torch.ones(B, H, L, L, device="cuda", dtype=torch.bool)
    bmask[:, :, 1, :] = False
    out_b, _ = sage_fwd(q_i8, k_i8, v, q_s, k_s, attn_mask=bmask)
    ref_b = F.scaled_dot_product_attention(q, k, v, attn_mask=bmask)
    row = out_b[0, 0, 1].float().mean().item()
    ref = ref_b[0, 0, 1].float().mean().item()
    bug_a = abs(row) > 1e-3 and abs(ref) < 1e-6
    reproduced += bug_a
    print(f"[{'REPRODUCED' if bug_a else 'NOT OBSERVED'}] A1a bool-mask leak: "
          f"masked row mean={row:.4f} (SDPA reference={ref:.4f}; expected 0)")

    # (b) float -inf mask on block 0 for row 1 -> NaN via (-inf)-(-inf)
    fmask = torch.zeros(B, H, L, L, device="cuda", dtype=torch.float16)
    fmask[:, :, 1, :64] = -float("inf")
    out_f, _ = sage_fwd(q_i8, k_i8, v, q_s, k_s, attn_mask=fmask)
    ref_f = F.scaled_dot_product_attention(q, k, v, attn_mask=fmask)
    nans = out_f[0, 0, 1].isnan().sum().item()
    ref_finite = ref_f[0, 0, 1].isfinite().all().item()
    bug_b = nans > 0 and ref_finite
    reproduced += bug_b
    print(f"[{'REPRODUCED' if bug_b else 'NOT OBSERVED'}] A1b float -inf NaN: "
          f"row NaNs={nans}/{D} (SDPA finite={ref_finite})")

    print(f"-> A1: {reproduced}/2 sub-bugs reproduced")
    return reproduced

if __name__ == "__main__":
    sys.exit(main())
