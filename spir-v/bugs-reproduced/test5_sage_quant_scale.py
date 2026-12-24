#!/usr/bin/env python3
"""BUGS.md A5 — SageAttention per-block quant: missing other=0.0 + missing epsilon
(Sage#423).

quant_per_block.py:39,42 does `tl.load(..., mask=...)` WITHOUT `other=` feeding
`tl.max(tl.abs(x))` (Triton: masked lanes are *undefined*), and computes
`scale = max/127.` with no epsilon (its quant_per_thread sibling has +1e-7):
  (a) deterministic: an all-zero K block yields scale == 0.0, i.e. the kernel
      then performs x/0.0 (0/0 -> NaN) on int8 conversion -> UB. REPRODUCED iff
      any scale is 0.0;
  (b) tail observation: L=100 (not a multiple of BLKQ=128) with a tiny tail:
      if the measured q_scale exceeds the true max/127, undefined masked lanes
      poisoned the reduction. If equal, the allocator happened to hand back
      zeros -> reported NOT OBSERVED (honest; spec-UB either way).

GPU required (NVIDIA). Markers: [REPRODUCED] / [NOT OBSERVED] / [SKIPPED].
"""
import sys
import torch

def main() -> int:
    if not torch.cuda.is_available():
        print("[SKIPPED] test5: no CUDA device")
        return 0
    import _sage_triton
    per_block_int8 = _sage_triton.load("quant_per_block").per_block_int8

    torch.manual_seed(0)
    reproduced = 0

    # (a) all-zero K -> scale must be > 0 (epsilon); audited code yields 0.0
    q = torch.randn(1, 4, 128, 64, device="cuda", dtype=torch.float16)
    k0 = torch.zeros(1, 4, 64, 64, device="cuda", dtype=torch.float16)
    _, _, _, k_scale = per_block_int8(q, k0)
    zeros = (k_scale == 0).sum().item()
    bug_a = zeros > 0
    reproduced += bug_a
    print(f"[{'REPRODUCED' if bug_a else 'NOT OBSERVED'}] A5a zero-scale (no epsilon): "
          f"{zeros}/{k_scale.numel()} scales == 0.0 -> in-kernel x/0.0 (0/0 NaN -> int8 UB)")

    # (b) tail lanes: L=100, tail rows ~0 -> true scale ~ tiny; measured > true => poisoned
    L = 100
    qt = torch.randn(1, 4, L, 64, device="cuda", dtype=torch.float16) * 0.01
    _, q_scale, _, _ = per_block_int8(qt, qt)
    measured = q_scale[0, :, 0]                                 # (H,) single block for L=100
    # kernel does x *= sm_scale with sm_scale = head_dim**-0.5 * 1.44269504 (log2e)
    # before max/127 (quant_per_block.py:41,79,87); reference must match it.
    sm = (64 ** -0.5) * 1.44269504
    true_per_h = (qt.abs().amax(dim=(0, 2, 3)) / 127.0) * sm    # (H,) over valid rows only
    poisoned = (measured > true_per_h * 1.01).any().item()
    reproduced += poisoned
    print(f"[{'REPRODUCED' if poisoned else 'NOT OBSERVED'}] A5b tail lanes into tl.max: "
          f"measured={measured.tolist()} vs true(valid rows)={true_per_h.tolist()} "
          f"(L={L} not multiple of BLKQ=128)")

    print(f"-> A5: {reproduced}/2 reproduced")
    return reproduced

if __name__ == "__main__":
    sys.exit(main())
