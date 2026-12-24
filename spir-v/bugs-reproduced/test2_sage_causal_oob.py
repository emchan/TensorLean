#!/usr/bin/env python3
"""BUGS.md A2 — SageAttention causal OOB k_scale load (Sage#418).

attn_qk_int8_per_block_causal.py STAGE-2 does not clamp `hi` to kv_len and
loads k_scale UNMASKED, so when 1 <= seqlen % 128 <= 64 (including S=64) the
second block iteration reads past the scale tensor. We expose the OOB read by
placing NaN scales in the NEXT head: at S=64 the garbage NaN index poisons
head 0 (100% NaN); at S=128 (aligned) head 0 must stay clean.
GPU required (NVIDIA). Markers: [REPRODUCED] / [NOT OBSERVED] / [SKIPPED].
"""
import sys
import torch

def main() -> int:
    if not torch.cuda.is_available():
        print("[SKIPPED] test2: no CUDA device")
        return 0
    import _sage_triton
    causal_fwd = _sage_triton.load("attn_qk_int8_per_block_causal").forward

    torch.manual_seed(0)
    B, H, D = 1, 2, 64
    reproduced = 0
    for S in (64, 128):
        q = torch.randint(-10, 10, (B, H, S, D), device="cuda", dtype=torch.int8)
        k = torch.randint(-10, 10, (B, H, S, D), device="cuda", dtype=torch.int8)
        v = torch.randn((B, H, S, D), device="cuda", dtype=torch.float16)
        q_scale = torch.full((B, H, (S + 127) // 128), 0.01, device="cuda", dtype=torch.float32)
        k_scale = torch.full((B, H, (S + 63) // 64), 0.01, device="cuda", dtype=torch.float32)
        k_scale[:, 1, :] = float("nan")   # adjacent head holds NaN scales
        out, _lse = causal_fwd(q, k, v, q_scale, k_scale, tensor_layout="HND")  # returns (o, lse)
        head0_nans = out[:, 0].isnan().sum().item()
        if S == 64:
            bug = head0_nans > 0
            reproduced += bug
            print(f"[{'REPRODUCED' if bug else 'NOT OBSERVED'}] A2 S=64 "
                  f"(seqlen%128 in [1,64]): head0 NaNs={head0_nans} "
                  f"(expected >0: OOB k_scale index reads the NaN head)")
        else:
            print(f"[{'CONTROL' if head0_nans == 0 else 'UNEXPECTED'}] A2 S=128 "
                  f"(aligned): head0 NaNs={head0_nans} (expected 0)")

    print(f"-> A2: {reproduced}/1 reproduced")
    return reproduced

if __name__ == "__main__":
    sys.exit(main())
