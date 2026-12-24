#!/usr/bin/env python3
"""BUGS.md A3 — SageAttention causal: documented precondition, missing guard.

core.py documents causal as "Only applicable when qo_len == kv_len" (6x), and
the non-varlen Triton kernel enforces it (assert at
attn_qk_int8_per_block_causal.py:150). The varlen sibling has NO assert at all
(0 asserts in the file) and no dispatch-level guard exists, so decode shapes
(qo != kv) silently get a top-left mask instead of raising or matching
PyTorch SDPA's bottom-right alignment.

  (a) control: non-varlen kernel with qo=1,kv=8 MUST raise AssertionError;
  (b) varlen kernel with qo=1,kv=8: expected = raise (contract) or match
      SDPA bottom-right; actual = silent top-left result -> REPRODUCED.

GPU required (NVIDIA). Markers: [REPRODUCED] / [NOT OBSERVED] / [SKIPPED].
"""
import sys
import torch
import torch.nn.functional as F

def main() -> int:
    if not torch.cuda.is_available():
        print("[SKIPPED] test3: no CUDA device")
        return 0
    import _sage_triton
    causal_fwd = _sage_triton.load("attn_qk_int8_per_block_causal").forward
    varlen_fwd = _sage_triton.load("attn_qk_int8_per_block_causal_varlen").forward

    torch.manual_seed(0)
    D = 64
    reproduced = 0

    # (a) non-varlen guard present?
    q = torch.randint(-10, 10, (1, 1, 1, D), device="cuda", dtype=torch.int8)
    k = torch.randint(-10, 10, (1, 1, 8, D), device="cuda", dtype=torch.int8)
    v = torch.randn((1, 1, 8, D), device="cuda", dtype=torch.float16)
    q_scale = torch.full((1, 1, 1), 0.01, device="cuda", dtype=torch.float32)
    k_scale = torch.full((1, 1, 1), 0.01, device="cuda", dtype=torch.float32)
    try:
        causal_fwd(q, k, v, q_scale, k_scale, tensor_layout="HND")
        print("[UNEXPECTED] A3a non-varlen: NO assert fired (guard missing here too)")
    except AssertionError:
        print("[CONTROL] A3a non-varlen raises AssertionError as intended (guard present)")

    # (b) varlen with qo=1, kv=8: should raise (or match SDPA); does neither
    qv = torch.randint(-10, 10, (1, 1, D), device="cuda", dtype=torch.int8)   # (total_q, H, D)
    kv = torch.randint(-10, 10, (8, 1, D), device="cuda", dtype=torch.int8)   # (total_k, H, D)
    vv = torch.full((8, 1, D), -10.0, device="cuda", dtype=torch.float16)
    vv[0] = 10.0                    # only key 0 is "good" -> top-left vs bottom-right differ hugely
    cu_q = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, 8], device="cuda", dtype=torch.int32)
    q_s = torch.full((1, 1), 0.01, device="cuda", dtype=torch.float32)
    k_s = torch.full((2, 1), 0.01, device="cuda", dtype=torch.float32)  # padded: avoids A2-OOB masking the result
    cu_qs = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    cu_ks = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    raised = False
    guard_msg = ""
    try:
        out = varlen_fwd(qv, kv, vv, cu_q, cu_k, 1, q_s, k_s, cu_qs, cu_ks)
    except AssertionError as e:
        raised = True
        guard_msg = str(e)
    if raised:
        is_qo_kv_guard = "qo_len and kv_len" in guard_msg
        tag = "NOT OBSERVED" if is_qo_kv_guard else "CHECK"
        print(f"[{tag}] A3b varlen: AssertionError: {guard_msg!r} "
              + ("(the intended qo==kv guard)" if is_qo_kv_guard
                  else "(DIFFERENT assertion - not the missing guard; see verdict)"))
    else:
        got = out[0, 0].float().mean().item()
        # Analytic expectations (logits ~0 => softmax ~uniform over ALLOWED keys):
        top_left_mean = 10.0                             # attend only key 0
        bottom_right_mean = (10.0 + 7 * (-10.0)) / 8     # -7.5: FA/cuDNN/vLLM decode convention
        matches_top_left = abs(got - top_left_mean) < 1.0
        # Sibling non-varlen kernel raises for this exact shape (a3a CONTROL), the
        # docstrings say "only applicable when qo_len == kv_len" -> varlen accepting
        # it silently and producing top-left output is the bug (decode shapes would
        # attend 1 key instead of 8 under the ecosystem bottom-right convention).
        reproduced += int(matches_top_left)
        print(f"[{'REPRODUCED' if matches_top_left else 'CHECK'}] A3b varlen qo=1,kv=8: "
              f"no raise; out mean={got:.3f} == top-left ({top_left_mean}) vs "
              f"bottom-right expectation ({bottom_right_mean}) — precondition unenforced "
              f"while the non-varlen sibling asserts")

    print(f"-> A3: {reproduced}/1 reproduced")
    return reproduced

if __name__ == "__main__":
    sys.exit(main())
