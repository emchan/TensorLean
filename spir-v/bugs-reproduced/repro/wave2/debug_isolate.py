"""Isolate what makes causal tails wrong: H=1 vs H=2, guard patch vs not."""
import importlib.util
import pathlib
import numpy as np
import torch

spec = importlib.util.spec_from_file_location("fa", str(pathlib.Path(__file__).resolve().parents[2] / "vendor" / "triton" / "06-fused-attention.py"))
fa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fa)

DEVICE = "cuda"
SM = 0.5
orig_empty = torch.empty
MAGIC = 31337.0


def make(B, H, L, D, seed, std=0.5):
    g = torch.Generator(device="cpu").manual_seed(seed)
    t = lambda: torch.randn((B, H, L, D), generator=g).to(DEVICE).half() * std
    return t(), t(), t()


def run(label, B, H, L, use_patch, causal=True):
    if use_patch:
        def guarded(shape, **kw):
            if (isinstance(shape, tuple) and len(shape) == 3
                    and kw.get("dtype") == torch.float32 and str(kw.get("device", "")).startswith("cuda")):
                n = int(np.prod(shape))
                big = orig_empty(n + 8192, dtype=torch.float32, device=kw["device"])
                big.fill_(MAGIC)
                return big[:n].reshape(shape)
            return orig_empty(shape, **kw)
        torch.empty = guarded
    try:
        q, k, v = make(B, H, L, 64, seed=L * 7 + int(causal))
        out = fa.attention(q, k, v, causal, SM, False)
        torch.cuda.synchronize()
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=SM)
        e = (out.float() - ref.float()).abs().amax(dim=-1)[0]  # head0 per row
        bad = (e > 1e-2).nonzero().flatten().tolist()
        print(f"{label}: max_err={float((out.float()-ref.float()).abs().max()):.3e} "
              f"bad_rows(head0)={bad[:10]} count={len(bad)}")
    finally:
        torch.empty = orig_empty


L = 100
run(f"L={L} H=1 no-patch causal", 1, 1, L, False, True)
run(f"L={L} H=2 no-patch causal", 1, 2, L, False, True)
run(f"L={L} H=1 patch    causal", 1, 1, L, True, True)
run(f"L={L} H=2 patch    causal", 1, 2, L, True, True)
run(f"L={L} H=1 patch   noncausal", 1, 1, L, True, False)
run(f"L={L} H=2 patch   noncausal", 1, 2, L, True, False)
run(f"L={L} H=2 no-patch noncausal", 1, 2, L, False, False)
