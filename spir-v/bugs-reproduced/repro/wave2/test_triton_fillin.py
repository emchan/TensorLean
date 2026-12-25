"""Fill-in tests for target 1: remaining sanity/shapes, HEAD_DIM=16, retcount,
cross-batch aliasing, store-race determinism, fp8."""
import importlib.util
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from oracle import ref_attention

spec = importlib.util.spec_from_file_location("fa", str(pathlib.Path(__file__).resolve().parents[2] / "vendor" / "triton" / "06-fused-attention.py"))
fa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fa)

DEVICE = "cuda"
SM = 0.5
OUT = []


def rec(tag, val):
    print(f"  >> {tag}: {val}")
    OUT.append((tag, val))


def make(B, H, L, D, seed, std=0.5):
    g = torch.Generator(device="cpu").manual_seed(seed)
    t = lambda: torch.randn((B, H, L, D), generator=g).to(DEVICE).half() * std
    return t(), t(), t()


def fb(B, H, L, D, causal, seed, atol=0.03):
    q, k, v = make(B, H, L, D, seed)
    q.requires_grad_(True); k.requires_grad_(True); v.requires_grad_(True)
    out = fa.attention(q, k, v, causal, SM, False)
    dout = torch.randn_like(out)
    out.backward(dout)
    torch.cuda.synchronize()
    # f64 analytic ref (reuse debug_triton's ref_all style)
    q64, k64, v64, do64 = (t.detach().double() for t in (q, k, v, dout))
    scores = q64 @ k64.transpose(-2, -1) * SM
    if causal:
        Lq = q.shape[2]
        scores = scores.masked_fill(
            ~torch.tril(torch.ones(Lq, k.shape[2], dtype=torch.bool, device=DEVICE)), float("-inf"))
    p = torch.softmax(scores, dim=-1)
    ref_out = p @ v64
    dv = p.transpose(-2, -1) @ do64
    dp = do64 @ v64.transpose(-2, -1)
    delta = (ref_out * do64).sum(-1, keepdim=True)
    ds = p * (dp - delta)
    dq = ds @ k64 * SM
    dk = ds.transpose(-2, -1) @ q64 * SM
    errs = [float((out.detach().double() - ref_out).abs().max()),
            float((q.grad.double() - dq).abs().max()),
            float((k.grad.double() - dk).abs().max()),
            float((v.grad.double() - dv).abs().max())]
    ok = max(errs) <= atol
    return ok, errs


print("== sanity remainder (causal first per key) ==")
for causal in (True, False):
    for (B, H, L, D) in [(1, 4, 1024, 128), (2, 4, 4096, 128), (1, 2, 128, 64), (2, 8, 1024, 64)]:
        try:
            ok, errs = fb(B, H, L, D, causal, seed=L + D + int(causal) + 7)
            rec(f"sanity causal={causal} {B}x{H}x{L}x{D}", f"{'ok' if ok else 'BAD'} {['%.3e' % e for e in errs]}")
        except Exception as e:  # noqa: BLE001
            rec(f"sanity causal={causal} {B}x{H}x{L}x{D}", f"EXC {type(e).__name__}: {str(e)[:90]}")

print("== shapes D=32/64/128/256 (D=16 expected static_assert EXC) ==")
for D in (16, 32, 256):
    for causal in (True, False):
        try:
            ok, errs = fb(1, 2, 512, D, causal, seed=D * 5 + int(causal))
            rec(f"shapes D={D} causal={causal}", f"{'ok' if ok else 'BAD'} {['%.3e' % e for e in errs]}")
        except Exception as e:  # noqa: BLE001
            rec(f"shapes D={D} causal={causal}", f"EXC {type(e).__name__}: {str(e)[:110]}")

print("== backward return count (upstream #7666, fixed grad shape) ==")
q, k, v = make(1, 1, 128, 64, seed=1)
q.requires_grad_()
out = fa.attention(q, k, v, True, SM, False)
try:
    out.backward(torch.ones_like(out))
    rec("retcount", f"backward OK, grad shape {tuple(q.grad.shape)}")
except Exception as e:  # noqa: BLE001
    rec("retcount", f"EXC {type(e).__name__}: {str(e)[:140]}")

print("== cross-batch aliasing: B=2 H=1 L=100 (predict batch1 rows0..27 corrupted) ==")
q, k, v = make(2, 1, 100, 64, seed=3)
out = fa.attention(q, k, v, True, SM, False)
torch.cuda.synchronize()
ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, scale=SM)
e = (out.float() - ref.float()).abs().amax(dim=-1)  # [B, L]
bad0 = (e[0] > 1e-2).nonzero().flatten().tolist()
bad1 = (e[1] > 1e-2).nonzero().flatten().tolist()
rec("batch-aliasing", f"batch0 bad rows={bad0[:6]}({len(bad0)}) batch1 bad rows={bad1[:6]}({len(bad1)}) "
                      f"-> {'CONFIRMED cross-batch aliasing' if (not bad0 and bad1) else 'pattern unexpected'}")

print("== aliasing race determinism (5 runs, L=100 H=2 causal) ==")
q, k, v = make(1, 2, 100, 64, seed=3)
outs = []
for _ in range(5):
    o = fa.attention(q, k, v, True, SM, False)
    torch.cuda.synchronize()
    outs.append(o.clone())
diffs = [float((outs[i] - outs[0]).abs().max()) for i in range(1, 5)]
rec("race-determinism", f"run-to-run max diffs vs run0 = {diffs}")

print("== fp8_e5m2 forward (provider path) ==")
try:
    q, k, v = make(2, 4, 128, 64, seed=9)
    q8 = q.to(torch.float8_e5m2)
    k8 = k.to(torch.float8_e5m2)
    v8 = v.permute(0, 1, 3, 2).contiguous().permute(0, 1, 3, 2).to(torch.float8_e5m2)
    out = fa.attention(q8, k8, v8, False, SM, False)
    torch.cuda.synchronize()
    scores = torch.matmul(q.float(), k.float().transpose(2, 3)) * SM
    ref = torch.matmul(torch.softmax(scores, dim=-1), v.float())
    err = float((out.float() - ref).abs().max())
    rec("fp8 fwd", f"ran, max_err vs f32 ref = {err:.3e} (atol fp8 ~0.125)")
except Exception as e:  # noqa: BLE001
    rec("fp8 fwd", f"EXC {type(e).__name__}: {str(e)[:140]}")

print("\n==== FILLIN DONE ====")
for t, v in OUT:
    print(f"  {t}: {v}")
