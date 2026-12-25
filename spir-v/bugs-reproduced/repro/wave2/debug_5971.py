"""Verify #5971 mechanism: fp16 pre-scaling of K in backward.

Prediction: with sm_scale = 2*ln2, arg_k = k * (2*ln2 * 1.44269504...) = k*2
(exact power of 2 in fp16) -> backward p accurate -> gradient error drops from
~0.27 to fp16-noise ~0.02. With sm_scale=0.5, arg_k = k*0.7213 rounds to fp16
ulp(54.8)=0.031 -> ~1% p error -> grad error ~0.27.
"""
import importlib.util
import pathlib
import torch

spec = importlib.util.spec_from_file_location("fa", str(pathlib.Path(__file__).resolve().parents[2] / "vendor" / "triton" / "06-fused-attention.py"))
fa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fa)

DEVICE = "cuda"
N, D, H, Z = 1024, 64, 2, 1


def ref_all(q, k, v, dout, scale, causal=True):
    q64, k64, v64, do64 = (t.detach().double() for t in (q, k, v, dout))
    scores = q64 @ k64.transpose(-2, -1) * scale
    if causal:
        scores = scores.masked_fill(
            ~torch.tril(torch.ones(N, N, dtype=torch.bool, device=DEVICE)), float("-inf"))
    p = torch.softmax(scores, dim=-1)
    out = p @ v64
    dv = p.transpose(-2, -1) @ do64
    dp = do64 @ v64.transpose(-2, -1)
    delta = (out * do64).sum(-1, keepdim=True)
    ds = p * (dp - delta)
    dq = ds @ k64 * scale
    dk = ds.transpose(-2, -1) @ q64 * scale
    return out, dq, dk, dv


def build():
    torch.manual_seed(20)
    q = (torch.empty((Z, H, N, D), dtype=torch.float16, device=DEVICE).normal_(0, 0.5))
    q[0, 1, 4, :] = 0
    q[0, 1, 4, 0] = 1
    q[0, 1, 4, 1] = 1
    q.requires_grad_()
    k = (torch.empty((Z, H, N, D), dtype=torch.float16, device=DEVICE).normal_(0, 0.5))
    k[0, 1, :, :] = 0
    k[0, 1, 0, 1] = 76
    k[0, 1, 4, 0] = 171875000 / 2254211
    k.requires_grad_()
    v = (torch.empty((Z, H, N, D), dtype=torch.float16, device=DEVICE).normal_(0, 0.5).requires_grad_())
    return q, k, v


for scale, label in ((0.5, "sm_scale=0.5 (arg_k=k*0.7213 -> fp16 rounding)"),
                     (2 * 0.6931471805599453, "sm_scale=2*ln2 (arg_k=k*2 exact in fp16)")):
    q, k, v = build()
    dout = torch.randn_like(q)
    ref_out, rdq, rdk, rdv = ref_all(q, k, v, dout, scale)
    out = fa.attention(q, k, v, True, scale, False)
    out.backward(dout)
    errs = {
        "out": float((out.detach().double() - ref_out).abs().max()),
        "dq": float((q.grad.double() - rdq).abs().max()),
        "dk": float((k.grad.double() - rdk).abs().max()),
        "dv": float((v.grad.double() - rdv).abs().max()),
    }
    rels = {n: errs[n] / float(w.abs().max())
            for n, w in (("out", ref_out), ("dq", rdq), ("dk", rdk), ("dv", rdv))}
    print(f"{label}")
    print(f"   abs errs: " + " ".join(f"{n}={e:.4f}" for n, e in errs.items()))
    print(f"   rel errs: " + " ".join(f"{n}={r:.2e}" for n, r in rels.items()))
    torch.cuda.synchronize()
