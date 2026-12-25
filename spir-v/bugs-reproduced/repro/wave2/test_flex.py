"""Target 4: flex_attention differential tests vs MATH oracle (target 2).

Run: python3 test_flex.py [names...]
Covers: mask_mod boundary tiles (block tails), causal diagonal at tile edges,
GQA, seqlen not multiple of block size, non-square, all-masked rows, decode
(q_len small), score_mod, fwd+bwd vs float64 reference.
"""

import sys

import numpy as np
import torch
import torch.nn.functional as F

from oracle import ref_attention, max_err

from torch.nn.attention.flex_attention import (
    create_block_mask,
    flex_attention,
)

DEVICE = "cuda"
SM_SCALE = 0.5

# ---------------------------------------------------------------------------
# references
# ---------------------------------------------------------------------------


def call_flex(q, k, v, *, causal=False, mask_fn=None, scale=None, score_mod=None,
              block_size=128):
    """torch 2.14 API: mask_mod -> create_block_mask -> block_mask kwarg."""
    enable_gqa = q.shape[1] != k.shape[1]
    bm = None
    if mask_fn is not None or causal:
        fn = mask_fn if mask_fn is not None else (lambda b, h, m, n: m >= n)
        bm = create_block_mask(fn, q.shape[0], q.shape[1], q.shape[2], k.shape[2],
                               device=q.device, BLOCK_SIZE=block_size, _compile=True)
    return flex_attention(q, k, v, score_mod=score_mod, block_mask=bm, scale=scale,
                         enable_gqa=enable_gqa)


def ref_fwd_bwd(q, k, v, *, mask_fn=None, is_causal=False, scale=None):
    """float64 reference fwd + analytic bwd. mask_fn(b,h,m,n)->bool tensorized."""
    q64 = q.detach().double()
    k64 = k.detach().double()
    v64 = v.detach().double()
    B, H, L, D = q64.shape
    Hkv = k64.shape[1]
    S = k64.shape[2]
    if scale is None:
        scale = 1.0 / np.sqrt(D)
    if H != Hkv:
        g = H // Hkv
        k64e = k64.repeat_interleave(g, dim=1)
        v64e = v64.repeat_interleave(g, dim=1)
    else:
        k64e, v64e = k64, v64
    scores = torch.matmul(q64, k64e.transpose(-2, -1)) * scale
    if mask_fn is not None:
        bidx = torch.arange(B, device=q.device)[:, None, None, None]
        hidx = torch.arange(H, device=q.device)[None, :, None, None]
        midx = torch.arange(L, device=q.device)[None, None, :, None]
        nidx = torch.arange(S, device=q.device)[None, None, None, :]
        keep = mask_fn(bidx, hidx, midx, nidx)
        scores = torch.where(keep, scores, float("-inf"))
    elif is_causal:
        keep = torch.tril(torch.ones((L, S), dtype=torch.bool, device=q.device))
        scores = torch.where(keep, scores, float("-inf"))
    # softmax (torch semantics: all -inf row -> 0)
    rowmax = scores.amax(dim=-1, keepdim=True)
    allni = torch.isneginf(rowmax)
    scores = scores - rowmax
    p = scores.exp()
    p = p / p.sum(dim=-1, keepdim=True)
    out = torch.matmul(p, v64e)
    out = torch.where(allni, torch.zeros_like(out), out)
    # analytic grads
    return out, p, v64e, k64e, scale



def grads_vs_ref(q, k, v, out, dout, *, mask_fn=None, is_causal=False, scale=None):
    """Analytic float64 grads for flex inputs (mask via mask_fn or causal)."""
    import numpy as np
    q64 = q.detach().double()
    k64 = k.detach().double()
    v64 = v.detach().double()
    do64 = dout.detach().double()
    B, H, L, D = q64.shape
    Hkv = k64.shape[1]
    S = k64.shape[2]
    if scale is None:
        scale = D ** -0.5
    if H != Hkv:
        k64e = k64.repeat_interleave(H // Hkv, dim=1)
        v64e = v64.repeat_interleave(H // Hkv, dim=1)
    else:
        k64e, v64e = k64, v64
    scores = torch.matmul(q64, k64e.transpose(-2, -1)) * scale
    if mask_fn is not None:
        bidx = torch.arange(B, device=q.device)[:, None, None, None]
        hidx = torch.arange(H, device=q.device)[None, :, None, None]
        midx = torch.arange(L, device=q.device)[None, None, :, None]
        nidx = torch.arange(S, device=q.device)[None, None, None, :]
        keep = mask_fn(bidx, hidx, midx, nidx)
        scores = torch.where(keep, scores, float("-inf"))
    elif is_causal:
        keep = torch.tril(torch.ones((L, S), dtype=torch.bool, device=q.device))
        scores = torch.where(keep, scores, float("-inf"))
    rowmax = scores.amax(dim=-1, keepdim=True)
    allni = torch.isneginf(rowmax)
    scores = scores - rowmax
    p = scores.exp()
    p = p / p.sum(dim=-1, keepdim=True)
    out_ref = torch.matmul(p, v64e)
    out_ref = torch.where(allni, torch.zeros_like(out_ref), out_ref)
    dv_e = torch.matmul(p.transpose(-2, -1), do64)  # [B,H,S,D]
    dp = torch.matmul(do64, v64e.transpose(-2, -1))
    delta = (out_ref * do64).sum(dim=-1, keepdim=True)
    ds = p * (dp - delta)
    dq = torch.matmul(ds, k64e) * scale
    dk_e = torch.matmul(ds.transpose(-2, -1), q64) * scale  # [B,H,S,D]
    if H != Hkv:
        g = H // Hkv
        dk = dk_e.reshape(B, Hkv, g, S, D).sum(dim=2)
        dv = dv_e.reshape(B, Hkv, g, S, D).sum(dim=2)
    else:
        dk, dv = dk_e, dv_e
    return out_ref, dq, dk, dv


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

RESULTS = {}


def case(name, fn):
    try:
        err = fn()
        RESULTS[name] = err
        print(f"  [PASS] {name}: max_err={err}")
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        RESULTS[name] = f"EXC {type(e).__name__}: {e}"
        print(f"  [FAIL] {name}: {type(e).__name__}: {e}")


def make(B, H, Hkv, L, S, D, seed=0, std=0.5, dtype=torch.float32):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn((B, H, L, D), generator=g) * std).to(DEVICE, dtype)
    k = (torch.randn((B, Hkv, S, D), generator=g) * std).to(DEVICE, dtype)
    v = (torch.randn((B, Hkv, S, D), generator=g) * std).to(DEVICE, dtype)
    return q, k, v


def fwd_case(name, B, H, Hkv, L, S, D, *, causal=False, mask_fn=None, scale=None,
             dtype=torch.float32, atol=None, block_size=128):
    def run():
        q, k, v = make(B, H, Hkv, L, S, D, seed=hash(name) % 10000, dtype=dtype)
        out = call_flex(q, k, v, causal=causal, mask_fn=mask_fn, scale=scale,
                        block_size=block_size)
        torch.cuda.synchronize()
        ref, *_ = ref_fwd_bwd(q, k, v, mask_fn=None if causal else mask_fn,
                              is_causal=causal, scale=scale)
        if dtype != torch.float32:
            ref = ref.to(dtype).double()
        e, nan_mis = max_err(out.double().cpu().numpy(), ref.cpu().numpy())
        assert not nan_mis, "NaN pattern mismatch"
        tol = atol if atol is not None else (0.02 if dtype == torch.float32 else 0.05)
        assert e <= tol, f"max_err {e:.3e} > {tol}"
        return e
    case(name, run)


def bwd_case(name, B, H, Hkv, L, S, D, *, causal=False, mask_fn=None, scale=None,
             dtype=torch.float32, atol=None, block_size=128):
    def run():
        q, k, v = make(B, H, Hkv, L, S, D, seed=hash(name) % 10000, dtype=dtype)
        q.requires_grad_(True); k.requires_grad_(True); v.requires_grad_(True)
        out = call_flex(q, k, v, causal=causal, mask_fn=mask_fn, scale=scale,
                        block_size=block_size)
        dout = torch.randn_like(out)
        out.backward(dout)
        torch.cuda.synchronize()
        ref_out, dq_r, dk_r, dv_r = grads_vs_ref(
            q, k, v, out, dout,
            mask_fn=None if causal else mask_fn, is_causal=causal, scale=scale)
        errs = []
        e0, nm0 = max_err(out.detach().double().cpu().numpy(), ref_out.cpu().numpy())
        assert not nm0
        errs.append(e0)
        for got, want, nm in ((q.grad, dq_r, "dq"), (k.grad, dk_r, "dk"), (v.grad, dv_r, "dv")):
            e, m = max_err(got.detach().double().cpu().numpy(), want.cpu().numpy())
            assert not m, f"{nm} NaN pattern"
            errs.append(e)
        tol = atol if atol is not None else (0.02 if dtype == torch.float32 else 0.06)
        worst = max(errs)
        assert worst <= tol, f"errs={['%.3e' % x for x in errs]} tol={tol}"
        return worst
    case(name, run)


def main():
    names = sys.argv[1:] or ["all"]
    sel = lambda n: "all" in names or n in names  # noqa: E731

    if sel("causal_edges"):
        print("== causal, tile-edge seqlens (BLOCK=128 boundaries) ==")
        for L in (127, 128, 129, 255, 256, 257):
            fwd_case(f"f causal L={L}", 2, 4, 4, L, L, 64, causal=True)
        for L in (127, 128, 129):
            bwd_case(f"b causal L={L}", 2, 4, 4, L, L, 64, causal=True)

    if sel("tails"):
        print("== non-square + seqlen tails (q != kv) ==")
        for (L, S) in ((17, 31), (127, 129), (129, 127), (1, 127), (127, 1), (200, 65)):
            fwd_case(f"f {L}x{S} plain", 1, 2, 2, L, S, 64)
            fwd_case(f"f {L}x{S} causal", 1, 2, 2, L, S, 64, causal=True)
        bwd_case("b 127x129 causal", 1, 2, 2, 127, 129, 64, causal=True)
        bwd_case("b 129x127 causal", 1, 2, 2, 129, 127, 64, causal=True)
        bwd_case("b 17x31 plain", 1, 2, 2, 17, 31, 64)

    if sel("maskmods"):
        print("== custom mask_mod: boundary tiles, diagonal, blocks ==")
        # diagonal-only mask
        fwd_case("f diag-only L=129", 1, 2, 2, 129, 129, 64,
                 mask_fn=lambda b, h, m, n: m == n)
        # banded mask with width crossing block boundary
        fwd_case("f band +-70 L=130", 1, 2, 2, 130, 130, 64,
                 mask_fn=lambda b, h, m, n: (m - n).abs() <= 70)
        fwd_case("f band +-70 L=257", 1, 2, 2, 257, 257, 64,
                 mask_fn=lambda b, h, m, n: (m - n).abs() <= 70)
        # sparse block pattern: every other 64-block (block-aligned mask)
        fwd_case("f alt-64-blocks L=256", 1, 2, 2, 256, 256, 64,
                 mask_fn=lambda b, h, m, n: (m // 64) % 2 == (n // 64) % 2)
        # head-dependent mask
        fwd_case("f head-dep L=130", 2, 4, 4, 130, 130, 64,
                 mask_fn=lambda b, h, m, n: (h % 2 == 0) | (m >= n))
        # all-masked row inside otherwise-fine mask
        fwd_case("f row3 masked L=130", 1, 2, 2, 130, 130, 64,
                 mask_fn=lambda b, h, m, n: m != 3)
        bwd_case("b band +-70 L=130", 1, 2, 2, 130, 130, 64,
                 mask_fn=lambda b, h, m, n: (m - n).abs() <= 70)

    if sel("gqa"):
        print("== GQA ==")
        fwd_case("f gqa H=8 Hkv=2 L=129", 2, 8, 2, 129, 129, 64, causal=True)
        fwd_case("f gqa H=8 Hkv=1 L=130", 2, 8, 1, 130, 130, 64)
        bwd_case("b gqa H=8 Hkv=2 L=129", 2, 8, 2, 129, 129, 64, causal=True)

    if sel("dtypes"):
        print("== dtypes / head dims ==")
        for dt, tol in ((torch.float16, 0.05), (torch.bfloat16, 0.08)):
            fwd_case(f"f causal fp16 L=130" if dt == torch.float16 else f"f causal bf16 L=130",
                     2, 4, 4, 130, 130, 64, causal=True, dtype=dt, atol=tol)
        for D in (16, 32, 96, 128, 256):
            fwd_case(f"f causal D={D} L=129", 1, 2, 2, 129, 129, D, causal=True)
            bwd_case(f"b causal D={D} L=129", 1, 2, 2, 129, 129, D, causal=True)

    if sel("scoremod"):
        print("== score_mod ==")
        q, k, v = make(1, 2, 2, 130, 130, 64, seed=5)

        def run():
            # relative position bias score_mod: score + ((m-n) clip)
            def sm(score, b, h, m, n):
                return score + (m - n).clamp(-4, 4).to(score.dtype) * 0.1
            out = call_flex(q, k, v, score_mod=sm)
            torch.cuda.synchronize()

            def mf(b, h, m, n):
                return torch.ones_like(m * n, dtype=torch.bool)  # no mask; bias handled below
            # reference with bias folded into scores manually
            q64, k64, v64 = q.double(), k.double(), v.double()
            scores = q64 @ k64.transpose(-2, -1) * (64 ** -0.5)
            idx_m = torch.arange(130, device=q.device)
            idx_n = torch.arange(130, device=q.device)
            bias = (idx_m[:, None] - idx_n[None, :]).clamp(-4, 4) * 0.1
            scores = scores + bias
            p = torch.softmax(scores, dim=-1)
            ref = p @ v64
            e, nm = max_err(out.double().cpu().numpy(), ref.cpu().numpy())
            assert not nm and e < 0.02, f"err={e}"
            return e
        case("score_mod relpos bias", run)

    if sel("decode"):
        print("== decode-style (tiny q) ==")
        for L in (1, 3, 17):
            fwd_case(f"f decode q={L} kv=129 causal", 2, 4, 4, L, 129, 64, causal=True)
            fwd_case(f"f decode q={L} kv=129 plain", 2, 4, 4, L, 129, 64)
        bwd_case("b decode q=3 kv=129 causal", 2, 4, 4, 3, 129, 64, causal=True)

    if sel("extremes"):
        print("== extreme values ==")
        # large additive score_mod (logit magnitudes +-1e4)
        q, k, v = make(1, 2, 2, 130, 130, 64, seed=7, std=30.0)

        def run():
            out = call_flex(q, k, v, causal=True)
            torch.cuda.synchronize()
            ref, *_ = ref_fwd_bwd(q, k, v, is_causal=True)
            e, nm = max_err(out.double().cpu().numpy(), ref.cpu().numpy())
            assert not nm, "NaN pattern"
            assert e < 0.05, f"err={e}"
            return e
        case("extreme std=30 causal", run)
        # all-masked-everything via mask_mod
        q, k, v = make(1, 2, 2, 130, 130, 64, seed=8)

        def run2():
            out = call_flex(q, k, v, mask_fn=lambda b, h, m, n: m < 0)
            torch.cuda.synchronize()
            e = float(out.abs().max())
            assert e == 0.0, f"all-masked output not 0: {e}"
            return 0.0
        case("all-masked -> 0", run2)

    print("\n==== FLEX SUMMARY ====")
    for k_, v_ in RESULTS.items():
        print(f"  {k_}: {v_}")
    bad = [k_ for k_, v_ in RESULTS.items() if not isinstance(v_, float) or v_ > 0.05]
    print(f"non-passing: {len(bad)}/{len(RESULTS)}: {bad}")


if __name__ == "__main__":
    main()
