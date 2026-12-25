"""Target 3: cross-backend SDPA disagreement harness (MATH oracle vs FLASH vs CUDNN vs EFFICIENT).

Any disagreement between backends on identical inputs is a bug lead.
Run: python3 test_backends.py [names...]
"""

import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from oracle import ref_attention, max_err

DEVICE = "cuda"
RESULTS = {}

BACKENDS = {
    "MATH": [SDPBackend.MATH],
    "FLASH": [SDPBackend.FLASH_ATTENTION],
    "CUDNN": [SDPBackend.CUDNN_ATTENTION],
    "EFFICIENT": [SDPBackend.EFFICIENT_ATTENTION],
}


def run_backend(name, fn):
    try:
        with sdpa_kernel(BACKENDS[name]):
            return fn()
    except Exception as e:  # noqa: BLE001
        return e  # signal: raised


def gen(B, H, Hkv, L, S, D, dtype, seed=0, std=0.5):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn((B, H, L, D), generator=g) * std).to(DEVICE, dtype)
    k = (torch.randn((B, Hkv, S, D), generator=g) * std).to(DEVICE, dtype)
    v = (torch.randn((B, Hkv, S, D), generator=g) * std).to(DEVICE, dtype)
    return q, k, v


def report(name, errs, raises):
    """errs: {backend: float|None}; raises: {backend: str}"""
    RESULTS[name] = (errs, raises)
    parts = []
    for b in BACKENDS:
        if b in raises:
            parts.append(f"{b}=RAISE({raises[b][:40]})")
        elif errs.get(b) is None:
            parts.append(f"{b}=n/a")
        else:
            parts.append(f"{b}={errs[b]:.2e}")
    # pairwise spread among non-raising backends (vs MATH if present else first)
    vals = [(b, e) for b, e in errs.items() if e is not None]
    spread = ""
    if len(vals) > 1:
        ref_name = "MATH" if "MATH" in dict(vals) else vals[0][0]
        ref_e = dict(vals)[ref_name]
        worst = max(e for b, e in vals)
        spread = f" | worst-vs-MATH-ok" if worst <= 2e-2 else " | DIVERGENCE"
    print(f"  [{name}] " + " ".join(parts) + spread)


def case(name, B, H, Hkv, L, S, D, dtype=torch.float16, *, causal=False, mask=None,
         gqa=False, dropout=0.0, tol=2e-2, seed=0, nested=False):
    """Run identical inputs through all backends; compare to fp64 oracle (no dropout)."""
    if gqa:
        Hkv = Hkv
    q, k, v = gen(B, H, Hkv, L, S, D, dtype, seed=seed)

    # oracle (fp64) when no dropout
    if dropout == 0.0:
        ref = ref_attention(q.float().cpu().numpy(), k.float().cpu().numpy(),
                            v.float().cpu().numpy(),
                            attn_mask=(mask.cpu().numpy() if mask is not None else None),
                            is_causal=causal, scale=D ** -0.5)
        ref = torch.from_numpy(ref)
    else:
        ref = None

    def make_fn():
        def fn():
            return F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=mask,
                is_causal=causal,
                scale=D ** -0.5,
                dropout_p=dropout,
                enable_gqa=(H != Hkv),
            )
        return fn

    errs, raises = {}, {}
    outs = {}
    for b in BACKENDS:
        r = run_backend(b, make_fn())
        if isinstance(r, Exception):
            raises[b] = f"{type(r).__name__}: {r}"
        else:
            outs[b] = r
            if ref is not None:
                e, nm = max_err(r.float().cpu().numpy(), ref.numpy())
                errs[b] = float("inf") if nm else e
            else:
                errs[b] = None
    # pairwise: all vs MATH output directly (catches oracle-independent divergence)
    if "MATH" in outs:
        for b, o in outs.items():
            if b == "MATH":
                continue
            e, nm = max_err(o.float().cpu().numpy(), outs["MATH"].float().cpu().numpy())
            e = float("inf") if nm else e
            errs[b] = max(errs.get(b, 0.0), e) if errs.get(b) is not None else e
    report(name, errs, raises)
    return outs, errs, raises


def test_basic():
    print("== basic square shapes, fp16, causal/noncausal ==")
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for L in (17, 127, 129, 1024):
            for causal in (False, True):
                case(f"sq {dtype} L={L} causal={causal}", 2, 8, 8, L, L, 64, dtype,
                     causal=causal)


def test_nonsquare():
    print("== non-square q != kv (causal alignment is the classic divergence) ==")
    for dtype in (torch.float16, torch.float32):
        for (L, S) in ((127, 129), (129, 127), (17, 31), (1, 127), (127, 1), (2, 512)):
            for causal in (False, True):
                case(f"nsq {dtype} {L}x{S} causal={causal}", 2, 4, 4, L, S, 64, dtype,
                     causal=causal)


def test_headdims():
    print("== head dims at edges ==")
    for D in (16, 32, 64, 96, 128, 256):
        for causal in (True,):
            case(f"hd D={D} causal={causal}", 2, 4, 4, 129, 129, D, torch.float16,
                 causal=causal)


def test_gqa():
    print("== GQA ==")
    for (H, Hkv) in ((8, 2), (8, 1), (6, 3)):
        for causal in (False, True):
            for L in (127, 129):
                case(f"gqa {H}/{Hkv} L={L} causal={causal}", 2, H, Hkv, L, L, 64,
                     torch.float16, causal=causal, gqa=True)


def test_masks():
    print("== attn_mask variants + is_causal combined ==")
    L = 127
    q, k, v = gen(2, 4, 4, L, L, 64, torch.float16)
    bool_mask = (torch.rand((2, 4, L, L), generator=torch.Generator().manual_seed(1)) > 0.5).to(DEVICE)
    case("bool mask", 2, 4, 4, L, L, 64, torch.float16, mask=bool_mask)
    # all-False rows
    bm = torch.ones((2, 4, L, L), dtype=torch.bool, device=DEVICE)
    bm[:, :, 0, :] = False
    case("all-masked-row mask", 2, 4, 4, L, L, 64, torch.float16, mask=bm)
    # float additive mask
    fm = (torch.randn((2, 4, L, L), generator=torch.Generator().manual_seed(2)) * 4).to(DEVICE, torch.float16)
    case("float mask", 2, 4, 4, L, L, 64, torch.float16, mask=fm)
    # is_causal + attn_mask combined
    print("  -- is_causal + attn_mask combined --")
    for b in BACKENDS:
        try:
            with sdpa_kernel(BACKENDS[b]):
                F.scaled_dot_product_attention(q, k, v, attn_mask=bool_mask, is_causal=True,
                                               scale=64 ** -0.5)
            print(f"    {b}: ALLOWED both (no raise)")
            RESULTS[f"combined-{b}"] = "ALLOWED"
        except Exception as e:  # noqa: BLE001
            print(f"    {b}: raised {type(e).__name__}: {str(e)[:70]}")
            RESULTS[f"combined-{b}"] = f"raise {type(e).__name__}"


def test_dropout():
    print("== dropout determinism ==")
    L = 256
    q, k, v = gen(2, 4, 4, L, L, 64, torch.float16, seed=3)
    for b in ("MATH", "FLASH", "CUDNN", "EFFICIENT"):
        try:
            torch.manual_seed(1234)
            with sdpa_kernel(BACKENDS[b]):
                o1 = F.scaled_dot_product_attention(q, k, v, dropout_p=0.2, scale=64 ** -0.5)
            torch.manual_seed(1234)
            with sdpa_kernel(BACKENDS[b]):
                o2 = F.scaled_dot_product_attention(q, k, v, dropout_p=0.2, scale=64 ** -0.5)
            same = bool(torch.equal(o1, o2))
            nnan = int(torch.isnan(o1).sum())
            # fraction of dropped elements (dropout should zero some outputs rows? no - drops attn probs)
            print(f"    {b}: deterministic={same} NaNs={nnan}")
            RESULTS[f"dropout-{b}"] = (same, nnan)
        except Exception as e:  # noqa: BLE001
            print(f"    {b}: raised {type(e).__name__}: {str(e)[:70]}")
            RESULTS[f"dropout-{b}"] = f"raise {type(e).__name__}"


def test_bwd():
    print("== backward cross-backend grads ==")
    for (L, S, causal, H, Hkv, D, dt) in (
        (127, 127, True, 4, 4, 64, torch.float16),
        (129, 129, True, 4, 4, 64, torch.float16),
        (127, 127, False, 4, 4, 64, torch.float16),
        (129, 127, True, 4, 4, 64, torch.float16),
        (127, 127, True, 8, 2, 64, torch.float16),
        (127, 127, True, 4, 4, 128, torch.bfloat16),
    ):
        grads = {}
        raises = {}
        dout = torch.randn((2, H, L, D),
                           generator=torch.Generator(device="cpu").manual_seed(7))
        dout = dout.to(DEVICE, dt)  # SAME dout for every backend
        for b in BACKENDS:
            q, k, v = gen(2, H, Hkv, L, S, D, dt, seed=11)
            q.requires_grad_(True); k.requires_grad_(True); v.requires_grad_(True)
            try:
                with sdpa_kernel(BACKENDS[b]):
                    out = F.scaled_dot_product_attention(
                        q, k, v, is_causal=causal, scale=D ** -0.5,
                        enable_gqa=(H != Hkv))
                out.backward(dout)
                grads[b] = (q.grad.clone(), k.grad.clone(), v.grad.clone())
            except Exception as e:  # noqa: BLE001
                raises[b] = f"{type(e).__name__}: {str(e)[:50]}"
        # compare grads pairwise vs MATH (and vs fp64 oracle if MATH present)
        ref_b = "MATH" if "MATH" in grads else (next(iter(grads)) if grads else None)
        if ref_b is None:
            print(f"  [bwd {L}x{S} causal={causal} {H}/{Hkv} D={D} {dt}] no backend ran: {raises}")
            continue
        worst = 0.0
        detail = []
        for b, g in grads.items():
            if b == ref_b:
                continue
            e = max(float((g[i].float() - grads[ref_b][i].float()).abs().max()) for i in range(3))
            worst = max(worst, e)
            detail.append(f"{b}={e:.1e}")
        # also oracle comparison for MATH
        if "MATH" in grads:
            q0, k0, v0 = gen(2, H, Hkv, L, S, D, dt, seed=11)
            # reuse oracle from target 2 machinery via numpy
            from oracle import ref_attention
            qn = q0.float().cpu().numpy(); kn = k0.float().cpu().numpy(); vn = v0.float().cpu().numpy()
            # analytic grads
            import numpy as np64
            q64 = qn.astype("f8"); k64 = kn.astype("f8"); v64 = vn.astype("f8")
            do64 = dout.float().cpu().numpy().astype("f8")
            B_, H_, L_, D_ = q64.shape
            sc = D ** -0.5
            if H_ != Hkv:
                k64e = np64.repeat(k64, H_ // Hkv, axis=1); v64e = np64.repeat(v64, H_ // Hkv, axis=1)
            else:
                k64e, v64e = k64, v64
            scores = q64 @ np64.swapaxes(k64e, -2, -1) * sc
            if causal:
                S_ = scores.shape[-1]
                scores = np64.where(np64.tril(np64.ones((L_, S_), dtype=bool)), scores, -np64.inf)
            rowmax = scores.max(-1, keepdims=True)
            p = np64.exp(scores - rowmax)
            p = p / p.sum(-1, keepdims=True)
            out64 = p @ v64e
            dv = np64.swapaxes(p, -2, -1) @ do64
            dp = do64 @ np64.swapaxes(v64e, -2, -1)
            delta = (out64 * do64).sum(-1, keepdims=True)
            ds = p * (dp - delta)
            dq = ds @ k64e * sc
            dk = np64.swapaxes(ds, -2, -1) @ q64 * sc
            if H_ != Hkv:
                g_ = H_ // Hkv
                dk = dk.reshape(B_, Hkv, g_, L_, D_).sum(2)
                dv = dv.reshape(B_, Hkv, g_, L_, D_).sum(2)
            ref_err = max(
                float(abs(grads["MATH"][0].float().cpu().numpy() - dq).max()),
                float(abs(grads["MATH"][1].float().cpu().numpy() - dk).max()),
                float(abs(grads["MATH"][2].float().cpu().numpy() - dv).max()),
            )
            detail.append(f"MATH-vs-f64={ref_err:.1e}")
            worst = max(worst, ref_err)
        status = "ok" if worst < 3e-2 else "DIVERGE"
        print(f"  [bwd {L}x{S} causal={causal} {H}/{Hkv} D={D} {dt}] {status}: "
              + " ".join(detail) + (f" raises={raises}" if raises else ""))


def test_nested():
    print("== ragged batch via nested tensors (if supported) ==")
    q = torch.randn(2, 4, 127, 64, device=DEVICE, dtype=torch.float16)
    k = torch.randn(2, 4, 127, 64, device=DEVICE, dtype=torch.float16)
    v = torch.randn(2, 4, 127, 64, device=DEVICE, dtype=torch.float16)
    lens = [100, 127]
    qn = torch.nested.as_nested_tensor([q[0, :, :100, :], q[1, :, :127, :]])
    kn = torch.nested.as_nested_tensor([k[0, :, :100, :], k[1, :, :127, :]])
    vn = torch.nested.as_nested_tensor([v[0, :, :100, :], v[1, :, :127, :]])
    # reference: padded masked (torch bool mask: True = attend)
    mask = torch.ones((2, 1, 127, 127), dtype=torch.bool, device=DEVICE)
    mask[0, 0, 100:, :] = False
    mask[0, 0, :, 100:] = False
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=64 ** -0.5)
    for b in BACKENDS:
        try:
            with sdpa_kernel(BACKENDS[b]):
                o = F.scaled_dot_product_attention(qn, kn, vn, scale=64 ** -0.5)
            # compare per-sequence (output NJT may be non-contiguous -> unbind)
            errs = []
            for i, Lq in enumerate(lens):
                oi = o.unbind(0)[i]
                ref_i = ref[i, :, :Lq, :] if False else F.scaled_dot_product_attention(
                    q[i, :, :Lq, :], k[i, :, :Lq, :], v[i, :, :Lq, :], scale=64 ** -0.5)
                errs.append(float((oi - ref_i).abs().max()))
            e = max(errs)
            print(f"    {b}: max_err vs per-seq dense = {e:.3e}")
            RESULTS[f"nested-{b}"] = e
        except Exception as e:  # noqa: BLE001
            print(f"    {b}: raised {type(e).__name__}: {str(e)[:70]}")
            RESULTS[f"nested-{b}"] = f"raise {type(e).__name__}"


ALL = {
    "basic": test_basic,
    "nonsquare": test_nonsquare,
    "headdims": test_headdims,
    "gqa": test_gqa,
    "masks": test_masks,
    "dropout": test_dropout,
    "bwd": test_bwd,
    "nested": test_nested,
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(ALL)
    for n in names:
        try:
            ALL[n]()
        except Exception:  # noqa: BLE001
            import traceback
            traceback.print_exc()
        torch.cuda.synchronize()
        print()
    print("==== BACKEND SUMMARY (divergences) ====")
    for k_, v_ in RESULTS.items():
        if isinstance(v_, tuple) and isinstance(v_[0], dict):
            errs, raises = v_
            vals = [e for e in errs.values() if e is not None]
            if vals and max(vals) > 2e-2:
                print(f"  DIVERGE {k_}: errs={errs} raises={list(raises)}")
        elif isinstance(v_, float) and v_ > 2e-2:
            print(f"  DIVERGE {k_}: {v_}")
