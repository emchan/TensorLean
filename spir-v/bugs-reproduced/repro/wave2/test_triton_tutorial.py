"""Target 1: differential tests for triton-lang/triton python/tutorials/06-fused-attention.py.

Run: python3 test_triton_tutorial.py [test_name ...]
Tests (each prints PASS/FAIL + max errors):
  sanity        fwd/bwd vs torch MATH (fp32 upcast) on standard shapes, causal FIRST ordering
  autotune12495 open PR #12495 repro: non-causal tuned first -> causal wrong
  tails         N_CTX not multiple of BLOCK_M/BLOCK_N: OOB M-store (guard) + wrong results
  extreme1e6    stage-2 mask uses -1e6 not -inf: extreme logits -> NaN/garbage
  issue5971     upstream issue #5971 specific input (sparse k, big values), causal bwd
  shapes        HEAD_DIM in {16,32,64,128,256} fwd+bwd, causal/non-causal
  noncontig     non-contiguous inputs (missing assert -> silent wrong)
  shape_mismatch  k/v seqlen != q seqlen and GQA h mismatch (missing assert -> silent wrong)
  retcount      backward returns 7 values for 6 inputs (upstream #7666)
"""

import importlib.util
import pathlib
import sys

import numpy as np
import torch

from oracle import ref_attention

TUTORIAL = str(pathlib.Path(__file__).resolve().parents[2] / "vendor" / "triton" / "06-fused-attention.py")
SM_SCALE = 0.5

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
spec = importlib.util.spec_from_file_location("fa_tutorial", TUTORIAL)
fa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fa)

DEVICE = "cuda"


def to_np(t):
    return t.detach().cpu().numpy()


def ref_out_grads(q, k, v, causal):
    """float64 reference forward + backward. Returns (out, dq, dk, dv) as numpy."""
    q64 = to_np(q).astype(np.float64)
    k64 = to_np(k).astype(np.float64)
    v64 = to_np(v).astype(np.float64)
    out = ref_attention(q64, k64, v64, is_causal=causal, scale=SM_SCALE)
    # backward: dL/dout provided externally by caller; here just forward.
    return out


def bwd_ref(q, k, v, dout, causal):
    """Analytic float64 reference gradients.

    dV = P^T dO ; dP = dO V^T ; dS = P o (dP - rowsum(dO o O)) ; dQ = dS K scale ; dK = dS^T Q scale
    with P = softmax(scale * Q K^T masked).
    """
    q64 = to_np(q).astype(np.float64)
    k64 = to_np(k).astype(np.float64)
    v64 = to_np(v).astype(np.float64)
    do64 = to_np(dout).astype(np.float64)
    B, H, L, D = q64.shape
    S = k64.shape[2]
    scale = SM_SCALE
    scores = q64 @ np.swapaxes(k64, -1, -2) * scale
    if causal:
        scores = np.where(np.tril(np.ones((L, S), dtype=bool)), scores, -np.inf)
    p = scores - scores.max(axis=-1, keepdims=True)
    p = np.exp(p)
    p = p / p.sum(axis=-1, keepdims=True)
    out = p @ v64
    dv = np.swapaxes(p, -1, -2) @ do64
    dp = do64 @ np.swapaxes(v64, -1, -2)
    delta = (do64 * out).sum(axis=-1, keepdims=True)  # rowsum(dO*O)
    ds = p * (dp - delta)
    dq = ds @ k64 * scale
    dk = np.swapaxes(ds, -1, -2) @ q64 * scale
    return out, dq, dk, dv


def report(name, errs, atol):
    ok = all(e is not None and np.isfinite(e) and e <= atol for e in errs)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: errs={['%.3e' % e for e in errs]} atol={atol}")
    return ok


def fwd_bwd_compare(q, k, v, causal, atol=3e-2, label=""):
    """Run triton fwd+bwd; compare against float64 analytic reference."""
    q = q.detach().clone().requires_grad_()
    k = k.detach().clone().requires_grad_()
    v = v.detach().clone().requires_grad_()
    out = fa.attention(q, k, v, causal, SM_SCALE, False)
    dout = torch.randn_like(out)
    out.backward(dout)
    ref_out, rdq, rdk, rdv = bwd_ref(q, k, v, dout, causal)
    errs = [
        float(np.max(np.abs(to_np(out) - ref_out))),
        float(np.max(np.abs(to_np(q.grad) - rdq))),
        float(np.max(np.abs(to_np(k.grad) - rdk))),
        float(np.max(np.abs(to_np(v.grad) - rdv))),
    ]
    return report(label or f"fwd+bwd causal={causal} {tuple(q.shape)}", errs, atol), errs


def make(B, H, L, D, seed=0, std=0.5, device=DEVICE):
    g = torch.Generator(device="cpu").manual_seed(seed)
    t = lambda: torch.randn((B, H, L, D), generator=g).to(device).half() * std
    return t(), t(), t()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_sanity():
    print("== sanity (causal FIRST to avoid autotune cache poisoning) ==")
    ok = True
    for causal in (True, False):
        for (B, H, L, D) in [(1, 2, 128, 64), (2, 8, 1024, 64), (1, 4, 1024, 128), (2, 4, 4096, 128)]:
            q, k, v = make(B, H, L, D, seed=L + D + int(causal))
            r, _ = fwd_bwd_compare(q, k, v, causal, label=f"sanity causal={causal} {B}x{H}x{L}x{D}")
            ok &= r
            torch.cuda.synchronize()
    return ok


def test_autotune12495():
    """Open upstream PR #12495: STAGE not in autotune key -> causal reuses non-causal config."""
    print("== autotune causal poisoning (upstream #12495) ==")
    # fresh autotuner state
    fa._attn_fwd.cache.clear()
    L = 128
    q, k, v = make(1, 32, L, 128, seed=0)
    results = {}
    for causal in (False, True):  # non-causal FIRST
        out = fa.attention(q, k, v, causal, SM_SCALE, False)
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal, scale=SM_SCALE)
        err = float((out - ref).abs().max())
        cfg = str(fa._attn_fwd.best_config)
        print(f"  causal={causal}: max_err={err:.3e} config={cfg}")
        results[causal] = (err, cfg)
    bad_cfg = "BLOCK_M: 64" in results[True][1] and "BLOCK_N: 128" in results[True][1]
    reproduced = results[True][0] > 1e-2 and bad_cfg

    if not reproduced:
        # Deterministic mechanism demo: force the non-causal tune to have cached
        # the (BLOCK_M=64, BLOCK_N=128) config (legal for non-causal, pruned for
        # causal), then re-run causal: pruning is skipped on cache hit (source:
        # runtime/autotuner.py run(): prune_configs only called when key not in
        # self.cache) -> causal must be wrong.
        print("  (autotune did not naturally pick BLOCK_M<BLOCK_N; forcing cache entry)")
        from triton import Config
        bad = Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_stages=2, num_warps=4,
                     pre_hook=fa._host_descriptor_pre_hook)
        # find the key the causal call will use: run once, capture, overwrite
        out_c = fa.attention(q, k, v, True, SM_SCALE, False)
        key = next(iter(fa._attn_fwd.cache))
        # determine which key corresponds to causal vs non-causal: keys do not
        # contain STAGE, so both share one key. Overwrite it with the bad config:
        fa._attn_fwd.cache[key] = bad
        out = fa.attention(q, k, v, True, SM_SCALE, False)
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, scale=SM_SCALE)
        err = float((out - ref).abs().max())
        print(f"  forced (64,128) for causal: max_err={err:.3e} config={fa._attn_fwd.best_config}")
        reproduced = err > 1e-2
        # also show non-causal with same config is fine (why it survives tuning)
        out_nc = fa.attention(q, k, v, False, SM_SCALE, False)
        ref_nc = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False, scale=SM_SCALE)
        print(f"  same config non-causal: max_err={float((out_nc - ref_nc).abs().max()):.3e} "
              f"(legal for non-causal)")
    print(f"  -> {'REPRODUCED (bug present at HEAD)' if reproduced else 'not reproduced'}")
    return not reproduced  # PASS means bug absent


def test_tails():
    """N_CTX not a multiple of BLOCK_M/BLOCK_N: wrong results + OOB write to M.

    Predictions from source analysis:
      - causal: key-side masking in STAGE 2 handles OOB keys -> valid rows should
        be correct, BUT the epilogue `tl.store(m_ptrs, m_i)` is unmasked ->
        OOB writes past the Z*H*N_CTX M tensor (guard detects).
      - non-causal: STAGE 3 range(0, N_CTX, BLOCK_N) has no masking and the
        descriptor zero-fills OOB keys -> fake all-zero keys steal softmax mass
        -> wrong results for every row.
    """
    print("== seqlen tails (N_CTX not multiple of block sizes) ==")
    orig_empty = torch.empty
    MAGIC = 31337.0
    guard_state = {}

    def guarded_empty(shape, **kw):
        if (isinstance(shape, tuple) and len(shape) == 3
                and kw.get("dtype") == torch.float32 and str(kw.get("device", "")).startswith("cuda")):
            n = int(np.prod(shape))
            big = orig_empty(n + 8192, dtype=torch.float32, device=kw["device"])
            big.fill_(MAGIC)
            guard_state["last"] = (big, n)
            return big[:n].reshape(shape)
        return orig_empty(shape, **kw)

    torch.empty = guarded_empty
    results = []
    try:
        for L in (100, 96, 130, 500, 65):
            for causal in (True, False):
                q, k, v = make(1, 2, L, 64, seed=L * 7 + int(causal))
                try:
                    out = fa.attention(q, k, v, causal, SM_SCALE, False)
                    torch.cuda.synchronize()
                except Exception as e:  # noqa: BLE001
                    print(f"  L={L} causal={causal}: EXCEPTION {type(e).__name__}: {e}")
                    results.append((L, causal, None, None))
                    continue
                ref = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, is_causal=causal, scale=SM_SCALE)
                err = float((out.float() - ref.float()).abs().max())
                # OOB write check on the M guard band
                big, n = guard_state["last"]
                pad = big[n:].cpu().numpy()
                n_oob = int(np.sum(pad != MAGIC))
                # any NaNs in valid rows?
                n_nan = int(torch.isnan(out.float()).sum())
                print(f"  L={L} causal={causal}: fwd max_err vs MATH={err:.3e} "
                      f"OOB M-writes={n_oob} NaNs={n_nan}")
                results.append((L, causal, err, n_oob))
    finally:
        torch.empty = orig_empty
    # verdicts
    causal_bad = [r for r in results if r[1] and r[2] is not None and r[2] > 1e-2]
    noncausal_bad = [r for r in results if not r[1] and r[2] is not None and r[2] > 1e-2]
    oob_total = sum(r[3] or 0 for r in results)
    print(f"  -> causal wrong-results cases: {len(causal_bad)} (expect 0)")
    print(f"  -> non-causal wrong-results cases: {len(noncausal_bad)} (expect >0: fake-key bug)")
    print(f"  -> total OOB M writes: {oob_total} (expect >0: unmasked epilogue store)")
    return results


def test_extreme1e6():
    """Stage-2 causal mask uses -1.0e6 instead of -inf: extreme logits break masking.

    In _attn_fwd_inner STAGE==2: qk = qk*qk_scale + where(mask, 0, -1.0e6).
    If a masked (future) key's scaled score exceeds the best VISIBLE score by
    >1e6, m_ij is taken from masked entries; after m_ij subtraction the masked
    keys get p=exp2(~0)~1 while the visible key underflows to 0 -> the row
    attends the future keys instead of its past (SageAttention-style bug class).
    """
    print("== stage-2 -1e6 mask vs extreme logits ==")
    L, D = 128, 64
    results = []
    for kval, scale, label in ((650.0, 100.0, "scale=100 k=650"),
                               (30000.0, 0.5, "scale=0.5 k=30000 (default scale)")):
        q = torch.ones((1, 1, L, D), device=DEVICE, dtype=torch.float16)
        k = torch.full((1, 1, L, D), kval, device=DEVICE, dtype=torch.float16)
        k[:, :, 0, :] = -10.0  # row 0's only visible key (diagonal) has a small score
        v = torch.zeros((1, 1, L, D), device=DEVICE, dtype=torch.float16)
        v[:, :, 0, :] = 5.0  # ref row0 must equal v[0] = 5
        out = fa.attention(q, k, v, True, scale, False)
        torch.cuda.synchronize()
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
        out_f, ref_f = out.float(), ref.float()
        row0_err = float((out_f[0, 0, 0] - ref_f[0, 0, 0]).abs().max())
        other_err = float((out_f[0, 0, 1:] - ref_f[0, 0, 1:]).abs().max())
        n_nan = int(torch.isnan(out_f).sum())
        print(f"  [{label}] row0_err={row0_err:.3e} (expect ~5 if broken) "
              f"rows1.._err={other_err:.3e} NaNs={n_nan}")
        print(f"      triton row0[:4]={out_f[0,0,0,:4].tolist()} ref row0[:4]={ref_f[0,0,0,:4].tolist()}")
        results.append((label, row0_err, other_err, n_nan))
    broken = [r for r in results if r[1] > 1e-2]
    print(f"  -> {len(broken)}/{len(results)} cases BROKEN by -1e6 mask "
          f"({'CONFIRMED bug' if broken else 'mask survived'})")
    return len(broken) == 0


def test_issue5971():
    """Upstream issue #5971: specific sparse-k input, causal=True, dv assertion fails."""
    print("== upstream #5971 repro ==")
    Z, H, N_CTX, HEAD_DIM = 1, 2, 1024, 64
    torch.manual_seed(20)
    q = (torch.empty((Z, H, N_CTX, HEAD_DIM), dtype=torch.float16, device=DEVICE)
         .normal_(mean=0.0, std=0.5))
    q[0, 1, 4, :] = 0
    q[0, 1, 4, 0] = 1
    q[0, 1, 4, 1] = 1
    q.requires_grad_()
    k = (torch.empty((Z, H, N_CTX, HEAD_DIM), dtype=torch.float16, device=DEVICE)
         .normal_(mean=0.0, std=0.5))
    k[0, 1, :, :] = 0
    k[0, 1, 0, 1] = 76
    k[0, 1, 4, 0] = 171875000 / 2254211
    k.requires_grad_()
    v = (torch.empty((Z, H, N_CTX, HEAD_DIM), dtype=torch.float16, device=DEVICE)
         .normal_(mean=0.0, std=0.5).requires_grad_())
    causal = True
    dout = torch.randn_like(q)

    # float64 analytic reference
    ref_out, rdq, rdk, rdv = bwd_ref(q, k, v, dout, causal)

    out = fa.attention(q, k, v, causal, SM_SCALE, False)
    out.backward(dout)
    errs = [
        float(np.max(np.abs(to_np(out) - ref_out))),
        float(np.max(np.abs(to_np(q.grad) - rdq))),
        float(np.max(np.abs(to_np(k.grad) - rdk))),
        float(np.max(np.abs(to_np(v.grad) - rdv))),
    ]
    ok = report("#5971 causal fwd+bwd (out,dq,dk,dv vs f64)", errs, atol=0.02)
    # also against tutorial-style fp16 reference for comparison
    M = torch.tril(torch.ones((N_CTX, N_CTX), device=DEVICE))
    p = torch.matmul(q, k.transpose(2, 3)) * SM_SCALE
    p[:, :, M == 0] = float("-inf")
    p = torch.softmax(p.float(), dim=-1).half()
    ref_out2 = torch.matmul(p, v).half()
    dv2 = torch.autograd.grad(ref_out2, v, dout, retain_graph=True)[0]
    print(f"  vs tutorial fp16 ref: out_err={float((out - ref_out2).abs().max()):.3e} "
          f"dv_err={float((v.grad - dv2).abs().max()):.3e}")
    return ok


def test_shapes():
    print("== HEAD_DIM sweep fwd+bwd ==")
    ok = True
    for causal in (True, False):  # causal first
        for D in (16, 32, 64, 128, 256):
            q, k, v = make(1, 2, 512, D, seed=D * 3 + int(causal))
            r, errs = fwd_bwd_compare(q, k, v, causal, atol=0.05, label=f"shapes D={D} causal={causal}")
            ok &= r
            torch.cuda.synchronize()
    return ok


def test_noncontig():
    print("== non-contiguous inputs (expect silent-wrong or assert) ==")
    B, H, L, D = 1, 2, 256, 64
    base = torch.randn((B, H, L, 2 * D), device=DEVICE).half()
    q = base[..., :D]  # stride over D is 2 -> non-contiguous
    k = base[..., D:]
    v = torch.randn((B, H, L, D), device=DEVICE).half()
    try:
        out = fa.attention(q, k, v, True, SM_SCALE, False)
        torch.cuda.synchronize()
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, scale=SM_SCALE)
        err = float((out.float() - ref.float()).abs().max())
        silent = err > 1e-2
        print(f"  no assert raised; max_err={err:.3e} -> "
              f"{'SILENT WRONG RESULTS (missing is_contiguous check)' if silent else 'hmm, correct?'}")
        return not silent
    except Exception as e:  # noqa: BLE001
        print(f"  raised {type(e).__name__}: {e} -> guarded")
        return True


def test_shape_mismatch():
    print("== k/v shape mismatch (seqlen and head count) ==")
    ok = True
    B, H, L, D = 2, 4, 256, 64
    q = torch.randn((B, H, L, D), device=DEVICE).half()
    # 1) k/v seqlen 2x q
    k2 = torch.randn((B, H, 2 * L, D), device=DEVICE).half()
    v2 = torch.randn((B, H, 2 * L, D), device=DEVICE).half()
    try:
        out = fa.attention(q, k2, v2, False, SM_SCALE, False)
        torch.cuda.synchronize()
        print(f"  seqlen mismatch: NO assert; ran. out has NaNs={int(torch.isnan(out).sum())} "
              f"(cross-attn silently unsupported)")
        ok = False
    except Exception as e:  # noqa: BLE001
        print(f"  seqlen mismatch raised {type(e).__name__}: {e} -> guarded")
    # 2) GQA: fewer kv heads
    kg = torch.randn((B, H // 2, L, D), device=DEVICE).half()
    vg = torch.randn((B, H // 2, L, D), device=DEVICE).half()
    try:
        out = fa.attention(q, kg, vg, True, SM_SCALE, False)
        torch.cuda.synchronize()
        print(f"  GQA: NO assert; ran, NaNs={int(torch.isnan(out).sum())} -> silent wrong/OOB")
        ok = False
    except Exception as e:  # noqa: BLE001
        print(f"  GQA raised {type(e).__name__}: {e} -> guarded")
    return ok


def test_retcount():
    print("== backward return count (upstream #7666) ==")
    q, k, v = make(1, 1, 128, 64, seed=1)
    q.requires_grad_()
    out = fa.attention(q, k, v, True, SM_SCALE, False)
    try:
        out.sum().backward()
        print(f"  backward OK with 7 returned values (torch tolerated; {q.grad is not None})")
        return True
    except Exception as e:  # noqa: BLE001
        print(f"  backward RAISED {type(e).__name__}: {e}")
        return False


ALL = {
    "sanity": test_sanity,
    "autotune12495": test_autotune12495,
    "tails": test_tails,
    "extreme1e6": test_extreme1e6,
    "issue5971": test_issue5971,
    "shapes": test_shapes,
    "noncontig": test_noncontig,
    "retcount": test_retcount,
    "shape_mismatch": test_shape_mismatch,  # LAST: GQA case may illegal-access & poison the context
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(ALL)
    results = {}
    for n in names:
        try:
            results[n] = ALL[n]()
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            results[n] = f"EXC {e}"
        torch.cuda.synchronize()
        print()
    print("==== OVERALL ====")
    for n, r in results.items():
        print(f"  {n}: {r}")
