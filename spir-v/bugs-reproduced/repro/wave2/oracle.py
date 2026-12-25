"""
Tier-0 reusable oracle harness (wave 2, target 2).

Independent NumPy (float64) reference for scaled dot-product attention,
plus an adversarial input generator and a differential runner.

Reference semantics (matched to torch.nn.functional.scaled_dot_product_attention MATH backend):
  - scores = (q @ k^T) * scale, scale default = 1/sqrt(D)  (applied in float64)
  - attn_mask: broadcastable to [B, H, L, S];
      bool  -> True = attend (keep), False = masked with -inf
      float -> additive bias
  - is_causal: top-left aligned lower-triangular mask: keep iff j <= i
    (row i attends keys 0..i; for S != L this is tril(ones(L, S)))
    NOTE: is_causal and attn_mask are mutually exclusive in torch (raises).
  - out = softmax(scores, last-dim) @ v, computed in float64.
  - GQA: H q-heads, Hkv k-heads, group = H // Hkv; q-head h uses kv-head h // group.

All arithmetic in float64 unless stated.
"""

import numpy as np

# ---------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------


def _expand_kv(x, n_heads_q, n_heads_kv):
    if n_heads_q == n_heads_kv:
        return x
    assert n_heads_q % n_heads_kv == 0
    g = n_heads_q // n_heads_kv
    # [B, Hkv, S, D] -> [B, Hkv, g, S, D] -> [B, Hkv*g, S, D]
    b, h, s, d = x.shape
    return np.repeat(x.reshape(b, h, 1, s, d), g, axis=2).reshape(b, h * g, s, d)


def ref_attention(q, k, v, *, attn_mask=None, is_causal=False, scale=None):
    """q: [B,H,L,D] float64-able; k,v: [B,Hkv,S,D]. Returns float64 [B,H,L,D]."""
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    B, H, L, D = q.shape
    Hkv = k.shape[1]
    S = k.shape[2]
    if scale is None:
        scale = 1.0 / np.sqrt(D)
    ke = _expand_kv(k, H, Hkv)
    ve = _expand_kv(v, H, Hkv)
    scores = np.matmul(q, np.swapaxes(ke, -1, -2)) * scale  # [B,H,L,S]

    if is_causal and attn_mask is not None:
        raise ValueError("is_causal and attn_mask are mutually exclusive (torch raises too)")
    if is_causal:
        keep = np.tril(np.ones((L, S), dtype=bool))  # top-left aligned
        scores = np.where(keep, scores, -np.inf)
    if attn_mask is not None:
        m = np.asarray(attn_mask)
        if m.dtype == np.bool_:
            scores = np.where(m, scores, -np.inf)
        else:
            scores = scores + m.astype(np.float64)

    # softmax in float64
    rowmax = scores.max(axis=-1, keepdims=True)
    # torch MATH convention: a row whose masked scores are all -inf yields an
    # all-zero output row (verified empirically on torch 2.14 MATH; matches
    # FlashAttention). Strict IEEE math would give NaN; we follow torch so the
    # oracle compares semantics, not conventions. Detect before the subtract
    # (which would produce -inf - -inf = NaN).
    all_neg_inf = np.isneginf(rowmax)
    scores = scores - rowmax
    e = np.exp(scores)
    denom = e.sum(axis=-1, keepdims=True)
    p = e / denom
    out = np.matmul(p, ve)
    if all_neg_inf.any():
        out = np.where(all_neg_inf, 0.0, out)
    return out


def softmax_last(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# Adversarial input generation
# ---------------------------------------------------------------------------


def gen_inputs(case, rng, *, B=2, H=8, Hkv=8, L=127, S=None, D=64, dtype=np.float32):
    """Return (q, k, v) numpy arrays in the requested dtype for a named case."""
    S = L if S is None else S
    shape_q = (B, H, L, D)
    shape_kv = (B, Hkv, S, D)

    if case == "normal":
        q = rng.standard_normal(shape_q)
        k = rng.standard_normal(shape_kv)
        v = rng.standard_normal(shape_kv)
    elif case == "exp_overflow":  # logits ~ +-100 after default scaling
        # D=64 -> 1/sqrt(64)=1/8; entries +-80 give dot ~ 64*80*80/8 = +-51200;
        # target +-100: entries ~ +-10 -> dot ~ 64*100/8 = 800. Use explicit scale.
        q = rng.standard_normal(shape_q) * 10.0
        k = rng.standard_normal(shape_kv) * 10.0
        v = rng.standard_normal(shape_kv)
    elif case == "exp_overflow_exact":  # force logits in {-100, +100} band via scale
        q = rng.standard_normal(shape_q)
        k = rng.standard_normal(shape_kv)
        v = rng.standard_normal(shape_kv)
        # caller must pass scale=100.0 for this case
    elif case == "subnormal":
        tiny = np.float32(1e-42)  # fp32 subnormal (~1e-45 is denormal min)
        q = (rng.standard_normal(shape_q) * tiny).astype(np.float64)
        k = (rng.standard_normal(shape_kv) * tiny).astype(np.float64)
        v = (rng.standard_normal(shape_kv) * tiny).astype(np.float64)
    elif case == "huge_values":
        q = rng.standard_normal(shape_q) * 1e4
        k = rng.standard_normal(shape_kv) * 1e4
        v = rng.standard_normal(shape_kv) * 1e4
    elif case == "tiny_values":
        q = rng.standard_normal(shape_q) * 1e-4
        k = rng.standard_normal(shape_kv) * 1e-4
        v = rng.standard_normal(shape_kv) * 1e-4
    elif case == "mixed_extreme":  # some rows huge, some tiny
        q = rng.standard_normal(shape_q)
        k = rng.standard_normal(shape_kv)
        q[:, :, ::2, :] *= 1e3
        q[:, :, 1::2, :] *= 1e-3
        v = rng.standard_normal(shape_kv)
    elif case == "single_hot_q":  # q rows nearly one-hot -> sharp distributions
        q = np.zeros(shape_q)
        idx = rng.integers(0, D, size=shape_q[:-1])
        np.put_along_axis(q, idx[..., None], 1.0, axis=-1)
        k = rng.standard_normal(shape_kv)
        v = rng.standard_normal(shape_kv)
    elif case == "sparse_k":  # mostly-zero k (issue-5971 style)
        k = np.zeros(shape_kv)
        nz = rng.random(shape_kv) < 0.02
        k[nz] = rng.standard_normal(size=int(nz.sum())) * 76.0
        q = rng.standard_normal(shape_q)
        v = rng.standard_normal(shape_kv)
    elif case == "constant":  # all-equal logits (uniform softmax)
        q = np.ones(shape_q)
        k = np.ones(shape_kv)
        v = rng.standard_normal(shape_kv)
    elif case == "nan_inf_input":
        q = rng.standard_normal(shape_q)
        k = rng.standard_normal(shape_kv)
        v = rng.standard_normal(shape_kv)
        q[..., 0] = np.inf
        k[..., 0] = -np.inf
    else:
        raise KeyError(case)
    return q.astype(dtype), k.astype(dtype), v.astype(dtype)


def gen_attn_mask(kind, rng, *, B=2, H=8, L=127, S=None):
    S = L if S is None else S
    if kind == "none":
        return None
    if kind == "bool_random":
        return rng.random((B, H, L, S)) > 0.5
    if kind == "bool_full":  # everything False -> all masked
        return np.zeros((B, H, L, S), dtype=bool)
    if kind == "bool_row_full":  # one fully-masked row per head
        m = np.ones((B, H, L, S), dtype=bool)
        m[:, :, 0, :] = False
        m[:, :, -1, :] = False
        return m
    if kind == "bool_col_full":  # one column fully masked
        m = np.ones((B, H, L, S), dtype=bool)
        m[:, :, :, 0] = False
        return m
    if kind == "bool_diagonal_only":
        m = np.zeros((B, H, L, S), dtype=bool)
        n = min(L, S)
        idx = np.arange(n)
        m[:, :, idx, idx] = True
        return m
    if kind == "float_random":
        return (rng.standard_normal((B, H, L, S)) * 4.0).astype(np.float32)
    if kind == "float_large":  # additive mask swamps logits
        return (rng.standard_normal((B, H, L, S)) * 1e4).astype(np.float32)
    if kind == "broadcast_2d":  # [L, S] bool
        return rng.random((L, S)) > 0.5
    raise KeyError(kind)


# ---------------------------------------------------------------------------
# Differential runner
# ---------------------------------------------------------------------------


def torch_sdpa_morch():
    import torch

    def run(q, k, v, *, attn_mask=None, is_causal=False, scale=None, enable_gqa=False):
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            return torch.nn.functional.scaled_dot_product_attention(
                torch.from_numpy(q), torch.from_numpy(k), torch.from_numpy(v),
                attn_mask=torch.from_numpy(attn_mask) if attn_mask is not None else None,
                is_causal=is_causal,
                scale=scale,
                enable_gqa=enable_gqa,
            )
    return run


def max_err(a, b, nan_equal=True):
    """Max abs diff treating NaN==NaN as 0 diff. Returns (max_abs_diff, has_nan_mismatch)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    nan_a, nan_b = np.isnan(a), np.isnan(b)
    if nan_equal:
        if not np.array_equal(nan_a, nan_b):
            return float("inf"), True
        mask = ~nan_a
        if not mask.any():
            return 0.0, False
        return float(np.max(np.abs(a[mask] - b[mask]))), False
    return float(np.max(np.abs(a - b))), False


def run_case(name, q, k, v, *, attn_mask=None, is_causal=False, scale=None, rtol=None, atol=None, verbose=True):
    import torch
    ref = ref_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale)
    run = torch_sdpa_morch()
    enable_gqa = q.shape[1] != k.shape[1]
    try:
        out = run(q, k, v, attn_mask=attn_mask, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
    except Exception as e:  # noqa: BLE001
        if verbose:
            print(f"[{name}] RAISED: {type(e).__name__}: {e}")
        return {"name": name, "status": "raised", "err": str(e)}
    got = out.numpy()
    err, nan_mismatch = max_err(got, ref)
    # scale-appropriate tolerance
    if atol is None:
        atol = 1e-5 if q.dtype == np.float32 else 1e-8
    ok = (not nan_mismatch) and err <= atol
    status = "OK" if ok else "MISMATCH"
    if verbose:
        print(f"[{name}] {status} max_err={err:.3e} nan_mismatch={nan_mismatch}")
    return {"name": name, "status": status, "err": err, "nan_mismatch": nan_mismatch}
