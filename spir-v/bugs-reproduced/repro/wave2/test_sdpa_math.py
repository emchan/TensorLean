"""Target 2: PyTorch SDPA MATH backend vs independent NumPy float64 oracle.

Run: python3 test_sdpa_math.py
"""

import traceback

import numpy as np

from oracle import gen_attn_mask, gen_inputs, ref_attention, run_case, max_err

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

SEED = 1234


def main():
    rng = np.random.default_rng(SEED)
    results = []

    # ------------------------------------------------------------------
    # 1. Basic shape sweep, fp32, causal and non-causal, square + non-square
    # ------------------------------------------------------------------
    shapes = [
        # (L, S, label)
        (1, 1, "1x1"),
        (1, 17, "1x17 q<k"),
        (17, 1, "17x1 q>k"),
        (17, 17, "17x17"),
        (127, 127, "127x127"),
        (129, 129, "129x129"),
        (127, 129, "127x129"),
        (129, 127, "129x127"),
        (2, 1024, "2x1024 decode"),
        (1024, 2, "1024x2"),
    ]
    for L, S, label in shapes:
        for D in (8, 64):
            for causal in (False, True):
                q = gen_inputs("normal", rng, L=L, S=S, D=D)
                name = f"shape {label} D={D} causal={causal}"
                results.append(run_case(name, *q, is_causal=causal))

    # ------------------------------------------------------------------
    # 2. Logit-magnitude adversarial cases (exp overflow +-100, subnormals,
    #    huge/tiny values, sparse k, constants)
    # ------------------------------------------------------------------
    magnitude_cases = [
        ("normal", None),
        ("exp_overflow", None),          # inputs *10 -> logits ~ +-800 at D=64
        ("exp_overflow_exact", 100.0),   # scale=100 -> logits ~ +-100s
        ("exp_overflow_exact", 1e4),     # logits ~ +-1e5 (exp overflow in f32)
        ("subnormal", None),
        ("huge_values", None),
        ("tiny_values", None),
        ("mixed_extreme", None),
        ("single_hot_q", None),
        ("sparse_k", None),
        ("constant", None),
        ("nan_inf_input", None),
    ]
    for case, scale in magnitude_cases:
        for causal in (False, True):
            for L in (1, 17, 127, 129):
                arrs = gen_inputs(case, rng, L=L, D=64)
                sc = scale
                name = f"mag {case} L={L} causal={causal} scale={sc}"
                # extreme-logit cases are judged with an fp32-precision-aware
                # tolerance (see precision_control.py): fp32 softmax under
                # logits +-1e4 has ~1e-4..1e-3 inherent error vs fp64.
                ext = case in ("exp_overflow", "exp_overflow_exact", "mixed_extreme", "huge_values")
                results.append(run_case(name, *arrs, is_causal=causal, scale=sc,
                                       atol=2e-3 if ext else None))

    # fp64 dtype on same cases
    for case, scale in [("normal", None), ("exp_overflow_exact", 100.0), ("huge_values", None)]:
        arrs = gen_inputs(case, rng, L=127, D=64, dtype=np.float64)
        results.append(run_case(f"fp64 mag {case}", *arrs, scale=scale, atol=1e-9))

    # ------------------------------------------------------------------
    # 3. GQA: H=8 q-heads, Hkv in {1,2,8}
    # ------------------------------------------------------------------
    for Hkv in (1, 2, 8):
        for causal in (False, True):
            arrs = gen_inputs("normal", rng, H=8, Hkv=Hkv, L=127, D=64)
            results.append(run_case(f"gqa Hkv={Hkv} causal={causal}", *arrs, is_causal=causal))
        # GQA with non-square
        arrs = gen_inputs("normal", rng, H=8, Hkv=2, L=17, S=31, D=64)
        results.append(run_case(f"gqa Hkv=2 17x31 causal=False", *arrs))
        results.append(run_case(f"gqa Hkv=2 17x31 causal=True", *arrs, is_causal=True))

    # ------------------------------------------------------------------
    # 4. attn_mask variants
    # ------------------------------------------------------------------
    mask_kinds = [
        "none", "bool_random", "bool_full", "bool_row_full", "bool_col_full",
        "bool_diagonal_only", "float_random", "float_large", "broadcast_2d",
    ]
    for kind in mask_kinds:
        for L in (17, 127):
            q = gen_inputs("normal", rng, L=L, D=64)
            m = gen_attn_mask(kind, rng, L=L)
            if kind == "broadcast_2d":
                m = m.astype(bool)
            results.append(run_case(f"mask {kind} L={L}", *q, attn_mask=m,
                                   atol=2e-3 if kind == "float_large" else None))
    # causal diagonal boundary with mask? torch forbids both -> check error
    q = gen_inputs("normal", rng, L=17, D=64)
    m = gen_attn_mask("bool_random", rng, L=17)
    try:
        with sdpa_kernel(SDPBackend.MATH):
            torch.nn.functional.scaled_dot_product_attention(
                torch.from_numpy(q[0]), torch.from_numpy(q[1]), torch.from_numpy(q[2]),
                attn_mask=torch.from_numpy(m), is_causal=True)
        results.append({"name": "mask+causal combined", "status": "NO_ERROR (torch allowed both)"})
        print("[mask+causal combined] torch ALLOWED both")
    except Exception as e:  # noqa: BLE001
        results.append({"name": "mask+causal combined", "status": "raised", "err": str(e)})
        print(f"[mask+causal combined] raised as expected: {e}")

    # ------------------------------------------------------------------
    # 5. All-masked rows / single element rows: NaN semantics
    # ------------------------------------------------------------------
    # fully masked row inside random mask already covered (bool_row_full).
    # single-element: L=1 covered. Also S=1 with multiple L:
    arrs = gen_inputs("normal", rng, L=17, S=1, D=64)
    results.append(run_case("S=1 noncausal", *arrs))
    results.append(run_case("S=1 causal", *arrs, is_causal=True))
    arrs = gen_inputs("normal", rng, L=1, S=17, D=64)
    results.append(run_case("L=1 S=17 noncausal", *arrs))
    results.append(run_case("L=1 S=17 causal", *arrs, is_causal=True))

    # ------------------------------------------------------------------
    # 6. fp16/bf16 on CPU MATH (if supported)
    # ------------------------------------------------------------------
    for dt, torch_dt, tol in (("float16", torch.float16, 2e-2), ("bfloat16", torch.bfloat16, 4e-2)):
        for causal in (False, True):
            L = 127
            arrs = gen_inputs("normal", rng, L=L, D=64, dtype=np.float32)
            tt = tuple(torch.from_numpy(a).to(torch_dt) for a in arrs)
            # reference sees the exact (rounded) values in float64
            ref_in = tuple(t.float().numpy().astype(np.float64) for t in tt)
            name = f"{dt} L={L} causal={causal}"
            try:
                with sdpa_kernel(SDPBackend.MATH):
                    out = torch.nn.functional.scaled_dot_product_attention(*tt, is_causal=causal)
                ref = ref_attention(*ref_in, is_causal=causal)
                err, nan_mismatch = max_err(out.numpy().astype(np.float64), ref)
                ok = (not nan_mismatch) and err <= tol
                print(f"[{name}] {'OK' if ok else 'MISMATCH'} max_err={err:.3e}")
                results.append({"name": name, "status": "OK" if ok else "MISMATCH", "err": err})
            except Exception as e:  # noqa: BLE001
                print(f"[{name}] RAISED: {e}")
                results.append({"name": name, "status": "raised", "err": str(e)})

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    bad = [r for r in results if r.get("status") not in ("OK",)]
    print("\n==== SUMMARY ====")
    print(f"total cases: {len(results)}, non-OK: {len(bad)}")
    for r in bad:
        print("  BAD:", r)
    return results


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
