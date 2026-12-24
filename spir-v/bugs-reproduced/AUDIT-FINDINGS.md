# FINDINGS.md — Bug-hunting audit of three attention implementations

**Date:** 2026-12-24
**Targets & revisions audited (read-only clones under `/home/opencode/attn-audit/`):**

| Target | Clone | Rev | Notes |
|---|---|---|---|
| PyTorch SDPA / mem-efficient attention | `pytorch/` (blobless, sparse) | `2e5b7d8` (main, 2026-12-24) | `aten/src/attention/` **does not exist** on main; the mem-efficient lineage lives at `aten/src/ATen/native/transformers/cuda/mem_eff_attention/` (legacy xformers-cutlass) + `cuda/flash_attn/` + dispatch in `attention.cpp`/`sdp_utils*` |
| xFormers | `xformers/` (blobless, 601 commits) | `a294494` (main, 2026-12-23) | **All fmha kernels moved to external `mslk` package** (Meta Superintelligence Labs Kernels); xformers is now a re-export shell |
| xFormers kernels (successor) | `MSLK/` (blobless) | main | `meta-pytorch/MSLK`, hosts `memory_efficient_attention`, cutlass/flash/ck/triton kernels |
| SageAttention | `SageAttention/` (201 commits) | `eed55af` (main, 2026-12-04) | Triton + CUDA int8/fp8 quantized attention (SageAttention2/3-era main) |

No git commits were made anywhere. `/home/opencode/emchan-repos/TensorLean` was not touched.
Repro scripts + outputs: `repro/` (vendored alongside this report; originally `/home/opencode/attn-audit/repro/`) (`repro1_sage_triton_attention.py`, `repro2_sage_indices_quant.py`, `repro3_xformers_unbind.py`, `outputs.txt`).

**Honesty labels used below:**
- **[CONFIRMED]** — bug verified by code reading *and* a repro (NumPy port of the exact kernel logic, or exact index arithmetic).
- **[CONFIRMED-CODE]** — wrong logic verified directly in source with a concrete trigger; not GPU-executed (no torch/GPU in this environment).
- **[SUSPICIOUS]** — pattern worth reporting upstream; impact conditional.
- **[OPEN-UPSTREAM]** — existing open issue, verified still present at current HEAD.
- **[FIXED]** — confirmed fixed in current source (listed for pattern-matching value).
- **[CLEAN]** — reviewed and found correct.

---

## 1. Ranked findings

### 1. [HIGH] SageAttention: fully-masked rows silently attend to the masked-out keys (bool mask), or return NaN (float `-inf` mask)
**Label:** [CONFIRMED] + [OPEN-UPSTREAM: thu-ml/SageAttention#419]

**File:** `SageAttention/sageattention/triton/attn_qk_int8_per_block.py:39,46-53`
```python
mask_block = tl.load(mask_ptrs + start_n * stride_maskn, mask=..., other=False)
...
qk = qk + tl.where(mask_block, 0, -1.0e6)     # line 49 (bool)
...
qk += tl.where(k_mask, 0, -1.0e6)             # line 53 (no user mask)
```
**Why it's wrong:** softmax is shift-invariant. For a query row whose keys are *all* masked **within a tile that also contains unmasked rows** (so the `tl.max(mask_block)==0 → skip` shortcut at :36-37 does not fire), every logit gets the *same* constant `-1.0e6`; the constant cancels exactly during `p = exp2(qk - m_ij)` normalization. Result: the row attends to **all keys with the full softmax weight** — the mask is 100% ignored, silently (not NaN, not zeros). The sibling causal/varlen kernels use `float('-inf')` (e.g. `attn_qk_int8_per_block_causal.py:46`), which at least yields NaN; this file was *regressed* back to `-1.0e6` by later commits (history: `3917283` fixed `-1e6`→`-inf`, `f78d412`/`499828b` reintroduced `-1e6` here). With a **float mask containing `-inf`** on an all-masked row in the first processed block, `m_i=-inf, m_ij=-inf → (-inf)-(-inf)=NaN` poisons `l_i` → NaN output for that row.

Reference behavior (flash/SDPA): fully-masked row → 0 output (or at minimum an error/NaN the user can see) — never "attend anyway".

**Severity:** HIGH — silent wrong output for a common pattern (padding rows, custom block masks, prefix masks). Affects `sageattn_qk_int8_pv_fp16_triton` (`attn_mask` argument).

**Repro:** `repro/repro1_sage_triton_attention.py` A & B (faithful port of `_attn_fwd_inner`):
```
A) reference row0 norm = 0 ; Sage row0 norm = 8.18
   == softmax(unmasked logits) row0? True (max diff 7.1e-05)   <-- mask ignored
   partially-masked rows match reference: True (1.02e-05)
B) float -inf mask: Sage row0 contains NaN: True
```
**Fix direction:** use `float('-inf')` consistently + add the xformers-style guard (`alpha = where(m_i_new == -inf, 0, alpha)`) — xformers had exactly this bug and fixed it (commit `63d7f30`, later widened to causal/local); SageAttention has no such guard anywhere.

---

### 2. [HIGH] SageAttention causal Triton kernel: out-of-bounds `K_scale` load for `seqlen % 128 ∈ [1,64]` (includes seqlen=64)
**Label:** [CONFIRMED by index arithmetic] + [OPEN-UPSTREAM: thu-ml/SageAttention#418]

**File:** `SageAttention/sageattention/triton/attn_qk_int8_per_block_causal.py:31,40` (same in `attn_qk_int8_per_block_causal_varlen.py:31,41`)
```python
elif STAGE == 2:
    lo, hi = start_m * BLOCK_M, (start_m + 1) * BLOCK_M   # line 31: NOT clamped to kv_len
...
k_scale = tl.load(K_scale_ptr)                             # line 40: unmasked load
```
**Why it's wrong:** `hi` is `(start_m+1)*128` even when `kv_len` is smaller, so the STAGE-2 loop runs a final iteration with `start_n >= kv_len - 64`; `k_scale` has only `cdiv(kv_len, 64)` entries, so the unmasked `tl.load` reads **past the end of the k_scale tensor** (heap OOB read, UB). In that iteration `k` is fully masked (`k=0`) so `qk = 0 * (q_scale * k_scale)` — benign if the garbage scale is finite, but **NaN/Inf garbage (common in recycled CUDA allocations) yields NaN logits → `l_i` NaN → the entire 128-row tile outputs NaN**. K/V loads themselves are correctly masked; only the scale load is unguarded.

**Trigger (exact):** `kv_len % 128 ∈ [1, 64]` with `qo_len == kv_len` (asserted). Verified exhaustively for kv 1..1024: 512 values hit OOB — includes **S=64, S=1, S=17, S=129, S=192…** but not S=1000 (`%128=104`).

**Severity:** HIGH — OOB read (UB; fails under compute-sanitizer) + intermittent all-NaN outputs on very common sequence lengths.

**Repro:** `repro/repro2_sage_indices_quant.py` A (pure index arithmetic, no GPU needed). Upstream issue #418 reports the GPU repro (S=64 → 4096/4096 NaN).

**Fix direction:** `hi = min((start_m + 1) * BLOCK_M, kv_len)` in STAGE-2 (and clamp the varlen variant per-sequence), or mask the `k_scale` load.

---

### 3. [MEDIUM-HIGH] SageAttention varlen causal: no `qo_len == kv_len` assert → silently wrong for decode / KV-cache shapes (top-left mask)
**Label:** [CONFIRMED-CODE] (mask divergence proven numerically; missing assert verified in source)

**Files:**
- `SageAttention/sageattention/triton/attn_qk_int8_per_block_causal_varlen.py` — mask at :46 `mask &= offs_m[:, None] >= (start_n + offs_n[None, :])` is **top-left aligned**; `forward()` (:138-166) has **no `qo_len == kv_len` check**.
- The non-varlen causal kernel *does* assert: `attn_qk_int8_per_block_causal.py:150  assert qo_len == kv_len`.
- The CUDA paths (`csrc/qattn/qk_int_sv_f16_cuda_sm80.cu:218-222`) compute `num_iterations = ceil(min(kv_len, (bx+1)*CTA_Q)/CTA_K)` — also top-left — with **no host-side `TORCH_CHECK(qo_len == kv_len)` when `is_causal`** (grepped all of `csrc/qattn/*`).

**Why it's wrong:** SDPA / flash-attn causal with `qo_len != kv_len` is **bottom-right aligned** (last query sees last key; decode `q=1, kv=N` must see *all* keys). Sage's top-left mask gives: `(q=1, kv=8)` → row0 attends **1 key instead of 8**; `(q=8, kv=4)` → first 4 rows attend fewer keys than they should. Docstrings say "only applicable when qo_len == kv_len", but there is no runtime check in the varlen or CUDA paths — misuse produces **silently wrong output**, not an error. (PyTorch had the mirror-image bug in its CK backend: pytorch/pytorch#204654, fixed by PR #204400 to top-left — see §1.5.)

**Severity:** MEDIUM-HIGH when hit (decode/cross-attn + `is_causal=True` is a plausible API misuse), mitigated only by a docstring.

**Repro:** `repro/repro2_sage_indices_quant.py` E (mask matrix comparison).

---

### 4. [MEDIUM] xFormers: `unbind`/`stack_or_none` with negative `dim` computes wrong strides → silently wrong data
**Label:** [CONFIRMED] + [OPEN-UPSTREAM: facebookresearch/xformers#1417]

**File:** `xformers/xformers/ops/unbind.py:19-21` and `:66`
```python
if len(tensors) <= 1 or dim > tensors[0].ndim:   # line 19: no `dim < 0` normalization
    return None
...
input_shape.insert(dim, len(tensors))            # line 66: insert(-1, ...) inserts BEFORE last elem
```
**Why it's wrong:** with `dim=-1` the loop `if i == dim` never fires (i ≥ 0), so the new-axis stride is never appended and every stride is read shifted (`stride(i-1)`), yielding wrong strides for the stacked view; `list.insert(-1, n)` also inserts at the wrong position. For genuinely stacked views the offset sanity-check happens to fail → falls back to `torch.stack` (correct but slow); for **1-element-offset views** (e.g. column slices `A[:,0:2], A[:,1:3]`) the checks *pass* → `as_strided` with wrong strides → **silently wrong output**.

**Note:** this is a **stale duplicate**: MSLK's fixed copy (`MSLK/mslk/attention/fmha/unbind.py:20-22`) normalizes `dim < 0` first, but `xformers/ops/__init__.py:42` imports the **local** buggy `.unbind`. The fix never propagated back from MSLK to xformers main.

**Severity:** MEDIUM — silent wrong data, but only for negative `dim` + specific view patterns.

**Repro:** `repro/repro3_xformers_unbind.py`:
```
column slices ... unbind(-1): xformers strides (1, 4, 1)  <-- wrong
                             MSLK     strides (4, 1, 1)  <-- correct
xformers silent wrong result: 8/12 elements wrong
```

---

### 5. [MEDIUM] SageAttention: per-block Triton quantization reads *undefined* masked lanes into `tl.max` → tail-block scales poisoned
**Label:** [CONFIRMED semantics + quantified impact] + [OPEN-UPSTREAM: thu-ml/SageAttention#423]

**Files:** `SageAttention/sageattention/triton/quant_per_block.py:39-42`, `quant_per_block_varlen.py:50-53`
```python
x = tl.load(input_ptrs, mask=offs_n[:, None] < L)   # no other=0.0
x = x.to(tl.float32)
scale = tl.max(tl.abs(x)) / 127.                    # reduction over masked lanes!
```
**Why it's wrong:** Triton documents `tl.load` with `other=None`: *"if `mask[idx]` is false, return `other[idx]`. If `other` is `None`, the masked-out value is **undefined**"* (verified in triton `language/core.py` `load()` docstring). For any tail block (`qo_len % 128 != 0` or `kv_len % 64 != 0`), lanes ≥ L feed **undefined values** into `tl.max(tl.abs(x))`. Any non-zero garbage inflates the scale (quantizes all real data toward 0 → wrong logits); NaN/Inf garbage makes `scale` NaN → NaN int8 output. Impact depends on Triton/LLVM codegen (may materialize zeros in practice → then latent), which is why this is rated below #1/#2 — but it violates documented semantics on *every* non-aligned sequence length.

Contrast: `quant_per_thread.py:41,89` adds `+ 0.0000001` epsilon and the CUDA `QuantInt8Kernel` (`csrc/fused/fused.cu:146`) starts `amax_val = 0.0000001f` — the guard exists elsewhere in the same package but not in the per-block Triton path.

**Severity:** MEDIUM (conditional on codegen; silent accuracy loss or NaN when it fires).

**Repro:** `repro/repro2_sage_indices_quant.py` C (garbage ∈ {1e30, NaN, ±inf} → scale ∈ {7.9e27, NaN, inf} vs true 0.0192).

---

### 6. [LOW-MEDIUM] SageAttention `MeanScaleKernel`: `smooth_v` mean computed over the *padded* length
**Label:** [CONFIRMED-CODE] (exact bias quantified arithmetically)

**File:** `SageAttention/csrc/fused/fused.cu:334,380`
```cpp
uint32_t fp8_padded_num_tokens = (num_tokens + 15) / 16 * 16;   // line 334
...
s_mean_val = block_sum_val / fp8_padded_num_tokens;              // line 380: divides by PADDED count
```
**Why it's wrong:** loop 1 sums exactly `fp8_padded_num_tokens` elements (zeros in the pad region — pad *is* zeroed, verified: `transpose_pad_permute_cuda` instantiates `TransposePadPermuteKernel<..., pad_zero=true>` at `fused.cu:931`), but the divisor is the padded count instead of `num_tokens`. The returned `vm` (mean of V along seq) is therefore biased toward 0 whenever `kv_len % 16 != 0`: **47% low at kv_len=17, 31% at 33, 19% at 65** (repro2 D). Reachable via `sageattn_qk_int8_pv_fp8_cuda(pv_accum_dtype="fp32", smooth_v=True)` on sm89 — under-corrects the V-smoothing it exists to do. (`SubMeanKernel` used by the fp16 path takes the mean from *Python* (`v.mean()`) and is correct.)

**Severity:** LOW-MEDIUM — accuracy only, no NaN; degrades exactly the "large value bias" cases smooth_v targets.

---

### 7. [LOW] SageAttention per-block quant: zero-scale has no epsilon → `0/0` NaN → `float→int8` cast is UB
**Label:** [CONFIRMED-CODE] (behavior benign-in-practice, but UB + inconsistency)

**Files:** `quant_per_block.py:42`, `quant_per_block_varlen.py:53` (`scale = tl.max(tl.abs(x)) / 127.` — no epsilon) vs `quant_per_thread.py:41` (`+ 0.0000001`).
An all-zero block (possible after `k - km` smoothing of a constant K row, or degenerate inputs) → `scale=0` → `x/scale = NaN` → `.to(tl.int8)` of NaN is undefined in CUDA/Triton. In practice the downstream `qk * (q_scale * k_scale)` multiplies by the 0 scale so *output* stays correct (0 logits is the right answer for zero vectors), but the cast itself is UB (could legally trap/poison under sanitizer builds). Also `fused.cu:371-380`: `block_sum_val` is read uninitialized when `sub_mean=false` (dead value — `s_mean_val` is never used on that path — so benign, but it is an uninitialized read).

**Severity:** LOW (UB hygiene; inconsistent guard vs the rest of the package).

---

### 8. [LOW] SageAttention sm89: LSE store guard missing the tile check that sm80/sm90 got
**Label:** [SUSPICIOUS]

**Files:** `csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh:699` vs fixed `qk_int_sv_f16_cuda_sm80.cu:664`
```cpp
// sm80 (fixed by b0a347c):
if (lse_idx < qo_len && (lane_id % 4) < 2 * num_tiles_q)   // tile guard
// sm89 (still):
if (lse_idx < qo_len)                                      // only length guard
```
**Why it matters:** the sm80 fix (`b0a347c`) exists because lanes mapping to nonexistent Q tiles used to write **garbage LSE into valid indices** (silent wrong backward). sm89's layout (`fq = (lane_id%4)/2`) hard-assumes 2 tiles; if any instantiation runs `num_tiles_q == 1`, lanes with `fq=1` still pass `lse_idx < qo_len` and overwrite valid LSE entries. Safe today only if the template is never instantiated with 1 tile — brittle, one-line fix available.

---

### 9. [LOW, latent] MSLK split-KV paged kernel: int32 multiply before the int64 cast
**Label:** [SUSPICIOUS]

**File:** `MSLK/mslk/attention/fmha/_triton/splitk_kernels.py:418-423`
```python
physical_page_idx = tl.load(block_table + ...).to(tl.int32)
kv_row = (physical_page_idx * PAGE_SIZE + block_offset_in_page * BLOCK_N).to(tl.int64)
```
The widening cast happens *after* the multiplication, so `physical_page_idx * PAGE_SIZE` is computed in int32. History shows this was deliberately **reverted** from int64 to int32 the day after commit `89d3014` added int64 (`14f0a4f`) with no documented reason, even though the file's own comments warn that pointer arithmetic must be int64 "as otherwise the offsets may overflow". Units appear to be token rows (overflow needs ~2.1B rows → unrealistic today), so latent — but it is the exact pattern that bit PyTorch mem-efficient attention (pytorch#202434, fixed) and SageAttention Triton (#386).

---

### 10. [LOW, latent] SageAttention CUDA kernels: int32 stride/offset math (the same class as the fixed Triton int64 bug)
**Label:** [SUSPICIOUS]

**Files:** `csrc/qattn/qk_int_sv_f16_cuda_sm80.cu:719` (`int stride_bz_q = query.stride(0)`), `:660` (`Lse + batch_id * (qo_len * num_qo_heads) + ...` in `uint32_t` arithmetic). Commit `7872954`/PR #387 fixed exactly this wrap-around for the **Triton** kernels (`tl.program_id(0).to(tl.int64)` etc., verified present in all 8 Triton files) but the CUDA `int` strides/`uint32` LSE offsets were not touched. Wraps only for >2^31-element address math (huge batches/sequences with non-contiguous views).

---

### 11. [INFO] xFormers main is functionally broken for attention out of the box (`mslk` packaging trap)
**Label:** [CONFIRMED, packaging not numerics]

`xformers/ops/fmha/*.py` are one-line re-exports (`from mslk.attention.fmha.cutlass import ...`); `requirements.txt` lists unversioned `mslk`. PyPI's `mslk 0.0.0` is an **empty placeholder** (894-byte wheel, owner `fbgemm`); the real releases (1.0.0–1.4.0) ship only on PyTorch wheel indexes (`pip install mslk --index-url https://download.pytorch.org/whl/cu130`). So `pip install xformers` from plain PyPI → `xformers.ops.memory_efficient_attention` raises `AttributeError` with an install hint (graceful degradation coded in `xformers/ops/__init__.py`, tests in `tests/test_mslk_compat.py`). Related: open issues xformers#1399, #1374. **Any audit of "xformers attention kernels" must now target `meta-pytorch/MSLK`.**

---

### 12. [OPEN-UPSTREAM] PyTorch SDPA — open correctness issues verified still open at `2e5b7d8`
(cross-referenced from issue-tracker research; each verified against local source or issue state)

| Issue | Area | Status |
|---|---|---|
| pytorch#206817, #200406, #209408 | **cuDNN SDPA backward NaN/non-finite dQ** (B200/SM120, finite masks, head_dim=256) — persists across cuDNN 9.26/9.28; cuDNN-side, not fixable in PyTorch source | open |
| pytorch#210051 | torch.compile takes wrong branch on SDPA output contiguity → **silent wrong branch** (label: correctness (silent)) | open |
| pytorch#209324 | eager `F.scaled_dot_product_attention` **hard crash** when bias last dim is non-contiguous (instead of clean fallback) | open |
| pytorch#204062 | `nn.MultiheadAttention` fp16 fallback returns **NaN** when no fused backend available | open |
| pytorch#206395 | `sdpa_kernel(set_priority=True)` / `TORCH_CUDNN_SDPA_DEPRIORITIZED` broken across ATen/Dynamo/Inductor — users who try to disable the NaN-prone cuDNN backend silently keep it (plumbing exists in `torch/nn/attention/__init__.py:96-119`, full effect unverified) | open |
| pytorch#210052 | SDPA backward fails when `attn_mask` omitted (PrivateUse1) | open |
| xformers#1122 | `BlockDiagonalMask` sized `(M, Mk)` with shorter sliced K/V → **stale-memory results**, no shape validation | open since 2024 |
| xformers#1392 | nondeterministic **NaNs from CUTLASS GQA op** (5-D inputs, seqlen>128, headdim≥256; race) — closed with no visible fix note | closed/unverified |
| xformers#1427 | misaligned address when seq/batch stride % 8 != 0 — **fixed in MSLK**, xformers itself no longer carries the kernel | fixed in MSLK |
| Sage#410 | Blackwell sm120 causal mask predicate misaligned → visible entries zeroed, masked leak | open |
| Sage#414 | sageattn3 `is_causal=True` q_len > kv_len → **GPU hang** on sm121 | open |
| Sage#392 | sm120 captured CUDA-graph replay with new inputs → **silently wrong output** (quant scales baked at capture) | open |
| Sage#420 | int32 pointer-offset overflow in `sageattention3_blackwell/.../api.py:31-43` (`tl.program_id(0)` never widened to int64) → illegal address at B·H·L·D > 2^31 | open |
| Sage#388, #403, #357, #340 | FP8 PV noise >160k seqlen; FP8 hard-crash on SM89; misaligned address on 5060 Ti; Sage3 causal max-diff 2.7 vs SDPA | open |

---

### 13. [FIXED] Recent fixes verified complete in current source (pattern-matching value)

- **PyTorch mem-efficient attention int64 offsets** (pytorch#202434, PR #203345): `kernel_forward.h:254,736,780,1032` now use `int64_t(head_id)*strideH` / `int64_t(iter_key_start)*p.k/v_strideM` — **[FIXED, verified]**. Same pattern remains in Sage CUDA (finding 10) and MSLK splitk (finding 9).
- **PyTorch CK causal alignment** (pytorch#204654, PR #204400): `hip/flash_attn/ck/mha_fwd_ck.hip:296` `causal_top_left ? "t:" : "b:"` + regression test `test/test_transformers.py:3771` parametrized over `(UPPER_LEFT, LOWER_RIGHT) × (256,1024)/(1024,256)/(1,128)/(512,512)` — **[FIXED, verified]**. Documents that PyTorch's canonical `is_causal` is **upper-left** (`torch/nn/functional.py:6648-6650`).
- **PyTorch all-False attn_mask** (pytorch#202546): regression test `test/test_transformers.py:1047` asserts equality to no-mask output — **[FIXED, verified]**.
- **PyTorch dropout seed/offset CUDA-graph segfault** (pytorch#200731): `attention_backward.cu:555-576` branches on `philox_seed.is_cuda()` — **[FIXED, verified]**.
- **Flash non-square causal**: `flash_api.cpp:473` (`seqlen_q==1 → is_causal=false`, bottom-right canonicalization at `:669`) + guard raising *"Flash attention does not support the is_causal flag when seqlen_q != seqlen_k"* (test `test_transformers.py:2398`) — cross-backend semantics cannot silently diverge for flash — **[CLEAN]**.
- **SageAttention GQA smooth-K LSE correction** (history `9cd0915`→`bda24b9`): HEAD `core.py:283,292,596,785,961` uses `km_broadcast = repeat_interleave(...)` with correct layout-dependent `nh_dim`; lse formula `lse/1.44269504 + lse_correction*sm_scale if smooth_k else ...` precedence verified correct — **[FIXED, verified]**.
- **SageAttention in-place `k -= km` caller-tensor mutation** (`e1cac2f`): no `-= km` remains in `sageattention/` — **[FIXED, verified]**.
- **SageAttention int32 Triton offsets** (PR #387): `.to(tl.int64)` present in all 8 Triton kernel entry points — **[FIXED, verified]** (CUDA side not covered → finding 10).
- **SageAttention `smooth_k` dropped by dispatcher** (PR #412): `core.py:151-161` forwards `smooth_k=` on every arch branch — **[FIXED, verified]**.
- **xformers split-K OOB heuristic** (history `3e4a1b4`): bounds-check condition extended to `N_CTX_K % BLOCK_N_PER_SPLIT != 0` with a `nanify_oob_seqlen` test — **[FIXED, verified in last full version]**.
- **xformers cp.async smem race** (`55a4798`): `drain_cp_asyncs()` pattern present in PyTorch's vendored copy (`mem_eff_attention/mma_from_smem.h:932-937`) — **[FIXED in both]**.

---

## 2. Coverage log

### Reviewed in depth (code-walk with bug checklist: strides, tails, causal, dtype/scale, NaN paths, sync, init)
- **SageAttention (most complete coverage):**
  - `sageattention/core.py` (all 5 entry points + dispatcher + varlen): GQA broadcast, lse correction, head-dim padding, layout strides, `smooth_k/v` paths.
  - `sageattention/quant.py` + `csrc/fused/fused.cu` (QuantInt8Kernel, SubMeanKernel, TransposePadPermuteKernel, MeanScaleKernel, host wrappers incl. shape checks, both pybind overloads of `quant_per_block_int8_cuda` — arity mismatch suspicion resolved: two legitimate overloads, `pybind.cpp:23-24`).
  - All 7 Triton kernels in `sageattention/triton/` (causal, non-causal, varlen causal, varlen non-causal, quant per-block, quant per-block varlen, quant per-thread incl. dead int4 kernels).
  - `csrc/qattn/` sm80 (`qk_int_sv_f16_cuda_sm80.cu`: prologue/middle/epilogue structure, causal `num_iterations`, mask sentinels `-5e6`, scale index math for all 3 quant granularities, LSE guard) and sm89 (`qk_int_sv_f8_cuda_sm89.cuh`: unpredicated middle-iteration loads safety, unconditional last-iter out-of-bound mask at `:517`, V zero-padding dependency, LSE guard).
  - **Checked clean (Sage):** equal-length causal mask arithmetic (two-stage split, inclusive diagonal, `k_mask` tails); GQA `off_h // num_kv_groups` strides in all kernels; per-thread scale row mapping (triton `row % 8` ↔ CUDA `lane_id/4` under m16n8k16 fragment layout) consistent; online-softmax overflow safety (repro1 C: logits ±100, all-equal rows, kv_len=1 tail all match reference ≤2.6e-4); quant round-trip error ≤ scale/2 (repro2 B); non-causal `k_scale` indexing in-bounds; `k_scale` OOB *not* present in non-causal; sm89/sm80 V-tail safe via zero-padded V (`pad_zero=true` verified at `fused.cu:931`) + predicated epilogue K loads; `l_i=1.0`/`m=-5e6` sentinel init benign for reachable states (proven for causal+equal+kv>0); `sm_scale` fusion: per-block fuses `sm_scale*log2e` into q_scale, per-thread ignores it in quant but the CUDA kernel applies `original_sm_scale` in `update_mdo` — consistent (the `sm_scale` parameter of `per_thread_int8` at `quant_per_thread.py:183-184` is dead code, INFO only).
- **PyTorch:**
  - `torch/nn/attention/bias.py` (CausalVariant enum values 1/2 ↔ `CustomMaskType` `CausalFromTopLeft=1/CausalFromBottomRight=2` mapping — **clean**; `_materialize_causal_mask` tril/triu window arithmetic — **clean**; `_dispatch` three-way branch incl. flash padding + `og_scale` — **clean**).
  - `torch/nn/functional.py` SDPA docs (`is_causal` = upper-left for non-square), `attention.cpp` backend switch (mask+causal mutual exclusion, GQA enable, pad/postprocess), `flash_api.cpp` causal canonicalization, `sdp_utils_cpp.h` mask enum.
  - `mem_eff_attention/kernel_forward.h` (stride int-widths, causal diagonal offset params, int64 fixes, MQA single-query trick guards at `:312-328`).
  - Test files: `test_transformers.py` (causal variant cross-backend tests, non-square flash guard, all-false mask), `test/nn/attention/*`.
  - **Checked clean (PyTorch):** causal semantics consistency story (upper-left canonical; flash guarded; CK fixed; mem_eff mask enum mapping correct); int64 offset fixes present; dropout-seed device fix present.
- **xFormers / MSLK:**
  - `xformers/ops/unbind.py` (buggy local copy — finding 4), `xformers/ops/fmha/*` (re-export stubs), `xformers/ops/__init__.py` import wiring, `swiglu_op.py` unbind call sites.
  - MSLK `mslk/attention/fmha/attn_bias.py` (`_materialize_causal_mask` incl. bottom-right shift and local window — **clean**), `unbind.py` (fixed — **clean**), `_triton/splitk_kernels.py` (page-idx int32 — finding 9), fmha module inventory.
  - **Checked clean (MSLK):** causal bias materialization math; unbind negative-dim handling.

### Reviewed lightly / by issue+history cross-reference only
- MSLK `csrc/attention/cuda|ck` cutlass/flash/ck kernels (thousands of lines) — not walked; relied on issue history (#1417/#1427/#1392) and the fact that xformers' historical fixes (`3e4a1b4`, `55a4798`, MQA-trick guards) were analyzed in their last full versions.
- PyTorch `aten/src/ATen/native/cudnn/` and `third_party/flash-attention` — excluded from sparse checkout; cuDNN items verified via issue state + `git show`.
- SageAttention `sageattention3_blackwell/` (Blackwell-only; issues #410/#414/#420/#392 listed, not source-verified).
- PyTorch flex_attention / inductor fused-attention paths — not reviewed (out of the three named targets' core).

### Could not be tested, and why
- **No GPU execution:** `torch` is not installed and installing CUDA wheels was ruled out (RAM pressure: 25/31 Gi used + heavy build; CPU-frequency cap). All CUDA/Triton kernels were analyzed statically; numeric claims rest on **faithful NumPy ports** of the kernel algorithms (`repro/*.py`) and exact index arithmetic. Triton masked-load "undefined" behavior (#5) depends on real codegen and could not be executed — rated MEDIUM for that reason.
- **PyTorch git history is shallow (151 commits):** `git log --grep=fix` over attention paths yielded only 3 commits; history mining was compensated by deepening xformers (601) and SageAttention (201) and by the issue-tracker sweep.
- **`aten/src/attention/` absent at main:** the mission's "newer cutlass FMHA path" does not exist at the audited revision (verified via `git ls-tree`); the legacy `mem_eff_attention/` + `flash_attn/` paths were audited instead.
- Determinism-mode violations and race conditions: only statically assessed (cp.async drain pattern verified present); no race repro attempted.

---

## 3. Methodology notes

1. **Environment:** 31 Gi RAM + 64 Gi swap with a concurrent heavy build → all clones were `--filter=blob:none` (+ `--depth 1`, deepened afterwards for history); PyTorch used `--sparse-checkout` (cone mode: `aten/src/ATen/native/transformers`, `torch/nn`, `test`). No commits were created; `/home/opencode/emchan-repos/TensorLean` untouched. `python3 -c "import torch"` failed → **no torch installed**; only `numpy` was added (`pip install --user --break-system-packages numpy`, venv creation unavailable due to missing ensurepip).
2. **Three parallel workstreams:** (a) my own targeted source review against the bug checklist (indexing/stride math, seqlen tails, causal arithmetic, dtype/quant scales, NaN paths, shared-memory sync, uninitialized memory); (b) a background agent mining git history (`git log --grep` + per-fix diff inspection for 20 candidate fixes, checking whether each fix was complete); (c) a background agent sweeping GitHub issue trackers (≈14 API queries) and verifying each claimed bug against the local checkouts. The `mslk` dependency discovered during review was cloned separately (`meta-pytorch/MSLK`) because xformers' kernels had moved there.
3. **Differential numeric testing (CPU, NumPy):** three repro scripts port the *exact* algorithmic semantics of the suspect code paths rather than re-implementing attention from scratch:
   - `repro1`: Sage Triton `_attn_fwd_inner` (log2-domain online softmax, `-1e6` additive mask constants, block loop, masked loads) vs a float64 softmax reference with `-inf` masking. **Calibration incident worth recording:** the first port run showed 0.44 "errors" everywhere; root cause was *my* omission of the `log2(e)` logit scaling that Sage fuses into `q_scale` (`quant_per_block.py:87  sm_scale * 1.44269504`) — after folding it in, clean cases match to 1e-5 and the masked-row bug isolates to 7e-5 from exact "softmax-without-mask". This incident itself confirms the log2e fusion and the `lse / 1.44269504` de-scaling in `core.py:335` are mutually consistent.
   - `repro2`: exact index arithmetic for the causal STAGE-2 scale loop (exhaustive kv 1..1024), quant scale edge cases (zero, epsilon, garbage masked lanes, round-trip bound), padded-mean arithmetic, causal mask matrix comparison.
   - `repro3`: verbatim ports of xformers' and MSLK's `get_stack_strides`/`stack_or_none` over a minimal fake-tensor model with ground-truth `torch.stack` semantics.
4. **Cross-validation:** every candidate bug found by my own review was checked against the issue-tracker and history agents' findings (independently, then merged); e.g. findings 1, 2, 5 correspond to issues #419, #418, #423 which I verified still present at HEAD; finding 4 corresponds to #1417 where I additionally identified that MSLK's copy is fixed while xformers' local copy is not (the fix never propagated).
5. **No GitHub interaction was performed** (per policy: no issues/PRs opened or commented); upstream issues were only read. All artifacts live under `/home/opencode/attn-audit/` (clones, `repro/`, this report).
