# FINDINGS.md — Attention-implementation bug hunt, wave 2 (Tiers 1–2 remainder)

Date: 2026-12-24 · Host: RTX 3060 (sm_86), torch 2.14.1+cu126, triton 3.8.0, numpy 2.5.5
Targets: (1) Triton fused-attention tutorial, (2) PyTorch SDPA MATH vs NumPy oracle,
(3) FLASH/CUDNN/EFFICIENT cross-backend, (4) flex_attention.

**Bottom line:** 7 confirmed bugs (all in the Triton tutorial; targets 2–4 checked clean),
plus 2 minor/suspicious patterns. Findings are ranked below. All repro scripts are in this
directory; every "confirmed" claim below was executed on the RTX 3060 unless stated.

---

## 1. Ranked findings

### CONFIRMED BUGS

---

#### BUG-1 (HIGH) — Triton tutorial: causal forward silently wrong after a non-causal autotune (autotune cache key omits STAGE)
- **Where:** `python/tutorials/06-fused-attention.py:174` (`key=["N_CTX","HEAD_DIM","FP8_OUTPUT","warp_specialize"]` — no `STAGE`/`causal`)
  and `prune_invalid_configs` `:154-163`; root enabler in triton 3.8.0 `python/triton/runtime/autotuner.py:243-281`
  — `prune_configs()` (which drops the invalid `BLOCK_M < BLOCK_N` configs for causal) is called **only when
  `key not in self.cache`**; on a cache hit the cached config is used unpruned.
- **Why wrong:** For causal (`STAGE=3`), the off-band loop `_attn_fwd_inner` runs
  `range(0, start_m*BLOCK_M, BLOCK_N)` with **no mask** (STAGE==1 branch, `:55-56,77-79`).
  If `BLOCK_N > BLOCK_M`, the first iteration overshoots the diagonal and includes future keys
  unmasked → wrong softmax. The Dec-2025 fix (#8853) only prunes at tune time; because the cache
  key ignores STAGE, a non-causal call tuned first caches a `BLOCK_M=64, BLOCK_N=128` config, and the
  subsequent causal call reuses it **without re-pruning**.
- **Severity:** HIGH — silent wrong results (not a crash), depends only on call order in one process.
- **Evidence (executed):** `test_triton_tutorial.py::test_autotune12495`, log `triton_results.log:86-92`:
  non-causal with `(64,128)` → max_err 9.8e-4 (legal); same cached config for causal → **max_err 1.116**
  (vs 4.9e-4 when the config is valid). Source path confirmed in installed `autotuner.py`.
- **Repro:**
  ```python
  fa._attn_fwd.cache.clear()
  fa.attention(q,k,v, False, 0.5, False)            # tunes; may pick BLOCK_M<BLOCK_N
  out = fa.attention(q,k,v, True,  0.5, False)      # cache hit -> no pruning -> WRONG
  ```
  (our run needed the cache entry forced to `(64,128)` because on this 3060 the tuner
  naturally picked `(64,32)`; the forced demo shows the mechanism deterministically.)
- **Overlap:** **duplicates open upstream PR #12495** ("[Tutorial] Fix wrong causal output in
  fused-attention autotuning", open, 0 comments, unfixed at HEAD). I found it independently via
  source review before locating the PR; my contribution beyond the PR: pinpointing that
  `autotuner.run()` skips pruning on cache hits (the PR only adds STAGE to the key) and a
  deterministic forced-cache repro. Not in TensorLean's table.

---

#### BUG-2 (HIGH) — Triton tutorial: `N_CTX` not a multiple of `BLOCK_M` → out-of-bounds writes + head/batch aliasing corruption + (non-causal) fake-key softmax dilution
- **Where (three mechanisms, one root: no tail handling in forward):**
  1. **Unmasked epilogue store** `06-fused-attention.py:243-244`:
     `m_ptrs = M + off_hz*N_CTX + offs_m; tl.store(m_ptrs, m_i)` — `offs_m` runs to
     `start_m*BLOCK_M + BLOCK_M - 1` with **no mask** → writes past the `Z*H*N_CTX` M tensor.
  2. **Flat-descriptor aliasing:** `desc_q/desc_k/desc_o` are built over the flattened
     `y_dim = Z*H*N_CTX` rows (`:194-206`). For the last partial q-block, OOB rows
     (`N_CTX … block_end`) are still *in-bounds* for the descriptor, so
     `desc_o.store` writes the garbage rows of head/batch `h` **into head/batch `h+1`'s valid
     first rows** (and `desc_q.load` reads the next head's data as if it were the current head's
     OOB rows). For a single head/batch the rows fall past `y_dim` and are dropped (causal then
     works), which is why H=1 causal passed and H=2 failed.
  3. **Non-causal STAGE 3** (`:61-62,67`): loop runs to `hi=N_CTX` in `BLOCK_N` steps with no
     masking; OOB keys are zero-filled by the descriptor (H=1: dilution error ~0.04) or alias the
     next head's real K data (H=2: **error 0.34**, they act as unmasked extra keys).
- **Severity:** HIGH — silent wrong outputs for very common seqlens (100, 130, 500, 65 …) plus
  genuine memory corruption (OOB writes past M). The tutorial never asserts `N_CTX % BLOCK_M == 0`
  in forward (backward asserts only `N_CTX % 128 == 0`, `:592`).
- **Evidence (executed):** `test_triton_tutorial.py::test_tails` (guard-banded `torch.empty`
  detector) + `debug_isolate.py` + `test_triton_fillin.py`:
  - 458 guard floats overwritten across 5 seqlens (causal & non-causal) — OOB M stores;
  - causal L=100: **batch/head 0 correct (2.4e-4), head 1 rows 0–27 wrong (max err 1.45)** —
    exactly the 28 = `64 − (100−64)` OOB rows of the last block, aliased into head 1;
  - B=2,H=1,L=100: batch 0 clean, **batch 1 rows 0–27 wrong (err 1.45)** — cross-batch aliasing
    (`fillin_results.log`), deterministic across 5 runs (no race, just wrong);
  - non-causal L=100: every row wrong (H=1: 0.043 from zero-filled fake keys; H=2: 0.345 from
    aliased next-head keys).
- **Repro:** `python3 test_triton_tutorial.py tails` (guard-band detector + errors, see
  `triton_results.log:94-107`), isolation: `python3 debug_isolate.py`, batch variant:
  `python3 test_triton_fillin.py`, or minimal:
  ```python
  q,k,v = torch.randn(1,2,100,64,device='cuda').half().requires_grad_(), ...
  out = fa.attention(q,k,v, True, 0.5, False)   # rows 0..27 of head 1 are garbage
  ```
- **Overlap:** no upstream issue found (searched `N_CTX multiple`, `q_len decrease` → #2059 is the
  2023 block-pointer era and now fails as a clean `AutotunerError` for N_CTX<64 — verified).
  Not in TensorLean's table.

---

#### BUG-3 (MEDIUM-HIGH) — Triton tutorial: causal stage-2 mask uses `-1.0e6` instead of `-inf` → row attends its future keys under large (but fp16-representable) logits
- **Where:** `06-fused-attention.py:74`: `qk = qk * qk_scale + tl.where(mask, 0, -1.0e6)`.
- **Why wrong:** The mask is a *finite penalty applied before* the running-max. If a masked
  (future) key's scaled score exceeds the best visible score by >1e6, `m_ij` (`:75`) is taken from
  masked entries; after subtracting `m_ij`, masked keys get `p≈exp2(0)=1` while the visible key
  underflows to 0 → the row's output is a mixture over **future keys** (or 0), instead of its past.
  Threshold at default `sm_scale=0.5`: raw `q·k ≳ 1.4e6`, e.g. D=64 with values ≈300 — well within
  fp16 (max 65504).
- **Severity:** MEDIUM-HIGH — silent wrong row(s), no NaN, reachable at default scale with
  adversarial-but-legal fp16 inputs.
- **Evidence (executed):** `test_triton_tutorial.py::test_extreme1e6`, `triton_results.log:109-114`:
  row 0 output `[0,0,0,0]` vs reference `[5,5,5,5]` (err **5.0**) at both `scale=100` and
  `scale=0.5, k=30000`; all other rows correct — exactly the predicted single-row collapse.
- **Repro:** `python3 test_triton_tutorial.py extreme1e6`.
- **Overlap:** this is the **same bug class as TensorLean/SageAttention bug (H)** (finite mask
  constant instead of `-inf`, their `attn_qk_int8_per_block.py:49,53`, upstream Sage#419) but in a
  **different codebase** — it *extends* their finding pattern to the Triton tutorial; their table
  has no such Triton entry. No upstream triton issue found for the `-1e6` constant.

---

#### BUG-4 (MEDIUM) — Triton tutorial: backward pre-scales K **in fp16** → gradients wrong by ~0.5–1 % for large `|k·scale|` (root cause of open issue #5971)
- **Where:** `06-fused-attention.py:590`: `arg_k = arg_k * (ctx.sm_scale * RCP_LN2)` — `arg_k` is an
  fp16 tensor, so the product rounds to fp16. fp16 ulp grows with magnitude (ulp(54.8) = 0.031),
  so `q·arg_k` (used to recompute `P` in `_attn_bwd_dkdv:293-294`) carries ~1 % error whenever
  `|k·scale| ≳ 10`. The forward avoids this by scaling in fp32 *after* the dot (`:79`), which is why
  forward is accurate while gradients are not.
- **Severity:** MEDIUM — precision bug with real wrongness on representable inputs; also makes the
  tutorial's own test gate (`atol=1e-2, rtol=0`, `:687-689`) unsatisfiable for large-magnitude
  gradients (a test-design defect in itself).
- **Evidence (executed):** `debug_5971.py` on upstream #5971's exact input:
  - `sm_scale=0.5` (fp16 pre-scale): dq 0.322, dk 0.0119, **dv 0.2697** vs fp64 (rel 5.1e-3);
  - `sm_scale=2·ln2` (pre-scale becomes exact ×2 in fp16): **dv 0.0134** (20× better), dq 0.2135
    (rel 9.2e-4 ≈ fp16 output-rounding floor);
  - control: the tutorial's own fp16 reference is within 0.0197 of fp64 — the *kernel* is the
    deviant (13.6× worse than fp16 noise), so this is not merely "fp16 is imprecise".
- **Repro:** `python3 debug_5971.py`.
- **Overlap:** **reproduces open upstream issue #5971** ("test_op assertion fails for specific
  input", open since 2025-02) at HEAD, and **adds the missing root cause** (the issue has none:
  commenters only guessed "numerical"). Fix direction: keep `arg_k` in fp32 (or rescale so the
  multiply is exact).

---

#### BUG-5 (MEDIUM) — Triton tutorial: `HEAD_DIM=16` is claimed supported but cannot run
- **Where:** `06-fused-attention.py:512` `assert HEAD_DIM_K in {16, 32, 64, 128, 256}`; config
  space `:133-139` has `BLOCK_N ∈ {32,64,128}`; `tl.static_assert(BLOCK_N <= HEAD_DIM)` at `:188`.
  `prune_invalid_configs` does not filter on HEAD_DIM.
- **Why wrong:** For HEAD_DIM=16 every config violates `BLOCK_N ≤ HEAD_DIM`; the autotuner catches
  the `CompileTimeAssertionFailure` during benchmarking, still caches "a" config, and the real
  launch then raises.
- **Severity:** MEDIUM — advertised configuration hard-crashes.
- **Evidence:** `test_triton_fillin.py` → `CompileTimeAssertionFailure: … static_assert(BLOCK_N <= HEAD_DIM)`
  for causal and non-causal (`fillin_results.log`). D=32/64/128/256 forward fine.
- **Overlap:** no upstream issue found; not in TensorLean's table.

---

#### BUG-6 (MEDIUM) — Triton tutorial: backward hard-codes `NUM_STAGES=5` → shared-memory overflow on all consumer GPUs for HEAD_DIM≥128
- **Where:** `06-fused-attention.py:585` `NUM_WARPS, NUM_STAGES = 4, 5` (no tuning/fallback);
  `_attn_bwd` keeps k+v (and pipelined q/do) resident.
- **Why wrong:** sm_86 (RTX 30xx/40xx, 101376 B shared/block) cannot hold it:
  HEAD_DIM=128 needs **109568 B**, HEAD_DIM=256 needs **218112 B** → `OutOfResources` at launch.
  A100 (163 KB)/H100 fine — which is why upstream CI passes.
- **Severity:** MEDIUM — crash (not silent) but blocks the tutorial's headline config (d=128
  backward) on every consumer Ampere/Ada GPU, i.e. the exact audience of a tutorial.
- **Evidence:** `triton_results.log:1-34` (sanity d=128 bwd) and `fillin_results.log`
  (d=128 and d=256 bwd, causal and non-causal); forward OK for both dims (d=256 fwd err 4.9e-4).
- **Overlap:** searched upstream (`OutOfResources`, `101376`, `shared memory` + tutorial) — no
  matching issue; not in TensorLean's table.

---

#### BUG-7 (MEDIUM-LOW) — Triton tutorial: forward accepts invalid inputs and returns silent garbage
- **Where:** `_attention.forward` `:506-573` — asserts only head-dim equality/membership (`:511-512`).
  Descriptor strides are hard-coded `[HEAD_DIM, 1]` over a flattened `y_dim` (`:195-206`),
  i.e. contiguity and equal q/k/v seqlens/heads are assumed but never checked.
- **Evidence (executed):**
  - non-contiguous q (slice with head-dim stride 2): **no assert, max_err 5.94** (`triton_results.log:123`);
  - k/v seqlen = 2×q seqlen: runs silently, wrong mapping for h≥1 (`:129`);
  - GQA (k/v with half the heads): runs, reads past k/v → 31232 NaNs, no error (`:130`).
  Backward's stride asserts (`:579`) fire only after the wrong forward has already run.
- **Severity:** MEDIUM-LOW — API misuse → silent wrong/OOB reads; one `is_contiguous()` +
  shape assert each would fix it.

---

### SUSPICIOUS / MINOR (not counted as confirmed bugs)

- **S-1** `backward` returns 7 gradients for 6 forward inputs (`:616` `return dq, dk, dv, None, None, None, None`)
  — upstream issue **#7666** open. Verified at runtime: torch 2.14 **tolerates** the extra `None`
  (backward completes, grads correct). API-hygiene only; peterbell10's assessment still holds.
- **S-2** Stage-1 computes `tl.max(qk,1) * qk_scale` (`:78`) instead of `tl.max(qk*qk_scale)` —
  equivalent only for non-negative `sm_scale`; a negative scale would silently invert the max.
  Negative scale is a legal (if unusual) SDPA input; untested path, no repro attempted.
- **S-3** Tiny `N_CTX < 64` (upstream #2059 class): now raises a *clean* `AutotunerError`
  ("No valid autotuner configs after pruning") for L=8/32 — graceful failure, not wrong results
  (verified). L=64 works (err 3.1e-5).

### CHECKED CLEAN (targets 2–4 + triton core paths)

- **Target 2 — SDPA MATH vs independent fp64 NumPy oracle: CLEAN.** 178 adversarial cases
  (`test_sdpa_math.py`): seqlens 1/17/127/129/1024 + non-square, causal diagonal boundaries,
  GQA (8/1, 8/2, 6/3 via `enable_gqa`), all-masked rows/columns/diagonal-only, float & bool &
  broadcast masks, exp-overflow logits (±100 … ±1e4), subnormals, ±inf inputs, fp32/fp64/fp16.
  All match the oracle within dtype precision; the extreme-logit deviations (≤7.5e-4) were shown
  to be inherent fp32 precision by a faithful fp32 simulation (`precision_control.py`: torch-vs-f64
  ≈ sim32-vs-f64 ≈ torch-vs-sim32). Documented conventions: fully-masked row → **all-zero output**
  (not NaN); `is_causal` + `attn_mask` mutually exclusive (raises); bf16 CPU MATH unsupported
  ("Got unsupported ScalarType BFloat16"); fp32 non-square causal = top-left tril.
- **Target 3 — cross-backend (MATH oracle vs FLASH vs CUDNN vs EFFICIENT): CLEAN, zero
  divergences** in 69 forward + 6 backward + nested + dropout cases (`test_backends.py`,
  `backends_results.log`, `bwd_nested.log`): square/non-square (q≠kv, incl. causal — CUDNN runs it
  and agrees with MATH's top-left convention), head dims 16/32/64/96/128/256, fp16/bf16/fp32,
  GQA, bool/float/all-masked-row masks, ragged batch (NJT vs per-sequence dense: MATH 1.5e-3,
  FLASH exact 0.0, EFFICIENT 4.9e-4), backward grads (all backends ≤1.6e-2 on bf16, MATH ≈fp64),
  dropout determinism (same-seed identical for MATH/FLASH/EFFICIENT). All unsupported combinations
  **raise guarded errors**: flash non-square causal, flash attn_mask, flash/cudnn fp32, cudnn
  kv_len=1, cudnn D=256, cudnn dropout not a multiple of 1/16, all backends on
  `is_causal+attn_mask`. (Consistent with wave 1's "flash guards verified at HEAD" — no new
  divergences found, nothing re-litigated.)
- **Target 4 — flex_attention: CLEAN, 56/56 cases pass** (`test_flex.py`, `flex_results2.log`),
  fwd errors ≤1.2e-7 and bwd ≤3.1e-6 (fp32 noise): causal at tile edges (127/128/129/255/256/257),
  non-square tails (17×31, 127×129, 129×127, 1×127, 127×1, 200×65), custom mask_mods (diagonal-only,
  ±70 band crossing 64/128 tile boundaries, block-aligned alt-64 pattern, head-dependent,
  fully-masked row → 0), GQA 8/2 & 8/1 fwd+bwd, D ∈ {16,32,96,128,256} fwd+bwd, fp16/bf16,
  score_mod relative-position bias, decode path (q=1/3/17 vs kv=129), extreme std=30 logits,
  all-masked → exactly 0. Source review of the lowering (`kernel/flex/flex_attention.py`),
  templates (`common.py.jinja`, `flex_attention.py.jinja`, `flex_backwards.py.jinja`,
  `utilities.py.jinja`): tail masking is `IS_DIVISIBLE`-gated with `load_checked_2d` zero-fill and
  `offs < LEN` score forcing, fully-masked rows handled via `l_i==0 → 1` (matches MATH's 0-output
  convention), GQA via `off_hkv = off_hq // GQA_SHARED_HEADS`, full/partial block classification is
  exact element-wise materialization (no sampling) — no defect found.
- **Triton core paths:** standard-shape fwd+bwd causal AND non-causal at D=32/64 (max err
  ≤2.4e-3 vs fp64 = fp16 noise), D=128/256 forward (≤4.9e-4), fp8_e5m2 forward on sm_86
  (8.7e-2 vs fp32 ref, within fp8 quant noise — also **verifies upstream fix #11461** for the FP8
  V-descriptor offsets with Z=2,H=4), default `warp_specialize=True` path (2.4e-4), backward of
  issues #4541/#5660 (**fixed at HEAD by #8565** — verified causal *and* non-causal grads pass).

---

## 2. Coverage log

| Target | Reviewed / tested | Result | Notes |
|---|---|---|---|
| Triton `06-fused-attention.py` fwd | full comprehension + differential (causal/non-causal, D=16..256, tails, fp8, defaults) | **7 confirmed bugs** | see §1 |
| Triton bwd | full comprehension + differential (D=32/64 pass; D=128/256 crash on sm_86) | bugs 4, 6 | causal & non-causal math clean at D≤64 (post-#8565) |
| Triton dropout | n/a | — | tutorial has no dropout |
| Triton fp8 bwd | n/a | — | unsupported by design (test skips it) |
| Triton `warp_specialize=True` on sm_86 | tested | clean | runs & correct (feature ignored/degraded gracefully) |
| Triton autotune/benchmark `__main__` path | not run (perf-only) | — | correctness unaffected |
| SDPA MATH | 178 adversarial cases CPU + fp32 control | clean | oracle established (`oracle.py`) |
| SDPA bf16 on CPU | attempted | unsupported | raises (documented limitation, not a bug) |
| FLASH/CUDNN/EFFICIENT fwd+bwd | 69+6 cases + masks/GQA/nested/dropout | clean | all unsupported combos raise guarded errors |
| CUDNN SM10x `block_mask` NaN caveat | n/a | — | requires sm_100; host is sm_86 |
| flex_attention fwd+bwd | 56 cases + code review of lowering/templates | clean | incl. tails, GQA, D=16..256, decode, score/mask_mod |
| flex CPU/MPS backends | not tested | — | GPU-only scope this wave |
| Upstream history mining | GitHub commits API for the file (60 commits) + issue search | done | fixes #8853/#8565/#11461/#6782 verified present; #8853 incomplete (BUG-1) |
| Upstream issues verified | #12495 (dup of BUG-1), #5971 (repro+root cause = BUG-4), #4541/#5660 (fixed), #7666 (tolerated), #2059 (clean error) | done | see §1 |

**Couldn't test (with reason):** Triton HEAD_DIM=96 (assert rejects); negative sm_scale (S-2);
Triton on HIP/AMD; fp8 backward; flex on CPU/MPS; performance benchmarks.

---

## 3. Methodology notes

1. **Oracle first (Tier 0):** `oracle.py` implements an independent float64 NumPy reference
   (top-left causal, bool=True-attend / float-additive masks, GQA head expansion, torch's
   all-masked-row → 0 convention). `test_sdpa_math.py` is the reusable replay harness — target 3
   and the triton/flex tests import from it.
2. **Precision classification:** any deviation of an fp32 backend from fp64 was cross-checked
   against a *faithful fp32 simulation* of the same algorithm (`precision_control.py`); only
   deviations exceeding the simulation's own fp64 error were treated as bugs. For fp16 kernels the
   fp16 reference path (tutorial's own reference / torch fp16 autograd) served the same purpose
   (BUG-4: kernel 0.27 vs fp16-reference 0.0197 — kernel condemned, not the dtype).
3. **Memory-corruption detection without sanitizers:** `torch.empty` was monkey-patched so the
   forward's internal `M` tensor became a view of a guard-banded allocation; OOB `tl.store`s are
   then counted by scanning the guard (`test_triton_tutorial.py::test_tails`).
4. **Autotune hygiene:** causal-first call ordering everywhere except the dedicated BUG-1 test,
   because the autotune cache is poisoned across causal/non-causal (that *is* BUG-1).
5. **Mechanism over symptom:** every confirmed bug has a pinned mechanism verified by a
   discriminating experiment (H=1 vs H=2 isolation for BUG-2; power-of-two scale for BUG-4;
   forced-cache config for BUG-1).
6. **Environment:** all clones/fetches under `/home/opencode/attn-audit2/`; single file fetched
   from triton main via raw.githubusercontent (no full clone); `git log` mined via GitHub commits
   API; no commits made anywhere; `/home/opencode/emchan-repos/TensorLean` untouched (read-only).
   torch cu126 wheel installed once (~6.5 GB) and reused for all GPU targets.

## 4. Overlap with TensorLean's "verified bugs" table (read-only)

- Their only Triton row is **PR #12226 — E8M0 scale under/overflow in `_upcast_from_mxfp`**
  (mxfp casting in triton core). **None of my findings touch that code path** — mine are all in
  `python/tutorials/06-fused-attention.py` + the autotuner. **No duplication; my findings extend
  their Triton coverage to the fused-attention tutorial.**
- Their TileLang/TileOPs/FlashAttention/FlashInfer/Liger rows are unrelated projects.
- Cross-reference to *our own* wave-1 audit: BUG-3 is the **same bug class** as wave 1's confirmed
  SageAttention (H) (finite `-1e6` mask instead of `-inf`) but in a **different codebase** —
  extends the pattern rather than duplicating the entry.

## 5. File inventory (this directory)

- `oracle.py` — reusable fp64 reference + adversarial generators + diff runner (Tier-0 harness)
- `test_sdpa_math.py`, `precision_control.py` — target 2 (+ precision control)
- `test_backends.py` — target 3; logs `backends_results.log`, `bwd_nested.log`
- `test_flex.py` — target 4; logs `flex_results.log` (first API-stale run), `flex_results2.log`
- `test_triton_tutorial.py` — target 1 main battery; log `triton_results.log`
- `test_triton_fillin.py` — target 1 remainder; log `fillin_results.log`
- `debug_triton.py`, `debug_isolate.py`, `debug_5971.py`, `debug_nested.py`,
  `debug_flex_headdep.py` — mechanism-isolation scripts
- `triton/06-fused-attention.py`, `triton/commits.json`, `triton/autotuner.py`,
  `triton/core.py`, `triton/semantic.py` — fetched reference sources
