# Backlog — open proof items + exploration targets

Legend: `[ ]` open · `[~]` in progress (background agent) · `[x]` done (details in `PROGRESS.md` / `FINDINGS.md`).
Created 2026-12-24. Proof-progress source of truth remains `PROGRESS.md`; this file adds the
exploration/audit dimension and cross-links.

## A. Proof backlog (Task B — see PROGRESS.md §6 + Definition-of-done)

- [x] Root-cause the `[0,-2]` `Lfrcp` rounding anomaly on RADV (2026-12-24,
      `FINDINGS.md` §8.13): **not** an RTZ conversion — the f16 convert is RNE and
      the f32 reciprocal `1/Lf` is computed at ~2^-13 relative precision (approximate
      reciprocal). 33-fixture sweep: sharp threshold at rel ≈ 2^-13 (gap
      `[1.187e-4, 1.501e-4]` contains `2^-13 = 1.2207e-4`), bit-identical on Mesa
      23.2.1 + 25.2.8; `spir-v/run_amd_radv_b2_sweep_in_podman.sh`). **Cross-vendor
      confirmed (2026-12-26, §8.15):** the same 33-fixture sweep on Intel ANV +
      NVIDIA proprietary is bit-identical — vendor-specific bug ruled out. Open
      residue: the discriminating test (sweep `Lf` itself around f16 midpoints:
      spec-forced vs modelling assumption) and optionally the ACO disassembly of
      the division site.
- [ ] Scalar path full properties: bounds/index safety, shared-memory DRF/barrier ordering,
      termination, functional equivalence to `SpecFA` (online-softmax invariant), numeric tolerance
      (PROGRESS §6 item 611).
- [~] RTX coopmat instance-level refinement — **partial** (2026-12-24): done — MulAdd →
      SpecFA bridge + offset-cancellation theorem (`CoopMatBridge.lean`), SIMT termination +
      8-lane butterfly + `WGMem` barrier layer (`Lanes.lean`), instance facts incl. the
      machine-checked past-KV precondition (`Cm2Instance.lean`); **remaining** — cm2
      interpreter + concrete `ExpLR` instantiation (PROGRESS 612/623).
- [ ] `emittedImplementsModel` discharged for the RTX instance (PROGRESS 564).
- [x] Live runtime confirmation of `device->coopmat2` on RTX 3060 (2026-12-24): pipeline
      created with all three coopmat extensions, the 41-site module executes
      (`live/out/cm2_run.log`); addressing laws (Q/K/V bytes, O cell law, loop bounds,
      `FATTN_KQ_MAX_OFFSET`) derived from spec+spvasm and device-verified; PROGRESS 72 closed.
- [ ] Split-K: pass-1 partials + pass-2 LSE merge = `SpecFA` (only if selected; PROGRESS 613).
- [ ] `tolerance` obligation: needs Mathlib **or** hand-developed FP-envelope lemmas (user decision).
- [ ] Measured f16-*accumulation* error at production KV=1024 (Finding 1 tail — untested; current
      evidence is KV≤64 fixture scale).

## B. Live/GPU bug-hunt follow-ups

- [x] cm2 tensor-path campaigns (2026-12-24/25, background agent): complete — Q8_0 decode
      bit-identical over 64 KiB, `--repeat`/canary/N-tail clean (`FLAKY=0`), split_kv=0 silent
      zeros reproduced, batch2 model-bit-exact, cm2-vs-scalar divergence characterized (f16
      accumulate + full-f32 stores); yielded **B4/B5** (register + fixes in `BUGS.md` §F).
      GQA_TOK>1 folded path recorded as not-attempted (genuinely expensive, not skipped).
- [x] scalar campaigns: numeric (19/22 RNE model), async `FLAKY=0`, shapes, Q8_0 30/30 bit-exact
      (FINDINGS.md).
- [x] AMD Radeon 780M (RADV) follow-up (2026-12-24): scalar B1-B4 reproduced (B4 twins
      1.0 vs 1.060546875), B5 UB did not wedge RADV (deterministic 0.125 / 0.028564453125),
      22-row B2 sweep identical on Mesa 23.2.1 + 25.2.8, Q8_0/shape/async/canary clean
      (`FINDINGS.md` §8.12, `run_amd_radv_followup_in_podman.sh`).
- [x] cm1 (KHR cooperative-matrix) campaign on RADV 780M — the actual AMD production FA path.
      **Prep verified (2026-12-24, RTX-3060 host):** the `working`-branch probe (`7b07440`:
      KHR coopmat + `VK_EXT_subgroup_size_control` + `--required-subgroup`) builds clean and
      was smoke-verified on the RTX 3060 — extensions enabled, `cooperativeMatrix=1
      subgroupSizeControl=1` reported, canon row bit-identical to the recorded result
      (`0.371337891`/`0x3ebe2000`).
      **Real-ggml matrix (2026-12-24, §8.13):** cm1 flip + non-flip + scalar paths
      66/66 PASS on 780M (pipeline names + RADV VGPR/SGPR/LDS stats recorded).
      **Device campaign COMPLETE (2026-12-25, §8.14):** 48-case fixture matrix ×2 passes
      (`live/mkcm1fixtures.py` + `run_amd_radv_cm1_campaign_in_podman.sh`, Mesa 25.2.8,
      GPU-idle): golden canon_nf 0x3e46c000 reproduced (3/3); **B4 over-read confirmed on
      FA_COOPMAT1** exactly when `KV % Bc != 0` (nf Bc=64: kv96/100/113; flip Bc=32:
      kv100/113), Clamp=1 controls suppress; **B5** deterministic garbage on cm1 too, no
      wedge; **Q8_0 nf bit-identical to F16** (flip has no quant decode — production
      tuning gates flip to f16/bf16 KV, so unreachable); tails hsk=72/256 clean;
      all 48 cases DET, canary clean, zero device loss.
      **Driver-level finding (new):** Mesa 23.2.1 segfaults (96/96 rc=139, in
      `libvulkan_radeon.so`) on every KHR-coopmat SPV on GFX1103 — it advertises *zero*
      cooperative-matrix extensions; Mesa 25.2.8 advertises `VK_KHR_cooperative_matrix`
      rev 2 and passes all. RADV crashes the client instead of cleanly rejecting SPVs
      needing unadvertised extensions (both Mesa versions, on the NV-cm2 SPVs too) —
      upstream-report candidate (BUGS.md §E). This precisely characterizes the earlier
      "cm2 segfaults on RADV" observations.
      **Still open (research item):** bit-exact `cm1_model.py` + UMA-RDNA3 fixture model
      (coop-matrix MMA reduction order is implementation-defined, same class as cm2's
      41271/41280; the layout-agnostic twin methodology used in the campaign does not
      depend on it). cm2 remains unreachable on RADV (NV cooperative-matrix2/tensor
      extensions absent — platform limit, stands).
- [x] B2 root cause characterized + cross-vendor confirmed + mechanism decomposed
      (2026-12-24/26/29): 33-fixture threshold sweep — ~2^-13 effective reciprocal
      precision + RNE conversion; **bit-identical on Mesa/ANV (Intel), NVIDIA
      proprietary, Mesa/ACO (RADV)** (§8.13, §8.15; `run_amd_radv_b2_sweep_in_podman.sh`,
      `run_b2_threshold_sweep_host.sh`). Vendor-specific bug ruled out. **Mechanism
      decomposition (§8.16, `probe_rcp.s` + `run_b2_mechanism_probe_host.sh`):** every
      instruction in the B2 path (OpFDiv, OpFConvert, OpExtInst Exp2,
      OpVectorTimesScalar) is correctly rounded in isolation; the ~2^-13 is therefore
      **data-side** — the device's accumulated `Lf` differs from the model's nominal
      `Lf` by ~2^-13 relative. Open residue: exact source of that `Lf` perturbation
      (candidates: f16 `Pf` values, `M`/score computation, fixture nominal-`Lf`
      assumption) — needs a probe dumping the shader's internal `Lf`. ACO disassembly
      remains optional.
- [ ] Re-run quant/shape campaigns after any cm2 fixture work extends `mkfixtures.py`.
- [ ] Re-test cm2 with probe `robustBufferAccess` OFF to expose true OOB (device reports
      `cooperativeMatrixRobustBufferAccess=false`).

## C. Attention implementations — bug-hunt ALL of them, ordered easiest → hardest

Standing directive (2026-12-24): **look for bugs in every implementation below.** Ordering is by
*exploration difficulty* = effort to reach a rigorous bug-hunt state (installable + runnable +
comprehensible + differentially testable), not by expected bug severity. Work down the list;
spawn follow-up agents as capacity frees (CPU capped 80%, Task A build running, two agents live).

### Tier 0 — cross-cutting (the engine for every tier)

_Wave-2 audit completed 2026-12-24/25: report `bugs-reproduced/AUDIT-FINDINGS-WAVE2.md`,
repro scripts `bugs-reproduced/repro/wave2/`, audited tutorial `bugs-reproduced/vendor/triton/`.
Findings: 7 bugs (H1-H7) in the Triton fused-attention tutorial, all RTX-3060-reproduced where
runtime-reachable; SDPA MATH oracle clean vs fp64 (usable as Tier-2 oracle); flex_attention
checked clean at torch 2.14 for the tested mask/causal/GQA/tail configs._
- [ ] Adversarial differential suite as reusable harness: NumPy reference + inputs {exp-overflow
      logits ±100, subnormals, seqlen tails 1/17/127/129, causal diagonal ±1, GQA group>1,
      all-masked rows, single-element rows} replayed against every backend we can stand up.
      Findings in any backend → minimize into this harness.

### Tier 1 — hours, local/CPU, tiny surface (start here)
- [x] **Triton fused-attention tutorial** (audit 2026-12-24/25 — 7 bugs H1-H7, register `BUGS.md` §H): single file,
      FA2-style fwd+bwd, runnable on our RTX 3060 — full comprehension + differential vs torch
      SDPA math. Cheapest complete target.
- [ ] **SageAttention quant-scale math** (NumPy-portable pass): quant/dequant round-trip, zero
      scales, scale broadcast, per-tile vs per-token — no CUDA needed for this slice.
- [x] **PyTorch SDPA `MATH` backend vs independent NumPy reference** (CPU, audit 2026-12-24/25 — clean vs fp64 oracle; harness kept in `bugs-reproduced/repro/wave2/oracle.py`): masks, causal, GQA,
      tails — establishes the oracle for Tier 2 black-box tests.

### Tier 2 — RTX-runnable with wheels
- [x] **SageAttention** (audit 2026-12-24, report `bugs-reproduced/AUDIT-FINDINGS.md`) —
      **3 confirmed bugs**: (H) fully-masked rows attend to all keys — mask uses `-1e6` instead
      of `-inf`, cancels in softmax (`attn_qk_int8_per_block.py:49,53`, upstream Sage#419,
      regressed); (H) causal Triton OOB `k_scale` load for `seqlen % 128 ∈ [1,64]` incl. S=64 —
      UB + intermittent all-NaN tiles (`attn_qk_int8_per_block_causal.py:31,40`, Sage#418);
      (M-H) varlen/CUDA causal missing `qo_len==kv_len` assert → silently wrong top-left mask
      on decode shapes; plus (M) undefined masked lanes read into `tl.max` by per-block quant
      (`quant_per_block.py:39,42`, Sage#423). Checked clean: causal equal-length math, GQA
      strides, online-softmax overflow, quant round-trip.
- [x] **PyTorch memory-efficient attention** (same audit) — checked clean at HEAD: int64-offset
      fix present, causal-variant enum mapping, bias materialization, flash non-square-causal
      guard, CK top-left + all-false-mask fixes all verified present. (Path note: the cutlass
      FMHA code lives under `mem_eff_attention/`, not `aten/src/attention/`, at main.)
- [x] **xFormers** (same audit) — **1 confirmed bug**: `unbind(dim=-1)` lacks negative-dim
      normalization → `as_strided` with scrambled strides, wrong results
      (`xformers/ops/unbind.py:21,66`, upstream xformers#1417; MSLK's copy is fixed but
      xformers still ships its own stale local copy). Also: **packaging trap** — xformers main
      moved kernels to `meta-pytorch/MSLK`; PyPI `mslk` is an empty placeholder, so plain
      `pip install xformers` gets non-functional attention.
- [ ] Follow-ups from the audit: (a) file upstream issues for the *unreported* findings
      (smooth_v mean diluted by ceil-16 padding — up to 47% bias at kv=17, `fused.cu:334,380`;
      sm89 missing LSE tile-guard that sm80/sm90 have; zero-scale missing epsilon; MSLK split-k
      int32 page-idx multiply) — needs a maintainer-account go-ahead; (b) the remaining Tier-0 adversarial harness (shared reference
      suite) from `/home/opencode/attn-audit/` -- the3 NumPy repros and the full
      audit report are now vendored in `bugs-reproduced/`.
- [x] **PyTorch `FLASH_ATTENTION` + `CUDNN_ATTENTION` on RTX** (audit 2026-12-24/25 — no new divergence beyond H-series; see wave-2 report): cross-backend disagreement
      harness (math vs flash vs cudnn vs efficient — disagreement = bug signal); cuDNN is
      black-box but API-level (paged KV, THD, sliding-window, sinks; docs note SM10x NaN caveat
      for `block_mask` with cuDNN < 9.26).
- [x] **`flex_attention`** (`score_mod`/`mask_mod`, audit 2026-12-24/25 — clean for tested configs): mask-boundary codegen, causal diagonal,
      block-tail tiles — Inductor-generated code bugs.

### Tier 3 — large codebases: review + selective runs
- [ ] **vLLM Triton paged attention v1/v2** (+ `FLASH_ATTN_TRITON`): extract kernels, run
      standalone; paged-KV boundary bugs (page edges, block_table off-by-one).
- [ ] **FLA flash-linear-attention** (triton): RWKV6/GLA/DeltaNet/RetNet/lightning — chunk-boundary
      and recurrence state carry are classic bug classes; volume is the difficulty.
- [ ] **Liger-Kernel / unsloth / sglang/kernel** triton ops (chunked GLA etc.).
- [ ] **PyTorch cutlass FMHA source** (`aten/src/attention/`): reading-heavy template code;
      wheel-based black-box + source audit (no standalone build).
- [ ] **oneDNN MHA primitive** (Intel, CPU): buildable/runnable on this host — medium toolchain
      effort, real execution possible.
- [ ] **FlashAttention** (dao-AILab FA2/FA3 + triton backward): nvcc build, large codebase.
- [ ] **FlashInfer** (mlc-ai): build + API-level differential tests (batch/paged/varlen).

### Tier 4 — hardest: no device, closed parts, or heavy vendor toolchains
- [ ] **AMD stack — AOTriton / CK Tile / aiter / FlyDSL / hipFlashAttention**: an AMD Radeon
      780M is available via RADV/Vulkan podman tests (see §B), but these frameworks need
      ROCm/HIP toolchains not established here → primarily source + CI-artifact review
      (cross-check known-issue lead pytorch#200999: gfx1100, head_dim>256, efficient backend,
      silent wrong results, open Oct 2026). ggml Vulkan cm1 on 780M is the runnable AMD slice.
- [ ] **NVIDIA Transformer Engine + TensorRT-LLM XQA/paged MHA**: heavy TRT toolchains, partly
      closed; docs + selective API tests only.
- [ ] **Intel oneDNN-IPEX / torch-xpu SDPA**: UHD630 (Gen9) not a torch-xpu target → review-only
      for the XPU path (open tracker: intel/torch-xpu-ops#6282 mem-efficient flash on BMG).
- [ ] **cuDNN MHA beyond the SDPA surface** (full THD/paged/sliding-window API): API access only,
      docs-driven probing.

## D. Task A + repo hygiene

- [ ] Drive `verify` `.exitcode` to 0 (run5 in progress; 64G swap + zswap + `LEAN_SLOTS=4` now in
      place; exit monitor armed) → then final `tensorlean-proofs-*.7z` sanity check.
- [ ] Decide what else enters git: `spir-v/references/` (3.4M: shader sources, `.spv`/`.spvasm`
      evidence, instance JSONs) and `verify/*.sh` are currently ignored/untracked.
- [ ] After exitcode 0: archive the campaign logs worth keeping, then trim `verify/artifacts/`
      (115G) if disk matters.
