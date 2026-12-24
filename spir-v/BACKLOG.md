# Backlog — open proof items + exploration targets

Legend: `[ ]` open · `[~]` in progress (background agent) · `[x]` done (details in `PROGRESS.md` / `FINDINGS.md`).
Created 2026-12-24. Proof-progress source of truth remains `PROGRESS.md`; this file adds the
exploration/audit dimension and cross-links.

## A. Proof backlog (Task B — see PROGRESS.md §6 + Definition-of-done)

- [ ] Root-cause the `[0,-2]` `Lfrcp` rounding anomaly (FINDINGS; narrowed 2026-12-24: Q8 dequant
      multiply rounds RNE on both drivers → anomaly specific to `f32(1/Lf) → OpFConvert %half`
      site). Next: Lf sweep to map which positions round which way; validation-layer trace;
      SPIR-V interpreter single-step.
- [ ] Scalar path full properties: bounds/index safety, shared-memory DRF/barrier ordering,
      termination, functional equivalence to `SpecFA` (online-softmax invariant), numeric tolerance
      (PROGRESS §6 item 611).
- [~] RTX coopmat/tensor-core instance-level refinement: (a) coopmat tile mul-add fragment
      refines spec dot/accum, (b) whole-cm2-shader `Run = RunModel`, (c) cross-lane workgroup
      memory in `Lanes.lean` (PROGRESS 612/623) — **background agent** (`ses_d56568efcffeeh3awghHjv2QX6`).
- [ ] `emittedImplementsModel` discharged for the RTX instance (PROGRESS 564).
- [~] Live runtime confirmation of `device->coopmat2` on RTX 3060 (PROGRESS 72) — same agent, phase 1
      (cm2 smoke test: addressing questions `tensorLayoutK/Q`, `end_j` bound, M constant, O layout).
- [ ] Split-K: pass-1 partials + pass-2 LSE merge = `SpecFA` (only if selected; PROGRESS 613).
- [ ] `tolerance` obligation: needs Mathlib **or** hand-developed FP-envelope lemmas (user decision).
- [ ] Measured f16-*accumulation* error at production KV=1024 (Finding 1 tail — untested; current
      evidence is KV≤64 fixture scale).

## B. Live/GPU bug-hunt follow-ups

- [~] cm2 tensor-path campaigns (background agent): `--repeat` races, canary OOB, N/Bc/Br tails
      (N not multiple of 64), GQA_TOK, split_kv degenerates, Q8_0 KV through the cm2
      buffer_reference decode path, cm2-vs-scalar numeric divergence (f32 vs f16 accumulate, clamp,
      Ldiag).
- [x] scalar campaigns: numeric (19/22 RNE model), async `FLAKY=0`, shapes, Q8_0 30/30 bit-exact
      (FINDINGS.md).
- [ ] Re-run quant/shape campaigns after any cm2 fixture work extends `mkfixtures.py`.
- [ ] Consider `VK_KHR_shader_float16_int8` / robustness: probe currently enables
      `robustBufferAccess`; re-test cm2 with it OFF to expose true OOB (cm2 has
      `cooperativeMatrixRobustBufferAccess=false` on this device).

## C. Attention implementations to explore / audit (user directive 2026-12-24)

### In progress — background audit agent (`ses_d5652caabffer6I8U1aaPMumTy`, report →
`/home/opencode/attn-audit/FINDINGS.md`)

- [~] **PyTorch memory-efficient attention** — SDPA `EFFICIENT_ATTENTION` backend
      (xformers CUTLASS lineage + newer cutlass FMHA in `aten/src/attention/`).
- [~] **xFormers** `memory_efficient_attention` + flash/cutlass kernels.
- [~] **SageAttention** 1/2/3 — int8/FP8 quantized QK/PV, per-thread quant, sparse; quant-scale
      edge cases (zero scales, broadcast, per-tile vs per-token) are the prime target.

### PyTorch surface (from `SDPBackend` docs, torch 2.16 — verify current tree)

- [ ] `MATH` (C++ reference), `FLASH_ATTENTION` (FA2-derived/cutlass FMHA),
      `CUDNN_ATTENTION` (cuDNN ≥9: THD varlen, paged KV `block_table`, bottom-right causal,
      sliding-window diagonal bands, attention sinks — docs note an **SM10x NaN caveat** for
      `block_mask` with cuDNN < 9.26), `OVERRIDEABLE`.
- [ ] `torch.nn.attention.flex_attention` — Inductor-generated `score_mod`/`mask_mod` block-sparse
      (codegen bugs = wrong masks, boundary tiles).
- [ ] Per-device backends: CPU, MPS (small/flash), ROCm, XPU/Intel, HPU.

### Triton attention

- [ ] Triton upstream tutorial `06-fused-attention.py` (FlashAttention-2 style fwd+bwd).
- [ ] vLLM Triton paths: paged attention v1/v2, `FLASH_ATTN_TRITON` fallback.
- [ ] **FLA** `fla-org/flash-linear-attention` — triton kernels: RWKV6, RetNet, GLA, DeltaNet,
      GSA, lightning/based attention (chunk-boundary + recurrence state bugs are classic).
- [ ] Liger-Kernel (chunked GLA etc.), unsloth kernels, `sglang/kernel`.
- [ ] Inductor codegen for flex_attention → triton (mask-folding off-by-ones).

### Other public implementations

- [ ] **FlashInfer** (mlc-ai) — batch/paged/varlen dense + sampling; serving standard.
- [ ] **FlashAttention** (dao-AILab) FA2/FA3 + triton backward.
- [ ] NVIDIA **Transformer Engine** fused MHA (FP8), **TensorRT-LLM** XQA/paged MHA, cuDNN MHA API.
- [ ] **AMD**: **AOTriton** (the library behind PyTorch ROCm SDPA: `FLASH_ATTENTION` and
      `EFFICIENT_ATTENTION` both route to AOTriton by default; CK optional via
      `TORCH_ROCM_FA_PREFER_CK=1`; **0.14b dispatches among FlyDSL / Triton / AITER ASM kernels**
      via an offline tuning DB; FA3-for-AMD landed in torch 2.7/2.8 + ROCm 7), **CK Tile**
      attention (default flash path in ComfyUI/ROCm), **aiter** (AMD serving kernels),
      hipFlashAttention, **FlyDSL** (AMD's DSL; attention kernels shipping in AOTriton 0.14b).
      Known-issue lead: pytorch#200999 — gfx1100 SDPA silent wrong results, head_dim > 256,
      efficient backend (open, Oct 2026).
- [ ] **Intel**: oneDNN/IPEX fused attention, `intel/torch-xpu-ops` SDPA work (open tracker:
      mem-efficient flash + logsumexp on BMG).
- [ ] Serving stacks: vLLM/sgl-kernel attention selection matrices; llama.cpp/ggml FA (our own
      Task B reference — cross-pollinate findings).
- [ ] Long-shot/other: FlashMLA (DeepSeek), MLX attention (Apple), nested/THD varlen semantics
      (cu_seqlens off-by-one is a recurring bug class).

### Differential-testing idea (cheap, high yield)

- [ ] One NumPy reference + adversarial suite (exp-overflow logits, subnormal, seqlen tails
      1/17/127/129, causal diagonal, GQA group>1, all-masked rows) replayed against every CPU-runnable
      backend we can install (torch CPU SDPA math vs any eager reference; SageAttention scale logic
      ported to NumPy). GPU backends on the RTX 3060 only if wheels are light.

## D. Task A + repo hygiene

- [ ] Drive `verify` `.exitcode` to 0 (run5 in progress; 64G swap + zswap + `LEAN_SLOTS=4` now in
      place; exit monitor armed) → then final `tensorlean-proofs-*.7z` sanity check.
- [ ] Decide what else enters git: `spir-v/references/` (3.4M: shader sources, `.spv`/`.spvasm`
      evidence, instance JSONs) and `verify/*.sh` are currently ignored/untracked.
- [ ] After exitcode 0: archive the campaign logs worth keeping, then trim `verify/artifacts/`
      (115G) if disk matters.
