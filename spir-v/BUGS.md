# BUGS.md — confirmed-bug register

Every bug this project has found, with **verification status** and **discovery method** as of 2026-12-24.

**Discovery methods**:
- `[Lean]` — found via machine-checked SPIR-V model (total-correctness proof divergence detector)
- `[Audit]` — found via CPU/GPU reproduction, NumPy ports, or source inspection
- `[Cross]` — independently rediscovered by other users before our audit

Every audit-tier bug class (A, H) additionally carries a machine-checked divergence
theorem in `spir-v/lean/SpirvFA/AuditClasses.lean` (its module docstring maps bug →
theorem; `spir-v/lean/checks.lean` prints every theorem's axiom dependencies — all
sorryAx-free). Per-bug detail on the **Lean** lines below.

Evidence depths: *code* = source line re-checked directly · *repro* = executable
reproduction (NumPy port, CPU, or GPU) · *independent* = third-party upstream issue
**filed before our audit** (non-circular corroboration).

Full evidence: ggml findings in `FINDINGS.md`; attention-ecosystem audit report
vendored at `bugs-reproduced/AUDIT-FINDINGS.md`; original NumPy repros + captured
outputs in `bugs-reproduced/repro/`. Wave-2 audit (Triton fused-attention tutorial):
report vendored at `bugs-reproduced/AUDIT-FINDINGS-WAVE2.md`, path-patched repros +
result logs in `bugs-reproduced/repro/wave2/`, audited tutorial file in
`bugs-reproduced/vendor/triton/`.

Feynman-style first-principles explanations of every bug (how found, proof chain,
why wrong, fix, why the fix is correct): `proof-first-principles.md`.
One-line-per-bug overview with the Lean proof for each: `BUG-SUMMARY.md`.

---

## A. Attention implementations (audit, 2026-12-24)

### A1. [Audit] SageAttention — fully-masked rows attend to all keys — **CONFIRMED · REPRODUCED (GPU)**
- `sageattention/triton/attn_qk_int8_per_block.py:49,53` adds a **finite `-1.0e6`**
  mask penalty instead of `-inf`; it cancels in the online softmax (`qk - m_ij`), so a
  fully-masked row inside a partially-masked tile attends to **all** keys. Float `-inf`
  masks instead produce NaN (`(-inf) - (-inf)`).
- **code** ✅ verbatim (both mask sites) · **repro** ✅ our NumPy port (row norm 8.18 vs
  reference 0) · **independent** ✅ [Sage#419](https://github.com/thu-ml/SageAttention/issues/419)
  (filed 2026-12-08, GPU repro on RTX PRO 6000: all-False row mean 0.3408 ≠ 0) — also
  documents the sibling `-inf`→NaN bug our audit did *not* claim (we under-reported this file).
- Reachability: per-block public entry points (`sageattn_qk_int8_pv_fp16_triton`);
  upstream notes some `core.py` dispatch branches don't forward `attn_mask` at all.
- **Lean** ✅ (`AuditClasses.lean` §1 mask-constant): class law
  `softmax_add_const` proves the mechanism for *every* exact-`Rat` logit row —
  shifting all logits by a finite constant leaves the softmax weights provably
  unchanged, i.e. a finite mask penalty is not a mask (axioms: propext,
  Classical.choice, Quot.sound); concrete witnesses `a1_fully_masked_row_is_uniform`
  + `a1_fully_masked_row_output_not_spec_zero` (`native_decide`): the audit's
  −10⁶ row yields uniform ¼ weights and output 1, not the spec's 0. The `-inf`→NaN
  half leaves ℚ, where no such cancellation exists — honest obligation, not theorem.

### A2. [Audit] SageAttention — causal Triton OOB `k_scale` load — **CONFIRMED · REPRODUCED (GPU)**
- `attn_qk_int8_per_block_causal.py:31,40`: STAGE-2 `hi` not clamped to `kv_len`, and
  `k_scale = tl.load(K_scale_ptr)` is **unmasked** (the `k` load *is* masked) → reads past
  the scale tensor whenever `1 <= seqlen % 128 <= 64` (**including S=64**; our exhaustive
  index check: 512/1024 lengths) → UB + intermittent all-NaN tiles (NaN scale × masked 0).
- **code** ✅ verbatim · **repro** ✅ our exhaustive index check · **independent** ✅
  [Sage#418](https://github.com/thu-ml/SageAttention/issues/418) (filed 2026-12-07, GPU
  repro: S=64 → 4096/4096 NaNs, S=128 clean; also covers the `_varlen` sibling).
- **Lean** ✅ (`AuditClasses.lean` §2 bound/tail): `a2_k_scale_oob` — for *every*
  `kvLen` with `kvLen % 128 ∈ [1, 64]` (the audit's trigger condition, proved for all
  such lengths, not just the observed ones), some STAGE-2 `start_n ≥ kvLen` has its
  `k_scale` index past the end of the buffer (witness `⟨kvLen/128, kvLen/128·128+64⟩`,
  `omega`; axioms: propext, Quot.sound). Same ragged-tail law as B4's
  `cm2_columns_exceed_kv`, formalised independently in two codebases.

### A3. [Audit] SageAttention — varlen/CUDA causal missing `qo_len == kv_len` validation — **VALIDATION GAP · REPRODUCED (GPU)**
- The non-varlen Triton causal kernel asserts the precondition
  (`attn_qk_int8_per_block_causal.py:150`); the **varlen file has zero asserts**, and
  `core.py` only states the precondition in **docstrings** (6×) — no runtime guard anywhere.
  Violating it (decode shapes: q=1, kv=8) silently applies a top-left mask instead of
  erroring: row0 allows 1 key vs SDPA bottom-right's 8.
- **code** ✅ (grep: exactly one assert in the family, none in varlen/dispatch) ·
  **repro** ✅ mask-table diff · **independent**: none (ours to file).
- Classification: documented precondition + silently-wrong output = missing validation,
  not an unreported math bug.
- **Lean** ✅ (`AuditClasses.lean` §3 validation): `a3_validation_gap` — ∃ (qo, kv)
  admitted by the shipped validation and rejected by the spec predicate (witness
  `⟨1, 8⟩`, the decode shape; axiom-free); `a3_decode_mask_divergence` — top-left vs
  bottom-right row-0 masks are provably different key sets at that shape (axiom-free);
  `a3_counts_differ` — for all `1 ≤ qo < kv` some row attends a different number of
  keys under the two conventions (`omega`; axioms: propext, Quot.sound).

### A4. [Audit] xFormers — `unbind(dim=-1)` wrong strides — **CONFIRMED · REPRODUCED (CPU)**
- `xformers/ops/unbind.py:21,66`: guard `dim > ndim` with **no negative-dim
  normalization** → `get_stack_strides`/`as_strided` with scrambled strides → silent
  wrong results (our repro: **8/12 elements wrong**), plus backward `IndexError` and
  `stack_or_none` wrong shape.
- **code** ✅ verbatim · **repro** ✅ our stride repro (contrast: MSLK's fixed copy) ·
  **independent** ✅ [xformers#1417](https://github.com/facebookresearch/xformers/issues/1417)
  (filed 2026-11-11, CPU repros: `[3,2]` vs correct `[2,3]`) — same issue also
  independently confirms our packaging finding: importing `xformers.ops` warns `mslk`
  is missing and **attention ops are unavailable** (main moved to `meta-pytorch/MSLK`;
  PyPI `mslk` is an empty placeholder → plain `pip install xformers` = non-functional
  attention).
- **Lean** ✅ (`AuditClasses.lean` §4 stride/view): the model of
  `get_stack_strides` reproduces the *observed* buggy output digit-for-digit —
  `a4_buggy_rotation_matches_repro` (`native_decide`: model strides for the audit's
  repro input = `(1, 4, 1)` = measured xFormers output) and `a4_buggy_ne_intended`
  (≠ MSLK-fixed `(4, 1, 1)`); the two source defects are theorems too:
  `a4_guard_admits_negative`, `a4_negative_dim_never_fires` (`omega`; axioms:
  propext, Quot.sound).

### A5. [Audit] SageAttention — undefined masked lanes poison quant scales — **CONFIRMED · REPRODUCED (GPU, A5a); A5b not triggered this run**
- `quant_per_block.py:39,42` (and five sibling kernels): `tl.load(..., mask=...)` with
  **no `other=`** feeds `tl.max(tl.abs(x))` — Triton documents masked-without-other lanes
  as *undefined* → tail-block scales can be inflated/NaN'd (our port: 7.9e27 or NaN vs
  true 0.019); `quant_per_block` also lacks the zero-scale `+1e-7` epsilon its
  `quant_per_thread` sibling has (0/0 → NaN).
- **code** ✅ verbatim · **repro** ✅ NumPy port (semantics, not execution) ·
  **independent** ✅ [Sage#423](https://github.com/thu-ml/SageAttention/issues/423)
  (filed 2026-12-20, same root cause across **all six** quant kernels; explicitly
  "source inspection, not executed in a live runtime" — same epistemic status as ours).
- Honest caveat: **nobody has demonstrated the on-hardware garbage magnitude** —
  spec-level UB certain, empirical impact open (Tier-2 GPU execution would settle it).
- **Lean** ✅ (`AuditClasses.lean` §5 undefined-input):
  `a5_undefined_lane_changes_scale` — ∃ undefined-lane content that changes the
  impl's scale (`tl.max` over all lanes, masked-out included) but not the spec's
  (defined lanes only); witness `defined = [2/100], garbage = [10²¹]` mirrors the
  audit's measured 7.9e27 vs 0.019 (`native_decide`; axioms: propext,
  Classical.choice, Quot.sound, native_decide). The zero-scale/missing-epsilon half
  (A5b) is UB, not Lean-provable — it stays a source-level contract observation.

### A6. [Audit] Lower-severity audit notes (not yet filed upstream — needs go-ahead)
- smooth_v mean diluted by ceil-16 padding: **up to 47 % bias at kv=17**
  (`fused.cu:334,380`); sm89 missing the LSE tile-guard that sm80/sm90 have;
  Sage CUDA int32 strides (same class as their already-fixed Triton int64 bug);
  MSLK split-k int32 page-index multiply (latent).
- **Lean**: none yet — these are source-level/classification notes with no divergence
  theorem per item (the int32 page-index multiply is an instance of the §2 bound/tail
  class law; promote to a theorem only if the note is ever filed/promoted).

### A7. [Cross] Found independently by other users (links verified, all pre-date our audit)

| Upstream issue | Reporter | Filed | What they found | Relation to our audit |
|---|---|---|---|---|
| [Sage#419](https://github.com/thu-ml/SageAttention/issues/419) | cervoliu | 2026-12-08 | `-1e6` mask leak **and** `-inf`→NaN in `attn_qk_int8_per_block`, with GPU repro | independently rediscovered the leak (A1a) and reproduced their NaN path too (A1b) |
| [Sage#418](https://github.com/thu-ml/SageAttention/issues/418) | cervoliu | 2026-12-07 | causal OOB `K_scale` + NaN poisoning for `1 <= kv_len%128 <= 64`, GPU repro | independently rediscovered the same condition via exhaustive index check (A2) |
| [Sage#423](https://github.com/thu-ml/SageAttention/issues/423) | xfluxor | 2026-12-20 | missing `other=0.0` in all six quant kernels + missing epsilon (source inspection) | same root cause found independently (A5); we add NumPy-port quantification |
| [xformers#1417](https://github.com/facebookresearch/xformers/issues/1417) | ZainnQureshii | 2026-11-11 | negative-dim `unbind`/`stack_or_none` wrong shape + backward failure, CPU repro | independently found the silent wrong-strides variant (A4c) and confirmed the `mslk` packaging trap |

Independence here rests on the upstream filing dates (all pre-date our audit), not on
Lean: the `AuditClasses.lean` theorems for these classes were built *after* our audit,
from the same root causes, so they corroborate the mechanism but cannot be the basis of
the independence claim.

### Checked clean (audit)
PyTorch mem-efficient at HEAD (int64-offset fix, causal enum mapping, bias
materialization, flash non-square-causal guard, CK top-left + all-false-mask fixes all
verified present); Sage equal-length causal math, GQA strides, per-thread scale↔row
mapping, online-softmax overflow safety (±100 logits, kv=1, all-equal), quant
round-trip ≤ scale/2.

---

## B. ggml Vulkan flash-attention (live + model campaign; detail in `FINDINGS.md`)

### B1. [Lean] "f32acc" path stores f16-quantized outputs — **CONFIRMED · REPRODUCED (Intel + NVIDIA + AMD 780M)**
- Every nonzero O cell in all 60 device dumps lies on the f16 grid although binding 5 is
  `float`: `Of` is `FLOAT_TYPEV4` (f16) and `FLOAT_TYPE(Lfrcp)` casts
  (`flash_attn.comp:189,821`). Error up to **8616 f32-ULPs** vs f64-correct.
- **code** ✅ source · **repro** ✅ all dumps (grid check) — not yet reported upstream.

### B2. [Lean] `Lfrcp → OpFConvert %half` rounding anomaly — **REPRODUCED (Intel + NVIDIA + AMD 780M); mechanism decomposition: all instructions correctly rounded, the ~2^-13 is data-side (§8.13, §8.16)**
- `[0,-2]`-score rows take an RTZ-like value (position 1048.576 → 1048) while 19 other
  rows (incl. near-halfway .905/.99) prove RNE on the same instruction; **bit-identical on
  Mesa/Intel, Mesa/AMD RADV (780M) and NVIDIA proprietary**; narrowed: the Q8 dequant
  `d*qs` multiply rounds RNE correctly on all drivers → anomaly is specific to that
  `OpFConvert` site.
- **Root cause on RADV (780M, 2026-12-24, `FINDINGS.md` §8.13):** the f16 conversion
  itself is RNE; the **f32 reciprocal `1/Lf` is computed at ~2^-13 relative precision
  (approximate reciprocal, systematically low)**. A 33-fixture sweep isolating `Lfrcp`
  shows one sharp threshold: rows with `rel >= 1.50e-4` match RNE, rows with
  `rel <= 1.19e-4` match truncation; `2^-13 = 1.2207e-4` falls exactly in the gap
  `[1.187e-4, 1.501e-4]`, identical on Mesa 23.2.1 and 25.2.8. The "RTZ-like" rows are
  those whose exact reciprocal sits within 2^-13 of an f16 midpoint (perturbed below the
  midpoint → rounds down). A true RTZ conversion is ruled out. **Cross-vendor
  confirmation (2026-12-26, `FINDINGS.md` §8.15):** the same 33-fixture sweep run on
  Intel UHD 630 (ANV) and RTX 3060 (NVIDIA proprietary) is **bit-identical to itself
  and to RADV** — 33/33 rows, same 9 RNE / 24 TRUNC split, same `[1.187e-4, 1.501e-4]`
  gap. Three independent compiler stacks cannot share a lowering bug: the ~2^-13
  behaviour is fixed by the shared SPIR-V/spec semantics or by a modelling assumption,
  not by any one vendor.
- **Mechanism decomposition (2026-12-29, `FINDINGS.md` §8.16):** a probe that measures
  each suspect instruction as an explicit function of its input shows **every instruction
  in the B2 path is correctly rounded in isolation** — OpFDiv ~90% exact with 1-ulp
  errors in *both* directions (no systematic bias, so the §8.13 "approximate reciprocal,
  systematically low" wording is superseded), OpFConvert f32→f16 always RNE (0 TRUNC /
  0 NEITHER over ~35k inputs incl. every f16 midpoint), OpExtInst Exp2 97.8% exact with
  1-ulp mixed-direction errors, OpVectorTimesScalar correct (end-to-end ch3 = RNE
  prediction on all 68 family rows). Yet the fixtures still split 28 RNE / 40 TZ. The
  ~2^-13 effective-reciprocal precision is therefore **not an instruction property**; it
  is a property of the **value** the normalize path receives — the accumulated `Lf`. The
  device's effective `Lf` must differ from the model's nominal `Lf` by ~2^-13 relative.
  Open residue: the exact source of that `Lf` perturbation (candidates: f16 `Pf` values,
  the `M`/score computation, or the fixture's nominal-`Lf` modelling assumption); needs a
  probe that dumps the shader's internal `Lf`.
- **repro** ✅ device dumps + fixtures — every diagnostic row (`neg`, `negswap`,
  `negv21`, `disc1`-`disc4`, `ndisc1`-`ndisc3`) is regenerable from tracked code via
  `live/mkfixtures.py` (rows added 2026-12-24; the originals were untracked
  ad-hoc files under the gitignored `fixtures/shapes/`); the threshold sweep is
  `spir-v/run_amd_radv_b2_sweep_in_podman.sh` (`FINDINGS.md` §8.13).

### B3. [Lean] `split_kv=0` → silent all-zero output — **CONFIRMED · REPRODUCED (Intel + NVIDIA + AMD 780M)**
- KV loop never executes for any KV → `O = 0` silently (F16 and Q8 alike). Production
  ggml push uses `split_kv = 1`; not a production bug, a silent-corruption trap.

### B4. [Lean] Reads past the logical KV tensor when `KV % Bc != 0` (and `Clamp = 0`) — **CONFIRMED · REPRODUCED (RTX 3060, both paths; AMD 780M scalar + cm1)**
- The KV column loop rounds up to a whole `Bc` tile (`end_j = CEIL_DIV(min(KV,
  split_kv), Bc)`), so with `KV_bounds_check` off (the audited instances) the shader
  reads **K/V rows beyond the logical KV tensor**. Twin fixtures `kv100`/`kv100z`
  (same logical KV, `KV=100`, `Bc=64`) give different O — `1.0` vs
  `1.1105042695999146` — and `live/cm2_model.py` reproduces **both bit-exactly**, so
  these are deterministic out-of-tensor reads, not noise.
- Affects **FA_SCALAR and FA_COOPMAT2 alike**; common KV sizes (1024) are `Bc`
  multiples, but any ragged/short KV hits it.
- **code** ✅ loop-bound derivation from spvasm + ggml source · **repro** ✅ twin
  fixtures + bit-exact model · **independent**: none (ours to file).
  Evidence: `FINDINGS.md` §8.3, `live/out/cm2__kv100{,z}.bin`.
- **AMD 780M (RADV) scalar check (2026-12-24)**: same twin construction with
  `Bc=32`, `Clamp=0`, `KV=100`, `split_kv=100` gives **1.0** (K[100..127]=30
  marker) vs **1.060546875** (zeroed twin); KV=96 and KV=128 controls agree
  twin-to-twin, and `split_kv=32` sees only tile 0 (1.228515625). The cm2 path
  is not runnable on RADV (NV cooperative-matrix2/tensor extensions absent), so
  only the scalar path was confirmed there. Evidence: `FINDINGS.md` §8.12,
  `spir-v/run_amd_radv_followup_in_podman.sh`.

- **AMD 780M cm1 check (2026-12-25)**: **CONFIRMED on FA_COOPMAT1, both
  modules** — over-read occurs precisely when `KV % Bc != 0` (non-flip Bc=64:
  kv96/100/113 K+V over-read, kv64/128 clean; flip Bc=32: kv100/113 over-read,
  kv64/96/128 clean), and `Clamp=1` controls suppress it in both modules.
  Production couples `Clamp = !state.aligned`, so exposure is probe-level only,
  same as scalar. Evidence: `FINDINGS.md` §8.14,
  `spir-v/run_amd_radv_cm1_campaign_in_podman.sh`.

### B5. [Lean] `nek2 > neq2` → integer division by zero → reproducible `VK_ERROR_DEVICE_LOST` — **CONFIRMED · REPRODUCED (RTX 3060); UB not reproduced on AMD RADV 780M**
- A push with `nek2 > neq2` drives `rk2 = neq2 / nek2` to **0**, so the subsequent
  `iq2 / rk2` is division-by-zero UB → the device is lost, reproducibly (evidence
  `live/out/div0_ub.log`). Production is safe only because ggml guarantees K-heads ≤
  Q-heads — the shader itself has no guard.
- **code** ✅ · **repro** ✅ device-lost log · **independent**: none (ours to file).
  Evidence: `FINDINGS.md` §8.11.
- **AMD 780M (RADV) cross-check (2026-12-24)**: malformed scalar pushes
  (`neq2=1`, `nek2/nek3/nev2/nev3=2`) do **not** lose the device; both Mesa
  23.2.1 and 25.2.8 return `VK_SUCCESS` and deterministic outputs
  (`0.125` for nek2/nek3, `0.028564453125` for nev2/nev3). The divide is still
  UB without a guard, but the wedge is driver-specific, not universal.
  Evidence: `FINDINGS.md` §8.12, `spir-v/run_amd_radv_followup_in_podman.sh`.

- **AMD 780M cm1 cross-check (2026-12-25)**: same malformed pushes on the cm1
  SPVs (nf and flip): rc=0, bitwise deterministic, no device loss, no hang —
  nf nek→0x3d800000 / nev→0x0, flip nek→0x3d7ff6b8 / nev→0x0. Same class as
  scalar on RADV: the UB is present but does not wedge this driver.
  Evidence: `FINDINGS.md` §8.14, `spir-v/run_amd_radv_cm1_campaign_in_podman.sh`.

### Clean campaigns (no bug)
Async ordering (300 re-dispatches ×2 GPUs, `FLAKY=0`); OOB canary clean + `global_row < N`
guard live-verified; N/KV boundary shapes; Q8_0 KV decode **30/30 bit-exact vs F16**
(incl. byte-grid-aliased cells); cross-vendor bit-identity on the scalar path.

---

## C. How the proof found these (proof → bug pipeline)

The ggml bugs (B1–B3) were not found by reading code — they fell out of building a
machine-checked model of the *emitted* SPIR-V and forcing it to agree with hardware:

1. **B1 (f16 store) — a failed tolerance obligation.** Spec layer: binding 5 is
   `float` (the "f32acc" contract). Model layer: executing the embedded emitted words
   shows `Of : FLOAT_TYPEV4 = f16` + `FLOAT_TYPE(Lfrcp)` casts. Device layer: **every**
   output cell in 60 dumps lies on the f16 grid — an easily-proved property. Spec says
   f32, semantics says f16, device agrees with semantics → implementation violates its
   own declared type; the functional/tolerance obligation fails by up to 8616 f32-ULPs.
2. **B2 (rounding anomaly) — a violated proved assumption.** The model assumes IEEE
   round-to-nearest-even (Vulkan default; the module carries no `FPRoundingMode`
   decoration). The bit-faithful model matched the device on 19/22 rows; the three
   exceptions shared one score pattern → not noise: the assumption fails at exactly one
   site (`OpFConvert %half` of `Lfrcp`). The Q8 midpoint probe — designed from the
   model's exact arithmetic — then *proved* the neighboring `d*qs` multiply rounds RNE
   on both drivers, isolating the violation to that site.
3. **B3 (split_kv=0) — a provable degenerate case.** Loop-bound semantics in the model
   (`end_j` collapses when `split_kv = 0`) yield a theorem: *O = 0 for all inputs*. A
   configuration the tuner can select that provably computes silent zeros is a bug —
   found by total-correctness reasoning on a boundary config.

**General principle:** every proved assumption (rounding mode, bounds-off indexing,
stride laws like `cell(r,d) = 64·N·r+d`, tuner spec tables) is a candidate bug site.
When model and device disagree, either our fixture/model is wrong — twice already: the
byte-grid aliasing and the single-lane col_tid coverage, each fix sharpening the model —
or the *implementation* is wrong (B1, B2). The proof infrastructure is the divergence
detector; the adversarial tests in `bugs-reproduced/` are the same
reference-vs-implementation idea without the Lean.

## D. Verification methodology (how "confirmed" is earned)

1. **Code**: claim re-checked against the actual file/line by a second pass (not trusted
   from the audit summary).
2. **Repro**: executable reproduction (NumPy port at minimum; CPU/GPU when available).
3. **Independent**: an upstream issue **filed before our audit** containing its own repro —
   rules out circular self-confirmation.
4. Status labels are honest: *CONFIRMED* = all applicable layers passed;
   *VALIDATION GAP* = code-certain, classification judgment; *CONFIRMED (static)* =
   spec-level certain, hardware impact unproven.
5. **Lean** (audit tier): every audit bug class also carries a machine-checked
   divergence theorem (`spir-v/lean/SpirvFA/AuditClasses.lean`; axiom dependencies
   printed by `spir-v/lean/checks.lean` — all sorryAx-free): the implementation's law
   and the intended law as definitions, the divergence as a theorem with a concrete
   witness. This confirms the *mechanism* independently of any GPU; it does not replace
   hardware reproduction.

## E. Open follow-ups

- [ ] GPU execution pass for A5 (and A1/A2 re-verification on our RTX 3060) once a
      torch+CUDA wheel install is accepted (Tier 2 of `BACKLOG.md`).
- [ ] File upstream issues for unreported findings (A6, A3, and B1/B3 to ggml) —
      needs maintainer-account go-ahead.
- [ ] File upstream Mesa/RADV issue: **client segfault instead of clean rejection for SPVs
      requiring unadvertised device extensions** — Mesa 23.2.1 crashes on every KHR-coopmat
      SPV on GFX1103 (advertises zero coop extensions; 96/96 rc=139, dmesg segfault in
      `libvulkan_radeon.so` at +0x40); same signature on Mesa 25.2.8 for NV-cm2 SPVs
      (extensions genuinely absent there). Expected: `VK_ERROR_FEATURE_NOT_PRESENT` /
      validation error, not SIGSEGV. Evidence: `FINDINGS.md` §8.14 item 6. Needs
      maintainer-account go-ahead.
- [x] NumPy repros + `outputs.txt` vendored into `bugs-reproduced/repro/` and the
      full audit report into `bugs-reproduced/AUDIT-FINDINGS.md` (2026-12-24).
      [ ] Still open: the rest of the Tier-0 adversarial harness (the shared
      reference suite beyond these three scripts) from `/home/opencode/attn-audit/`.

---

## F. Proposed fixes (per bug)

Diffs are *proposed* patches aligned to the audited sources; A1/A2/A4/A5 mirror what
the upstream reporters themselves suggested. None have been sent upstream yet.

### A1 — Sage mask (`-1e6` / `-inf` NaN) → aligns with Sage#419's suggested fix
```diff
# sageattention/triton/attn_qk_int8_per_block.py, _attn_fwd_inner
             if mask_block is not None:
                 if mask_block.dtype == tl.int1:
-                    qk = qk + tl.where(mask_block, 0, -1.0e6)
+                    qk = tl.where(mask_block, qk, float("-inf"))
                 else:
                     qk = qk + mask_block
             else:
-                qk += tl.where(k_mask, 0, -1.0e6)
+                qk = tl.where(k_mask, qk, float("-inf"))
             m_ij = tl.maximum(m_i, tl.max(qk, 1))
-            qk = qk - m_ij[:, None]        # (-inf) - (-inf) = NaN on all-masked rows
+            safe_m = tl.where(m_ij == float("-inf"), 1.0, m_ij)
+            p = tl.math.exp2(qk - safe_m[:, None])
+            p = tl.where(m_ij[:, None] == float("-inf"), 0.0, p)
```
plus the matching `alpha` guard for `m_i - m_ij`, and a final
`acc / tl.where(l_i > 0, l_i, 1.0)` so an all-masked row yields 0 instead of NaN.

### A2 — Sage causal OOB `k_scale` → aligns with Sage#418's suggested fix
```diff
# sageattention/triton/attn_qk_int8_per_block_causal.py (and _varlen), STAGE == 2
     elif STAGE == 2:
-        lo, hi = start_m * BLOCK_M, (start_m + 1) * BLOCK_M
+        lo = start_m * BLOCK_M
+        hi = tl.minimum((start_m + 1) * BLOCK_M, kv_len)   # never walk past kv_len
         lo = tl.multiple_of(lo, BLOCK_M)
```
`hi` clamping removes the out-of-bounds second iteration (the `k_scale` load becomes
in-bounds). Second half of #418's fix — NaN-proof the additive mask:
`qk += tl.where(mask, 0, float('-inf'))` → `qk = tl.where(mask, qk, float('-inf'))`
(both causal files; `NaN + (-inf) == NaN` is what poisons the whole tile).

### A3 — Sage varlen/CUDA causal missing guard (ours)
```diff
# sageattention/triton/attn_qk_int8_per_block_causal_varlen.py, forward()
+    for i in range(cu_seqlens_q.shape[0] - 1):
+        qo = int(cu_seqlens_q[i + 1] - cu_seqlens_q[i])
+        kv = int(cu_seqlens_k[i + 1] - cu_seqlens_k[i])
+        assert qo == kv, "qo_len and kv_len must be equal for causal attention"
```
Same assert in the CUDA causal entry point. This matches the documented contract
(`core.py`: "Only applicable when qo_len == kv_len") and the non-varlen kernel's
existing `:150`. If decode-shaped causal (`qo != kv`) is ever *wanted*, the correct
feature is bottom-right alignment (`offs_n >= offs_m + kv_len - qo_len`) — a deliberate
change, not a silent one.

### A4 — xFormers `unbind(dim=-1)` → port MSLK's normalization back (aligns with xformers#1417)
```diff
# xformers/ops/unbind.py
 def get_stack_strides(tensors, dim):
-    if len(tensors) <= 1 or dim > tensors[0].ndim:
+    if len(tensors) <= 1:
         return None
+    ndim = tensors[0].ndim
+    dim = dim + ndim + 1 if dim < 0 else dim          # normalize like torch.stack
+    if dim > ndim:
+        return None
```
```diff
 def _stack_or_none_fw(tensors, dim):
+    if dim < 0:
+        dim += tensors[0].ndim + 1                    # used for input_shape.insert
     strides = get_stack_strides(tensors, dim)
```
`_Unbind.backward` and `_StackOrNone.backward` are then fixed transitively (both route
through these two functions). Add regression tests for `dim=-1`: backward on a 1-D
tensor, `stack_or_none` shape vs `torch.stack`, and the column-slice strides case.
(The MSLK vendored copy already contains this normalization — the bug is that xformers
still ships its own stale local file.)

### A5 — Sage quant `other=` + epsilon → aligns with Sage#423's suggested fix
Applies to all six kernels (`quant_per_block.py`, `quant_per_block_varlen.py`, four in
`quant_per_thread.py`):
```diff
-    x = tl.load(input_ptrs, mask=offs_n[:, None] < L)
+    x = tl.load(input_ptrs, mask=offs_n[:, None] < L, other=0.0)
```
```diff
# quant_per_block.py / quant_per_block_varlen.py only (per_thread already has it)
-    scale = tl.max(tl.abs(x)) / 127.
+    scale = tl.max(tl.abs(x)) / 127. + 1e-7
```
`other=0.0` makes tail lanes defined for `tl.max`; the epsilon removes the `0/0 → NaN`
division inside the kernel (today it only *looks* safe because `NaN.to(int8)` happens to
produce benign bits on current hardware — spec-UB regardless).

### A6 — lower-severity audit notes (ours)
- **smooth_v padding bias** (`fused.cu:334,380`): divide by the **valid** count, not the
  ceil-padded block length — accumulate `n_valid` (masked) alongside the sum:
  `mean = sum(x * valid) / n_valid` (currently up to 47 % bias at kv=17).
- **sm89 LSE tile-guard**: port the guard already present in the sm80/sm90 kernels to
  the sm89 path (skip/zero LSE writes for tiles outside the kv range).
- **`mslk` packaging trap**: publish real `mslk` wheels matching xformers main (or keep
  the kernels inside xformers until then); until fixed, `xformers.ops` should *raise*
  with an install hint when attention ops are unavailable instead of a soft warning —
  plain `pip install xformers` currently yields a package whose attention does nothing.

### B1 — ggml f16 store on the f32 contract (ours; not yet reported upstream)
Keep the contract: perform normalization in `ACC_TYPE` on the f32acc path, widening
*before* the reciprocal multiply (f16acc variant unchanged):
```diff
# flash_attn.comp, f32acc normalize (lines ~813-825)
-    Lfrcp = FLOAT_TYPE(1.0f / Lf);        # f16 cast halves precision
-    Of    = FLOAT_TYPE(eMf) * Of;         # f16 scale
+    // f32acc: widen first so the advertised f32 output keeps f32 precision
+    Of    = ACC_TYPE(Of) * ACC_TYPE(eMf);
+    Lfrcp = ACC_TYPE(1.0f) / ACC_TYPE(Lf);
     data_o[...] = D_TYPE(Of * Lfrcp);      # D_TYPE = float: store widened f32
```
Expected effect: output error drops from ≤ 8616 f32-ULPs to f32-rounding distance, and
the f16-grid property (Finding 1) disappears. Alternative (if f16 output is actually
acceptable downstream): change the declared `D_TYPE` to `float16_t` so the contract
matches reality — but that changes ggml's public behavior, so the widen-first fix is
preferred. Report to ggml upstream using `bugs-reproduced/test6_ggml_vulkan.py` as the
minimal repro (it demonstrates the f16 grid on both Intel and NVIDIA).

### B2 — Lfrcp rounding anomaly (~2^-13 is **data-side**: the accumulated `Lf` is perturbed, not the reciprocal *instruction* — §8.13, §8.16)
1. **Immediate**: ship `bugs-reproduced/test6_ggml_vulkan.py` (+ `test7` for B4/B5)
   as the minimal cross-vendor repro and report to Mesa (RADV) — the 780M sweep
   (`FINDINGS.md` §8.13) shows the reciprocal `1/Lf` is computed at ~2^-13
   relative precision with a sharp midpoint threshold, identical on Mesa 23.2.1
   and 25.2.8, i.e. an ACO/RADV lowering choice (approximate reciprocal for
   `OpFDiv`), not an IEEE RTE violation in the conversion itself.
2. **Candidate workaround (unverified)**: avoid the standalone f32 reciprocal +
   f16 conversion of `1/Lf` — normalize by an f16 division
   (`Of / FLOAT_TYPE(Lf)`) or fold the reciprocal into the existing `eMf`
   scaling. Since the perturbation rides on the *value* of `1/Lf` (threshold at
   2^-13 relative), any path that computes the same approximate reciprocal will
   show the same midpoint behavior; only removing the approximate reciprocal
   (or accepting it) changes the output.
3. **Until then**: keep it as a documented assumption gap (RTE holds everywhere
   except this site) — models and proofs state the exception explicitly.

### B3 — `split_kv=0` silent zeros (ours; latent footgun)
Fix at the host, where the invalid config is created (production never sets
`split_kv=0`, so a defensive check cannot regress anything):
```diff
# ggml-vulkan.cpp, flash-attention push setup / dispatch
+    // split_kv disabled must mean "one chunk", not "zero chunks":
+    // k_num==0 makes the shader's KV-tile loop empty -> silent all-zero output.
+    GGML_ASSERT(p.split_kv != 0 || p.k_num == 1);
```
(or normalize: `if (p.split_kv == 0) p.k_num = 1;`). Shader-side alternative: make the
loop bound `max(k_num, 1)` — but the host assert is preferable: it turns a silent
wrong answer into a loud configuration error and documents the invariant.

### B4 — KV overrun (ours)
Keep the existing bounds machinery on even when `KV_bounds_check` is disabled in these
instances — per-column guard in the KV loop body:
```diff
     uint32_t kcol;
-    if (fa_kv_index(j * Bc + c, kcol)) { ... read row kcol ... }
+    if (fa_kv_index(j * Bc + c, kcol) && kcol < p.KV) { ... read row kcol ... }
```
(host-side alternative: pad/round `KV` up to a multiple of `Bc` before dispatch — the
guard is preferred: it fixes the general case, including `split_kv` tiling).

### B5 — division by zero (ours)
```diff
-    uint32_t rk2 = neq2 / nek2;        // nek2 > neq2  ->  0  ->  iq2 / 0  =  UB
+    uint32_t rk2 = neq2 / max(nek2, 1u);
+    rk2 = max(rk2, 1u);
```
plus a host-side `GGML_ASSERT(p.nek2 <= p.neq2)` at push setup — ggml already
maintains the invariant; making it explicit turns a future violation from a
device-lost into a loud config error.

---

## G. Reproduction kit (`bugs-reproduced/`) — documented + reference run

Self-contained tests for every bug above, pinned to the audited sources, with a
Dockerfile and container commands (full docs: `bugs-reproduced/README.md`).

**Reference run: 2026-12-24 — 11 reproduced, 0 test errors** (`run_all.sh` exits with
the number reproduced; 98 = a test crashed). Environment: RTX 3060 + Intel UHD 630,
driver 620.73.04, podman, image `docker.io/pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime`,
SageAttention @ `eed55af` (`SAGEATTN_SKIP_CUDA_BUILD=1`, Triton-only), vendored xformers
@ `a294494`, ggml kit = snapshots of `spir-v/{live,references}`.

| Test file | Bug | Reference-run result |
|---|---|---|
| `test1_sage_mask_leak.py` | A1 | **2/2 REPRODUCED** — bool-mask leak mean `0.3408` (exactly upstream #419's observed value) vs SDPA 0.0; float `-inf` → 64/64 NaN |
| `test2_sage_causal_oob.py` | A2 | **1/1 REPRODUCED** — S=64 → 4096/4096 NaNs (matches #418); S=128 control clean |
| `test3_sage_varlen_mask.py` | A3 | **1/1 REPRODUCED** — non-varlen sibling asserts (control); varlen stays silent, top-left `+10.0` vs bottom-right expectation `-7.5` |
| `test4_xformers_unbind.py` | A4 | **3/3 REPRODUCED** — backward `IndexError`; `(3,2)` vs `(2,3)`; strides `(1,6,1)` → 12/16 elements wrong |
| `test5_sage_quant_scale.py` | A5 | **1/2** — zero-scale: 4/4 scales `== 0.0` (in-kernel `0/0`) REPRODUCED; tail-lane UB **NOT OBSERVED** (measured ≈ reference within 0.02% → allocator returned zeros; spec-UB still stands per #423) |
| `test6_ggml_vulkan.py` | B1, B2, B3 | **3/3 REPRODUCED on the Intel UHD 630** in-container (host run: 3/3 on RTX too) — f16 grid, RTZ-like `0.1039428711` ≠ RNE `0.1040649414`, split0 all-zero |

**AMD cross-check: 2026-12-24 — AMD Radeon 780M (Phoenix3 / RADV) in podman — 3/3 B-tier
reproduced.** Ran the same container with only `--device /dev/dri` on a host whose sole
GPU is the integrated 780M (no NVIDIA); host Mesa 25.2.8 reports `AMD Radeon 780M
Graphics (RADV PHOENIX)`, in-container Mesa 23.2.1 reports `AMD Unknown (RADV
GFX1103_R1)`. `test6` (AMD/RADV device detection added) gave **B1, B2, B3 = 3/3
REPRODUCED**: all nonzero cells on the f16 grid, the same RTZ-like `0.1039428711` ≠
RNE `0.1040649414` for B2, and split0 all-zero. `test4_xformers_unbind.py` also gave
**3/3 REPRODUCED** (CPU-only). A1/A2/A3/A5 were `[SKIPPED] no CUDA device` — the
SageAttention Triton kernels are CUDA/NVIDIA-only and are not executable on the 780M
in this container.

**AMD follow-up — live scalar probes (2026-12-24).** Same host/container, plus
host-Mesa-25.2.8 runs via mounted ICD/libs: **B4 reproduced on the scalar path**
(KV=100 twins 1.0 vs 1.060546875, KV=96/128 controls equal, split_kv=32 control
1.228515625); **B5 did not wedge RADV** (malformed pushes returned `VK_SUCCESS`
with deterministic values; UB guard still warranted); 22-row B2 sweep is identical
across Mesa 23.2.1 and 25.2.8 (19/22 RNE, 14/22 RTZ); Q8_0 scalar decode 15/15
bit-identical to F16 plus three shape pushes; 300-repeat async `FLAKY=0` and
default canary clean. Reproduce with `spir-v/run_amd_radv_followup_in_podman.sh`.
**Not covered on 780M:** the cm2/coopmat2 path is unreachable (RADV has only
`VK_KHR_cooperative_matrix`, not the NV cooperative-matrix2/tensor extensions the
emitted cm2 SPIR-V requires); the real AMD production path is cm1 (KHR
cooperative-matrix), which has no fixture/numerics model yet. Details and next
steps: `FINDINGS.md` §8.12.

Commands (from repo root; full matrix + gotchas in the kit README):

```bash
podman build -t bugs-reproduced -f spir-v/bugs-reproduced/Dockerfile spir-v/bugs-reproduced
LIBCUDA=$(readlink -f /usr/lib/x86_64-linux-gnu/libcuda.so.1)
podman run --rm --shm-size=2g \
  --device /dev/nvidia0 --device /dev/nvidiactl \
  --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools \
  --device /dev/dri \
  -v "$LIBCUDA:/usr/lib/x86_64-linux-gnu/libcuda.so.1:ro" \
  -v "$LIBCUDA:/usr/lib/x86_64-linux-gnu/libcuda.so:ro" \
  bugs-reproduced
# Vulkan + CPU only (Intel/AMD): podman run --rm --shm-size=2g --device /dev/dri bugs-reproduced
```

B4/B5 were found by the follow-on cm2 campaign and are exercised by the live harness
(`live/mkcm2.py` + dumps in `live/out/cm2__*`), not by the kit's `test6` (which covers
B1-B3).

Engineering notes from the reference run (documented in the kit README): podman mounts
a symlinked `-v` source as a *dangling* link (mount `readlink -f` output under both
`libcuda.so.1` and `libcuda.so`), `ldconfig` runs first for Triton's discovery, the
SageAttention Triton kernels load via a synthetic-parent import (`_sage_triton.py`)
because `SAGEATTN_SKIP_CUDA_BUILD` leaves the package `__init__` unimportable, and
`vulkan.h` needs `libx11-dev`.

---

## H. Triton fused-attention tutorial (wave-2 audit, 2026-12-24)

Source: `triton-lang/triton` `python/tutorials/06-fused-attention.py` (file history:
60 commits, latest `dc3101b` 2026-09-19); environment torch 2.14.1+cu126 / triton
3.8.0 / RTX 3060. Full detail + coverage log: `bugs-reproduced/AUDIT-FINDINGS-WAVE2.md`;
repro scripts (path-patched to be repo-relative): `bugs-reproduced/repro/wave2/`;
captured result logs: `bugs-reproduced/repro/wave2/logs/`. **All seven H-bugs below
were independently re-executed by the session on this host's RTX 3060 before
registration** (not taken on the audit agent's word), and **re-executed a second time
on 2026-12-26** (full log: `repro/wave2/logs/independent-verification-20261226.log`;
every value matched the registered numbers exactly, and the vendored repo-relative
copies of the repro scripts were spot-checked to run from this repo).

### H1. [Audit] (= BUG-1, HIGH) — autotune cache key omits `STAGE` → causal fwd silently wrong after a non-causal autotune — **CONFIRMED · REPRODUCED**
`06-fused-attention.py:174`: `key=["N_CTX","HEAD_DIM","FP8_OUTPUT","warp_specialize"]` — no
`STAGE`; triton's autotuner only prunes on cache *miss*, so a causal call reuses the
non-causal config (e.g. `BLOCK_M < BLOCK_N`) chosen for the same `N_CTX` → causal off-band
loop overruns the diagonal unmasked. Re-executed here: forced `(64,128)` causal config →
max_err **1.116** (same config legal for non-causal: 9.8e-4). **Independent corroboration:
open upstream PR #12495** (EthanZhong02, 2026-10-26, unmerged at HEAD) describes the
identical root cause with an RTX 3090 repro — pre-dates our audit; we add the exact key
line + a deterministic forced-cache repro on a second GPU.
- **Lean** ✅ (`AuditClasses.lean` §7 cache-key): `h1_key_omits_stage` — the implemented
  key is non-injective: two configs differing *only* in `stage` share a key (witness:
  stage 0 vs 1, same block shape; **axiom-free**, `decide`). Non-injectivity *is* the
  bug: the cached launch binds the wrong pipeline depth. Fix theorem
  `h1_fix_injective_stage` proves the proposed key restores injectivity in `stage`
  (axiom-free).

### H2. [Audit] (= BUG-2, HIGH) — `N_CTX % BLOCK_M != 0` → OOB writes + head/batch aliasing + fake-key dilution — **CONFIRMED · REPRODUCED**
Three mechanisms, one root (no tail handling in forward): unmasked epilogue `tl.store` to
`M` (`:243-244`) writes past the `Z*H*N_CTX` tensor (**458 guard floats overwritten** across
5 seqlens, re-executed here); flat-descriptor aliasing overwrites head/batch `h+1`'s first
rows with head `h`'s OOB rows (H=2 causal: rows 0–27 wrong, err **1.446** = exactly the
`64−(100−64)` tail rows; B=2 cross-batch variant reproduced); non-causal STAGE-3 dilution
from zero-filled/aliased fake keys (err 0.04–0.34). No upstream issue found; not in
TensorLean's table. Repro: `repro/wave2/test_triton_tutorial.py tails`, `debug_isolate.py`,
`test_triton_fillin.py`.
- **Lean** ✅ (`AuditClasses.lean` §2 bound/tail): the flat epilogue descriptor law
  `flatCell` is modelled exactly and all three mechanisms are theorems —
  `h2_epilogue_store_past_buffer` (cell 548 lands past the 512-cell buffer),
  `h2_epilogue_oob_batch_aliases_next_head`, `h2_epilogue_oob_row_aliases_next_batch`
  (all **axiom-free**, `decide`). Same ragged-tail law as A2/B4.

### H3. [Audit] (= BUG-3, MED-HIGH) — causal stage-2 mask uses `-1.0e6` instead of `-inf` (`:74`) — **CONFIRMED · REPRODUCED**
Finite mask penalty applied before the running max: once a masked future key's scaled score
exceeds the best visible score by >1e6, `m_ij` comes from masked entries → row 0 output
`[0,0,0,0]` vs reference `[5,5,5,5]` (err **5.0**) — re-executed here at both `scale=100`
and the **default** `sm_scale=0.5` with fp16-legal values (`k=30000`). Same bug class as
wave-1's SageAttention A1 / Sage#419 (finite mask constant) — extends the pattern to a new
codebase. No upstream triton issue found.
- **Lean** ✅ (`AuditClasses.lean` §1 mask-constant): covered by the class law
  `softmax_add_const` — H3 is the same finite-mask mechanism as A1, proved generally
  for every exact-`Rat` row; the law *is* the mechanism, so no separate witness is
  needed (the audit's err-5.0 row remains the concrete empirical instance).

### H4. [Audit] (= BUG-4, MED) — backward pre-scales K in fp16 (`:590`) → root cause of open upstream #5971 — **CONFIRMED · REPRODUCED**
`arg_k = arg_k * (ctx.sm_scale * RCP_LN2)` rounds in fp16 (ulp grows with magnitude), so
`q·arg_k` carries ~1% error for `|k·scale| ≳ 10`; forward avoids this by scaling in fp32
*after* the dot (`:79`). Re-executed on #5971's exact input: dq **0.322** / dv **0.270** vs
fp64, while the tutorial's own fp16 reference is within 0.0197 (kernel is 13.6× worse than
fp16 noise); switching to `sm_scale=2·ln2` (exact fp16 pre-scale) drops dv 20× to 0.0134.
Upstream #5971 (open since 2025-02) has **no root cause** — ours is the missing diagnosis.
- **Lean** ✅ (`AuditClasses.lean` §6 precision-contract): `h4_asymmetry` — the
  backward pre-scale is not the forward post-scale as a function of the scale factors
  (witness `⟨1, ⅓⟩`: `floor(1 · ⅓) = 0 ≠ ⅓`; `native_decide`), and `h4_control_exact`
  proves the audit's `2·ln2` control: when the product is exactly representable in the
  coarse format the pre-scale error vanishes (axioms: propext, Classical.choice,
  Quot.sound). The mechanism — a coarser format loses the product — is format-
  independent; `Rat.floor` stands in for fp16 RNE.

### H5. [Audit] (= BUG-5, MED) — `HEAD_DIM=16` claimed supported (`:512`) but cannot run — **CONFIRMED · REPRODUCED**
`assert HEAD_DIM_K in {16,...}` vs `tl.static_assert(BLOCK_N <= HEAD_DIM)` (`:188`) with
`BLOCK_N ∈ {32,64,128}` — every config violates it for D=16; re-executed here
(`CompileTimeAssertionFailure`, causal + non-causal). No upstream issue found.
- **Lean** ✅ (`AuditClasses.lean` §8 support-matrix): `h5_support_gap` — `HEAD_DIM=16`
  is claimed but infeasible: no `BLOCK_N ∈ {32,64,128}` satisfies `BLOCK_N ≤ 16`
  (`decide`; axioms: propext, Quot.sound); `h5_fix_consistency` proves that after
  dropping 16 every claimed head dim is feasible (axiom-free).

### H6. [Audit] (= BUG-6, MED) — backward hard-codes `NUM_STAGES=5` (`:585`) → OutOfResources on all consumer GPUs for D≥128 — **CONFIRMED · REPRODUCED**
sm_86 shared-mem limit 101376 B: D=128 needs **109568 B**, D=256 needs 218112 B —
re-executed here with the exact numbers (`OutOfResources ... Required: 109568, Hardware
limit: 101376`). A100/H100 CI masks it; blocks the tutorial's headline config on the exact
audience a tutorial serves. No matching upstream issue found.
- **Lean** ✅ (`AuditClasses.lean` §9 hardware-budget): `h6_oor_on_consumer`
  (109568 > 101376 ∧ 218112 > 101376, **axiom-free**), `h6_datacenter_fits`
  (A100's 192 KiB masks it — the audit's cross-vendor control; axiom-free), and the
  class law `h6_stage_scales_budget`: the shared-memory requirement is monotone in
  pipeline depth, so a hardcoded stage count *is* a hardcoded memory budget
  (axiom-free).

### H7. [Audit] (= BUG-7, MED-LOW) — forward accepts invalid inputs, returns silent garbage — **CONFIRMED · REPRODUCED**
Descriptors hard-code contiguity + equal q/k/v shapes; no validation. Re-executed here:
non-contiguous q → **no assert, max_err 5.94**; k/v seqlen 2× q → runs silently; GQA
(k/v half heads) → 31232 NaNs, no error. Backward's stride asserts fire only after the
wrong forward already ran.
- **Lean** ✅ (`AuditClasses.lean` §3 validation): `h7_validation_gap` — even the
  FA2 #3257-style `qo ≤ kv` predicate is strictly weaker than the spec requirement
  `qo = kv` (witness `⟨4, 8⟩`; **axiom-free**). Same class law as A3 (§3).

### H-notes (verified refinements of the audit's "minor" list)
- **S-1 refinement (found during verification):** the audit's note says "torch 2.14
  tolerates the 7-vs-6 backward return" — true only for a **contiguous** `dout`
  (`out.backward(torch.ones_like(out))` completes, grads set — re-executed). The natural
  pattern `out.sum().backward()` **raises a bare `AssertionError`** on torch 2.14.1: sum
  backward passes `do` expanded with strides `(0,0,0,0)` (cf. pytorch#64529), tripping the
  tutorial's own `assert do.is_contiguous()` (`:578`). Whether the expanded-sum-grad layout
  is new in 2.14 was not established (no older torch installed here). Upstream #7666 covers
  the return-count hygiene only.
- S-2 (negative `sm_scale` inverts the stage-1 max via `tl.max(qk,1)*qk_scale`, `:78`) and
  S-3 (`N_CTX < 64` → clean `AutotunerError`, verified graceful) remain minor/unreproduced
  as such.

### Checked clean (wave-2, evidence-based — audit agent ran, session re-verified method)
PyTorch SDPA `MATH` (178 adversarial cases vs independent fp64 oracle — clean; conventions
documented), FLASH/CUDNN/EFFICIENT (69 fwd + 6 bwd + nested + dropout — zero divergences;
every unsupported combo raises guarded errors), `flex_attention` (56/56 at fp32-noise
across tile-edge causals, tails, mask_mods, GQA, D=16–256, decode, score_mod), triton core
paths (standard-shape fwd+bwd post-#8565; fp8 fwd validates #11461). Overlap with
TensorLean's table: disjoint (their only Triton row is #12226 E8M0 `_upcast_from_mxfp`).
