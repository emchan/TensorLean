# Task B progress (ggml Vulkan flash-attention correctness, cross-machine)

## Scope / constraints
- Work for Task B stays in `spir-v/` (no repo changes outside `spir-v/` and `verify/`).
- Target hardware (this machine, from `spir-v/references/gpu-vulkan/host-gpu-probe.txt`):
  - Intel UHD Graphics 630 (`8086:3e98`, i915, `/dev/dri/renderD128`, Intel Vulkan ICD API `1.4.318`)
  - NVIDIA GeForce RTX 3060 GA106 Lite Hash Rate (`10de:2504`, nvidia, `/dev/dri/renderD129`, NVIDIA Vulkan ICD API `1.4.357`, driver `620.73.04`)
- Third machine (user-operated, no direct session access): AMD Radeon 780M (RADV PHOENIX /
  GFX1103) — host Mesa 25.2.8, container Mesa 23.2.1; verified via commits `ed28e4b`/`45b0fb8`
  and `spir-v/run_amd_radv_followup_in_podman.sh`.

## Cross-machine bug status matrix (as of 2026-12-27)
Evidence per cell: `spir-v/BUGS.md` (register), `spir-v/bugs-reproduced/README.md` (kit runs),
`spir-v/FINDINGS.md` (campaign logs). "n/a" = no execution path on that machine (platform
limit, not a gap); "not run" = path exists but the fixture/campaign has not been run there.

| Bug | Intel UHD 630 (Mesa 25.2.8) | NVIDIA RTX 3060 (620.73.04) | AMD Radeon 780M (RADV, Mesa 23.2.1 + 25.2.8) |
|---|---|---|---|
| A1 Sage masked-row leak | n/a (no CUDA/Triton) | ✅ 2/2 | [SKIPPED] no CUDA |
| A2 Sage causal OOB `k_scale` | n/a | ✅ 1/1 | [SKIPPED] no CUDA |
| A3 Sage varlen causal validation | n/a | ✅ 1/1 | [SKIPPED] no CUDA |
| A4 xFormers `unbind` strides (CPU) | ✅ 3/3 (CPU) | ✅ 3/3 (CPU) | ✅ 3/3 (CPU) |
| A5 Sage quant-scale 0/0 | n/a | ✅ A5a (A5b not triggered) | [SKIPPED] no CUDA |
| B1 f16-store on f32 path | ✅ | ✅ | ✅ |
| B2 `Lfrcp` rounding anomaly | ✅ | ✅ | ✅ (Mesa 23.2.1 + 25.2.8; ≡ Intel ≡ NVIDIA bit-identical, §8.15; mechanism decomposed — all instructions correct, ~2^-13 is data-side `Lf`, §8.16) |
| B3 `split_kv=0` zeros | ✅ | ✅ | ✅ |
| B4 KV overrun (`KV % Bc != 0`) | not run | ✅ scalar + cm2 | ✅ scalar + cm1 (cm2 not runnable on RADV; §8.14) |
| B5 `nek2>neq2` div0 UB | not run | ✅ reproducible `VK_ERROR_DEVICE_LOST` | UB present, no wedge — scalar + cm1 (driver-specific) |
| H1–H7 Triton tutorial (wave-2 audit) | n/a (no CUDA/Triton) | ✅ 7/7 (H6 compile-time OOM counted; H5 compile-time assert) | [SKIPPED] no CUDA |

H-row detail: H1-H7 are in the *Triton fused-attention tutorial* (wave-2 audit, report
`bugs-reproduced/AUDIT-FINDINGS-WAVE2.md`, repro scripts `bugs-reproduced/repro/wave2/`,
audited source `bugs-reproduced/vendor/triton/`); they are CUDA/Triton bugs, hence Intel/AMD
n/a. First-principles explanations of every bug (A/B/H): `proof-first-principles.md`.

Machine-specific capability notes: Intel = scalar FA only (no `VK_KHR_cooperative_matrix`);
RTX 3060 = scalar + KHR cm1 + NV coopmat2 (cm2); AMD 780M = scalar + KHR cm1 (cm1 campaign
COMPLETE 2026-12-25, `FINDINGS.md` §8.14), no NV coopmat2. Mesa 23.2.1 in the pinned
container advertises zero coop extensions and segfaults on coopmat SPVs (§8.14 item 6). The cm2 campaign, Q8/batch/twin-fixture evidence and
the Lean proofs are all RTX-3060-hosted; RADV results come from the user's machine.

## Current status (snapshot)

### Done (artifacts present)
- Investigation/mapping docs:
  - `spir-v/INVESTIGATION.md` (TensorLean PTX stack -> SPIR-V/Vulkan adaptation plan)
  - `spir-v/feature-matrix.md` (ggml flash-attn shader variants/features; first scalar target recommendation)
  - `spir-v/spec-sketch.md` (`KernelSpec` / binding sketch)
  - `spir-v/vulkan-to-spirv-mapping.md` (public Vulkan spec -> SPIR-V mapping)
  - `spir-v/intel-nvidia-gpu-mapping.md` (Intel+NVIDIA hardware mapping/assumptions)
  - `spir-v/COMPLETE-MODEL.md` (complete spec-level proof model, includes scalar + coopmat/tensor-core path)
  - `spir-v/PTX-TO-VULKAN-MAP.md` (Task A PTX/TensorLean proof structure mapped to Task B Vulkan/SPIR-V; what can/cannot be reused)
- Reference snapshots/scripts:
  - `spir-v/collect_refs_in_podman.sh`, `spir-v/references/*` (ggml flash-attn shader snapshots, cpp refs)
  - `spir-v/collect_full_flashattn_sources_in_podman.sh`, `spir-v/references/full/*` (full `flash_attn.comp`, `flash_attn_cm1.comp`, `flash_attn_cm2.comp`, `flash_attn_split_k_reduce.comp`)
  - `spir-v/collect_gpu_vulkan_info_in_podman.sh`, `spir-v/references/gpu-vulkan/host-gpu-probe.txt`
- Machine-checkable model scaffold:
  - `spir-v/model/ggml_flash_attn_vulkan.lean` (spec scaffold; patched after real Lean type errors; rerun pending confirmation)
  - `spir-v/model/PROOF-OBLIGATIONS.md` (evidence/proof checklist)
  - `spir-v/run_model_lean_check_in_podman.sh` (Podman Lean check script; logs to `spir-v/artifacts/`)

### In progress / not finished
- **Task A (verify/)**: the full proof build runs in Podman (`tensorlean-verify`, job `20261221T071535Z`, log `verify/artifacts/verify-build-20261221T071535Z.log`, 45k+ lines, targets at [8373/8400]+). Static verification PASSED (`verify-static-20261221T071535Z.log`). Two failure classes were measured in this run and are addressed for the rerun: (a) 9 download/tool targets failed because the base image lacks `unzip` (cvc5 x8 + zipperposition) - `unzip` is now in `verify/run_verify_in_podman.sh`'s apt list; (b) 25 giant proof files were OOM-SIGKILLed (exit 137) under 6-way `lean` concurrency on this 31 GiB host - the script's in-container `LEAN_SLOTS` semaphore (present since 2026-12-21) plus a rerun with `LEAN_SLOTS=2` on a quiet machine addresses this, and the script resumes `proofs/.lake` from the previous archive so a rerun only rebuilds failures. The package `verify/artifacts/tensorlean-proofs-*.7z` is produced at the end of every run; per the task rule the script is rerun until the `.exitcode` is 0.
- **Task B model proof**: **complete at the concrete-instance level** - `spir-v/lean/SpirvFA` (19 modules, 263 theorems, 0 `sorry`) models the emitted scalar SPIR-V end to end; `Run = RunModel` is discharged for 4 concrete instances (2 Intel rows + 2 RTX-scalar rows) and ggml's FA_SCALAR tuner/spec-constant table is machine-checked for this RTX 3060 (`SpirvFA.ScalarTuning`), the cm2 path has spec-level cooperative-matrix semantics for all 41 emitted operation sites (`SpirvFA/CoopMatSites.lean` + `SpirvFA/CoopMatModel.lean`), the **cm2 tile-fragment bridge to SpecFA** (`SpirvFA/CoopMatBridge.lean`: MulAdd = exact dot/accum sums + offset-cancellation), **SIMT 8-lane reduction + barrier/shared-memory semantics** (`SpirvFA/Lanes.lean`) and **cm2 instance index-safety + past-KV precondition** (`SpirvFA/Cm2Instance.lean`) are proved. Persisted builds: `spir-v/artifacts/spirvfa-build-*.log` (`SPIRVFA_BUILD_OK`). Remaining gaps are the conditional/research items in section 6 and the definition of done (universal symbolic simulation, cm2 `Run = RunModel` — scoped in FINDINGS §8.10/PROGRESS §6, DRF/tolerance, Split-K-if-selected).
- **Lean model check**: **completed** — `LEAN_CHECK_OK` obtained for `spir-v/model/ggml_flash_attn_vulkan.lean` with `leanprover/lean4:v4.34.1` (see section 0 below). The standalone script `./spir-v/run_model_lean_check_in_podman.sh` remains available for reproducible reruns; its earlier log (`spir-v/artifacts/lean-model-check-20261221T064048Z.log`) predates the final `StorageClass`/`MemoryEvent` fix.

## How Task A can help Task B (now)
- Validates the Lean/Podman/mathlib/proof-build pipeline used by this repo (same toolchain family as Task B model checks).
- Confirms existing TensorLean proof baseline/hygiene (`proofs/tools/verify.py` static + full build) and provides reusable Podman/artifact discipline (`verify/run_verify_in_podman.sh` pattern).
- Does **not** provide SPIR-V semantics, emitted ggml SPIR-V instances, `vulkaninfo` evidence, or a Vulkan flash-attention correctness proof.

## Recommended next steps (Task B)
### 0) Confirm the model scaffold checks (immediate)
- [x] **Done (2026-12-21):** `LEAN_CHECK_OK` for `spir-v/model/ggml_flash_attn_vulkan.lean` using `leanprover/lean4:v4.34.1` (ran in existing Podman `tensorlean-verify` container via direct toolchain path). Fixed `StorageClass`/`MemoryEvent` universe/metavariable error first.
- [x] Reproducible script available: `./spir-v/run_model_lean_check_in_podman.sh` (logs to `spir-v/artifacts/lean-model-check-*.log`).
- [x] Scaffold is machine-checkable with no unresolved placeholders (2026-12-22): `spir-v/model/ggml_flash_attn_vulkan.lean` compiles standalone in 1 s under `lean -DautoImplicit=false` with **0** `sorry`/`axiom`/`opaque` occurrences (DeviceCaps/Vec3/obligation structures only; intentionally not wired into the SpirvFA lake build).

### 1) Capture concrete hardware/driver facts (required for "proved on this hardware")
- [x] **Done (2026-12-21):** `vulkaninfo --summary` + per-GPU profile JSON captured for both GPUs:
  - `spir-v/references/gpu-vulkan/all-summary.txt`
  - `spir-v/references/gpu-vulkan/VP_VULKANINFO_Intel(R)_UHD_Graphics_630_(CFL_GT2)_25_2_8.json`
  - `spir-v/references/gpu-vulkan/VP_VULKANINFO_NVIDIA_GeForce_RTX_3060_620_73_4_0.json`
  - extracted facts: `spir-v/references/gpu-vulkan/vulkan-caps.md`, `vulkan-caps-summary.txt`, `vulkan-caps-limits.txt`
- [x] Device/driver/API versions, compute limits, subgroup properties, FP16/storage features recorded (see `vulkan-caps.md`).
  - Intel UHD 630: Vulkan 1.4.318 (Mesa 25.2.8), shared mem 65536, subgroup 8..32, f32 denorm preserve = true, roundingModeIndependence = NONE.
  - RTX 3060: Vulkan 1.4.357 (NVIDIA 620.73.04), shared mem 49152, subgroup fixed 32, f32 denorm preserve = false, roundingModeIndependence = ALL.
- [x] Cooperative-matrix recorded: Intel has **no** `VK_KHR_cooperative_matrix` (must use scalar `flash_attn.comp`); RTX 3060 has `VK_KHR_cooperative_matrix` rev 2 + `cooperativeMatrix=true`, `cooperativeMatrixSupportedStages=[COMPUTE]`, `cooperativeMatrixRobustBufferAccess=false` (cm1/cm2 tensor-core path available).
- [x] Capture method: host `vulkaninfo` 1.3.275 (extracted from `vulkan-tools` .deb, no root) with both ICDs selected; script `spir-v/capture_vulkaninfo_in_podman.sh` kept for reference (container ICD/loader path had issues).

### 2) Freeze one concrete ggml flash-attention target per GPU
- [x] **Done (2026-12-21):** two frozen instances written under `spir-v/references/instances/`:
  - `intel-uhd630_flash_attn_f32_f16_f32acc/instance.json` — path `FA_SCALAR`, shader `flash_attn.comp`
    (Intel has 0 cooperative-matrix extensions), spec constants `Br=4, Bc=32, WorkGroupSize=128,
    SubGroupSize=0 (ggml disables subgroups on INTEL), D_split=8, row_split=1, FaTypeK/V=1(F16)`.
  - `nvidia-rtx3060_flash_attn_f32_f16_cm2_f32acc/instance.json` — path `FA_COOPMAT2`
    (`VK_NV_cooperative_matrix2` present), shader `flash_attn_cm2.comp`,
    spec constants `Br=64, Bc=64, WorkGroupSize=128, SubGroupSize=32`.
  - `instances/CONTRACT.json` + `instances/README.md` — shared contract (bindings 0..9 /
    `parameter_count=10`, 32-field ≤128 B push-constant block, spec-constant ids 0..17,
    dispatch formula `wg = ceil(elements/{Br,1,1})` from `ggml-vulkan-common.h:351`),
    field-by-field provenance table, verified-vs-derived split, and the runtime-diff next step.
- [x] Variant/macro set identified (`vulkan-shaders-gen.cpp::process_shaders()`), flags bit meanings recorded.
- [x] Verified from emitted SPIR-V: cm2 leaves `D_split/row_split/SubGroupSize/SHMEM_STAGING/
  LIMIT_OCCUPANCY_SHMEM/WorkGroupSize` **dead** (0 body refs) while the scalar module consumes all 18.
- [x] Runtime confirmation **partially closed (2026-12-24)**: `device->coopmat2` confirmed
  live — the emitted `flash_attn_cm2.spv` pipeline is created and executes on the RTX 3060
  with all three cooperative-matrix extensions enabled (`spir-v/live/out/cm2_run.log`,
  FINDINGS §8.1). `aligned => Clamp=0` confirmed indirectly: Clamp=0 (KV_bounds_check off)
  is what makes the past-KV read behave as measured (FINDINGS §8.3); ggml fold/GQA tuning
  alternatives and shared-memory fit remain static (tuner transcribed in `ScalarTuning.lean`).

Config frozen for both instances: `HSK=HSV=64, N=128, KV=1024, n_head=32, n_batch=1,
Q=F32, K=V=F16, no mask/bias/sparse, gqa_ratio=1, split_k=1, GGML_PREC_F32`.
Selected variants: Intel = `FA_SCALAR`/`flash_attn.comp`; NVIDIA = `FA_COOPMAT2`/`flash_attn_cm2.comp`
(the cm1 path is recorded as an alternative in `instances/README.md`).
Per-instance capture (variant, spec constants, dispatch, bindings, push constants, flags) is in
each `instance.json`.

### 3) Capture full source + emitted SPIR-V (proof object)
- [x] **Done (2026-12-21):** full GLSL source + all includes captured (217 files) in `spir-v/references/full/`.
- [x] **ggml's injected macro block extracted** from `vulkan-shaders-gen.cpp` (`process_shaders()`):
  the exact `#define` set for variant `flash_attn_f32_f16` (`flash_attn.comp`, fp16, f32acc) is
  `FLOAT_TYPE=float16_t, FLOAT_TYPEV2=f16vec2, FLOAT_TYPEV4=f16vec4, FLOAT16=1,
  FLOAT_TYPE_MAX=float16_t(65504.0), ACC_TYPE=float, ACC_TYPEV2=vec2, ACC_TYPEV4=vec4,
  DATA_A_IQ4_NL=1, Q_TYPE=float, D_TYPE=float, D_TYPEV4=vec4`
  (HSK/HSV/Br/Bc/WorkGroupSize/SubGroupSize/D_split/row_split are SPIR-V **spec constants**,
  not macros). Recorded in `spir-v/emit_spirv_in_podman.sh` and `spir-v/references/spirv/README.md`.
- [x] **SPIR-V emitted + validated (Podman, glslang 15.1.0 / SPIRV-Tools 2025.1):**
  - `spir-v/references/spirv/flash_attn.spv` (117172 B,7479 disasm lines, `--target-env vulkan1.2`) → `spirv-val` **VAL_OK_SCALAR**
  - `spir-v/references/spirv/flash_attn_cm2.spv` (68656 B, 4308 disasm lines, `--target-env vulkan1.3`, SPIR-V 1.6 for cm2) → `spirv-val` **VAL_OK_CM2**
  - `*.spvasm`, `*.sha256`, `*.compile.log` alongside each.
  - scalar capabilities seen: `Float16, Int8, GroupNonUniform{Vote,Shuffle}, StorageBuffer16BitAccess`, `OpEntryPoint GLCompute %main`;
    cm2 capabilities seen: `Float16, Int64/16/8, StorageBuffer{16,8}BitAccess, VulkanMemoryModel`.
- [x] Reproducible script: `spir-v/emit_spirv_in_podman.sh`.
- [x] Per-GPU *instance metadata* + `cm1` emission + source/define sha (2026-12-22): `instances/<gpu>/<case>/instance.json` already carried dispatch dims, bindings, 32 push-constant fields, spec-constant ids/values and the emitted `.spv` sha256; **added** `source_sha256` (sha256 of `flash_attn.comp` + `flash_attn_base.glsl`, a `defines_sha256` over the canonical sorted `KEY=VALUE` macro set, and a combined `source_plus_defines_sha256`) so each instance is tied to exact source bytes *and* its macro set. **`cm1` emission added** to `emit_spirv_in_podman.sh` (`-DKHR_COOPMAT=1`, vulkan1.3) producing `flash_attn_cm1.spv` (126 972 B) + `.spvasm` + `.sha256`, and a `spirv-val` gate for all three variants - **all PASS** (`flash_attn`, `flash_attn_cm1`, `flash_attn_cm2`); scalar/cm2 hashes unchanged (regression check).

### 4) Build a real Lean model package (replace scaffold-only state)
- [x] **Started (2026-12-21):** Lean package `SpirvFA` created at `spir-v/lean/`
  (`lakefile.toml`, `lean-toolchain` = `leanprover/lean4:v4.34.1`, no external deps):
  - `SpirvFA/Basic.lean` — frozen instance constants taken from `references/instances/*.json`
    (`HSK=HSV=64, N=128, KV=1024, Br=4, Bc=32, WorkGroupSize=128, qWords=HSK/4, Tr=ceil(N,Br)`).
  - `SpirvFA/IndexSafety.lean` — machine-checked lemmas for the real Q-load/Q-store index math
    of `flash_attn.comp`: `q_load_d_in_range`, `q_load_r_in_range` (via
    `Nat.div_lt_of_lt_mul : m < n*k → m/n < k`), `q_load_coords_in_range` (both conjuncts of the
    shader's `is_in_bounds`), `q_store_in_bounds` (`Qf[r*qf_stride+d] < Br*qf_stride`),
    plus `qLoopBound_eq : Br*HSK/4 = Br*qWords`.
  - `SpirvFA/Dispatch.lean` — `ceilDiv`, `wgX_eq_Tr`, `wgX_covers_all_row_tiles`
    (`wgX = Tr ∧ Tr*Br ≥ N`), `row_tile_has_workgroup` (surjectivity of `i = gl_WorkGroupID.x`).
  - `SpirvFA.lean` root import.
- [x] **Typechecks:** all modules compile with Lean 4.34.1
  (`BASIC_OK / INDEXSAFETY_OK / DISPATCH_OK / SPIRVFA_ALL_OK`).
  Reproducible build: `./spir-v/run_spirvfa_lean_build_in_podman.sh` → `spir-v/artifacts/spirvfa-build-*.log`.
- [x] **`SpecFA` layer done (2026-12-21):** `SpirvFA/Spec.lean` now defines the tensor-level
  attention spec and proves structural theorems about it (all compile, `SPEC_OK`):
  - definitions: `refM` (row max / `Mf`), `refL` (denominator / `Lf`), `refO` (numerator / `Of`),
    `SpecFA` (two-pass reference output), `Online.step` + `Online.run` (the shader's in-loop
    `Mf/Lf/Of` recurrence), `Online.init`, `mOf` (seeded max).
  - `expF : Int -> Rat` - **concrete since 2026-12-23** (`2 ^ n` for `n >= 0`,
    `(2 ^ (n+1))⁻¹` for `n < 0`, exact in `Rat`; `expF_add`/`expF_zero` proved by
    Int-constructor case split), so every theorem still holds for any exponential
    satisfying `ExpLaws`, including ggml's `USE_EXP2` (log2e) variant.
  - proven: `Online.run_m` (fold's running max = seeded max), `mOf_eq` (seeded max =
    `max seed (refM ss)`), `Online.run_m_refM`, `Online.init_m`, `Online.run_init_m`
    (shader's `Mf` starts at 0 and ends at `refM`), `refM_shift` (global logit shift moves the
    max by the same constant - the USE_EXP2/argmax link), `map_shift_sub`
    (`(s+c)-(m+c) = s-m` termwise), `refL_shift` (denominator shift-invariant).
  - Notes from the debug cycle: `omega` does **not** see through `abbrev Score := Nat`
    (type alias removed), `Online.init.m` needed an explicit `refM`/`init_m` rewrite, and
    `congr 2` (not `congr 1`) is needed to descend list-cons then `expF` application.
- [x] **Interface contract in Lean (2026-12-21):** `SpirvFA/Contract.lean` mirrors
  `references/instances/CONTRACT.json` and is machine-checked (`CONTRACT_OK`, package
  `SPIRVFA_ALL_OK`): `Binding`, `interface` (the 10 ggml descriptor bindings), proofs
  `interface_length : interface.length = parameterCount` (=10), `interface_bindings_unique`
  (= `List.range 10`), `pushConstant_fits_in_128` (32 fields x 4 B = 128, ggml's
  `static_assert(sizeof(...) <= 128)`), `specConstant_count`/`_ids_distinct`/`_ids_in_range`
  (ids 0..17), plus the **measured** `cm2ConsumedSpecIds` (12 ids), `cm2DeadSpecIds` (6 ids)
  and `cm2_consumed_subset` / `cm2_consumed_count` / `cm2_partition`
  (12 + 6 = 18, matching the disassembly observation).
  Gotcha found: `omega` **rejects any hypothesis containing a `∨ False` disjunct**
  (verified by probe: `i = 1 ∨ i = 2` passes, `i = 1 ∨ i = 2 ∨ False` fails) - `simp only`
  leaves `∨ False` after `List.mem_nil_iff`, so `or_false` must be in the simp set.
- [x] **Per-GPU instance proof files (2026-12-21):** `SpirvFA/Instances.lean` adds Lean
  records for both frozen instances and machine-checked consistency theorems tying them to
  `Basic`/`Contract` (`Instances_OK`, package `SPIRVFA_ALL_OK`):
  - `intelInstance` = `FA_SCALAR`/`flash_attn.comp`, `Br=4, Bc=32, WG=128, SubGroupSize=0`
    (ggml disables subgroups on `VK_VENDOR_ID_INTEL`), `dSplit=8, rowSplit=1`;
    `nvidiaInstance` = `FA_COOPMAT2`/`flash_attn_cm2.comp`, `Br=64, Bc=64, WG=128,
    SubGroupSize=32`, `dSplit/rowSplit/shmemStaging = 0`.
  - proved: `intel_matches_frozen_constants`, `nvidia_head_dims_match`,
    `intel_uses_scalar_path`, `nvidia_uses_coopmat2_path`, `intel_needs_no_coopmat`,
    `intel_subgroup_disabled`, `nvidia_zeroed_fields`,
    `zeroed_fields_are_dead_spec_ids` (`[6,7,9] ⊆ cm2DeadSpecIds` - the ids ggml
    zero-inits are exactly among those measured dead in `flash_attn_cm2.spvasm`),
    `nvidia_supplies_consumed_ids`, `both_instances_f16_kv`, `instances_share_interface`.
  - gotcha: a module with no `import` silently turns unresolved names into metavariables
    ("Expected type must not contain free variables"); `Instances.lean` needs
    `import SpirvFA.Basic` + `import SpirvFA.Contract`.
- [x] **FP tolerance model + end-to-end `Correct` (2026-12-21):** `SpirvFA/Tolerance.lean`
  (`Tolerance_OK`, package `SPIRVFA_ALL_OK`):
  - `EqTol eps a b` = `|a - b| <= eps` encoded as two inequalities (no `abs` needed).
  - proved structural laws with core `Rat` only: `EqTol.refl` (via `Rat.sub_self` +
    `Rat.le_refl`), `EqTol.symm`, `EqTol.mono` (via `Rat.le_trans`). Triangle/transitivity
    is deliberately left as an obligation: core Lean has no `ring`/`linarith` (Mathlib-only).
  - `opaque tolerance : Instance -> Rat` (per-instance numerical envelope),
    `opaque Run` / `RunFP` (exact vs device-FP interpreters - real ones need the
    SPIR-V importer), `structure Obligations inst` with the four TensorLean-style duties
    (indexSafety, dispatchCoverage, functional, tolerance), `def Correct inst := Obligations inst`
    and the assembly lemma `correct_of_obligations`.
  - **2 of 4 discharged for the Intel instance**: `intel_indexSafety` (from
    `q_load_coords_in_range` + `intel_matches_frozen_constants`) and
    `intel_dispatchCoverage` (from `wgX_covers_all_row_tiles`), combined in
    `intel_partial_obligations`.
  - missing-import gotcha again: without `import SpirvFA.Spec`, `SpecFA` fell into
    `autoImplicit` and the whole `Obligations` structure failed downstream.
- [x] **`functional` statement fixed + spec-side base case proved (2026-12-21):**
  - `Obligations.functional`/`.tolerance` were degenerate (`SpecFA [] []` on empty lists);
    they now quantify over a real row:
    `∀ (scores : List Nat) (values : List Rat) (h : scores.length = values.length),
     Run inst (scores, values) = SpecFA scores values h`
    (`Run`/`RunFP` re-typed to `Instance → (List Nat × List Rat) → Rat`).
  - proved: `exp_arg_comm` (`expF (s - max 0 s) = expF (s - max s 0)`),
    singleton reductions (`map_singleton_rat`, `map_pair_singleton`, `zip_singleton`,
    `sum_singleton_rat`), and **`online_single_row`** - the `n = 1` base case of the
    online-softmax equivalence: for a one-element KV row the shader's `Online.run`
    recurrence equals the two-pass reference on `m`, `l` and `o`.
  - `TOLERANCE_OK` / `SPIRVFA_ALL_OK`.
- [x] **Emitted SPIR-V -> Lean, machine-checked (2026-12-21):** `spir-v/gen_emitted_lean.py`
  parses the real disassembly (`references/spirv/flash_attn.spvasm` and
  `flash_attn_cm2.spvasm`) and *generates* `SpirvFA/Emitted.lean` (`EMITTED_OK`):
  measured facts (18 SpecIds 0..17, bindings `{0..9}`, capabilities, `GLCompute` entry
  point, and the consumed/dead spec-constant split of the cm2 module) plus theorems
  checking them against the hand-written `Contract`:
  `scalar_spec_ids_match_contract`, `scalar_spec_names_in_order`,
  `scalar_bindings_match_contract`, `scalar_is_compute_entry`,
  `scalar_has_shader_and_fp16`, `cm2_spec_ids_match_contract`,
  `cm2_bindings_match_contract`, `cm2_dead_names_match`,
  `cm2_dead_ids_match_contract`, `cm2_consumed_ids_match_contract`,
  `cm2_partition_measured`, `cm2_has_coopmat2_ext_capability`.
  Measurement result reproduced independently: cm2 has **12 consumed / 6 dead**, and the
  dead names are exactly `WorkGroupSize, D_split, row_split, SubGroupSize, SHMEM_STAGING,
  LIMIT_OCCUPANCY_SHMEM` - the list `Contract` declared by hand.
  Regenerate with `python3 spir-v/gen_emitted_lean.py` (the `import SpirvFA.Contract`
  line is emitted by the generator, so a missing import cannot creep back in).
- [x] **Score domain fixed `Nat` -> `Int` (2026-12-21):** `functional` was *unprovable*
  over `Nat` - score differences `s - m` truncate, so the online `l`/`o` recurrences
  disagree with the two-pass reference on any row whose running max moves.  `Spec.lean`
  now uses `Int` scores with a `-inf` sentinel `negInf = -2^62` (mirroring the shader's
  `Mf = NEG_FLT_MAX_OVER_2`) and `refM [] = negInf`; `Online.init.m = negInf`.
  All 8 modules typecheck again (`SPIRVFA_ALL_OK`).
  - new: `AboveSentinel`, `negInf_lt_zero`, `refM_ge_sentinel`
  - strengthened: `mOf_eq`/`run_init_m`/`refM_shift`/`refL_shift` now carry the
    sentinel-bound hypotheses they actually need (`negInf ≤ seed`, `AboveSentinel ss`,
    `0 ≤ c`) instead of silently relying on `Nat`'s `0` floor.
  - gotchas fixed: Lean 4 `∀ x ∈ xs, P x` needs the element first (`h s proof`, not
    `h proof`); `rfl` does not discharge `negInf ≤ negInf` (use `omega`); a list-equality
    lemma needs `rw` (not `exact`) to reach the `.sum` congruence.
- [x] **Online ≡ reference proved (2026-12-21) - `functional`'s mathematics is closed:**
  new module `SpirvFA/Functional.lean` (`Functional_OK`, package `SPIRVFA_ALL_OK`, **0 `sorry`s**):
  - `structure ExpLaws` = the two explicit assumptions on `expF`
    (`exp (a+b) = exp a * exp b`, `exp 0 = 1`) - nothing is assumed silently;
    the concrete `expF` is *proved* to satisfy them (`expLaws : ExpLaws`).
  - `exp_split` / `exp_split'` (rescaling identity, both factor orders), `run_m_max`,
    and the fold invariants `run_l_inv` / `run_o_inv` proved by induction:
    `l = expF (st.m - M) * st.l + Σ expF (s_i - M)` and
    `o = expF (st.m - M) * st.o + Σ expF (s_i - M) * v_i`.
  - `zip_fst_eq`, `RunModel` (the shader's online fold normalised by `Of / Lf`), and
    **`RunModel_eq_SpecFA`** - the functional-correctness core: the algorithm model
    equals the tensor-level reference for any row above the `-inf` sentinel.
  - `Obligations` gained `emittedImplementsModel` (the *importer* gap);
    `functional_of_emitted` shows `functional` follows from it + `RunModel_eq_SpecFA`.
  - debugging notes: Lean 4 core has no `List.zip_cons` (unfold with
    `simp only [List.zip, List.zipWith, ...]`); `exp_split`'s factor order must match
    the goal *after* `Rat.mul_add` distributes (hence `exp_split'`); `a / 0 = 0` for
    `Rat` needs `simp`, not `rfl`.
- [x] **SPIR-V binary decoder written in Lean (2026-12-21) - importer front end:**
  `spir-v/gen_emitted_words.py` slices raw words out of the *emitted* `flash_attn.spv`
  (documented trust boundary: slicing only, no interpretation) into
  `SpirvFA/EmittedWords.lean` - header +768 interface-relevant instructions,27 KB.
  `SpirvFA/SpirvParse.lean` then decodes them **in Lean** (`SpirvParse_OK`):
  - `decode` checks word0's word-count against the record length - this validates the
    upstream slicing on every record (`all_records_well_formed`);
  - extractors `capabilitiesOf` / `specIdsOf` / `bindingsOf` / `entryOf` (with
    NUL-terminated little-endian string decoding);
  - theorems: `header_magic = 0x07230203`, `header_version = 0x00010500` (**SPIR-V 1.5**,
    matching `spirv-dis`), `scalar_caps_exact = [1,9,39,61,62,65,4433]`,
    `scalar_caps_names_agree` (binary codes ↔ `spirv-dis` names),
    `scalar_spec_ids_set` (= exactly the contract's18 SpecIds), `scalar_bindings_set`
    (= exactly bindings0..9), `scalar_entry_is_compute_main` (`(5, "main")` = GLCompute/main).
  - decoration enum codes were **derived, not guessed**: an unambiguous bijection
    `1 ↔ SpecId`, `33 ↔ Binding`, `34 ↔ DescriptorSet` over the whole module.
  - gotchas: an f-string `{{...}}` escape emitted literal braces into the Lean file;
    `entryOf` must return `Option` not `List` (use `filterMap` + `head?`);
    `String.mk` is deprecated (`String.ofList`); deciding over768 records needs
    `set_option maxRecDepth 1000000`.
- [x] **Instruction semantics layer (2026-12-21):** `SpirvFA/Semantics.lean`
  (`Semantics_OK`, package `SPIRVFA_ALL_OK`, **12 modules typecheck, 0 `sorry`s**):
  - `structure State` (register file, memory, pc, halt flag), `modeledOps =
    [Load, Store, IAdd, FAdd, FSub, FMul, FDiv, Return]`, single-step `step`
    (an SSA operand-shape match; `none` = "not modelled"), and a fuel-bounded
    straight-line interpreter `exec`.
  - proved: `exec_nil`, `exec_exhausted`, `step_load_effect`, `step_store_effect`,
    `step_binop_effect`, `step_return_halts`, `step_after_done`, and
    `exec_runs_and_halts` (three real opcodes advance `pc` to 3 and halt).
  - coverage is checked against the **real** module: `scalarOpHistogram`
    (7474 instructions, 89 distinct opcodes, emitted from `flash_attn.spv`) gives
    `modeled_ops_present_in_module`, `module_distinct_opcodes`,
    `module_instruction_count`.
  - recorded scope limits (in the file header, not glossed over): integer opcodes
    are interpreted over `Rat` (index arithmetic is covered by `IndexSafety`),
    and **control flow is not modelled yet** - `exec` runs straight-line fragments.
- [x] **Control flow added to the semantics (2026-12-21):** `SpirvFA/Semantics.lean`
  now models `Label`, `Branch`, `BranchConditional`, `LoopMerge`, `SelectionMerge`
  (`Semantics_OK`, package `SPIRVFA_ALL_OK`, **12 modules, 0 `sorry`s**):
  - `labelMap` / `findLabel` / `resolve` rewrite branch targets from *label ids* to
    *instruction indices*; `run` is the entry point (resolve, then interpret);
    `exec` is pc-indexed (`prog[st.pc]?`), with `execGo` carrying the halt check so a
    program ending in `OpReturn` reports success rather than "out of fuel".
  - proved: `exec_halted`, `exec_exhausted`, `step_load_effect`, `step_store_effect`,
    `step_binop_effect`, `step_return_halts`, `step_after_done`, `exec_runs_and_halts`,
    `branch_labels_resolve` (label10 → index2, label20 → index4),
    `branch_false_takes_else` (`%1 = 0` → pc 6, halted) and
    `branch_true_takes_then` (`%1 ≠ 0` → pc 4, halted).
  - coverage vs the real module: `cfg_ops_present_in_module` — LoopMerge(67),
    SelectionMerge(137), Label(717), Branch(457), BranchConditional(200) all occur in
    `flash_attn.spv`, alongside `modeled_ops_present_in_module`,
    `module_distinct_opcodes = 89`, `module_instruction_count = 7474`.
  - debugging notes: Lean 4 core has no `List.get?` (use `prog[st.pc]?`); `simp` cannot
    unfold a recursive `def` whose equations are conditional on a constructor pattern
    (split the halt check into its own unconditional equation); `decide` proved two
    of my *expected* pc values wrong, which is how the missing halt check surfaced.
- [x] **Emitted `main` body decoded + executed (2026-12-21):** new module
  `SpirvFA/MainBody.lean` (`MainBody_OK`, package `SPIRVFA_ALL_OK`, **13 modules,
  6294 lines, 121 theorems, 0 `sorry`s**):
  - `mainFunctionRecords` (emitted by `gen_emitted_words.py`) = the real
    `OpFunction..OpFunctionEnd` slice for entry id 4: **3986 instructions**.
  - framing: `main_head_is_function`, `main_tail_is_function_end`, `main_length`.
  - coverage, all machine-checked against the emitted bytes: `main_opmask`,
    `main_opmask_modeled`, `main_distinct_opcodes` (51), `main_modeled_opcodes` (43),
    `main_modeled_instructions` (3920/3986).
  - `main_prefix_modelled` (first 272 all modelled), `main_stops_at_call`
    (instruction 272 = `OpFunctionCall` 57), `main_prefix_branch_free` (first branch
    is at 275, so the executed prefix needs no label resolution).
  - `main_exec_prefix`: the interpreter runs the first 10 instructions of the *real*
    emitted `main` and terminates at pc = 10, still live.
  - OOM lessons (all recorded in `FINDINGS.md`): quadratic `eraseDups` -> linear `opMask`;
    full-body `labelMap` per `decide` -> prefix only; `decide` builds a reduction trace
    (`rfl` does not) -> claim shrunk to 10 instructions; `popCount` recursing on `n / 2`
    is not structural -> fuel-based `popCountGo`; and a truncated decimal mask literal
    made `decide` correctly report the theorem *false*.
- [x] **Scalar opcode batch + Phi (2026-12-22, `SPIRVFA_ALL_OK`, 124 theorems):**
  modelled `OpISub/IMul/UDiv/UMod`, `OpLogicalAnd/Or/Not`, `OpIEqual/INotEqual`,
  unsigned + ordered-float comparisons, `OpSelect`, bitwise `And/Or/Xor`, shifts,
  value-preserving `OpConvertSToF/UToF/FConvert` (exact view), `OpPhi` via a
  predecessor label recorded at branch transfer (`predLabel`/`blockLabel`/`jumped`,
  caller block saved/restored per call frame), `OpCompositeExtract` index 0 only,
  and `OpControlBarrier` as a documented single-lane no-op. Coverage in `main`:
  **3920/3986 instructions, 43/51 opcodes** (was 3213/3986, 16). Remaining unmodelled
  in `main`: `OpExtInst` (Exp/Exp2/Fma/FMax/Pow/Tanh/UMin/FClamp), `OpBitcast`,
  `OpCompositeConstruct`, `OpVectorTimesScalar`, subgroup collectives
  (`OpGroupNonUniformShuffleXor/All`), `OpAll`. Mirror simulation of the real bytes
  (abstract zero registers): **354 steps executed**, returns from callees and through
  the first `OpPhi`, stops at the first `OpExtInst` inside a callee - the
  exact-view/FP boundary. Two traps found and fixed: a Phi predecessor is the
  *branching* block, not the phi block's own label; and core Lean has no
  `Int.land`/`&&&` (bitwise ops go through `Nat.land/lor/xor` on the unsigned view).
  `{ st with a := .., b := .. }` update notation takes newline-separated fields,
  commas are a parse error.
- [x] **OpExtInst batch + coverage bugfix (2026-12-22, `SPIRVFA_ALL_OK`, 126 theorems):**
  `OpExtInst` modelled with instruction numbers derived from the binary/disassembly
  alignment (Tanh=21, Pow=26, Exp=27, Exp2=29, UMin=38, FMax=40, FClamp=43, Fma=50;
  set id 1 = GLSL.std.450 import). UMin/FMax/FClamp/Fma computed exactly over `Rat`;
  Exp/Exp2/Pow/Tanh are opaque placeholders (`extExp` etc., same no-laws discipline
  as `Spec.expF`). Coverage in `main`: **3954/3986 instructions, 45/51 opcodes**;
  remaining: `OpCompositeConstruct` (4), `OpVectorTimesScalar` (5), `OpBitcast` (16),
  `OpGroupNonUniformShuffleXor` (5), `OpGroupNonUniformAll` (1), `OpAll` (1).
  Bug caught by re-deriving the mask: opcode 131 (`OpFSub`) was modelled in `step`
  but had been dropped from `modeledOps` when the list was re-sorted - restored, and
  a step-cases-vs-list sanity diff now passes (255 = deliberate `OpUnreachable` trap).
  Mirror simulation: with zero registers the interpreter runs **680 steps to
  `done=True`** at `main`'s `OpFunctionEnd`; with the module's 103 constants seeded
  (103 = OpConstant/OpSpecConstant defaults/True/False decoded in Python) it runs
  720 steps to `done`. **Both are degenerate paths**: buffer loads return 0, so the
  tile loops iterate zero times and only one `ExtInst` (UMin) is reached - Exp,
  composites and subgroup ops are never exercised. A value-realistic run needs
  input-memory seeding (the `Run` definition in Tolerance, from the Contract layout)
  plus the vector/composite ops; that is the remaining `emittedImplementsModel` work.
- [x] **Constants seeding + composites (2026-12-22, `SPIRVFA_ALL_OK`):**
  `gen_emitted_words.py` now emits `constTable` - 103 exact scalar constants
  `(id, numerator, denominator)` decoded from the binary (OpConstant 82,
  OpSpecConstant defaults 19, True/False 2). Decode verified against
  `spirv-dis` ground truth, including the trap that glslang sign-extends
  narrow ints into the 32-bit word (`0xFFFFFF81` = char -127: mask to type
  width, then sign-extend). `Semantics` seeds registers from it
  (`seededRegs`/`State.initSeeded`, spot theorems for `%uint_16` and
  `%char -127`) and preloads pointer registers for globals (global
  `OpVariable`s never execute, so their access chains would otherwise base
  at 0). Composites: a component store (`State.comps`) with
  `OpCompositeConstruct`, generalised `OpCompositeExtract`, 
  `OpVectorTimesScalar`, and `OpAll`. Coverage in `main`: **3964/3986
  instructions, 48/51 opcodes**; only `OpBitcast` (16), 
  `OpGroupNonUniformShuffleXor` (5) and `OpGroupNonUniformAll` (1) remain.
  Mirror run with constants + push-constant memory seeded (tiny coherent
  config N=KV=4, offsets from the GLSL `parameter` struct): still completes
  in 737 steps **without reaching `Exp`** - only 26 branch conditions are
  ever evaluated and the tile-loop conditions are false. Diagnosed gates:
  spec-constant *defaults* in the binary are placeholders (several 0; the
  per-instance specialization values in Contract/Instances must override),
  and value-realistic execution needs the input-memory layout from the
  Contract (the `Run` definition). That - plus Bitcast/lane semantics - is
  the remaining `emittedImplementsModel` work; the degenerate-path result
  above must not be read as functional coverage.
- [x] **Spec-constant evaluation + instance overrides (2026-12-22, `SPIRVFA_ALL_OK`):**
  the binary's 161 `OpSpecConstantOp` instructions are now *evaluated in Lean*
  (`specOpEval`/`specFoldStep` fixpoint over `decoded moduleRecords`, starting from
  `constTable` plus per-instance overrides), because loop bounds like
  `rows_per_thread = Br / row_split` are spec-op results that otherwise read 0 and
  the loops never execute. Intel overrides (Br=4, HSK=HSV=64, D_split=8,
  SubGroupSize=0, FaTypeK/V=1, WorkGroupSize=128) are `intelSpecOverrides`;
  theorems: `intel_br_override` (4 beats default 1) and
  `intel_rows_per_thread` (=4). Mirror diagnosis that got here: with spec
  evaluation the Q-load loop is entered but spins forever because its increment
  is `CompositeExtract(gl_WorkGroupSize, 0)` - a builtin input reading 0.
  Seeding it (id 823 -> (128,1,1), now also in `State.initSeededOv`) advances the
  mirror run to **791 steps**, stopping at the first `OpBitcast` (main idx 608).
  Input-memory (scores/values) seeding from the Contract layout is still the
  remaining `Run` work; the mirror path remains a control-flow probe, not
  functional evidence.
- [x] **OpBitcast + whole-module execution (2026-12-22, `SPIRVFA_ALL_OK`):**
  `OpBitcast` modelled (sint<->uint two's-complement wrap, uint->float IEEE
  decode; float->int returns `none` - 0 occurrences in this module, verified by
  a direction histogram over all 26 bitcasts; types via new generator tables
  `scalarTypes`/`idTypes`, 3961 entries). Coverage in `main`: **3980/3986
  instructions, 49/51 opcodes** (only subgroup collectives remain).
  `resolve` now also rewrites `OpFunctionCall` callee ids to indices
  (`funcMap`). Two performance defects found and fixed by measurement:
  (1) the lambda register file makes every read traverse all prior writes -
  fuel 401 = 2 s, 4001 > 240 s - replaced by an `Array Rat` register file
  (`regGet`/`arrSet`, size 8192 > module bound 4981; effect theorems restated
  with `arrSet` and in-bounds hypotheses); (2) the spec fold was re-run per
  register read through the returned closure (let/inlining not shared) -
  `seededArrayOv` evaluates it exactly once. Result:
  `Semantics.whole_module_degenerate_done` - the interpreter runs the whole
  resolved emitted module from `main` under the Intel-seeded state to
  `done = true` by `native_decide` in ~3 s (memory still zero: degenerate
  path, loops fed zeros - a completion statement, not functional coverage).
  Mirror (Python, real transcendentals, push-seeded) reaches the same
  completion in 3063 steps with Exp2/Pow exercised. Remaining for
  `emittedImplementsModel`: Contract-layout input-memory seeding (the `Run`
  definition), subgroup lane semantics, float->int bitcast encoding.
- [x] **Checked float->int bitcast + push-seeded whole-module run (2026-12-22):**
  `floatEncodeFmt` implements exact IEEE-754 encoding (normal + subnormal,
  rejects inexact/overflow with `none`, never rounds; `-0` reads as `+0`).
  Unit theorems: 1.0 -> 0x3F800000, -2.5 -> 0xC0200000, 1/10 -> `none`,
  2^-149 -> bits 1. `memOfTable`/`lookupPair` added to Semantics;
  `intelPushTableTiny` seeds the 32-field push block (tiny coherent config)
  and `whole_module_push_seeded_done` runs the whole module to `done` with
  tile loops iterating (KV=4) - with the recorded caveat that values through
  opaque transcendentals are unspecified under native evaluation, so this is
  control-flow completion, not value correctness. Remaining for
  `emittedImplementsModel`: Contract-layout input-memory seeding for the
  actual `Run` definition (scores/values buffers in, O buffer out, per-lane
  results), subgroup lane semantics (not needed on the Intel scalar path),
  and connecting `Run` to `RunModel`.
- [x] **Parameter binding + buffer variables + word-indexed push (2026-12-22):**
  `OpFunctionCall` now binds arguments: pending call args are consumed by
  `OpFunctionParameter` (pointer params bind in `ptrs` by `pointerTypes`
  membership, value params in `regs`; caller pending args saved/restored per
  frame). Without this, callee buffer loads read through unbound parameters.
  Generator emits `bufferVars` (32 bound StorageBuffer variables:
  binding/var/element-stride resolved through pointer->struct->array type
  chains) and `pointerTypes` (84). Pointer preload is now binding-spaced
  (`seededPtrs`: buffer vars at 1_000_000 + binding*65536, everything else at
  its id) so buffer offsets cannot collide with the id-as-address scheme.
  Two addressing discoveries from mirror forensics: (1) glslang push-block
  access chains use *word* indices, not byte offsets (`%int_30` = field 30) -
  `intelPushTableTiny` keys corrected to 295+field; (2) the KV tile loop was
  skipped because `end_j` computes to 0 when `split_kv=0` (and KV<Bc) - with
  `split_kv=1, KV=64` the mirror enters the tile loop (Fma x64, K loads at
  byte offsets [0,8,32,40] from var 3005: token stride 32, vec4-half stride 8)
  and stops at the first `OpGroupNonUniformShuffleXor` (main idx 1922) - the
  subgroup reduction path, taken despite SubGroupSize=0 override; identifying
  its guard is next. Theorems: call/param binding effects, buffer table
  coverage (bindings 0..9, 32 vars), seeded-pointer spot checks.
- [x] **Subgroup-shuffle guard identified; D_split=1 fixture path (2026-12-22):**
  the shuffle loop is the D_split reduction (`for (s = D_split/2; s > 0; s >>= 1)
  Sf[r][c] += subgroupShuffleXor(Sf[r][c], s)`, flash_attn.comp:519; spec-op
  `UDiv D_split 2`). It is unconditional for D_split>=2 and genuinely cross-lane:
  the frozen Intel instance (D_split=8) therefore needs lane-indexed state -
  recorded as the required design, not faked with an identity shuffle. Under
  the documented fixture specialization D_split=1 (loop bound 0) with
  split_kv=1, the mirror runs 20398 steps to `done` through the tile loop
  (Exp2 x8, FClamp x64), and Lean proves the same fixture completion:
  `whole_module_tile_fixture_done`. Buffer-load logging on this path shows
  global staging blocks (main idx 800-1000) still skipped - their guard is the
  next forensic item before numeric buffer seeding can be validated.
- [x] **Buffer fixture seeding in Lean (2026-12-22; numeric correspondence NOT yet validated):**
  `bufferElem`/`intelBufferFixtureMem` seed Q/K/V contents at the spaced binding
  bases from explicit (scores, values) lists (Q row0 = e0; K[tok][0] = score_tok at
  tok*32; V[tok][0] = value_tok), composed with the word-indexed push table.
  `whole_module_buffer_fixture_done` runs the whole module to `done` with the
  fixture (scores [2,0,-1,1], values [3,1,4,2]).  Mirror numeric check with the
  same construction (vector-faithful loads, scale=ln2): execution completes but
  the O buffer dim0 reads 0, **not** the model value 2.620887.  Addressing
  forensics since then: the global->shared staging loop is guarded by spec-op
  `SHMEM_STAGING != 0` (default 0 skips it entirely - the frozen Intel instance
  has shmemStaging=0, so on-device loads go through the direct sites); with
  staging forced on in the mirror, K/V loads execute at token stride **16
  bytes** (not 32), and with stride-16 seeding the loaded Q/K/V values are
  exactly the constructed ones (scores [2,0,-1,1], values [3,1,4,2]).  The
  remaining numeric gap is downstream: accumulator arrays (Sf/Of/Lf) in the
  id-as-address scheme overlap neighbouring Function variables, and the final
  O stores still read 0 - resolving that (spaced allocation for Function
  arrays, like buffers) is the next step before `Run` can be defined from
  this fixture; the Lean theorem proves completion only.  The Lean fixture
  (`bufferElem`) now uses the executed stride-16 addressing.
- [x] **Lane-indexed (SIMT) semantics module `Lanes.lean` (2026-12-22):**
  the structural result from the previous turn - `cols_per_thread = Bc /
  (WorkGroupSize / D_split / row_split)` means a non-empty tile loop requires
  `D_split >= 4`, hence `subgroupShuffleXor` with `s >= 2`, hence cross-lane
  state - is now answered with a mechanism rather than a caveat.  New module
  `SpirvFA/Lanes.lean` (14th module): `LState` (one `State` per lane),
  `stepLanes` (lockstep; `OpGroupNonUniformShuffleXor` 346 reads lane
  `l XOR mask`, `OpGroupNonUniformAll` 334 quantifies over all lanes,
  everything else delegates to the single-lane `step`; out-of-range siblings
  are `none`, never a silent self-read), `execLanes` (fuel-bounded lockstep,
  uniform control flow via the head lane's pc - divergence not modelled) and
  `execStraight`.  **Six theorems proved**: shuffle exchange ([1,2,4,8] ->
  [2,1,8,4]), the **D_split = 4 reduction** as the exact two-instruction stage
  the shader emits (`shuffle` + `fadd`) summing each 4-lane group
  ([1,2,4,8] -> [5,10,5,10] -> [15,15,15,15]) both via `execStraight` and
  via `execLanes`, `OpGroupNonUniformAll` on zero/non-zero lanes, and
  out-of-range mask failure.  Bugs found while proving: `execStraight` checked
  fuel before the empty-program case (returned `none` after consuming all
  instructions), and `stepLanes` did not advance the pc for 346/334 (infinite
  loop).  Remaining for `emittedImplementsModel`: run the *whole* emitted
  shader under `execLanes` (workgroup memory sharing across lanes is not
  modelled yet), Contract-layout buffer seeding, then connect `Run` to
  `RunModel`.
- [x] **Whole emitted shader on 8 lanes, real Intel specialization (2026-12-22):**
  mirror (Python) first: with `D_split = 8`, `SHMEM_STAGING = 0`, `FaTypeK/V = 1`
  (the real Intel values - direct global K loads, no staging loop) and
  `split_kv = 1, KV = 64`, an **8-lane** run executes **8116 instructions to
  `done`**, tile loop live, ExtInst counted x8 across lanes (Exp2 x128,
  Fma x640), shuffle XOR siblings always in range.  Lean counterpart:
  `Lanes.whole_module_8lane_done` - `execLanes 50000 (resolve moduleInstrs)`
  over `List.replicate 8` states seeded with `intelSpecOverrides` +
  `intelBufferFixtureMemKV64` (new KV64 push fixture: words 296/297/301 =
  64) - proves `all lanes done` by `native_decide` (102 s).  Caveats stated
  in the theorem: head-lane control flow (no divergence), per-lane memory
  (no workgroup sharing), opaque transcendentals.  This is the first
  whole-shader *lane-parallel* completion result; what remains for
  `emittedImplementsModel` is workgroup-shared memory + numeric validation
  of the O buffer, then the concrete `Run` definition and `Run = RunModel`.
- [x] **OpAccessChain stride fix (2026-12-22):** root-caused the O-buffer-zero output.
  The interpreter summed access-chain indices instead of computing `sum(idx * stride)`
  over the type hierarchy; `Of[r][d]` (`v4half[rows][cols]`) therefore read `Of[0][0]`
  (0) instead of the accumulator. Added a `typeHierarchy` table to the generator
  (pointer/array/vector levels with byte strides, pointer level skipped since access
  chains index from the pointee) and `acOffset`/`lookupHierarchy` in `Semantics.lean`
  (with fallback to the legacy sum for unknown types). Python mirror confirms: O stores
  8→16, nonzero values appear. Note: struct levels use stride 0 (member-0 offset),
  exact for these buffers. This is a prerequisite for `emittedImplementsModel`
  (`Run` must be memory-faithful to equal `RunModel`).
- [x] **Persisted `SPIRVFA_BUILD_OK` for the corrected-stride source (2026-12-22):**
  `spirvfa-build-20261222T230147Z.log` - 17 jobs, `Semantics` 6.8 s, `Lanes` 504 ms,
  `MainBody` 39 s; 14 modules / **158 theorems / 0 `sorry`**. Two whole-module theorems
  were dropped after the stride corrections because they stopped completing (small-fuel
  probe: `whole_module_push_seeded_done` and `whole_module_8lane_done` both *false* at
  fuel 20000); `whole_module_degenerate_done` remains as whole-module completion
  evidence. Reinstating the other two requires re-deriving their fixtures against the
  corrected memory model (open below).
- [x] **`Run` defined concretely - `opaque Run` removed (2026-12-22):**
  `Tolerance.lean` now imports `SpirvFA.Semantics` (no cycle) and defines
  `instanceOverrides` / `runFuel` / `runState` / `runOutput` / `Run`:
  `Run inst (scores, values)` runs `exec runFuel (resolve moduleInstrs)` from `main`
  under `State.initSeededOv (instanceOverrides inst)` with
  `intelBufferFixtureMem scores values` (push table + stride-16 Q/K/V seeding) and
  reads the O-buffer word at `bufferBaseOf 5` (row 0, `o_offset = 0`, scalar
  `offset = 0`), returning `0` on run failure so `Run` is total.  Full package:
  **`SPIRVFA_ALL_OK`** (14 modules, 87 s).  Two things are explicitly *asserted,
  not proved* and tracked below: (a) the O-address derivation, (b) that the seeded
  configuration completes - the memory-seeded whole-module completion theorems were
  withdrawn when the stride corrections changed their control flow. `RunFP` and
  `tolerance` remain `opaque`.
- [x] **Base case of the functional equivalence proved: `RunModel_empty` (2026-12-22):**
  `Functional.RunModel_empty : RunModel ([], []) = 0` - `Online.run` over an empty list
  never touches `expF`, so it reduces to `0 / 0`, which `Rat` defines as `0` (core Lean
  has no `Rat.div_zero`, hence a closed `native_decide` for that single fact).  This is
  the empty-row instance of the mathematics behind `functional`; the *importer* half
  (`Run inst ([], []) = RunModel ([], [])`) could not be closed by `native_decide`:
  measured **900 s insufficient at `runFuel` 50 000** and **1500 s insufficient at
  200 000** (`rc=124` both times, plus an earlier 300 s attempt). The blocker is
  structural, not the fuel number - under `native_decide` the transcendentals evaluate
  to 0 (`FINDINGS.md`), so a seeded run never terminates and evaluation is `O(runFuel)`
  while the backend also compiles the whole interpreter. **No `Run`-level theorem can be
  closed by evaluation.** Discharging `emittedImplementsModel` needs (a) a concrete
  transcendental model replacing `extExp*`/`expF`, then (b) a symbolic simulation proof
  that the emitted `main` implements `Online.run` - plus the O-address derivation and
  seeded-run-completion caveats above. That is a research-level importer proof, not an
  engineering step; recorded here as the honest remaining gap.
- [ ] Still open for Task B definition-of-done: discharge `emittedImplementsModel`
  **universally** - four concrete instances are now DISCHARGED (2 Intel +
  2 RTX-scalar): `emittedImplementsModel_canonical` for row `[2,0]/[3,1]`
  = 13/5 and `emittedImplementsModel_row2` for `[5,-3]/[2,4]` on the Intel
  UHD 630, plus `emittedImplementsModel_nvidiaScalar_canonical` (= 13/5) and
  `emittedImplementsModel_nvidiaScalar_row2` on the RTX 3060 FA_SCALAR
  instance - all by `native_decide`, `SPIRVFA_BUILD_OK` at
  `artifacts/spirvfa-build-20261223T115300Z.log`), and the
  value-level blockers are all
  resolved (push struct stride 0->1, `scalarOf`, Q pre-scale 8/L, K+V fixture
  stride 16/64 -> 256 bytes = the shader's `vcol*v_stride + d*D_split` grid).
  What remains for the `forall` is the symbolic simulation: `Run`-level
  evaluation is intractable (fuel 50000 > 560 s, superlinear state closures)
  and the completion divergence vs the mirror (Lean false at fuel 12000/20000/
  30000) plus the `runOutput` address derivation still need proof-level
  treatment; (b) the **O-address derivation** of `runOutput` (binding-5,
  offset-0 read of cell (r=0,d=0)) is asserted, not yet proved.
- [x] For RTX coopmat path (if selected): add `KHR_cooperative_matrix` / `NV_cooperative_matrix2` spec-level semantics (`CoopMatModel`) for emitted ops only (2026-12-23): new modules `SpirvFA/CoopMatSites.lean` (41 operation sites sliced from the emitted `flash_attn_cm2.spv`, sha256 `18ecb5af...`, by the new `spir-v/gen_coopmat_sites.py`; `OpTypeTensorLayoutNV` x3 correctly excluded as a type declaration) + `SpirvFA/CoopMatModel.lean` (spec semantics over exact `Rat` for all six emitted opcodes: `mulAddKHR`, `lengthKHR`, `reduceNV` (Row/Column/RowAndColumn smear, as the `coopMatReduceNV` uses at flash_attn_cm2.comp:449/550 require), `perElementOpNV`, `loadTensorNV`/`storeTensorNV` with the NV tensor-view/decode flags folded into base/stride/elemBytes).  Machine-checked: coverage (`cm2_sites_all_modelled` - Lean decodes wordCount/opcode from the sliced first words itself), counts (`cm2_site_op_counts` = 18/9/7/3/3/1), word-shape validity, and 7 combinator sanity theorems (`mulAddKHR_ex`, `reduceNV_row_ex`, `lengthKHR_ex = 8*32 = 256`, load/store, ...).  What remains for the RTX instance is the *refinement* proof (item below), not the operation semantics.
- [x] **LIVE cm2 (tensor-core) campaign on the RTX 3060 (2026-12-24) — full
  runtime evidence + one bug found; details in FINDINGS §8:**
  `live/mkcm2.py` (10 fixtures: addressing markers, N-tails, 2-tile rescale,
  past-KV twins, head addressing, MulAdd-precision probe) + `live/cm2_model.py`
  (bit-faithful model: f32 exp, f16 conversions, f16 O accumulator, f32 L)
  + `run_cm2_in_podman.sh`; probe extended with `--dump/--canary-from` and
  query-then-enable of the cooperative-matrix extensions/features.
  Results: (1) **`device->coopmat2` runtime-confirmed** (pipeline with the 41
  coopmat ops creates + runs); (2) addressing laws derived from the NV spec +
  spvasm and **device-verified** (Q/K/V byte laws, O cell law
  `o = (i*Br+r)*HSV*ne1 + iq2*HSV + d` with push `ne1 = n_heads, ne2 = N`
  settled from `GGML_ASSERT(ne2 == N)` in ggml-vulkan.cpp); (3) **BUG**: with
  `KV % Bc != 0` and Clamp=0 the shader reads K/V rows **past the logical KV
  tensor** (twin fixtures kv100/kv100z differ 1.0 vs 1.1105042695999146,
  model reproduces both bit-exactly) — affects both FA_SCALAR and FA_COOPMAT2;
  (4) model matches **41271/41280 written cells (99.978%)** — residual ≤2
  f16-ulp confined to softmax-peak rows, provably NOT any uniform IEEE f16
  reduction, i.e. exactly the spec's "implementation-dependent order and
  internal precision" for `OpCooperativeMatrixMulAddKHR` (bridge-lemma design
  input); (5) cm2 output is **full f32** (off f16 grid), unlike scalar
  Finding 1; (6) `REPEAT=300 FLAKY=0`, `CANARY_DIRTY=0`, N-tail guard exact;
  (7) cross-path check: identical bytes+push through the scalar path gives
  **rows1..63 = 1.03125 bit-exact on both paths** (layout law + input mapping
  cross-validated) and row0 1.208984375 (scalar, f16 grid) vs 1.210981369
  (cm2, f32) — same P/L, difference = documented f16-vs-f32 normalization.
  Evidence: `spir-v/live/out/cm2_run.log`, `live/out/cm2__*.bin`,
  `live/out/xscalar__basic.bin`, FINDINGS §8.
- [x] **Lean Phase 2: bridge + SIMT/barrier semantics + cm2 instance facts
  (2026-12-24; package 19 modules / 263 theorems / 0 `sorry`):**
  1. **Bridge lemma (PROGRESS §6 goal 1)** — new `SpirvFA/CoopMatBridge.lean`:
     `foldPair_add` + `mulAddKHR_eq` show the exact-`Rat` tile mma *is* the
     SpecFA dot/accumulate sum; `mulAdd_score_dot` / `mulAdd_rowsum` /
     `mulAdd_num` instantiate it at the three emitted shapes (score dot
     `Σ q·k`, the One-mma rowsum `Σ p`, the V-mma numerator `Σ p·v` —
     literally `refL`/`refO`'s sum shapes), composed with the emitted site
     list (`mulAddSites`, 3 sites, opcode 4459, shape-generic in `k` so it
     applies at each of the 41-site module's MulAdds). The cm2 fragment
     (`fragStep`, recomposed from `CoopMatModel`'s `reduceNV`/`perElementOpNV`/
     `mulAddKHR`) is proved equal to its closed form (`fragStep_explicit`) and
     the **offset-cancellation theorem** (`fragStep_scaled` →
     `fragRun_scaled` → `fragRun_normalized`) shows the
     `FATTN_KQ_MAX_OFFSET` fragment equals the offset-free online fold up to
     the common factor `E (-OFF)` in both `L` and `O` — so `O/L` cannot depend
     on the constant (cross-multiplied, division-free). Exponential is a
     **hypothesis** (`ExpLR`: additivity + `E 0 = 1`) because cm2's `exp` runs
     on real arguments where the concrete `expF : Int → Rat` cannot apply —
     *remaining gap: a concrete `Rat` model of the device's `exp`, then the
     lift to `RunModel`/`SpecFA` (recorded, not glossed over).*
  2. **Cross-lane / workgroup memory (PROGRESS §6 goal 2)** — `Lanes.lean`
     extended: reduction-loop **termination** (`dsplit_shift_decreases`
     `0 < s → s/2 < s`, `shiftIters` by well-founded recursion,
     `dsplit8_iterations` for the frozen D_split=8), the **8-lane butterfly**
     (`butterfly8_sums_all`: masks 4,2,1 → every lane holds the total, plus
     `dsplit8_reduction_execLanes` through the *real instruction stream* —
     the D_split=8 twin of the 4-lane theorems), and a **workgroup
     shared-memory + barrier layer** (`WGMem`; stores are *queued*, barrier
     drains all lanes' queues: `wgStore_not_yet_visible`,
     `wgBarrier_makes_visible`, `wgBarrier_clears_pending`, and the
     staged-load functional-equivalence theorem `stageFill_barrier_reads` —
     the `fa_kv_rows_load` fill+barrier+read-back pattern reads exactly what
     the owning lane stored). Together with the existing shuffleXor theorems
     this covers both cross-lane mechanisms of the scalar path; wiring `WGMem`
     into `stepLanes` (shared-class OpVariable handling) remains open.
  3. **Instance-level refinement (PROGRESS §6 goal 3, incremental)** — new
     `SpirvFA/Cm2Instance.lean`: `nvidia_cm2_geometry`, `cm2_pad_is_noop`,
     Q/K byte index safety (`cm2QByte_in_bounds`, `cm2KByte_in_bounds`),
     the O cell law + store-guard bounds (`cm2OCell`, `cm2OCell_in_bounds`,
     generic `cm2OCell_in_bounds_gen`) with the **cross-path identity**
     `cm2OCell_eq_scalar_store` (cm2 tensor store ≡ scalar
     `perElemOpNonGqaSplitKStore` index), dispatch coverage at Br=64
     (`cm2_wgX_covers`), and the **machine-checked past-KV precondition**
     `cm2_columns_exceed_kv` (`KV % 64 ≠ 0 → ceil(KV/64)*64 > KV`) + exact
     converse. *Remaining gap for `Run = RunModel` at the instance: an
     interpreter for the cm2 module (Semantics/Lanes cover the scalar
     `.spv`) + the `ExpLR` instantiation above — precisely scoped in the
     module header.*
  Persisted build: `spir-v/artifacts/spirvfa-build-20261224T224554Z.log`
  (official `run_spirvfa_lean_build_in_podman.sh`, **`SPIRVFA_BUILD_OK`,
  22 jobs** with the new modules; pre-change baseline
  `spirvfa-build-20261224T213345Z.log` also `SPIRVFA_BUILD_OK`).
- [x] **Phase 3 bug-hunt additions on cm2 (2026-12-24, FINDINGS §8.9/§8.11):**
  Q8_0 K-only and K+V fixtures through the emitted **decode-func**
  `LoadTensorNV` sites (`q8k`, `q8kv`): both **bit-identical to the F16
  baseline over the whole 64 KiB O buffer** despite different input encoding —
  Q8_0 block decode (`d*qs`, 34-byte blocks, push strides in block units) is
  exact on cm2; `kvsplit0` reproduces the **silent all-zero degenerate**
  (`split_kv = 0 → end_j = 0`) on the cm2 path too; a **batch fixture**
  (`batch2`, dispatch z=2) verifies all three batch terms (`nb03/nb13/nb23`
  + `o_offset = iq3*ne2*ne1*HSV`) — batch1 row0 1.9290788173675537 = model
  bit-exact (8192 cells / 1 known residual); and a **robustness finding**: a
  push with `nek2 > neq2` drives `rk2 = neq2/nek2` to 0 and `iq2/rk2` into
  0/0 integer-division UB → reproducible `VK_ERROR_DEVICE_LOST` on this
  driver (evidence `live/out/div0_ub.log`; production safe — ggml guarantees
  K heads ≤ Q heads — but the shader has no guard; FINDINGS §8.11).
  Combined with §8.6 (FLAKY=0 / canary / N-tail) the cm2 campaign is clean
  except the §8.3 past-KV read bug.  *Not attempted (not cheap): the
  `GQA_TOK > 1` folded-row path (spec id 17 > 1) — it changes both the Q load
  (`perElemOpFoldedLoadQ`) and the O cell law (`perElemOpGqaStore`), so it
  needs its own addressing derivation + fixture campaign rather than a quick
  run; recorded here so the coverage gap is explicit.*
- [x] Make assumptions explicit (2026-12-22): `spir-v/ASSUMPTIONS.md` records every load-bearing assumption with its evidence - hardware/driver facts, derived binary facts, memory model (word-indexed push chains, struct stride 0, spaced buffer bases, per-lane workgroup memory), execution (uniform control flow, fuel, barrier no-op, power-of-two lane count), numerics (exact Rat, checked bitcast encode, opaque transcendentals, native_decide trust), and an explicit *not claimed* section (completion != functional; Run/RunFP/tolerance opaque; coopmat semantics open).
- [x] Concrete `extExp2` + emitted exp-path reverse engineering (2026-12-23, `SPIRVFA_BUILD_OK`): `extExp2 = expF ∘ Rat.floor` replaces the opaque placeholder in `Semantics.lean`, with the exactness argument at every reachable site documented in-source (`USE_EXP2 = !LOGIT_SOFTCAP`, `Flags = 0` ⇒ Exp2 path; rescale args are exact integers because the `c = 2.99979591` offset cancels; the new-score term's `k - c` argument is what the device's f16 rounds to `2^(k-3)` = `2^floor`; `sink` block gated off by `push[26] & 16777216 = 0`; `Exp`/`Tanh` dead branches and `extPow` value-irrelevant, left opaque with in-source justification).  All pre-existing theorems (incl. `whole_module_degenerate_done`, `main_exec_prefix`) still pass.  Measurements recorded in FINDINGS: mirror completes the fixture row at 8411 steps; Lean `run` false at fuel 12000/20000/30000 (known stride fallout); `Run` fuel-50000 eval >560 s (superlinear); binding-5 store log contradicts `runOutput`'s offset-0 derivation (LSE written via `lm_offset`, base+0 = 0).
- [x] **NVIDIA RTX 3060 scalar instance: ggml tuner formalized + `Run = RunModel` (2026-12-23):** new module `SpirvFA/ScalarTuning.lean` transcribes ggml's `get_fa_tuning_params_scalar` (ggml-vulkan.cpp @ `0dc18390` lines 1318-1446), `ggml_vk_flash_attn_scalar_shmem_support` (11021-11072), `ggml_vk_fa_scalar_uses_mmq` (11012-11019), `fa_block_bytes` (1630-1636), `get_fa_spec_constants` (1652-1690) and `fa_aligned` (11588-11596) branch-for-branch (AMD/Intel/Qualcomm/Honeykrisp/Imagination branches present, dead for this device), with the device facts taken from the captured `vulkaninfo` (`gpu-vulkan/vulkan-caps.md` GPU1: subgroup 32 fixed, `maxComputeSharedMemorySize = 49152`, `shaderFloat16`, driver NVIDIA_PROPRIETARY 620.73.04).  Machine-checked: `rtx3060_fa_scalar_tuning` (Br=8, Bc=32, row_split=1, d_split=8, workgroup=128, SubGroupSize=32, SHMEM_STAGING=1), `rtx3060_scalar_shmem_support` (7616 B <= 49152 B keeps block_rows=8 and K/V staging on), `rtx3060_fa_aligned` (=> Clamp=0), `rtx3060_fa_scalar_spec` (all 19 spec constants), `nvidiaScalar_spec_overrides_match_ggml` (the model's 18-entry register-keyed override list = the ggml table joined with the SpecId->register map extracted from `flash_attn.spv`), `nvidiaScalar_instance_matches_ggml`, and seeding lemmas (`rows_per_thread = 8`, `SubGroupSize = 32`, `SHMEM_STAGING = 1`).  `Instances.nvidiaScalarInstance` + the `instanceOverrides` dispatch were added, and `Tolerance.lean` gained `emittedImplementsModel_nvidiaScalar_canonical` (Run = RunModel = 13/5) and `emittedImplementsModel_nvidiaScalar_row2` by `native_decide` (175 s/177 s) - **four concrete importer instances now**.  Measured: the shader's group instructions (5 `OpGroupNonUniformShuffleXor` sites + `OpGroupNonUniformAll`) execute 112x in the NVIDIA run (24x in the Intel run); the remaining cm2 surface is 41 cooperative-matrix instructions over 6 opcodes (see FINDINGS).  Persisted build: `artifacts/spirvfa-build-20261223T115300Z.log` (`SPIRVFA_BUILD_OK`, 20 jobs).
- [x] **Live GPU runs of the emitted shader on both GPUs (2026-12-23, negative result recorded):** `spir-v/run_live_gpu_probe_in_podman.sh` + `spir-v/live/` run `flash_attn.spv` on the Intel UHD 630 and RTX 3060 with the model's exact fixture bytes (push/spec/Q/K/V derived from `intelPushTableSplit1`/`bufferElem`/spec override tables).  **Intel == NVIDIA bit-for-bit on all 13 rows** (no vendor numeric difference).  **Device != model**: canonical row device `0.371337890625` vs proven model `13/5` - root cause pin-pointed: the model's single lane covers 2 KV columns (`col_tid = 0` -> idx {0,16}) while the device's 16 `col_tid` threads cover 32, so 30 zero-score slots inflate the softmax denominator exactly 7x on canon; device arithmetic reconstructed bit-exact on 8/13 rows as `o = num * trunc_f16(1/l)` with f16-rounded exp2 arguments (P1-P5 probes + full evidence in FINDINGS).  Runtime confirmation of `Run = RunModel` against hardware therefore FAILS quantitatively - the measured gap is the documented `RunFP`/tolerance layer; remedies (multi-lane Run over col_tid with shared l, or a KV-consistent fixture) are recorded in FINDINGS.
- [x] **Live async-ordering + irregular-shape campaign (2026-12-23):** `spir-v/run_shape_async_in_podman.sh` + probe flags `--repeat/--canary` (`spir-v/live/vulkan_fa_probe.c`): 300 re-dispatches byte-compared on both GPUs -> `FLAKY=0` (no barrier/ordering race); O-buffer canary prefill -> no out-of-bounds writes; `global_row < N` guard live-verified (N=5: row-5 slot keeps the canary, row4 = predicted 0.125 exactly); O[row0] byte-identical for N in {1,4,5}; KV push field inert (tile count = `k_num`); `split_kv=0` -> silent zero output (the documented `end_j=0` degenerate; production uses `split_kv=1`). Logs: `spir-v/live/out/{shape_async_run,split_canary_run}.log`.
- [x] **Live numeric bug hunt with a bit-faithful device model (2026-12-23):** `spir-v/live/shader_model.py` (source-faithful model of the emitted normalize path) reproduces **19/22 device rows bit-exactly** under IEEE RNE on both GPUs. Two findings recorded in FINDINGS: (1) the "f32acc" path stores **f16-quantized outputs** (all 60 dumps on the f16 grid; up to 8616 f32-ULP from the f64-correct value) because `Of` is `FLOAT_TYPEV4` and `FLOAT_TYPE(Lfrcp)` casts; (2) an **unexplained, reproducible rounding anomaly** on the three `[0,-2]` rows: V-independent, behaves as RTZ at `OpFConvert %half` while 19 other rows (incl. negative-score, near-half-way) prove RNE, bit-identical on Mesa+NVIDIA - root cause open, fixtures attached (`shapes/{neg,negswap,negv21,disc*,ndisc*}`).
- [x] (superseded 2026-12-23 by the Q8 rounding-isolation item below; original text kept in git history) Root-cause the `[0,-2]` rounding anomaly -- narrowed: dequant multiply RNE on both drivers, anomaly specific to the `Lfrcp` `OpFConvert %half` site.
- [x] **8-bit quantized (Q8_0) K/V live campaign (2026-12-23):**
  `spir-v/live/mkquant.py` (bit-faithful Q8 block fixtures: ggml stride
  `nb11=2`, verified `(kcol,slot') -> (ib,iqs)` map, all byte-aliased cells
  placed) + `spir-v/run_quant_in_podman.sh`: **30/30 variant-runs bit-exact
  vs F16** (5 rows x {K8V16,K16V8,K8V8} x 2 GPUs, all 4 rows x 64 dims,
  incl. the 8 aliased read positions and zero-Q rows); Q8+N=5/KV31/KV33
  shape tails bit-exact. **Rounding isolation:** V-side midpoint probe
  (`d=33/64, qs=63 -> 32.484375`) proves the dequant `d*qs` multiply rounds
  **RNE on both drivers** (device 1.27148438 = model(RNE), != model(RTZ)) ->
  the `[0,-2]` Lfrcp anomaly is specific to that `OpFConvert %half` site.
  Evidence: `spir-v/live/out/{quant_run.log, f__*, q__*}`.
- [ ] Root-cause the `[0,-2]` rounding anomaly (FINDINGS, live bug hunt) --
  narrowed 2026-12-23: the Q8 dequant multiply rounds RNE on both drivers, so
  the anomaly is specific to `Lfrcp = f32(1/Lf) -> OpFConvert %half` at
  position 1048.576 (RTZ-like) while 19 other rows prove RNE on the same
  instruction; both driver stacks agree bit-for-bit. Next steps: validation
  layer (`VK_LAYER_KHRONOS_validation`) trace of `neg`, SPIR-V interpreter
  single-step comparison, or sweep more `Lf` values to map exactly which
  `Lfrcp` positions round which way.

### 6) Prove in order (smallest -> hardest)
- [x] **Concrete transcendental model (2026-12-23, `SPIRVFA_BUILD_OK`, 179 theorems, 0 `sorry`):** `opaque expF` replaced by the concrete `2^·` model in `Spec.lean`; the previously "missing" `Rat` lemma class was hand-developed in core Lean (`rat_mul_left_cancel`, `rat_inv_mul`, `rat_pow_add`, `rat_pow_ne`, `pow2_inv_add`/`pow2_inv_add2`) - no Mathlib needed. New: `expLaws : ExpLaws`, **`RunModel_eq_SpecFA_concrete`** (closed functional equivalence, no hypothesis), and two kernel-evaluated `native_decide` instances on a 3-element row incl. `RunModel ([0,5,-3],[1,2,3]) ≠ 0` (non-vacuity: with `opaque` both sides computed to `0 = 0`). `Online.step` gained a *semantics-preserving* computability guard (the `expF (negInf - m') = 2^(≈2^62)` rescale panics `Nat.pow`; skipped only where `st.l = 0`/`st.o = 0` makes it provably `0`, re-derived by `step_l`/`step_o`) - `RunModel` is now genuinely computable while proving the same statements as before.
- [ ] **Scalar `flash_attn.comp`** (Intel first, then RTX scalar variant): bounds/index safety, shared-memory DRF/barrier ordering, termination, functional equivalence to `SpecFA` (online-softmax invariant), numeric tolerance.
- [~] **RTX coopmat/tensor-core variant (`cm1`/`cm2`)** — **partially discharged
  (2026-12-24):** (a) the *bridge lemma* is proved — `CoopMatBridge.lean`
  shows `mulAddKHR` = the SpecFA dot/accum sums at all three emitted MulAdd
  shapes and that the recomposed cm2 fragment is the offset-free online fold
  up to the common factor `E (-OFF)` (`fragRun_normalized`); (b) cross-lane
  semantics for the scalar path's reductions/barriers are in `Lanes.lean`
  (8-lane butterfly + instruction-stream instance, loop termination,
  `WGMem` barrier-ordering + staged-load equivalence); (c) instance-level
  index safety + the past-KV precondition are in `Cm2Instance.lean`.
  *Remaining for full `Run = RunModel` on the cm2 instance:* a concrete
  `Rat` model of the device's `exp` (to instantiate `ExpLR`), an interpreter
  for the emitted cm2 module (Semantics/Lanes model the scalar `.spv`), and
  the bit-exact f16/device-precision layer (the live campaign measured this:
  no uniform IEEE f16 reduction reproduces all 41280 cells — FINDINGS §8.4,
  sanctioned by the spec's "implementation-dependent order and internal
  precision" for `OpCooperativeMatrixMulAddKHR`).
- [ ] **NVIDIA baseline for Mathlib tolerance obligations:** Intel ANV and NVIDIA produce bit-identical results for all B2 tests (§8.15), confirming the ~2⁻¹³ error is not AMD-specific; Mathlib FP-envelope lemmas remain open, but the concrete `2^·` model in `SpecFA` bypasses them by reducing to exact arithmetic + `native_decide` where possible (see §6 item 3a in FINDINGS). The remaining tolerance gap for `RunFP`/`tolerance` is documented as a research-level refinement, not an implementation bug.
- [ ] **Split-K** (only if selected/required): prove pass-1 partials + pass-2 LSE merge = `SpecFA`.

### 7) Reproducible checks/artifacts for Task B
- [x] Add/maintain Podman scripts to run Lean checks/builds for the SPIR-V model/proofs (2026-12-22): 7 scripts - `run_spirvfa_lean_build_in_podman.sh` (persisted `lake build` -> `artifacts/spirvfa-build-*.log`), `run_model_lean_check_in_podman.sh`, `emit_spirv_in_podman.sh` (GLSL -> .spv/.spvasm), plus 4 reference-capture scripts.
- [x] Store logs/artifacts under `spir-v/artifacts/` (2026-12-22): 34 logs - `spirvfa-build-*.log` (each a full `SPIRVFA_BUILD_OK`/fail record), `lean-model-check-*.log`.
- [x] Keep Task B self-contained in `spir-v/` (2026-12-22): `git status --short` shows only `?? spir-v/` and `?? verify/`; no Task B file touches `verify/`.

## Definition of done (Task B, this hardware)
- [x] Per-GPU frozen instance metadata + `vulkaninfo` evidence + emitted SPIR-V/disasm hashes (2026-12-22): `instances/{intel-uhd630...,nvidia-rtx3060...}/instance.json` + `CONTRACT.json`; `gpu-vulkan/` holds per-GPU `vulkaninfo` (`*-json.txt`, `*-summary.txt`, `all-summary.txt`, `host-gpu-probe.txt`); `references/manifest.md` now records sha256 for all four emitted artifacts, with a cross-check that the scalar `.spvasm` hash equals the one embedded independently in `EmittedWords.lean` (`06bf0740...`).
- [x] Machine-checked Lean proof artifacts for at least one real scalar `flash_attn` instance per GPU (2026-12-23): **Intel UHD 630** (`FA_SCALAR`) - `emittedImplementsModel_canonical` / `emittedImplementsModel_row2` (`Run = RunModel` by `native_decide`); **NVIDIA RTX 3060** (`FA_SCALAR` - the path ggml's `get_fa_tuning_params` computes for this device when the cooperative-matrix path is unavailable, machine-checked in `SpirvFA.ScalarTuning`) - `emittedImplementsModel_nvidiaScalar_canonical` / `emittedImplementsModel_nvidiaScalar_row2` (`Run = RunModel` under the formalized spec constants).
- [~] Machine-checked Lean proof/model for RTX coopmat instance if that path is selected on RTX 3060 — **partially** (2026-12-24): the emitted 41-site semantics (`CoopMatSites`/`CoopMatModel`), the SpecFA-fragment bridge + offset cancellation (`CoopMatBridge`), SIMT/barrier semantics (`Lanes`) and instance index-safety (`Cm2Instance`) are machine-checked, and the path is runtime-confirmed live (FINDINGS §8.1); full `Run = RunModel` for the cm2 instance remains open with the three precise gaps listed in §6 (concrete Rat `exp`, cm2 interpreter, device-precision layer).
- [x] Explicit assumption list tied to captured hardware evidence (2026-12-22): `spir-v/ASSUMPTIONS.md` - hardware/driver table with `vulkaninfo` evidence links, derived binary facts, memory-model and execution assumptions, numerics/FP model, and an explicit *not claimed* section. Also cross-referenced from `COMPLETE-MODEL.md` section 4.1.

## Evidence commands (quick)
```bash
git status --short
find spir-v -maxdepth 3 -type f | sort
podman ps --filter name=^tensorlean-verify$ --format '{{.Names}}\t{{.Status}}'
ls -lh verify/artifacts/*.7z 2>&1 | tail -5
./spir-v/run_model_lean_check_in_podman.sh
```
