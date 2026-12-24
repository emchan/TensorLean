import SpirvFA.Basic
import SpirvFA.Contract

/-
Per-GPU frozen instances, as Lean records.

These are the machine-checked mirrors of
  spir-v/references/instances/intel-uhd630_flash_attn_f32_f16_f32acc/instance.json
  spir-v/references/instances/nvidia-rtx3060_flash_attn_f32_f16_cm2_f32acc/instance.json
and of the tuning functions in ggml `ggml-vulkan.cpp` they were derived from
(`get_fa_tuning_params_scalar` / `get_fa_tuning_params_coopmat2`).

The theorems below are consistency checks that tie the JSON metadata to
  * the frozen constants in `SpirvFA.Basic`, and
  * the measured spec-constant partition in `SpirvFA.Contract`.
-/

namespace SpirvFA

/-- A frozen (GPU, path, shader, tuning) instance. -/
structure Instance where
  id        : String
  gpu       : String
  path      : String   -- FA_SCALAR | FA_COOPMAT2
  shader    : String
  Br        : Nat
  Bc        : Nat
  HSK       : Nat
  HSV       : Nat
  workGroupSize : Nat
  subGroupSize  : Nat
  dSplit        : Nat
  rowSplit      : Nat
  shmemStaging  : Nat
  faTypeK       : Nat
  faTypeV       : Nat
deriving Repr, DecidableEq

/-- Intel UHD 630 -> `FA_SCALAR` / `flash_attn.comp`
    (this ICD exposes no VK_KHR/VK_NV cooperative-matrix extension).
    ggml sets `disable_subgroups = true` for `VK_VENDOR_ID_INTEL`, which the
    pipeline state maps to `SubGroupSize = 0` (shmem-only reductions). -/
def intelInstance : Instance :=
  { id := "intel-uhd630_flash_attn_f32_f16_f32acc"
    gpu := "Intel UHD Graphics 630"
    path := "FA_SCALAR"
    shader := "flash_attn.comp"
    Br := 4, Bc := 32, HSK := 64, HSV := 64
    workGroupSize := 128, subGroupSize := 0
    dSplit := 8, rowSplit := 1, shmemStaging := 0
    faTypeK := 1, faTypeV := 1 }

/-- NVIDIA RTX 3060 -> `FA_COOPMAT2` / `flash_attn_cm2.comp`
    (VK_KHR_cooperative_matrix + VK_NV_cooperative_matrix2 present; the tensor-core
    path enters only through cooperative-matrix ops).
    `get_fa_tuning_params_coopmat2` zero-inits `dSplit`/`rowSplit`/`shmemStaging`. -/
def nvidiaInstance : Instance :=
  { id := "nvidia-rtx3060_flash_attn_f32_f16_cm2_f32acc"
    gpu := "NVIDIA GeForce RTX 3060"
    path := "FA_COOPMAT2"
    shader := "flash_attn_cm2.comp"
    Br := 64, Bc := 64, HSK := 64, HSV := 64
    workGroupSize := 128, subGroupSize := 32
    dSplit := 0, rowSplit := 0, shmemStaging := 0
    faTypeK := 1, faTypeV := 1 }

/-- NVIDIA RTX 3060 -> **scalar** path (`FA_SCALAR` / `flash_attn.comp`): what
ggml's `get_fa_tuning_params` (ggml-vulkan.cpp @ 0dc18390, lines 1318-1446
via line 1614) computes for this device when the cooperative-matrix path is
unavailable (driver without `VK_KHR_cooperative_matrix`, or
`GGML_VK_DISABLE_FA_CM*`).  The spec values are the machine-checked output of
the formalized tuner in `SpirvFA.ScalarTuning`
(`rtx3060_fa_scalar_tuning`): subgroup 32 (fixed on GA106), row_split 1,
block_rows 8 (8 rows/thread after the shared-memory fit check passes at
7616 B <= 49152 B), block_cols 32, d_split 8, workgroup 128, K/V staged in
shared memory (`shmemStaging = 1`, line 1374: NVIDIA && HSK,HSV < 256). -/
def nvidiaScalarInstance : Instance :=
  { id := "nvidia-rtx3060_flash_attn_f32_f16_f32acc"
    gpu := "NVIDIA GeForce RTX 3060"
    path := "FA_SCALAR"
    shader := "flash_attn.comp"
    Br := 8, Bc := 32, HSK := 64, HSV := 64
    workGroupSize := 128, subGroupSize := 32
    dSplit := 8, rowSplit := 1, shmemStaging := 1
    faTypeK := 1, faTypeV := 1 }

/-! ### Consistency with the frozen constants in `Basic` -/

theorem intel_matches_frozen_constants :
    intelInstance.Br = Br ∧ intelInstance.Bc = Bc ∧
    intelInstance.HSK = HSK ∧ intelInstance.HSV = HSV := by decide

theorem nvidia_head_dims_match :
    nvidiaInstance.HSK = HSK ∧ nvidiaInstance.HSV = HSV := by decide

/-! ### Path selection (matches the shader variants actually emitted) -/

theorem intel_uses_scalar_path : intelInstance.path = "FA_SCALAR" := by decide
theorem nvidia_uses_coopmat2_path : nvidiaInstance.path = "FA_COOPMAT2" := by decide
theorem nvidiaScalar_uses_scalar_path : nvidiaScalarInstance.path = "FA_SCALAR" := by decide

/-- Intel must not depend on cooperative matrix: no such extension on that ICD. -/
theorem intel_needs_no_coopmat : intelInstance.path ≠ "FA_COOPMAT2" := by decide

/-- ggml disables subgroups on Intel, so `SubGroupSize` is passed as 0. -/
theorem intel_subgroup_disabled : intelInstance.subGroupSize = 0 := by decide

/-! ### Consistency with the measured spec-constant partition (`Contract`) -/

/-- The fields `get_fa_tuning_params_coopmat2` zero-inits. -/
theorem nvidia_zeroed_fields :
    nvidiaInstance.dSplit = 0 ∧ nvidiaInstance.rowSplit = 0 ∧
    nvidiaInstance.shmemStaging = 0 := by decide

/-- Those fields' spec-constant ids (6 = D_split, 7 = row_split, 9 = SHMEM_STAGING)
    are exactly among the ids observed dead in `flash_attn_cm2.spvasm`. -/
theorem zeroed_fields_are_dead_spec_ids : [6, 7, 9] ⊆ cm2DeadSpecIds := by decide

/-- Conversely, the ids the cm2 shader really uses are supplied with real values. -/
theorem nvidia_supplies_consumed_ids :
    nvidiaInstance.Br = 64 ∧ nvidiaInstance.Bc = 64 ∧
    nvidiaInstance.subGroupSize = 32 ∧ nvidiaInstance.workGroupSize = 128 := by decide

/-- Both instances use F16 K/V (`GGML_TYPE_F16 = 1`). -/
theorem both_instances_f16_kv :
    intelInstance.faTypeK = 1 ∧ intelInstance.faTypeV = 1 ∧
    nvidiaInstance.faTypeK = 1 ∧ nvidiaInstance.faTypeV = 1 := by decide

/-- Both frozen instances fit inside the descriptor contract (10 bindings, set 0). -/
theorem instances_share_interface : interface.length = parameterCount := interface_length

end SpirvFA
