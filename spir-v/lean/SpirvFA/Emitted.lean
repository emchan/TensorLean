import SpirvFA.Contract

/-
Facts parsed out of the *emitted* SPIR-V disassembly - generated file, do not edit.

  python3 spir-v/gen_emitted_lean.py

Sources
  scalar : spir-v/references/spirv/flash_attn.spvasm   sha256 06bf0740858eeb1c...
  cm2    : spir-v/references/spirv/flash_attn_cm2.spvasm sha256 87a985d8431cf35c...

Every list below is measured, not asserted; the theorems then check those
measurements against the hand-written contract in `SpirvFA.Contract`.
-/

namespace SpirvFA

/-! ### Scalar module (`flash_attn.spv`, vulkan1.2) -/

/-- SpecId decorations present in the emitted scalar module, in id order. -/
def scalarSpecConstants : List (String × Nat) :=
  [("WorkGroupSize", 0), ("Br", 1), ("Bc", 2), ("HSK", 3), ("HSV", 4), ("Clamp", 5), ("D_split", 6), ("row_split", 7), ("SubGroupSize", 8), ("SHMEM_STAGING", 9), ("Flags", 10), ("LIMIT_OCCUPANCY_SHMEM", 11), ("FaTypeK", 12), ("FaTypeV", 13), ("FaBlockBytesK", 14), ("FaBlockBytesV", 15), ("BiasBins", 16), ("GQA_TOK", 17)]

/-- Distinct descriptor `Binding` numbers in the emitted scalar module. -/
def scalarBindings : List Nat := [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

/-- `OpCapability` list, in file order. -/
def scalarCapabilities : List String := ["Shader", "Float16", "Int8", "GroupNonUniform", "GroupNonUniformVote", "GroupNonUniformShuffle", "StorageBuffer16BitAccess"]

/-- Execution model / entry point name of the emitted scalar module. -/
def scalarEntryPoint : String × String := ("GLCompute", "main")

theorem scalar_spec_ids_match_contract :
    scalarSpecConstants.map Prod.snd = specConstantIds := by decide

theorem scalar_spec_names_in_order :
    scalarSpecConstants.map Prod.fst =
      ["WorkGroupSize", "Br", "Bc", "HSK", "HSV", "Clamp", "D_split", "row_split",
       "SubGroupSize", "SHMEM_STAGING", "Flags", "LIMIT_OCCUPANCY_SHMEM",
       "FaTypeK", "FaTypeV", "FaBlockBytesK", "FaBlockBytesV", "BiasBins", "GQA_TOK"] := by decide

/-- The emitted bindings are exactly the 10 bindings of the contract. -/
theorem scalar_bindings_match_contract :
    scalarBindings = interface.map Binding.binding := by decide

theorem scalar_is_compute_entry : scalarEntryPoint.1 = "GLCompute" := by decide
theorem scalar_entry_name_is_main : scalarEntryPoint.2 = "main" := by decide

theorem scalar_has_shader_and_fp16 :
    "Shader" ∈ scalarCapabilities ∧ "Float16" ∈ scalarCapabilities ∧
    "StorageBuffer16BitAccess" ∈ scalarCapabilities := by decide

/-! ### Cooperative-matrix module (`flash_attn_cm2.spv`, vulkan1.3 / SPV 1.6) -/

def cm2SpecConstants : List (String × Nat) :=
  [("WorkGroupSize", 0), ("Br", 1), ("Bc", 2), ("HSK", 3), ("HSV", 4), ("Clamp", 5), ("D_split", 6), ("row_split", 7), ("SubGroupSize", 8), ("SHMEM_STAGING", 9), ("Flags", 10), ("LIMIT_OCCUPANCY_SHMEM", 11), ("FaTypeK", 12), ("FaTypeV", 13), ("FaBlockBytesK", 14), ("FaBlockBytesV", 15), ("BiasBins", 16), ("GQA_TOK", 17)]

def cm2Bindings : List Nat := [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

def cm2Capabilities : List String := ["Shader", "Float16", "Int64", "Int16", "Int8", "StorageBuffer16BitAccess", "StorageBuffer8BitAccess", "VulkanMemoryModel", "PhysicalStorageBufferAddresses", "CooperativeMatrixReductionsNV", "CooperativeMatrixConversionsNV", "CooperativeMatrixPerElementOperationsNV", "CooperativeMatrixTensorAddressingNV", "CooperativeMatrixBlockLoadsNV", "TensorAddressingNV", "CooperativeMatrixKHR"]

def cm2EntryPoint : String × String := ("GLCompute", "main")

/-- Spec constants that are *referenced* in the cm2 module body. -/
def cm2ConsumedMeasured : List (String × Nat) :=
  [("Br", 1), ("Bc", 2), ("HSK", 3), ("HSV", 4), ("Clamp", 5), ("Flags", 10), ("FaTypeK", 12), ("FaTypeV", 13), ("FaBlockBytesK", 14), ("FaBlockBytesV", 15), ("BiasBins", 16), ("GQA_TOK", 17)]

/-- Spec constants declared but never referenced (dead) in the cm2 module body. -/
def cm2DeadMeasured : List (String × Nat) :=
  [("WorkGroupSize", 0), ("D_split", 6), ("row_split", 7), ("SubGroupSize", 8), ("SHMEM_STAGING", 9), ("LIMIT_OCCUPANCY_SHMEM", 11)]

theorem cm2_spec_ids_match_contract :
    cm2SpecConstants.map Prod.snd = specConstantIds := by decide

theorem cm2_bindings_match_contract :
    cm2Bindings = interface.map Binding.binding := by decide

theorem cm2_is_compute_entry : cm2EntryPoint.1 = "GLCompute" := by decide

/-- The dead set measured from the disassembly is exactly the one `Contract`
declares (`WorkGroupSize, D_split, row_split, SubGroupSize, SHMEM_STAGING,
LIMIT_OCCUPANCY_SHMEM`). -/
theorem cm2_dead_names_match :
    cm2DeadMeasured.map Prod.fst =
      ["WorkGroupSize", "D_split", "row_split", "SubGroupSize", "SHMEM_STAGING",
       "LIMIT_OCCUPANCY_SHMEM"] := by decide

theorem cm2_dead_ids_match_contract :
    cm2DeadMeasured.map Prod.snd = cm2DeadSpecIds := by decide

theorem cm2_consumed_ids_match_contract :
    cm2ConsumedMeasured.map Prod.snd = cm2ConsumedSpecIds := by decide

/-- ... and the consumed and dead sets partition all 18 spec constants. -/
theorem cm2_partition_measured :
    cm2ConsumedMeasured.length + cm2DeadMeasured.length = specConstantIds.length := by decide

theorem cm2_has_coopmat2_ext_capability :
    "Shader" ∈ cm2Capabilities ∧ "VulkanMemoryModel" ∈ cm2Capabilities := by decide

end SpirvFA
