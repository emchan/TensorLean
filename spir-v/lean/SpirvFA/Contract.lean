/-
Vulkan interface contract for the frozen ggml flash-attention instances.

These are the Lean mirrors of `spir-v/references/instances/CONTRACT.json` and of
the ggml source they were extracted from:

  * bindings 0..9 / parameter_count = 10
      flash_attn.comp:49-55, flash_attn_base.glsl:92-102,
      ggml_vk_create_pipeline(..., parameter_count = 10, ...)
  * push-constant block: 32 fields, must fit in 128 bytes
      ggml-vulkan-push-constants.h:174 vk_flash_attn_push_constants + static_assert(<=128)
  * specialization constants id 0..17
      ggml-vulkan.cpp:1637 get_fa_spec_constants()
-/

namespace SpirvFA

/-- One descriptor binding of the compute pipeline. -/
structure Binding where
  set : Nat
  binding : Nat
  readonly : Bool
deriving Repr, DecidableEq

/-- The 10 buffer bindings `flash_attn.comp` + `flash_attn_base.glsl` declare. -/
def interface : List Binding :=
  [ { set := 0, binding := 0, readonly := true  },  -- Q   (float)
    { set := 0, binding := 1, readonly := true  },  -- K   (float16_t)
    { set := 0, binding := 2, readonly := true  },  -- V   (float16_t)
    { set := 0, binding := 3, readonly := true  },  -- M   (float16_t)
    { set := 0, binding := 4, readonly := true  },  -- S   (sinks)
    { set := 0, binding := 5, readonly := false },  -- O   (D_TYPE, writeonly)
    { set := 0, binding := 6, readonly := true  },  -- MO  (mask_opt)
    { set := 0, binding := 7, readonly := true  },  -- KI  (kv_indices, sparse)
    { set := 0, binding := 8, readonly := true  },  -- BT  (bias_table)
    { set := 0, binding := 9, readonly := true  } ] -- BI  (bias_idx)

/-- ggml passes `parameter_count = 10` for the FA pipelines. -/
def parameterCount : Nat := 10

theorem interface_length : interface.length = parameterCount := by decide

/-- Bindings are on set 0 and occupy 0..9 exactly once. -/
theorem interface_bindings_unique :
    interface.map Binding.binding = List.range 10 := by decide

/-- Push-constant layout: 32 scalar fields (all `uint32_t` or `float`, 4 bytes each). -/
def pushConstantFields : Nat := 32

/-- Every push-constant field is 4 bytes wide (uint32_t / float). -/
def pushConstantFieldBytes : Nat := 4

/-- ggml's `static_assert(sizeof(vk_flash_attn_push_constants) <= 128)`. -/
def pushConstantBytes : Nat := pushConstantFields * pushConstantFieldBytes

theorem pushConstant_fits_in_128 : pushConstantBytes ≤ 128 := by decide

/-- Specialization constants used by the FA shaders (ids 0..17, in ggml order). -/
def specConstantIds : List Nat := List.range 18

theorem specConstant_count : specConstantIds.length = 18 := by decide

theorem specConstant_ids_distinct : (specConstantIds.eraseDups).length = 18 := by decide

/-- Every id in the contract is a legal Vulkan specialization-constant id (< 65536)
    and inside ggml's 0..17 block. -/
theorem specConstant_ids_in_range : ∀ i ∈ specConstantIds, i < 18 := by
  intro i hi
  simp only [specConstantIds, List.mem_range] at hi
  exact hi

/-- Which ids the *scalar* instance actually consumes (measured from
`references/spirv/flash_attn.spvasm`: all 18 have body references). -/
def scalarConsumedSpecIds : List Nat := List.range 18

/-- Which ids the *cm2* instance actually consumes (measured from
`references/spirv/flash_attn_cm2.spvasm`).  `WorkGroupSize, D_split, row_split,
SubGroupSize, SHMEM_STAGING, LIMIT_OCCUPANCY_SHMEM` are declared but dead. -/
def cm2ConsumedSpecIds : List Nat :=
  [1, 2, 3, 4, 5, 10, 12, 13, 14, 15, 16, 17]  -- Br Bc HSK HSV Clamp Flags FaTypeK/V BlockBytes BiasBins GQA_TOK

theorem cm2_consumed_subset :
    cm2ConsumedSpecIds ⊆ specConstantIds := by
  intro i hi
  -- restate membership on the literal list so simp/omega see the disjunction
  have hmem : i ∈ [1, 2, 3, 4, 5, 10, 12, 13, 14, 15, 16, 17] := hi
  simp only [List.mem_cons, List.mem_nil_iff, or_false] at hmem
  simp only [specConstantIds, List.mem_range]
  omega

theorem cm2_consumed_count : cm2ConsumedSpecIds.length = 12 := by decide

/-- The ids dead in the cm2 path, exactly as observed in the disassembly. -/
def cm2DeadSpecIds : List Nat :=
  [0, 6, 7, 8, 9, 11]  -- WorkGroupSize D_split row_split SubGroupSize SHMEM_STAGING LIMIT_OCCUPANCY_SHMEM

theorem cm2_partition :
    cm2ConsumedSpecIds.length + cm2DeadSpecIds.length = specConstantIds.length := by
  simp [cm2ConsumedSpecIds, cm2DeadSpecIds, specConstantIds]

end SpirvFA
