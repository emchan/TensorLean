# ggml Vulkan flash-attention shader feature matrix (initial)

Source snapshot: `spir-v/references/` (collected via Podman from `llama.cpp` `ggml/src/ggml-vulkan/vulkan-shaders`).

## Shader variants observed

From `llama-vulkan-flash-attn-files.txt`:

- `flash_attn.comp` (scalar/base compute path)
- `flash_attn_base.glsl` (shared base)
- `flash_attn_cm1.comp`, `flash_attn_cm1_flip.comp`, `flash_attn_cm2.comp` (cooperative-matrix variants)
- `flash_attn_decode_phase_1.comp`, `flash_attn_decode_phase_2.comp` (+ `flash_attn_decode_quant.glsl`)
- `flash_attn_prefill.comp`
- `flash_attn_split_k_reduce.comp`
- `flash_attn_sparse_compact.comp`, `flash_attn_kv_rows_copy.comp`
- support/includes: `flash_attn_dequant.glsl`, `flash_attn_mask_opt.comp`, `flash_attn_mmq_funcs.glsl`

## First-target recommendation

Target: **`flash_attn.comp`** (non-CM, single-pass style relative to CM/split-k specialized flows) with fixed specialization/constants.

Why:
- Avoids cooperative-matrix extension semantics (`cm1/cm2`).
- Avoids multi-pass split-K reduction proof composition (`split_k_reduce`) initially.
- Still exercises core flash-attention concerns: tiled Q/K/V loads, online softmax, shared-memory staging, barriers, FP16/FP32 arithmetic.

## Feature/semantics requirements (from `flash_attn.comp` snapshot)

### SPIR-V/GLSL execution features
- Vulkan compute shader (`#version 450`)
- Workgroup execution (`gl_WorkGroupSize`, `gl_LocalInvocationIndex`, shared memory)
- Control flow / loops (tile iteration over KV blocks)
- Subgroup ops/capabilities declared:
  - `GL_KHR_shader_subgroup_shuffle`
  - `GL_KHR_shader_subgroup_vote`
  - (MMQ path also uses clustered subgroup ops in base/include context)

### Types / arithmetic
- `float16_t`, `f16vec4`, `vec4`, `float`
- int32/uint32 explicit arithmetic types
- dot-product / MMQ-related integer dot product extension when `MMQ` enabled
- optional FP16 shader arithmetic extensions under `FLOAT16`

### Memory/storage
- Storage buffers for Q/K/V/M/O-style data (`readonly buffer ...` bindings observed for Q/K/V/M in snippet)
- Shared memory (`shared`) for:
  - reduction temporaries (`tmpsh`, `tmpshv4`)
  - mask staging (`masksh`)
  - Q/KV staging (`Qf`, `kvsh`, MMQ cache blocks)
  - occupancy limiter scratch

### Synchronization / coordination (needs confirmation in full shader)
- Workgroup barrier usage is expected in full shader body (shared-memory staging/reduction phases); full-body extraction needed.
- Subgroup shuffle/vote imply subgroup-scope communication assumptions.

### Variant-specific conditional features (must be scoped out for first proof)
- `MMQ` path: integer dot-product, MMQ cache/shared layouts, dequant/MMQ helpers.
- `USE_DECODE_V` / dequantization paths.
- split-k / decode multi-phase variants.
- cooperative-matrix variants (`cm1/cm2`) and flip variant.

## Minimal SPIR-V subset to formalize first (proposed)

Instructions/ops sufficient for a fixed non-MMQ, non-CM `flash_attn.comp` specialization:

- control flow: labels/branches/conditional branch/return/function-structured loop equivalents
- integer arithmetic/comparisons/bit ops used by indexing
- float arithmetic/conversions (`f16`/`f32`, fma/mul/add/max)
- memory: load/store to StorageBuffer and Workgroup
- barriers: workgroup execution+memory barrier (and memory scope semantics as assumed)
- subgroup ops only if the selected specialization actually executes them (prefer a specialization that avoids them, or model minimal shuffle/vote semantics)

## Evidence to collect next (needed for formalization)

1. Full `flash_attn.comp` body (not just first 120 lines) for selected specialization.
2. Exact compile-time defines/specialization constants used for target variant (`HSK`, `HSV`, `Br`, `Bc`, `D_split`, `WorkGroupSize`, `SubGroupSize`, etc.).
3. Generated SPIR-V disassembly (`spirv-dis`) for that exact specialization.
4. Binding/push-constant layout used by ggml Vulkan dispatch for that variant.
5. Which subgroup ops are actually present in emitted SPIR-V for that specialization.
