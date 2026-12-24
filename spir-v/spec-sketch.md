# Spec sketch: ggml Vulkan flash-attention (first target)

## Goal (first proof target)

Prove a *single* ggml Vulkan flash-attention shader variant/configuration correct (structural safety, DRF, termination, functional correctness + FP tolerance), then generalize.

Recommended first target:
- `flash_attn.comp` (scalar path, not `cm1/cm2`)
- no split-K
- no KV quantization
- no mask / no alibi / no sinks / no softcap (or handle as disabled constants)
- FP16 inputs, FP32 accumulation/output as used by variant

This minimizes SPIR-V features (no cooperative-matrix/subgroup-matrix extensions, no multi-pass reduction).

## Proposed TensorLean-style spec shape

Use existing `Spec.KernelSpec` pattern.

```lean
structure FlashAttnIn where
  Q : Tensor  -- [batch, n_head, seq_q, head_dim]
  K : Tensor  -- [batch, n_head_kv, seq_kv, head_dim]
  V : Tensor  -- [batch, n_head_kv, seq_kv, head_dim]
  scale : Scalar
  -- optional fields for later variants:
  -- mask : Tensor
  -- pos/sinks/alibi/softcap params

structure FlashAttnOut where
  O : Tensor  -- [batch, n_head, seq_q, head_dim]

structure FlashAttnState where
  -- empty for non-split-K direct write; split-K would include partial LSE/O buffers
  dummy : Unit := ()

def flashAttnSpec : KernelSpec FlashAttnIn FlashAttnOut FlashAttnState := {
  Pre := fun _ inp =>
    -- shape/dtype/stride/layout constraints
    -- seq/head dim bounds supported by shader variant
    -- binding/layout consistency (descriptor/push-constant derived values)
    True
  f_machine := fun s _ => s
  f_math := fun _ inp => { O := attentionReference inp }
  Layout := some flashAttnLayout
}
```

`attentionReference` should be a tensor-level online-softmax equivalent definition (or a mathematically equivalent standard attention form) with explicit FP semantics policy:
- reference arithmetic domain (real/math exact vs FP model)
- accumulator precision
- tolerance relation to shader FP behavior

## ggml/Vulkan binding mapping (to be formalized)

The SPIR-V kernel does not take PTX-style params directly; it reads:
- descriptor bindings (storage buffers/uniforms) for tensors/metadata
- push constants for scalar/shape/stride fields
- specialization/workgroup constants (head dim tile sizes etc., if compiled in)

The lowering contract must map these to spec inputs:

- Binding buffers:
  - Q buffer -> `Q`
  - K buffer -> `K`
  - V buffer -> `V`
  - O buffer -> output location
  - optional mask/metadata buffers
- Push constants/scalars:
  - sequence lengths, head counts, strides, scale, softcap, KV offsets, etc.
- Dispatch/layout:
  - `gl_NumWorkGroups` / workgroup size / tile mapping
  - which output elements each workgroup/invocation computes

This is analogous to TensorLean `Layout` + memory binding, but with Vulkan descriptor/push-constant provenance.

## Correctness obligations (first target)

1. **Structural safety**
   - every buffer/shared load/store index is in bounds under `Pre`
2. **Data race freedom**
   - shared-memory accesses separated by required `OpControlBarrier`/memory barriers
3. **Termination**
   - tile loops over KV / reduction loops terminate
4. **Functional correctness**
   - written `O` equals `flashAttnSpec.f_math` projection for all covered inputs
5. **Tolerance**
   - FP result within declared bound of reference (or exact under chosen FP model assumptions)

## Suggested concrete first config

- batch = 1
- n_heads = 1 (or small fixed)
- n_kv_heads = 1
- seq_q small symbolic/bounded, seq_kv bounded
- head_dim fixed to a shader-supported constant (e.g. 64/128 based on selected variant)
- dtype = f16 inputs, f32 accum

Fixing one specialization first avoids compile-time-variant explosion.

## Deliverables needed before proof

- SPIR-V disassembly of the exact compiled shader variant (from Podman script)
- feature/op inventory for that variant
- `SpirvSem` subset semantics covering all used ops
- loader/translator from SPIR-V text to structured IR
- binding/layout mapping document + Lean definitions
