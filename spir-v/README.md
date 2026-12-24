# SPIR-V / ggml flash-attention verification (investigation)

This folder is an **investigation workspace** for adapting TensorLean's existing PTX-focused verification infrastructure to prove correctness of **ggml flash attention implemented in SPIR-V (Vulkan compute shaders)**.

Scope constraint (per request): work in this folder should not change files outside `spir-v/` (except repository-level actions already requested, e.g. `verify/`).

## What TensorLean currently proves (baseline)

TensorLean (as in this repo snapshot) is organized around:

- `lean/Spec/*`: tensor-level/spec language and numerics/layout abstractions (`KernelSpec` shape: `Pre`, `f_machine`, `f_math`, optional `Layout`).
- `lean/PtxSem/Semantics/*` + `lean/PtxSemSemantics.lean`: concrete PTX operational semantics (thread/CTA/grid steps, memory, barriers, MMA/TMA/WGMMA/tcgen05, etc.).
- `lean/Frontend/*`: PTX text frontend/parser/translation into structured form used by proof pipeline.
- `specs/*`: kernel specs (CUDA/CuTe/DeepGEMM/FlashAttention families) written against the spec layer.
- `proofs/*` (submodule): per-kernel-instance Lean proof artifacts (`Goal.lean`, `DataRaceFree.lean`, `Termination.lean`, `Functional.lean`, `Tolerance.lean`, etc.) checked by `proofs/tools/verify.py`.

The proof workflow is PTX-centric: "spec says what kernel computes" + "PTX semantics says what compiled kernel does" + Lean proof connects them (plus DRF/termination/tolerance).

## Target: ggml flash attention in SPIR-V

`ggml` (via `llama.cpp`) ships Vulkan compute shaders for flash attention under `ggml/src/ggml-vulkan/vulkan-shaders/` (e.g. `flash_attn*.comp`, split-k reduce shaders). These are GLSL compute shaders compiled to SPIR-V and dispatched through Vulkan.

To "prove ggml flash attention in SPIR-V is correct" with TensorLean-style rigor, we need a semantics + frontend/model for SPIR-V/Vulkan execution comparable to the PTX stack, then map ggml shader variants to tensor-level specs.

## Gap analysis (PTX stack -> SPIR-V stack)

### 1) ISA / IR semantics layer
**Have (PTX):** detailed instruction/state semantics (`PtxSem.Semantics.*`) including PTX-specific memory spaces, predication, barriers, WMMA/MMA async features, etc.

**Need (SPIR-V):** a formal model of the SPIR-V subset used by ggml flash-attn shaders:
- SPIR-V execution model for Vulkan compute: workgroup/invocation IDs, subgroup/warp-like ops (if used), storage classes (StorageBuffer/Uniform/Workgroup/PushConstant), control flow, arithmetic.
- Memory model: buffer loads/stores, workgroup shared memory, atomics/fences/barriers (`OpControlBarrier`, `OpMemoryBarrier`), coherent/non-coherent behavior assumptions.
- Floating-point semantics (FP16/BF16/FP32) aligned with TensorLean numerics (`Spec.Numerics.*`) and Vulkan/SPIR-V environment (rounding/denorm/NaN behavior assumptions must be explicit).

This is the largest missing piece. A practical route is to model a *structured kernel IR* lowered from SPIR-V (or GLSL->SPIR-V) rather than full SPIR-V.

### 2) Frontend / ingestion
**Have:** PTX parser/translator (`Frontend/*`).

**Need:** SPIR-V ingestion path. Options:
1. **SPIR-V binary parser -> TensorLean SPIR-V AST** (direct, but SPIR-V is verbose).
2. **GLSL source parser/normalizer** for ggml shaders (easier to map to source, but less faithful to executed binary).
3. **SPIR-V -> structured IR translator** using an external disassembler (spirv-cross/spirv-dis) as a front-end prepass, then parse the normalized text/JSON inside Lean/Python tooling.

Recommendation: start with (3) for a narrow ggml flash-attn subset, producing a small structured IR with explicit control flow and memory ops.

### 3) Execution/environment model
**Have:** PTX launch/grid/CTA/thread model.

**Need:** Vulkan dispatch model:
- `gl_WorkGroupSize`, `gl_NumWorkGroups`, `gl_GlobalInvocationID`, subgroup size assumptions.
- Descriptor bindings / push constants mapping to kernel arguments.
- Workgroup shared memory layout and lifetime.
- Synchronization semantics for barriers and subgroup operations used by ggml flash-attn.

### 4) Spec/lowering reuse
**Have:** tensor/layout/spec abstractions are mostly ISA-agnostic.

**Can reuse directly (high value):**
- `Spec.KernelSpec` shape.
- Tensor ops / numerics / layout-binding concepts (`Spec.TensorOps.*`, `Spec.Numerics.*`, `Spec.Lowering.*`).
- Proof obligation decomposition pattern (DRF, termination, structural safety, functional equivalence, tolerance).

**Need adaptation:** memory layout/binding from Vulkan descriptor+offset model (buffers, strides, scalar params/push constants) instead of PTX param/global layout conventions.

### 5) Proof artifacts / tooling
**Have:** `proofs/tools/verify.py` static checks and `lake` build over `Goal.lean` modules.

**Need:** parallel proof tree for SPIR-V kernels (or integrated under same proofs package with different namespace), plus a verifier script that checks the same forbidden-token/import hygiene and builds SPIR-V goal modules.

## ggml flash-attention (Vulkan) verification target decomposition

Reference shaders (from llama.cpp): `flash_attn*.comp`, `flash_attn_cm*.comp`, `flash_attn_split_k_reduce.comp` (exact variants depend on model/config).

Suggested decomposition:
1. **Mathematical spec (tensor level)**
   - Inputs: Q, K, V, mask (optional), scale, softcap/alibi/params as used by ggml variant.
   - Output: attention output (and optionally LSE/stats for split-K path).
   - Define reference semantics in `Spec` style (FP accumulation/tolerance policy explicit).

2. **Implementation model (shader level)**
   - Model one concrete variant first (smallest scalar/head-dim case, no split-K, no quantized K/V if possible).
   - Capture dispatch geometry and loop structure (tiles over KV, online softmax, accumulation, writeback).

3. **Safety/correctness obligations**
   - Structural/memory safety: in-bounds buffer/shared accesses for valid dispatch/layout.
   - Data-race freedom: shared-memory/barrier discipline across invocations in workgroup.
   - Termination: bounded loops over sequence tiles.
   - Functional correctness: shader result equals tensor spec (up to declared FP tolerance).

4. **Scale-up path**
   - Add split-K variant (`flash_attn_split_k_reduce`).
   - Add quantized K/V paths.
   - Add cooperative-matrix/subgroup variants (`cm1/cm2`) with architecture-specific assumptions.

## Proposed incremental plan

### Phase 0 — Reference capture (this folder)
- Snapshot relevant ggml shader sources and identify variants/parameters.
- Record exact ops/features used (barriers, subgroup ops, fp16/bf16, shared memory sizes).

### Phase 1 — Minimal SPIR-V subset formalization
- Define `SpirvSem` core: values/types, storage classes, instruction subset, workgroup execution.
- Define memory/barrier semantics only for features used by chosen flash-attn variant.
- Add a tiny litmus suite (load/store/barrier/control-flow) for semantics validation.

### Phase 2 — Frontend/import
- Build a translator from SPIR-V disassembly (or GLSL normalized form) into `SpirvSem` structured program.
- Pin toolchain versions (`spirv-tools`, `glslangValidator`) in a Podman script.

### Phase 3 — ggml flash-attn spec
- Write tensor-level spec for selected ggml flash-attention variant in Lean (or spec stub + lowering contract first).
- Document parameter/layout mapping (ggml tensor buffers -> bindings/push constants).

### Phase 4 — First proof target
- Prove a reduced configuration (fixed head dim / no mask / no split-K) end-to-end.
- Extend to general shapes and then to optimized variants.

## Risks / hard parts

- **SPIR-V memory model complexity** (decorations, coherent/non-coherent, availability/visibility) is easy to over-approximate.
- **Subgroup/cooperative-matrix ops** may require architecture-specific assumptions (Vulkan extensions / GPU model).
- **Floating-point nondeterminism** (FMA contraction, fast-math variants, rounding) must be handled via tolerance/assumption envelope.
- **Shader variant explosion** in ggml (many compile-time specializations) means proof reuse/parameterization is critical.

## Immediate next concrete step

Create a machine-readable inventory of ggml Vulkan flash-attention shader variants and the SPIR-V/GLSL features they use, then pick the smallest variant as the first formalization target.

## Complete model (extended Task B)

- `COMPLETE-MODEL.md`: end-to-end proof model for ggml Vulkan flash attention on this machine (Intel UHD 630 + NVIDIA RTX 3060), including scalar and cooperative-matrix (tensor-core via Vulkan coopmat) variants, state model, DRF/safety/termination/functional/tolerance obligations.
- `model/ggml_flash_attn_vulkan.lean`: Lean-shaped model scaffold (theorem/structure skeleton; not wired into lake build).
- `model/PROOF-OBLIGATIONS.md`: checklist of evidence/captures and proof obligations needed to discharge the model.
