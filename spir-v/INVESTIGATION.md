# Adapting TensorLean to prove ggml flash-attention (SPIR-V) correctness

## 1) Existing TensorLean infrastructure (what we can reuse)

### Spec layer (ISA-agnostic, reusable)
- `Spec.KernelSpec` (`lean/Spec/SpecDefinition.lean`) is already the right abstraction:
  - `Pre : State -> In -> Prop`
  - `f_machine : State -> In -> State` (for in-place/stateful kernels)
  - `f_math : State -> In -> Out`
  - optional `Layout`
- Tensor ops / numerics / lowering are reusable for a SPIR-V kernel proof:
  - `Spec.TensorOps.*` (tensor algebra/indexing/reduction/etc.)
  - `Spec.Numerics.*` (float formats/rounding/tolerance primitives)
  - `Spec.Lowering.*` (layout/binding concepts)

### PTX-specific layer (must be mirrored for SPIR-V)
- Concrete semantics: `lean/PtxSem/Semantics/*` (types, memory, barriers, MMA/TMA/WGMMA, thread/CTA/grid steps, structured stepping).
- Frontend: `lean/Frontend/*` parses PTX text and translates to structured program form.
- Proof package/checker: `proofs/` contains per-instance proof modules and `proofs/tools/verify.py` enforces proof-boundary hygiene + builds goal modules.

### Proof shape to preserve
Per kernel instance (from proofs README/layout): `Goal.lean`, `DataRaceFree.lean`, `Termination.lean`, `Structural.lean`/`Concrete.lean`, `Functional.lean`, `Tolerance.lean` (plus bug disproofs where relevant).

This decomposition is a good fit for Vulkan compute shaders too.

## 2) ggml flash-attention in SPIR-V (target surface)

`llama.cpp` ggml Vulkan backend includes flash-attention compute shaders in:
- `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp`
- `flash_attn_cm1.comp`, `flash_attn_cm2.comp` (cooperative-matrix variants)
- `flash_attn_split_k_reduce.comp`
- related generated/templated shader pieces (`flash_attn_base.comp` etc., depending on version)

The shaders are GLSL compute sources compiled to SPIR-V and dispatched by `ggml-vulkan.cpp`.
A correctness proof should target a **specific compiled variant + dispatch configuration + feature assumptions** (not "all ggml flash-attn" at once).

## 3) What "correct" should mean (TensorLean-style)

For a chosen ggml flash-attention SPIR-V variant/config:

1. **Structural safety / memory safety**
   - All buffer/shared-memory accesses are in bounds under `Pre` and declared layout/dispatch constraints.
2. **Data-race freedom**
   - No conflicting non-atomic accesses without required happens-before ordering (workgroup barrier / memory barrier semantics) under Vulkan/SPIR-V memory model assumptions.
3. **Termination**
   - All loops terminate for valid inputs (bounded by sequence/tile/workgroup parameters).
4. **Functional correctness**
   - Output tensor (and split-K intermediates/reduction result, if applicable) matches tensor-level attention spec.
5. **Floating-point tolerance**
   - Any FP divergence (FMA contraction, rounding, approx ops, accumulation order) is captured by an explicit tolerance/assumption bound, as TensorLean does for PTX kernels.

## 4) Main adaptation work

### A. New semantics crate (SPIR-V/Vulkan compute subset)
Create a Lean namespace parallel to `PtxSem`, e.g. `SpirvSem`:

- `SpirvSem.Semantics.Types`:
  - scalar/vector/matrix/value model, bool/int/float widths, pointers/storage classes.
- `SpirvSem.Semantics.Memory`:
  - StorageBuffer/Uniform/PushConstant/Workgroup memory regions.
  - alignment/size/layout rules needed by ggml tensors.
- `SpirvSem.Semantics.Instr` / `Syntax`:
  - minimal instruction subset used by target shader (arith, compare, select, load/store, control flow, barriers, subgroup ops if present).
- `SpirvSem.Semantics.Step`:
  - invocation-local step semantics.
- `SpirvSem.Semantics.WorkgroupStep` / `DispatchStep`:
  - workgroup scheduling, barrier synchronization, shared memory visibility.
- `SpirvSem.Semantics.Structured.*`:
  - structured control-flow form (reuse TensorLean's structured-proof style where possible).

Important: model **Vulkan environment assumptions** explicitly (subgroup size, supported extensions, fp16/bf16 behavior, no relaxed float modes unless proven/assumed).

### B. Frontend/import pipeline
TensorLean currently ingests PTX text. For SPIR-V, use a two-stage pipeline:

1. **External normalize/disassemble (Podman, pinned tools)**
   - `glslangValidator` to compile GLSL->SPIR-V for selected ggml shader variant(s) with fixed macros/defines.
   - `spirv-dis` (SPIR-V Tools) to produce stable textual SPIR-V.
   - optionally `spirv-cross` for debugging readability (not proof source of truth).
2. **Lean/Python importer**
   - parse required SPIR-V subset into `SpirvSem` program.
   - preserve binding/decoration metadata (descriptor set/binding, push constants, workgroup size, array strides).

This keeps the trusted frontend small and auditable.

### C. ggml parameter/layout binding layer
Add a Vulkan/ggml-specific lowering layer (conceptually like `Spec.Lowering` bindings):

- Map ggml tensor arguments (Q/K/V/O, mask, scales, KV cache metadata, strides, shapes) to:
  - descriptor buffer bindings
  - push constants/scalars
  - workgroup shared-memory allocations
- Encode ggml memory layout conventions (row/contiguous strides, block quantization layouts for quantized K/V variants).

### D. Spec for ggml flash attention
Create a dedicated spec module (e.g. under `specs/` in a future change) for the selected ggml variant:

- Inputs: `Q, K, V, mask?, scale, softcap?, alibi/slopes?, sinks?` (only those used by target variant).
- Output: `O` (and LSE/partials for split-K path).
- Reference math: standard flash-attention online-softmax definition with explicit dtype/accumulator policy matching ggml variant.

Start with a narrow variant:
- non-split-K
- no KV quantization
- fixed/small supported head dim
- no optional mask features unless required

### E. Proof harness
Mirror `proofs/` structure for SPIR-V targets, e.g.:

- `proofs/SPIRV/ggml_flash_attn/<variant>/Goal.lean`
- `.../DataRaceFree.lean`
- `.../Termination.lean`
- `.../Structural.lean`
- `.../Functional.lean`
- `.../Tolerance.lean`

Add a verifier script (or extend pattern) that:
- rejects forbidden imports/tokens (`sorry`, `admit`, SMT trust, etc.)
- checks imports/`include_str` resolution
- builds selected SPIR-V goal modules via `lake`

## 5) Suggested implementation phases (practical)

### Phase 0 (inventory) — do now
- Collect ggml flash-attn shader variants and feature matrix (barriers, shared mem, subgroup ops, fp16/bf16, split-k, quantized paths).
- Pick first target: simplest `flash_attn.comp` specialization (scalar path, no cm, no split-k, no quantization).

### Phase 1 (minimal semantics)
- Formalize SPIR-V subset needed by chosen shader only.
- Add small litmus proofs/tests (control flow, buffer load/store, workgroup barrier).

### Phase 2 (import/tooling)
- Podman script to compile/disassemble fixed shader variant to SPIR-V text.
- Deterministic importer into Lean AST/structured program.

### Phase 3 (spec + bindings)
- Write ggml flash-attn tensor spec and Vulkan binding/layout contract for the chosen variant.

### Phase 4 (end-to-end proof)
- Prove structural safety, DRF, termination, functional correctness, tolerance for one concrete config.
- Generalize over shapes/params, then expand to split-k/cm/quantized variants.

## 6) Key risks / decisions to make explicit

- **Memory model soundness**: Vulkan memory model is subtle; scope must be explicit (no aliases beyond modeled bindings, coherence assumptions documented).
- **Subgroup/cooperative matrix**: cm variants require extension-specific semantics and possibly hardware-model assumptions.
- **Floating-point behavior**: define exact FP model/tolerance envelope (FMA, denorms, rounding mode, vectorized fp16/bf16 behavior).
- **Variant explosion**: ggml uses compile-time specialization; proof strategy should parameterize by a small normalized IR + shared lemmas.
- **Trusted base**: shader compiler (glslang), SPIR-V tools, and importer are trusted unless separately verified; keep them pinned and minimal.

## 7) Concrete deliverables to create next in `spir-v/`

- `references/` snapshot of selected ggml shader sources + generated SPIR-V disassembly (from Podman script).
- `feature-matrix.md` listing required SPIR-V ops/capabilities per shader variant.
- `spec-sketch.md` with proposed `KernelSpec` signature and ggml binding mapping for first target variant.
- `lean/` (later) prototype `SpirvSem` subset and importer outputs for one shader.
