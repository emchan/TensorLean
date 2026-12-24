# Complete model: ggml Vulkan flash attention correctness (this hardware)

This document extends Task B from investigation notes to a **complete proof model** for ggml Vulkan flash attention on the two GPUs present on this machine (Intel UHD 630 + NVIDIA RTX 3060). It is a model/specification package (what must be proved, under which assumptions, against which machine/state model). It does **not** claim a machine-checked Lean proof has been completed in this turn.

## 0. Scope and claim

### Target implementation (ggml / llama.cpp Vulkan backend)
- Source family: `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn*.comp` (+ shared includes/base/reduce shaders).
- Primary scalar shader: `flash_attn.comp` (snapshot: `spir-v/references/ggml__src__ggml-vulkan__vulkan-shaders__flash_attn.comp.txt`).
- Tensor-core/cooperative-matrix shaders (NVIDIA-capable path): `flash_attn_cm1.comp`, `flash_attn_cm2.comp` (snapshots in `spir-v/references/`).
- Multi-pass/split path: `flash_attn_split_k_reduce.comp`.
- Host selection logic reference: `spir-v/references/llama-vulkan-flash-attn-cpp-refs.txt` (from `ggml-vulkan.cpp`).

### Hardware targets (this machine)
From `spir-v/references/gpu-vulkan/host-gpu-probe.txt`:
- Intel UHD Graphics 630 (CoffeeLake GT2, `8086:3e98`, i915, `/dev/dri/renderD128`, Intel Vulkan ICD API `1.4.318`).
- NVIDIA GeForce RTX 3060 GA106 Lite Hash Rate (`10de:2504`, nvidia, `/dev/dri/renderD129`, NVIDIA Vulkan ICD API `1.4.357`, driver `620.73.04`, CC `8.6`).

### Correctness claim (to be proved per selected variant)
For every valid flash-attention dispatch `D` selected by ggml for a supported configuration on device `G in {Intel_UHD_630, RTX_3060}`:

1. **Structural safety**: no out-of-bounds/shared-memory OOB, no invalid SPIR-V/Vulkan memory access under the modeled interface.
2. **Synchronization/DRF**: no data race / no undefined visibility for shared-memory and buffer accesses under Vulkan memory model assumptions.
3. **Termination**: the shader invocation set terminates for all valid inputs.
4. **Functional correctness**: the produced output tensor equals the tensor-level flash-attention spec `SpecFA` (exact or tolerance-parameterized).
5. **Numerical conformance**: FP16/BF16/FP32/accumulator behavior is within an explicit tolerance/model (or exact under chosen FP model).

This is a *family-of-variants* claim: each emitted SPIR-V specialization/variant has its own program/model instance, all tied to the same tensor spec.

## 1. Hardware model (this system)

### 1.1 Common Vulkan execution model (both GPUs)
- A compute dispatch launches `Gx*Gy*Gz` workgroups.
- Each workgroup has local invocations (`gl_WorkGroupSize`), linearized by `LocalInvocationIndex`.
- Built-ins used by ggml flash-attn: `WorkgroupId`, `NumWorkgroups`, `LocalInvocationId/Index`, `WorkgroupSize`; subgroup built-ins when subgroup ops are enabled.
- Memory/storage classes: `StorageBuffer` (Q/K/V/M/O and aux buffers), `PushConstant` (params `p`), `Workgroup` (shared `tmpsh`, `tmpshv4`, `masksh`, `Qf`, `kvsh`, caches), `Private`/`Function`.
- Synchronization: workgroup barrier (`barrier()` / `OpControlBarrier` workgroup scope) orders shared-memory phases; subgroup ops provide subgroup-scope communication.

### 1.2 Intel UHD 630 device model (Gen9/CoffeeLake GT2, Vulkan)
Proof assumptions to pin at capture time (`vulkaninfo` on target driver):
- `subgroupSize` / subgroup size control/range (driver-reported; not assumed constant beyond queried value).
- FP16/storage support required by selected variant (`shaderFloat16`, `storageBuffer16BitAccess`, etc.).
- Subgroup ops required by selected scalar variant (`shuffle`, `vote`, clustered ops if MMQ path used).
- Max compute workgroup size/invocations/shared memory; ggml selects scalar tuning params (`wg_size/subgroups/br/bc/...`) to fit.
- No cooperative-matrix/tensor-core assumption required for the Intel-selected scalar path.

Model instance `HW_IntelUHD630`:
```text
HW_IntelUHD630 = {
  gpu: Intel UHD 630 8086:3e98,
  api: Vulkan ICD 1.4.318 (manifest),
  driver: i915/ANV (host probe),
  caps: CapabilitiesFromVulkanInfo(...),
  subgroup_model: VulkanSubgroup(capabilities.subgroup*),
  fp_model: VulkanFP16_FP32(capabilities.shaderFloat16,...),
  shared_mem_limit: limits.maxComputeSharedMemorySize,
  workgroup_limits: limits.maxComputeWorkGroup*
}
```

### 1.3 NVIDIA RTX 3060 device model (GA106, Vulkan)
Proof assumptions to pin at capture time:
- Subgroup size (typically 32 on NVIDIA) queried from Vulkan; proof uses queried value/constraints.
- FP16/INT8/dot-product/subgroup/cooperative-matrix feature set as required by selected variant.
- Cooperative matrix / `VK_KHR_cooperative_matrix` / `VK_NV_cooperative_matrix2` availability only for cm1/cm2 model instances.
- Higher shared memory/workgroup limits may allow different ggml tuning; model is parameterized by selected params.

Model instance `HW_RTX3060`:
```text
HW_RTX3060 = {
  gpu: NVIDIA RTX 3060 10de:2504 GA106,
  api: Vulkan ICD 1.4.357 (manifest),
  driver: nvidia 620.73.04, CC 8.6,
  caps: CapabilitiesFromVulkanInfo(...),
  subgroup_model: VulkanSubgroup(capabilities.subgroup*),   # usually warp-like 32
  tensor_core_model: CoopMatModel(...) only if cm1/cm2 selected,
  fp_model: VulkanFP16_BF16_FP32(capabilities.*),
  shared_mem_limit: limits.maxComputeSharedMemorySize,
  workgroup_limits: limits.maxComputeWorkGroup*
}
```

### 1.4 Tensor-core / cooperative-matrix model (NVIDIA path; optional but modeled)
Tensor cores are modeled **only** through Vulkan/SPIR-V cooperative-matrix semantics (not CUDA WMMA/PTX mma intrinsics), because ggml uses Vulkan shaders:

- `flash_attn_cm1.comp`: uses `#extension GL_KHR_cooperative_matrix : enable` (+ memory scope semantics, subgroup ballot/vote, etc.).
- `flash_attn_cm2.comp`: uses `#extension GL_KHR_cooperative_matrix : enable` and `#extension GL_NV_cooperative_matrix2 : enable` (and optional decode-vector extension).

`CoopMatModel` (semantic interface):
```text
CoopMatShape = (M,N,K,use)
CoopMatElemType in {f16,bf16,f32,i8/u8 packed forms as used}
CoopMatAccType in {f16,f32}

Op: coopMatLoad/store/mulAdd/convert/reduce/length
Semantics:
  coopMatMulAdd(A,B,C) = MatrixMultiply(A,B) + C over declared shape, with
  - implementation-defined lane mapping abstracted away (opaque distribution)
  - visible effects only through cooperative-matrix ops and memory ops
  - numeric behavior parameterized by FloatModel (rounding/fma/accum type)

Proof rule:
  Do NOT reason about physical tensor-core lanes. Reason only by the SPIR-V cooperative-matrix spec-level result relation and memory/barrier rules.
```

This makes the NVIDIA tensor-core path *modeled* without depending on proprietary microarchitecture.

## 2. Vulkan -> SPIR-V execution model (formalized subset)

### 2.1 State
```text
State = {
  globals:    BufId -> Array Byte/Word (storage buffers, descriptor-bound)
  shared:     WorkgroupId -> SharedId -> Value
  regs:       InvocationId -> Var -> Value
  pc:         InvocationId -> ProgramPoint
  ctrl:       masks/stacks for structured control flow
  barriers:   workgroup barrier protocol state
}
```

### 2.2 Dispatch
```text
Dispatch(pipeline, gx,gy,gz, descSets, pushConsts) =
  spawn workgroups (0<=x<gx,0<=y<gy,0<=z<gz)
  each workgroup spawns LocalSize invocations
  bind StorageBuffer/PushConstant interface variables from descSets/pushConsts
```

### 2.3 Instruction semantics (subset needed by ggml flash-attn)
Scalar path (`flash_attn.comp`) minimum:
- integer/float arithmetic, comparisons, conversions (`f16/f32/i32/u32`, fma/mul/add/max)
- vector pack/unpack/extract/construct (vec4/f16vec4)
- memory: `OpLoad/OpStore` on `StorageBuffer` and `Workgroup`
- control flow: structured branches/loops/switch-like expansion
- `OpControlBarrier` (workgroup execution+memory)
- subgroup ops actually emitted: `shuffle/xor`, vote/all/any, clustered reductions (when MMQ path active)

CM paths (`cm1/cm2`) extension:
- cooperative-matrix load/store/muladd and scope/memory semantics
- optional subgroup ballot / NV cooperative-matrix2 ops / decode-vector ops

### 2.4 Memory model / DRF obligations
A proof must discharge:
- **Shared-memory phase safety**: for every shared address, conflicting accesses across invocations are separated by a workgroup barrier or proven disjoint.
- **Buffer aliasing assumption**: descriptor bindings are disjoint unless explicitly aliased by model (ggml aliases `Q`/`QV4` same binding as typed views; this is a typed alias, not conflicting writes).
- **Read-only buffers**: K/V/M/Q bindings marked readonly are never written.
- **Output ownership**: writes to O (and split-k accum buffers) are disjoint by index function or synchronized.

## 3. ggml flash-attention source-to-model mapping

### 3.1 Common tensor-level spec (`SpecFA`)

Inputs (logical): `Q, K, V, M? , sinks?`, params (`N, KV, scale, max_bias/logit_softcap, strides, head/group ids, mask type, etc.`).
Output: `O` (and optionally split-k partial `O_part`, `L_part` / `S_part`).

Reference math (causal/masked attention, per query row/head):
```text
for query position i:
  m_0 = -inf; l_0 = 0; O_0 = 0
  for key position j:
    s_ij = scale * dot(Q_i, K_j) + mask_bias(i,j) + sink/logit terms (variant-specific)
    m_t = max(m_{t-1}, s_ij)
    alpha = exp(m_{t-1}-m_t)          (or exp2 in USE_EXP2 mode; model parameter)
    l_t = alpha*l_{t-1} + exp(s_ij-m_t)
    O_t = alpha*O_{t-1} + exp(s_ij-m_t) * V_j
  O_i = O_t / l_t
```

The shader computes this by tiled/online-softmax blocks; proof shows equivalence to `SpecFA` under FP/tolerance model.

### 3.2 Interface mapping (scalar `flash_attn.comp`)

| ggml/Vulkan interface | Shader symbol | SPIR-V/Vulkan model object |
|---|---|---|
| Q buffer binding 0 (readonly) | `data_q[]`, `data_qv4[]` | `StorageBuffer` descriptor (set,binding) = (0,0), typed views |
| K buffer binding 1 (readonly) | `data_k[]`, `data_kv4[]` | `StorageBuffer` (0,1), f16/f16vec4 views |
| V buffer binding 2 (readonly) | `data_v[]`, `data_vv4[]` | `StorageBuffer` (0,2) |
| M buffer binding 3 (readonly, optional) | `data_m[]` | `StorageBuffer` (0,3) |
| O buffer binding (from base/include) | `data_o*` / `data_ov4*` | `StorageBuffer` output binding(s) (pin from base variant) |
| Push constants block | `p.*` (`nb01, scale, k_num, ...`) | `PushConstant` block |
| Workgroup shared memory | `tmpsh`, `tmpshv4`, `masksh`, `Qf`, `kvsh`, MMQ caches, occupancy limiter | `Workgroup` storage |

### 3.3 Program phases (scalar `flash_attn.comp` model)

`Init`:
- initialize indices (`init_indices()`), compute `tid`, row/col/d splits.
- optional occupancy limiter shared-memory write/read + `barrier()` (debug/occupancy hack; modeled as no-op on logical state when disabled).

`LoadQ` (all invocations in workgroup):
- each invocation loads selected Q elements, scales (`p.scale` or `p.scale*LOG2E`), stores to shared `Qf` (or MMQ packed form).
- `barrier()` establishes visibility before use.

`InitAcc`:
- per-thread registers: `Of[r][d]=0`, `Lf[r]=0`, `Mf[r]=-inf/2`, slope for ALiBi.

`KVLoop` (main flash-attn loop over KV tiles, in full shader body):
- stage/load K/V tile (+ optional mask/dequant/MMQ decode) into shared/registers.
- compute dot products `S = Q*K^T * scale + mask/bias/softcap`.
- online softmax update (`Mf/Lf/Of`), using subgroup/shared reductions.
- barrier/synchronization between tile phases as required.

`Writeback`:
- normalize by `Lf` and write `O` (or split-k partial accumulators) to global storage.

This phase decomposition is the proof skeleton: invariants are attached per phase.

### 3.4 Binding/layout contract (must be instantiated per variant)
```text
LayoutFA = {
  Q:  base + q_offset + logical_index_q(iq, head, d) * elem
  K:  base + k_offset + logical_index_k(kv, kv_head, d) * elem
  V:  base + v_offset + logical_index_v(kv, kv_head, d) * elem
  M:  optional mask layout
  O:  output layout (or split-k partial layout)
  strides/nb*: from push constants p
  aliasing: only declared typed aliases of same binding; no cross-binding overlap
}
```

### 3.5 Variant-specific model instantiations

#### A. Scalar (Intel UHD 630 primary candidate; also portable NVIDIA fallback)
- Program: `flash_attn.comp` (non-CM).
- Features: compute workgroup, shared memory, barriers, subgroup shuffle/vote (if selected), FP16 storage/optional FP16 arithmetic.
- No cooperative-matrix ops.
- Tuning params (`Br,Bc,HSK,HSV,D_split,row_split,WorkGroupSize,SubGroupSize,...`) are symbolic constants in model instance.

#### B. Cooperative-matrix cm1 (NVIDIA tensor-core candidate)
- Program: `flash_attn_cm1.comp`.
- Adds KHR cooperative-matrix model ops + subgroup ballot/vote/memory-scope semantics.
- Uses tensor-core-like matrix multiply-accumulate via `coopMatMulAdd` abstraction.
- Proof reuses SpecFA and memory/layout/DRF framework; replaces scalar dot-product core with CoopMat core lemma.

#### C. Cooperative-matrix cm2 / NV cooperative-matrix2 (NVIDIA tensor-core candidate)
- Program: `flash_attn_cm2.comp`.
- Adds NV cooperative-matrix2 (and possibly decode-vector) semantics.
- May include BF16 path and different decode/gather behavior.
- Same SpecFA target; separate numeric/feature assumptions.

#### D. Split-K reduce
- Program: `flash_attn_split_k_reduce.comp` (+ main pass producing partials).
- Model as two-kernel composition:
  - `P1`: partial attention + L/M accumulators per split
  - `P2`: reduction combine (log-sum-exp consistent merge)
  - `P = P2 ∘ P1` refines `SpecFA`.

## 4. Correctness obligations (proof checklist)

For each concrete selected instance `(G, V, Cfg, SPV)` where `G` is GPU, `V` variant, `Cfg` specialization/params, `SPV` emitted SPIR-V:

1. **Well-formed interface**
   - descriptor bindings match shader/layout contract.
   - push constants satisfy preconditions (`N,KV,strides,heads,...`).
   - workgroup size/specialization constants valid for `G`.

2. **Index safety**
   - all global/shared loads/stores in-bounds.

3. **Barrier/DRF**
   - shared-memory accesses race-free.
   - no conflicting output writes.

4. **Termination**
   - all loops bounded by tile/row/col/d constants or runtime bounds validated by precondition.

5. **Functional equivalence**
   - `Interp(SPV, init_state(G,Cfg,input)))` produces output `O` such that `EqTol(SpecFA(input), O)`.

6. **Numeric envelope**
   - define `EqTol` from selected mode: FP32 exact-model/tolerance, FP16 accumulation tolerance, BF16 tolerance, exp/exp2 approximation policy.

7. **Variant composition (split-k)**
   - prove combine law for partial softmax states.

### 4.1 Mapping to concrete Lean artifacts

Each checklist item above, tied to the definition/theorem that carries it in
`spir-v/lean/SpirvFA/` (status as of 2026-12-22):

| # | obligation | Lean artifact | status |
|---|---|---|---|
| 1 | well-formed interface | `Contract.interface` / `interface_bindings_unique` / `pushConstant_fits_in_128` / `specConstantIds`; derived facts in `Emitted`; decoder checks in `SpirvParse` (`header_magic`, `scalar_caps_exact`, `scalar_entry_is_compute_main`) | **proved** |
| 2 | index safety | `IndexSafety.q_load_coords_in_range`; assembled as `Tolerance.intel_indexSafety` | **proved** (Intel) |
| 3 | barrier / DRF | *no Lean artifact* - `OpControlBarrier` is a no-op in the data model (see `ASSUMPTIONS.md` §4) | **open** |
| 4 | termination | fuel-bounded `Semantics.exec` / `Lanes.execLanes`; completion `Semantics.whole_module_{degenerate,push_seeded,tile_fixture,buffer_fixture}_done`, `Lanes.whole_module_8lane_done` | **proved** (completion, not functional) |
| 5 | functional equivalence | `Obligations.functional`, assembled by `Tolerance.functional_of_emitted` from `Functional.RunModel_eq_SpecFA` (**proved core**) + `Obligations.emittedImplementsModel` | **core proved, importer open** |
| 6 | numeric envelope | `Tolerance.EqTol` (+`.refl`/`.symm`/`.mono`); `Obligations.tolerance` | **structural laws proved, envelope open** (`tolerance`/`RunFP` opaque) |
| 7 | variant composition (split-k) | - | **open** (split-k not selected) |
| - | dispatch coverage | `Dispatch.wgX_covers_all_row_tiles`; assembled as `Tolerance.intel_dispatchCoverage` | **proved** (Intel) |

Supporting per-instance facts: `Instances.intel_matches_frozen_constants`,
`Instances.nvidia_matches_frozen_constants`, and the spec-constant partition in
`Contract`. Whole-module runs additionally depend on the memory-model assumptions in
`ASSUMPTIONS.md` §3.

## 5. Hardware-specific proof instantiation plan (this machine)

### Intel UHD 630 (primary provable target)
- Select scalar `flash_attn.comp` variant actually chosen by ggml on Intel (record config).
- Capture `vulkaninfo` features/limits/subgroup properties.
- Prove against scalar model (no CoopMat).
- Assumptions: Vulkan memory model, supported subgroup ops, FP16 storage behavior per driver caps.

### NVIDIA RTX 3060 (primary + tensor-core targets)
- Capture selected variant(s): scalar fallback and/or `cm1/cm2` depending on features.
- For `cm1/cm2`, instantiate `CoopMatModel` with queried cooperative-matrix properties and extension support.
- Prove same `SpecFA` with CoopMat core lemma and NVIDIA capability assumptions.

### Cross-GPU theorem
```text
Theorem ggml_flash_attn_vulkan_correct_on_this_machine:
  forall cfg in SupportedConfigs(IntelUHD630) ∪ SupportedConfigs(RTX3060),
    let (G,V,SPV) = SelectAndCompile(cfg) in
    Safe(G,V,SPV,cfg) /\ Terminates(...) /\ EqTol(SpecFA(cfg,input), Run(G,V,SPV,cfg,input))
```

## 6. Evidence/artifacts required to close the proof (blocking)

Not all are present in this workspace snapshot; these are required to make the model proof-complete:
- `vulkaninfo --json` for both GPUs (features/limits/subgroup/coopmat).
- exact ggml-selected flash-attn variant + specialization constants/push constants for representative configs on both GPUs.
- emitted SPIR-V binaries + `spirv-dis` for those variants.
- full shader source bodies/includes used for that build (not only 220-line snapshots).
- ggml dispatch parameter trace (bindings, strides, workgroup counts).

## 7. What is modeled now vs. what remains

Modeled in this folder (complete model/spec level):
- hardware instances for Intel UHD 630 and NVIDIA RTX 3060 (this machine)
- Vulkan->SPIR-V execution/memory/barrier model subset
- ggml flash-attn interface/layout/phase model
- scalar and cooperative-matrix (tensor-core via Vulkan coopmat) variant model interfaces
- DRF/safety/termination/functional/tolerance proof obligations
- split-k composition model

Not yet completed:
- machine-checked Lean semantics/proofs for the modeled SPIR-V subset
- imported/disassembled concrete SPIR-V program instances for this machine's selected variants
- actual `vulkaninfo` JSON captures in this environment (script present; no produced output here)
