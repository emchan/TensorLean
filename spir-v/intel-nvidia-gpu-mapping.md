# Intel + NVIDIA GPUs on this system: Vulkan -> SPIR-V mapping for ggml flash attention

This document is scoped to the two GPUs present on this machine (host-probed) and how ggml's Vulkan flash-attention shaders map onto them via the **public Vulkan spec / SPIR-V environment**.

## 1) System GPUs (evidence)

Host probe artifact: `spir-v/references/gpu-vulkan/host-gpu-probe.txt`

- **Intel Corporation CoffeeLake-S GT2 [UHD Graphics 630]** (rev 02)
  - PCI: `0000:00:02.0` (`8086:3e98`)
  - DRM nodes: `/dev/dri/card0`, `/dev/dri/renderD128`
  - Kernel driver: `i915` (from `lspci` in probe)
  - Vulkan ICD manifest present: `/usr/share/vulkan/icd.d/intel_icd.json` (`libvulkan_intel.so`, API version `1.4.318`)

- **NVIDIA Corporation GA106 [GeForce RTX 3060 Lite Hash Rate]** (rev a1)
  - PCI: `0000:01:00.0` (`10de:2504`, ZOTAC)
  - DRM nodes: `/dev/dri/card1`, `/dev/dri/renderD129`
  - Kernel driver: `nvidia`
  - NVIDIA runtime (host): `nvidia-smi` reports `NVIDIA GeForce RTX 3060`, driver `620.73.04`, compute capability `8.6`, 12GB
  - Vulkan ICD manifest present: `/usr/share/vulkan/icd.d/nvidia_icd.json` (`libGLX_nvidia.so.0`, API version `1.4.357`)

Notes:
- A containerized `vulkaninfo` probe was attempted (`spir-v/collect_gpu_vulkan_info_in_podman.sh`) but did not produce `vulkaninfo` output in this environment; the host probe still captured GPU identity + ICD manifests.
- For a proof-grade target, re-run device capability capture (`vulkaninfo --json` / `vulkaninfo --html`) on the target driver and record exact device/driver versions and supported features/limits.

## 2) Public Vulkan spec anchors used for this mapping

- Vulkan shader interfaces/resource binding: https://docs.vulkan.org/spec/latest/chapters/interfaces.html
- Dispatch/workgroup execution: https://docs.vulkan.org/spec/latest/chapters/dispatch.html
- Shader modules / SPIR-V interface to Vulkan: https://docs.vulkan.org/spec/latest/chapters/shaders.html
- Vulkan SPIR-V environment (valid SPIR-V, capabilities, built-ins, memory model constraints): https://docs.vulkan.org/spec/latest/appendices/spirvenv.html
- Memory model/synchronization semantics: https://docs.vulkan.org/spec/latest/appendices/memorymodel.html , https://docs.vulkan.org/spec/latest/chapters/synchronization.html

These specs define how Vulkan API objects/commands map to SPIR-V modules and execution semantics.

## 3) ggml flash-attention Vulkan shader path (what maps to SPIR-V)

From `llama.cpp` `ggml/src/ggml-vulkan/vulkan-shaders/` (snapshotted in `spir-v/references/`):

- Main variants: `flash_attn.comp`, `flash_attn_cm1.comp`, `flash_attn_cm2.comp`, `flash_attn_split_k_reduce.comp`, decode/prefill/mask/kv-copy/sparse variants.
- Shared/base logic: `flash_attn_base.glsl`, dequant/quant helpers, MMQ helpers.

For the first formal target (`flash_attn.comp`, scalar path), the relevant mapping is:

### 3.1 Vulkan API -> SPIR-V entrypoint/dispatch

| ggml/Vulkan runtime action | Vulkan spec concept | SPIR-V result |
|---|---|---|
| Compile GLSL shader variant with macros/specialization | `VkShaderModule` / shader stage creation (compute) | SPIR-V module with `OpCapability Shader` etc., `OpEntryPoint GLCompute %main` |
| Bind compute pipeline + descriptors + push constants | Bound pipeline/descriptor state for compute dispatch | SPIR-V variables decorated with `DescriptorSet`/`Binding` and `PushConstant` are the visible interface |
| `vkCmdDispatch(gx,gy,gz)` | Dispatching commands chapter | Launches `gx*gy*gz` workgroups; each workgroup executes local invocations per workgroup size |

### 3.2 Vulkan resource interface -> SPIR-V declarations

`flash_attn.comp` (snapshot) shows:

```glsl
layout (binding = 0) readonly buffer Q {float data_q[];};
layout (binding = 0) readonly buffer QV4 {vec4 data_qv4[];};
layout (binding = 1) readonly buffer K {float16_t data_k[];};
layout (binding = 1) readonly buffer KV4 {f16vec4 data_kv4[];};
layout (binding = 2) readonly buffer V {float16_t data_v[];};
layout (binding = 2) readonly buffer VV4 {f16vec4 data_vv4[];};
layout (binding = 3) readonly buffer M {float16_t data_m[];};
```

Vulkan/SPIR-V mapping:
- Each `layout(binding = N) buffer` becomes a **storage buffer** descriptor resource (Vulkan descriptor set binding) and a SPIR-V variable in `StorageBuffer` storage class, with `DescriptorSet` and `Binding` decorations.
- `readonly` maps to non-writable access in SPIR-V/Vulkan interface rules (and affects validation/aliasing assumptions).
- `p.*` fields used throughout the shader come from a push-constant block (included/base definitions) -> SPIR-V `PushConstant` storage class block.
- Output buffers (`data_o*`/`data_ov4`) are also storage buffer descriptor bindings (defined in included/base files) and must be modeled explicitly.

### 3.3 Workgroup/subgroup execution model -> SPIR-V built-ins

| GLSL built-in / feature | SPIR-V BuiltIn / capability | Vulkan meaning | Flash-attn role |
|---|---|---|---|
| `gl_WorkGroupID` | `WorkgroupId` | workgroup index in dispatch grid | selects tile/head/block assignment |
| `gl_NumWorkGroups` | `NumWorkgroups` | dispatch dimensions | bounds/indexing logic |
| `gl_LocalInvocationIndex` | `LocalInvocationIndex` | linear local invocation index | thread identity (`tid`) |
| `gl_WorkGroupSize` | `WorkgroupSize` / execution mode local size | workgroup shape/size | strides, reductions, staging loops |
| `gl_SubgroupInvocationID/ID/Size` | subgroup built-ins + subgroup capabilities | subgroup lane/wave/warp partition | subgroup reductions/shuffles |
| `shared` variables | `Workgroup` storage class | workgroup-visible shared memory | `tmpsh`, `tmpshv4`, `masksh`, `Qf`, `kvsh`, caches |
| `barrier()` | `OpControlBarrier` (+ memory scope/semantics) | workgroup execution+memory barrier | phase separation for shared-memory staging/reduction |
| `subgroupShuffleXor`, `subgroupAll`, `subgroupClustered*` | `OpGroupNonUniform*` instructions | subgroup-scope communication | QK softmax reductions, dot-product helpers |

### 3.4 Scalar/tiling/softmax structure -> proof obligations

From `flash_attn.comp` structure:
- Q block staged into shared/register cache (`Qf`, optional `Q_reg`), with `barrier()` synchronization.
- KV loop over blocks (`j` over `start_j..end_j`): load/dequant K/V tiles, compute QK scores, optional mask/bias/softcap, online softmax (`Mf/Lf`), accumulate output (`Of`).
- Cross-thread reductions use subgroup ops and/or shared-memory (`tmpsh/tmpshv4`) + barriers.
- Split-K path (`p.k_num > 1`) writes partial outputs + L/M metadata for later reduce pass (`flash_attn_split_k_reduce.comp`).

This maps to TensorLean proof obligations:
- **Structural safety**: all storage/shared index expressions in-bounds under preconditions/layout contract.
- **DRF**: every shared-memory read sees a synchronized write (or no conflict) under Vulkan memory model; no conflicting storage-buffer writes.
- **Termination**: bounded loops over tiles/rows/cols/dims.
- **Functional correctness**: final `O` (or split-K partials + reduce result) matches tensor-spec attention.
- **Tolerance**: FP16/FP32 accumulation, FMA/order, subgroup-reduction order, and approx/exp2 paths accounted for.

## 4) GPU-specific mapping implications (this machine)

### 4.1 Intel UHD Graphics 630 (CoffeeLake GT2, i915 / ANV ICD present)

Implications for a proof target:
- **Execution model**: standard Vulkan compute workgroups/subgroups; subgroup size and behavior are implementation-defined within Vulkan rules and must be queried from the actual device.
- **Likely constraints to pin** (must confirm via `vulkaninfo` on target driver):
  - subgroup size / min/maxSubgroupSize and whether full subgroups are required in practice for selected variant
  - support for `shaderFloat16`, `shaderInt16`, `storageBuffer16BitAccess` (needed by `float16_t`/`f16vec4` paths)
  - subgroup operations support used by selected variant (`shuffle`, `vote`, clustered ops for MMQ)
  - max workgroup size/invocations/shared memory size (ggml picks variants based on limits)
- **Flash-attn variant selection risk**: Intel iGPU may fall back to different specialization/variant than NVIDIA (or disable some subgroup/FP16 paths). The proof must target the exact emitted SPIR-V variant for Intel, not just the source template.

### 4.2 NVIDIA GeForce RTX 3060 (GA106, proprietary NVIDIA ICD present)

Implications for a proof target:
- **Execution model**: Vulkan compute maps to NVIDIA GPU warps/SMs; SPIR-V subgroup is the portable abstraction (warp-sized behavior on NVIDIA, but proof should use Vulkan/SPIR-V semantics, not CUDA PTX semantics).
- **Likely strengths/assumptions to pin** (confirm via `vulkaninfo`):
  - robust FP16/storage/subgroup support for scalar and possibly cooperative-matrix-related variants
  - subgroup size typically 32 on NVIDIA, but still query and treat as device property/assumption
  - higher workgroup/shared-memory limits than Intel iGPU, enabling different ggml tile specializations
- **Variant-specific caution**: `flash_attn_cm1/cm2.comp` (coopmat paths) and MMQ paths may be selected/preferred on NVIDIA depending on features; first proof should avoid these unless explicitly targeting NVIDIA+extension-specific semantics.

## 5) Cross-GPU proof strategy (Intel + NVIDIA)

To "determine how ggml flash attention maps down to these GPUs" in a provable way:

1. **Capture per-GPU Vulkan facts** (driver/device ID, Vulkan API version, limits, features, subgroup properties).
2. **Capture per-GPU selected ggml shader variant** for the same attention config (or record config differences).
3. **Compile to SPIR-V and disassemble** (`glslangValidator` + `spirv-dis`) for each selected variant.
4. **Map Vulkan interface -> SPIR-V** (bindings, push constants, workgroup size/specialization constants) into a formal layout/binding contract.
5. **Prove against a common tensor spec** but with device/variant-specific execution assumptions:
   - same mathematical attention spec (`Spec` layer)
   - possibly different SPIR-V programs / tile parameters / FP tolerance envelopes per GPU

This yields a defensible statement like: "ggml flash-attention Vulkan shader variant V_intel (SPIR-V S1) and variant V_nvidia (SPIR-V S2) both satisfy attention spec A under Vulkan/SPIR-V semantics and device assumptions D_intel/D_nvidia respectively."

## 6) Immediate next evidence to collect (blocking precision)

- `vulkaninfo --json` output for Intel UHD 630 and NVIDIA RTX 3060 on this machine (device properties, features, subgroup properties, storage/shared-memory limits).
- The exact ggml dispatch parameters and specialization defines used by `llama.cpp` for a chosen flash-attention case on each GPU.
- SPIR-V disassembly for the exact chosen variant(s) (one Intel-selected, one NVIDIA-selected).
