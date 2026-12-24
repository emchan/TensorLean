# Vulkan -> SPIR-V mapping (for ggml flash-attention compute shaders)

This note maps the **Vulkan compute execution model** (public Vulkan spec) to the **SPIR-V** constructs used/expected by `ggml` Vulkan flash-attention shaders (`flash_attn*.comp`).

Primary public spec references (Vulkan docs):
- Shader interfaces / resource interface: https://docs.vulkan.org/spec/latest/chapters/interfaces.html
- Dispatching commands: https://docs.vulkan.org/spec/latest/chapters/dispatch.html
- Shaders / SPIR-V environment: https://docs.vulkan.org/spec/latest/chapters/shaders.html and https://docs.vulkan.org/spec/latest/appendices/spirvenv.html
- Descriptor sets / resource binding: https://docs.vulkan.org/spec/latest/chapters/descriptorsets.html
- Synchronization / memory model context: https://docs.vulkan.org/spec/latest/chapters/synchronization.html and https://docs.vulkan.org/spec/latest/appendices/memorymodel.html

(These are the stable public Vulkan spec pages; the exact shader variant proof must still pin the Vulkan/SPIR-V versions and enabled extensions.)

## 1) Pipeline/dispatch level mapping

| Vulkan concept (spec) | SPIR-V / shader concept | ggml flash-attn relevance |
|---|---|---|
| `vkCmdBindPipeline(..., VK_PIPELINE_BIND_POINT_COMPUTE, pipeline)` binds compute pipeline | Compute entry point (`OpEntryPoint ... GLCompute %main "main"`) selected by pipeline | ggml selects a compiled `flash_attn*` variant pipeline for the tensor/config specialization. |
| `vkCmdDispatch(groupCountX,Y,Z)` creates workgroups | `WorkgroupSize` / `LocalSize` determines invocations per workgroup; built-ins give IDs | Flash-attn tiles are distributed over workgroups (`gl_WorkGroupID`) and invocations (`gl_LocalInvocationIndex`). |
| Dispatch group counts (X/Y/Z) | `BuiltIn WorkgroupId`, `NumWorkgroups` | Determines which query/block/tile a workgroup processes (see `flash_attn_base.glsl` indexing helpers). |
| Push constants (`vkCmdPushConstants`) | SPIR-V variables in `PushConstant` storage class (Vulkan shader interface) | ggml passes shape/stride/scale/flags/etc. (`p` fields in shader). |
| Descriptor sets/bindings (`vkCmdBindDescriptorSets`) | `Uniform`/`StorageBuffer`/`SampledImage` etc. variables with `DescriptorSet` + `Binding` decorations | Q/K/V/mask/output buffers are bound as storage buffers (`layout(binding = N) buffer ...`). |
| Specialization constants / compile-time macros | `OpSpecConstant*` or compile-time constants baked into SPIR-V | ggml compiles many shader specializations (`HSK`, `HSV`, `Br`, `Bc`, `D_split`, `FLOAT16`, `MMQ`, etc.). |

## 2) Shader interface mapping (Vulkan `interfaces` chapter -> SPIR-V)

| Vulkan shader interface requirement | SPIR-V form | In ggml `flash_attn.comp` |
|---|---|---|
| Compute built-in interface uses `Input` storage class built-ins | `OpDecorate %... BuiltIn WorkgroupId/LocalInvocationId/GlobalInvocationId/...` | Uses `gl_WorkGroupSize`, `gl_LocalInvocationIndex`, `gl_WorkGroupID` (GLSL built-ins lowered to SPIR-V built-ins). |
| Resources are declared with set/binding decorations | `OpDecorate %var DescriptorSet` / `Binding` | `layout(binding=0..3) readonly buffer Q/K/V/M ...` (+ output buffers declared in included/base files). |
| Storage buffer resource interface | `StorageBuffer` storage class, `Block`-decorated struct types | `Q/K/V/M` arrays and output arrays (`data_q`, `data_k`, `data_v`, `data_m`, `data_o*`). |
| Push constants interface | `PushConstant` storage class block | `p` parameter block accessed as `p.nb01`, `p.scale`, `p.k_num`, etc. (defined in included base). |
| Workgroup shared memory | `Workgroup` storage class | `shared float tmpsh[]`, `shared FLOAT_TYPEV4 tmpshv4[]`, `shared ... Qf/kvsh/masksh/...`. |

## 3) Compute built-ins (Vulkan/SPIR-V) used by ggml flash-attn

| GLSL built-in | SPIR-V BuiltIn (typical) | Meaning (Vulkan) | Use in flash-attn |
|---|---|---|---|
| `gl_NumWorkGroups` | `NumWorkgroups` | Dispatch group counts | Tile/work partitioning (indirectly via indexing logic). |
| `gl_WorkGroupID` | `WorkgroupId` | Workgroup index in dispatch grid | Selects block/tile (`i`/head/sequence partition). |
| `gl_LocalInvocationID` | `LocalInvocationId` | Invocation index within workgroup | Thread decomposition (via `gl_LocalInvocationIndex`/helpers). |
| `gl_LocalInvocationIndex` | `LocalInvocationIndex` | Linearized local invocation index | Main thread ID (`tid`) for loads/reductions. |
| `gl_WorkGroupSize` | `WorkgroupSize` (or constant/local-size execution mode) | Invocations per workgroup | Loop strides and reduction dimensions. |
| `gl_SubgroupInvocationID` / `gl_SubgroupID` / `gl_SubgroupSize` | Subgroup built-ins (when subgroup ops used) | Subgroup lane/group identity | Reductions via `subgroupShuffleXor`, `subgroupAll`, etc. (when enabled). |

## 4) Memory/barrier mapping (critical for correctness/DRF)

| Vulkan memory/sync concept | GLSL / SPIR-V mapping | Flash-attn usage pattern |
|---|---|---|
| Workgroup memory visibility | `Workgroup` storage class + `OpControlBarrier` (Execution=Workgroup, Memory=Workgroup) | `barrier()` after shared-memory stores before reads (e.g. Q staging, KV staging, reduction tmps). |
| Subgroup operations | `GroupNonUniform*` instructions, subgroup scope | `subgroupShuffleXor`, `subgroupClustered*`, `subgroupAll` for reductions/QK max/sums. |
| Buffer memory accesses | `OpLoad`/`OpStore` on `StorageBuffer` pointers; decorations like `NonWritable`/`readonly` | Reads from Q/K/V/M, writes to O / split-K accum buffers. |
| Memory model / availability-visibility | Vulkan memory model (appendix) governs when writes become visible across invocations/scopes | Proof must assume Vulkan memory model semantics for chosen features/aliases; barriers establish happens-before for shared data. |

### DRF proof obligation (Vulkan/SPIR-V form)
For every shared-memory location `L` in a workgroup:
- any two accesses from different invocations where at least one is a write must be ordered by Vulkan-synchronization/happens-before (typically `barrier()` between write phase and read phase), or be proven non-conflicting by index disjointness.

For storage-buffer writes (output):
- prove disjoint output ownership per invocation/workgroup (or properly synchronized reductions).

## 5) ggml `flash_attn.comp` -> Vulkan/SPIR-V feature mapping (concrete)

Observed in `flash_attn.comp` (snapshot):

- **Bindings (descriptor resources)**
  - `binding=0` readonly storage buffer `Q` (`float data_q[]`, also `vec4 data_qv4[]` alias view)
  - `binding=1` readonly storage buffer `K` (`float16_t data_k[]`, `f16vec4 data_kv4[]`)
  - `binding=2` readonly storage buffer `V` (`float16_t data_v[]`, `f16vec4 data_vv4[]`)
  - `binding=3` readonly storage buffer `M` (`float16_t data_m[]`)
  - output buffer(s) referenced via included/base symbols (`data_ov4`, `data_o`, etc.)

- **Push-constant-like params** (`p.*` fields): strides/dims/scale/flags (`p.nb01`, `p.scale`, `p.k_num`, etc.) come from shader interface definitions in included base files.

- **Workgroup shared memory**: `tmpsh`, `tmpshv4`, `masksh`, `Qf`, `kvsh`, MMQ caches, occupancy limiter.

- **Subgroup + control-flow extensions**
  - `GL_KHR_shader_subgroup_shuffle`, `GL_KHR_shader_subgroup_vote`
  - MMQ path: `GL_EXT_integer_dot_product`, `GL_KHR_shader_subgroup_clustered`
  - `GL_EXT_control_flow_attributes` (`[[unroll]]`, `[[dont_unroll]]`)

- **FP/width features**
  - `GL_EXT_shader_16bit_storage`
  - optional `GL_EXT_shader_explicit_arithmetic_types_float16` (+ subgroup extended float16 types)

## 6) What to pin for a formal proof target (Vulkan-side)

To make a TensorLean-style proof meaningful for SPIR-V, pin:

1. **Shader source + specialization constants** (exact `flash_attn` variant/config).
2. **GLSL->SPIR-V compiler** (`glslangValidator` version/options) and resulting SPIR-V binary/disassembly hash.
3. **Vulkan environment** assumptions from spec (SPIR-V version, memory model, subgroup size behavior, extensions enabled).
4. **Dispatch/binding/layout contract** (descriptor bindings, push constants, workgroup size, strides).
5. **Target GPU/driver assumptions** (Intel/NVIDIA-specific supported features/limits), especially subgroup size, FP16 support, storage buffer alignment behavior.

## 7) Mapping to TensorLean proof layers

| TensorLean PTX layer | SPIR-V/Vulkan analogue |
|---|---|
| PTX instruction semantics (`PtxSem.Semantics.*`) | SPIR-V instruction semantics subset (`SpirvSem.Semantics.*`) + Vulkan memory/barrier semantics |
| PTX frontend (`Frontend/*`) | SPIR-V parser/importer (or GLSL+SPIRV-Tools ingestion) |
| Launch/grid/CTA/thread state | Vulkan dispatch / workgroup / subgroup / invocation state |
| Param/global/shared memory model | Descriptor/storage-buffer/push-constant/workgroup memory model |
| Kernel spec (`Spec.KernelSpec`) | Same spec style: precondition + functional math + state/output layout contract |
| DRF/termination/functional/tolerance proofs | Same proof obligations over SPIR-V/Vulkan execution model |
