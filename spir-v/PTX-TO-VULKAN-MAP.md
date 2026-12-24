# PTX (TensorLean) -> Vulkan/SPIR-V (ggml flash-attn) mapping

This maps Task A's proven PTX/TensorLean stack to the Task B Vulkan/SPIR-V target so Task B can reuse structure (not proofs).

## 1) What maps directly (reusable)

| TensorLean (PTX) | Vulkan/SPIR-V (ggml) | Reuse |
|---|---|---|
| `Spec.KernelSpec` (`Pre`, `f_math`, `f_machine?`, optional `Layout`) | Same spec shape for shader kernel: inputs/buffers/params -> output tensor | **Direct reuse** of spec pattern and proof decomposition |
| Proof obligations: `DataRaceFree`, `Termination`, `Functional`, `Tolerance`, `Concrete/Numerics` | Same obligations for SPIR-V workgroup execution | **Direct reuse** of obligation names/structure |
| `Spec.Numerics.*` (FP models/tolerance framing) | FP16/FP32/BF16/exp2/FMA tolerance for shader variants | **Partial reuse** (model differs by Vulkan/SPIR-V/driver) |
| Layout/binding contract concept | Vulkan descriptor bindings + push constants + strides | **Concept reuse**, new encoding |
| `proofs/tools/verify.py` static hygiene pattern | Can add SPIR-V proof tree checks later | **Process reuse** |

## 2) Execution model mapping

| PTX/TensorLean concept | SPIR-V/Vulkan concept | ggml flash-attn example |
|---|---|---|
| Grid / CTA / thread | Dispatch / workgroup / invocation | `vkCmdDispatch` -> `gl_WorkGroupID` / `gl_LocalInvocationIndex` |
| `threadIdx/blockIdx/blockDim/gridDim` | `LocalInvocationId/Index`, `WorkgroupId/Size`, `NumWorkgroups` | `tid = gl_LocalInvocationIndex` |
| PTX shared memory (`.shared`) + barriers | `Workgroup` storage class + `OpControlBarrier` (`barrier()`) | `shared tmpsh/tmpshv4/Qf/kvsh/masksh` + `barrier()` |
| Warp/subgroup-like ops (when used) | Subgroup built-ins/ops (`OpGroupNonUniform*`) | `subgroupShuffleXor`, `subgroupClusteredMax/Add`, `subgroupAll` |
| Global memory (`.global`/param pointers) | `StorageBuffer` descriptor bindings | `Q/K/V/M/O` bindings (`layout(binding=...) buffer`) |
| Kernel params | Push constants / descriptor-bound params | `p.*` fields (`scale`, strides, `k_num`, etc.) |
| PTX predication/control flow | SPIR-V structured control flow | loops over rows/cols/KV tiles |
| MMA/WMMA/TMA/tcgen05 (PTX-specific) | Coopmat / matrix ops (Vulkan extensions) or scalar FMA loops | scalar `flash_attn.comp` = FMA loops; `cm1/cm2` = cooperative-matrix path |

## 3) Memory/synchronization mapping (critical for DRF)

| PTX | Vulkan/SPIR-V | Task B proof meaning |
|---|---|---|
| CTA barrier (`bar.sync`/mbarriers in other kernels) | Workgroup `OpControlBarrier` | shared read-after-write phases must be separated by barrier |
| Shared memory banked CTA state | Workgroup memory variables | prove index disjointness or barrier ordering for `Qf/kvsh/tmpsh/...` |
| Global loads/stores | StorageBuffer load/store | prove read-only inputs, disjoint output ownership |
| Memory model assumptions (PTX ISA) | Vulkan memory model / SPIR-V memory semantics | assumptions must be explicit per target device/extension |

## 4) ggml flash-attention phase mapping

| Flash-attn phase | PTX FA kernels (Task A style) | ggml Vulkan `flash_attn.comp` |
|---|---|---|
| Index/setup | thread/block mapping + tile coords | `init_indices()`, `tid/row_tid/col_tid/d_tid` |
| Load Q tile | load Q fragment to regs/shared | read `data_qv4` -> shared `Qf` (or packed MMQ form) + `barrier()` |
| Iterate KV tiles | mainloop over K/V tiles, compute QK scores | loop over KV blocks, load/dequant K/V/mask, compute dot/score |
| Online softmax | running max/sum + rescale | `Mf/Lf/Of` updates (`exp2` path or regular exp model) |
| Accumulate P*V | MMA/FMA accumulators | scalar/vec FMA accumulation into `Of` |
| Writeback | store O (and LSE variants in some kernels) | write `data_o*` / split-k partials |

## 5) Where Task A outputs help (and do not)

Helps now:
- validates Lean toolchain + proof-build pipeline (`verify` run in Podman) that Task B should follow
- gives proven decomposition/template (`Goal/DataRaceFree/Termination/Functional/Tolerance/Concrete/Numerics`)
- confirms static hygiene checker behavior (`proofs/tools/verify.py`)

Does NOT provide:
- SPIR-V instruction semantics
- Vulkan descriptor/push-constant binding proof
- ggml shader SPIR-V import/disassembly evidence
- correctness proof for `flash_attn*.comp` on Intel/NVIDIA Vulkan

## 6) Practical reuse plan for Task B

1. Reuse `KernelSpec`-style theorem shape (already in `spir-v/model/ggml_flash_attn_vulkan.lean` scaffold).
2. Build `SpirvSem` analog of `PtxSem.Semantics.*` but only for emitted ggml ops.
3. Reuse proof artifact split (DRF/Termination/Functional/Tolerance) per frozen shader instance.
4. Reuse Podman+artifact discipline (`verify/` pattern) for B-specific Lean checks/captures.
5. For NVIDIA coopmat (`cm1/cm2`), treat tensor-core as **Vulkan cooperative-matrix semantics** (new op model), not PTX MMA.
