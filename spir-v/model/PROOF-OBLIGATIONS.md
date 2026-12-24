# Proof obligations (complete model)

This checklist makes the "complete model" executable as a proof plan for `ggml` Vulkan flash attention on this machine.

## A. Capture concrete instances (per GPU)

For each GPU (Intel UHD 630, RTX 3060) and representative config:

- [ ] `vulkaninfo --json` (features, limits, subgroup properties, cooperative-matrix properties)
- [ ] ggml selected variant (`scalar/cm1/cm2/split-k`) + tuning/specialization constants
- [ ] push-constant layout values and descriptor bindings
- [ ] emitted SPIR-V binary + `spirv-dis` text
- [ ] exact GLSL source + include set / compile command

## B. Formalize semantics (Lean)

- [ ] SPIR-V subset syntax/AST for selected emitted ops
- [ ] Vulkan compute dispatch/workgroup/subgroup state model
- [ ] StorageBuffer/Workgroup/PushConstant memory model
- [ ] `OpControlBarrier` + subgroup-op semantics used by selected variant
- [ ] FP16/FP32 (and BF16 for cm2 BF16 path) numeric model/tolerance
- [ ] Cooperative-matrix model (`coopMatMulAdd` spec-level semantics) for cm1/cm2

## C. Prove scalar `flash_attn.comp` (both GPUs)

- [ ] Interface/layout preconditions (`bindings`, strides, bounds)
- [ ] Shared-memory index safety (`Qf`, `kvsh`, `tmpsh*`, `masksh`)
- [ ] Barrier ordering / DRF for Q load, KV tile staging, reductions
- [ ] Termination of tile loops / row-col loops
- [ ] Online-softmax invariant (`Mf/Lf/Of` equivalent to reference accumulation)
- [ ] Final output equivalence to `SpecFA` (exact or tolerance)

## D. Prove NVIDIA tensor-core cooperative-matrix path

- [ ] cm1: model `GL_KHR_cooperative_matrix` ops used by emitted shader
- [ ] cm2: model `GL_KHR_cooperative_matrix` + `GL_NV_cooperative_matrix2` (+ decode-vector if emitted)
- [ ] Map coopmat tiles to logical QK/PV matrix fragments
- [ ] Show coopmat result relation implies same `SpecFA` result/tolerance
- [ ] Confirm no fallback to unsupported feature path in selected pipeline

## E. Prove split-k composition (if selected)

- [ ] Pass 1 partial outputs (`O_part`, `LSE/M` stats) bounds + correctness
- [ ] Pass 2 reduction correctness (LSE merge)
- [ ] Composition equals single-pass `SpecFA`

## F. Packaging / evidence

- [ ] Per-instance proof files (Goal/DataRaceFree/Termination/Functional/Tolerance/Concrete/Numerics)
- [ ] Static verification pass (`proofs/tools/verify.py`)
- [ ] Build pass (`python3 proofs/tools/verify.py --build` or scoped targets)
- [ ] Package proof artifacts/logs in `verify/artifacts/*.7z`

## Current status in this workspace

- [x] Complete model/spec scaffold written (`spir-v/COMPLETE-MODEL.md`, `spir-v/model/*`).
- [x] Intel+NVIDIA hardware mapping and Vulkan->SPIR-V mapping docs written.
- [ ] Concrete per-GPU Vulkan capability capture (`vulkaninfo` JSON) not produced here.
- [ ] SPIR-V semantics/proofs not machine-checked.
- [ ] TensorLean proof build still running in Podman (Task A in progress).
