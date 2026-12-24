# Assumptions of the SPIR-V flash-attention model

Every assumption below is *load-bearing*: the Lean model (`spir-v/lean/SpirvFA/`) is
only as strong as these, and each is tied to the evidence that supports or limits it.
Items marked **[open]** are not yet discharged by a theorem.

## 1. Hardware / driver evidence

| assumption | value | evidence |
|---|---|---|
| Intel UHD 630 Vulkan | 1.4.318, Mesa 25.2.8, **no** `VK_KHR/VK_NV_cooperative_matrix` | `references/gpu-vulkan/vulkan-caps.md`, `VP_VULKANINFO_*.json` |
| RTX 3060 Vulkan | 1.4.357, driver 620.73.04, subgroup 32, coopmat rev2 + `VK_NV_cooperative_matrix2` | same |
| ggml path selection | Intel → `FA_SCALAR` (`flash_attn.comp`); RTX → `FA_COOPMAT2` (`flash_attn_cm2.comp`) | `feature-matrix.md`, `ggml-vulkan.cpp` tuning functions |
| subgroup disable | ggml sets `disable_subgroups = true` for `VK_VENDOR_ID_INTEL` → `SubGroupSize = 0` | `Instances.lean` doc |

**[open]** Runtime confirmation of `device->coopmat2` on the RTX 3060 and of
`aligned => Clamp=0` (PROGRESS item) is *not* machine-checked here; it would need a
live device run.

## 2. Emitted-binary facts (derived, not assumed)

These are computed from `flash_attn.spv` by `gen_emitted_words.py` / `gen_emitted_lean.py`
and then *re-checked in Lean*, so they are facts about the artifact, not guesses:

- magic `0x07230203`, version `0x00010500` (SPIR-V 1.5, matches `--target-env vulkan1.2`);
- 768 interface records, capabilities `[1,9,39,61,62,65,4433]`;
- decoration codes **SpecId=1, Binding=33, DescriptorSet=34** (derived by bijection against
  `spirv-dis`, not taken from a spec table);
- 7474 instructions / 89 opcodes module-wide; `main` body 3986 instructions / 51 opcodes;
- `constTable` = 103 exact scalar constants; `typeHierarchy` = per-pointer index strides;
- 19 spec constants, 32 bound buffer variables with element strides.

## 3. Memory model

- **Byte addresses, not abstract locations.** `OpAccessChain` computes
  `sum(idx_i * stride_i)` over the emitted `typeHierarchy`; a fallback to plain index
  summation exists for types not in the table.
- **Struct levels use stride 0** (member-0 offset). Exact for the buffer structs in this
  module, whose runtime array *is* member 0; multi-member struct offsets are **not**
  modelled.
- **Buffer bases are spaced** (`1_000_000 + binding * 65536`) so descriptor offsets cannot
  collide with the id-as-address scheme used for locals / push constants.
- **Push-constant access chains are word-indexed**, not byte-indexed (glslang emits
  `OpAccessChain %_ptr_PushConstant_uint %p %int_k` where `k` is the field number).
  Verified against the disassembly.
- **Workgroup memory is per-lane** in `Lanes.lean`. Cross-lane sharing is **not** modelled
  **[open]** — this is the largest remaining gap between the model and device behaviour.

## 4. Execution / control flow

- **Uniform control flow.** `execLanes` takes the *head* lane's `pc` for every lane
  (SIMT lockstep). Divergence is **not** modelled **[open]**.
- **Fuel-bounded.** `exec`/`execLanes` return `none` on fuel exhaustion; completion
  theorems fix a fuel large enough for the observed run (e.g. 50000 for the 8-lane run,
  which needs 8116 steps).
- **`OpUnreachable` (255) traps** (`none`); reaching it is a real failure, not a halt.
- **`OpControlBarrier` is a no-op** in the single-lane/lane-parallel data model: memory
  ordering between lanes is not represented **[open]** (belongs to the DRF proof).
- **Lane count must be a power of two** and ≥ the shuffle mask, else `stepLanes` returns
  `none` (out-of-range sibling) rather than reading the wrong lane.
- **Single-lane group-op semantics are fixture-value-correct**: `OpGroupNonUniformShuffleXor`
  (346) contributes 0 (the target lane does not exist in a single-lane run) and
  `OpGroupNonUniformAll` (334) quantifies over the modelled lane only
  (`Semantics.lean:858`).  This is value-exact for the packaged rows because the
  fixture puts all of Q·K's mass in d-slice 0 - the slice whose cross-lane sum adds
  nothing - and both packaged instances do execute these sites (measured: 112
  executions in the RTX-scalar run, 24 in the Intel run).  Inputs with mass in other
  d-slices would require a multi-lane `Run` (`Lanes.lean`; cross-lane workgroup
  memory sharing is the open item).

## 5. Numerics

- Values are exact `Rat`; integer ops do **not** wrap at register width (documented
  deviation). `IndexSafety.lean` covers index arithmetic more precisely.
- **Bitcast**: sint↔uint wrap exactly (two's complement); uint→float decodes IEEE-754
  exactly; float→int uses a *checked* exact encoding (`none` when inexact or overflowing)
  — never rounds. Width changes and bool are `none`.
- **Transcendentals in the interpreter are opaque**: `extExp/extExp2/extTanh/extPow`
  have no laws assumed in `Semantics`. Their FP behaviour is the `RunFP` layer **[open]**.
  (`Spec.expF` is **no longer opaque**: since 2026-12-23 it is the concrete `2^·` model
  with `expLaws : ExpLaws` proved - see `Spec.lean`/`Functional.lean`.)
- **Spec-constant defaults are placeholders** in the binary; per-instance values come from
  `Instances.lean` overrides and are applied by `specValuesOv`.  The RTX-scalar list
  `nvidiaScalarSpecOverrides` is machine-checked against the formalized ggml tuner
  (`ScalarTuning.nvidiaScalar_spec_overrides_match_ggml`).
- **`native_decide` trust**: whole-module theorems evaluate through the Lean compiler
  backend, not kernel reduction (same trust class as the byte-slicing generator).

## 6. What is *not* claimed

- The whole-module completion theorems (`whole_module_*`) are **control-flow completion
  statements**, not functional ones: memory is zero/fixture-seeded, so tile loops may run
  on zeros. Numeric correspondence of the O buffer is **[open]**.
- `emittedImplementsModel` (`Run = RunModel`) and `tolerance` (FP envelope) remain
  **[open]**; `Run`, `RunFP`, `tolerance` are still `opaque`. (The model-level half is
  closed: `RunModel = SpecFA` holds with no hypothesis at the concrete `expF`
  - `RunModel_eq_SpecFA_concrete`. What is open is the *importer* link
  `Run = RunModel`.)
- The cooperative-matrix (`cm1`/`cm2`) path: spec-level Lean semantics for the
  **six operation opcodes the emitted cm2 module contains** now exist
  (`SpirvFA/CoopMatModel.lean`, coverage theorem over all 41 sites).  Still **[open]**:
  the *device* mapping of those operations to tensor cores, bit-exact f16 behaviour of
  the component type, the NV tensor-view/decode callbacks at instance level, and the
  whole-shader refinement proof; `cm1` has emitted artifacts but no site extraction.
