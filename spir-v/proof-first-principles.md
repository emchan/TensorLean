# Proof-first principles — Feynman-style explanations of every bug found

Every confirmed bug in `BUGS.md`, explained from first principles: **how it was
found**, the **exact chain of proof**, **why the code is wrong**, the **proposed
fix**, and **why the fix is correct**. Bug IDs match `BUGS.md`; paths are relative
to the repo root.

The recurring method, in one sentence: *write down what the code claims to compute,
write down what it actually computes, and let the difference be the bug* — then make
the difference **measurable** (NumPy port, bit-faithful model, live GPU, cross-vendor
agreement) before writing any fix, so the fix is checked against a measurement rather
than against hope.

Two epistemic labels are used throughout (matching `BUGS.md`):

- **CONFIRMED** — every applicable evidence layer passed (code read → mechanism
  derived → executed repro → independent or cross-stack corroboration).
- **spec-UB** — the code is certainly wrong per its own language spec / documented
  contract, but the *on-hardware* magnitude was not demonstrated (honest gap, stated
  per bug).

---

## 0. The modeling methodology: from the PTX model to Vulkan/SPIR-V

Before any bug below was found, the project had to answer: *what does "correct" even
mean for a Vulkan flash-attention shader?* The answer was inherited — and then
rebuilt — from the project's original PTX model (Task A, TensorLean). This section
tells that story, because every B-tier bug's discovery chain runs through it.

### 0.1 What the original PTX model provided (and what it did not)

TensorLean (Task A) already had a verified stack for NVIDIA PTX kernels: a spec layer
(`Spec.KernelSpec`: precondition `Pre`, math function `f_math`, machine function
`f_machine`, optional `Layout`), concrete PTX instruction semantics
(`PtxSem.Semantics.*`), a PTX frontend/parser, and a per-instance proof decomposition
(`Goal` / `DataRaceFree` / `Termination` / `Structural` / `Functional` /
`Tolerance`) enforced by a hygiene checker (`proofs/tools/verify.py` rejects `sorry`,
unresolved imports, SMT trust).

`PTX-TO-VULKAN-MAP.md` records the honest reuse assessment:

| PTX/TensorLean concept | Vulkan/SPIR-V counterpart | Reuse |
|---|---|---|
| `Spec.KernelSpec` (Pre/f_math/f_machine/Layout) | same spec shape for the shader kernel | **structure reused** |
| Proof obligations (DRF/Termination/Functional/Tolerance) | same obligation names for workgroup execution | **structure reused** |
| Grid/CTA/thread (`threadIdx/blockIdx`) | Dispatch/workgroup/invocation (`gl_WorkGroupID`, `gl_LocalInvocationIndex`) | concept mapped 1:1 |
| PTX shared memory + `bar.sync` | `Workgroup` storage class + `OpControlBarrier` | concept mapped |
| Warp/subgroup ops | `OpGroupNonUniform*` (shuffle/vote/clustered) | concept mapped |
| MMA/WMMA/TMA (PTX-specific) | **cooperative-matrix ops (new op model) or scalar FMA loops** | *not* reused — see §0.3 |
| `PtxSem.Semantics.*` | `SpirvSem`/`SpirvFA` instruction semantics subset | **rebuilt, not reused** |

The map is explicit about what the PTX model does **not** provide: SPIR-V instruction
semantics, Vulkan descriptor/push-constant binding proofs, and the emitted-binary
evidence. So Task B reused the *shape* of the proof (spec → obligations → per-instance
modules → hygiene checker → Podman artifacts) and rebuilt the *content* (semantics,
frontend, bindings). That distinction — reuse structure, rebuild semantics — is the
first principle everything else follows from.

### 0.2 How device specifics get mapped

The model never assumes hardware behaviour it has not measured. Three layers pin it:

1. **Device model instances** (`COMPLETE-MODEL.md` §1): `HW_IntelUHD630` and
   `HW_RTX3060` are explicit records — GPU identity, Vulkan ICD version, driver,
   capabilities (`shaderFloat16`, subgroup size, coopmat availability), shared-memory
   and workgroup limits. Each proof obligation is instantiated against *one* record.
   The third device (AMD Radeon 780M, RADV) was added by the user's follow-up commits
   (`ed28e4b`, `45b0fb8`, `40f4e27`, `6c9d6f5`) using the same pattern: B1–B3
   reproduced, B4 reproduced on scalar **and cm1** (KHR cooperative matrix — a
   second-vendor tensor-core stack, Mesa 25.2.8), B5's *consequence* shown to be
   driver-specific (no wedge on RADV scalar+cm1), B2's root cause characterized (ACO
   approximate reciprocal, `40f4e27`), and a driver-robustness bug found (RADV client
   SIGSEGV on SPVs requiring unadvertised extensions, `6c9d6f5` — §0.5). The
   per-machine status matrix lives in `PROGRESS.md`.
2. **Queried, not assumed, constants**: subgroup size (NVIDIA 32; Intel — ggml sets
   `disable_subgroups=true` for Intel, so `SubGroupSize=0`), tuning parameters
   (`Br`, `Bc`, `HSK/HSV`, `D_split`, ...) per device. The per-device spec-constant
   overrides are *machine-checked against the formalized ggml tuner*
   (`ScalarTuning.nvidiaScalar_spec_overrides_match_ggml`, `Instances.intel_matches_
   frozen_constants` / `Instances.nvidia_head_dims_match`) — so "what does the tuner
   compute for this GPU" is a theorem, not a reading of source.
3. **Emitted-binary facts as the ground truth**: the model's input is the actual
   `flash_attn.spv` — magic, version, capability list, decoration codes (SpecId/
   Binding/DescriptorSet derived by *bijection against `spirv-dis`*, not from a spec
   table), instruction/opcode counts, constTable, typeHierarchy strides — all computed
   by generators (`gen_emitted_words.py` → `gen_emitted_lean.py`) and **re-checked in
   Lean** (`ASSUMPTIONS.md` §2: "facts about the artifact, not guesses"). The path
   selection differs per device (Intel → `FA_SCALAR` `flash_attn.comp`; RTX →
   `FA_COOPMAT2` `flash_attn_cm2.comp`; RADV → scalar, cm2 not runnable — no NV
   coopmat2), and each selected variant gets its own model instance.

Tensor cores are the sharpest device-specificity decision: they are modeled **only
through Vulkan/SPIR-V cooperative-matrix semantics** (`CoopMatModel.lean`: six opcodes,
41 emitted sites, coverage theorems `cm2_sites_all_modelled`, `coopMatOp_
opcodes_modelled`), with the physical lane mapping kept *opaque* ("Do NOT reason about
physical tensor-core lanes" — `COMPLETE-MODEL.md` §1.4). The PTX model's MMA semantics
were deliberately **not** reused for this: PTX `mma` and Vulkan coopmat have different
layout/precision contracts, and importing the former would have baked PTX assumptions
into the Vulkan proof. That is the one place where "based on the original PTX model"
is answered with "based on it in *shape*, rebuilt in *substance*".

### 0.3 Step by step: from the PTX model to the final bug list

The discovery pipeline, in the order it actually ran. Each stage produces an artifact
that the next stage checks:

1. **The PTX model fixes the *shape* of the question.** TensorLean (Task A) already
   decomposed PTX kernel proofs into `Goal / DataRaceFree / Termination / Structural /
   Functional / Tolerance` per instance, enforced by `proofs/tools/verify.py`. Task B
   inherited that decomposition *and* its hygiene rules (no `sorry`, checked imports).
   Without it, "is the shader correct?" has no finite answer; with it, correctness is
   seven enumerated obligations (`COMPLETE-MODEL.md` §4), each of which is either a
   theorem or an explicitly-tracked `[open]` item (`ASSUMPTIONS.md`).
2. **The mapping fixes the *vocabulary*.** `PTX-TO-VULKAN-MAP.md` maps execution
   concepts 1:1 (grid/CTA/thread → dispatch/workgroup/invocation; `.shared`+`bar.sync`
   → `Workgroup`+`OpControlBarrier`; MMA → coopmat-or-scalar-FMA). Every later artifact
   uses only mapped vocabulary, so a PTX-proven lemma pattern transfers to SPIR-V by
   substitution, not by re-invention.
3. **The emitted binary becomes ground truth.** `gen_emitted_words.py` extracts the
   actual `flash_attn.spv` words; `gen_emitted_lean.py` ingests them; Lean re-checks
   the facts (magic, capabilities, decoration codes *by bijection against `spirv-dis`*,
   constTable, typeHierarchy). From here on, "the shader" means the measured artifact —
   never the source template, never a mental model of it.
4. **The bit-faithful Python model predicts every cell.** `shader_model.py` (scalar)
   and `cm2_model.py` (coopmat) implement the emitted semantics exactly (RNE f16,
   exp2/natural-exp, the `FATTN_KQ_MAX_OFFSET` fragment). A prediction that matches
   the device is a *confirmed understanding*; a prediction that doesn't is a **bug
   detector** — and because the model is exact rational arithmetic, every divergence is
   localizable to one stage (convert, multiply, accumulate, store).
5. **Live execution closes the loop — three ways.** The Vulkan probe runs the emitted
   `.spv` on Intel UHD 630 + RTX 3060 (+ AMD 780M via the user's RADV commits: scalar and KHR-coopmat cm1); the
   `Run = RunModel` theorems (`emittedImplementsModel_*`, four concrete instances,
   `native_decide`) prove the Lean interpreter of the emitted words equals the Python
   model; and cross-device agreement/disagreement separates *sequence bugs* (all stacks
   agree: B1, B2, B4) from *consequence bugs* (stacks disagree: B5 wedges NVIDIA, not
   RADV).
6. **Divergence triage names the bugs.** Each observed divergence was pushed until it
   had a mechanism, a repro, and an owner:
   - **B1** — device outputs all land on the f16 grid while the contract says f32 →
     contract-vs-implementation divergence; three stacks identical → shared sequence.
   - **B2** — model says RNE at `Lfrcp`, device says RTZ-like, 1 ULP, systematic →
     one instruction site; three stacks/two vendors → not one driver's bug. **Root
     cause characterized on RADV** (user's `40f4e27`, FINDINGS §8.13): the f16
     conversion *is* RNE; the f32 reciprocal `1/Lf` is lowered by ACO to an
     approximate reciprocal at ~2^-13 relative precision (systematically low), so
     rows whose exact reciprocal sits within 2^-13 of an f16 midpoint round down,
     masquerading as truncation. The 33-fixture sweep shows one sharp threshold
     (`rel >= 1.50e-4` → RNE, `rel <= 1.19e-4` → truncation-like) with
     `2^-13 = 1.2207e-4` exactly in the gap; true RTZ conversion is ruled out.
   - **B3** — `split_kv=0` → empty loop → zeros; model and device *agree* → deterministic
     semantics; the bug is a missing domain check, not wrong arithmetic.
   - **B4** — twin fixtures `kv100`/`kv100z` differ → the overrun is real and
     deterministic; `cm2_columns_exceed_kv` then makes the *precondition* a theorem.
     The same layout-agnostic twin method reproduces on 780M cm1 with the exact
     per-module pattern: over-read iff `KV % Bc != 0` (non-flip Bc=64: kv96/100/113;
     flip Bc=32: kv100/113), and Clamp=1 controls suppress it in both modules.
   - **B5** — adversarial push `nek2>neq2` → `iq2/0` UB; NVIDIA wedges, RADV doesn't
     (scalar *and* cm1: deterministic outputs, no device loss) → UB is a code property,
     its *consequence* is a device property.
   - **RADV client crash** (driver-level, `6c9d6f5`) — an SPV requiring *unadvertised*
     extensions segfaults the client (Mesa 23.2.1: 96/96 rc=139 on GFX1103, dmesg
     `libvulkan_radeon.so +0x40`) instead of returning `VK_ERROR_FEATURE_NOT_PRESENT`;
     same signature on Mesa 25.2.8 for NV-cm2 SPVs. Driver robustness is another
     device-stack property no source-level mapping predicts (candidate upstream Mesa
     issue; needs maintainer go-ahead).
   - **A1–A5 / H1–H7** — the same triage applied to third-party kernels in the audit
     waves: source review with the bug checklist, differential testing against an
     independent oracle (fp64 NumPy / SDPA MATH), adversarial inputs, and upstream-issue
     cross-corroboration. (No Lean theorems participate in these — see §A/§H entries
     for the honest per-bug statement of what *did* find them.)
7. **Formalization converts findings into theorems.** The bug preconditions that could
   be stated arithmetically became theorems: `cm2_columns_exceed_kv` /
   `cm2_columns_exact_kv` (B4's exact overrun condition, `omega`), `butterfly8_sums_all`
   + `wgStore_not_yet_visible`/`wgBarrier_makes_visible` (the SIMT/barrier layer the
   single-lane model abstracts), `mulAddKHR_eq`/`fragRun_normalized` (tensor-core
   accumulation = SpecFA sums, offset-invariance), `RunModel_eq_SpecFA_concrete` (the
   online-softmax fold equals the reference for every row above the sentinel). A bug
   whose precondition is now a theorem cannot silently regress: the proof breaks first.

### 0.4 Exact Lean theorems per bug, and how they chain

The user-facing question "which theorems identified which bug" deserves an exact
answer, including where the honest answer is *none*. The Lean system
(`spir-v/lean/SpirvFA/`, 20 modules, 276 theorem/lemma declarations, 0 `sorry`) was
the discovery instrument for the **B-tier** bugs and a *certification* instrument for
everything else. Exact command lines and *measured* expected outputs for every check
cited here and below: see **Per-bug verification** at the end of this document. Per bug:

| Bug | Lean theorems in the chain | What the chain does |
|---|---|---|
| **B1** | `emittedImplementsModel_canonical` / `_row2` / `_nvidiaScalar_canonical` / `_nvidiaScalar_row2` (`Tolerance.lean:249-278`, `native_decide`) → `RunModel_eq_SpecFA_concrete` (`Functional.lean:190`) | `Run = RunModel` for four concrete instances proves the emitted binary computes exactly the model's math; `RunModel = SpecFA` proves that math *is* correct attention. Chained: the model cannot be the suspect, so the device's f16-grid outputs are inherent to the emitted sequence (`FLOAT_TYPE` store, `flash_attn.comp:815-822`) — a contract bug, certified not guessed. |
| **B2** | exact-`Rat` value semantics (`ASSUMPTIONS.md` §5) + `RunModel_eq_SpecFA_concrete` define the RNE expectation; the *device* deviation is now characterized, not theorem-proved | The 33-fixture `Lf` sweep (user's `40f4e27`, FINDINGS §8.13) isolates the mechanism: ACO/RADV lowers `1/Lf` to an approximate reciprocal (~2^-13 relative, systematically low), then converts RNE-correctly — "RTZ-like" rows are midpoint-perturbed rows. The FP envelope (`RunFP`/`tolerance`) remains `[open]` in Lean; **cross-vendor confirmed (2026-12-26, FINDINGS §8.15)**: the same 33-fixture sweep on Intel ANV + NVIDIA proprietary is bit-identical to RADV — three independent compiler stacks, same threshold. |
| **B3** | `whole_module_degenerate_done` (`Semantics.lean:1227`, completion-only) + fuel-bounded `exec`/`execLanes` semantics | The semantics *predict* zeros for an empty loop; model and device agree → deterministic. No theorem "finds" B3 — the defect is a missing host-side domain check. |
| **B4** | **`cm2_columns_exceed_kv`** (`Cm2Instance.lean:127`, `omega`) + complementary `cm2_columns_exact_kv` | The bug's *precondition is the theorem*: `(kv+63)/64*64 > kv` whenever `kv % 64 ≠ 0`. The docstring cites the live-verified twins (1.0 vs 1.1105…). Chain: loop-bound derivation → theorem → twin fixtures differ on device → `cm2_model.py` reproduces both bit-exactly. The cleanest case of a theorem identifying a bug; the device-twin leg then extends to the 780M cm1 module (layout-agnostic — the bit-exact `cm1_model.py` remains open, same class as cm2's 41271/41280). |
| **B5** | **none — honest gap** | The model's integer semantics are total/exact (`ASSUMPTIONS.md` §5: integer ops do not wrap; Lean's `Nat` division-by-zero convention is 0), so the model *cannot exhibit* div-by-zero UB. Discovery was device-only (`div0_ub.log`: NVIDIA wedges; RADV returns `VK_SUCCESS` + deterministic outputs on scalar *and* cm1). The documented deviation is exactly why the model stays clean where the device wedges. |
| **A1–A5** | none in discovery | Found by wave-1 audit: source review + differential testing vs fp64/SDPA oracles + independent corroboration (Sage#418/#419/#423, xformers#1417). Method inheritance only: the audit checklist mirrors Task A's obligation set (bounds class A2 ↔ B4; validation class A3 ↔ B3). |
| **H1–H7** | none in discovery | Found by wave-2 audit: differential testing vs an fp64 NumPy oracle + forced configs. H6 is the one hardware-specific bug (sm_86 shared-memory limit); H5 is compile-time; the rest are algorithmic/semantic. |

### 0.5 Hardware model per bug — why the hardware exhibits it

- **B1**: all three stacks (Intel i915/ANV, NVIDIA proprietary, AMD RADV) produce
  *identical* f16-grid outputs — because no hardware is misbehaving: each faithfully
  executes the same `OpFConvert %half` (RTE per spec). The bug is the contract, and
  every spec-compliant device exhibits it identically.
- **B2**: three stacks / two vendors agree on the same RTZ-like value → the anomaly
  rides the *shared emitted sequence*, not one vendor's hardware. **Mechanism
  characterized on RADV** (FINDINGS §8.13): the conversion is RNE; the f32 reciprocal
  `1/Lf` is computed by ACO at ~2^-13 relative precision (approximate reciprocal,
  systematically low). Rows whose exact `1/Lf` sits within 2^-13 of an f16 midpoint
  land below it after perturbation and round down — "RTZ-like" without any RTZ
  conversion. The 33-fixture sweep shows one sharp threshold at `2^-13`; identical on
  Mesa 23.2.1 and 25.2.8. Intel Mesa / NVIDIA show the **same threshold
  bit-identically** (2026-12-26, §8.15: 33/33 rows, same 9 RNE / 24 TRUNC split,
  same `[1.187e-4, 1.501e-4]` gap); ACO disassembly remains optional confirmation.
- **B3**: hardware-independent — an empty loop yields zeros on every device.
- **B4**: the *magnitude* is platform-dependent (NVIDIA 1.1105042695999146 vs AMD
  scalar 1.060546875; the 780M cm1 module produces its own per-fixture values) because
  the out-of-bounds reads hit different adjacent memory per allocation/driver; the
  *determinism* is per-platform (same platform → same values), which is what makes the
  twin-fixture argument work. The over-read set is exactly {KV : KV % Bc ≠ 0} per
  module — now device-verified on three stacks (RTX scalar + cm2, 780M scalar, 780M cm1).
- **B5**: the UB is a code property; its *consequence* is a device property —
  implementation-defined by spec. NVIDIA's driver treats the div-by-zero as fatal
  (device lost); RADV returns `VK_SUCCESS` with deterministic outputs (scalar and cm1
  alike). The register entry was narrowed accordingly rather than over-claiming a
  universal wedge.
- **RADV client crash (driver robustness, `6c9d6f5`)**: Mesa 23.2.1 segfaults the
  *client* (96/96 rc=139, dmesg `probe: segfault at 40 … in libvulkan_radeon.so`) on
  every KHR-coopmat SPV on GFX1103 — while advertising **zero** cooperative-matrix
  extensions — where the spec-expected failure is a clean
  `VK_ERROR_FEATURE_NOT_PRESENT`. The same signature reproduces on Mesa 25.2.8 with
  the NV-cm2 SPVs (extensions genuinely absent on this GPU). This *precisely
  characterizes* the earlier "cm2 not runnable on RADV (probe segfaults rc=139)"
  observations: the platform limit is real, the failure mode is a driver bug. Like B2
  and B5, it is a property of the device stack that no source-level mapping predicts;
  cross-Mesa output comparison for cm1 is impossible under 23.2.1 (no outputs), so
  Mesa 25.2.8 is the cm1 reference.
- **A1/A2/A5**: hardware-independent algorithmic/UB defects (they manifest on any
  IEEE hardware executing the kernel; RTX 3060 reproduces A1/A2; A5's magnitude is
  allocator-dependent — spec-UB, stated per bug). **A4** is CPU-only.
- **H6** is the one hardware-specific audit bug by design: consumer sm_86/sm_89
  shared-memory limit (101376 B) vs datacenter A100/H100 (192+ KB) — upstream CI runs
  on datacenter GPUs, so the bug is invisible there and maximal on the reader's card.
  H5 is compile-time (`static_assert`); H1–H4, H7 are algorithmic/semantic
  (hardware-independent, reproduced on the RTX 3060).

### 0.6 Time, tokens, and compute actually spent (measured, not recalled)

All figures below are read from the local OpenCode session DB
(`~/.local/share/opencode/opencode.db`, queried read-only) and `git log` — not from
memory:

- **Calendar span**: 2026-12-21 04:47 → 2026-12-26 (this revision; ≈5 days wall
  clock). Active work days: 12-21, 12-22, 12-24, 12-25, 12-26 (12-23 idle).
- **Sessions**: 13 agent sessions; 3,804 stored messages / 28.7 MB of transcript
  parts at measurement time (counts grow live — the DB is append-only). The main
  session alone holds 2,778 messages / 19.7 MB / 49.0 M input tokens; the cm2-modeling
  agent ran 186 messages / 3.0 h; the wave-2 audit 132 messages / 1.5 h; the wave-1
  audit spanned three sessions (77 + 39 + 31: bug audit, git-history mining,
  issue-tracker scan).
- **Git**: 56 commits total (HEAD); the bug-hunt sprint is 12-24 (25 commits), 12-25
  (5), and 12-26 (6, incl. merges). (Repo history starts 11-19 with upstream-table
  additions — 20 pre-sprint commits.)
- **Tokens**: per-message counts are *not persisted*, but per-session counts
  are (`session_v2.tokens_input/output/reasoning`): current totals **≈53.8 M input /
  1.5 M output / 4.0 M reasoning** tokens (measured 2026-12-26; the input figure
  grows with every call). The main-session-alone figure (49.0 M) reflects context
  re-read on every call. Label: *measured* from the DB at session level; per-message
  granularity remains unavailable.
- **Environment constraints that shaped the schedule**: CPU capped at 80 % max
  frequency (3,680,000 kHz × 6 policies), 64 GiB swap + zswap for the heavy Lean/
  Triton builds, Podman containers for reproducible toolchains. The cap is why the
  Lean build (22 jobs) and the Triton/CUDA wheel installs were serialized rather than
  parallelized.

The honest accounting principle applied throughout this document: every number above
is either *measured* (DB query, git log, file mtimes, device logs) or *labeled
estimate with methodology*. Where a claim could not be measured, it says so — the
same standard the bug register holds itself to.

### 0.7 How valid is the PTX→SPIR-V mapping? Where it works, and where the honest gaps are

The mapping (`PTX-TO-VULKAN-MAP.md`, tabulated in §0.1) is the load-bearing inherited
assumption of the whole effort. Stating its validity precisely is not academic:
**the bug list itself partitions along the mapping's validity boundary.**

**Where the mapping is valid (validated by outcomes):**

1. **The execution model transfers 1:1.** Grid/CTA/thread ↔ dispatch/workgroup/
   invocation is the same computational shape — a finite grid of independent blocks,
   each a finite lane set with barriers. Every indexing law in this project (Q/K/V
   byte laws, the O cell law `row·HSV·ne1 + head·HSV + d`, loop bounds) was derived
   in the mapped vocabulary and held on all three device stacks. `Cm2Instance.lean`
   states its index-safety theorems directly in this vocabulary.
2. **The obligation shape transfers.** The seven-obligation decomposition
   (Goal / DataRaceFree / Termination / Structural / Functional / Tolerance)
   enumerated identically for SPIR-V as for PTX, under the same hygiene rules
   (no `sorry`, checked imports). B4's precondition became a theorem
   (`cm2_columns_exceed_kv`) precisely because the probe shape — "write the loop
   bound as a formula, the *intended* bound as a formula, diff them" — was inherited,
   not reinvented.
3. **Barrier semantics transfer conceptually at workgroup scope.** `bar.sync` ↔
   `OpControlBarrier` is a true concept mapping; the `WGMem` layer in `Lanes.lean`
   (`wgStore_not_yet_visible`, `wgBarrier_makes_visible`, `stageFill_barrier_reads`)
   formalizes exactly the mapped concept. The concept survived; the formalization was
   rebuilt (§0.1).
4. **Subgroup ops transfer *when queried, not assumed*.** The warp↔subgroup line held
   on NVIDIA (32) and AMD RADV, and its failure mode when *assumed* — Intel disables
   subgroups (`disable_subgroups=true`) and takes the scalar path — is exactly why
   the probe carries `--required-subgroup` and the `ScalarTuning` theorems exist.
   The mapping's one conditional row is the reason that tooling exists.
5. **The bug-class taxonomy transfers across ecosystems.** Bound/tail (A2 ↔ B4 ↔ H2
   ↔ upstream DeepGEMM #524 / FA2 #3190), validation (A3 ↔ B3/B5/H7 ↔ FA2
   #3257/#3097), precision contract (B1 ↔ H4 ↔ Triton #12226) — the same probes
   found class instances in SageAttention, xFormers, ggml, the Triton tutorial, and
   (via the upstream table) FlashAttention/DeepGEMM/Liger. See **Upstream analogues**
   below.

**Where the mapping breaks (honest gaps):**

1. **Instruction semantics did not transfer — and that was the right call.**
   `PtxSem.Semantics` was rebuilt as `SpirvFA`, not imported. PTX rounding/flush
   modifiers (`.rn`, `.ftz`) have no SPIR-V counterpart; SPIR-V FP semantics depend
   on capability + driver. The cm2 campaign confirmed this from the other direction:
   the mission brief assumed an f32 O accumulator; spvasm showed
   `%1842 = OpTypeCooperativeMatrixKHR %half … MatrixAccumulator` (f16). A mapping
   that carried PTX tensor-core assumptions across would have predicted wrong.
2. **MMA ≠ cooperative matrix: layouts do not transfer.** PTX `mma`/`wgmma`/`tcgen05`
   have architecture-fixed fragment layouts; Vulkan coopmat layouts are
   implementation-defined — so the physical lane mapping is kept opaque and only
   algebraic properties are proved (`mulAddKHR_eq`, `fragRun_normalized`
   offset-cancellation). The ≤2-ulp residuals that are "provably not any uniform
   IEEE f16 reduction" are exactly the spec's "implementation-dependent order" — no
   source-level mapping closes that gap; only measurement characterizes it.
3. **Driver lowering is invisible to both models.** B2 lives below PTX *and* below
   SPIR-V: ACO lowers `1/Lf` to an approximate reciprocal (~2^-13 relative,
   systematically low). The mapping maps what code *says*, not what the machine
   *does*. This is the mapping's largest honest gap, and B2 is its proof of
   existence: unfindable by proof transfer, findable only by measurement (the
   33-fixture `Lf` sweep).
4. **UB consequences *and* driver failure modes are device properties, not code
   properties.** B5 (`iq2/0`) is UB in code on every stack; its *consequence* diverges
   (NVIDIA: `VK_ERROR_DEVICE_LOST`; RADV: `VK_SUCCESS` + deterministic outputs, scalar
   and cm1). No mapping — PTX or SPIR-V — predicts which stack wedges. The Mesa client
   crash (§0.5) is the same lesson one layer up: the driver's failure mode for an
   unsupported extension (SIGSEGV vs clean rejection) is also a device-stack property,
   and the only instrument that finds it is execution. The register entry was narrowed
   accordingly rather than over-claiming.
5. **The memory model was rebuilt, not mapped.** PTX's scoped model
   (`.relaxed`/`.acq_rel`, proxy fences for async copies) vs Vulkan's (execution/
   memory barriers, queue-family ownership): conceptually compatible at workgroup
   scope, formally different. The `WGMem` layer proves the workgroup-scope fragment
   from scratch; queue-family ownership and cross-queue sync are out of scope
   (single-queue probe) — an honest open item.
6. **What the mapping never provided** (`PTX-TO-VULKAN-MAP.md` §5 "Where Task A
   outputs help (and do not)"): SPIR-V instruction semantics, descriptor/push-
   constant binding proofs, emitted-binary evidence. All three were rebuilt in
   Task B. The mapping's value is vocabulary + checklist + obligation shape.

**Verdict.** The mapping is valid as *structure* — vocabulary, obligation shape,
class taxonomy, process — and invalid as *semantics* — instruction meaning, FP
rounding, fragment layout, memory model, UB consequences. The 17 bugs partition
exactly along that line: B3/B4 (and audit-class A2/H2) were found by transferred
structural argument; B1/B2/B5 required device measurement no mapping could have
predicted. And the three bug classes with *no* upstream analogue (B2 driver
lowering, H1 cache-key identity, H6 hardware-tier budget — see **Upstream
analogues**) are precisely the classes the mapping could not have anticipated. The
honest formulation: **the mapping transferred the questions, not the answers.** Every
answer was re-derived from emitted binaries + live devices — which is why the method
scales to new targets (the wave-2 Triton audit) without the mapping carrying false
confidence.

---

## A. Attention-ecosystem audit bugs (wave 1, 2026-12-24)

### A1. SageAttention — fully-masked rows attend to all keys

**How it was found.** A mask has one job: make a masked key contribute exactly zero
probability. The canonical way is `-inf`, because `exp(-inf) = 0`. Auditing
`sageattention/triton/attn_qk_int8_per_block.py` we asked the only question that
matters for a mask: *what constant does the code actually add?* It adds `-1.0e6` —
a finite number. A finite penalty is not a mask; it is a very large negative score,
and "very large" is only large *relative to the row's other entries*. That one
observation splits into two failure modes, and both were confirmed by execution.

**Chain of proof.**
1. **Code**: `attn_qk_int8_per_block.py:49,53` — `qk = qk + tl.where(mask, 0, -1.0e6)`,
   added *before* the running max `m_ij = tl.maximum(m_i, tl.max(qk, 1))`.
2. **Mechanism 1 (leak)**: for a fully-masked row every score is `qk − 1e6`. The
   online softmax subtracts the row max, so the relative weights are unchanged — the
   row attends to **all** keys with the same relative weights it would have had with
   *no* mask. A finite penalty cancels in `qk − m_ij`; only `-inf` survives it as a
   hard zero.
3. **Mechanism 2 (NaN)**: if the mask is `-inf` instead, a fully-masked row computes
   `(-inf) − (-inf) = NaN` when subtracting the running max, poisoning the row. The
   two mechanisms are two sides of the same coin: the mask constant is chosen wrong
   for the row type it must handle.
4. **Repro (NumPy port + GPU)**: our port reproduces row-norm 8.18 vs reference 0
   for the leak; on the RTX 3060 the bool-mask leak gives mean output 0.3408 vs
   SDPA's 0.0 — *exactly* the value upstream reporter cervoliu observed in Sage#419
   (filed 2026-12-08, pre-dates our audit). The float `-inf` variant gives 64/64 NaN.
5. **Independent corroboration**: Sage#419 documents both variants with a GPU repro
   on an RTX PRO 6000. Our audit *under-reported* this file initially (we claimed
   only the leak); the issue made us check the `-inf` path too — evidence that
   independent reports are a bug-finding instrument, not just confirmation.

**Lean theorems (chain).** None — found by audit (source review + fp64/SDPA-oracle differential), corroborated independently by Sage#419. The Lean system's role is method inheritance only: the obligation set (bounds/validation/tolerance) is Task A's.

**Hardware model.** Hardware-independent algorithmic defect: any IEEE hardware executing the kernel exhibits it (reproduced on RTX 3060). Not a device quirk — the mask constant is wrong.

**Why the code is wrong.** `tl.where(mask, 0, -1.0e6)` *adds* a finite constant.
Addition of a finite constant is not idempotent under the softmax's max-subtraction:
`exp((qk−1e6) − (m−1e6)) = exp(qk − m)`. The penalty disappears from every weight,
masked or not. The code's own intent (per docstring and per SDPA semantics: a masked
key gets zero probability) is violated for exactly the rows that are *fully* masked —
the rows where a user most expects a well-defined answer (zero or error), and gets a
plausible-looking wrong one. Silent wrongness is the worst class of bug.

**Proposed fix** (mirrors Sage#419's suggested fix): use `-inf`, and make the
fully-masked row well-defined by guarding the max:
```python
qk = tl.where(mask, qk, float("-inf"))
m_ij = tl.maximum(m_i, tl.max(qk, 1))
safe_m = tl.where(m_ij == float("-inf"), 1.0, m_ij)   # avoid (-inf)-(-inf)=NaN
p = tl.where(m_ij[:, None] == float("-inf"), 0.0, tl.math.exp2(qk - safe_m[:, None]))
```
plus the matching `alpha` guard for `m_i − m_ij`, and a final
`acc / tl.where(l_i > 0, l_i, 1.0)` so a fully-masked row yields 0.

**Why the fix is correct.** With `-inf`, `exp(-inf − m) = 0` for every finite `m`,
so masked keys contribute *exactly* zero — the leak mechanism is dead by
construction, not by tuning. The only new hazard `-inf` introduces is the NaN of
`(-inf) − (-inf)` on fully-masked rows; the `safe_m` guard removes that hazard by
replacing the indeterminate form with a defined value (0 probability) *before* any
arithmetic that could produce NaN. Each guarded expression is now a total function on
its inputs: for every row, `p` is finite, `l_i ≥ 0`, and the final division is by a
non-zero denominator. This is the same convention PyTorch SDPA uses for fully-masked
rows (output 0), so the fix restores cross-implementation agreement — which our
repro then *measured* (test1 goes from 0.3408 to matching SDPA).

### A2. SageAttention — causal Triton OOB `k_scale` load

**How it was found.** The causal kernel walks KV in two stages (STAGE 1: fully-unmasked
tiles below the diagonal; STAGE 2: the diagonal band where the causal mask applies).
Stage 2's loop bound `hi` decides how far the walk goes. We wrote the bound down as a
formula, wrote the *intended* bound down as a formula, and diffed them: the code uses
`hi = (start_m + 1) * BLOCK_M` with no clamp to `kv_len`, so for sequence lengths that
are not a multiple of BLOCK_M the last tile walks past the end of the KV tensor. The
`k` load *is* masked; the `k_scale` load is **unmasked** — so the out-of-range walk
reads real memory (the scale tensor) out of bounds. Whether that memory is zero, junk,
or NaN depends on the allocator: this is spec-UB whose *observed* magnitude is
allocator luck.

**Chain of proof.**
1. **Code**: `attn_qk_int8_per_block_causal.py:31,40` — STAGE-2 `hi` unclamped;
   `k_scale = tl.load(K_scale_ptr)` unmasked while the `k` load is masked.
2. **Exhaustive index check** (our own, not a GPU run): for every `S` in 1..1024 we
   enumerated which (tile, lane) pairs address `k_scale` past the tensor. Condition:
   `1 <= S % 128 <= 64` — 512 of 1024 lengths affected, *including S=64*.
3. **GPU repro**: S=64 → 4096/4096 NaNs on the RTX 3060 (NaN scale × masked-0
   poisons the whole tile); S=128 control is clean, exactly as the index condition
   predicts. The predicted *shape* of the failure (all-NaN tile at S=64, clean at
   S=128) matched observation before we ran it — the index check made the GPU run a
   confirmation, not an exploration.
4. **Independent corroboration**: Sage#418 (cervoliu, 2026-12-07, pre-dates our
   audit) reports the same condition with a GPU repro, and covers the `_varlen`
   sibling file too.

**Lean theorems (chain).** None in discovery — but the *same class* as B4: the bounds/tail argument that `cm2_columns_exceed_kv` (`Cm2Instance.lean:127`) machine-checks for ggml is the argument this bug needed (claimed bound vs intended bound, diffed).

**Hardware model.** Hardware-independent UB read; the *magnitude* of the leak is allocator-dependent (what memory follows the tensor), which is why the fix must be a bound argument, not a value fix.

**Why the code is wrong.** Two independent defects compose: (a) the loop bound is a
*tile* bound, not a *tensor* bound — `(start_m+1)*BLOCK_M` can exceed `kv_len`, and
no `tl.minimum(..., kv_len)` clamps it; (b) the scale load trusts the bound instead of
masking it. Either defect alone would be survivable (a masked load of junk scale, or a
short walk); together they read memory that does not belong to the tensor and fold it
into a product that NaNs the tile.

**Proposed fix** (mirrors Sage#418):
```python
lo = start_m * BLOCK_M
hi = tl.minimum((start_m + 1) * BLOCK_M, kv_len)   # never walk past kv_len
```
in both causal files (and `_varlen`). Optionally also mask the `k_scale` load — the
clamp alone makes it in-bounds, but a masked load is defense in depth.

**Why the fix is correct.** The clamp makes the loop bound a *proved* bound: for every
tile, `hi <= kv_len`, so every addressed `k`/`k_scale` index is `< kv_len` — the
out-of-bounds address set is empty *by construction*, for every sequence length, not
just the ones we tested. The exhaustive index check that found the bug becomes the
proof checker for the fix: re-run it against the clamped bound and the affected set is
empty for all 1024 lengths. Correctness here is a bound argument, and bounds arguments
are checkable mechanically — which is why we trust the fix more than we trust a
"looks fixed" diff.

### A3. SageAttention — varlen/CUDA causal missing `qo_len == kv_len` validation

**How it was found.** Causal attention has an alignment convention: the mask is
bottom-right when `qo_len != kv_len` (decode: query attends to the *end* of the KV),
top-left when equal (train: query attends to the *prefix*). The varlen kernel implements
only top-left. The non-varlen Triton causal kernel *asserts* the precondition
(`attn_qk_int8_per_block_causal.py:150`); the varlen file has **zero** asserts, and
`core.py` states the precondition only in docstrings (6×). We classified this by
diffing the assert inventory across the family: exactly one assert exists, and it is
absent from the varlen and CUDA paths.

**Chain of proof.**
1. **Code**: grep over the SageAttention Triton family — one assert, non-varlen
   causal only; varlen + CUDA causal entry points have none.
2. **Contract**: `core.py` docstrings state "Only applicable when qo_len == kv_len"
   — the precondition is *documented*, so violating it is user error, but the library's
   job is to reject it loudly, which it does in one path and not the others.
3. **Repro**: decode-shaped input (q=1, kv=8) through the varlen path stays silent and
   applies a top-left mask: row 0 allows 1 key where SDPA's bottom-right convention
   allows 8 (mask-table diff: our top-left `+10.0` vs bottom-right expectation
   `-7.5`). The non-varlen sibling asserts — the control that proves the guard exists
   and works where present.

**Lean theorems (chain).** None — audit-found (validation class). Same family as B3/B5: a documented precondition with no runtime guard.

**Hardware model.** Hardware-independent: the missing check is host-side; no device exhibits different behaviour.

**Why the code is wrong.** A documented precondition with no runtime enforcement is a
silent-wrongness generator: the kernel computes a *valid* top-left causal mask for a
shape where the user meant bottom-right. The output is plausible (same shape, finite
values, wrong semantics), so nothing downstream complains. The inconsistency across
paths (Triton non-varlen asserts; varlen and CUDA don't) is itself the proof that the
guard was intended and simply never ported.

**Proposed fix** (ours):
```python
for i in range(cu_seqlens_q.shape[0] - 1):
    qo = int(cu_seqlens_q[i + 1] - cu_seqlens_q[i])
    kv = int(cu_seqlens_k[i + 1] - cu_seqlens_k[i])
    assert qo == kv, "qo_len and kv_len must be equal for causal attention"
```
in the varlen `forward()` and the CUDA causal entry point. If decode-shaped causal
(`qo != kv`) is ever *wanted*, the correct feature is bottom-right alignment
(`offs_n >= offs_m + kv_len - qo_len`) — a deliberate change, not a silent one.

**Why the fix is correct.** The assert converts the silent-wrong class into the
loud-error class: every input that would have produced wrong semantics now raises at
the boundary, and every input that passes satisfies the documented contract under which
the kernel's mask math is correct. Correctness reduces to the contract: given
`qo == kv`, top-left == bottom-right, so the existing mask math is right; given
`qo != kv`, the user gets an error instead of a wrong answer. The fix cannot make a
valid input invalid (the asserted condition is exactly the documented one), so it is
safe by construction.

### A4. xFormers — `unbind(dim=-1)` wrong strides

**How it was found.** `unbind`/`stack_or_none` in `xformers/ops/unbind.py` compute
output strides by hand (`get_stack_strides` + `as_strided`) instead of delegating to
`torch.stack`. Hand-rolled stride math has to reproduce `torch.stack`'s
negative-dimension normalization; we diffed the two implementations and the hand-rolled
one was missing it. The guard is `if dim > ndim: return None` — with `dim = -1` and
`ndim` small, `-1 > ndim` is false, so the code proceeds with `dim = -1` *as an index
into stride arithmetic that assumes a normalized dim*.

**Chain of proof.**
1. **Code**: `unbind.py:21,66` — no `dim < 0` normalization before stride computation.
2. **Repro (CPU, deterministic)**: `unbind(tensors, dim=-1)` gives shape `(3,2)`
   where `torch.stack` gives `(2,3)`; backward raises `IndexError`; the column-slice
   strides case gives strides `(1,6,1)` → 12/16 elements wrong. All three modes
   reproduce on CPU — no GPU needed, which is why this one was cheap to confirm.
3. **Contrast**: MSLK's vendored copy of the same file *contains* the normalization —
   the bug is that xformers ships a stale local copy of a file that was fixed upstream
   (main moved to `meta-pytorch/MSLK`; PyPI `mslk` is an empty placeholder, so plain
   `pip install xformers` yields a package whose attention ops warn-and-noop).
4. **Independent corroboration**: xformers#1417 (ZainnQureshii, 2026-11-11) — wrong
   shape `[3,2]` vs correct `[2,3]`, CPU repro; pre-dates our audit. The same issue
   thread independently confirms the `mslk` packaging trap (A6 note).

**Lean theorems.** None — audit-found; CPU-only bug (stride math), reproduced on CPU.

**Hardware model.** None relevant — the defect is in stride computation, independent of GPU.

**Why the code is wrong.** `torch.stack` normalizes negative dims (`dim + ndim + 1`)
before computing output layout; the hand-rolled version does not, so `dim=-1` flows
into stride arithmetic as a raw negative index. The result is a tensor with
scrambled strides: `as_strided` happily materializes *some* memory layout, so the
op returns a wrong-shaped / wrong-strided tensor instead of raising — silent wrongness
again, plus an `IndexError` in backward when the scrambled strides are indexed.

**Proposed fix** (ours; aligns with xformers#1417):
```python
def get_stack_strides(tensors, dim):
    if len(tensors) <= 1:
        return None
    ndim = tensors[0].ndim
    dim = dim + ndim + 1 if dim < 0 else dim     # normalize like torch.stack
    if dim > ndim:
        return None
```
and the same normalization in `_stack_or_none_fw` before `input_shape.insert`.
`_Unbind.backward` and `_StackOrNone.backward` are fixed transitively (both route
through these two functions). Regression tests: `dim=-1` backward on a 1-D tensor,
`stack_or_none` shape vs `torch.stack`, column-slice strides.

**Why the fix is correct.** After normalization, `dim` is in `[0, ndim]` — the exact
domain `torch.stack`'s own stride computation assumes. The fix makes the hand-rolled
path *extensionally equal* to `torch.stack` on every input the library accepts: same
shape, same strides, same values, for all `dim` including negatives. The proof is a
case split: `dim >= 0` is unchanged by the normalization (identity), `dim < 0` maps to
`dim + ndim + 1`, which is precisely torch's convention — so the two implementations
agree on every input, and agreement with `torch.stack` is the specification. The
regression tests then *measure* the agreement rather than asserting it.

### A5. SageAttention — undefined masked lanes poison quant scales

**How it was found.** Quantization kernels load a block of activations with a tail
mask (`offs_n < L`) and then reduce: `scale = tl.max(tl.abs(x)) / 127.`. Triton
documents masked lanes loaded *without* `other=` as **undefined** — the hardware may
leave anything in them. The reduction `tl.max` then consumes undefined values. We
checked all six quant kernels for the `other=` argument: five lack it, and
`quant_per_block` additionally lacks the zero-scale epsilon its `quant_per_thread`
sibling has.

**Chain of proof.**
1. **Code**: `quant_per_block.py:39,42` (+ five siblings) — `tl.load(..., mask=...)`
   with no `other=`; `quant_per_block` has no `+1e-7` epsilon.
2. **Semantics repro (NumPy port)**: with undefined tail lanes the port produces
   scales of 7.9e27 or NaN vs true 0.019 — i.e., the scale is arbitrary, exactly as
   the spec's "undefined" predicts.
3. **GPU repro (A5a)**: all-zero input block → in-kernel `0/0` → scale `== 0.0` in
   4/4 cases (the missing epsilon is *executed*, not just read). A5b (undefined-lane
   garbage) did **not** produce visible garbage on this run — the allocator happened
   to return zeros — so A5b stays spec-UB with an honest caveat: *nobody has yet
   demonstrated the on-hardware magnitude*; the spec violation is certain, the impact
   is allocator-dependent.
4. **Independent corroboration**: Sage#423 (xfluxor, 2026-12-20) reports the same
   root cause across all six kernels by source inspection (explicitly "not executed in
   a live runtime" — same epistemic status as our A5b).

**Lean theorems.** None — audit-found; corroborated independently by Sage#423. Spec-UB class (masked lanes undefined), same family as B5's UB-but-no-guard pattern.

**Hardware model.** Hardware-independent in kind (Triton makes no promise about masked-lane contents); the *magnitude* is allocator-dependent — spec-UB, stated per bug.

**Why the code is wrong.** Two spec violations compose: (a) reading masked lanes
without `other=` consumes *undefined* values — Triton makes no promise what is in
them, so `tl.max` over the block is over a set that includes garbage; (b) with an
all-zero block, `scale = 0/127 = 0`, and the subsequent dequant divides by the scale →
`0/0 = NaN` (or, on hardware where `NaN.to(int8)` happens to yield benign bits, a
*scale of 0* that silently zeroes the block). The epsilon exists in the per-thread
sibling — proof the authors knew about (b) — but was not ported to the per-block
kernels.

**Proposed fix** (ours; aligns with Sage#423):
```python
x = tl.load(input_ptrs, mask=offs_n[:, None] < L, other=0.0)   # all six kernels
scale = tl.max(tl.abs(x)) / 127. + 1e-7                        # per_block kernels
```

**Why the fix is correct.** `other=0.0` makes every lane of the loaded block a
*defined* value (0), so `tl.max(tl.abs(x))` is a maximum over a defined finite set —
the undefined-behavior class is eliminated at the load, which is the only place the
garbage could enter. The epsilon makes the scale strictly positive for every input
(including the all-zero block), so the dequant division `x/scale` has a non-zero
denominator by construction: `0/0` becomes unreachable. Both fixes are *domain* fixes,
not value fixes — they enlarge the set of defined inputs to "everything the kernel can
be called with," which is exactly what a quantization entry point must guarantee. The
cost is one addition per block (negligible) and a ≤1e-7 scale bias on all-zero blocks
(which are degenerate anyway).

### A6. Lower-severity audit notes (bundled)

- **smooth_v mean diluted by ceil-16 padding** (`fused.cu:334,380`): the mean divides
  by the *padded* block length instead of the valid count → up to **47% bias at
  kv=17**. Fix: accumulate `n_valid` (masked) alongside the sum; `mean = sum(x*valid)/n_valid`.
  Correctness: the denominator becomes the count of actually-contributing elements, so
  the estimator is the true mean for every kv, padded or not.
- **sm89 missing LSE tile-guard** that sm80/sm90 have: port the guard (skip/zero LSE
  writes for tiles outside the kv range). Correctness: identical guard semantics across
  arch paths — the sm80/sm90 kernels are the reference implementation of the guard.
- **Sage CUDA int32 strides** (same class as their already-fixed Triton int64 bug) and
  **MSLK split-k int32 page-idx multiply** (latent): widen to int64 where
  `page_idx * page_size` can overflow 2^31. Correctness: int64 arithmetic cannot wrap
  for any addressable allocation; the Triton side was already fixed this way upstream,
  so the pattern is proven in-tree.
- **`mslk` packaging trap**: `pip install xformers` yields a package whose attention
  ops warn-and-noop (main moved to `meta-pytorch/MSLK`; PyPI `mslk` is an empty
  placeholder). Fix: publish real `mslk` wheels, or keep kernels inside xformers; until
  then make `xformers.ops` *raise* with an install hint instead of a soft warning.
  Correctness: a loud failure at import beats a silent no-op at call time — the failure
  mode becomes visible to the first user, not the last.

---

## B. ggml Vulkan flash-attention (live + model campaign)

These five bugs were found by the project's core method: a **bit-faithful Python model**
of the emitted SPIR-V (`live/shader_model.py`, `live/cm2_model.py`) predicts every output
cell; the **live GPU** (Vulkan probe) either agrees or doesn't. Agreement is the null
hypothesis; *divergence between model and device, or between two devices, is the bug
detector*. Because the model is written from the SPIR-V text (not from intent), a
device that disagrees with the model is wrong about the model's semantics, and a model
that disagrees with *itself* across devices localizes the disagreement to one stage.

### B1. "f32acc" path stores f16-quantized outputs

**How it was found.** The shader variant named `f32acc` advertises f32 accumulation *and*
f32 output. The model computes the normalize stage in two ways — once in f16 (what the
SPIR-V actually does), once in f32 (what the name promises) — and the device outputs
landed on the **f16 grid** in both cases: every output cell was exactly representable in
f16, i.e. the "f32" output carried f16 precision. The divergence was not model-vs-device
but *contract-vs-implementation*: the declared output type says one thing, the emitted
`OpFConvert %half` at the store says another.

**Chain of proof.**
1. **Code**: `references/full/flash_attn.comp:815-822` — `Lfrcp[r]` is computed and
   stored as `FLOAT_TYPE` (f16 in the f32acc variant's store path), and
   `Of[r][d] *= FLOAT_TYPE(Lfrcp[r])` scales by an f16-rounded reciprocal *before* the
   f32 store. The f32 contract is broken one conversion early.
2. **Model**: `shader_model.py` reproduces the f16 grid exactly — predicted outputs are
   bit-identical to device outputs cell-for-cell (19/22 rows RNE-exact; the 3 residuals
   are B2, not B1).
3. **Device**: `bugs-reproduced/test6_ggml_vulkan.py` demonstrates the f16-grid property
   on **three** stacks: Intel UHD 630 (Mesa), NVIDIA RTX 3060 (proprietary), AMD Radeon
   780M (RADV, Mesa 23.2.1 *and* 25.2.8). Output error ≤ 8616 f32-ULPs vs the f32
   contract.
4. **Cross-vendor agreement is the evidence**: three unrelated driver stacks producing
   the *same* wrong values proves the wrongness is in the shared emitted sequence, not in
   one driver's bug. This is the strongest form of evidence available short of a spec
   violation by the device vendor.

**Lean theorems (chain).** `emittedImplementsModel_canonical`/`_row2`/`_nvidiaScalar_canonical`/`_nvidiaScalar_row2` (`Tolerance.lean:249-278`, `native_decide`) prove `Run = RunModel` for four concrete instances; `RunModel_eq_SpecFA_concrete` (`Functional.lean:190`) proves the model *is* correct attention. Chained: the model is exonerated, so the f16-grid outputs are inherent to the emitted sequence — certified, not guessed.

**Hardware model.** All three stacks (Intel i915/ANV, NVIDIA proprietary, AMD RADV) produce *identical* outputs because no hardware misbehaves: each faithfully executes the same `OpFConvert %half` (RTE per spec). The bug is the contract, and every spec-compliant device exhibits it identically.

**Why the code is wrong.** The variant is named `f32acc` and its buffer descriptor
declares f32 output; users (and ggml's graph compiler) allocate f32 storage and expect
f32 precision. The implementation funnels the normalization through an f16 reciprocal
(`FLOAT_TYPE(Lfrcp)`), so the advertised precision does not exist: every output is
quantized to the f16 grid regardless of the declared type. It is a *contract* bug, not
an arithmetic bug — the arithmetic is correct f16 arithmetic.

**Proposed fix** (ours): widen *before* the reciprocal on the f32acc path:
```c
Of    = ACC_TYPE(Of) * ACC_TYPE(eMf);          // f32 scale
Lfrcp = ACC_TYPE(1.0f) / ACC_TYPE(Lf);        // f32 reciprocal
data_o[...] = D_TYPE(Of * Lfrcp);              // store widened f32
```
(the f16acc variant is unchanged — its contract is f16 and it meets it).

**Why the fix is correct.** After the fix, every arithmetic step on the f32acc path is
f32: the reciprocal is computed in f32 (correctly rounded per IEEE-754 RTE, which f32
division guarantees), the scale multiply is f32, and the store is f32→f32 (exact). The
output error therefore drops from "f16 quantization" (≤ 8616 f32-ULPs, grid-valued) to
"f32 rounding distance" (≤ 0.5 ULP per op) — the property the contract promises. The
fix is *verified by re-running the same measurement*: test6's f16-grid check must flip
from "outputs on f16 grid" to "outputs not on f16 grid" (i.e., carrying f32-only
values). The alternative fix (declare the output f16) would make contract match
reality but changes ggml's public behavior; widen-first is preferred because it makes
reality match the contract that downstream code already relies on.

### B2. `Lfrcp → OpFConvert %half` rounding anomaly — REPRODUCED; root cause characterized on RADV (~2^-13 approximate reciprocal)

**How it was found.** The bit-faithful model predicted every output cell with RNE
(round-to-nearest-even) semantics; the device agreed on 19/22 campaign rows and
disagreed on 3 (the `[0, -2]` score rows `neg`/`negswap`/`negv21`) by one to two f16 ULPs in a specific pattern: the model's predicted
`1/Lf` for `Lf = 1048.576`-ish intermediates was RNE-correct, the device's was
**RTZ-like** (`0.1039428711` vs RNE `0.1040649414`). A one-to-two-ULP disagreement that is
*systematic* (same direction, same site) is not noise — it is a rounding-mode
anomaly at one instruction site: the `OpFConvert %half` of the reciprocal.

**Chain of proof.**
1. **Model vs device**: `shader_model.py` computes `Lfrcp` in f32 then converts; the
   device's converted value differs by 1 f16 ULP on discriminating rows
   (`disc1-4`, `ndisc1-3`, `negswap`, `negv21` — all regenerable from tracked code via
   `live/mkfixtures.py`, rows added 2026-12-24).
2. **Site isolation**: the Q8 dequant `d*qs` multiply rounds RNE correctly on the same
   drivers, so the anomaly is specific to the `OpFConvert %half` of `1/Lf` — not a
   blanket "driver rounds differently" story.
3. **Cross-stack**: reproduced bit-identically on Mesa/Intel, Mesa/AMD RADV (both Mesa
   23.2.1 and 25.2.8), and NVIDIA proprietary — three stacks, two vendors, one wrong
   value. Shared-emitted-sequence conclusion, same logic as B1.
4. **Root cause characterized on RADV** (user's `40f4e27`, FINDINGS §8.13): the
   f16 conversion *is* RNE; the **f32 reciprocal `1/Lf` itself** is computed by the
   ACO/RADV lowering at ~2^-13 relative precision (approximate reciprocal,
   systematically low). The 33-fixture sweep (`run_amd_radv_b2_sweep_in_podman.sh`)
   shows one sharp threshold — rows with `rel >= 1.50e-4` match RNE (9/33), rows with
   `rel <= 1.19e-4` match truncation (24/33) — with `2^-13 = 1.2207e-4` exactly in
   the empirical gap `[1.187e-4, 1.501e-4]`, bit-identical on Mesa 23.2.1 and
   25.2.8. "RTZ-like" rows are precisely those whose exact reciprocal sits within
   2^-13 of an f16 midpoint: perturbed below it, they round down, masquerading as
   truncation. True RTZ conversion is ruled out (it would predict RTZ on all 33).
   This also explains the original 22-row campaign: `neg`/`negswap`/`negv21` are all
   `[0,-2]` (`rel = 7.25e-5 < 2^-13`). **Cross-vendor confirmed (2026-12-26,
   §8.15)**: Intel Mesa (ANV) and NVIDIA proprietary show the same 2^-13 threshold
   bit-identically (33/33 rows, same 9 RNE / 24 TRUNC split) — a vendor-specific
   lowering bug is ruled out; the remaining question is spec-forced vs modelling
   assumption (discriminating test: sweep `Lf` itself around f16 midpoints).
   ACO disassembly of the division site remains optional confirmation.

**Lean theorems (chain).** Exact-`Rat` value semantics (`ASSUMPTIONS.md` §5) + `RunModel_eq_SpecFA_concrete` define the RNE expectation the device violates. **No theorem resolves B2** — the FP envelope (`RunFP`/`tolerance`) is `[open]` (§6); B2 is the empirical evidence for why it must be closed.

**Hardware model.** Three stacks / two vendors agree on the same value → the anomaly rides the shared emitted sequence, not one vendor's hardware. On RADV the owning layer is now identified: the ACO lowering of `OpFDiv 1.0/Lf` uses an approximate reciprocal at ~2^-13 relative precision (systematically low), and the subsequent f32→f16 conversion is correct RNE — the device is not violating RTE, the *reciprocal value* feeding it is perturbed. Intel Mesa / NVIDIA share the same ~2^-13 reciprocal precision bit-identically (§8.15, 2026-12-26).

**Why the code is wrong.** The emitted sequence asks for an IEEE-exact f32 reciprocal
and an RTE f16 conversion; on RADV the division is lowered to an approximate
reciprocal (~2^-13 relative, systematically low). That is a legal *performance*
choice for the driver, but it makes the shader's output deviate from its declared
semantics whenever the exact `1/Lf` sits within 2^-13 relative of an f16 midpoint —
24/33 sweep rows. The conversion itself is exonerated (RNE, correct); the perturbed
*value* is the mechanism. Whether Intel/NVIDIA use the same approximate reciprocal is
the open question; the cross-stack agreement on identical wrong values makes a common
mechanism the leading hypothesis.

**Proposed fix.**
1. Ship `test6_ggml_vulkan.py` (+ `test7_ggml_vulkan_scalar.py` for B4/B5) as the
   minimal cross-vendor repro; report to Mesa (RADV): the anomaly is an ACO lowering
   choice (approximate reciprocal for `OpFDiv`), not an RTE violation in the
   conversion. Cross-stack agreement points into the shared emitted
   sequence, not one driver.
2. ~~Run the `Lf` sweep~~ **done** (33 fixtures, `run_amd_radv_b2_sweep_in_podman.sh`,
   FINDINGS §8.13): one sharp threshold at ~2^-13 relative, bit-identical on Mesa
   23.2.1 and 25.2.8 — value-dependence confirmed, true RTZ ruled out. Remaining:
   verify whether Intel Mesa / NVIDIA show the same 2^-13 threshold (needs those GPUs;
   the sweep script is parameterized for it), and optional ACO disassembly of the
   division site as confirmation.
3. *Candidate* workaround (unverified): avoid the standalone f32 reciprocal + f16
   conversion of `1/Lf` — normalize by f16 division (`Of / FLOAT_TYPE(Lf)`) or fold the
   reciprocal into the existing `eMf` scaling. Since the perturbation rides on the
   *value* of `1/Lf` (threshold at 2^-13 relative), any path that computes the same
   approximate reciprocal will show the same midpoint behavior; only removing the
   approximate reciprocal (or accepting it) changes the output.
4. The FP envelope obligation (`RunFP`/tolerance) stays `[open]` in Lean until B2's
   threshold is characterized on all three stacks; models and proofs state the
   exception explicitly. A wrong-but-*documented* assumption is manageable; B2 is now
   documented *with a mechanism on one stack* — the register tracks what is and isn't
   verified per vendor.

### B3. `split_kv = 0` → silent all-zero output

**How it was found.** An adversarial config sweep over the push constants (the
`mkfixtures`/probe harness enumerates degenerate knobs) included `split_kv = 0`. The
shader's KV-tile loop bound is derived from `split_kv`; with 0 the loop body never
executes, the accumulator is never written, and the output buffer retains its
initialization value — all zeros — with no error. The model predicts the same zeros
(model and device *agree*, which is how we know it is deterministic semantics, not a
race): the bug is not in the arithmetic but in the **absence of a domain check** —
`split_kv = 0` is a nonsensical configuration that the host happily dispatches.

**Chain of proof.**
1. **Code**: the KV-tile loop bound `k_num` derives from `split_kv`; `split_kv = 0`
   makes the bound 0 → empty loop → accumulator untouched → output = buffer init (0).
2. **Device**: `test6_ggml_vulkan.py` split0 case → all-zero output, reproducibly, on
   Intel + NVIDIA + AMD (B-tier 3/3 in the reference run).
3. **Production context**: ggml's real dispatch never sets `split_kv = 0` — so this is
   a *latent footgun* (any future caller, test, or fuzzer that does will get silent
   zeros), not a live production bug. Classified accordingly.

**Lean theorems (chain).** `whole_module_degenerate_done` (`Semantics.lean:1227`, completion-only) + the fuel-bounded `exec`/`execLanes` semantics *predict* the zeros; model and device agree → deterministic. No theorem finds B3 — the defect is a missing host-side domain check.

**Hardware model.** Hardware-independent: an empty loop yields zeros on every device (reproduced Intel + NVIDIA + AMD).

**Why the code is wrong.** "split_kv = 0" has two plausible readings: "zero chunks"
(nonsense — you cannot split work into zero pieces and still produce output) and "no
splitting" (the useful meaning: one chunk). The shader implements the first reading
silently; the user almost certainly means the second. A silent wrong answer for a
plausible input is the worst failure class, and the fix belongs at the boundary where
the nonsense configuration is created.

**Proposed fix** (ours; host-side):
```c
GGML_ASSERT(p.split_kv != 0 || p.k_num == 1);   // or normalize: if (p.split_kv == 0) p.k_num = 1;
```
**Why the fix is correct.** The assert/normalization makes the empty-loop state
*unreachable*: every dispatched configuration has `k_num >= 1`, so the KV loop executes
at least once and the accumulator is written. Correctness reduces to the loop-bound
argument: with `k_num >= 1` the loop covers the full KV range exactly as in the
non-split case, so the output equals the unsplit computation. Production cannot regress
(it never sets `split_kv = 0`), and the assert converts the silent class into the loud
class for any future caller. The shader-side alternative (`max(k_num, 1)`) would also
work but hides the configuration error instead of surfacing it — the host assert is
preferable because it *documents the invariant* at the point where it can be violated.

### B4. Reads past the logical KV tensor when `KV % Bc != 0` (and `Clamp = 0`)

**How it was found.** The KV column loop rounds the trip count up to a whole `Bc` tile:
`end_j = CEIL_DIV(min(KV, split_kv), Bc)`. With `KV = 100` and `Bc = 64` the loop runs
2 tiles = 128 columns, i.e. 28 columns past the logical KV. Whether that matters depends
on the bounds-check knob: with `Clamp = 0` (`KV_bounds_check` off — the audited
instances) the shader reads the padded columns **from memory past the tensor**. The
twin-fixture method settled it: two fixtures with *identical logical KV* (`kv100` vs
`kv100z`, differing only in what occupies the memory after the tensor) produce
*different* outputs (`1.0` vs `1.1105042695999146`) — proving the extra columns are
really read, not merely addressed.

**Chain of proof.**
1. **Code**: loop bound `CEIL_DIV(min(KV, split_kv), Bc)` + `Clamp = 0` disables the
   per-column bounds check → padded columns index past the tensor.
2. **Twin fixtures**: `kv100`/`kv100z` (same logical KV, different tail memory) →
   different O. If the overrun were benign (zeros, or unused), the twins would agree.
   They don't — the difference *is* the read.
3. **Model**: `live/cm2_model.py` reproduces **both** twin outputs bit-exactly — the
   overrun is deterministic, not a race or uninitialized-memory noise.
4. **Cross-path**: affects FA_SCALAR, FA_COOPMAT2 **and FA_COOPMAT1** alike (same
   loop-bound structure in all three emitted shader families). Cross-device: reproduced
   on RTX 3060 (scalar + cm2) and AMD 780M — scalar (`1.0` vs `1.060546875`) **and
   cm1** (Mesa 25.2.8): the over-read set is exactly {KV : KV % Bc ≠ 0} per module
   (non-flip Bc=64: kv96/100/113 over-read, kv64/128 clean; flip Bc=32: kv100/113
   over-read, kv64/96/128 clean), and Clamp=1 controls suppress it in both modules —
   proving the bounds check is the switch. Production couples `Clamp = !state.aligned`
   (ggml-vulkan.cpp:1585), so ragged KV never reaches the unchecked path in production:
   probe-level exposure, same status as scalar. NV coopmat2 is absent on RADV (platform
   limit), but KHR coopmat gives cm1 a second-vendor tensor-core stack; under Mesa
   23.2.1 the client segfaults on coopmat SPVs instead of rejecting cleanly (§0.5), so
   Mesa 25.2.8 is the cm1 reference.
5. **Production context**: common KV sizes (1024) are `Bc` multiples, so production is
   unaffected *at those sizes* — but any ragged/short KV hits it. Latent, not live.

**Lean theorems (chain).** **`cm2_columns_exceed_kv`** (`Cm2Instance.lean:127`, `omega`) — the bug's precondition *is* the theorem: `(kv+63)/64*64 > kv` whenever `kv % 64 ≠ 0`; complementary `cm2_columns_exact_kv` proves exact coverage when `Bc | KV` (the frozen KV=1024 case). Chain: loop-bound derivation → theorem → twin fixtures differ on device → `cm2_model.py` reproduces both bit-exactly.

**Hardware model.** The *magnitude* is platform-dependent (NVIDIA 1.1105042695999146 vs AMD scalar 1.060546875) because the OOB reads hit different adjacent memory per allocation/driver; the *determinism* is per-platform — which is what makes the twin-fixture argument work.

**Why the code is wrong.** The loop bound is a *tile* bound applied to a *tensor*
without a corresponding per-element guard. Tile-rounded bounds are a performance device
(process whole tiles); correctness requires the guard (`fa_kv_index`) to reject columns
`>= KV`. With `Clamp = 0` the guard is disabled, so the tile bound becomes the only
bound — and it over-reads by up to `Bc - 1` columns. The read itself is UB (Vulkan
memory model: reading outside a bound buffer is undefined), and the observed effect is
deterministic garbage in the output.

**Proposed fix** (ours):
```c
if (fa_kv_index(j * Bc + c, kcol) && kcol < p.KV) { ... read row kcol ... }
```
**Why the fix is correct.** The guard `kcol < p.KV` makes every read *in-bounds by
construction*: the address set of the loop is provably a subset of the tensor's
[0, KV) range, for every KV, every Bc, every split_kv. This is the same bound argument
as A2's clamp — and like A2, it is checkable mechanically: the exhaustive index check
that found B4 (enumerate (tile, lane) → address, assert address < KV) run against the
guarded version yields an empty violation set. The host-side alternative (pad KV up to a
multiple of Bc) would also silence the over-read but changes the tensor layout the host
allocates; the per-column guard fixes the general case including split_kv tiling, so it
is preferred.

### B5. `nek2 > neq2` → integer division by zero → reproducible `VK_ERROR_DEVICE_LOST`

**How it was found.** The adversarial push-constant sweep included the GQA head-count
relationship inverted (`nek2 > neq2`: more KV heads than query heads — impossible in
production, where ggml guarantees K-heads ≤ Q-heads). The shader computes
`rk2 = neq2 / nek2`; with `nek2 > neq2` integer division gives `rk2 = 0`, and the
subsequent `iq2 / rk2` is division by zero — undefined behavior in SPIR-V's integer
semantics. On the RTX 3060 (NVIDIA proprietary) this reproducibly wedges the device:
`VK_ERROR_DEVICE_LOST` (evidence `live/out/div0_ub.log`).

**Chain of proof.**
1. **Code**: `rk2 = neq2 / nek2` with no floor; `iq2 / rk2` divides by the result.
2. **Device**: `nek2 > neq2` push → reproducible `VK_ERROR_DEVICE_LOST` on NVIDIA
   (`div0_ub.log`). Device-lost from a *single dispatch* is about as loud as UB gets.
3. **Cross-device honesty**: on AMD 780M (RADV, Mesa 23.2.1 and 25.2.8) the same push
   does **not** wedge — it returns `VK_SUCCESS` with deterministic outputs
   (`0.125` / `0.028564453125`); the cm1 (KHR coopmat, Mesa 25.2.8) module behaves the
   same — all 8 malformed pushes rc=0, bitwise deterministic (nf nek→`0x3d800000`,
   flip nek→`0x3d7ff6b8`; values differ from scalar's, as expected for a different code
   path). The *UB is present on all stacks*; the *consequence* (wedge vs. benign-looking
   output) is driver-specific. This is why B5's register entry says "reproducible
   device-lost (NVIDIA)" and explicitly notes RADV does not wedge — claiming a universal
   wedge would have been over-claiming.
4. **Production context**: ggml maintains `nek2 <= neq2` as an invariant, so production
   never hits this. It is a *latent* robustness bug: the shader has no guard, and any
   future caller (or a GQA refactor that flips the relationship) turns a config error
   into a device wedge.

**Lean theorems (chain).** **None — honest gap.** The model's integer semantics are total/exact (`ASSUMPTIONS.md` §5: integer ops do not wrap; Lean's `Nat` division-by-zero convention is 0), so the model *cannot exhibit* div-by-zero UB. Discovery was device-only (`div0_ub.log`).

**Hardware model.** The UB is a code property; its *consequence* is implementation-defined: NVIDIA's driver treats the div-by-zero as fatal (device lost), RADV returns `VK_SUCCESS` with deterministic outputs. The register entry was narrowed accordingly rather than over-claiming a universal wedge.

**Why the code is wrong.** Integer division by zero is UB in SPIR-V (and in C, and in
Vulkan's execution model the consequence is implementation-defined: anything from a
defined value, to a device wedge, to a hang). The code computes a ratio that *assumes*
`nek2 <= neq2` without checking it, then divides by it. The invariant holds in
production *by convention* (ggml's head layout), but the shader does not encode the
convention — so the convention is enforced nowhere in the shipped artifact.

**Proposed fix** (ours):
```c
uint32_t rk2 = neq2 / max(nek2, 1u);
rk2 = max(rk2, 1u);
```
plus a host-side `GGML_ASSERT(p.nek2 <= p.neq2)` at push setup.

**Why the fix is correct.** Two independent layers, each sufficient alone:
- The `max(..., 1u)` floor makes the divisor **provably non-zero** for every input, so
  the division is defined (no UB) for every push constant — the UB class is eliminated
  at the arithmetic site, not avoided by hoping callers behave.
- The host assert makes the *invalid configuration* loud at the boundary: ggml already
  maintains `nek2 <= neq2`, so asserting it converts a future violation from a
  device-wedge (UB consequence) into a named config error. The assert cannot fire on
  production inputs (the invariant holds), so it cannot regress anything; it can only
  surface violations that would otherwise be UB.
The combination is belt-and-braces by design: the floor fixes the *semantics* (defined
behavior), the assert fixes the *contract* (invalid inputs are rejected). Either alone
would be an improvement; together they make the bug unreachable in both the shader and
the host.

---

## H. Triton fused-attention tutorial (wave-2 audit, 2026-12-24)

Source: `triton-lang/triton` `python/tutorials/06-fused-attention.py`; environment
torch 2.14.1+cu126 / triton 3.8.0 / RTX 3060. The wave-2 audit agent found these by
differential testing against an independent fp64 NumPy oracle (`repro/wave2/oracle.py`)
plus targeted adversarial inputs; **every H-bug below was then independently re-executed
by the session on this host's RTX 3060 before registration**, and **re-executed a second
time on 2026-12-26** (every registered value reproduced exactly; log:
`bugs-reproduced/repro/wave2/logs/independent-verification-20261226.log`) — the audit's claims were
not taken on trust. Repros: `bugs-reproduced/repro/wave2/`; audited file:
`bugs-reproduced/vendor/triton/06-fused-attention.py`.

### H1. Autotune cache key omits `STAGE` → causal fwd silently wrong after a non-causal autotune

**How it was found.** Triton's autotuner caches a tuned config per `key=[...]`. The
tutorial's key is `["N_CTX","HEAD_DIM","FP8_OUTPUT","warp_specialize"]` (`:174`) — it
does **not** include `STAGE`, the compile-time constant that selects causal vs
non-causal codegen. Autotuning runs the *causal* kernel first in the tutorial's own
`test_op`; if a later *non-causal* call (or the reverse order) reuses the cached config
without re-pruning, a config legal for one stage is applied to the other. We found it by
reading the key list against the set of compile-time constants the kernel actually
branches on: `STAGE` is a `tl.constexpr` that changes the mask logic, yet it is absent
from the cache key.

**Chain of proof.**
1. **Code**: `06-fused-attention.py:174` — key omits `STAGE`; triton's autotuner only
   prunes configs on a cache *miss*, so a hit with a different `STAGE` reuses the
   non-causal-tuned config (e.g. `BLOCK_M < BLOCK_N`) for the causal kernel.
2. **Mechanism**: with `BLOCK_M < BLOCK_N`, the causal off-band loop
   (`STAGE == 1` tiles fully below the diagonal) steps `BLOCK_N` at a time and its
   last iteration crosses the diagonal *unmasked* — future keys leak into the softmax.
3. **Re-executed here**: forcing the `(64,128)` config (BLOCK_M=64 < BLOCK_N=128) for
   the causal call gives max_err **1.116**; the same config on the non-causal call is
   fine (9.8e-4) — the error is a function of (config, stage), exactly as the missing
   key predicts.
4. **Independent corroboration**: open upstream **PR #12495** (EthanZhong02,
   2026-10-26, unmerged at HEAD) describes the identical root cause with an RTX 3090
   repro — pre-dates our audit, on a different GPU, found independently. We add the
   exact key line and a deterministic forced-cache repro on a second GPU.

**Lean theorems.** None — wave-2 audit-found (forced-cache repro); independently corroborated by triton PR #12495.

**Hardware model.** Hardware-independent (autotuner cache-key semantics); reproduced on RTX 3060, PR on RTX 3090.

**Why the code is wrong.** The autotune cache key is a *hash of everything that changes
the kernel's meaning*. `STAGE` changes the meaning (causal vs non-causal mask logic);
omitting it from the key means the cache can serve a config tuned for one meaning to a
call with another. The failure is silent because the config is *legal* (it compiles, it
runs, the shapes are right) — only the semantics are wrong. This is the cache-key class
of bug: the tuning infrastructure trusts the key list to be complete, and the key list
is hand-maintained.

**Proposed fix** (the one PR #12495 proposes, independently):
```python
@triton.autotune(configs=[...], key=["N_CTX","HEAD_DIM","FP8_OUTPUT","warp_specialize","STAGE"])
```
**Why the fix is correct.** Adding `STAGE` to the key makes the cache key a *complete*
invariant of the compiled kernel: two calls share a cache entry only if every
compile-time constant that affects codegen matches. Triton's autotuner then prunes
per-key, so a causal call can never reuse a non-causal-tuned config — the missing
semantic dimension is now part of the identity. Correctness here is a *completeness
argument* over the key set, and it is mechanically checkable: enumerate the `tl.constexpr`
parameters the kernel branches on (`STAGE`, `BLOCK_M/N`, `HEAD_DIM`, ...) and verify
each is either in the key or compile-time-fixed per call site. PR #12495's existence
means the triton maintainers have an independent fix pending; ours corroborates it on a
second GPU and adds the deterministic forced-cache repro.

### H2. `N_CTX % BLOCK_M != 0` → OOB writes + head/batch aliasing + fake-key dilution

**How it was found.** The tutorial's forward epilogue stores the LSE row and the output
tile with **unmasked** stores (`:244-245`: `tl.store(m_ptrs, m_i)` and `desc_o.store`).
When `N_CTX` is not a
multiple of `BLOCK_M`, the last M-tile is partial; the unmasked store writes the full
tile, i.e. rows past the end of the `M` tensor. We found it by asking the only question
that matters for a tile store: *what masks the store?* Nothing does. Then we measured
the consequence three ways (guard floats around the output buffer, head-pair aliasing,
batch aliasing) and all three reproduced.

**Chain of proof.**
1. **Code**: `:244-245` — epilogue `tl.store(m_ptrs, m_i)` (LSE, `:244`) and
   `desc_o.store([qo_offset_y, 0], acc)` (output, `:245`), neither masked with
   `offs_m < N_CTX`; the descriptor store has no per-head/per-batch bounds either.
2. **Mechanism 1 (OOB writes)**: with a guard band of floats around the output buffer,
   we counted **458 guard floats overwritten** across 5 seqlens (re-executed here:
   `test_triton_tutorial.py tails` writes past the tensor for every
   `N_CTX % BLOCK_M != 0` shape).
3. **Mechanism 2 (head/batch aliasing)**: the flat descriptor maps `(head, batch, m)`
   linearly, so head `h`'s OOB rows land on head `h+1`'s first rows (H=2 causal: rows
   0–27 wrong — exactly the `64−(100−64) = 28` tail rows predicted — with max err
   **1.446**; the wrong-row *count* matching the tail length is the fingerprint of
   aliasing, not of numerical noise).
4. **Mechanism 3 (fake-key dilution)**: non-causal STAGE-3 dilutes the softmax with
   zero-filled/aliased fake keys (err 0.04–0.34) — the masked-out tail columns are not
   actually masked, they are *aliased garbage* that participates in the softmax
   denominator.
5. **Re-executed here**: all three mechanisms reproduced on the RTX 3060
   (`debug_isolate.py`, `test_triton_fillin.py`). No upstream issue found; not in
   TensorLean's table — ours to file.

**Lean theorems.** None — audit-found; memory-model class (same bounds/tail family as A2/B4).

**Hardware model.** Hardware-independent: the OOB epilogue store corrupts whatever follows the buffer on any device.

**Why the code is wrong.** Three defects share one root: the forward pass assumes
`N_CTX` is a multiple of `BLOCK_M` (and that the flat descriptor's linear indexing
never crosses a head/batch boundary) without enforcing either assumption. The unmasked
epilogue store then writes a full tile for a partial one — heap corruption (mechanism
1), cross-head aliasing (mechanism 2), and fake-key dilution (mechanism 3) are all
consequences of that single missing bound. The tutorial's *backward* does mask its
stores; the forward does not — an asymmetry that is itself evidence the forward's
unmasked store is an oversight, not a design choice.

**Proposed fix** (ours):
```python
# forward epilogue (:244-245): bound both stores to the logical extent
tl.store(m_ptrs, m_i, mask=offs_m < N_CTX)   # LSE: mask the partial M-tile
# output store: shape desc_o to the exact extent (or mask acc) so rows >= N_CTX
# are never written -- a descriptor store has no mask argument of its own
```
plus a host-side `assert N_CTX % BLOCK_M == 0` (or pad N_CTX up to a multiple of
`BLOCK_M` before dispatch) as a belt-and-braces bound, and mask the fake-key columns in
STAGE-3 so aliased tails cannot enter the softmax denominator.

**Why the fix is correct.** The store mask makes every write *in-bounds by
construction*: the address set of the epilogue is provably a subset of the tensor's
logical extent, for every `N_CTX`, every `BLOCK_M` — the same bound argument as B4/A2,
and mechanically checkable the same way (enumerate (tile, lane) → address, assert
address < extent; the guard-band detector that found the bug becomes the proof checker
for the fix: re-run it and the overwritten-guard count goes to 0). Masking the
fake-key columns removes mechanism 3 at the source (the denominator only sums real
keys). The host assert/pad removes the partial-tile case entirely if preferred. Each
mechanism is closed by a *domain* fix (the set of addresses/values the kernel may
produce is shrunk to the legal set), not by a value fix — which is why the correctness
argument does not depend on any particular input.

### H3. Causal stage-2 mask uses `-1.0e6` instead of `-inf` (`:74`)

**How it was found.** Same class as A1 — and found the same way: ask what constant the
mask adds. The tutorial's STAGE-2 causal path adds `-1.0e6` (a finite penalty) rather
than `-inf`. A finite penalty cancels in the online softmax's max-subtraction, so it
masks *nothing* — and worse, it can *invert* the mask: once a masked future key's
scaled score exceeds the best visible score by more than 1e6, the running max `m_ij`
comes from masked entries and the visible keys' weights collapse to zero.

**Chain of proof.**
1. **Code**: `:74` — `qk = qk + tl.where(mask, 0, -1.0e6)` (finite penalty).
2. **Re-executed here**: row 0 output `[0,0,0,0]` vs reference `[5,5,5,5]` (err
   **5.0**) at both `scale=100` and the **default** `sm_scale=0.5` with fp16-legal
   values (`k=30000`) — the default-scale case proves this is reachable without
   adversarial inputs, only large key values.
3. **Class confirmation**: identical mechanism to A1 (SageAttention `-1e6` mask leak,
   independently reported upstream as Sage#419) — the same wrong constant appears in
   two unrelated codebases, which is evidence it is a *pattern* (copy-paste lineage)
   rather than a one-off typo. No upstream triton issue found for H3; ours to file.

**Lean theorems.** None — audit-found; mask-constant class (same as A1).

**Hardware model.** Hardware-independent: the `-1e6` penalty cancels in the online softmax on any IEEE hardware.

**Why the code is wrong.** A finite mask penalty is not a mask: it is a large negative
*score*, and scores are compared relatively. The online softmax subtracts the running
max, so `exp((qk−1e6) − (m−1e6)) = exp(qk−m)` — the penalty cancels and masked keys
retain full weight (the leak); when the penalty dominates the max instead, the visible
keys' weights collapse to zero (the inversion). Only `-inf` is an *absorbing* element
for the softmax: `exp(-inf − m) = 0` for every finite `m`, and no arithmetic on it can
restore it. The mask constant must be the one the algebra makes harmless, not one that
merely looks negative.

**Proposed fix** (ours; same shape as A1's):
```python
qk = tl.where(mask, qk, float("-inf"))
```
with the fully-masked-row guard from A1 (`safe_m`, and `acc / where(l_i>0, l_i, 1)`)
so a fully-masked row yields 0 instead of NaN.

**Why the fix is correct.** `-inf` is absorbing under `exp` and under `max`, so masked
keys contribute exactly zero probability for every row type (partially masked, fully
masked) — the leak and the inversion mechanisms are both dead by construction. The only
new hazard is `(-inf) − (-inf) = NaN` on fully-masked rows, closed by the `safe_m`
guard *before* any subtraction (each guarded expression is a total function on its
inputs). This is the same fix A1 needs, applied to the second codebase where the same
wrong constant lives — fixing the pattern once, in both places, is what turns a
bug-fix into a class-fix.

### H4. Backward pre-scales K in fp16 (`:590`) → root cause of open upstream #5971

**How it was found.** Upstream issue #5971 (open since 2025-02) reports wrong backward
gradients for large key values; the thread has no root cause. We read the backward's
scaling and found `arg_k = arg_k * (ctx.sm_scale * RCP_LN2)` (`:590`) — the scale is
folded into K **in fp16 before the dot product**, while the *forward* deliberately
scales in fp32 *after* the dot (`:79`). The asymmetry is the bug: fp16 multiplication
rounds, and the rounding error grows with the magnitude of the product, so
`q · (k·scale)` in fp16 carries a relative error the fp32-after-dot path does not.

**Chain of proof.**
1. **Code**: `:590` (backward, fp16 pre-scale) vs `:79` (forward, fp32 post-scale) —
   the same mathematical quantity is scaled in two different precisions in the two
   directions.
2. **Re-executed here on #5971's exact input**: dq **0.322** / dv **0.270** vs fp64,
   while the tutorial's own fp16 reference is within 0.0197 — the kernel is **13.6×
   worse than the fp16 noise floor**, which is the quantitative signature of a
   precision bug rather than inherent fp16 error.
3. **Control**: switching to `sm_scale = 2·ln2` (an exact fp16 pre-scale — the product
   `k·scale` lands on representable values) drops dv **20×** to 0.0134, i.e. back to
   the noise floor. The control isolates the *rounding of the pre-scale product* as the
   error source: when the product is exactly representable, the error vanishes.
4. **Independent corroboration**: #5971 itself (open, no root cause) — our diagnosis
   completes it.

**Lean theorems.** None — audit-found; precision-contract class (forward-vs-backward asymmetry).

**Hardware model.** Hardware-independent in kind (fp16 rounding is IEEE on all CUDA hardware); the 2·ln2 control experiment isolates the pre-scale product rounding as the error source.

**Why the code is wrong.** fp16 has an 11-bit mantissa; multiplying `k` by a scale
*scales the ULP with it* — for `|k·scale| ≳ 10` the product's rounding error is
~1% relative, and the dot product `q·arg_k` inherits it. The forward avoids exactly
this by scaling in fp32 *after* the dot (`:79`); the backward folds the scale into K
*before* the dot in fp16 (`:590`). The two directions therefore compute mathematically
different functions, and the backward is the less accurate one — by a factor of 13.6
over the fp16 noise floor on #5971's input. The asymmetry between the two paths is the
proof that the pre-scale is unintended: if fp16 pre-scaling were acceptable, the
forward would do it too.

**Proposed fix** (ours): scale in fp32 after the dot, mirroring the forward:
```python
# backward (:590): keep arg_k unscaled in fp16; apply the scale in fp32 post-dot
s = arg_k.to(tl.float32)
qk = tl.dot(q, s.T) * ctx.sm_scale   # or fold RCP_LN2 into the post-dot scale
```
(or equivalently: pre-scale in fp32 — `arg_k_f32 = arg_k.to(tl.float32) * scale` —
then convert back only at the dot's input requirement).

**Why the fix is correct.** After the fix, the backward's scaling precision matches the
forward's: the scale is applied where the *values are largest in relative terms* (fp32
post-dot), not where they are smallest (fp16 pre-dot). The error analysis is the
forward's, which is already within the fp16 noise floor — so the backward's error drops
to the same floor (the 2·ln2 control *demonstrates* the floor is reachable: dv 0.0134).
Correctness is a *precision-parity* argument: when two code paths compute the same
mathematical quantity, they should do so at the same precision; the fix restores
parity, and the control experiment already measured the parity outcome. This completes
#5971's missing root cause.

### H5. `HEAD_DIM=16` claimed supported (`:512`) but cannot run

**How it was found.** The tutorial's input-validation helper lists the supported head
dims: `assert HEAD_DIM_K in {16, 32, 64, 128, 256}` (`:512`). The kernel itself
contains `tl.static_assert(BLOCK_N <= HEAD_DIM)` (`:188`) with `BLOCK_N ∈ {32, 64,
128}` — every candidate `BLOCK_N` violates the assert when `HEAD_DIM = 16`. The two
constraints are jointly unsatisfiable for D=16: the validation *claims* support the
kernel *cannot compile*.

**Chain of proof.**
1. **Code**: `:512` (claims 16) vs `:188` (`BLOCK_N <= HEAD_DIM` with BLOCK_N ≥ 32).
2. **Re-executed here**: HEAD_DIM=16 → `CompileTimeAssertionFailure`, causal and
   non-causal (the `shapes` test). D=32..256 compile and run.
3. **No upstream issue found**; ours to file. (Trivial to verify: the assert is
   `static_assert`, so it fails at compile time for *every* config — no runtime
   dependence.)

**Lean theorems.** None — audit-found; compile-time defect (`static_assert` jointly unsatisfiable).

**Hardware model.** Hardware-independent: the assertion fails at compile time on every device.

**Why the code is wrong.** The validation's accepted-set `{16,...}` is larger than the
kernel's feasible set. A `static_assert` is a compile-time contract: with
`BLOCK_N >= 32 > 16 = HEAD_DIM`, no autotune config can satisfy it, so D=16 is
*unreachable* — the claim is false. This is a documentation/validation bug, not a
numerics bug: the error is loud (compile-time), but it contradicts the code's own
advertised support matrix.

**Proposed fix** (ours, either):
- remove `16` from the accepted set (`{32, 64, 128, 256}`), or
- add a `BLOCK_N=16` config for `HEAD_DIM=16` (satisfies `BLOCK_N <= HEAD_DIM`).

**Why the fix is correct.** Both options restore *consistency between the claim and the
feasible set*: option 1 shrinks the claim to what compiles; option 2 grows the feasible
set to match the claim. In either case the validation's accepted set equals the set of
head dims for which a config satisfying `BLOCK_N <= HEAD_DIM` exists — the claim and
the kernel agree by construction. The fix is checked by re-running the shapes sweep:
every accepted D must compile (option 1: 16 removed; option 2: 16 gains a config).

### H6. Backward hard-codes `NUM_STAGES=5` (`:585`) → OutOfResources on all consumer GPUs for D≥128

**How it was found.** The backward kernel hard-codes `NUM_STAGES=5` (pipeline depth
for software pipelining). Shared-memory usage scales with stages × tile footprint; on
sm_86 (consumer Ampere, e.g. the RTX 3060) the per-SM shared-memory limit is 101376 B.
We computed the requirement for each D and compared: D=128 needs **109568 B**, D=256
needs 218112 B — both exceed the limit, so the backward cannot launch on any consumer
GPU for D≥128. A100/H100 (192+ KB shared) mask the bug in CI.

**Chain of proof.**
1. **Code**: `:585` — `NUM_STAGES=5` hard-coded; shared-mem requirement is
   stages × per-stage footprint.
2. **Re-executed here**: D=128 backward → `OutOfResources ... Required: 109568,
   Hardware limit: 101376` — the *exact* numbers, matching the computed requirement
   digit for digit. D=256 → 218112 B required.
3. **No matching upstream issue found**; ours to file. (The hard-code is visible in one
   line; the consequence is one compile-time resource error away.)

**Lean theorems.** None — audit-found.

**Hardware model.** **The one hardware-specific bug by design**: consumer sm_86/sm_89 shared-memory limit (101376 B) vs datacenter A100/H100 (192+ KB) — invisible to upstream CI (datacenter GPUs), maximal on the reader's consumer card.

**Why the code is wrong.** A hard-coded pipeline depth is a hard-coded shared-memory
budget; the budget that is correct on A100/H100 (the tutorial's CI) exceeds the
consumer limit on sm_86/sm_89. The tutorial's headline config (D=128) therefore fails
on exactly the hardware its audience most likely owns — the bug is invisible to the
authors' CI and maximal for the reader.

**Proposed fix** (ours): derive the stage count from the device's shared-memory
capacity, or clamp to a feasible value:
```python
NUM_STAGES = min(5, shared_mem_budget // per_stage_footprint(HEAD_DIM, BLOCK))
```
or simply drop to `NUM_STAGES=2..3` for the backward on consumer devices (the forward
already autotunes; the backward should too, or at least not hard-code a value that
exceeds the smallest supported device).

**Why the fix is correct.** Shared-memory usage is a *monotone* function of the stage
count: fewer stages → less shared memory → the resource check passes. Clamping the
stage count to `budget // footprint` makes the requirement ≤ the limit *by
construction*, for every device — the fix is a bound argument (the same class as
B4/A2/H2's clamp), and it is verified by re-running the shapes sweep: every (D, device)
pair must compile. Performance degrades gracefully (shallower pipeline), which is the
correct trade: a slow-but-running kernel beats a fast-but-unlaunchable one.

### H7. Forward accepts invalid inputs, returns silent garbage

**How it was found.** The forward's descriptors hard-code contiguity and equal q/k/v
shapes; there is no validation of the inputs the public entry point accepts. We probed
each invalid-input class the API *could* receive and measured what happened: nothing
raised, and the outputs were wrong.

**Chain of proof.**
1. **Code**: `:506-573` — no `is_contiguous` / shape / dtype validation on the forward
   path; the backward's stride asserts fire only *after* the wrong forward already ran.
2. **Re-executed here**: non-contiguous q → **no assert, max_err 5.94** (silent
   wrongness); k/v seqlen 2× q → runs silently; GQA (k/v half the heads) → 31232 NaNs,
   no error.
3. **Classification**: MED-LOW because the *documented* contract assumes contiguous
   equal-shape inputs — but a public API that accepts a tensor and silently returns
   garbage for a legal PyTorch tensor (non-contiguous is legal everywhere else in
   PyTorch) is a validation gap, not user error.

**Lean theorems.** None — audit-found; validation class (same family as A3/B3).

**Hardware model.** Hardware-independent: the missing input validation is host-side.

**Why the code is wrong.** The forward trusts input layout/shape invariants that the
public API does not enforce. Non-contiguous inputs are *legal PyTorch* (every other
op handles them via strides); accepting them silently and computing garbage is the
silent-wrongness class. The asymmetry with the backward (which *does* assert strides)
shows the guards exist as a concept and were simply never applied to the forward.

**Proposed fix** (ours):
```python
assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
assert k.shape[:-1] == q.shape[:-1] and v.shape[:-1] == q.shape[:-1]  # or document GQA
```
at the forward entry point, with a clear error message (and a `.contiguous()` option
if silent acceptance is intended — but then *measure* it, don't assume it).

**Why the fix is correct.** The asserts convert the silent-wrong class into the
loud-error class at the boundary: every input that would have produced garbage now
raises, and every input that passes satisfies the invariants under which the descriptor
math is correct. Correctness reduces to the contract, exactly as A3's assert does —
the fix cannot reject a valid input (the asserted conditions are the documented
preconditions), so it is safe by construction, and it makes the forward's behavior
match the backward's (which already guards strides).

### H-notes. Minor / verified refinements (wave 2)

- **S-1 refinement (found during verification, not by the audit agent):** the audit
  noted "torch 2.14 tolerates the tutorial's 7-vs-6 backward return" — true only for a
  **contiguous** `dout` (`out.backward(torch.ones_like(out))` completes, grads set —
  re-executed). The natural pattern `out.sum().backward()` **raises a bare
  `AssertionError`** on torch 2.14.1: sum-backward passes `do` expanded with strides
  `(0,0,0,0)` (cf. pytorch#64529), tripping the tutorial's own `assert
  do.is_contiguous()` (`:578`). Lesson: "tolerated" is a claim about a *specific
  input*, and the natural input (sum-loss) is the one that fails. Upstream #7666 covers
  the return-count hygiene only.
- **S-2**: negative `sm_scale` inverts the stage-1 causal max (`tl.max(qk,1)*qk_scale`,
  `:78`) — a sign-dependent code path the validation does not reject. Minor; unreported
  upstream; would need a `sm_scale > 0` assert to close.
- **S-3**: `N_CTX < 64` → clean `AutotunerError` (verified graceful) — the one place
  the tutorial fails *loudly and correctly*; included for completeness because a bug
  hunt should record its negative controls too.

---

## Cross-cutting: the bug classes, and why the method finds them

Seventeen confirmed bugs (A1–A5, B1–B5, H1–H7) plus the S-notes collapse into **seven
classes**, each with a standing probe in the audit checklist:

| Class | Instances | The probe that finds it |
|---|---|---|
| **Mask constant** | A1, H3 | "What constant does the mask add, and is it absorbing under the softmax algebra?" (`-1e6` cancels; `-inf` does not) |
| **Bound / tail** | A2, B4, H2, H5 | "Write the loop bound as a formula, the *intended* bound as a formula, diff them; then enumerate (tile, lane) → address." |
| **Precision contract** | B1, B2, H4 | "At which precision is each mathematical quantity computed, and does the contract match the implementation?" (forward-vs-backward asymmetry is the tell) |
| **Domain / validation** | A3, B3, B5, H7 | "What inputs does the public API accept, and which of them produce silent wrongness?" (every documented precondition needs a runtime guard) |
| **Identity / cache key** | H1 | "Is the cache key a *complete* invariant of the compiled kernel?" (every branching `constexpr` must be in the key) |
| **Stride / view math** | A4 | "Enumerate every view→stride derivation against the tensor's *actual* layout" (hand-rolled stride math on views is where A4 and upstream FlashInfer #11240/#11242/#11243 live) |
| **Spec-UB** | A5, B5 | "Which operations are UB for *some* legal input, even if production never sends it?" (UB is a property of the code, not of the caller) |

Three meta-lessons the record supports:

1. **Divergence is the signal, agreement is the control.** Every bug above was found by
   a *predicted* difference: model-vs-device (B1, B2, B4), device-vs-device (B5's
   NVIDIA-wedge / RADV-no-wedge), implementation-vs-implementation (A4 vs MSLK's
   fixed copy, H4 forward-vs-backward), claim-vs-feasibility (H5). The method never
   asks "does this look right?"; it asks "what *must* differ, and does it?"
2. **Independent corroboration upgrades confidence, not correctness.** A1, A2, A5, A4,
   H1, H4 each have a pre-dating upstream report — but the reports do not make the bug
   true; the executed repros do. Where the audit *under-reported* (A1's `-inf`→NaN
   sibling, initially missed) an external report *found* the gap: independent reports
   are a bug-finding instrument, not just confirmation.
3. **A fix is a bound argument or a domain argument — nothing else.** Every fix above
   shrinks the set of addresses, values, or inputs the code can produce to the legal
   set (clamp, mask, assert, floor, parity). None of them "tune a value toward
   correctness." That is why each fix's correctness proof is a one-paragraph argument
   plus a mechanical re-run of the probe that found the bug — not a hope.

## Upstream analogues: the closest TensorLean bug to each new bug

This project's bugs were found largely through the same lens that produced
TensorLean's own 78-bug table (root `README.md`, "Correctness Bugs Found by
TensorLean", merged from upstream `TensorLean/TensorLean`). Mapping each new bug to
its closest upstream analogue serves two purposes: (1) **cross-check** — when a
mechanism recurs across ecosystems, the class is real and the probe that finds it is
validated; (2) **gap analysis** — new-bug classes with *no* upstream analogue mark
where this hunt went beyond the inherited corpus. Upstream issue numbers cite the
merged table; all were re-verified against it on 2026-12-25.

| New bug | Class | Closest upstream analogue(s) | Mechanism match |
|---|---|---|---|
| **A1** fully-masked rows attend to all keys | Mask constant | Liger #1660 (NaN when a row's first logit block is all `-inf`); FA2 #3191 (NaN/inf in masked-key rows at degenerate scale) | Class match — degenerate-row semantics; no upstream bug shares the identical "-1e6 cancels" mechanism |
| **A2** causal OOB `k_scale` load | Bound/tail | DeepGEMM #524 (reads past `kv_sf` when `seq_len_kv % 4 != 0`); FA2 #3190 (LSE stored past end when not a block multiple); FA2 #3075 (attends past sequence end) | Exact — ragged dimension vs block size → OOB |
| **A3** missing `qo_len == kv_len` validation | Validation | FA2 #3257 (checks `seqlen_q <= seqlen_k` instead of `seqlen_knew <= seqlen_k` — wrong predicate); FA2 #3097 (`cache_batch_idx` length unchecked) | Exact — validation gap |
| **A4** `unbind` dim=-1 stride | Stride/view | FlashInfer #11240 (width used as row stride on sliced views); #11242 (ignores 3-D batch stride); #11243 (head stride `>>2` without alignment check) | Exact — hand-rolled stride math on views |
| **A5** undefined masked lanes + missing epsilon | Spec-UB | FA2 #3191 (NaN when `softmax_scale` non-positive or below ~8.15e-39) | Partial — the epsilon part matches; the undefined-lane UB part has no upstream analogue |
| **B1** f16 store on the "f32acc" path | Precision contract | Triton #12226 (E8M0-scale FP16 under/overflow) | Class match only — no upstream bug shares the identical "declared type ≠ stored precision" mechanism; the `Tolerance` obligation is designed to catch this class, and the ggml Vulkan path was outside the upstream corpus |
| **B2** approximate-reciprocal lowering | Driver lowering | **none** | No analogue — all 78 upstream bugs are source-level; B2 lives in ACO codegen, below PTX *and* SPIR-V semantics (§0.7 gap 3). Only measurement finds it. |
| **B3** `split_kv=0` → silent zeros | Domain | FA2 #3267 (invalid `grid.x == 0` launch when `seqlen_q == 0`); FA3 #3278 (`seqlen_k == 0` unhandled); FA2 #3243 (combine no-op when `num_splits == 1`) | Exact — degenerate config → silent wrongness |
| **B4** KV overrun when `KV % Bc != 0` | Bound/tail | DeepGEMM #524; FA2 #3190; FA3 #3269/#3266 (`ceil_div` overflow near 2^31) | Exact — best analogue in the set (#524: ragged dimension → OOB read, same shape) |
| **B5** `nek2 > neq2` → `iq2/0` UB | Spec-UB / div0 | FA3 #3184 (div-by-zero when no batch has a key); FA2 #3279 (`head_dim == 0` bypasses check → UB) | Exact mechanism; the *consequence divergence* (NVIDIA wedges, RADV doesn't) has no upstream analogue |
| **H1** autotune cache key omits `STAGE` | Identity/cache key | **none** in the 78-table (independently corroborated by triton PR #12495, which is not in the table) | New class |
| **H2** unmasked epilogue store → OOB + head aliasing | Bound/tail | FA2 #3190 (unmasked tail store past end); DeepGEMM #514 (partial last M-block written into the *next* group's rows — cross-block aliasing) | Exact — H2's head-`h` OOB rows landing on head `h+1` is the same aliasing mechanism as #514 |
| **H3** `-1e6` mask constant | Mask constant | Same as A1 (Liger #1660, FA2 #3191) | Class match — cross-codebase recurrence: the same wrong constant in two independent codebases |
| **H4** backward pre-scales K in fp16 | Precision contract | Triton #12226 | Partial — the forward/backward asymmetry (same quantity scaled at two precisions) has no exact analogue |
| **H5** `HEAD_DIM=16` claimed but infeasible | Support matrix | FA3 #3014 (head dim not in the supported set → silent corruption); FA2 #3279 (`head_dim == 0` bypasses host check) | Exact — declared support ≠ feasible support |
| **H6** `NUM_STAGES=5` hardcoded → OOR on consumer | Hardware-tier budget | **none** | New class — the upstream corpus is datacenter-heavy (FA4's SM90/SM100 entries); consumer-only bugs are invisible in their CI. The absence of an analogue is itself informative. |
| **H7** forward accepts invalid input | Validation | FA2 #3097; FA2 #3257; FA3 #3236 (backward ignores `seqused`) | Exact — validation class |

**Tally**: 9 exact mechanism matches (A2, A3, A4, B3, B4, B5, H2, H5, H7), 5 class
matches (A1, A5, B1, H3, H4), 3 with no analogue (B2, H1, H6). The three
no-analogue classes are exactly the ones §0.7 predicts the mapping could not cover:
driver lowering (below source), cache-key identity (an infrastructure concern, not a
kernel concern), hardware-tier budget (an ecosystem-shape concern). Class recurrence
across ecosystems is evidence the probes work; the three novel classes are evidence
the hunt went beyond the inherited corpus.

## Per-bug verification: exact command lines and expected output

Every expected output below was **measured** on this host (2026-12-25, container
`tensorlean-verify`, Lean 4.34.1 commit 5045d005), not recalled. The check file is
tracked: `spir-v/lean/checks.lean`; the full captured output is kept at
`spir-v/artifacts/lean-checks-20261225T194058Z.log` (81 lines; `spir-v/artifacts/`
is gitignored by convention — heavy evidence lives outside git).

**Project level:**

| What | Command | Expected output (measured) |
|---|---|---|
| Full Lean build | `./spir-v/run_spirvfa_lean_build_in_podman.sh` | log ends `Build completed successfully (22 jobs).` + `SPIRVFA_BUILD_OK` (e.g. `artifacts/spirvfa-build-20261224T224554Z.log`; re-measured on branch `working`, 2026-12-25) |
| 0-`sorry` hygiene | `grep -rn "\bsorry\b" spir-v/lean --include="*.lean" \| grep -v "sorryAx\|-- sorry" \| wc -l` | `0` |
| All cited theorems | `podman exec tensorlean-verify bash -lc 'source /root/.elan/env; export PATH=/root/.elan/bin:$PATH; rm -rf /tmp/sv; cp -r /src/spir-v/lean /tmp/sv; cd /tmp/sv; lake build; lake env lean checks.lean'` | `Build completed successfully (22 jobs).` then 16 `#check` types + 16 axiom lists (81 lines; artifact above) |

**Per bug:**

| Bug | Command | Expected output (measured 2026-12-25) |
|---|---|---|
| **B1** | `lake env lean checks.lean` (B1 block) | 4 types `Run <instance> <row> = RunModel <row>`; each axiom list `[propext, Classical.choice, Quot.sound, SpirvFA.<name>._native.native_decide.ax_1_1]`; `RunModel_eq_SpecFA_concrete` additionally depends on the native-decide axioms of its two helpers (`rat_one_ne_zero`, `two_ne_zero`) |
| **B2** | — (honest gap: no closed theorem) | The RNE expectation is *defined* by exact-`Rat` semantics (`ASSUMPTIONS.md` §5); the device deviation is *characterized* by the 33-fixture sweep (`run_amd_radv_b2_sweep_in_podman.sh` → FINDINGS §8.13), not proved. Open obligation: `RunFP`/tolerance |
| **B3** | `lake env lean checks.lean` (B3 block) | `whole_module_degenerate_done : … run 20000 moduleInstrs … = some true`; axioms `[propext, Classical.choice, Quot.sound, <name>._native.native_decide.ax_1_1]` |
| **B4** | `lake env lean checks.lean` (B4 block) | `cm2_columns_exceed_kv : ∀ kv, kv % 64 ≠ 0 → (kv + 63) / 64 * 64 > kv` and its exact twin; axioms `[propext, Quot.sound]` only — no `Classical.choice`, no native-decide axiom (lightest footprint of the set) |
| **B5** | — (no Lean command exists) | The model's integer semantics are total/exact (`ASSUMPTIONS.md` §5), so the model *cannot exhibit* div-by-zero UB; verification is device-only (`live/out/div0_ub.log`: NVIDIA wedges, RADV returns `VK_SUCCESS` + deterministic outputs) |
| **A1–A5** | — (no Lean theorems participate in discovery) | `bugs-reproduced/run_all.sh` → exit code = number of reproduced bugs (0 = nothing reproduced; 98 = test error); per-bug scripts `test1`–`test5` |
| **H1–H7** | — (no Lean theorems) | `bugs-reproduced/repro/wave2/` scripts + forced-config repros (per-bug commands in the §H entries); second independent re-execution log: `repro/wave2/logs/independent-verification-20261226.log` |

**Trust-footprint note (measured, not assumed).** Each `native_decide`-based theorem
carries exactly one auto-generated axiom `SpirvFA.<name>._native.native_decide.ax_1_1`
— Lean's trust anchor for native Bool evaluation (the same anchor Task A's
`verify.py` accepts). `Classical.choice` dependence varies by proof, not by
mechanism: present for the B1 family, `RunModel_eq_SpecFA_concrete`,
`whole_module_degenerate_done`, `butterfly8_sums_all`, `stageFill_barrier_reads`,
`mulAddKHR_eq`, `fragRun_normalized`; **absent** for `wgStore_not_yet_visible`,
`wgBarrier_makes_visible`, `cm2_columns_*`, `coopMatOp_opcodes_modelled`.
`stageFill_barrier_reads`, `mulAddKHR_eq`, `fragRun_normalized` carry **no**
native-decide axiom (their proofs do not route through native evaluation);
`cm2_sites_all_modelled` depends on **no axioms at all**. The "0 sorry" claim is
source-level completeness; these lists make the remaining trust explicit rather than
hidden.

*Document generated 2026-12-24. Bug IDs, evidence paths, and status labels match
`BUGS.md`; wave-2 audit report: `bugs-reproduced/AUDIT-FINDINGS-WAVE2.md`; wave-1:
`bugs-reproduced/AUDIT-FINDINGS.md`. Revised 2026-12-25: added §0.7 (mapping-validity
assessment), the Upstream analogues table, and the Per-bug verification command table;
cross-cutting class table gains the Stride/view class (A4). Revised 2026-12-26:
accuracy pass — B2 ULP count (1 → 1–2, per FINDINGS §8.x), H2 epilogue citation and
symbols (`:244-245`, `m_ptrs`/`desc_o.store`), §0.2 theorem name, §0.6 figures and
session-level token totals, module/theorem counts (20 modules / 276 declarations).
Revised 2026-12-26 (second pass): folded in the cm1-on-RADV campaign (`6c9d6f5` —
B4/B5/Q8/tails on 780M KHR coopmat; RADV client-crash driver finding) across §0.2/0.3/
0.4/0.5/0.7 + the B4/B5 sections, the wave-2 second independent re-execution (`184f528`),
and re-measured §0.6 figures (56 commits; 3,804 messages; 28.7 MB; ≈53.8 M input).*
