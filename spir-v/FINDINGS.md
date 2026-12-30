# FINDINGS: what worked, what broke, and why

Scope: Task A = verify TensorLean proofs in Podman (`verify/`), Task B = adapt TensorLean
toward proving ggml Vulkan flash-attention correctness (`spir-v/`). This file records the
*problems* hit and their root causes, so nobody re-derives them.

---

## 1. Out-of-memory — Task A (Lean proof build)

### Symptom
`verify/artifacts/verify-build-20261221T071535Z.log`:
```
error: Lean exited with code 137      (SIGKILL, 16 occurrences — lines 1015, 1032, 1035, …)
```
Exit 137 = 128 + 9 = SIGKILL, issued by the host OOM killer, not by Lean itself.

### Root cause
`lake build` launches **one Lean process per CPU**. This host:

| fact | value |
|---|---|
| CPUs | 6 |
| RAM | 31 GiB total, **511 MiB swap (already full)** |
| observed Lean RSS | 3.7 – 11.8 **GB per process** |
| 6 concurrent × 6–8 GB | ~36 GB > 31 GiB → OOM |

`proofs/` targets are `DeepGEMM`/`FA2` certificate modules that each need multiple GB
(e.g. one target ran **3606 s** and was then killed). With 6 in flight, the sum exceeded
physical memory, so the kernel killed Lean processes; `lake` recorded `error: Lean exited
with code 137` and the target failed.

### Fix applied (`verify/run_verify_in_podman.sh`)
- **Concurrency gate**: `lake` 5.0 has **no `-j` flag** (verified: `error: unknown short
  option '-j'`, no `--jobs`, nothing in `strings`), so the gate wraps the *toolchain*
  `bin/lean` with a `mkdir`-based semaphore. `LEAN_SLOTS` defaults to **1** (one Lean
  process at a time) — chosen after the user picked "kill only the 4 youngest" of the
  in-flight processes; the pre-existing batch drained and the gate took over.
- **Dead-owner lock reclaim**: a lock records its owner PID; if that PID is gone (an OOM
  SIGKILL while holding a slot) the slot is reclaimed. Without this the build would hang
  forever after the first OOM. Covered by `verify/test_lean_gate.sh`
  (`TEST1_OK`, `TEST2_OK`, `GATE_TEST_DONE`), which extracts the wrapper *verbatim* from
  the script so the test can never drift from the real thing.
- **Resume**: `RESUME_LAKE=1` restores `proofs/.lake` from the newest previous
  `tensorlean-proofs-*.7z` so a rerun rebuilds only failed targets instead of all ~7980.
- Evidence: OOM count froze at **16** once the gate went in (it had been climbing
  11 → 15 → 16); host memory went from *24 GiB used / 3.3 GiB free* to *3.3 GiB used /
  27 GiB free*.

### Lessons
- `lake` cannot be told to limit parallelism; wrapping the spawned binary is the only
  lever available without touching `proofs/tools/verify.py` (which is outside the
  allowed `verify/` + `spir-v/` scope).
- A semaphore without dead-owner detection is worse than no semaphore: OOM turns a slow
  build into a permanently hung one.

---

## 2. Out-of-memory — Task B (Lean model for the emitted shader)

`MainBody.lean` was **SIGKILLed ~5 times** while other modules compiled fine (20 s).
Isolation testing (compile variants with one theorem removed at a time) pinpointed the
causes — all of them are *proof-term size*, not algorithmic cost:

| cause | why it blows up | fix |
|---|---|---|
| `List.eraseDups` over 3986 instructions | quadratic: `elem` scan per element ⇒ ~16 M term nodes | linear bit-mask `opMask` (one shift-or per instruction), set equality proved by `decide` |
| `labelMap mainBody` inside every `decide` | walks all 3986 instructions *per proof attempt* | label map restricted to the prefix — or dropped entirely, since the first branch is at index **275** and the first unmodelled instruction at **272** (see §5) |
| `decide` on an `exec` run | **exponential** in the number of steps executed — measured on this host with pure no-op instructions: 6 steps ≈ 1 s, 8 steps ≈ 1 s, 9 steps ≈ 8 s, **10 steps > 30 s**, RSS 5 → 28 GB in 60 s → SIGKILL | kernel `decide` abandoned for the run: `main_exec_prefix` proved by **`native_decide`** (whole module 23 s; full package `SPIRVFA_ALL_OK` in 69 s). Coverage of the 272-instruction prefix stays a separate, cheap `decide` theorem |
| `popCount` recursing on `n / 2` | not structurally decreasing ⇒ well-founded recursion ⇒ `decide` gets stuck ("did not reduce to isTrue/isFalse") | recurse on *fuel* instead (`popCountGo 256 n`) — structurally recursive, so it reduces |
| huge literals in nested lists | `set_option maxRecDepth` default (100 000) too small | `maxRecDepth 4000000`, `maxHeartbeats 4000000` |
| mask literal silently truncated | a decimal literal copy-pasted from wrapped terminal output lost its tail ⇒ `decide` proved the theorem **false** | literals regenerated programmatically from the `.spv` |

**Diagnosis technique that paid off:** `decide` reporting *"proved that the proposition … is
false"* is a *correctness* signal (my expected value was wrong), while *"Killed"* is a
resource signal and *"did not reduce"* is a recursion-shape signal. Treating them as three
different failures instead of one saved a lot of guessing.

For the *"Killed"* case, the technique that finally named the culprit was a **three-way
bisection** against identical pre-built dependencies (each variant compiled from a fresh
directory so only the theorem under test differed):

| variant | content | result |
|---|---|---|
| V1 | `main_exec_prefix` removed | 24 s, 0 errors |
| V2 | mask/count theorems removed, `main_exec_prefix` kept | Killed @ 78 s |
| V3 | `main_exec_prefix` with the program **inlined as literals** (removing `mainBody.take`) | Killed @ 180 s |
| micro-bench | `exec` over 3 / 6 / 7 / 8 / 9 / 10 synthetic no-op instructions | 1 s / 1 s / 1 s / 1 s / 8 s / >30 s |

V3 excluded the data literal, the micro-bench excluded everything but `exec` itself, and
the curve showed the cost is **per executed step, not per program length** — i.e. the
kernel's reduction of `exec` is exponential in fuel. Memory was attributed correctly by
sampling `podman top -eo rss,args` (the runaway process was mine at 28 GB; Task A's gated
Lean sat at 0.8 GB).

**`native_decide` trust note:** it moves the evaluation from kernel reduction to the Lean
compiler backend. That is the same *class* of trust already recorded for the byte-slicing
generator (`gen_emitted_words.py`): the proposition is still fully stated and typechecked
by the kernel; only its closed evaluation is delegated. Kernel `decide` remains in use for
every non-`exec` theorem in the module.

---

## 3. Lean 4.34 core gaps (hit repeatedly, all fixed)

| tried | reality | replacement |
|---|---|---|
| `constant` as a command | not in Lean 4.34 | `opaque` |
| `List.get?` | does not exist | `prog[st.pc]?` |
| `List.zip_cons`, `List.zipWith_cons` | do not exist | `simp only [List.zip, List.zipWith, …]` |
| `List.last?` | does not exist | `mainBody.reverse.head?` |
| `Nat.popCount` | does not exist | local `popCountGo` |
| `List.mem_cons_self a l` | no explicit args | `List.mem_cons.mpr (Or.inl rfl)` |
| `∀ x ∈ xs, P x` applied as `h proof` | needs the **element first**: `h x proof` | `h x (…)` |
| `rfl` for `negInf ≤ negInf` | `LE.le` has no `[refl]` attribute | `omega` |
| `simp` for `a / 0 = 0` on `Rat` | `rfl` insufficient | `simp` |
| generic `sub_self`/`add_comm`/`le_of_eq` | Mathlib-only | `Rat.sub_self`, `Rat.add_comm`, … |
| `ring` / `linarith` | Mathlib-only ⇒ **`EqTol` triangle inequality is unreachable in core Lean** | recorded as an open item; a fixed-point/`Int` envelope is the way forward |

**Type-alias trap:** `omega` does *not* see through `abbrev Score := Nat` — goals with
`Score`-typed atoms produce *"No usable constraints found"*. Proof: plain `Nat` + `max`
goals pass, `Score` versions of the same goals fail. The alias was removed.

**`omega` and `∨ False`:** `omega` rejects *any* hypothesis containing a `False` disjunct
(`i = 1 ∨ i = 2` passes, `i = 1 ∨ i = 2 ∨ False` fails). `simp only [List.mem_nil_iff]`
leaves exactly that, so `or_false` must be in the simp set.

**Missing `import` is silent:** a module with no `import` turns unresolved names into
metavariables and reports *"Expected type must not contain free variables"* instead of
"unknown identifier" — it cost two iterations in `Instances.lean` and `Tolerance.lean`.

---

## 4. Model-fidelity defect found (and fixed) in the flash-attention spec

Scores were modelled as `Nat`. The online softmax rescales by `exp(m_prev - m_new)` with
`m_prev ≤ m_new`, i.e. a **negative** argument; `Nat` subtraction truncates to `0`, so
`Online.run`'s `l`/`o` provably disagreed with the two-pass reference on any row whose
running max moved — `functional` was *unprovable by construction*, not just hard.

Fix: scores are `Int`, with `negInf = -2^62` as the sentinel mirroring the shader's
`Mf = NEG_FLT_MAX_OVER_2` (`refM [] = negInf`, `Online.init.m = negInf`), and the
theorems carry the hypotheses they actually need (`negInf ≤ seed`, `AboveSentinel ss`,
`0 ≤ c`).

---

## 5. Vulkan / SPIR-V findings

**Hardware on this machine** (`spir-v/references/gpu-vulkan/`):

| | Intel UHD 630 | NVIDIA RTX 3060 |
|---|---|---|
| Vulkan API / driver | 1.4.318, Mesa 25.2.8 | 1.4.357, NVIDIA 620.73.04 |
| subgroup size | 8–32 (`subgroupSizeControl`) | fixed 32 |
| `VK_KHR_cooperative_matrix` | **absent** | present (rev 2) + `VK_NV_cooperative_matrix2` |
| shared memory | 65536 B | 49152 B |
| f32 denorm preserve | true | false |
| `roundingModeIndependence` | NONE | ALL |

⇒ ggml selects **`FA_SCALAR` (`flash_attn.comp`) on Intel** and **`FA_COOPMAT2`
(`flash_attn_cm2.comp`) on RTX 3060** — i.e. the *tensor-core* path is only reachable on
the NVIDIA GPU, and only through Vulkan cooperative-matrix semantics (never CUDA PTX).

**Emission** (`spir-v/gen_emitted_lean.py`, `spir-v/emit_spirv_in_podman.sh`):
- `flash_attn.spv` 117 172 B → SPIR-V **1.5** (`--target-env vulkan1.2`), `spirv-val` PASS
- `flash_attn_cm2.spv` 68 656 B → SPIR-V 1.6 (`vulkan1.3`, `needs_spv16`), `spirv-val` PASS
- the first compile attempt failed with `'#include' : required extension not requested`
  → glslang needs `GL_GOOGLE_include_directive`, and ggml's host-injected `#define` block
  (`FLOAT_TYPE*`, `ACC_TYPE*`, `Q_TYPE`, `D_TYPE*`, … from `vulkan-shaders-gen.cpp`) must
  be replayed verbatim; **the specialization constants (`HSK`,`Br`,`Bc`,…) are *not* macros**,
  they are `layout(constant_id = N)` values supplied by the pipeline.

**Measured from the emitted bytes** (`EmittedWords.lean` / `MainBody.lean`):
- module: 7474 instructions, 89 distinct opcodes, magic `0x07230203`, version `0x00010500`
- decoration codes derived (not guessed) by an unambiguous bijection against `spirv-dis`:
  **SpecId = 1, Binding = 33, DescriptorSet = 34**
- `main` body: **3986 instructions**, entry id 4, 51 distinct opcodes, 16 modelled (3213 instructions)
- first **unmodelled** instruction: index **272** = `OpFunctionCall` (57)
- first **branch**: index **275** ⇒ the executed prefix needs no label resolution
- cm2 spec constants: **12 consumed / 6 dead** (`WorkGroupSize, D_split, row_split,
  SubGroupSize, SHMEM_STAGING, LIMIT_OCCUPANCY_SHMEM`) — independently re-derived from the
  `.spv` and matching the hand-written `Contract.lean`.

**Container Vulkan capture failed** (`Found no drivers!`): the ICD JSON manifests mounted
into the container point at host libraries that were not mounted, and `libGLX_nvidia.so.0`
needs the NVIDIA device nodes *and* its full dependency set. Resolution: run `vulkaninfo`
1.3.275 on the **host** (extracted from the `vulkan-tools` .deb with `apt-get download`,
no root) with `VK_ICD_FILENAMES` selecting both ICDs.

---

## 6. Process / tooling notes

- **`Text file busy`**: replacing an executing binary (`bin/lean`) with `>` fails; write to
  a temp path and `mv` atomically. Used to install the concurrency gate into the *live*
  container without losing the 8 h of build progress.
- **Nested heredocs** in `bash -lc "…"` break: the inner `<<'PY'` terminated the outer
  string. Keep Python out of inline container scripts.
- **f-string `{{…}}`** emits literal braces into generated Lean (twice: capability pairs,
  opcode histogram) — the generated file then fails to parse at `/-`.
- **Spec-op trap**: 161 `OpSpecConstantOp` instructions compute loop bounds and sizes
  (`rows_per_thread = Br/row_split`, …). Seeding only `OpConstant`/`OpSpecConstant`
  leaves them 0: the Q-load loop either never runs (bound 0) or, once spec values are
  evaluated, spins forever because its increment is `gl_WorkGroupSize.x` - a builtin
  input that is never loaded. Both had to be seeded for execution to reach the tile code.
- **Constant decode trap**: glslang sign-extends narrow integer constants into the full
  32-bit word, so decoding must mask to the *type width* before sign-extending
  (word `0xFFFFFF81` is `char -127`, verified against `spirv-dis`; both naive decoders
  initially disagreed with that ground truth and with each other).
- **Global-variable trap**: global `OpVariable`s never execute, so a pointer register
  that defaults to 0 makes every access chain on a global base at address 0. Seeding
  `ptrs := fun id => id` (the allocation scheme) fixes the base; the pointer *contents*
  (memory) still need the Contract layout - with tiny-config push values seeded, the
  mirror run still only reaches `done` via zero-iteration loops because spec-constant
  defaults are placeholders.
- **Divergence-free assumption pays off in step counts**: the 8-lane mirror run
  executed the *same* 8116 instructions as the single-lane run of the same
  configuration - control flow is shared (head lane), so lane count multiplies
  per-instruction work, not loop iterations.  Conversely the real Intel config
  (`D_split = 8`, staging off) needs the tile loop's *direct* global K loads;
  with staging on the fill loop runs instead. Both paths were traced to their
  spec-op guards before trusting either.
- **`native_decide` cost is dominated by the long-run fixtures, and container toolchain
  paths differ**: `Semantics.lean` without `native_decide` compiles in **5 s**, with only
  the short `whole_module_degenerate_done` in **8 s**, but with only
  `whole_module_tile_fixture_done` it **exceeds 300 s** (measured, correct toolchain
  path). The tile/buffer fixtures run ~20 k instructions with seeded memory, so each
  access-chain `acOffset` (linear scan over `typeHierarchy`) multiplies out; all four
  together pushed a `lake build` past **74 min**. Diagnostic trap: Task A's container has
  `bin/lean.real` (renamed by the concurrency gate) while a fresh
  `run_spirvfa_lean_build_in_podman.sh` container has plain `bin/lean` - using the wrong
  path yields `rc=127` and, when piped through `grep -c error`, a *bogus* "0 errors / 0 s"
  that looks like success. Always capture `rc` and the raw output.
- **The concrete-transcendental route (`expF := 2^·`) is now DONE - the missing-lemma
  wall was hand-climbed (2026-12-23).**  `Spec.lean` no longer has `opaque expF`; it
  defines `expF : Int → Rat` by `Int`-constructor match (`2 ^ n` for `n ≥ 0`,
  `(2 ^ (n+1))⁻¹` for `n < 0`) and proves the full `ExpLaws` content (`expF_add`,
  `expF_zero`) by a 4-way constructor case split.  The initially-missing lemmas were
  all *derivable* in core Lean 4.34 and are now in the package: `rat_mul_left_cancel`
  (via `Rat.mul_eq_zero` + distributivity), `rat_inv_mul` (via cancellation + a
  7-step `calc`), `rat_pow_add` (induction on the exponent), `rat_pow_ne`
  (`native_decide` for `1 ≠ 0`/`2 ≠ 0`, then `mul_eq_zero`), and the two cancellation
  forms `pow2_inv_add`/`pow2_inv_add2`.  The genuinely absent identifiers measured
  earlier (`Rat.mul_one_div`, `Rat.one_div`, `Rat.div_eq_mul_inv`, `Rat.pow_ne_zero`,
  `Int.induction_on`, `Rat.div_eq_iff`) were *bypassed*, not needed: division was
  never required because the model uses `⁻¹` + cancellation.  Evidence:
  `SpirvFA.expLaws : ExpLaws`, `RunModel_eq_SpecFA_concrete` (closed, no hypothesis),
  and two kernel-evaluated `native_decide` instances on a 3-element row - including
  `RunModel ([0,5,-3],[1,2,3]) ≠ 0` as a non-vacuity witness (with `opaque expF` both
  sides of such an equality would have computed to `0 = 0`).
- **`RunModel` evaluation forces a semantics-preserving guard in `Online.step`.**
  The fold's first step rescales by `expF (negInf - m') = 2^(≈2^62)`, which panics the
  compiler (`INTERNAL PANIC: Nat.pow exponent is too big`) - no exact `Rat` can
  materialise it.  Fix: while an accumulator is still `0` the terms `a * st.l` /
  `a * st.o` are provably `0` (`Rat.mul_zero`), so `Online.step` computes them only
  in the `else` branch (with `a` moved *inside* the guard - Lean's `let` is strict,
  so a top-level `let a := expF (st.m - m')` would still evaluate it).  The
  interface lemmas `step_l`/`step_o` re-derive the plain recurrence exactly, so
  `run_l_inv`/`run_o_inv`/`online_single_row` prove the same statements as before;
  `RunModel` is the same function, now computable.
- **`extExp2` is now concrete (`2 ^ Rat.floor`) and the emitted exp path is fully
  reverse-engineered (2026-12-23).**  Facts measured from `flash_attn.spvasm`:
  `USE_EXP2 = !LOGIT_SOFTCAP` with `LOGIT_SOFTCAP = (Flags & 4) != 0`, `Flags`
  defaults to 0 and is not in `intelSpecOverrides`, so the **Exp2 branch executes**
  (10 `BranchConditional %USE_EXP2` pairs; `Exp`/`Tanh` sides are dead for this
  instance).  Scores reach `Sf` unscaled (Q·K with the fixture's `Q=e0`,
  `K[tok][0]=score`; the `slope*log2e` multiply only touches the mask term, and
  `slope = pow(push[27/28], odd)` with those push words = 0, so the mask term is 0
  either way).  `Mf` carries a spec-constant offset `c` (`Select(USE_EXP2,
  2.99979591, 2.07929993)`), which **cancels in every rescale** (`Moldf - Mf` is an
  exact integer) but appears as `score - max - c` in the new-score term; there the
  device's `OpFConvert %half` rounds `2^(k-2.99979591) = 2^(k-3)*1.00014157...` to
  exactly `2^(k-3)` = `2^floor`, so the floor model equals the device-visible value
  at both reachable sites.  The `sink`-normalisation block is gated by
  `push[26] & 16777216` (fixture word 321 = 0) and unreachable.  `extExp`/`extTanh`
  stay opaque (dead branches), `extPow` opaque (its only consumer, `slope`, enters
  solely through the zeroed mask term).  Evidence: `SPIRVFA_BUILD_OK` at
  `artifacts/spirvfa-build-20261223T025133Z.log`, all pre-existing theorems intact.
- **`Run`-level evaluation for the row fixture: measured state (2026-12-23).**
  The Python mirror (`mirror_tiny_stride.py`, same disassembly + fixture row
  `[2,0,-1,1]/[3,1,4,2]`) **completes in 8411 steps, `done=True`**.  The Lean model
  on the same row does **not** complete at fuel 12000 (`native_decide` false, 24 s),
  20000 (false, 126 s) or 30000 (false, 289 s) - exactly the known stride-correction fallout
  (`whole_module_push_seeded_done` was withdrawn as false at fuel 20000), so the
  Lean/mirror control-flow divergence is the *pre-existing* open issue, not a
  consequence of concrete `extExp2`.  Evaluating `Run` (fuel 50000) exceeds 560 s:
  state closures (`ptrs`/`regs` function chains) make late steps superlinear
  (12000 steps = 24 s, 20000 = 126 s, 50000 > 560 s), so `Run`-level `native_decide`
  is structurally intractable until the completion divergence is fixed.  The binding-5
  store log also shows the **O-address debt is real**: the shader writes the LSE
  pair (`Lf[r]`, `Mf[r]*ln2`) through the `lm_offset` formula, the mirror's binding5
  base+0 holds 0 while nonzero values land at +16384, so `runOutput`'s
  "offset 0" derivation is contradicted by execution for this fixture.
- **`Run = RunModel` DISCHARGED for two concrete rows (2026-12-23,
  `SPIRVFA_BUILD_OK` at `artifacts/spirvfa-build-20261223T082948Z.log`):**
  `emittedImplementsModel_canonical` (row `[2,0]/[3,1]`: Run = RunModel = 13/5)
  and `emittedImplementsModel_row2` (row `[5,-3]/[2,4]`, negative score
  included), both by kernel `native_decide` - the first discharged instances of
  the importer obligation `Obligations.emittedImplementsModel`.  Two earlier
  diagnoses were WRONG and are recorded here as retracted: (a) "stale Pf[row]
  col-0 weight" was an artifact of `[:6]`-truncated step lists - the full
  timeline is W(col0)@4723-4879 -> A(c0,d0..d1)@5004-5293 -> W(col1)@5417-5573
  -> A(c1,d0..d1)@5698-5987 -> O-stores@7628-8082, exactly the GLSL's
  `for c { Pf[r]=w(r,c); for d { for r { Of[r][d]=fma(Pf[r],Vf,Of[r][d]) } } }`
  (`Of[r][d]` sums over the KV columns inside the c-loop), and (b)
  "partial-vs-sum output" misread `Of[r][c]` (it is `[r][d]`, already summed
  over c).  **The real bug was the fixture grid**: the shader's K and V indices
  are `vcol*v_stride + d*D_split` in 8-byte v4half elements (measured 0, 8, 32,
  40) = **256 bytes per token**, while `bufferElem` placed K at stride 16 and V
  at stride 64 - so `scores[1]`/`values[1]` were never read (row `[2,0]` masked
  it because `scores[1] = 0`).  With K and V both on the 256-byte grid,
  `Sf = [5,-3]` reads correctly and both rows close exactly.
- **Second GPU closed: RTX 3060 FA_SCALAR tuning machine-checked + `Run =
  RunModel` proved for two rows (2026-12-23):**
  - New module `lean/SpirvFA/ScalarTuning.lean` - line-faithful transcription
    of ggml's scalar flash-attention tuner from `ggml-vulkan.cpp` @ commit
    `0dc1839057881c3e00f5dcfc8f957153586b2d6d` (`get_fa_tuning_params_scalar`
    1318-1446, `ggml_vk_flash_attn_scalar_shmem_support` 11021-11072,
    `ggml_vk_fa_scalar_uses_mmq` 11012-11019, `fa_block_bytes` 1630-1636,
    `get_fa_spec_constants` 1652-1690, `fa_aligned` 11588-11596), device
    facts from the captured `vulkaninfo` (subgroup 32 fixed, shmem 49152 B,
    `shaderFloat16`, driver NVIDIA_PROPRIETARY 620.73.04).  Proved by
    `decide`/`native_decide`: `rtx3060_fa_scalar_tuning` (**Br=8, Bc=32,
    row_split=1, d_split=8, workgroup=128, SubGroupSize=32,
    SHMEM_STAGING=1**), `rtx3060_scalar_shmem_support` (the fit check totals
    7616 B <= 49152 B, which is exactly why block_rows is *not* halved and
    staging stays on), `rtx3060_fa_aligned` (Clamp=0), `rtx3060_fa_scalar_spec`
    (all 19 specialization constants), `nvidiaScalar_spec_overrides_match_ggml`
    (the model's register-keyed override list equals the ggml table joined
    with the SpecId->register map parsed out of `flash_attn.spv`), and
    `nvidiaScalar_instance_matches_ggml`.
  - `emittedImplementsModel_nvidiaScalar_canonical` (Run = RunModel = 13/5)
    and `emittedImplementsModel_nvidiaScalar_row2` prove the importer
    obligation for a real scalar instance on the **second GPU** by kernel
    `native_decide` (175 s / 177 s).  Four concrete instances now discharge
    `emittedImplementsModel` (2 Intel + 2 RTX-scalar).  Persisted build:
    `artifacts/spirvfa-build-20261223T115300Z.log` (`SPIRVFA_BUILD_OK`,
    18 jobs: `SpirvFA.ScalarTuning` + `SpirvFA.Tolerance` included).
  - Measured on the NVIDIA run: the shader's group instructions - 5
    `OpGroupNonUniformShuffleXor` sites (the D_split reduction) plus
    `OpGroupNonUniformAll` - execute **112** times (Intel run: 24), and the
    run still closes.  The value semantics that makes this work is documented
    at `Semantics.lean:858`: the single-lane shuffle contributes 0 (no
    sibling lane exists), which is exact here because the fixture puts all of
    Q.K's mass in d-slice 0 - the slice whose cross-lane sum adds nothing.
    Inputs with mass in other d-slices need the multi-lane `Run` (workgroup
    memory sharing across lanes remains the open item in `Lanes.lean`).
  - Remaining surface for the RTX **cm2** path (what ggml actually selects on
    this GPU): the emitted `flash_attn_cm2.spvasm` contains **41
    cooperative-matrix instructions over 6 opcodes** -
    `OpCooperativeMatrixPerElementOpNV` x18, `...LoadTensorNV` x9,
    `...ReduceNV` x7, `...MulAddKHR` x3, `...LengthKHR` x3,
    `...StoreTensorNV` x1 - plus cross-lane workgroup memory; that is the
    exact model surface left for the PROGRESS "RTX coopmat instance" item.
- **cm2 cooperative-matrix semantics: spec model + coverage for every emitted
  site (2026-12-23):** `spir-v/gen_coopmat_sites.py` slices the 41
  cooperative-matrix *operation* instructions out of the emitted
  `flash_attn_cm2.spv` (sha256 `18ecb5af29bcb1de1f8ae5486e73d6fd99652736aa3327abefc95abf8146b4a3`,
  4303 instructions total) into `SpirvFA/CoopMatSites.lean`; Lean re-decodes
  wordCount/opcode from the sliced first words itself.  Opcode identification
  was pinned by word-count shape (4459 MulAdd = wc6, 4460 Length = wc4) and
  cross-checked against the disassembly (spvasm instruction count 4303 =
  binary pc count; pc1932 = `OpCooperativeMatrixMulAddKHR`, pc1944 =
  `OpCooperativeMatrixLengthKHR`); the 3 sites with opcode 5370 are
  `OpTypeTensorLayoutNV` (type declarations) and are excluded by an explicit
  opcode filter, so the operation counts match the disassembly exactly
  (PerElementOp 18, LoadTensor 9, Reduce 7, MulAdd 3, Length 3, StoreTensor 1).
  `SpirvFA/CoopMatModel.lean` gives exact-`Rat` spec semantics for all six
  (elementwise map, pairwise axis fold with the RowAndColumn smear the
  `coopMatReduceNV` uses require, tile mma `A*B+C`, element count, tensor
  load/store through `base + (i*stride + j) * elemBytes`) and proves:
  `cm2_sites_all_modelled` (coverage), `cm2_site_op_counts`,
  `cm2_site_wordcounts_ok`, `coopMatOp_opcodes_modelled`, plus 7 combinator
  sanity theorems (`mulAddKHR_ex`, `reduceNV_row_ex/both_ex`,
  `lengthKHR_ex` = 8*32 = 256 = Br*Bc of the emitted `%1846` type,
  `loadTensorNV_ex`, `storeTensorNV_ex`, `perElementOpNV_ex`).  Recorded
  honestly as still open: device/tensor-core mapping, bit-exact f16, the NV
  decode callbacks at instance level, and the whole-shader refinement.
- **LIVE GPU RUNS on both GPUs: bit-identical across vendors, but the model
  does NOT reproduce device numerics - quantified (2026-12-23):**
  New reproducible harness `spir-v/run_live_gpu_probe_in_podman.sh` +
  `spir-v/live/{vulkan_fa_probe.c,mkfixtures.py}`: the emitted
  `flash_attn.spv` is run on the **Intel UHD 630** and the **RTX 3060**
  (Podman, `/dev/dri` + ICD + **`/usr/share/glvnd` mount - without glvnd the
  NVIDIA ICD fails `vk_icdGetInstanceProcAddr` and is silently skipped**),
  with push/spec/Q/K/V bytes derived from the model's own fixture tables
  (`intelPushTableSplit1`, `bufferElem`, `intelSpecOverrides` /
  `nvidiaScalarSpecOverrides`), dispatch (1,1,1) (N=4, Br=4/8 -> Tr=1).
  Evidence: `spir-v/live/out/live_run.log` + 26 O-buffer dumps (exact f32 bits).
  * **Intel == NVIDIA bit-for-bit on all 13 rows** (identical `o0bits` every
    row) - no vendor/driver numeric difference on the scalar path.
  * **Device != model (structural, not rounding).**  Canonical row: model
    `Run = RunModel = 13/5` (proven) vs **device `0.371337890625`
    (0x3EBE2000)** on both GPUs.  Three-way: spec == model-interpreter (2.6)
    != device (0.3713).
  * **Root cause: KV-column coverage.**  The model simulates ONE thread
    (`tid = 0` -> `col_tid = 0` -> KV idx `{0,16}`, 2 columns); the device's
    16 `col_tid` threads cover `idx 0..31` (32 columns).  The fixture defines
    scores/values only at those 2 real slots; the other 30 zero-score slots
    each contribute weight `exp2(f16(0-m-c))` to the denominator `l`
    (canon: device l = 0.125+31*0.03125 = 1.09375 vs model l = 0.15625 =
    exactly 7x -> device = model/7).  Diagnostic probes P1-P5
    (`spir-v/live/mkfixtures.py`, correct-softmax = 1.0) pin it:
    P5 (single KV token!) gives device `0.1142578125` = `0.125 * f16(1/1.09375)`
    (32-slot denominator) while the model's interpreter gives `4/5`
    (2-slot) and the spec gives `1`.
  * **Device arithmetic reconstructed bit-exact on 8/13 rows**:
    `o = num * trunc_f16(1/l)`, `num = sum_c v_c * w_c`,
    `w = exp2(f16(s - m - c))` (f16-rounded argument -> exact powers of 2),
    `l = sum over the 32 KV columns`.  Verified exactly for canon
    (0.40625 * 117/128 = 0.371337890625), eq, neg, P1-P5, huge (o = 3.0).
    row2/big/tiny retain ~1e-3 residuals in the reconstruction (open).
  * **Consequence:** the four `Run = RunModel` theorems remain true as
    model==spec statements, but **runtime confirmation against the device
    FAILS** - the single-lane `col_tid` coverage and the f16 reciprocal are
    the measured gaps; this is precisely the `RunFP`/tolerance layer that was
    recorded as open, now with hard numbers.  Fix options: multi-lane `Run`
    over the 16 `col_tid` threads with a shared `l` reduction (+ f16
    reciprocal semantics), or a fixture whose push (KV/Bc/cols_per_iter)
    matches the 2-token score list.
  * **No hardware/driver bug found**: both GPUs agree exactly; the divergence
    is model-vs-device.
- **LIVE BUG HUNT - numeric findings (2026-12-23, tool `spir-v/live/shader_model.py`,
  evidence `spir-v/live/out/*.bin` + fixtures `spir-v/live/fixtures/shapes/`):**
  A bit-faithful Python model of the emitted SPIR-V (32 KV slots, `M = max(s)+C`
  with `C = f32(2.99979591)`, `Pf = f16(exp2_f32(s-M))`, f16 `Of`, then
  `Lfrcp = f32(1/Lf) -> OpFConvert %half -> OpVectorTimesScalar`, per
  `flash_attn.spvasm` lines 5270-5324) reproduces **19 of 22 device rows
  bit-exactly** under IEEE round-to-nearest-even, on both GPUs:
  * **Finding 1 - the "f32acc" path stores f16-quantized outputs.** Every
    nonzero O cell across all 60 dumps lies exactly on the f16 grid (low 13
    f32 mantissa bits zero) although binding 5 is `D_TYPE = float`, because
    `Of` is `FLOAT_TYPEV4` (f16) and the reciprocal is cast with
    `FLOAT_TYPE(Lfrcp)` (`flash_attn.comp:189,821`). Deviation from the
    correct f64 answer reaches **8616 f32-ULPs** (frac row: device
    0.0421447754 vs correct 0.04217687075 = 1 f16-ULP), i.e. the advertised
    f32 output carries only f16 precision (plus f16 accumulation error at
    larger KV - untested here).
  * **Finding 2 - unexplained rounding anomaly, reproducible, both drivers.**
    For the three `[0, -2]` score rows (`neg`, `negswap`, `negv21` - V
    swapped, so the anomaly is **V-independent** -> isolated to the
    `Lfrcp = f32(1/Lf)` path) the device produces the value predicted by
    **round-toward-zero** of `OpFConvert %half` (e.g. neg: position
    1048.576 -> 1048), while `disc*`/`ndisc*` rows prove the same
    instruction uses **round-to-nearest-even** elsewhere (ndisc1 position
    1054.905 -> 1055 = RNE; disc1 frac 0.99 -> RNE), including
    negative-score and near-half-way positions. The two behaviors are
    contradictory for any single rounding rule; `neg`'s model value
    0.10406494140625 vs device 0.10394287109375 (2 f16-ULPs low) is
    **bit-identical on Mesa/Intel and NVIDIA proprietary** - so not a
    vendor-specific quirk; root cause NOT isolated (l, num, exp2 args,
    offset C and bounds all verified consistent). Reproduce:
    `python3 spir-v/live/shader_model.py`, fixtures `shapes/{neg,negswap,
    negv21,disc1..4,ndisc1..3}`.
- **LIVE BUG HUNT - async ordering + irregular shapes (2026-12-23,
  `spir-v/run_shape_async_in_podman.sh`, logs `spir-v/live/out/
  {shape_async_run,split_canary_run}.log`):**
  * **No race/flakiness**: 300 back-to-back re-dispatches of the same
    pipeline, outputs byte-compared -> `FLAKY=0` on both GPUs; every
    `barrier()`-guarded shared-memory reduction in `flash_attn.comp` ran
    deterministically.
  * **No out-of-bounds writes**: O buffer pre-filled with `0xDEADBEEF`,
    `CANARY_DIRTY=0` beyond the written cells (canon + n5, both GPUs); the
    `global_row < N` guard is live-verified: with N=5 the row-5 slot keeps
    the canary while row 4 is written with the predicted exact value
    **0.125** (zero-Q tail row: all scores 0 -> l=32*1/8, num=(3+1)/8).
  * **N-tail invariance**: O[row0] is byte-identical (0.371337891) for
    N in {1,4,5} (dispatch 1 or 2 tiles) - no cross-tile contamination.
  * **KV push field is inert** with `split_kv=1`: KV in {1,31,32,33,64} all
    give the identical base output (tile count = `k_num`, not KV/Bc).
  * **Degenerate config**: `split_kv=0` makes the KV loop never execute for
    ANY KV -> silent all-zero O (the model's documented `end_j = 0` trap);
    production ggml push uses `split_kv = 1`, so this is a latent footgun,
    not a production bug.
- **LIVE BUG HUNT - 8-bit quantized (Q8_0) K/V campaign (2026-12-23, tools
  `spir-v/live/mkquant.py` + `spir-v/run_quant_in_podman.sh`, log
  `spir-v/live/out/quant_run.log`, dumps `f__*`/`q__*`):**
  * **No decode/addressing bug: Q8_0 is bit-exact vs F16.** For values exactly
    representable as `d * qs`, all **30/30** variant-runs (5 rows x
    {K8V16, K16V8, K8V8} x {Intel, RTX}) match the F16 baseline
    **bit-for-bit over all 4 rows x 64 dims**, including rows 1..3 (zero-Q
    uniform-P rows) and the byte-grid-aliased cells below. Encoding used the
    ggml-faithful stride `nb11 = row_bytes/34 = 2` with the verified map
    `ib = 2*kcol + slot'/8, iqs = 4*(slot'%8)` (injective for `slot' < 16` -
    no block aliasing), `d = f16(value), qs = 1`, all other elements 0.
  * **The F16 byte grid aliases `(kcol, slot')`** - fixture value at byte 256
    is read by the F16 path at **8 positions** `(kcol, slot') = (kcol,
    32-2*kcol), kcol in 9..16`, which is why O[row0] is nonzero at dims
    0,8,16,...,56 (each aliased read contributes `P_c * V_c` at a different
    dim). The Q8 fixture reproduces all 8 cells (each lands in its own block)
    -> bit-exact. O layout law confirmed by exact value prediction:
    `cell(r, d) = 64*N*r + d` (N=4: rows at cells 0/256/512/768; n5 row4 at
    byte 5120).
  * **Rounding isolation for the `Lfrcp` anomaly (Finding 2):** a V-side
    dequant probe places `d = 33/64, qs = 63` so `d*qs = 32.484375` is an
    **exact f16 midpoint** (between 32.46875, mantissa odd, and 32.5, even).
    Device output on BOTH GPUs = `1.27148438` = model(**RNE** -> 32.5);
    model(RTZ -> 32.46875) = `1.27050781` != device. So the Q8 dequant
    `f16(d) * qs` multiply (and its f32/f16 conversion) rounds
    **round-to-nearest-even correctly on Mesa and NVIDIA** - the unexplained
    `[0,-2]` anomaly is therefore **specific to the `Lfrcp = f32(1/Lf) ->
    OpFConvert %half` position**, not a general f16-rounding failure of either
    driver. (K-side probe `qmult` is inconclusive by construction: the f16
    `exp2` of the softmax absorbs sub-half-step score changes - negative
    control recorded.)
  * **Q8 + irregular shapes:** N=5 (zero-Q tail row) and KV push 31/33 are
    bit-exact vs their F16 shape baselines on both GPUs - no block-boundary
    or tail bug in the quantized path (`split_kv=0` silent-zero remains the
    only degenerate config, F16 and Q8 alike; production uses `split_kv=1`).
  * All Q8 dumps remain on the f16 grid (Finding 1 unchanged).
- **The Python mirror is no longer a value reference: it carries the old
  struct-stride-0 bug on push chains.** At pc5811 (`push[31] > 1`) the mirror
  reads push field 0 instead (stride 0 -> `N` = 4 > 1 -> takes the *then* branch)
  while the model, with the fixed stride-1 chain, reads `k_num` = 1 (table word
  326) and takes the *else* branch - the model's path is the fixture-correct one.
  The mirror's pc-trace therefore diverges from the model at step 321 and its
  ordering observations must not be used as ground truth.
- **This turn's fixture/model fixes (all verified by build + probes):**
  push struct member stride 0->1 in `typeHierarchy` (member 23 now reads word
  318 = scale 1/8, so `q_scale = (1/8)*L`); `scalarOf` (composite-aware operand
  read: `OpVectorTimesScalar` results in `comps` were read back as 0 through
  `regGet`, which zeroed the whole Q-scale chain -> `qv` = 0 -> dot = 0);
  Q pre-scale `8/L = 67108864/12102203` in `bufferElem` (so `q_scale*Q*K = K`
  exactly, giving `Sf = [2, 0]` raw); V token stride 16->64 bytes (the shader's
  `v_offset = tok * D_split` elements of an 8-byte v4half, measured fetches at
  +0/+64); `fixture_v_tok2` re-seated to the new grid.  Package: `SPIRVFA_BUILD_OK`,
  179 theorems, 0 `sorry`.
- **`native_decide` silently evaluates `opaque` constants as `0`** (measured, not
  assumed): with `extExp2 : Rat → Rat` declared `opaque`,
  `extExp2 0 = 0 := by native_decide` **succeeds**, `extExp2 1 = 0` succeeds, but
  `extExp2 0 = 1 := by native_decide` is reported **false**. So the native backend gives
  an opaque constant a zero default rather than erroring. Consequence: every
  `native_decide` theorem that runs the interpreter is really reasoning about the
  *`exp ≡ 0` abstraction*. That is why `whole_module_degenerate_done` holds (zero memory
  means the tile loop never reaches `exp`) while `whole_module_push_seeded_done` is false
  under native evaluation yet completes in 8411 steps in the Python mirror with real
  `exp2`. Any future value-level theorem must either give the transcendentals a concrete
  body or avoid `native_decide` for those runs - otherwise the "proof" is about the wrong
  function. This is the deepest reason `Run = RunModel` cannot be closed by evaluation:
  both sides are opaque (`extExp2` / `expF`), and neither can be compared numerically.
- **`autoImplicit = false` only applies under `lake`**: `spir-v/lean/lakefile.toml`
  sets `leanOptions = { autoImplicit = false }`, so a direct `lean Foo.lean` test run
  (my usual fast check) accepts auto-bound `α β`/universe levels that the real
  `lake build` rejects - `Lanes.lean` passed the direct check and failed the persisted
  build (`Unknown identifier α`, plus cascading `expected structure` and
  `native_decide ... uses 'sorry'` errors on every theorem downstream of the broken
  def).  Always test with `lean -DautoImplicit=false` to match the package; explicit
  `{α : Type u}` binders plus a `universe u v` declaration fix it.
- **Single-lane dead end (structural)**: `cols_per_thread = Bc / (WorkGroupSize /
  D_split / row_split)`, so `D_split = 1` (the only single-lane-compatible value,
  since `D_split >= 2` forces the shuffle) makes the tile loop bound 0 - the
  single-lane model can *never* execute the tile loop. Lane-indexed state is
  mandatory; answered by `Lanes.lean` (lockstep `LState`, shuffle = `l XOR mask`).
- **Staging guard**: the global->shared staging loop is gated by spec-op
  `SHMEM_STAGING != 0`; with the default 0 it never executes and no buffer loads
  occur at all on that path (only the Q register load and push loads). Forcing
  staging on in the mirror revealed the executed K/V token stride is 16 bytes.
  Spec-gated regions must be identified by tracing their spec-op guards, not by
  assuming the tile loop implies staging.
- **Shuffle guard**: the first subgroup shuffle is not guarded by subgroup size at all -
  it is the D_split reduction loop (`s = D_split/2; s > 0; s >>= 1`), so D_split=8 (Intel)
  executes it and needs cross-lane state; D_split=1 (fixture) skips it legitimately.
  Diagnosed by tracing `s_0` back to its spec-op definition (`UDiv %D_split %uint_2`)
  rather than guessing from the opcode.
- **Same fate for the 8-lane run.** `whole_module_8lane_done` (fuel 50000) ran 35+ min
  and, probed at fuel 20000, was *false* - the lane-parallel run also stops completing
  once the strides are correct. Both were dropped; the persisted artifact
  (`spirvfa-build-20261222T230147Z.log` -> **SPIRVFA_BUILD_OK**, 17 jobs, 6.8 s for
  `Semantics`) now rests on `whole_module_degenerate_done` plus the standalone `Lanes`
  theorems (shuffle exchange, D_split=4 reduction, `OpGroupNonUniformAll`). Reinstating
  the push-seeded / 8-lane runs needs their fixtures re-derived against the corrected
  memory model - tracked as open in PROGRESS.
- **A whole-module theorem can silently stop holding after a memory-model fix.**
  `whole_module_push_seeded_done` (tiny push table: `KV=4`, `split_kv=0`) held before the
  stride fixes; after them it became *false* at fuel 20000 (and did not finish at
  200000 - 50 min of `native_decide`). The mirror, still on the *sum-based* access chain,
  completed in 3100 steps, which is exactly why the mirror could not predict this: the
  stride-aware path changes which values are read, hence the control flow. Action taken:
  dropped that theorem, keeping `whole_module_degenerate_done` as the whole-module
  completion evidence, and recorded that the push-seeded configuration needs
  re-derivation (its `split_kv=0` / `KV=4` fixture interacts with the corrected strides).
  Method note: probing at a *small* fuel first makes a non-completing run fail fast
  instead of burning an hour in `native_decide`.
- **Second stride bug: `OpTypeArray` size omitted the length multiplier.** The first
  stride fix still computed `stride_of(array) = stride_of(element)` instead of
  `length * stride_of(element)`, so a *nested* array (`Of : v4half[2171][2227]`) got row
  stride **8** instead of **17816** and `acOffset` computed `r*8 + d*8` rather than
  `r*17816 + d*8`. Symptom: `whole_module_push_seeded_done` flipped to *false* after the
  first stride fix (the execution path changed). Caught by dumping the generated
  `typeHierarchy` for the `Of` pointer type and comparing against the type chain
  (`pointer -> array[2171] -> array[2227] -> v4half`: 2227 * 8 = 17816). Runtime arrays
  keep element-size-only semantics (their length is runtime), which is why the buffer
  pointers were unaffected. Lesson: validate a stride table against the *full* type
  chain, not just one level.
- **OpAccessChain stride bug (root cause of O=0)**: the interpreter summed access-chain
  indices (`base + idx0 + idx1`) instead of walking the type hierarchy and computing
  `sum(idx_i * stride_i)`. This is invisible for buffers whose index arithmetic already
  bakes in byte strides (K loads), but wrong for `Of[r][d]` (`v4half[rows][cols]`, stride
  `cols*8`/`8`) — the O write then read `Of[0][0]` (always 0) instead of the accumulator.
  Fix: a `typeHierarchy` table emitted by the generator (pointer/array/vector levels with
  byte strides) + `acOffset` in Lean, mirrored in Python. Measured effect in the mirror:
  O stores went from 8 (all zero) to 16 with nonzero values. The struct level uses stride 0
  (member-0 offset), exact for these buffers whose runtime array is member 0.
- **Word-indexed push constants**: glslang access chains on the push block index by
  *word* (field number), not byte offset - seeding byte offsets made every field but the
  first read 0, silently disabling the KV tile loop (`end_j` computed from a zero
  `split_kv`). Diagnosed by logging executed instruction blocks: main idx 800-2400
  (the tile loop) never executed, and the loop-head condition read a callee-computed
  `end_j` whose inputs were zero. Buffer loads also only become visible once call
  arguments are bound to parameters - before that, callees read through unbound
  parameter pointers at id-as-address locations.
- **Register-file representation matters more than algorithm**: a lambda-chain register
  file (`fun x => if x = r then v else old x`) makes every read linear in the number of
  prior writes, so whole-module runs are quadratic (measured: fuel 401 = 2 s,
  fuel 4001 > 240 s, whole run > 600 s). An `Array Rat` file (`Array.set` needs an
  in-bounds proof argument in Lean 4.34 - wrapped in a total `arrSet`) makes reads/writes
  O(1). Related trap: a `let vals := specValuesOv ov` inside a returned closure was
  *not* shared by the compiler (each of 8192 materialization reads re-ran the fold);
  evaluating the fold once as a strict argument of an array-builder fixed it (120 s -> 1 s).
- **Phi predecessor trap**: an `OpPhi` incoming label names the *branching* block, not the
  phi's own block - and a callee's labels must not clobber the caller's. Fixed by recording
  `predLabel` at the transfer (branch/switch), consuming it at the target `OpLabel`
  (`jumped` flag), and saving/restoring the caller block in each call frame. Diagnosed by
  tracing the last executed blocks: the false edge enters the phi block directly from the
  entry block (label 5) after a call+return, so any "last label seen" scheme fails twice.
- **Server restarts** repeatedly cancelled background monitors; each time the monitor had
  to be re-armed. Task A itself kept running (Podman container survives host-side restarts).

---

## 7. Where both tasks stand

| | state |
|---|---|
| **Task A** | `tensorlean-verify` Up 40 h, **7817/7992**, static verification **PASSED**, OOM frozen at 21 under the 1-job gate, **no `tensorlean-proofs-*.7z` yet** (packaging runs after build exit). |
| **Task B** | 14 Lean modules, **158 theorems, 0 `sorry`**; **persisted `SPIRVFA_BUILD_OK`** for the corrected-stride source (`spirvfa-build-20261222T230147Z.log`, 17 jobs); three emitted variants all `spirv-val PASS` (scalar / cm1 / cm2) with sha256 recorded in `references/manifest.md` and source+define shas in each `instance.json`; `RunModel_eq_SpecFA` proved; `ASSUMPTIONS.md` + `COMPLETE-MODEL.md` §4.1 tie claims to Lean artifacts. Still open (8 items, research-level or device-gated): `emittedImplementsModel` (`Run`/`RunFP`/`tolerance` still `opaque`, no `Run = RunModel`), `tolerance` envelope, coopmat semantics, scalar/coopmat/Split-K proofs, and live-GPU runtime confirmation. |

**Blocking item:** none requiring user input. Task A is purely waiting on the in-container
build; the gated rerun is prepared in `verify/run_verify_in_podman.sh`.

---

## 8. LIVE cm2 (tensor-core) campaign — RTX 3060, FA_COOPMAT2 (2026-12-24)

Tools: `spir-v/live/mkcm2.py` (10 fixtures), `spir-v/live/cm2_model.py` (bit-faithful
model), `spir-v/run_cm2_in_podman.sh` (runner, mount pattern from `run_quant_in_podman.sh`),
`spir-v/live/vulkan_fa_probe.c` extended (`--dump N`, `--canary-from N`, query-then-enable
of `VK_KHR_cooperative_matrix`/`VK_NV_cooperative_matrix2`/`VK_EXT_cooperative_matrix_maintenance1`
+ `vulkanMemoryModel`/`storageBuffer16BitAccess`/`storageBuffer8BitAccess`/`shaderFloat16`).
Evidence: `spir-v/live/out/cm2_run.log` + 13 full 64 KiB dumps `live/out/cm2__*.bin` +
`live/out/xscalar__basic.bin`.

### 8.1 Runtime confirmation: `device->coopmat2` is REAL (closes a PROGRESS open item)
The emitted `flash_attn_cm2.spv` (41 cooperative-matrix ops, 6 opcodes) **creates a
pipeline and executes on the RTX 3060** inside the podman container. Probe log line:
`DEVICE_EXTENSIONS_ENABLED=VK_KHR_cooperative_matrix VK_NV_cooperative_matrix2
VK_EXT_cooperative_matrix_maintenance1 FEATURES_ENABLED=vulkanMemoryModel=1
storageBuffer16BitAccess=1 storageBuffer8BitAccess=1 shaderFloat16=1`
(log: `live/out/cm2_run.log`). This confirms the instance's derived path claim
(`status: derived_from_source_pending_runtime_confirmation` in `instance.json`) at the
"pipeline accepts the SPIR-V" level.

### 8.2 Addressing laws (derived from GLSL_NV_cooperative_matrix2.txt + spvasm + source, device-verified)
- **Q load** (`flash_attn_cm2.comp:377`, no-view layout): byte =
  `q_offset + 4*((i*Br+r)*nb01 + d)`, `q_offset = iq2*nb02 + iq3*nb03` (buffer T = uchar);
  rows `i*Br+r >= N` clamp to `clampValue=0` (Q layout mode = ConstantNV, type
  `%1696 = OpTypeTensorLayoutNV %uint_2 %uint_1`).
- **K load** (line 510, plain + `tensorViewTranspose`): byte =
  `k_offset + 2*((j*Bc+c)*nb11 + d)`; **V load** (line 591): `v_offset + 2*((j*Bc+c)*nb21 + d)`.
  K/V layout clamp mode = spec `Clamp` = **0 = UndefinedNV** (OOB = undefined behavior!).
  Strides are in units of the *matrix component type*; `elementOffset` in units of the
  buffer's element type (spec text: "index ... multiplied by the size of the component
  type of m and treated as a byte offset from &buf[elementOffset]").
- **O store** (k_num=1, gqa_ratio=1, line 686 tensor store with permute view `(1,0,2)` over
  dims `(ne2, ne1, HSV)`, implicit strides `(HSV*ne1, HSV, 1)`): f32 index =
  `o_offset + (i*Br+r)*HSV*ne1 + iq2*HSV + d`; **dropped** (clamp Constant) if
  `i*Br+r >= ne2`, `iq2 >= ne1`, or `d >= HSV`. Push provenance settled from ggml-vulkan.cpp
  @0dc18390: `p.ne1/ne2/ne3 = dst->ne[1..3]` and `GGML_ASSERT(ne2 == N)` ⇒ **ne1 = n_heads,
  ne2 = N_tokens** (O tensor = `[HSV, n_heads, N, batch]`). Verified on device:
  head2 fixture writes head-1 values at cell `64r+64` (cell64 = 0x3ff6ec0e, distinct from
  head-0 cell0 = 0x3f9b0170), n65 tail row64 written / rows ≥65 keep canary, n4 rows 0..3 only.
- **Loop bounds** (`flash_attn_base.glsl init_indices`): `k_num=1`, `KV_INTERLEAVE` off ⇒
  `start_j = 0`, `end_j = CEIL_DIV(min(KV, split_kv), Bc)`; production pushes
  **`split_kv = KV` when split_k=1** (ggml-vulkan.cpp:11758 `uint32_t split_kv = KV;`),
  so all `ceil(KV/Bc)` tiles run (the earlier note "production uses split_kv=1" applies
  only to the split_k>1 branch, line 11802).
- `FATTN_KQ_MAX_OFFSET = 3.0f*0.6931f` (=f32 2.0792999267578125), `Exp` = **natural**
  `exp()` (cm2 has no USE_EXP2 path — differs from scalar which uses exp2 with
  c = OFF*log2e = 2.99979591; the two offsets are the same constant in different bases).
  M init = `NEG_FLT_MAX_OVER_2` (bits 0xFEFFFFFF); sink block off
  (`mask_n_head_log2 & (1<<24) = 0`); no clamp on O_D (`ACC_TYPE_MAX` undefined).

### 8.3 BUG — shader reads K/V rows beyond the logical KV tensor when `KV % Bc != 0`
`Clamp=0` ⇒ `KV_bounds_check` off (scalar: `fa_kv_index` returns true for all `lin`;
cm2: tensor load clamp mode Undefined) ⇒ columns `KV..end_j*Bc-1` are read from K/V rows
`>= KV`, which are **outside the ggml tensor but inside the buffer** (robustness does not
zero them: they are in-bounds of the VkBuffer). Evidence — twin fixtures differing only in
K rows 100..127 (`kv100` marker score 30 vs `kv100z` zeroed), KV=100, split_kv=100,
end_j=2 → columns 0..127:
- `cm2__kv100.bin` row0d0 = **1.0** (weights collapse onto the 28 marker columns,
  L = 28×0.125, O = same × V=1)
- `cm2__kv100z.bin` row0d0 = **1.1105042695999146** (model-predicted: 128 columns with
  rows 100..127 = 0)
- model reproduces **both** bit-exactly (`cm2_model.py --compare`: kv100 0 mismatches,
  kv100z 1 = the known peak-row residual), i.e. the device really *reads* those rows.
Production impact: KV = `nek1` = n_tokens is arbitrary in llama.cpp (context lengths are
not multiples of 64), so real runs attend over garbage K/V rows beyond the cache tensor
**whenever `KV % Bc != 0` and Clamp=0** (both FA_SCALAR and FA_COOPMAT2; the scalar twin
is `fa_kv_index` with `KV_bounds_check = Clamp != 0`). Not a driver bug — a shader/host
contract gap (either Clamp should be 1 when `KV % Bc != 0`, or KV must be padded).
Reproduce: `python3 spir-v/live/mkcm2.py kv100 kv100z && ./spir-v/run_cm2_in_podman.sh`.

### 8.4 Device numerics model — 41271/41280 cells bit-exact; residual = spec-sanctioned impl-dependence
`cm2_model.py` implements the shader end-to-end from raw fixture bytes (f32 exp, f16
conversions, f32 S/rowsum/L, f16 O accumulator with configurable reduction). Exhaustive
hypothesis search (product rounding × reduction order × rounding mode × S/rowsum
precision) over all 10 fixtures (41 280 written cells):
- **Pinned exactly**: `Pp = f16(exp(-2.0793)) = 0.125`, `Pz = f16(exp(-4.0793)) =
  0.0169219970703125`, `L = 1.1910858154296875`, `Ldiag = f32(1/L)` — proven by a unique
  solution enumeration for basic row0: the only `(Pp, Pz, O_f16)` triple reproducing the
  device bits 0x3f9b0170 is `(0.125, 0.0169219970703125, 1.4423828125)`. exp accuracy is
  irrelevant (all f16 exp args are ≥2e-4 relative from an f16 midpoint; f32 exp error ~1e-7).
- **Best fits**: tree reduction + round-to-nearest → **10/41280 mismatches (99.976%)**;
  tree + round-toward-+inf → **9/41280 (99.978%)**. Residuals are ≤2 f16-ulp of O and
  confined to softmax-peak rows; **no uniform IEEE f16 reduction (order × rounding,
  incl. seq/rev/strided/chunk2..32, product-rounding, sacc f16/f32) reproduces all cells**
  — e.g. basic row0 d0 needs an *inflated* sum (device O = 1.4423828125 = 1 f16-ulp above
  the correctly rounded exact sum 1.44140625) while qmark row0 d1 needs the exact
  nearest (34.125), and no single scheme gives both. This is precisely what the Vulkan
  spec allows: **"OpCooperativeMatrixMulAddKHR performs its operations in an
  implementation-dependent order and internal precision"** (vkspec.html, VK_KHR_cooperative_matrix).
  ⇒ For Lean: the bridge lemma must treat the 3 MulAdd sites as order/precision
  nondeterminism bounded by the f16 accumulator's ulp, not as a fixed reduction.
- Fixture-level results (defaults `oorder=tree oround=ne`): vall 0/4096 (all rows incl.
  row0 — also proves O is f16-accumulated while L is f32: device row0 = 1.0002690553665161
  = f16(L)/L, not 1.0), kv100 0, sdot 0 (MulAdd precision probe), basic/n4/n65/kv100z
  1-2 (the shared peak-row cell), qmark 3, kv128 1, head2 1.

### 8.5 Output grid: cm2 stores FULL f32 (differs from scalar Finding 1)
`cm2__basic.bin` cell0 = 0x3f9b0170 (1.2109813690185547) has nonzero low-13 mantissa bits
⇒ **off the f16 grid**. Source reason: `O_D = f32(Ldiag) * f32(O)` stored as `D_TYPE=float`
(flash_attn_cm2.comp:667-686) — cm2's "f32acc" output really is f32, unlike the scalar
path where `Of` is f16 and every stored value sits on the f16 grid (Finding 1). The scalar
cross-check dump confirms the contrast: `xscalar__basic.bin` cell0 = 0x3f9ac000 (on-grid).

### 8.6 Robustness: no races, no OOB writes, N-tail guard correct
- `cm2__basic_rep`: **REPEAT=300 FLAKY=0** (byte-compare of the full 64 KiB O buffer across
  300 re-dispatches) — the coopmat path's shared-memory/workgroup reductions are deterministic.
- **CANARY_DIRTY=0**: basic (canary from byte 16384 = the exact written extent 64×64×4) and
  n65 (from 16640 = 65×64×4): zero canary words touched ⇒ no OOB stores.
- N-tail: n65 (N=65, dispatch 2×1×1) — row64 written with the predicted pattern, all cells
  ≥ cell4160 keep 0xDEADBEEF; n4 — only cells {0,64,128,192} nonzero, rows ≥4 zero.
- `kv128` exercises the 2-tile online rescale (eM = exp(-2) → f16 0.13531494140625);
  model matches all but the known peak-row residual.

### 8.7 Cross-check through the scalar path (same bytes, same push, scalar spec)
Fixture `live/fixtures/cm2/xscalar/` = cm2-basic's **identical push/q/k/v bytes** with the
RTX FA_SCALAR spec (Br=8, Bc=32, D_split=8, row_split=1, SHMEM_STAGING=1, SubGroup=32),
dispatch 8×1×1, run against `flash_attn.spv`. Because the scalar K/V dim-0 read law is
`8*(kcol*nb11/4)` bytes = **the same 128·kcol byte grid as cm2** with nb11=64, and only
dim 0 carries data, both paths see the *same logical problem*: scores [2, 0×63], values
[3, 1×63] over 64 columns (scalar: end_j = ceil(64/32) = 2 tiles).
- **rows 1..63 = 1.03125 bit-exact on BOTH paths** (uniform softmax: L = 64×0.125,
  O = 8.25, output = 1.03125) ⇒ layout law `cell(r,0) = 64r` and dim-0 input mapping
  cross-validated path-to-path on device.
- row0: scalar device **1.208984375 (0x3f9ac000, f16-grid)** vs cm2 device
  **1.2109813690185547 (0x3f9b0170, full f32)** — both reconstruct from the SAME
  P values (0.125, 0.0169219970703125) and L = 1.1910858154296875; the divergence is
  entirely the documented path differences: scalar normalizes with an f16 reciprocal and
  f16 `Of` accumulator (o = f16(num × f16(1/L))), cm2 with f32 Ldiag × f32(O).
  Both sit within 0.2% of each other and of the exact softmax answer.

### 8.8 Corrections to earlier assumptions (recorded so they don't propagate)
- **The cm2 O accumulator is f16, not f32**: emitted type `%1842 = OpTypeCooperativeMatrixKHR
  %half %uint_2 %Br %HSV_pad %uint_2` (Accumulator). Only `S`/`L`/`M`/`rowsum`/`O_D`
  are `%float`. (The mission brief said "O accumulates as D_TYPE=float" — the *normalization
  product* is f32, the *accumulation* is f16.)
- `split_kv`: production = **KV** for split_k=1 (not 1); end_j covers all tiles.
- cm2 uses **natural exp**, scalar uses **exp2**; offsets 2.0793 vs 2.99979591 are the
  same constant in different bases.

### 8.9 Quantized (Q8_0) K/V on the cm2 decode path + degenerate split_kv=0 (2026-12-24)
Fixtures `live/fixtures/cm2/{q8k,q8kv,kvsplit0}` (added to `mkcm2.py` with a
`pack_q8_0` block packer: ggml `block_q8_0` = f16 `d` + int8 `qs[32]`, encoded as
`d = value, qs[i] = 1` so the decode reproduces the f16 value bit-exactly);
spec overrides `FaTypeK/FaTypeV = 8`, `FaBlockBytesK/V = 34`, push strides
`nb11/nb21 = 2` (block units — `k_stride = nbk1/type_size(Q8_0) = 68/34 = 2`,
matching the NV layout's "strides are in blocks when blockSize != 1" rule; note the
`k_stride &= ~7` alignment mask of `Clamp = 0` is guarded by `bs_k == 1` and does
**not** fire for Q8_0). Evidence: `live/out/cm2_run.log`, dumps `cm2__q8k*.bin`.
- **Q8_0 is bit-exact vs F16 on cm2**: `cm2__q8k.bin` == `cm2__basic.bin` and
  `cm2__q8kv.bin` == `cm2__basic.bin` over the **entire 64 KiB O buffer**
  (`cmp` identical) although the K/V *input* bytes differ (Q8_0 blocks vs raw f16) —
  the emitted `OpCooperativeMatrixLoadTensorNV ... DecodeFunc` sites +
  `faDecodeK/faDecodeV` + `buffer_reference` block arithmetic are all correct for
  this encoding. This is the cm2 twin of the scalar Q8 campaign (FINDINGS §7).
- **Degenerate config reproduced on cm2**: `split_kv = 0` → `end_j =
  CEIL_DIV(min(KV, 0), Bc) = 0` → KV loop never executes → **all-zero O**
  (`cm2__kvsplit0.bin`: 0 nonzero cells). Same silent-zero trap as the scalar
  path; production pushes `split_kv = KV`, so this is a latent footgun, not a
  production bug.

### 8.10 Lean side of the cm2 campaign (2026-12-24) — see PROGRESS §6 for the entry
- `SpirvFA/CoopMatBridge.lean`: `mulAddKHR` unfolds to the exact SpecFA dot/accum
  sums (`mulAddKHR_eq`, `mulAdd_score_dot`, `mulAdd_rowsum`, `mulAdd_num`), the
  emitted fragment recomposed from `CoopMatModel` combinators
  (`fragStep`/`fragStep_explicit`), and the **offset-cancellation theorem**
  (`fragStep_scaled`/`fragRun_scaled`/`fragRun_normalized`): for any exponential
  satisfying `ExpLR`, the `FATTN_KQ_MAX_OFFSET` fragment differs from the
  offset-free online fold by the common factor `E (-OFF)` in both `L` and `O`,
  so `O/L` cannot depend on the constant. Key lemma set for core-Rat max/sub/add
  cancellation (`rat_max_add`, `rat_sub_add_right`, `rat_sub_add_add`,
  `rat_mul_ac`...) — `Rat.mul_left_comm` does **not** exist in core (Spec.lean
  already carried it; `Rat.add_le_add_right` is an **iff**; `max_eq_left/right`,
  `le_of_not_ge`, `not_le` are absent — use `Rat.max_def` + `by_cases`).
- `SpirvFA/Lanes.lean` extensions: loop termination (`dsplit_shift_decreases`,
  `shiftIters`, `dsplit8_iterations` = the frozen D_split=8), the **8-lane
  butterfly** (`butterfly8_sums_all` + the exact instruction-stream instance
  `dsplit8_reduction_execLanes`: masks 4,2,1 over [1..128] → all 255), and the
  **workgroup shared-memory + barrier layer** (`WGMem`, `wgStore` = queued,
  `wgBarrier` = drain-all; `wgStore_not_yet_visible`,
  `wgBarrier_makes_visible`, `wgBarrier_clears_pending`,
  `stageFill_barrier_reads` = staged-load functional equivalence). Register
  discipline gotcha: mask/tmp registers of the 3 reduction stages must be
  pairwise disjoint (stage 1's tmp would otherwise clobber stage 3's mask).
- `SpirvFA/Cm2Instance.lean`: index safety for the cm2 laws — `cm2QByte_in_bounds`,
  `cm2KByte_in_bounds`, `cm2OCell` + `cm2OCell_in_bounds(_gen)` (store guard →
  in-tensor), `cm2OCell_eq_scalar_store` (the cross-path cell-law identity),
  `cm2_wgX_covers` (dispatch at Br=64), and the **machine-checked past-KV
  precondition** `cm2_columns_exceed_kv` (`KV % 64 ≠ 0 → ceil(KV/64)*64 > KV`)
  with its exact converse `cm2_columns_exact_kv`.

### 8.11 Batch addressing verified + a division-by-zero device-loss finding (2026-12-24)
**Batch (n_batch=2) fixture** `live/fixtures/cm2/batch2` (dispatch `1 1 2`,
`ne3 = nek3 = nev3 = 2`, Q batch1 at `nb03`, K/V batch1 at `nb13/nb23`, O
`o_offset = iq3*ne2*ne1*HSV`):
- device **batch1 row0 = 1.9290788173675537 = model bit-exact** (batch0 row0
  = the known §8.4 peak-row residual; **8192 cells, 1 mismatch total**), rows
  >0 = 1.03125 in both batches — the batch terms of q_offset/k_offset/v_offset
  and the O batch offset are all confirmed on device (model
  `cm2_model.py --compare out/cm2__batch2.bin`).
- **FINDING (robustness, latent): integer division by zero wedges the GPU.**
  The shader computes `rk2 = p.neq2 / p.nek2` and `ik2 = iq2 / rk2`
  (`flash_attn_base.glsl:217-224`). A push with `nek2 > neq2` (here nek2=2,
  neq2=1) makes `rk2 = 0`, so `iq2 / rk2` is a **0/0 unsigned division —
  undefined behavior in GLSL/SPIR-V** — and on this driver (NVIDIA 620.73.04)
  the dispatch reproducibly ends in **`VK_ERROR_DEVICE_LOST (-1)`**, taking the
  device down rather than failing gracefully. Bisected to the push bytes
  (buffers/dispatch irrelevant): repro + control in
  `spir-v/live/out/div0_ub.log`, fixture `live/fixtures/cm2/bad_nek2/`.
  Production never triggers it — ggml guarantees K heads ≤ Q heads, so
  `rk2 ≥ 1` — but the shader has no guard (`rk3`/`rv2`/`rv3` are the same
  shape): a malformed or hostile push is a GPU-wedge, not a NaN. Suggested
  hardening: `max(1u, neq2/nek2)` or a host-side assert.


### 8.12 AMD Radeon 780M (RADV) follow-up — scalar cross-checks, B4/B5, and modeling gaps (2026-12-24)
Hardware: host GPU is the integrated **AMD Radeon 780M** (Phoenix3, PCI `1002:1900`,
`/dev/dri/renderD128`, no NVIDIA). In podman with `--device /dev/dri`, the
`bugs-reproduced` image reports `AMD Unknown (RADV GFX1103_R1)` (Mesa 23.2.1);
mounting host `/usr/share/vulkan/icd.d` + host libs into `ubuntu:24.04` reports
`AMD Radeon 780M Graphics (RADV PHOENIX)` (Mesa 25.2.8). All shader runs below use
the scalar `kit/flash_attn.spv` (`FA_SCALAR`) with `--device AMD`; the cm2 SPIR-V is
not runnable on RADV (see gaps). Reproducer:
`spir-v/run_amd_radv_followup_in_podman.sh`.

- **B1–B3:** already 3/3 on 780M (`BUGS.md` §G). New 22-row B2 sweep is
  bit-identical on Mesa 23.2.1 and 25.2.8: model RNE matches **19/22**, model RTZ
  **14/22**; the only non-RNE rows are `neg`, `negswap`, `negv21` (all `[0,-2]`
  scores, `Lfrcp = f32(1/3.90625) = 0x3e83126f`, halfway between f16 values
  0.255859375 / 0.256103515625; device picks the lower value), exactly as on Intel
  and NVIDIA. Q8_0 dequant `d*qs` rounds RNE on 780M: `vmult` is bit-identical to
  F16; K-side `qmult` remains a negative control (`0.388671875`, absorbed by exp2).
- **B4 reproduced on the scalar path.** Using the same twin construction as §8.3,
  adapted to the scalar `Bc=32`, `Clamp=0` byte grid (K/V column `c` at byte
  `16*c`), `KV=100`, `split_kv=100`:
  - `kv100` (K columns 100..127 marker score 30, V=1) → **1.0** `0x3f800000`;
  - `kv100z` (same in-bounds bytes, marker region zeroed) → **1.060546875**
    `0x3f87c000`; both match the 128-column padded-tile prediction and the
    f16-output grid.
  - Controls: `kv96` and `kv96z` (multiple of `Bc`, marker rows 96..127 must not be
    read) both **1.0810546875**; `kv128`/`kv128z` both **1.060546875**;
    `kv100split32` (`split_kv=32` → `end_j=1`, tile 0 only) **1.228515625**.
  This confirms deterministic past-KV reads on RADV. The cm2 twin could not be run
  on 780M (gaps below).
- **B5 is driver-dependent UB, not reproduced as a wedge on RADV.** A malformed
  scalar push with `neq2=1` and `nek2=2` (`rk2=0`, then `iq2/rk2 = 0/0`) returns
  `VK_SUCCESS` on both Mesa 23.2.1 and 25.2.8, with deterministic output
  **0.125** (`0x3e000000`); `nek3=2` also 0.125; `nev2=2` and `nev3=2` both
  **0.028564453125** (`0x3cea0000`). No device loss (the NVIDIA 620.73.04
  `VK_ERROR_DEVICE_LOST` from §8.11 is vendor-specific). The shader still has no
  guard; B5's hardening remains valid.
- **Clean scalar campaigns on 780M:** Q8_0 K/V fixtures 15/15 bit-identical to the
  F16 baseline over the full 8192-byte dump (`canon,row2,frac,neg,vmult` ×
  `k8v16,k16v8,k8v8`); three shape-push fixtures (`n5`, `kv31`, `kv33`) also
  bit-identical Q8 vs F16; 300-repeat dispatch `FLAKY=0`; default canary
  (`CANARY_FROM=8192`) `CANARY_DIRTY_BEYOND=0`. (The `n5` fixture patches N/ne1
  only; it is not a full shape model.)

**What was not fully modeled on this hardware:**
1. **cm2 / FA_COOPMAT2 is unreachable.** Host Mesa 25.2.8 exposes
   `VK_KHR_cooperative_matrix` (and `cooperativeMatrix=true`), but not
   `VK_NV_cooperative_matrix2`, `VK_NV_tensor_addressing`, or
   `VK_EXT_cooperative_matrix_maintenance1`; container Mesa 23.2.1 lacks even
   KHR cooperative-matrix. The emitted `flash_attn_f32_f16_cm2.spv` requires
   `CooperativeMatrixTensorAddressingNV` / `OpTensorLayout*NV` / BDA; handing it
   to RADV crashes inside the probe/driver (exit 139) and is not a production path
   because ggml gates `coopmat2` on the NV extensions. Thus cm2 numerics
   (f16 O accumulator, 41-site bridge), cm2 B4 twins, Q8 decode, batch/split0 and
   cm2 `nek2` UB remain unverifiable on 780M.
2. **The real AMD production FA path is cm1 (KHR cooperative matrix), not scalar.**
   On RDNA3/UMA, ggml selects `FA_COOPMAT1` and (for prefill `N>=64`) its flip
   variant; the scalar shader is the small-N/fallback path. A smoke run of
   `flash_attn_f32_f16_cm1.spv` on Mesa 25.2.8 creates a pipeline and dispatches,
   but with ad-hoc scalar/cm2-derived fixtures/specs it produced untrusted output
   (clamped `-65504` or `1.0`), and there is no cm1 addressing/numerics model or
   fixture set in the repo. This is the largest unmodeled surface on 780M.
3. **Scalar coverage is still the canonical fixture model:** HSK=HSV=64, Bc=32,
   Br=4, row_split=1, SHMEM_STAGING=0, small N/KV (plus custom B4/B5 pushes).
   Not exercised on 780M: production KV=1024 multi-tile rescale, scalar batch/GQA,
   causal/sparse/bias/ALiBi/softcap/sink paths (`Flags`/`BiasBins`/`GQA_TOK`),
   `f16acc`/`bf16`/`f32` variants, real quant types beyond synthetic Q8_0,
   non-64 HSK/HSV tails, split-K reduce shader, or end-to-end llama.cpp dispatch.
4. **B2 root cause still open:** the model labels the three rows "RTZ at Lfrcp
   f16 convert"; we have not distinguished an RTZ conversion from a
   rounding/approximation difference in the f32 division path (the value sits
   ~0.076 f16-ULP above the midpoint). No NIR/ACO dump or Lf sweep yet.
5. **B5 UB result is not modeled:** RADV's deterministic malformed-push outputs are
   observations, not a spec guarantee; the scalar model only models valid
   `rk2 >= 1` pushes.

**Next steps: modeling + bug finding on 780M:**
1. **Build the cm1 model/campaign (highest value).** Compile the pinned
   `flash_attn_f32_f16_cm1` and `flash_attn_f32_f16_flip_cm1` variants; write a
   `cm1_model.py` + fixtures for UMA RDNA3 tuning (`row_split=4`, subgroup 32,
   non-flip `Br=16/32, Bc=64`, flip `Br=64, Bc=32`, `D_split=8`) and validate
   addressing/numerics (including coop-matrix reduction impl-dependence) on
   Mesa 25.2.8. Then run B4/B5/Q8/tails/canary/batch campaigns on cm1 — this is
   the path that actually runs on the 780M.
2. **Root-cause B2** with an `Lf` sweep around f16 half-way points on 780M
   (Mesa 23.2.1 vs 25.2.8) and disassembly of the normalization `OpFDiv` +
   `OpFConvert` sequence (check whether the reciprocal itself is approximated).
3. **Extend scalar fixtures** to GQA/batch/mask/bias/tails and a production-shape
   KV=1024 rescale, and wire an actual ggml/llama.cpp Vulkan smoke test on the
   780M to catch dispatch/validation gaps outside the standalone probe.
4. **Harden and regression-test:** add B4/B5 unit/regression coverage to the kit
   (currently only `test6` covers B1–B3; B4/B5 live only in this campaign), and
   keep the `Clamp`/`max(1u, ...)` fixes in mind for all paths; validate the
   malformed-push guard does not rely on vendor-specific divide behavior.

### 8.13 780M GPU-idle clean campaign — B2 root cause characterized, B4/B5 kit regression, real-ggml cm1 matrix (2026-12-24)

All runs in this section were done with the GPU idle (the concurrent `cli-ai`
PyTorch tunable-op benchmark that caused transient `ErrorDeviceLost` /
`matrix cores: none` observations was finished; load average 0.01). No device
loss occurred in any run below.

**1. B2 root cause on RADV: the f16 conversion is RNE; the f32 reciprocal
`1/Lf` itself is computed at ~2^-13 relative precision (approximate
reciprocal), underestimating.**
- Method (`spir-v/run_amd_radv_b2_sweep_in_podman.sh`, `MESA=23|25`): 33
  fixtures isolating `Lfrcp` — scores `[0,-d]`, values `[8,0]` so
  `Of = Pf0*8 = 1.0` exactly and the stored output **is** `Lfrcp` — enumerating
  every f16 `d` whose exact `f32(1/L)` lands above an f16 midpoint (RNE vs
  truncation disagree), with `L = 31*Pf0 + f16(exp2f32(-d-C))` (31 zero-score
  slots = 30 past-KV + token 0). `rel = (r-mid)/mid` measures the distance of
  the exact reciprocal from the midpoint.
- Result, **bit-identical on Mesa 23.2.1 and 25.2.8**: every row with
  `rel >= 1.50e-4` matches the RNE model (9/33); every row with
  `rel <= 1.19e-4` matches the truncation model (24/33). One sharp threshold,
  no intermediate behavior, no rows matching neither.
- `2^-13 = 1.2207e-4` falls exactly inside the empirical gap
  `[1.187e-4, 1.501e-4]`.
- Interpretation: RADV lowers `1.0/Lf` to an approximate reciprocal with ~13
  bits of precision (systematically low), then converts to f16 with correct RNE.
  **(Refined 2026-12-29 by §8.16: a direct instruction-level probe shows the
  reciprocal *instruction* (`OpFDiv`) is correctly rounded — ~90% exact, 1-ulp
  errors in both directions, no systematic bias. The ~2^-13 therefore rides on
  the *reciprocand*: the device's accumulated `Lf` differs from the model's
  nominal `Lf` by ~2^-13 relative. The threshold behaviour below stands; the
  locus moves from the reciprocal instruction to the `Lf` value.)**
  The "RTZ-like" rows are precisely those whose exact reciprocal sits within
  2^-13 relative of an f16 midpoint: after the perturbation it lands below the
  midpoint and rounds down, masquerading as truncation. This also explains the
  original 22-row sweep (§8.12): `neg`/`negswap`/`negv21` are all `[0,-2]`
  (`rel = 7.25e-5 < 2^-13`) and every RNE row is above threshold. A true RTZ
  conversion is ruled out (it would predict RTZ on all 33 rows).
- Unverified here: whether Intel Mesa and NVIDIA show the same 2^-13 threshold
  (no such GPU on this machine); the original B2 rows are consistent with it.
  ACO disassembly of the division site remains optional confirmation.
  **(Superseded 2026-12-26 by §8.15: Intel ANV ≡ NVIDIA ≡ RADV bit-identical,
  33/33 rows.)**

**2. B4/B5 kit regression: `bugs-reproduced/test7_ggml_vulkan_scalar.py`
(new, wired into `run_all.sh`).**
- B4 **REPRODUCED** on 780M, identical on Mesa 23.2.1 (in-container) and
  25.2.8 (host): `kv100` marker=1.0 vs `kv100z`=1.060546875; controls
  `kv96`/`kv96z`=1.081054688 and `kv128`/`kv128z`=1.060546875 agree;
  `kv100split32`=1.228515625.
- B5 **NOT OBSERVED** on RADV (as documented): deterministic, repeatable
  outputs (`bad_nek2/3=0x3e000000`, `bad_nev2/3=0x3cea0000`), no device loss,
  on both Mesa versions. B5 remains REPRODUCED (device lost) on NVIDIA.
- `test1`–`test5` (PyTorch/CUDA tier) error on this host for lack of torch —
  pre-existing, unrelated to the Vulkan tier.

**3. Real-ggml FLASH_ATTN_EXT matrix on 780M
(`spir-v/run_amd_radv_ggml_fa_in_podman.sh`, Mesa 25.2.8 via host ICD/libs):**
22 curated cases × {default, noflip, scalar} = **66/66 PASS**, rc=0, zero
device loss (summary: `/tmp/opencode/amd-ggml-fa/summary.tsv`, logs in
`out/`). Pipeline selection matches the tuning + demotion code exactly:
- N>=64 aligned f16/f16 → `flash_attn_f32_f16_aligned_flip_cm1` (default),
  `..._aligned_cm1` (noflip), `..._aligned` (scalar).
- N<64 → non-flip `..._aligned_cm1`; scalar mode → `..._aligned`.
- Unaligned hsk=hsv=72 → `flash_attn_f32_f16_flip_cm1` / `..._cm1` /
  `flash_attn_f32_f16` (flip still chosen; the `aligned` name flag is false).
- Quantized K/V: q4/q4 dense `kv_view=0` N=75 → flip+aligned (because
  `use_dequant_kv` converts K/V to f16 scratch, so the f16 tuning rules apply);
  q8/q8, q8/q4 and q4/q4 `kv_view=1` (strided) → non-flip unaligned (q8_0
  rows are 68 B, failing the flip path's 16-byte `kv_16b` check → demotion).
- RADV executable statistics (Mesa 25.2.8, `GGML_VK_PIPELINE_STATS`):

  | pipeline | SGPR | VGPR | LDS | spilled | code |
  |---|---|---|---|---|---|
  | `flash_attn_f32_f16` (scalar) | 128 | 168 | 33280 | 0 | 22136 |
  | `flash_attn_f32_f16_aligned` (scalar) | 128 | 64 | 1024 | 0 | 18228 |
  | `flash_attn_f32_f16_cm1` | 128 | 96 | 22016 | 0 | 11576 |
  | `flash_attn_f32_f16_aligned_cm1` | 128 | 96 | 22528 | 0 | 12812 |
  | `flash_attn_f32_f16_flip_cm1` | 128 | 128 | 20480 | 0 | 10524 |
  | `flash_attn_f32_f16_aligned_flip_cm1` | 128 | 168 | 26624 | 0 | 11476 |

- This is the first time the **actual production cm1 path (flip and non-flip)**
  ran and passed ggml's own correctness tests on 780M — at test-backend-ops
  tolerance, not bit-exact. The bit-exact cm1 numerics model (coop-matrix
  reduction order, LDS staging) remains unbuilt; §8.12 gap #2 is narrowed to
  "runs + passes tolerance tests, no bit-exact model".

**Gap-list deltas vs §8.12:** #2 (cm1 unexercised) → cm1 flip/non-flip/scalar
all run and pass real-ggml tests on 780M; bit-exact cm1 model still open.
#4 (B2 root cause open) → **characterized on RADV** (~2^-13 approximate
reciprocal + RNE conversion; sharp threshold, both Mesa versions). #3 (scalar
production shapes) → partially covered by the real-ggml matrix (KV up to 4096,
masks, GQA, SWA, tails, quant) at tolerance level. #1 (cm2 unreachable) and
#5 (B5 semantics unmodeled) unchanged.

### 8.14 780M cm1 bit-exact campaign — FA_COOPMAT1 B4/B5/Q8/tails verified; RADV client-crash finding (2026-12-25)

Runner: `spir-v/run_amd_radv_cm1_campaign_in_podman.sh` (GPU-idle gate, `MESA=23|25`);
fixtures: `spir-v/live/mkcm1fixtures.py` (48 cases; canon anchor byte-verified against
the 2026-12-24 `/tmp/opencode/amd-hunt/cm1try` device output); analyzer:
`spir-v/live/cm1_analyze.py` (re-runnable on saved outputs). Corpus SPVs
(`flash_attn_f32_f16_cm1.spv`, `flash_attn_f32_f16_flip_cm1.spv`) used as-is;
ggml compiles GLSL→SPIR-V at runtime, so equivalence is behavioral, not byte-level.
Q8_0 on cm1 needs no new SPV: `FaTypeK/V` are spec constants (12/13) and
`USE_DECODE_K` is a runtime switch, so spec 12/13=8, 14/15=34 on the f16 SPV
exercises the dequant path.

**1. Layout model fully confirmed on device (Mesa 25.2.8, GPU idle).**
`canon_nf` reproduced the golden **0x3e46c000** (0.194091796875) on all 3 runs
(passes 1+2 and the final canary run). This validates, end to end: push-struct
order (from `ggml-vulkan-push-constants.h`), element-count stride semantics
(`nbk1/type_size`: f16→HSK=64, Q8_0→HSK/32=2), token-major K/V layout, Q f32
row addressing, and the production spec constants (WG=256, row_split=4,
subgroup=64 on 780M). All 48 cases ran 2× with **bitwise determinism**
(`DET` everywhere), canary clean (`CANARY_DIRTY_BEYOND=0` at every logical O
size: 256/16384/288/65536 B), no hangs, zero device loss.

**2. B4 (KV overrun) confirmed on FA_COOPMAT1, both modules, exact mechanism.**
Over-read occurs precisely when `KV % Bc != 0` (`end_j = CEIL_DIV(KV, Bc)`
round-up + unbounded `fa_kv_index` with `Clamp=0`), identical to FA_SCALAR/
FA_COOPMAT2:
- non-flip (Bc=64): `kv96/100/113` → K+V over-read YES (e.g. kv100:
  z=0x3dcb6000, mK=0x00000000, mV=0x3fcc2000); `kv64/128` (Bc multiples)
  → clean, all twins identical.
- flip (Bc=32): `kv100/113` → K+V over-read YES; `kv64/96/128` → clean.
- **Clamp=1 controls suppress the over-read in both modules** (`clamp1 mK ==
  clamp1 z`, and `clamp1 z != clamp0 z`), proving the bounds check is the
  switch. Production couples `Clamp = !state.aligned` (ggml-vulkan.cpp:1585),
  so ragged KV never reaches the unchecked path in production — probe-level
  exposure only, same status as scalar B4. The mK fixtures output exactly 0.0
  on nf (marker K=30 dominates softmax, V over-read is 0) — consistent with
  the mechanism, not a separate issue.

**3. B5 on cm1: deterministic garbage, no wedge (same class as scalar on RADV).**
All 8 malformed-push cases (`nek2/nek3=2 > neq2=1`, `nev2/3=2`, nf and flip):
rc=0, bitwise deterministic across passes — nf nek→0x3d800000, nf nev→0x0,
flip nek→0x3d7ff6b8, flip nev→0x0. No `VK_ERROR_DEVICE_LOST`, no hang: the
div-by-zero UB does not wedge RADV on either module (B5 remains NVIDIA-only
device-loss). Values differ from scalar's (0x3e000000/0x3cea0000) — expected,
different code path.

**4. Q8_0 vs F16 on cm1.** Non-flip: **bit-identical** (q8_nf = 0x3e46c000 =
canon_nf) — the `USE_DECODE_K` dequant path is exact. Flip: DIFFER
(0x3f21b72a vs 0x3e46baf0) — **expected, not a bug**: `flash_attn_cm1_flip.comp`
contains no quant handling at all, and production tuning gates flip on
`k_type == v_type ∈ {F16, BF16}` (get_fa_tuning_params_coopmat1), so quantized
KV can never reach flip on any device. The q8_f probe case is an unreachable
configuration; recorded for completeness.

**5. Tails clean.** `tail_nf_hsk72` (hsk=hsv=72, non-flip) → 0x3e378000 and
`tail_f_hsk256` (hsk=hsv=256 flip, Bc=16) → 0x3e37733f: rc=0, deterministic,
canary clean. No new bug classes at unaligned/large head sizes.

**6. Driver-level finding (not a ggml bug): RADV segfaults the client on SPVs
requiring unadvertised device extensions.** Under the pinned Mesa 23.2.1
(`23.2.1-1ubuntu3.1~22.04.4`, bugs-reproduced image), **all 96 coopmat runs
rc=139** — dmesg: `probe: segfault at 40 ... in libvulkan_radeon.so` — while
the scalar SPV runs fine in the same container (rc=0, correct output). Mesa
23.2.1 advertises **zero** cooperative-matrix extensions for GFX1103
(`vulkaninfo | grep -ci cooperative` = 0); Mesa 25.2.8 (host) advertises
`VK_KHR_cooperative_matrix` rev 2 + `cooperativeMatrixRobustBufferAccess` and
runs everything. The same crash signature reproduces on host Mesa 25.2.8 with
the NV-cm2 SPVs (extensions absent on this GPU): RADV crashes the client
instead of returning a clean error (e.g. `VK_ERROR_FEATURE_NOT_PRESENT`).
This precisely characterizes the earlier "cm2 not runnable on RADV (probe
segfaults rc=139)" observations: the extensions genuinely are absent
(platform limit stands), but the *failure mode* is a driver robustness bug.
Candidate upstream Mesa issue (needs maintainer-account go-ahead; see
BUGS.md §E). Cross-Mesa output comparison is therefore impossible for cm1
(23 produces no outputs); the Mesa-25 table above is the cm1 reference.

**Gap-list deltas vs §8.13:** cm1 flip/non-flip now have device-verified
B4/B5/Q8/tail behavior on the production SPVs (this section); the bit-exact
`cm1_model.py` remains open (coop-matrix MMA reduction order is
implementation-defined, same class as cm2's 41271/41280 — the device-vs-device
twin methodology used here is layout-agnostic and does not depend on it).


### 8.15 B2 threshold sweep — cross-vendor confirmation on Intel ANV + NVIDIA (2026-12-26)

- Method: `spir-v/run_b2_threshold_sweep_host.sh` (host-side; same 33-fixture
  recipe as §8.13 — scores `[0,-d]`, values `[8,0]`, stored output **is** the
  `Lfrcp` value; `rel` = relative distance of the exact f32 reciprocal from the
  f16 midpoint), run on **Intel UHD 630 (ANV/Mesa)** and **RTX 3060 (NVIDIA
  proprietary driver)**. Evidence: `live/out/b2_threshold_sweep_{intel_anv.log,
  intel_anv_analysis.txt,nvidia.log}` + `manifest.json` (gitignored; script
  tracked, re-runnable).
- Result: **bit-identical across vendors** — all 33 rows match per-row between
  Intel and NVIDIA (verified: 33/33 identical device bits, 0 differing);
  classification **9 RNE / 24 TRUNC** on both; one sharp boundary, gap
  `rel ∈ [1.187e-4, 1.501e-4]`, `2^-13 = 1.2207e-4` inside it — **exactly the
  §8.13 RADV result** (same counts, same gap).
- Narrowing: three independent compiler stacks (Mesa/ANV-NIR, NVIDIA
  proprietary, Mesa/ACO) produce bit-identical outputs with the same ~2^-13
  threshold. A vendor-specific lowering bug is ruled out; the behaviour is
  fixed by the shared inputs — the emitted SPIR-V + Vulkan semantics, or a
  shared modelling assumption (the model's `Lf`/reciprocal computation).
  Next diagnostic to discriminate: sweep `Lf` itself around f16 midpoints
  (vs the reciprocal-distance-to-midpoint axis used here); if the device's
  effective `Lf` differs from the model's by ~2^-13 relative, the threshold
  follows without any approximate-reciprocal instruction.

### 8.16 B2 mechanism decomposition — every suspect instruction is correctly rounded in isolation; the ~2^-13 is data-side (2026-12-29)

- Method: `spir-v/bugs-reproduced/kit/probe_rcp.s` — a mechanism-decomposition
  probe that measures each suspect instruction of the normalize path as an
  explicit function of its input, decoupled from the others, on the 780M (Mesa
  25.2.8, RADV). Channels (N=4096/run, 23 runs, ~87k compared points): ch0
  `y=1/x` (OpFDiv), convx `f16(x)` + convy `f16(y)` (OpFConvert, stored **as
  f16** so the compiler cannot fold the round-trip), e2 `Exp2(x)` (OpExtInst
  GLSL.std.450 — the one instruction never measured before), ch3 end-to-end
  `f32(f16mul(Of,f16(y)))` (OpVectorTimesScalar). Inputs: the 68 family `Lf`
  values + every f16 midpoint, every f16 normal/subnormal, midpoint±1ulp.
- Results (`/tmp/opencode/b2-mech-mesa25/`, MESA=25):
  - **OpFDiv (reciprocal): essentially correctly rounded** — ~90% exact; the
    remainder 1-ulp, in **both directions** (family points low=5/high=3; mixed
    over all sets). No systematic bias → rules out "approximate reciprocal
    (systematically low)" (§8.13 wording) as the mechanism.
  - **OpFConvert f32→f16: always RNE** — 0 TRUNC / 0 NEITHER across ~35k
    inputs incl. every f16 midpoint. Rules out a truncating conversion.
  - **OpExtInst Exp2: essentially correctly rounded** — 97.8% exact (85173 /
    87104 non-overflow), all differences 1-ulp, mixed direction. Rules out an
    exp2 error.
  - **OpVectorTimesScalar (f16 mul): correct** — end-to-end ch3 equals the RNE
    prediction on all 68 family rows.
- Consequence: every instruction in the B2 path is correct in isolation, yet the
  fixtures still split 28 RNE / 40 TZ. The ~2^-13 effective-reciprocal precision
  is therefore **not an instruction property**; it is a property of the **value**
  the normalize path receives — the accumulated `Lf`. The device's effective `Lf`
  must differ from the model's nominal `Lf` by ~2^-13 relative, moving `1/Lf`
  across f16 midpoints for near-midpoint rows. This reframes §8.13: the
  reciprocal instruction is exact; the **reciprocand** is perturbed.
- Open residue: the exact source of the ~2^-13 `Lf` perturbation. Ruled out:
  f32 accumulation order (32-term sequential sum ≤ ~2^-19, too small), the
  rescale path (pos family has no rescale events), exp2/conversion (proven
  exact). Remaining candidates — the f16 `Pf` values feeding the accumulation,
  the `M`/score computation, or the fixture's nominal-`Lf` modelling assumption —
  require a targeted probe that dumps the shader's internal `Lf` to close.
