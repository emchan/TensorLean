# Finding bugs in ggml Vulkan flash attention (and beyond) — TensorLean workspace

## Mission

**Find bugs in software and hardware.** Two instruments, one goal:

1. **Machine-checked models** of ggml's Vulkan flash-attention (the emitted SPIR-V is the
   program under test) — every divergence between *spec*, *model*, and *device* is a bug lead,
   and every gap in the proof is a place where an assumption might be wrong.
2. **Live device execution** (Intel UHD 630 + NVIDIA RTX 3060) and **adversarial differential
   testing** against other implementations — real hardware and real codebases are where bugs
   actually live.

Emphasis per directive (2026-12-24): **everyday cases first, then boundary conditions**
(sequence/mask/tile tails, degenerate configs, rounding edges, async interleavings,
quantized paths, irregular shapes).

Bugs found so far (evidence: `FINDINGS.md`):

- **f16-quantized outputs on the advertised-f32 path** — every O cell lies on the f16 grid
  (`Of` is `f16vec4`); error up to 8616 f32-ULPs vs the f64-correct answer.
- **Unexplained rounding anomaly** at `Lfrcp = f32(1/Lf) → OpFConvert %half` — RTZ-like on the
  `[0,-2]`-score rows while 19 other rows prove RNE on the same instruction; bit-identical on
  Mesa and NVIDIA; narrowed to that exact site (dequant multiply proven RNE on both drivers).
- **`split_kv=0` → silent all-zero output** (latent footgun; production uses `split_kv=1`).
- Clean campaigns (no bug): async ordering (300 re-dispatches, both GPUs), N/KV boundary
  shapes, Q8_0 KV decode (30/30 bit-exact vs F16), cross-vendor bit-identity on the scalar path.

## How work is ordered

**Easiest/simplest first, then deepen as time and compute allow** — applied in both queues:

- Proofs: smallest obligation → hardest (`PROGRESS.md` §6; tolerance/Mathlib deferred until
  needed).
- Exploration: `BACKLOG.md` §C tiers **0 → 4** (shared differential harness → hours-scale CPU
  targets → RTX-runnable wheels → large codebases → no-device/vendor stacks).
- Rule: every claim carries evidence (log path, dump file, theorem name); background agents
  work the queue; results feed back into the shared adversarial harness.

## Current progress snapshot (2026-12-24)

- **Proofs** (`spir-v/lean/`): 18 modules, 194 theorems, **0 `sorry`**, pure Lean 4
  (no Mathlib), pinned `v4.34.1`; `Run = RunModel` discharged for **4 concrete instances**
  (2 Intel rows, 2 RTX scalar rows); ggml's FA_SCALAR tuner/spec-constant table machine-checked
  for this RTX 3060; cm2 cooperative-matrix: exact semantics for **all 6 emitted opcodes** +
  coverage of **all 41 emitted sites**; build green (`SPIRVFA_BUILD_OK`).
- **Live campaigns** (both GPUs): bit-faithful Python device model reproduces 19/22 rows
  bit-exactly under RNE; async/shape/Q8 campaigns above.
- **Background agents**: (1) *in flight* — full RTX 3060 modeling (SIMT + tensor cores) +
  device bug hunt (cm2 tensor-path smoke test first); (2) *complete* — audit of PyTorch
  mem-efficient, xFormers, SageAttention → **5 confirmed bugs** (Sage masked-row mask bug,
  Sage causal OOB `k_scale` load, Sage decode-shape mask assert, xFormers `unbind` strides,
  Sage undefined-lane quant reads; report at `bugs-reproduced/AUDIT-FINDINGS.md`) — first
  results of the BACKLOG §C attention-implementation sweep.
- **Task A** (`verify/`): repo proof build in Podman, rerun-until-exitcode-0 gate (64G swap +
  zswap + `LEAN_SLOTS=4` now in place).
- Full state: `PROGRESS.md` · Queue: `BACKLOG.md` · Evidence: `FINDINGS.md`.

## Assumptions (summary — full text: `ASSUMPTIONS.md`)

- `expF` is **concrete** (`2^·`); no Mathlib — the numeric-tolerance obligation stays open.
- The **emitted `.spv` is the ground truth**: its instruction words are embedded in
  `SpirvFA/EmittedWords.lean`; proofs are about the artifact the driver actually runs.
- **Concrete-instance proofs**, not universal symbolic simulation (deferred by design).
- FP environment: Vulkan default **round-to-nearest-even** (no `FPRoundingMode` decoration in
  the module); f16 arithmetic wherever `FLOAT_TYPE = float16_t`.
- Fixtures are **byte-level probes**: input addressing is derived from shader source and
  validated against the device (e.g. O layout law `cell(r,d) = 64·N·r + d`, confirmed by exact
  value prediction); the probe enables `robustBufferAccess` and uses canaries for OOB detection.
- Hardware split: Intel UHD 630 has **no** coopmat (scalar path only); RTX 3060 runs scalar +
  `FA_COOPMAT2`; scalar outputs are bit-identical across both vendors.
- Task A constraints: work confined to `verify/` + `spir-v/`, Podman, `git status` clean
  outside those, `.exitcode = 0` required.

## Modeling choices (high level — full text: `COMPLETE-MODEL.md`)

- **Artifact-first**: model the emitted words end-to-end (parser → semantics → dispatch →
  functional correctness → index safety → tolerance obligations) rather than re-deriving
  from GLSL source.
- **Three layers**: tensor spec (`SpecFA`) ← Lean execution model (`SpirvFA.*`) ← embedded
  emitted SPIR-V; obligations decomposed as safety / DRF / termination / functional /
  tolerance (TensorLean's proven decomposition pattern, reused).
- **Cooperative-matrix strategy**: exact semantics per emitted opcode + per-site coverage now;
  instance-level refinement of the whole cm2 shader and cross-lane (`Lanes.lean`) semantics are
  the open deepening step.
- **Two oracles bridge model and hardware**: the Lean model and a bit-faithful Python model
  (`live/shader_model.py`) are cross-checked against device dumps; cross-vendor agreement
  (Intel ≡ NVIDIA) filters driver-specific noise from real bugs.
- **Divergence triage**: model≠device → fixture/model bug or device bug (worked examples in
  `FINDINGS.md`: the byte-grid aliasing, single-lane coverage) — each resolution sharpened the
  model.

## Document map

| Document | Contents |
|---|---|
| `README.md` (this) | mission, ordering philosophy, progress snapshot |
| `ASSUMPTIONS.md` | assumptions in detail |
| `COMPLETE-MODEL.md` | end-to-end proof model + obligations |
| `PROGRESS.md` | authoritative done/open state, evidence commands |
| `FINDINGS.md` | bug findings + clean campaigns, with evidence |
| `BUGS.md` | confirmed-bug register: verification status, independent-finder links, proposed fixes, reproduction-kit results |
| `bugs-reproduced/` | reproduction kit: per-bug tests + Dockerfile + container commands, NumPy repros (`repro/`), vendored audit report (`AUDIT-FINDINGS.md`), ggml probe kit (`kit/`) |
| `BACKLOG.md` | ordered queue: proof items + attention-implementation audit (tiers 0–4) |
| `proof-first-principles.md` | Feynman-style explanations: every bug's discovery, proof chain, fix + correctness argument |
| `INVESTIGATION.md` | history / original gap analysis |
| `references/` | shader sources, `.spv`/`.spvasm` evidence, instance JSONs (untracked) |
| `verify/` | Task A: TensorLean proof build in Podman (untracked) |

The original planning-era phase plan that started this folder is preserved in git history
(commit `099081b`) and superseded by `PROGRESS.md`.
