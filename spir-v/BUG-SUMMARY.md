# BUG-SUMMARY.md — all confirmed bugs × their Lean proofs

One-line summary of every bug this project has confirmed, with the machine-checked
proof that pins its mechanism. Full register: `BUGS.md`; Feynman-style derivations:
`proof-first-principles.md`; audit-tier proofs: `lean/SpirvFA/AuditClasses.lean`
(axiom dependencies printed by `lean/checks.lean` — all sorryAx-free).

Discovery methods: **[Audit]** = CPU/GPU reproduction, NumPy ports, source inspection ·
**[Lean]** = found via machine-checked SPIR-V model · **[Cross]** = independently
rediscovered by other users before our audit.

Every audit-tier proof follows the same three-step pattern: the implementation's law as
a definition, the intended (spec) law as a definition, and the divergence as a theorem
with a concrete witness. The divergence theorems *are* the bugs.

## A-family — attention implementations (audited)

| Bug | What it is | Lean proof |
|---|---|---|
| **A1** [Audit] SageAttention fully-masked rows attend to all keys | finite `-1e6` "mask" cancels in the online softmax | Class law `softmax_add_const`: a finite shift of all logits provably leaves softmax weights unchanged — a finite mask constant *is not a mask*. Concrete witnesses `a1_fully_masked_row_is_uniform` / `_output_not_spec_zero` (`native_decide`): the audit's −10⁶ row → uniform ¼ weights. The `-inf`→NaN half leaves ℚ — honest obligation, not theorem |
| **A2** [Audit] causal OOB `k_scale` load | unclamped STAGE-2 `hi` reads past the scale tensor when `1 ≤ seqlen%128 ≤ 64` | `a2_k_scale_oob`: for *every* such `kvLen` (not just observed ones) some `start_n ≥ kvLen` has its `k_scale` index past the buffer (`omega`) |
| **A3** [Audit] varlen/CUDA causal missing `qo==kv` validation | decode shapes silently get top-left instead of bottom-right masking | `a3_validation_gap` (∃ admitted-but-spec-rejected input, witness `⟨1,8⟩`, axiom-free), `a3_decode_mask_divergence`, `a3_counts_differ` |
| **A4** [Audit] xFormers `unbind(dim=-1)` scrambled strides | no negative-dim normalization | Model reproduces the *observed* buggy strides digit-for-digit: `a4_buggy_rotation_matches_repro` (model = `(1,4,1)` = measured) + `a4_buggy_ne_intended`; both source defects are theorems too |
| **A5** [Audit] undefined masked lanes poison quant scales | `tl.load` without `other=` feeds `tl.max` | `a5_undefined_lane_changes_scale`: ∃ garbage-lane content that changes the impl's scale but not the spec's (witness mirrors measured 7.9e27 vs 0.019). The zero-scale/missing-epsilon half is UB — not Lean-provable, stays a source observation |
| **A6** [Audit] lower-severity notes | padding bias, sm89 guard, int32 strides, mslk trap | None yet — honestly noted as source-level items (the page-index multiply is an instance of the §2 bound/tail class if ever promoted) |
| **A7** [Cross] cross-discovered upstream issues | others found A1/A2/A4/A5 first | Independence rests on filing dates, not Lean — the theorems corroborate mechanism only |

## B-family — ggml Vulkan flash-attention (found *by* Lean)

| Bug | What it is | How Lean proved it |
|---|---|---|
| **B1** [Lean] f16-quantized outputs on the f32 contract | "f32acc" path stores f16 grid | Failed tolerance obligation: `emittedImplementsModel_*` (4 instances) + `RunModel_eq_SpecFA_concrete` — spec says f32, emitted SPIR-V says f16, device agrees with the model → 8616 f32-ULP divergence is a theorem |
| **B2** [Lean] `Lfrcp` rounding anomaly | ~2⁻¹³ effective reciprocal precision | Violated *proved assumption*: the model assumes IEEE RNE (Vulkan default); the bit-faithful model matched the device except at exactly one site, localizing the anomaly; Q8 midpoint probes proved the neighboring multiply rounds RNE. §8.16 decomposition: it's data-side (the accumulated `Lf`), not an instruction property |
| **B3** [Lean] `split_kv=0` → silent all-zero | degenerate config computes nothing | `whole_module_degenerate_done`: total-correctness theorem — `O = 0` for *all* inputs when the KV loop bound collapses |
| **B4** [Lean] reads past logical KV when `KV % Bc ≠ 0` | round-up loop bound + bounds-check off | `cm2_columns_exceed_kv` (over-read precondition *is* the theorem) + `cm2_columns_exact_kv` (control); same ragged-tail law as A2/H2, formalised independently in two codebases |
| **B5** [Lean] `nek2 > neq2` → div-by-zero → device lost | shader has no guard | No dedicated theorem — the arithmetic (`rk2 = neq2/nek2 → 0`) is trivial; confirmed empirically via the device-lost log; the fix (host assert + `max(·,1)`) is source-level |

## H-family — Triton fused-attention tutorial (audited)

| Bug | What it is | Lean proof |
|---|---|---|
| **H1** [Audit] autotune cache key omits `STAGE` | causal reuses non-causal config | `h1_key_omits_stage`: the key is non-injective — non-injectivity *is* the bug (axiom-free); fix theorem `h1_fix_injective_stage` proves the proposed key restores injectivity |
| **H2** [Audit] `N_CTX % BLOCK_M ≠ 0` → OOB writes + aliasing | no tail handling in forward | All three mechanisms as axiom-free `decide` theorems on the exact flat-cell law: `h2_epilogue_store_past_buffer` (cell 548 > 512-cell buffer), `_oob_batch_aliases_next_head`, `_oob_row_aliases_next_batch` |
| **H3** [Audit] finite `-1e6` mask (same class as A1) | err 5.0 row | Covered by the §1 class law `softmax_add_const` — the law *is* the mechanism; no separate witness needed |
| **H4** [Audit] backward pre-scales K in fp16 | root cause of upstream #5971 | `h4_asymmetry`: pre-scale ≠ post-scale as a function (witness `⟨1, ⅓⟩`: `floor(1·⅓)=0≠⅓`); `h4_control_exact` proves the audit's `2·ln2` control removes the error — the mechanism is format-independent |
| **H5** [Audit] `HEAD_DIM=16` claimed but infeasible | `BLOCK_N ≤ 16` unsatisfiable | `h5_support_gap` (claimed ∧ infeasible, `decide`) + `h5_fix_consistency` (after dropping 16, all dims feasible) |
| **H6** [Audit] `NUM_STAGES=5` → OutOfResources on consumer GPUs | hardcoded pipeline depth = hardcoded memory budget | `h6_oor_on_consumer` (109568 > 101376, axiom-free), `h6_datacenter_fits` (A100 masks it), class law `h6_stage_scales_budget` (monotone in depth) |
| **H7** [Audit] forward accepts invalid inputs | no validation | `h7_validation_gap`: even the `qo ≤ kv` predicate is strictly weaker than the spec's `qo = kv` (axiom-free) |

## Class map (audit-tier, `AuditClasses.lean`)

| § | class | bugs | discovery theorem(s) |
|---|---|---|---|
| 1 | mask-constant | A1, H3 | `softmax_add_const` + concrete witnesses |
| 2 | bound/tail | A2, H2, (B4) | `a2_k_scale_oob`, `h2_epilogue_*`, `cm2_columns_exceed_kv` |
| 3 | validation | A3, H7 | `a3_validation_gap`, `h7_validation_gap`, masks |
| 4 | stride/view | A4 | `a4_*` (repro-matched) |
| 5 | undefined-input | A5 | `a5_undefined_lane_changes_scale` |
| 6 | precision-contract | H4 | `h4_asymmetry`, `h4_control_exact` |
| 7 | identity/cache-key | H1 | `h1_key_omits_stage` |
| 8 | support-matrix | H5 | `h5_support_gap` |
| 9 | hardware-budget | H6 | `h6_oor_on_consumer` |

## Honest gaps (what Lean does *not* prove)

- **A1's `-inf`→NaN half**: leaves ℚ, where the shift-cancellation doesn't exist —
  an honest obligation, not a theorem.
- **A5b (zero-scale 0/0)**: UB; the contract inconsistency stays a source-level
  observation.
- **A6**: source-level notes; no per-item theorem yet.
- **B5**: div-by-zero UB confirmed empirically (device-lost log), no theorem.
- **Axioms**: most theorems are axiom-free or propext/Quot.sound-only; the `Rat`
  witness checks use `native_decide` (the codebase's established pattern — kernel
  `decide` reduction stalls on `Rat` normalisation). No `sorryAx` anywhere.
