import SpirvFA.Basic

namespace SpirvFA

/-!
# Audit-tier bug classes, as Lean models

The B-tier bugs (B1–B5, ggml Vulkan SPIR-V flash attention) were *found* by Lean:
each emitted-SPIR-V law was formalised and the divergence from the spec model
became a theorem.  The audit-tier bugs (A1–A5: SageAttention / xFormers; H1–H7:
the Triton fused-attention tutorial) were found by differential testing plus code
review.  This module closes the loop: every audit bug class gets the same
principled treatment,

  1. the implementation's law, as a definition;
  2. the intended (spec) law, as a definition;
  3. a theorem that the two diverge, with a concrete witness.

The divergence theorems *are* the bugs: each is a machine-checked proof that the
shipped code computes something other than what its own interface advertises.

All proofs use only core Lean (`decide` / `native_decide` / `omega` / explicit
`Rat` rewrites), so this file compiles with or without Mathlib present.  (The
`native_decide` calls are the codebase's established pattern for `Rat`/`Int`
decision problems — see `Tolerance.lean`; kernel `decide` reduction stalls on
`Rat` normalisation.)  Mathlib-dependent
strengthenings (e.g. the `Tolerance.lean` FP-envelope obligation) are tracked
separately in `spir-v/BACKLOG.md`.

Bug-class map (see `spir-v/BUGS.md`, `spir-v/proof-first-principles.md`):

| section | class                | bugs            | discovery theorem(s)              |
|---------|----------------------|-----------------|----------------------------------|
| §1      | mask-constant        | A1, H3          | `softmax_add_const` + concrete   |
| §2      | bound/tail           | A2, H2          | `a2_k_scale_oob`, H2 instances  |
| §3      | validation            | A3, H7          | `a3_validation_gap`, masks       |
| §4      | stride/view          | A4              | `a4_*` (repro-matched)          |
| §5      | undefined-input       | A5              | `a5_undefined_lane_changes_scale` |
| §6      | precision-contract   | H4              | `h4_asymmetry`, `h4_control_exact` |
| §7      | identity/cache-key    | H1              | `h1_key_omits_stage`            |
| §8      | support-matrix       | H5              | `h5_support_gap`                |
| §9      | hardware-budget      | H6              | `h6_oor_on_consumer`            |

B4 (`cm2_columns_exceed_kv`, `Cm2Instance.lean`) is the ggml-side instance of
the §2 bound/tail class — the same ragged-tail law, independently formalised in
two codebases.
-/

section MaskConstant -- §1 : A1 (SageAttention), H3 (triton tutorial)

/-- Maximum of a list of exact `Rat` logits, folded from the head (so
`maxList [x] = x` holds by `rfl`, and no `0` floor leaks into all-negative
rows — the leak that makes a finite mask constant *visible* to the reduction). -/
def maxList : List Rat → Rat
  | [] => 0
  | x :: xs => xs.foldl (fun m y => if m < y then y else m) x

/-- The max-select step commutes with a constant shift: the `if`-condition is
transported by `Rat.add_lt_add_right` (core ships it as an `iff`, exactly what
an `if`-condition needs). -/
private theorem f_shift (d m z : Rat) :
    (if m + d < z + d then z + d else m + d) = (if m < z then z else m) + d := by
  by_cases h : m < z
  · have h' : m + d < z + d := Rat.add_lt_add_right.mpr h
    simp [h, h']
  · have h' : ¬(m + d < z + d) := fun h2 => h (Rat.add_lt_add_right.mp h2)
    simp [h, h']

/-- Shifting every element of a list by `d` shifts its head-folded max by `d`
(and the fold accumulator with it). -/
private theorem foldl_max_map_shift (d : Rat) : ∀ (ys : List Rat) (init : Rat),
    (ys.map (· + d)).foldl (fun m y => if m < y then y else m) (init + d) =
    (ys.foldl (fun m y => if m < y then y else m) init) + d := by
  intro ys
  induction ys with
  | nil => intro _; rfl
  | cons y ys' ih =>
    intro init
    show (ys'.map (· + d)).foldl (fun m y => if m < y then y else m)
        ((if init + d < y + d then y + d else init + d)) =
      (ys'.foldl (fun m y => if m < y then y else m) (if init < y then y else init)) + d
    rw [f_shift d init y]
    exact ih _

/-- `maxList (map (· + d) xs) = maxList xs + d` for non-empty `xs`. -/
theorem maxList_map_add (d : Rat) : ∀ (xs : List Rat), xs ≠ [] →
    maxList (xs.map (· + d)) = maxList xs + d := by
  intro xs hne
  cases xs with
  | nil => exact absurd rfl hne
  | cons y ys =>
    show (ys.map (· + d)).foldl (fun m y => if m < y then y else m) (y + d) =
      (ys.foldl (fun m y => if m < y then y else m) y) + d
    exact foldl_max_map_shift d ys y

/-- `(l + d) - (m + d) = l - m` — the cancellation that makes a finite mask
constant invisible.  Proved with the core `Rat` rewrites in the style of
`CoopMatBridge`. -/
private theorem rat_add_sub_add_right (l d m : Rat) : (l + d) - (m + d) = l - m := by
  rw [Rat.sub_eq_add_neg, Rat.sub_eq_add_neg, Rat.neg_add, Rat.add_assoc,
    Rat.add_left_comm d (-m) (-d), Rat.add_neg_cancel, Rat.add_zero]

/-- Softmax weights of a logit row under an arbitrary exponential model. -/
def softmaxWeights (exp : Rat → Rat) (logits : List Rat) : List Rat :=
  logits.map fun l => exp (l - maxList logits) /
    (logits.map fun x => exp (x - maxList logits)).sum

/-- Output of attention: the weight-value inner product. -/
def attendOutput (weights values : List Rat) : Rat :=
  ((weights.zip values).map fun p => p.1 * p.2).sum

private theorem map_congr_elem {α β : Type} {f g : α → β} :
    ∀ {xs : List α}, (∀ x ∈ xs, f x = g x) → xs.map f = xs.map g := by
  intro xs
  induction xs with
  | nil => intro _; rfl
  | cons y ys ih =>
    intro h
    show f y :: ys.map f = g y :: ys.map g
    rw [h y (by simp), ih (fun x hx => h x (List.mem_cons_of_mem y hx))]

private theorem map_map_comp {α β γ : Type} (f : β → γ) (g : α → β) :
    ∀ (xs : List α), (xs.map g).map f = xs.map (fun x => f (g x)) := by
  intro xs
  induction xs with
  | nil => rfl
  | cons y ys ih =>
    show f (g y) :: (ys.map g).map f = f (g y) :: ys.map (fun x => f (g x))
    rw [ih]

/-- **A1 / H3 class law (the mask-constant mechanism).**  Shifting every logit
of a row by a finite constant leaves the softmax weights *unchanged*: a finite
mask penalty is not a mask.  This is the mechanism behind A1 (SageAttention's
`-1.0e6` "mask") and H3 (the tutorial's finite mask constant) — and behind
Liger #1660's NaN (the `-inf` variant leaves `ℚ`, where no such cancellation
exists; that half stays an honest obligation, not a theorem). -/
theorem softmax_add_const (exp : Rat → Rat) (d : Rat) (logits : List Rat)
    (hne : logits ≠ []) :
    softmaxWeights exp (logits.map (· + d)) = softmaxWeights exp logits := by
  have hmax : maxList (logits.map (· + d)) = maxList logits + d :=
    maxList_map_add d logits hne
  have hstep : ∀ l ∈ logits, exp ((l + d) - (maxList logits + d)) = exp (l - maxList logits) :=
    fun l _ => by rw [rat_add_sub_add_right l d (maxList logits)]
  have hnumList : (logits.map (· + d)).map (fun x => exp (x - (maxList logits + d))) =
      logits.map (fun x => exp (x - maxList logits)) := by
    rw [map_map_comp]
    exact map_congr_elem (fun x hx => hstep x hx)
  have hden : ((logits.map (· + d)).map fun x => exp (x - (maxList logits + d))).sum =
      (logits.map fun x => exp (x - maxList logits)).sum := by
    rw [hnumList]
  have hmap : (logits.map (· + d)).map (fun l => exp (l - (maxList logits + d)) /
      (logits.map fun x => exp (x - maxList logits)).sum) =
      logits.map (fun l => exp (l - maxList logits) /
      (logits.map fun x => exp (x - maxList logits)).sum) := by
    rw [map_map_comp]
    exact map_congr_elem (fun x hx => by rw [hstep x hx])
  show (logits.map (· + d)).map (fun l => exp (l - maxList (logits.map (· + d))) /
      ((logits.map (· + d)).map fun x => exp (x - maxList (logits.map (· + d)))).sum) =
      logits.map (fun l => exp (l - maxList logits) /
      (logits.map fun x => exp (x - maxList logits)).sum)
  simp only [hmax]
  rw [hden]
  exact hmap

/-- **A1, concrete instance (the audit's failing row).**  A fully "masked" row
under a constant mask yields *uniform* weights over **all** keys — the mask
changed nothing — so the output is the mean of all values, not the spec's
zero/defined-for-fully-masked row.  The `-1000000` is the audit's measured
SageAttention mask constant. -/
theorem a1_fully_masked_row_is_uniform :
    softmaxWeights (fun _ => (1 : Rat)) (List.replicate 4 (-1000000)) =
      List.replicate 4 (1 / 4) := by
  native_decide

theorem a1_fully_masked_row_output_not_spec_zero :
    attendOutput (softmaxWeights (fun _ => (1 : Rat)) (List.replicate 4 (-1000000)))
      (List.replicate 4 (1 : Rat)) = 1 := by
  native_decide

end MaskConstant

section BoundsTails -- §2 : A2 (SageAttention k_scale OOB), H2 (triton epilogue); cf. B4

/-- **A2.** Number of `k_scale` entries for a KV of length `kvLen`
(quantisation block 64): `cdiv(kvLen, 64)`. -/
def kScaleEntries (kvLen : Nat) : Nat := (kvLen + 63) / 64

/-- **A2.** The STAGE-2 causal loop upper bound *as implemented*:
`(startM + 1) * BLOCK_M`, **unclamped** to `kvLen`. -/
def stage2Hi (startM blockM : Nat) : Nat := (startM + 1) * blockM

/-- **A2 discovery theorem.**  Whenever `kvLen % 128 ∈ [1, 64]` (the audit's
trigger condition), the last STAGE-2 tile reaches a `start_n ≥ kvLen` whose
`k_scale` index is past the end of the `k_scale` buffer.  This is the same
ragged-tail law as B4 (`cm2_columns_exceed_kv`, `Cm2Instance.lean`), formalised
independently in a second codebase. -/
theorem a2_k_scale_oob (kvLen : Nat) (h1 : 1 ≤ kvLen % 128) (h2 : kvLen % 128 ≤ 64) :
    ∃ startM startN,
      startN < stage2Hi startM 128 ∧ startN ≥ kvLen ∧ startN / 64 ≥ kScaleEntries kvLen := by
  simp only [stage2Hi, kScaleEntries]
  refine ⟨kvLen / 128, kvLen / 128 * 128 + 64, ?_, ?_, ?_⟩ <;> omega

/-- **H2.** The flat epilogue descriptor cell law: `M_desc` maps
`(head, batch, m)` linearly with `m` fastest, so an out-of-range `batch` or
`m ≥ mExtent` store lands in the next batch/head's rows (mechanism 2), and past
the whole buffer at the last head (mechanism 1). -/
def flatCell (head batch m mExtent batchCount : Nat) : Nat :=
  (head * batchCount + batch) * mExtent + m

/-- **H2 discovery theorem (mechanism 1: heap corruption).**  With
`headCount = 2, batchCount = 4, mExtent = 64`, a row store at `m = 100 ≥ 64`
in the last head/batch slot lands at cell 548, past the 512-cell buffer. -/
theorem h2_epilogue_store_past_buffer :
    flatCell 1 3 100 64 4 ≥ 2 * 4 * 64 ∧ flatCell 1 3 100 64 4 = 548 := by
  decide

/-- **H2 discovery theorem (mechanism 2: silent aliasing).**  An out-of-range
batch index aliases into the next head's row 0 region — the OOB rows of one
head become the leading rows of the next, silently. -/
theorem h2_epilogue_oob_batch_aliases_next_head :
    flatCell 0 4 100 64 4 = flatCell 1 0 100 64 4 := by
  decide

/-- **H2 discovery theorem (mechanism 2, row form).**  An out-of-range row
`m ≥ mExtent` aliases into the next batch slot's row `m - mExtent`. -/
theorem h2_epilogue_oob_row_aliases_next_batch :
    flatCell 0 3 100 64 4 = flatCell 0 4 36 64 4 := by
  decide

end BoundsTails

section Validation -- §3 : A3 (varlen causal, no assert), H7 (forward accepts invalid)

/-- **A3/H7 class law.**  The implementation's validation predicate versus the
spec requirement.  `implAcceptsNone` models A3 (no qo==kv check at all);
`implAcceptsLE` models the FA2 #3257-style wrong predicate (`qo ≤ kv`);
`specRequiresEq` is the canonical causal alignment the kernel actually needs.
All three are `@[reducible]` so that `decide`/instance synthesis can see
through them. -/
@[reducible] def implAcceptsNone (_qoLen _kvLen : Nat) : Prop := True
@[reducible] def implAcceptsLE (qoLen kvLen : Nat) : Prop := qoLen ≤ kvLen
@[reducible] def specRequiresEq (qoLen kvLen : Nat) : Prop := qoLen = kvLen

/-- **A3 discovery theorem.**  The shipped validation admits inputs the spec
predicate rejects (e.g. the decode case `qo = 1, kv = 8`). -/
theorem a3_validation_gap :
    ∃ qoLen kvLen, implAcceptsNone qoLen kvLen ∧ ¬ specRequiresEq qoLen kvLen :=
  ⟨1, 8, True.intro, by decide⟩

/-- **H7 discovery theorem.**  Even the `qo ≤ kv` predicate (FA2 #3257-style)
is strictly weaker than the spec requirement. -/
theorem h7_validation_gap :
    ∃ qoLen kvLen, implAcceptsLE qoLen kvLen ∧ ¬ specRequiresEq qoLen kvLen :=
  ⟨4, 8, by decide, by decide⟩

/-- Top-left causal mask (A3's `varlen_1stage` semantics). -/
@[reducible] def maskTopLeft (i j : Nat) : Prop := j ≤ i

/-- Bottom-right causal mask (the canonical `qo ≠ kv` alignment; FA2/SDPA). -/
@[reducible] def maskBottomRight (qoLen kvLen i j : Nat) : Prop := j + qoLen ≤ i + kvLen

/-- **A3 discovery theorem (mask divergence).**  For `qo < kv` the two causal
conventions attend different key sets — the decode case `qo = 1, kv = 8`:
top-left row 0 sees 1 key, bottom-right row 0 sees all 8. -/
theorem a3_decode_mask_divergence :
    ¬ (maskTopLeft 0 1 ↔ maskBottomRight 1 8 0 1) := by
  decide

/-- Keys attended per row, top-left vs bottom-right. -/
def countTopLeft (kvLen i : Nat) : Nat := min (i + 1) kvLen
def countBottomRight (qoLen kvLen i : Nat) : Nat := min (i + (kvLen - qoLen) + 1) kvLen

/-- **A3 discovery theorem (counts).**  For `1 ≤ qo < kv` the row-0 attended
count differs between the conventions. -/
theorem a3_counts_differ (qoLen kvLen : Nat) (hq : 1 ≤ qoLen) (h : qoLen < kvLen) :
    ∃ i, countTopLeft kvLen i ≠ countBottomRight qoLen kvLen i :=
  ⟨0, by simp only [countTopLeft, countBottomRight]; omega⟩

end Validation

section Strides -- §4 : A4 (xformers unbind negative dim)

/-- torch's `stride(i)` with Python negative indexing (`stride(-1)` is the
last axis). -/
def pyStrideAt (strides : List Nat) (i : Int) : Nat :=
  let j := if i < 0 then strides.length - (-i).toNat else i.toNat
  strides.getD j 0

/-- **A4 model, exact.**  `xformers/ops/unbind.py:21-35` (`get_stack_strides`),
modelled line for line: the guard `dim > ndim` (:21) admits every negative
`dim`; the loop `if i == dim` (:26) never fires for `i ≥ 0`, so the new-axis
stride is never appended; `if i > dim: i -= 1` (:33-34) shifts every subsequent
read to `stride(i-1)` — with `stride(-1)` being torch's *last*-axis stride.
The result is a rotation with the new-axis stride dropped. -/
def xformersStackStrides (dim : Int) (ndim : Nat) (inputStrides : List Nat)
    (newStride : Nat) : List Nat :=
  (List.range (ndim + 1)).map fun (i : Nat) =>
    if (i : Int) == dim then newStride
    else pyStrideAt inputStrides (if (i : Int) > dim then (i : Int) - 1 else (i : Int))

/-- The guard admits every negative `dim` (A4 mechanism, first defect). -/
theorem a4_guard_admits_negative (ndim : Nat) : ¬ ((-1 : Int) > (ndim : Int)) := by
  omega

/-- The loop condition `i == dim` never fires for a negative `dim` (second
defect): `i` ranges over `[0, ndim]`, all `≥ 0`. -/
theorem a4_negative_dim_never_fires (ndim : Nat) :
    ∀ i ∈ List.range (ndim + 1), (i : Int) ≠ -1 := by
  intro i hi
  have : i < ndim + 1 := List.mem_range.mp hi
  omega

/-- **A4 discovery theorem (repro-matched).**  For the audit's repro input
(`ndim = 2`, input strides `(4, 1)`, new-axis stride 1, `dim = -1`) the model
produces exactly the strides xFormers was observed to produce — `(1, 4, 1)` —
while the intended (MSLK-fixed) result is `(4, 1, 1)`. -/
theorem a4_buggy_rotation_matches_repro :
    xformersStackStrides (-1) 2 [4, 1] 1 = [1, 4, 1] := by
  native_decide

theorem a4_buggy_ne_intended :
    xformersStackStrides (-1) 2 [4, 1] 1 ≠ [4, 1, 1] := by
  native_decide

end Strides

section UndefinedInput -- §5 : A5 (tl.load without other= into tl.max)

/-- Absolute value on `Rat`. -/
def ratAbs (x : Rat) : Rat := if x < 0 then -x else x

/-- **A5 (impl).** `tl.max(tl.abs(x))` reduces over *all* lanes — including
the masked-out ones that `tl.load(..., mask=...)` without `other=` leaves
undefined (triton core.py `load()` docstring; `quant_per_block.py:42`). -/
def quantScaleImpl (xs : List Rat) : Rat := maxList (xs.map ratAbs)

/-- **A5 (spec).** The scale of the *defined* (unmasked) lanes only. -/
def quantScaleSpec (defined : List Rat) : Rat := maxList (defined.map ratAbs)

/-- **A5 discovery theorem.**  There is undefined-lane content that changes the
impl's scale but not the spec's — matching the audit's measured `7.9e27` vs
`0.0192`.  (The zero-scale/missing-epsilon half of A5 is UB, not Lean-provable;
the contract inconsistency — the guard exists in `quant_per_thread.py:41` but
not `quant_per_block.py:42` — stays a source-level observation.) -/
theorem a5_undefined_lane_changes_scale :
    ∃ defined garbage : List Rat,
      quantScaleImpl (defined ++ garbage) ≠ quantScaleSpec defined :=
  ⟨[2 / 100], [1000000000000000000000], by native_decide⟩

end UndefinedInput

section PrecisionContract -- §6 : H4 (backward fp16 pre-scale vs forward fp32)

/-- **H4 class law.**  Scaling the same quantity at two precisions yields two
different functions.  `Rat.floor` (round-down-to-integer) stands in for fp16 RNE:
the mechanism — a coarser format loses the product, a finer one preserves it —
is format-independent. -/
def backwardPreScale (k s : Rat) : Rat := (Rat.floor (k * s) : Rat)

/-- The forward path's post-dot scaling (exact in `Rat`; fp32 in the audit). -/
def forwardPostScale (q k s : Rat) : Rat := q * k * s

/-- **H4 discovery theorem.**  The backward pre-scale is not the forward
post-scale as a function of the scale factors: `floor(1 · ⅓) = 0 ≠ ⅓`. -/
theorem h4_asymmetry : ∃ k s, backwardPreScale k s ≠ k * s :=
  ⟨1, 1 / 3, by native_decide⟩

/-- **H4 control (the audit's `2·ln2` experiment, generalised).**  When the
product is exactly representable in the coarse format, the pre-scale error
vanishes — `floor(n) = n` (`Rat.floor_intCast`).  This is why the control
removed the error and why the class law is about the *format*, not the values. -/
theorem h4_control_exact (n : Int) : backwardPreScale (n : Rat) 1 = (n : Rat) := by
  simp [backwardPreScale, Rat.floor_intCast]

end PrecisionContract

section CacheKey -- §7 : H1 (autotune key omits STAGE)

/-- A tuned kernel configuration. -/
structure TunedConfig where
  stage : Nat
  blockM : Nat
  blockN : Nat
  headDim : Nat

/-- **H1 (impl).** The autotune cache key *as implemented*: it omits `stage`,
so two configs that differ only in pipeline depth collide. -/
def cacheKeyImpl (p : TunedConfig) : List Nat := [p.blockM, p.blockN, p.headDim]

/-- **H1 (fix).** Including `stage` restores injectivity in it. -/
def cacheKeyFixed (p : TunedConfig) : List Nat := p.stage :: cacheKeyImpl p

/-- **H1 discovery theorem.**  The implemented key is not injective: configs
with different `stage` share a key, so the cached launch binds the wrong
pipeline depth (the audit's forced-cache repro: `max_err 1.116`). -/
theorem h1_key_omits_stage :
    ∃ p1 p2 : TunedConfig, cacheKeyImpl p1 = cacheKeyImpl p2 ∧ p1.stage ≠ p2.stage :=
  ⟨{ stage := 1, blockM := 64, blockN := 64, headDim := 128 },
   { stage := 0, blockM := 64, blockN := 64, headDim := 128 },
   by decide, by decide⟩

/-- **H1 fix theorem.**  With `stage` in the key, key equality forces stage
equality. -/
theorem h1_fix_injective_stage (p1 p2 : TunedConfig)
    (h : cacheKeyFixed p1 = cacheKeyFixed p2) : p1.stage = p2.stage := by
  injection h

end CacheKey

section SupportMatrix -- §8 : H5 (HEAD_DIM=16 claimed, infeasible)

/-- **H5 (impl).** The head dims the tutorial claims (`:512` assert). -/
def claimedHeadDims : List Nat := [16, 32, 64, 128, 256]

/-- **H5 (spec).** The block-N candidates the kernel can actually use; the
static assert `BLOCK_N ≤ HEAD_DIM` (`:188`) makes a head dim feasible iff some
candidate fits. -/
def feasibleBlockNs : List Nat := [32, 64, 128]

def headDimFeasibleB (hd : Nat) : Bool := feasibleBlockNs.any fun bn => bn ≤ hd

/-- **H5 discovery theorem.**  `HEAD_DIM = 16` is claimed but infeasible: no
`BLOCK_N ∈ {32, 64, 128}` satisfies `BLOCK_N ≤ 16`. -/
theorem h5_support_gap :
    16 ∈ claimedHeadDims ∧ headDimFeasibleB 16 = false := by
  decide

/-- **H5 fix consistency.**  After dropping 16, every claimed head dim is
feasible. -/
theorem h5_fix_consistency :
    ([32, 64, 128, 256] : List Nat).all headDimFeasibleB = true := by
  decide

end SupportMatrix

section HardwareBudget -- §9 : H6 (NUM_STAGES=5 vs consumer smem limit)

/-- Measured `OutOfResources` requirement (triton compile error, RTX 3060
sm_86): `D=128 → 109568 B`, `D=256 → 218112 B`; consumer sm_86/sm_89
shared-memory limit `101376 B`.  The requirement formula is compiler-internal;
these constants are the audit's digit-for-digit match against the error message. -/
def h6RequiredD128 : Nat := 109568
def h6RequiredD256 : Nat := 218112
def h6ConsumerLimit : Nat := 101376

/-- **H6 discovery theorem.**  The hardcoded `NUM_STAGES = 5` pipeline needs
more shared memory than the consumer limit allows, at both audited head dims —
the tutorial cannot compile its own default config on sm_86/sm_89. -/
theorem h6_oor_on_consumer :
    h6RequiredD128 > h6ConsumerLimit ∧ h6RequiredD256 > h6ConsumerLimit := by
  decide

/-- A datacenter part (A100: 192 KiB) masks the bug — the audit's cross-vendor
control. -/
theorem h6_datacenter_fits : h6RequiredD128 ≤ 196608 := by
  decide

/-- **H6 class law.**  The shared-memory requirement is monotone in pipeline
depth: a hardcoded stage count *is* a hardcoded memory budget, and deeper
pipelining can only worsen it. -/
theorem h6_stage_scales_budget (footprint limit : Nat) (h : 5 * footprint > limit) :
    ∀ s, 5 ≤ s → footprint * s > limit := by
  intro s hs
  have h1 : footprint * 5 ≤ footprint * s := Nat.mul_le_mul_left footprint hs
  have h2 : limit < footprint * 5 := by rwa [Nat.mul_comm] at h
  exact Nat.lt_of_lt_of_le h2 h1

end HardwareBudget

end SpirvFA
