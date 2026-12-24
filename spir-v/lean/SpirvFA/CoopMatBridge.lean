import SpirvFA.CoopMatModel
import SpirvFA.Spec

/-! ## Bridge: cooperative-matrix tile semantics → SpecFA dot/accum fragment

This module discharges PROGRESS item 1 of the RTX coopmat proof plan: it shows
that the exact-`Rat` `CoopMatModel` semantics of the emitted
`OpCooperativeMatrixMulAddKHR` sites *compute* the dot / accumulate fragments
that `Spec.lean`'s `refL` / `refO` / `Online.step` are made of, and that the
cm2 tile fragment (rowmax → +OFF → exp → One-mma rowsum → L/O mma,
`flash_attn_cm2.comp:550-605`) composes to an offset-shifted online fold
whose **normalisation is invariant to the `FATTN_KQ_MAX_OFFSET` constant** -
i.e. the fragment refines the offset-free online recurrence up to the common
factor `E (-OFF)`, which cancels in `O / L`.

Design notes (recorded honestly):

* The cm2 path evaluates *natural* `exp` on **real** (`f32`) arguments
  (`flash_attn_cm2.comp:267`), so the concrete `expF : Int → Rat` of
  `Spec.lean` cannot be applied to them; the bridge is therefore proved for
  any `E : Rat → Rat` satisfying the two laws both exponentials satisfy
  (`ExpLR`; cf. `Functional.ExpLaws` for `expF`).  **Remaining gap** (tracked
  in PROGRESS.md): instantiating `E` with a concrete `Rat` model of the
  device's `exp`, and lifting the resulting Rat-scored fold to the existing
  `RunModel`/`SpecFA` chain (whose `expF` is `Int`-typed) - the two are
  connected by the offset-cancellation theorem below once such an `E` exists.
* The emitted fragment is row-separable (every operation - `reduceNV` Row,
  `perElementOpNV`, the row-wise mmas - acts independently per query row), so
  a single-row model of the tile is faithful; multi-row statements follow by
  applying it to each row.
* Composition with the emitted site list: the 3 MulAdd sites of
  `CoopMatSites` (opcode 4459) are exactly the sites whose semantics is
  `mulAddKHR`, and every bridge theorem below is shape-generic in the
  reduction length `k`, so it applies at each emitted shape
  (`Br×HSK_pad·HSK_pad×Bc`, `Br×Bc·Bc×Bc`, `Br×Bc·Bc×HSV_pad`; all `k = 64`
  for the frozen instance - shapes read off `flash_attn_cm2.spvasm`
  `%1807/%1846/%1842`).
-/

namespace SpirvFA

/-! ### `foldPair (+)` is `List.sum` -/

/-- The NV reduce's pairwise fold with `+` is the ordinary list sum. -/
theorem foldPair_add : ∀ (xs : List Rat), foldPair (fun x y => x + y) xs = xs.sum
  | [] => rfl
  | x :: rest => by
    simp only [foldPair]
    have h : ∀ (ys : List Rat) (a : Rat),
        List.foldl (fun u v => u + v) a ys = a + ys.sum := by
      intro ys
      induction ys with
      | nil => intro a; simp [List.sum_nil, Rat.add_zero]
      | cons y ys ih => intro a; simp [List.sum_cons, ih, Rat.add_assoc]
    rw [h, List.sum_cons]

/-- `(a + b) * c = a * c + b * c` (`Rat`; core only ships `Rat.mul_add`). -/
theorem rat_add_mul (a b c : Rat) : (a + b) * c = a * c + b * c := by
  rw [Rat.mul_comm (a + b), Rat.mul_add, Rat.mul_comm a c, Rat.mul_comm b c]

/-- `(a * b) * c = (a * c) * b` (`Rat`). -/
theorem rat_mul_ac (a b c : Rat) : (a * b) * c = (a * c) * b := by
  rw [Rat.mul_assoc, Rat.mul_comm b c, ← Rat.mul_assoc]

/-- `a + c - (b + c) = a - b` (`Rat`) - cancel a common right addend. -/
theorem rat_sub_add_add (a b c : Rat) : a + c - (b + c) = a - b := by
  rw [Rat.sub_eq_add_neg, Rat.neg_add, Rat.add_assoc]
  rw [Rat.add_left_comm c (-b) (-c), Rat.add_neg_cancel, Rat.add_zero,
    Rat.sub_eq_add_neg]

/-! ### `mulAddKHR` unfolds to the exact dot / accumulate sums -/

/-- **The bridge core.**  The tile mma is `acc i j` plus the exact sum of
`k` products - the dot/accumulate fragment `Spec.lean` sums over in `refL`,
`refO` and `Online.step`. -/
theorem mulAddKHR_eq (k : Nat) (a b acc : Nat → Nat → Rat) (i j : Nat) :
    mulAddKHR k a b acc i j =
      acc i j + ((List.range k).map fun t => a i t * b t j).sum := by
  simp only [mulAddKHR, foldPair_add, List.sum_cons]

/-- The **score site** (`S = coopMatMulAdd(Qf16, K_T, S)`, comp:512): with `K`
transposed by `tensorViewTranspose`, the mma computes the exact SpecFA score
`Σ_d q(i,d) * k(j,d)` - the dot fragment behind `refM`/`refL`/`refO`. -/
theorem mulAdd_score_dot (k : Nat) (q kt : Nat → Nat → Rat) (i j : Nat) :
    mulAddKHR k q kt (fun _ _ => 0) i j =
      ((List.range k).map fun d => q i d * kt d j).sum := by
  rw [mulAddKHR_eq]
  simp [Rat.zero_add]

/-- The **rowsum site** (`rowsum = coopMatMulAdd(P_A, One, rowsum)`,
comp:579-580): multiplying by the all-ones matrix computes the exact row sum
`Σ_c p(i,c)` - the denominator increment of `refL`/`Online.step`. -/
theorem mulAdd_rowsum (k : Nat) (p : Nat → Nat → Rat) (i j : Nat) :
    mulAddKHR k p (fun _ _ => 1) (fun _ _ => 0) i j =
      ((List.range k).map fun c => p i c).sum := by
  rw [mulAddKHR_eq]
  simp [Rat.zero_add, Rat.mul_one]

/-- The **numerator site** (`O = coopMatMulAdd(P_A, V, O)`, comp:605): the
exact `Σ_c p(i,c) * v(c,j)` accumulate - the `Of` fragment of `refO`. -/
theorem mulAdd_num (k : Nat) (p v : Nat → Nat → Rat) (i j : Nat) :
    mulAddKHR k p v (fun _ _ => 0) i j =
      ((List.range k).map fun c => p i c * v c j).sum := by
  rw [mulAddKHR_eq]
  simp [Rat.zero_add]

/-- Helper: `(Σ f) * t` pulls a constant factor out of a mapped sum. -/
theorem sum_map_mul_const_list (xs : List Nat) (f : Nat → Rat) (t : Rat) :
    (xs.map fun c => f c * t).sum = (xs.map f).sum * t := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp [List.sum_cons, ih, rat_add_mul]

theorem sum_map_mul_const (n : Nat) (f : Nat → Rat) (t : Rat) :
    ((List.range n).map fun c => f c * t).sum =
      ((List.range n).map f).sum * t :=
  sum_map_mul_const_list (List.range n) f t

/-! ### Composition with the emitted sites -/

/-- The emitted `OpCooperativeMatrixMulAddKHR` sites (opcode 4459) of
`flash_attn_cm2.spv`, sliced by `gen_coopmat_sites.py`. -/
def mulAddSites : List (Nat × Nat) :=
  cm2CoopMatSites.filter fun s => siteOpcode s.2 = 4459

/-- Exactly 3 MulAdd sites are emitted (matches `cm2_site_op_counts`). -/
theorem mulAddSites_count : mulAddSites.length = 3 := by decide

/-- Every emitted MulAdd site decodes to opcode 4459, so the `mulAddKHR`
semantics - and hence every bridge theorem above, which is generic in the
reduction length - applies at each of them. -/
theorem mulAddSites_all_modelled :
    ∀ s ∈ mulAddSites, siteOpcode s.2 = 4459 := by
  intro s hs
  simp only [mulAddSites, List.mem_filter] at hs
  exact of_decide_eq_true hs.2

/-! ### The cm2 tile fragment, as the emitted operations compose it -/

/-- Exponential laws over `Rat` (see module header): `E (a+b) = E a * E b`,
`E 0 = 1`.  Both `Functional.expF` (over `Int`) and the device's natural
`exp` satisfy these. -/
structure ExpLR (E : Rat → Rat) : Prop where
  add : ∀ a b : Rat, E (a + b) = E a * E b
  zero : E 0 = 1

/-- Per-row fragment state: running max `M` (already carrying `+OFF`, exactly
as `rowmax += FATTN_KQ_MAX_OFFSET` then `M = max(rowmax, Mold)` computes it),
denominator `L`, numerator `O`. -/
structure FragState where
  m : Rat
  l : Rat
  o : Rat

/-- Row max of one tile row: the `reduceNV(.row, maxReduce)` of comp:550,
smeared across the row (every column reads the same value). -/
def tileRowMax (S : Nat → Rat) (bc : Nat) : Rat :=
  reduceNV .row max 1 bc (fun _ c => S c) 0 0

/-- One tile of one query row through the emitted fragment, expressed with the
`CoopMatModel` combinators exactly as `flash_attn_cm2.comp:550-605` composes
them: rowmax reduce, `+ OFF`, `max`, per-element `exp` (`perElementOpNV`),
the One-mma rowsum (`mulAddKHR`), `L = eM*L + rowsum`, and the V-mma
numerator.  (The `eM` rescale of `O` at comp:604 multiplies `O` by the same
factor, hence appears as `eM * st.o` before the mma - same value.) -/
def fragStep (E : Rat → Rat) (OFF : Rat) (bc : Nat)
    (st : FragState) (S : Nat → Rat) (V : Nat → Rat) : FragState :=
  let m' := max st.m (tileRowMax S bc + OFF)
  let P := perElementOpNV (fun x => E (x - m')) (fun _ c => S c)
  let eM := E (st.m - m')
  let rowsum := mulAddKHR bc P (fun _ _ => 1) (fun _ _ => 0) 0 0
  let num := mulAddKHR bc P (fun c _ => V c) (fun _ _ => 0) 0 0
  { m := m', l := eM * st.l + rowsum, o := eM * st.o + num }

/-- Unfolded form: every combinator reduced to exact `Rat` sums (this is the
statement "the fragment computes the dot/accum sums" in one line). -/
theorem fragStep_explicit (E : Rat → Rat) (OFF : Rat) (bc : Nat)
    (st : FragState) (S : Nat → Rat) (V : Nat → Rat) :
    fragStep E OFF bc st S V =
      let m' := max st.m (tileRowMax S bc + OFF)
      { m := m'
      , l := E (st.m - m') * st.l +
          ((List.range bc).map fun c => E (S c - m')).sum
      , o := E (st.m - m') * st.o +
          ((List.range bc).map fun c => E (S c - m') * V c).sum } := by
  simp only [fragStep, perElementOpNV, mulAddKHR_eq, tileRowMax, reduceNV,
    Rat.zero_add, Rat.mul_one]

/-! ### Offset cancellation: the fragment refines the offset-free fold -/

/-- Scaling invariant linking the offset fragment to the offset-free
fragment: `st` carries `+OFF` in its max and is scaled by `E (-OFF)` in
`l`/`o`.  The zero-accumulator initial state satisfies it trivially. -/
def Scaled (E : Rat → Rat) (OFF : Rat) (st st0 : FragState) : Prop :=
  st.m = st0.m + OFF ∧ st.l = E (-OFF) * st0.l ∧ st.o = E (-OFF) * st0.o

/-- `max` is additive on the right (`Rat`). -/
theorem rat_max_add (a b c : Rat) : max (a + c) (b + c) = max a b + c := by
  rw [Rat.max_def, Rat.max_def]
  by_cases h : a ≤ b
  · rw [if_pos h, if_pos (Rat.add_le_add_right.mpr h)]
  · rw [if_neg h, if_neg (mt Rat.add_le_add_right.mp h)]

/-- `a - (b + c) = (a - b) - c` (`Rat`). -/
theorem rat_sub_add_right (a b c : Rat) : a - (b + c) = (a - b) - c := by
  rw [Rat.sub_eq_add_neg, Rat.neg_add, Rat.sub_eq_add_neg, Rat.sub_eq_add_neg,
    Rat.add_assoc]

/-- The fragment's `+OFF` step preserves the scaling: an offset state maps to
the offset-free state scaled by `E (-OFF)` - this is what makes the
`FATTN_KQ_MAX_OFFSET` constant cancel in the final `O / L`. -/
theorem fragStep_scaled (E : Rat → Rat) (hE : ExpLR E) (OFF : Rat) (bc : Nat)
    (st st0 : FragState) (S V : Nat → Rat) (h : Scaled E OFF st st0) :
    Scaled E OFF (fragStep E OFF bc st S V) (fragStep E 0 bc st0 S V) := by
  rcases h with ⟨hm, hl, ho⟩
  simp only [Scaled, fragStep, perElementOpNV, mulAddKHR_eq,
    Rat.zero_add, Rat.mul_one, Rat.add_zero]
  have hm0 : max st.m (tileRowMax S bc + OFF) =
      max st0.m (tileRowMax S bc) + OFF := by
    rw [hm, rat_max_add]
  -- the rescale factor loses the offset
  have he : E (st.m - (max st0.m (tileRowMax S bc) + OFF)) =
      E (st0.m - max st0.m (tileRowMax S bc)) := by
    rw [hm]
    congr 1
    exact rat_sub_add_add st0.m (max st0.m (tileRowMax S bc)) OFF
  -- every P term picks up the factor E (-OFF)
  have hp : ∀ x : Rat, E (x - (max st0.m (tileRowMax S bc) + OFF)) =
      E (x - max st0.m (tileRowMax S bc)) * E (-OFF) := by
    intro x
    rw [rat_sub_add_right, Rat.sub_eq_add_neg, hE.add]
  refine ⟨?m, ?l, ?o⟩
  case m => exact hm0
  case l =>
    rw [hm0, he, hl]
    have hpt : (fun t : Nat => E (S t - (max st0.m (tileRowMax S bc) + OFF))) =
        (fun t : Nat => E (S t - max st0.m (tileRowMax S bc)) * E (-OFF)) :=
      funext fun t => hp (S t)
    rw [hpt, sum_map_mul_const]
    simp [Rat.mul_assoc, Rat.mul_comm, rat_mul_left_comm, Rat.mul_add,
      rat_add_mul]
  case o =>
    rw [hm0, he, ho]
    -- pointwise: (E * E(-OFF)) * V = (E * V) * E(-OFF)
    have hpv : (fun c : Nat =>
        E (S c - (max st0.m (tileRowMax S bc) + OFF)) * V c) =
      (fun c : Nat =>
        (E (S c - max st0.m (tileRowMax S bc)) * V c) * E (-OFF)) := by
      funext c
      rw [hp (S c), rat_mul_ac]
    rw [hpv, sum_map_mul_const]
    simp [Rat.mul_assoc, Rat.mul_comm, rat_mul_left_comm, Rat.mul_add,
      rat_add_mul]

/-- Multi-tile (one query row over all KV tiles): the scaling invariant is
preserved tile after tile. -/
def fragRun (E : Rat → Rat) (OFF : Rat) (bc : Nat) (st : FragState)
    (tiles : List ((Nat → Rat) × (Nat → Rat))) : FragState :=
  tiles.foldl (fun s t => fragStep E OFF bc s t.1 t.2) st

theorem fragRun_scaled (E : Rat → Rat) (hE : ExpLR E) (OFF : Rat) (bc : Nat)
    (st st0 : FragState) (tiles : List ((Nat → Rat) × (Nat → Rat)))
    (h : Scaled E OFF st st0) :
    Scaled E OFF (fragRun E OFF bc st tiles) (fragRun E 0 bc st0 tiles) := by
  induction tiles generalizing st st0 with
  | nil => simpa [fragRun] using h
  | cons t rest ih =>
    rw [fragRun, List.foldl_cons, ← fragRun]
    exact ih _ _ (fragStep_scaled E hE OFF bc st st0 t.1 t.2 h)

/-- The zero-accumulator initial state (`Online.init`-shaped: `L = O = 0`,
max seeded with the offset) is `Scaled` from its offset-free counterpart. -/
theorem scaled_init (E : Rat → Rat) (OFF m0 : Rat) :
    Scaled E OFF { m := m0 + OFF, l := 0, o := 0 }
      { m := m0, l := 0, o := 0 } := by
  constructor <;> simp [Scaled, Rat.mul_zero]

/-- **Normalisation is offset-invariant**: across any tile sequence the
offset fragment and the offset-free fragment differ by the same factor
`E (-OFF)` in numerator and denominator, so their cross-multiplied outputs
agree - `O / L` cannot depend on `FATTN_KQ_MAX_OFFSET`.  (Cross-multiplied
to stay division-free; for `l`, `l0 ≠ 0` this is exactly
`o / l = o0 / l0` by field cancellation.) -/
theorem fragRun_normalized (E : Rat → Rat) (hE : ExpLR E) (OFF : Rat) (bc : Nat)
    (st st0 : FragState) (tiles : List ((Nat → Rat) × (Nat → Rat)))
    (h : Scaled E OFF st st0) :
    (fragRun E OFF bc st tiles).o * (fragRun E 0 bc st0 tiles).l =
      (fragRun E 0 bc st0 tiles).o * (fragRun E OFF bc st tiles).l := by
  have h2 := fragRun_scaled E hE OFF bc st st0 tiles h
  rcases h2 with ⟨_, hl, ho⟩
  rw [hl, ho]
  -- with B := E (-OFF): (B * o0) * l0 = o0 * (B * l0)
  have hA : (E (-OFF) * (fragRun E 0 bc st0 tiles).o) *
      (fragRun E 0 bc st0 tiles).l =
      E (-OFF) * ((fragRun E 0 bc st0 tiles).o * (fragRun E 0 bc st0 tiles).l) :=
    Rat.mul_assoc _ _ _
  have hB : (fragRun E 0 bc st0 tiles).o *
      (E (-OFF) * (fragRun E 0 bc st0 tiles).l) =
      ((fragRun E 0 bc st0 tiles).o * E (-OFF)) *
      (fragRun E 0 bc st0 tiles).l :=
    (Rat.mul_assoc _ _ _).symm
  rw [hA, hB, Rat.mul_comm (fragRun E 0 bc st0 tiles).o (E (-OFF))]
  exact (Rat.mul_assoc _ _ _).symm

end SpirvFA
