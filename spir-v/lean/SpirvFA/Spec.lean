/-
Tensor-level flash-attention specification (the `SpecFA` layer).

Two formulations are given, mirroring what the shader does:

  * reference / two-pass : `refM`, `refL`, `refO`  (max, denominator, numerator)
  * online (in-shader)  : `Online.step` / `Online.run` - the `Mf/Lf/Of`
    recurrence of flash_attn.comp's KV loop

Scores are `Int`, not `Nat`: score *differences* (`s - m`) must be able to go
negative, which is exactly what the online softmax rescales by.  With `Nat` the
subtraction truncates and `l`/`o` are wrong for any row whose running max moves.
"No score yet" is the sentinel `negInf`, mirroring the shader's
`Mf[r] = NEG_FLT_MAX_OVER_2`.

`expF` is the concrete model `2 ^ n` (defined below): exact in `Rat`, satisfying
`ExpLaws`, so `SpecFA`/`RunModel` are computable and closed `native_decide`
evaluations are meaningful.  The fold theorems that need only the exponential
laws still take them as an explicit hypothesis (see `Functional.lean`), so they
hold for any exponential - including ggml's `USE_EXP2` variant.
-/

namespace SpirvFA

/-- Sentinel for "no score seen yet"; the shader initialises `Mf` to
`NEG_FLT_MAX_OVER_2`.  -2^62 sits below every representable score. -/
def negInf : Int := -4611686018427387904

theorem negInf_lt_zero : negInf < 0 := by decide

/-- Every score in a row is at or above the sentinel (true of shader-produced scores;
the empty row is trivially above it). -/
abbrev AboveSentinel (xs : List Int) : Prop := ∀ x ∈ xs, negInf ≤ x

--! ### Hand-developed `Rat`/`Nat` algebra (core Lean has no Mathlib)

/-- `c * (a - b) = c * a - c * b`. -/
theorem rat_mul_sub (a b c : Rat) : c * (a - b) = c * a - c * b := by
  rw [Rat.sub_eq_add_neg, Rat.mul_add, Rat.mul_neg, ← Rat.sub_eq_add_neg]

/-- Cancellation in a commutative monoid-with-zero proved from `Rat.mul_eq_zero`
(core Lean has no `Rat.mul_left_cancel`). -/
theorem rat_mul_left_cancel {a b c : Rat} (hc : c ≠ 0) (h : c * a = c * b) : a = b := by
  have hz : c * a - c * b = 0 := by rw [h, Rat.sub_self]
  rw [← rat_mul_sub a b c] at hz
  rw [Rat.mul_eq_zero] at hz
  cases hz with
  | inl h3 => exact absurd h3 hc
  | inr h3 =>
    rw [Rat.sub_eq_add_neg] at h3
    have key : a + -b + b = 0 + b := by rw [h3]
    rw [Rat.add_assoc, show -b + b = 0 by rw [Rat.add_comm, Rat.add_neg_cancel], Rat.add_zero] at key
    rw [Rat.zero_add] at key
    exact key

/-- Product of nonzero rationals is nonzero. -/
theorem rat_mul_ne {a b : Rat} (ha : a ≠ 0) (hb : b ≠ 0) : a * b ≠ 0 := by
  intro h
  rw [Rat.mul_eq_zero] at h
  cases h with
  | inl h => exact ha h
  | inr h => exact hb h

/-- `a * (b * c) = b * (a * c)`. -/
theorem rat_mul_left_comm (a b c : Rat) : a * (b * c) = b * (a * c) := by
  rw [← Rat.mul_assoc, Rat.mul_comm a b, Rat.mul_assoc]

theorem rat_one_ne_zero : (1 : Rat) ≠ 0 := by native_decide

theorem two_ne_zero : (2 : Rat) ≠ 0 := by native_decide

/-- `(a * b)⁻¹ = a⁻¹ * b⁻¹` (needs cancellation, so it is hand-proved here). -/
theorem rat_inv_mul {a b : Rat} (ha : a ≠ 0) (hb : b ≠ 0) : (a * b)⁻¹ = a⁻¹ * b⁻¹ := by
  have hab : a * b ≠ 0 := rat_mul_ne ha hb
  refine rat_mul_left_cancel hab ?_
  rw [Rat.mul_inv_cancel (a * b) hab]
  symm
  calc (a * b) * (a⁻¹ * b⁻¹)
      = ((a * b) * a⁻¹) * b⁻¹ := Eq.symm (Rat.mul_assoc (a * b) a⁻¹ b⁻¹)
    _ = (a * (b * a⁻¹)) * b⁻¹ := by rw [Rat.mul_assoc a b a⁻¹]
    _ = (a * (a⁻¹ * b)) * b⁻¹ := by rw [Rat.mul_comm b a⁻¹]
    _ = ((a * a⁻¹) * b) * b⁻¹ := by rw [← Rat.mul_assoc a a⁻¹ b]
    _ = (1 * b) * b⁻¹ := by rw [Rat.mul_inv_cancel a ha]
    _ = b * b⁻¹ := by rw [Rat.one_mul]
    _ = 1 := Rat.mul_inv_cancel b hb

/-- `q ^ (m + n) = q ^ m * q ^ n` for `Rat` bases (core Lean only has the `Nat` form). -/
theorem rat_pow_add (q : Rat) (m n : Nat) : q ^ (m + n) = q ^ m * q ^ n := by
  induction n generalizing m with
  | zero => simp [Nat.add_zero]
  | succ n ih =>
    have hm : m + (n + 1) = (m + n) + 1 := by omega
    rw [hm, Rat.pow_succ q (m + n), ih, Rat.pow_succ q n, Rat.mul_assoc]

/-- A nonzero base has nonzero powers. -/
theorem rat_pow_ne (q : Rat) (hq : q ≠ 0) (k : Nat) : q ^ k ≠ 0 := by
  induction k with
  | zero => intro h; rw [Rat.pow_zero] at h; exact rat_one_ne_zero h
  | succ k ih =>
    intro h
    rw [Rat.pow_succ] at h
    have he := Rat.mul_eq_zero.1 h
    cases he with
    | inl h => exact ih h
    | inr h => exact hq h

/-- `2^(x+j) * (2^j)⁻¹ = 2^x` - the cancellation used when the sum stays non-negative. -/
theorem pow2_inv_add (x j : Nat) :
    (2 : Rat) ^ (x + j) * ((2 : Rat) ^ j)⁻¹ = (2 : Rat) ^ x := by
  refine rat_mul_left_cancel (rat_pow_ne (2 : Rat) two_ne_zero j) ?_
  have hL : (2:Rat)^j * ((2:Rat)^(x+j) * ((2:Rat)^j)⁻¹) = (2:Rat)^(x+j) := by
    rw [rat_mul_left_comm,
        Rat.mul_inv_cancel ((2:Rat)^j) (rat_pow_ne (2 : Rat) two_ne_zero j), Rat.mul_one]
  have hR : (2:Rat)^j * (2:Rat)^x = (2:Rat)^(x+j) := by
    rw [rat_pow_add]
    exact Rat.mul_comm _ _
  rw [hL, hR]

/-- `2^m * (2^(m+y))⁻¹ = (2^y)⁻¹` - the cancellation used when the sum goes negative. -/
theorem pow2_inv_add2 (m y : Nat) :
    (2 : Rat) ^ m * ((2 : Rat) ^ (m + y))⁻¹ = ((2 : Rat) ^ y)⁻¹ := by
  refine rat_mul_left_cancel (rat_pow_ne (2 : Rat) two_ne_zero (m + y)) ?_
  have hL : (2:Rat)^(m+y) * ((2:Rat)^m * ((2:Rat)^(m+y))⁻¹) = (2:Rat)^m := by
    rw [rat_mul_left_comm,
        Rat.mul_inv_cancel ((2:Rat)^(m+y)) (rat_pow_ne (2 : Rat) two_ne_zero (m+y)), Rat.mul_one]
  have hR : (2:Rat)^(m+y) * ((2:Rat)^y)⁻¹ = (2:Rat)^m := by
    rw [rat_pow_add, Rat.mul_assoc,
        Rat.mul_inv_cancel ((2:Rat)^y) (rat_pow_ne (2 : Rat) two_ne_zero y), Rat.mul_one]
  rw [hL, hR]

/-! ### The concrete exponential -/

/-- The exponential of a score: `2 ^ n` for `n ≥ 0`, `(2 ^ (n+1))⁻¹` for `n < 0`.
Exact in `Rat`, hence computable; `expF_add`/`expF_zero` below are its `ExpLaws`. -/
def expF : Int → Rat
  | Int.ofNat n  => (2 : Rat) ^ n
  | Int.negSucc n => ((2 : Rat) ^ (n + 1))⁻¹

theorem expF_zero : expF 0 = 1 := rfl

/-- Sum normalisation for the mixed constructor case of `expF_add`:
`m + (-(n+1))` is `m - n - 1` when `n < m` and `-(n - m)` otherwise. -/
theorem add_ofNat_negSucc (m n : Nat) :
    ((m : Int) + Int.negSucc n) =
      (if n < m then Int.ofNat (m - n - 1) else Int.negSucc (n - m)) := by
  by_cases h : n < m
  · rw [if_pos h]
    show (match (n + 1) - m with
          | 0 => Int.ofNat (m - (n + 1))
          | k + 1 => Int.negSucc k) = Int.ofNat (m - n - 1)
    have h0 : n + 1 - m = 0 := by omega
    rw [h0]
    rfl
  · rw [if_neg h]
    show (match (n + 1) - m with
          | 0 => Int.ofNat (m - (n + 1))
          | k + 1 => Int.negSucc k) = Int.negSucc (n - m)
    have h1 : n + 1 - m = (n - m) + 1 := by omega
    rw [h1]

/-- `exp_add` for `a = m ≥ 0`, `b = -(n+1) < 0`. -/
theorem expF_add_mixed (m n : Nat) :
    expF ((m : Int) + Int.negSucc n) = expF (m : Int) * expF (Int.negSucc n) := by
  rw [add_ofNat_negSucc]
  by_cases h : n < m
  · rw [if_pos h]
    symm
    show (2:Rat)^m * ((2:Rat)^(n+1))⁻¹ = (2:Rat) ^ (m - n - 1)
    have hm : m = (m - n - 1) + (n + 1) := by omega
    rw [congrArg (fun k : Nat => (2:Rat)^k) hm]
    rw [rat_pow_add (2:Rat) (m - n - 1) (n + 1)]
    rw [Rat.mul_assoc,
        Rat.mul_inv_cancel ((2:Rat)^(n+1)) (rat_pow_ne (2 : Rat) two_ne_zero (n+1)), Rat.mul_one]
  · rw [if_neg h]
    show ((2:Rat)^((n - m) + 1))⁻¹ = (2:Rat)^m * ((2:Rat)^(n+1))⁻¹
    have hn : n + 1 = m + (n - m + 1) := by omega
    rw [hn, pow2_inv_add2]

/-- `exp_add` for `a = -(m+1) < 0`, `b = n ≥ 0` (mirrors the previous case). -/
theorem expF_add_negSucc_ofNat (m n : Nat) :
    expF (Int.negSucc m + (n : Int)) = expF (Int.negSucc m) * expF (n : Int) := by
  rw [Int.add_comm, expF_add_mixed n m]
  exact Rat.mul_comm _ _

/-- **`ExpLaws` for the concrete model**: `expF (a + b) = expF a * expF b`
for all `a b : Int`, by case split on the `Int` constructors. -/
theorem expF_add : ∀ a b : Int, expF (a + b) = expF a * expF b
  | Int.ofNat m, Int.ofNat n => rat_pow_add (2 : Rat) m n
  | Int.negSucc m, Int.negSucc n => by
      have hp : ((2:Rat)^(m+1))⁻¹ * ((2:Rat)^(n+1))⁻¹
          = ((2:Rat)^((m+1)+(n+1)))⁻¹ := by
        rw [← rat_inv_mul (rat_pow_ne (2 : Rat) two_ne_zero (m+1)) (rat_pow_ne (2 : Rat) two_ne_zero (n+1)),
            rat_pow_add (2 : Rat) (m + 1) (n + 1)]
      show ((2:Rat)^(Nat.succ (m + n) + 1))⁻¹ = ((2:Rat)^(m+1))⁻¹ * ((2:Rat)^(n+1))⁻¹
      rw [hp]
      rw [show Nat.succ (m + n) + 1 = (m + 1) + (n + 1) from by omega]
  | Int.ofNat m, Int.negSucc n => expF_add_mixed m n
  | Int.negSucc m, Int.ofNat n => expF_add_negSucc_ofNat m n

/-- Maximum score over a query row (`Mf` in the shader); empty row is `-inf`. -/
def refM : List Int → Int
  | []        => negInf
  | s :: rest => max s (refM rest)

/-- Softmax denominator for one query row (`Lf`). -/
def refL (ss : List Int) : Rat :=
  (ss.map (fun s => expF (s - refM ss))).sum

/-- Unnormalized attention numerator over values (`Of` before the final divide). -/
def refO (ss : List Int) (vs : List Rat) : Rat :=
  ((ss.zip vs).map (fun p => expF (p.1 - refM ss) * p.2)).sum

/-- Reference attention output for one query row. -/
def SpecFA (ss : List Int) (vs : List Rat) (_h : ss.length = vs.length) : Rat :=
  refO ss vs / refL ss

/-- Online-softmax accumulator, one per query row (`Mf`, `Lf`, `Of`). -/
structure Online where
  m : Int
  l : Rat
  o : Rat

/-- One KV step of the shader's online softmax (flash_attn.comp KV loop).

The rescale factor `a = expF (st.m - m')` is kept *inside* the guards: while an
accumulator is still `0` (the first step, where `st.m = negInf`) the terms
`a * st.l` / `a * st.o` are provably `0` (`Rat.mul_zero`), so skipping them
changes nothing (`step_l`/`step_o` below) but never materialises
`expF (negInf - m') = 2^(≈2^62)`, which no exact `Rat` could hold.  This is a
computability guard only; the recurrence is definitionally the same function. -/
def Online.step (st : Online) (s : Int) (v : Rat) : Online :=
  let m' := max st.m s
  let p  := expF (s - m')
  { m := m'
  , l := if st.l = 0 then p else expF (st.m - m') * st.l + p
  , o := if st.o = 0 then p * v else expF (st.m - m') * st.o + p * v }

/-- The guard is semantics-preserving: `l` unfolds to the plain recurrence. -/
theorem step_l (st : Online) (s : Int) (v : Rat) :
    (Online.step st s v).l = expF (st.m - max st.m s) * st.l + expF (s - max st.m s) := by
  simp only [Online.step]
  by_cases h : st.l = 0
  · rw [if_pos h, h, Rat.mul_zero, Rat.zero_add]
  · rw [if_neg h]

/-- The guard is semantics-preserving: `o` unfolds to the plain recurrence. -/
theorem step_o (st : Online) (s : Int) (v : Rat) :
    (Online.step st s v).o =
      expF (st.m - max st.m s) * st.o + expF (s - max st.m s) * v := by
  simp only [Online.step]
  by_cases h : st.o = 0
  · rw [if_pos h, h, Rat.mul_zero, Rat.zero_add]
  · rw [if_neg h]

/-- Left fold over the KV sequence. -/
def Online.run : Online → List (Int × Rat) → Online
  | st, []             => st
  | st, (s, v) :: rest => Online.run (Online.step st s v) rest

/-- Zero/`-inf` initialiser (`Mf = NEG_FLT_MAX_OVER_2`, `Lf = Of = 0`). -/
def Online.init : Online := { m := negInf, l := 0, o := 0 }

/-- Seeded max accumulator; `refM ss = mOf negInf ss`. -/
def mOf : Int → List Int → Int
  | m, []        => m
  | m, s :: rest => mOf (max m s) rest

/-! ### Proven structural properties -/

/-- The online fold's running max is the seeded max of the scores. -/
theorem Online.run_m (st : Online) (ps : List (Int × Rat)) :
    (Online.run st ps).m = mOf st.m (ps.map Prod.fst) := by
  induction ps generalizing st with
  | nil => rfl
  | cons p rest ih =>
    cases p with
    | mk s v =>
      simp only [Online.run, List.map_cons, mOf]
      rw [ih]
      simp [Online.step]

/-- Seeded max equals `max seed (refM ss)` - online and reference maxima agree.
    The seed must sit at or below the sentinel. -/
theorem mOf_eq (m : Int) (ss : List Int) (hm : negInf ≤ m) :
    mOf m ss = max m (refM ss) := by
  induction ss generalizing m with
  | nil => simp [mOf, refM]; omega
  | cons s rest ih =>
    simp only [mOf, refM]
    have hm' : negInf ≤ max m s := by omega
    rw [ih (max m s) hm']
    omega

/-- `refM` never drops below the sentinel when no score does. -/
theorem refM_ge_sentinel (ss : List Int) (h : AboveSentinel ss) :
    negInf ≤ refM ss := by
  induction ss with
  | nil => simp [refM]
  | cons s rest ih =>
    simp only [refM]
    have hs : negInf ≤ s := h s (List.mem_cons.mpr (Or.inl rfl))
    have hr : negInf ≤ refM rest :=
      ih (fun x hx => h x (List.mem_cons_of_mem s hx))
    omega

/-- `Online.init.m = negInf` (definitional). -/
theorem Online.init_m : Online.init.m = negInf := rfl

/-- The online softmax tracks the reference maximum for a nonempty KV row:
    `Mf` starts at the `-inf` sentinel and ends at `refM`. -/
theorem Online.run_init_m (ps : List (Int × Rat)) (_hne : ps ≠ [])
    (hge : AboveSentinel (ps.map Prod.fst)) :
    (Online.run Online.init ps).m = refM (ps.map Prod.fst) := by
  rw [Online.run_m]
  simp only [Online.init_m]
  rw [mOf_eq negInf _ (by omega)]
  have hle : negInf ≤ refM (ps.map Prod.fst) := refM_ge_sentinel _ hge
  omega

/-- Adding a constant to every logit shifts the maximum by the same constant.
    This is what lets ggml's `USE_EXP2` (log2e-scaled) path share the argmax
    with the plain `exp` path.  Scores must stay above the sentinel and the shift
    must be non-negative, otherwise `-inf` would move. -/
theorem refM_shift (ss : List Int) (c : Int) (hne : ss ≠ [])
    (hge : AboveSentinel ss) (hc : 0 ≤ c) :
    refM (ss.map (fun s => s + c)) = refM ss + c := by
  cases ss with
  | nil        => exact absurd rfl hne
  | cons s rest =>
    simp only [List.map_cons, refM]
    cases rest with
    | nil        =>
      simp only [List.map_nil, refM]
      have hs : negInf ≤ s := hge s (List.mem_cons.mpr (Or.inl rfl))
      omega
    | cons s2 rest2 =>
      have hge' : AboveSentinel (s2 :: rest2) :=
        fun x hx => hge x (List.mem_cons_of_mem s hx)
      have ih := refM_shift (s2 :: rest2) c (by simp) hge' hc
      simp only [List.map_cons, refM] at ih
      simp only [List.map_cons, refM]
      rw [ih]
      have hs : negInf ≤ s := hge s (List.mem_cons.mpr (Or.inl rfl))
      omega

/-- Termwise shift cancellation: `(s + c) - (m + c) = s - m` for every element. -/
theorem map_shift_sub (ss : List Int) (m c : Int) :
    (ss.map (fun s => s + c)).map (fun x => expF (x - (m + c)))
      = ss.map (fun s => expF (s - m)) := by
  induction ss with
  | nil        => rfl
  | cons s rest ih =>
    simp only [List.map_cons]
    rw [ih]
    congr 2
    omega

/-- Shift invariance of the denominator: the subtracted running max cancels, so
    every term of `refL` - and hence `refL` itself - is invariant under a global
    score shift. -/
theorem refL_shift (ss : List Int) (c : Int) (hne : ss ≠ [])
    (hge : AboveSentinel ss) (hc : 0 ≤ c) :
    refL (ss.map (fun s => s + c)) = refL ss := by
  cases ss with
  | nil        => rfl
  | cons s rest =>
    have hge' : AboveSentinel (s :: rest) := hge
    have hmax : refM ((s :: rest).map (fun x => x + c)) = refM (s :: rest) + c :=
      refM_shift (s :: rest) c (by simp) hge' hc
    simp only [refL]
    rw [hmax]
    simp only [List.map_cons, List.sum_cons]
    congr 1
    · congr 1
      omega
    · rw [map_shift_sub rest (refM (s :: rest)) c]

end SpirvFA
