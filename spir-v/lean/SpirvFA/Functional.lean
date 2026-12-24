/-
Online ≡ reference equivalence - the mathematical heart of flash attention.

`Spec.lean` defines both formulations and proves they agree on the *maximum*.
This module proves they agree on the denominator `l` and numerator `o` too, i.e.
that the shader's in-loop recurrence computes the two-pass reference.

The only property of `expF` the equivalence needs is that it is an exponential
(`exp (a+b) = exp a * exp b`, `exp 0 = 1`).  Those are stated as an explicit
`ExpLaws` *hypothesis*, so nothing is assumed silently - and the concrete `expF`
of `Spec.lean` is *proved* to satisfy them (`expLaws` below), so the equivalence
is also available closed, with no hypothesis.  This is the same discipline the
PTX stack uses for FP operations.

Score domain is `Int` (see `Spec.lean`): score differences must be able to go
negative, which is exactly what the online softmax rescales by.
-/
import SpirvFA.Spec

namespace SpirvFA

/-- The two laws of an exponential the equivalence needs. -/
structure ExpLaws : Prop where
  exp_add : ∀ a b : Int, expF (a + b) = expF a * expF b
  exp_zero : expF 0 = 1

/-- **The concrete model satisfies `ExpLaws`**: `Spec.expF` (`2 ^ n`) is an
exponential, by the `Int`-constructor case split in `Spec.lean`. -/
theorem expLaws : ExpLaws := ⟨expF_add, expF_zero⟩

/-- One step's max, unfolded. -/
theorem step_m (st : Online) (s : Int) (v : Rat) :
    (Online.step st s v).m = max st.m s := rfl

/-- Final running max of a fold starting from `st`. -/
theorem run_m_max (st : Online) (ps : List (Int × Rat)) (h : negInf ≤ st.m) :
    (Online.run st ps).m = max st.m (refM (ps.map Prod.fst)) := by
  rw [Online.run_m, mOf_eq st.m _ h]

/-- `expF (x - z) = expF (x - y) * expF (y - z)` - the rescaling identity. -/
theorem exp_split (L : ExpLaws) (x y z : Int) :
    expF (x - z) = expF (x - y) * expF (y - z) := by
  rw [← L.exp_add]
  congr 1
  omega

/-- The same identity with the factors in the other order - which is how it
appears once `a * (b + c)` has been distributed in the fold invariant. -/
theorem exp_split' (L : ExpLaws) (x y z : Int) :
    expF (x - z) = expF (y - z) * expF (x - y) := by
  rw [← L.exp_add]
  congr 1
  omega

/-! ### Invariants of the fold -/

/-- Denominator invariant: after folding `ps` from `st`, `l` equals
`expF (st.m - M) * st.l + Σ expF (s_i - M)`, `M` being the final running max. -/
theorem run_l_inv (L : ExpLaws) (st : Online) (ps : List (Int × Rat))
    (hst : negInf ≤ st.m) :
    (Online.run st ps).l =
      expF (st.m - max st.m (refM (ps.map Prod.fst))) * st.l +
      ((ps.map Prod.fst).map (fun x => expF (x - max st.m (refM (ps.map Prod.fst))))).sum := by
  induction ps generalizing st with
  | nil =>
    simp only [Online.run, List.map_nil, List.sum_nil, refM]
    have hmax : max st.m negInf = st.m := by omega
    have hsub : st.m - st.m = 0 := by omega
    rw [hmax, hsub, L.exp_zero]
    simp only [Rat.one_mul, Rat.add_zero]
  | cons p rest ih =>
    cases p with
    | mk s v =>
      simp only [Online.run, List.map_cons]
      have hst1 : negInf ≤ (Online.step st s v).m := by
        simp only [Online.step]; omega
      rw [ih (Online.step st s v) hst1]
      rw [step_l]
      simp only [Online.step, refM, List.sum_cons]
      have hmaxeq :
          max st.m (max s (refM (rest.map Prod.fst)))
            = max (max st.m s) (refM (rest.map Prod.fst)) := by omega
      rw [hmaxeq]
      have hA := exp_split' L st.m (max st.m s)
          (max (max st.m s) (refM (rest.map Prod.fst)))
      have hS := exp_split' L s (max st.m s)
          (max (max st.m s) (refM (rest.map Prod.fst)))
      simp only [Rat.mul_add, ← Rat.mul_assoc, ← hA, ← hS, Rat.add_assoc]

/-- Numerator invariant: same shape as `run_l_inv`, with `p * v` per element. -/
theorem run_o_inv (L : ExpLaws) (st : Online) (ps : List (Int × Rat))
    (hst : negInf ≤ st.m) :
    (Online.run st ps).o =
      expF (st.m - max st.m (refM (ps.map Prod.fst))) * st.o +
      (ps.map (fun p =>
        expF (p.1 - max st.m (refM (ps.map Prod.fst))) * p.2)).sum := by
  induction ps generalizing st with
  | nil =>
    simp only [Online.run, List.map_nil, List.sum_nil, refM]
    have hmax : max st.m negInf = st.m := by omega
    have hsub : st.m - st.m = 0 := by omega
    rw [hmax, hsub, L.exp_zero]
    simp only [Rat.one_mul, Rat.add_zero]
  | cons p rest ih =>
    cases p with
    | mk s v =>
      simp only [Online.run, List.map_cons]
      have hst1 : negInf ≤ (Online.step st s v).m := by
        simp only [Online.step]; omega
      rw [ih (Online.step st s v) hst1]
      rw [step_o]
      simp only [Online.step, refM, List.sum_cons]
      have hmaxeq :
          max st.m (max s (refM (rest.map Prod.fst)))
            = max (max st.m s) (refM (rest.map Prod.fst)) := by omega
      rw [hmaxeq]
      have hA := exp_split' L st.m (max st.m s)
          (max (max st.m s) (refM (rest.map Prod.fst)))
      have hS := exp_split' L s (max st.m s)
          (max (max st.m s) (refM (rest.map Prod.fst)))
      simp only [Rat.mul_add, ← Rat.mul_assoc, ← hA, ← hS, Rat.add_assoc]


/-! ### Discharging `functional` for the algorithm model -/

/-- `(ss.zip vs).map Prod.fst = ss` whenever the lengths agree (zip truncates). -/
theorem zip_fst_eq (ss : List Int) (vs : List Rat) (h : ss.length = vs.length) :
    (ss.zip vs).map Prod.fst = ss := by
  induction ss generalizing vs with
  | nil => simp
  | cons s rest ih =>
    cases vs with
    | nil => simp at h
    | cons v restv =>
      simp only [List.zip, List.zipWith, List.map_cons, List.length_cons] at *
      rw [ih restv (by omega)]

/-- The algorithm model: the shader's online fold (`flash_attn.comp` KV loop),
normalised by its own denominator - exactly `Of / Lf` at the end of the loop. -/
def RunModel (row : List Int × List Rat) : Rat :=
  let st := Online.run Online.init (row.1.zip row.2)
  st.o / st.l

/-- **The functional-correctness core**: the algorithm model equals the
tensor-level reference, for any row whose scores sit above the `-inf` sentinel. -/
theorem RunModel_eq_SpecFA (L : ExpLaws)
    (scores : List Int) (values : List Rat)
    (h : scores.length = values.length)
    (hge : AboveSentinel scores) :
    RunModel (scores, values) = SpecFA scores values h := by
  have hzip : (scores.zip values).map Prod.fst = scores := zip_fst_eq _ _ h
  have hsent : AboveSentinel ((scores.zip values).map Prod.fst) := by
    rw [hzip]; exact hge
  have hinit : negInf ≤ Online.init.m := by simp [Online.init_m]
  -- denominator
  have hl : (Online.run Online.init (scores.zip values)).l = refL scores := by
    rw [run_l_inv L Online.init _ hinit]
    simp only [Online.init]
    rw [Rat.mul_zero, Rat.zero_add]
    have hle : negInf ≤ refM ((scores.zip values).map Prod.fst) :=
      refM_ge_sentinel _ hsent
    have hmax : max negInf (refM ((scores.zip values).map Prod.fst))
                = refM ((scores.zip values).map Prod.fst) := by omega
    rw [hmax, hzip]
    simp only [refL]
  -- numerator
  have ho : (Online.run Online.init (scores.zip values)).o = refO scores values := by
    rw [run_o_inv L Online.init _ hinit]
    simp only [Online.init]
    rw [Rat.mul_zero, Rat.zero_add]
    have hle : negInf ≤ refM ((scores.zip values).map Prod.fst) :=
      refM_ge_sentinel _ hsent
    have hmax : max negInf (refM ((scores.zip values).map Prod.fst))
                = refM ((scores.zip values).map Prod.fst) := by omega
    rw [hmax, hzip]
    simp only [refO]
  simp only [RunModel, SpecFA]
  rw [hl, ho]

/-- Base case of the functional equivalence: the empty row.  `Online.run` over an
empty list never calls `expF`, so this reduces to `0 / 0`, which `Rat` defines as
`0` (no `Rat.div_zero` lemma exists in core Lean, hence the closed `native_decide`). -/
theorem RunModel_empty : RunModel (([] : List Int), ([] : List Rat)) = 0 := by
  simp [RunModel, Online.run, Online.init]
  exact (by native_decide : (0 : Rat) / 0 = 0)

/-- **Closed functional equivalence**: at the concrete `expF` of `Spec.lean`, the
shader's online fold equals the tensor-level reference for every row whose
scores sit above the `-inf` sentinel - no hypotheses beyond the row shape. -/
theorem RunModel_eq_SpecFA_concrete (scores : List Int) (values : List Rat)
    (h : scores.length = values.length) (hge : AboveSentinel scores) :
    RunModel (scores, values) = SpecFA scores values h :=
  RunModel_eq_SpecFA expLaws scores values h hge

/-- Non-vacuity witness: the concrete model computes a *nonzero* result on a
sample row (so the equality below is not `0 = 0` through an opaque `expF`). -/
example : RunModel ([0, 5, -3], [(1 : Rat), 2, 3]) ≠ 0 := by native_decide

/-- A concrete instance of the equivalence: online fold = two-pass reference on a
three-element row with a negative score, evaluated by the kernel. -/
example :
    RunModel ([0, 5, -3], [(1 : Rat), 2, 3])
      = SpecFA [0, 5, -3] [(1 : Rat), 2, 3] rfl := by native_decide

end SpirvFA
