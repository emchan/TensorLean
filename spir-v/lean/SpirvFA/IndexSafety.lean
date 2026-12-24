/-
Index safety of the scalar flash-attention Q-load/Q-store loop.

Shader fragment (flash_attn.comp, LoadQ phase):
    const uint32_t qf_stride = HSK / 4 + 1;          // flash_attn.comp:66
    [[unroll]] for (uint32_t idx = 0; idx < Br * HSK / 4; idx += gl_WorkGroupSize.x) {
        uint32_t d = (idx + tid) % (HSK / 4);
        uint32_t r = (idx + tid) / (HSK / 4);
        const bool is_in_bounds = r < Br && d < HSK / 4 && (GQA_TOK > 1 ? ... : i * Br + r < N);
        ...
        if (is_in_bounds) { Qf[r * qf_stride + d] = FLOAT_TYPEV4(data_qv4[q_idx] * q_scale); }
    }
Here `tid = gl_LocalInvocationIndex < WorkGroupSize`.

These lemmas discharge the arithmetic part of `is_in_bounds` and the resulting
shared-memory store bound, i.e. what makes the guard sound rather than assumed.
-/
import SpirvFA.Basic

namespace SpirvFA

/-- `HSK / 4 + 1` (shader `qf_stride`, padded to avoid shared-memory bank conflicts). -/
def qf_stride : Nat := qWords + 1

theorem qf_stride_pos : 0 < qf_stride := by decide

/-- Loop bound as written in the shader: `Br * HSK / 4`. -/
def qLoopBound : Nat := Br * HSK / 4

/-- The shader's loop bound equals `Br * qWords` (HSK = 64 => (4*64)/4 = 4*16). -/
theorem qLoopBound_eq : qLoopBound = Br * qWords := by decide

/-- `d = (idx + tid) % (HSK / 4)` is always a valid word index within a row. -/
theorem q_load_d_in_range (idx tid : Nat) :
    (idx + tid) % qWords < qWords :=
  Nat.mod_lt (idx + tid) qWords_pos

/-- `r = (idx + tid) / (HSK / 4)` is a valid row index when the linearized index
lies inside the Q tile.  (`Nat.div_lt_of_lt_mul : m < n * k → m / n < k`, so the
hypothesis is stated with the divisor first, matching the lemma's argument order.) -/
theorem q_load_r_in_range (idx tid : Nat)
    (h : idx + tid < qWords * Br) :
    (idx + tid) / qWords < Br :=
  Nat.div_lt_of_lt_mul h

/-- Both coordinates of the shader's `is_in_bounds` row/word conjuncts. -/
theorem q_load_coords_in_range (idx tid : Nat)
    (h : idx + tid < Br * qWords) :
    (idx + tid) / qWords < Br ∧ (idx + tid) % qWords < qWords := by
  refine ⟨?_, q_load_d_in_range idx tid⟩
  exact q_load_r_in_range idx tid (by rw [Nat.mul_comm qWords Br]; exact h)

/-- The Q-tile shared-memory store `Qf[r * qf_stride + d]` stays inside
`Qf[Br * qf_stride]` for any coordinates passing the guard. -/
theorem q_store_in_bounds (r d : Nat)
    (hr : r < Br) (hd : d < qWords) :
    r * qf_stride + d < Br * qf_stride := by
  simp only [qf_stride, qWords, HSK, Br] at *
  omega

end SpirvFA
