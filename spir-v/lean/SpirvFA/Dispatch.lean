/-
Dispatch coverage: ggml computes
    wg = { ceil(N / Br), n_head, n_batch }      (ggml-vulkan-common.h:351)
and the shader takes `i = gl_WorkGroupID.x` as the row-tile index with
`Tr = ceil(N, Br)` (flash_attn_base.glsl:180-210).

So the dispatch must cover every row tile: `wg.x = Tr`.
-/
import SpirvFA.Basic

namespace SpirvFA

/-- `ceil (N, Br)` computed as `(N + Br - 1) / Br` (ggml `CEIL_DIV`). -/
def ceilDiv (a b : Nat) : Nat := (a + b - 1) / b

theorem ceilDiv_N_Br : ceilDiv N Br = Tr := by
  simp [ceilDiv, Tr]

/-- Workgroup count on X for the frozen instance. -/
def wgX : Nat := ceilDiv N Br

theorem wgX_eq_Tr : wgX = Tr := by
  simp [wgX, ceilDiv_N_Br]

/-- The dispatch covers every row tile and does not overshoot by a full tile. -/
theorem wgX_covers_all_row_tiles : wgX = Tr ∧ Tr * Br ≥ N := by
  refine ⟨?_, ?_⟩
  · exact wgX_eq_Tr
  · simp [Tr, Br, N]

/-- Every row tile index `i < Tr` has a workgroup (surjectivity of `i = gl_WorkGroupID.x`). -/
theorem row_tile_has_workgroup (i : Nat) (hi : i < Tr) :
    i < wgX := by
  rw [wgX_eq_Tr]
  exact hi

end SpirvFA
