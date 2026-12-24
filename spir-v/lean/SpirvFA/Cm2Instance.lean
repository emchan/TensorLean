import SpirvFA.Basic
import SpirvFA.Dispatch
import SpirvFA.Instances

/-! ## Instance-level facts for the RTX coopmat (cm2) path

Incremental step toward PROGRESS item "instance-level refinement of the whole
cm2 shader toward `Run = RunModel`": this module machine-checks the *index
math* of the cm2 addressing laws that the LIVE cm2 campaign derived from the
NV cooperative-matrix2 spec + `flash_attn_cm2.spvasm` and **device-verified**
(FINDINGS §8.2):

* Q byte law   `q_offset + 4 * (row * nb01 + d)`       (nb01 = 64),
* K byte law   `k_offset + 2 * (col * nb11 + d)`       (nb11 = 64),
* O cell law   `row * (HSV * ne1) + head * HSV + d`    (HSV = 64, ne1 = n_heads),
* dispatch coverage at `Br = 64`,
* the past-KV read precondition (`KV % Bc != 0` with Clamp = 0, FINDINGS §8.3).

What remains for the full instance refinement (recorded in PROGRESS.md): an
interpreter for the cm2 module (the `Semantics`/`Lanes` interpreters cover
the *scalar* `flash_attn.spv` only) plus the cooperative-matrix bridge
instantiated at a concrete `Rat` model of the device's `exp`
(`SpirvFA.CoopMatBridge` states it generically over `ExpLR`).
-/

namespace SpirvFA

/-! ### Frozen tile geometry -/

/-- The frozen cm2 instance tiles: `Br = Bc = HSK = HSV = 64`, workgroup 128
(`nvidiaInstance`, from `get_fa_tuning_params_coopmat2`). -/
theorem nvidia_cm2_geometry :
    nvidiaInstance.Br = 64 ∧ nvidiaInstance.Bc = 64 ∧
    nvidiaInstance.HSK = 64 ∧ nvidiaInstance.HSV = 64 ∧
    nvidiaInstance.workGroupSize = 128 := by decide

/-- `HSK_pad = HSV_pad = 64`: the 16-alignment pad of `flash_attn_base.glsl:43`
is a no-op for the frozen head sizes (`(64 + 15) & ~15 = 64`). -/
theorem cm2_pad_is_noop : (64 + 15) / 16 * 16 = 64 := by decide

/-! ### Q / K byte addressing (index safety) -/

/-- Q byte address of `(row, dim)` at head/batch 0: the cm2 load
`q_offset + 4 * ((i*Br + r) * nb01 + d)` with `nb01 = 64` (FINDINGS §8.2);
rows `>= N` clamp to `clampValue = 0` in the shader (Constant clamp mode). -/
def cm2QByte (row d : Nat) : Nat := 4 * (row * 64 + d)

/-- Every addressable Q cell of the frozen `N = 128` configuration lies inside
the Q tensor (128 rows x 64 dims x 4 B). -/
theorem cm2QByte_in_bounds (row d : Nat) (hrow : row < 128) (hd : d < 64) :
    cm2QByte row d < 128 * 64 * 4 := by
  simp only [cm2QByte]
  omega

/-- K byte address of `(col, dim)` at batch 0: `k_offset + 2 * ((j*Bc + c) *
nb11 + d)` with `nb11 = 64` (the `tensorViewTranspose` load of comp:510). -/
def cm2KByte (col d : Nat) : Nat := 2 * (col * 64 + d)

/-- Every in-tensor K cell of the frozen `KV = 1024` configuration lies inside
the K tensor (1024 cols x 64 dims x 2 B).  Note: cells for `col >= KV` are
*not* excluded here - the shader's `Clamp = 0` leaves them undefined (see
`cm2_columns_exceed_kv` below and FINDINGS §8.3). -/
theorem cm2KByte_in_bounds (col d : Nat) (hcol : col < 1024) (hd : d < 64) :
    cm2KByte col d < 1024 * 64 * 2 := by
  simp only [cm2KByte]
  omega

/-! ### O cell law (the store both paths share) -/

/-- O cell index of the non-GQA / tensor store (`k_num = 1`, `gqa_ratio = 1`):
`row * (HSV * ne1) + head * HSV + d` with `HSV = 64` and `ne1` = push
`ne1` = dst `ne[1]` = n_heads - the cell law of FINDINGS §8.2.  The scalar
path's `perElemOpNonGqaSplitKStore` computes the same function
(`HSV * ne1 * row + head * HSV + d` at `k_num = 1`, `iq3 = 0`), which is the
cross-path layout identity confirmed on device (FINDINGS §8.7). -/
def cm2OCell (ne1 row head d : Nat) : Nat := row * (64 * ne1) + head * 64 + d

/-- The cm2 cell law equals the scalar store formula (commuted factors). -/
theorem cm2OCell_eq_scalar_store (ne1 row head d : Nat) :
    cm2OCell ne1 row head d = 64 * ne1 * row + head * 64 + d := by
  simp only [cm2OCell]
  rw [Nat.mul_comm row (64 * ne1)]

/-- Store guard + bounds at the frozen geometry (`n_head = ne1 = 32`): every
cell written under the shader's guard (`row < ne2 = N`, `head < ne1`,
`d < HSV`) lies inside the O tensor `ne2 * ne1 * HSV` = 128 * 32 * 64 f32
words - the index-safety half of the cm2 store. -/
theorem cm2OCell_in_bounds (row head d : Nat)
    (hrow : row < 128) (hhead : head < 32) (hd : d < 64) :
    cm2OCell 32 row head d < 128 * 32 * 64 := by
  simp only [cm2OCell]
  omega

/-- Generic form: the index stays inside `128 * (64 * ne1)` for any head
count (the products are monotone, so `omega` alone cannot see it). -/
theorem cm2OCell_in_bounds_gen (ne1 row head d : Nat)
    (hrow : row < 128) (hhead : head < ne1) (hd : d < 64) :
    cm2OCell ne1 row head d < 128 * (64 * ne1) := by
  simp only [cm2OCell]
  have h1 : row * (64 * ne1) ≤ 127 * (64 * ne1) :=
    Nat.mul_le_mul_right (64 * ne1) (Nat.le_pred_of_lt hrow)
  have h2 : head * 64 ≤ (ne1 - 1) * 64 :=
    Nat.mul_le_mul_right 64 (Nat.le_pred_of_lt hhead)
  have h3 : d ≤ 63 := Nat.le_pred_of_lt hd
  calc row * (64 * ne1) + head * 64 + d
      ≤ 127 * (64 * ne1) + (ne1 - 1) * 64 + 63 :=
        Nat.add_le_add (Nat.add_le_add h1 h2) h3
    _ < 128 * (64 * ne1) := by omega

/-! ### Dispatch coverage at Br = 64 -/

/-- The cm2 dispatch covers every row tile: `wg.x = ceil(N, 64)` and
`ceil(N, 64) * 64 >= N` - the `Dispatch.lean` law re-derived at the cm2 tile
size (the frozen `Basic.Br = 4` is the *scalar* instance). -/
theorem cm2_wgX_covers (n : Nat) : ceilDiv n 64 * 64 ≥ n := by
  simp only [ceilDiv]
  omega

/-! ### The past-KV read precondition (FINDINGS §8.3) -/

/-- **Bug precondition, machine-checked**: with `Clamp = 0`
(`KV_bounds_check` off) and `split_kv = KV` (production, split_k = 1), the
j-loop covers `ceil(KV / Bc) * Bc` columns, which *strictly exceeds* `KV`
whenever `KV % Bc != 0` - the shader then reads K/V rows `>= KV`, which are
outside the ggml tensor (live-verified: `kv100` vs `kv100z` differ, 1.0 vs
1.1105042695999146). -/
theorem cm2_columns_exceed_kv (kv : Nat) (h : kv % 64 ≠ 0) :
    (kv + 63) / 64 * 64 > kv := by omega

/-- ... and when `KV` is a multiple of `Bc` the coverage is exact - no
overrun (the frozen `KV = 1024` case). -/
theorem cm2_columns_exact_kv (kv : Nat) (h : kv % 64 = 0) :
    (kv + 63) / 64 * 64 = kv := by omega

end SpirvFA
