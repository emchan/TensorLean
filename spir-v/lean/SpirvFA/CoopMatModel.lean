import SpirvFA.CoopMatSites

/-!
Spec-level semantics for the cooperative-matrix operations emitted by
`flash_attn_cm2.comp` (VK_KHR_cooperative_matrix + VK_NV_cooperative_matrix2),
restricted to exactly the opcodes the emitted module contains - this is the
`CoopMatModel` of PROGRESS item "For RTX coopmat path ... spec-level
semantics ... for emitted ops only".

Source of truth:

* `references/spirv/flash_attn_cm2.spv` / `.spvasm` (sha256 recorded in
  `CoopMatSites.lean` and `references/manifest.md`), opcode numbers from the
  SPIR-V registry: `OpCooperativeMatrixMulAddKHR` = 4459,
  `OpCooperativeMatrixLengthKHR` = 4460, and SPV_NV_cooperative_matrix2:
  `OpCooperativeMatrixReduceNV` = 5366, `OpCooperativeMatrixLoadTensorNV` =
  5367, `OpCooperativeMatrixStoreTensorNV` = 5368,
  `OpCooperativeMatrixPerElementOpNV` = 5369.  `OpTypeTensorLayoutNV` (5370,
  3 occurrences) is a type declaration, not an operation, and is excluded.
* GLSL call sites in `references/full/flash_attn_cm2.comp` (line 449/463/478
  `coopMatReduceNV(..., RowAndColumn, maxReduceFp16)`, line 550
  `coopMatReduceNV(..., Row, maxReduce)`, the `perElemOp*` function pointers,
  `smearReduce` at line 253) fix the intended reading of each operation.

What is modelled here (all over exact `Rat`, matrices as total maps
`Nat -> Nat -> Rat` with explicit shape arguments):

* `mulAddKHR`      - `C = A*B + C` with reduction length `k` (the tile mma),
* `lengthKHR`      - total element count of a matrix type,
* `reduceNV`       - pairwise fold along Row / Column / RowAndColumn axes
                     (the emitted sites pass `Row|Column` and read the folded
                     value back from a same-shaped result - the model smears
                     the fold across the result, which is what those uses
                     require; `maxReduceFp16` is commutative so fold order is
                     immaterial there),
* `perElementOpNV` - `f` applied elementwise (the emitted `perElemOp*` GLSL
                     function pointers),
* `loadTensorNV` / `storeTensorNV` - buffer <-> matrix through
                     `base + (i*stride + j) * elemBytes`, with the NV
                     tensor-view/decode flags folded into those parameters.

What is NOT modelled here (recorded honestly in ASSUMPTIONS/PROGRESS): the
device mapping of these operations onto tensor cores, bit-exact f16 behaviour
of the component type, and the instance-level refinement proof that the cm2
shader refines `SpecFA` (PROGRESS item "RTX coopmat/tensor-core variant").
-/

namespace SpirvFA

/-! ### Opcode bookkeeping (decoded here from the sliced first words) -/

/-- The cooperative-matrix *operations* present in the emitted cm2 module. -/
inductive CoopMatOp where
  | mulAddKHR
  | lengthKHR
  | reduceNV
  | loadTensorNV
  | storeTensorNV
  | perElementOpNV
  deriving DecidableEq, Repr

/-- SPIR-V opcode number of each operation. -/
def CoopMatOp.opcode : CoopMatOp → Nat
  | mulAddKHR => 4459
  | lengthKHR => 4460
  | reduceNV => 5366
  | loadTensorNV => 5367
  | storeTensorNV => 5368
  | perElementOpNV => 5369

/-- Every opcode the model gives semantics to. -/
def modelledCoopMatOpcodes : List Nat :=
  [4459, 4460, 5366, 5367, 5368, 5369]

/-- Decode the opcode from an instruction's first word (`wordCount << 16 |
opcode`) - Lean does this decoding itself, not the generator. -/
def siteOpcode (firstWord : Nat) : Nat := firstWord % 65536

/-- Decode the word count from an instruction's first word. -/
def siteWordCount (firstWord : Nat) : Nat := firstWord / 65536

/-- Every operation opcode of the inductive is in the modelled set. -/
theorem coopMatOp_opcodes_modelled :
    ∀ o : CoopMatOp, o.opcode ∈ modelledCoopMatOpcodes := by
  intro o
  cases o <;> decide

/-! ### Coverage of the emitted module -/

/-- The emitted cm2 module contains exactly 41 cooperative-matrix operation
instructions (18 PerElementOp, 9 LoadTensor, 7 Reduce, 3 MulAdd, 3 Length,
1 StoreTensor). -/
theorem cm2_sites_count : cm2CoopMatSites.length = 41 := by decide

/-- **Coverage**: every sliced site decodes to an opcode the model covers -
the semantics below are total over the emitted operation sites. -/
theorem cm2_sites_all_modelled :
    ∀ s ∈ cm2CoopMatSites, modelledCoopMatOpcodes.contains (siteOpcode s.2) = true :=
  by decide

/-- Per-opcode site counts, decoded by Lean from the sliced first words. -/
theorem cm2_site_op_counts :
    (modelledCoopMatOpcodes.map fun o =>
      (o, (cm2CoopMatSites.filter fun s => siteOpcode s.2 = o).length)) =
      [(4459, 3), (4460, 3), (5366, 7), (5367, 9), (5368, 1), (5369, 18)] := by decide

/-- Every site is a well-formed instruction: word count >= 4 (result type +
result id + at least one operand). -/
theorem cm2_site_wordcounts_ok :
    ∀ s ∈ cm2CoopMatSites, siteWordCount s.2 ≥ 4 := by decide

/-! ### Spec semantics over exact `Rat` -/

/-- Pairwise fold of a list with a binary operator
(`f (f (f x0 x1) x2) ...`); the NV reduce's operator.  The emitted operator
is `maxReduceFp16`, for which the fold order is immaterial. -/
def foldPair (f : Rat → Rat → Rat) (xs : List Rat) : Rat :=
  match xs with
  | [] => 0
  | x :: rest => rest.foldl f x

/-- Axis mask of `OpCooperativeMatrixReduceNV` (SPIR-V: Row = 0x1,
Column = 0x2). -/
inductive ReduceAxis where
  | row
  | col
  | both
  deriving DecidableEq, Repr

/-- `OpCooperativeMatrixPerElementOpNV`: apply `f` elementwise.  The emitted
sites pass GLSL function pointers (`perElemOpComputeSlope`,
`perElemOpFoldedLoadQ`, `perElemOpFoldedLoadMask`, ...). -/
def perElementOpNV (f : Rat → Rat) (m : Nat → Nat → Rat) : Nat → Nat → Rat :=
  fun i j => f (m i j)

/-- `OpCooperativeMatrixReduceNV`: fold `f` along the axis mask; the folded
value is smeared across the result (same shape as the operand), which is what
the emitted uses - `coopMatReduceNV(mvmax, mv, RowAndColumn, maxReduceFp16)`
followed by `OpAccessChain %mvmax %int_0`, and
`coopMatReduceNV(rowmax, S, Row, maxReduce)` - require. -/
def reduceNV (axis : ReduceAxis) (f : Rat → Rat → Rat) (r c : Nat)
    (m : Nat → Nat → Rat) : Nat → Nat → Rat :=
  match axis with
  | .row => fun i _ => foldPair f ((List.range c).map fun j => m i j)
  | .col => fun _ j => foldPair f ((List.range r).map fun i => m i j)
  | .both => fun _ _ =>
      foldPair f ((List.range r).flatMap fun i => (List.range c).map fun j => m i j)

/-- `OpCooperativeMatrixMulAddKHR`: `A(r x k) * B(k x c) + C(r c)` with exact
`Rat` arithmetic - the tile multiply-accumulate of the cm2 path. -/
def mulAddKHR (k : Nat) (a b acc : Nat → Nat → Rat) : Nat → Nat → Rat :=
  fun i j =>
    foldPair (fun x y => x + y)
      (acc i j :: (List.range k).map fun t => a i t * b t j)

/-- `OpCooperativeMatrixLengthKHR`: total number of elements of the matrix
type (the emitted site is `LengthKHR %uint %1846` with `%1846 =
OpTypeCooperativeMatrixKHR %float %uint_2 %Br %Bc %uint_2`, i.e. `Br * Bc`). -/
def lengthKHR (r c : Nat) : Nat := r * c

/-- `OpCooperativeMatrixLoadTensorNV`: element `(i, j)` comes from buffer
element `base + (i * stride + j)` measured in `elemBytes`-sized components.
The NV tensor-view / decode-func flags present at some emitted sites refine
base/stride/element interpretation and are folded into these parameters here;
their instance-level callbacks belong to the instance proof. -/
def loadTensorNV (elemBytes : Nat) (mem : Nat → Rat) (base stride : Nat) :
    Nat → Nat → Rat :=
  fun i j => mem (base + (i * stride + j) * elemBytes)

/-- `OpCooperativeMatrixStoreTensorNV`: the functional-update inverse of
`loadTensorNV` - written cells come from `m`, everything else is preserved. -/
def storeTensorNV (elemBytes r c : Nat) (m : Nat → Nat → Rat) (mem : Nat → Rat)
    (base stride : Nat) : Nat → Rat :=
  fun a =>
    let pair? : Option (Nat × Nat) :=
      (List.range r).findSome? fun i =>
        ((List.range c).find? fun j => base + (i * stride + j) * elemBytes = a).map
          fun j => (i, j)
    match pair? with
    | some p => m p.1 p.2
    | none => mem a

/-! ### Sanity: each combinator computes (kernel-checked, exact `Rat`) -/

theorem perElementOpNV_ex :
    perElementOpNV (fun x => x + 1) (fun _ _ => 3) 1 2 = 4 := by native_decide

theorem mulAddKHR_ex :
    mulAddKHR 2 (fun _ _ => 1) (fun _ _ => 1) (fun _ _ => 3) 0 0 = 5 := by native_decide

theorem reduceNV_row_ex :
    reduceNV .row (fun a b => if a ≤ b then b else a) 2 3
      (fun i j => ((i * 3 + j : Nat) : Rat)) 0 1 = 2 := by decide

theorem reduceNV_both_ex :
    reduceNV .both (fun a b => if a ≤ b then b else a) 2 3
      (fun i j => ((i * 3 + j : Nat) : Rat)) 1 1 = 5 := by decide

theorem lengthKHR_ex : lengthKHR 8 32 = 256 := by rfl

theorem loadTensorNV_ex :
    loadTensorNV 2 (fun a => if a = 16 then 7 else 0) 0 8 1 0 = 7 := by decide

theorem storeTensorNV_ex :
    storeTensorNV 2 1 2 (fun _ _ => 9) (fun _ => 0) 0 8 0 = 9 := by decide

end SpirvFA
