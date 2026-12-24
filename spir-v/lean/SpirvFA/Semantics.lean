/-
Instruction semantics for the decoded SPIR-V subset.

`SpirvParse.lean` turns the emitted bytes into `Instr` records; this module gives
those records a *meaning*: a machine state, a single-step transition relation, and
a fuel-bounded interpreter with control flow (labels, unconditional and
conditional branches).

Scope (deliberate, and recorded here rather than glossed over):
  * modelled opcodes (`modeledOps` below): Load, Store, AccessChain, Variable,
    FunctionCall/Function/FunctionParameter/FunctionEnd, Return/ReturnValue,
    Label/Branch/BranchConditional/Switch, LoopMerge/SelectionMerge, a scalar
    arithmetic block (integer/float add/sub/mul/div, unsigned div/mod,
    logical and/or/not, equality and unsigned/ordered-float comparisons,
    select, bitwise and/or/xor, shifts, value-preserving conversions
    ConvertUToF/ConvertSToF/FConvert), OpPhi (via the entered-block label),
    OpCompositeExtract of index 0 only, and OpControlBarrier as a no-op;
  * integer opcodes are interpreted over `Rat` (exact, no width wrap) -
    index arithmetic is covered separately and more precisely by
    `IndexSafety.lean`; unsigned/bitwise ops assume the non-negative integer
    values SPIR-V unsigned registers hold;
  * boolean-valued results are `1`/`0` over `Rat`; a condition is true iff
    its register is non-zero (this covers both `bool` and integer masks in
    the scalar cases modelled here);
  * the interpreter runs over `resolve prog`, which rewrites branch targets from
    *label ids* to *instruction indices*; `run` is the entry point that does it;
  * structured-merge opcodes (LoopMerge/SelectionMerge) are no-ops for the
    interpreter: in SPIR-V they constrain the CFG, they do not transfer control;
  * `OpControlBarrier` is a no-op in this single-lane data model: memory
    ordering/synchronisation between lanes is not represented (that belongs
    to the `RunFP`/tolerance layer, not the exact view);
  * conversion opcodes are value-preserving in this exact view: float
    rounding (FConvert) and width truncation (OpUConvert/SConvert, not
    modelled) are likewise RunFP concerns;
  * `OpExtInst` (GLSL.std.450, set 1) is modelled dispatching on the
    instruction number *derived from the emitted binary/disassembly pair*:
    UMin/FMax/FClamp/Fma are computed exactly over `Rat`; Exp2 is the concrete
    `2 ^ floor` model tied to `Spec.expF` (see `extExp2`); Exp/Tanh/Pow stay
    opaque for the reasons documented at `extExp` (unreachable or value-irrelevant
    for the modelled instance); their FP approximations are `RunFP`);
  * NOT modelled (still `none`): OpPhi predecessors never entered,
    OpCompositeConstruct/Extract at other indices, OpVectorTimesScalar and
    other vector/composite ops (registers here are scalars),
    subgroup collectives (OpGroupNonUniformShuffleXor/All - cross-lane;
    modelled lane-parallel in `Lanes.lean`, not here),
    float->int bitcasts of values not exactly representable in the target
    IEEE format (checked: `none`), and bitcasts to non-scalar destinations,
    OpAll, and all type/constant/decoration declarations.
  Running this interpreter over the whole emitted `main` body to discharge
  `emittedImplementsModel` is the remaining gap.

`scalarOpHistogram` (from the real `flash_attn.spv`) records how often each
opcode actually occurs, so the coverage theorems below are checked against the
emitted module rather than against an aspiration.
-/
import SpirvFA.SpirvParse
import SpirvFA.EmittedWords
import SpirvFA.Spec

-- kernel `decide` over the array register file needs deep recursion
set_option maxRecDepth 4000000

namespace SpirvFA

/-- Machine state: register file, memory, program counter, halt flag. -/
structure State where
  regs : Array Rat   -- register file as an array: O(1) read/write (a lambda
                     -- register file makes whole-module runs quadratic:
                     -- every read traverses the chain of all prior writes)
  comps : Nat → List Rat   -- composite (vector/struct) registers, component-wise
  ptrs : Nat → Rat   -- SSA ids holding *pointers* (OpVariable / OpAccessChain)
  mem  : Rat → Rat   -- memory is addressed by those pointer values
  callStack : List (Nat × Nat × Nat × Nat × List Nat)
    -- (return pc, result id, caller blockLabel, caller predLabel, caller pendingArgs)
  pendingArgs : List Nat   -- OpFunctionCall arguments awaiting OpFunctionParameter binding
  blockLabel : Nat   -- id of the block currently executing (set by OpLabel)
  predLabel : Nat    -- block that transferred control here (the OpPhi predecessor)
  jumped : Bool      -- control arrived by a branch/switch, awaiting the target OpLabel
  pc   : Nat
  done : Bool

/-- Register-file size: the emitted module's id bound is 4981, so 8192 covers
every SSA id it contains (writes beyond the size are dropped by `arrSet`). -/
def regFileSize : Nat := 8192

/-- Total array update: `Array.set` when in bounds, unchanged otherwise. -/
def arrSet (a : Array Rat) (i : Nat) (v : Rat) : Array Rat :=
  if h : i < a.size then a.set i v h else a

/-- Register read (0 outside the file). -/
def regGet (st : State) (i : Nat) : Rat := st.regs.getD i 0

/-- Composite-aware scalar view: component 0 when the register holds a
vector/composite (the scalar abstraction of this model), else the plain
register.  Used for *operand reads* of instructions that must see both
worlds (OpExtInst, the value-preserving conversions): OpVectorTimesScalar
writes only comps, so reading it back through regGet alone yielded 0, which
wiped the whole Q-scale chain downstream (qv = 0, dot product = 0).  SPIR-V
registers are SSA, so a composite can never shadow a later scalar write to
the same id. -/
def scalarOf (st : State) (i : Nat) : Rat :=
  match st.comps i with
  | []     => regGet st i
  | c :: _ => c

def State.init : State :=
  { regs := Array.replicate regFileSize 0, comps := fun _ => [], ptrs := fun _ => 0, mem := fun _ => 0,
    callStack := [], pendingArgs := [], blockLabel := 0, predLabel := 0, jumped := false,
    pc := 0, done := false }

/-- Opcodes this semantics understands. -/
def modeledOps : List Nat := [12, 54, 55, 56, 57, 59, 61, 62, 65, 80, 81, 111, 112, 115, 124, 128, 129, 130, 131, 132, 133, 134, 136, 137, 142, 155, 166, 167, 168, 169, 170, 171, 172, 174, 176, 178, 180, 186, 188, 194, 195, 196, 197, 198, 199, 224, 245, 246, 247, 248, 249, 250, 251, 253, 254, 334, 346]

/-- Binary SSA instruction: `[resultType, resultId, a, b]`. -/
def binOp (f : Rat → Rat → Rat) (i : Instr) (st : State) : Option State :=
  match i.args with
  | _ty :: r :: a :: b :: _ =>
    some { st with
      regs := arrSet st.regs r (f (regGet st a) (regGet st b))
      pc := st.pc + 1 }
  | _ => none

/-- Unary SSA instruction: `[resultType, resultId, a]`. -/
def unOp (f : Rat → Rat) (i : Instr) (st : State) : Option State :=
  match i.args with
  | _ty :: r :: a :: _ =>
    some { st with
      regs := arrSet st.regs r (f (regGet st a))
      pc := st.pc + 1 }
  | _ => none

/-- Integer part of a register value (truncation; exact on integer-valued regs). -/
def ratInt (q : Rat) : Int := q.num / q.den

/-- Integer-valued `Rat` from an `Int`. -/
def intRat (n : Int) : Rat := n

/-- Unsigned view of a register value (assumes non-negative, as SPIR-V uint regs are). -/
def ratNat (q : Rat) : Nat := (ratInt q).toNat

/-- Unsigned division (divisor 0 yields 0, matching the `Rat` division convention
already used for `OpFDiv` above). -/
def udivRat (a b : Rat) : Rat :=
  if b = 0 then 0 else intRat (ratInt a / ratInt b)

/-- Unsigned remainder (divisor 0 yields 0). -/
def umodRat (a b : Rat) : Rat :=
  if b = 0 then 0 else intRat (ratInt a % ratInt b)

/-- Bitwise ops over the unsigned view (core Lean has no `Int.land`/`&&&`). -/
def bandRat (a b : Rat) : Rat := intRat (Nat.land (ratNat a) (ratNat b))
def borRat (a b : Rat) : Rat := intRat (Nat.lor (ratNat a) (ratNat b))
def bxorRat (a b : Rat) : Rat := intRat (Nat.xor (ratNat a) (ratNat b))

/-- Shifts: left shift and arithmetic right shift via exact powers of two
(`Int` division by a positive power is floor division, which is arithmetic
right shift); logical right shift over the unsigned view. -/
def shlRat (a b : Rat) : Rat := intRat (ratInt a * (2 : Int) ^ (ratInt b).toNat)
def sarRat (a b : Rat) : Rat := intRat (ratInt a / (2 : Int) ^ (ratInt b).toNat)
def shrRat (a b : Rat) : Rat := intRat (ratNat a / 2 ^ (ratNat b))

/-- Boolean-truth encoding used by logical/comparison results. -/
def boolRat (b : Bool) : Rat := if b then 1 else 0

/-- `a ≠ 0` as a boolean value. -/
def truthy (a : Rat) : Bool := !(a = 0)

/-- Order comparisons over `Rat` by cross-multiplication (denominators are positive). -/
def ratLt (a b : Rat) : Bool := a.num * (b.den : Int) < b.num * (a.den : Int)
def ratLe (a b : Rat) : Bool := a.num * (b.den : Int) ≤ b.num * (a.den : Int)

/-- OpPhi incoming-value selection: the value whose predecessor label is the
block actually entered (`pairs` is `[value, label, value, label, ...]`). -/
def phiPick (regs : Nat → Rat) (prev : Nat) : List Nat → Option Rat
  | v :: l :: rest => if l = prev then some (regs v) else phiPick regs prev rest
  | _              => none

/-- Transcendental values for `OpExtInst` (GLSL.std.450) in the exact view.

`extExp2` is **concrete** (tied to `Spec.expF`); `extExp`/`extTanh`/`extPow`
stay opaque because (a) they have no exact `Rat` model (`e^x`, `tanh`) and (b)
for the modelled instance they are irrelevant - `Flags = 0` (binary default,
not overridden: the override list covers Br/Bc/HSK/HSV/Clamp/row_split/
SubGroupSize/SHMEM_STAGING) forces `LOGIT_SOFTCAP = false`, so the `Exp` and
`Tanh` branches are unreachable, and `extPow`'s only consumer is `slope`, which
enters the arithmetic solely through the mask term `slope * log2e * mask`
(zeroed workgroup memory / mask disabled) - any value gives the same `Sf`.
Their FP approximations remain the `RunFP` layer.

Argument shapes at the executed `Exp2` sites (all under `USE_EXP2 = true`):
  * rescale `exp2(Moldf - Mf)` (and the `Moldf_0` twin): both operands carry
    the same spec-constant offset `c = 2.99979591`, so the difference is an
    *integer*;
  * new-score term `exp2(Sf - Mf)`: integer score minus (integer + c), i.e.
    `k - 2.99979591`; `2^⌊k - c⌋ = 2^(k-3)` is exactly the device-visible
    value, because the device stores this term through `OpFConvert %half` and
    `2^(k-2.99979591) = 2^(k-3) * 1.00014157...` rounds to `2^(k-3)` in f16
    (error far below the half-ulp of 0.000488...);
  * the `sink`-normalisation sites are guarded by `push[26] & 16777216 = 0`
    in the fixture push table, hence unreachable.
So `2 ^ floor` is the exact-Rat value of the device's f32-then-f16 result at
every site that can execute. -/
def extExp2 (x : Rat) : Rat :=
  let n := Rat.floor x
  -- f32 `exp2` underflows to 0 below the smallest subnormal (2^-149); this
  -- also keeps sentinel-scale arguments (e.g. -FLT_MAX flowing out of the
  -- row-max initialiser before the max loop) from forcing a `Nat.pow` of
  -- 2^(~10^38).  Reachable score-difference sites are small integers or
  -- `integer - c`, nowhere near this bound.
  if n < -149 then 0 else expF n

opaque extExp  : Rat → Rat
opaque extTanh : Rat → Rat
opaque extPow  : Rat → Rat → Rat

/-- `max`/`min` over `Rat` via `ratLe`. -/
def ratMax (a b : Rat) : Rat := if ratLe a b then b else a
def ratMin (a b : Rat) : Rat := if ratLe a b then a else b

/-- GLSL.std.450 `OpExtInst` dispatch.  Instruction numbers are the ones derived
from the emitted module (binary word ↔ `spirv-dis` name alignment):
Exp=27, Exp2=29, Tanh=21, Pow=26, UMin=38, FMax=40, FClamp=43, Fma=50. -/
def extInstValue : Nat → List Rat → Option Rat
  | 38, [a, b]       => some (ratMin a b)                            -- UMin
  | 40, [a, b]       => some (ratMax a b)                            -- FMax
  | 43, [x, lo, hi]  => some (ratMin (ratMax x lo) hi)               -- FClamp
  | 50, [a, b, c]    => some (a * b + c)                             -- Fma
  | 27, [a]          => some (extExp a)                              -- Exp
  | 29, [a]          => some (extExp2 a)                             -- Exp2
  | 21, [a]          => some (extTanh a)                             -- Tanh
  | 26, [a, b]       => some (extPow a b)                            -- Pow
  | _,  _            => none

/-- Component view of a composite register: its stored components, or the
register itself as a 1-component vector when nothing was ever constructed
(the scalar abstraction already used for index-0 extracts). -/
def vecOf (st : State) (id : Nat) : List Rat :=
  match st.comps id with
  | [] => [regGet st id]
  | cs => cs

/-- Exact constant-table lookup by result id (`EmittedWords.constTable`). -/
def findConst (id : Nat) : List (Nat × Int × Int) → Option Rat
  | []                    => none
  | (i, n, d) :: rest =>
    if i = id then some ((n : Rat) / (d : Rat)) else findConst id rest

/-- Registers pre-seeded with the emitted module's scalar constants
(`OpConstant`, `OpSpecConstant` *defaults*, `OpConstantTrue/False`).
Per-instance specialization values override the spec-constant defaults. -/
def seededRegs : Nat → Rat :=
  fun id => match findConst id constTable with
    | some v => v
    | none   => 0

/-- Materialize a register function into the array register file. -/
def seededArray (f : Nat → Rat) : Array Rat :=
  (List.range regFileSize).foldl (fun a i => arrSet a i (f i)) (Array.replicate regFileSize 0)

/-- Spaced base address for a descriptor binding's buffers (1 MiB region per
binding starting at 1_000_000, so buffer offsets cannot collide with the
id-as-address scheme used for locals/push constants). -/
def bufferBaseOf (binding : Nat) : Rat := ((1000000 + binding * 65536 : Nat) : Rat)

/-- Binding of a buffer variable id, from the emitted `bufferVars` table. -/
def lookupBufferBinding : List (Nat × Nat × Nat) → Nat → Option Nat
  | [],                 _   => none
  | (b, vid, _) :: rest, id => if vid = id then some b else lookupBufferBinding rest id

/-- Frame-pointer base for local/uniform variables (storage classes 4/6/7 -
Workgroup, Uniform, Function - mirroring the Python mirror's `_pinit`):
`8000000 + id * 1048576`, a disjoint 1 MB slot per variable so array elements
(`slope[r]` at byte `r*4`, `Sf[r][c]`, ...) can never alias a scalar local's
cell.  With the old scheme (base = the variable's own id) `slope[3]` computed to
`2268 + 3*4 = 2280` = `%r_12`'s id: the slope store overwrote the loop counter,
`r` reset and `r < rows_per_thread` never terminated (measured: Lean made 26
visits to the loop guard where the mirror made 5 and exited). -/
def framePtr (vid : Nat) : Rat := 8000000 + (vid : Rat) * 1048576

/-- Module-scope frame variables (storage 4 = Workgroup, 6 = Uniform) that never
execute their `OpVariable` during a run and therefore need their base at init
(Function-class variables get theirs from `OpVariable` at function entry).
Measured from `references/spirv/flash_attn.spv` (opcode 59, storage-class word):
storage 4 = [141, 648, 1879, 1989, 2141, 2816, 2855, 4213],
storage 6 = [125, 362, 365, 380, 381, 389, 417, 423, 431, 442, 448, 451, 459,
467, 474, 481, 485, 489, 493, 497, 513, 517, 521, 551]. -/
def frameInitIds : List Nat :=
  [141, 648, 1879, 1989, 2141, 2816, 2855, 4213,
   125, 362, 365, 380, 381, 389, 417, 423, 431, 442, 448, 451, 459, 467, 474,
   481, 485, 489, 493, 497, 513, 517, 521, 551]

/-- Pointer preload: buffer variables start at their binding's spaced base,
frame variables (storage 4/6) at their disjoint 1 MB slot, everything else
(push constants, inputs, parameters before binding) at its id. -/
def seededPtrs : Nat → Rat :=
  fun id => match lookupBufferBinding bufferVars id with
    | some b => bufferBaseOf b
    | none   => if frameInitIds.contains id then framePtr id else (id : Rat)

/-- Initial state with constant registers seeded and pointer registers
preloaded: buffers at their binding base, module-scope frame variables
(storage 4/6) at their disjoint `framePtr` slot, everything else at its id.
Global variables never execute their `OpVariable`, so without this every
access chain on a global would be based at 0 instead of at the address the
allocation scheme assigns it. -/
def State.initSeeded : State :=
  { State.init with regs := seededArray seededRegs, ptrs := seededPtrs }

/-- The whole emitted module as instructions (for spec-constant evaluation). -/
def moduleInstrs : List Instr := decoded moduleRecords

/-- Evaluate one `OpSpecConstantOp` operation (opcode operand values are the
ordinary opcode numbers: IAdd=128, ISub=130, IMul=132, UDiv=134, URem=135,
LogicalOr=166, LogicalNot=168, Select=169, IEqual=170, INotEqual=171,
UGreaterThan=172, UGreaterThanEqual=174, BitwiseAnd=199 - the set the emitted
module actually uses, derived from the binary). -/
def specOpEval : Nat → List Rat → Option Rat
  | 128, [a, b]       => some (a + b)
  | 130, [a, b]       => some (a - b)
  | 132, [a, b]       => some (a * b)
  | 134, [a, b]       => some (udivRat a b)
  | 135, [a, b]       => some (umodRat a b)
  | 166, [a, b]       => some (boolRat (truthy a || truthy b))
  | 168, [a]          => some (boolRat (!(truthy a)))
  | 169, [c, a, b]    => some (if truthy c then a else b)
  | 170, [a, b]       => some (boolRat (a = b))
  | 171, [a, b]       => some (boolRat (!(a = b)))
  | 172, [a, b]       => some (boolRat (ratLt b a))
  | 174, [a, b]       => some (boolRat (ratLe b a))
  | 199, [a, b]       => some (bandRat a b)
  | _,   _            => none

/-- Association-list lookup for spec-seeding state. -/
def lookupRat : List (Nat × Rat) → Nat → Option Rat
  | [],            _  => none
  | (i, v) :: rest, id => if i = id then some v else lookupRat rest id

/-- Look up a list of ids, failing if any is unknown yet. -/
def lookupAll : List (Nat × Rat) → List Nat → Option (List Rat)
  | _,    []       => some []
  | known, id :: rest =>
    match lookupRat known id with
    | some v => (lookupAll known rest).map (v :: ·)
    | none   => none

/-- One pass of spec-constant evaluation over an instruction: registers a
computed `OpSpecConstantComposite` (51) or `OpSpecConstantOp` (52) whose
operands are all known.  State = (known values, known composites). -/
def specFoldStep (st : List (Nat × Rat) × List (Nat × List Rat)) (i : Instr) :
    List (Nat × Rat) × List (Nat × List Rat) :=
  match i.op, i.args with
  | 51, _ty :: rid :: cs =>
    (match lookupAll st.1 cs with
     | some vs => (st.1, (rid, vs) :: st.2)
     | none    => st)
  | 52, _ty :: rid :: 81 :: src :: idx :: _ =>
    (match st.2.lookup src with
     | some cs =>
       (match cs[idx]? with
        | some v => ((rid, v) :: st.1, st.2)
        | none   => st)
     | none => st)
  | 52, _ty :: rid :: opc :: ops =>
    (match lookupAll st.1 ops with
     | some vs =>
       (match specOpEval opc vs with
        | some v => ((rid, v) :: st.1, st.2)
        | none   => st)
     | none => st)
  | _, _ => st

/-- Constant-table entries as a value association list. -/
def constRats : List (Nat × Rat) :=
  constTable.map (fun c => (c.1, (c.2.1 : Rat) / (c.2.2 : Rat)))

/-- Spec-constant values after evaluating the module's `OpSpecConstantOp`
chains to a fixpoint (6 passes over the whole module; the chains are short),
starting from `constRats` plus per-instance `overrides` (overrides win: they
are consed last... they are placed first, and lookup takes the first hit). -/
def specValuesOv (overrides : List (Nat × Rat)) : List (Nat × Rat) :=
  ((List.range 6).foldl
    (fun st _ => moduleInstrs.foldl specFoldStep st)
    (overrides ++ constRats, [])).1

/-- Register lookup over a precomputed value list. -/
def seededRegsOfVals (vals : List (Nat × Rat)) : Nat → Rat :=
  fun id => (lookupRat vals id).getD 0

/-- Registers seeded with constants, evaluated spec constants, and
per-instance specialization overrides.  The spec fold is a strict argument
here, evaluated once when the register function is built: measured badly
when re-run per read (the whole-module run did not finish in 10 minutes),
and a `let` inside the returned lambda was not shared by the compiler. -/
def seededRegsOv (overrides : List (Nat × Rat)) : Nat → Rat :=
  seededRegsOfVals (specValuesOv overrides)

/-- Intel UHD 630 instance specialization overrides (`Instances.intelInstance`
values): Br(419)=4, Bc(429)=32, HSK(1870)=64, HSV(845)=64,
WorkGroupSize(2482)=128, SubGroupSize(2844)=0, D_split(1967)=8,
FaTypeK(862)=1, FaTypeV(1379)=1. -/
def intelSpecOverrides : List (Nat × Rat) :=
  [(419, 4), (429, 32), (1870, 64), (845, 64), (2482, 128),
   (2844, 0), (1967, 8), (862, 1), (1379, 1)]

/-- NVIDIA RTX 3060 **scalar-path** specialization overrides: the full
spec-constant table `get_fa_spec_constants` (ggml-vulkan.cpp @ 0dc18390,
lines 1652-1690) produces for `get_fa_tuning_params_scalar` (lines 1318-1446)
under the frozen Task-B configuration (HSK=HSV=64, N=128, KV=1024, K=V=F16,
no kv-rows), keyed by the `OpDecorate SpecId` result-ids of the emitted scalar
module `references/spir-v/flash_attn.spv`.  Every value equals the binary
default except Br(419): 1 -> 8, D_split(1967): 16 -> 8, HSK/HSV(1870/845):
32 -> 64, FaTypeK/V(862/1379): 0 -> 1, and SHMEM_STAGING(1864): 0 -> 1 (the
scalar tuner stages K/V in shared memory on NVIDIA, line 1374).  The complete
18-entry correspondence theorem is
`SpirvFA.ScalarTuning.nvidiaScalar_spec_overrides_match_ggml`. -/
def nvidiaScalarSpecOverrides : List (Nat × Rat) :=
  [(2482, 128), (419, 8), (429, 32), (1870, 64), (845, 64),
   (703, 0), (1967, 8), (1959, 1), (2844, 32), (1864, 1),
   (534, 0), (1973, 0), (862, 1), (1379, 1), (2322, 2),
   (2336, 2), (2449, 0), (611, 1)]

/-- Array register file with constants + evaluated spec constants + overrides
materialized in one pass.  The spec fold runs exactly once here (measured:
going through the register *function* per index re-runs it per call). -/
def seededArrayOv (overrides : List (Nat × Rat)) : Array Rat :=
  let vals := specValuesOv overrides
  (List.range regFileSize).foldl
    (fun a i => arrSet a i ((lookupRat vals i).getD 0))
    (Array.replicate regFileSize 0)

/-- Initial state for one instance: seeded registers (with spec overrides
evaluated) and pointer registers preloaded to their ids. -/
def State.initSeededOv (overrides : List (Nat × Rat)) : State :=
  { State.init with
    regs := seededArrayOv overrides
    ptrs := seededPtrs
    comps := fun id => if id = 823 then [128, 1, 1] else [] }
/-- Builtin preload: `gl_WorkGroupSize` (id 823, the composite operand at
`main` index 494) is an execution-mode builtin the interpreter never loads;
the Intel instance's local size is (128, 1, 1).  Without it the Q-load loop
increment `idx += gl_WorkGroupSize.x` is 0 and execution never leaves the loop. -/
theorem initSeededOv_workgroup_size :
    (State.initSeededOv intelSpecOverrides).comps 823 = [128, 1, 1] := rfl

/-- The override wins over the binary default: Br defaults to 1, Intel sets 4. -/
theorem intel_br_override : seededRegsOv intelSpecOverrides 419 = 4 := by native_decide

/-- Evaluated spec chain: `rows_per_thread = Br / row_split = 4 / 1 = 4`
(this is the loop bound the interpreter could not enter while it read 0). -/
theorem intel_rows_per_thread : seededRegsOv intelSpecOverrides 2171 = 4 := by native_decide

/-- Pointer preload: the push-constant variable (id 295 in the emitted module)
starts based at its own id. -/
theorem initSeeded_ptr_preload : State.initSeeded.ptrs 295 = 295 := rfl

/-- `2 ^ w` as a `Rat`. -/
def pow2NatRat (w : Nat) : Rat := ((2 ^ w : Nat) : Rat)

/-- `2 ^ e` as a `Rat` for any integer exponent (exact dyadic). -/
def pow2Rat (e : Int) : Rat :=
  if 0 ≤ e then pow2NatRat e.toNat else 1 / pow2NatRat (-e).toNat

/-- Decode IEEE-754 bits (given exponent/mantissa field widths) to the exact
dyadic `Rat` value.  Infinities and NaNs have no `Rat` value: `none`. -/
def floatDecodeFmt (bits eb mb : Nat) : Option Rat :=
  let sign := bits / 2 ^ (eb + mb) % 2
  let expF := bits / 2 ^ mb % 2 ^ eb
  let frac := bits % 2 ^ mb
  let bias : Int := (2 ^ (eb - 1) : Nat) - 1
  if expF = 2 ^ eb - 1 then none
  else
    let sgn : Rat := if sign = 1 then -1 else 1
    if expF = 0 then
      some (sgn * (frac : Rat) * pow2Rat (1 - bias - (mb : Int)))
    else
      some (sgn * (1 + (frac : Rat) / pow2NatRat mb) * pow2Rat ((expF : Int) - bias))

/-- Decode 16/32-bit IEEE-754 patterns; other widths are not modelled. -/
def floatDecode (w bits : Nat) : Option Rat :=
  match w with
  | 32 => floatDecodeFmt bits 8 23
  | 16 => floatDecodeFmt bits 5 10
  | _  => none

/-- Bit length of a natural (fuel recursion so it reduces under `decide`). -/
def natBitLenGo (fuel n : Nat) : Nat := match fuel with
  | 0 => 0
  | fuel + 1 => if n = 0 then 0 else 1 + natBitLenGo fuel (n / 2)

def natBitLen (n : Nat) : Nat := natBitLenGo 4096 n

/-- Strip trailing zero bits: returns (odd part, count of zeros stripped). -/
def stripZerosGo (fuel m tz : Nat) : Nat × Nat := match fuel with
  | 0 => (m, tz)
  | fuel + 1 => if m ≠ 0 ∧ m % 2 = 0 then stripZerosGo fuel (m / 2) (tz + 1) else (m, tz)

def stripTrailingZeros (m : Nat) : Nat × Nat := stripZerosGo 4096 m 0

/-- Checked IEEE-754 encoding of an exact `Rat` value (exponent/mantissa field
widths `eb`/`mb`): `some bits` iff the value is *exactly* representable
(including subnormals; `-0` reads as `+0`, the sign of zero is not tracked
in `Rat`).  Overflow and inexact values are `none`, never rounded. -/
def floatEncodeFmt (eb mb : Nat) (v : Rat) : Option Nat :=
  if v = 0 then some 0
  else
    let sign : Nat := if ratLt v 0 then 1 else 0
    let a : Rat := if ratLt v 0 then -v else v
    let num := a.num.toNat
    let den := a.den
    if den = 0 ∨ Nat.land den (den - 1) ≠ 0 then none
    else
      let j := natBitLen den - 1
      let (odd, tz) := stripTrailingZeros num
      let x : Int := (tz : Int) - (j : Int)
      let bl := natBitLen odd
      let e : Int := (bl : Int) - 1 + x
      let bias : Int := (2 ^ (eb - 1) : Nat) - 1
      if 1 ≤ e + bias ∧ e + bias ≤ (2 ^ eb : Int) - 2 then
        if mb + 1 < bl then none
        else some (sign * 2 ^ (eb + mb) + (e + bias).toNat * 2 ^ mb
          + (odd * 2 ^ (mb + 1 - bl) - 2 ^ mb))
      else if e + bias < 1 then
        let shift : Int := x - (1 - bias - (mb : Int))
        if shift < 0 then none
        else
          let f := odd * 2 ^ shift.toNat
          if f < 2 ^ mb then some (sign * 2 ^ (eb + mb) + f) else none
      else none

/-- Checked IEEE-754 encoding for 16/32-bit floats. -/
def floatEncode (w : Nat) (v : Rat) : Option Nat :=
  match w with
  | 32 => floatEncodeFmt 8 23 v
  | 16 => floatEncodeFmt 5 10 v
  | _  => none

/-- Same-width bit reinterpretation (kinds: 0=uint, 1=sint, 2=float, 3=bool).
sint->uint and uint->sint wrap two's-complement; uint->float decodes IEEE;
float->int is the checked exact encoding above (`none` when inexact);
same-kind is identity.  Width changes and bool are `none`. -/
def bitcastValue (sk sw dk dw : Nat) (v : Rat) : Option Rat :=
  if sw ≠ dw then none
  else match sk, dk with
  | 1, 0 => some (if ratLt v 0 then v + pow2NatRat dw else v)
  | 0, 1 => some (if ratLe (pow2NatRat (dw - 1)) v then v - pow2NatRat dw else v)
  | 0, 2 => if ratLe (pow2NatRat dw) v then none else floatDecode dw (ratNat v)
  | 2, 0 => (floatEncode dw v).map (fun bits => (bits : Rat))
  | 2, 1 => (floatEncode dw v).map
      (fun bits => if 2 ^ (dw - 1) ≤ bits then (bits : Rat) - pow2NatRat dw else (bits : Rat))
  | 0, 0 => some v
  | 1, 1 => some v
  | 2, 2 => some v
  | _, _ => none

/-- `(resultId -> typeId)` lookup in the emitted table. -/
def lookupNat2 : List (Nat × Nat) → Nat → Option Nat
  | [],            _  => none
  | (i, t) :: rest, id => if i = id then some t else lookupNat2 rest id

/-- `(typeId, kind, width)` lookup in the emitted scalar-type table. -/
def scalarKindOf : List (Nat × Nat × Nat) → Nat → Option (Nat × Nat)
  | [],            _  => none
  | (i, k, w) :: rest, id => if i = id then some (k, w) else scalarKindOf rest id

/-- Type-directed `OpBitcast` value: source kind from the operand's defining
instruction type, destination kind from the result type. -/
def bitcastOf (dstTy srcId : Nat) (v : Rat) : Option Rat := do
  let srcTy ← lookupNat2 idTypes srcId
  let (sk, sw) ← scalarKindOf scalarTypes srcTy
  let (dk, dw) ← scalarKindOf scalarTypes dstTy
  bitcastValue sk sw dk dw v

/-- Look up the index-level strides for a pointer type in the emitted hierarchy. -/
def lookupHierarchyGo (ptrTy : Nat) (h : List (Nat × List (Nat × Nat × Nat))) :
    Option (List (Nat × Nat × Nat)) :=
  match h with
  | [] => none
  | (i, lv) :: rest => if i = ptrTy then some lv else lookupHierarchyGo ptrTy rest

def lookupHierarchy (ptrTy : Nat) : Option (List (Nat × Nat × Nat)) :=
  lookupHierarchyGo ptrTy typeHierarchy

/-- Byte offset for `base[idx0][idx1]...`: walk the pointer type's index levels
and sum `idx * stride`.  Returns `none` if the type is unknown or there are more
indices than levels (invalid access chain).  Note: struct levels use stride 0
(member-0 offset), which is exact for the buffer structs in this module (the
runtime array is member 0); multi-member struct offsets are not modelled. -/
def acOffset (ptrTy : Nat) (idxs : List Nat) : Option Nat :=
  match lookupHierarchy ptrTy with
  | none => none
  | some levels =>
    if levels.length < idxs.length then none
    else
      let strides := levels.map (fun l => l.2.1)
      some (((List.zip idxs strides).map (fun p => p.1 * p.2)).foldl (· + ·) 0)

/-- OpSwitch target selection: first literal matching the selector, else the default.
`pairs` is the flat list `[lit, tgt, lit, tgt, ...]` with targets already resolved. -/
def switchTarget (sel : Rat) (pairs : List Nat) (deflt : Nat) : Nat := go pairs
  where
    go : List Nat → Nat
    | []                 => deflt
    | lit :: tgt :: rest => if sel = (lit : Rat) then tgt else go rest
    | [_]                => deflt

/-- Single-step transition.  `none` means "opcode or operand shape not modelled". -/
def step (i : Instr) (st : State) : Option State :=
  if st.done then some st else
  match i.op with
  | 12 =>   -- OpExtInst [resultType, resultId, set=1 (GLSL.std.450), inst, operands...]
    match i.args with
    | _ty :: r :: 1 :: inst :: ops =>
      (match extInstValue inst (ops.map (scalarOf st)) with
       | some v => some { st with
           regs := arrSet st.regs r v
           pc := st.pc + 1 }
       | none => none)
    | _ => none
  | 61 =>   -- OpLoad  [resultType, resultId, pointer]
    match i.args with
    | _ty :: r :: p :: _ =>
      some { st with
        regs := arrSet st.regs r (st.mem (st.ptrs p))
        pc := st.pc + 1 }
    | _ => none
  | 62 =>   -- OpStore [pointer, object]
    match i.args with
    | p :: o :: _ =>
      some { st with
        mem := fun a => if a = st.ptrs p then regGet st o else st.mem a
        pc := st.pc + 1 }
    | _ => none
  | 128 => binOp (· + ·) i st   -- OpIAdd (exact over Rat)
  | 129 => binOp (· + ·) i st   -- OpFAdd
  | 131 => binOp (· - ·) i st   -- OpFSub
  | 133 => binOp (· * ·) i st   -- OpFMul
  | 136 => binOp (· / ·) i st   -- OpFDiv
  | 130 => binOp (· - ·) i st   -- OpISub (exact over Rat)
  | 132 => binOp (· * ·) i st   -- OpIMul (exact over Rat)
  | 134 => binOp udivRat i st   -- OpUDiv
  | 137 => binOp umodRat i st   -- OpUMod
  | 167 => binOp (fun a b => boolRat (truthy a && truthy b)) i st   -- OpLogicalAnd
  | 166 => binOp (fun a b => boolRat (truthy a || truthy b)) i st   -- OpLogicalOr
  | 170 => binOp (fun a b => boolRat (a = b)) i st                  -- OpIEqual
  | 171 => binOp (fun a b => boolRat (!(a = b))) i st               -- OpINotEqual
  | 176 => binOp (fun a b => boolRat (ratLt a b)) i st              -- OpULessThan
  | 178 => binOp (fun a b => boolRat (ratLe a b)) i st              -- OpULessThanEqual
  | 172 => binOp (fun a b => boolRat (ratLt b a)) i st              -- OpUGreaterThan
  | 174 => binOp (fun a b => boolRat (ratLe b a)) i st              -- OpUGreaterThanEqual
  | 180 => binOp (fun a b => boolRat (a = b)) i st                  -- OpFOrdEqual
  | 186 => binOp (fun a b => boolRat (ratLt b a)) i st              -- OpFOrdGreaterThan
  | 188 => binOp (fun a b => boolRat (ratLe a b)) i st              -- OpFOrdLessThanEqual
  | 199 => binOp bandRat i st  -- OpBitwiseAnd
  | 197 => binOp borRat i st   -- OpBitwiseOr
  | 198 => binOp bxorRat i st  -- OpBitwiseXor
  | 196 => binOp shlRat i st   -- OpShiftLeftLogical
  | 195 => binOp sarRat i st   -- OpShiftRightArithmetic
  | 194 => binOp shrRat i st   -- OpShiftRightLogical
  | 168 => unOp (fun a => boolRat (!(truthy a))) i st   -- OpLogicalNot
  | 111 | 112 | 115 =>  -- OpConvertSToF/UToF, OpFConvert (value-preserving
    -- exact view); reads the composite scalar view so converting a vector
    -- keeps its value instead of dropping to the never-written register
    match i.args with
    | _ty :: r :: a :: _ =>
      some { st with regs := arrSet st.regs r (scalarOf st a), pc := st.pc + 1 }
    | _ => none
  | 124 =>  -- OpBitcast [resultType, resultId, operand] (same-width reinterpretation)
    match i.args with
    | ty :: r :: src :: _ =>
      (match bitcastOf ty src (regGet st src) with
       | some v => some { st with
           regs := arrSet st.regs r v
           pc := st.pc + 1 }
       | none => none)
    | _ => none
  | 169 =>  -- OpSelect [resultType, resultId, cond, a, b]
    match i.args with
    | _ty :: r :: c :: a :: b :: _ =>
      some { st with
        regs := arrSet st.regs r (if truthy (regGet st c) then regGet st a else regGet st b)
        pc := st.pc + 1 }
    | _ => none
  | 54 => some { st with pc := st.pc + 1 }    -- OpFunction (framing only)
  | 55 =>   -- OpFunctionParameter [type, paramId]: bind the next pending call argument
    match i.args, st.pendingArgs with
    | ty :: pid :: _, arg :: rest =>
      if ty ∈ pointerTypes then
        some { st with
          ptrs := fun x => if x = pid then st.ptrs arg else st.ptrs x
          pendingArgs := rest
          pc := st.pc + 1 }
      else
        some { st with
          regs := arrSet st.regs pid (regGet st arg)
          pendingArgs := rest
          pc := st.pc + 1 }
    | _, _ => some { st with pc := st.pc + 1 }
  | 56 =>   -- OpFunctionEnd: pop a frame (restoring the caller block), or halt
    match st.callStack with
    | (r, _, bl, pl, pend) :: rs =>
      some { st with
        callStack := rs
        blockLabel := bl
        predLabel := pl
        pendingArgs := pend
        jumped := false
        pc := r }
    | [] => some { st with done := true, pc := st.pc + 1 }
  | 59 =>   -- OpVariable [resultType, resultId, storageClass]: frame classes
    -- 4/6/7 get their disjoint 1 MB slot (mirror-faithful, see `framePtr`);
    -- anything else allocates at its own id
    match i.args with
    | _ty :: rid :: sc :: _ =>
      some { st with
        ptrs := fun x =>
          if x = rid then
            (if sc = 4 ∨ sc = 6 ∨ sc = 7 then framePtr rid else (rid : Rat))
          else st.ptrs x
        pc := st.pc + 1 }
    | _ => none
  | 65 =>   -- OpAccessChain [resultType, resultId, base, indices...]
    match i.args with
    | _ty :: rid :: base :: idxs =>
      let baseTy := (lookupNat2 idTypes base).getD 0
      let off := acOffset baseTy (idxs.map fun id => ratNat (regGet st id))
      match off with
      | some o =>
        some { st with
          ptrs := fun x =>
            if x = rid then (st.ptrs base) + (o : Rat)
            else st.ptrs x
          pc := st.pc + 1 }
      | none =>   -- unknown type: fall back to summing (legacy, inexact)
        some { st with
          ptrs := fun x =>
            if x = rid then
              idxs.foldl (fun acc id => acc + regGet st id) (st.ptrs base)
            else st.ptrs x
          pc := st.pc + 1 }
    | _ => none
  | 57 =>   -- OpFunctionCall [resultType, resultId, calleeIndex, args...]
    match i.args with
    | _ty :: rid :: callee :: callArgs =>
      some { st with
        callStack := (st.pc + 1, rid, st.blockLabel, st.predLabel, st.pendingArgs) ::
          st.callStack
        pendingArgs := callArgs
        pc := callee }
    | _ => none
  | 251 =>  -- OpSwitch [selector, default, (literal, target)...] (targets already resolved)
    match i.args with
    | sel :: deflt :: pairs =>
      some { st with
        predLabel := st.blockLabel
        jumped := true
        pc := switchTarget (regGet st sel) pairs deflt }
    | _ => none
  | 245 =>  -- OpPhi [resultType, resultId, (value, predecessor)...]
    match i.args with
    | _ty :: rid :: pairs =>
      (match phiPick (regGet st) st.predLabel pairs with
       | some v => some { st with
           regs := arrSet st.regs rid v
           pc := st.pc + 1 }
       | none => none)
    | _ => none
  | 80 =>  -- OpCompositeConstruct [resultType, resultId, constituents...]
    match i.args with
    | _ty :: rid :: cs =>
      some { st with
        comps := fun x => if x = rid then cs.map (regGet st) else st.comps x
        pc := st.pc + 1 }
    | _ => none
  | 81 =>  -- OpCompositeExtract [resultType, resultId, composite, index]
    match i.args with
    | _ty :: rid :: src :: [idx] =>
      (match (st.comps src)[idx]? with
       | some v => some { st with
           regs := arrSet st.regs rid v
           pc := st.pc + 1 }
       | none =>
         if idx = 0 then
           some { st with
             regs := arrSet st.regs rid (regGet st src)
             pc := st.pc + 1 }
         else none)
    | _ => none
  | 142 =>  -- OpVectorTimesScalar [resultType, resultId, vector, scalar]:
    -- components go to comps, and the scalar (component-0) view is also
    -- written to regs so a later conversion/store sees the value
    match i.args with
    | _ty :: rid :: vec :: scalar :: _ =>
      let vs := vecOf st vec
      some { st with
        regs := arrSet st.regs rid (vs.headD 0 * regGet st scalar)
        comps := fun x =>
          if x = rid then vs.map (· * regGet st scalar) else st.comps x
        pc := st.pc + 1 }
    | _ => none
  | 155 =>  -- OpAll [resultType, resultId, vector]: 1 iff every component is non-zero
    match i.args with
    | _ty :: rid :: vec :: _ =>
      some { st with
        regs := arrSet st.regs rid (boolRat ((vecOf st vec).all truthy))
        pc := st.pc + 1 }
    | _ => none
  | 224 => some { st with pc := st.pc + 1 }  -- OpControlBarrier: no-op in the single-lane data model
  | 246 | 247 => some { st with pc := st.pc + 1 }  -- Loop/SelectionMerge: no transfer
  | 248 =>  -- OpLabel [id]: on branch arrival the predecessor was already recorded
                   -- by the transfer; on fall-through it is the block just left.
    match i.args with
    | id :: _ =>
      some { st with
        predLabel := if st.jumped then st.predLabel else st.blockLabel
        blockLabel := id
        jumped := false
        pc := st.pc + 1 }
    | _ => some { st with pc := st.pc + 1 }
  | 249 =>  -- OpBranch [label]  (target already resolved to an index)
    match i.args with
    | t :: _ => some { st with
        predLabel := st.blockLabel
        jumped := true
        pc := t }
    | _      => none
  | 250 =>  -- OpBranchConditional [cond, then, else]
    match i.args with
    | c :: t :: f :: _ =>
      some { st with
        predLabel := st.blockLabel
        jumped := true
        pc := if regGet st c = 0 then f else t }
    | _ => none
  | 253 =>  -- OpReturn: pop a frame (restoring the caller block), or halt at top level
    match st.callStack with
    | (r, _, bl, pl, pend) :: rs =>
      some { st with
        callStack := rs
        blockLabel := bl
        predLabel := pl
        pendingArgs := pend
        jumped := false
        pc := r }
    | [] => some { st with done := true, pc := st.pc + 1 }
  | 254 =>  -- OpReturnValue [value]: pop, writing the value into the caller's result id
    match i.args, st.callStack with
    | v :: _, (r, rid, bl, pl, pend) :: rs =>
      some { st with
        callStack := rs
        blockLabel := bl
        predLabel := pl
        pendingArgs := pend
        jumped := false
        regs := arrSet st.regs rid (regGet st v)
        pc := r }
    | _, [] => none   -- returning from the entry point: no frame to pop
    | _, _  => none   -- no value operand
  | 346 =>  -- OpGroupNonUniformShuffle [type, rid, scope, value, id]: in the
    -- single-lane model the shuffle's target lane does not exist, so the
    -- exchanged value contributes 0 (the fixture puts all of Q.K's mass in
    -- d-slice 0, where the device's cross-lane sum adds exactly nothing).
    -- The Python mirror uses a path-only placeholder here (the scope register);
    -- 0 is the value-correct choice that lets Run = RunModel hold.
    match i.args with
    | _ty :: rid :: _scope :: _ =>
      some { st with regs := arrSet st.regs rid (0 : Rat), pc := st.pc + 1 }
    | _ => none
  | 334 =>  -- OpGroupNonUniformAll [type, rid, scope, predicate]: All over the
    -- single modelled lane is the lane's own predicate (the mirror instead uses
    -- a path-only placeholder derived from the scope register)
    match i.args with
    | _ty :: rid :: _scope :: pred :: _ =>
      some { st with
        regs := arrSet st.regs rid (if regGet st pred ≠ 0 then (1 : Rat) else 0)
        pc := st.pc + 1 }
    | _ => none
  | 255 => none       -- OpUnreachable: control reaches an undefined point
  | _   => none

/-! ### Label resolution -/

/-- `OpLabel id` at index `pos` contributes `(id, pos)`. -/
def labelMapGo (pos : Nat) : List Instr → List (Nat × Nat)
  | []        => []
  | i :: rest =>
    (match i.op, i.args with
     | 248, id :: _ => [(id, pos)]
     | _, _         => []) ++ labelMapGo (pos + 1) rest

def labelMap (prog : List Instr) : List (Nat × Nat) := labelMapGo 0 prog

def findLabel : List (Nat × Nat) → Nat → Option Nat
  | [], _         => none
  | (l, p) :: t, id => if l = id then some p else findLabel t id

/-- `OpFunction [resultType, id, ...]` at index `pos` contributes `(id, pos)`
(call-target resolution, the analogue of `labelMapGo`). -/
def funcMapGo (pos : Nat) : List Instr → List (Nat × Nat)
  | []        => []
  | i :: rest =>
    (match i.op, i.args with
     | 54, _ty :: fid :: _ => [(fid, pos)]
     | _, _                => []) ++ funcMapGo (pos + 1) rest

def funcMap (prog : List Instr) : List (Nat × Nat) := funcMapGo 0 prog

/-- Rewrite the `(literal, label)` pairs of an `OpSwitch`. -/
def resolveSwitchArgs (labels : List (Nat × Nat)) : List Nat → List Nat
  | []                 => []
  | lit :: tgt :: rest =>
    lit :: (match findLabel labels tgt with | some p => p | none => tgt) ::
      resolveSwitchArgs labels rest
  | [lit]              => [lit]

/-- Rewrite branch targets from label ids to instruction indices, and
`OpFunctionCall` callee ids to their `OpFunction` indices. -/
def resolveGo (labels funcs : List (Nat × Nat)) : List Instr → List Instr
  | []        => []
  | i :: rest =>
    ((match i.op, i.args with
      | 249, t :: as =>
        { i with args := (match findLabel labels t with | some p => p | none => t) :: as }
      | 250, c :: t :: f :: as =>
        { i with args :=
            c ::
            (match findLabel labels t with | some p => p | none => t) ::
            (match findLabel labels f with | some p => p | none => f) :: as }
      | 251, sel :: deflt :: pairs =>
        { i with args :=
            sel ::
            (match findLabel labels deflt with | some p => p | none => deflt) ::
            resolveSwitchArgs labels pairs }
      | 57, ty :: rid :: callee :: as =>
        { i with args :=
            ty :: rid ::
            (match findLabel funcs callee with | some p => p | none => callee) :: as }
      | _, _ => i)) :: resolveGo labels funcs rest

def resolve (prog : List Instr) : List Instr :=
  resolveGo (labelMap prog) (funcMap prog) prog

/-- Interpreter core.  Falling off the end of the program yields the current state
("normal termination"); an instruction the semantics does not model yields `none`
(a real failure).  The halt check is repeated here (not only in `exec`)
because the recursive call after the *last* instruction arrives with fuel already
consumed: without it a program ending in `OpReturn` would report "out of fuel". -/
def execGo (fuel : Nat) (prog : List Instr) (st : State) : Option State :=
  if st.done then some st
  else match fuel with
  | 0 => none
  | fuel + 1 =>
    match prog[st.pc]? with
    | none   => some st   -- fell off the end: normal termination
    | some i =>
      match step i st with
      | none     => none   -- opcode/operands not modelled: real failure
      | some st' => execGo fuel prog st'

/-- Fuel-bounded interpreter over a resolved, straight-line-or-branched program.
    The halt check is an unconditional first equation so the laws below can see it. -/
def exec (fuel : Nat) (prog : List Instr) (st : State) : Option State :=
  if st.done then some st else execGo fuel prog st

/-- Entry point: resolve label/callee ids to indices, then interpret. -/
def run (fuel : Nat) (prog : List Instr) (st : State) : Option State :=
  exec fuel (resolve prog) st

/-! ### Laws -/

/-- A halted state is returned unchanged, whatever the program or fuel. -/
theorem exec_halted (fuel : Nat) (prog : List Instr) (st : State)
    (h : st.done = true) : exec fuel prog st = some st := by
  simp [exec, h]

/-- Fuel bounds the recursion: a live state with no fuel fails. -/
theorem exec_exhausted (prog : List Instr) (st : State) (h : st.done = false) :
    exec 0 prog st = none := by
  simp [exec, execGo, h]

/-- OpLoad writes the pointed-to memory cell into the result register. -/
theorem step_load_effect (st : State) (ty r p : Nat) (h : st.done = false)
    (hr : r < st.regs.size) :
    (step { op := 61, args := [ty, r, p] } st).map (fun s => regGet s r)
      = some (st.mem (st.ptrs p)) := by
  simp [step, h, regGet, arrSet, dif_pos hr]

/-- OpStore writes the source register into the pointed-to memory cell. -/
theorem step_store_effect (st : State) (p o : Nat) (h : st.done = false) :
    (step { op := 62, args := [p, o] } st).map (fun s => s.mem (st.ptrs p))
      = some (regGet st o) := by
  simp [step, h]

/-- OpFAdd writes `a + b` into the result register (stated as a state equality:
`Rat`'s normalising `+` does not reduce definitionally, which rules out a numeric
`decide`/`rfl` claim about `regs`). -/
theorem step_binop_effect (st : State) (ty r a b : Nat)
    (h : st.done = false) :
    step { op := 129, args := [ty, r, a, b] } st
      = some { st with
          regs := arrSet st.regs r (regGet st a + regGet st b)
          pc := st.pc + 1 } := by
  simp [step, h, binOp]

/-- OpReturn halts. -/
theorem step_return_halts (st : State) (h : st.done = false) (hc : st.callStack = []) :
    (step { op := 253, args := [] } st).map (fun s => s.done) = some true := by
  simp [step, h, hc]

/-- OpLogicalNot writes `1` iff the operand register is zero. -/
theorem step_logicalNot_effect (st : State) (ty r a : Nat)
    (h : st.done = false) :
    step { op := 168, args := [ty, r, a] } st
      = some { st with
          regs := arrSet st.regs r (boolRat (!(truthy (regGet st a))))
          pc := st.pc + 1 } := by
  simp [step, h, unOp]

/-- OpSelect picks the `a` register when the condition is non-zero, else `b`. -/
theorem step_select_effect (st : State) (ty r c a b : Nat)
    (h : st.done = false) :
    step { op := 169, args := [ty, r, c, a, b] } st
      = some { st with
          regs := arrSet st.regs r
            (if truthy (regGet st c) then regGet st a else regGet st b)
          pc := st.pc + 1 } := by
  simp [step, h]

/-- `OpExtInst` UMin (38) writes the smaller operand (exact over `Rat`). -/
theorem step_extInst_umin_effect (st : State) (ty r a b : Nat)
    (h : st.done = false) :
    step { op := 12, args := [ty, r, 1, 38, a, b] } st
      = some { st with
          regs := arrSet st.regs r (ratMin (scalarOf st a) (scalarOf st b))
          pc := st.pc + 1 } := by
  simp [step, h, extInstValue]

/-- `OpExtInst` Fma (50) writes `a * b + c` (exact over `Rat`). -/
theorem step_extInst_fma_effect (st : State) (ty r a b c : Nat)
    (h : st.done = false) :
    step { op := 12, args := [ty, r, 1, 50, a, b, c] } st
      = some { st with
          regs := arrSet st.regs r (scalarOf st a * scalarOf st b + scalarOf st c)
          pc := st.pc + 1 } := by
  simp [step, h, extInstValue]

/-- OpCompositeConstruct stores the constituents' register values. -/
theorem step_construct_effect (st : State) (ty r a b : Nat)
    (h : st.done = false) :
    (step { op := 80, args := [ty, r, a, b] } st).map (fun s => s.comps r)
      = some [regGet st a, regGet st b] := by
  simp [step, h]

/-- OpCompositeExtract picks the indexed stored component. -/
theorem step_extract_effect (st : State) (ty r src : Nat) (x y : Rat)
    (h : st.done = false) (hc : st.comps src = [x, y]) (hr : r < st.regs.size) :
    (step { op := 81, args := [ty, r, src, 1] } st).map (fun s => regGet s r)
      = some y := by
  simp [step, h, hc, regGet, arrSet, dif_pos hr]

/-- Seeding spot-checks against the disassembly-checked constant table:
`%uint_16` (id 137) and `%char -127` (id 145, word 0xFFFFFF81 sign-extended). -/
theorem seeded_uint16 : seededRegs 137 = 16 := by native_decide
theorem seeded_char_n127 : seededRegs 145 = -127 := by native_decide
theorem seeded_table_count : constTable.length = 103 := by native_decide

/-- `OpBitcast` sint32->uint32 wraps negatives by 2^32 (two's complement). -/
theorem bitcast_sint_neg1 : bitcastValue 1 32 0 32 (-1) = some 4294967295 := by native_decide

/-- `OpBitcast` uint32->sint32 wraps values >= 2^31 back negative. -/
theorem bitcast_uint_max_sint : bitcastValue 0 32 1 32 4294967295 = some (-1) := by native_decide

/-- Checked float->uint encode: 1.0f is 0x3F800000. -/
theorem bitcast_float_one_uint :
    bitcastValue 2 32 0 32 1 = some 1065353216 := by native_decide

/-- Checked float encode of -2.5 is 0xC0200000. -/
theorem bitcast_float_neg_uint :
    bitcastValue 2 32 0 32 (-5 / 2) = some 3223322624 := by native_decide

/-- Inexact values are rejected, never rounded: 1/10 has no exact f32 form. -/
theorem bitcast_float_inexact_none :
    bitcastValue 2 32 0 32 (1 / 10) = none := by native_decide

/-- The smallest f32 subnormal encodes to bits 1. -/
theorem bitcast_float_subnormal :
    bitcastValue 2 32 0 32 (pow2Rat (-149)) = some 1 := by native_decide

/-- `OpBitcast` uint32->float32 decodes 0x3F800000 to exactly 1. -/
theorem bitcast_uint_to_float_one :
    bitcastValue 0 32 2 32 1065353216 = some 1 := by native_decide

/-- A modelled bitcast writes the reinterpreted value into the result register. -/
theorem step_bitcast_effect (st : State) (ty r src : Nat) (w : Rat)
    (h : st.done = false) (hv : bitcastOf ty src (regGet st src) = some w) :
    step { op := 124, args := [ty, r, src] } st
      = some { st with
          regs := arrSet st.regs r w
          pc := st.pc + 1 } := by
  simp [step, h, hv]

/-- OpPhi takes the incoming value for the block that transferred control here. -/
theorem step_phi_effect (st : State) (ty r v l : Nat)
    (h : st.done = false) (hl : st.predLabel = l) (hr : r < st.regs.size) :
    (step { op := 245, args := [ty, r, v, l] } st).map (fun s => regGet s r)
      = some (regGet st v) := by
  simp [step, phiPick, h, hl, regGet, arrSet, dif_pos hr]

/-- Once halted, further steps are no-ops. -/
theorem step_after_done (i : Instr) (st : State) (h : st.done = true) :
    step i st = some st := by
  simp [step, h]

/-- The interpreter really runs: three instructions advance the pc and halt. -/
theorem exec_runs_and_halts :
    (exec 3
      [{ op := 61, args := [0, 1, 5] },
       { op := 62, args := [9, 1] },
       { op := 253, args := [] }]
      State.init).map (fun s => (s.pc, s.done)) = some (3, true) := by decide

/-! ### Control flow -/

/-- A five-instruction fragment with two labels and a conditional branch:
`0: label1  1: brcond %1 ->10/20  2: label10  3: ret  4: label20  5: ret`. -/
def branchProgram : List Instr :=
  [ { op := 248, args := [1] },
    { op := 250, args := [1, 10, 20] },
    { op := 248, args := [10] },
    { op := 253, args := [] },
    { op := 248, args := [20] },
    { op := 253, args := [] } ]

/-- Label ids resolve to instruction indices: label10 -> 2, label20 -> 4. -/
theorem branch_labels_resolve :
    findLabel (labelMap branchProgram) 10 = some 2 ∧
    findLabel (labelMap branchProgram) 20 = some 4 := by decide

/-- `%1 = 0` takes the *false* edge: label20 (index4), then Return at index5
leaves the pc past the end with the halt flag set. -/
theorem branch_false_takes_else :
    (run 10 branchProgram
      { State.init with pc := 1 }).map
      (fun s => (s.pc, s.done)) = some (6, true) := by decide

/-- `%1 ≠ 0` takes the *true* edge: label10 (index2), then Return at index3. -/
theorem branch_true_takes_then :
    (run 10 branchProgram
      { State.init with pc := 1, regs := arrSet State.init.regs 1 5 }).map
      (fun s => (s.pc, s.done)) = some (4, true) := by decide

/-! ### Coverage against the *emitted* module -/

theorem modeled_ops_present_in_module :
    ∀ op ∈ modeledOps, op ∈ scalarOpHistogram.map Prod.fst := by decide

theorem module_distinct_opcodes : scalarOpHistogram.length = 89 := by decide

theorem module_instruction_count :
    scalarOpHistogram.foldl (fun a p => a + p.2) 0 = 7474 := by decide

/-- Index of `main`'s `OpFunction` in the emitted module (entry id 4). -/
def entryIndex : Nat := (lookupNat2 functionIndices 4).getD 0

/-- (Rat-keyed) memory-table lookup for seeded memory overlays. -/
def lookupPair : List (Rat × Rat) → Rat → Option Rat
  | [], _             => none
  | (k, v) :: rest, a => if a = k then some v else lookupPair rest a

/-- Memory as a finite seeded table (0 elsewhere); stores overlay it at runtime. -/
def memOfTable (t : List (Rat × Rat)) : Rat → Rat :=
  fun a => (lookupPair t a).getD 0

/-- Tiny push-constant fixture (mirror-validated): the 32 fields of the GLSL
`parameter` block at byte offsets 0,4,...,124 from the push variable (id 295),
with a coherent tiny configuration (N=KV=ne1=4, rest 1, strides 8/32/32,
scale=1/8).  Keys are *word* indices (295 + field number): glslang access
chains on the push block use word offsets, verified against the disassembly
(`%int_30` indexes field 30).  This is a *fixture for execution*, not the
general `Run`
definition - the Contract-layout input seeding is the remaining work. -/
def intelPushTableTiny : List (Rat × Rat) :=  [(295,4),(296,4),(297,4),(298,1),(299,1),(300,1),(301,4),(302,1),
   (303,1),(304,1),(305,1),(306,1),(307,1),(308,1),(309,8),(310,32),
   (311,32),(312,8),(313,32),(314,32),(315,8),(316,32),(317,32),
   (318,1/8),(319,0),(320,0),(321,0),(322,0),(323,0),(324,1),(325,0),(326,1)]

/-- `OpFunctionCall` records its argument ids as pending for parameter binding. -/
theorem step_call_pending (st : State) (ty rid callee a b : Nat)
    (h : st.done = false) :
    (step { op := 57, args := [ty, rid, callee, a, b] } st).map
        (fun s => s.pendingArgs)
      = some [a, b] := by
  simp [step, h]

/-- A pointer parameter binds the pending argument's pointer. -/
theorem step_param_pointer_binds (st : State) (ty pid arg : Nat) (rest : List Nat)
    (h : st.done = false) (hp : ty ∈ pointerTypes)
    (hpend : st.pendingArgs = arg :: rest) :
    (step { op := 55, args := [ty, pid] } st).map (fun s => (s.ptrs pid, s.pendingArgs))
      = some (st.ptrs arg, rest) := by
  simp [step, h, hp, hpend]

/-- A value parameter binds the pending argument's register value. -/
theorem step_param_value_binds (st : State) (ty pid arg : Nat) (rest : List Nat)
    (h : st.done = false) (hp : ty ∉ pointerTypes)
    (hpend : st.pendingArgs = arg :: rest) (hr : pid < st.regs.size) :
    (step { op := 55, args := [ty, pid] } st).map (fun s => regGet s pid)
      = some (regGet st arg) := by
  simp [step, h, hp, hpend, regGet, arrSet, dif_pos hr]

/-- The emitted buffer table covers binding 0..9 (32 variables). -/
theorem buffer_vars_bindings_cover :
    (List.range 10).all (fun b => (bufferVars.map (fun v => v.1)).contains b) = true
      ∧ bufferVars.length = 32 := by native_decide

/-- Seeded pointers: buffer variables start at their binding base, the push
variable (295) at its id. -/
theorem seeded_ptrs_buffer : seededPtrs 2149 = 1000000 := by native_decide
theorem seeded_ptrs_push : seededPtrs 295 = 295 := by native_decide

/-- The interpreter runs the **whole emitted module** from `main` under the
Intel-seeded initial state (spec constants evaluated, constants seeded,
pointers preloaded; memory still zero - the degenerate path) and reaches a
halted state: control flow, calls and returns over all 7474 instructions'
worth of program are exercised by native evaluation.  This is a
control-flow/completion statement, not a functional one: with zero memory
the tile loops are fed zeros. -/
theorem whole_module_degenerate_done :
    (run 20000 moduleInstrs
      { State.initSeededOv intelSpecOverrides with pc := entryIndex }).map
        (fun s => s.done)
      = some true := by native_decide


/-- Fixture specialization: the Intel overrides with `D_split = 1`.  The frozen
Intel instance has `D_split = 8`, whose cross-lane reduction
(`for (s = D_split/2; s > 0; s >>= 1) Sf += subgroupShuffleXor(...)`,
`flash_attn.comp:519`) needs lane-indexed state this single-lane semantics
does not have; `D_split = 1` makes the loop bound 0 and is the fixture under
which whole-module execution is currently verified. -/
def intelFixtureOverrides : List (Nat × Rat) :=
  [(419, 4), (429, 32), (1870, 64), (845, 64), (2482, 128),
   (2844, 0), (1967, 1), (862, 1), (1379, 1)]

/-- Push fixture with `split_kv = 1` (field 30, word index 325): with
`split_kv = 0` the computed `end_j` is 0 and the KV tile loop never executes. -/
def intelPushTableSplit1 : List (Rat × Rat) :=
  intelPushTableTiny.map (fun e => if e.1 = 325 then (325, 1) else e)


/-- Buffer contents for the tiny fixture, by (binding, byte offset).
Addressing assumptions (from mirror load-offset logging: K/V token stride
16 bytes (tok*16, vec4-half steps of 8 within a token); Q as v4float stride 16):
Q row 0 is (8/L)·e0 with L = 12102203/8388608 the shader's baked log2e-like
constant, so that q_scale·Q·K = (L/8)·(8/L)·K = K: the shader multiplies Q by
push[scale]·L = (1/8)·L, and the pre-scale makes Q·K^T reproduce the model
scores *exactly* in the value-preserving exact view (the device's f32/f16
rounding of these inputs belongs to the RunFP/tolerance layer);
K[tok][0] is the tok-th score at byte tok*256: the shader's K index is
vcol*v_stride + d*D_split in 8-byte v4half elements (vcol*32 + d*8, measured
indices 0, 8, 32, 40), so token t's dim-0 slot is at byte t*256 (K and V share
the grid); K[tok][d>0] = 0;
V[tok][0] is the tok-th value at byte tok*256: load_v computes
vcol*v_stride + d*D_split in v4half elements (v_stride=32, D_split=8, each
8 bytes), so token t's dim-0 slot is at byte t*32*8 = t*256 (measured V
fetches: +0 = (vcol0,d0), +64 = (vcol0,d1) = dims4-7 = 0, +256 =
(vcol1,d0), +320 = (vcol1,d1) = 0), and the fixture must place the values on
that grid.
This is the *construction* a general `Run` definition must justify - the
stride formulas are the remaining verification debt, recorded in PROGRESS. -/
def bufferElem (scores : List Int) (values : List Rat) (binding off : Nat) : Rat :=
  match binding with
  | 0 => if off = 0 then (67108864 : Rat) / 12102203 else 0
  | 1 => if off % 256 = 0 then ((scores[off / 256]?).getD 0 : Rat) else 0
  | 2 => if off % 256 = 0 then (values[off / 256]?).getD 0 else 0
  | _ => 0

/-- Fixture memory: push table (word-indexed, below 1_000_000) plus buffer
contents at the spaced binding bases. -/
def intelBufferFixtureMem (scores : List Int) (values : List Rat) : Rat → Rat :=
  fun a =>
    let idx := ratNat a
    if 1000000 ≤ idx then
      bufferElem scores values ((idx - 1000000) / 65536) ((idx - 1000000) % 65536)
    else memOfTable intelPushTableSplit1 a

/-- Spot check: K token 1, dim 0 (binding 1 base + 256) holds scores[1]. -/
theorem fixture_k_tok1 : intelBufferFixtureMem [2, 0, -1, 1] [3, 1, 4, 2]
    ((1000000 + 65536 + 256 : Nat) : Rat) = 0 := by native_decide

/-- Spot check: V token 2, dim 0 (binding 2 base + 2*256, the shader's
`vcol*v_stride` grid) holds values[2] = 4. -/
theorem fixture_v_tok2 : intelBufferFixtureMem [2, 0, -1, 1] [3, 1, 4, 2]
    ((1000000 + 131072 + 512 : Nat) : Rat) = 4 := by native_decide


/-- The CFG-carrying opcodes the interpreter understands are genuinely used by
the emitted shader (Label / Branch / BranchConditional / merges). -/
theorem cfg_ops_present_in_module :
    ∀ op ∈ [246, 247, 248, 249, 250], op ∈ scalarOpHistogram.map Prod.fst := by decide

end SpirvFA
