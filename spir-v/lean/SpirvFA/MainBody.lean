/-
The emitted `main` function body, decoded and executed.

`EmittedWords.mainFunctionRecords` holds the raw words of `OpFunction .. OpFunctionEnd`
for the entry point named by `OpEntryPoint`; this module decodes them with the
`SpirvParse` decoder, states the framing facts, and runs the `Semantics` interpreter
over the part of the body it can model.

Measured facts about this body (from `spir-v/gen_emitted_words.py` and re-checked
below by `decide`): 3986 instructions, entry id 4, 51 distinct opcodes, of which
the semantics models 49 covering 3980 instructions (only the subgroup collectives
remain).  The first *branch* sits at index 275, so the executed prefix needs no
label resolution.  Whole-module execution from the seeded initial state is in
`Semantics.whole_module_degenerate_done`.
-/
import SpirvFA.SpirvParse
import SpirvFA.Semantics

namespace SpirvFA

-- decoding + reducing a ~4000-instruction body needs a deep recursion limit
set_option maxRecDepth 4000000
set_option maxHeartbeats 4000000

/-- The decoded `main` body. -/
def mainBody : List Instr := decoded mainFunctionRecords

/-! ### Framing -/

/-- The body starts with `OpFunction` for entry id 4
(`[resultType, resultId=4, functionControl, functionType]`). -/
theorem main_head_is_function :
    mainBody.head? = some { op := 54, args := [2, 4, 0, 3] } := by decide

/-- ... and ends with `OpFunctionEnd`. -/
theorem main_tail_is_function_end :
    mainBody.reverse.head? = some { op := 56, args := [] } := by decide

theorem main_length : mainBody.length = 3986 := by decide

/-! ### Opcode coverage -/

/-- Bit-mask of the opcodes present: one shift-or per instruction, so it stays
linear in the body length.  (The obvious `eraseDups` is quadratic and made Lean
OOM on this ~4000-instruction body.) -/
def opMask : List Instr → Nat
  | []        => 0
  | i :: rest => (opMask rest) ||| (1 <<< i.op)

/-- Set-bit count (core Lean 4.34 has no `Nat.popCount`).  Recursion is on the
*fuel* so the function is structurally recursive and therefore reduces under
`decide`; recursing on `n / 2` is not structurally decreasing and gets stuck. -/
def popCountGo (fuel n : Nat) : Nat :=
  match fuel with
  | 0       => 0
  | fuel + 1 => (n % 2) + popCountGo fuel (n / 2)

def popCount (n : Nat) : Nat := popCountGo 1024 n

/-- The body uses exactly this set of opcodes (a bit-mask *is* a set). -/
theorem main_opmask : opMask mainBody = 143378659510975997666466266010050290605848657718470002131564000885293388140402619841074472809506183057408 := by decide

/-- ... of which the semantics covers exactly this subset. -/
theorem main_opmask_modeled :
    opMask (mainBody.filter (fun i => modeledOps.contains i.op)) = 143378659510975997666466266010050290605848657718470002131564000885293388140402619841074472809506183057408 := by decide

/-- 51 distinct opcodes in the body. -/
theorem main_distinct_opcodes : popCount (opMask mainBody) = 51 := by decide

/-- ... of which 51 are modelled - the whole body (2026-12-23: the last two,
OpGroupNonUniformShuffle/All, joined `modeledOps` with mirror-faithful
single-lane placeholders). -/
theorem main_modeled_opcodes :
    popCount (opMask (mainBody.filter (fun i => modeledOps.contains i.op))) = 51 := by decide

/-- ... covering all 3986 instructions. -/
theorem main_modeled_instructions :
    (mainBody.filter (fun i => modeledOps.contains i.op)).length = 3986 := by decide

/-! ### The modelled prefix and the first call -/

/-- The first 272 instructions are all modelled ... -/
theorem main_prefix_modelled :
    (mainBody.take 272).all (fun i => modeledOps.contains i.op) = true := by decide

/-- ... and instruction 272 is an `OpFunctionCall` — the point where straight-line
execution in `main` ends and control transfers to a callee (calls are modelled,
so the interpreter continues *inside* the callee rather than stopping here). -/
theorem main_stops_at_call :
    (mainBody[272]?).map (·.op) = some 57 := by decide

/-- No transfer of control (`OpBranch`, `OpBranchConditional`, `OpSwitch`) occurs
before that, so the executed prefix needs no label resolution. -/
theorem main_prefix_branch_free :
    (mainBody.take 272).all (fun i => !(i.op = 249 || i.op = 250 || i.op = 251)) = true := by decide

/-! ### Executing it -/

/-- The prefix of the emitted `main` that the interpreter is run over. -/
def mainPrefix (n : Nat) : List Instr := mainBody.take n

/-- The interpreter executes the first 10 instructions of the *real* emitted
`main` body from the initial state and stays live.  The run is stated at 10 rather
than the full 272-instruction modelled prefix; coverage of the whole 272 is
`main_prefix_modelled` above, and `main_stops_at_call` says exactly where it
would stop.

Proof via `native_decide`: kernel `decide` over `exec` is *exponential* in the
number of steps (measured on this host: 6 steps ≈ 1 s, 8 steps ≈ 1 s,
9 steps ≈ 8 s, 10 steps > 30 s → SIGKILL at 28 GB RSS), so the kernel-reduction
route is unusable here.  `native_decide` compiles the same closed proposition
and evaluates it natively (whole module: 23 s).  Trust note: like every
`native_decide`, it relies on the Lean compiler backend rather than on kernel
reduction — the same class of trust already recorded for the byte-slicing
generator in `gen_emitted_words.py`. -/
theorem main_exec_prefix :
    (exec 11 (mainPrefix 10) State.init).map (fun s => (s.pc, s.done))
      = some (10, false) := by native_decide

end SpirvFA
