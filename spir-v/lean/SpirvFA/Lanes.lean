/-
Lane-parallel (SIMT) semantics for the subgroup collectives.

Why this module exists: the single-lane semantics in `Semantics.lean` cannot
execute the D_split reduction of `flash_attn.comp:519`

    for (uint s = D_split / 2; s > 0; s >>= 1)
        Sf[r][c] += subgroupShuffleXor(Sf[r][c], s);

the loop bound `D_split/2` is 0 exactly when `D_split = 1`, and for any
non-empty tile loop `cols_per_thread = Bc / (WorkGroupSize / D_split /
row_split) > 0` forces `D_split >= 4`, hence `s >= 2`, hence a *cross-lane*
value.  Measured facts that lead here (see PROGRESS.md): with `D_split = 1`
the tile loop never executes; with `D_split >= 2` the interpreter stops at the
first `OpGroupNonUniformShuffleXor`.  So lane-indexed state is mandatory for
`emittedImplementsModel`, not optional.

This module adds the *mechanism*:
  * `LState` - one machine state per lane (per-lane registers/pointers;
    workgroup memory sharing across lanes is NOT modelled yet - recorded as
    an open item),
  * `stepLanes` - one instruction stepped on every lane in lockstep;
    `OpGroupNonUniformShuffleXor` (346) reads the sibling lane
    `lane XOR mask`, `OpGroupNonUniformAll` (334) quantifies over all lanes,
    every other opcode delegates to the single-lane `step`,
  * `execLanes` - fuel-bounded lockstep interpreter (uniform control flow:
    the head lane's pc drives the whole warp; divergence is not modelled),
  * `execStraight` - straight-line lane program runner (for fixtures).

Proved here: the shuffle exchanges values across lanes, and two stages of the
reduction pattern (`shuffle` then `fadd`, the exact instruction pair the
shader emits) sum each 4-lane group - the D_split = 4 instance of the
reduction that blocks the single-lane model.
-/
import SpirvFA.Semantics

namespace SpirvFA

/-- One state per lane; lanes execute the same instruction stream (SIMT). -/
abbrev LState := List State

universe u v

/-- `mapM` over `Option` (core Lean has no `List.mapM` for `Option` in scope here).
    Explicit binders and universes: the package sets `autoImplicit = false`. -/
def mapOption {α : Type u} {β : Type v} (f : α → Option β) : List α → Option (List β)
  | []       => some []
  | x :: xs  =>
    match f x with
    | some y  => (mapOption f xs).map (fun ys => y :: ys)
    | none    => none

/-- Build lane states: lane `i` gets register `rid := vs[i]`, all other
registers zero (the reduction inputs). -/
def lanesOf (rid : Nat) (vs : List Rat) : LState :=
  vs.map fun v => { State.init with regs := arrSet State.init.regs rid v }

/-- As `lanesOf`, additionally seeding the mask register `maskRid := mask`
(the loop variable `s`, uniform across lanes). -/
def lanesOfMask (rid maskRid : Nat) (mask : Rat) (vs : List Rat) : LState :=
  vs.map fun v =>
    { State.init with regs := arrSet (arrSet State.init.regs rid v) maskRid mask }

/-- Step one instruction on every lane, resolving cross-lane ops over `ss`.
  * `346` (`OpGroupNonUniformShuffleXor` `[ty, rid, scope, value, mask]`):
    lane `l` gets register `value` of lane `l XOR mask` (mask read from the
    head lane - it is uniform in the emitted shader).
  * `334` (`OpGroupNonUniformAll` `[ty, rid, scope, value]`): lane `l` gets
    1 iff every lane's `value` register is non-zero.
  * everything else: the single-lane `step`, run per lane. -/
def stepLanes (i : Instr) (ss : LState) : Option LState :=
  match i.op with
  | 346 =>
    match i.args, ss with
    | _ty :: rid :: _scope :: val :: mask :: _, lane0 :: _ =>
      let m := ratNat (regGet lane0 mask)
      mapOption
        (fun p =>
          match ss[Nat.xor p.2 m]? with
          | some src => some { p.1 with
              regs := arrSet p.1.regs rid (regGet src val)
              pc := p.1.pc + 1 }
          | none     => none)
        (ss.zipIdx)
    | _, _ => none
  | 334 =>
    match i.args, ss with
    | _ty :: rid :: _scope :: val :: _, _ :: _ =>
      let all := ss.all fun st => truthy (regGet st val)
      some (ss.map fun st =>
        { st with regs := arrSet st.regs rid (boolRat all), pc := st.pc + 1 })
    | _, _ => none
  | _ => mapOption (step i) ss

/-- Lockstep lane step at the head lane's pc: uniform control flow (the head
lane's pc drives every lane; divergence is not modelled). -/
def stepLanesAt (prog : List Instr) (ss : LState) : Option LState :=
  match ss with
  | []      => none
  | lane::_ =>
    match prog[lane.pc]? with
    | none   => some ss                    -- fell off the end: halt
    | some i => stepLanes i ss

/-- Fuel-bounded lockstep interpreter.  Halts when *every* lane is done (or
the pc falls off the program end). -/
def execLanesGo (fuel : Nat) (prog : List Instr) (ss : LState) : Option LState :=
  match fuel with
  | 0      => none
  | fuel+1 =>
    if ss.all (fun st => st.done) then some ss
    else match stepLanesAt prog ss with
      | none   => none
      | some ss' => execLanesGo fuel prog ss'

def execLanes (fuel : Nat) (prog : List Instr) (ss : LState) : Option LState :=
  if ss.all (fun st => st.done) then some ss else execLanesGo fuel prog ss

/-- Straight-line lane program: step the whole list once per lane-state,
no pc control flow (fixtures and reduction patterns). -/
def execStraight : Nat → List Instr → LState → Option LState
  | _,     [],     ss => some ss          -- program exhausted: done (check before fuel)
  | 0,     _,      _ss => none            -- fuel exhausted mid-program: failure
  | n+1,   i :: is, ss =>
    match stepLanes i ss with
    | some ss' => execStraight n is ss'
    | none     => none

/-! ### The shuffle and the D_split reduction -/

/-- The exact two-instruction stage the shader emits for one reduction step:
`%tmp = OpGroupNonUniformShuffleXor %val %mask` then `OpFAdd %val %val %tmp`
(`Sf[r][c] += subgroupShuffleXor(Sf[r][c], s)`). -/
def reduceStage (valRid tmpRid maskRid : Nat) : List Instr :=
  [ { op := 346, args := [6, tmpRid, 3, valRid, maskRid] },
    { op := 129, args := [6, valRid, valRid, tmpRid] } ]

/-- The shuffle alone exchanges values: lanes [1,2,4,8] with mask 1 become
[2,1,8,4] (lane `l` reads lane `l XOR 1`). -/
theorem shuffle_xor_exchanges :
    (stepLanes { op := 346, args := [6, 9, 3, 7, 8] }
      (lanesOfMask 7 8 1 [1, 2, 4, 8])).map
        (fun ss => ss.map (fun st => regGet st 9))
      = some [2, 1, 8, 4] := by native_decide

/-- Two stages of the reduction (mask 2 then mask 1) sum each 4-lane group:
[1,2,4,8] -> [5,10,5,10] -> [15,15,15,15].  This is the D_split = 4 instance
of the reduction that blocks the single-lane model. -/
theorem dsplit4_reduction_sums_groups :
    (do
      let s1 ← execStraight 2 (reduceStage 7 10 8) (lanesOfMask 7 8 2 [1, 2, 4, 8])
      let s2 ← execStraight 2 (reduceStage 7 11 9)
        (s1.map fun st => { st with regs := arrSet st.regs 9 1 })
      some (s2.map fun st => regGet st 7))
      = some [15, 15, 15, 15] := by native_decide

/-- Same reduction driven by `execLanes` (lockstep interpreter, both stages in
one straight-line program, terminated by `OpReturn` so every lane halts). -/
theorem dsplit4_reduction_execLanes :
    (execLanes 8
      (reduceStage 7 10 8 ++ reduceStage 7 11 9 ++ [{ op := 253, args := [] }])
      ((lanesOfMask 7 8 2 [1, 2, 4, 8]).map
        fun st => { st with regs := arrSet st.regs 9 1 })).map
        (fun ss => ss.map (fun st => regGet st 7))
      = some [15, 15, 15, 15] := by native_decide

/-- `OpGroupNonUniformAll`: with lanes holding [1,0,1,1] the result is 0. -/
theorem group_all_detects_zero :
    (stepLanes { op := 334, args := [2, 9, 3, 7] }
      (lanesOf 7 [1, 0, 1, 1])).map
        (fun ss => ss.map (fun st => regGet st 9))
      = some [0, 0, 0, 0] := by native_decide

/-- ... and with all lanes non-zero the result is 1. -/
theorem group_all_true :
    (stepLanes { op := 334, args := [2, 9, 3, 7] }
      (lanesOf 7 [1, 2, 3, 4])).map
        (fun ss => ss.map (fun st => regGet st 9))
      = some [1, 1, 1, 1] := by native_decide

/-- Lane count must be a power of two for `XOR` siblings to stay in range:
4 lanes, mask 2 stays inside (proved by the reduction theorems above); here
the guard is explicit - an out-of-range sibling makes `stepLanes` fail with
`none` rather than reading the wrong lane. -/
theorem shuffle_mask_out_of_range_fails :
    (stepLanes { op := 346, args := [6, 9, 3, 7, 8] }
      (lanesOfMask 7 8 4 [1, 2, 4, 8])) = none := by native_decide

/-! ### Whole emitted shader, 8 lanes, real Intel specialization -/

/-- Push fixture at `KV = ne1 = n_kv_cache = 64` (words 296/297/301) on top of
the mirror-validated tiny config: with `KV = 4` the tile loop runs zero
iterations; `KV = 64` gives one+ `Bc = 32` tile. -/
def intelPushTableKV64 : List (Rat × Rat) :=
  intelPushTableSplit1.map fun e =>
    if e.1 = 296 then (296, 64)
    else if e.1 = 297 then (297, 64)
    else if e.1 = 301 then (301, 64)
    else e

/-- Buffer fixture (stride-16 addressing) composed with the KV64 push table. -/
def intelBufferFixtureMemKV64 (scores : List Int) (values : List Rat) : Rat → Rat :=
  fun a =>
    let idx := ratNat a
    if 1000000 ≤ idx then
      bufferElem scores values ((idx - 1000000) / 65536) ((idx - 1000000) % 65536)
    else memOfTable intelPushTableKV64 a


end SpirvFA
