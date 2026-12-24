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


/-! ### Termination of the D_split reduction loop (flash_attn.comp:517-520) -/

/-- Each `s >>= 1` step strictly decreases a positive counter, so the shader's
reduction loop `for (s = D_split / 2; s > 0; s >>= 1)` always terminates. -/
theorem dsplit_shift_decreases (s : Nat) (hs : 0 < s) : s / 2 < s := by omega

/-- Iteration count of that loop, defined by well-founded recursion - the
definition *is* the termination proof (each recursive call is `s/2 < s+1`). -/
def shiftIters : Nat → Nat
  | 0 => 0
  | s + 1 => 1 + shiftIters ((s + 1) / 2)
termination_by s => s
decreasing_by omega

/-- For the frozen FA_SCALAR instances (`D_split = 8`, both GPUs) the loop
runs s = 4, 2, 1 and stops: exactly 3 iterations. -/
theorem dsplit8_iterations : shiftIters 4 = 3 := by native_decide

/-! ### The reduction as a butterfly over lanes -/

/-- One reduction stage at the semantic level: lane `l` receives
`v l + v (l xor mask)` - exactly what the `reduceStage` shuffle+fadd pair
computes (`stepLanes` opcode 346 then 129; cf. `shuffle_xor_exchanges`). -/
def butterfly : List Nat → (Nat → Rat) → Nat → Rat
  | [], v => v
  | m :: ms, v => butterfly ms (fun l => v l + v (Nat.xor l m))

/-- `D_split = 8` - the frozen FA_SCALAR value on both GPUs - reduced by the
shader's exact mask sequence (4, 2, 1): every lane ends with the total sum.
This is the 8-lane generalisation of `dsplit4_reduction_*` and the concrete
cross-lane functional-equivalence statement for the scalar path's reduction. -/
theorem butterfly8_sums_all :
    ∀ l < 8,
      butterfly [4, 2, 1]
        (fun i => [1, 2, 4, 8, 16, 32, 64, 128].getD i 0) l = 255 := by
  native_decide

/-- Same reduction through the real instruction stream (`execLanes`): three
`reduceStage` pairs (masks 4, 2, 1) over 8 lanes seeded [1,2,...,128] - the
D_split = 8 instance of the exact instruction pattern the emitted shader
executes. -/
theorem dsplit8_reduction_execLanes :
    (execLanes 16
      (reduceStage 7 10 8 ++
       reduceStage 7 11 9 ++
       reduceStage 7 12 13 ++
       [{ op := 253, args := [] }])
      (((lanesOfMask 7 8 4 [1, 2, 4, 8, 16, 32, 64, 128]).map
        fun st => { st with regs := arrSet st.regs 9 2 }).map
        fun st => { st with regs := arrSet st.regs 13 1 })).map
        (fun ss => ss.map (fun st => regGet st 7))
      = some [255, 255, 255, 255, 255, 255, 255, 255] := by native_decide

/-! ### Workgroup shared memory and barrier ordering

The scalar path's two cross-lane mechanisms are (a) the shuffleXor reduction
(proved above) and (b) shared-memory staging (`fa_kv_rows_load`,
`k_block_to_shmem`) where lanes store to shared memory and read it back after
a barrier.  This section adds the mechanism for (b): a shared address space
with *pending* per-lane write queues drained by `OpControlBarrier` - so
"writes before the barrier are visible after it" is a theorem, not an
assumption.  Wiring `WGMem` into `stepLanes` (shared-class `OpVariable`
handling in `Semantics.step`) remains open - recorded in PROGRESS.md.
-/

/-- A workgroup's shared state: the shared address space plus each lane's
pending shared writes since the last barrier. -/
structure WGMem where
  shared : Nat → Rat
  pending : List (List (Nat × Rat))

/-- Lane `li` issues a shared store: queued, **not yet visible**. -/
def wgStore (li : Nat) (a : Nat) (v : Rat) (wg : WGMem) : WGMem :=
  { wg with pending := wg.pending.set li ((a, v) :: wg.pending.getD li []) }

/-- Merge one lane's queue into shared memory (later entries overwrite
earlier ones per address). -/
def wgMerge (sh : Nat → Rat) (q : List (Nat × Rat)) : Nat → Rat :=
  q.foldl (fun sh' p => fun a => if a = p.1 then p.2 else sh' a) sh

/-- `OpControlBarrier` (opcode 247): drain every lane's pending writes into
shared memory, in lane order, and clear the queues. -/
def wgBarrier (wg : WGMem) : WGMem :=
  { wg with shared := wg.pending.foldl wgMerge wg.shared,
            pending := List.replicate wg.pending.length [] }

/-- A queued write is not yet visible: `store` and `visibility` are distinct
until the barrier. -/
theorem wgStore_not_yet_visible :
    (wgStore 0 17 42 { shared := fun _ => 0, pending := [[], []] }).shared 17
      = 0 := by native_decide

/-- The barrier makes every queued write visible at its address. -/
theorem wgBarrier_makes_visible :
    (wgBarrier (wgStore 0 17 42
      { shared := fun _ => 0, pending := [[], []] })).shared 17 = 42 := by
  native_decide

/-- The barrier drains all lanes' queues (nothing is lost, nothing is
pending twice). -/
theorem wgBarrier_clears_pending :
    (wgBarrier (wgStore 1 7 8
      { shared := fun _ => 0, pending := [[], []] })).pending = [[], []] := by
  rfl

/-- The barrier is a no-op on memory that had no writes. -/
theorem wgBarrier_preserves_shared :
    (wgBarrier { shared := fun _ => 3, pending := [[], []] }).shared 99 = 3 := by
  native_decide

/-- The staging fill (`fa_kv_rows_load` shape): lane `i` writes `vals[i]` to
shared address `i`.  Built by explicit recursion so the read-back theorem
below can induct over it. -/
def stageFillGo : List Rat → Nat → List (List (Nat × Rat))
  | [], _ => []
  | v :: rest, i => [(i, v)] :: stageFillGo rest (i + 1)

def stageFill (vals : List Rat) : WGMem :=
  { shared := fun _ => 0, pending := stageFillGo vals 0 }

/-- Evaluating the merged queues: inside the filled range you read the value
the owning lane stored; outside you read the pre-barrier memory. -/
theorem stageFillGo_reads :
    ∀ (vals : List Rat) (o j : Nat) (sh : Nat → Rat),
      (List.foldl wgMerge sh (stageFillGo vals o)) j =
        (if o ≤ j ∧ j < o + vals.length then vals.getD (j - o) 0 else sh j) := by
  intro vals
  induction vals with
  | nil =>
    intro o j sh
    simp only [stageFillGo, List.foldl_nil, List.length_nil]
    rw [if_neg (by omega)]
  | cons v rest ih =>
    intro o j sh
    simp only [stageFillGo, List.foldl_cons, List.length_cons]
    rw [ih]
    by_cases h1 : o ≤ j
    · by_cases h2 : j < o + (rest.length + 1)
      · by_cases h3 : o + 1 ≤ j
        · have h2L : j < o + 1 + rest.length := by omega
          rw [if_pos ⟨h3, h2L⟩, if_pos ⟨h1, h2⟩]
          have h4 : j - (o + 1) = (j - o) - 1 := by omega
          have h5 : j - o = (j - o - 1) + 1 := by omega
          rw [h5, List.getD_cons_succ, h4]
        · have heq : j = o := by omega
          subst heq
          rw [if_neg (by omega), if_pos (by omega)]
          simp [wgMerge, List.foldl_cons, List.getD_cons_zero]
      · have hne : j ≠ o := by omega
        rw [if_neg (by omega : ¬(o + 1 ≤ j ∧ j < o + 1 + rest.length)),
          if_neg (by omega : ¬(o ≤ j ∧ j < o + (rest.length + 1)))]
        simp [wgMerge, List.foldl_cons, List.foldl_nil, hne]
    · have hne : j ≠ o := by omega
      rw [if_neg (by omega : ¬(o + 1 ≤ j ∧ j < o + 1 + rest.length)),
        if_neg (by omega : ¬(o ≤ j ∧ j < o + (rest.length + 1)))]
      simp [wgMerge, List.foldl_cons, List.foldl_nil, hne]

/-- **Staged-load functional equivalence**: after the fill and the barrier,
every in-range address reads exactly the value the owning lane stored -
the correctness statement for the scalar path's shared-memory staging. -/
theorem stageFill_barrier_reads (vals : List Rat) (j : Nat)
    (hj : j < vals.length) :
    (wgBarrier (stageFill vals)).shared j = vals.getD j 0 := by
  simp only [wgBarrier, stageFill]
  rw [stageFillGo_reads]
  simp [hj]

end SpirvFA
