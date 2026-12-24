/-
Machine-checked transcription of ggml's **FA_SCALAR** flash-attention tuning
and spec-constant table, instantiated for this machine's NVIDIA RTX 3060.

Source of truth: `ggml-org/llama.cpp` @ commit
`0dc1839057881c3e00f5dcfc8f957153586b2d6d`, file
`ggml/src/ggml-vulkan/ggml-vulkan.cpp` (fetched 2026-12-23):

* `get_fa_tuning_params_scalar`            lines 1318-1446
* `ggml_vk_fa_scalar_shmem_support`        lines 11021-11072
* `ggml_vk_fa_scalar_uses_mmq`             lines 11012-11019
* `ggml_vk_fa_type_needs_shmem`            lines 11003-11010
* `fa_block_bytes`                         lines 1630-1636
* `get_fa_spec_constants`                  lines 1652-1690
* `fa_aligned` / path selection context    lines 11551-11605
* `get_fa_tuning_params` scalar dispatch   line 1614
* `FA_FLAG_FP8 = 4096`                     line 1629

`ggml.h` type ids used here: `F32 = 0`, `F16 = 1`, `Q4_0 = 2`, `Q4_1 = 3`,
`Q5_0 = 6`, `Q5_1 = 7`, `Q8_0 = 8`, `IQ4_NL = 20`, `BF16 = 30`,
`F8_E4M3 = 43`.

Device facts for the RTX 3060 (GA106) come from this repo's captured
`vulkaninfo`: `references/gpu-vulkan/vulkan-caps.md` (GPU1 section),
`nvidia-rtx3060-json.txt`, `VP_VULKANINFO_NVIDIA_GeForce_RTX_3060_620_73_4_0.json`
- vendor NVIDIA (deviceID 0x2504), driver `VK_DRIVER_ID_NVIDIA_PROPRIETARY`
  620.73.04 (not Honeykrisp), `subgroupSize = 32` fixed, subgroup operations
  include CLUSTERED, `maxComputeWorkGroupInvocations = 1024`,
  `maxComputeSharedMemorySize = 49152`, `shaderFloat16 = true`,
  `shaderIntegerDotProduct = true`.

The transcription is line-faithful: every branch of the C function is present
(including the AMD/Intel/Qualcomm/Honeykrisp/Imagination special cases, which
are dead for this device - their guards evaluate to `false` here).  C
`uint32_t` arithmetic is modelled as `Nat`; for every value evaluated in the
theorems below all intermediate results are far below 2^32, so the two
semantics coincide (no wrap-around is reachable in these instances).

What is proved here:

* `rtx3060_fa_scalar_tuning` - the tuner's output for this device under the
  frozen Task-B configuration (HSK=HSV=64, N=neq1=128, KV=1024, K=V=F16,
  no kv-rows): Br=8, Bc=32, row_split=1, d_split=8, workgroup=128,
  SubGroupSize=32, SHMEM_STAGING=1.
* `rtx3060_scalar_shmem_support` - the shared-memory fit check that keeps
  block_rows = 8 (7616 B <= 49152 B).
* `rtx3060_fa_scalar_spec` - the complete 19-entry spec-constant table
  `get_fa_spec_constants` produces.
* `nvidiaScalar_spec_overrides_match_ggml` - the model's override list
  (`Semantics.nvidiaScalarSpecOverrides`, keyed by the `OpDecorate SpecId`
  result-ids of the emitted scalar module `references/spirv/flash_attn.spv`)
  equals that table joined through the extracted SpecId -> register map.
* `nvidiaScalar_instance_matches_ggml` - the frozen Lean instance record
  `Instances.nvidiaScalarInstance` agrees with the formalized tuner.
* `nvidiaScalar_*` seeding lemmas - the model's register seeding under those
  overrides (rows_per_thread = 8, SubGroupSize = 32, SHMEM_STAGING = 1, ...).
-/
import SpirvFA.Semantics
import SpirvFA.Instances

namespace SpirvFA

/-! ## Device facts read by the scalar tuner -/

/-- The `vk_device` facts `get_fa_tuning_params_scalar`,
`ggml_vk_fa_scalar_shmem_support` and `ggml_vk_fa_scalar_uses_mmq` read.
Vendor identity is a set of mutually exclusive booleans carrying the
`VK_VENDOR_ID_*` tests (INTEL 0x8086, NVIDIA 0x10DE, AMD 0x1002,
Imagination 0x135B, Qualcomm 0x5143). -/
structure ScalarTuneDevice where
  isIntel : Bool
  isNvidia : Bool
  isAmd : Bool
  isImagination : Bool
  isQualcomm : Bool
  /-- `device->architecture != vk_device_architecture::AMD_GCN` -/
  amdNotGcn : Bool
  /-- `device->uma` (AMD discrete) -/
  amdUma : Bool
  /-- `device->subgroup_size` -/
  subgroupSize : Nat
  subgroupSizeControl : Bool
  /-- `device->subgroup_min_size` -/
  subgroupMinSize : Nat
  /-- `device->driver_id == eMesaHoneykrisp` -/
  driverHoneykrisp : Bool
  maxComputeWorkGroupInvocations : Nat
  maxComputeSharedMemorySize : Nat
  /-- `device->fp16` (shaderFloat16) -/
  fp16 : Bool
  integerDotProduct : Bool
  integerDotSigned : Bool
  subgroupClustered : Bool
  deriving DecidableEq, Repr

/-- Output of `get_fa_tuning_params_scalar` plus the `HSK`/`HSV` fields that
`vk_fa_pipeline_state` (and hence `get_fa_spec_constants`) carries. -/
structure ScalarTuning where
  hsk : Nat
  hsv : Nat
  subgroupSize : Nat
  /-- `disable_subgroups` (set only in the Intel branch, line 1327) -/
  disableSubgroups : Bool
  rowSplit : Nat
  workGroupSize : Nat
  blockRows : Nat
  blockCols : Nat
  dSplit : Nat
  shmemStaging : Nat
  qInRegs : Bool
  limitOccShmem : Nat
  kvRows : Bool
  deriving DecidableEq, Repr

/-! ## Sub-functions (ggml-vulkan.cpp lines cited per definition) -/

/-- `ggml_vk_fa_type_needs_shmem` (11003-11010): only IQ4_NL (= 20). -/
def typeNeedsShmem (t : Nat) : Bool := t == 20

/-- `ggml_vk_fa_scalar_uses_mmq` (11012-11019): integer-dot features, the
`v_type` shmem exception, and `k_type` in {Q4_0, Q4_1, Q5_0, Q5_1, Q8_0}
(= {2, 3, 6, 7, 8}).  Returns `Bool` (the C function returns `bool`) so the
transcribed `if` needs no instance synthesis through a definition. -/
def scalarUsesMmq (d : ScalarTuneDevice) (kType vType : Nat) : Bool :=
  d.integerDotProduct && d.integerDotSigned && d.subgroupClustered &&
  !typeNeedsShmem vType &&
  (kType == 2 || kType == 3 || kType == 6 || kType == 7 || kType == 8)

/-- `ggml_vk_flash_attn_scalar_shmem_support` (11021-11072).  `HSK`/`HSV` are
read from `p` (`p.hsk`/`p.hsv` equal the tuner's `hsk`/`hsv` arguments at
every C call site).  C's `total_size <= maxComputeSharedMemorySize` is the
conclusion. -/
def scalarShmemSupport (d : ScalarTuneDevice) (p : ScalarTuning)
    (kType vType : Nat) : Bool :=
  let fts : Nat := if d.fp16 = true ∧ ¬(kType = 30) then 2 else 4
  let mmq : Bool := scalarUsesMmq d kType vType
  let tmpsh : Nat := p.workGroupSize * 4
  let tmpshv4 : Nat := p.workGroupSize * 4 * fts
  let masksh : Nat := p.blockCols * (p.blockRows + 1) * fts
  let iqsh : Nat := 16 * fts
  let qfKvshKbsh : Nat × Nat × Nat :=
    if mmq then
      let blockB : Nat := 8 * 4 + 2 * fts          -- int32 qs[8] + FLOAT_TYPEV2 ds
      let blockA : Nat := 8 * 4 + 4 + 2 * fts      -- + uint32 qh
      ( p.blockRows * (p.hsk / 32) * blockB
      , if p.shmemStaging ≠ 0 then p.blockCols * (p.hsv / 4 + 1) * 4 * fts else 4 * fts
      , if p.shmemStaging ≠ 0 then p.blockCols * (p.hsk / 32) * blockA else blockA)
    else
      let dd : Nat := Nat.max p.hsk p.hsv
      ( p.blockRows * (p.hsk / 4 + 1) * 4 * fts
      , if p.shmemStaging ≠ 0 then p.blockCols * (dd / 4 + 1) * 4 * fts else 4 * fts
      , 0)
  let qf := qfKvshKbsh.1
  let kvsh := qfKvshKbsh.2.1
  let kbsh := qfKvshKbsh.2.2
  let occ : Nat := Nat.max p.limitOccShmem 1 * 4 * 4
  let kvrows : Nat := (if p.kvRows = true then Nat.max p.blockCols 128 else 4) * 4
  Nat.ble (tmpsh + tmpshv4 + masksh + iqsh + qf + kvsh + kbsh + occ + kvrows)
    d.maxComputeSharedMemorySize

/-- `get_fa_tuning_params_scalar` (1318-1446), transcribed branch for branch.
`kvRows` is the `use_kv_rows` argument the caller passes (line 11470 for the
frozen configuration). -/
def faScalarTuning (d : ScalarTuneDevice) (hsk hsv nRows nKV kType vType : Nat)
    (kvRows : Bool) : ScalarTuning :=
  -- lines 1324-1340: subgroup size
  let subgroup0 : Nat :=
    if d.isIntel = true then 32                                    -- + disable
    else if d.isAmd = true ∧ d.amdNotGcn = true ∧
        d.subgroupSizeControl = true ∧ d.subgroupMinSize ≤ 32 then
      (if nRows < 4 then 32 else d.subgroupSize)
    else if d.isImagination = true then 64
    else d.subgroupSize
  let disable0 : Bool := d.isIntel
  -- lines 1343-1347: row split
  let rowSplitMaxHsk : Nat :=
    if d.isAmd = true ∧ d.amdNotGcn = true ∧ d.amdUma = false then
      (if nRows ≤ 8 then 64 else 128)
    else 64
  let rowSplit0 : Nat := if nRows < 4 ∨ hsk ≤ rowSplitMaxHsk then 1 else 4
  -- lines 1349-1353: workgroup size
  let wg0 : Nat :=
    if subgroup0 > 32 ∧ (nRows < 4 ∨ hsk < (if rowSplit0 = 1 then 128 else 64)) then
      subgroup0 * 2
    else subgroup0 * 4
  -- lines 1355-1371: tile shape
  let ddd : Nat := Nat.lor hsk hsv                                 -- D = hsk | hsv
  -- `reduce_block_rows` (line 1356) is inlined at each use site: a `let`-bound
  -- `Prop` is not unfolded during instance synthesis in Lean 4.
  let rowsBlock : Nat × Nat × Nat :=
    if nRows = 1 then (1, 64, rowSplit0)
    else
      let br : Nat :=
        if rowSplit0 = 1 then
          (if nRows = 2 then 2
           else if nRows ≤ 4 ∨ Nat.land ddd 8 ≠ 0 ∨ nKV < 1024 ∨ d.isIntel = true
             then 4 else 8)
        else
          (if nRows ≤ 4 then 4
           else if nRows ≤ 8 ∨ Nat.land ddd 8 ≠ 0 ∨ nKV < 1024 ∨ d.isIntel = true
             then 8 else 16)
      let bc : Nat := if Nat.land ddd 8 ≠ 0 then 64 else 32
      let rs : Nat :=
        if rowSplit0 = 1 then rowSplit0
        else if d.isIntel = true then br    -- line 1387: row_split = block_rows
        else rowSplit0
      (br, bc, rs)
  let blockRows0 := rowsBlock.1
  let blockCols0 := rowsBlock.2.1
  let rowSplit1 := rowsBlock.2.2
  -- lines 1373-1376: D-split and workgroup clamp, K/V staging
  let dlsb : Nat := Nat.xor ddd (Nat.land ddd (ddd - 1))            -- D ^ (D & (D-1))
  let dSplit0 : Nat := Nat.min (Nat.min subgroup0 8) (dlsb / 4)
  let wg1 : Nat := Nat.min wg0 (blockCols0 * dSplit0 * rowSplit1)
  let staging0 : Nat := if d.isNvidia = true ∧ hsk < 256 ∧ hsv < 256 then 1 else 0
  let base : ScalarTuning :=
    { hsk := hsk, hsv := hsv, subgroupSize := subgroup0,
      disableSubgroups := disable0, rowSplit := rowSplit1,
      workGroupSize := wg1, blockRows := blockRows0, blockCols := blockCols0,
      dSplit := dSplit0, shmemStaging := staging0, qInRegs := false,
      limitOccShmem := 0, kvRows := kvRows }
  -- lines 1384-1394: Honeykrisp staged variant (VK_HEADER_VERSION >= 287)
  let afterHoney : ScalarTuning :=
    if d.driverHoneykrisp = true ∧ rowSplit1 = 4 then
      let staged0 : ScalarTuning := { base with shmemStaging := 1 }
      let staged : ScalarTuning :=
        if staged0.blockRows = 16 ∧
            d.maxComputeWorkGroupInvocations ≥ staged0.subgroupSize * 8 then
          { staged0 with
            rowSplit := 8,
            workGroupSize := Nat.min (staged0.subgroupSize * 8)
              (staged0.blockCols * staged0.dSplit * 8) }
        else staged0
      if scalarShmemSupport d staged kType vType then staged else base
    else base
  -- lines 1404-1413: AMD RDNA Wave32 retune
  let afterAmd : ScalarTuning :=
    if d.isAmd = true ∧ d.amdNotGcn = true ∧ d.subgroupSizeControl = true ∧
        d.subgroupMinSize ≤ 32 ∧ nRows ≥ 64 ∧ (hsk = 64 ∨ hsk = 128) ∧
        hsv = hsk ∧ ((kType = 1 ∧ vType = 1) ∨ (kType = 8 ∧ vType = 8)) then
      { afterHoney with
        subgroupSize := 32, rowSplit := 2, workGroupSize := 64,
        blockRows := 16, blockCols := 32, dSplit := hsk / 16,
        shmemStaging := 0, qInRegs := true }
    else afterHoney
  -- lines 1414-1420: shared-memory fit adjustments
  let afterHalve : ScalarTuning :=
    if (¬(Nat.land ddd 8 ≠ 0 ∨ nKV < 1024 ∨ d.isIntel = true) ∨
        afterAmd.qInRegs = true) ∧ afterAmd.blockRows > 1 ∧
        scalarShmemSupport d afterAmd kType vType = false then
      { afterAmd with blockRows := afterAmd.blockRows / 2 }
    else afterAmd
  let afterStaging : ScalarTuning :=
    if afterHalve.shmemStaging ≠ 0 ∧
        scalarShmemSupport d afterHalve kType vType = false then
      { afterHalve with shmemStaging := 0 }
    else afterHalve
  -- lines 1430-1433: Qualcomm register pressure
  let afterQualcomm : ScalarTuning :=
    if d.isQualcomm = true ∧ (hsk > 128 ∨ hsv > 128) then
      { afterStaging with blockRows := Nat.min afterStaging.blockRows 8 }
    else afterStaging
  -- lines 1435-1447: AMD occupancy limiter
  if d.isAmd = true ∧ d.maxComputeSharedMemorySize = 65536 then
    if d.amdNotGcn = true ∧ nRows ≥ 64 ∧ hsk ≤ 64 ∧ afterQualcomm.qInRegs = false then
      { afterQualcomm with
        limitOccShmem := (if hsk ≤ 64 then 26 else 30) * 1024 / 4 / 4 }
    else if d.amdNotGcn = false ∧ nRows ≤ 8 ∧ hsk ≥ 256 then
      { afterQualcomm with
        limitOccShmem := (if nRows < 4 then 14 else 26) * 1024 / 4 / 4 }
    else afterQualcomm
  else afterQualcomm

/-- `fa_aligned` (11588-11596) for a non-cm2 path: `cm2_decode_*` are false,
so only the stride congruences remain; `k/v_stride_align` (11586-11587) is 4
for F8_E4M3 (= 43) and 8 otherwise.  `q_stride_eff & 7 == 0` is `q % 8 == 0`. -/
def faAligned (kType vType : Nat) (kv qStrideEff kStride vStride blockCols : Nat) : Bool :=
  (kv % blockCols == 0) && (qStrideEff % 8 == 0) &&
  ((if kType = 43 then kStride % 4 else kStride % 8) == 0) &&
  ((if vType = 43 then vStride % 4 else vStride % 8) == 0)

/-- `fa_block_bytes` (1630-1636) applied to a type: F32 -> 16,
F8_E4M3 -> 4, otherwise `ggml_type_size`.  In every theorem below this is
applied only to F16 (= 1), where `ggml_type_size(F16) = 2` (ggml.h); the
`else` branch is never evaluated by the packaged theorems. -/
def blockBytesOf (t : Nat) : Nat := if t = 0 then 16 else if t = 43 then 4 else 2

/-- `get_fa_spec_constants` (1652-1690): the 19 specialization constants
ggml pushes for a pipeline, keyed by SpecId.  `flags` is the assembly of
line 1637-1650 (`use_mask_opt | use_mask<<1 | use_logit_softcap<<2 |
old_amd_windows<<3 | use_sparse<<4 | q_in_regs<<5 | flip<<6 | flip_direct<<7 |
flip_no_prefetch<<11 | use_kv_rows<<9 | use_fp8<<12`); `coopmatFp8K` is
`device->coopmat_fp8_k`, read only when `FA_FLAG_FP8` (4096) is set. -/
def faSpecConstants (t : ScalarTuning) (aligned : Bool) (flags : Nat)
    (kType vType biasBins gqaTok coopmatFp8K : Nat) : List (Nat × Nat) :=
  [ (0, t.workGroupSize), (1, t.blockRows), (2, t.blockCols),
    (3, t.hsk), (4, t.hsv),
    (5, if aligned then 0 else 1),                    -- Clamp = !aligned
    (6, t.dSplit), (7, t.rowSplit),
    (8, if t.disableSubgroups then 0 else t.subgroupSize),
    (9, if t.shmemStaging ≠ 0 then 1 else 0), (10, flags), (11, t.limitOccShmem),
    (12, kType), (13, vType),
    (14, blockBytesOf kType), (15, blockBytesOf vType),
    (16, biasBins), (17, gqaTok),
    (18, if flags.land 4096 ≠ 0 then coopmatFp8K else 16) ]

/-! ## The RTX 3060 instantiation -/

/-- NVIDIA GeForce RTX 3060 (GA106) as captured in
`references/gpu-vulkan/` (see the module docstring for the evidence files). -/
def rtx3060 : ScalarTuneDevice :=
  { isIntel := false, isNvidia := true, isAmd := false,
    isImagination := false, isQualcomm := false,
    amdNotGcn := false, amdUma := false,
    subgroupSize := 32, subgroupSizeControl := true, subgroupMinSize := 32,
    driverHoneykrisp := false, maxComputeWorkGroupInvocations := 1024,
    maxComputeSharedMemorySize := 49152, fp16 := true,
    integerDotProduct := true, integerDotSigned := true,
    subgroupClustered := true }

/-- The tuner applied to this device under the frozen Task-B configuration:
HSK = HSV = 64 (head dims), n_rows = N = neq1 = 128, n_kv = KV = 1024,
k_type = v_type = F16 (= 1), f32acc = true (unused by the scalar tuner),
kv_rows = false (no `dst->src[5]` tensor in the frozen op, line 11305/11437). -/
def rtx3060ScalarTuning : ScalarTuning :=
  faScalarTuning rtx3060 64 64 128 1024 1 1 false

/-- **The RTX 3060 FA_SCALAR tuning, machine-checked.**  Every branch of the
transcribed `get_fa_tuning_params_scalar` evaluates as follows on this
device: subgroup 32 (fixed, not >32 -> workgroup 32*4 = 128), row_split 1
(64 <= row_split_max_hsk 64), reduce_block_rows false (D = 64, 64&8 = 0,
n_kv = 1024 not < 1024, not Intel), block_rows 8 (n_rows = 128 > 4),
block_cols 32 (D&8 = 0), d_split 8 (min(32, 8, D_lsb/4 = 16)), workgroup
clamped to min(128, 32*8*1) = 128, SHMEM_STAGING 1 (NVIDIA && HSK,HSV < 256),
Honeykrisp/AMD/Qualcomm branches dead, and the shared-memory fit check
passes (see `rtx3060_scalar_shmem_support`) so no halving/staging reset. -/
theorem rtx3060_fa_scalar_tuning :
    rtx3060ScalarTuning =
      { hsk := 64, hsv := 64, subgroupSize := 32, disableSubgroups := false,
        rowSplit := 1, workGroupSize := 128, blockRows := 8, blockCols := 32,
        dSplit := 8, shmemStaging := 1, qInRegs := false, limitOccShmem := 0,
        kvRows := false } := by native_decide

/-- The fit check that keeps block_rows = 8 and SHMEM_STAGING = 1: at
wg = 128, Br = 8, Bc = 32, staging on, f16 storage the C formula totals
512 + 1024 + 576 + 32 + 1088 + 4352 + 0 + 16 + 16 = 7616 bytes, within the
RTX 3060's 49152-byte limit (`vulkan-caps.md` GPU1). -/
theorem rtx3060_scalar_shmem_support :
    scalarShmemSupport rtx3060 rtx3060ScalarTuning 1 1 = true := by native_decide

/-- `fa_aligned` for the frozen tensors: KV = 1024 is a multiple of
block_cols = 32, and q/k/v row strides (64 elements, contiguous) are
multiples of 8 -> `aligned = true` -> `Clamp = 0`. -/
theorem rtx3060_fa_aligned : faAligned 1 1 1024 64 64 64 32 = true := by decide

/-- The complete spec-constant table ggml pushes for the RTX 3060 scalar
path (flags = 0: no mask/bias/softcap/sparse/kv-rows/fp8 and the scalar path
never sets flip/q_in_regs; bias_bins = 0 line 11300; gqa_tok = 1 line 11512;
coopmat_fp8_k never read because FA_FLAG_FP8 is clear). -/
theorem rtx3060_fa_scalar_spec :
    faSpecConstants rtx3060ScalarTuning true 0 1 1 0 1 16 =
      [(0, 128), (1, 8), (2, 32), (3, 64), (4, 64), (5, 0), (6, 8), (7, 1),
       (8, 32), (9, 1), (10, 0), (11, 0), (12, 1), (13, 1), (14, 2), (15, 2),
       (16, 0), (17, 1), (18, 16)] := by native_decide

/-- SpecId -> result-id (register) map extracted from the emitted scalar
module `references/spirv/flash_attn.spv` (`OpDecorate ... SpecId`).  The
scalar shader declares SpecId 0..17; ggml's table also contains id 18
(FP8_K), which the shader does not declare, so that specialization entry is
unused and dropped below. -/
def specReg : Nat → Nat
  | 0 => 2482 | 1 => 419  | 2 => 429  | 3 => 1870 | 4 => 845  | 5 => 703
  | 6 => 1967 | 7 => 1959 | 8 => 2844 | 9 => 1864 | 10 => 534 | 11 => 1973
  | 12 => 862 | 13 => 1379 | 14 => 2322 | 15 => 2336 | 16 => 2449 | 17 => 611
  | _ => 0

/-- The ggml spec table for the RTX 3060 scalar path, keyed by the emitted
module's registers (SpecId 0..17; id 18 has no register in the shader). -/
def rtx3060ScalarSpecRegs : List (Nat × Rat) :=
  (faSpecConstants rtx3060ScalarTuning true 0 1 1 0 1 16).filterMap
    fun p => if p.1 ≤ 17 then some (specReg p.1, (p.2 : Rat)) else none

/-- **The model's override list is exactly what ggml computes.**  Every one
of the 18 spec constants the scalar shader declares is seeded with ggml's
value for this device (defaults included), keyed by register. -/
theorem nvidiaScalar_spec_overrides_match_ggml :
    nvidiaScalarSpecOverrides = rtx3060ScalarSpecRegs := by native_decide

/-- The frozen instance record agrees with the formalized tuner (Br, Bc,
row_split, d_split, SHMEM_STAGING, workgroup size, and the effective
SubGroupSize = `disable_subgroups ? 0 : subgroup_size`). -/
theorem nvidiaScalar_instance_matches_ggml :
    nvidiaScalarInstance.Br = rtx3060ScalarTuning.blockRows ∧
    nvidiaScalarInstance.Bc = rtx3060ScalarTuning.blockCols ∧
    nvidiaScalarInstance.rowSplit = rtx3060ScalarTuning.rowSplit ∧
    nvidiaScalarInstance.dSplit = rtx3060ScalarTuning.dSplit ∧
    nvidiaScalarInstance.shmemStaging = rtx3060ScalarTuning.shmemStaging ∧
    nvidiaScalarInstance.workGroupSize = rtx3060ScalarTuning.workGroupSize ∧
    nvidiaScalarInstance.subGroupSize =
      (if rtx3060ScalarTuning.disableSubgroups then 0
       else rtx3060ScalarTuning.subgroupSize) ∧
    nvidiaScalarInstance.HSK = rtx3060ScalarTuning.hsk ∧
    nvidiaScalarInstance.HSV = rtx3060ScalarTuning.hsv := by native_decide

/-! ### Model-side seeding under the NVIDIA scalar overrides -/

theorem nvidiaScalar_br : seededRegsOv nvidiaScalarSpecOverrides 419 = 8 := by native_decide

theorem nvidiaScalar_subgroup :
    seededRegsOv nvidiaScalarSpecOverrides 2844 = 32 := by native_decide

theorem nvidiaScalar_shmem_staging :
    seededRegsOv nvidiaScalarSpecOverrides 1864 = 1 := by native_decide

/-- The loop bound the interpreter enters under the NVIDIA scalar instance:
`rows_per_thread = Br / row_split = 8 / 1 = 8`. -/
theorem nvidiaScalar_rows_per_thread :
    seededRegsOv nvidiaScalarSpecOverrides 2171 = 8 := by native_decide

end SpirvFA
