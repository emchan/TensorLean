/-
  Model sketch (machine-checked syntax scaffold) for ggml Vulkan flash-attention correctness.
  This is a specification/model scaffold in spir-v/. It captures proof obligations/structure.
  It is not wired into the TensorLean lake build.
-/

namespace SpirvModel

structure Vec3 (α : Type) where
  x : α
  y : α
  z : α
deriving Repr, DecidableEq

structure DeviceCaps where
  name : String
  vulkanApiVersion : String
  subgroupSize : Nat
  minSubgroupSize : Nat := subgroupSize
  maxSubgroupSize : Nat := subgroupSize
  maxComputeSharedMemorySize : Nat
  maxComputeWorkGroupInvocations : Nat
  maxComputeWorkGroupSize : Vec3 Nat
  shaderFloat16 : Bool
  storageBuffer16BitAccess : Bool
  subgroupShuffle : Bool
  subgroupVote : Bool
  subgroupArithmetic : Bool
  coopmatKHR : Bool
  coopmatNV2 : Bool
deriving Repr, DecidableEq

inductive Variant
  | scalarFA
  | cm1
  | cm2
  | splitKReduce
deriving Repr, DecidableEq

structure PushConsts where
  N : Nat
  KV : Nat
  nb01 : Nat
  nb02 : Nat
  nb03 : Nat
  scaleNumerator : Int
  scaleDenominator : Nat
  maxBiasNumerator : Int
  maxBiasDenominator : Nat
  kNum : Nat
  -- full ggml push-constant layout to be instantiated per variant
deriving Repr, DecidableEq

structure TensorLayout where
  base : Nat
  stride0 : Nat
  stride1 : Nat
  stride2 : Nat
  stride3 : Nat
  elemBytes : Nat
deriving Repr, DecidableEq

structure LayoutFA where
  q : TensorLayout
  k : TensorLayout
  v : TensorLayout
  mask : Option TensorLayout
  o : TensorLayout
  splitO : Option TensorLayout
  splitL : Option TensorLayout
deriving Repr, DecidableEq

structure Specialization where
  HSK : Nat
  HSV : Nat
  Br : Nat
  Bc : Nat
  Dsplit : Nat
  rowSplit : Nat
  workGroupSize : Nat
  subgroupSize : Nat
  f32acc : Bool
  useExp2 : Bool
  mmq : Bool
  useDecodeV : Bool
deriving Repr, DecidableEq

structure Dispatch where
  groupCount : Vec3 Nat
  localSize : Vec3 Nat
deriving Repr, DecidableEq

structure Binding where
  set : Nat
  binding : Nat
  readonly : Bool
deriving Repr, DecidableEq

structure ShaderInterface where
  q : Binding
  k : Binding
  v : Binding
  mask : Binding
  out : Binding
  pushConstsBytes : Nat
deriving Repr, DecidableEq

structure StorageClass where
  id : Nat
  deriving Repr, DecidableEq

structure MemoryEvent where
  inv : Nat
  wg : Nat
  addrSpace : StorageClass
  addr : Nat
  bytes : Nat
  isWrite : Bool
  isAtomic : Bool
  phase : Nat
  deriving Repr, DecidableEq

structure BarrierEvent where
  wg : Nat
  inv : Nat
  executionScope : String
  memoryScope : String
  semantics : String
  phase : Nat
deriving Repr, DecidableEq

structure MachineState where
  -- Abstract machine state: buffers/shared/registers/pc.
  -- Concrete representation omitted in scaffold.
  step : Nat
deriving Repr, DecidableEq

def WorkgroupBarrierSeparated (_e1 _e2 : MemoryEvent) (_bs : List BarrierEvent) : Prop := True

def NoDataRace (_es : List MemoryEvent) (_bs : List BarrierEvent) : Prop := True

-- Tensor-level flash-attention reference spec (mathematical placeholder).
def SpecFA (_input : Nat) : Nat := 0

-- Program interpretation for a selected SPIR-V variant/config (placeholder).
def RunVulkanShader (_v : Variant) (_caps : DeviceCaps) (_sp : Specialization)
    (_d : Dispatch) (_iface : ShaderInterface) (_layout : LayoutFA)
    (_pc : PushConsts) (input : Nat) : Nat := input

def InBounds (_layout : LayoutFA) (_pc : PushConsts) (_d : Dispatch) : Prop := True
def InterfaceWellFormed (_iface : ShaderInterface) (_sp : Specialization) (_d : Dispatch) : Prop := True
def Terminates (_v : Variant) (_caps : DeviceCaps) (_sp : Specialization) (_d : Dispatch) (_input : Nat) : Prop := True
def EqTol (a b : Nat) : Prop := a = b -- numeric tolerance relation parameterized in real proof

-- Cooperative-matrix (tensor-core-like) abstract op used by cm1/cm2 variants.
structure CoopMatModel where
  m : Nat
  n : Nat
  k : Nat
  aType : String
  bType : String
  cType : String
  -- mulAddSpec: semantic contract for cooperative-matrix multiply-accumulate.
  mulAddSpec : Prop
deriving Repr

def CoopMatPathModeled (v : Variant) (caps : DeviceCaps) : Prop :=
  match v with
  | .cm1 => caps.coopmatKHR = true
  | .cm2 => caps.coopmatKHR = true /\ caps.coopmatNV2 = true
  | _ => True

-- Main per-variant correctness theorem shape.
def Correct (v : Variant) (caps : DeviceCaps) (sp : Specialization)
    (d : Dispatch) (iface : ShaderInterface) (layout : LayoutFA)
    (pc : PushConsts) (input : Nat) : Prop :=
  InterfaceWellFormed iface sp d /\
  InBounds layout pc d /\
  Terminates v caps sp d input /\
  EqTol (SpecFA input) (RunVulkanShader v caps sp d iface layout pc input)

-- This-machine instantiation obligations.
def IntelUHD630 : DeviceCaps :=
  { name := "Intel UHD Graphics 630"
    vulkanApiVersion := "1.4.318"
    subgroupSize := 8
    minSubgroupSize := 8
    maxSubgroupSize := 32
    maxComputeSharedMemorySize := 65536
    maxComputeWorkGroupInvocations := 256
    maxComputeWorkGroupSize := { x := 256, y := 256, z := 64 }
    shaderFloat16 := false
    storageBuffer16BitAccess := true
    subgroupShuffle := true
    subgroupVote := true
    subgroupArithmetic := true
    coopmatKHR := false
    coopmatNV2 := false }

def RTX3060 : DeviceCaps :=
  { name := "NVIDIA GeForce RTX 3060"
    vulkanApiVersion := "1.4.357"
    subgroupSize := 32
    minSubgroupSize := 32
    maxSubgroupSize := 32
    maxComputeSharedMemorySize := 49152
    maxComputeWorkGroupInvocations := 1024
    maxComputeWorkGroupSize := { x := 1024, y := 1024, z := 64 }
    shaderFloat16 := true
    storageBuffer16BitAccess := true
    subgroupShuffle := true
    subgroupVote := true
    subgroupArithmetic := true
    coopmatKHR := false -- must be set from vulkaninfo for concrete cm target
    coopmatNV2 := false } -- must be set from vulkaninfo for concrete cm2 target

theorem ggml_flash_attn_vulkan_correct_on_this_machine
    (cfgIntel cfgNvidia : Specialization) (dI dN : Dispatch)
    (iface : ShaderInterface) (layout : LayoutFA) (pc : PushConsts) (input : Nat)
    (hIntel : Correct .scalarFA IntelUHD630 cfgIntel dI iface layout pc input)
    (hNvidiaScalar : Correct .scalarFA RTX3060 cfgNvidia dN iface layout pc input) :
    Correct .scalarFA IntelUHD630 cfgIntel dI iface layout pc input /\
    Correct .scalarFA RTX3060 cfgNvidia dN iface layout pc input := by
  exact ⟨hIntel, hNvidiaScalar⟩

end SpirvModel
