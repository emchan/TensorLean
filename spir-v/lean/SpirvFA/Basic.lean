/-
Frozen instance constants for ggml flash-attention on this machine.
Values come from spir-v/references/instances/*/*.instance.json (derived from
ggml vulkan-shaders-gen.cpp + get_fa_tuning_params*), not invented here.
-/

namespace SpirvFA

/-- Head size (Q/K dimension), frozen config. -/
def HSK : Nat := 64
/-- Head size (V dimension), frozen config. -/
def HSV : Nat := 64
/-- Query rows N (push constant `N`), frozen config. -/
def N : Nat := 128
/-- Key/value rows (push constant `KV`), frozen config. -/
def KV : Nat := 1024

/-- Row-tile height Br (spec constant id 1), Intel UHD 630 scalar instance. -/
def Br : Nat := 4
/-- Column-tile width Bc (spec constant id 2), Intel UHD 630 scalar instance. -/
def Bc : Nat := 32
/-- WorkGroupSize (spec constant id 0), Intel UHD 630 scalar instance. -/
def WorkGroupSize : Nat := 128

/-- Elements per vec4 word of the Q buffer: `HSK / 4` in the shader. -/
def qWords : Nat := HSK / 4

theorem qWords_pos : 0 < qWords := by decide
theorem HSK_pos : 0 < HSK := by decide
theorem Br_pos : 0 < Br := by decide

/-- Row-tile count `Tr = ceil (N, Br)` from `flash_attn_base.glsl:206`. -/
def Tr : Nat := (N + Br - 1) / Br

theorem Tr_eq : Tr = 32 := by decide

end SpirvFA
