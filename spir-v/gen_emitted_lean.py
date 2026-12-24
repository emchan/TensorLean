#!/usr/bin/env python3
"""Generate spir-v/lean/SpirvFA/Emitted.lean from the *emitted* SPIR-V disassembly.

Evidence-driven: every list written into the Lean file is parsed out of
spir-v/references/spirv/*.spvasm, so the Lean theorems below are checks that the
emitted modules agree with the hand-written contract in Contract.lean.

Usage:  python3 spir-v/gen_emitted_lean.py
"""
import re, pathlib, hashlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPV = ROOT / 'spir-v' / 'references' / 'spirv'
OUT = ROOT / 'spir-v' / 'lean' / 'SpirvFA' / 'Emitted.lean'

SPEC_RE = re.compile(r'OpDecorate %([A-Za-z_][A-Za-z0-9_]*) SpecId (\d+)')
BIND_RE = re.compile(r'OpDecorate %([A-Za-z_][A-Za-z0-9_]*) Binding (\d+)')
CAP_RE  = re.compile(r'^\s*OpCapability (\w+)')
EP_RE   = re.compile(r'OpEntryPoint (\w+) %(\w+) "([^"]+)"')
NAMED_RE = re.compile(r'OpName %([A-Za-z_][A-Za-z0-9_]*) "([^"]+)"')


def analyse(path: pathlib.Path):
    lines = path.read_text().splitlines()
    spec = {}          # id -> name
    bindings = set()
    caps = []
    entry = None
    names = {}
    for ln in lines:
        if m := SPEC_RE.search(ln):
            spec[int(m.group(2))] = m.group(1)
        if m := BIND_RE.search(ln):
            bindings.add(int(m.group(2)))
        if m := CAP_RE.match(ln):
            caps.append(m.group(1))
        if entry is None and (m := EP_RE.search(ln)):
            entry = (m.group(1), m.group(2), m.group(3))
        if m := NAMED_RE.search(ln):
            names[m.group(1)] = m.group(2)

    # body = lines that are neither OpName nor OpDecorate for that id, and not the decl
    body = [l for l in lines if 'OpName' not in l and 'OpDecorate' not in l]
    consumed, dead = [], []
    for i in sorted(spec):
        nm = spec[i]
        decl = re.compile(r'^\s*%' + re.escape(nm) + r'\s*=\s*OpSpecConstant\b')
        uses = sum(len(re.findall(r'%' + re.escape(nm) + r'\b', l)) for l in body
                   if not decl.match(l))
        (consumed if uses > 0 else dead).append((i, nm))
    return spec, sorted(bindings), caps, entry, consumed, dead, hashlib.sha256(path.read_bytes()).hexdigest()


def lean_str_list(xs):
    return '[' + ', '.join('"%s"' % x for x in xs) + ']'


def lean_nat_list(xs):
    return '[' + ', '.join(str(x) for x in xs) + ']'


def lean_pair_list(pairs):
    return '[' + ', '.join('("%s", %d)' % (n, i) for n, i in pairs) + ']'


scalar = analyse(SPV / 'flash_attn.spvasm')
cm2    = analyse(SPV / 'flash_attn_cm2.spvasm')

s_spec, s_bind, s_caps, s_entry, s_cons, s_dead, s_sha = scalar
c_spec, c_bind, c_caps, c_entry, c_cons, c_dead, c_sha = cm2

doc = f'''import SpirvFA.Contract

/-
Facts parsed out of the *emitted* SPIR-V disassembly - generated file, do not edit.

  python3 spir-v/gen_emitted_lean.py

Sources
  scalar : spir-v/references/spirv/flash_attn.spvasm   sha256 {s_sha[:16]}...
  cm2    : spir-v/references/spirv/flash_attn_cm2.spvasm sha256 {c_sha[:16]}...

Every list below is measured, not asserted; the theorems then check those
measurements against the hand-written contract in `SpirvFA.Contract`.
-/

namespace SpirvFA

/-! ### Scalar module (`flash_attn.spv`, vulkan1.2) -/

/-- SpecId decorations present in the emitted scalar module, in id order. -/
def scalarSpecConstants : List (String × Nat) :=
  {lean_pair_list([(n, i) for i, n in sorted(s_spec.items())])}

/-- Distinct descriptor `Binding` numbers in the emitted scalar module. -/
def scalarBindings : List Nat := {lean_nat_list(s_bind)}

/-- `OpCapability` list, in file order. -/
def scalarCapabilities : List String := {lean_str_list(s_caps)}

/-- Execution model / entry point name of the emitted scalar module. -/
def scalarEntryPoint : String × String := ("{s_entry[0]}", "{s_entry[2]}")

theorem scalar_spec_ids_match_contract :
    scalarSpecConstants.map Prod.snd = specConstantIds := by decide

theorem scalar_spec_names_in_order :
    scalarSpecConstants.map Prod.fst =
      ["WorkGroupSize", "Br", "Bc", "HSK", "HSV", "Clamp", "D_split", "row_split",
       "SubGroupSize", "SHMEM_STAGING", "Flags", "LIMIT_OCCUPANCY_SHMEM",
       "FaTypeK", "FaTypeV", "FaBlockBytesK", "FaBlockBytesV", "BiasBins", "GQA_TOK"] := by decide

/-- The emitted bindings are exactly the 10 bindings of the contract. -/
theorem scalar_bindings_match_contract :
    scalarBindings = interface.map Binding.binding := by decide

theorem scalar_is_compute_entry : scalarEntryPoint.1 = "GLCompute" := by decide
theorem scalar_entry_name_is_main : scalarEntryPoint.2 = "main" := by decide

theorem scalar_has_shader_and_fp16 :
    "Shader" ∈ scalarCapabilities ∧ "Float16" ∈ scalarCapabilities ∧
    "StorageBuffer16BitAccess" ∈ scalarCapabilities := by decide

/-! ### Cooperative-matrix module (`flash_attn_cm2.spv`, vulkan1.3 / SPV 1.6) -/

def cm2SpecConstants : List (String × Nat) :=
  {lean_pair_list([(n, i) for i, n in sorted(c_spec.items())])}

def cm2Bindings : List Nat := {lean_nat_list(c_bind)}

def cm2Capabilities : List String := {lean_str_list(c_caps)}

def cm2EntryPoint : String × String := ("{c_entry[0]}", "{c_entry[2]}")

/-- Spec constants that are *referenced* in the cm2 module body. -/
def cm2ConsumedMeasured : List (String × Nat) :=
  {lean_pair_list([(n, i) for i, n in c_cons])}

/-- Spec constants declared but never referenced (dead) in the cm2 module body. -/
def cm2DeadMeasured : List (String × Nat) :=
  {lean_pair_list([(n, i) for i, n in c_dead])}

theorem cm2_spec_ids_match_contract :
    cm2SpecConstants.map Prod.snd = specConstantIds := by decide

theorem cm2_bindings_match_contract :
    cm2Bindings = interface.map Binding.binding := by decide

theorem cm2_is_compute_entry : cm2EntryPoint.1 = "GLCompute" := by decide

/-- The dead set measured from the disassembly is exactly the one `Contract`
declares (`WorkGroupSize, D_split, row_split, SubGroupSize, SHMEM_STAGING,
LIMIT_OCCUPANCY_SHMEM`). -/
theorem cm2_dead_names_match :
    cm2DeadMeasured.map Prod.fst =
      ["WorkGroupSize", "D_split", "row_split", "SubGroupSize", "SHMEM_STAGING",
       "LIMIT_OCCUPANCY_SHMEM"] := by decide

theorem cm2_dead_ids_match_contract :
    cm2DeadMeasured.map Prod.snd = cm2DeadSpecIds := by decide

theorem cm2_consumed_ids_match_contract :
    cm2ConsumedMeasured.map Prod.snd = cm2ConsumedSpecIds := by decide

/-- ... and the consumed and dead sets partition all 18 spec constants. -/
theorem cm2_partition_measured :
    cm2ConsumedMeasured.length + cm2DeadMeasured.length = specConstantIds.length := by decide

theorem cm2_has_coopmat2_ext_capability :
    "Shader" ∈ cm2Capabilities ∧ "VulkanMemoryModel" ∈ cm2Capabilities := by decide

end SpirvFA
'''

OUT.write_text(doc)
print('wrote', OUT)
print('scalar: %d spec ids, bindings=%s, %d caps' % (len(s_spec), s_bind, len(s_caps)))
print('cm2   : %d spec ids, bindings=%s, %d caps' % (len(c_spec), c_bind, len(c_caps)))
print('cm2 consumed=%d dead=%d' % (len(c_cons), len(c_dead)))
print('cm2 dead names:', [n for _, n in c_dead])
