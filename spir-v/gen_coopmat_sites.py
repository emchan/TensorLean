#!/usr/bin/env python3
"""Slice the cooperative-matrix operation sites out of the emitted cm2 binary.

Trust boundary (same class as gen_emitted_words.py): Python slices *instruction
first words* (wordCount << 16 | opcode) out of `flash_attn_cm2.spv` at the
instruction boundaries it derives from the header; Lean decodes wordCount and
opcode from those words itself and proves the coverage theorems in
`SpirvFA/CoopMatModel.lean` against the decoded values.  Nothing about which
opcodes are modelled is taken from Python - only the byte slicing.

Scope: cooperative-matrix *operations* only.  `OpTypeTensorLayoutNV` (opcode
5370, 3 occurrences) is a type declaration, not an operation, and is excluded
by an explicit opcode filter, not by name matching.
"""
import struct, pathlib, hashlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPV = ROOT / 'spir-v' / 'references' / 'spirv' / 'flash_attn_cm2.spv'
OUT = ROOT / 'spir-v' / 'lean' / 'SpirvFA' / 'CoopMatSites.lean'

# Cooperative-matrix operation opcodes present in the emitted module.
# KHR (VK_KHR_cooperative_matrix): 4459 = OpCooperativeMatrixMulAddKHR (wc 6),
# 4460 = OpCooperativeMatrixLengthKHR (wc 4); NV2 (VK_NV_cooperative_matrix2):
# 5366 = OpCooperativeMatrixReduceNV, 5367 = OpCooperativeMatrixLoadTensorNV,
# 5368 = OpCooperativeMatrixStoreTensorNV, 5369 = OpCooperativeMatrixPerElementOpNV.
# 5370 = OpTypeTensorLayoutNV is deliberately NOT in this set.
COOPMAT_OPS = {4459, 4460, 5366, 5367, 5368, 5369}


def main():
    data = SPV.read_bytes()
    assert len(data) % 4 == 0, 'spv not word-aligned'
    words = list(struct.unpack('<%dI' % (len(data) // 4), data))
    assert words[0] == 0x07230203, 'bad magic'
    sha = hashlib.sha256(data).hexdigest()

    sites = []   # (pc, firstWord)
    pc = 0
    i = 5        # skip 5-word header
    while i < len(words):
        first = words[i]
        wc, op = first >> 16, first & 0xFFFF
        if wc == 0:
            raise SystemExit(f'bad word count at instruction {pc}')
        if op in COOPMAT_OPS:
            sites.append((pc, first))
        pc += 1
        i += wc

    counts = {}
    for _, fw in sites:
        counts[fw & 0xFFFF] = counts.get(fw & 0xFFFF, 0) + 1
    print(f'sha256 {sha}')
    print(f'instructions {pc}, coopmat sites {len(sites)}, counts {counts}')
    if len(sites) != 41:
        raise SystemExit(f'expected 41 sites, got {len(sites)}')

    pairs = ',\n  '.join(
        f'({p}, {fw})' for p, fw in sites)
    out = f'''import SpirvFA.Basic

/-!
Cooperative-matrix operation sites sliced from the *emitted*
`flash_attn_cm2.spv` by `spir-v/gen_coopmat_sites.py` (byte-slicing only; see
that file for the trust boundary).

  sha256 of flash_attn_cm2.spv : {sha}
  instructions in module       : {pc}
  coopmat operation sites      : {len(sites)}   (counts: {counts})
  excluded                     : OpTypeTensorLayoutNV (5370) x3 - type declarations

Each entry is `(pc, firstWord)` where `pc` is the instruction index in the
module's instruction stream and `firstWord = wordCount << 16 | opcode`.
`SpirvFA/CoopMatModel.lean` decodes `wordCount`/`opcode` from `firstWord`
itself and proves the coverage theorems.
-/

namespace SpirvFA

/-- `(instruction index, first word)` of every cooperative-matrix *operation*
instruction in the emitted cm2 module, in program order. -/
def cm2CoopMatSites : List (Nat × Nat) :=
  [{pairs}]

end SpirvFA
'''
    OUT.write_text(out)
    print(f'wrote {OUT}')


if __name__ == '__main__':
    main()
