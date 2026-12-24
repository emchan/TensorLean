import SpirvFA.Basic

/-!
Cooperative-matrix operation sites sliced from the *emitted*
`flash_attn_cm2.spv` by `spir-v/gen_coopmat_sites.py` (byte-slicing only; see
that file for the trust boundary).

  sha256 of flash_attn_cm2.spv : 18ecb5af29bcb1de1f8ae5486e73d6fd99652736aa3327abefc95abf8146b4a3
  instructions in module       : 4303
  coopmat operation sites      : 41   (counts: {5369: 18, 5367: 9, 5366: 7, 4459: 3, 4460: 3, 5368: 1})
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
  [(1474, 333049),
  (1487, 529655),
  (1515, 398585),
  (1727, 398585),
  (1730, 398582),
  (1776, 529655),
  (1781, 398582),
  (1835, 529655),
  (1840, 398582),
  (1886, 660727),
  (1905, 660727),
  (1921, 595191),
  (1932, 397675),
  (1944, 266604),
  (1973, 398585),
  (1988, 398585),
  (2068, 529657),
  (2073, 398582),
  (2084, 398585),
  (2089, 333049),
  (2094, 333049),
  (2161, 529657),
  (2173, 397675),
  (2197, 595191),
  (2215, 595191),
  (2230, 529655),
  (2245, 398582),
  (2257, 397675),
  (2303, 529657),
  (2338, 529657),
  (2347, 529657),
  (2354, 529657),
  (2359, 529657),
  (2366, 529657),
  (2373, 398582),
  (2386, 398585),
  (2389, 398582),
  (2400, 266604),
  (2472, 266604),
  (2538, 529657),
  (2563, 464120)]

end SpirvFA
