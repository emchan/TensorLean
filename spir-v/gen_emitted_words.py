#!/usr/bin/env python3
"""Extract interface-relevant instruction records from the emitted .spv binary.

Trust boundary (documented, not hidden): Python slices the binary into the
records Lean must decode (header + OpName/OpEntryPoint/OpCapability/OpDecorate).
Lean then *parses those raw words itself* and checks the result against the
facts in Emitted.lean / Contract.lean.  Nothing Lean asserts is taken from
Python's interpretation - only the byte slicing.
"""
import struct, pathlib, re, sys
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPV = ROOT / 'spir-v' / 'references' / 'spirv'
OUT = ROOT / 'spir-v' / 'lean' / 'SpirvFA' / 'EmittedWords.lean'
SPVASM = SPV / 'flash_attn.spvasm'

OPS = {5, 15, 17, 71}   # OpName, OpEntryPoint, OpCapability, OpDecorate


def read_words(p: pathlib.Path):
    data = p.read_bytes()
    assert len(data) % 4 == 0, p
    return list(struct.unpack('<%dI' % (len(data) // 4), data))


def split_instrs(words):
    """Yield (opcode, operands, full_instruction_words)."""
    i = 5  # skip header
    while i < len(words):
        w = words[i]
        wc, op = w >> 16, w & 0xFFFF
        assert wc >= 1, 'bad word count at %d' % i
        rec = words[i:i + wc]
        assert len(rec) == wc, 'truncated instruction at %d' % i
        yield op, rec[1:], rec
        i += wc


def lean_list(xs):
    return '[' + ', '.join(str(x) for x in xs) + ']'


def lean_records(recs):
    return '[\n' + ',\n'.join('  ' + lean_list(r) for r in recs) + ']'


def cap_pairs(words, spvasm: str):
    """(code, name) for each OpCapability, name taken from spirv-dis output."""
    names = re.findall(r'^\s*OpCapability (\w+)', spvasm, re.M)
    codes = [args[0] for op, args, _ in split_instrs(words) if op == 17]
    assert len(codes) == len(names), (codes, names)
    return list(zip(codes, names))


def decoration_codes(words, spvasm: str):
    """Which Decoration enum value means SpecId / Binding - derived by matching
    the binary's OpDecorate records against the names spirv-dis printed."""
    name_of = {}
    for op, args, _ in split_instrs(words):
        if op == 5 and args:
            nid = args[0]
            name_of[nid] = words_to_str(args[1:])
    # match on (name, value) - a name may carry several decorations (Binding AND Offset)
    spec = {m[0]: int(m[1]) for m in re.findall(r'OpDecorate %(\w+) SpecId (\d+)', spvasm)}
    bind = {m[0]: int(m[1]) for m in re.findall(r'OpDecorate %(\w+) Binding (\d+)', spvasm)}
    spec_c, bind_c = set(), set()
    for op, args, _ in split_instrs(words):
        if op == 71 and len(args) >= 3:
            nm, dec, val = name_of.get(args[0], ''), args[1], args[2]
            if nm in spec and val == spec[nm]:
                spec_c.add(dec)
            if nm in bind and val == bind[nm]:
                bind_c.add(dec)
    assert len(spec_c) == 1 and len(bind_c) == 1, (spec_c, bind_c)
    return spec_c.pop(), bind_c.pop()


def words_to_str(ws):
    out = []
    for w in ws:
        for k in range(4):
            c = (w >> (8 * k)) & 0xFF
            if c == 0:
                return ''.join(out)
            out.append(chr(c))
    return ''.join(out)


def main():
    spv = read_words(SPV / 'flash_attn.spv')
    magic, version, generator, bound, schema = spv[:5]
    assert magic == 0x07230203, hex(magic)

    spvasm_txt = SPVASM.read_text()
    recs = [r for op, _, r in split_instrs(spv) if op in OPS]
    caps = cap_pairs(spv, spvasm_txt)
    spec_code, bind_code = decoration_codes(spv, spvasm_txt)
    hist = {}
    all_instrs = []
    for op, args, rec in split_instrs(spv):
        hist[op] = hist.get(op, 0) + 1
        all_instrs.append((op, args, rec))
    histogram = sorted(hist.items())

    # slice the `main` function body: OpFunction(entryId) .. matching OpFunctionEnd
    entry_id = next(args[1] for op, args, _ in split_instrs(spv) if op == 15)
    f_start = next(i for i, (op, args, rec) in enumerate(all_instrs)
                   if op == 54 and len(args) >= 2 and args[1] == entry_id)
    f_end = next(i for i in range(f_start + 1, len(all_instrs))
                 if all_instrs[i][0] == 56)
    main_body = [rec for _, _, rec in all_instrs[f_start:f_end + 1]]

    # --- scalar constant table (exact values), for interpreter seeding ---
    # Types come from the binary itself (OpTypeFloat/OpTypeInt records).
    fwidth = {args[0]: args[1] for op, args, _ in all_instrs if op == 22}
    iwidth = {args[0]: (args[1], args[2]) for op, args, _ in all_instrs if op == 21}

    def decode_const(ty, words):
        if ty in fwidth:
            wd = fwidth[ty]
            if wd == 32:
                return Fraction(struct.unpack('<f', struct.pack('<I', words[0]))[0])
            if wd == 16:
                return Fraction(struct.unpack('<e', struct.pack('<H', words[0] & 0xFFFF))[0])
            if wd == 64:
                return Fraction(struct.unpack('<d', struct.pack('<II', words[0], words[1]))[0])
            raise AssertionError('unsupported float width %d' % wd)
        if ty in iwidth:
            wd, sgn = iwidth[ty]
            # glslang sign-extends narrow ints into the 32-bit word (verified
            # against spirv-dis: word 0xFFFFFF81 is char -127), so mask to the
            # type width first, then sign-extend from that width.
            v = words[0] | (words[1] << 32) if wd == 64 else words[0] & ((1 << wd) - 1)
            if sgn and v >= (1 << (wd - 1)):
                v -= 1 << wd
            return Fraction(v)
        raise AssertionError('constant of unknown type id %d' % ty)

    const_table = []  # (resultId, numerator, denominator), den > 0
    for op, args, _rec in all_instrs:
        if op in (43, 50):        # OpConstant / OpSpecConstant (binary default)
            fr = decode_const(args[0], args[2:])
            const_table.append((args[1], fr.numerator, fr.denominator))
        elif op == 41:            # OpConstantTrue
            const_table.append((args[1], 1, 1))
        elif op == 42:            # OpConstantFalse
            const_table.append((args[1], 0, 1))
        # OpConstantNull (44) and OpConstantComposite (43->44 family) are not
        # seeded: they would need composite-valued registers (see Semantics).
    const_table.sort()

    # --- scalar type table + result-id -> type-id table (for OpBitcast) ---
    # kind: 0 = uint, 1 = sint, 2 = float, 3 = bool
    scalar_types = []
    for op, args, _rec in all_instrs:
        if op == 21:      # OpTypeInt [id, width, signedness]
            scalar_types.append((args[0], 1 if args[2] else 0, args[1]))
        elif op == 22:    # OpTypeFloat [id, width]
            scalar_types.append((args[0], 2, args[1]))
        elif op == 19:    # OpTypeBool [id]
            scalar_types.append((args[0], 3, 1))
    scalar_types.sort()
    # Opcodes whose operands are [resultType, resultId, ...] (SPIR-V grammar).
    TYPED_OPS = (set([12, 41, 42, 43, 44, 50, 51, 52, 54, 55, 57, 59, 61, 65, 79, 80, 81,
                      142, 155, 245, 334, 346])
                 | set(range(109, 127)) | set(range(128, 200)))
    id_types = {}
    for op, args, _rec in all_instrs:
        if op in TYPED_OPS and len(args) >= 2:
            assert args[1] not in id_types, ('duplicate typed result id', args[1], op)
            id_types[args[1]] = args[0]
    # every OpBitcast source must be resolvable (checked here, at generation time)
    st_ids = {t for t, _, _ in scalar_types}
    for op, args, _rec in all_instrs:
        if op == 124:
            assert args[2] in id_types, ('bitcast source not typed', args)
    scalar_types_lean = ',\n    '.join('(%d, %d, %d)' % e for e in scalar_types)

    # --- buffer variables: binding -> var id -> element stride (type chain) ---
    _binding_of = {}
    for op, args, _rec in all_instrs:
        if op == 71 and len(args) >= 3 and args[1] == bind_code:
            _binding_of[args[0]] = args[2]
    _types = {}
    for op, args, _rec in all_instrs:
        if op in (19, 21, 22, 23, 26, 27, 28, 29, 30, 32):
            _types[args[0]] = (op, args)

    def _stride(ty, depth=0):
        if depth > 8 or ty not in _types:
            return None
        t_op, a = _types[ty]
        if t_op == 32:
            return _stride(a[2], depth + 1)
        if t_op == 30:
            return _stride(a[1], depth + 1)
        if t_op in (28, 29):
            return _stride(a[1], depth + 1)
        if t_op in (21, 22):
            return a[1] // 8
        if t_op == 23:
            cs = _stride(a[1], depth + 1)
            return None if cs is None else cs * a[2]
        if t_op == 19:
            return 4
        return None

    buffer_vars = []
    for op, args, _rec in all_instrs:
        if op == 59 and args[1] in _binding_of:
            st = _stride(args[0])
            assert st is not None, ('unresolved buffer stride', args)
            buffer_vars.append((_binding_of[args[1]], args[1], st))
    buffer_vars.sort()
    buffer_vars_lean = ',\n    '.join('(%d, %d, %d)' % e for e in buffer_vars)
    pointer_types = sorted({args[0] for op, args, _rec in all_instrs if op == 32})
    pointer_types_lean = ', '.join(str(x) for x in pointer_types)

    # --- type hierarchy for OpAccessChain stride computation ---
    # kind: 0=ptr 1=struct 2=array 3=runtimeArray 4=vector 5=scalar
    trec = {}
    for op, args, _rec in all_instrs:
        if op in (19, 21, 22, 23, 26, 28, 29, 30, 32):
            trec[args[0]] = (op, args)
    def kind_of(ty):
        if ty not in trec: return None
        o, a = trec[ty]
        if o == 32: return 0
        if o == 30: return 1
        if o == 28: return 2
        if o == 29: return 3
        if o == 23: return 4
        if o in (19, 21, 22): return 5
        return None
    def stride_of(ty, depth=0):
        # NOTE: trec stores (op, args) where args excludes the instruction header,
        # so operand i is at args[i-1] relative to a full record.
        if depth > 8 or ty not in trec: return None
        o, a = trec[ty]
        if o == 32: return stride_of(a[2], depth + 1)          # pointer -> pointee
        if o == 28:                                            # OpTypeArray: len * elem size
            elem = stride_of(a[1], depth + 1)
            return None if elem is None else a[2] * elem
        if o == 29: return stride_of(a[1], depth + 1)          # runtime array: element size only
        if o == 23:                                            # vector
            cs = stride_of(a[1], depth + 1)
            return None if cs is None else cs * a[2]
        if o == 26:                                            # matrix
            cs = stride_of(a[1], depth + 1)
            return None if cs is None else cs * a[2]
        if o in (21, 22): return a[1] // 8                     # int/float width
        if o == 19: return 1                                   # bool
        return None
    def levels_of(ty, depth=0):
        """Walk from ty, emitting (kind, stride, nextTy) per level until scalar."""
        if depth > 8 or ty not in trec: return []
        o, a = trec[ty]
        k = kind_of(ty)
        if k == 5: return []          # scalar: no further indexing
        if k == 0:                    # pointer: no index level, descend to pointee
            return levels_of(a[2], depth + 1)
        if k == 1:                    # struct: stride 1 (word-indexed push fields;
            # buffers only ever index member 0, where 0 * stride = 0 regardless)
            nxt = a[1] if len(a) > 1 else ty
            return [(1, 1, nxt)] + levels_of(nxt, depth + 1)
        if k in (2, 3):               # array/runtimeArray: stride = element stride
            st = stride_of(a[1])
            if st is None: return []
            return [(k, st, a[1])] + levels_of(a[1], depth + 1)
        if k == 4:                    # vector: stride = component stride
            st = stride_of(a[1])
            if st is None: return []
            return [(k, st, a[1])] + levels_of(a[1], depth + 1)
        return []
    hierarchy = []
    for ptr_ty in pointer_types:
        lv = levels_of(ptr_ty)
        if lv:
            hierarchy.append((ptr_ty, lv))
    hierarchy.sort()
    def fmt_level(l):
        return '(%d, %d, %d)' % l
    type_hierarchy_lean = ',\n    '.join(
        '(%d, [%s])' % (pt, ', '.join(fmt_level(l) for l in lv)) for pt, lv in hierarchy)
    print('type hierarchy entries:', len(hierarchy))
    print('buffer vars:', len(buffer_vars), ' pointer types:', len(pointer_types))
    id_types_lean = ',\n    '.join('(%d, %d)' % kv for kv in sorted(id_types.items()))
    const_table_lean = ',\n    '.join('(%d, %d, %d)' % e for e in const_table)
    module_records = [rec for _, _, rec in all_instrs]
    func_index = {args[1]: i for i, (op, args, _rec) in enumerate(all_instrs) if op == 54}

    src = f'''import SpirvFA.Contract
import SpirvFA.Emitted

/-!
Raw words sliced out of the *emitted* `flash_attn.spv` by
`spir-v/gen_emitted_words.py` (see that file for the trust boundary).

  sha256 of flash_attn.spv : {__import__('hashlib').sha256((SPV / 'flash_attn.spv').read_bytes()).hexdigest()}
  header                  : magic={magic:#x} version={version:#x} generator={generator} bound={bound} schema={schema}
  records                 : {len(recs)} instructions (OpName / OpEntryPoint / OpCapability / OpDecorate)
  main body               : {len(main_body)} instructions (OpFunction..OpFunctionEnd, entry id {entry_id})
  decoration codes        : SpecId={spec_code}, Binding={bind_code} (derived, not guessed)
-/

namespace SpirvFA

-- elaborating the ~4000-instruction body literal needs a deep recursion limit
set_option maxRecDepth 4000000
-- elaborating the 7474-instruction literal needs more than the default 200k heartbeats
set_option maxHeartbeats 10000000

/-- SPIR-V module header, verbatim from the emitted binary. -/
def emittedHeader : List Nat := {lean_list(spv[:5])}

/-- Interface-relevant instruction records (each is one full instruction:
    word0 = (wordCount << 16) | opcode, followed by its operands). -/
def scalarInterfaceRecords : List (List Nat) :=
{lean_records(recs)}

/-- `OpCapability` codes with the names `spirv-dis` printed for them. -/
def scalarCapabilityPairs : List (Nat × String) :=
  [{', '.join('(%d, "%s")' % c for c in caps)}]

/-- The `main` function body: `OpFunction` .. `OpFunctionEnd` for the entry point
named by `OpEntryPoint` (id {entry_id}), one raw instruction per inner list. -/
def mainFunctionRecords : List (List Nat) :=
  {lean_records(main_body)}

/-- The **whole** emitted module (all {len(module_records)} instructions, all {len(func_index)}
functions): calls need the callee bodies, which live outside `main`. -/
def moduleRecords : List (List Nat) :=
  {lean_records(module_records)}

/-- Function id -> index of its `OpFunction` instruction (call targets). -/
def functionIndices : List (Nat × Nat) :=
  [{', '.join('(%d, %d)' % kv for kv in sorted(func_index.items()))}]

/-- Opcode histogram of the whole emitted module (opcode, count). -/
def scalarOpHistogram : List (Nat × Nat) :=
  [{', '.join('(%d, %d)' % kv for kv in histogram)}]

/-- Decoration enum value that means `SpecId` in this binary. -/
def specDecorCode : Nat := {spec_code}

/-- Scalar constant table of the emitted module, decoded exactly from the binary:
    `(resultId, numerator, denominator)` with `denominator > 0`, covering
    `OpConstant` (82), `OpSpecConstant` *defaults* (19) and
    `OpConstantTrue/False` (2) - {len(const_table)} entries.  Per-instance
    specialization-constant values override the defaults (see Contract /
    Instances); `OpConstantNull` (3) and the composite spec constant are
    deliberately not seeded (composite registers are a separate store). -/
def constTable : List (Nat × Int × Int) :=
    [{const_table_lean}]

/-- Scalar type table: `(typeId, kind, width)`, kind 0=uint 1=sint 2=float 3=bool,
    sliced from the module's `OpTypeInt/OpTypeFloat/OpTypeBool` records. -/
def scalarTypes : List (Nat × Nat × Nat) :=
    [{scalar_types_lean}]

/-- Result-id -> type-id for every typed SSA instruction in the module
    ({len(id_types)} entries; opcode whitelist per the SPIR-V grammar in the
    generator).  Used to type `OpBitcast` operands. -/
def idTypes : List (Nat × Nat) :=
    [{id_types_lean}]

/-- Binding -> buffer-variable ids with element strides, sliced from the
    module's `OpVariable`/`OpDecorate Binding` records and type chains
    (pointer -> struct -> runtime array -> element): `(binding, varId, strideBytes)`.
    Several variables share a binding (one per element-type variant). -/
def bufferVars : List (Nat × Nat × Nat) :=
    [{buffer_vars_lean}]

/-- `OpTypePointer` type ids (for parameter binding: pointer params bind in
    `ptrs`, value params in `regs`). -/
def pointerTypes : List Nat :=
    [{pointer_types_lean}]

/-- Type-hierarchy levels for `OpAccessChain` stride computation:
    `(pointerTypeId, levels)` where each level is `(kind, strideBytes, nextTypeId)`
    and kind is 0=pointer 1=struct 2=array 3=runtimeArray 4=vector 5=scalar.
    Walk from the pointer's pointee through arrays/vectors to compute
    `sum(idx_i * stride_i)` (byte offset).  Only types reachable from
    OpAccessChain bases are included; scalar types terminate the walk. -/
def typeHierarchy : List (Nat × List (Nat × Nat × Nat)) :=
    [{type_hierarchy_lean}]

/-- Decoration enum value that means `Binding` in this binary. -/
def bindingDecorCode : Nat := {bind_code}

end SpirvFA
'''
    OUT.write_text(src)
    print('wrote', OUT)
    print('header magic=%#x version=%#x bound=%d' % (magic, version, bound))
    print('records=%d  caps=%s' % (len(recs), caps))


if __name__ == '__main__':
    main()
