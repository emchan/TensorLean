/-
SPIR-V binary decoder - the front end of the importer.

`EmittedWords.lean` holds raw words sliced out of the *emitted* `flash_attn.spv`
by `spir-v/gen_emitted_words.py` (that script documents the trust boundary: it
only slices bytes, it does not interpret them).  Everything below - word-count
framing, opcode extraction, decoration operands, the entry-point string - is
decoded *here*, in Lean, and then checked against the facts in `Emitted.lean`
and the contract in `Contract.lean`.
-/
import SpirvFA.EmittedWords
import SpirvFA.Emitted
import SpirvFA.Contract

-- deciding the theorems below evaluates all 768 records
set_option maxRecDepth 1000000

namespace SpirvFA

/-- Instruction word count (high16 bits of word0). -/
def wcOf (w : Nat) : Nat := w / 65536

/-- Opcode (low16 bits of word0). -/
def opOf (w : Nat) : Nat := w % 65536

structure Instr where
  op : Nat
  args : List Nat
deriving Repr, DecidableEq

/-- Decode one instruction record.  The word count encoded in word0 must equal
the record length - this is exactly what validates the upstream byte slicing. -/
def decode (ws : List Nat) : Option Instr :=
  match ws with
  | []        => none
  | w :: rest =>
    if wcOf w = ws.length then some { op := opOf w, args := rest } else none

def decoded (rs : List (List Nat)) : List Instr := rs.filterMap decode

/-- OpCapability = 17. -/
def capabilitiesOf (rs : List (List Nat)) : List Nat :=
  (decoded rs).filterMap fun i => if i.op = 17 then i.args.head? else none

/-- SpecId decoration values (OpDecorate = 71). -/
def specIdsOf (rs : List (List Nat)) : List Nat :=
  (decoded rs).filterMap fun i =>
    match i.op, i.args with
    | 71, _ :: d :: v :: _ => if d = specDecorCode then some v else none
    | _, _ => none

/-- Binding decoration values. -/
def bindingsOf (rs : List (List Nat)) : List Nat :=
  (decoded rs).filterMap fun i =>
    match i.op, i.args with
    | 71, _ :: d :: v :: _ => if d = bindingDecorCode then some v else none
    | _, _ => none

/-- ASCII chars of one word, little-endian (SPIR-V string encoding). -/
def charsOfWord (w : Nat) : List Char :=
  [Char.ofNat (w % 256), Char.ofNat ((w / 256) % 256),
   Char.ofNat ((w / 65536) % 256), Char.ofNat ((w / 16777216) % 256)]

private def takeChars : List Char → List Char
  | []        => []
  | c :: cs   => if c = Char.ofNat 0 then [] else c :: takeChars cs

/-- Decode a NUL-terminated string packed across words. -/
def strOfWords : List Nat → List Char
  | []      => []
  | w :: rest =>
    let cs := charsOfWord w
    let pre := takeChars cs
    if cs.contains (Char.ofNat 0) then pre else pre ++ strOfWords rest

/-- OpEntryPoint = 15: operands are (executionModel, entryId, name..., iface...). -/
def entryOf (rs : List (List Nat)) : Option (Nat × String) :=
  ((decoded rs).filterMap fun i =>
    if i.op = 15 then
      match i.args with
      | m :: _ :: rest => some (m, String.ofList (strOfWords rest))
      | _              => none
    else none).head?

/-! ### Checks against the emitted module -/

theorem header_magic : emittedHeader.head? = some 0x07230203 := by decide

/-- The emitted module is SPIR-V 1.5, matching `--target-env vulkan1.2`
(and `spirv-dis`'s own "Target: SPIR-V 1.5"). -/
theorem header_version : emittedHeader[1]? = some 0x00010500 := by decide

/-- Every sliced record is a well-formed instruction: its word count agrees
with its length.  This is the parser's own consistency check on the bytes. -/
theorem all_records_well_formed :
    (scalarInterfaceRecords.filterMap decode).length = scalarInterfaceRecords.length := by
  decide

theorem scalar_caps_from_binary :
    capabilitiesOf scalarInterfaceRecords = scalarCapabilityPairs.map Prod.fst := by decide

/-- The names Lean decodes out of `OpCapability` agree with the names
`spirv-dis` printed for the same module (`Emitted.lean`). -/
theorem scalar_caps_names_agree :
    scalarCapabilityPairs.map Prod.snd = scalarCapabilities := by decide

/-- The emitted module declares exactly the18 specialization constants of the
contract, and nothing outside them. -/
theorem scalar_spec_ids_within_contract :
    ∀ i ∈ List.range 18, i ∈ specIdsOf scalarInterfaceRecords := by decide

theorem scalar_spec_ids_no_extras :
    ∀ x ∈ specIdsOf scalarInterfaceRecords, x ∈ List.range 18 := by decide

/-- ... hence the set of emitted SpecIds is exactly `specConstantIds`. -/
theorem scalar_spec_ids_from_contract :
    ∀ i ∈ specConstantIds, i ∈ specIdsOf scalarInterfaceRecords := by decide

theorem scalar_spec_ids_set :
    ∀ i, i ∈ specIdsOf scalarInterfaceRecords ↔ i ∈ specConstantIds := by
  intro i
  exact ⟨fun h => scalar_spec_ids_no_extras i h,
         fun h => scalar_spec_ids_from_contract i h⟩

/-- The emitted descriptor bindings are exactly the contract's0..9. -/
theorem scalar_bindings_within_contract :
    ∀ b ∈ List.range 10, b ∈ bindingsOf scalarInterfaceRecords := by decide

theorem scalar_bindings_no_extras :
    ∀ b ∈ bindingsOf scalarInterfaceRecords, b ∈ List.range 10 := by decide

theorem scalar_bindings_from_contract :
    ∀ b ∈ scalarBindings, b ∈ bindingsOf scalarInterfaceRecords := by decide

theorem scalar_bindings_set :
    ∀ b, b ∈ bindingsOf scalarInterfaceRecords ↔ b ∈ scalarBindings := by
  intro b
  exact ⟨fun h => scalar_bindings_no_extras b h,
         fun h => scalar_bindings_from_contract b h⟩

/-- Entry point: execution model `GLCompute = 5`, name `"main"` - matching
`OpEntryPoint GLCompute %main "main"` in the disassembly. -/
theorem scalar_entry_is_compute_main :
    entryOf scalarInterfaceRecords = some (5, "main") := by decide

/-- The seven capabilities of the emitted module. -/
theorem scalar_caps_exact :
    capabilitiesOf scalarInterfaceRecords = [1, 9, 39, 61, 62, 65, 4433] := by decide

end SpirvFA
