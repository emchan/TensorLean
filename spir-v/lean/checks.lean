import SpirvFA.Tolerance
import SpirvFA.Functional
import SpirvFA.Semantics
import SpirvFA.Cm2Instance
import SpirvFA.Lanes
import SpirvFA.CoopMatBridge
import SpirvFA.CoopMatModel

/-! Per-bug verification checks for `proof-first-principles.md` §0.8.
Run (inside a container with the pinned toolchain, from `spir-v/lean/`):

    lake build
    lake env lean checks.lean

Expected output is recorded verbatim in the document. -/

-- B1: emitted binary implements the model (four concrete instances)
#check @SpirvFA.emittedImplementsModel_canonical
#check @SpirvFA.emittedImplementsModel_row2
#check @SpirvFA.emittedImplementsModel_nvidiaScalar_canonical
#check @SpirvFA.emittedImplementsModel_nvidiaScalar_row2
#print axioms SpirvFA.emittedImplementsModel_canonical
#print axioms SpirvFA.emittedImplementsModel_row2
#print axioms SpirvFA.emittedImplementsModel_nvidiaScalar_canonical
#print axioms SpirvFA.emittedImplementsModel_nvidiaScalar_row2

-- B1 chain: model math is correct attention
#check @SpirvFA.RunModel_eq_SpecFA_concrete
#print axioms SpirvFA.RunModel_eq_SpecFA_concrete

-- B3: whole emitted module completes under zero memory
#check @SpirvFA.whole_module_degenerate_done
#print axioms SpirvFA.whole_module_degenerate_done

-- B4: the overrun precondition is the theorem
#check @SpirvFA.cm2_columns_exceed_kv
#check @SpirvFA.cm2_columns_exact_kv
#print axioms SpirvFA.cm2_columns_exceed_kv
#print axioms SpirvFA.cm2_columns_exact_kv

-- Supporting: SIMT / barrier / coopmat layers (cm2 campaign)
#check @SpirvFA.butterfly8_sums_all
#print axioms SpirvFA.butterfly8_sums_all
#check @SpirvFA.wgStore_not_yet_visible
#print axioms SpirvFA.wgStore_not_yet_visible
#check @SpirvFA.wgBarrier_makes_visible
#print axioms SpirvFA.wgBarrier_makes_visible
#check @SpirvFA.stageFill_barrier_reads
#print axioms SpirvFA.stageFill_barrier_reads
#check @SpirvFA.mulAddKHR_eq
#print axioms SpirvFA.mulAddKHR_eq
#check @SpirvFA.fragRun_normalized
#print axioms SpirvFA.fragRun_normalized
#check @SpirvFA.coopMatOp_opcodes_modelled
#print axioms SpirvFA.coopMatOp_opcodes_modelled
#check @SpirvFA.cm2_sites_all_modelled
#print axioms SpirvFA.cm2_sites_all_modelled
