import SpirvFA.Tolerance
import SpirvFA.Functional
import SpirvFA.Semantics
import SpirvFA.Cm2Instance
import SpirvFA.Lanes
import SpirvFA.CoopMatBridge
import SpirvFA.CoopMatModel
import SpirvFA.AuditClasses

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

-- ============================================================================
-- Audit-tier bug classes (A1-A5, H1-H7) — `SpirvFA/AuditClasses.lean`.
-- Each discovery theorem is a machine-checked divergence between the shipped
-- code's law and its intended law; all must be sorryAx-free.
-- ============================================================================

-- §1 mask-constant class (A1 SageAttention, H3 triton tutorial)
#check @SpirvFA.softmax_add_const
#print axioms SpirvFA.softmax_add_const
#check @SpirvFA.a1_fully_masked_row_is_uniform
#print axioms SpirvFA.a1_fully_masked_row_is_uniform
#check @SpirvFA.a1_fully_masked_row_output_not_spec_zero
#print axioms SpirvFA.a1_fully_masked_row_output_not_spec_zero

-- §2 bound/tail class (A2 k_scale OOB, H2 epilogue; cf. B4)
#check @SpirvFA.a2_k_scale_oob
#print axioms SpirvFA.a2_k_scale_oob
#check @SpirvFA.h2_epilogue_store_past_buffer
#print axioms SpirvFA.h2_epilogue_store_past_buffer
#check @SpirvFA.h2_epilogue_oob_batch_aliases_next_head
#print axioms SpirvFA.h2_epilogue_oob_batch_aliases_next_head
#check @SpirvFA.h2_epilogue_oob_row_aliases_next_batch
#print axioms SpirvFA.h2_epilogue_oob_row_aliases_next_batch

-- §3 validation class (A3, H7)
#check @SpirvFA.a3_validation_gap
#print axioms SpirvFA.a3_validation_gap
#check @SpirvFA.h7_validation_gap
#print axioms SpirvFA.h7_validation_gap
#check @SpirvFA.a3_decode_mask_divergence
#print axioms SpirvFA.a3_decode_mask_divergence
#check @SpirvFA.a3_counts_differ
#print axioms SpirvFA.a3_counts_differ

-- §4 stride/view class (A4)
#check @SpirvFA.a4_guard_admits_negative
#print axioms SpirvFA.a4_guard_admits_negative
#check @SpirvFA.a4_negative_dim_never_fires
#print axioms SpirvFA.a4_negative_dim_never_fires
#check @SpirvFA.a4_buggy_rotation_matches_repro
#print axioms SpirvFA.a4_buggy_rotation_matches_repro
#check @SpirvFA.a4_buggy_ne_intended
#print axioms SpirvFA.a4_buggy_ne_intended

-- §5 undefined-input class (A5)
#check @SpirvFA.a5_undefined_lane_changes_scale
#print axioms SpirvFA.a5_undefined_lane_changes_scale

-- §6 precision-contract class (H4)
#check @SpirvFA.h4_asymmetry
#print axioms SpirvFA.h4_asymmetry
#check @SpirvFA.h4_control_exact
#print axioms SpirvFA.h4_control_exact

-- §7 identity/cache-key class (H1)
#check @SpirvFA.h1_key_omits_stage
#print axioms SpirvFA.h1_key_omits_stage
#check @SpirvFA.h1_fix_injective_stage
#print axioms SpirvFA.h1_fix_injective_stage

-- §8 support-matrix class (H5)
#check @SpirvFA.h5_support_gap
#print axioms SpirvFA.h5_support_gap
#check @SpirvFA.h5_fix_consistency
#print axioms SpirvFA.h5_fix_consistency

-- §9 hardware-budget class (H6)
#check @SpirvFA.h6_oor_on_consumer
#print axioms SpirvFA.h6_oor_on_consumer
#check @SpirvFA.h6_datacenter_fits
#print axioms SpirvFA.h6_datacenter_fits
#check @SpirvFA.h6_stage_scales_budget
#print axioms SpirvFA.h6_stage_scales_budget
