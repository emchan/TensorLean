; B2 mechanism-decomposition probe (FINDINGS §8.15 residue).
;
; Measures the three suspect instructions of the flash-attention normalize path
; as explicit functions of the input, decoupled from each other:
;
;   ch0 (out f32 word idx)        : y = 1.0f/x          (OpFDiv %float)
;   ch3 (out f32 word N+idx)      : f32(f16mul(Of,f16(y)))  (OpVectorTimesScalar
;                                     v4half, same shape as flash_attn.spv's
;                                     Of *= half(Lfrcp); end-to-end check)
;   convx (out f16 idx)           : f16(x)              (OpFConvert of the input,
;                                     stored AS f16 -- widening to f32 would let the
;                                     compiler fold the round-trip away, see FINDINGS)
;   convy (out f16 N+idx)         : f16(y)             (OpFConvert of the quotient)
;
; x comes from binding 1 (K buffer, f32), Of from binding 2 (V buffer, f16).
; Output block (binding 5): member 0 = f32 runtime array (Offset 0, 2N words),
; member 1 = f16 runtime array (Offset 8N bytes, 2N halfs). N = 4096.
;
; NOTE: f16 runtime arrays need ArrayStride 2; f32 arrays stride 4.
; Build: spirv-as --target-env vulkan1.2 -o probe_rcp.spv probe_rcp.s && spirv-val probe_rcp.spv
                                   OpCapability Shader
                                   OpCapability Float16
                              %glsl450 = OpExtInstImport "GLSL.std.450"
                                   OpMemoryModel Logical GLSL450
                                   OpEntryPoint GLCompute %main "main" %in_var %v_var %out_var %gid_var
                                   OpExecutionMode %main LocalSize 256 1 1
OpDecorate %in_st Block
OpMemberDecorate %in_st 0 Offset 0
OpDecorate %in_var Binding 1
OpDecorate %in_var DescriptorSet 0
OpDecorate %v_st Block
OpMemberDecorate %v_st 0 Offset 0
OpDecorate %v_var Binding 2
OpDecorate %v_var DescriptorSet 0
OpDecorate %out_st Block
OpMemberDecorate %out_st 0 Offset 0
OpMemberDecorate %out_st 1 Offset 32768
OpMemberDecorate %out_st 2 Offset 49152
OpDecorate %out_var Binding 5
OpDecorate %out_var DescriptorSet 0
OpDecorate %gid_var BuiltIn GlobalInvocationId
OpDecorate %in_rt ArrayStride 4
OpDecorate %v_rt ArrayStride 2
OpDecorate %out_frt ArrayStride 4
OpDecorate %out_hrt ArrayStride 2
OpDecorate %out_frt2 ArrayStride 4
                                   %float   = OpTypeFloat 32
                                    %half   = OpTypeFloat 16
                                    %uint   = OpTypeInt 32 0
                                   %v3uint  = OpTypeVector %uint 3
                                    %voidty = OpTypeVoid
                                      %fn   = OpTypeFunction %voidty
                                   %v4half = OpTypeVector %half 4
                                    %in_rt = OpTypeRuntimeArray %float
                                     %in_st = OpTypeStruct %in_rt
                                    %v_rt  = OpTypeRuntimeArray %half
                                     %v_st  = OpTypeStruct %v_rt
                                   %out_frt = OpTypeRuntimeArray %float
                                   %out_hrt = OpTypeRuntimeArray %half
                                  %out_frt2 = OpTypeRuntimeArray %float
                                   %out_st = OpTypeStruct %out_frt %out_hrt %out_frt2
                                  %sbf_f    = OpTypePointer StorageBuffer %float
                                  %sbf_h    = OpTypePointer StorageBuffer %half
                                   %sbf_ist  = OpTypePointer StorageBuffer %in_st
                                   %sbf_vst  = OpTypePointer StorageBuffer %v_st
                                  %sbf_ost  = OpTypePointer StorageBuffer %out_st
                                  %inp_v3   = OpTypePointer Input %v3uint
                                   %in_var = OpVariable %sbf_ist StorageBuffer
                                   %v_var = OpVariable %sbf_vst StorageBuffer
                                  %out_var = OpVariable %sbf_ost StorageBuffer
                                  %gid_var = OpVariable %inp_v3 Input
                                  %uint_0 = OpConstant %uint 0
                                  %uint_1 = OpConstant %uint 1
                                  %uint_2 = OpConstant %uint 2
                                  %uint_4096 = OpConstant %uint 4096
                                 %float_1 = OpConstant %float 1.0
                                   %main = OpFunction %voidty None %fn
                                  %entry = OpLabel
                                   %gid  = OpLoad %v3uint %gid_var
                                   %idx  = OpCompositeExtract %uint %gid 0
                                   ; x = K[idx]
                                   %xp   = OpAccessChain %sbf_f %in_var %uint_0 %idx
                                   %x    = OpLoad %float %xp
                                   ; y = 1.0f / x  (OpFDiv, same form as flash_attn.spv)
                                   %y    = OpFDiv %float %float_1 %x
                                   ; ch0: out_f32[idx] = y
                                   %o0   = OpAccessChain %sbf_f %out_var %uint_0 %idx
                                           OpStore %o0 %y
                                   ; ch3: out_f32[N+idx] = f32(f16mul(Of, f16(y)))
                                   %z    = OpFConvert %half %y
                                   %vp   = OpAccessChain %sbf_h %v_var %uint_0 %idx
                                   %ofh  = OpLoad %half %vp
                                   %of4  = OpCompositeConstruct %v4half %ofh %ofh %ofh %ofh
                                   %p4   = OpVectorTimesScalar %v4half %of4 %z
                                   %pc   = OpCompositeExtract %half %p4 0
                                   %pw   = OpFConvert %float %pc
                                   %i3   = OpIAdd %uint %idx %uint_4096
                                   %o3   = OpAccessChain %sbf_f %out_var %uint_0 %i3
                                           OpStore %o3 %pw
                                   ; convx: out_f16[idx] = f16(x)   (stored as f16!)
                                   %z2   = OpFConvert %half %x
                                   %cpx  = OpAccessChain %sbf_h %out_var %uint_1 %idx
                                           OpStore %cpx %z2
                                   ; convy: out_f16[N+idx] = f16(y) (stored as f16!)
                                   %cpy  = OpAccessChain %sbf_h %out_var %uint_1 %i3
                                           OpStore %cpy %z
                                   ; e2: out member2 word idx = Exp2(x)  (GLSL.std.450,
                                   ; same instruction the FA shader uses for Pf)
                                   %e2   = OpExtInst %float %glsl450 Exp2 %x
                                   %e2p  = OpAccessChain %sbf_f %out_var %uint_2 %idx
                                           OpStore %e2p %e2
                                   OpReturn
                                   OpFunctionEnd
