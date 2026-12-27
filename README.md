<p align="center">
  <img alt="TensorLean: Formal Verification of Production GPU Kernels" src="assets/tensorlean-banner.png#gh-light-mode-only" width="71%">
  <img alt="TensorLean: Formal Verification of Production GPU Kernels" src="assets/tensorlean-banner-dark.png#gh-dark-mode-only" width="71%">
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.05654"><b>Paper</b></a> &nbsp;·&nbsp;
  <a href="https://tensorlean.ai"><b>Blog</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/TensorLean/TensorLean.proof"><b>Proofs</b></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/gxyang/TensorLean"><b>Hugging Face</b></a>
</p>

---

TensorLean is the first framework for formally verifying production GPU kernels. Developers write a kernel's tensor-level specification, and TensorLean proves that the kernel's PTX code is data-race free, terminates, and is functionally correct against the specification within floating-point tolerance, on every input that satisfies the specification's preconditions and in every execution.

## Release

This repository contains TensorLean's Lean 4 PTX semantics, kernel specifications, and exported proofs:

- [`lean/`](lean) — PTX operational semantics and proof-checking core.
- [`specs/`](specs) — Tensor-level kernel specifications.
- [`proofs/`](https://github.com/TensorLean/TensorLean.proof) — Exported Lean 4 proofs.

```bash
git clone --recurse-submodules https://github.com/TensorLean/TensorLean.git
cd TensorLean
lake -d lean exe cache get
python3 proofs/tools/verify.py --build
```

## Verified Kernels and Libraries

In our [paper](https://arxiv.org/abs/2612.05654), TensorLean evaluated all 143 kernels (2,078 instances) across five production GPU kernel libraries, proving 1,180 instances correct and finding 66 unique bugs across 888 instances. Exported Lean 4 certificates are in [`TensorLean.proof`](https://github.com/TensorLean/TensorLean.proof).

| Library | Kernels | Instances | Proved Correct | Buggy Instances | Unique Bugs |
|---|---:|---:|---:|---:|---:|
| [FlashAttention‑4](https://github.com/Dao-AILab/flash-attention) | 23 | 24 | 11 | 13 | 10 |
| [FlashAttention‑3](https://github.com/Dao-AILab/flash-attention) | 6 | 131 | 36 | 95 | 14 |
| [FlashAttention‑2](https://github.com/Dao-AILab/flash-attention) | 6 | 91 | 20 | 71 | 19 |
| [DeepSeek DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) | 20 | 70 | 40 | 20 | 8 |
| [LinkedIn Liger Kernel](https://github.com/linkedin/Liger-Kernel) | 88 | 1,762 | 1,073 | 689 | 15 |
| Total | 143 | 2,078 | 1,180 | 888 | 66 |

## Correctness Bugs Found During Verification

Below, we share 132 correctness bugs found during verification with TensorLean across FlashAttention-2/-3/-4, DeepGEMM, FlashInfer, Liger Kernel, Triton, TileLang, and TileOPs. All have been reported to developers.

| Library | Kernel | Unique Bugs Found (132 Total) |
|---|---|---|
| [FlashAttention‑4](https://github.com/Dao-AILab/flash-attention) | FlashAttentionForwardSm90 | [#3165](https://github.com/Dao-AILab/flash-attention/issues/3165), [#3166](https://github.com/Dao-AILab/flash-attention/issues/3166) |
|  | FlashAttentionForwardSm100 | [#3258](https://github.com/Dao-AILab/flash-attention/pull/3258), [#3261](https://github.com/Dao-AILab/flash-attention/issues/3261) |
|  | FlashAttentionMLAForward1CtaSm100 | [#3262](https://github.com/Dao-AILab/flash-attention/issues/3262) |
|  | FlashAttentionMLAForwardSm100 / FlashAttentionSparseMLABackwardSm100 | [#3264](https://github.com/Dao-AILab/flash-attention/issues/3264) |
|  | FlashAttentionBackwardSm100 / FlashAttentionMLAForward\*Sm100 | [#3197](https://github.com/Dao-AILab/flash-attention/issues/3197) |
|  | dKGemmKernel | [#3208](https://github.com/Dao-AILab/flash-attention/pull/3208) |
|  | dQdQvGemmKernelH64 | [#3260](https://github.com/Dao-AILab/flash-attention/issues/3260) |
|  | compute\_block\_sparsity | [#3195](https://github.com/Dao-AILab/flash-attention/issues/3195) / [#3196](https://github.com/Dao-AILab/flash-attention/pull/3196) |
| [FlashAttention‑3](https://github.com/Dao-AILab/flash-attention) | FlashAttnFwdSm90 | [#3014](https://github.com/Dao-AILab/flash-attention/issues/3014) / [#3015](https://github.com/Dao-AILab/flash-attention/pull/3015), [#3136](https://github.com/Dao-AILab/flash-attention/issues/3136) / [#3137](https://github.com/Dao-AILab/flash-attention/pull/3137), [#3142](https://github.com/Dao-AILab/flash-attention/issues/3142), [#3193](https://github.com/Dao-AILab/flash-attention/issues/3193), [#3269](https://github.com/Dao-AILab/flash-attention/issues/3269) |
|  | FlashAttnFwdCombine | [#3104](https://github.com/Dao-AILab/flash-attention/issues/3104) / [#3105](https://github.com/Dao-AILab/flash-attention/pull/3105), [#3138](https://github.com/Dao-AILab/flash-attention/issues/3138), [#3192](https://github.com/Dao-AILab/flash-attention/issues/3192), [#3194](https://github.com/Dao-AILab/flash-attention/issues/3194), [#3243](https://github.com/Dao-AILab/flash-attention/issues/3243) |
|  | FlashAttnBwdSm90 | [#3151](https://github.com/Dao-AILab/flash-attention/issues/3151) / [#3152](https://github.com/Dao-AILab/flash-attention/pull/3152), [#3236](https://github.com/Dao-AILab/flash-attention/issues/3236) / [#3237](https://github.com/Dao-AILab/flash-attention/pull/3237) |
|  | FlashAttnFwd\* / FlashAttnBwd\* | [#3270](https://github.com/Dao-AILab/flash-attention/pull/3270) |
|  | prepare\_varlen\_num\_blocks\_kernel | [#3184](https://github.com/Dao-AILab/flash-attention/issues/3184) |
| [FlashAttention‑2](https://github.com/Dao-AILab/flash-attention) | flash\_fwd\_kernel / flash\_fwd\_splitkv\_kernel | [#3001](https://github.com/Dao-AILab/flash-attention/pull/3001), [#3075](https://github.com/Dao-AILab/flash-attention/issues/3075), [#3096](https://github.com/Dao-AILab/flash-attention/issues/3096), [#3097](https://github.com/Dao-AILab/flash-attention/issues/3097), [#3191](https://github.com/Dao-AILab/flash-attention/issues/3191), [#3257](https://github.com/Dao-AILab/flash-attention/issues/3257), [#3259](https://github.com/Dao-AILab/flash-attention/issues/3259), [#3266](https://github.com/Dao-AILab/flash-attention/issues/3266), [#3267](https://github.com/Dao-AILab/flash-attention/issues/3267) |
|  | flash\_fwd\_splitkv\_kernel | [#3004](https://github.com/Dao-AILab/flash-attention/pull/3004), [#3039](https://github.com/Dao-AILab/flash-attention/issues/3039) / [#3040](https://github.com/Dao-AILab/flash-attention/pull/3040), [#3239](https://github.com/Dao-AILab/flash-attention/issues/3239), [#3246](https://github.com/Dao-AILab/flash-attention/issues/3246) |
|  | flash\_fwd\_splitkv\_combine\_kernel | [#3190](https://github.com/Dao-AILab/flash-attention/issues/3190), [#3245](https://github.com/Dao-AILab/flash-attention/issues/3245) |
|  | flash\_bwd\_\* | [#3238](https://github.com/Dao-AILab/flash-attention/issues/3238), [#3278](https://github.com/Dao-AILab/flash-attention/issues/3278), [#3279](https://github.com/Dao-AILab/flash-attention/issues/3279) |
|  | flash\_fwd\_\* / flash\_bwd\_\* | [#3162](https://github.com/Dao-AILab/flash-attention/issues/3162) |
| [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) | sm90\_fp8\_gemm\_1d2d | [#476](https://github.com/deepseek-ai/DeepGEMM/issues/476) / [#477](https://github.com/deepseek-ai/DeepGEMM/pull/477) |
|  | sm90\_\*\_m\_grouped\_gemm\_nt\_masked | [#514](https://github.com/deepseek-ai/DeepGEMM/issues/514) / [#515](https://github.com/deepseek-ai/DeepGEMM/pull/515) |
|  | sm90/sm100\_tf32\_hc\_prenorm\_gemm | [#532](https://github.com/deepseek-ai/DeepGEMM/pull/532) |
|  | sm90\_fp8\_mqa\_logits / sm90\_fp8\_paged\_mqa\_logits | [#524](https://github.com/deepseek-ai/DeepGEMM/issues/524), [#530](https://github.com/deepseek-ai/DeepGEMM/issues/530) |
|  | sm100\_fp8\_fp4\_mqa\_logits / sm100\_fp8\_fp4\_paged\_mqa\_logits | [#528](https://github.com/deepseek-ai/DeepGEMM/issues/528) |
|  | sm90\_\* | [#547](https://github.com/deepseek-ai/DeepGEMM/issues/547) |
|  | sm100\_{bf16,fp8\_fp4}\_mega\_moe\_inference | [#595](https://github.com/deepseek-ai/DeepGEMM/pull/595), [#596](https://github.com/deepseek-ai/DeepGEMM/pull/596), [#599](https://github.com/deepseek-ai/DeepGEMM/pull/599), [#600](https://github.com/deepseek-ai/DeepGEMM/pull/600), [#601](https://github.com/deepseek-ai/DeepGEMM/pull/601), [#602](https://github.com/deepseek-ai/DeepGEMM/issues/602), [#606](https://github.com/deepseek-ai/DeepGEMM/issues/606) |
|  | smxx\_layout | [#490](https://github.com/deepseek-ai/DeepGEMM/issues/490), [#518](https://github.com/deepseek-ai/DeepGEMM/issues/518) |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer) | BatchPrefillWith\*KVCacheKernel | [#11299](https://github.com/flashinfer-ai/flashinfer/issues/11299), [#11300](https://github.com/flashinfer-ai/flashinfer/issues/11300), [#11327](https://github.com/flashinfer-ai/flashinfer/issues/11327), [#11393](https://github.com/flashinfer-ai/flashinfer/issues/11393) |
|  | BatchDecodeWithPagedKVCacheKernel | [#11350](https://github.com/flashinfer-ai/flashinfer/issues/11350), [#11352](https://github.com/flashinfer-ai/flashinfer/issues/11352), [#11353](https://github.com/flashinfer-ai/flashinfer/issues/11353), [#11354](https://github.com/flashinfer-ai/flashinfer/issues/11354), [#11355](https://github.com/flashinfer-ai/flashinfer/issues/11355), [#11356](https://github.com/flashinfer-ai/flashinfer/issues/11356), [#11357](https://github.com/flashinfer-ai/flashinfer/issues/11357), [#11359](https://github.com/flashinfer-ai/flashinfer/issues/11359), [#11360](https://github.com/flashinfer-ai/flashinfer/issues/11360) |
|  | MergeState\*Kernel | [#11394](https://github.com/flashinfer-ai/flashinfer/issues/11394), [#11395](https://github.com/flashinfer-ai/flashinfer/issues/11395) |
|  | FMHACutlassSM100 / plan\_kernel | [#11330](https://github.com/flashinfer-ai/flashinfer/issues/11330), [#11335](https://github.com/flashinfer-ai/flashinfer/issues/11335) |
|  | qkv\_tma\_setup\_prefill | [#11333](https://github.com/flashinfer-ai/flashinfer/issues/11333) |
|  | qkv\_tma\_setup\_decode | [#11334](https://github.com/flashinfer-ai/flashinfer/issues/11334) |
|  | cutlass\_mla\_decode | [#11240](https://github.com/flashinfer-ai/flashinfer/issues/11240) |
|  | ConcatMLAKKernel | [#11243](https://github.com/flashinfer-ai/flashinfer/issues/11243) |
|  | msa\_sparse\_attention | [#11341](https://github.com/flashinfer-ai/flashinfer/issues/11341) |
|  | nvfp4\_quantize\_append\_sparse\_mla\_cache | [#11302](https://github.com/flashinfer-ai/flashinfer/pull/11302) |
|  | NVFP4QuantizeAppendPagedKV\*CacheKernel | [#11364](https://github.com/flashinfer-ai/flashinfer/issues/11364), [#11365](https://github.com/flashinfer-ai/flashinfer/issues/11365) |
|  | OnlineSoftmax\*Kernel | [#11396](https://github.com/flashinfer-ai/flashinfer/issues/11396), [#11397](https://github.com/flashinfer-ai/flashinfer/issues/11397) |
|  | TopKTopPSamplingFromProbKernel / \*SamplingFromProbKernel | [#11340](https://github.com/flashinfer-ai/flashinfer/issues/11340), [#11384](https://github.com/flashinfer-ai/flashinfer/issues/11384) |
|  | SamplingFromLogitsKernel | [#11398](https://github.com/flashinfer-ai/flashinfer/issues/11398) |
|  | RadixTopK\*Kernel / FilteredTopKUnifiedKernel | [#11382](https://github.com/flashinfer-ai/flashinfer/issues/11382), [#11383](https://github.com/flashinfer-ai/flashinfer/issues/11383), [#11387](https://github.com/flashinfer-ai/flashinfer/issues/11387), [#11388](https://github.com/flashinfer-ai/flashinfer/issues/11388), [#11389](https://github.com/flashinfer-ai/flashinfer/issues/11389) |
|  | compute\_sm100\_cutlass\_group\_gemm\_args | [#11241](https://github.com/flashinfer-ai/flashinfer/issues/11241) |
|  | fp8\_blockscale\_gemm\_sm90 | [#11345](https://github.com/flashinfer-ai/flashinfer/issues/11345) |
|  | computeStridesTmaWarpSpecializedKernel | [#11316](https://github.com/flashinfer-ai/flashinfer/pull/11316), [#11319](https://github.com/flashinfer-ai/flashinfer/issues/11319) |
|  | alphamoe\_nvfp4\_{aligned,routed}\_moe | [#11326](https://github.com/flashinfer-ai/flashinfer/issues/11326), [#11342](https://github.com/flashinfer-ai/flashinfer/issues/11342) |
|  | moe\_hash\_topk\_fused | [#11346](https://github.com/flashinfer-ai/flashinfer/issues/11346) |
|  | allToAllMetadataDevice / moveIndiceDevice | [#11344](https://github.com/flashinfer-ai/flashinfer/issues/11344) |
|  | selective\_state\_update | [#11239](https://github.com/flashinfer-ai/flashinfer/issues/11239), [#11303](https://github.com/flashinfer-ai/flashinfer/pull/11303), [#11317](https://github.com/flashinfer-ai/flashinfer/issues/11317), [#11328](https://github.com/flashinfer-ai/flashinfer/issues/11328), [#11337](https://github.com/flashinfer-ai/flashinfer/issues/11337), [#11339](https://github.com/flashinfer-ai/flashinfer/issues/11339), [#11343](https://github.com/flashinfer-ai/flashinfer/issues/11343) |
|  | fused\_dit\_\* | [#11242](https://github.com/flashinfer-ai/flashinfer/issues/11242), [#11318](https://github.com/flashinfer-ai/flashinfer/issues/11318) |
| [Triton](https://github.com/triton-lang/triton) | \_upcast\_from\_mxfp | [#12226](https://github.com/triton-lang/triton/pull/12226) |
| [TileLang](https://github.com/tile-ai/tilelang) | chunk\_intra\_token\_parallel | [#2699](https://github.com/tile-ai/tilelang/issues/2699) / [#2700](https://github.com/tile-ai/tilelang/pull/2700) |
|  | deepseek\_nsa\_mean\_pooling\_fwd | [#2703](https://github.com/tile-ai/tilelang/issues/2703) |
| [Liger Kernel](https://github.com/linkedin/Liger-Kernel) | \_attn\_res\_{fwd,bwd}\_kernel | [#1733](https://github.com/linkedin/Liger-Kernel/issues/1733) |
|  | \_mask\_{fwd,bwd}\_kernel | [#1659](https://github.com/linkedin/Liger-Kernel/issues/1659) |
|  | \_neighborhood\_mask\_kernel | [#1728](https://github.com/linkedin/Liger-Kernel/issues/1728) |
|  | \_triton\_rope | [#1730](https://github.com/linkedin/Liger-Kernel/issues/1730) |
|  | \_qwen2vl\_mrope\_kernel | [#1693](https://github.com/linkedin/Liger-Kernel/issues/1693) |
|  | \_softmax\_multi\_block\_forward\_kernel | [#1525](https://github.com/linkedin/Liger-Kernel/pull/1525) |
|  | \_group\_norm\_\*\_kernel | [#1692](https://github.com/linkedin/Liger-Kernel/issues/1692) |
|  | \_mhc\_\*\_sinkhorn\_\*\_kernel | [#1729](https://github.com/linkedin/Liger-Kernel/issues/1729) |
|  | liger\_cross\_entropy\_kernel / group\_norm / kl\_div / jsd | [#1573](https://github.com/linkedin/Liger-Kernel/issues/1573) |
|  | liger\_cross\_entropy\_kernel / fused\_ce\_tvd / grpo | [#1660](https://github.com/linkedin/Liger-Kernel/issues/1660) |
|  | liger\_vocab\_parallel\_ce\_{forward,backward}\_kernel | [#1661](https://github.com/linkedin/Liger-Kernel/issues/1661) |
|  | \_swiglu\_kernel\_\* | [#1658](https://github.com/linkedin/Liger-Kernel/issues/1658) |
|  | matmul\_kernel (mm\_int8int2.py) | [#1727](https://github.com/linkedin/Liger-Kernel/issues/1727) |
|  | fused\_moe\_kernels.py | [#1731](https://github.com/linkedin/Liger-Kernel/issues/1731) |
|  | embedding\_{forward,backward}\_kernel | [#1570](https://github.com/linkedin/Liger-Kernel/issues/1570) |
| [TileOPs](https://github.com/tile-ai/TileOPs) | BatchNormFwdTrainKernel | [#1727](https://github.com/tile-ai/TileOPs/issues/1727) / [#1728](https://github.com/tile-ai/TileOPs/pull/1728) |
|  | EngramGateConvBwdKernel | [#1729](https://github.com/tile-ai/TileOPs/issues/1729) / [#1730](https://github.com/tile-ai/TileOPs/pull/1730) |
|  | MHCPostKernel | [#1584](https://github.com/tile-ai/TileOPs/issues/1584) |

## Citation

```bibtex
@misc{qiang2026tensorleanformalverificationproduction,
  title={TensorLean: Formal Verification of Production GPU Kernels},
  author={Wei Qiang and Ganxiang Yang and Yi Rong and Ronghui Gu},
  year={2026},
  eprint={2612.05654},
  archivePrefix={arXiv},
  primaryClass={cs.PL},
  url={https://arxiv.org/abs/2612.05654},
}
```

## Contact

contact@tensorlean.ai
