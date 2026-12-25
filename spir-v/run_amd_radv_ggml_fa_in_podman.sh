#!/usr/bin/env bash
set -euo pipefail
# AMD Radeon 780M (RADV) real-ggml FLASH_ATTN_EXT regression matrix.
#
# Runs the prebuilt ggml `test-backend-ops` (same API as llama.cpp Vulkan) in
# a podman container with the host Vulkan ICD + Mesa 25 libraries, over a
# curated set of FLASH_ATTN_EXT cases and three pipeline-selection modes:
#
#   default : ggml's normal choice on UMA RDNA3 (cm1 flip for N>=64, cm1
#             non-flip for N<64, scalar for N==1 / unsupported shapes)
#   noflip  : GGML_VK_DISABLE_FA_FLIP=1  (forces cm1 non-flip)
#   scalar  : GGML_VK_DISABLE_COOPMAT=1  (forces scalar path)
#
# GGML_VK_PIPELINE_STATS=flash_attn records the pipeline actually selected and
# RADV's executable statistics (VGPRs/SGPRs/LDS/instructions).  The script
# prints one TSV row per (mode, case): label, mode, rc, status, pipelines.
#
# Requirements on the host:
#   * `/home/opencode/build/ggml/build` (override GGML_BUILD=...)
#   * Vulkan ICD under /usr/share/vulkan/icd.d (override ICD_DIR=...)
#   * `/dev/dri` AMD GPU accessible from podman
#
# Usage: spir-v/run_amd_radv_ggml_fa_in_podman.sh
# Env:   GGML_BUILD=/home/opencode/build/ggml/build
#        IMAGE=docker.io/library/ubuntu:24.04
#        WORK=/tmp/opencode/amd-ggml-fa
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GGML_BUILD="${GGML_BUILD:-/home/opencode/build/ggml/build}"
IMAGE="${IMAGE:-docker.io/library/ubuntu:24.04}"
WORK="${WORK:-/tmp/opencode/amd-ggml-fa}"
ICD_DIR="${ICD_DIR:-/usr/share/vulkan/icd.d}"

rm -rf "$WORK"
mkdir -p "$WORK/out"

cat > "$WORK/cases.txt" <<'EOF'
cm1_nonflip_nb32|^hsk=64,hsv=64,nh=8,nr23=\[4,1\],kv=1024,nb=32,mask=1,sinks=0,max_bias=0\.000000,logit_softcap=0\.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,1,2,3\],kv_view=1,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=1,mask_padded=0$
cm1_flip_nb64|^hsk=64,hsv=64,nh=8,nr23=\[4,1\],kv=1024,nb=64,mask=1,sinks=0,max_bias=0\.000000,logit_softcap=0\.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,1,2,3\],kv_view=1,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=1,mask_padded=0$
cm1_flip_bias_softcap_sinks|^hsk=128,hsv=128,nh=4,nr23=\[1,1\],kv=512,nb=75,mask=1,sinks=1,max_bias=8\.000000,logit_softcap=10\.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,1,2,3\],kv_view=1,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=1,mask_padded=0$
cm1_flip_mask_nb75|^hsk=128,hsv=128,nh=4,nr23=\[1,1\],kv=512,nb=75,mask=1,sinks=0,max_bias=0\.000000,logit_softcap=0\.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,1,2,3\],kv_view=1,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=1,mask_padded=0$
cm1_flip_permuted_kv|^hsk=128,hsv=128,nh=4,nr23=\[1,1\],kv=512,nb=75,mask=1,sinks=0,max_bias=0\.000000,logit_softcap=0\.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,2,1,3\],kv_view=1,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=1,mask_padded=0$
cm1_flip_unaligned_kv72|^hsk=72,hsv=72,nh=4,nr23=\[1,1\],kv=113,nb=75,mask=1,sinks=0,max_bias=0\.000000,logit_softcap=0\.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,1,2,3\],kv_view=1,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=1,mask_padded=0$
cm1_flip_large_logits|^hsk=64,hsv=64,nh=16,nr23=\[4,1\],kv=1024,nb=75,mask=1,sinks=0,max_bias=0\.000000,logit_softcap=0\.000000,prec=f32,type_K=f16,type_V=f16,.*q_range=20$
q8_signed_values|^hsk=64,hsv=64,nh=1,nr23=\[1,1\],kv=1,nb=3,mask=0,sinks=0,max_bias=0\.000000,logit_softcap=0\.000000,prec=f32,type_K=f16,type_V=q8_0,permute=\[0,1,2,3\],kv_view=0,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=1,mask_padded=0,signed_values=1$
quant_q8_view_kv75|^hsk=64,hsv=64,nh=4,nr23=\[1,1\],kv=1024,nb=75,mask=1,sinks=0,max_bias=0\.000000,logit_softcap=0\.000000,prec=f32,type_K=q8_0,type_V=q8_0,permute=\[0,1,2,3\],kv_view=1,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=1,mask_padded=0$
quant_q4_dense_perm|^hsk=64,hsv=64,nh=4,nr23=\[1,1\],kv=512,nb=75,mask=1,sinks=0,max_bias=0\.000000,logit_softcap=0\.000000,prec=f32,type_K=q4_0,type_V=q4_0,permute=\[0,2,1,3\],kv_view=0,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=1,mask_padded=0$
quant_mixed_q8_q4_nb75|^hsk=128,hsv=128,nh=4,nr23=\[4,1\],kv=113,nb=75,mask=1,sinks=0,max_bias=0\.000000,logit_softcap=0\.000000,prec=f32,type_K=q8_0,type_V=q4_0,permute=\[0,1,2,3\],kv_view=1,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=1,mask_padded=0$
quant_q4_sinks_bias_softcap|^hsk=128,hsv=128,nh=4,nr23=\[4,1\],kv=113,nb=75,mask=1,sinks=1,max_bias=8\.000000,logit_softcap=30\.000000,prec=f32,type_K=q4_0,type_V=q4_0,permute=\[0,1,2,3\],kv_view=1,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=1,mask_padded=0$
cm1_flip_256_long|^hsk=256,hsv=256,nh=4,nr23=\[6,1\],kv=4096,nb=512,mask=1,sinks=0,max_bias=0\.000000,logit_softcap=0\.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,1,2,3\],kv_view=1,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=1,mask_padded=0$
cm1_flip_128_long|^hsk=128,hsv=128,nh=8,nr23=\[4,1\],kv=4096,nb=512,mask=1,sinks=0,max_bias=0\.000000,logit_softcap=0\.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,1,2,3\],kv_view=1,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=1,mask_padded=0$
cm1_nonflip_256_nb32|^hsk=256,hsv=256,nh=8,nr23=\[4,1\],kv=1024,nb=32,mask=1,sinks=0,max_bias=0\.000000,logit_softcap=0\.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,1,2,3\],kv_view=1,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=1,mask_padded=0$
mask_shared|^hsk=128,hsv=128,nh=4,nr23=\[1,4\],kv=1024,nb=32,mask=1,sinks=0,max_bias=0\.000000,logit_softcap=0\.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,1,2,3\],kv_view=1,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=1,mask_padded=0,mask_shared$
mask_bcast|^hsk=128,hsv=128,nh=4,nr23=\[8,4\],kv=1024,nb=32,mask=1,sinks=1,max_bias=0\.000000,logit_softcap=0\.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,1,2,3\],kv_view=1,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=1,mask_padded=0,mask_ne23=\[2,2\]$
bias_indexed|^hs=128,nh=2,gqa=3,kv=768,nb=7,n_stream=2,n_bins=17,kv_rows=0,sinks=1,type_KV=f16,logit_softcap=0\.000000,mask_row=0,causal=0,n_kv_max=0$
per_head_mask_sinks|^hsk=128,hsv=128,nh=2,nr23=\[4,2\],kv=512,nb=35,mask=1,sinks=1,max_bias=0\.000000,logit_softcap=0\.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,2,1,3\],kv_view=1,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=2,mask_padded=0$
tails_nomask_nb65|^hsk=72,hsv=72,nh=4,nr23=\[1,1\],kv=64,nb=65,mask=0,sinks=0,max_bias=0\.000000,logit_softcap=0\.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,1,2,3\],kv_view=1,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=1,mask_padded=0$
asym_hsk72_hsv64_f16|^hsk=72,hsv=64,nh=4,nr23=\[1,1\],kv=256,nb=2,mask=1,sinks=0,max_bias=0\.000000,logit_softcap=0\.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,1,2,3\],kv_view=1,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=1,mask_padded=0$
swa_pos_shift|^hsk=128,hsv=128,nh=2,nr23=\[6,1\],kv=2048,nb=8,mask=1,sinks=0,max_bias=0\.000000,logit_softcap=0\.000000,prec=f32,type_K=f16,type_V=f16,permute=\[0,2,1,3\],kv_view=1,v_is_view_of_k=0,n_kv_max=0,q_head_padding=0,mask_heads=1,mask_padded=0,n_swa=512,pos_shift=129,hole_blocks=0$
EOF

cat > "$WORK/run.sh" <<'EOS'
#!/usr/bin/env bash
set -u
cd /work
: > summary.tsv
while IFS='|' read -r label pattern; do
  [ -z "$label" ] && continue
  for mode in default noflip scalar; do
    log="out/${mode}__${label}.log"
    case "$mode" in
      default) envs="" ;;
      noflip)  envs="GGML_VK_DISABLE_FA_FLIP=1" ;;
      scalar)  envs="GGML_VK_DISABLE_COOPMAT=1" ;;
    esac
    if [ -n "$envs" ]; then
      timeout 60 env $envs GGML_VK_PIPELINE_STATS=flash_attn \
        /build/bin/test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT -p "$pattern" >"$log" 2>&1
    else
      timeout 60 env GGML_VK_PIPELINE_STATS=flash_attn \
        /build/bin/test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT -p "$pattern" >"$log" 2>&1
    fi
    rc=$?
    if grep -q "tests passed" "$log" 2>/dev/null; then
      status=PASS
    elif grep -q "not supported" "$log" 2>/dev/null; then
      status=UNSUPPORTED
    elif grep -q "ErrorDeviceLost\|device lost" "$log" 2>/dev/null; then
      status=DEVICE_LOST
    else
      status=FAIL
    fi
    pipes=$(grep "pipeline stats for" "$log" 2>/dev/null | sed 's/.*pipeline stats for //; s/:$//' | paste -sd, -)
    printf '%s\t%s\trc=%s\t%s\t%s\n' "$label" "$mode" "$rc" "$status" "$pipes" | tee -a summary.tsv
  done
done < cases.txt
EOS

podman run --rm --device /dev/dri \
  -v "$WORK:/work:Z" \
  -v "$GGML_BUILD:/build:ro" \
  -v "$ICD_DIR:/usr/share/vulkan/icd.d:ro" \
  -v /usr/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:ro \
  -v /usr/lib64:/usr/lib64:ro \
  -v /lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:ro \
  "$IMAGE" bash -c 'export LD_LIBRARY_PATH=/build/src:/build/src/ggml-vulkan && bash /work/run.sh'
