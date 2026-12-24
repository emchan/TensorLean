# Reproduction kit for BUGS.md — build from the repo root:
#   podman build -t bugs-reproduced -f spir-v/bugs-reproduced/Dockerfile spir-v/bugs-reproduced
#
# Base: PyTorch runtime (torch + bundled triton) with CUDA userland libs.
# Everything else is pinned to the audited sources.
FROM docker.io/pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime

# gcc      -> compile the standalone Vulkan probe (kit/vulkan_fa_probe.c)
# libvulkan1 + mesa-vulkan-drivers -> Intel GPU (iris/Gen9) Vulkan ICD in-container
# vulkan-tools -> device discovery in test6
# git      -> pip install straight from the audited commits
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc git libvulkan1 libvulkan-dev libx11-dev mesa-vulkan-drivers vulkan-tools \
    && rm -rf /var/lib/apt/lists/*

# Exact audited SageAttention commit; SAGEATTN_SKIP_CUDA_BUILD=1 installs the
# pure-Python package (all bugs under test are in the Triton kernels, which
# compile at run time — no nvcc needed).
ENV SAGEATTN_SKIP_CUDA_BUILD=1
RUN pip install --no-cache-dir \
        "git+https://github.com/thu-ml/SageAttention@eed55afe8c3213a2e32a7d6aec150fd79d6e49f5"

WORKDIR /repro
COPY test1_sage_mask_leak.py test2_sage_causal_oob.py test3_sage_varlen_mask.py \
     test4_xformers_unbind.py test5_sage_quant_scale.py test6_ggml_vulkan.py \
     _sage_triton.py run_all.sh ./
# Vendored audited xformers files (xformers@a2944949717bcc6831d853f072f3be4276790a09):
# xformers/ops/unbind.py + ops/common.py, imported directly (no xformers install —
# plain `pip install xformers` would hit the mslk packaging trap anyway).
COPY vendor/ ./vendor/
# ggml Vulkan kit: probe source, fixture generator, bit-faithful model, emitted SPIR-V
COPY kit/ ./kit/

RUN chmod +x run_all.sh
CMD ["./run_all.sh"]
