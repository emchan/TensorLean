# bugs-reproduced — standalone reproduction kit for `BUGS.md`

Every bug in the register, as a self-contained test case + container, pinned to
the exact sources that were audited. Run it, read the markers:

```
[REPRODUCED]      bug demonstrated on this hardware
[NOT OBSERVED]    bug did not trigger in this run (spec-UB may still hold)
[CONTROL]/[SKIPPED] sanity / device not available
```

`run_all.sh` exits with the **number of reproduced bugs** (98 = a test crashed).

## Build (from the repository root)

```bash
podman build -t bugs-reproduced -f spir-v/bugs-reproduced/Dockerfile spir-v/bugs-reproduced
```

## Run — NVIDIA GPU + Intel GPU + CPU (one container)

The host driver library must appear **as a real file** under its soname (a plain
`-v` of the `libcuda.so.1` symlink mounts a dangling link inside the container):

```bash
LIBCUDA=$(readlink -f /usr/lib/x86_64-linux-gnu/libcuda.so.1)
podman run --rm --shm-size=2g \
  --device /dev/nvidia0 --device /dev/nvidiactl \
  --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools \
  --device /dev/dri \
  -v "$LIBCUDA:/usr/lib/x86_64-linux-gnu/libcuda.so.1:ro" \
  -v "$LIBCUDA:/usr/lib/x86_64-linux-gnu/libcuda.so:ro" \
  bugs-reproduced
```

(`.so.1` is what the driver loader dlopens; the unversioned `.so` is what Triton's
`-lcuda` link step needs. `run_all.sh` runs `ldconfig` first so
`find_library("cuda")` resolves.)

## Run — Vulkan + CPU only (Intel/AMD; no NVIDIA devices needed)

```bash
podman run --rm --shm-size=2g --device /dev/dri bugs-reproduced
```

## Test matrix

| Test | BUGS.md | Target | Device needed | Expected |
|---|---|---|---|---|
| `test1_sage_mask_leak.py` | A1 (Sage#419) | `attn_qk_int8_per_block` mask `-1e6` leak + `-inf` NaN | NVIDIA (Triton) | 2× `[REPRODUCED]` |
| `test2_sage_causal_oob.py` | A2 (Sage#418) | causal OOB `k_scale` at `seqlen%128 ∈ [1,64]` | NVIDIA | `[REPRODUCED]` at S=64, `[CONTROL]` clean at S=128 |
| `test3_sage_varlen_mask.py` | A3 | varlen causal missing `qo_len==kv_len` guard | NVIDIA | control assert fires; varlen `[REPRODUCED]` (silent top-left) |
| `test4_xformers_unbind.py` | A4 (xformers#1417) | `unbind(dim=-1)` negative-dim strides | **CPU only** (vendored audited files) | up to 3× `[REPRODUCED]` |
| `test5_sage_quant_scale.py` | A5 (Sage#423) | quant `tl.load` without `other=` + missing epsilon | NVIDIA | `[REPRODUCED]` zero-scale; tail-lane observation honest |
| `test6_ggml_vulkan.py` | B1/B2/B3 | ggml f16-store, `Lfrcp` rounding anomaly, `split_kv=0` zeros | **Vulkan: Intel or AMD/RADV (Radeon 780M verified) + RTX (if ICD visible)** | 3× `[REPRODUCED]` per device |
| `test7_ggml_vulkan_scalar.py` | B4/B5 | scalar ragged-KV past-tensor read (twin fixtures) + malformed-push division-by-zero | **Vulkan: Intel or AMD/RADV (Radeon 780M verified) + RTX (if ICD visible)** | B4 `[REPRODUCED]`; B5 `[REPRODUCED]` on NVIDIA (device lost), `[NOT OBSERVED]` deterministic return on RADV 780M |

**Platform honesty**: SageAttention's kernels are CUDA/Triton (NVIDIA-only) — there is
no Intel/AMD execution path to test (not a gap; a platform limit). The Intel and AMD
GPUs are covered by `test6` (the ggml Vulkan findings, on the UHD 630 via mesa/iris
and the Radeon 780M via mesa/radv), and `test4` is CPU. `test6` also re-runs on the RTX
when its Vulkan ICD is visible (mount the host `/usr/share/vulkan/icd.d` for that).

## Pins (exact reproduction)

| Component | Pin |
|---|---|
| Base image | `pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime` |
| SageAttention | git `eed55afe8c3213a2e32a7d6aec150fd79d6e49f5` (`SAGEATTN_SKIP_CUDA_BUILD=1`, Triton-only) |
| xFormers | vendored `xformers/ops/{unbind,common}.py` from `a2944949717bcc6831d853f072f3be4276790a09` |
| ggml shader | `kit/flash_attn.spv` (snapshot of `spir-v/references/spirv/`, sha in `spir-v/`) |
| Probe/model/fixtures | `kit/{vulkan_fa_probe.c,shader_model.py,mkfixtures.py}` (snapshots of `spir-v/live/`) |
| Test host (reference run) | RTX 3060 + Intel UHD 630, driver 620.73.04, podman |

Upstream issues: [Sage#418](https://github.com/thu-ml/SageAttention/issues/418) ·
[Sage#419](https://github.com/thu-ml/SageAttention/issues/419) ·
[Sage#423](https://github.com/thu-ml/SageAttention/issues/423) ·
[xformers#1417](https://github.com/facebookresearch/xformers/issues/1417) — all filed
independently before this audit (2026-11-11 … 2026-12-20).

## Reference run (2026-12-24)

**11 reproduced, 0 test errors** (`run_all.sh` exit code = reproduced count):

```
A1  2/2  bool-mask leak 0.3408 (== upstream #419) · float -inf 64/64 NaN
A2  1/1  S=64 -> 4096 NaNs (== upstream #418); S=128 control clean
A3  1/1  sibling asserts (control); varlen silent top-left +10.0 vs bottom-right -7.5
A4  3/3  backward IndexError · (3,2) vs (2,3) · strides (1,6,1) -> 12/16 wrong
A5  1/2  zero-scale 4/4 == 0.0 REPRODUCED; tail-lane UB NOT OBSERVED (allocator zeros)
B1-3 3/3 on Intel UHD 630 in-container (host: also 3/3 on RTX)
```

Environment: RTX 3060 + Intel UHD 630, driver 620.73.04, torch 2.7.1 (image),
SageAttention `eed55af`, xformers `a294494` (vendored). Bug register: `../BUGS.md`.

## Follow-up — AMD Radeon 780M (2026-12-24)

Verified in-container on a host whose only GPU is an integrated AMD Radeon 780M
(Phoenix3, PCI `1002:1900`, `/dev/dri/renderD128`), using
`podman run --rm --shm-size=2g --device /dev/dri bugs-reproduced`. Host Mesa 25.2.8
reports `AMD Radeon 780M Graphics (RADV PHOENIX)`; the image's Mesa 23.2.1 reports
`AMD Unknown (RADV GFX1103_R1)`.

```
B1-3 3/3 REPRODUCED on AMD 780M (RADV): f16 grid · RTZ-like 0.1039428711 != RNE
     0.1040649414 · split0 all-zero
A4   3/3 REPRODUCED (CPU-only, same as reference run)
A1/2/3/5 [SKIPPED] no CUDA device (CUDA/Triton kernels cannot run on AMD here)
```

`test6` was extended to detect AMD/RADV devices (using the full device name, since
older Mesa reports `AMD Unknown (RADV GFX1103_R1)`). Follow-on live scalar probes:
**B4 reproduced** on the scalar path (KV=100 twins 1.0 vs
1.060546875; KV=96/128 controls equal); **B5 malformed-push divide-by-zero did not
wedge RADV** (deterministic output instead, same on Mesa 23.2.1 and 25.2.8);
Q8_0/shape/async/canary clean. The cm2 path is not runnable on RADV (NV
cooperative-matrix2/tensor extensions absent). Details: `../FINDINGS.md` §8.12;
reproducer: `../run_amd_radv_followup_in_podman.sh`.

**GPU-idle clean campaign (2026-12-24, later same day — `FINDINGS.md` §8.13):**
with no competing GPU workload, `run_all.sh` on the host (Mesa 25.2.8) gives
B1–B3 3/3 (`test6`) and **B4 `[REPRODUCED]` / B5 `[NOT OBSERVED]` (`test7`, new,
wired into `run_all.sh`)**; identical B4/B5 values inside the Mesa 23.2.1 image.
`test1`–`test5` error without torch (CUDA tier, pre-existing). The B2 anomaly is
now root-caused on RADV: the f16 conversion is RNE and the f32 reciprocal `1/Lf`
is computed at ~2^-13 relative precision (33-fixture midpoint sweep, sharp
threshold, identical on both Mesas — `../run_amd_radv_b2_sweep_in_podman.sh`).
The real production **cm1** path (flip + non-flip) ran and passed the full
22-case × 3-mode ggml FLASH_ATTN_EXT matrix **66/66** on 780M
(`../run_amd_radv_ggml_fa_in_podman.sh`); a bit-exact cm1 numerics model is
still open.

**cm1 bit-exact campaign (2026-12-25 — `../FINDINGS.md` §8.14):**
`../spir-v/live/mkcm1fixtures.py` (48 cases) +
`../run_amd_radv_cm1_campaign_in_podman.sh` on Mesa 25.2.8, GPU-idle: golden
canon_nf `0x3e46c000` reproduced 3/3; **B4 confirmed on FA_COOPMAT1** (over-read
exactly when `KV % Bc != 0`; Clamp=1 suppresses); B5 deterministic garbage on cm1
too (no wedge); Q8_0 non-flip bit-identical to F16 (flip has no quant decode —
unreachable in production by tuning); tails/canary/determinism all clean; zero
device loss. In-container test4 (A4 xFormers unbind) 3/3 REPRODUCED on CPU;
test1–3/5 emit clean `[SKIPPED] no CUDA` markers. New driver-level finding:
Mesa 23.2.1 segfaults on every coopmat SPV on GFX1103 (advertises zero coop
extensions; 96/96 rc=139 in `libvulkan_radeon.so`) — upstream-report candidate.

`repro/` holds the original NumPy-only repros from the audit (repro1 = Sage mask,
repro2 = Sage indices/quant, repro3 = xformers unbind) plus `outputs.txt` with
their captured results — they run with plain NumPy, no GPU needed.

## Wave-2 audit assets (Triton fused-attention tutorial, H1–H7)

- `AUDIT-FINDINGS-WAVE2.md` — the wave-2 audit report (7 bugs + SDPA-math oracle
  results + flex_attention clean-check).
- `repro/wave2/` — path-patched repro scripts (`test_triton_fillin.py`,
  `test_sdpa_math.py`, `test_backends.py`, `test_flex.py`, `oracle.py`,
  `debug_*.py`) + captured `logs/`; run with torch (CUDA wheel for the RTX bugs,
  CPU sufficient for the SDPA-math oracle check).
- `vendor/triton/` — the audited tutorial file(s) as reviewed (pinned snapshot).

Bug register: `../BUGS.md` §H; first-principles explanations (theorem chains,
hardware models, methodology): `../proof-first-principles.md`.
