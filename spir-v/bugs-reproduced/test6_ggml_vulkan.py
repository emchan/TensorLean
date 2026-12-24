#!/usr/bin/env python3
"""BUGS.md B1/B2/B3 — ggml Vulkan flash-attention findings, tested on real GPUs.

Runs the emitted flash_attn.spv through the standalone Vulkan probe against
generated fixtures and asserts the three ggml-side findings, on EVERY Vulkan
device found (Intel UHD 630, RTX 3060 if its ICD is visible in the container,
and AMD/RADV GPUs such as the Radeon 780M):

  B1  f16-grid: every nonzero O cell lies on the f16 grid although binding 5
      is declared `float` (Of is f16vec4 + FLOAT_TYPE(Lfrcp) cast) -> the
      advertised-f32 path stores f16-quantized outputs.
  B2  rounding anomaly: the [0,-2]-score row (neg) takes the RTZ-like value
      0.10394287109375 while the IEEE-RNE model predicts 0.10406494140625
      (and the same instruction provably rounds RNE elsewhere).
  B3  split_kv=0 -> silent all-zero O (KV loop never executes).

No CUDA needed: requires a Vulkan ICD (mesa/iris for Intel, mesa/radv for AMD,
NVIDIA proprietary for RTX) + /dev/dri.
Markers: [REPRODUCED] / [NOT OBSERVED] / [SKIPPED] per device.
"""
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
KIT = HERE / "kit"

def f32_bits(x: int) -> int:
    return x

def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)

def main() -> int:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="ggmlrepro-"))
    reproduced = 0

    # 1) fixtures (intel + nvidia_scalar specs, all rows incl. canon/neg)
    r = run([sys.executable, str(KIT / "mkfixtures.py"), str(tmp / "fixtures")])
    if r.returncode != 0:
        print(f"[SKIPPED] mkfixtures failed:\n{r.stdout}{r.stderr}")
        return 0
    # split_kv=0 variant of canon (push field 30 = split_kv)
    src, dst = tmp / "fixtures/intel/canon", tmp / "fixtures/intel/split0"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    push = bytearray((dst / "push.bin").read_bytes())
    push[30 * 4:30 * 4 + 4] = struct.pack("<I", 0)
    (dst / "push.bin").write_bytes(bytes(push))

    # 2) compile probe
    probe = tmp / "probe"
    r = run(["gcc", "-O2", "-o", str(probe), str(KIT / "vulkan_fa_probe.c"), "-lvulkan"])
    if r.returncode != 0:
        print(f"[SKIPPED] probe build failed:\n{r.stderr}")
        return 0

    # 3) devices: probe accepts --device <substring of name>
    devnames = []
    vi = run(["vulkaninfo", "--summary"]) if shutil.which("vulkaninfo") else None
    if vi and vi.returncode == 0:
        for line in vi.stdout.splitlines():
            if "deviceName" in line:
                n = line.split("=")[-1].strip().strip('"')
                if "Intel" in n:
                    devnames.append("Intel")
                elif "RTX" in n or "NVIDIA" in n:
                    devnames.append("RTX")
                elif "AMD" in n or "Radeon" in n or "RADV" in n:
                    # use the full name: older Mesa reports "AMD Unknown (RADV GFX1103_R1)"
                    devnames.append(n)
    if not devnames:
        devnames = ["Intel", "RTX", "AMD", "Radeon"]  # probe itself will fail per-device; handled below

    sys.path.insert(0, str(KIT))
    import shader_model as sm

    def probe_run(device, fixture, out):
        fx = tmp / "fixtures" / fixture
        res = run([str(probe), "--device", device, "--spv", str(KIT / "flash_attn.spv"),
                   "--spec", str(fx / "spec.txt"), "--push", str(fx / "push.bin"),
                   "--q", str(fx / "q.bin"), "--k", str(fx / "k.bin"), "--v", str(fx / "v.bin"),
                   "--dispatch", "1", "1", "1", "--out", str(out)])
        return res.returncode == 0 and out.exists()

    def cells(out, n=256):
        b = out.read_bytes()
        return [struct.unpack("<f", b[i:i + 4])[0] for i in range(0, n * 4, 4)]

    tested_any = False
    for dev in dict.fromkeys(devnames):
        canon_out, neg_out, split_out = tmp / f"canon_{dev}.bin", tmp / f"neg_{dev}.bin", tmp / f"split0_{dev}.bin"
        if not probe_run(dev, "intel/canon", canon_out):
            print(f"[SKIPPED] {dev}: device or probe run unavailable")
            continue
        tested_any = True
        ddev = dev

        # --- B1: f16 grid on the declared-f32 output ---
        vals = [w for w in cells(canon_out) if w != 0.0]
        off_grid = [w for w in vals if (struct.unpack("<I", struct.pack("<f", w))[0] & 0x1FFF) != 0]
        sane = vals and abs(vals[0] - 0.371337890625) < 1e-9   # fixture sanity: canon cell0
        bug1 = sane and not off_grid and vals
        reproduced += int(bool(bug1))
        print(f"[{'REPRODUCED' if bug1 else ('NOT OBSERVED' if sane else 'CHECK')}] B1 f16-store on f32 contract "
              f"({ddev}): nonzero cells={len(vals)}, off-f16-grid={len(off_grid)} "
              f"(all on grid while D_TYPE=float => bug), cell0={vals[0] if vals else None}")

        # --- B2: [0,-2] rounding anomaly ---
        if probe_run(dev, "intel/neg", neg_out):
            dev0 = cells(neg_out)[0]
            rne = sm.shader_model((0, -2), (3, 1), rtz=False)
            rtz = sm.shader_model((0, -2), (3, 1), rtz=True)
            m_rne = sm.bits(dev0) == sm.bits(rne)
            m_rtz = sm.bits(dev0) == sm.bits(rtz)
            bug2 = (not m_rne) and m_rtz
            reproduced += int(bug2)
            print(f"[{'REPRODUCED' if bug2 else 'NOT OBSERVED'}] B2 Lfrcp rounding anomaly ({ddev}): "
                  f"device={dev0:.10g} model(RNE)={rne:.10g} model(RTZ)={rtz:.10g} "
                  f"-> {'RTZ-like (anomaly)' if m_rtz else 'RNE'}")

        # --- B3: split_kv=0 silent zeros (canon control must be nonzero) ---
        if probe_run(dev, "intel/split0", split_out):
            scells = cells(split_out)
            allzero = all(w == 0.0 for w in scells)
            control = any(w != 0.0 for w in cells(canon_out))
            bug3 = allzero and control
            reproduced += int(bug3)
            print(f"[{'REPRODUCED' if bug3 else 'NOT OBSERVED'}] B3 split_kv=0 silent zero ({ddev}): "
                  f"split0 all-zero={allzero}, canon control nonzero={control}")

    if not tested_any:
        print("[SKIPPED] no usable Vulkan device (mount /dev/dri for the Vulkan test)")
    print(f"-> B-tier (ggml Vulkan): {reproduced} findings reproduced"
          + (f" on {', '.join(dict.fromkeys(devnames))}" if tested_any else ""))
    shutil.rmtree(tmp, ignore_errors=True)
    return reproduced

if __name__ == "__main__":
    sys.exit(main())
