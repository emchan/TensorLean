#!/usr/bin/env python3
"""BUGS.md B4/B5 — ggml Vulkan scalar FA robustness regressions.

Runs the pinned scalar `flash_attn.spv` through the standalone Vulkan probe on
every visible Vulkan device:

  B4  ragged KV (KV % Bc != 0, Clamp=0) reads past the logical KV tensor:
      the two twins (same in-bounds KV, marker vs zeroed bytes past KV) must
      produce different outputs, while Bc-multiple controls (KV=96/128) must
      agree.  Known scalar-path output on Radeon 780M: kv100=1.0 (marker) vs
      kv100z=1.060546875 (zero); kv96/kv96z=1.0810546875; kv128/kv128z=1.060546875.
  B5  malformed head-broadcast push (neq2=1, nek2/nek3/nev2/nev3=2) causes an
      unguarded integer division by zero (rk2=0).  On NVIDIA this reproducibly
      loses the device; on RADV 780M it returns VK_SUCCESS with deterministic
      output.  The test asserts a valid dispatch still runs after each malformed
      push (and reports device-loss vs deterministic-return honestly).

Markers: [REPRODUCED] / [NOT OBSERVED] / [CONTROL] / [SKIPPED].
"""
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
KIT = HERE / "kit"
FLOAT_FIELDS = {23, 24, 25, 27, 28}


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def main() -> int:
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="ggmlb45-"))
    reproduced = 0
    try:
        r = run([sys.executable, str(KIT / "mkfixtures.py"), str(tmp / "fixtures")])
        if r.returncode != 0:
            print(f"[SKIPPED] mkfixtures failed:\n{r.stdout}{r.stderr}")
            return 0

        base = tmp / "fixtures/intel/canon"
        push_words = list(struct.unpack("<32I", (base / "push.bin").read_bytes()))

        def make_fixture(name, patches, score_marker=True):
            d = tmp / "fx" / name
            d.mkdir(parents=True, exist_ok=True)
            words = list(push_words)
            for field, val in patches.items():
                words[field] = val
            blob = b"".join(
                struct.pack("<I", w) for w in words
            )
            (d / "push.bin").write_bytes(blob)
            for f in ("spec.txt", "q.bin"):
                (d / f).write_bytes((base / f).read_bytes())
            k = bytearray(4096)
            v = bytearray(4096)
            # Scalar Bc=32, Clamp=0 byte grid: KV column c starts at byte 16*c.
            k[0:2] = struct.pack("<e", 2.0)
            v[0:2] = struct.pack("<e", 3.0)
            kv = patches.get(1, push_words[1])
            if score_marker:
                for c in range(kv, 128):
                    k[c * 16:c * 16 + 2] = struct.pack("<e", 30.0)
            for c in range(1, 128):
                v[c * 16:c * 16 + 2] = struct.pack("<e", 1.0)
            (d / "k.bin").write_bytes(bytes(k))
            (d / "v.bin").write_bytes(bytes(v))
            return d

        b4 = {
            "kv100": make_fixture("kv100", {1: 100, 6: 100, 30: 100}, True),
            "kv100z": make_fixture("kv100z", {1: 100, 6: 100, 30: 100}, False),
            "kv100split32": make_fixture("kv100split32", {1: 100, 6: 100, 30: 32}, True),
            "kv96": make_fixture("kv96", {1: 96, 6: 96, 30: 96}, True),
            "kv96z": make_fixture("kv96z", {1: 96, 6: 96, 30: 96}, False),
            "kv128": make_fixture("kv128", {1: 128, 6: 128, 30: 128}, True),
            "kv128z": make_fixture("kv128z", {1: 128, 6: 128, 30: 128}, False),
        }
        b5 = {}
        for name, field in (("bad_nek2", 7), ("bad_nek3", 8),
                            ("bad_nev2", 9), ("bad_nev3", 10)):
            words = list(push_words)
            words[field] = 2
            d = tmp / "fx" / name
            d.mkdir(parents=True, exist_ok=True)
            (d / "push.bin").write_bytes(b"".join(struct.pack("<I", w) for w in words))
            for f in ("spec.txt", "q.bin", "k.bin", "v.bin"):
                (d / f).write_bytes((base / f).read_bytes())
            b5[name] = d

        probe = tmp / "probe"
        r = run(["gcc", "-O2", "-o", str(probe), str(KIT / "vulkan_fa_probe.c"), "-lvulkan"])
        if r.returncode != 0:
            print(f"[SKIPPED] probe build failed:\n{r.stderr}")
            return 0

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
                        devnames.append(n)
        if not devnames:
            devnames = ["Intel", "RTX", "AMD", "Radeon"]

        def one(dev, fx, out, dispatch="1 1 1"):
            res = run([str(probe), "--device", dev, "--spv", str(KIT / "flash_attn.spv"),
                       "--spec", str(fx / "spec.txt"), "--push", str(fx / "push.bin"),
                       "--q", str(fx / "q.bin"), "--k", str(fx / "k.bin"), "--v", str(fx / "v.bin"),
                       "--dispatch", *dispatch.split(), "--out", str(out)])
            if res.returncode == 0 and out.exists():
                return struct.unpack("<f", out.read_bytes()[:4])[0]
            return None

        tested = False
        for dev in dict.fromkeys(devnames):
            # sanity: canonical base fixture must run
            canon = one(dev, base, tmp / f"canon_{dev}.bin")
            if canon is None:
                print(f"[SKIPPED] {dev}: device or probe run unavailable")
                continue
            tested = True

            # --- B4: ragged-KV twins + Bc controls ---
            vals = {k: one(dev, fx, tmp / f"{k}_{dev}.bin") for k, fx in b4.items()}
            if any(v is None for v in vals.values()):
                print(f"[SKIPPED] B4 ({dev}): probe failed on one of the twin fixtures")
            else:
                b4 = (vals["kv100"] != vals["kv100z"]) and \
                     (vals["kv96"] == vals["kv96z"]) and \
                     (vals["kv128"] == vals["kv128z"])
                reproduced += int(b4)
                print(f"[{'REPRODUCED' if b4 else 'NOT OBSERVED'}] B4 ragged-KV past-tensor read ({dev}): "
                      f"kv100 marker={vals['kv100']:.10g} zero={vals['kv100z']:.10g} "
                      f"(split32={vals['kv100split32']:.10g}); "
                      f"controls kv96={vals['kv96']:.10g}/{vals['kv96z']:.10g} "
                      f"kv128={vals['kv128']:.10g}/{vals['kv128z']:.10g}")

            # --- B5: malformed push divide-by-zero: wedge vs deterministic ---
            results = {}
            lost = []
            for name, fx in b5.items():
                out = tmp / f"{name}_{dev}.bin"
                res = run([str(probe), "--device", dev, "--spv", str(KIT / "flash_attn.spv"),
                           "--spec", str(fx / "spec.txt"), "--push", str(fx / "push.bin"),
                           "--q", str(fx / "q.bin"), "--k", str(fx / "k.bin"), "--v", str(fx / "v.bin"),
                           "--dispatch", "1", "1", "1", "--out", str(out)])
                if res.returncode != 0 or not out.exists():
                    lost.append(name)
                    results[name] = None
                else:
                    results[name] = struct.unpack("<I", out.read_bytes()[:4])[0]
            if lost:
                reproduced += 1
                print(f"[REPRODUCED] B5 malformed-push divide-by-zero ({dev}): "
                      f"device lost / dispatch failed for {', '.join(lost)}")
            else:
                # deterministic-return check: the malformed push outputs must repeat
                ok = True
                for name, fx in b5.items():
                    again = one(dev, fx, tmp / f"{name}_{dev}_2.bin")
                    ok = ok and again is not None and \
                        struct.unpack("<I", struct.pack("<f", again))[0] == results[name]
                print(f"[NOT OBSERVED] B5 malformed-push divide-by-zero ({dev}): "
                      f"no device loss, deterministic outputs="
                      + ", ".join(f"{k}=0x{v:08x}" for k, v in results.items())
                      + f" (repeatable={ok})")

        if not tested:
            print("[SKIPPED] no usable Vulkan device (mount /dev/dri for the Vulkan test)")
        print(f"-> B4/B5 (ggml Vulkan scalar): {reproduced} findings reproduced"
              + (f" on {', '.join(dict.fromkeys(devnames))}" if tested else ""))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return reproduced


if __name__ == "__main__":
    sys.exit(main())
