#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-docker.io/library/ubuntu:24.04}"
OUT="$ROOT/spir-v/references/gpu-vulkan"
mkdir -p "$OUT"

# Collect host-visible GPU info (no root required for lspci/nvidia-smi; /dev/dri is readable)
{
  echo "# Host GPU/Vulkan probe"
  echo
  echo "## date"
  date -u +"%Y-%m-%dT%H:%M:%SZ"
  echo
  echo "## lspci (VGA/3D/Display)"
  lspci -nn | grep -Ei 'vga|3d|display' || true
  echo
  echo "## /dev/dri"
  ls -l /dev/dri || true
  echo
  echo "## Vulkan ICD manifests (names)"
  ls -1 /usr/share/vulkan/icd.d 2>/dev/null || true
  echo
  echo "## nvidia-smi -L"
  nvidia-smi -L 2>/dev/null || echo "nvidia-smi not available"
} > "$OUT/host-gpu-probe.txt" 2>&1

# Use container for vulkaninfo/spirv tools inspection without touching host packages.
# Mount ICD manifests and GPU device nodes read-only when present.
RUN_ARGS=(--rm -v "$OUT:/out:Z")
for p in /usr/share/vulkan/icd.d /usr/share/vulkan/implicit_layer.d /etc/vulkan; do
  if [ -e "$p" ]; then RUN_ARGS+=(-v "$p:$p:ro"); fi
done
for p in /dev/dri /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia-modeset; do
  if [ -e "$p" ]; then RUN_ARGS+=(--device "$p:$p"); fi
done

# NVIDIA userspace driver libs may be needed inside container for nvidia vulkan ICD.
# Mount common host lib dirs read-only and extend loader path.
for p in /usr/lib/x86_64-linux-gnu /usr/lib64 /lib/x86_64-linux-gnu; do
  if [ -d "$p" ]; then RUN_ARGS+=(-v "$p:$p:ro"); fi
done

podman run "${RUN_ARGS[@]}" \
  -e LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:/usr/lib64:/lib/x86_64-linux-gnu" \
  "$IMAGE" bash -lc '
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update >/tmp/apt.log 2>&1
apt-get install -y vulkan-tools mesa-vulkan-drivers pciutils ca-certificates >/tmp/apt-install.log 2>&1

vulkaninfo --summary > /out/vulkaninfo-summary.txt 2>&1 || true
vulkaninfo > /out/vulkaninfo-full.txt 2>&1 || true

# Extract key device lines for easy reading
python3 - <<"PY"
import re, pathlib
text = pathlib.Path("/out/vulkaninfo-full.txt").read_text(errors="ignore")
out = []
# capture device blocks roughly
lines = text.splitlines()
cur = []
for line in lines:
    if line.startswith("GPU id :") or line.startswith("GPU id  :"):
        if cur:
            out.append("\n".join(cur))
        cur = [line]
    elif cur:
        cur.append(line)
        if len(cur) > 220 and line.strip()=="":
            out.append("\n".join(cur))
            cur=[]
if cur:
    out.append("\n".join(cur))

keys = ("GPU id", "deviceName", "deviceType", "apiVersion", "driverName", "driverInfo", "vendorID", "deviceID")
sel=[]
for block in out:
    bl=[]
    for line in block.splitlines():
        if any(k in line for k in keys):
            bl.append(line.rstrip())
    if bl:
        sel.append("\n".join(bl))

path = pathlib.Path("/out/vulkan-devices-key-fields.txt")
path.write_text("\n\n".join(sel) + "\n")
print("blocks", len(sel))
PY
' > "$OUT/container-run.log" 2>&1 || true

echo "Wrote $OUT" 
