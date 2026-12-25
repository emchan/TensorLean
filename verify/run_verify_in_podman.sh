#!/usr/bin/env bash
set -euo pipefail

# Runs TensorLean proof verification in a Podman container.
# - Does not modify repository files outside verify/ (source is mounted read-only).
# - Stores logs and packaged proof artifacts in verify/artifacts/.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-docker.io/library/ubuntu:24.04}"
CONTAINER_NAME="${CONTAINER_NAME:-tensorlean-verify}"
OUT_DIR="$ROOT/verify/artifacts"
JOB_ID="${JOB_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
LOG_FILE="$OUT_DIR/verify-${JOB_ID}.log"
ARCHIVE_FILE="$OUT_DIR/tensorlean-proofs-${JOB_ID}.7z"

mkdir -p "$OUT_DIR"

echo "==> Creating/running podman container: $CONTAINER_NAME"
echo "==> Image: $IMAGE"
echo "==> Log: $LOG_FILE"
echo "==> Archive (on success/package step): $ARCHIVE_FILE"

podman rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

# Run verification. Source repo is mounted read-only at /src.
# All work happens in /work inside container; outputs copied to /out (verify/artifacts).
set +e
podman run --name "$CONTAINER_NAME" --rm \
  -v "$ROOT:/src:ro,Z" \
  -v "$OUT_DIR:/out:Z" \
  -e JOB_ID="$JOB_ID" \
  -e LEAN_SLOTS="${LEAN_SLOTS:-1}" \
  -w /tmp \
  "$IMAGE" bash -lc '
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

echo "[container] installing dependencies..."
apt-get update >/tmp/apt.log 2>&1
apt-get install -y curl git python3 ca-certificates xz-utils p7zip-full unzip >/tmp/apt-install.log 2>&1

echo "[container] copying source to writable workdir (/work)..."
mkdir -p /work/TensorLean
# Exclude verify/artifacts: it holds the ~100G resume archives, which are
# mounted at /out anyway -- copying them into /work wastes >100G every run.
(cd /src && tar cf - --exclude=./verify/artifacts .) | (cd /work/TensorLean && tar xf -)
cd /work/TensorLean
chmod -R u+w /work/TensorLean

export HOME=/root
echo "[container] installing elan..."
curl https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh -sSf | sh -s -- -y --default-toolchain none >/tmp/elan.log 2>&1
# shellcheck disable=SC1091
source "$HOME/.elan/env"

echo "[container] toolchains:"
echo "  lean/:   $(cat lean/lean-toolchain)"
echo "  proofs/: $(cat proofs/lean-toolchain)"

# Resume: restore proof build cache (.lake) from the newest previous archive, so a
# rerun only rebuilds failed/missing targets instead of everything.
if [ "${RESUME_LAKE:-1}" = "1" ]; then
  PREV_7Z="$(ls -t /out/tensorlean-proofs-*.7z 2>/dev/null | grep -v "tensorlean-proofs-${JOB_ID}.7z" | head -1 || true)"
  if [ -n "$PREV_7Z" ]; then
    echo "[container] resuming build cache from $PREV_7Z"
    mkdir -p /tmp/prev
    7z x -y -o/tmp/prev "$PREV_7Z" >/tmp/prev-extract.log 2>&1 || true
    CACHE_SRC="$(find /tmp/prev -maxdepth 4 -type d -name .lake -path "*proofs*" | head -1 || true)"
    if [ -n "$CACHE_SRC" ]; then
      rm -rf /work/TensorLean/proofs/.lake
      mv "$CACHE_SRC" /work/TensorLean/proofs/.lake || cp -a "$CACHE_SRC" /work/TensorLean/proofs/.lake
      echo "[container] restored $(du -sh /work/TensorLean/proofs/.lake | cut -f1) proof build cache"
    else
      echo "[container] no proofs-lake cache found in previous archive; fresh build"
    fi
  else
    echo "[container] no previous archive found; fresh build"
  fi
fi

echo "[container] fetching Lean mathlib/cache (lake -d lean exe cache get)..."
CACHE_OK=0
for attempt in 1 2 3 4 5; do
  echo "[container] cache get attempt ${attempt}/5"
  if lake -d lean exe cache get 2>&1 | tee /out/lake-cache-${JOB_ID}.log | tail -n 20; then
    CACHE_OK=1
    break
  fi
  echo "[container] cache get attempt ${attempt} failed; retrying in 10s..."
  sleep 10
done
if [ "$CACHE_OK" -ne 1 ]; then
  echo "[container] WARNING: lake cache get did not fully succeed after retries; continuing with build anyway" | tee -a /out/lake-cache-${JOB_ID}.log
fi

# Limit concurrent `lean` processes: full-parallel builds (6 jobs) OOM-killed Lean
# (exit code 137) on this 31Gi host. lake 5.0 has no -j flag, so we gate the toolchain
# `lean` binary itself with a mkdir-based semaphore (LEAN_SLOTS slots, default 1:
# one Lean process at a time - 6 concurrent ones OOM-killed this 31Gi host).
LEAN_SLOTS="${LEAN_SLOTS:-1}"
TOOLCHAIN_BIN="$(ls -d /root/.elan/toolchains/*/bin 2>/dev/null | head -1 || true)"
if [ -n "$TOOLCHAIN_BIN" ] && [ -x "$TOOLCHAIN_BIN/lean" ] && [ ! -e "$TOOLCHAIN_BIN/lean.real" ]; then
  mv "$TOOLCHAIN_BIN/lean" "$TOOLCHAIN_BIN/lean.real"
  cat > "$TOOLCHAIN_BIN/lean" <<WRAP
#!/bin/bash
REAL="$TOOLCHAIN_BIN/lean.real"
while :; do
  for slot in /tmp/leanslots/*/; do
    lock="\${slot}lock"
    if mkdir "\$lock" 2>/dev/null; then
      echo "\$$" > "\$lock/pid"
      "\$REAL" "\$@"
      rc=\$?
      rm -rf "\$lock"
      exit \$rc
    fi
    # Reclaim a slot whose owner died (e.g. OOM SIGKILL), otherwise slots leak.
    if [ -f "\$lock/pid" ]; then
      opid=\$(cat "\$lock/pid" 2>/dev/null || true)
      if [ -n "\$opid" ] && ! kill -0 "\$opid" 2>/dev/null; then
        rm -rf "\$lock"
      fi
    fi
  done
  sleep 0.5
done
WRAP
  chmod +x "$TOOLCHAIN_BIN/lean"
  rm -rf /tmp/leanslots
  mkdir -p /tmp/leanslots
  i=1
  while [ "$i" -le "$LEAN_SLOTS" ]; do mkdir -p "/tmp/leanslots/s$i"; i=$((i+1)); done
  echo "[container] lean concurrency gate active: $LEAN_SLOTS slot(s) at $TOOLCHAIN_BIN/lean"
else
  echo "[container] WARNING: lean gate not installed (TOOLCHAIN_BIN=$TOOLCHAIN_BIN)"
fi

echo "[container] static verification (proof boundary checks)..."
python3 proofs/tools/verify.py 2>&1 | tee /out/verify-static-${JOB_ID}.log

echo "[container] building/verifying all proof targets (this can take a long time)..."
set +e
python3 proofs/tools/verify.py --build 2>&1 | tee /out/verify-build-${JOB_ID}.log
BUILD_STATUS=${PIPESTATUS[0]}
set -e
echo "$BUILD_STATUS" > /out/verify-build-${JOB_ID}.exitcode

echo "[container] packaging finished proofs/artifacts to 7z..."
# Package proof sources + build outputs/logs needed to inspect verification result.
# Stored in /out (mounted to repo verify/artifacts).
# Big data is archived IN PLACE from /work: staging copies of the ~100G build
# tree doubled peak disk usage.  mx=5 cuts pack time ~3x vs mx=9 (4.3h -> ~1.5h).
# Layout: proofs/... (incl. proofs/.lake for resume) + small logs at archive root.
PKG_DIR=/tmp/pkg
rm -rf "$PKG_DIR"
mkdir -p "$PKG_DIR"
cp -a /out/lake-cache-${JOB_ID}.log "$PKG_DIR/" || true
cp -a /out/verify-static-${JOB_ID}.log "$PKG_DIR/" || true
cp -a /out/verify-build-${JOB_ID}.log "$PKG_DIR/" || true
cp -a /out/verify-build-${JOB_ID}.exitcode "$PKG_DIR/" || true
cd /work/TensorLean
7z a -t7z -mx=5 "/out/tensorlean-proofs-${JOB_ID}.7z" proofs >/out/7z-${JOB_ID}.log 2>&1
(cd "$PKG_DIR" && 7z a -mx=0 "/out/tensorlean-proofs-${JOB_ID}.7z" . >>/out/7z-${JOB_ID}.log 2>&1) || true

echo "[container] archive created: /out/tensorlean-proofs-${JOB_ID}.7z"
ls -lh "/out/tensorlean-proofs-${JOB_ID}.7z" || true

exit "$BUILD_STATUS"
' 2>&1 | tee "$LOG_FILE"
STATUS=${PIPESTATUS[0]}
set -e

echo "==> Container run finished with status: $STATUS"
echo "==> Log: $LOG_FILE"
if [ -f "$ARCHIVE_FILE" ]; then
  echo "==> Archive: $ARCHIVE_FILE"
else
  echo "==> Archive not found (job may have failed before packaging): $ARCHIVE_FILE"
fi
exit "$STATUS"
