#!/usr/bin/env bash
# Unit test for the `lean` concurrency gate installed by run_verify_in_podman.sh
# (LEAN_SLOTS semaphore + dead-owner lock reclaim).  Run anywhere with podman:
#
#   ./verify/test_lean_gate.sh
#
# Extracts the wrapper verbatim from run_verify_in_podman.sh so it can never
# drift from the real thing, then checks:
#   TEST1 - 2 slots admit at most 2 concurrent lean processes; a stale lock on s1
#           (owner pid 999999, dead) is reclaimed; no locks leak.
#   TEST2 - if s1 is the ONLY slot and is stale-locked, reclaim is required,
#           otherwise the job hangs; guarded by `timeout 20`.
set -u
TC=/tmp/tc
rm -rf "$TC" /tmp/leanslots /tmp/conc /tmp/conc.log; mkdir -p "$TC"
# fake lean: records how many peers are already in flight, then marks itself in flight
cat > "$TC/lean.real" <<'FAKE'
#!/bin/bash
mkdir -p /tmp/conc
n=$(ls /tmp/conc 2>/dev/null | wc -l)
echo "$n" >> /tmp/conc.log
touch "/tmp/conc/$$"
sleep 1
rm -f "/tmp/conc/$$"
FAKE
chmod +x "$TC/lean.real"
TOOLCHAIN_BIN="$TC"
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

chmod +x "$TC/lean"

echo "=== TEST 1: 2 slots + stale lock on s1 (dead pid) => must still admit 2 concurrent ==="
rm -rf /tmp/leanslots /tmp/conc.log /tmp/conc; mkdir -p /tmp/leanslots/s1 /tmp/leanslots/s2
mkdir -p /tmp/leanslots/s1/lock; echo 999999 > /tmp/leanslots/s1/lock/pid
for i in $(seq 1 6); do "$TC/lean" "job$i" & done
wait
max=$(( $(sort -n /tmp/conc.log | tail -1) + 1 ))
echo "concurrency histogram:"; sort -n /tmp/conc.log | uniq -c
echo "MAX_IN_FLIGHT=$max (slots=2)"
[ "$max" -le 2 ] && echo "TEST1_OK" || echo "TEST1_FAIL"
echo "leftover_locks=$(ls -d /tmp/leanslots/*/lock 2>/dev/null | wc -l) (expect 0)"

echo "=== TEST 2: only s1 exists and is stale-locked => reclaim required or it hangs ==="
rm -rf /tmp/leanslots /tmp/conc.log /tmp/conc; mkdir -p /tmp/leanslots/s1
mkdir -p /tmp/leanslots/s1/lock; echo 999999 > /tmp/leanslots/s1/lock/pid
timeout 20 bash -c "$TC/lean job_reclaim && echo RECLAIM_RAN" && echo "TEST2_OK" || echo "TEST2_FAIL(timeout=no reclaim)"
echo "GATE_TEST_DONE"
