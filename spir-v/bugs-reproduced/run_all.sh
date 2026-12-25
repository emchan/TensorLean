#!/usr/bin/env bash
# Run every BUGS.md reproduction test.
# Exit code = number of reproduced bugs (0 = nothing reproduced).
# A crashing test is reported as TEST-ERROR and forces exit 98.
set -u
cd "$(dirname "$0")"

# The host NVIDIA driver lib is bind-mounted at runtime; refresh the linker cache
# so Triton's libcuda discovery (ctypes.find_library / ldconfig -p) sees it.
if [ "$(id -u)" = "0" ] && [ -e /usr/lib/x86_64-linux-gnu/libcuda.so.1 ]; then
  ldconfig >/dev/null 2>&1 || true
fi

total=0
errors=0
for t in test1_sage_mask_leak.py test2_sage_causal_oob.py test3_sage_varlen_mask.py \
         test4_xformers_unbind.py test5_sage_quant_scale.py test6_ggml_vulkan.py \
         test7_ggml_vulkan_scalar.py; do
  echo
  echo "======================= $t ======================="
  out=$(python3 "$t" 2>&1); rc=$?
  echo "$out"
  n=$(printf '%s\n' "$out" | grep -c '^\[REPRODUCED\]')
  total=$((total + n))
  if [ "$rc" -ne 0 ] && [ "$n" -eq 0 ]; then
    errors=$((errors + 1))
    echo "[TEST-ERROR] $t exited rc=$rc without markers (see traceback above)"
  fi
done

echo
echo "=========================================================="
echo "REPRODUCED TOTAL: $total    TEST ERRORS: $errors"
if [ "$errors" -gt 0 ]; then exit 98; fi
exit "$total"
