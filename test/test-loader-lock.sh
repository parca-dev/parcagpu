#!/bin/bash
# Checks that no CUPTI or driver callback path takes the dynamic loader's
# lock, which deadlocks against a thread inside dlopen that calls into CUDA.
#
# Against mock CUPTI with PC sampling on, no dlopen, dlclose, dlsym, dladdr
# or __cxa_thread_atexit_impl call happens after initialization
# (loader_lock_guard.so counts them while the harness has it armed). A
# thread_local with a destructor is fine if its thread registers it during
# initialization; one first used in a callback registers it there, and
# registering takes the loader lock.
#
# Prerequisites: make local
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="${TEST_BUILD_DIR:-$ROOT/build-local}"
LIB="${PARCAGPU_TEST_LIB:-$BUILD_DIR/lib/libparcagpucupti.so}"
GUARD="$BUILD_DIR/lib/libloader_lock_guard.so"
TEST_BIN="$BUILD_DIR/bin/test_cupti_prof"
for f in "$LIB" "$GUARD" "$TEST_BIN"; do
  [ -f "$f" ] || { echo "error: $f not found (run 'make local')" >&2; exit 1; }
done
export LD_LIBRARY_PATH="$BUILD_DIR/lib:${LD_LIBRARY_PATH:-}"

fail=0

out="$(PARCAGPU_PC_SAMPLING_RATE=1000 LD_PRELOAD="$GUARD" \
  "$TEST_BIN" "$LIB" --threads=4 --num-gpus=2 --launch-rate=2000 \
  --duration=2 2>&1)" || true
grep '\[LOADER_GUARD\]' <<<"$out" | sort | uniq -c || true
line="$(grep 'loader lock calls from callbacks' <<<"$out" || true)"
if [ -z "$line" ]; then
  echo "FAIL: harness did not report loader lock calls"
  tail -20 <<<"$out"
  fail=1
elif ! grep -q 'callbacks: 0$' <<<"$line"; then
  echo "FAIL: $line"
  fail=1
fi

[ "$fail" -eq 0 ] && echo "PASS: no loader lock calls from callbacks"
exit "$fail"
