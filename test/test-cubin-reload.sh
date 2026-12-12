#!/bin/bash
# A cubin loaded into two modules, the first then unloaded, against mock
# CUPTI with PC sampling on (no GPU or root needed). CUPTI frees each
# module's copy of the cubin when it unloads, so parcagpu must stop using the
# first module's copy and use the second's: mock CUPTI counts source-line
# lookups (made for each new PC under PARCAGPU_DEBUG) passed the first copy.
#
# Prerequisites: make local
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="${TEST_BUILD_DIR:-$ROOT/build-local}"
LIB="$BUILD_DIR/lib/libparcagpucupti.so"
TEST_BIN="$BUILD_DIR/bin/test_cupti_prof"
for f in "$LIB" "$TEST_BIN"; do
  [ -f "$f" ] || { echo "error: $f not found (run 'make local')" >&2; exit 1; }
done
export LD_LIBRARY_PATH="$BUILD_DIR/lib:${LD_LIBRARY_PATH:-}"

out="$(PARCAGPU_PC_SAMPLING_RATE=1000 PARCAGPU_DEBUG=1 MOCK_CUBIN_RELOAD=1 \
  MOCK_CUBIN_PATH="$SCRIPT_DIR/pc_sample_toy.cubin" \
  "$TEST_BIN" "$LIB" --threads=1 --launch-rate=2000 --duration=2 2>&1 |
  grep -E 'unloaded \(refcount|pc_sampling summary' || true)"
echo "$out"

fail=0
grep -q 'unloaded (refcount=1)' <<<"$out" ||
  { echo "FAIL: the first module was not unloaded"; fail=1; }
lookups="$(sed -n 's/.* sass_lookups=\([0-9]*\).*/\1/p' <<<"$out")"
stale="$(sed -n 's/.* sass_unloaded_cubin=\([0-9]*\).*/\1/p' <<<"$out")"
if [ -z "$lookups" ] || [ "$lookups" -eq 0 ]; then
  echo "FAIL: no source-line lookups"; fail=1
elif [ "$stale" -ne 0 ]; then
  echo "FAIL: $stale of $lookups lookups used the unloaded module's cubin"
  fail=1
fi
[ "$fail" -eq 0 ] && echo "PASS: $lookups lookups, all on a loaded copy"
exit "$fail"
