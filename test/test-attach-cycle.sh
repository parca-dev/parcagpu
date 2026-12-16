#!/bin/bash
# Drives test_cupti_prof against mock CUPTI with a short attach cycle and
# checks that parcagpu detaches CUPTI (unsubscribe, then cuptiFinalize) and
# subscribes again, over and over, and that PARCAGPU_DETACH_MS=0 keeps it
# attached until exit.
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

LOG="$(mktemp)"
trap 'rm -f "$LOG"' EXIT

run() {
  env LD_LIBRARY_PATH="$BUILD_DIR/lib:${LD_LIBRARY_PATH:-}" "$@" \
    "$TEST_BIN" "$LIB" --duration=3 >"$LOG" 2>&1
}
count() { grep -c "\[MOCK_CUPTI\] $1()" "$LOG" || true; }

fail=0

# 200 ms attached, 300 ms detached, and the release thread's 100 ms settle
# time: about 5 cycles in 3 s.
run PARCAGPU_DEBUG=1 PARCAGPU_ATTACH_MS=200 PARCAGPU_DETACH_MS=300
finalizes=$(count cuptiFinalize)
subscribes=$(count cuptiSubscribe)
echo "cycle: $finalizes detaches, $subscribes subscribes"
if [ "$finalizes" -lt 3 ]; then
  echo "FAIL: expected at least 3 detaches in 3 s, got $finalizes"
  fail=1
fi
# Each detach is followed by a subscribe, except perhaps the last one.
if [ "$subscribes" -lt "$finalizes" ] || [ "$subscribes" -gt $((finalizes + 1)) ]; then
  echo "FAIL: $subscribes subscribes for $finalizes detaches"
  fail=1
fi
# Every detach unsubscribes first.
if ! grep -o '\[MOCK_CUPTI\] cupti\(Unsubscribe\|Finalize\)()' "$LOG" |
    awk 'NR % 2 == 1 && !/Unsubscribe/ { bad = 1 } NR % 2 == 0 && !/Finalize/ { bad = 1 } END { exit bad }'; then
  echo "FAIL: a cuptiFinalize without cuptiUnsubscribe before it"
  fail=1
fi
grep -q 'CUPTI attached 200 ms every 500 ms' "$LOG" || {
  echo "FAIL: startup record doesn't report the attach cycle"
  fail=1
}

# Kept attached.
run PARCAGPU_ATTACH_MS=200 PARCAGPU_DETACH_MS=0
finalizes=$(count cuptiFinalize)
echo "PARCAGPU_DETACH_MS=0: $finalizes detaches"
if [ "$finalizes" -ne 0 ]; then
  echo "FAIL: PARCAGPU_DETACH_MS=0 detached CUPTI $finalizes times"
  fail=1
fi

[ "$fail" -eq 0 ] && echo "PASS"
exit "$fail"
