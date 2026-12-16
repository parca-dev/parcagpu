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
# CUPTI_DRIVER_TRACE_CBID_cuModuleLoad
MODULE_LOAD_CBID=18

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

# A module loaded while detached reaches parcagpu: CUPTI reports a module
# load only to the subscriber of the moment, so with PC sampling possible
# parcagpu keeps a resource-only subscription through the detached period.
# 200 ms attached, then detached for 2 s; the module loads 1.5 s in.
run PARCAGPU_DEBUG=1 PARCAGPU_ATTACH_MS=200 PARCAGPU_DETACH_MS=2000 \
  MOCK_MODULE_LOAD_AT_MS=1500
if ! grep -q 'late module load: delivered' "$LOG"; then
  echo "FAIL: a module loaded while detached never reached a subscriber"
  fail=1
fi
loads=$(grep -c 'Module loaded' "$LOG" || true)
echo "module loaded while detached: $loads module loads seen"
if [ "$loads" -lt 2 ]; then
  echo "FAIL: expected the late module load to be seen, got $loads loads"
  fail=1
fi
# The resource-only subscription enables no launch callbacks: the only
# driver API callback it enables is cuModuleLoad (whose file name labels the
# module), and kernel activity stays off.
if ! awk -v ml="$MODULE_LOAD_CBID" '
    /\[MOCK_CUPTI\] cuptiFinalize\(\)/ { d = 1; next }
    d && /cuptiSubscribe\(\)/ { r = 1; n++; next }
    /CUPTI subscribed to resource callbacks/ { r = 0; d = 0 }
    r && /cuptiEnableDomain\(enable=1, domain=1\)/ { bad = 1 }
    r && /cuptiActivityEnable/ { bad = 1 }
    r && match($0, /cuptiEnableCallback\(enable=1, domain=1, cbid=[0-9]+/) {
      c = substr($0, RSTART, RLENGTH); sub(/.*cbid=/, "", c); if (c != ml) bad = 1 }
    END { exit bad || n == 0 }' "$LOG"; then
  echo "FAIL: the resource-only subscription enabled more than cuModuleLoad"
  fail=1
fi

# PARCAGPU_PC_SAMPLING=0: no PC sampling, so no subscription while detached.
run PARCAGPU_DEBUG=1 PARCAGPU_ATTACH_MS=200 PARCAGPU_DETACH_MS=2000 \
  PARCAGPU_PC_SAMPLING=0 MOCK_MODULE_LOAD_AT_MS=1500
if grep -q 'CUPTI subscribed to resource callbacks' "$LOG"; then
  echo "FAIL: PARCAGPU_PC_SAMPLING=0 still subscribed while detached"
  fail=1
fi
grep -q 'PC sampling disabled (PARCAGPU_PC_SAMPLING=0)' "$LOG" || {
  echo "FAIL: PARCAGPU_PC_SAMPLING=0 didn't turn PC sampling off"
  fail=1
}
echo "PARCAGPU_PC_SAMPLING=0: no subscription while detached"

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
