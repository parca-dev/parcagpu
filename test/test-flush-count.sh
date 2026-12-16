#!/bin/bash
# Checks that launches CUPTI doesn't record don't bring on activity flushes
# from application threads. With PC sampling on, kernel activity is off, so
# no buffer completes to reset the flush count: if every reported launch
# counted, the launch callbacks would call cuptiActivityFlushAll every 3000
# launches. Runs the mock workload with PC sampling windows open nearly all
# the time and no kernel records, under bpftrace to raise the cuda_correlation
# semaphore (launches are reported only while a consumer is attached), and
# expects no unforced flush.
#
# Prerequisites: make local, bpftrace, root (re-executes itself with sudo)
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
  exec sudo -E env "PATH=$PATH" "$0" "$@"
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="${TEST_BUILD_DIR:-$ROOT/build-local}"
LIB="$BUILD_DIR/lib/libparcagpucupti.so"
TEST_BIN="$BUILD_DIR/bin/test_cupti_prof"
for f in "$LIB" "$TEST_BIN"; do
  [ -f "$f" ] || { echo "error: $f not found (run 'make local')" >&2; exit 1; }
done
command -v bpftrace >/dev/null || { echo "error: bpftrace not found" >&2; exit 1; }

WORK="$(mktemp -d "${TMPDIR:-/tmp}/parcagpu-flush-count.XXXXXX")"
cleanup() {
  local rc=$?
  [ -n "${TEST_PID:-}" ] && kill "$TEST_PID" 2>/dev/null || true
  [ -n "${SEM_PID:-}" ] && kill "$SEM_PID" 2>/dev/null || true
  wait 2>/dev/null || true
  if [ "$rc" -eq 0 ]; then
    rm -rf "$WORK"
  else
    echo "logs kept in $WORK" >&2
  fi
}
trap cleanup EXIT

env LD_LIBRARY_PATH="$BUILD_DIR/lib:${LD_LIBRARY_PATH:-}" \
  PARCAGPU_PC_SAMPLING_RATE=100000 \
  "$TEST_BIN" "$LIB" --threads=2 --launch-rate=20000 --duration=8 \
  --no-activities > "$WORK/test.log" 2>&1 &
TEST_PID=$!
while kill -0 "$TEST_PID" 2>/dev/null &&
      ! grep -q libparcagpucupti "/proc/$TEST_PID/maps" 2>/dev/null; do
  sleep 0.1
done
bpftrace -p "$TEST_PID" -e "usdt:$LIB:parcagpu:cuda_correlation { @n = count(); }" \
  > "$WORK/sem.log" 2>&1 &
SEM_PID=$!

wait "$TEST_PID" 2>/dev/null || true
TEST_PID=""
kill "$SEM_PID" 2>/dev/null || true
wait "$SEM_PID" 2>/dev/null || true
SEM_PID=""

reported="$(sed -n 's/^@n: \([0-9]*\)$/\1/p' "$WORK/sem.log")"
starts="$(sed -n 's/.*pc_sampling summary: starts=\([0-9]*\).*/\1/p' "$WORK/test.log")"
flushes="$(grep -c 'cuptiActivityFlushAll(flag=0)' "$WORK/test.log" || true)"
echo "reported launches: ${reported:-0}, PC sampling windows: ${starts:-0}, unforced flushes: $flushes"

fail=0
# Enough reported launches that counting them all would have flushed.
if [ "${reported:-0}" -lt 6000 ]; then
  echo "FAIL: only ${reported:-0} launches reported, want >= 6000"
  fail=1
fi
if [ "$flushes" -ne 0 ]; then
  echo "FAIL: $flushes unforced activity flushes from launch callbacks, want 0"
  fail=1
fi
[ "$fail" -eq 0 ] && echo "PASS" || { tail -20 "$WORK/test.log"; exit 1; }
