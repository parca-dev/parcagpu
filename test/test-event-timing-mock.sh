#!/usr/bin/env bash
# Event timing test: runs test_cupti_prof (mock CUPTI, mock CUDA events),
# attaches bpftrace and checks where kernel timings come from.
#
# Phase events:    cuda_correlation + kernel_executed attached, no
#                  kernel_stats: kernel activity stays off and every reported
#                  launch is event-timed (mock_cuda's events; the mock's
#                  cuptiGetStreamIdEx says stream 7, its activity records
#                  stream 1), one kernel_executed per cuda_correlation.
# Phase capture:   every stream reports a capture (MOCK_CUDA_CAPTURING): no
#                  launch is event-timed or reported.
# Phase activity:  kernel_stats attached too: kernel activity turns on and
#                  timings come from the mock's activity records (stream 1);
#                  none from events.
#
# Prerequisites:
#   make local
#   bpftrace
#
# Usage:
#   sudo -E test/test-event-timing-mock.sh

set -euo pipefail

# BPF needs root. Re-exec under sudo, keeping the environment and PATH.
if [ "$(id -u)" -ne 0 ]; then
  exec sudo -E env "PATH=$PATH" "$0" "$@"
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="${TEST_BUILD_DIR:-$ROOT/build-local}"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/parcagpu-evtiming.XXXXXX")"

LIB="$BUILD_DIR/lib/libparcagpucupti.so"
TEST_BIN="$BUILD_DIR/bin/test_cupti_prof"

for f in "$LIB" "$TEST_BIN"; do
  [ -e "$f" ] || { echo "error: $f not found" >&2; exit 1; }
done
command -v bpftrace >/dev/null || { echo "error: bpftrace not found" >&2; exit 1; }

cleanup() {
  local rc=$?
  [ -n "${TEST_PID:-}" ] && kill "$TEST_PID" 2>/dev/null || true
  wait 2>/dev/null || true
  if [ "$rc" -eq 0 ]; then
    rm -rf "$WORK"
  else
    echo "logs kept in $WORK" >&2
  fi
}
trap cleanup EXIT

PASS=true
check_expr() {
  if eval "$2"; then echo "PASS: $1"; else echo "FAIL: $1" >&2; PASS=false; fi
}
# Value of "@name: N" in a bpftrace log, 0 if absent.
val() {
  local v
  v=$(grep -oE "^@$1: [0-9]+" "$2" | grep -oE "[0-9]+$" | tail -1 || true)
  echo "${v:-0}"
}

# The probes every phase attaches; $1 adds kernel_stats. Counts run from 2 s to 4 s
# after BEGIN: every probe attached, kernel activity caught up with them, and
# none detached yet (bpftrace detaches them one by one when it exits).
# bpftrace reads USDT arguments past arg5 only on some architectures (x86_64
# stops at arg5), so the name check (arg7) runs where it can.
NAME_CHECK=""
if [ "$(uname -m)" = aarch64 ]; then
  NAME_CHECK='
  if (arg4 == 7 && str(arg7) == "mock_kernel") { @ev_named = count(); }
  if (arg4 == 7 && str(arg7) == "graph[5] 3x mock_gemm") { @ev_graph_named = count(); }'
fi
bt_prog() {
  local on='/@t0 && nsecs > @t0 + 2000000000 && nsecs < @t0 + 4000000000/'
  local prog='
BEGIN { @t0 = nsecs; }
usdt:'"$LIB"':parcagpu:cuda_correlation '"$on"' { @corr = count(); }
usdt:'"$LIB"':parcagpu:kernel_executed '"$on"' {
  @kexec = count();
  if (arg4 == 7) { @ev = count(); }
  if (arg4 == 1) { @act = count(); }
  if (arg1 < arg0) { @backwards = count(); }
  if (arg4 == 7 && arg5 != 0) { @ev_graph = count(); }
  if (arg4 == 7 && arg5 == 1) { @ev_graph_unnamed = count(); }'"$NAME_CHECK"'
}
usdt:'"$LIB"':parcagpu:activity_batch '"$on"' { @batch = count(); }'
  if [ "${1:-}" = stats ]; then
    prog="$prog"'
usdt:'"$LIB"':parcagpu:kernel_stats '"$on"' { @stats = count(); }'
  fi
  echo "$prog"
}

# run PHASE [stats] [ENV=VAL...]: start test_cupti_prof, attach bpftrace for
# 6 s, write $WORK/PHASE.bt and $WORK/PHASE.err.
run() {
  local phase=$1 stats=$2
  shift 2
  env "$@" LD_LIBRARY_PATH="$BUILD_DIR/lib:${LD_LIBRARY_PATH:-}" \
    PARCAGPU_DEBUG=1 \
    "$TEST_BIN" "$LIB" --duration=8 --launch-rate=50 --graph-rate=20 \
    > /dev/null 2> "$WORK/$phase.err" &
  TEST_PID=$!
  until grep -q libparcagpucupti "/proc/$TEST_PID/maps" 2>/dev/null ||
      ! kill -0 "$TEST_PID" 2>/dev/null; do
    sleep 0.1
  done
  sleep 1
  local alive=yes
  kill -0 "$TEST_PID" 2>/dev/null || alive=no
  timeout -s INT 6 bpftrace -p "$TEST_PID" -e "$(bt_prog "$stats")" \
    > "$WORK/$phase.bt" 2>&1 || true
  kill "$TEST_PID" 2>/dev/null || true
  local rc=0
  wait "$TEST_PID" 2>/dev/null || rc=$?
  TEST_PID=""
  echo "--- $phase:"
  if ! grep -E "^@" "$WORK/$phase.bt"; then
    # Nothing counted: show why (bpftrace error, or the workload died).
    echo "no counts; test_cupti_prof alive at attach: $alive, exit status $rc"
    echo "bpftrace output:"
    tail -20 "$WORK/$phase.bt"
    echo "test_cupti_prof stderr:"
    tail -20 "$WORK/$phase.err"
  fi
}

echo "=== Phase events ==="
run events nostats
B="$WORK/events.bt"
check_expr "launches reported" "[ $(val corr "$B") -gt 0 ]"
check_expr "kernel timings from events (stream 7)" "[ $(val ev "$B") -gt 0 ]"
check_expr "no kernel timings from activity records" "[ $(val act "$B") -eq 0 ]"
# Each launch fires kernel_executed and activity_batch (at a later launch's
# EXIT, once its events complete) and cuda_correlation: equal but for the
# window's edges.
check_expr "every reported launch timed (kernel_executed = cuda_correlation, ±3)" \
  "[ $(( $(val kexec "$B") - $(val corr "$B") )) -ge -3 ] && [ $(( $(val kexec "$B") - $(val corr "$B") )) -le 3 ]"
check_expr "activity_batch fired per timed launch (±3)" \
  "[ $(( $(val batch "$B") - $(val kexec "$B") )) -ge -3 ] && [ $(( $(val batch "$B") - $(val kexec "$B") )) -le 3 ]"
if [ -n "$NAME_CHECK" ]; then
  check_expr "kernel launches named after the kernel" "[ $(val ev_named "$B") -gt 0 ]"
fi
check_expr "graph launches timed as one record" "[ $(val ev_graph "$B") -gt 0 ]"
# test_cupti_prof captures and instantiates the graph its launches run: each
# carries the graph's id (a hash; 1 is an unnamed graph's) and name.
check_expr "every graph launch named after its graph" "[ $(val ev_graph_unnamed "$B") -eq 0 ]"
if [ -n "$NAME_CHECK" ]; then
  check_expr "graph name: kernel count, top kernel's nodes and name" \
    "[ $(val ev_graph_named "$B") -eq $(val ev_graph "$B") ]"
fi
check_expr "no record ends before it starts" "[ $(val backwards "$B") -eq 0 ]"
check_expr "startup log says timings come from CUDA events" \
  "grep -q 'kernel timings from CUDA events' '$WORK/events.err'"

echo "=== Phase capture ==="
run capture nostats MOCK_CUDA_CAPTURING=1
B="$WORK/capture.bt"
check_expr "no launch event-timed on a capturing stream" "[ $(val ev "$B") -eq 0 ]"
check_expr "no launch reported" "[ $(val corr "$B") -eq 0 ]"

echo "=== Phase activity ==="
run activity stats
B="$WORK/activity.bt"
check_expr "kernel activity turned on for kernel_stats" \
  "grep -q 'kernel activity on: kernel_stats wanted' '$WORK/activity.err'"
check_expr "kernel timings from activity records (stream 1)" "[ $(val act "$B") -gt 0 ]"
check_expr "kernel_stats fired" "[ $(val stats "$B") -gt 0 ]"
check_expr "no event timings once activity is on" "[ $(val ev "$B") -eq 0 ]"

if $PASS; then
  echo
  echo "=== ALL CHECKS PASSED ==="
else
  echo
  echo "=== SOME CHECKS FAILED ===" >&2
  exit 1
fi
