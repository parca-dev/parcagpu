#!/bin/bash
# Mock cuda_blocking_call test: runs test_cupti_prof (mock CUPTI) with fake
# stream syncs (--sync-us) and checks the cuda_blocking_call USDT probe.
# No GPU needed.
#
# Phase 1 (default threshold, 10 us): every 200 us sync is reported with
#   weight == duration; runtime syncs are reported once (cbid 131), not
#   again as their nested driver call; pure driver syncs report cbid -126.
# Blocking calls are agent-only: the probe phases run test/agentctl/testagent
#   to set PARCAGPU_FEATURE_BLOCKING_CALLS; phase "off" runs without it and
#   checks that no blocking callbacks are enabled and nothing fires.
# Phase 2 (PARCAGPU_BLOCKING_THRESHOLD_US=1000): 200 us syncs are below T, so
#   only some are reported, each with weight == T.
#
# Prerequisites:
#   make local test-agent
#   bpftrace
#
# Usage:
#   sudo -E test/test-blocking-mock.sh

set -euo pipefail

# BPF needs root. Re-exec under sudo, keeping the environment and PATH.
if [ "$(id -u)" -ne 0 ]; then
  exec sudo -E env "PATH=$PATH" "$0" "$@"
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="${TEST_BUILD_DIR:-$ROOT/build-local}"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/parcagpu-blocking-mock.XXXXXX")"

LIB="$BUILD_DIR/lib/libparcagpucupti.so"
TEST_BIN="$BUILD_DIR/bin/test_cupti_prof"
AGENT="$ROOT/test/agentctl/testagent"
SYNC_US=200
FEATURE_BLOCKING_CALLS=0x2 # PARCAGPU_FEATURE_BLOCKING_CALLS

for f in "$LIB" "$TEST_BIN" "$AGENT"; do
  [ -e "$f" ] || { echo "error: $f not found" >&2; exit 1; }
done
command -v bpftrace >/dev/null || { echo "error: bpftrace not found" >&2; exit 1; }

cleanup() {
  local rc=$?
  [ -n "${TEST_PID:-}" ] && kill "$TEST_PID" 2>/dev/null || true
  [ -n "${AGENT_PID:-}" ] && kill "$AGENT_PID" 2>/dev/null || true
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

# Per signed cbid: events, min duration, and weight mismatches against
# EXPECTED_WEIGHT (0 = expect weight == duration).
BT_PROG='usdt:'"$LIB"':parcagpu:cuda_blocking_call {
  @events[(int32)arg2] = count();
  @min_dur[(int32)arg2] = min(arg1 - arg0);
  @bad_weight[(int32)arg2] = sum(arg4 != ($1 == 0 ? arg1 - arg0 : $1) ? 1 : 0);
}'

# run_phase NAME THRESHOLD_US EXPECTED_WEIGHT_NS [ENABLE] — sets TEST_LOG /
# BT_LOG. ENABLE defaults to 1: testagent turns blocking calls on; pass "" to
# run without an agent.
run_phase() {
  local name="$1" threshold="$2" expected="$3" enable="${4-1}"
  TEST_LOG="$WORK/$name-test.log"
  BT_LOG="$WORK/$name-bt.log"

  echo "=== Phase $name: sync-us=$SYNC_US threshold=${threshold:-default} ==="
  env LD_LIBRARY_PATH="$BUILD_DIR/lib:${LD_LIBRARY_PATH:-}" \
    ${threshold:+PARCAGPU_BLOCKING_THRESHOLD_US=$threshold} \
    "$TEST_BIN" "$LIB" --launch-rate=50 --sync-us=$SYNC_US --duration=5 \
    > "$TEST_LOG" 2>&1 &
  TEST_PID=$!
  while kill -0 "$TEST_PID" 2>/dev/null &&
        ! grep -q libparcagpucupti "/proc/$TEST_PID/maps" 2>/dev/null; do
    sleep 0.1
  done

  if [ -n "$enable" ]; then
    AGENT_LOG="$WORK/$name-agent.log"
    "$AGENT" -pid "$TEST_PID" -features "$FEATURE_BLOCKING_CALLS" > "$AGENT_LOG" 2>&1 &
    AGENT_PID=$!
    while kill -0 "$AGENT_PID" 2>/dev/null && ! grep -q '^acked' "$AGENT_LOG"; do
      sleep 0.1
    done
    grep -q '^acked' "$AGENT_LOG" || { cat "$AGENT_LOG" >&2; echo "FAIL: agent config not acked" >&2; exit 1; }
  fi

  # bpftrace attaches after the workload starts (it needs the PID), so
  # early calls are missed; checks compare with <=. It exits with the target.
  bpftrace -p "$TEST_PID" -e "$BT_PROG" "$expected" > "$BT_LOG" 2>&1 || true
  wait "$TEST_PID" 2>/dev/null || true
  TEST_PID=""
  [ -n "${AGENT_PID:-}" ] && { wait "$AGENT_PID" 2>/dev/null || true; AGENT_PID=""; }

  grep -E "^Sync calls:" "$TEST_LOG" || true
  grep -E "^@" "$BT_LOG" || true
}

calls() { grep -oE "$1=[0-9]+" "$TEST_LOG" | cut -d= -f2 || echo 0; }
val() { # val MAP CBID
  local v
  v=$(grep -E "^@$1\[$2\]: " "$BT_LOG" | awk '{ print $2 }' || true)
  echo "${v:-0}"
}

# --- Phase 1: default threshold ---
run_phase default "" 0
RT_CALLS=$(calls runtime); DRV_CALLS=$(calls driver)
RT_EV=$(val events 131); DRV_EV=$(val events -126)
OTHER=$(grep -E "^@events\[" "$BT_LOG" | grep -cvE "^@events\[(131|-126)\]" || true)

check_expr "runtime cudaStreamSynchronize reported (cbid 131)" "[ $RT_EV -gt 0 ]"
check_expr "driver cuStreamSynchronize reported (cbid -126)"  "[ $DRV_EV -gt 0 ]"
check_expr "runtime events <= runtime calls ($RT_EV <= $RT_CALLS)" "[ $RT_EV -le $RT_CALLS ]"
check_expr "nested driver call not double-reported ($DRV_EV <= $DRV_CALLS)" "[ $DRV_EV -le $DRV_CALLS ]"
check_expr "no unexpected cbids" "[ $OTHER -eq 0 ]"
check_expr "runtime durations >= ${SYNC_US}us" "[ $(val min_dur 131) -ge $((SYNC_US * 1000)) ]"
check_expr "driver durations >= ${SYNC_US}us"  "[ $(val min_dur -126) -ge $((SYNC_US * 1000)) ]"
check_expr "weight == duration above threshold" \
  "[ $(val bad_weight 131) -eq 0 ] && [ $(val bad_weight -126) -eq 0 ]"

# --- Phase 2: threshold above call duration ---
run_phase subthreshold 1000 1000000
CALLS=$(( $(calls runtime) + $(calls driver) ))
EV=$(( $(val events 131) + $(val events -126) ))

check_expr "sub-threshold calls sampled ($EV of $CALLS)" "[ $EV -gt 0 ] && [ $EV -lt $CALLS ]"
check_expr "sub-threshold weight == T" \
  "[ $(val bad_weight 131) -eq 0 ] && [ $(val bad_weight -126) -eq 0 ]"

# --- Phase 3: off without an agent, even with the retired variable set ---
PARCAGPU_BLOCKING_CALLS=1 run_phase off "" 0 ""
OFF_EV=$({ grep -E "^@events\[" "$BT_LOG" || true; } | awk '{ s += $2 } END { print s + 0 }')
# cbid 131 (runtime cudaStreamSynchronize) is enabled only by the blocking list.
OFF_EN=$(grep -c "cuptiEnableCallback(enable=1, domain=2, cbid=131)" "$TEST_LOG" || true)
check_expr "no events without an agent ($OFF_EV)" "[ $OFF_EV -eq 0 ]"
check_expr "blocking callbacks not enabled without an agent" "[ $OFF_EN -eq 0 ]"

if $PASS; then
  echo; echo "=== ALL CHECKS PASSED ==="
else
  echo; echo "=== SOME CHECKS FAILED ===" >&2
  exit 1
fi
