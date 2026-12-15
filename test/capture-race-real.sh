#!/usr/bin/env bash
# capture-race-real.sh: real-GPU guard for event timing during stream
# captures. Runs capture_race (captures in every mode racing eager launches on
# other threads) under the shim with cuda_correlation and kernel_executed
# attached, so sampled launches are event-timed. Event timing must never
# record into or invalidate a capture: capture_race exits non-zero on any
# capture error. Also checks that launches were event-timed at all.
# Needs an NVIDIA GPU, nvcc, bpftrace, root; stop any parca-agent first.
set -euo pipefail

# BPF needs root. Re-exec under sudo, keeping the environment and PATH.
if [ "$(id -u)" -ne 0 ]; then
  exec sudo -E env "PATH=$PATH" "$0" "$@"
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${TEST_BUILD_DIR:-$ROOT/build-local}"
LIB="$BUILD_DIR/lib/libparcagpucupti.so"
SECS="${1:-12}"
WORK="$(mktemp -d)"
BIN="$WORK/capture_race"
trap 'rm -rf "$WORK"' EXIT

[ -f "$LIB" ] || { echo "error: $LIB not found — run 'make local' first" >&2; exit 1; }
command -v nvcc >/dev/null || { echo "error: nvcc not found" >&2; exit 1; }
command -v bpftrace >/dev/null || { echo "error: bpftrace not found" >&2; exit 1; }

echo "=== Building capture_race ==="
nvcc -O2 -std=c++17 -o "$BIN" "$ROOT/test/capture_race.cu"

echo "=== Running capture_race under the shim (${SECS}s) ==="
CUDA_INJECTION64_PATH="$LIB" "$BIN" "$SECS" 2 2 >"$WORK/out" 2>"$WORK/err" &
APP_PID=$!
for _ in $(seq 1 100); do
  grep -q libparcagpucupti "/proc/$APP_PID/maps" 2>/dev/null && break
  sleep 0.1
done
timeout -s INT $((SECS - 4)) bpftrace -p "$APP_PID" -e "
  usdt:$LIB:parcagpu:cuda_correlation { @corr = count(); }
  usdt:$LIB:parcagpu:kernel_executed { @timed = count(); }" \
  >"$WORK/bt" 2>&1 || true
RC=0
wait "$APP_PID" || RC=$?

echo "=== Results ==="
cat "$WORK/out"
head -20 "$WORK/err"
grep -E "^@" "$WORK/bt" || true

TIMED=$(grep -oE "^@timed: [0-9]+" "$WORK/bt" | grep -oE "[0-9]+$" || echo 0)
PASS=true
if [ "$RC" -ne 0 ]; then
  echo "FAIL: capture_race exited $RC (a capture failed)" >&2
  PASS=false
else
  echo "PASS: every capture succeeded"
fi
if [ "${TIMED:-0}" -gt 0 ]; then
  echo "PASS: $TIMED launches event-timed"
else
  echo "FAIL: no launch was event-timed" >&2
  PASS=false
fi
$PASS
