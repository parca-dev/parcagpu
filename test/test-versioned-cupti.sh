#!/bin/bash
# Checks how parcagpu loads CUPTI when no unversioned libcupti.so exists
# (parcagpu#36), against mock CUPTI copies named libcupti.so.12 and .13 and
# the mock driver, which reports CUDA 12.8:
#
#   1. Only libcupti.so.12 on LD_LIBRARY_PATH: parcagpu loads it.
#   2. Only libcupti.so.12 in TRITON_CUPTI_LIB_PATH: parcagpu loads it.
#   3. Only libcupti.so.13: not loaded on a CUDA 12 driver.
#   4. The application already loaded libcupti.so.12: not shared.
#   5. No CUPTI at all.
#
# In 3-5 parcagpu stays inactive and says so. In every case the process
# exits 0: nothing may abort it.
#
# Prerequisites: make local
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="${TEST_BUILD_DIR:-$ROOT/build-local}"
LIB="$BUILD_DIR/lib/libparcagpucupti.so"
CUDA="$BUILD_DIR/lib/libcuda.so"
V12="$BUILD_DIR/versioned-cupti/libcupti.so.12"
V13="$BUILD_DIR/versioned-cupti/libcupti.so.13"
TEST_BIN="$BUILD_DIR/bin/test_versioned_cupti"
for f in "$LIB" "$CUDA" "$V12" "$V13" "$TEST_BIN"; do
  [ -f "$f" ] || { echo "error: $f not found (run 'make local')" >&2; exit 1; }
done

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
# Each case gets a library directory with the mock driver and only the CUPTI
# files it names. libparcagpucupti.so stays in the build directory, which has
# no libcupti.so.12 or .13 to take as bundled.
libdir() {
  local dir="$TMP/$1"
  shift
  mkdir -p "$dir"
  ln -s "$CUDA" "$dir/libcuda.so.1"
  for f in "$@"; do ln -s "$f" "$dir/"; done
  echo "$dir"
}

fail=0
# check <name> <expected InitializeInjection> <expected stderr regex|""> <cmd>
check() {
  local name=$1 want=$2 pattern=$3
  shift 3
  local out err rc
  out="$("$@" 2>"$TMP/stderr")"
  rc=$?
  err="$(cat "$TMP/stderr")"
  if [ "$rc" -ne 0 ]; then
    echo "FAIL: $name: exit status $rc"
    fail=1
  elif [ "$out" != "InitializeInjection=$want" ]; then
    echo "FAIL: $name: got '$out', want InitializeInjection=$want"
    fail=1
  elif [ -n "$pattern" ] && ! grep -qE "$pattern" <<<"$err"; then
    echo "FAIL: $name: stderr does not match '$pattern'"
    fail=1
  else
    echo "PASS: $name"
    return
  fi
  grep -v MOCK_ <<<"$err" | tail -5
}

dir="$(libdir v12 "$V12")"
check "loads libcupti.so.12 from the library path" 1 "" \
  env LD_LIBRARY_PATH="$dir" "$TEST_BIN" "$LIB"

dir="$(libdir override "$V12")"
check "loads libcupti.so.12 from TRITON_CUPTI_LIB_PATH" 1 "" \
  env LD_LIBRARY_PATH="$(libdir driver-only)" TRITON_CUPTI_LIB_PATH="$dir" \
  "$TEST_BIN" "$LIB"

dir="$(libdir v13 "$V13")"
check "skips libcupti.so.13 on a CUDA 12 driver" 0 \
  "inactive: no libcupti found \(tried libcupti.so, libcupti.so.12\)" \
  env LD_LIBRARY_PATH="$dir" "$TEST_BIN" "$LIB"

dir="$(libdir app "$V12")"
check "does not share the application's libcupti.so.12" 0 \
  "inactive: no libcupti found.*libcupti.so.12 \(the application's" \
  env LD_LIBRARY_PATH="$dir" "$TEST_BIN" "$LIB" "$dir/libcupti.so.12"

dir="$(libdir none)"
check "runs without CUPTI" 0 "inactive: no libcupti found" \
  env LD_LIBRARY_PATH="$dir" "$TEST_BIN" "$LIB"

exit "$fail"
