// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0
//
// Unit test for CorrelationFilter's expiry (correlation_filter.cpp): a launch
// that never gets a kernel record, as in stream capture, is dropped after
// 10 s, checked at most once a second. Drives CLOCK_MONOTONIC_COARSE itself.

#include "correlation_filter.h"

#include <cstdint>
#include <cstdio>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

using namespace parcagpu;

static int failures = 0;

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
      failures++;                                                              \
    }                                                                          \
  } while (0)

// CLOCK_MONOTONIC_COARSE as seen by correlation_filter.cpp (coarseNowNs),
// which is linked into this binary; other clocks are the real ones.
static uint64_t g_coarseNs = 1000ULL * 1000000000ULL;

extern "C" int clock_gettime(clockid_t clk, struct timespec *ts) noexcept {
  if (clk == CLOCK_MONOTONIC_COARSE) {
    ts->tv_sec = (time_t)(g_coarseNs / 1000000000ULL);
    ts->tv_nsec = (long)(g_coarseNs % 1000000000ULL);
    return 0;
  }
  return (int)syscall(SYS_clock_gettime, clk, ts);
}

static constexpr uint64_t kMs = 1000000ULL;

int main() {
  CorrelationFilter f;

  // A launch with a kernel record is removed by it.
  f.insert(1);
  CHECK(f.check_and_remove(1));
  CHECK(!f.check_and_remove(1));
  CHECK(f.size() == 0);

  // Launches with no kernel record: kept for 10 s, then dropped.
  f.insert(2);
  g_coarseNs += 600 * kMs;
  f.insert(3);
  g_coarseNs += 8400 * kMs; // 2 is 9 s old
  f.expire();
  CHECK(f.size() == 2);

  g_coarseNs += 1500 * kMs; // 2 is 10.5 s old, 3 is 9.9 s
  f.expire();
  CHECK(f.size() == 1);
  CHECK(!f.check_and_remove(2));

  // Within a second of the last check, nothing is checked.
  g_coarseNs += 400 * kMs; // 3 is 10.3 s old
  f.expire();
  CHECK(f.size() == 1);

  g_coarseNs += 700 * kMs; // a second since the last check
  f.expire();
  CHECK(f.size() == 0);
  CHECK(!f.check_and_remove(3));

  // A launch whose record arrives late but within 10 s still matches.
  f.insert(4);
  g_coarseNs += 9000 * kMs;
  f.expire();
  CHECK(f.check_and_remove(4));

  if (failures) {
    fprintf(stderr, "%d failures\n", failures);
    return 1;
  }
  fprintf(stderr, "PASS\n");
  return 0;
}
