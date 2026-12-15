// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0
//
// Unit test for GraphCorrelationMap's expiry (correlation_filter.cpp): a graph
// launch whose kernels have not arrived is kept for 10 s, however many
// activity buffers complete meanwhile. Drives CLOCK_MONOTONIC_COARSE itself.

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

static constexpr uint64_t kSecond = 1000000000ULL;

// One completed activity buffer with no kernel records in it.
static void emptyBuffer(GraphCorrelationMap &m, uint32_t &cycle) {
  m.cycle_start(cycle++);
  m.cycle_end();
}

int main() {
  uint32_t cycle = 0;

  // A launch whose kernels haven't arrived outlives any number of buffers
  // completed within the timeout (CUPTI delivers hundreds in one burst).
  {
    GraphCorrelationMap m;
    m.insert(1);
    for (int i = 0; i < 1000; i++)
      emptyBuffer(m, cycle);
    CHECK(m.size() == 1);

    g_coarseNs += 9 * kSecond;
    emptyBuffer(m, cycle);
    CHECK(m.size() == 1); // 9 s: still waiting

    g_coarseNs += 2 * kSecond;
    emptyBuffer(m, cycle);
    CHECK(m.size() == 0); // 11 s and no kernel: dropped
  }

  // A launch whose kernels arrived is dropped once a buffer cycle in each
  // slot has passed without them, whatever the time.
  {
    GraphCorrelationMap m;
    m.insert(2);
    m.cycle_start(cycle);
    CHECK(m.check_and_mark_seen(2, cycle));
    m.cycle_end();
    cycle++;
    CHECK(m.size() == 1);
    emptyBuffer(m, cycle);
    CHECK(m.size() == 1); // the kernel's slot not cleared yet
    emptyBuffer(m, cycle);
    CHECK(m.size() == 0);
    CHECK(!m.check_and_mark_seen(2, cycle));
  }

  if (failures) {
    fprintf(stderr, "%d failures\n", failures);
    return 1;
  }
  fprintf(stderr, "PASS\n");
  return 0;
}
