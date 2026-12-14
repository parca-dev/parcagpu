// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0
//
// Unit test for CorrelationFilter's expiry (correlation_filter.cpp): a launch
// that never gets a kernel record, as in stream capture, is kept for one to
// two generations (kGenerationSecs each), then dropped. Generations turn over
// on insert. Drives CLOCK_MONOTONIC_COARSE itself.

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
static constexpr uint64_t kGenMs = CorrelationFilter::kGenerationSecs * 1000;

int main() {
  static_assert(CorrelationFilter::kGenerationSecs == 5,
                "the times in the comments below assume 5 s generations");

  // A launch with a kernel record is removed by it.
  {
    CorrelationFilter f;
    f.insert(1);
    CHECK(f.check_and_remove(1));
    CHECK(!f.check_and_remove(1));
    CHECK(f.size() == 0);
  }

  // An entry survives one turnover and is dropped at the next.
  {
    CorrelationFilter f;
    f.insert(1); // the generation starts, t=0
    g_coarseNs += (kGenMs - 1) * kMs;
    f.insert(2); // t=4.999: same generation
    CHECK(f.size() == 2);

    g_coarseNs += 1 * kMs;
    f.insert(3); // t=5: turnover, 1 and 2 become the previous generation
    CHECK(f.size() == 3);

    g_coarseNs += 4000 * kMs;
    CHECK(f.check_and_remove(2)); // 4 s after insert, from previous: matches

    g_coarseNs += 1000 * kMs;
    f.insert(4); // t=10: turnover, 1 dropped, 3 becomes previous
    CHECK(f.size() == 2);
    CHECK(!f.check_and_remove(1));
    CHECK(f.check_and_remove(3));
    CHECK(f.check_and_remove(4));
    CHECK(f.size() == 0);
  }

  // The shortest life: an entry inserted just before a turnover is still
  // kept for a full generation after it.
  {
    CorrelationFilter f;
    f.insert(1); // the generation starts
    g_coarseNs += (kGenMs - 1) * kMs;
    f.insert(2); // just before the turnover
    g_coarseNs += 1 * kMs;
    f.insert(3); // turnover: 2 becomes previous
    g_coarseNs += (kGenMs - 1) * kMs;
    f.insert(4); // same generation as 3: 2 is kept
    CHECK(f.check_and_remove(2));
  }

  // After two generations with no insert, the next insert drops both, as
  // everything in them is at least a generation old.
  {
    CorrelationFilter f;
    f.insert(1);
    g_coarseNs += (kGenMs - 1) * kMs;
    f.insert(2); // 4.999 s into the generation
    g_coarseNs += (kGenMs + 1) * kMs;
    f.insert(3); // 10 s after the generation start; 2 is 5 s old
    CHECK(f.size() == 1);
    CHECK(!f.check_and_remove(1));
    CHECK(!f.check_and_remove(2));
    CHECK(f.check_and_remove(3));
  }

  // No insert, no turnover: entries stay until the next insert. Only inserts
  // grow the filter, so nothing needs dropping without one.
  {
    CorrelationFilter f;
    f.insert(1);
    g_coarseNs += 60000 * kMs;
    CHECK(f.check_and_remove(1));
  }

  if (failures) {
    fprintf(stderr, "%d failures\n", failures);
    return 1;
  }
  fprintf(stderr, "PASS\n");
  return 0;
}
