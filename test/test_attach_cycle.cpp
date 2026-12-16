// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

// Unit test for the attach cycle (src/attach_cycle.h) on a fake clock: when
// CUPTI detaches and attaches again, and that the launches estimated while
// detached scale the recorded ones up to every launch.

#include "attach_cycle.h"
#include "launch_counts.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

using parcagpu::AttachCycle;
namespace launch_counts = parcagpu::launch_counts;

namespace {

constexpr uint64_t kMs = 1'000'000ULL;

int g_failures = 0;
#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__,    \
                   #cond);                                                     \
      g_failures++;                                                            \
    }                                                                          \
  } while (0)

AttachCycle::Launches counts() {
  const auto l = launch_counts::snapshot();
  return {l.eager, l.graph};
}

void testDisabled() {
  AttachCycle c;
  c.init(2000 * kMs, 0, 0, {});
  CHECK(!c.enabled());
  CHECK(!c.detachDue(3600'000 * kMs));
}

void testTiming() {
  AttachCycle c;
  c.init(2000 * kMs, 18000 * kMs, 1000 * kMs, {});
  CHECK(c.enabled());
  CHECK(!c.detachDue(2999 * kMs));
  CHECK(c.detachDue(3000 * kMs));
  c.onDetached(3001 * kMs, {4000, 0});
  CHECK(!c.attachDue(21000 * kMs));
  CHECK(c.attachDue(21001 * kMs));
  // 4000 launches in 2001 ms attached, then 18000 ms detached.
  const auto unseen = c.onAttached(21001 * kMs, {4000, 0});
  CHECK(std::llabs((long long)unseen.eager - 35982) <= 1);
  CHECK(unseen.graph == 0);
  // The next attached period starts at the attach.
  CHECK(!c.detachDue(23000 * kMs));
  CHECK(c.detachDue(23001 * kMs));
}

// A process launching at a steady 3,000 kernels and 10 graphs per second,
// over ten cycles of 2 s attached and 18 s detached: the launches seen while
// attached plus those estimated at each attach add up to all of them, so
// kernel_stats scale the recorded ones by 10.
void testScale() {
  AttachCycle c;
  uint64_t t = 0;
  c.init(2000 * kMs, 18000 * kMs, t, counts());
  const auto from = launch_counts::snapshot();
  uint64_t made = 0;
  for (int cycle = 0; cycle < 10; cycle++) {
    // Attached: 1 ms steps of 3 launches, and a graph launch every 100 ms.
    for (int ms = 0; ms < 2000; ms++, t += kMs) {
      for (int i = 0; i < 3; i++)
        launch_counts::noteLaunch(/*graph=*/false);
      if (ms % 100 == 0) {
        launch_counts::noteLaunch(/*graph=*/true);
        made++;
      }
      made += 3;
    }
    CHECK(c.detachDue(t));
    c.onDetached(t, counts());
    t += 18000 * kMs;
    made += 3 * 18000 + 180;
    CHECK(c.attachDue(t));
    const auto unseen = c.onAttached(t, counts());
    launch_counts::addUnseen(unseen.eager + unseen.graph);
  }
  const auto to = launch_counts::snapshot();
  CHECK(to.all() - from.all() == made);
  const double scale =
      double(to.all() - from.all()) / double(to.recorded() - from.recorded());
  CHECK(std::fabs(scale - 10.0) < 1e-9);
}

} // namespace

int main() {
  testDisabled();
  testTiming();
  testScale();
  if (g_failures) {
    std::fprintf(stderr, "test_attach_cycle: %d failures\n", g_failures);
    return 1;
  }
  std::printf("test_attach_cycle: ok\n");
  return 0;
}
