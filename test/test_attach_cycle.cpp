// test_attach_cycle.cpp: unit test for the attach cycle (src/attach_cycle.h)
// on a fake clock: when CUPTI detaches and attaches again, and that
// kernel_stats scale up to the launches made while detached.
//
// Build and run: make test-attach-cycle.

#include "attach_cycle.h"
#include "kernel_activity.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

using parcagpu::AttachCycle;
using parcagpu::kernel_activity::Switch;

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

bool g_on = true;
bool fakeSet(bool on) {
  g_on = on;
  return true;
}

AttachCycle::Launches counts(const Switch &s) {
  const auto l = s.launches();
  return {l.all, l.graphAll};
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
// over ten cycles of 2 s attached and 18 s detached: the launches counted
// while attached plus those estimated at each attach add up to all of
// them, so kernel_stats (Switch::scale) scale the recorded ones up to all.
void testScale() {
  Switch s;
  s.init(fakeSet, true, 10 * kMs, 0);
  const Switch::Inputs always{/*consumer=*/true, /*always=*/true};
  AttachCycle c;
  uint64_t t = 0;
  c.init(2000 * kMs, 18000 * kMs, t, counts(s));
  const auto from = s.launches();
  uint64_t made = 0;
  for (int cycle = 0; cycle < 10; cycle++) {
    // Attached: 1 ms steps of 3 launches, and a graph launch every 100 ms.
    for (int ms = 0; ms < 2000; ms++, t += kMs) {
      for (int i = 0; i < 3; i++)
        s.onCall(t, /*launch=*/true, always);
      if (ms % 100 == 0)
        s.onCall(t, /*launch=*/true, always, false, /*graph=*/true);
      made += 3;
    }
    CHECK(c.detachDue(t));
    c.onDetached(t, counts(s));
    t += 18000 * kMs;
    made += 3 * 18000;
    CHECK(c.attachDue(t));
    const auto unseen = c.onAttached(t, counts(s));
    s.addUnseen(unseen.eager, unseen.graph);
  }
  const auto to = s.launches();
  CHECK(to.all - from.all == made);
  CHECK(to.graphAll - from.graphAll == 10 * 200);
  const auto scale = Switch::scale(from, to);
  CHECK(std::fabs(scale.eager - 10.0) < 1e-9);
  CHECK(std::fabs(scale.graph - 10.0) < 1e-9);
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
