// test_kernel_activity.cpp — unit test for the kernel activity switch
// (src/kernel_activity.cpp), no CUDA needed: windows, holds, consumers, failed
// enables and launch counts on a fake clock, then launching threads on a real
// one checking that a launch counted as recorded ran with kernel activity on.
//
// Build and run: make test-kernel-activity (with ThreadSanitizer).

#include "kernel_activity.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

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

// The fake CUPTI: kernel activity state and calls.
std::atomic<bool> g_on{false};
std::atomic<int> g_enables{0}, g_disables{0}, g_badToggles{0};
std::atomic<bool> g_failEnable{false};

bool fakeSet(bool on) {
  if (on && g_failEnable.load())
    return false;
  if (g_on.exchange(on) == on)
    g_badToggles++; // enabled twice, or disabled twice
  (on ? g_enables : g_disables)++;
  return true;
}

void reset(bool on) {
  g_on = on;
  g_enables = g_disables = g_badToggles = 0;
  g_failEnable = false;
}

const Switch::Inputs kWindows{/*consumer=*/true, /*always=*/false};
const Switch::Inputs kAlways{/*consumer=*/true, /*always=*/true};
const Switch::Inputs kNoConsumer{/*consumer=*/false, /*always=*/false};

// n launches at time t.
void launches(Switch &s, uint64_t t, int n, Switch::Inputs in = kWindows) {
  for (int i = 0; i < n; i++)
    s.onCall(t, /*launch=*/true, in);
}

void testAlways() {
  reset(true);
  Switch s;
  s.init(fakeSet, true, 10 * kMs, 90 * kMs);
  launches(s, 1 * kMs, 100, kAlways);
  launches(s, 500 * kMs, 100, kAlways);
  CHECK(g_on);
  CHECK(g_enables == 0 && g_disables == 0);
  CHECK(s.recorded(s.epoch()));
  // A gap of 0 is the same as always.
  reset(true);
  Switch z;
  z.init(fakeSet, true, 10 * kMs, 0);
  launches(z, 1 * kMs, 100);
  launches(z, 500 * kMs, 100);
  CHECK(g_on && g_disables == 0);
}

void testWindows() {
  reset(true);
  Switch s;
  s.init(fakeSet, true, 10 * kMs, 90 * kMs);
  launches(s, 0, 100); // window opens at 0 (already on)
  CHECK(g_on);
  const uint64_t inWindow = s.epoch();
  CHECK(s.recorded(inWindow));
  launches(s, 10 * kMs, 1); // window over, enough launches: gap
  CHECK(!g_on && g_disables == 1);
  CHECK(!s.recorded(inWindow)); // a launch spanning the close isn't recorded
  CHECK(!s.recorded(s.epoch()));
  launches(s, 50 * kMs, 100);
  CHECK(!g_on);
  launches(s, 100 * kMs, 1); // gap over: next window
  CHECK(g_on && g_enables == 1);
  CHECK(s.recorded(s.epoch()));
  launches(s, 105 * kMs, 100);
  launches(s, 110 * kMs, 1);
  CHECK(!g_on && g_disables == 2);

  // Counted with the state they run with: the launch that closes a window
  // as not recorded, the one that opens the next as recorded.
  const auto l = s.launches();
  CHECK(l.all == 303);
  CHECK(l.recorded == 100 + 1 + 100);
  CHECK(g_badToggles == 0);
}

// A window stays open until it has seen kMinWindowLaunches launches.
void testSparse() {
  reset(true);
  Switch s;
  s.init(fakeSet, true, 10 * kMs, 90 * kMs);
  for (uint64_t t = 0; t < 500 * kMs; t += 10 * kMs)
    launches(s, t, 1);
  CHECK(g_on && g_disables == 0);
  launches(s, 500 * kMs, (int)Switch::kMinWindowLaunches);
  launches(s, 501 * kMs, 1);
  CHECK(!g_on && g_disables == 1);
}

void testConsumer() {
  reset(true);
  Switch s;
  s.init(fakeSet, true, 10 * kMs, 90 * kMs);
  launches(s, 0, 1, kNoConsumer);
  CHECK(!g_on && g_disables == 1);
  launches(s, 1000 * kMs, 100, kNoConsumer);
  CHECK(!g_on && g_enables == 0);
  launches(s, 2000 * kMs, 1); // attached: a window opens at once
  CHECK(g_on && g_enables == 1);
  const auto l = s.launches();
  CHECK(l.all == 102 && l.recorded == 1); // the launch that turned it on
  CHECK(g_badToggles == 0);
}

void testHold() {
  reset(true);
  Switch s;
  s.init(fakeSet, true, 10 * kMs, 90 * kMs);
  launches(s, 0, 10);
  s.hold();
  CHECK(!g_on && g_disables == 1);
  s.hold(); // a second context
  launches(s, 200 * kMs, 100);
  CHECK(!g_on);
  s.release();
  launches(s, 300 * kMs, 100);
  CHECK(!g_on);
  s.release(); // the last one: the next launch turns it on
  CHECK(!g_on);
  launches(s, 400 * kMs, 1);
  CHECK(g_on && g_enables == 1);
  s.release(); // unbalanced: ignored
  CHECK(g_badToggles == 0);
}

void testEnableFails() {
  reset(true);
  Switch s;
  s.init(fakeSet, true, 10 * kMs, 90 * kMs);
  launches(s, 0, 100);
  launches(s, 10 * kMs, 1);
  CHECK(!g_on);
  g_failEnable = true;
  launches(s, 100 * kMs, 1);
  CHECK(!g_on);
  CHECK(!s.recorded(s.epoch()));
  g_failEnable = false;
  launches(s, 101 * kMs, 1); // not retried until kRetryNs later
  CHECK(!g_on);
  launches(s, 100 * kMs + Switch::kRetryNs, 1);
  CHECK(g_on);
  // Never enabled at startup: the switch does nothing.
  reset(false);
  Switch dead;
  dead.init(nullptr, false, 10 * kMs, 90 * kMs);
  launches(dead, 0, 100);
  launches(dead, 1000 * kMs, 100, kAlways);
  CHECK(!g_on && g_enables == 0 && g_disables == 0);
}

// No change while frozen (a stream capture), launches still counted.
void testFrozen() {
  reset(true);
  Switch s;
  s.init(fakeSet, true, 10 * kMs, 90 * kMs);
  launches(s, 0, 100);
  for (int i = 0; i < 10; i++)
    s.onCall(50 * kMs, true, kWindows, /*frozen=*/true);
  CHECK(g_on && g_disables == 0);
  CHECK(s.launches().all == 110);
  launches(s, 51 * kMs, 1);
  CHECK(!g_on && g_disables == 1);
}

void testShutdown() {
  reset(true);
  Switch s;
  s.init(fakeSet, true, 10 * kMs, 0);
  s.shutdown();
  CHECK(!s.recorded(s.epoch()));
  launches(s, 1000 * kMs, 100, kAlways);
  CHECK(g_enables == 0 && g_disables == 0); // the caller disables
}

// Launching threads on a real clock, short windows, and a thread holding and
// releasing (PC sampling). A launch whose EXIT finds recorded() must have run
// with kernel activity on throughout.
void testThreads() {
  reset(true);
  Switch s;
  auto now = [] {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  };
  s.init(fakeSet, true, 1 * kMs, 2 * kMs);
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> recorded{0}, notRecorded{0}, violations{0};
  std::vector<std::thread> threads;
  for (int i = 0; i < 6; i++) {
    threads.emplace_back([&] {
      while (!stop.load(std::memory_order_relaxed)) {
        s.onCall(now(), true, kWindows); // ENTER
        const uint64_t e = s.epoch();
        const bool onBefore = g_on.load();
        const bool onAfter = g_on.load(); // the launch
        if (s.recorded(e)) {              // EXIT
          if (!onBefore || !onAfter)
            violations++;
          recorded++;
        } else {
          notRecorded++;
        }
      }
    });
  }
  threads.emplace_back([&] {
    while (!stop.load(std::memory_order_relaxed)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(7));
      s.hold();
      std::this_thread::sleep_for(std::chrono::milliseconds(3));
      s.release();
    }
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  stop = true;
  for (auto &t : threads)
    t.join();
  std::printf("threads: recorded=%lu not_recorded=%lu enables=%d "
              "disables=%d violations=%lu bad_toggles=%d\n",
              (unsigned long)recorded.load(), (unsigned long)notRecorded.load(),
              g_enables.load(), g_disables.load(),
              (unsigned long)violations.load(), g_badToggles.load());
  CHECK(violations == 0);
  CHECK(g_badToggles == 0);
  CHECK(recorded > 0 && notRecorded > 0);
  CHECK(g_enables > 10);
}

} // namespace

int main() {
  testAlways();
  testWindows();
  testSparse();
  testConsumer();
  testHold();
  testEnableFails();
  testFrozen();
  testShutdown();
  testThreads();
  if (g_failures) {
    std::printf("FAIL: %d checks failed\n", g_failures);
    return 1;
  }
  std::printf("PASS\n");
  return 0;
}
