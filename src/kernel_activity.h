// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef PARCAGPU_KERNEL_ACTIVITY_H_
#define PARCAGPU_KERNEL_ACTIVITY_H_

#include <atomic>
#include <cstdint>
#include <mutex>

namespace parcagpu::kernel_activity {

// Turns CUPTI kernel activity (CONCURRENT_KERNEL) on and off for the process.
//
// While kernel activity is on, CUPTI adds a few microseconds of host time to
// every kernel launch, but parcagpu emits kernel_executed only for the
// launches its rate limiter samples (about 100/s). So by default kernel
// activity is on in windows: on for windowNs, then off for gapNs. A window
// closes only once it has seen kMinWindowLaunches launches, so a process that
// launches rarely, where the cost doesn't matter, keeps it on. The rate
// limiter only samples launches that kernel activity records (recorded()),
// and its tokens accrue while it is off, so it still samples about its rate.
// kernel_stats then count the kernels of the recorded launches only, and are
// scaled up by launches() / recorded launches.
//
// Kernel activity is also off while nothing consumes its records (no
// cuda_correlation consumer: activity buffers are not even allocated), and
// while any context has PC sampling enabled (hold()). With always set (or a
// gap of 0) it is on whenever it may be, as before windows.
//
// The state changes on the CUDA API callbacks of the launching threads
// (onCall), never on a timer: a process that doesn't launch pays nothing and
// needs no thread. Changes are serialized by a mutex that the launch path
// only tries to take, so a launch never waits for one.
class Switch {
public:
  // Turns kernel activity on or off; true on success. Called with the
  // switch's mutex held, which nothing on the activity buffer thread takes.
  using SetFn = bool (*)(bool on);

  // Inputs of the decision that come from outside, read on every call.
  struct Inputs {
    bool consumer; // a consumer for the records is attached
    bool always;   // keep it on whenever it may be on (no windows)
  };

  // A window closes only after this many launches, so that a process that
  // launches rarely keeps kernel activity on (its cost is per launch).
  static constexpr uint64_t kMinWindowLaunches = 64;
  // How often a window that is past its length but short of launches is
  // checked again.
  static constexpr uint64_t kRecheckNs = 1'000'000ULL;
  // After a failed cuptiActivityEnable, wait this long before trying again.
  static constexpr uint64_t kRetryNs = 1'000'000'000ULL;

  // set turns kernel activity on and off; on is its state now (on after the
  // initial cuptiActivityEnable succeeded). Call once, before any onCall.
  void init(SetFn set, bool on, uint64_t windowNs, uint64_t gapNs);

  // At the ENTER of every launch API callback: makes any change that is due
  // (unless frozen: while a stream capture is in progress) and, for a launch
  // (the driver launch, once per launch), counts it with the state it will
  // run with. now is a coarse clock (coarseNowNs). A few relaxed loads and
  // two increments of this thread's counters when nothing is due.
  void onCall(uint64_t now, bool launch, Inputs in, bool frozen = false) {
    if (!frozen && (now >= nextNs_.load(std::memory_order_relaxed) ||
                    pack(in) != inputs_.load(std::memory_order_relaxed)))
      update(now, in);
    if (launch) {
      Shard &s = shard();
      s.all.fetch_add(1, std::memory_order_relaxed);
      if (epoch_.load(std::memory_order_relaxed) & 1)
        s.recorded.fetch_add(1, std::memory_order_relaxed);
    }
  }

  // Counts every change; odd while kernel activity is on. Read at a launch's
  // ENTER, then passed to recorded() at its EXIT.
  uint64_t epoch() const { return epoch_.load(std::memory_order_seq_cst); }

  // Whether kernel activity was on for the whole of a launch that read
  // epoch() at its ENTER: then CUPTI records it. Turning it on bumps the
  // epoch after cuptiActivityEnable, turning it off before
  // cuptiActivityDisable.
  bool recorded(uint64_t enterEpoch) const {
    return (enterEpoch & 1) && epoch() == enterEpoch;
  }

  // Keeps kernel activity off until the matching release(): while any
  // context has PC sampling enabled. Turns it off at once. release() leaves
  // it off; the next launch turns it on if it should be.
  void hold();
  void release();

  // Off for good (process exit). Does not call set: the caller disables.
  void shutdown();

  // Launches since init, and those of them made with kernel activity on.
  struct Launches {
    uint64_t all = 0;
    uint64_t recorded = 0;
  };
  Launches launches() const;

private:
  // Per-thread launch counters, spread over cache lines so that launching
  // threads don't share one.
  struct alignas(64) Shard {
    std::atomic<uint64_t> all{0};
    std::atomic<uint64_t> recorded{0};
  };
  static constexpr int kShards = 16;
  Shard &shard();

  static uint32_t pack(Inputs in) {
    return (in.consumer ? 1u : 0u) | (in.always ? 2u : 0u);
  }
  void update(uint64_t now, Inputs in);
  void decideLocked(uint64_t now, Inputs in);
  bool turnOnLocked(uint64_t now);
  void turnOffLocked();

  Shard shards_[kShards];

  std::mutex mu_;
  SetFn set_ = nullptr;
  uint64_t windowNs_ = 0;
  uint64_t gapNs_ = 0;

  std::atomic<uint64_t> epoch_{0};
  std::atomic<uint64_t> nextNs_{0}; // when the decision is next due
  std::atomic<uint32_t> inputs_{~0u};

  // Under mu_.
  int holds_ = 0;
  bool dead_ = false;
  bool windowed_ = false;       // windows in effect
  bool inGap_ = false;          // off between windows, until gapEnd_
  uint64_t windowStart_ = 0;    // when the current window opened
  uint64_t windowLaunches_ = 0; // launches().recorded when it opened
  uint64_t gapEnd_ = 0;
};

// The process's switch.
Switch &global();

} // namespace parcagpu::kernel_activity

#endif // PARCAGPU_KERNEL_ACTIVITY_H_
