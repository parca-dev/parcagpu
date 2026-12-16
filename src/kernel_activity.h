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
  // (the driver launch, once per launch; graph for a graph launch), counts it
  // with the state it will run with. now is a coarse clock (coarseNowNs). A
  // few relaxed loads and two increments of this thread's counters when
  // nothing is due.
  void onCall(uint64_t now, bool launch, Inputs in, bool frozen = false,
              bool graph = false) {
    if (!frozen && (now >= nextNs_.load(std::memory_order_relaxed) ||
                    pack(in) != inputs_.load(std::memory_order_relaxed)))
      update(now, in);
    if (launch) {
      Shard &s = shard();
      const bool on = epoch_.load(std::memory_order_relaxed) & 1;
      (graph ? s.graphAll : s.all).fetch_add(1, std::memory_order_relaxed);
      if (on)
        (graph ? s.graphRecorded : s.recorded)
            .fetch_add(1, std::memory_order_relaxed);
    }
  }

  // Records one graph launch that must be recorded so that an earlier
  // sampled launch of the graph keeps its records (see graph_launches.h):
  // opens a window now if kernel activity is off between windows, and keeps
  // kernel activity on until endRecord(correlationId) at the launch's EXIT
  // (or for at most windowNs). An open window is kept open only that long,
  // never started over, and the caller never samples a forced launch, so a
  // forced recording never asks for another: at most one window per sampled
  // graph launch, however many graphs there are. Not when held or without a
  // consumer, and for one launch at a time; again for the same launch it
  // does nothing. Call at the launch's ENTER, before onCall. Never waits: if
  // another thread is deciding, nothing happens.
  void forceRecord(uint64_t now, Inputs in, uint32_t correlationId);
  // Returns whether forceRecord kept kernel activity on for this launch.
  bool endRecord(uint32_t correlationId) {
    uint32_t id = correlationId;
    if (id == 0 || !forcedId_.compare_exchange_strong(id, 0))
      return false;
    nextNs_.store(0, std::memory_order_relaxed); // decide on the next call
    return true;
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

  // A recorded graph launch whose kernel records turned out wrong and are
  // dropped (see graph_launches.h): kernel_stats then scale graph kernels up
  // by the graph launches whose records they count.
  void dropRecordedGraph() {
    shard().graphDropped.fetch_add(1, std::memory_order_relaxed);
  }

  // Launches made while CUPTI was detached (attach_cycle.h), none of them
  // recorded: counted so that kernel_stats scale up to them as well.
  void addUnseen(uint64_t launches, uint64_t graphLaunches) {
    Shard &s = shard();
    s.all.fetch_add(launches, std::memory_order_relaxed);
    s.graphAll.fetch_add(graphLaunches, std::memory_order_relaxed);
  }

  // Launches since init, and those of them made with kernel activity on:
  // kernel launches, and graph launches (of which dropped had their records
  // dropped).
  struct Launches {
    uint64_t all = 0;
    uint64_t recorded = 0;
    uint64_t graphAll = 0;
    uint64_t graphRecorded = 0;
    uint64_t graphDropped = 0;
  };
  Launches launches() const;

  // How much to scale up counts of the kernel records that arrived between
  // two launches() readings: launches over those whose records count, for
  // kernel launches (eager) and graph launches (graph) apart, as kernel
  // activity windows record both alike but stale graph launches are dropped
  // (and a graph launch runs many kernels). 1 when every launch counts; 0
  // when none of them does (the caller keeps its previous scale then).
  struct Scale {
    double eager = 0;
    double graph = 0;
  };
  static Scale scale(const Launches &from, const Launches &to) {
    auto ratio = [](uint64_t all, uint64_t recorded, uint64_t dropped) {
      if (recorded <= dropped)
        return 0.0;
      const uint64_t counted = recorded - dropped;
      return all > counted ? double(all) / double(counted) : 1.0;
    };
    return Scale{ratio(to.all - from.all, to.recorded - from.recorded, 0),
                 ratio(to.graphAll - from.graphAll,
                       to.graphRecorded - from.graphRecorded,
                       to.graphDropped - from.graphDropped)};
  }

private:
  // Per-thread launch counters, spread over cache lines so that launching
  // threads don't share one.
  struct alignas(64) Shard {
    std::atomic<uint64_t> all{0};
    std::atomic<uint64_t> recorded{0};
    std::atomic<uint64_t> graphAll{0};
    std::atomic<uint64_t> graphRecorded{0};
    std::atomic<uint64_t> graphDropped{0};
  };
  static constexpr int kShards = 16;
  Shard &shard();

  static uint32_t pack(Inputs in) {
    return (in.consumer ? 1u : 0u) | (in.always ? 2u : 0u);
  }
  // Kernel and graph launches made with kernel activity on.
  uint64_t recordedLaunches() const;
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
  // The launch that forceRecord keeps kernel activity on for (0: none).
  std::atomic<uint32_t> forcedId_{0};

  // Under mu_.
  int holds_ = 0;
  bool dead_ = false;
  bool windowed_ = false;       // windows in effect
  bool inGap_ = false;          // off between windows, until gapEnd_
  uint64_t windowStart_ = 0;    // when the current window opened
  uint64_t windowLaunches_ = 0; // recordedLaunches() when it opened
  uint64_t gapEnd_ = 0;
  uint64_t forcedUntil_ = 0; // when forcedId_ is let go without endRecord
};

// The process's switch.
Switch &global();

} // namespace parcagpu::kernel_activity

#endif // PARCAGPU_KERNEL_ACTIVITY_H_
