// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef PARCAGPU_GRAPH_LAUNCHES_H_
#define PARCAGPU_GRAPH_LAUNCHES_H_

#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace parcagpu {

// Finds graph launches whose CUPTI kernel records will carry a wrong end.
//
// CUPTI times the kernel nodes of an instantiated graph in per-node slots
// that keep the earliest start and the latest end of every execution until
// it collects them, which it does at the graph's next launch made with
// kernel activity on. A launch made with kernel activity off still runs the
// timed graph and moves the slots' end, but collects nothing. So when kernel
// activity is turned off between two launches of a graph (kernel activity
// windows, PC sampling), the records of the last launch made with it on end
// at the end of the graph's last launch made with it off: a 0.2 ms kernel
// can come out at hundreds of milliseconds.
//
// The records of a launch are correct only if the graph's next launch is
// also made with kernel activity on (or never comes). onLaunch() tracks the
// last recorded launch of each graph exec; when the exec is launched with
// kernel activity off, that launch becomes stale, and isStale() then drops
// its records before they reach kernel_executed and kernel_stats.
class GraphLaunches {
public:
  // How long a stale launch is remembered: its records arrive at the graph's
  // next recorded launch, which can be any time later. Also how long an
  // exec that isn't launched again is tracked.
  static constexpr uint64_t kKeepNs = 600'000'000'000ULL;
  // Bound on either map; past it, the oldest half is dropped.
  static constexpr size_t kMaxEntries = 1 << 16;

  // A launch of exec with this correlation id at now, made with kernel
  // activity on for all of it (recorded) or not. Returns true if it made an
  // earlier recorded launch stale, whose records must then be dropped.
  bool onLaunch(uint64_t exec, uint32_t correlationId, bool recorded,
                uint64_t now);

  // The launch with this correlation id is sampled (kernel_executed): keep
  // its records by recording the graph's next launch (needsRecording).
  void markSampled(uint32_t correlationId);

  // Whether exec's last recorded launch is sampled and still waiting for
  // the next recorded launch to collect its records: then this launch must
  // be recorded (kernel_activity::Switch::forceRecord).
  bool needsRecording(uint64_t exec) const;

  // Whether the records of the launch with this correlation id are stale.
  bool isStale(uint32_t correlationId) const;

  // Forgets every launch: correlation IDs start again from 1 after CUPTI
  // detaches and attaches again, and the records of the launches pending
  // then never arrive.
  void clear();

  size_t staleCount() const;

private:
  void expireLocked(uint64_t now);

  struct Pending {
    uint32_t correlationId;
    uint64_t ns;
    bool sampled;
  };
  mutable std::mutex mu_;
  std::unordered_map<uint64_t, Pending> pending_; // exec -> last recorded
  std::unordered_map<uint32_t, uint64_t> stale_;  // correlation id -> ns
  std::unordered_map<uint32_t, uint64_t> execOf_; // pending id -> exec
  uint64_t lastExpireNs_ = 0;
};

} // namespace parcagpu

#endif // PARCAGPU_GRAPH_LAUNCHES_H_
