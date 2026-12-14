// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace parcagpu {

//=============================================================================
// Correlation Filter - tracks which kernel launches we've sampled
//=============================================================================

// CorrelationFilter for non-graph kernel launches
// Insert on API callback, check-and-remove on kernel activity. A launch made
// during stream capture is only recorded into the graph and never gets a
// kernel record of its own; expire() drops such entries.
class CorrelationFilter {
public:
  // How long an entry with no kernel record is kept.
  static constexpr uint64_t kNeverSeenTimeoutNs = 10'000'000'000ULL;

  void insert(uint32_t correlation_id);
  bool check_and_remove(uint32_t correlation_id);
  // Drops entries older than kNeverSeenTimeoutNs, at most once a second.
  void expire();
  size_t size() const;

private:
  std::unordered_map<uint32_t, uint64_t> map_; // id -> coarseNowNs() at insert
  uint64_t last_expire_ns_ = 0;
  mutable std::mutex mutex_;
};

// Graph correlation state values
enum GraphCorrelationState {
  GRAPH_STATE_UNINITIALIZED = 0, // Entry just created, slot not yet processed
  GRAPH_STATE_CYCLE_CLEARED = 1, // Cycle started, no kernels seen yet
  GRAPH_STATE_KERNEL_SEEN = 2    // At least one kernel seen this cycle
};

// GraphCorrelationMap for graph launches (multiple kernels per launch)
// Uses 2-slot state machine to detect when all kernels from a graph have
// arrived
struct GraphCorrelationEntry {
  uint8_t state[2];      // State for alternating cycles
  bool ever_seen_kernel; // True once we've seen at least one kernel activity
  uint64_t insertion_ns; // coarseNowNs() when the entry was created

  GraphCorrelationEntry(uint64_t now_ns);
};

class GraphCorrelationMap {
public:
  // How long an entry whose graph produced no kernel record is kept. Records
  // arrive within CUPTI's flush period plus the time the launch waits on the
  // GPU; a count of buffers is no measure of that, as a backlog of hundreds
  // of buffers is delivered in one go.
  static constexpr uint64_t kNeverSeenTimeoutNs = 10'000'000'000ULL;

  void insert(uint32_t correlation_id);
  void cycle_start(uint32_t cycle);
  bool check_and_mark_seen(uint32_t correlation_id, uint32_t cycle);
  void cycle_end();
  size_t size() const;

private:
  std::unordered_map<uint32_t, GraphCorrelationEntry> map_;
  mutable std::mutex mutex_;
};

} // namespace parcagpu
