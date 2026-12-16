// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

#include "correlation_filter.h"

#include "coarse_clock.h"

namespace parcagpu {

//=============================================================================
// CorrelationFilter implementation
//=============================================================================

void CorrelationFilter::insert(uint32_t correlation_id) {
  constexpr uint64_t kGenerationNs = secondsToNs(kGenerationSecs);
  const uint64_t now = coarseNowNs();
  // Declared before the lock, so destroyed after it is released: dropping a
  // generation frees its nodes and buckets, so the sets don't keep the
  // capacity of a past burst, and the freeing doesn't hold up other threads.
  Set droppedPrevious, droppedCurrent;
  std::lock_guard<std::mutex> lock(mutex_);
  if (generation_start_ns_ == 0) {
    generation_start_ns_ = now;
  } else if (now - generation_start_ns_ >= kGenerationNs) {
    droppedPrevious.swap(previous_);
    // Every insert is within a generation of its generation's start, so
    // after two generations with no insert, current_ is old enough to drop.
    if (now - generation_start_ns_ >= 2 * kGenerationNs)
      droppedCurrent.swap(current_);
    else
      previous_.swap(current_);
    generation_start_ns_ = now;
  }
  current_.insert(correlation_id);
}

bool CorrelationFilter::check_and_remove(uint32_t correlation_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (current_.erase(correlation_id))
    return true;
  return !previous_.empty() && previous_.erase(correlation_id);
}

size_t CorrelationFilter::size() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return current_.size() + previous_.size();
}

//=============================================================================
// GraphCorrelationEntry implementation
//=============================================================================

GraphCorrelationEntry::GraphCorrelationEntry(uint64_t now_ns)
    : state{GRAPH_STATE_UNINITIALIZED, GRAPH_STATE_UNINITIALIZED},
      ever_seen_kernel(false), insertion_ns(now_ns) {}

//=============================================================================
// GraphCorrelationMap implementation
//=============================================================================

void GraphCorrelationMap::insert(uint32_t correlation_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  map_.emplace(correlation_id, GraphCorrelationEntry(coarseNowNs()));
}

void GraphCorrelationMap::cycle_start(uint32_t cycle) {
  std::lock_guard<std::mutex> lock(mutex_);
  uint32_t slot = cycle % 2;
  for (auto &pair : map_) {
    pair.second.state[slot] = GRAPH_STATE_CYCLE_CLEARED;
  }
}

bool GraphCorrelationMap::check_and_mark_seen(uint32_t correlation_id,
                                              uint32_t cycle) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = map_.find(correlation_id);
  if (it != map_.end()) {
    uint32_t slot = cycle % 2;
    it->second.state[slot] = GRAPH_STATE_KERNEL_SEEN;
    it->second.ever_seen_kernel = true;
    return true;
  }
  return false;
}

void GraphCorrelationMap::cycle_end() {
  const uint64_t now = coarseNowNs();
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto it = map_.begin(); it != map_.end();) {
    bool should_remove = false;
    if (it->second.state[0] == GRAPH_STATE_CYCLE_CLEARED &&
        it->second.state[1] == GRAPH_STATE_CYCLE_CLEARED) {
      if (it->second.ever_seen_kernel) {
        // Graph completed normally
        should_remove = true;
      } else if (now - it->second.insertion_ns > kNeverSeenTimeoutNs) {
        // Fallback: never saw kernels and entry is very old
        should_remove = true;
      }
    }
    if (should_remove) {
      it = map_.erase(it);
    } else {
      ++it;
    }
  }
}

size_t GraphCorrelationMap::size() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return map_.size();
}

void CorrelationFilter::clear() {
  std::lock_guard<std::mutex> lock(mutex_);
  current_.clear();
  previous_.clear();
}

void GraphCorrelationMap::clear() {
  std::lock_guard<std::mutex> lock(mutex_);
  map_.clear();
}

} // namespace parcagpu
