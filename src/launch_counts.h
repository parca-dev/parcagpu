// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

// Kernel and graph launches, those parcagpu saw and those it estimates it
// missed while CUPTI was detached (attach_cycle.h), so that kernel_stats can
// scale the kernels it saw up to every launch.

#ifndef PARCAGPU_LAUNCH_COUNTS_H_
#define PARCAGPU_LAUNCH_COUNTS_H_

#include <atomic>
#include <cstdint>

namespace parcagpu::launch_counts {

struct Launches {
  uint64_t eager = 0;  // kernel launches seen in a launch callback
  uint64_t graph = 0;  // graph launches seen in a launch callback
  uint64_t unseen = 0; // launches made while CUPTI was detached (estimated)

  uint64_t recorded() const { return eager + graph; }
  uint64_t all() const { return eager + graph + unseen; }
};

namespace detail {
inline std::atomic<uint64_t> g_eager{0};
inline std::atomic<uint64_t> g_graph{0};
inline std::atomic<uint64_t> g_unseen{0};
} // namespace detail

// A launch seen in a launch callback.
inline void noteLaunch(bool graph) {
  (graph ? detail::g_graph : detail::g_eager)
      .fetch_add(1, std::memory_order_relaxed);
}

// Launches made while CUPTI was detached, none of them recorded.
inline void addUnseen(uint64_t launches) {
  detail::g_unseen.fetch_add(launches, std::memory_order_relaxed);
}

inline Launches snapshot() {
  return {detail::g_eager.load(std::memory_order_relaxed),
          detail::g_graph.load(std::memory_order_relaxed),
          detail::g_unseen.load(std::memory_order_relaxed)};
}

} // namespace parcagpu::launch_counts

#endif // PARCAGPU_LAUNCH_COUNTS_H_
