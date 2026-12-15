// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef PARCAGPU_COARSE_CLOCK_H_
#define PARCAGPU_COARSE_CLOCK_H_

#include <cstdint>
#include <time.h>

namespace parcagpu {

// Whole seconds to nanoseconds, for constants kept in seconds.
constexpr uint64_t secondsToNs(uint64_t s) { return s * 1'000'000'000ULL; }

// CLOCK_MONOTONIC_COARSE in nanoseconds: the time of the kernel's last tick,
// read from the vDSO without reading the hardware counter, so cheaper than
// CLOCK_MONOTONIC. Resolution is one tick (1 ms at HZ=1000, at most 10 ms).
// For periods of tens of milliseconds and up, and for rates averaged over
// many calls, on paths that run on every CUDA call.
inline uint64_t coarseNowNs() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC_COARSE, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

} // namespace parcagpu

#endif // PARCAGPU_COARSE_CLOCK_H_
