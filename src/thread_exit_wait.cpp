// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

#include "thread_exit_wait.h"

#include <time.h>

namespace parcagpu {
namespace {

uint64_t nowNs() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + ts.tv_nsec;
}

struct ExitWait {
  bool (*busy)() = nullptr;
  uint64_t timeoutNs = 0;
  ~ExitWait() {
    if (!busy)
      return;
    const uint64_t start = nowNs();
    while (busy() && nowNs() - start < timeoutNs) {
      struct timespec ts = {0, 1'000'000};
      nanosleep(&ts, nullptr);
    }
  }
};

thread_local ExitWait t_exitWait;

} // namespace

void waitOnThreadExit(bool (*busy)(), uint64_t timeoutNs) {
  t_exitWait.busy = busy;
  t_exitWait.timeoutNs = timeoutNs;
}

} // namespace parcagpu
