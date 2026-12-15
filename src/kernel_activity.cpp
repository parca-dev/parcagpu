// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

#include "probes.h"

#include "kernel_activity.h"

#include <atomic>
#include <mutex>

#include "kernel_stats.h"
#include "log.h"

#include "Driver/Dispatch.h"
#include "Driver/GPU/CuptiApi.h"

// Proton's CUPTI dispatch table lacks it.
namespace proton::cupti {
template <bool C> CUptiResult activityFlushPeriod(uint32_t);
DEFINE_DISPATCH(ExternLibCupti, activityFlushPeriod, cuptiActivityFlushPeriod,
                uint32_t)
} // namespace proton::cupti

namespace parcagpu::kernel_activity {
namespace {

constexpr const char *kLogComponent = "kernel_activity";

// While activity is on, CUPTI's worker hands back partly filled buffers this
// often (cuptiActivityFlushPeriod), whatever the agent sets: kernel_stats
// and kernel timings stay current on workloads that launch too few kernels
// to fill a buffer, and CUDA graph launches stay fast. With CUPTI's default
// period of 0, each graph launch gets slower the longer the process runs
// (tens of ms per launch within minutes, worse on a context that had PC
// sampling enabled). Best effort: Dispatch throws if this libcupti lacks the
// symbol.
constexpr uint32_t kFlushPeriodMs = 1000;

std::mutex g_mu;
bool g_available = false; // under g_mu
int g_holds = 0;          // under g_mu
bool g_applied = false;   // under g_mu: what CUPTI was last told
std::atomic<bool> g_on{false};
// sync()'s last answer, so an unchanged one skips the lock.
std::atomic<bool> g_wanted{false};

bool wanted() {
  return PARCAGPU_KERNEL_STATS_ENABLED() && kernel_stats::enabled();
}

// Brings CUPTI in line with g_available, g_holds and want. g_mu held.
void apply(bool want) {
  const bool target = g_available && g_holds == 0 && want;
  if (target == g_applied)
    return;
  if (target) {
    auto r = proton::cupti::activityEnable<false>(
        CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    if (r != CUPTI_SUCCESS) {
      PLOG_WARN(r, kLogComponent,
                "cuptiActivityEnable(CONCURRENT_KERNEL) failed (%d); "
                "kernel timings stay on CUDA events",
                (int)r);
      return;
    }
    try {
      if (auto f = proton::cupti::activityFlushPeriod<false>(kFlushPeriodMs);
          f != CUPTI_SUCCESS)
        PLOG_DEBUG(kLogComponent, "cuptiActivityFlushPeriod(%u) failed: %d",
                   kFlushPeriodMs, (int)f);
    } catch (const std::exception &e) {
      PLOG_DEBUG(kLogComponent, "activityFlushPeriod unavailable: %s",
                 e.what());
    }
  } else {
    auto r = proton::cupti::activityDisable<false>(
        CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    if (r != CUPTI_SUCCESS)
      PLOG_DEBUG(kLogComponent, "cuptiActivityDisable failed: %d", (int)r);
  }
  g_applied = target;
  g_on.store(target, std::memory_order_relaxed);
  kernel_stats::setActivityEnabled(target);
  PLOG_INFO(kLogComponent, "kernel activity %s: %s", target ? "on" : "off",
            target        ? "kernel_stats wanted, timings from CUPTI records"
            : g_holds > 0 ? "PC sampling enabled, timings from CUDA events"
                          : "kernel_stats not wanted, timings from CUDA "
                            "events");
}

} // namespace

void setAvailable() {
  std::lock_guard<std::mutex> lk(g_mu);
  g_available = true;
  const bool w = wanted();
  g_wanted.store(w, std::memory_order_relaxed);
  apply(w);
}

void sync() {
  const bool w = wanted();
  if (w == g_wanted.load(std::memory_order_relaxed))
    return;
  std::lock_guard<std::mutex> lk(g_mu);
  g_wanted.store(w, std::memory_order_relaxed);
  apply(w);
}

void hold() {
  std::lock_guard<std::mutex> lk(g_mu);
  g_holds++;
  apply(g_wanted.load(std::memory_order_relaxed));
}

void release() {
  std::lock_guard<std::mutex> lk(g_mu);
  if (g_holds > 0)
    g_holds--;
  apply(g_wanted.load(std::memory_order_relaxed));
}

bool on() { return g_on.load(std::memory_order_relaxed); }

} // namespace parcagpu::kernel_activity
