// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

#include "probes.h"

#include "kernel_stats.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <time.h>
#include <unordered_map>
#include <vector>

#include "agent_ctl.h"
#include "kernel_activity.h"
#include "log.h"
#include "parcagpu_ctl.h"

namespace {
constexpr const char *kLogComponent = "kernel_stats";
} // namespace

// Single call site for the probe (see the fireX wrappers in pc_sampling.cpp).
__attribute__((noinline)) void
fireKernelStats(const parcagpu::kernel_stats::Header *header,
                const parcagpu::kernel_stats::Entry **entries, uint32_t count) {
  PARCAGPU_KERNEL_STATS(header, reinterpret_cast<const void **>(entries),
                        count);
}

namespace parcagpu::kernel_stats {
namespace {

constexpr uint64_t kEmitPeriodNs = 1000ULL * 1000 * 1000;

// CUPTI shares one name string across all records of the same kernel, so
// the pointer identifies the kernel. CUPTI strdup's the name once per
// function load and never frees it (not on module unload, context destroy or
// cuptiFinalize), so the pointer is passed through to the probe as is and the
// consumer may read it later (kFlagStableNames).
struct Key {
  uint32_t deviceId;
  uint32_t streamId;
  const char *name;
  bool operator==(const Key &o) const {
    return deviceId == o.deviceId && streamId == o.streamId && name == o.name;
  }
};

struct KeyHash {
  size_t operator()(const Key &k) const {
    size_t h = std::hash<const void *>()(k.name);
    h ^= (uint64_t(k.deviceId) << 32 | k.streamId) + 0x9e3779b97f4a7c15ULL +
         (h << 6) + (h >> 2);
    return h;
  }
};

// Kernels of kernel launches (eager) and of graph launches apart: they scale
// differently (kernel_activity::Switch::scale).
struct Slot {
  uint64_t executions = 0;
  uint64_t totalNs = 0;
  uint64_t graphExecutions = 0;
  uint64_t graphNs = 0;
};

struct Interval {
  std::unordered_map<Key, Slot, KeyHash> slots;
  uint64_t startNs = UINT64_MAX;
  uint64_t endNs = 0;
};

std::mutex g_mutex;
Interval g_interval;       // guarded by g_mutex
uint64_t g_lastEmitNs = 0; // guarded by g_mutex
uint32_t g_seq = 0;        // guarded by g_mutex
// Launch counts at the last firing that had recorded launches, and the scale
// it used; guarded by g_mutex.
kernel_activity::Switch::Launches g_lastLaunches;
kernel_activity::Switch::Scale g_lastScale{1.0, 1.0};

uint64_t nowNs() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
}

// How much to scale counts by: launches since the last firing over those of
// them whose records count (recorded by kernel activity and not dropped as
// stale), 1 while every launch counts. Records arrive up to a flush period
// after their launch (graph records: at the graph's next recorded launch),
// so this is an estimate for one firing; over several it evens out. Under
// g_mutex.
kernel_activity::Switch::Scale scaleLocked() {
  const auto l = kernel_activity::global().launches();
  const auto s = kernel_activity::Switch::scale(g_lastLaunches, l);
  // A class with no counted launches since the last firing keeps its scale
  // and its starting counts: its records are of launches counted before.
  if (s.eager != 0) {
    g_lastScale.eager = s.eager;
    g_lastLaunches.all = l.all;
    g_lastLaunches.recorded = l.recorded;
  }
  if (s.graph != 0) {
    g_lastScale.graph = s.graph;
    g_lastLaunches.graphAll = l.graphAll;
    g_lastLaunches.graphRecorded = l.graphRecorded;
    g_lastLaunches.graphDropped = l.graphDropped;
  }
  return g_lastScale;
}

void fire(Interval &iv, uint32_t seq, kernel_activity::Switch::Scale scale) {
  Header header{};
  header.startNs = iv.startNs;
  header.endNs = iv.endNs;
  header.seq = seq;
  header.flags = kFlagStableNames |
                 (scale.eager != 1.0 || scale.graph != 1.0 ? kFlagSampled : 0);

  std::vector<Entry> entries;
  entries.reserve(iv.slots.size());
  for (const auto &[key, slot] : iv.slots) {
    entries.push_back(Entry{
        key.deviceId, key.streamId,
        (uint64_t)std::llround(double(slot.executions) * scale.eager +
                               double(slot.graphExecutions) * scale.graph),
        (uint64_t)std::llround(double(slot.totalNs) * scale.eager +
                               double(slot.graphNs) * scale.graph),
        key.name});
  }
  std::vector<const Entry *> ptrs;
  ptrs.reserve(entries.size());
  for (const auto &e : entries)
    ptrs.push_back(&e);

  for (size_t off = 0; off < ptrs.size(); off += kMaxEntriesPerFiring) {
    const uint32_t n =
        uint32_t(std::min<size_t>(kMaxEntriesPerFiring, ptrs.size() - off));
    fireKernelStats(&header, ptrs.data() + off, n);
  }
  uint64_t executions = 0, totalNs = 0;
  for (const auto &e : entries) {
    executions += e.executions;
    totalNs += e.totalNs;
  }
  PLOG_DEBUG(kLogComponent,
             "kernel_stats: seq=%u entries=%zu executions=%lu total_ms=%.3f "
             "scale=%.2f graph_scale=%.2f",
             seq, entries.size(), (unsigned long)executions, totalNs / 1e6,
             scale.eager, scale.graph);
}

} // namespace

bool enabled() {
  return agentCtlFeature(PARCAGPU_FEATURE_KERNEL_STATS, /*envDefault=*/true);
}

namespace {
std::atomic<bool> g_activityEnabled{false};
std::atomic<bool> g_recording{false}; // last state logged
} // namespace

void setActivityEnabled(bool on) {
  g_activityEnabled.store(on, std::memory_order_relaxed);
}

void logStateChange() {
  const bool activity = g_activityEnabled.load(std::memory_order_relaxed);
  const bool buffers = PARCAGPU_CUDA_CORRELATION_ENABLED();
  const bool consumer = PARCAGPU_KERNEL_STATS_ENABLED();
  const bool feature = enabled();
  const bool on = activity && buffers && consumer && feature;
  // Load first: a CAS takes the line exclusive even when it fails.
  if (g_recording.load(std::memory_order_relaxed) == on)
    return;
  bool was = !on;
  if (!g_recording.compare_exchange_strong(was, on, std::memory_order_relaxed))
    return; // unchanged, or another thread logs this change
  if (on) {
    PLOG_INFO(kLogComponent,
              "recording every kernel: kernel_stats consumer attached%s",
              agentCtlConfig().active ? ", agent turned kernel_stats on" : "");
  } else {
    PLOG_INFO(kLogComponent, "stopped recording every kernel: %s",
              !activity   ? "kernel activity off"
              : !feature  ? "agent turned kernel_stats off"
              : !consumer ? "kernel_stats consumer detached"
                          : "cuda_correlation consumer detached");
  }
}

void record(const CUpti_ActivityKernel5 *k) {
  if (!PARCAGPU_KERNEL_STATS_ENABLED() || !enabled())
    return;
  const uint64_t dur = k->end > k->start ? k->end - k->start : 0;
  const Key key{k->deviceId, k->streamId, k->name};

  std::lock_guard<std::mutex> lock(g_mutex);
  auto &slot = g_interval.slots[key];
  if (k->graphId != 0) {
    slot.graphExecutions++;
    slot.graphNs += dur;
  } else {
    slot.executions++;
    slot.totalNs += dur;
  }
  g_interval.startNs = std::min(g_interval.startNs, k->start);
  g_interval.endNs = std::max(g_interval.endNs, k->end);
}

void maybeEmit(bool force) {
  Interval iv;
  uint32_t seq;
  kernel_activity::Switch::Scale scale;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    const uint64_t now = nowNs();
    if (!force && now - g_lastEmitNs < kEmitPeriodNs)
      return;
    if (g_interval.slots.empty())
      return;
    g_lastEmitNs = now;
    seq = g_seq++;
    scale = scaleLocked();
    std::swap(iv, g_interval);
  }
  // Fire outside the lock. A consumer that detached since record() simply
  // misses this firing.
  fire(iv, seq, scale);
}

} // namespace parcagpu::kernel_stats
