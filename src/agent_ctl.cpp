// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

#define PROCCTL_IMPLEMENTATION
#include "procctl.h"

#include "agent_ctl.h"

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstring>
#include <mutex>
#include <pthread.h>
#include <time.h>
#include <utility>
#include <vector>

#include "Driver/Dispatch.h"
#include "Driver/GPU/CudaApi.h"
#include "coarse_clock.h"
#include "kernel_stats.h"
#include "log.h"
#include "parcagpu_ctl.h"
#include "pc_sampling.h"

namespace {
constexpr const char *kLogComponent = "agent_ctl";
} // namespace

// Driver calls Proton's dispatch table lacks, defined in device_info.cpp.
namespace proton::cuda {
template <bool CheckSuccess> CUresult deviceGetUuid(CUuuid *uuid, CUdevice dev);
template <bool CheckSuccess> CUresult ctxPushCurrent(CUcontext ctx);
template <bool CheckSuccess> CUresult ctxPopCurrent(CUcontext *ctx);
} // namespace proton::cuda

namespace parcagpu {

namespace {

constexpr uint64_t kLeaseCheckNs = 250'000'000ULL;
constexpr uint32_t kMaxWindowMs = 10'000;
constexpr uint32_t kMaxGapMs = 60'000;
constexpr uint32_t kMaxRateLimit = 1'000'000;
constexpr uint32_t kMaxBlockingThresholdUs = 1'000'000; // 1 s
constexpr long kReleaseTickNs = 100'000'000L;

procctl_t g_ctx;
alignas(8) unsigned char g_stateStorage[PROCCTL_STATE_SIZE(
    sizeof(parcagpu_ctl_state))];
std::atomic<bool> g_ready{false};

// The current configuration, packed so the hot path reads it with one load:
// bit 63 active, bits 0-15 devices, 16-21 factor, 22-35 window ms, 36-51 gap
// ms.
std::atomic<uint64_t> g_config{0};
// The rate limits, bits 0-31 and 32-63; 0 while inactive.
std::atomic<uint64_t> g_rates{0};
uint32_t g_envRateLimit = 0, g_envGraphRateLimit = 0; // under g_devMutex
// The PC sampling hardware buffer size, MB; 0 while inactive or not set.
std::atomic<uint32_t> g_hwBuffer{0};
uint32_t g_envHWBufferMB = 0; // under g_devMutex
// The metadata refresh period, ms; 0 while inactive or not set.
std::atomic<uint32_t> g_metadataRefresh{0};
// The cuda_blocking_call threshold, us; 0 while inactive or not set.
std::atomic<uint32_t> g_blockingThreshold{0};
std::atomic<uint64_t> g_configGen{0};
std::atomic<uint64_t> g_nextLeaseCheckNs{0};
std::atomic<bool> g_leaseExpired{true};

// Serializes applying changes, so they take effect in order.
std::mutex g_applyMutex;
std::atomic<AgentApplyFn> g_apply{nullptr};
std::atomic<AgentTickFn> g_tick{nullptr};
uint64_t g_appliedGen = 0; // under g_applyMutex
thread_local bool t_applying = false;

std::atomic<bool> g_threadStop{false};
bool g_threadRunning = false;
pthread_t g_thread;

// Device table, reported as consumer state. g_ordinals[i] is
// state.devices[i]'s CUdevice in this process; g_contexts maps contexts to
// slots.
std::mutex g_devMutex;
// Feature bits packed (bits 52-59 of the configuration word).
constexpr uint32_t kFeatureMask = 0xff;
constexpr int kFeatureShift = 52;

// The features this build knows; the state reports only these.
constexpr uint32_t kKnownFeatures = PARCAGPU_FEATURE_KERNEL_STATS |
                                    PARCAGPU_FEATURE_BLOCKING_CALLS |
                                    PARCAGPU_FEATURE_ALL_KERNELS;
// Features in effect without an agent (under g_devMutex).
uint32_t g_envFeatures = PARCAGPU_FEATURE_KERNEL_STATS;

parcagpu_ctl_state g_state{};
CUdevice g_ordinals[PARCAGPU_CTL_MAX_DEVICES];
std::vector<std::pair<CUcontext, uint32_t>> g_contexts;

uint64_t pack(const parcagpu_ctl_config &c) {
  return (1ULL << 63) | (uint64_t)c.pc_sampling_devices |
         ((uint64_t)c.pc_sampling_factor << 16) |
         ((uint64_t)c.pc_sampling_window_ms << 22) |
         ((uint64_t)c.pc_sampling_gap_ms << 36) |
         ((uint64_t)(c.features & kFeatureMask) << kFeatureShift);
}

void publishStateLocked() {
  procctl_state_set(&g_ctx, &g_state, sizeof g_state);
}

int slotLocked(CUcontext ctx) {
  for (auto &[c, slot] : g_contexts) {
    if (c == ctx)
      return (int)slot;
  }
  return -1;
}

// A forked child can't use its parent's CUDA context, and its copy of the
// state block would report the parent's devices: drop the channel. A child
// that execs gets its own. The release thread doesn't exist in the child.
void atforkChild() {
  g_threadRunning = false;
  if (g_ready.exchange(false)) {
    procctl_close(&g_ctx);
  }
  g_config.store(0, std::memory_order_relaxed);
  g_rates.store(0, std::memory_order_relaxed);
  g_hwBuffer.store(0, std::memory_order_relaxed);
  g_metadataRefresh.store(0, std::memory_order_relaxed);
  g_blockingThreshold.store(0, std::memory_order_relaxed);
}

static_assert(sizeof(parcagpu_ctl_config) == 4 * PARCAGPU_CTL_CONFIG_WORDS,
              "parcagpu_ctl_config must stay PARCAGPU_CTL_CONFIG_WORDS words");
// 536 bytes since schema version 1: new fields took reserved words.
static_assert(sizeof(parcagpu_ctl_state) == 536,
              "parcagpu_ctl_state's size must not change");

// Checks the knobs this schema knows; it ignores the reserved ones. Any
// metadata_refresh_ms is valid, as any positive PARCAGPU_METADATA_REFRESH_MS
// is.
bool valid(const parcagpu_ctl_config &c, uint32_t numDevices) {
  if (c.pc_sampling_factor != 0 &&
      (c.pc_sampling_factor < 5 || c.pc_sampling_factor > 31))
    return false;
  if (c.pc_sampling_window_ms > kMaxWindowMs ||
      c.pc_sampling_gap_ms > kMaxGapMs)
    return false;
  if (c.rate_limit > kMaxRateLimit || c.graph_rate_limit > kMaxRateLimit)
    return false;
  if (c.pc_hw_buffer_mb > kMaxPCHardwareBufferMB ||
      c.blocking_threshold_us > kMaxBlockingThresholdUs)
    return false;
  return (c.pc_sampling_devices >> numDevices) == 0;
}

// A change to apply: a new generation (ack it after), or the lease expiring.
struct Update {
  uint64_t packed = 0;
  uint64_t rates = 0;
  uint32_t hwBuffer = 0;
  uint32_t metadataRefresh = 0;
  uint32_t blockingThreshold = 0;
  uint64_t gen = 0;
  bool ack = false;
};

// A change whose apply didn't complete, retried by every poll until it does
// or a newer one replaces it.
Update g_pending; // under g_applyMutex
std::atomic<bool> g_hasPending{false};

// Decodes a new generation. Rejects an invalid one, which then isn't acked,
// and one that arrives with the lease expired (a dead agent's): procctl
// delivers it again when the lease recovers.
bool decode(int n, const parcagpu_ctl_config &c, uint64_t gen, Update *u) {
  if (procctl_lease_expired(&g_ctx, 0))
    return false;
  if (n != -ENODATA) {
    uint32_t numDevices;
    {
      std::lock_guard<std::mutex> lock(g_devMutex);
      numDevices = g_state.num_devices;
    }
    if (n != (int)sizeof c || !valid(c, numDevices)) {
      PLOG_WARN(EINVAL, kLogComponent,
                "rejected invalid agent configuration gen %lu (len %d, "
                "devices 0x%x, factor %u, window %u ms, hw buffer %u MB)",
                gen, n, c.pc_sampling_devices, c.pc_sampling_factor,
                c.pc_sampling_window_ms, c.pc_hw_buffer_mb);
      return false;
    }
  }
  u->packed = n == -ENODATA ? 0 : pack(c);
  u->rates = n == -ENODATA ? 0
                           : (uint64_t)c.rate_limit |
                                 ((uint64_t)c.graph_rate_limit << 32);
  u->hwBuffer = n == -ENODATA ? 0 : c.pc_hw_buffer_mb;
  u->metadataRefresh = n == -ENODATA ? 0 : c.metadata_refresh_ms;
  u->blockingThreshold = n == -ENODATA ? 0 : c.blocking_threshold_us;
  u->gen = gen;
  u->ack = true;
  return true;
}

// Lease expiry turns the configuration off. On recovery the next poll
// delivers the current configuration again.
bool checkLease(Update *u) {
  uint64_t now = coarseNowNs();
  uint64_t next = g_nextLeaseCheckNs.load(std::memory_order_relaxed);
  if (now < next || !g_nextLeaseCheckNs.compare_exchange_strong(
                        next, now + kLeaseCheckNs, std::memory_order_relaxed))
    return false;
  bool expired = procctl_lease_expired(&g_ctx, 0);
  if (g_leaseExpired.exchange(expired) != expired)
    PLOG_INFO(kLogComponent, "agent control: lease %s",
              expired ? "expired" : "recovered");
  if (!expired || g_config.load(std::memory_order_relaxed) == 0)
    return false;
  *u = Update{};
  return true;
}

// Reports pc_state for the configuration just applied: ON where it grants
// sampling, OFF elsewhere (sampling there has been stopped); and the rate
// limits and hardware buffer size in effect.
void reportLocked(uint64_t packed, uint64_t rates, uint32_t hwBuffer) {
  bool active = (packed >> 63) != 0;
  uint32_t rate = (uint32_t)rates, graphRate = (uint32_t)(rates >> 32);
  g_state.rate_limit = rate ? rate : g_envRateLimit;
  g_state.graph_rate_limit = graphRate ? graphRate : g_envGraphRateLimit;
  g_state.pc_hw_buffer_mb = hwBuffer ? hwBuffer : g_envHWBufferMB;
  g_state.features = active ? (uint32_t)(packed >> kFeatureShift) &
                                  kFeatureMask & kKnownFeatures
                            : g_envFeatures;
  for (uint32_t i = 0; i < g_state.num_devices; i++) {
    g_state.devices[i].pc_state =
        active && ((packed >> i) & 1) ? PARCAGPU_PC_ON : PARCAGPU_PC_OFF;
  }
  publishStateLocked();
}

void apply(const Update &u) {
  std::lock_guard<std::mutex> lock(g_applyMutex);
  if (u.ack && u.gen < g_appliedGen)
    return; // another thread already applied a newer generation
  // A retry of the pending change: already committed.
  const bool retry =
      g_hasPending.load(std::memory_order_relaxed) && g_pending.ack == u.ack &&
      g_pending.gen == u.gen && g_pending.packed == u.packed &&
      g_pending.rates == u.rates && g_pending.hwBuffer == u.hwBuffer &&
      g_pending.metadataRefresh == u.metadataRefresh &&
      g_pending.blockingThreshold == u.blockingThreshold;
  t_applying = true;
  bool done = g_apply.load(std::memory_order_acquire)([&] {
    if (retry)
      return;
    g_config.store(u.packed, std::memory_order_release);
    g_rates.store(u.rates, std::memory_order_release);
    g_hwBuffer.store(u.hwBuffer, std::memory_order_release);
    g_metadataRefresh.store(u.metadataRefresh, std::memory_order_release);
    g_blockingThreshold.store(u.blockingThreshold, std::memory_order_release);
    g_configGen.fetch_add(1, std::memory_order_release);
  });
  t_applying = false;
  if (!done) {
    g_pending = u;
    g_hasPending.store(true, std::memory_order_release);
    return;
  }
  g_hasPending.store(false, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lock2(g_devMutex);
    reportLocked(u.packed, u.rates, u.hwBuffer);
  }
  if (u.ack) {
    g_appliedGen = u.gen;
    procctl_ack(&g_ctx, u.gen);
  }
  PLOG_INFO(kLogComponent,
            "agent control: applied %s: devices 0x%x factor "
            "%u window %u ms",
            u.ack ? "configuration" : "lease expiry",
            (uint32_t)(u.packed & 0xffff), (uint32_t)((u.packed >> 16) & 0x3f),
            (uint32_t)((u.packed >> 22) & 0x3fff));
}

void *releaseThread(void *) {
  while (!g_threadStop.load(std::memory_order_acquire)) {
    struct timespec ts = {0, kReleaseTickNs};
    nanosleep(&ts, nullptr);
    try {
      InternalScope internal;
      agentCtlPoll();
      agentCtlCheckLease();
      if (AgentTickFn tick = g_tick.load(std::memory_order_acquire))
        tick();
      // Also in a process making no CUDA calls: note an attach or detach,
      // and replay the log to a consumer that attached since the last tick.
      kernel_stats::logStateChange();
      log::poll();
    } catch (const std::exception &e) {
      PLOG_WARN(0, kLogComponent, "agent control thread caught: %s", e.what());
    } catch (...) {
      PLOG_WARN(0, kLogComponent,
                "agent control thread caught an unknown exception");
    }
  }
  return nullptr;
}

} // namespace

void agentCtlInit() {
  procctl_config_t cfg = {};
  cfg.consumer = PARCAGPU_CTL_CONSUMER;
  cfg.schema_version = PARCAGPU_CTL_SCHEMA_VERSION;
  cfg.payload_capacity = sizeof(parcagpu_ctl_config);
  cfg.state_capacity = sizeof(parcagpu_ctl_state);
  cfg.state_storage = g_stateStorage;
  int r = procctl_init(&g_ctx, &cfg);
  if (r != 0) {
    PLOG_WARN(r, kLogComponent,
              "agent control unavailable: procctl_init failed: %d", r);
    return;
  }
  {
    std::lock_guard<std::mutex> lock(g_devMutex);
    g_state.features = g_envFeatures;
    publishStateLocked();
  }
  pthread_atfork(nullptr, nullptr, atforkChild);
  g_ready.store(true, std::memory_order_release);
  PLOG_DEBUG(kLogComponent, "agent control ready");
}

bool agentCtlReady() { return g_ready.load(std::memory_order_acquire); }

void agentCtlStart(AgentApplyFn apply, AgentTickFn tick) {
  if (!agentCtlReady())
    return;
  g_apply.store(apply, std::memory_order_release);
  g_tick.store(tick, std::memory_order_release);
  // Block signals in the thread: they belong to the application's threads.
  sigset_t all, old;
  sigfillset(&all);
  pthread_sigmask(SIG_SETMASK, &all, &old);
  g_threadRunning =
      pthread_create(&g_thread, nullptr, releaseThread, nullptr) == 0;
  pthread_sigmask(SIG_SETMASK, &old, nullptr);
  if (!g_threadRunning)
    PLOG_WARN(0, kLogComponent, "agent control: release thread not started");
}

void agentCtlShutdown() {
  if (!g_threadRunning)
    return;
  g_threadStop.store(true, std::memory_order_release);
  pthread_join(g_thread, nullptr);
  g_threadRunning = false;
}

void agentCtlPoll() {
  if (!g_ready.load(std::memory_order_acquire) ||
      g_apply.load(std::memory_order_acquire) == nullptr || t_applying)
    return;
  parcagpu_ctl_config c{};
  uint64_t gen = 0;
  Update u;
  int n = procctl_poll(&g_ctx, &c, sizeof c, &gen);
  if ((n > 0 || n == -ENODATA) && decode(n, c, gen, &u)) {
    apply(u);
  } else if (g_hasPending.load(std::memory_order_acquire)) {
    Update p;
    bool retry = false;
    {
      std::unique_lock<std::mutex> lock(g_applyMutex, std::try_to_lock);
      if (lock.owns_lock() && g_hasPending.load(std::memory_order_relaxed)) {
        p = g_pending;
        retry = true;
      }
    }
    if (retry) // else another thread is at it
      apply(p);
  } else if (n == -E2BIG)
    PLOG_WARN(E2BIG, kLogComponent, "agent configuration too large, ignored");
}

void agentCtlCheckLease() {
  if (!g_ready.load(std::memory_order_acquire) ||
      g_apply.load(std::memory_order_acquire) == nullptr || t_applying)
    return;
  Update u;
  if (checkLease(&u))
    apply(u);
}

void agentCtlAddContext(CUcontext ctx) {
  if (!agentCtlReady())
    return;
  // The context isn't necessarily current in CONTEXT_CREATED.
  CUdevice dev = 0;
  if (!agentCtlPushContext(ctx))
    return;
  CUresult r = proton::cuda::ctxGetDevice<false>(&dev);
  agentCtlPopContext();
  if (r != CUDA_SUCCESS)
    return;

  std::lock_guard<std::mutex> lock(g_devMutex);
  uint32_t n = g_state.num_devices, slot = n;
  for (uint32_t i = 0; i < n; i++) {
    if (g_ordinals[i] == dev)
      slot = i;
  }
  if (slot == n) {
    if (n == PARCAGPU_CTL_MAX_DEVICES) {
      PLOG_WARN((int32_t)dev, kLogComponent,
                "device %d: more than %u devices, not under agent control",
                (int)dev, PARCAGPU_CTL_MAX_DEVICES);
      return;
    }
    auto &d = g_state.devices[n];
    CUuuid uuid{};
    int clockKHz = 0, smCount = 0;
    proton::cuda::deviceGetUuid<false>(&uuid, dev);
    proton::cuda::deviceGetAttribute<false>(
        &clockKHz, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, dev);
    proton::cuda::deviceGetAttribute<false>(
        &smCount, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
    static_assert(sizeof d.uuid == sizeof uuid.bytes, "uuid size");
    memcpy(d.uuid, uuid.bytes, sizeof d.uuid);
    d.clock_khz = (uint32_t)clockKHz;
    d.sm_count = (uint32_t)smCount;
    d.pc_state = PARCAGPU_PC_OFF;
    g_ordinals[n] = dev;
    g_state.num_devices = n + 1;
    publishStateLocked();
    PLOG_DEBUG(kLogComponent, "agent control: device %d is slot %u", (int)dev,
               n);
  }
  // A destroyed context's address can be reused: the latest mapping wins.
  for (auto &e : g_contexts) {
    if (e.first == ctx) {
      e.second = slot;
      return;
    }
  }
  g_contexts.emplace_back(ctx, slot);
}

AgentConfig agentCtlConfig() {
  uint64_t v = g_config.load(std::memory_order_acquire);
  AgentConfig c;
  c.active = (v >> 63) != 0;
  c.devices = (uint32_t)(v & 0xffff);
  c.factor = (uint32_t)((v >> 16) & 0x3f);
  c.windowMs = (uint32_t)((v >> 22) & 0x3fff);
  c.gapMs = (uint32_t)((v >> 36) & 0xffff);
  c.features = (uint32_t)(v >> kFeatureShift) & kFeatureMask;
  uint64_t r = g_rates.load(std::memory_order_acquire);
  c.rateLimit = (uint32_t)r;
  c.graphRateLimit = (uint32_t)(r >> 32);
  c.hwBufferMB = g_hwBuffer.load(std::memory_order_acquire);
  c.metadataRefreshMs = agentCtlMetadataRefreshMs();
  c.blockingThresholdUs = agentCtlBlockingThresholdUs();
  return c;
}

uint32_t agentCtlBlockingThresholdUs() {
  return g_blockingThreshold.load(std::memory_order_acquire);
}

uint32_t agentCtlMetadataRefreshMs() {
  return g_metadataRefresh.load(std::memory_order_acquire);
}

bool agentCtlFeature(uint32_t feature, bool envDefault) {
  uint64_t v = g_config.load(std::memory_order_acquire);
  if ((v >> 63) == 0)
    return envDefault;
  return ((v >> kFeatureShift) & feature) != 0;
}

uint64_t agentCtlGeneration() {
  return g_configGen.load(std::memory_order_acquire);
}

bool agentCtlAllows(CUcontext ctx, bool envDefault) {
  uint64_t v = g_config.load(std::memory_order_acquire);
  if ((v >> 63) == 0)
    return envDefault;
  std::lock_guard<std::mutex> lock(g_devMutex);
  int slot = slotLocked(ctx);
  return slot >= 0 && ((v >> slot) & 1);
}

void agentCtlSetEnvFeatures(uint32_t features) {
  if (!agentCtlReady())
    return;
  std::lock_guard<std::mutex> lock(g_devMutex);
  g_envFeatures = features & kKnownFeatures;
  reportLocked(g_config.load(std::memory_order_acquire),
               g_rates.load(std::memory_order_acquire),
               g_hwBuffer.load(std::memory_order_acquire));
}

void agentCtlSetEnvRateLimits(uint32_t rateLimit, uint32_t graphRateLimit) {
  if (!agentCtlReady())
    return;
  std::lock_guard<std::mutex> lock(g_devMutex);
  g_envRateLimit = rateLimit;
  g_envGraphRateLimit = graphRateLimit;
  reportLocked(g_config.load(std::memory_order_acquire),
               g_rates.load(std::memory_order_acquire),
               g_hwBuffer.load(std::memory_order_acquire));
}

void agentCtlSetEnvHWBuffer(uint32_t mb) {
  if (!agentCtlReady())
    return;
  std::lock_guard<std::mutex> lock(g_devMutex);
  g_envHWBufferMB = mb;
  reportLocked(g_config.load(std::memory_order_acquire),
               g_rates.load(std::memory_order_acquire),
               g_hwBuffer.load(std::memory_order_acquire));
}

void agentCtlSetCapable(bool capable) {
  if (!agentCtlReady())
    return;
  std::lock_guard<std::mutex> lock(g_devMutex);
  g_state.pc_capable = capable;
  publishStateLocked();
}

void agentCtlSetPCState(CUcontext ctx, uint32_t state) {
  if (!agentCtlReady())
    return;
  std::lock_guard<std::mutex> lock(g_devMutex);
  int slot = slotLocked(ctx);
  if (slot < 0 || g_state.devices[slot].pc_state == state)
    return;
  g_state.devices[slot].pc_state = state;
  publishStateLocked();
}

void agentCtlSetFactor(CUcontext ctx, uint32_t factor) {
  if (!agentCtlReady())
    return;
  std::lock_guard<std::mutex> lock(g_devMutex);
  int slot = slotLocked(ctx);
  if (slot < 0 || g_state.devices[slot].sampling_factor == factor)
    return;
  g_state.devices[slot].sampling_factor = factor;
  publishStateLocked();
}

namespace {
thread_local bool t_internal = false;
} // namespace

InternalScope::InternalScope() : prev_(t_internal) { t_internal = true; }
InternalScope::~InternalScope() { t_internal = prev_; }
bool InternalScope::active() { return t_internal; }

bool agentCtlPushContext(CUcontext ctx) {
  return proton::cuda::ctxPushCurrent<false>(ctx) == CUDA_SUCCESS;
}

void agentCtlPopContext() {
  CUcontext popped = nullptr;
  proton::cuda::ctxPopCurrent<false>(&popped);
}

} // namespace parcagpu
