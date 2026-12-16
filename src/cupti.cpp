// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <nvml.h>
#include <string>
#include <time.h>
#include <unistd.h>
#include <unordered_set>
#include <vector>

// USDT probes — must come before any header that might include <sys/sdt.h>,
// so that _SDT_HAS_SEMAPHORES is defined first.
#include "probes.h"

// Include proton headers
#include "Driver/GPU/CudaApi.h"
#include "Driver/GPU/CuptiApi.h"
#include "Profiler/Cupti/CuptiCallbacks.h"
#include "Utility/Singleton.h"
#include "agent_ctl.h"
#include "attach_cycle.h"
#include "callback_name.h"
#include "coarse_clock.h"
#include "correlation_filter.h"
#include "device_info.h"
#include "env_config.h"
#include "kernel_stats.h"
#include "launch_counts.h"
#include "log.h"
#include "machine_gpus.h"
#include "nvtx_collector.h"
#include "parcagpu_ctl.h"
#include "pc_gate.h"
#include "pc_sampling.h"
#include "token_bucket.h"
#include "version.h"

namespace {
constexpr const char *kLogComponent = "cupti";
} // namespace

// Proton's CUPTI dispatch table lacks these.
#include "Driver/Dispatch.h"
namespace proton::cupti {
template <bool C> CUptiResult activityFlushPeriod(uint32_t);
DEFINE_DISPATCH(ExternLibCupti, activityFlushPeriod, cuptiActivityFlushPeriod,
                uint32_t)
template <bool C> CUptiResult getResultString(CUptiResult, const char **);
DEFINE_DISPATCH(ExternLibCupti, getResultString, cuptiGetResultString,
                CUptiResult, const char **)
template <bool C>
CUptiResult activityGetNumDroppedRecords(CUcontext, uint32_t, size_t *);
DEFINE_DISPATCH(ExternLibCupti, activityGetNumDroppedRecords,
                cuptiActivityGetNumDroppedRecords, CUcontext, uint32_t,
                size_t *)
} // namespace proton::cupti

namespace parcagpu {

// CUPTI's name for a result, for log messages.
static const char *cuptiResultName(CUptiResult r) {
  const char *s = nullptr;
  try {
    if (proton::cupti::getResultString<false>(r, &s) != CUPTI_SUCCESS)
      s = nullptr;
  } catch (...) {
  }
  return s ? s : "unknown CUPTI error";
}

// Global correlation tracking instances
static CorrelationFilter g_correlationFilter;
static GraphCorrelationMap g_graphCorrelationMap;
static std::atomic<uint32_t> g_bufferCycle{0};

// The correlation ID of this thread's latest kernel or graph launch, set at
// its driver ENTER. A runtime launch shares it with the driver launch it
// makes, so NVTX events can join against the kernel_executed probe stream.
thread_local uint32_t launchCorrelationId = 0;

// A resource MODULE_LOADED callback can run inside cuModuleLoad. CUPTI's
// resource record has no filename, so carry that optional hint across the
// synchronous call. Canonicalize in the application's cwd/mount namespace.
// Data/DataEx, JIT linking and deferred loads deliberately have no path hint.
// realpath() results by nesting depth, freed at the call's EXIT. Only
// trivially destructible thread_locals on callback paths: the first use of
// one with a destructor registers it through __cxa_thread_atexit, which
// takes the dynamic loader's lock (see resolveDispatch in initialize()).
constexpr int kMaxModuleLoadDepth = 4;
thread_local char *moduleLoadPaths[kMaxModuleLoadDepth];
thread_local int moduleLoadDepth = 0;

static const char *currentModuleLoadPath() {
  const int d = moduleLoadDepth;
  if (d == 0 || d > kMaxModuleLoadDepth || !moduleLoadPaths[d - 1])
    return "";
  return moduleLoadPaths[d - 1];
}

uint32_t currentLaunchCorrelationId() { return launchCorrelationId; }

// Configured probe rates (tokens/sec), read from env once in init_debug; the
// agent's, when it sets them, take precedence. Globals because the buckets
// below are thread_local: setRate from init_debug would only reach the single
// thread that ran it. Without PARCAGPU_RATE_LIMIT / PARCAGPU_GRAPH_RATE_LIMIT,
// each default is split across the machine's GPUs (splitRateLimit).
static constexpr double kDefaultLaunchRateLimit = 100.0;
static constexpr double kDefaultGraphRateLimit = 20.0;
std::atomic<double> g_eagerRateLimit{kDefaultLaunchRateLimit};
std::atomic<double> g_graphRateLimit{kDefaultGraphRateLimit};

// Thread-local rate limiters. Graph launches get a separate, lower bucket
// (PARCAGPU_GRAPH_RATE_LIMIT) so graph replays don't flood cupti_events and
// eager bursts can't starve graph sampling.
thread_local TokenBucket callbackLimiter(100.0);
thread_local TokenBucket graphCallbackLimiter(20.0);

// Copy the configured rates into this thread's buckets: once per thread, and
// again whenever the agent's configuration changes.
static inline void applyRateLimits() {
  thread_local uint64_t appliedGen = UINT64_MAX;
  const uint64_t gen = parcagpu::agentCtlGeneration();
  if (appliedGen == gen)
    return;
  appliedGen = gen;
  const parcagpu::AgentConfig cfg = parcagpu::agentCtlConfig();
  callbackLimiter.setRate(
      cfg.rateLimit ? cfg.rateLimit
                    : g_eagerRateLimit.load(std::memory_order_relaxed));
  graphCallbackLimiter.setRate(
      cfg.graphRateLimit ? cfg.graphRateLimit
                         : g_graphRateLimit.load(std::memory_order_relaxed));
}

// ---------------------------------------------------------------------------
// PC sampling probabilistic control.
//
// Sampling is gated by a per-thread interval + dice-roll mechanism: at most
// once per kPCSamplingIntervalNs, roll against probability; if it hits, open
// a sampling window that stays active until the next interval boundary.
//
// The user-facing knob is PARCAGPU_PC_SAMPLING_RATE (samples/sec); a
// process-wide controller adjusts the dice-roll probability over time so the
// observed sample rate converges on the target. Internally the controller
// reads `samplesTotal` (incremented from pc_sampling.cpp on every batch) and
// recalibrates probability every kPCControlPeriodNs based on the rate
// observed since the last update.
// ---------------------------------------------------------------------------

// 30 ms — short enough to give ~33 dice rolls/sec (tighter rate variance,
// faster response to workload phase changes), long enough that CUPTI
// start/stop cost (~25 us measured) is amortized to <0.1% of wall time.
static constexpr uint64_t kPCSamplingIntervalNs = 30'000'000ULL;
// How often the controller recalibrates probability based on observed rate.
static constexpr uint64_t kPCControlPeriodNs = 5'000'000'000ULL;
// Don't react to <25% rate error (avoids oscillating on noise).
static constexpr double kPCControlTolerance = 0.25;
// Symmetric step clamp at sqrt(2). Larger steps (2x or 4x) amplify
// single-window sampling noise into multi-update oscillations: one
// 30ms window happening to land in an idle phase shows few samples,
// the controller over-corrects, then the next busy phase shows many.
// sqrt(2) keeps each adjustment small enough that the eventual
// equilibrium sits within the tolerance band even under bursty signal.
static constexpr double kPCControlStepShrink = 1.41421356;
static constexpr double kPCControlStepGrow = 1.41421356;
static constexpr double kPCProbMin = 0.001;
static constexpr double kPCProbMax = 1.0;
// Initial probability *at the default target rate*. Higher values waste
// samples on kernel-dense workloads (FNS-class: 5K launches/sec); lower
// values starve kernel-sparse workloads (a few launches/sec) of dice
// rolls until the controller grows it. 0.02 is a tested compromise at
// targetRate=100. Real initial probability scales with targetRate (see
// init_debug) so callers asking for high rates start sampling
// immediately instead of waiting many control periods to climb.
static constexpr double kPCInitialProbabilityAtDefaultRate = 0.02;
// Default target rate when PARCAGPU_PC_SAMPLING_RATE is unset.
static constexpr double kPCDefaultTargetRate = 100.0;

struct PCRateController {
  double targetRate = kPCDefaultTargetRate; // immutable after init
  std::atomic<double> probability{kPCInitialProbabilityAtDefaultRate};
  std::atomic<uint64_t> samplesTotal{0};
  std::atomic<uint64_t> lastCheckNs{0};
  std::atomic<uint64_t> lastCheckTotal{0};
};
static PCRateController g_pcController;

// Stream captures and PC sampling state changes keep out of each other's
// way. Opening a window synchronizes the context and starts PC sampling;
// closing one stops it; setting a context up or letting it go enables or
// disables PC sampling on it. A capture forbids all of these, on the
// capturing thread or, during a global-mode capture, on any thread; the call
// fails and invalidates the capture. So a capture counts from its
// BeginCapture ENTER (g_streamCaptures), and a state change from before it
// starts (g_pcTransitions, PCTransition): a change gives up if a capture is
// counted (checked again with the gate closed, PCSampling::captureFree), and
// a BeginCapture waits for changes in progress, then closes the open windows
// (beforeCapture). Both counters are seq_cst: of a change and a capture
// that race, at least one sees the other.
static std::atomic<int> g_streamCaptures{0};
static std::atomic<int> g_pcTransitions{0};

// The attach cycle (attach_cycle.h): CUPTI attached for PARCAGPU_ATTACH_MS,
// then detached (cuptiFinalize) for PARCAGPU_DETACH_MS, and so on.
// PARCAGPU_DETACH_MS=0 keeps it attached.
static constexpr uint64_t kDefaultAttachMs = 1000;
static constexpr uint64_t kDefaultDetachMs = 19000;
static uint64_t g_attachMs = kDefaultAttachMs;
static uint64_t g_detachMs = kDefaultDetachMs;
static std::atomic<bool> g_attachCycling{false};
// The context of this thread's last launch, while the attach cycle runs:
// contexts created while CUPTI is detached are noted at their first launch.
thread_local CUcontext t_lastLaunchContext = nullptr;
// Callbacks running now. CUPTI is subscribed again only once none that began
// before the detach is still running: one returning into a new subscription
// crashes CUPTI.
static std::atomic<int> g_callbacksInFlight{0};

// How long a BeginCapture waits for a state change (a window opening's
// synchronize waits for the GPU); then it goes ahead.
static constexpr uint64_t kCaptureWaitNs = 1'000'000'000ULL;

class PCTransition {
public:
  PCTransition() { g_pcTransitions.fetch_add(1); }
  ~PCTransition() { g_pcTransitions.fetch_sub(1); }
  PCTransition(const PCTransition &) = delete;
  PCTransition &operator=(const PCTransition &) = delete;
  static bool captureFree() { return g_streamCaptures.load() == 0; }
};

static bool isBeginCapture(CUpti_CallbackId cbid) {
  switch (cbid) {
  case CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture:
  case CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_ptsz:
  case CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2:
  case CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2_ptsz:
    return true;
  default:
    return false;
  }
}

static void trackStreamCapture(CUpti_CallbackId cbid,
                               const CUpti_CallbackData *cbdata) {
  switch (cbid) {
  case CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture:
  case CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_ptsz:
  case CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2:
  case CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2_ptsz:
    // Counted at ENTER (beforeCapture); uncount one that didn't begin.
    if (*static_cast<const CUresult *>(cbdata->functionReturnValue) !=
        CUDA_SUCCESS)
      g_streamCaptures.fetch_sub(1);
    break;
  case CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture:
  case CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture_ptsz: {
    // Ends the capture even when it fails (an invalidated capture).
    int n = g_streamCaptures.load();
    while (n > 0 && !g_streamCaptures.compare_exchange_weak(n, n - 1))
      ;
    break;
  }
  default:
    break;
  }
}

// Per-thread state for opening windows. A window itself belongs to its
// context (PCSampling): any thread launching there drains and closes it, so
// it lasts its length even if the thread that opened it goes quiet.
struct PCSamplingState {
  uint64_t lastCheckNs = 0; // Last time this thread tried to open a window
  unsigned int rngSeed = 0; // Thread-local RNG state
};
thread_local PCSamplingState g_pcSamplingState;

static uint64_t nowNs() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + ts.tv_nsec;
}

// Callback work that only needs to happen now and then: re-emitting metadata
// (stall reasons, cubins, GPU config, devices) to a consumer that attached,
// or as a periodic refresh; logging a kernel_stats state change; replaying
// the log to a log consumer that attached. Each thread does it at most once
// per kHousekeepingNs, so a consumer that attaches is served within that
// long by any thread making CUDA calls (and within kReleaseTickNs by the
// release thread, for log and kernel_stats state). Between times a callback
// pays one coarse clock read for all of it: the checks themselves read
// clocks and swap shared atomics, which on every call from several
// launching threads kept their cache lines bouncing between cores.
static constexpr uint64_t kHousekeepingNs = 10'000'000ULL;

static inline bool housekeepingDue() {
  thread_local uint64_t next = 0;
  const uint64_t now = coarseNowNs();
  if (now < next)
    return false;
  next = now + kHousekeepingNs;
  return true;
}

// Seed the per-thread RNG lazily.
static void ensureRngSeeded(PCSamplingState &s) {
  if (s.rngSeed == 0) {
    uint64_t t = nowNs();
    s.rngSeed = (unsigned int)(t ^ (uintptr_t)&s);
    if (s.rngSeed == 0)
      s.rngSeed = 1;
  }
}

static double threadRandom(PCSamplingState &s) {
  ensureRngSeeded(s);
  return (double)rand_r(&s.rngSeed) / RAND_MAX;
}

// ---------------------------------------------------------------------------
// Host blocking-call sampling (cuda_blocking_call probe).
//
// CUDA API calls that can block the calling host thread are timed from ENTER
// to EXIT on that thread: GPU waits (synchronize, sync memcpy, free, query),
// allocation and page pinning, VMM mapping, module/library loading and graph
// instantiation. The probe fires inside the API call, so the agent sees the
// application's stack; the signed cbid tells it which call (and category).
// Calls lasting at least the threshold T are always reported with
// weight = duration; shorter calls are reported with probability duration/T
// and weight = T, so summed weights are an unbiased estimate of total blocked
// time and the emitted event rate is bounded by blocked time / T.
// ---------------------------------------------------------------------------

// Default T: 10 us. Override with PARCAGPU_BLOCKING_THRESHOLD_US (0 = all),
// and the agent's blocking_threshold_us over that (blockingThresholdNs).
static constexpr uint64_t kBlockingDefaultThresholdNs = 10'000;
std::atomic<uint64_t> g_blockingThresholdNs{kBlockingDefaultThresholdNs};

// T in effect: read on every reported call, so an agent's change applies at
// the next one.
static inline uint64_t blockingThresholdNs() {
  if (const uint32_t us = parcagpu::agentCtlBlockingThresholdUs())
    return uint64_t(us) * 1000;
  return g_blockingThresholdNs.load(std::memory_order_relaxed);
}

// Whether to time blocking calls: a consumer is attached to
// cuda_blocking_call, or PARCAGPU_DEBUG is set (which logs each call kept,
// with its weight; test-agent-ctl reads that).
static inline bool blockingTimed() {
  return PARCAGPU_CUDA_BLOCKING_CALL_ENABLED() || log::stderrDebug();
}

// Blocking-class callbacks: the single source for both the enable list and
// the isBlockingCb() switch. Proton's setRuntimeCallbacks/setLaunchCallbacks
// only cover launches, so these are enabled explicitly in init(). Names are
// checked against the CUDA 12.9 cupti_{runtime,driver}_cbid.h.
// Async enqueues (cudaMemcpyAsync, cudaMallocAsync, launches) are deliberately
// excluded: they are high-frequency and their cost is GPU-side.
#define PARCAGPU_BLOCKING_RUNTIME_CBIDS(X)                                     \
  /* GPU waits: device / stream / event synchronize and query */               \
  X(cudaDeviceSynchronize_v3020)                                               \
  X(cudaThreadSynchronize_v3020)                                               \
  X(cudaStreamSynchronize_v3020)                                               \
  X(cudaStreamSynchronize_ptsz_v7000)                                          \
  X(cudaStreamQuery_v3020)                                                     \
  X(cudaStreamQuery_ptsz_v7000)                                                \
  X(cudaEventSynchronize_v3020)                                                \
  X(cudaEventQuery_v3020)                                                      \
  /* Synchronous memcpy */                                                     \
  X(cudaMemcpy_v3020)                                                          \
  X(cudaMemcpy_ptds_v7000)                                                     \
  X(cudaMemcpy2D_v3020)                                                        \
  X(cudaMemcpy2D_ptds_v7000)                                                   \
  X(cudaMemcpy3D_v3020)                                                        \
  X(cudaMemcpy3D_ptds_v7000)                                                   \
  X(cudaMemcpyToSymbol_v3020)                                                  \
  X(cudaMemcpyToSymbol_ptds_v7000)                                             \
  X(cudaMemcpyFromSymbol_v3020)                                                \
  X(cudaMemcpyFromSymbol_ptds_v7000)                                           \
  X(cudaMemcpyPeer_v4000)                                                      \
  /* Device allocation / free (free implicitly synchronizes the device) */     \
  X(cudaMalloc_v3020)                                                          \
  X(cudaMallocPitch_v3020)                                                     \
  X(cudaMalloc3D_v3020)                                                        \
  X(cudaMallocManaged_v6000)                                                   \
  X(cudaFree_v3020)                                                            \
  X(cudaMemPoolTrimTo_v11020)                                                  \
  /* Pinned host memory */                                                     \
  X(cudaMallocHost_v3020)                                                      \
  X(cudaHostAlloc_v3020)                                                       \
  X(cudaFreeHost_v3020)                                                        \
  X(cudaHostRegister_v4000)                                                    \
  X(cudaHostUnregister_v4000)                                                  \
  /* Graph instantiation / update / upload */                                  \
  X(cudaGraphInstantiate_v10000)                                               \
  X(cudaGraphInstantiate_v12000)                                               \
  X(cudaGraphInstantiateWithFlags_v11040)                                      \
  X(cudaGraphInstantiateWithParams_v12000)                                     \
  X(cudaGraphInstantiateWithParams_ptsz_v12000)                                \
  X(cudaGraphExecUpdate_v10020)                                                \
  X(cudaGraphUpload_v10000)                                                    \
  X(cudaGraphUpload_ptsz_v10000)

// Legacy pre-_v2 driver cbids are kept for old binaries; current headers map
// cuMemcpyXtoY / cuMemAlloc etc. to the _v2 entry points.
#define PARCAGPU_BLOCKING_DRIVER_CBIDS(X)                                      \
  /* GPU waits */                                                              \
  X(cuCtxSynchronize)                                                          \
  X(cuStreamSynchronize)                                                       \
  X(cuStreamSynchronize_ptsz)                                                  \
  X(cuStreamQuery)                                                             \
  X(cuStreamQuery_ptsz)                                                        \
  X(cuEventSynchronize)                                                        \
  X(cuEventQuery)                                                              \
  /* Synchronous memcpy */                                                     \
  X(cuMemcpy)                                                                  \
  X(cuMemcpy_ptds)                                                             \
  X(cuMemcpyHtoD)                                                              \
  X(cuMemcpyHtoD_v2)                                                           \
  X(cuMemcpyHtoD_v2_ptds)                                                      \
  X(cuMemcpyDtoH)                                                              \
  X(cuMemcpyDtoH_v2)                                                           \
  X(cuMemcpyDtoH_v2_ptds)                                                      \
  X(cuMemcpyDtoD)                                                              \
  X(cuMemcpyDtoD_v2)                                                           \
  X(cuMemcpyDtoD_v2_ptds)                                                      \
  X(cuMemcpy2D)                                                                \
  X(cuMemcpy2D_v2)                                                             \
  X(cuMemcpy2D_v2_ptds)                                                        \
  X(cuMemcpy3D)                                                                \
  X(cuMemcpy3D_v2)                                                             \
  X(cuMemcpy3D_v2_ptds)                                                        \
  X(cuMemcpyPeer)                                                              \
  X(cuMemcpyPeer_ptds)                                                         \
  /* Device allocation / free */                                               \
  X(cuMemAlloc)                                                                \
  X(cuMemAlloc_v2)                                                             \
  X(cuMemAllocPitch)                                                           \
  X(cuMemAllocPitch_v2)                                                        \
  X(cuMemAllocManaged)                                                         \
  X(cuMemFree)                                                                 \
  X(cuMemFree_v2)                                                              \
  X(cuMemPoolTrimTo)                                                           \
  /* Pinned host memory */                                                     \
  X(cuMemAllocHost)                                                            \
  X(cuMemAllocHost_v2)                                                         \
  X(cuMemHostAlloc)                                                            \
  X(cuMemHostAlloc_v2)                                                         \
  X(cuMemFreeHost)                                                             \
  X(cuMemHostRegister)                                                         \
  X(cuMemHostRegister_v2)                                                      \
  X(cuMemHostUnregister)                                                       \
  /* Virtual memory management (e.g. PyTorch expandable segments) */           \
  X(cuMemCreate)                                                               \
  X(cuMemRelease)                                                              \
  X(cuMemMap)                                                                  \
  X(cuMemUnmap)                                                                \
  X(cuMemSetAccess)                                                            \
  X(cuMemAddressReserve)                                                       \
  X(cuMemAddressFree)                                                          \
  /* Module / library loading and linking (includes PTX JIT) */                \
  X(cuModuleLoad)                                                              \
  X(cuModuleLoadData)                                                          \
  X(cuModuleLoadDataEx)                                                        \
  X(cuModuleLoadFatBinary)                                                     \
  X(cuModuleUnload)                                                            \
  X(cuLibraryLoadData)                                                         \
  X(cuLibraryLoadFromFile)                                                     \
  X(cuLibraryUnload)                                                           \
  X(cuLinkComplete)                                                            \
  /* Graph instantiation / update / upload */                                  \
  X(cuGraphInstantiate)                                                        \
  X(cuGraphInstantiate_v2)                                                     \
  X(cuGraphInstantiateWithFlags)                                               \
  X(cuGraphInstantiateWithParams)                                              \
  X(cuGraphInstantiateWithParams_ptsz)                                         \
  X(cuGraphExecUpdate)                                                         \
  X(cuGraphExecUpdate_v2)                                                      \
  X(cuGraphUpload)                                                             \
  X(cuGraphUpload_ptsz)

struct BlockingCallback {
  CUpti_CallbackDomain domain;
  CUpti_CallbackId cbid;
};

#define PARCAGPU_RUNTIME_ENTRY(name)                                           \
  {CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_##name},
#define PARCAGPU_DRIVER_ENTRY(name)                                            \
  {CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_##name},
static constexpr BlockingCallback kBlockingCallbacks[] = {
    PARCAGPU_BLOCKING_RUNTIME_CBIDS(PARCAGPU_RUNTIME_ENTRY)
        PARCAGPU_BLOCKING_DRIVER_CBIDS(PARCAGPU_DRIVER_ENTRY)};
#undef PARCAGPU_RUNTIME_ENTRY
#undef PARCAGPU_DRIVER_ENTRY

// Runs on every runtime/driver callback, including kernel launches, so it is
// a switch rather than a scan of kBlockingCallbacks.
static bool isBlockingCb(CUpti_CallbackDomain domain, CUpti_CallbackId cbid) {
#define PARCAGPU_RUNTIME_CASE(name) case CUPTI_RUNTIME_TRACE_CBID_##name:
#define PARCAGPU_DRIVER_CASE(name) case CUPTI_DRIVER_TRACE_CBID_##name:
  if (domain == CUPTI_CB_DOMAIN_RUNTIME_API) {
    switch (cbid) {
      PARCAGPU_BLOCKING_RUNTIME_CBIDS(PARCAGPU_RUNTIME_CASE)
      return true;
    default:
      return false;
    }
  }
  if (domain == CUPTI_CB_DOMAIN_DRIVER_API) {
    switch (cbid) {
      PARCAGPU_BLOCKING_DRIVER_CBIDS(PARCAGPU_DRIVER_CASE)
      return true;
    default:
      return false;
    }
  }
  return false;
#undef PARCAGPU_RUNTIME_CASE
#undef PARCAGPU_DRIVER_CASE
}

// Per-thread timing of the in-flight blocking call. A runtime call usually
// wraps a driver call with the same correlation ID; only the runtime
// call is reported (same convention as cuda_correlation).
struct BlockingState {
  bool runtimeActive = false;
  uint32_t runtimeCorrelationId = 0;
  uint64_t runtimeStartNs = 0; // 0 = not timed (probe was detached at ENTER)
  uint64_t driverStartNs = 0;
};
thread_local BlockingState g_blockingState;

static bool isNestedDriverBlocking(CUpti_CallbackDomain domain,
                                   uint32_t correlationId) {
  const auto &ss = g_blockingState;
  return domain == CUPTI_CB_DOMAIN_DRIVER_API && ss.runtimeActive &&
         ss.runtimeCorrelationId == correlationId;
}

static void blockingEnter(CUpti_CallbackDomain domain, uint32_t correlationId) {
  auto &ss = g_blockingState;
  // Track runtime nesting even when detached, so attaching mid-call
  // can't report the nested driver call on its own.
  uint64_t now = blockingTimed() ? nowNs() : 0;
  if (domain == CUPTI_CB_DOMAIN_RUNTIME_API) {
    ss.runtimeActive = true;
    ss.runtimeCorrelationId = correlationId;
    ss.runtimeStartNs = now;
  } else if (!isNestedDriverBlocking(domain, correlationId)) {
    ss.driverStartNs = now;
  }
}

// Device of the context the API ran on. cuCtxGetDevice reads the current
// context, which CUPTI callbacks run with; cached per thread by context.
static uint32_t blockingDeviceId(CUcontext ctx) {
  thread_local CUcontext cachedCtx = nullptr;
  thread_local uint32_t cachedDev = UINT32_MAX;
  if (ctx != nullptr && ctx == cachedCtx)
    return cachedDev;
  try {
    CUdevice dev = 0;
    if (proton::cuda::ctxGetDevice<false>(&dev) != CUDA_SUCCESS)
      return UINT32_MAX;
    if (ctx != nullptr) {
      cachedCtx = ctx;
      cachedDev = (uint32_t)dev;
    }
    return (uint32_t)dev;
  } catch (...) {
    return UINT32_MAX;
  }
}

// endNs is taken at the top of the EXIT callback, before any PC-sampling
// drain, so our own work is not counted as blocked time.
static void blockingExit(CUpti_CallbackDomain domain, CUpti_CallbackId cbid,
                         uint32_t correlationId, CUcontext ctx,
                         uint64_t endNs) {
  auto &ss = g_blockingState;
  uint64_t startNs;
  int signedCbid;
  if (domain == CUPTI_CB_DOMAIN_RUNTIME_API) {
    startNs = ss.runtimeStartNs;
    ss.runtimeActive = false;
    ss.runtimeStartNs = 0;
    signedCbid = (int)cbid;
  } else {
    if (isNestedDriverBlocking(domain, correlationId))
      return; // the enclosing runtime call reports it
    startNs = ss.driverStartNs;
    ss.driverStartNs = 0;
    signedCbid = -(int)cbid;
  }
  if (startNs == 0 || endNs == 0 || endNs < startNs)
    return;

  const uint64_t threshold = blockingThresholdNs();
  const uint64_t duration = endNs - startNs;
  uint64_t weight = duration;
  if (duration < threshold) {
    // Keep with probability duration/T and weight T: E[weight] = duration.
    if (threadRandom(g_pcSamplingState) >= (double)duration / threshold)
      return;
    weight = threshold;
  }

  uint32_t deviceId = blockingDeviceId(ctx);
  PLOG_TRACE(kLogComponent,
             "cuda_blocking_call: cbid=%d dev=%u duration=%luns "
             "weight=%luns",
             signedCbid, deviceId, duration, weight);
  // Keep signedCbid in a register at the probe: the compiler may otherwise
  // pass it as a bare stack slot ([sp]), which bpftrace misreads on arm64.
  asm volatile("" : "+r"(signedCbid));
  PARCAGPU_CUDA_BLOCKING_CALL(startNs, endNs, signedCbid, deviceId, weight);
}

// Called from pc_sampling.cpp:processPCSamplingData() once per CUPTI batch
// with the sum of distinct (PC, stallReason) pairs that had non-zero samples
// — the unit the agent emits as a gpu_pc record on the receive side, and the
// right rate to steer the controller with.
void recordPCSamples(uint64_t n) {
  g_pcController.samplesTotal.fetch_add(n, std::memory_order_relaxed);
}

// Adjust controller.probability to converge on targetRate. Cheap to call —
// returns immediately unless kPCControlPeriodNs has elapsed since the last
// adjustment. Safe under concurrent calls (CAS on lastCheckNs).
static void controllerMaybeUpdate() {
  if (g_pcController.targetRate <= 0.0)
    return;
  uint64_t now = nowNs();
  uint64_t last = g_pcController.lastCheckNs.load(std::memory_order_relaxed);
  if (now - last < kPCControlPeriodNs)
    return;
  // Only one thread per period actually performs the update.
  if (!g_pcController.lastCheckNs.compare_exchange_strong(
          last, now, std::memory_order_acq_rel))
    return;
  uint64_t total = g_pcController.samplesTotal.load(std::memory_order_relaxed);
  uint64_t lastTotal =
      g_pcController.lastCheckTotal.exchange(total, std::memory_order_acq_rel);
  uint64_t delta = total - lastTotal;
  uint64_t elapsed = now - last;
  if (elapsed == 0)
    return;
  double observedRate = (double)delta * 1e9 / (double)elapsed;
  double err =
      (observedRate - g_pcController.targetRate) / g_pcController.targetRate;
  if (std::abs(err) <= kPCControlTolerance)
    return;
  double ratio = g_pcController.targetRate / std::max(observedRate, 1e-3);
  ratio = std::clamp(ratio, 1.0 / kPCControlStepShrink, kPCControlStepGrow);
  double oldP = g_pcController.probability.load(std::memory_order_relaxed);
  double newP = std::clamp(oldP * ratio, kPCProbMin, kPCProbMax);
  g_pcController.probability.store(newP, std::memory_order_relaxed);
  PLOG_DEBUG(kLogComponent,
             "PC rate controller: observed=%.2f target=%.2f "
             "old_p=%.5f new_p=%.5f",
             observedRate, g_pcController.targetRate, oldP, newP);
}

void init_debug() {
  static bool initialized = false;
  if (!initialized) {
    initialized = true;
    // An unset (or invalid) limit is its default split across the
    // machine's GPUs.
    const uint32_t gpus = countMachineGpus();
    auto rateLimit = [gpus](const char *name, double base) {
      const char *env = getenv(name);
      double rate = env ? atof(env) : 0;
      if (rate > 0)
        return rate;
      rate = splitRateLimit(base, gpus);
      PLOG_DEBUG(kLogComponent,
                 "%s: %.2f/s per thread (%.0f/s across %u GPUs "
                 "on the machine)",
                 name, rate, base, gpus);
      return rate;
    };
    g_eagerRateLimit.store(
        rateLimit("PARCAGPU_RATE_LIMIT", kDefaultLaunchRateLimit),
        std::memory_order_relaxed);
    g_graphRateLimit.store(
        rateLimit("PARCAGPU_GRAPH_RATE_LIMIT", kDefaultGraphRateLimit),
        std::memory_order_relaxed);

    const char *blockingThresholdEnv = getenv("PARCAGPU_BLOCKING_THRESHOLD_US");
    if (blockingThresholdEnv != nullptr) {
      double us = atof(blockingThresholdEnv);
      if (us >= 0.0) {
        g_blockingThresholdNs.store((uint64_t)(us * 1000.0),
                                    std::memory_order_relaxed);
      }
    }

    if (const char *env = getenv("PARCAGPU_ATTACH_MS")) {
      long ms = atol(env);
      if (ms > 0)
        g_attachMs = (uint64_t)ms;
    }
    if (const char *env = getenv("PARCAGPU_DETACH_MS")) {
      long ms = atol(env);
      if (ms >= 0)
        g_detachMs = (uint64_t)ms;
    }

    const char *targetRateEnv = getenv("PARCAGPU_PC_SAMPLING_RATE");
    if (targetRateEnv) {
      double r = atof(targetRateEnv);
      if (r > 0.0)
        g_pcController.targetRate = r;
    }
    // Scale initial probability with target rate so high-target requests
    // start sampling immediately. The controller fires only when a
    // sampling window closes; if the workload launches kernels rarely
    // (vortex-class: ~1 launch/sec) and the initial probability is too
    // low for a window to open, the controller starves and can never
    // climb. Scaling avoids that for the common "user wants lots of
    // samples on a sparse workload" case.
    {
      double scaled = kPCInitialProbabilityAtDefaultRate *
                      (g_pcController.targetRate / kPCDefaultTargetRate);
      double initP = std::clamp(scaled, kPCProbMin, kPCProbMax);
      g_pcController.probability.store(initP, std::memory_order_relaxed);
    }
    g_pcController.lastCheckNs.store(nowNs(), std::memory_order_relaxed);

    validateEnvVars();
    initialized = true;
  }
}

// Out-of-line USDT probe site for activity batches.
// Single call site ensures one probe location in the ELF .note.stapsdt section.
static constexpr int ACTIVITY_BATCH_SIZE = 128;

} // namespace parcagpu

__attribute__((noinline)) void parcagpuActivityBatch(const void **ptrs,
                                                     uint32_t count) {
  PARCAGPU_ACTIVITY_BATCH(ptrs, count);
}

namespace parcagpu {

// Major version ("12" or "13") of the bundled CUPTI in use; empty when
// CUPTI came from TRITON_CUPTI_LIB_PATH or the system.
static std::string bundledMajor;

// The bundled CUPTI major version for this machine. CUPTI 13 (CUDA 13.0)
// needs driver 580 or newer and supports only Turing and newer GPUs (compute
// capability 7.5); CUPTI 12 (CUDA 12.9) runs on driver 575.57.08 or newer,
// including 580+, and on older GPUs. GPUs released after CUDA 12.9 need 13.
static int bundledCuptiMajor() {
  int driver = 0;
  proton::cuda::driverGetVersion<false>(&driver);
  if (driver < 13000)
    return 12;
  // InitializeInjection runs inside cuInit, before cuDeviceGet works, so ask
  // NVML. It sees every GPU on the host, ignoring CUDA_VISIBLE_DEVICES.
  int minCC = 0;
  if (void *nvml = dlopen("libnvidia-ml.so.1", RTLD_LOCAL | RTLD_LAZY)) {
    auto init = (decltype(&nvmlInit_v2))dlsym(nvml, "nvmlInit_v2");
    auto shutdown = (decltype(&nvmlShutdown))dlsym(nvml, "nvmlShutdown");
    auto count =
        (decltype(&nvmlDeviceGetCount_v2))dlsym(nvml, "nvmlDeviceGetCount_v2");
    auto handle = (decltype(&nvmlDeviceGetHandleByIndex_v2))dlsym(
        nvml, "nvmlDeviceGetHandleByIndex_v2");
    auto cc = (decltype(&nvmlDeviceGetCudaComputeCapability))dlsym(
        nvml, "nvmlDeviceGetCudaComputeCapability");
    unsigned n = 0;
    if (init && shutdown && count && handle && cc && init() == NVML_SUCCESS) {
      if (count(&n) == NVML_SUCCESS) {
        for (unsigned i = 0; i < n; i++) {
          nvmlDevice_t dev;
          int major = 0, minor = 0;
          if (handle(i, &dev) == NVML_SUCCESS &&
              cc(dev, &major, &minor) == NVML_SUCCESS &&
              (minCC == 0 || major * 10 + minor < minCC))
            minCC = major * 10 + minor;
        }
      }
      shutdown();
    }
    dlclose(nvml);
  }
  PLOG_DEBUG(kLogComponent, "Driver CUDA %d, lowest compute capability %d",
             driver, minCC);
  return minCC >= 75 ? 13 : 12;
}

// Load libcupti for Proton's dispatch, trying in order:
//  1. TRITON_CUPTI_LIB_PATH, the explicit override.
//  2. libcupti.so.12 or libcupti.so.13 shipped next to this library, picked
//     for the driver and GPUs. It goes before the system lookup because an
//     older libcupti.so on the library path silently records nothing on
//     newer GPUs (parcagpu#24).
//  3. A libcupti.so the process has already loaded, then LD_LIBRARY_PATH and
//     ld.so.cache, for builds without the bundled files.
// An application's own libcupti.so.12/.13 (pip wheels) is not reused: CUPTI
// takes one subscriber per process either way, and in a shared copy the
// application's later cuptiActivityRegisterCallbacks steals our records.
static void loadCupti() {
  using Cupti = proton::cupti::ExternLibCupti;
  std::string overrideDir = proton::getStrEnv(Cupti::pathEnv);
  if (!overrideDir.empty()) {
    std::string path = overrideDir + "/" + Cupti::name;
    Cupti::lib = dlopen(path.c_str(), RTLD_LOCAL | RTLD_LAZY);
    if (Cupti::lib) {
      PLOG_DEBUG(kLogComponent, "Using %s from %s", path.c_str(),
                 Cupti::pathEnv);
      return;
    }
    PLOG_WARN(0, kLogComponent, "Ignoring %s: %s", Cupti::pathEnv, dlerror());
  }

  Dl_info info;
  if (dladdr(reinterpret_cast<void *>(&loadCupti), &info) && info.dli_fname) {
    std::string dir = info.dli_fname;
    dir = dir.substr(0, dir.rfind('/') + 1);
    std::string major = std::to_string(bundledCuptiMajor());
    std::string path = dir + "libcupti.so." + major;
    Cupti::lib = dlopen(path.c_str(), RTLD_LOCAL | RTLD_LAZY);
    if (Cupti::lib) {
      bundledMajor = major;
      PLOG_DEBUG(kLogComponent, "Using bundled %s", path.c_str());
      return;
    }
    PLOG_DEBUG(kLogComponent, "No bundled %s: %s", path.c_str(), dlerror());
  }

  Cupti::lib = dlopen(Cupti::name, RTLD_NOLOAD);
  if (!Cupti::lib)
    Cupti::lib = dlopen(Cupti::name, RTLD_LOCAL | RTLD_LAZY);
  if (Cupti::lib)
    PLOG_DEBUG(kLogComponent, "Using system %s", Cupti::name);
  else
    PLOG_ERROR(0, kLogComponent, "parcagpu %s inactive: no libcupti found: %s",
               parcagpu::buildVersion(), dlerror());
}

// CUPTI's PC sampling dlopens "libnvperf_host.so" by name, without an
// RPATH, and reports no stall reasons when it is missing. A loaded library
// with that soname satisfies the lookup, so load the libnvperf_host.so in the
// directory of the CUPTI in use, whatever its source; the bundled copies are
// named libnvperf_host.so.12 and .13. If there is none, CUPTI still searches
// LD_LIBRARY_PATH and the system library paths. It adds about 110 MB of RSS,
// so only when PC sampling is on.
static void loadNvperf() {
  using Cupti = proton::cupti::ExternLibCupti;
  char dir[PATH_MAX];
  if (!Cupti::lib || dlinfo(Cupti::lib, RTLD_DI_ORIGIN, dir) != 0)
    return;
  std::string path = std::string(dir) + "/libnvperf_host.so";
  if (!bundledMajor.empty())
    path += "." + bundledMajor;
  if (dlopen(path.c_str(), RTLD_LOCAL | RTLD_LAZY)) {
    PLOG_DEBUG(kLogComponent, "Using %s", path.c_str());
  } else {
    PLOG_DEBUG(kLogComponent, "No %s: %s", path.c_str(), dlerror());
  }
}

// Simplified profiler using Proton's patterns
class CuptiProfiler : public proton::Singleton<CuptiProfiler> {
public:
  CuptiProfiler() {
    PLOG_DEBUG(kLogComponent, "Initializing ParcaGPUProfiler");
  }

  ~CuptiProfiler() { cleanup(); }

  bool initialize() {
    if (initialized.exchange(true)) {
      return true; // Already initialized
    }

    PLOG_DEBUG(kLogComponent, "Starting initialization");
    initPid = getpid();

    loadCupti();
    if (!proton::cupti::ExternLibCupti::lib) {
      // Without CUPTI there is nothing to clean up; leaving initialized set
      // makes the destructor call CUPTI at exit, throw, and abort (#36).
      initialized = false;
      return false;
    }

    // Look up every CUPTI and driver function parcagpu calls now, before
    // any callback can run. A first call looks its function up with dlsym
    // (and dlopen), which take the dynamic loader's lock; from a callback,
    // where CUPTI or the driver holds a lock of its own, that deadlocks
    // against a thread inside dlopen whose constructor calls into CUDA.
    if (int missing = proton::resolveDispatch())
      PLOG_DEBUG(kLogComponent, "%d CUPTI/driver functions not found", missing);

    parcagpu::agentCtlInit();

    // Check if PC sampling is supported: asked for by the environment, or
    // possible under agent control (contexts are set up for it, but sample
    // only when the agent says so).
    pcSamplingEnabled =
        parcagpu::PCSampling::isSupported(parcagpu::agentCtlReady());
    pcSampling.envSampling = parcagpu::PCSampling::envRequested();
    parcagpu::agentCtlSetCapable(pcSamplingEnabled);
    init_debug(); // reads the environment's rate limits
    // Reported as whole events/s (the split defaults are fractional), at
    // least 1: the state's 0 would read as "not set".
    auto reported = [](const std::atomic<double> &r) {
      double v = r.load(std::memory_order_relaxed);
      return v < 1.0 ? 1u : (uint32_t)(v + 0.5);
    };
    parcagpu::agentCtlSetEnvRateLimits(reported(g_eagerRateLimit),
                                       reported(g_graphRateLimit));
    parcagpu::agentCtlSetEnvHWBuffer(parcagpu::pcHardwareBufferMB(0));
    parcagpu::agentCtlSetEnvFeatures(PARCAGPU_FEATURE_KERNEL_STATS);
    if (pcSamplingEnabled) {
      loadNvperf();
      PLOG_DEBUG(kLogComponent, "PC sampling enabled (serialized mode)");
    } else {
      PLOG_DEBUG(kLogComponent,
                 "PC sampling disabled, using kernel activity only");
    }

    // Subscribe to callbacks. <false> here and below: report the result,
    // rather than throw it into InitializeInjection's catch-all.
    auto result =
        proton::cupti::subscribe<false>(&subscriber, callbackHandler, nullptr);
    if (result != CUPTI_SUCCESS) {
      // Typically CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED: another
      // CUPTI client (Nsight Systems, DCGM profiling, another injection) has
      // CUPTI's one subscriber slot.
      PLOG_ERROR(result, kLogComponent,
                 "parcagpu %s inactive: cuptiSubscribe failed: %s (%d)%s",
                 parcagpu::buildVersion(), cuptiResultName(result), result,
                 result == CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED
                     ? "; another CUPTI client (Nsight, DCGM profiling) "
                       "is attached to this process"
                     : "");
      return false;
    }

    // Where PC sampling may run, every driver API call passes through the
    // gate (pc_gate.h), so that it can change state with no other thread in
    // the driver. The gate counts from before the first callback.
    if (pcSamplingEnabled) {
      parcagpu::gate::setOverdueHandler(closeOverdueWindow);
      pcSampling.captureFree = PCTransition::captureFree;
      parcagpu::gate::enable();
    }
    enableCallbacks();

    // NVTX goes through our own injection (nvtx_injection.cpp), not CUPTI.
    // Point NVTX clients that haven't initialized yet at this library.
    parcagpu::nvtx::onCudaInjected();

    // Register activity buffer callbacks (using Proton's pattern)
    result = proton::cupti::activityRegisterCallbacks<false>(allocBuffer,
                                                             completeBuffer);
    if (result != CUPTI_SUCCESS) {
      PLOG_ERROR(result, kLogComponent,
                 "parcagpu %s inactive: cuptiActivityRegisterCallbacks "
                 "failed: %s (%d)",
                 parcagpu::buildVersion(), cuptiResultName(result), result);
      return false;
    }

    // Enable kernel activity recording
    result = proton::cupti::activityEnable<false>(
        CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    if (result != CUPTI_SUCCESS) {
      PLOG_ERROR(result, kLogComponent,
                 "cuptiActivityEnable(CONCURRENT_KERNEL) failed: %s (%d); no "
                 "kernel timings from this process",
                 cuptiResultName(result), result);
    } else {
      PLOG_DEBUG(kLogComponent, "Enabled CONCURRENT_KERNEL activity");
    }
    kernelActivityEnabled = result == CUPTI_SUCCESS;
    kernel_stats::setActivityEnabled(kernelActivityEnabled);
    if (kernelActivityEnabled)
      setFlushPeriod();

    // The release thread attaches CUPTI again, so the attach cycle needs
    // agent control; PC sampling the environment asks for needs CUPTI
    // attached.
    if (parcagpu::agentCtlReady() && !pcSampling.envSampling)
      startAttachCycle();
    parcagpu::agentCtlStart(applyAgentConfig, releaseTick);

    logStartup();
    return true;
  }

  void cleanup() {
    if (!initialized.exchange(false)) {
      return; // Already cleaned up
    }
    // A fork() child inherits this handler but not CUPTI's threads: a flush
    // there waits forever for CUPTI's worker. CUPTI can't run in the child,
    // and the parent still owns the session, so there is nothing to clean up.
    if (getpid() != initPid)
      return;

    PLOG_DEBUG(kLogComponent, "Cleanup started");

    parcagpu::agentCtlShutdown();
    // Detached by the attach cycle, there is nothing to disable or flush,
    // and a CUPTI call would attach CUPTI again.
    const bool detached = cuptiDetached.load(std::memory_order_acquire);

    // PC sampling data is drained in finalize() during CONTEXT_DESTROY_STARTING
    // when the CUDA context is still valid. By the time cleanup() runs, the
    // context may already be dead, so we don't drain here.

    // Disable all callbacks
    if (subscriber && !detached) {
      proton::setLaunchCallbacks(subscriber, /*enable=*/false);
      if (pcSamplingEnabled)
        proton::cupti::enableDomain<false>(0, subscriber,
                                           CUPTI_CB_DOMAIN_DRIVER_API);
      // Mirror the graph-launch callbacks enabled in init().
      proton::cupti::enableCallback<false>(
          0, subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
          CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch);
      proton::cupti::enableCallback<false>(
          0, subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
          CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz);
      // Mirror the blocking callbacks enabled by syncBlockingCallbacks().
      if (blockingCallbacksOn.load(std::memory_order_acquire)) {
        for (const auto &cb : kBlockingCallbacks)
          proton::cupti::enableCallback<false>(0, subscriber, cb.domain,
                                               cb.cbid);
      }
      if (pcSamplingEnabled) {
        proton::setResourceCallbacks(subscriber, /*enable=*/false);
        proton::cupti::enableCallback<false>(
            0, subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
            CUPTI_DRIVER_TRACE_CBID_cuModuleLoad);
      } else {
        proton::cupti::enableCallback<false>(
            0, subscriber, CUPTI_CB_DOMAIN_RESOURCE,
            CUPTI_CBID_RESOURCE_CONTEXT_CREATED);
      }
    }
    // Flush this thread's pending NVTX batch; other live threads drain
    // via the pthread_key destructor on their own exit.
    parcagpu::nvtx::flushCurrentThread();

    // Cleanup runs from atexit and may also reach us via a libcupti callback
    // whose caller wasn't built with C++ EH; throwing from here aborts the
    // process. Use <false> + log on the cleanup-path calls.
    if (detached) {
    } else if (auto r = proton::cupti::activityFlushAll<false>(
                   CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
               r != CUPTI_SUCCESS) {
      PLOG_DEBUG(kLogComponent, "activityFlushAll failed: %d", r);
    }
    // The forced flush ran completeBuffer for the last records; report them.
    kernel_stats::maybeEmit(/*force=*/true);

    if (detached) {
    } else if (auto r = proton::cupti::activityDisable<false>(
                   CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
               r != CUPTI_SUCCESS) {
      PLOG_DEBUG(kLogComponent, "activityDisable failed: %d", r);
    }

    // Detached, only the resource-only subscription of the detached period
    // can exist (subscribeResources).
    if (subscriber && detached) {
      proton::setResourceCallbacks(subscriber, /*enable=*/false);
      proton::cupti::enableCallback<false>(
          0, subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
          CUPTI_DRIVER_TRACE_CBID_cuModuleLoad);
    }
    if (subscriber) {
      if (auto r = proton::cupti::unsubscribe<false>(subscriber);
          r != CUPTI_SUCCESS) {
        PLOG_DEBUG(kLogComponent, "unsubscribe failed: %d", r);
      }
      subscriber = nullptr;
    }

    PLOG_DEBUG(kLogComponent, "Cleanup completed");
  }

private:
  std::atomic<bool> initialized{false};
  pid_t initPid = 0; // the process that set CUPTI up; see cleanup()
  bool pcSamplingEnabled = false;
  bool kernelActivityEnabled = false; // CONCURRENT_KERNEL activity

  // Enables parcagpu's callbacks on a new subscription: at initialization,
  // and each time the attach cycle attaches CUPTI again.
  void enableCallbacks() {
    // Driver API launch callbacks only. A runtime launch makes a driver
    // launch with the same correlation ID, so the driver callbacks see every
    // launch; runtime launch callbacks as well would double the callbacks,
    // and CUPTI's cost, on each one.
    proton::setLaunchCallbacks(subscriber, /*enable=*/true);
    // Every driver API call, for the gate (see initialize()).
    if (pcSamplingEnabled)
      proton::cupti::enableDomain<true>(1, subscriber,
                                        CUPTI_CB_DOMAIN_DRIVER_API);

    // Driver-API graph launches (cuGraphLaunch/_ptsz); not covered by
    // setLaunch/ setRuntimeCallbacks. Only these two cbids -- not
    // setGraphCallbacks(), which also subscribes capture cbids that emit
    // uncorrelated events.
    proton::cupti::enableCallback<true>(1, subscriber,
                                        CUPTI_CB_DOMAIN_DRIVER_API,
                                        CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch);
    proton::cupti::enableCallback<true>(
        1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API,
        CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz);

    // Blocking-class callbacks for the cuda_blocking_call probe, once the
    // agent turns them on (never without an agent).
    syncBlockingCallbacks();

    // Context creation always: it drives the device_info probe and feeds
    // the device table reported to the agent. The remaining resource
    // callbacks only feed PC sampling.
    if (pcSamplingEnabled) {
      proton::setResourceCallbacks(subscriber, /*enable=*/true);
      proton::cupti::enableCallback<true>(1, subscriber,
                                          CUPTI_CB_DOMAIN_DRIVER_API,
                                          CUPTI_DRIVER_TRACE_CBID_cuModuleLoad);
    } else {
      proton::cupti::enableCallback<false>(1, subscriber,
                                           CUPTI_CB_DOMAIN_RESOURCE,
                                           CUPTI_CBID_RESOURCE_CONTEXT_CREATED);
      // Stream captures, which the attach cycle never detaches during (with
      // PC sampling, the driver domain as a whole covers them). A capture
      // begun while detached goes unseen; captures are short next to the
      // attached period, at the end of which the detach comes.
      for (CUpti_CallbackId cbid :
           {CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture,
            CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_ptsz,
            CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2,
            CUPTI_DRIVER_TRACE_CBID_cuStreamBeginCapture_v2_ptsz,
            CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture,
            CUPTI_DRIVER_TRACE_CBID_cuStreamEndCapture_ptsz})
        proton::cupti::enableCallback<false>(1, subscriber,
                                             CUPTI_CB_DOMAIN_DRIVER_API, cbid);
    }
  }

  // The attach cycle (attach_cycle.h). Detached, CUPTI is unsubscribed and
  // finalized; the release thread subscribes it again (resubscribe).
  AttachCycle attachCycle;
  std::atomic<bool> cuptiDetached{false};
  uint64_t detachedAtNs = 0;
  // Callbacks that began before the detach have returned well before this.
  static constexpr uint64_t kReattachSettleNs = 100'000'000ULL;
  // The attached period is over: the next launch EXIT detaches.
  std::atomic<bool> cycleDetachDue{false};
  // Attach again now, before the detached period is over.
  std::atomic<bool> attachRequested{false};
  // Contexts seen at launches while the attach cycle runs, for
  // noteLaunchContexts.
  std::mutex launchContextsMutex;
  std::vector<CUcontext> newLaunchContexts;    // under launchContextsMutex
  std::unordered_set<CUcontext> knownContexts; // release thread only

  static AttachCycle::Launches cycleLaunches() {
    const auto l = parcagpu::launch_counts::snapshot();
    return {l.eager, l.graph};
  }

  void startAttachCycle() {
    attachCycle.init(g_attachMs * 1'000'000ULL, g_detachMs * 1'000'000ULL,
                     nowNs(), cycleLaunches());
    g_attachCycling.store(attachCycle.enabled(), std::memory_order_release);
  }

  // Blocking calls and the agent's PARCAGPU_FEATURE_ALL_KERNELS need every
  // call, so CUPTI stays attached while either is on.
  bool needsEveryCall() const {
    return blockingCallsOn() ||
           parcagpu::agentCtlFeature(PARCAGPU_FEATURE_ALL_KERNELS, false);
  }

  // PC sampling may run: the environment asks for it, or the agent has
  // granted a device. Then CUPTI stays attached for good: PC sampling set up
  // on a context doesn't outlive a detach, and modules loaded while detached
  // are unknown to it.
  std::atomic<bool> pcGranted{false};
  bool pcMayRun() {
    if (!pcSamplingEnabled)
      return false;
    if (pcSampling.envSampling || pcGranted.load(std::memory_order_acquire))
      return true;
    const AgentConfig cfg = agentCtlConfig();
    if (!cfg.active || cfg.devices == 0)
      return false;
    pcGranted.store(true, std::memory_order_release);
    return true;
  }

  bool mayCycle() {
    return g_attachCycling.load(std::memory_order_acquire) && !pcMayRun() &&
           !needsEveryCall();
  }

  // On the release thread, every tick.
  static void releaseTick() {
    auto &p = instance();
    if (!g_attachCycling.load(std::memory_order_acquire))
      return;
    p.noteLaunchContexts();
    const uint64_t now = nowNs();
    if (p.cuptiDetached.load(std::memory_order_acquire)) {
      if (p.attachCycle.attachDue(now) ||
          p.attachRequested.load(std::memory_order_acquire))
        p.resubscribe();
      else if (!p.subscriber && p.pcSamplingEnabled)
        p.subscribeResources();
      return;
    }
    if (p.mayCycle() && p.attachCycle.detachDue(now))
      p.cycleDetachDue.store(true, std::memory_order_release);
  }

  // On the launching thread, at a launch EXIT, once the attached period is
  // over: detaches CUPTI. Only cuptiFinalize ends what CUPTI costs every
  // launch; unsubscribing or disabling callbacks and activity leaves most
  // of it. cuptiFinalize may be called from a callback.
  void cycleDetach() {
    if (cuptiDetached.load(std::memory_order_acquire) || !subscriber ||
        !mayCycle())
      return;
    // Kernel records still in CUPTI's buffers; the detach drops them.
    if (auto r = proton::cupti::activityFlushAll<false>(
            CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
        r != CUPTI_SUCCESS)
      PLOG_DEBUG(kLogComponent, "activityFlushAll failed: %d", r);
    auto r = proton::cupti::unsubscribe<false>(subscriber);
    if (r != CUPTI_SUCCESS) {
      PLOG_WARN(r, kLogComponent, "cuptiUnsubscribe failed: %s (%d)",
                cuptiResultName(r), r);
      g_attachCycling.store(false, std::memory_order_release);
      return;
    }
    subscriber = nullptr;
    // The subscription's callbacks go with it.
    blockingCallbacksOn.store(false, std::memory_order_release);
    detachedAtNs = nowNs();
    resourceSubscribeFailed = false;
    attachCycle.onDetached(detachedAtNs, cycleLaunches());
    cuptiDetached.store(true, std::memory_order_release);
    r = proton::cupti::finalize<false>();
    if (r != CUPTI_SUCCESS)
      PLOG_WARN(r, kLogComponent, "cuptiFinalize failed: %s (%d)",
                cuptiResultName(r), r);
    PLOG_DEBUG(kLogComponent, "CUPTI detached");
  }

  // Subscribing while a callback from before the detach is still running
  // crashes CUPTI when that callback returns.
  bool settled() const {
    return g_callbacksInFlight.load(std::memory_order_acquire) == 0 &&
           nowNs() - detachedAtNs >= kReattachSettleNs;
  }

  // On the release thread, once settled after a detach, with PC sampling
  // possible: subscribes to the resource callbacks alone for the detached
  // period. CUPTI reports a module loaded while no subscriber exists to no
  // later subscriber, so without this PC sampling would never see the cubins
  // of modules loaded while detached. Resource callbacks fire only when a
  // context or module comes or goes, and this subscription doesn't bring
  // back what launch callbacks and kernel activity cost every launch.
  bool resourceSubscribeFailed = false;
  void subscribeResources() {
    if (resourceSubscribeFailed || !settled())
      return;
    auto r =
        proton::cupti::subscribe<false>(&subscriber, callbackHandler, nullptr);
    if (r != CUPTI_SUCCESS) {
      subscriber = nullptr;
      PLOG_WARN(r, kLogComponent,
                "cuptiSubscribe for module loads while detached failed: %s "
                "(%d)",
                cuptiResultName(r), r);
      // Don't retry every tick; the next attach subscribes in full.
      resourceSubscribeFailed = true;
      return;
    }
    try {
      proton::setResourceCallbacks(subscriber, /*enable=*/true);
      proton::cupti::enableCallback<true>(1, subscriber,
                                          CUPTI_CB_DOMAIN_DRIVER_API,
                                          CUPTI_DRIVER_TRACE_CBID_cuModuleLoad);
    } catch (const std::exception &e) {
      PLOG_WARN(0, kLogComponent, "enabling resource callbacks: %s", e.what());
    }
    PLOG_DEBUG(kLogComponent, "CUPTI subscribed to resource callbacks");
  }

  // On the release thread: subscribes again, or extends the resource-only
  // subscription of the detached period, and restores what the detach
  // dropped.
  void resubscribe() {
    const bool haveSubscriber = subscriber != nullptr;
    if (!haveSubscriber && !settled())
      return;
    // Driver calls in flight at the detach never get their EXIT callback.
    if (pcSamplingEnabled)
      parcagpu::gate::reset();
    // Correlation IDs start again from 1, and the records of the launches
    // still pending at the detach never arrive.
    g_correlationFilter.clear();
    g_graphCorrelationMap.clear();
    const auto unseen = attachCycle.onAttached(nowNs(), cycleLaunches());
    parcagpu::launch_counts::addUnseen(unseen.eager + unseen.graph);
    attachRequested.store(false, std::memory_order_release);
    auto r = haveSubscriber ? CUPTI_SUCCESS
                            : proton::cupti::subscribe<false>(
                                  &subscriber, callbackHandler, nullptr);
    if (r != CUPTI_SUCCESS) {
      subscriber = nullptr;
      g_attachCycling.store(false, std::memory_order_release);
      PLOG_ERROR(r, kLogComponent,
                 "parcagpu inactive: cuptiSubscribe after detaching CUPTI "
                 "failed: %s (%d)",
                 cuptiResultName(r), r);
      return;
    }
    cuptiDetached.store(false, std::memory_order_release);
    try {
      enableCallbacks();
      if (kernelActivityEnabled) {
        r = proton::cupti::activityRegisterCallbacks<false>(allocBuffer,
                                                            completeBuffer);
        if (r != CUPTI_SUCCESS)
          PLOG_WARN(r, kLogComponent,
                    "cuptiActivityRegisterCallbacks failed: %s (%d)",
                    cuptiResultName(r), r);
        proton::cupti::activityEnable<false>(
            CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
        setFlushPeriod();
      }
    } catch (const std::exception &e) {
      PLOG_ERROR(0, kLogComponent, "attaching CUPTI again: %s", e.what());
    }
    PLOG_DEBUG(kLogComponent, "CUPTI attached again after %lu ms",
               (unsigned long)((nowNs() - detachedAtNs) / 1000000));
  }

  // At a launch ENTER while the attach cycle runs: a context this thread
  // didn't launch on last. CONTEXT_CREATED isn't seen while detached, so the
  // release thread notes the context (noteLaunchContexts).
  void onLaunchContext(CUcontext ctx) {
    t_lastLaunchContext = ctx;
    std::lock_guard<std::mutex> lock(launchContextsMutex);
    newLaunchContexts.push_back(ctx);
  }

  // On the release thread: a context first seen at a launch gets what
  // CONTEXT_CREATED would have given it (a destroyed one fails quietly).
  void noteLaunchContexts() {
    std::vector<CUcontext> ctxs;
    {
      std::lock_guard<std::mutex> lock(launchContextsMutex);
      ctxs.swap(newLaunchContexts);
    }
    for (CUcontext ctx : ctxs) {
      if (!knownContexts.insert(ctx).second)
        continue;
      device_info::onContextCreated(ctx);
      parcagpu::agentCtlAddContext(ctx);
    }
  }

  // One record saying what parcagpu does in this process, so an agent log
  // shows it for every process it attaches to (replayed on attach).
  void logStartup() {
    int driver = 0;
    uint32_t cupti = 0;
    proton::cuda::driverGetVersion<false>(&driver);
    proton::cupti::getVersion<false>(&cupti);
    char attached[64] = "always";
    if (g_attachCycling.load(std::memory_order_acquire))
      snprintf(attached, sizeof(attached), "%lu ms every %lu ms",
               (unsigned long)g_attachMs,
               (unsigned long)(g_attachMs + g_detachMs));
    PLOG_INFO(kLogComponent,
              "parcagpu %s active: CUDA driver %d.%d.%d, CUPTI v%u (headers "
              "API %d), kernel activity %s, CUPTI attached %s, PC sampling "
              "%s, launch rate limit %.1f/s, graph %.1f/s per thread, agent "
              "control %s",
              parcagpu::buildVersion(), driver / 1000, (driver % 1000) / 10,
              driver % 10, cupti, CUPTI_API_VERSION,
              kernelActivityEnabled ? "on" : "off", attached,
              !pcSamplingEnabled       ? "off"
              : pcSampling.envSampling ? "on (environment)"
                                       : "available to the agent",
              g_eagerRateLimit.load(std::memory_order_relaxed),
              g_graphRateLimit.load(std::memory_order_relaxed),
              parcagpu::agentCtlReady() ? "ready" : "unavailable");
  }
  // The blocking-class callbacks are enabled. Once on they stay on: under PC
  // sampling the driver domain is enabled as a whole for the gate, and
  // disabling one of its cbids would take that call out of the gate. While
  // blocking calls are off, their callbacks return at once.
  std::atomic<bool> blockingCallbacksOn{false};

  // Whether cuda_blocking_call is on: only while the agent sets
  // PARCAGPU_FEATURE_BLOCKING_CALLS. Opt-in because CUPTI has no probe-attach
  // hook, so its callbacks would cost every blocking call (query polling
  // included) even with no consumer.
  bool blockingCallsOn() const {
    return parcagpu::agentCtlFeature(PARCAGPU_FEATURE_BLOCKING_CALLS, false);
  }

  // Enables the blocking-class callbacks the first time blocking calls are
  // on. <false>: an older CUPTI rejecting one cbid must not fail injection.
  static void syncBlockingCallbacks() {
    auto &p = instance();
    if (p.blockingCallbacksOn.load(std::memory_order_acquire) ||
        !p.blockingCallsOn())
      return;
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (p.blockingCallbacksOn.load(std::memory_order_relaxed))
      return;
    for (const auto &cb : kBlockingCallbacks) {
      if (auto r = proton::cupti::enableCallback<false>(1, p.subscriber,
                                                        cb.domain, cb.cbid);
          r != CUPTI_SUCCESS) {
        PLOG_WARN(r, kLogComponent,
                  "blocking calls: cuptiEnableCallback(domain=%d, cbid=%u) "
                  "failed: %s (%d)",
                  cb.domain, cb.cbid, cuptiResultName(r), r);
      }
    }
    p.blockingCallbacksOn.store(true, std::memory_order_release);
    PLOG_DEBUG(kLogComponent, "Blocking-call callbacks enabled");
  }
  CUpti_SubscriberHandle subscriber = nullptr;

  // PC sampling state — owned by this profiler, destroyed with it.
  parcagpu::PCSampling pcSampling;

  // Outstanding event counter for flushing
  size_t outstandingEvents = 0;

  // False (retried) while a stream capture is in progress.
  static bool applyAgentConfig(const std::function<void()> &commit) {
    auto &p = CuptiProfiler::instance();
    // Detached by the attach cycle, so PC sampling is set up on no context:
    // done, unless the agent grants a device or wants blocking calls or
    // every kernel, which need CUPTI attached again now.
    if (p.cuptiDetached.load(std::memory_order_acquire)) {
      commit();
      if (p.pcMayRun() || p.needsEveryCall()) {
        p.attachRequested.store(true, std::memory_order_release);
        return false;
      }
      return true;
    }
    bool done;
    {
      PCTransition transition;
      done = CuptiProfiler::instance().pcSampling.applyAgentConfig(commit);
    }
    if (done)
      syncBlockingCallbacks();
    return done;
  }

  static constexpr uint32_t kFlushPeriodMs = 1000;

  // Have CUPTI's worker hand back partly filled activity buffers every
  // second for as long as kernel activity is on, whatever the agent sets.
  // kernel_stats (and kernel_executed) stay current on workloads that launch
  // too few kernels to fill a buffer, and CUDA graph launches stay fast:
  // with CUPTI's default period of 0, each graph launch gets slower the
  // longer the process runs (tens of ms per launch within minutes, worse on
  // a context that had PC sampling enabled). Best effort: Dispatch throws if
  // this libcupti lacks the symbol.
  static void setFlushPeriod() {
    try {
      if (auto r = proton::cupti::activityFlushPeriod<false>(kFlushPeriodMs);
          r != CUPTI_SUCCESS) {
        PLOG_WARN(r, kLogComponent,
                  "cuptiActivityFlushPeriod(%u) failed: %s (%d)",
                  kFlushPeriodMs, cuptiResultName(r), r);
        return;
      }
      PLOG_DEBUG(kLogComponent, "activityFlushPeriod(%u)", kFlushPeriodMs);
    } catch (const std::exception &e) {
      PLOG_DEBUG(kLogComponent, "activityFlushPeriod unavailable: %s",
                 e.what());
    }
  }

  // A stream capture is beginning on this thread (its BeginCapture ENTER,
  // not yet in the gate): count it, wait for PC sampling state changes in
  // progress, then close the open windows, regardless of the gate's backoff.
  // No new one opens until the capture ends.
  static void beforeCapture() {
    g_streamCaptures.fetch_add(1);
    auto &profiler = instance();
    if (!profiler.pcSamplingEnabled)
      return;
    const uint64_t start = nowNs();
    while (g_pcTransitions.load() > 0 && nowNs() - start < kCaptureWaitNs) {
      struct timespec ts = {0, 1'000'000};
      nanosleep(&ts, nullptr);
    }
    InternalScope internal;
    try {
      for (CUcontext ctx : profiler.pcSampling.samplingContextsNow()) {
        bool pushed = parcagpu::agentCtlPushContext(ctx);
        profiler.pcSampling.stop(ctx, parcagpu::gate::kCloseTimeoutNs,
                                 /*backoff=*/false);
        if (pushed)
          parcagpu::agentCtlPopContext();
      }
    } catch (...) {
    }
  }

  // The gate's overdue handler: a thread waiting at the gate closes a window
  // whose owner went quiet (pc_gate.h). It's at its call's ENTER, holding
  // none of our locks; the context needn't be its current one.
  static bool closeOverdueWindow(CUcontext ctx) {
    InternalScope internal;
    try {
      bool pushed = parcagpu::agentCtlPushContext(ctx);
      bool stopped = CuptiProfiler::instance().pcSampling.stop(
          ctx, parcagpu::gate::kOverdueCloseTimeoutNs, /*backoff=*/false);
      if (pushed)
        parcagpu::agentCtlPopContext();
      return stopped;
    } catch (...) {
      return false;
    }
  }

  // How long a PC sampling window stays open: the agent's length if it set
  // one. Dice rolls stay kPCSamplingIntervalNs apart.
  static uint64_t pcWindowNs(const AgentConfig &cfg) {
    return cfg.active && cfg.windowMs ? cfg.windowMs * 1'000'000ULL
                                      : kPCSamplingIntervalNs;
  }

  // Buffer management - using Proton's pattern (static methods)
  // A kernel activity is around 224 bytes so a 128kb buffer
  // will hold ~500 activities, we want to flush regularly since
  // we are a continuous profiler so we don't need a huge buffer
  // like most CUPTI profilers.  Also a small size avoids malloc
  // just going to mmap every time so the allocator should cache
  // and re-use these for us.
  static constexpr size_t AlignSize = 8;
  static constexpr size_t BufferSize = 128 * 1024;

  static void allocBuffer(uint8_t **buffer, size_t *bufferSize,
                          size_t *maxNumRecords) {
    if (!PARCAGPU_CUDA_CORRELATION_ENABLED()) {
      *buffer = nullptr;
      return;
    }
    *buffer = static_cast<uint8_t *>(aligned_alloc(AlignSize, BufferSize));
    if (*buffer == nullptr) {
      PLOG_ERROR(ENOMEM, kLogComponent,
                 "activity buffer allocation (%zu bytes) failed; kernel "
                 "records lost",
                 (size_t)BufferSize);
      return;
    }
    *bufferSize = BufferSize;
    *maxNumRecords = 0;
    PLOG_TRACE(kLogComponent,
               "[PARCAGPU:allocBuffer] Allocated buffer at %p size %zu",
               *buffer, *bufferSize);
  }

  // Runs on CUPTI's worker thread (or a flushing thread), from frames not
  // built with C++ EH: a throw out of here, such as bad_alloc from the
  // kernel_stats table, would terminate the process.
  static void completeBuffer(CUcontext ctx, uint32_t streamId, uint8_t *buffer,
                             size_t size, size_t validSize) {
    try {
      processBuffer(ctx, streamId, buffer, validSize);
    } catch (const std::exception &e) {
      PLOG_WARN(0, kLogComponent, "activity buffer: caught %s; rest skipped",
                e.what());
    } catch (...) {
      PLOG_WARN(0, kLogComponent,
                "activity buffer: caught an unknown exception; rest skipped");
    }
    std::free(buffer);
  }

  static void processBuffer(CUcontext ctx, uint32_t streamId, uint8_t *buffer,
                            size_t validSize) {
    CUpti_Activity *record = nullptr;
    int recordCount = 0;
    int filteredCount = 0;

    // Batch probe: collect pointers to activity records and pass them to
    // BPF/USDT every ACTIVITY_BATCH_SIZE records. Stack-allocated array
    // of pointers — no heap allocation, no copying, version-independent.
    const void *batchPtrs[ACTIVITY_BATCH_SIZE];
    uint32_t batchCount = 0;

    PLOG_TRACE(kLogComponent,
               "completeBuffer called: ctx=%p buffer=%p validSize=%zu", ctx,
               buffer, validSize);

    // Start a new buffer cycle for graph correlation tracking
    uint32_t cycle = g_bufferCycle.fetch_add(1);
    g_graphCorrelationMap.cycle_start(cycle);

    while (true) {
      CUptiResult result = proton::cupti::activityGetNextRecord<false>(
          buffer, validSize, &record);
      if (result == CUPTI_ERROR_MAX_LIMIT_REACHED) {
        break;
      } else if (result != CUPTI_SUCCESS) {
        PLOG_WARN(result, kLogComponent,
                  "reading activity record %d failed: %s (%d); rest of the "
                  "buffer skipped",
                  recordCount, cuptiResultName(result), result);
        break;
      }

      recordCount++;
      switch (record->kind) {
      case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL:
      case CUPTI_ACTIVITY_KIND_KERNEL: {
        auto *k = reinterpret_cast<CUpti_ActivityKernel5 *>(record);

        // Count every execution, sampled or not, before the filter below
        // drops the launches the rate limiter skipped.
        kernel_stats::record(k);

        // Check correlation filter - only emit probe if this kernel was sampled
        bool shouldEmit = false;
        if (k->graphId != 0) {
          // Graph kernel - check graph correlation map
          shouldEmit = g_graphCorrelationMap.check_and_mark_seen(
              k->correlationId, cycle);
        } else {
          // Regular kernel - check and remove from correlation filter
          shouldEmit = g_correlationFilter.check_and_remove(k->correlationId);
        }

        if (!shouldEmit) {
          filteredCount++;
          PLOG_TRACE(kLogComponent,
                     "Filtered kernel activity: correlationId=%u "
                     "graphId=%u (not in filter)",
                     k->correlationId, k->graphId);
          // Skip both KERNEL_EXECUTED and activity_batch push. Without this,
          // the eBPF activity_batch consumer would emit a kernel_event for
          // every rate-limited launch, producing orphan entries in
          // parca-agent's timesAwaitingTraces map (no cuda_correlation USDT was
          // emitted for these correlation IDs, so no trace will ever arrive to
          // match them).
          break;
        }

        PLOG_TRACE(kLogComponent,
                   "Kernel activity: graphId=%u graphNodeId=%lu "
                   "name=%s, correlationId=%u, deviceId=%u, "
                   "streamId=%u, start=%lu, end=%lu, duration=%lu ns",
                   k->graphId, k->graphNodeId, k->name, k->correlationId,
                   k->deviceId, k->streamId, k->start, k->end,
                   k->end - k->start);

        // Emit USDT probe for kernel execution
        PARCAGPU_KERNEL_EXECUTED(k->start, k->end, k->correlationId,
                                 k->deviceId, k->streamId, k->graphId,
                                 k->graphNodeId, k->name);

        // Collect pointer for batch probe — only for kernel records that
        // passed the correlation filter. eBPF's activity_batch handler only
        // emits kernel_events for KERNEL/CONCURRENT_KERNEL kinds anyway
        // (cuda.ebpf.c kind check), so excluding non-kernel kinds here saves
        // ringbuf bandwidth without losing any consumed data.
        batchPtrs[batchCount++] = record;
        if (batchCount >= ACTIVITY_BATCH_SIZE) {
          parcagpuActivityBatch(batchPtrs, batchCount);
          batchCount = 0;
        }
        break;
      }
      default:
        PLOG_TRACE(kLogComponent, "Activity record %d: kind=%d", recordCount,
                   record->kind);
        break;
      }
    }

    // Flush remaining batch
    if (batchCount > 0) {
      parcagpuActivityBatch(batchPtrs, batchCount);
    }

    // End cycle - cleanup completed graph entries
    g_graphCorrelationMap.cycle_end();

    kernel_stats::maybeEmit(/*force=*/false);

    PLOG_TRACE(kLogComponent,
               "Processed %d activity records (%d filtered) from "
               "buffer %p",
               recordCount, filteredCount, buffer);

    // Reset to 0 rather than decrement - one API callback can produce N
    // activities so decrementing by recordCount can cause underflow
    CuptiProfiler::instance().outstandingEvents = 0;

    reportDroppedRecords(ctx, streamId);
  }

  // CUPTI drops activity records when it has no buffer to put them in.
  // Best effort: Dispatch throws if this libcupti lacks the symbol.
  static void reportDroppedRecords(CUcontext ctx, uint32_t streamId) {
    static std::atomic<bool> unavailable{false};
    if (unavailable.load(std::memory_order_relaxed))
      return;
    size_t dropped = 0;
    try {
      if (proton::cupti::activityGetNumDroppedRecords<false>(
              ctx, streamId, &dropped) != CUPTI_SUCCESS)
        return;
    } catch (...) {
      unavailable.store(true, std::memory_order_relaxed);
      return;
    }
    if (dropped > 0)
      PLOG_WARN(0, kLogComponent,
                "CUPTI dropped %zu kernel activity records (ctx=%p stream=%u)",
                dropped, ctx, streamId);
  }

  // See housekeepingDue.
  static void housekeeping(CuptiProfiler &profiler) {
    if (profiler.pcSamplingEnabled)
      profiler.pcSampling.emitMetadata();
    device_info::emit();
    kernel_stats::logStateChange();
    log::poll();
  }

  static void callbackHandler(void *userdata, CUpti_CallbackDomain domain,
                              CUpti_CallbackId cbid, const void *cbdata_void) {
    // First, so that it is counted until everything below has returned.
    struct InFlight {
      InFlight() {
        g_callbacksInFlight.fetch_add(1, std::memory_order_acq_rel);
      }
      ~InFlight() {
        g_callbacksInFlight.fetch_sub(1, std::memory_order_acq_rel);
      }
    } inFlight;
    // libcupti invokes us from contexts whose callers weren't built with
    // C++ EH support, so any uncaught throw aborts the process. Treat the
    // whole body as untrusted and swallow exceptions at the boundary.
    // Every driver API call passes the gate: in at ENTER, out at the end
    // of its EXIT callback (whatever that does, it does still inside).
    struct GateExit {
      CUpti_CallbackId cbid;
      bool active;
      ~GateExit() {
        if (active)
          parcagpu::gate::exit(cbid);
      }
    } gateExit{cbid, false};
    if (domain == CUPTI_CB_DOMAIN_DRIVER_API) {
      const auto *cbdata = static_cast<const CUpti_CallbackData *>(cbdata_void);
      if (cbdata->callbackSite == CUPTI_API_ENTER) {
        if (isBeginCapture(cbid) && !InternalScope::active())
          CuptiProfiler::beforeCapture(); // before the gate counts it
        parcagpu::gate::enter(cbid, InternalScope::active());
      } else {
        gateExit.active = true;
        trackStreamCapture(cbid, cbdata);
      }
    }
    // A driver call parcagpu made itself, from this handler or the release
    // thread: nothing more to do, and the caller may hold our locks.
    if (InternalScope::active())
      return;
    InternalScope internal;
    try {
      auto &profiler = CuptiProfiler::instance();

      // Agent configuration changes are applied on the release thread only
      // (agentCtlStart): applying one can disable PC sampling, which waits
      // for the GPU, and an application thread must not wait for that, nor
      // for the thread applying it.

      if (domain == CUPTI_CB_DOMAIN_RESOURCE) {
        const CUpti_ResourceData *resData =
            static_cast<const CUpti_ResourceData *>(cbdata_void);
        if (cbid == CUPTI_CBID_RESOURCE_CONTEXT_CREATED) {
          device_info::onContextCreated(resData->context);
          parcagpu::agentCtlAddContext(resData->context);
        }

        // The rest is for PC sampling (only if enabled)
        if (!profiler.pcSamplingEnabled) {
          return;
        }

        switch (cbid) {
        case CUPTI_CBID_RESOURCE_MODULE_LOADED: {
          const CUpti_ModuleResourceData *modData =
              static_cast<const CUpti_ModuleResourceData *>(
                  resData->resourceDescriptor);
          if (modData && modData->pCubin && modData->cubinSize > 0) {
            PLOG_DEBUG(kLogComponent, "Module loaded: cubin=%p size=%zu",
                       modData->pCubin, modData->cubinSize);
            profiler.pcSampling.loadModule(modData->pCubin, modData->cubinSize,
                                           currentModuleLoadPath());
          }
          break;
        }
        case CUPTI_CBID_RESOURCE_MODULE_UNLOAD_STARTING: {
          const CUpti_ModuleResourceData *modData =
              static_cast<const CUpti_ModuleResourceData *>(
                  resData->resourceDescriptor);
          if (modData && modData->pCubin && modData->cubinSize > 0) {
            PLOG_DEBUG(kLogComponent, "Module unloading: cubin=%p size=%zu",
                       modData->pCubin, modData->cubinSize);
            profiler.pcSampling.unloadModule(modData->pCubin,
                                             modData->cubinSize);
          }
          break;
        }
        case CUPTI_CBID_RESOURCE_CONTEXT_CREATED: {
          CUcontext ctx = resData->context;
          PLOG_DEBUG(kLogComponent, "Context created: %p", ctx);
          // Not set up for PC sampling here: the first launch that may sample
          // in it does that (PCSampling::prepare), before the launch. Here
          // the driver holds its context lock, and cuptiPCSamplingEnable
          // dlopens libnvperf_host, which takes the dynamic loader's lock: a
          // thread inside dlopen whose constructor creates a context would
          // deadlock against it. Under agent control a context is set up
          // only once its device is granted, as on a GB10 the first process
          // to enable it owns the GPU's sampler.
          break;
        }
        case CUPTI_CBID_RESOURCE_CONTEXT_DESTROY_STARTING: {
          CUcontext ctx = resData->context;
          PLOG_DEBUG(kLogComponent, "Context destroying: %p", ctx);
          // Inside the driver, with the context no longer in use.
          parcagpu::gate::Bypass bypass;
          profiler.pcSampling.finalize(ctx);
          break;
        }
        default:
          break;
        }
      } else {
        // Handle both Runtime and Driver API callbacks
        const CUpti_CallbackData *cbdata =
            static_cast<const CUpti_CallbackData *>(cbdata_void);
        if (domain == CUPTI_CB_DOMAIN_DRIVER_API &&
            cbid == CUPTI_DRIVER_TRACE_CBID_cuModuleLoad) {
          if (cbdata->callbackSite == CUPTI_API_ENTER) {
            const auto *params = static_cast<const cuModuleLoad_params *>(
                cbdata->functionParams);
            char *path = params && params->fname
                             ? realpath(params->fname, nullptr)
                             : nullptr;
            if (moduleLoadDepth < kMaxModuleLoadDepth)
              moduleLoadPaths[moduleLoadDepth] = path;
            else
              free(path);
            moduleLoadDepth++;
          } else if (moduleLoadDepth > 0) {
            moduleLoadDepth--;
            if (moduleLoadDepth < kMaxModuleLoadDepth) {
              free(moduleLoadPaths[moduleLoadDepth]);
              moduleLoadPaths[moduleLoadDepth] = nullptr;
            }
          }
          return;
        }
        uint32_t correlationId = cbdata->correlationId;

        // PC sampling windows are aligned to kernel-launch boundaries:
        // start on a launch ENTER, stop on a launch EXIT. The decision to
        // open a window is still time + probability gated; the launch CBIDs
        // just determine when the boundaries fire.
        const bool isKernelLaunchCb =
            domain == CUPTI_CB_DOMAIN_DRIVER_API && proton::isLaunch(cbid);
        // Blocking-class calls (cuda_blocking_call probe) never take the launch
        // correlation / rate-limiter path below.
        // A blocking-class callback while blocking calls are off does nothing
        // more than the gate's.
        const bool blockingCb = isBlockingCb(domain, cbid);
        const bool isBlocking = blockingCb && profiler.blockingCallsOn();
        // Other calls are subscribed for the gate only (and drains).
        const bool gateOnlyCb = !isKernelLaunchCb && !isBlocking;

        // ENTER: open a sampling window on launch boundary if interval+prob
        // hits.
        if (cbdata->callbackSite == CUPTI_API_ENTER) {
          if (gateOnlyCb)
            return;
          // Blocking calls keep their own nesting state so they don't overwrite
          // the launch correlation ID that NVTX events read.
          if (isBlocking)
            blockingEnter(domain, correlationId);
          else
            launchCorrelationId = correlationId;

          if (isKernelLaunchCb && !isBlocking) {
            parcagpu::launch_counts::noteLaunch(
                cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch ||
                cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz);
            if (cbdata->context != t_lastLaunchContext &&
                g_attachCycling.load(std::memory_order_relaxed))
              profiler.onLaunchContext(cbdata->context);
          }

          if (profiler.pcSamplingEnabled) {
            // Sample if the agent's configuration grants this context's
            // device, or with no agent configuration if the environment asks.
            const AgentConfig cfg = agentCtlConfig();
            if (isKernelLaunchCb &&
                (cfg.active || profiler.pcSampling.envSampling) &&
                g_streamCaptures.load(std::memory_order_relaxed) == 0) {
              auto &st = g_pcSamplingState;
              // A 30 ms interval: the coarse clock's tick is close enough.
              uint64_t now = coarseNowNs();

              if ((now - st.lastCheckNs >= kPCSamplingIntervalNs) &&
                  agentCtlAllows(cbdata->context,
                                 profiler.pcSampling.envSampling)) {
                st.lastCheckNs = now;
                PCTransition transition;
                if (!PCTransition::captureFree())
                  return;
                // First set the context up, bring it to the agent's factor and
                // hardware buffer size, or re-arm it after a failure (skipped
                // while it samples). The context is current here.
                profiler.pcSampling.prepare(cbdata->context,
                                            cfg.active ? cfg.factor : 0,
                                            cfg.active ? cfg.hwBufferMB : 0,
                                            agentCtlGeneration(), cfg.active);
                // Under the agent, its window and gap set the duty cycle (per
                // context, in start()); else the dice roll, steered by the
                // rate controller.
                bool open = cfg.active ||
                            threadRandom(st) < g_pcController.probability.load(
                                                   std::memory_order_relaxed);
                // start() is false if this context is already sampling or
                // can't sample.
                if (open)
                  profiler.pcSampling.start(
                      cbdata->context,
                      cfg.active ? cfg.gapMs * 1'000'000ULL : 0,
                      pcWindowNs(cfg));
              }
            }
          }
          if (housekeepingDue())
            housekeeping(profiler);
          return;
        }

        // Process on EXIT to avoid adding latency to GPU launch
        if (cbdata->callbackSite != CUPTI_API_EXIT) {
          return;
        }

        // The attach cycle's attached period is over: detach CUPTI here,
        // inside a launch callback, where cuptiFinalize may be called. Not
        // during a stream capture: CUPTI's calls would invalidate it.
        if (isKernelLaunchCb &&
            profiler.cycleDetachDue.load(std::memory_order_relaxed) &&
            g_streamCaptures.load(std::memory_order_relaxed) == 0 &&
            profiler.cycleDetachDue.exchange(false,
                                             std::memory_order_acq_rel)) {
          profiler.cycleDetach();
          return;
        }

        // Take the blocking-call end time before the PC-sampling drain below.
        const uint64_t blockingEndNs =
            isBlocking && blockingTimed() ? nowNs() : 0;

        // EXIT: while this callback's context has a window open, drain
        // CUPTI's host staging buffer on every CUDA API EXIT — not just launch
        // EXITs. Empty drains are cheap (single API call returning 0 PCs) and
        // missed drains lose samples (CUPTI_ERROR_OUT_OF_MEMORY when staging
        // fills). Window close is still kernel-launch aligned: only check
        // elapsed-time on a launch EXIT, so the window starts and ends at
        // kernel boundaries. Any thread does this, not just the one that
        // opened the window; while the gate holds the others back, one
        // waiting for an overdue window closes it (closeOverdueWindow).
        if (profiler.pcSamplingEnabled) {
          CUcontext ctx = cbdata->context;
          if (ctx && profiler.pcSampling.isSampling(ctx)) {
            const AgentConfig cfg = agentCtlConfig();
            if (isKernelLaunchCb &&
                profiler.pcSampling.windowDue(ctx, pcWindowNs(cfg))) {
              if (profiler.pcSampling.stop(ctx) && !cfg.active)
                controllerMaybeUpdate();
            } else {
              profiler.pcSampling.collectData(ctx);
            }
          }
        }
        if (gateOnlyCb)
          return;
        if (housekeepingDue())
          housekeeping(profiler);

        if (isBlocking) {
          blockingExit(domain, cbid, correlationId, cbdata->context,
                       blockingEndNs);
          return;
        }

        // Skip correlation/rate-limiter work when no profiler is attached.
        if (!PARCAGPU_CUDA_CORRELATION_ENABLED())
          return;

        const char *name = callbackName(domain, cbid, cbdata, nullptr);
        // A driver launch: negative cbid.
        const int signedCbid = -(int)cbid;
        PLOG_TRACE(kLogComponent,
                   "Driver API callback: cbid=%d, correlationId=%u, func=%s",
                   cbid, correlationId, name);

        // Graph launches are rate-limited via a separate bucket.
        const bool isGraphLaunch =
            cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch ||
            cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz;

        // Rate limit via per-class buckets (eager vs graph). Skip when this
        // launch's context is PC sampling, whichever thread opened the window:
        // every kernel needs its correlation callback to match PC samples to
        // CPU stacks on the agent side.
        if (!profiler.pcSampling.isSampling(cbdata->context)) {
          applyRateLimits();
          TokenBucket &limiter =
              isGraphLaunch ? graphCallbackLimiter : callbackLimiter;
          if (!limiter.tryAcquire()) {
            PLOG_TRACE(kLogComponent,
                       "Rate limited: skipping probe for "
                       "correlationId=%u (graph=%d)",
                       correlationId, isGraphLaunch);
            return;
          }
        }

        profiler.outstandingEvents++;
        // Emit the USDT probe with the negated driver cbid; every launch is
        // reported by its driver callback.
        PARCAGPU_CUDA_CORRELATION(correlationId, signedCbid, name);

        // Insert into correlation filter so we can match kernel activities
        // later
        if (isGraphLaunch) {
          g_graphCorrelationMap.insert(correlationId);
          PLOG_TRACE(kLogComponent, "Inserted correlationId=%u into graph map",
                     correlationId);
        } else {
          g_correlationFilter.insert(correlationId);
          PLOG_TRACE(kLogComponent,
                     "Inserted correlationId=%u into correlation filter",
                     correlationId);
        }

        // Flush if too many events pile up
        if (profiler.outstandingEvents > 3000) {
          PLOG_TRACE(kLogComponent, "Flushing: outstandingEvents=%zu",
                     profiler.outstandingEvents);
          if (auto r = proton::cupti::activityFlushAll<false>(0);
              r != CUPTI_SUCCESS) {
            PLOG_DEBUG(kLogComponent, "activityFlushAll failed: %d", r);
          }
          profiler.outstandingEvents = 0;
        }
      }
    } catch (const std::exception &e) {
      PLOG_ERROR(0, kLogComponent, "callback (domain %d, cbid %u) caught: %s",
                 (int)domain, (unsigned)cbid, e.what());
    } catch (...) {
      PLOG_ERROR(0, kLogComponent,
                 "callback (domain %d, cbid %u) caught an unknown exception",
                 (int)domain, (unsigned)cbid);
    }
  }
};

} // namespace parcagpu

// CUPTI initialization function required for CUDA_INJECTION64_PATH.
// Called from the CUDA driver, which wasn't built with C++ EH; a throw out
// of here would abort the host process. Catch everything at the boundary.
extern "C" int InitializeInjection(void) {
  PLOG_DEBUG(kLogComponent, "InitializeInjection called");
  try {
    auto &profiler = parcagpu::CuptiProfiler::instance();
    if (!profiler.initialize()) {
      parcagpu::log::startPoller(); // replay the failure to a late agent
      return 0; // Return 0 on failure, but don't break injection
    }
    atexit([]() {
      try {
        parcagpu::CuptiProfiler::instance().cleanup();
      } catch (const std::exception &e) {
        PLOG_ERROR(0, kLogComponent, "cleanup caught: %s", e.what());
      } catch (...) {
        PLOG_ERROR(0, kLogComponent, "cleanup caught an unknown exception");
      }
    });
    return 1;
  } catch (const std::exception &e) {
    PLOG_ERROR(0, kLogComponent,
               "parcagpu %s inactive: initialization caught: %s",
               parcagpu::buildVersion(), e.what());
    parcagpu::log::startPoller();
    return 0;
  } catch (...) {
    PLOG_ERROR(0, kLogComponent,
               "parcagpu %s inactive: initialization caught an unknown "
               "exception",
               parcagpu::buildVersion());
    parcagpu::log::startPoller();
    return 0;
  }
}
