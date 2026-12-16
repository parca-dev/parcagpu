// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef PC_SAMPLING_H_
#define PC_SAMPLING_H_

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "pc_gate.h"
#include "stall_reason_map.h"

#include <cuda.h>
#include <cupti.h>

#include "Driver/GPU/CuptiApi.h"
#include "Profiler/Cupti/CuptiPCSampling.h"
#include "Utility/Map.h"
#include "Utility/Set.h"

namespace parcagpu {

// Notify the PC rate controller of a batch of samples just drained from CUPTI.
extern void recordPCSamples(uint64_t n);

// Use Proton's CubinData directly
using proton::CubinData;

// ConfigureData for PARCAGPU (based on Proton's but standalone)
// We don't inherit to avoid linking Proton's profiler dependencies
struct ConfigureData {
  ConfigureData() = default;

  ~ConfigureData() {
    if (stallReasonNames) {
      for (size_t i = 0; i < numStallReasons; i++) {
        if (stallReasonNames[i])
          std::free(stallReasonNames[i]);
      }
      std::free(stallReasonNames);
    }
    if (stallReasonIndices)
      std::free(stallReasonIndices);
    if (pcSamplingData.pPcData) {
      for (size_t i = 0; i < numValidStallReasons; ++i) {
        std::free(pcSamplingData.pPcData[i].stallReason);
      }
      std::free(pcSamplingData.pPcData);
    }
  }

  // factor: sampling period (2^factor cycles); 0 = PARCAGPU_SAMPLING_FACTOR
  // or CUPTI's default. hwBufferMB: hardware buffer size, MB; 0 =
  // PARCAGPU_PC_HW_BUFFER_MB or CUPTI's default.
  void initialize(CUcontext context, uint32_t factor, uint32_t hwBufferMB);

  CUpti_PCSamplingConfigurationInfo configureStallReasons();
  CUpti_PCSamplingConfigurationInfo configureSamplingPeriod(uint32_t factor);
  CUpti_PCSamplingConfigurationInfo configureSamplingBuffer();
  CUpti_PCSamplingConfigurationInfo configureScratchBuffer();
  CUpti_PCSamplingConfigurationInfo configureHardwareBufferSize();
  CUpti_PCSamplingConfigurationInfo configureCollectionMode();
  CUpti_PCSamplingConfigurationInfo configureStartStopControl();

  // Buffer size constants (from Proton)
  static constexpr size_t HardwareBufferSize = 128 * 1024 * 1024;
  static constexpr size_t ScratchBufferSize = 16 * 1024 * 1024;
  static constexpr size_t DataBufferPCCount = 1024;

  CUcontext context{};
  uint32_t contextId;
  // Device this context is bound to for its lifetime (see cuCtxCreate /
  // cuCtxGetDevice). Resolved once in PCSampling::initialize() and reused
  // by every pc_sample_batch fired from this context.
  uint32_t device{};
  uint32_t requestedFactor{}; // the factor initialize() was given
  uint32_t numStallReasons{};
  uint32_t numValidStallReasons{};
  uint32_t hardwareBufferMB{}; // set up with (pcHardwareBufferMB); 0 = CUPTI's
  char **stallReasonNames{};
  uint32_t *stallReasonIndices{};
  std::map<size_t, size_t> stallReasonIndexToMetricIndex{};
  std::set<size_t> notIssuedStallReasonIndices{};
  CUpti_PCSamplingData pcSamplingData{}; // registered with CUPTI config
  CUpti_PCSamplingData outputData{};     // separate buffer for getData calls
  std::vector<CUpti_PCSamplingConfigurationInfo> configurationInfos;
};

// PC Sampling class (adapted from Proton's CuptiPCSampling)
// Owned by CuptiProfiler — not a standalone singleton, so lifetime
// is tied to the profiler and there are no static destruction order issues.
class PCSampling {
public:
  PCSampling() = default;
  ~PCSampling() = default;

  // True when PARCAGPU_PC_SAMPLING_RATE asks for PC sampling.
  static bool envRequested();

  // Check if PC sampling is supported (CUPTI >= 12.8.1). Off unless asked
  // for by PARCAGPU_PC_SAMPLING_RATE or possible through agent control.
  static bool isSupported(bool agentControl);

  // Whether contexts sample when the agent doesn't say (envRequested()).
  bool envSampling = false;

  // Enables and configures PC sampling on a new context (not started). factor
  // and hwBufferMB as for ConfigureData::initialize.
  void initialize(CUcontext context, uint32_t factor, uint32_t hwBufferMB);

  // Start PC sampling on `context` — its kernels become serialized until
  // stop(context). Contexts are independent: CUPTI supports one sampled
  // context per GPU, so a process driving several GPUs can sample them all
  // at once. Returns true only if this call started sampling; false if the
  // context is already sampling, not initialized, unavailable (another
  // process owns the GPU's sampler), not allowed (agent control), or CUPTI
  // refused. Under agent control, gapNs is the least time since the
  // context's last window ended. The calling thread owns the window for
  // windowNs (pc_gate.h): other threads' driver calls wait until it closes.
  // Thread-safe.
  bool start(CUcontext context, uint64_t gapNs, uint64_t windowNs);

  // Starts the thread start() waits on for a context to go idle. Called once
  // PC sampling is set up (at initialization or on the agent's first grant),
  // so that no thread is created inside a CUDA callback. Without it start()
  // waits for idle on the launching thread, with no bound.
  static void startIdleWaiter();

  // If set, state changes (start, prepare, applyAgentConfig) happen only
  // while it's true, checked with the gate closed: false during a stream
  // capture, which they'd invalidate.
  bool (*captureFree)() = nullptr;

  // CUPTI attributes PC samples only in modules it knows: those loaded
  // before it attached to the process, and those whose first launch since
  // then came while PC sampling was enabled on their context. It counts
  // samples in any other module as non-user samples and drops them. So under
  // agent control, where a context is set up only once granted, a process
  // that launched its kernels before that would report none of them.
  // If set, detaches CUPTI from the process (cuptiFinalize): it then learns
  // the loaded modules again, and a context set up right after, before any
  // of them launches again, samples them all. Called by prepare(), on the
  // launching thread with the gate closed, before setting up a context when
  // no context has PC sampling on and a module loaded where it was off;
  // true if CUPTI detached. The profiler attaches it again later, outside
  // any callback.
  bool (*reattachCupti)() = nullptr;

  // A module loaded into `context` (MODULE_LOADED).
  void noteModuleLoaded(CUcontext context);
  // `context` is being destroyed, with its modules.
  void forgetModules(CUcontext context);

  // Copies every loaded cubin parcagpu points at into its own memory: the
  // images MODULE_LOADED reports belong to CUPTI, which frees them when it
  // detaches (reattachCupti). Before a detach.
  void keepCubinCopies();

  // Whether a context has PC sampling enabled, which holds kernel activity
  // off (holdKernelActivity()).
  bool kernelActivityHeld();

  // Before sampling on `context` (current, on a launch) where it may sample:
  // enables and configures it if it isn't yet (under agent control, contexts
  // are set up only once granted), re-arms it if it was unavailable or failed
  // (once per configuration gen; only when `agent`, as a grant), and
  // re-configures it if `factor` or the hardware buffer size (hwBufferMB as
  // for ConfigureData::initialize) changed. Skipped while it samples.
  void prepare(CUcontext context, uint32_t factor, uint32_t hwBufferMB,
               uint64_t gen, bool agent);
  // Whether `context` went through PC sampling setup (successful or not).
  bool setUp(CUcontext context) {
    uint32_t contextId;
    return cachedContextId(context, &contextId);
  }

  // Applies an agent configuration change: commit() under the sampling lock,
  // then stops (and drains) every context it no longer allows, and disables
  // PC sampling on them. On a GB10 the GPU's sampler belongs to the first
  // process that enabled PC sampling, until it disables it: a process must
  // let go of it entirely for another to sample. False if that couldn't be
  // done yet (the gate didn't close): call again, commit() is idempotent.
  bool applyAgentConfig(const std::function<void()> &commit);
  // Only commits an agent configuration (under pcSamplingMutex, as
  // applyAgentConfig), so that no start it no longer allows can follow.
  void commitAgentConfig(const std::function<void()> &commit);
  // Stops what the agent no longer allows; returns those contexts.
  std::vector<CUcontext> stopDisallowedLocked();

  // Stop PC sampling on `context` and drain its data. Kernels resume
  // concurrent execution. No-op (false) unless start(context) succeeded
  // earlier. closeTimeoutNs and backoff are for the gate (pc_gate.h).
  bool stop(CUcontext context, uint64_t closeTimeoutNs = gate::kCloseTimeoutNs,
            bool backoff = true);

  // True when `context`'s window has been open for windowNs. A window
  // belongs to its context, not the thread that opened it: any thread's
  // launch can close it.
  bool windowDue(CUcontext context, uint64_t windowNs);

  // True while `context` is sampling. Cheap when nothing is sampling.
  bool isSampling(CUcontext context);
  // The contexts sampling now.
  std::vector<CUcontext> samplingContextsNow();

  // Emit stall reason map and replay cubin probes for late-attaching tracers.
  // Call periodically regardless of sampling state.
  void emitMetadata();

  void collectData(CUcontext context);
  // Stops, drains and disables PC sampling on `context`. False if the gate
  // didn't close; nothing was done then.
  bool finalize(CUcontext context);
  // At exit: stops, drains and disables PC sampling on every context set up
  // for it, with the gate closed and a bounded wait for each to go idle, so
  // that CUPTI no longer handles launches in libnvperf_host. False if that
  // was not done for all of them.
  bool shutdown();
  void loadModule(const char *cubin, size_t cubinSize,
                  const std::string &path = "");
  void unloadModule(const char *cubin, size_t cubinSize);

private:
  ConfigureData *getConfigureData(uint32_t contextId);
  CubinData *getCubinData(uint64_t cubinCrc);
  void processPCSamplingData(ConfigureData *configureData);

  proton::ThreadSafeMap<uint32_t, ConfigureData> contextIdToConfigureData;
  // CUPTI context ids, recorded by initialize(), for start() and prepare():
  // on a GB10 (driver 580), cuptiGetContextId from a launch callback that
  // isn't followed by a cuptiPCSamplingStart corrupts the heap when another
  // process on the GPU has PC sampling enabled. Those run on every launch
  // that may open a window, mostly without starting one.
  proton::ThreadSafeMap<CUcontext, uint32_t> contextIds;
  bool cachedContextId(CUcontext context, uint32_t *contextId);
  proton::ThreadSafeMap<size_t, std::pair<CubinData, size_t>>
      cubinCrcToCubinData;
  proton::ThreadSafeSet<uint32_t> contextInitialized;
  proton::ThreadSafeSet<uint32_t> contextFailed; // contexts where enable failed
  // Contexts whose CUPTI state is wedged (CUPTI_ERROR_OUT_OF_MEMORY from
  // GetData), reset by prepare() before their next window.
  proton::ThreadSafeSet<uint32_t> contextNeedsReset;

  // Initialized context IDs, for applyAgentConfig to iterate.
  // Protected by contextMutex.
  std::vector<uint32_t> initializedContextIds;
  // Contexts with PC sampling enabled. While any is, CONCURRENT_KERNEL
  // activity is off (see holdKernelActivity()).
  int kernelActivityHolds = 0;
  void holdKernelActivity();
  void releaseKernelActivity();

  // See reattachCupti. Contexts modules loaded into, under contextMutex.
  std::set<CUcontext> moduleContexts;
  // A module loaded into a context without PC sampling on since CUPTI last
  // attached: CUPTI won't attribute its samples if it launches before then.
  std::atomic<bool> modulesUnknown{false};
  // Detaches CUPTI before `context` is set up, if that makes CUPTI learn
  // modules it would otherwise not attribute. With the gate closed.
  void reattachIfModulesUnknown(CUcontext context);

  // Contexts currently sampling (between a successful start and its stop).
  // Protected by pcSamplingMutex; numSampling mirrors its size so the
  // per-callback isSampling() check skips the lock when nothing samples.
  std::set<CUcontext> samplingContexts;
  // When each context's last window ended, for start()'s gap, and when its
  // current one started. Protected by pcSamplingMutex.
  std::map<CUcontext, uint64_t> lastStopNs;
  std::map<CUcontext, uint64_t> windowStartNs;
  // Serializes draining a context (collectData, finalize) across threads:
  // any thread may drain a window, and the release thread may stop one.
  // Recursive: collectData's recovery calls finalize. Lock order:
  // drainMutex, contextMutex, pcSamplingMutex.
  std::recursive_mutex drainMutex;
  std::atomic<int> numSampling{0};
  // Contexts whose GPU sampler is owned by another process. CUPTI reports
  // success from enable/start there and fails only GetData/Stop with
  // CUPTI_ERROR_UNKNOWN; we stop and never restart those contexts.
  proton::ThreadSafeSet<uint32_t> contextUnavailable;
  // Contexts already warned that CUPTI attributes none of their samples
  // (collectData).
  proton::ThreadSafeSet<uint32_t> contextNonUserWarned;
  // Configuration gen each context was last re-armed for (prepare()).
  proton::ThreadSafeMap<uint32_t, uint64_t> contextRearmGen;
  std::mutex reconfigMutex{}; // one prepare() re-configures at a time
  std::mutex pcSamplingMutex{};
  // Never held across a CUPTI PC sampling call: module load callbacks take
  // it, possibly on a thread inside dlopen that holds the loader lock, and
  // the first cuptiPCSamplingEnable waits for that lock.
  std::mutex contextMutex{};

  // Contiguous stall reason map for USDT probe emission.
  StallReasonMap stallReasonMap;

  // Lightweight cubin metadata for replaying cubin_loaded probes to
  // late-attaching tracers. Protected by contextMutex.
  struct CubinRef {
    uint64_t crc;
    const char *data;
    size_t size;
    uint64_t lastEmittedNs; // monotonic; for emitMetadata staleness check
    std::string path;       // Optional original file, not a copy or disk cache.
    // CUPTI's copy of the cubin in each module loaded from it, freed when
    // that module unloads; data is the first.
    std::vector<const char *> copies;
  };
  std::vector<CubinRef> loadedCubins;
  // Cubin images kept by keepCubinCopies(), by CRC; loadedCubins and
  // cubinCrcToCubinData point into them. Protected by contextMutex.
  std::map<uint64_t, std::string> cubinCopies;

  // Per-device GPU configuration, replayed alongside cubins so the agent can
  // convert PC sample counts to nanoseconds (needs sampling factor, GPU clock).
  // Protected by contextMutex.
  struct GpuConfig {
    uint32_t dev;
    uint32_t samplingFactor;
    uint32_t clockKHz;
    uint32_t smCount;
    uint64_t lastEmittedNs;
  };
  std::vector<GpuConfig> loadedConfigs;

  // emitMetadata tracking: per-probe USDT semaphore count from the last
  // call. Re-emit fires when the current count exceeds this (a new
  // consumer joined, even if another was already attached). A periodic
  // refresh bounds staleness from ABA cycles that net the same count
  // between our reads.
  std::atomic<uint16_t> prevStallSem{0};
  std::atomic<uint16_t> prevCubinSem{0};
  std::atomic<uint16_t> prevCubinFileSem{0};
  std::atomic<uint16_t> prevConfigSem{0};
  std::atomic<uint64_t> lastRefreshNs{0};
};

// Fire the error USDT probe. Callable from any translation unit.
void fireError(int32_t code, const char *message, const char *component);

// Largest PC sampling hardware buffer accepted, MB (agent configuration and
// PARCAGPU_PC_HW_BUFFER_MB): 8x CUPTI's 512 MB default.
constexpr uint32_t kMaxPCHardwareBufferMB = 4096;

// The PC sampling hardware buffer size to set up a context with, MB: agentMB
// if not 0, else PARCAGPU_PC_HW_BUFFER_MB; 0 = leave CUPTI's default.
uint32_t pcHardwareBufferMB(uint32_t agentMB);

} // namespace parcagpu

#endif // PARCAGPU_PC_SAMPLING_H_
