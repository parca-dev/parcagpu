// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

#include "pc_sampling.h"
#include "Driver/GPU/CudaApi.h"
#include "Driver/GPU/CuptiApi.h"
#include "agent_ctl.h"
#include "kernel_activity.h"
#include "log.h"
#include "parcagpu_ctl.h"
#include "pc_gate.h"
#include "probes.h"
#include "profiling_access.h"
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <thread>
#include <tuple>

namespace {
constexpr const char *kLogComponent = "pc_sampling";
} // namespace

// Proton's CUPTI dispatch table has no getter for PC sampling attributes;
// declare one here (same macro, same libcupti) rather than patching the
// submodule.
namespace proton::cupti {
template <bool CheckSuccess>
CUptiResult pcSamplingGetConfigurationAttribute(
    CUpti_PCSamplingConfigurationInfoParams *pParams);
DEFINE_DISPATCH(ExternLibCupti, pcSamplingGetConfigurationAttribute,
                cuptiPCSamplingGetConfigurationAttribute,
                CUpti_PCSamplingConfigurationInfoParams *)
} // namespace proton::cupti

namespace parcagpu {

// CUDA driver version for 12.8.1 (minimum for PC sampling)
// Version format: major * 1000 + minor * 10 + patch
#define CUDA_VERSION_12_8_1 12081

// CUPTI version that added correlationId to CUpti_PCSamplingPCData,
// breaking ABI compatibility.
#define CUPTI_CUDA12_4_VERSION 22

// noinline wrappers so each USDT probe has exactly one call site in the
// binary.  Multiple call sites produce multiple .note.stapsdt entries with
// different argument encodings, which complicates BPF attachment.
__attribute__((noinline)) void fireCubinLoaded(uint64_t crc, const char *cubin,
                                               uint64_t size) {
  PARCAGPU_CUBIN_LOADED(crc, cubin, size);
}

__attribute__((noinline)) void fireCubinLoadedFile(uint64_t crc,
                                                   const char *cubin,
                                                   uint64_t size,
                                                   const char *path) {
  PARCAGPU_CUBIN_LOADED_FILE(crc, cubin, size, path);
}

__attribute__((noinline)) void fireCubinUnloaded(uint64_t crc) {
  PARCAGPU_CUBIN_UNLOADED(crc);
}

__attribute__((noinline)) void fireGpuConfig(uint32_t dev, uint32_t factor,
                                             uint32_t clockKHz,
                                             uint32_t smCount) {
  PARCAGPU_GPU_CONFIG(dev, factor, clockKHz, smCount);
}

static uint64_t emitMetadataNowNs();

// Max records per pc_sample_batch probe invocation.
static constexpr uint32_t PCSampleBatchSize = 128;

__attribute__((noinline)) void firePCSampleBatch(const void **ptrs,
                                                 uint32_t count, uint32_t dev) {
  PARCAGPU_PC_SAMPLE_BATCH(ptrs, count, dev);
}

namespace {

// CUPTI helper functions (adapted from Proton's CuptiPCSamplingUtils.h)
// These wrap Proton's cupti API calls with PARCAGPU-specific setup

uint64_t getCubinCrc(const char *cubin, size_t size) {
  CUpti_GetCubinCrcParams cubinCrcParams = {
      /*size=*/CUpti_GetCubinCrcParamsSize,
      /*cubinSize=*/size,
      /*cubin=*/cubin,
      /*cubinCrc=*/0,
  };
  proton::cupti::getCubinCrc<true>(&cubinCrcParams);
  return cubinCrcParams.cubinCrc;
}

void enablePCSampling(CUcontext context) {
  CUpti_PCSamplingEnableParams params = {
      /*size=*/CUpti_PCSamplingEnableParamsSize,
      /*pPriv=*/NULL,
      /*ctx=*/context,
  };
  proton::cupti::pcSamplingEnable<true>(&params);
}

// Call with the gate closed (pc_gate.h), as stop/disable/enable.
bool startPCSampling(CUcontext context) {
  CUpti_PCSamplingStartParams params = {
      /*size=*/CUpti_PCSamplingStartParamsSize,
      /*pPriv=*/NULL,
      /*ctx=*/context,
  };
  auto ret = proton::cupti::pcSamplingStart<false>(&params);
  if (ret != CUPTI_SUCCESS) {
    PLOG_WARN(ret, kLogComponent, "cuptiPCSamplingStart failed: %d (ctx=%p)",
              ret, context);
    return false;
  }
  return true;
}

bool stopPCSampling(CUcontext context) {
  CUpti_PCSamplingStopParams params = {
      /*size=*/CUpti_PCSamplingStopParamsSize,
      /*pPriv=*/NULL,
      /*ctx=*/context,
  };
  auto ret = proton::cupti::pcSamplingStop<false>(&params);
  if (ret != CUPTI_SUCCESS) {
    PLOG_WARN(ret, kLogComponent, "cuptiPCSamplingStop failed: %d (ctx=%p)",
              ret, context);
    return false;
  }
  return true;
}

void disablePCSampling(CUcontext context) {
  CUpti_PCSamplingDisableParams params = {
      /*size=*/CUpti_PCSamplingDisableParamsSize,
      /*pPriv=*/NULL,
      /*ctx=*/context,
  };
  // Use <false>: invoked from a libcupti callback whose caller wasn't built
  // with C++ EH, so a throw here would propagate up and abort the process.
  auto ret = proton::cupti::pcSamplingDisable<false>(&params);
  if (ret != CUPTI_SUCCESS) {
    PLOG_WARN(ret, kLogComponent, "cuptiPCSamplingDisable failed: %d (ctx=%p)",
              ret, context);
  }
}

// Returns CUPTI_SUCCESS on success, or the raw CUptiResult on failure so
// callers can distinguish CUPTI_ERROR_OUT_OF_MEMORY (error 8) — a wedged
// internal-buffer condition we recover from — from other errors.
CUptiResult getPCSamplingData(CUcontext context,
                              CUpti_PCSamplingData *pcSamplingData) {
  CUpti_PCSamplingGetDataParams params = {
      /*size=*/CUpti_PCSamplingGetDataParamsSize,
      /*pPriv=*/NULL,
      /*ctx=*/context,
      /*pcSamplingData=*/pcSamplingData,
  };
  auto result = proton::cupti::pcSamplingGetData<false>(&params);
  // The caller reports CUPTI_ERROR_UNKNOWN and CUPTI_ERROR_OUT_OF_MEMORY,
  // once per context.
  if (result != CUPTI_SUCCESS && result != CUPTI_ERROR_UNKNOWN &&
      result != CUPTI_ERROR_OUT_OF_MEMORY) {
    PLOG_WARN(result, kLogComponent,
              "cuptiPCSamplingGetData failed: %d (ctx=%p)", result, context);
  }
  return result;
}

void setConfigurationAttribute(
    CUcontext context,
    std::vector<CUpti_PCSamplingConfigurationInfo> &configurationInfos) {
  CUpti_PCSamplingConfigurationInfoParams infoParams = {
      /*size=*/CUpti_PCSamplingConfigurationInfoParamsSize,
      /*pPriv=*/NULL,
      /*ctx=*/context,
      /*numAttributes=*/configurationInfos.size(),
      /*pPCSamplingConfigurationInfo=*/configurationInfos.data(),
  };
  proton::cupti::pcSamplingSetConfigurationAttribute<true>(&infoParams);
}

std::tuple<uint32_t, std::string, std::string>
getSassToSourceCorrelation(const char *functionName, uint64_t pcOffset,
                           const char *cubin, size_t cubinSize) {
  CUpti_GetSassToSourceCorrelationParams sassToSourceParams = {
      /*size=*/CUpti_GetSassToSourceCorrelationParamsSize,
      /*cubin=*/cubin,
      /*functionName=*/functionName,
      /*cubinSize=*/cubinSize,
      /*lineNumber=*/0,
      /*pcOffset=*/pcOffset,
      /*fileName=*/NULL,
      /*dirName=*/NULL,
  };
  // Get source can fail if the line mapping is not available
  proton::cupti::getSassToSourceCorrelation<false>(&sassToSourceParams);
  auto fileNameStr = sassToSourceParams.fileName
                         ? std::string(sassToSourceParams.fileName)
                         : "";
  auto dirNameStr =
      sassToSourceParams.dirName ? std::string(sassToSourceParams.dirName) : "";
  // Free the memory
  if (sassToSourceParams.fileName)
    std::free(sassToSourceParams.fileName);
  if (sassToSourceParams.dirName)
    std::free(sassToSourceParams.dirName);
  return std::make_tuple(sassToSourceParams.lineNumber, fileNameStr,
                         dirNameStr);
}

// Helper to get PARCAGPU's custom sampling frequency from environment
uint32_t getGPUSamplingFrequency() {
  // Default frequency for PARCAGPU is 20 (Proton uses 10)
  constexpr uint32_t PARCAGPU_DEFAULT_FREQUENCY = 20;

  uint32_t samplingPeriod = PARCAGPU_DEFAULT_FREQUENCY;
  const char *sampling_factor_env = getenv("PARCAGPU_SAMPLING_FACTOR");
  if (sampling_factor_env) {
    int factor = atoi(sampling_factor_env);
    if (factor >= 5 && factor <= 31) {
      samplingPeriod = factor;
      PLOG_DEBUG(kLogComponent, "Using PARCAGPU_SAMPLING_FACTOR=%u",
                 samplingPeriod);
    } else if (factor != 0) {
      // env_config warns about it.
      PLOG_DEBUG(kLogComponent,
                 "PARCAGPU_SAMPLING_FACTOR=%d out of range [5,31], using "
                 "default %u",
                 factor, PARCAGPU_DEFAULT_FREQUENCY);
    }
  }
  return samplingPeriod;
}

// The sampling period CUPTI is actually using on `context`, as n in 2^n
// cycles, or 0 if it can't be read. This, not the factor parcagpu asked for,
// is what the agent must use to turn sample counts into time.
uint32_t readSamplingPeriod(CUcontext context) {
  CUpti_PCSamplingConfigurationInfo info{};
  info.attributeType =
      CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_PERIOD;
  CUpti_PCSamplingConfigurationInfoParams params{};
  params.size = CUpti_PCSamplingConfigurationInfoParamsSize;
  params.ctx = context;
  params.numAttributes = 1;
  params.pPCSamplingConfigurationInfo = &info;
  auto r = proton::cupti::pcSamplingGetConfigurationAttribute<false>(&params);
  if (r != CUPTI_SUCCESS || info.attributeStatus != CUPTI_SUCCESS) {
    PLOG_DEBUG(kLogComponent,
               "Reading PC sampling period failed: %d/%d (ctx=%p)", r,
               info.attributeStatus, context);
    return 0;
  }
  return info.attributeData.samplingPeriodData.samplingPeriod;
}

// Get number of stall reasons
size_t getNumStallReasons(CUcontext context) {
  size_t numStallReasons = 0;
  CUpti_PCSamplingGetNumStallReasonsParams numStallReasonsParams = {
      /*size=*/CUpti_PCSamplingGetNumStallReasonsParamsSize,
      /*pPriv=*/NULL,
      /*ctx=*/context,
      /*numStallReasons=*/&numStallReasons};
  proton::cupti::pcSamplingGetNumStallReasons<true>(&numStallReasonsParams);
  return numStallReasons;
}

// Get stall reason names and indices
std::pair<char **, uint32_t *>
getStallReasonNamesAndIndices(CUcontext context, size_t numStallReasons) {
  char **stallReasonNames =
      static_cast<char **>(std::calloc(numStallReasons, sizeof(char *)));
  for (size_t i = 0; i < numStallReasons; i++) {
    stallReasonNames[i] = static_cast<char *>(
        std::calloc(CUPTI_STALL_REASON_STRING_SIZE, sizeof(char)));
  }
  uint32_t *stallReasonIndices =
      static_cast<uint32_t *>(std::calloc(numStallReasons, sizeof(uint32_t)));
  CUpti_PCSamplingGetStallReasonsParams stallReasonsParams = {
      /*size=*/CUpti_PCSamplingGetStallReasonsParamsSize,
      /*pPriv=*/NULL,
      /*ctx=*/context,
      /*numStallReasons=*/numStallReasons,
      /*stallReasonIndex=*/stallReasonIndices,
      /*stallReasons=*/stallReasonNames,
  };
  proton::cupti::pcSamplingGetStallReasons<true>(&stallReasonsParams);
  return std::make_pair(stallReasonNames, stallReasonIndices);
}

// Match stall reasons to indices (PARCAGPU emits all stall reasons)
size_t matchStallReasonsToIndices(
    size_t numStallReasons, char **stallReasonNames,
    uint32_t *stallReasonIndices,
    std::map<size_t, size_t> &stallReasonIndexToMetricIndex,
    std::set<size_t> &notIssuedStallReasonIndices) {
  // PARCAGPU emits all stall reasons
  size_t numValidStalls = 0;
  for (size_t i = 0; i < numStallReasons; i++) {
    std::string cuptiStallName = std::string(stallReasonNames[i]);
    bool notIssued = cuptiStallName.find("not_issued") != std::string::npos ||
                     cuptiStallName.find("Not Issued") != std::string::npos;

    if (notIssued)
      notIssuedStallReasonIndices.insert(stallReasonIndices[i]);
    stallReasonIndexToMetricIndex[stallReasonIndices[i]] = i;
    numValidStalls++;
  }
  return numValidStalls;
}

// Allocate PC sampling data buffer
CUpti_PCSamplingData allocPCSamplingData(size_t collectNumPCs,
                                         size_t numValidStallReasons) {
  CUpti_PCSamplingData pcSamplingData{
      /*size=*/sizeof(CUpti_PCSamplingData),
      /*collectNumPcs=*/collectNumPCs,
      /*totalSamples=*/0,
      /*droppedSamples=*/0,
      /*totalNumPcs=*/0,
      /*remainingNumPcs=*/0,
      /*rangeId=*/0,
      /*pPcData=*/
      static_cast<CUpti_PCSamplingPCData *>(
          std::calloc(collectNumPCs, sizeof(CUpti_PCSamplingPCData)))};
  for (size_t i = 0; i < collectNumPCs; ++i) {
    pcSamplingData.pPcData[i].size = sizeof(CUpti_PCSamplingPCData);
    pcSamplingData.pPcData[i].stallReason =
        static_cast<CUpti_PCSamplingStallReason *>(std::calloc(
            numValidStallReasons, sizeof(CUpti_PCSamplingStallReason)));
  }
  return pcSamplingData;
}

} // namespace

// ConfigureData implementation

CUpti_PCSamplingConfigurationInfo ConfigureData::configureStallReasons() {
  numStallReasons = getNumStallReasons(context);
  std::tie(this->stallReasonNames, this->stallReasonIndices) =
      getStallReasonNamesAndIndices(context, numStallReasons);
  numValidStallReasons = matchStallReasonsToIndices(
      numStallReasons, stallReasonNames, stallReasonIndices,
      stallReasonIndexToMetricIndex, notIssuedStallReasonIndices);

  CUpti_PCSamplingConfigurationInfo stallReasonInfo{};
  stallReasonInfo.attributeType =
      CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_STALL_REASON;
  stallReasonInfo.attributeData.stallReasonData.stallReasonCount =
      numValidStallReasons;
  stallReasonInfo.attributeData.stallReasonData.pStallReasonIndex =
      stallReasonIndices;
  return stallReasonInfo;
}

CUpti_PCSamplingConfigurationInfo
ConfigureData::configureSamplingPeriod(uint32_t factor) {
  CUpti_PCSamplingConfigurationInfo samplingPeriodInfo{};
  samplingPeriodInfo.attributeType =
      CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_PERIOD;
  samplingPeriodInfo.attributeData.samplingPeriodData.samplingPeriod = factor;
  return samplingPeriodInfo;
}

CUpti_PCSamplingConfigurationInfo ConfigureData::configureSamplingBuffer() {
  CUpti_PCSamplingConfigurationInfo samplingBufferInfo{};
  samplingBufferInfo.attributeType =
      CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_DATA_BUFFER;
  this->pcSamplingData =
      allocPCSamplingData(DataBufferPCCount, numValidStallReasons);
  samplingBufferInfo.attributeData.samplingDataBufferData.samplingDataBuffer =
      &this->pcSamplingData;
  return samplingBufferInfo;
}

CUpti_PCSamplingConfigurationInfo ConfigureData::configureScratchBuffer() {
  CUpti_PCSamplingConfigurationInfo scratchBufferInfo{};
  scratchBufferInfo.attributeType =
      CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SCRATCH_BUFFER_SIZE;
  scratchBufferInfo.attributeData.scratchBufferSizeData.scratchBufferSize =
      ScratchBufferSize;
  return scratchBufferInfo;
}

// 0 (unset, invalid, negative or too large) means "leave at CUPTI default":
// see the note in ConfigureData::initialize() for why we don't force it by
// default.
uint32_t pcHardwareBufferMB(uint32_t agentMB) {
  if (agentMB != 0)
    return agentMB;
  static const uint32_t envMB = [] {
    const char *env = getenv("PARCAGPU_PC_HW_BUFFER_MB");
    long mb = env ? atol(env) : 0;
    return mb > 0 && mb <= (long)kMaxPCHardwareBufferMB ? (uint32_t)mb : 0u;
  }();
  return envMB;
}

CUpti_PCSamplingConfigurationInfo ConfigureData::configureHardwareBufferSize() {
  CUpti_PCSamplingConfigurationInfo hardwareBufferInfo{};
  hardwareBufferInfo.attributeType =
      CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_HARDWARE_BUFFER_SIZE;
  hardwareBufferInfo.attributeData.hardwareBufferSizeData.hardwareBufferSize =
      (size_t)hardwareBufferMB * 1024 * 1024;
  return hardwareBufferInfo;
}

CUpti_PCSamplingConfigurationInfo ConfigureData::configureCollectionMode() {
  CUpti_PCSamplingConfigurationInfo collectionModeInfo{};
  collectionModeInfo.attributeType =
      CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_COLLECTION_MODE;
  collectionModeInfo.attributeData.collectionModeData.collectionMode =
      CUPTI_PC_SAMPLING_COLLECTION_MODE_KERNEL_SERIALIZED;
  return collectionModeInfo;
}

CUpti_PCSamplingConfigurationInfo ConfigureData::configureStartStopControl() {
  CUpti_PCSamplingConfigurationInfo startStopControlInfo{};
  startStopControlInfo.attributeType =
      CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_ENABLE_START_STOP_CONTROL;
  startStopControlInfo.attributeData.enableStartStopControlData
      .enableStartStopControl = true;
  return startStopControlInfo;
}

void ConfigureData::initialize(CUcontext context, uint32_t factor,
                               uint32_t hwBufferMB) {
  this->context = context;
  this->requestedFactor = factor;
  proton::cupti::getContextId<true>(context, &contextId);

  PLOG_DEBUG(kLogComponent, "Initializing PC sampling for context %p (id %u)",
             context, contextId);

  hardwareBufferMB = pcHardwareBufferMB(hwBufferMB);

  configurationInfos.emplace_back(configureStallReasons());
  configurationInfos.emplace_back(configureCollectionMode());
  configurationInfos.emplace_back(configureStartStopControl());
  configurationInfos.emplace_back(configureSamplingBuffer());
  // Bigger scratch buffer so a busy workload (PyTorch-class) doesn't overflow
  // CUPTI's default within minutes and start returning
  // CUPTI_ERROR_OUT_OF_MEMORY from cuptiPCSamplingGetData.
  configurationInfos.emplace_back(configureScratchBuffer());
  // By default do NOT force the hardware buffer size. On Blackwell (sm_120/
  // sm_121, e.g. GB10) under live injection + activity recording, setting
  // CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_HARDWARE_BUFFER_SIZE makes every
  // cuptiPCSamplingGetData return CUPTI_ERROR_OUT_OF_MEMORY (0 PCs drained) —
  // confirmed independent of the value (even 16 MB fails) and not reproducible
  // in a standalone CUPTI sample with the identical attribute set. CUPTI's
  // default hardware buffer works; if it overflows it reports droppedSamples
  // rather than wedging GetData.
  //
  // Escape hatch: set PARCAGPU_PC_HW_BUFFER_MB=<n>, or the agent's
  // pc_hw_buffer_mb, to force an n-MB hardware buffer (0 = leave at CUPTI
  // default, same as unset). Lets ops re-enable / tune it on GPUs where the
  // larger buffer helps busy workloads.
  if (hardwareBufferMB > 0) {
    PLOG_DEBUG(kLogComponent, "Forcing PC hardware buffer = %u MB%s",
               hardwareBufferMB,
               hwBufferMB ? " (agent)" : " (PARCAGPU_PC_HW_BUFFER_MB)");
    configurationInfos.emplace_back(configureHardwareBufferSize());
  }
  // Sampling period: the agent's factor if it set one, else
  // PARCAGPU_SAMPLING_FACTOR, else 20. Not CUPTI's per-GPU default: that is
  // 10 on a GB10, a sample every 2^10 cycles per SM, far too dense for an
  // always-available profiler. gpu_config reports whatever CUPTI ends up
  // using (read back in PCSampling::initialize), so the agent's ns conversion
  // is right either way. An explicit period works under live injection +
  // activity tracing on a GB10 (samples scale as 2^-n), despite an earlier
  // note that it broke sampling on Blackwell.
  if (factor == 0)
    factor = getGPUSamplingFrequency();
  if (factor != 0) {
    PLOG_DEBUG(kLogComponent, "Setting PC sampling period = %u", factor);
    configurationInfos.emplace_back(configureSamplingPeriod(factor));
  }

  setConfigurationAttribute(context, configurationInfos);

  // Allocate a separate output buffer for getPCSamplingData calls.
  // The configured pcSamplingData buffer is owned by CUPTI internally;
  // we must pass a different buffer to getPCSamplingData.
  this->outputData =
      allocPCSamplingData(DataBufferPCCount, numValidStallReasons);

  PLOG_DEBUG(kLogComponent,
             "PC sampling configured with %u stall reasons (%u valid)",
             numStallReasons, numValidStallReasons);
}

// GPUPCSampling implementation

bool PCSampling::envRequested() {
  return getenv("PARCAGPU_PC_SAMPLING_RATE") != nullptr;
}

bool PCSampling::isSupported(bool agentControl) {
  // PC sampling is off by default. Setting PARCAGPU_PC_SAMPLING_RATE to a
  // non-negative number opts in; the user does not need to also set
  // PARCAGPU_SAMPLING_FACTOR (it has a default). Under agent control,
  // contexts are set up for it so that the agent can turn it on.
  if (!envRequested() && !agentControl) {
    PLOG_DEBUG(
        kLogComponent,
        "PC sampling disabled (set PARCAGPU_PC_SAMPLING_RATE to enable)");
    return false;
  }

  // Check CUDA driver version >= 12.8.1
  int driverVersion = 0;
  proton::cuda::driverGetVersion<true>(&driverVersion);

  if (driverVersion < CUDA_VERSION_12_8_1) {
    int major = driverVersion / 1000;
    int minor = (driverVersion % 1000) / 10;
    int patch = driverVersion % 10;
    PLOG_WARN(driverVersion, kLogComponent,
              "PC sampling not supported: CUDA driver %d.%d.%d < 12.8.1", major,
              minor, patch);
    return false;
  }

  // Check CUPTI API/driver version compatibility.
  // CUPTI 12.4 (v22) added correlationId to CUpti_PCSamplingPCData, breaking
  // ABI. Mixing compile-time and runtime versions across this boundary crashes.
  uint32_t cuptiVersion = 0;
  proton::cupti::getVersion<true>(&cuptiVersion);

  if ((cuptiVersion < CUPTI_CUDA12_4_VERSION &&
       CUPTI_API_VERSION >= CUPTI_CUDA12_4_VERSION) ||
      (cuptiVersion >= CUPTI_CUDA12_4_VERSION &&
       CUPTI_API_VERSION < CUPTI_CUDA12_4_VERSION)) {
    PLOG_WARN((int32_t)cuptiVersion, kLogComponent,
              "PC sampling disabled: CUPTI API version %d and runtime CUPTI "
              "v%u are incompatible across the 12.4 (v22) ABI boundary",
              CUPTI_API_VERSION, cuptiVersion);
    return false;
  }

  // Without access to the performance counters, CUPTI accepts PC sampling
  // and then finalizes itself at the first kernel launch, silencing all of
  // parcagpu (profiling_access.h).
  if (!profilingAllowed()) {
    PLOG_WARN(0, kLogComponent,
              "PC sampling disabled: the NVIDIA driver restricts GPU "
              "profiling to admin users (NVreg_RestrictProfilingToAdminUsers"
              "=1) and this process lacks CAP_SYS_ADMIN; see "
              "https://developer.nvidia.com/"
              "nvidia-development-tools-solutions-err_nvgpuctrperm-permission-"
              "issue-performance-counters");
    return false;
  }

  int major = driverVersion / 1000;
  int minor = (driverVersion % 1000) / 10;
  int patch = driverVersion % 10;
  PLOG_DEBUG(kLogComponent,
             "PC sampling supported: CUDA %d.%d.%d, CUPTI v%u (API v%d)", major,
             minor, patch, cuptiVersion, CUPTI_API_VERSION);
  return true;
}

ConfigureData *PCSampling::getConfigureData(uint32_t contextId) {
  return &contextIdToConfigureData[contextId];
}

CubinData *PCSampling::getCubinData(uint64_t cubinCrc) {
  return &(cubinCrcToCubinData[cubinCrc].first);
}

bool PCSampling::cachedContextId(CUcontext context, uint32_t *contextId) {
  auto id = contextIds.find(context);
  if (!id)
    return false;
  *contextId = id->get();
  return true;
}

// Called by prepare(), with reconfigMutex held, so one at a time. Holds no
// other lock of ours across its CUPTI calls: the first cuptiPCSamplingEnable
// in the process dlopens libnvperf_host, which waits for the dynamic loader's
// lock, and the thread holding that (inside dlopen, running a constructor)
// may be waiting for contextMutex in a module load callback.
void PCSampling::initialize(CUcontext context, uint32_t factor,
                            uint32_t hwBufferMB) {
  uint32_t contextId = 0;
  proton::cupti::getContextId<true>(context, &contextId);
  contextIds[context] = contextId;
  if (contextInitialized.contain(contextId) || contextFailed.contain(contextId))
    return;

  // enablePCSampling can fail due to insufficient permissions
  // (ERR_NVGPUCTRPERM). Catch and degrade gracefully.
  CUpti_PCSamplingEnableParams enableParams = {
      /*size=*/CUpti_PCSamplingEnableParamsSize,
      /*pPriv=*/NULL,
      /*ctx=*/context,
  };
  auto result = proton::cupti::pcSamplingEnable<false>(&enableParams);
  if (result != CUPTI_SUCCESS) {
    PLOG_WARN(result, kLogComponent,
              "PC sampling unavailable on context %u: "
              "cuptiPCSamplingEnable failed: %d. This may be a "
              "permission issue (needs root, CAP_SYS_ADMIN or "
              "NVreg_RestrictProfilingToAdminUsers=0)",
              contextId, result);
    contextFailed.insert(contextId);
    agentCtlSetPCState(context, PARCAGPU_PC_UNAVAILABLE);
    return;
  }

  auto *configData = getConfigureData(contextId);
  try {
    configData->initialize(context, factor, hwBufferMB);
  } catch (const std::exception &e) {
    // E.g. a CUPTI older than the driver (a container's CUDA 12
    // libraries on a CUDA 13 host): don't leave it enabled, unusable
    // and owning the GPU's sampler.
    PLOG_WARN(0, kLogComponent,
              "PC sampling unavailable on context %u: configuring it "
              "failed: %s",
              contextId, e.what());
    disablePCSampling(context);
    contextIdToConfigureData.erase(contextId);
    contextFailed.insert(contextId);
    agentCtlSetPCState(context, PARCAGPU_PC_UNAVAILABLE);
    return;
  }

  // Build contiguous stall reason map for USDT probe emission.
  stallReasonMap.build(configData->numStallReasons,
                       configData->stallReasonIndices,
                       configData->stallReasonNames);
  // A tracer that attached before this context was set up (always, for
  // a context set up on an agent's grant) has had no map yet: emit it
  // at the next emitMetadata(), as on a join.
  prevStallSem.store(0, std::memory_order_release);

  // Capture per-device config so the agent can convert PC sample counts
  // to nanoseconds. cuCtxGetDevice reads the current context; the
  // CUPTI ENTER callback that drove us here ran with `context` current.
  CUdevice dev = 0;
  int clockKHz = 0;
  int smCount = 0;
  proton::cuda::ctxGetDevice<false>(&dev);
  proton::cuda::deviceGetAttribute<false>(&clockKHz,
                                          CU_DEVICE_ATTRIBUTE_CLOCK_RATE, dev);
  proton::cuda::deviceGetAttribute<false>(
      &smCount, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
  // Stash on the ConfigureData too, since processPCSamplingData may
  // run on a different thread where `context` isn't current — a
  // context's device never changes, so this stays valid forever.
  configData->device = (uint32_t)dev;
  // Report the period CUPTI really samples at. If it can't be read,
  // send no gpu_config rather than a wrong one: the agent then keeps
  // the (correct) raw sample counts and only lacks the ns conversion.
  const uint32_t applied = readSamplingPeriod(context);

  std::lock_guard<std::mutex> lock(contextMutex);
  contextInitialized.insert(contextId);
  initializedContextIds.push_back(contextId);
  holdKernelActivity();
  PLOG_INFO(kLogComponent,
            "PC sampling initialized (serialized mode) for context %u",
            contextId);
  if (applied == 0) {
    PLOG_WARN(0, kLogComponent,
              "could not read the PC sampling period of device %u; "
              "gpu_config not emitted",
              (uint32_t)dev);
    return;
  }
  const uint64_t emittedNs = emitMetadataNowNs();
  fireGpuConfig((uint32_t)dev, applied, (uint32_t)clockKHz, (uint32_t)smCount);
  agentCtlSetFactor(context, applied);
  // Re-initialization (OOM recovery, a new factor) replaces the
  // device's entry.
  GpuConfig cfg{(uint32_t)dev, applied, (uint32_t)clockKHz, (uint32_t)smCount,
                emittedNs};
  auto it =
      std::find_if(loadedConfigs.begin(), loadedConfigs.end(),
                   [&](const GpuConfig &c) { return c.dev == (uint32_t)dev; });
  if (it != loadedConfigs.end())
    *it = cfg;
  else
    loadedConfigs.push_back(cfg);
}

namespace {

// How long a launch opening a window waits for its context to go idle.
constexpr uint64_t kIdleWaitNs = 100'000'000ULL;

// Waits for a context to go idle (cuCtxSynchronize, which has no timeout) on
// a helper thread, so that the launching thread waits at most a bound. The
// GPU may be busy with work that only finishes once this thread moves on:
// an NCCL kernel whose peer process waits for this one on the CPU.
class IdleWaiter {
public:
  // Starts the helper thread; once only.
  void start() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (started_)
      return;
    started_ = true;
    try {
      std::thread([this] { run(); }).detach();
      running_ = true;
    } catch (...) {
    }
  }

  // True if ctx went idle within timeoutNs. False if not, or at once while
  // an earlier wait is still in progress.
  bool wait(CUcontext ctx, uint64_t timeoutNs) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (pending_ || waiting_)
      return false;
    if (!running_) {
      lock.unlock();
      proton::cuda::ctxSynchronize<false>();
      return true;
    }
    pending_ = ctx;
    cv_.notify_all();
    return cv_.wait_for(lock, std::chrono::nanoseconds(timeoutNs),
                        [this] { return !pending_ && !waiting_; });
  }

private:
  void run() {
    InternalScope internal; // its driver calls aren't the application's
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
      cv_.wait(lock, [this] { return pending_ != nullptr; });
      CUcontext ctx = pending_;
      pending_ = nullptr;
      waiting_ = true;
      lock.unlock();
      if (agentCtlPushContext(ctx)) {
        proton::cuda::ctxSynchronize<false>();
        agentCtlPopContext();
      }
      lock.lock();
      waiting_ = false;
      cv_.notify_all();
    }
  }

  std::mutex mutex_;
  std::condition_variable cv_;
  CUcontext pending_ = nullptr; // a wait asked for, not yet taken
  bool waiting_ = false;        // the helper is synchronizing
  bool started_ = false;
  bool running_ = false;
};

// Never destroyed: its thread may still wait on it at exit.
IdleWaiter &idleWaiter() {
  static IdleWaiter *w = new IdleWaiter;
  return *w;
}

} // namespace

void PCSampling::startIdleWaiter() { idleWaiter().start(); }

namespace {

// Disabling PC sampling on a context (cuptiPCSamplingDisable) waits for its
// GPU work to finish, with no timeout, as starting it does. Work that waits
// for another process (an NCCL kernel whose peer waits for this one on the
// CPU) may not finish until this thread goes on, so wait for idle the same
// bounded way first; false: not now, the caller retries later.
bool idleForDisable(CUcontext ctx) {
  if (idleWaiter().wait(ctx, kIdleWaitNs))
    return true;
  PLOG_DEBUG(kLogComponent,
             "PC sampling: ctx=%p not idle within %lu ms; disable later", ctx,
             (unsigned long)(kIdleWaitNs / 1'000'000));
  return false;
}

} // namespace

bool PCSampling::start(CUcontext context, uint64_t gapNs, uint64_t windowNs) {
  // Refuse before anything else (see contextIds); checked again under the
  // lock below.
  if (!agentCtlAllows(context, envSampling))
    return false;
  uint32_t contextId = 0;
  if (!cachedContextId(context, &contextId) ||
      !contextInitialized.contain(contextId) ||
      contextUnavailable.contain(contextId))
    return false;

  if (isSampling(context))
    return false;
  // Inside the gap nothing will start: return before the synchronize below,
  // which otherwise drains the GPU on every check (every 30 ms per launching
  // thread). Checked again under the lock.
  if (gapNs) {
    std::lock_guard<std::mutex> lock(pcSamplingMutex);
    auto last = lastStopNs.find(context);
    if (last != lastStopNs.end() && emitMetadataNowNs() - last->second < gapNs)
      return false;
  }
  // CUPTI requires the GPU to be idle before starting PC sampling. Before
  // closing the gate, so that only this thread waits for it, and for a
  // bounded time: work that waits for another process may not finish until
  // this thread goes on. Then no window this time.
  if (!idleWaiter().wait(context, kIdleWaitNs)) {
    PLOG_DEBUG(kLogComponent,
               "PC sampling: ctx=%p not idle within %lu ms; no window", context,
               (unsigned long)(kIdleWaitNs / 1'000'000));
    return false;
  }
  gate::Closed gate;
  if (!gate.ok())
    return false;
  std::lock_guard<std::mutex> lock(pcSamplingMutex);
  if (samplingContexts.count(context))
    return false;
  // Under the lock, so that an agent configuration applied concurrently
  // (applyAgentConfig) can't be overtaken by a start it no longer allows.
  if (!agentCtlAllows(context, envSampling))
    return false;
  if (gapNs) {
    auto last = lastStopNs.find(context);
    if (last != lastStopNs.end() && emitMetadataNowNs() - last->second < gapNs)
      return false;
  }
  if (captureFree && !captureFree())
    return false;
  if (!startPCSampling(context))
    return false;
  samplingContexts.insert(context);
  numSampling.fetch_add(1, std::memory_order_release);
  windowStartNs[context] = emitMetadataNowNs();
  gate::own(context, windowNs); // with the gate still closed
  PLOG_DEBUG(kLogComponent,
             "PC sampling started on ctx=%p (kernels serialized)", context);
  return true;
}

bool PCSampling::stop(CUcontext context, uint64_t closeTimeoutNs,
                      bool backoff) {
  {
    // False without the gate: still sampling, the next launch EXIT retries.
    gate::Closed gate(closeTimeoutNs, backoff);
    if (!gate.ok())
      return false;
    std::lock_guard<std::mutex> lock(pcSamplingMutex);
    auto it = samplingContexts.find(context);
    if (it == samplingContexts.end())
      return false;
    stopPCSampling(context);
    samplingContexts.erase(it);
    numSampling.fetch_sub(1, std::memory_order_release);
    lastStopNs[context] = emitMetadataNowNs();
    gate::disown(context);
  }
  PLOG_DEBUG(kLogComponent,
             "PC sampling stopped on ctx=%p (kernels concurrent)", context);
  // Drain data collected during this window (outside pcSamplingMutex: see
  // drainMutex's lock order).
  collectData(context);
  return true;
}

bool PCSampling::windowDue(CUcontext context, uint64_t windowNs) {
  if (numSampling.load(std::memory_order_acquire) == 0)
    return false;
  std::lock_guard<std::mutex> lock(pcSamplingMutex);
  auto it = windowStartNs.find(context);
  return samplingContexts.count(context) && it != windowStartNs.end() &&
         emitMetadataNowNs() - it->second >= windowNs;
}

void PCSampling::prepare(CUcontext context, uint32_t factor,
                         uint32_t hwBufferMB, uint64_t gen, bool agent) {
  uint32_t contextId = 0;
  if (!cachedContextId(context, &contextId)) {
    // Never set up: do it now (once; initialize() caches the id).
    std::unique_lock<std::mutex> lock(reconfigMutex, std::try_to_lock);
    if (!lock.owns_lock() || cachedContextId(context, &contextId))
      return;
    gate::Closed gate;
    if (!gate.ok())
      return; // the next launch retries
    // A revoke may have come since the caller checked: applyAgentConfig
    // lists the contexts to disable before it closes the gate.
    if (!agentCtlAllows(context, envSampling) ||
        (captureFree && !captureFree()))
      return;
    PLOG_DEBUG(kLogComponent, "PC sampling: setting up ctx=%p (factor %u)",
               context, factor);
    reattachIfModulesUnknown(context);
    initialize(context, factor, hwBufferMB);
    return;
  }
  auto needed = [&](bool *rearm) {
    *rearm = contextUnavailable.contain(contextId) ||
             contextFailed.contain(contextId);
    if (*rearm) {
      if (!agent)
        return false; // by environment, a busy GPU stays given up
      auto g = contextRearmGen.find(contextId);
      return !g || g->get() != gen;
    }
    if (!contextInitialized.contain(contextId))
      return true; // disabled when its device was taken away
    if (contextNeedsReset.contain(contextId))
      return true; // CUPTI_ERROR_OUT_OF_MEMORY (collectData)
    auto cd = contextIdToConfigureData.find(contextId);
    return cd && (cd->get().requestedFactor != factor ||
                  cd->get().hardwareBufferMB != pcHardwareBufferMB(hwBufferMB));
  };
  bool rearm;
  if (!needed(&rearm) || isSampling(context))
    return;
  std::unique_lock<std::mutex> lock(reconfigMutex, std::try_to_lock);
  if (!lock.owns_lock() || !needed(&rearm) || isSampling(context))
    return; // another thread is at it, or it started sampling
  gate::Closed gate;
  if (!gate.ok())
    return; // the next launch retries
  if (!agentCtlAllows(context, envSampling) || (captureFree && !captureFree()))
    return; // revoked since the caller checked (as above), or capturing
  // With the gate closed, so that no launch queues work between the idle
  // wait and the disable in finalize().
  if (contextInitialized.contain(contextId) && !idleForDisable(context))
    return; // the next launch retries
  if (rearm) {
    contextRearmGen[contextId] = gen;
    contextUnavailable.erase(contextId);
  }
  PLOG_DEBUG(kLogComponent, "PC sampling: %s ctx=%p (factor %u)",
             rearm ? "re-arming" : "re-configuring", context, factor);
  finalize(context);
  contextNeedsReset.erase(contextId);
  reattachIfModulesUnknown(context);
  initialize(context, factor, hwBufferMB);
}

void PCSampling::reattachIfModulesUnknown(CUcontext context) {
  // By the environment, a context is set up at its first launch and stays
  // set up: no module launches before CUPTI can track it.
  if (envSampling || !reattachCupti ||
      !modulesUnknown.load(std::memory_order_acquire))
    return;
  {
    // Detaching drops PC sampling everywhere: not while it's on somewhere.
    std::lock_guard<std::mutex> lock(contextMutex);
    if (!initializedContextIds.empty())
      return;
  }
  if (!reattachCupti())
    return;
  // The caller sets `context` up next. Other contexts with modules launch
  // them before they are set up, so CUPTI won't know those.
  std::lock_guard<std::mutex> lock(contextMutex);
  bool others = false;
  for (CUcontext c : moduleContexts)
    others = others || c != context;
  modulesUnknown.store(others, std::memory_order_release);
  PLOG_INFO(kLogComponent,
            "PC sampling: CUPTI attached again before setting up ctx=%p, so "
            "that it attributes samples in the modules loaded before",
            context);
}

void PCSampling::noteModuleLoaded(CUcontext context) {
  uint32_t contextId = 0;
  const bool enabled = cachedContextId(context, &contextId) &&
                       contextInitialized.contain(contextId);
  {
    std::lock_guard<std::mutex> lock(contextMutex);
    moduleContexts.insert(context);
  }
  if (!enabled)
    modulesUnknown.store(true, std::memory_order_release);
}

void PCSampling::forgetModules(CUcontext context) {
  std::lock_guard<std::mutex> lock(contextMutex);
  moduleContexts.erase(context);
}

void PCSampling::keepCubinCopies() {
  std::lock_guard<std::mutex> lock(contextMutex);
  size_t bytes = 0;
  for (auto &ref : loadedCubins) {
    auto [it, added] = cubinCopies.try_emplace(ref.crc);
    if (added) {
      it->second.assign(ref.data, ref.size);
      bytes += ref.size;
    }
    ref.data = it->second.data();
    cubinCrcToCubinData.withWrite(
        ref.crc, [&](auto &entry) { entry.first.cubin = it->second.data(); });
  }
  PLOG_DEBUG(kLogComponent,
             "PC sampling: kept copies of %zu cubins (%zu bytes)",
             loadedCubins.size(), bytes);
}

bool PCSampling::kernelActivityHeld() {
  std::lock_guard<std::mutex> lock(contextMutex);
  return kernelActivityHolds > 0;
}

void PCSampling::commitAgentConfig(const std::function<void()> &commit) {
  std::lock_guard<std::mutex> lock(pcSamplingMutex);
  commit();
}

bool PCSampling::applyAgentConfig(const std::function<void()> &commit) {
  commitAgentConfig(commit);
  // Contexts set up for PC sampling (sampling or not) that the agent no
  // longer allows.
  std::vector<CUcontext> enabled;
  {
    std::lock_guard<std::mutex> lock(contextMutex);
    for (auto id : initializedContextIds) {
      if (auto cd = contextIdToConfigureData.find(id);
          cd && !agentCtlAllows(cd->get().context, envSampling))
        enabled.push_back(cd->get().context);
    }
  }
  if (enabled.empty())
    return true;
  // Close the gate only now, for the processes that have something to let go.
  gate::Closed gate;
  if (!gate.ok() || (captureFree && !captureFree()))
    return false;
  std::vector<CUcontext> stopped;
  {
    std::lock_guard<std::mutex> lock(pcSamplingMutex);
    stopped = stopDisallowedLocked();
  }
  for (CUcontext ctx : stopped) {
    bool pushed = agentCtlPushContext(ctx);
    collectData(ctx);
    if (pushed)
      agentCtlPopContext();
  }
  // With the gate closed, no launch can queue work between the idle wait and
  // the disable. Committed but not done if one isn't idle: later polls apply
  // it again (agent_ctl.h).
  for (CUcontext ctx : enabled)
    if (!idleForDisable(ctx))
      return false;
  // Then let go of PC sampling on them altogether.
  for (CUcontext ctx : enabled) {
    bool pushed = agentCtlPushContext(ctx);
    finalize(ctx);
    if (pushed)
      agentCtlPopContext();
    PLOG_DEBUG(kLogComponent, "PC sampling disabled on ctx=%p (agent control)",
               ctx);
  }
  return true;
}

bool PCSampling::shutdown() {
  std::vector<CUcontext> enabled;
  {
    std::lock_guard<std::mutex> lock(contextMutex);
    for (auto id : initializedContextIds)
      if (auto cd = contextIdToConfigureData.find(id))
        enabled.push_back(cd->get().context);
  }
  if (enabled.empty())
    return true;
  gate::Closed gate(gate::kCloseTimeoutNs, /*backoff=*/false);
  if (!gate.ok())
    return false;
  bool all = true;
  for (CUcontext ctx : enabled) {
    bool pushed = agentCtlPushContext(ctx);
    // With the gate closed, as when an agent change disables it: no launch
    // can queue work between the idle wait and the disable, which waits for
    // the context's GPU work with no timeout.
    bool done = idleForDisable(ctx) && finalize(ctx);
    if (pushed)
      agentCtlPopContext();
    all = all && done;
    PLOG_DEBUG(kLogComponent, "PC sampling %s on ctx=%p (exit)",
               done ? "disabled" : "not disabled", ctx);
  }
  return all;
}

std::vector<CUcontext> PCSampling::stopDisallowedLocked() {
  std::vector<CUcontext> stopped;
  for (auto it = samplingContexts.begin(); it != samplingContexts.end();) {
    CUcontext ctx = *it;
    if (agentCtlAllows(ctx, envSampling)) {
      ++it;
      continue;
    }
    // This may be the release thread, or an application thread with another
    // context current.
    bool pushed = agentCtlPushContext(ctx);
    stopPCSampling(ctx);
    it = samplingContexts.erase(it);
    numSampling.fetch_sub(1, std::memory_order_release);
    lastStopNs[ctx] = emitMetadataNowNs();
    gate::disown(ctx);
    if (pushed)
      agentCtlPopContext();
    stopped.push_back(ctx);
    PLOG_DEBUG(kLogComponent, "PC sampling stopped on ctx=%p (agent control)",
               ctx);
  }
  return stopped;
}

std::vector<CUcontext> PCSampling::samplingContextsNow() {
  if (numSampling.load(std::memory_order_acquire) == 0)
    return {};
  std::lock_guard<std::mutex> lock(pcSamplingMutex);
  return std::vector<CUcontext>(samplingContexts.begin(),
                                samplingContexts.end());
}

bool PCSampling::isSampling(CUcontext context) {
  if (numSampling.load(std::memory_order_acquire) == 0)
    return false;
  std::lock_guard<std::mutex> lock(pcSamplingMutex);
  return samplingContexts.count(context) != 0;
}

__attribute__((noinline)) void fireError(int32_t code, const char *message,
                                         const char *component) {
  PARCAGPU_ERROR(code, message, component);
}

void PCSampling::processPCSamplingData(ConfigureData *configureData) {
  auto *pcSamplingData = &configureData->outputData;

  if (pcSamplingData->totalNumPcs == 0) {
    return;
  }

  PLOG_TRACE(kLogComponent, "Processing %zu PCs (remaining: %zu)",
             pcSamplingData->totalNumPcs, pcSamplingData->remainingNumPcs);

  // Count distinct (PC, stallReason) pairs with non-zero samples — that is
  // the unit the agent sees as a "sample" record on the receive side, and the
  // right rate to steer with the controller. The raw CUPTI per-cell hardware
  // counts are weights, not records.
  uint64_t batchSamples = 0;
  for (size_t i = 0; i < pcSamplingData->totalNumPcs; ++i) {
    auto *pcData = pcSamplingData->pPcData + i;

    uint64_t totalSamples = 0;
    uint64_t stalledSamples = 0;
    uint64_t distinctPairs = 0;
    for (size_t j = 0; j < pcData->stallReasonCount; ++j) {
      auto *stallReason = &pcData->stallReason[j];
      if (stallReason->samples == 0)
        continue;
      ++distinctPairs;
      totalSamples += stallReason->samples;
      bool isNotIssued = configureData->notIssuedStallReasonIndices.count(
                             stallReason->pcSamplingStallReasonIndex) > 0;
      if (!isNotIssued)
        stalledSamples += stallReason->samples;
    }
    batchSamples += distinctPairs;

    if (log::stderrDebug()) {
      auto *cubinData = getCubinData(pcData->cubinCrc);
      auto key =
          CubinData::LineInfoKey{pcData->functionIndex, pcData->pcOffset};
      if (cubinData->lineInfo.find(key) == cubinData->lineInfo.end()) {
        auto [lineNumber, fileName, dirName] =
            getSassToSourceCorrelation(pcData->functionName, pcData->pcOffset,
                                       cubinData->cubin, cubinData->cubinSize);
        cubinData->lineInfo.try_emplace(key, lineNumber,
                                        std::string(pcData->functionName),
                                        dirName, fileName);
      }
      auto &lineInfo = cubinData->lineInfo[key];
      std::string fullPath = lineInfo.fileName.size()
                                 ? lineInfo.dirName + "/" + lineInfo.fileName
                                 : "";
      PLOG_TRACE(kLogComponent,
                 "  [%zu] func=%s pc=0x%lx total=%lu stalled=%lu %s:%u", i,
                 lineInfo.functionName.c_str(), pcData->pcOffset, totalSamples,
                 stalledSamples, fullPath.c_str(), lineInfo.lineNumber);
    }
  }
  recordPCSamples(batchSamples);

  // Emit batched PC sample probes as a bag of pointers (like activity_batch).
  // Using pointers avoids depending on the CUPTI struct stride, which can
  // change across CUDA versions.
  const void *batchPtrs[PCSampleBatchSize];
  uint32_t batchCount = 0;

  for (size_t i = 0; i < pcSamplingData->totalNumPcs; ++i) {
    batchPtrs[batchCount++] = &pcSamplingData->pPcData[i];
    if (batchCount == PCSampleBatchSize) {
      firePCSampleBatch(batchPtrs, batchCount, configureData->device);
      batchCount = 0;
    }
  }
  if (batchCount > 0) {
    firePCSampleBatch(batchPtrs, batchCount, configureData->device);
  }
}

// Period between forced metadata refreshes regardless of probe-arm
// transitions. Bounds how long a consumer whose attach we can't see goes
// without cubins, the stall-reason map and gpu_config: an ABA cycle
// (detach and re-attach between two of our reads), or a second consumer
// joining one already attached. The kernel bumps a USDT semaphore only when
// it writes the breakpoint, so a second consumer leaves it at 1.
// The agent's metadata_refresh_ms, else PARCAGPU_METADATA_REFRESH_MS,
// overrides it (tests running beside a parca-agent use it). Read on every
// call, so an agent's change applies at the next check.
static uint64_t emitRefreshPeriodNs() {
  if (const uint32_t ms = agentCtlMetadataRefreshMs())
    return uint64_t(ms) * 1000 * 1000;
  static const uint64_t period = [] {
    const char *v = std::getenv("PARCAGPU_METADATA_REFRESH_MS");
    const long ms = v ? std::atol(v) : 0;
    return ms > 0 ? uint64_t(ms) * 1000 * 1000 : 30ULL * 1000 * 1000 * 1000;
  }();
  return period;
}

static uint64_t emitMetadataNowNs() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
}

// Read the raw USDT semaphore (a refcount of attached uprobe consumers).
// __atomic_load_n with relaxed ordering — the kernel updates this from
// another address space via RefCtrOffset; this prevents the compiler from
// caching the value across calls.
static inline uint16_t readSem(unsigned short &sem) {
  return __atomic_load_n(reinterpret_cast<uint16_t *>(&sem), __ATOMIC_RELAXED);
}

// Records sem as the last count seen in prev and returns the one before. Swaps
// only on a change: a write on every call would bounce prev's cache line
// between the threads making CUDA calls.
static inline uint16_t swapSem(std::atomic<uint16_t> &prev, uint16_t sem) {
  const uint16_t was = prev.load(std::memory_order_relaxed);
  return sem == was ? was : prev.exchange(sem, std::memory_order_acq_rel);
}

void PCSampling::emitMetadata() {
  // Re-emit stall_reason_map and cubin_loaded for late-attaching tracers.
  //
  // Re-emit whenever a probe's USDT semaphore count increases (a consumer
  // attached where none was), plus on a periodic refresh for attaches the
  // count doesn't show (see emitRefreshPeriodNs).

  const uint64_t nowNs = emitMetadataNowNs();
  const uint64_t lastRefresh = lastRefreshNs.load(std::memory_order_relaxed);
  const uint64_t refreshPeriodNs = emitRefreshPeriodNs();
  const bool refresh = (nowNs - lastRefresh) > refreshPeriodNs;
  if (refresh) {
    lastRefreshNs.store(nowNs, std::memory_order_relaxed);
    PLOG_DEBUG(kLogComponent, "metadata refresh (period %lu ms)",
               (unsigned long)(refreshPeriodNs / 1000000));
  }

  // Stall reason map (small, ~4KB) — no per-entry state needed.
  const uint16_t stallSem = readSem(parcagpu_stall_reason_map_semaphore);
  const uint16_t prevStall = swapSem(prevStallSem, stallSem);
  const bool stallJoin = stallSem > prevStall;
  if (stallReasonMap.data() && stallSem > 0 && (stallJoin || refresh)) {
    PARCAGPU_STALL_REASON_MAP(stallReasonMap.data(),
                              stallReasonMap.numEntries());
  }

  // Cubin loaded — re-fire all cubins on a consumer-join (count increase);
  // on a periodic refresh, re-fire only entries that have gone stale.
  const uint16_t cubinSem = readSem(parcagpu_cubin_loaded_semaphore);
  const uint16_t prevCubin = swapSem(prevCubinSem, cubinSem);
  const uint16_t fileSem = readSem(parcagpu_cubin_loaded_file_semaphore);
  const uint16_t prevFile = swapSem(prevCubinFileSem, fileSem);
  const bool cubinJoin = cubinSem > prevCubin || fileSem > prevFile;
  if ((cubinSem > 0 || fileSem > 0) && (cubinJoin || refresh)) {
    std::lock_guard<std::mutex> lock(contextMutex);
    for (auto &ref : loadedCubins) {
      if (cubinJoin || (nowNs - ref.lastEmittedNs) > refreshPeriodNs) {
        fireCubinLoaded(ref.crc, ref.data, ref.size);
        fireCubinLoadedFile(ref.crc, ref.data, ref.size, ref.path.c_str());
        ref.lastEmittedNs = nowNs;
      }
    }
  }

  // GPU config — same edge-on-consumer-join + stale-refresh pattern as cubins.
  const uint16_t cfgSem = readSem(parcagpu_gpu_config_semaphore);
  const uint16_t prevCfg = swapSem(prevConfigSem, cfgSem);
  const bool cfgJoin = cfgSem > prevCfg;
  if (cfgSem > 0 && (cfgJoin || refresh)) {
    std::lock_guard<std::mutex> lock(contextMutex);
    for (auto &ref : loadedConfigs) {
      if (cfgJoin || (nowNs - ref.lastEmittedNs) > refreshPeriodNs) {
        fireGpuConfig(ref.dev, ref.samplingFactor, ref.clockKHz, ref.smCount);
        ref.lastEmittedNs = nowNs;
      }
    }
  }
}

void PCSampling::collectData(CUcontext context) {
  uint32_t contextId = 0;
  if (!cachedContextId(context, &contextId))
    return;
  std::lock_guard<std::recursive_mutex> drain(drainMutex);

  if (!contextInitialized.contain(contextId) ||
      contextUnavailable.contain(contextId)) {
    PLOG_TRACE(kLogComponent,
               "Context %u not initialized or unavailable, skipping data "
               "collection",
               contextId);
    return;
  }

  auto *configureData = getConfigureData(contextId);
  PLOG_TRACE(kLogComponent,
             "Collecting PC sampling data for context %u (cfg total=%zu "
             "remaining=%zu)",
             contextId, configureData->pcSamplingData.totalNumPcs,
             configureData->pcSamplingData.remainingNumPcs);

  // Drain all available PCs in a loop. Each getData call returns at most
  // DataBufferPCCount (1024) PCs; a single sampling window can produce
  // tens of thousands. Failing to drain leaves data in CUPTI's internal
  // buffers, which eventually causes CUPTI_ERROR_OUT_OF_MEMORY (error 8).
  do {
    CUptiResult res = getPCSamplingData(context, &configureData->outputData);
    PLOG_TRACE(kLogComponent,
               "getData: res=%d output total=%zu remaining=%zu "
               "cfg total=%zu remaining=%zu",
               res, configureData->outputData.totalNumPcs,
               configureData->outputData.remainingNumPcs,
               configureData->pcSamplingData.totalNumPcs,
               configureData->pcSamplingData.remainingNumPcs);
    if (res == CUPTI_SUCCESS) {
      const auto &out = configureData->outputData;
      // CUPTI gives PC records only for modules it learned while PC
      // sampling was enabled on their context; it counts samples in any
      // other kernel as non-user and drops them. A context whose kernels
      // were all launched before PC sampling was set up then samples but
      // reports nothing: say so once, instead of failing silently.
      if (out.totalNumPcs == 0 && out.nonUsrKernelsTotalSamples > 0 &&
          !contextNonUserWarned.contain(contextId)) {
        contextNonUserWarned.insert(contextId);
        PLOG_WARN(0, kLogComponent,
                  "PC sampling on context %u: CUPTI attributes none of %lu "
                  "samples; their kernels' modules loaded before PC sampling "
                  "was set up, so CUPTI counts them as non-user kernels",
                  contextId, (unsigned long)out.nonUsrKernelsTotalSamples);
      }
      processPCSamplingData(configureData);
      continue;
    }
    if (res == CUPTI_ERROR_UNKNOWN) {
      // Another process already samples this GPU. CUPTI let enable/start
      // succeed but GetData fails and no samples will ever arrive. Stop
      // (unless we're nested inside stop(), which is stopping it anyway)
      // and don't start this context again.
      if (!contextUnavailable.contain(contextId)) {
        contextUnavailable.insert(contextId);
        PLOG_WARN(res, kLogComponent,
                  "PC sampling unavailable on context %u: GetData returned "
                  "CUPTI_ERROR_UNKNOWN (GPU likely sampled by another "
                  "process); disabled for this context",
                  contextId);
        agentCtlSetPCState(context, PARCAGPU_PC_UNAVAILABLE);
      }
      // Its window ends as usual (stop(), with the gate closed: not here,
      // under drainMutex); start() won't open another.
      break;
    }
    if (res == CUPTI_ERROR_OUT_OF_MEMORY) {
      // CUPTI's PC-sampling state for this context is wedged — stop+start
      // alone does NOT unwedge it (confirmed empirically: 7800 starts
      // produced 0 samples after the first OOM). The fix is a full reset:
      // disable + re-enable + re-configure (finalize() + initialize()), which
      // needs the gate closed and so can't happen here, under drainMutex:
      // prepare() does it before the context's next window.
      if (!contextNeedsReset.contain(contextId)) {
        PLOG_WARN(res, kLogComponent,
                  "PC sampling GetData on context %u: "
                  "CUPTI_ERROR_OUT_OF_MEMORY, samples lost; resetting before "
                  "its next window",
                  contextId);
        contextNeedsReset.insert(contextId);
      }
    }
    break;
  } while (configureData->outputData.remainingNumPcs > 0);
}

bool PCSampling::finalize(CUcontext context) {
  uint32_t contextId = 0;
  proton::cupti::getContextId<true>(context, &contextId);
  gate::Closed gate;
  if (!gate.ok())
    return false;
  std::lock_guard<std::recursive_mutex> drain(drainMutex);

  if (!contextInitialized.contain(contextId)) {
    // Clean up failed context tracking if applicable.
    contextFailed.erase(contextId);
    return true;
  }

  PLOG_DEBUG(kLogComponent, "Finalizing PC sampling for context %p", context);

  // Remove from the list first, so applyAgentConfig won't pick this context.
  // contextMutex is not held across the CUPTI calls below: a module
  // load callback takes it, and those calls can wait for other threads.
  {
    std::lock_guard<std::mutex> lock(contextMutex);
    initializedContextIds.erase(std::remove(initializedContextIds.begin(),
                                            initializedContextIds.end(),
                                            contextId),
                                initializedContextIds.end());
  }

  // Stop sampling if it was started on this context (and only then: other
  // contexts may be sampling too).
  {
    std::lock_guard<std::mutex> lock2(pcSamplingMutex);
    auto it = samplingContexts.find(context);
    if (it != samplingContexts.end()) {
      stopPCSampling(context);
      samplingContexts.erase(it);
      numSampling.fetch_sub(1, std::memory_order_release);
      gate::disown(context);
    }
  }

  // Drain all remaining PC data before disabling.
  auto *configureData = getConfigureData(contextId);
  do {
    if (getPCSamplingData(context, &configureData->outputData) !=
        CUPTI_SUCCESS) {
      break;
    }
    processPCSamplingData(configureData);
  } while (configureData->outputData.remainingNumPcs > 0);

  disablePCSampling(context);

  contextIdToConfigureData.erase(contextId);
  contextInitialized.erase(contextId);
  std::lock_guard<std::mutex> lock(contextMutex);
  releaseKernelActivity();
  return true;
}

// CUPTI kernel activity (CONCURRENT_KERNEL) while a context has PC sampling
// enabled costs vLLM and SGLang 50-75% of their throughput for the first ~15
// minutes, and still several percent after that: CUPTI's activity worker
// saturates a core and stops delivering buffers. With activity off while PC
// sampling is enabled, throughput stays within ~1% of PC sampling off. So
// kernel activity (kernel_executed, kernel_stats, activity_batch) pauses for
// the process from the first context set up for PC sampling until the last
// one is finalized (kernel_activity::Switch::hold). Called with contextMutex
// held.
void PCSampling::holdKernelActivity() {
  if (kernelActivityHolds++ > 0)
    return;
  kernel_activity::global().hold();
  PLOG_DEBUG(kLogComponent, "PC sampling: kernel activity held off");
}

void PCSampling::releaseKernelActivity() {
  if (kernelActivityHolds == 0 || --kernelActivityHolds > 0)
    return;
  kernel_activity::global().release();
  PLOG_DEBUG(kLogComponent, "PC sampling: kernel activity released");
}

void PCSampling::loadModule(const char *cubin, size_t cubinSize,
                            const std::string &path) {
  auto cubinCrc = getCubinCrc(cubin, cubinSize);

  if (cubinCrcToCubinData.contain(cubinCrc)) {
    // Increment reference count
    cubinCrcToCubinData[cubinCrc].second++;
    PLOG_DEBUG(kLogComponent, "Module 0x%lx loaded (refcount=%zu)", cubinCrc,
               cubinCrcToCubinData[cubinCrc].second);
    std::lock_guard<std::mutex> lock(contextMutex);
    for (auto &ref : loadedCubins)
      if (ref.crc == cubinCrc)
        ref.copies.push_back(cubin);
  } else {
    // New module — getCubinData after the contain() check so operator[]
    // doesn't auto-insert before we test.
    auto *cubinData = getCubinData(cubinCrc);
    cubinData->cubinCrc = cubinCrc;
    cubinData->cubinSize = cubinSize;
    cubinData->cubin = cubin;
    cubinCrcToCubinData[cubinCrc].second = 1;
    PLOG_DEBUG(kLogComponent, "Module 0x%lx loaded (new)", cubinCrc);
    const uint64_t emittedNs = emitMetadataNowNs();
    fireCubinLoaded(cubinCrc, cubin, cubinSize);
    fireCubinLoadedFile(cubinCrc, cubin, cubinSize, path.c_str());
    {
      std::lock_guard<std::mutex> lock(contextMutex);
      loadedCubins.push_back(
          {cubinCrc, cubin, cubinSize, emittedNs, path, {cubin}});
    }
  }
}

void PCSampling::unloadModule(const char *cubin, size_t cubinSize) {
  auto cubinCrc = getCubinCrc(cubin, cubinSize);

  if (!cubinCrcToCubinData.contain(cubinCrc))
    return;

  auto count = cubinCrcToCubinData[cubinCrc].second;
  if (count > 1) {
    cubinCrcToCubinData[cubinCrc].second = count - 1;
    PLOG_DEBUG(kLogComponent, "Module 0x%lx unloaded (refcount=%zu)", cubinCrc,
               count - 1);
    // The unloaded module's copy is freed: point at one still loaded.
    std::lock_guard<std::mutex> lock(contextMutex);
    for (auto &ref : loadedCubins) {
      if (ref.crc != cubinCrc)
        continue;
      auto it = std::find(ref.copies.begin(), ref.copies.end(), cubin);
      if (it != ref.copies.end())
        ref.copies.erase(it);
      if (!ref.copies.empty() && ref.data != ref.copies.front()) {
        ref.data = ref.copies.front();
        getCubinData(cubinCrc)->cubin = ref.data;
      }
    }
  } else {
    cubinCrcToCubinData.erase(cubinCrc);
    PLOG_DEBUG(kLogComponent, "Module 0x%lx unloaded (removed)", cubinCrc);
    fireCubinUnloaded(cubinCrc);
    {
      std::lock_guard<std::mutex> lock(contextMutex);
      loadedCubins.erase(std::remove_if(loadedCubins.begin(),
                                        loadedCubins.end(),
                                        [cubinCrc](const CubinRef &r) {
                                          return r.crc == cubinCrc;
                                        }),
                         loadedCubins.end());
      cubinCopies.erase(cubinCrc);
    }
  }
}

} // namespace parcagpu
