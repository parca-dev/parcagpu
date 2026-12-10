// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

#include "event_timing.h"

#include <atomic>
#include <cuda.h>
#include <deque>
#include <exception>
#include <mutex>
#include <vector>

#include "graph_names.h"
#include "log.h"
#include "probes.h"

#include "Driver/Dispatch.h"
#include "Driver/GPU/CuptiApi.h"

namespace proton::cuda {
// The event calls, in their own dispatch table so a driver without one of
// them (the mock) fails here alone.
struct ExternLibCudaEvents : public ExternLibBase {
  using RetType = CUresult;
  static constexpr const char *name = "libcuda.so.1";
  static constexpr RetType success = CUDA_SUCCESS;
  static inline void *lib = nullptr;
};
template <bool C> CUresult evCreate(CUevent *, unsigned int);
template <bool C> CUresult evDestroy(CUevent);
template <bool C> CUresult evRecord(CUevent, CUstream);
template <bool C> CUresult evQuery(CUevent);
template <bool C> CUresult evElapsed(float *, CUevent, CUevent);
template <bool C> CUresult evStreamCreate(CUstream *, unsigned int);
template <bool C>
CUresult evStreamIsCapturing(CUstream, CUstreamCaptureStatus *);
template <bool C> CUresult evExchangeCaptureMode(CUstreamCaptureMode *);
DEFINE_DISPATCH(ExternLibCudaEvents, evCreate, cuEventCreate, CUevent *,
                unsigned int)
DEFINE_DISPATCH(ExternLibCudaEvents, evDestroy, cuEventDestroy_v2, CUevent)
DEFINE_DISPATCH(ExternLibCudaEvents, evRecord, cuEventRecord, CUevent, CUstream)
DEFINE_DISPATCH(ExternLibCudaEvents, evQuery, cuEventQuery, CUevent)
DEFINE_DISPATCH(ExternLibCudaEvents, evElapsed, cuEventElapsedTime, float *,
                CUevent, CUevent)
DEFINE_DISPATCH(ExternLibCudaEvents, evStreamCreate, cuStreamCreate, CUstream *,
                unsigned int)
DEFINE_DISPATCH(ExternLibCudaEvents, evStreamIsCapturing, cuStreamIsCapturing,
                CUstream, CUstreamCaptureStatus *)
DEFINE_DISPATCH(ExternLibCudaEvents, evExchangeCaptureMode,
                cuThreadExchangeStreamCaptureMode, CUstreamCaptureMode *)
} // namespace proton::cuda

namespace proton::cupti {
template <bool C> CUptiResult evTimestamp(uint64_t *);
DEFINE_DISPATCH(ExternLibCupti, evTimestamp, cuptiGetTimestamp, uint64_t *)
template <bool C>
CUptiResult evStreamId(CUcontext, CUstream, uint8_t, uint32_t *);
DEFINE_DISPATCH(ExternLibCupti, evStreamId, cuptiGetStreamIdEx, CUcontext,
                CUstream, uint8_t, uint32_t *)
} // namespace proton::cupti

void parcagpuActivityBatch(const void **ptrs, uint32_t count); // cupti.cpp

namespace parcagpu::event_timing {

namespace {

constexpr const char *kLogComponent = "event_timing";

// Launches recorded and not yet complete. Past this, sampled launches go
// untimed until some complete (a stalled stream can't pile up events).
constexpr size_t kMaxPending = 1024;
// Anchors are re-recorded this often per context so the float milliseconds
// of cuEventElapsedTime stay precise (~0.5 us at 0.5 s); a ring keeps the
// older ones valid for launches still pending.
constexpr uint64_t kAnchorPeriodNs = 500'000'000;
constexpr int kAnchors = 8;
// Completed launches reaped per call, so one call stays short.
constexpr int kReapBudget = 16;

struct Pair {
  CUcontext ctx = nullptr;
  CUevent start = nullptr;
  CUevent end = nullptr;
};

struct Anchor {
  CUevent ev = nullptr;
  uint64_t ns = 0; // cuptiGetTimestamp just after the record returned
};

struct CtxAnchors {
  CUcontext ctx = nullptr;
  CUstream stream = nullptr;
  Anchor ring[kAnchors];
  int next = 0;
  int cur = -1;
};

struct Pending {
  Pair ev;
  Anchor anchor;
  uint64_t enterNs; // launch API ENTER: CUPTI's "queued"
  uint32_t correlationId;
  uint32_t deviceId;
  uint32_t streamId;
  uint32_t graphId; // 0 for a kernel launch
  const char *name;
};

std::mutex g_mu;
std::vector<CtxAnchors> g_anchors; // under g_mu
std::deque<Pending> g_pending;     // under g_mu; recorded, not yet complete
std::vector<Pair> g_free;          // under g_mu; reusable pairs
std::atomic<size_t> g_pendingCount{0};
// Cleared for good when the driver lacks the event API.
std::atomic<bool> g_available{true};
std::atomic<uint64_t> g_timed{0}, g_dropped{0};

// The launch begin() accepted on this thread, until its driver EXIT.
thread_local Pending t_launch;
thread_local CUstream t_stream = nullptr;
thread_local bool t_begun = false;
// Recorded at the driver EXIT, reported at the outermost EXIT.
thread_local uint32_t t_timedCorr = 0;

// This thread's driver calls in relaxed capture mode while in scope: in the
// default global mode, a call like cuEventQuery during another thread's
// capture invalidates that capture.
class RelaxedCapture {
public:
  RelaxedCapture() {
    mode_ = CU_STREAM_CAPTURE_MODE_RELAXED;
    ok_ = proton::cuda::evExchangeCaptureMode<false>(&mode_) == CUDA_SUCCESS;
  }
  ~RelaxedCapture() {
    if (ok_)
      proton::cuda::evExchangeCaptureMode<false>(&mode_);
  }
  RelaxedCapture(const RelaxedCapture &) = delete;
  RelaxedCapture &operator=(const RelaxedCapture &) = delete;

private:
  CUstreamCaptureMode mode_;
  bool ok_ = false;
};

uint64_t cuptiNow() {
  uint64_t t = 0;
  proton::cupti::evTimestamp<false>(&t);
  return t;
}

// The launch's stream, and whether it's a per-thread default stream build.
bool streamOf(const CUpti_CallbackData *cb, CUpti_CallbackId cbid,
              CUstream *out, bool *perThread) {
  const void *p = cb->functionParams;
  if (!p)
    return false;
  *perThread = false;
  switch (cbid) {
  case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz:
    *perThread = true;
    [[fallthrough]];
  case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel:
    *out = static_cast<const cuLaunchKernel_params *>(p)->hStream;
    return true;
  case CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz:
    *perThread = true;
    [[fallthrough]];
  case CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel:
    *out = static_cast<const cuLaunchCooperativeKernel_params *>(p)->hStream;
    return true;
  case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz:
    *perThread = true;
    [[fallthrough]];
  case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx: {
    const CUlaunchConfig *c =
        static_cast<const cuLaunchKernelEx_params *>(p)->config;
    if (!c)
      return false;
    *out = c->hStream;
    return true;
  }
  case CUPTI_DRIVER_TRACE_CBID_cuLaunch:
  case CUPTI_DRIVER_TRACE_CBID_cuLaunchGrid:
    *out = nullptr; // the legacy default stream
    return true;
  case CUPTI_DRIVER_TRACE_CBID_cuLaunchGridAsync:
    *out = static_cast<const cuLaunchGridAsync_params *>(p)->hStream;
    return true;
  case CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz:
    *perThread = true;
    [[fallthrough]];
  case CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch:
    *out = static_cast<const cuGraphLaunch_params *>(p)->hStream;
    return true;
  default:
    // cuLaunchCooperativeKernelMultiDevice: many streams, not timed.
    return false;
  }
}

void destroyPair(const Pair &p) {
  // Safe with work outstanding: the driver frees the event once it's done.
  if (p.start)
    proton::cuda::evDestroy<false>(p.start);
  if (p.end)
    proton::cuda::evDestroy<false>(p.end);
}

// A spare pair for ctx, or a new one (the context is current in the launch
// callback). Called with g_mu held.
bool getPair(CUcontext ctx, Pair *out) {
  for (size_t i = 0; i < g_free.size(); i++) {
    if (g_free[i].ctx == ctx) {
      *out = g_free[i];
      g_free[i] = g_free.back();
      g_free.pop_back();
      return true;
    }
  }
  // Default events: timing on. Blocking sync isn't needed; we only query.
  Pair p{ctx, nullptr, nullptr};
  if (proton::cuda::evCreate<false>(&p.start, CU_EVENT_DEFAULT) !=
          CUDA_SUCCESS ||
      proton::cuda::evCreate<false>(&p.end, CU_EVENT_DEFAULT) != CUDA_SUCCESS) {
    destroyPair(p);
    return false;
  }
  *out = p;
  return true;
}

// The current anchor for ctx, recording a new one when the current one is
// older than kAnchorPeriodNs. Called with g_mu held.
bool currentAnchor(CUcontext ctx, uint64_t now, Anchor *out) {
  CtxAnchors *ca = nullptr;
  for (auto &a : g_anchors)
    if (a.ctx == ctx)
      ca = &a;
  if (!ca) {
    CtxAnchors n;
    n.ctx = ctx;
    // Non-blocking: no implicit sync with the legacy default stream, so the
    // anchor never waits for (or delays) the application's work.
    if (proton::cuda::evStreamCreate<false>(
            &n.stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS)
      return false;
    for (auto &r : n.ring) {
      if (proton::cuda::evCreate<false>(&r.ev, CU_EVENT_DEFAULT) !=
          CUDA_SUCCESS) {
        for (auto &d : n.ring)
          if (d.ev)
            proton::cuda::evDestroy<false>(d.ev);
        // The stream is left to the context: no cuStreamDestroy here.
        return false;
      }
    }
    g_anchors.push_back(n);
    ca = &g_anchors.back();
  }
  if (ca->cur < 0 || now - ca->ring[ca->cur].ns > kAnchorPeriodNs) {
    Anchor &a = ca->ring[ca->next];
    if (proton::cuda::evRecord<false>(a.ev, ca->stream) == CUDA_SUCCESS) {
      a.ns = cuptiNow();
      ca->cur = ca->next;
      ca->next = (ca->next + 1) % kAnchors;
    } else if (ca->cur < 0) {
      return false;
    }
  }
  *out = ca->ring[ca->cur];
  return true;
}

// Whether the anchor is still the one recorded for it: the ring reuses its
// events every kAnchors periods. Called with g_mu held.
bool anchorLive(CUcontext ctx, const Anchor &a) {
  for (const auto &ca : g_anchors)
    if (ca.ctx == ctx)
      for (const auto &r : ca.ring)
        if (r.ev == a.ev)
          return r.ns == a.ns;
  return false;
}

void fire(const Pending &p, uint64_t startNs, uint64_t endNs) {
  PARCAGPU_KERNEL_EXECUTED(startNs, endNs, p.correlationId, p.deviceId,
                           p.streamId, p.graphId, 0, p.name);
  // parca-agent prefers activity_batch to kernel_executed: hand it a record
  // shaped like CUPTI's.
  CUpti_ActivityKernel5 rec{};
  rec.kind = CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL;
  rec.start = startNs;
  rec.end = endNs;
  rec.queued = p.enterNs;
  rec.submitted = startNs;
  rec.correlationId = p.correlationId;
  rec.deviceId = p.deviceId;
  rec.streamId = p.streamId;
  rec.graphId = p.graphId;
  rec.name = p.name;
  const void *ptr = &rec;
  parcagpuActivityBatch(&ptr, 1);
}

// The driver lacks part of the event API (Dispatch throws for a missing
// symbol): stop trying. Shouldn't happen: every call here predates the
// oldest driver and CUPTI parcagpu supports. No fallback to kernel activity,
// just the warning.
void unavailable(const std::exception &e) {
  if (g_available.exchange(false))
    PLOG_WARN(0, kLogComponent,
              "CUDA event API unavailable, kernel timings need kernel "
              "activity: %s",
              e.what());
}

} // namespace

bool begin(const CUpti_CallbackData *cb, CUpti_CallbackId cbid,
           uint32_t deviceId) {
  if (!g_available.load(std::memory_order_relaxed) ||
      g_pendingCount.load(std::memory_order_relaxed) >= kMaxPending)
    return false;
  try {
    CUstream s;
    bool perThread;
    if (!streamOf(cb, cbid, &s, &perThread))
      return false;
    RelaxedCapture relaxed;
    CUstreamCaptureStatus cs = CU_STREAM_CAPTURE_STATUS_NONE;
    if (proton::cuda::evStreamIsCapturing<false>(s, &cs) != CUDA_SUCCESS ||
        cs != CU_STREAM_CAPTURE_STATUS_NONE)
      return false;
    const uint64_t enterNs = cuptiNow();
    Pending p{};
    {
      std::lock_guard<std::mutex> lk(g_mu);
      if (!currentAnchor(cb->context, enterNs, &p.anchor) ||
          !getPair(cb->context, &p.ev))
        return false;
    }
    if (proton::cuda::evRecord<false>(p.ev.start, s) != CUDA_SUCCESS) {
      std::lock_guard<std::mutex> lk(g_mu);
      g_free.push_back(p.ev);
      return false;
    }
    uint32_t streamId = 0;
    proton::cupti::evStreamId<false>(cb->context, s, perThread ? 1 : 0,
                                     &streamId);
    p.enterNs = enterNs;
    p.correlationId = cb->correlationId;
    p.deviceId = deviceId;
    p.streamId = streamId;
    if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch ||
        cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz) {
      // symbolName isn't valid for a graph launch: name it after the graph
      // (graph_names.h), else after the call.
      const auto n = graph_names::forExec(
          static_cast<const cuGraphLaunch_params *>(cb->functionParams)
              ->hGraph);
      p.name = n.name ? n.name : cb->functionName;
      p.graphId = n.name ? n.id : 1;
    } else {
      p.name = cb->symbolName ? cb->symbolName : cb->functionName;
    }
    t_launch = p;
    t_stream = s;
    t_begun = true;
    return true;
  } catch (const std::exception &e) {
    unavailable(e);
    return false;
  }
}

void end(const CUpti_CallbackData *cb) {
  if (!t_begun || cb->correlationId != t_launch.correlationId)
    return;
  t_begun = false;
  try {
    const bool launched =
        cb->functionReturnValue &&
        *static_cast<const CUresult *>(cb->functionReturnValue) == CUDA_SUCCESS;
    RelaxedCapture relaxed;
    if (!launched || proton::cuda::evRecord<false>(t_launch.ev.end, t_stream) !=
                         CUDA_SUCCESS) {
      // The start event may still be outstanding: let the driver free the
      // pair when it's done rather than reuse it.
      destroyPair(t_launch.ev);
      g_dropped.fetch_add(1, std::memory_order_relaxed);
      return;
    }
    {
      std::lock_guard<std::mutex> lk(g_mu);
      g_pending.push_back(t_launch);
      g_pendingCount.store(g_pending.size(), std::memory_order_relaxed);
    }
    t_timedCorr = t_launch.correlationId;
  } catch (const std::exception &e) {
    unavailable(e);
  }
}

bool takeTimed(uint32_t correlationId) {
  if (t_timedCorr == 0 || t_timedCorr != correlationId)
    return false;
  t_timedCorr = 0;
  return true;
}

void reap() {
  if (g_pendingCount.load(std::memory_order_relaxed) == 0)
    return;
  std::unique_lock<std::mutex> lk(g_mu, std::try_to_lock);
  if (!lk.owns_lock())
    return; // another thread is reaping
  try {
    RelaxedCapture relaxed;
    // Launches complete roughly in order per stream; look a few entries deep
    // since the queue interleaves streams.
    int looked = 0;
    for (auto it = g_pending.begin();
         it != g_pending.end() && looked < kReapBudget;) {
      looked++;
      const CUresult q = proton::cuda::evQuery<false>(it->ev.end);
      if (q == CUDA_ERROR_NOT_READY) {
        ++it;
        continue;
      }
      float ms = 0, startMs = 0;
      const bool ok = q == CUDA_SUCCESS &&
                      proton::cuda::evElapsed<false>(
                          &ms, it->ev.start, it->ev.end) == CUDA_SUCCESS &&
                      ms >= 0;
      // The anchor was recorded on an idle stream before the start event,
      // so it has completed if the end event has.
      const bool anchored =
          ok && anchorLive(it->ev.ctx, it->anchor) &&
          proton::cuda::evElapsed<false>(&startMs, it->anchor.ev,
                                         it->ev.start) == CUDA_SUCCESS;
      if (ok && anchored && startMs >= 0) {
        const uint64_t durNs = (uint64_t)((double)ms * 1e6);
        const uint64_t startNs =
            it->anchor.ns + (int64_t)((double)startMs * 1e6);
        fire(*it, startNs, startNs + durNs);
        g_timed.fetch_add(1, std::memory_order_relaxed);
        g_free.push_back(it->ev);
      } else {
        // Not timeable (an error, or an anchor overwritten while the launch
        // waited): don't reuse events in an unknown state.
        destroyPair(it->ev);
        g_dropped.fetch_add(1, std::memory_order_relaxed);
      }
      it = g_pending.erase(it);
    }
    g_pendingCount.store(g_pending.size(), std::memory_order_relaxed);
  } catch (const std::exception &e) {
    unavailable(e);
  }
}

void contextDestroying(CUcontext ctx) {
  // The context's events and our stream on it go with it: forget them
  // without destroying them.
  std::lock_guard<std::mutex> lk(g_mu);
  for (size_t i = 0; i < g_anchors.size();) {
    if (g_anchors[i].ctx == ctx) {
      g_anchors[i] = g_anchors.back();
      g_anchors.pop_back();
    } else {
      i++;
    }
  }
  for (size_t i = 0; i < g_free.size();) {
    if (g_free[i].ctx == ctx) {
      g_free[i] = g_free.back();
      g_free.pop_back();
    } else {
      i++;
    }
  }
  for (auto it = g_pending.begin(); it != g_pending.end();) {
    if (it->ev.ctx == ctx) {
      g_dropped.fetch_add(1, std::memory_order_relaxed);
      it = g_pending.erase(it);
    } else {
      ++it;
    }
  }
  g_pendingCount.store(g_pending.size(), std::memory_order_relaxed);
}

uint64_t timedCount() { return g_timed.load(std::memory_order_relaxed); }
uint64_t droppedCount() { return g_dropped.load(std::memory_order_relaxed); }

} // namespace parcagpu::event_timing
