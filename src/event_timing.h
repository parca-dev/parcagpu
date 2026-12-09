// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0
//
// Kernel timings from CUDA events, the default while CUPTI kernel activity is
// off (see kernel_activity.h). A launch that the rate limiter samples gets a
// pair of events on its stream: start recorded at the launch API's ENTER,
// end at its EXIT. Their GPU times become a kernel record with the same
// shape as CUPTI's, fired through kernel_executed and activity_batch. Only
// sampled launches cost anything; CUPTI activity costs every kernel.
//
// Absolute GPU times come from a per-context anchor event recorded on a
// stream of our own at a known CUPTI timestamp: start = anchor time +
// elapsed(anchor, start event). Times are a few microseconds early (the GPU
// writes the anchor after cuEventRecord returns).
//
// Record fields: start = the start event's time (the GPU reached the launch);
// end = start + elapsed(start, end); queued = cuptiGetTimestamp at the launch
// ENTER; submitted = start, which is what CUPTI's submitted measures (when
// the GPU picked the launch up). A graph launch is one record for the whole
// graph, named after the launch API, with graphId 1.
//
// Never on a stream being captured: a capture in progress anywhere skips
// sampling (the caller checks its capture count), each sampled stream is
// checked with cuStreamIsCapturing, and every driver call made here runs in
// relaxed capture mode so it can't invalidate another thread's global-mode
// capture.
#ifndef PARCAGPU_EVENT_TIMING_H_
#define PARCAGPU_EVENT_TIMING_H_

#include <cstdint>
#include <cupti.h>

namespace parcagpu::event_timing {

// Driver launch ENTER for a launch the rate limiter sampled: record the start
// event on its stream. Returns false (nothing recorded) if the launch can't
// be timed: an unsupported launch API, a capturing stream, too many launches
// still pending, or the driver lacks the event API.
bool begin(const CUpti_CallbackData *cb, CUpti_CallbackId cbid,
           uint32_t deviceId);

// Driver launch EXIT: record the end event for the launch begin() accepted
// on this thread, if this is it.
void end(const CUpti_CallbackData *cb);

// Whether the launch with this correlation id was event-timed on this thread
// and not yet reported; true once per launch. The runtime EXIT of a launch
// that went through the runtime API, else the driver EXIT, reports it.
bool takeTimed(uint32_t correlationId);

// Poll completed launches and fire their records. Cheap when nothing is
// pending; never blocks on another thread.
void reap();

// The context is being destroyed: forget its anchors, spare events and
// pending launches. A later context can reuse the handle.
void contextDestroying(CUcontext ctx);

// Counters for the startup and debug logs.
uint64_t timedCount();
uint64_t droppedCount();

} // namespace parcagpu::event_timing

#endif // PARCAGPU_EVENT_TIMING_H_
