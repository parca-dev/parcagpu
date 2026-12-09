// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0
//
// Whether CUPTI kernel activity (CONCURRENT_KERNEL) is on. It records every
// kernel, which costs every launch, so it is on only while kernel_stats is
// wanted: the agent's PARCAGPU_FEATURE_KERNEL_STATS bit while it controls
// this process (else always), and a consumer attached to the kernel_stats
// probe. While it's off, launches the rate limiter samples are timed with
// CUDA events instead (event_timing.h).
//
// PC sampling holds it off whatever kernel_stats wants: activity while a
// context has PC sampling enabled costs vLLM and SGLang 50-75% of their
// throughput (pc_sampling.cpp).
#ifndef PARCAGPU_KERNEL_ACTIVITY_H_
#define PARCAGPU_KERNEL_ACTIVITY_H_

namespace parcagpu::kernel_activity {

// The activity callbacks are registered: activity may be turned on. Until
// then (or if registering failed) it stays off.
void setAvailable();

// Re-evaluates whether activity should be on and turns it on or off. Cheap
// when nothing changed. Called from callback housekeeping and when the
// agent's configuration changes.
void sync();

// PC sampling: hold activity off while any context has PC sampling enabled.
void hold();
void release();

// Whether activity is on: kernel timings come from CUPTI records, not
// events. One relaxed load.
bool on();

} // namespace parcagpu::kernel_activity

#endif // PARCAGPU_KERNEL_ACTIVITY_H_
