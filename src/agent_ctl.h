// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef AGENT_CTL_H_
#define AGENT_CTL_H_

#include <cstdint>
#include <functional>

#include <cuda.h>

namespace parcagpu {

// Runtime control by parca-agent over procctl; the schema is in
// parcagpu_ctl.h. Every function is a no-op when the channel could not be set
// up, and parcagpu then runs on its environment variables alone.

// Creates the procctl region. Call once, early in initialization.
void agentCtlInit();

// True when the agent channel is up.
bool agentCtlReady();

// Applies a configuration change: must call commit(), which makes the new
// configuration current, and stop whatever it no longer allows, before it
// returns true; the change is acked after. False: not done yet (the PC
// sampling gate didn't close); later polls apply it again, without an ack
// until it's done. Called from agentCtlPoll, on the release thread.
using AgentApplyFn = bool (*)(const std::function<void()> &commit);

// Called on the release thread every tick, outside any CUDA call: for work
// that must not run inside one (such as attaching CUPTI again).
using AgentTickFn = void (*)();

// Sets the apply function and starts the release thread: every 100 ms it picks
// up and applies the agent's configuration, so a change (above all, giving up
// a GPU) takes effect even while the application makes no CUDA calls, then
// calls tick. Only this thread applies changes: applying one may wait for the
// GPU (disabling PC sampling), which an application thread must not do.
void agentCtlStart(AgentApplyFn apply, AgentTickFn tick);

// Stops the release thread. Call before tearing down.
void agentCtlShutdown();

// Picks up a new configuration from the agent and applies it. The release
// thread calls it every tick.
void agentCtlPoll();

// Turns the configuration off once the agent's lease has expired, and back on
// when it recovers. Lease expiry is a matter of seconds, so the release thread
// checks it every tick rather than every CUDA call.
void agentCtlCheckLease();

// Adds ctx's device to the device table reported to the agent. Call from
// CONTEXT_CREATED.
void agentCtlAddContext(CUcontext ctx);

// The agent's configuration. Inactive when the agent sent none or its lease
// expired; the environment decides then. gen counts configuration changes.
struct AgentConfig {
  bool active = false;
  uint32_t devices = 0; // parcagpu_ctl_config.pc_sampling_devices
  uint32_t factor = 0;
  uint32_t windowMs = 0;
  uint32_t gapMs = 0;
  uint32_t rateLimit = 0; // launch probe rate limits; 0 = the environment's
  uint32_t graphRateLimit = 0;
  uint32_t features = 0;   // PARCAGPU_FEATURE_*
  uint32_t hwBufferMB = 0; // PC sampling hardware buffer, MB; 0 = environment's
  uint32_t metadataRefreshMs = 0;   // 0 = the environment's
  uint32_t blockingThresholdUs = 0; // 0 = the environment's
};
AgentConfig agentCtlConfig();
uint64_t agentCtlGeneration();

// The agent's metadata refresh period, ms; 0 while inactive or not set (the
// environment decides then). One atomic load.
uint32_t agentCtlMetadataRefreshMs();

// The agent's cuda_blocking_call threshold, us; 0 while inactive or not set
// (the environment decides then). One atomic load.
uint32_t agentCtlBlockingThresholdUs();

// Whether ctx may PC sample: the agent's configuration if active, else
// envDefault.
bool agentCtlAllows(CUcontext ctx, bool envDefault);

// Whether optional instrumentation feature (PARCAGPU_FEATURE_*) is on: the
// agent's bit if active, else envDefault. One atomic load.
bool agentCtlFeature(uint32_t feature, bool envDefault);

// The features the environment turns on, reported as in effect while no agent
// controls the process.
void agentCtlSetEnvFeatures(uint32_t features);

// The environment's launch probe rate limits, reported as in effect while the
// agent sets none.
void agentCtlSetEnvRateLimits(uint32_t rateLimit, uint32_t graphRateLimit);

// The environment's PC sampling hardware buffer size, MB (0 = CUPTI's
// default), reported as in effect while the agent sets none.
void agentCtlSetEnvHWBuffer(uint32_t mb);

// Reported state, per device: pc_capable, and for ctx's device its PC
// sampling state (PARCAGPU_PC_*) and applied sampling factor.
void agentCtlSetCapable(bool capable);
void agentCtlSetPCState(CUcontext ctx, uint32_t state);
void agentCtlSetFactor(CUcontext ctx, uint32_t factor);

// Marks this thread as inside parcagpu for its lifetime: the CUPTI callbacks
// of the driver calls parcagpu itself makes (a context push, a synchronize)
// then only pass the gate. They must not re-enter the callback handler, which
// takes locks the caller may hold.
class InternalScope {
public:
  InternalScope();
  ~InternalScope();
  InternalScope(const InternalScope &) = delete;
  InternalScope &operator=(const InternalScope &) = delete;
  static bool active();

private:
  bool prev_;
};

// Makes ctx current on this thread for CUPTI calls on it, and undoes that.
bool agentCtlPushContext(CUcontext ctx);
void agentCtlPopContext();

} // namespace parcagpu

#endif // AGENT_CTL_H_
