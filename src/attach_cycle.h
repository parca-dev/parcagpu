// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

// Decides when parcagpu detaches CUPTI between attached periods, and
// estimates the launches it misses while detached.

#ifndef PARCAGPU_ATTACH_CYCLE_H_
#define PARCAGPU_ATTACH_CYCLE_H_

#include <cstdint>

namespace parcagpu {

// Once a process has subscribed to CUPTI, enabled launch callbacks and
// enabled kernel activity, CUPTI adds host time to every kernel launch, and
// most of that cost stays after the callbacks and kernel activity are
// disabled again: only cuptiFinalize removes it. A process launching a few
// thousand kernels per second per thread loses 10-20% of its throughput to
// it. So parcagpu attaches CUPTI for attachNs, then detaches it
// (cuptiFinalize) for detachNs, and so on: launches made while detached cost
// nothing, and those made while attached are a time sample of all of them.
//
// Launches are counted only while attached. At each attach, those made while
// detached are estimated from the launch rate of the last attached period,
// so that kernel_stats scale up to every launch (kernel_activity::Switch).
//
// Not thread-safe: the release thread owns it, apart from onDetached, which
// the launching thread that detaches calls while the release thread waits
// for it (detached() stays false until then).
class AttachCycle {
public:
  // Launch counts, kernel launches and graph launches apart.
  struct Launches {
    uint64_t eager = 0;
    uint64_t graph = 0;
  };

  // A detachNs of 0 keeps CUPTI attached. now: when CUPTI attached.
  void init(uint64_t attachNs, uint64_t detachNs, uint64_t now,
            Launches launches) {
    attachNs_ = attachNs;
    detachNs_ = detachNs;
    attachedAt_ = now;
    atAttach_ = launches;
  }

  bool enabled() const { return detachNs_ > 0 && attachNs_ > 0; }
  uint64_t attachNs() const { return attachNs_; }
  uint64_t detachNs() const { return detachNs_; }

  // The attached period is over: detach at the next launch.
  bool detachDue(uint64_t now) const {
    return enabled() && now - attachedAt_ >= attachNs_;
  }

  // Detached at now, with these launch counts: the rate to estimate the
  // launches made while detached from.
  void onDetached(uint64_t now, Launches launches) {
    const uint64_t ns = now - attachedAt_;
    eagerPerSec_ = ns ? double(launches.eager - atAttach_.eager) * 1e9 / ns : 0;
    graphPerSec_ = ns ? double(launches.graph - atAttach_.graph) * 1e9 / ns : 0;
    detachedAt_ = now;
  }

  // The detached period is over: attach again.
  bool attachDue(uint64_t now) const { return now - detachedAt_ >= detachNs_; }

  // Attached again at now, with these launch counts. Returns the launches
  // estimated to have been made while detached, which the caller adds to the
  // counts (kernel_activity::Switch::addUnseen).
  Launches onAttached(uint64_t now, Launches launches) {
    const double secs = double(now - detachedAt_) / 1e9;
    const Launches unseen{uint64_t(eagerPerSec_ * secs + 0.5),
                          uint64_t(graphPerSec_ * secs + 0.5)};
    attachedAt_ = now;
    atAttach_ = {launches.eager + unseen.eager, launches.graph + unseen.graph};
    return unseen;
  }

private:
  uint64_t attachNs_ = 0;
  uint64_t detachNs_ = 0;
  uint64_t attachedAt_ = 0;
  uint64_t detachedAt_ = 0;
  Launches atAttach_;
  double eagerPerSec_ = 0;
  double graphPerSec_ = 0;
};

} // namespace parcagpu

#endif // PARCAGPU_ATTACH_CYCLE_H_
