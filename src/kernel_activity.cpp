// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

#include "kernel_activity.h"

namespace parcagpu::kernel_activity {

namespace {
constexpr uint64_t kNever = UINT64_MAX;
std::atomic<uint32_t> g_nextShard{0};
} // namespace

Switch::Shard &Switch::shard() {
  // An int, not a destructible object: no thread-exit registration.
  thread_local int index = -1;
  if (index < 0)
    index =
        (int)(g_nextShard.fetch_add(1, std::memory_order_relaxed) % kShards);
  return shards_[index];
}

uint64_t Switch::recordedLaunches() const {
  const Launches l = launches();
  return l.recorded + l.graphRecorded;
}

Switch::Launches Switch::launches() const {
  Launches l;
  for (const auto &s : shards_) {
    l.all += s.all.load(std::memory_order_relaxed);
    l.recorded += s.recorded.load(std::memory_order_relaxed);
    l.graphAll += s.graphAll.load(std::memory_order_relaxed);
    l.graphRecorded += s.graphRecorded.load(std::memory_order_relaxed);
    l.graphDropped += s.graphDropped.load(std::memory_order_relaxed);
  }
  return l;
}

void Switch::init(SetFn set, bool on, uint64_t windowNs, uint64_t gapNs) {
  std::lock_guard<std::mutex> lock(mu_);
  set_ = set;
  windowNs_ = windowNs;
  gapNs_ = gapNs;
  dead_ = set == nullptr;
  epoch_.store(on ? 1 : 0, std::memory_order_seq_cst);
  nextNs_.store(0, std::memory_order_relaxed); // decide on the first call
}

void Switch::update(uint64_t now, Inputs in) {
  std::unique_lock<std::mutex> lock(mu_, std::try_to_lock);
  if (!lock.owns_lock())
    return; // another thread is deciding
  decideLocked(now, in);
}

void Switch::decideLocked(uint64_t now, Inputs in) {
  inputs_.store(pack(in), std::memory_order_relaxed);
  bool on = epoch_.load(std::memory_order_relaxed) & 1;
  if (dead_ || holds_ > 0 || !in.consumer) {
    windowed_ = inGap_ = false;
    if (on)
      turnOffLocked();
    // Until an input changes or release(): both make the next call decide.
    nextNs_.store(kNever, std::memory_order_relaxed);
    return;
  }
  if (in.always || gapNs_ == 0) {
    windowed_ = inGap_ = false;
    if (!on && !turnOnLocked(now)) {
      nextNs_.store(now + kRetryNs, std::memory_order_relaxed);
      return;
    }
    nextNs_.store(kNever, std::memory_order_relaxed);
    return;
  }
  // Kernel activity stays on while a forced recording is under way
  // (forceRecord).
  if (uint32_t forced = forcedId_.load(std::memory_order_relaxed)) {
    if (now < forcedUntil_) {
      nextNs_.store(forcedUntil_, std::memory_order_relaxed);
      return;
    }
    forcedId_.compare_exchange_strong(forced, 0); // its EXIT never came
  }
  if (!windowed_ && on) {
    // Windows just started: this is one.
    windowStart_ = now;
    windowLaunches_ = recordedLaunches();
  }
  windowed_ = true;
  if (on) {
    if (now - windowStart_ < windowNs_) {
      nextNs_.store(windowStart_ + windowNs_, std::memory_order_relaxed);
      return;
    }
    if (recordedLaunches() - windowLaunches_ < kMinWindowLaunches) {
      nextNs_.store(now + kRecheckNs, std::memory_order_relaxed);
      return;
    }
    turnOffLocked();
    inGap_ = true;
    gapEnd_ = now + gapNs_;
    nextNs_.store(gapEnd_, std::memory_order_relaxed);
    return;
  }
  // Off: in a gap, or it was off for another reason (a window opens now).
  if (inGap_ && now < gapEnd_) {
    nextNs_.store(gapEnd_, std::memory_order_relaxed);
    return;
  }
  inGap_ = false;
  if (!turnOnLocked(now)) {
    nextNs_.store(now + kRetryNs, std::memory_order_relaxed);
    return;
  }
  nextNs_.store(now + windowNs_, std::memory_order_relaxed);
}

void Switch::forceRecord(uint64_t now, Inputs in, uint32_t correlationId) {
  if (correlationId == 0 || forcedId_.load(std::memory_order_relaxed) != 0)
    return; // this launch is already recorded, or another one is
  std::unique_lock<std::mutex> lock(mu_, std::try_to_lock);
  if (!lock.owns_lock())
    return;
  if (dead_ || holds_ > 0 || !in.consumer || !windowed_ ||
      pack(in) != inputs_.load(std::memory_order_relaxed) ||
      forcedId_.load(std::memory_order_relaxed) != 0)
    return; // off for another reason than a gap, or about to change
  if (!(epoch_.load(std::memory_order_relaxed) & 1)) {
    // In a gap: a window opens now. A window that is open stays as it is,
    // not started over, and is only kept open until this launch's EXIT.
    if (!turnOnLocked(now))
      return;
    inGap_ = false;
  }
  forcedUntil_ = now + windowNs_;
  forcedId_.store(correlationId, std::memory_order_relaxed);
  nextNs_.store(forcedUntil_, std::memory_order_relaxed);
}

bool Switch::turnOnLocked(uint64_t now) {
  if (!set_(true))
    return false;
  windowStart_ = now;
  windowLaunches_ = recordedLaunches();
  // After cuptiActivityEnable: a launch that reads the new (odd) epoch at
  // its ENTER is recorded.
  epoch_.fetch_add(1, std::memory_order_seq_cst);
  return true;
}

void Switch::turnOffLocked() {
  // Before cuptiActivityDisable: a launch that still reads its ENTER's epoch
  // at its EXIT finished before the disable began.
  epoch_.fetch_add(1, std::memory_order_seq_cst);
  set_(false);
}

void Switch::hold() {
  std::lock_guard<std::mutex> lock(mu_);
  if (holds_++ > 0)
    return;
  windowed_ = inGap_ = false;
  if (epoch_.load(std::memory_order_relaxed) & 1)
    turnOffLocked();
  nextNs_.store(kNever, std::memory_order_relaxed);
}

void Switch::release() {
  std::lock_guard<std::mutex> lock(mu_);
  if (holds_ == 0 || --holds_ > 0)
    return;
  nextNs_.store(0, std::memory_order_relaxed);
}

void Switch::shutdown() {
  std::lock_guard<std::mutex> lock(mu_);
  dead_ = true;
  if (epoch_.load(std::memory_order_relaxed) & 1)
    epoch_.fetch_add(1, std::memory_order_seq_cst);
  nextNs_.store(kNever, std::memory_order_relaxed);
}

Switch &global() {
  static Switch s;
  return s;
}

} // namespace parcagpu::kernel_activity
