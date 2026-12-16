// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

#include "graph_launches.h"

#include <algorithm>
#include <vector>

namespace parcagpu {

namespace {

constexpr uint64_t kExpirePeriodNs = 1'000'000'000ULL;

// Drops entries older than cutoff, then the oldest half if still too many.
template <typename Map, typename Ns>
void trim(Map &m, uint64_t cutoff, size_t max, Ns ns) {
  for (auto it = m.begin(); it != m.end();)
    it = ns(it->second) < cutoff ? m.erase(it) : std::next(it);
  if (m.size() <= max)
    return;
  std::vector<uint64_t> times;
  times.reserve(m.size());
  for (const auto &e : m)
    times.push_back(ns(e.second));
  auto mid = times.begin() + times.size() / 2;
  std::nth_element(times.begin(), mid, times.end());
  const uint64_t keepFrom = *mid;
  for (auto it = m.begin(); it != m.end();)
    it = ns(it->second) < keepFrom ? m.erase(it) : std::next(it);
}

} // namespace

bool GraphLaunches::onLaunch(uint64_t exec, uint32_t correlationId,
                             bool recorded, uint64_t now) {
  std::lock_guard<std::mutex> lock(mu_);
  expireLocked(now);
  auto it = pending_.find(exec);
  if (it != pending_.end())
    execOf_.erase(it->second.correlationId);
  if (recorded) {
    // This launch collects the previous recorded one's records, which are
    // then correct: no launch with kernel activity off came in between.
    pending_[exec] = Pending{correlationId, now, false};
    execOf_[correlationId] = exec;
    return false;
  }
  if (it == pending_.end())
    return false;
  stale_[it->second.correlationId] = now;
  pending_.erase(it);
  return true;
}

void GraphLaunches::markSampled(uint32_t correlationId) {
  std::lock_guard<std::mutex> lock(mu_);
  auto e = execOf_.find(correlationId);
  if (e == execOf_.end())
    return;
  auto it = pending_.find(e->second);
  if (it != pending_.end() && it->second.correlationId == correlationId)
    it->second.sampled = true;
}

bool GraphLaunches::needsRecording(uint64_t exec) const {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = pending_.find(exec);
  return it != pending_.end() && it->second.sampled;
}

bool GraphLaunches::isStale(uint32_t correlationId) const {
  std::lock_guard<std::mutex> lock(mu_);
  return stale_.count(correlationId) != 0;
}

void GraphLaunches::clear() {
  std::lock_guard<std::mutex> lock(mu_);
  pending_.clear();
  stale_.clear();
  execOf_.clear();
}

size_t GraphLaunches::staleCount() const {
  std::lock_guard<std::mutex> lock(mu_);
  return stale_.size();
}

void GraphLaunches::expireLocked(uint64_t now) {
  if (now - lastExpireNs_ < kExpirePeriodNs && pending_.size() <= kMaxEntries &&
      stale_.size() <= kMaxEntries)
    return;
  lastExpireNs_ = now;
  const uint64_t cutoff = now > kKeepNs ? now - kKeepNs : 0;
  trim(pending_, cutoff, kMaxEntries, [](const Pending &p) { return p.ns; });
  trim(stale_, cutoff, kMaxEntries, [](uint64_t ns) { return ns; });
  for (auto it = execOf_.begin(); it != execOf_.end();) {
    auto p = pending_.find(it->second);
    it = p == pending_.end() || p->second.correlationId != it->first
             ? execOf_.erase(it)
             : std::next(it);
  }
}

} // namespace parcagpu
