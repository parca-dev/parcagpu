// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef PARCAGPU_TOKEN_BUCKET_H_
#define PARCAGPU_TOKEN_BUCKET_H_

#include <cstdint>

#include "coarse_clock.h"

namespace parcagpu {

// Simple token bucket rate limiter. Not thread-safe — use one instance per
// thread, or a thread_local instance when shared across call sites.
class TokenBucket {
public:
  // startFull=true: first tryAcquire succeeds immediately.
  // startFull=false: must wait for refill before first success.
  explicit TokenBucket(double tokensPerSec, bool startFull = true)
      : rate(tokensPerSec), tokens(startFull ? 1.0 : 0.0) {}

  void setRate(double tokensPerSec) {
    rate = tokensPerSec;
    if (tokens > capacity())
      tokens = capacity();
  }

  // Returns true if a token was available and consumed.
  bool tryAcquire() {
    refill();
    if (tokens >= 1.0) {
      tokens -= 1.0;
      return true;
    }
    return false;
  }

private:
  // Timed with the coarse clock: this runs on every rate-limited launch, and
  // tokens accrue tick to tick, so the rate is exact on average; within one
  // tick (1 ms at HZ=1000) no tokens are added.
  void refill() {
    uint64_t now = coarseNowNs();
    if (lastRefillNs > 0) {
      double elapsed = (now - lastRefillNs) / 1e9;
      tokens += elapsed * rate;
      if (tokens > capacity())
        tokens = capacity();
    }
    lastRefillNs = now;
  }

  // A second's worth of tokens, but at least one: a bucket slower than 1/s
  // would otherwise never fill to a whole token.
  double capacity() const { return rate > 1.0 ? rate : 1.0; }

  double rate;
  double tokens;
  uint64_t lastRefillNs = 0;
};

} // namespace parcagpu

#endif // PARCAGPU_TOKEN_BUCKET_H_
