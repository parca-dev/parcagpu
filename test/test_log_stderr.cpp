// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0
//
// Unit test for log.cpp: without PARCAGPU_DEBUG, error records reach stderr
// at most 10 a second, followed by a count of the lines dropped. No GPU
// needed.

#include "log.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <time.h>
#include <unistd.h>

namespace parcagpu {
// log.cpp fires the older error probe through pc_sampling.cpp, which this
// test doesn't link.
void fireError(int32_t, const char *, const char *) {}
} // namespace parcagpu

static int failures = 0;

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
      failures++;                                                              \
    }                                                                          \
  } while (0)

static uint64_t nowNs() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + ts.tv_nsec;
}

// Sleeps until just after the next whole second of CLOCK_MONOTONIC, so a
// burst of writes falls within one second.
static void waitForNextSecond() {
  const uint64_t ns = nowNs();
  const uint64_t left = 1000000000ULL - ns % 1000000000ULL + 1000000ULL;
  struct timespec ts = {(time_t)(left / 1000000000ULL),
                        (long)(left % 1000000000ULL)};
  nanosleep(&ts, nullptr);
}

static int count(const std::string &s, const char *needle) {
  int n = 0;
  for (size_t p = s.find(needle); p != std::string::npos;
       p = s.find(needle, p + 1))
    n++;
  return n;
}

int main() {
  unsetenv("PARCAGPU_DEBUG");
  FILE *out = tmpfile();
  if (out == nullptr) {
    perror("tmpfile");
    return 1;
  }
  const int saved = dup(STDERR_FILENO);
  dup2(fileno(out), STDERR_FILENO);

  waitForNextSecond();
  for (int i = 0; i < 100; i++)
    PLOG_ERROR(0, "test", "burst error %d", i);
  waitForNextSecond();
  PLOG_ERROR(0, "test", "after the burst");
  PLOG_WARN(0, "test", "a warning");

  fflush(stderr);
  dup2(saved, STDERR_FILENO);
  std::string text;
  char buf[4096];
  rewind(out);
  for (size_t n; (n = fread(buf, 1, sizeof buf, out)) > 0;)
    text.append(buf, n);

  CHECK(count(text, "burst error") == 10);
  CHECK(text.find("90 error lines not printed") != std::string::npos);
  CHECK(count(text, "after the burst") == 1);
  CHECK(count(text, "a warning") == 0);

  if (failures) {
    fprintf(stderr, "stderr was:\n%s", text.c_str());
    fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  printf("ok\n");
  return 0;
}
