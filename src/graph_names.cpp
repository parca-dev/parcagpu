// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

#include "graph_names.h"

#include <algorithm>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace parcagpu::graph_names {
namespace {

// Distinct names kept, at most: they're never freed. Past this, new graphs
// go unnamed.
constexpr size_t kMaxNames = 4096;

struct Tally {
  uint64_t nodes = 0;
  uint64_t threads = 0;
};

// This thread's open captures and what they captured so far, keyed by the
// driver's name pointer (one per kernel and module; merged by text later).
thread_local int t_captures = 0;
thread_local std::unordered_map<const char *, Tally> *t_tally = nullptr;

std::mutex g_mu;
std::unordered_set<std::string> g_names;       // under g_mu
std::unordered_map<CUgraph, Name> g_graphs;    // under g_mu
std::unordered_map<CUgraphExec, Name> g_execs; // under g_mu

uint32_t fnv1a(uint32_t h, const void *data, size_t n) {
  const auto *p = static_cast<const unsigned char *>(data);
  for (size_t i = 0; i < n; i++) {
    h ^= p[i];
    h *= 16777619u;
  }
  return h;
}

// Threads a launch starts, from its parameters; 1 where they don't say.
uint64_t launchThreads(const CUpti_CallbackData *cb, CUpti_CallbackId cbid) {
  const void *p = cb->functionParams;
  if (!p)
    return 1;
  auto dims = [](uint64_t gx, uint64_t gy, uint64_t gz, uint64_t bx,
                 uint64_t by,
                 uint64_t bz) { return gx * gy * gz * bx * by * bz; };
  switch (cbid) {
  case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel:
  case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz: {
    const auto *k = static_cast<const cuLaunchKernel_params *>(p);
    return dims(k->gridDimX, k->gridDimY, k->gridDimZ, k->blockDimX,
                k->blockDimY, k->blockDimZ);
  }
  case CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel:
  case CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz: {
    const auto *k = static_cast<const cuLaunchCooperativeKernel_params *>(p);
    return dims(k->gridDimX, k->gridDimY, k->gridDimZ, k->blockDimX,
                k->blockDimY, k->blockDimZ);
  }
  case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx:
  case CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz: {
    const CUlaunchConfig *c =
        static_cast<const cuLaunchKernelEx_params *>(p)->config;
    if (!c)
      return 1;
    return dims(c->gridDimX, c->gridDimY, c->gridDimZ, c->blockDimX,
                c->blockDimY, c->blockDimZ);
  }
  default:
    return 1;
  }
}

// The tally's name and id. g_mu held.
Name summarize(const std::unordered_map<const char *, Tally> &tally) {
  // Merge by text: the same kernel can come from several modules.
  std::unordered_map<std::string, Tally> byName;
  for (const auto &[ptr, t] : tally) {
    Tally &m = byName[ptr];
    m.nodes += t.nodes;
    m.threads += t.threads;
  }
  std::vector<std::pair<std::string, Tally>> rows(byName.begin(), byName.end());
  std::sort(rows.begin(), rows.end(),
            [](const auto &a, const auto &b) { return a.first < b.first; });
  uint64_t total = 0;
  uint32_t id = 2166136261u;
  const std::pair<std::string, Tally> *top = nullptr;
  for (const auto &row : rows) {
    total += row.second.nodes;
    id = fnv1a(id, row.first.data(), row.first.size() + 1);
    id = fnv1a(id, &row.second.nodes, sizeof row.second.nodes);
    id = fnv1a(id, &row.second.threads, sizeof row.second.threads);
    // Sorted by name, so a tie keeps the lesser name.
    if (!top || row.second.threads > top->second.threads)
      top = &row;
  }
  if (!top)
    return {};
  std::string name = "graph[" + std::to_string(total) + "] " +
                     std::to_string(top->second.nodes) + "x " + top->first;
  auto it = g_names.find(name);
  if (it == g_names.end()) {
    if (g_names.size() >= kMaxNames)
      return {};
    it = g_names.insert(std::move(name)).first;
  }
  return {it->c_str(), id ? id : 1};
}

} // namespace

void captureBegan(const CUpti_CallbackData *cb) {
  if (!cb->functionReturnValue ||
      *static_cast<const CUresult *>(cb->functionReturnValue) != CUDA_SUCCESS)
    return;
  if (t_captures++ == 0) {
    if (!t_tally)
      t_tally = new std::unordered_map<const char *, Tally>();
    t_tally->clear();
  }
}

void captureEnded(const CUpti_CallbackData *cb) {
  if (t_captures == 0)
    return; // begun on another thread, or before we were loaded
  // Ends the capture even when it fails (an invalidated capture).
  const bool done = --t_captures == 0;
  const bool ok =
      cb->functionReturnValue &&
      *static_cast<const CUresult *>(cb->functionReturnValue) == CUDA_SUCCESS;
  const auto *p =
      static_cast<const cuStreamEndCapture_params *>(cb->functionParams);
  // With several captures open on this thread, each graph gets everything
  // captured so far: it can't be told apart without asking the driver.
  if (ok && p && p->phGraph && *p->phGraph && t_tally && !t_tally->empty()) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (Name n = summarize(*t_tally); n.name)
      g_graphs[*p->phGraph] = n;
  }
  if (done && t_tally)
    t_tally->clear();
}

void launched(const CUpti_CallbackData *cb, CUpti_CallbackId cbid) {
  if (t_captures == 0 || !t_tally || !cb->symbolName ||
      !cb->functionReturnValue ||
      *static_cast<const CUresult *>(cb->functionReturnValue) != CUDA_SUCCESS)
    return;
  Tally &t = (*t_tally)[cb->symbolName];
  t.nodes++;
  t.threads += launchThreads(cb, cbid);
}

void graphCloned(CUgraph original, CUgraph clone) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto it = g_graphs.find(original);
  if (it != g_graphs.end())
    g_graphs[clone] = it->second;
}

void graphDestroying(CUgraph graph) {
  std::lock_guard<std::mutex> lk(g_mu);
  g_graphs.erase(graph);
}

void execCreated(CUgraph graph, CUgraphExec exec) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto it = g_graphs.find(graph);
  if (it != g_graphs.end())
    g_execs[exec] = it->second;
  else
    g_execs.erase(exec); // a reused handle
}

void execDestroying(CUgraphExec exec) {
  std::lock_guard<std::mutex> lk(g_mu);
  g_execs.erase(exec);
}

Name forExec(CUgraphExec exec) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto it = g_execs.find(exec);
  return it == g_execs.end() ? Name{} : it->second;
}

} // namespace parcagpu::graph_names
