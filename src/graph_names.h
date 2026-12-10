// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Names for CUDA graphs, for event-timed graph launches: a graph launch is
// timed as one record, which needs a name that says which graph it was.
//
// Built from stream captures (how PyTorch, TensorRT-LLM and vLLM make their
// graphs) without any driver call: the kernel launches a thread makes while
// it has a capture open are tallied by kernel name, the tally becomes the
// graph's at cuStreamEndCapture, and the executable graph's at instantiation
// (CUPTI's GRAPHEXEC_CREATED resource callback names both). A graph launch
// then looks its executable graph up.
//
// The name reads "graph[K] Cx kernel": K kernels in the graph, the kernel
// that launches the most threads in it (ties to the lesser name) and its C
// nodes. It leads with the counts so a consumer's length cap cuts the kernel
// name, not them. The id is a hash of the whole tally (every kernel's name,
// node count and threads): stable across runs and processes, and different
// for graphs that differ only in launch sizes (one per batch size, say).
//
// Not covered, so such launches keep the plain "cuGraphLaunch" name: graphs
// built node by node (cuGraphAddKernelNode), graphs captured on one thread
// from launches made on another, child graphs (a graph launched into a
// capture), executable graphs changed by cuGraphExecUpdate (they keep the
// name they were instantiated with).

#include <cuda.h>
#include <cupti.h>
#include <stdint.h>

namespace parcagpu::graph_names {

// Driver EXIT of a stream capture's begin, and of its end (the graph comes
// back through the parameters). Either may have failed.
void captureBegan(const CUpti_CallbackData *cb);
void captureEnded(const CUpti_CallbackData *cb);

// Driver EXIT of a kernel launch. Cheap when this thread has no capture open.
void launched(const CUpti_CallbackData *cb, CUpti_CallbackId cbid);

// CUPTI graph resource callbacks.
void graphCloned(CUgraph original, CUgraph clone);
void graphDestroying(CUgraph graph);
void execCreated(CUgraph graph, CUgraphExec exec);
void execDestroying(CUgraphExec exec);

struct Name {
  const char *name = nullptr; // never freed
  uint32_t id = 0;            // never 0 when name is set
};
// The executable graph's name, or an empty Name if it has none.
Name forExec(CUgraphExec exec);

} // namespace parcagpu::graph_names
