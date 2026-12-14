// test_graph_launches.cpp — unit test for stale graph launches
// (src/graph_launches.cpp) and the kernel_stats scale
// (kernel_activity::Switch::scale), no CUDA needed. It simulates CUPTI's
// graph timing on a fake clock: a graph's node slots keep the earliest start
// and the latest end of its executions until its next launch with kernel
// activity on collects them, as measured on H200 with CUPTI 13. Eager
// kernels, one graph, many graphs round-robin and torch.compile-like steps
// run under kernel activity windows (and always on); the kernel records
// parcagpu keeps must time their kernels exactly, and their summed duration
// times the scale must be within 10% of the true kernel time.
//
// Build and run: make test-graph-launches.

#include "graph_launches.h"
#include "kernel_activity.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>
#include <unordered_map>
#include <vector>

using parcagpu::GraphLaunches;
using parcagpu::kernel_activity::Switch;

namespace {

constexpr uint64_t kUs = 1'000ULL;
constexpr uint64_t kMs = 1'000'000ULL;
constexpr uint64_t kSec = 1'000'000'000ULL;

int g_failures = 0;
#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__,    \
                   #cond);                                                     \
      g_failures++;                                                            \
    }                                                                          \
  } while (0)

bool fakeSet(bool) { return true; }

// A kernel record as CUPTI delivers it.
struct Record {
  uint32_t correlationId;
  bool graph;
  uint64_t start, end;
  uint64_t trueNs; // what the kernel really took (for the check)
};

// One instantiated graph: its nodes' lengths and CUPTI's timing slots.
struct Graph {
  std::vector<uint64_t> nodeNs;
  // Collected at the next launch with kernel activity on.
  bool pending = false;
  uint32_t pendingCorrelation = 0;
  std::vector<uint64_t> start, end, trueNs;
};

// The simulated process: a GPU that runs every launch as soon as it's made
// (the CPU waits for it), CUPTI, and parcagpu's bookkeeping.
class Sim {
public:
  // fix: whether parcagpu drops stale graph records (the change under test).
  Sim(uint64_t windowNs, uint64_t gapNs, bool fix) : fix_(fix) {
    sw_.init(fakeSet, /*on=*/true, windowNs, gapNs);
    in_ = Switch::Inputs{/*consumer=*/true, /*always=*/gapNs == 0};
    from_ = sw_.launches();
  }

  void eager(uint64_t ns) {
    const bool rec = enter(false);
    const uint32_t id = nextId_++;
    if (rec)
      delivered_.push_back(Record{id, false, now_, now_ + ns, ns});
    run(ns);
  }

  void graph(Graph &g) {
    const uint64_t exec = reinterpret_cast<uint64_t>(&g);
    const uint32_t id = nextId_++;
    if (fix_ && tracker_.needsRecording(exec))
      sw_.forceRecord(now_, in_, id);
    const bool rec = enter(true);
    const bool forced = fix_ && sw_.endRecord(id);
    if (fix_ && tracker_.onLaunch(exec, id, rec, now_))
      sw_.dropRecordedGraph();
    if (forced)
      forced_++;
    // The graph rate limiter, a token bucket of 2.5 a second that holds a
    // second's worth, spent only on recorded launches (kernel_executed). A
    // forced launch is never sampled.
    tokens_ = std::min(2.5, tokens_ + double(now_ - lastTokenNs_) * 2.5e-9);
    lastTokenNs_ = now_;
    if (rec && !forced && tokens_ >= 1.0) {
      tokens_ -= 1.0;
      sampled_.insert(id);
      if (fix_)
        tracker_.markSampled(id);
    }
    if (rec && g.pending) {
      // This launch collects the previous one's slots.
      for (size_t i = 0; i < g.nodeNs.size(); i++)
        delivered_.push_back(Record{g.pendingCorrelation, true, g.start[i],
                                    g.end[i], g.trueNs[i]});
      g.pending = false;
    }
    if (g.start.empty()) {
      g.start.resize(g.nodeNs.size());
      g.end.resize(g.nodeNs.size());
      g.trueNs.resize(g.nodeNs.size());
    }
    for (size_t i = 0; i < g.nodeNs.size(); i++) {
      if (rec) {
        g.start[i] = now_;
        g.trueNs[i] = g.nodeNs[i];
      }
      // Executions with kernel activity off still move the slot's end.
      if (rec || g.pending)
        g.end[i] = now_ + g.nodeNs[i];
      run(g.nodeNs[i]);
    }
    if (rec) {
      g.pending = true;
      g.pendingCorrelation = id;
    }
  }

  // Ends the run: CUPTI collects every graph's last slots (graph exec
  // destroy, final flush). Returns {kept duration x scale, true time}.
  struct Result {
    double estimateNs;
    double trueNs;
    uint64_t kept, wrong;
    // Sampled graph launches, and those of them whose records are kept and
    // exact: the gpu_kernel_time profile.
    uint64_t sampled, sampledKept;
    // Share of launches made with kernel activity on: what windows cost.
    double recordedShare;
    // Launches recorded only because forceRecord kept kernel activity on.
    uint64_t forced;
  };
  Result finish(std::vector<Graph *> graphs) {
    for (Graph *g : graphs)
      if (g->pending)
        for (size_t i = 0; i < g->nodeNs.size(); i++)
          delivered_.push_back(Record{g->pendingCorrelation, true, g->start[i],
                                      g->end[i], g->trueNs[i]});
    const Switch::Launches l = sw_.launches();
    Result r{0,
             double(busyNs_),
             0,
             0,
             sampled_.size(),
             0,
             double(l.recorded + l.graphRecorded) / double(l.all + l.graphAll),
             forced_};
    double eagerNs = 0, graphNs = 0;
    std::set<uint32_t> sampledKept;
    for (const Record &rec : delivered_) {
      if (fix_ && rec.graph && tracker_.isStale(rec.correlationId))
        continue;
      r.kept++;
      if (rec.end - rec.start != rec.trueNs)
        r.wrong++;
      else if (sampled_.count(rec.correlationId))
        sampledKept.insert(rec.correlationId);
      (rec.graph ? graphNs : eagerNs) += double(rec.end - rec.start);
    }
    r.sampledKept = sampledKept.size();
    const Switch::Scale scale = Switch::scale(from_, sw_.launches());
    r.estimateNs = eagerNs * scale.eager + graphNs * scale.graph;
    return r;
  }

private:
  // A launch's ENTER: the switch decides and counts; recorded if on. The CPU
  // spends 2-12 us launching, so launches don't line up with windows.
  bool enter(bool graph) {
    rng_ = rng_ * 6364136223846793005ULL + 1442695040888963407ULL;
    now_ += 2 * kUs + (rng_ >> 33) % (10 * kUs);
    sw_.onCall(now_, /*launch=*/true, in_, /*frozen=*/false, graph);
    return sw_.recorded(sw_.epoch());
  }

public:
  // The CPU waits on the GPU without launching (a training step's sync).
  void idle(uint64_t ns) { now_ += ns; }

private:
  void run(uint64_t ns) {
    now_ += ns;
    busyNs_ += ns;
  }

  bool fix_;
  Switch sw_;
  Switch::Inputs in_{};
  Switch::Launches from_;
  GraphLaunches tracker_;
  uint64_t now_ = kSec;
  uint64_t busyNs_ = 0;
  uint32_t nextId_ = 1;
  uint64_t rng_ = 42;
  double tokens_ = 1.0;
  uint64_t lastTokenNs_ = kSec;
  uint64_t forced_ = 0;
  std::set<uint32_t> sampled_;
  std::vector<Record> delivered_;
};

// Runs one workload with and without the fix; the fixed run must keep only
// exact records and estimate the total within 10%.
template <typename Body>
void check(const char *name, uint64_t windowNs, uint64_t gapNs, Body body) {
  Sim::Result r[2];
  for (int fix = 0; fix < 2; fix++) {
    Sim sim(windowNs, gapNs, fix);
    r[fix] = body(sim);
  }
  const double before = r[0].estimateNs / r[0].trueNs;
  const double after = r[1].estimateNs / r[1].trueNs;
  std::printf(
      "%-28s estimate/true before %8.3f (%llu of %llu records wrong, "
      "%llu of %llu sampled graph launches exact)  after %5.3f (%llu "
      "of %llu exact)  recorded launches %.3f -> %.3f\n",
      name, before, (unsigned long long)r[0].wrong,
      (unsigned long long)r[0].kept, (unsigned long long)r[0].sampledKept,
      (unsigned long long)r[0].sampled, after,
      (unsigned long long)r[1].sampledKept, (unsigned long long)r[1].sampled,
      r[0].recordedShare, r[1].recordedShare);
  CHECK(r[1].wrong == 0);
  CHECK(r[1].kept > 0);
  CHECK(std::fabs(after - 1.0) < 0.10);
  // The profile keeps (nearly) every sampled graph launch, exactly timed.
  CHECK(r[1].sampledKept * 10 >= r[1].sampled * 9);
  // Keeping them costs little: recording the launch after each sampled graph
  // launch opens at most one window per sample (never starts an open one
  // over, never chains), so kernel activity records about the share of
  // launches its windows do.
  CHECK(r[1].recordedShare <= r[0].recordedShare * 1.25 + 0.01);
  // A forced launch is never sampled, so it never forces another: at most
  // one per sampled graph launch, however many graphs there are.
  CHECK(r[1].forced <= r[1].sampled);
}

void runAll(uint64_t windowNs, uint64_t gapNs, const char *mode) {
  std::printf("-- kernel activity %s\n", mode);

  check("eager", windowNs, gapNs, [](Sim &s) {
    for (int i = 0; i < 40000; i++)
      s.eager(500 * kUs);
    return s.finish({});
  });

  check("one graph, 16 nodes", windowNs, gapNs, [](Sim &s) {
    Graph g{std::vector<uint64_t>(16, 550 * kUs)};
    for (int i = 0; i < 2500; i++)
      s.graph(g);
    return s.finish({&g});
  });

  check("256 graphs round-robin", windowNs, gapNs, [](Sim &s) {
    std::vector<Graph> gs(256);
    std::vector<Graph *> ptrs;
    for (int i = 0; i < 256; i++) {
      gs[i].nodeNs.assign(4, (100 + i / 2) * kUs);
      ptrs.push_back(&gs[i]);
    }
    for (int i = 0; i < 40000; i++)
      s.graph(gs[i % 256]);
    return s.finish(ptrs);
  });

  check("training steps (graphs + sync)", windowNs, gapNs, [](Sim &s) {
    // A training step: eager kernels between launches of 4 graphs that each
    // run 18 times a step, then the CPU waits on the GPU for a second. A
    // forced window per sampled graph launch kept kernel activity on for a
    // third more launches here, and more in real training.
    std::vector<Graph> gs(4);
    std::vector<Graph *> ptrs;
    for (int i = 0; i < 4; i++) {
      gs[i].nodeNs.assign(8, (20 + 10 * i) * kUs);
      ptrs.push_back(&gs[i]);
    }
    for (int step = 0; step < 300; step++) {
      for (int k = 0; k < 72; k++) {
        for (int e = 0; e < 80; e++)
          s.eager(5 * kUs);
        s.graph(gs[k % 4]);
      }
      s.idle(1000 * kMs);
    }
    return s.finish(ptrs);
  });

  for (int graphs : {8, 64, 512}) {
    // Training steps where each graph runs once a step, then the CPU waits
    // for the GPU: every sampled launch's next launch comes a step later,
    // in a gap. A forced window that started open windows over and whose
    // launches were sampled in turn recorded twice the graph launches here.
    char name[64];
    std::snprintf(name, sizeof(name), "%d graphs once a step", graphs);
    check(name, windowNs, gapNs, [graphs](Sim &s) {
      std::vector<Graph> gs(graphs);
      std::vector<Graph *> ptrs;
      for (int i = 0; i < graphs; i++) {
        gs[i].nodeNs.assign(6, 30 * kUs);
        ptrs.push_back(&gs[i]);
      }
      const int eager = 4096 / graphs + 4;
      for (int step = 0; step < 200; step++) {
        for (Graph &g : gs) {
          for (int e = 0; e < eager; e++)
            s.eager(5 * kUs);
          s.graph(g);
        }
        s.idle(1000 * kMs);
      }
      return s.finish(ptrs);
    });
  }

  check("compile steps (graph trees)", windowNs, gapNs, [](Sim &s) {
    // Three shapes, each a forward and a backward graph, plus eager
    // optimizer kernels between them.
    std::vector<Graph> gs(6);
    std::vector<Graph *> ptrs;
    for (int i = 0; i < 6; i++) {
      for (int n = 0; n < 60 + 20 * i; n++)
        gs[i].nodeNs.push_back((10 + (n * 37 + i * 11) % 190) * kUs);
      ptrs.push_back(&gs[i]);
    }
    for (int step = 0; step < 600; step++)
      for (int shape = 0; shape < 3; shape++) {
        s.graph(gs[2 * shape]);
        s.graph(gs[2 * shape + 1]);
        for (int k = 0; k < 40; k++)
          s.eager(15 * kUs);
      }
    return s.finish(ptrs);
  });
}

} // namespace

int main() {
  runAll(10 * kMs, 90 * kMs, "in windows (10 ms on, 90 ms off)");
  runAll(10 * kMs, 0, "always on");

  // Bookkeeping: a stale launch is reported once, and a recorded launch in
  // between clears the exec.
  GraphLaunches t;
  CHECK(!t.onLaunch(1, 10, true, kSec));
  CHECK(!t.onLaunch(1, 11, true, kSec));
  CHECK(!t.isStale(10));
  CHECK(t.onLaunch(1, 12, false, kSec));
  CHECK(t.isStale(11));
  CHECK(!t.onLaunch(1, 13, false, kSec));
  CHECK(!t.onLaunch(2, 20, false, kSec));
  // Stale launches are forgotten after kKeepNs.
  CHECK(!t.onLaunch(3, 30, true, kSec + GraphLaunches::kKeepNs + 2 * kSec));
  CHECK(!t.isStale(11));

  if (g_failures) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("PASS\n");
  return 0;
}
