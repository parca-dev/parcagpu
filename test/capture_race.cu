// capture_race: stream captures racing with eager launches, to check that
// parcagpu's event timing never touches a capture. Every capture mode, on
// several threads:
//
//   capture threads: capture KERNELS launches on their own stream (global,
//     thread-local or relaxed mode, round robin), instantiate, launch the
//     graph, synchronize; any capture or instantiate error is fatal.
//   eager threads: launch on their own non-blocking streams as fast as they
//     can, synchronizing now and then.
//
// The application itself stays legal: buffers and streams are made before
// any capture, and the eager threads switch to relaxed capture mode only
// around their synchronizes. Their launches (and parcagpu's work inside
// them) run in global mode, where any unsafe call would invalidate the
// captures.
//
// Exits 0 if every capture succeeded and every graph ran, printing counts.
//
// Usage: capture_race [seconds] [capture threads] [eager threads]

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <thread>
#include <vector>

#define CHECK(call, what)                                                      \
  do {                                                                         \
    cudaError_t e_ = (call);                                                   \
    if (e_ != cudaSuccess) {                                                   \
      fprintf(stderr, "FAIL: %s: %s (%s)\n", what, cudaGetErrorString(e_),     \
              cudaGetErrorName(e_));                                           \
      g_failed = true;                                                         \
    }                                                                          \
  } while (0)

static std::atomic<bool> g_failed{false};
static std::atomic<bool> g_stop{false};
static std::atomic<long> g_graphs{0}, g_eager{0};

__global__ void work(float *p, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    p[i] = p[i] * 0.999f + 1.0f;
}

constexpr int kN = 1 << 14;
constexpr int kKernels = 8;

struct Res {
  cudaStream_t s;
  float *buf;
};

static Res makeRes() {
  Res r;
  CHECK(cudaStreamCreateWithFlags(&r.s, cudaStreamNonBlocking), "stream");
  CHECK(cudaMalloc(&r.buf, kN * sizeof(float)), "malloc");
  return r;
}

// A synchronize that is legal during another thread's global capture.
static void relaxedSync(cudaStream_t s, const char *what) {
  cudaStreamCaptureMode m = cudaStreamCaptureModeRelaxed;
  cudaThreadExchangeStreamCaptureMode(&m);
  CHECK(cudaStreamSynchronize(s), what);
  cudaThreadExchangeStreamCaptureMode(&m);
}

static void captureLoop(int id, Res r) {
  cudaStream_t s = r.s;
  float *buf = r.buf;
  const cudaStreamCaptureMode modes[] = {cudaStreamCaptureModeGlobal,
                                         cudaStreamCaptureModeThreadLocal,
                                         cudaStreamCaptureModeRelaxed};
  int iter = id;
  while (!g_stop && !g_failed) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CHECK(cudaStreamBeginCapture(s, modes[iter++ % 3]), "begin capture");
    for (int k = 0; k < kKernels; k++)
      work<<<kN / 256, 256, 0, s>>>(buf, kN);
    CHECK(cudaGetLastError(), "launch in capture");
    CHECK(cudaStreamEndCapture(s, &g), "end capture");
    if (g_failed)
      break;
    // Instantiating and freeing graphs is unsafe during another thread's
    // global capture too.
    cudaStreamCaptureMode m = cudaStreamCaptureModeRelaxed;
    cudaThreadExchangeStreamCaptureMode(&m);
    CHECK(cudaGraphInstantiate(&ge, g, 0), "instantiate");
    CHECK(cudaGraphLaunch(ge, s), "graph launch");
    CHECK(cudaStreamSynchronize(s), "graph sync");
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    cudaThreadExchangeStreamCaptureMode(&m);
    g_graphs++;
  }
}

static void eagerLoop(Res r) {
  long n = 0;
  while (!g_stop && !g_failed) {
    work<<<kN / 256, 256, 0, r.s>>>(r.buf, kN);
    CHECK(cudaGetLastError(), "eager launch");
    if (++n % 64 == 0)
      relaxedSync(r.s, "eager sync");
  }
  relaxedSync(r.s, "eager sync");
  g_eager += n;
}

int main(int argc, char **argv) {
  int secs = argc > 1 ? atoi(argv[1]) : 10;
  int nCap = argc > 2 ? atoi(argv[2]) : 2;
  int nEager = argc > 3 ? atoi(argv[3]) : 2;
  CHECK(cudaFree(0), "init");
  std::vector<Res> caps, eagers;
  for (int i = 0; i < nCap; i++)
    caps.push_back(makeRes());
  for (int i = 0; i < nEager; i++)
    eagers.push_back(makeRes());
  std::vector<std::thread> ts;
  for (int i = 0; i < nCap; i++)
    ts.emplace_back(captureLoop, i, caps[i]);
  for (int i = 0; i < nEager; i++)
    ts.emplace_back(eagerLoop, eagers[i]);
  auto end = std::chrono::steady_clock::now() + std::chrono::seconds(secs);
  while (std::chrono::steady_clock::now() < end && !g_failed)
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  g_stop = true;
  for (auto &t : ts)
    t.join();
  printf("graphs=%ld eager=%ld failed=%d\n", g_graphs.load(), g_eager.load(),
         (int)g_failed.load());
  return g_failed ? 1 : 0;
}
