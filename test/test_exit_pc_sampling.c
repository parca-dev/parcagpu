// test_exit_pc_sampling.c: the process exits with PC sampling enabled on a
// context. Exit cleanup must disable it before flushing CUPTI activity, and
// run before the exit handler that the first PC sampling setup registers
// (libnvperf_host's, simulated by mock CUPTI). With --busy the context never
// goes idle (mock cuCtxSynchronize never returns, as with an NCCL kernel
// whose peer waits for this process): cleanup must then leave PC sampling
// enabled rather than disable it, which would wait for that work, and still
// finish. Run by `make test-exit-pc-sampling` and
// `make test-exit-pc-sampling-busy`.
#include <cupti.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_busy;
static int *g_enabled, *g_enabledAtFlush, *g_forcedFlushes, *g_nvperfRan,
    *g_nvperfFlushes;

static int load(const int *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }

// Registered before parcagpu's own atexit handler, so it runs after it.
static void checkAfterCleanup(void) {
  int fail = 0;
  if (load(g_forcedFlushes) == 0) {
    fprintf(stderr, "FAIL: exit cleanup made no forced activity flush\n");
    fail = 1;
  } else if (!g_busy && load(g_enabledAtFlush) != 0) {
    fprintf(stderr,
            "FAIL: exit cleanup flushed with PC sampling still enabled on "
            "%d context(s)\n",
            load(g_enabledAtFlush));
    fail = 1;
  } else if (g_busy && load(g_enabledAtFlush) != 1) {
    fprintf(stderr, "FAIL: exit cleanup disabled PC sampling on a context "
                    "that never went idle\n");
    fail = 1;
  }
  if (!load(g_nvperfRan)) {
    fprintf(stderr, "FAIL: the libnvperf_host exit handler never ran\n");
    fail = 1;
  } else if (load(g_nvperfFlushes) == 0) {
    fprintf(stderr, "FAIL: the libnvperf_host exit handler ran before exit "
                    "cleanup\n");
    fail = 1;
  }
  if (!fail)
    fprintf(stderr,
            "PASS: exit cleanup %s PC sampling and ran before the "
            "libnvperf_host exit handler\n",
            g_busy ? "left a busy context's" : "disabled");
  _exit(fail); // static destructors aren't under test
}

// A cuLaunchKernel on `ctx`, as CUPTI reports it: ENTER, then EXIT.
static void launch(CUpti_CallbackFunc callback, CUcontext ctx,
                   uint32_t correlationId) {
  CUpti_CallbackData cbdata;
  memset(&cbdata, 0, sizeof(cbdata));
  cbdata.context = ctx;
  cbdata.correlationId = correlationId;
  cbdata.functionName = "cuLaunchKernel";
  cbdata.symbolName = "exit_pc_sampling_kernel";
  cbdata.callbackSite = CUPTI_API_ENTER;
  callback(NULL, CUPTI_CB_DOMAIN_DRIVER_API,
           CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, &cbdata);
  cbdata.callbackSite = CUPTI_API_EXIT;
  callback(NULL, CUPTI_CB_DOMAIN_DRIVER_API,
           CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, &cbdata);
}

static int *sym(const char *name) {
  int *p = (int *)dlsym(RTLD_DEFAULT, name);
  if (!p) {
    fprintf(stderr, "FAIL: mock CUPTI has no %s\n", name);
    exit(1);
  }
  return p;
}

int main(int argc, char **argv) {
  g_busy = argc == 3 && strcmp(argv[2], "--busy") == 0;
  if (argc != 2 && !g_busy) {
    fprintf(stderr, "usage: %s <libparcagpucupti.so> [--busy]\n", argv[0]);
    return 2;
  }
  // The context's work never finishes: every idle wait times out.
  if (g_busy)
    setenv("MOCK_CTX_SYNC_MS", "600000", 1);
  setenv("PARCAGPU_PC_SAMPLING_RATE", "1000", 1);
  setenv("MOCK_PC_ENABLE_ATEXIT", "1", 1);

  g_enabled = sym("__mock_pc_enabled_count");
  g_enabledAtFlush = sym("__mock_pc_enabled_at_flush");
  g_forcedFlushes = sym("__mock_forced_flushes");
  g_nvperfRan = sym("__mock_nvperf_exit_ran");
  g_nvperfFlushes = sym("__mock_nvperf_exit_flushes");
  void (*fireResourceCallbacks)(int) = (void (*)(int))dlsym(
      RTLD_DEFAULT, "__mock_cupti_fire_resource_callbacks");
  if (!fireResourceCallbacks) {
    fprintf(stderr, "FAIL: mock CUPTI has no resource callbacks\n");
    return 1;
  }

  void *lib = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
  if (!lib) {
    fprintf(stderr, "FAIL: dlopen: %s\n", dlerror());
    return 1;
  }
  int (*initFunc)(void) = (int (*)(void))dlsym(lib, "InitializeInjection");
  if (!initFunc) {
    fprintf(stderr, "FAIL: no InitializeInjection\n");
    return 1;
  }
  atexit(checkAfterCleanup);
  if (initFunc() != 1) {
    fprintf(stderr, "FAIL: InitializeInjection did not succeed\n");
    return 1;
  }

  // Create a context and launch a kernel on it: with
  // PARCAGPU_PC_SAMPLING_RATE set, parcagpu sets the context up for PC
  // sampling at that first launch, and the first cuptiPCSamplingEnable
  // registers the simulated libnvperf_host exit handler, after parcagpu's.
  fireResourceCallbacks(1);
  CUpti_CallbackFunc *callback =
      (CUpti_CallbackFunc *)dlsym(RTLD_DEFAULT, "__cupti_runtime_api_callback");
  if (!callback || !*callback) {
    fprintf(stderr, "FAIL: parcagpu subscribed no CUPTI callback\n");
    return 1;
  }
  launch(*callback, (CUcontext)(uintptr_t)1, 1);
  if (load(g_enabled) != 1) {
    fprintf(stderr, "FAIL: PC sampling was not enabled on the context\n");
    return 1;
  }
  exit(0);
}
