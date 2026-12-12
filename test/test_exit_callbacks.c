// test_exit_callbacks.c: the process exits while another thread is inside a
// parcagpu callback (a module load whose cuptiGetCubinCrc mock CUPTI makes
// take a second). Exit cleanup must wait for that callback to return before
// it flushes CUPTI activity. Run by `make test-exit-callbacks`.
#include <cupti.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static CUpti_CallbackFunc g_callback;
static void *g_userdata;
static int *g_crcRunning, *g_flushesDuringCrc;

// A module load, as the driver reports it to CUPTI subscribers.
static void *loadModule(void *arg) {
  (void)arg;
  static const char cubin[] = {0x7f, 'E', 'L', 'F', 2, 1, 1, 0};
  CUpti_ModuleResourceData mod;
  memset(&mod, 0, sizeof(mod));
  mod.pCubin = cubin;
  mod.cubinSize = sizeof(cubin);
  CUpti_ResourceData res;
  memset(&res, 0, sizeof(res));
  res.context = (CUcontext)(uintptr_t)1;
  res.resourceDescriptor = &mod;
  g_callback(g_userdata, CUPTI_CB_DOMAIN_RESOURCE,
             CUPTI_CBID_RESOURCE_MODULE_LOADED, &res);
  return NULL;
}

// Registered before parcagpu's own atexit handler, so it runs after it.
static void checkAfterCleanup(void) {
  int flushes = __atomic_load_n(g_flushesDuringCrc, __ATOMIC_ACQUIRE);
  if (flushes) {
    fprintf(stderr,
            "FAIL: exit cleanup flushed CUPTI activity while a callback "
            "was still running\n");
    _exit(1);
  }
  fprintf(stderr, "PASS: exit cleanup waited for the running callback\n");
  _exit(0); // static destructors aren't under test
}

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s <libparcagpucupti.so>\n", argv[0]);
    return 2;
  }
  setenv("PARCAGPU_PC_SAMPLING_RATE", "1000", 1); // handle module loads
  setenv("MOCK_CUBIN_CRC_DELAY_MS", "1000", 1);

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
  g_crcRunning = (int *)dlsym(RTLD_DEFAULT, "__mock_cubin_crc_running");
  g_flushesDuringCrc = (int *)dlsym(RTLD_DEFAULT, "__mock_flushes_during_crc");
  if (!g_crcRunning || !g_flushesDuringCrc) {
    fprintf(stderr, "FAIL: mock CUPTI has no cubin CRC counters\n");
    return 1;
  }
  atexit(checkAfterCleanup);
  if (initFunc() != 1) {
    fprintf(stderr, "FAIL: InitializeInjection did not succeed\n");
    return 1;
  }
  g_callback = *(CUpti_CallbackFunc *)dlsym(RTLD_DEFAULT,
                                            "__cupti_runtime_api_callback");
  g_userdata = *(void **)dlsym(RTLD_DEFAULT, "__cupti_runtime_api_userdata");
  if (!g_callback) {
    fprintf(stderr, "FAIL: parcagpu did not subscribe to callbacks\n");
    return 1;
  }

  pthread_t thread;
  pthread_create(&thread, NULL, loadModule, NULL);
  // Exit once the module load callback is inside cuptiGetCubinCrc.
  for (int i = 0; !__atomic_load_n(g_crcRunning, __ATOMIC_ACQUIRE); i++) {
    if (i == 5000) {
      fprintf(stderr, "FAIL: the module load never reached cuptiGetCubinCrc\n");
      _exit(1);
    }
    struct timespec ts = {0, 1000000};
    nanosleep(&ts, NULL);
  }
  exit(0);
}
