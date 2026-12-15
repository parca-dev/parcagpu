// test_versioned_cupti.c: loads libparcagpucupti.so as the CUDA driver does
// and prints what InitializeInjection returned, then exits normally, so that
// parcagpu's exit cleanup runs. Optionally loads a CUPTI first, as an
// application with its own libcupti.so.12 does. Run by
// test-versioned-cupti.sh, which sets up the library path for each case.
#include <dlfcn.h>
#include <stdio.h>

int main(int argc, char **argv) {
  if (argc != 2 && argc != 3) {
    fprintf(stderr, "usage: %s <libparcagpucupti.so> [application CUPTI]\n",
            argv[0]);
    return 2;
  }
  if (argc == 3 && !dlopen(argv[2], RTLD_NOW | RTLD_GLOBAL)) {
    fprintf(stderr, "FAIL: dlopen %s: %s\n", argv[2], dlerror());
    return 2;
  }
  void *lib = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
  if (!lib) {
    fprintf(stderr, "FAIL: dlopen %s: %s\n", argv[1], dlerror());
    return 2;
  }
  int (*initFunc)(void) = (int (*)(void))dlsym(lib, "InitializeInjection");
  if (!initFunc) {
    fprintf(stderr, "FAIL: no InitializeInjection\n");
    return 2;
  }
  printf("InitializeInjection=%d\n", initFunc());
  fflush(stdout);
  return 0;
}
