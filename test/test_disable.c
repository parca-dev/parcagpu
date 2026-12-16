// test_disable.c: with PARCAGPU_DISABLE=1, InitializeInjection leaves CUPTI
// alone, so another CUPTI client (torch.profiler, here this program) can
// subscribe; without it, parcagpu holds CUPTI's one subscriber slot and the
// other client gets CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED. Each case
// runs in its own child process. Run by `make test-disable`.
#include <cupti.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

static void otherTool(CUpti_CallbackId cbid, const void *data, void *userdata,
                      CUpti_CallbackDomain domain) {
  (void)cbid, (void)data, (void)userdata, (void)domain;
}

// Initializes parcagpu with PARCAGPU_DISABLE set to disable (NULL: unset),
// then subscribes as another CUPTI client. Exits 0 if that gets want.
static void runCase(const char *lib, const char *disable, CUptiResult want) {
  if (disable)
    setenv("PARCAGPU_DISABLE", disable, 1);
  else
    unsetenv("PARCAGPU_DISABLE");
  void *h = dlopen(lib, RTLD_NOW | RTLD_GLOBAL);
  if (!h) {
    fprintf(stderr, "FAIL: dlopen: %s\n", dlerror());
    _exit(1);
  }
  int (*initFunc)(void) = (int (*)(void))dlsym(h, "InitializeInjection");
  if (!initFunc || initFunc() != 1) {
    fprintf(stderr, "FAIL: InitializeInjection did not succeed\n");
    _exit(1);
  }
  CUpti_SubscriberHandle sub;
  CUptiResult got = cuptiSubscribe(&sub, (CUpti_CallbackFunc)otherTool, NULL);
  fprintf(stderr,
          "%s: PARCAGPU_DISABLE=%s: other client's cuptiSubscribe = %d "
          "(want %d)\n",
          got == want ? "PASS" : "FAIL", disable ? disable : "(unset)",
          (int)got, (int)want);
  _exit(got == want ? 0 : 1);
}

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s <libparcagpucupti.so>\n", argv[0]);
    return 2;
  }
  static const struct {
    const char *disable;
    CUptiResult want;
  } cases[] = {
      {NULL, CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED},
      {"0", CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED},
      {"1", CUPTI_SUCCESS},
  };
  int failed = 0;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    fflush(NULL);
    pid_t pid = fork();
    if (pid < 0) {
      perror("fork");
      return 1;
    }
    if (pid == 0)
      runCase(argv[1], cases[i].disable, cases[i].want);
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0)
      failed = 1;
  }
  return failed;
}
