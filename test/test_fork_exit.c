// test_fork_exit.c: a process forks after parcagpu has set CUPTI up, and the
// child leaves through exit(). The child must exit promptly, without trying
// to flush the parent's CUPTI session (mock CUPTI's flush then waits forever,
// as CUPTI does in a forked child). Run by `make test-fork-exit`.
#include <dlfcn.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

// How long the child may take to exit.
#define EXIT_TIMEOUT_MS 10000

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s <libparcagpucupti.so>\n", argv[0]);
    return 2;
  }
  void *lib = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
  if (!lib) {
    fprintf(stderr, "FAIL: dlopen: %s\n", dlerror());
    return 1;
  }
  int (*initFunc)(void) = (int (*)(void))dlsym(lib, "InitializeInjection");
  if (!initFunc || initFunc() != 1) {
    fprintf(stderr, "FAIL: InitializeInjection did not succeed\n");
    return 1;
  }

  fflush(NULL);
  pid_t pid = fork();
  if (pid < 0) {
    perror("fork");
    return 1;
  }
  if (pid == 0)
    exit(0); // runs parcagpu's atexit cleanup in the child

  int status = 0;
  int waitedMs = 0;
  for (;;) {
    pid_t r = waitpid(pid, &status, WNOHANG);
    if (r == pid)
      break;
    if (r < 0) {
      perror("waitpid");
      return 1;
    }
    if (waitedMs >= EXIT_TIMEOUT_MS) {
      kill(pid, SIGKILL);
      waitpid(pid, &status, 0);
      fprintf(stderr, "FAIL: forked child still running %d ms after exit()\n",
              EXIT_TIMEOUT_MS);
      return 1;
    }
    struct timespec ts = {0, 10 * 1000 * 1000};
    nanosleep(&ts, NULL);
    waitedMs += 10;
  }
  if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    fprintf(stderr, "FAIL: forked child ended with status 0x%x\n", status);
    return 1;
  }
  fprintf(stderr, "PASS: forked child exited in about %d ms\n", waitedMs);
  return 0; // the parent's own exit cleanup still flushes its session
}
