// LD_PRELOAD shim for test-loader-lock.sh: counts calls into glibc functions
// that take the dynamic loader's lock (dl_load_lock) while the harness has it
// armed, that is, while every parcagpu call comes from a CUPTI callback.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <link.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>

static atomic_int g_armed;
static atomic_long g_calls;

static void *(*real_dlopen)(const char *, int);
static int (*real_dlclose)(void *);
static void *(*real_dlsym)(void *, const char *);
static int (*real_dladdr)(const void *, Dl_info *);
static int (*real_dladdr1)(const void *, Dl_info *, void **, int);
static int (*real_cxa_thread_atexit_impl)(void (*)(void *), void *, void *);

static void *real(const char *name, const char *version, const char *old) {
  void *p = dlvsym(RTLD_NEXT, name, version);
  if (!p && old)
    p = dlvsym(RTLD_NEXT, name, old);
  if (!p) {
    fprintf(stderr, "[LOADER_GUARD] no %s\n", name);
    abort();
  }
  return p;
}

__attribute__((constructor)) static void init(void) {
  real_dlopen = real("dlopen", "GLIBC_2.34", "GLIBC_2.2.5");
  real_dlclose = real("dlclose", "GLIBC_2.34", "GLIBC_2.2.5");
  real_dlsym = real("dlsym", "GLIBC_2.34", "GLIBC_2.2.5");
  real_dladdr = real("dladdr", "GLIBC_2.34", "GLIBC_2.2.5");
  real_dladdr1 = real("dladdr1", "GLIBC_2.34", "GLIBC_2.3.3");
  real_cxa_thread_atexit_impl =
      real("__cxa_thread_atexit_impl", "GLIBC_2.18", NULL);
}

static void note(const char *fn, const char *arg, void *caller) {
  if (!atomic_load(&g_armed))
    return;
  atomic_fetch_add(&g_calls, 1);
  fprintf(stderr, "[LOADER_GUARD] %s(%s) called from %p in a callback\n", fn,
          arg ? arg : "", caller);
}

// Arms (1) or disarms (0) the guard; returns the calls counted while armed.
long loader_guard_arm(int arm) {
  atomic_store(&g_armed, arm);
  return atomic_load(&g_calls);
}

void *dlopen(const char *file, int mode) {
  note("dlopen", file, __builtin_return_address(0));
  return real_dlopen(file, mode);
}

int dlclose(void *handle) {
  note("dlclose", NULL, __builtin_return_address(0));
  return real_dlclose(handle);
}

void *dlsym(void *handle, const char *name) {
  note("dlsym", name, __builtin_return_address(0));
  return real_dlsym(handle, name);
}

int dladdr(const void *addr, Dl_info *info) {
  note("dladdr", NULL, __builtin_return_address(0));
  return real_dladdr(addr, info);
}

int dladdr1(const void *addr, Dl_info *info, void **extra, int flags) {
  note("dladdr1", NULL, __builtin_return_address(0));
  return real_dladdr1(addr, info, extra, flags);
}

// libstdc++ registers a thread_local's destructor through this at the
// variable's first use on each thread.
int __cxa_thread_atexit_impl(void (*func)(void *), void *obj,
                             void *dso_symbol) {
  note("__cxa_thread_atexit_impl", NULL, __builtin_return_address(0));
  return real_cxa_thread_atexit_impl(func, obj, dso_symbol);
}
