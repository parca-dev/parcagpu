// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0
//
// Focused unit test for the NVTX injection in libparcagpucupti.so. The test
// plays the part of an NVTX v3 client copy: it builds the per-module function
// tables a client exposes through its export table, calls
// InitializeInjectionNvtx2, and then calls through whatever the library
// installed. Assertions go through the test-only `parcagpu_nvtx_test_*`
// accessors.
//
// No GPU, no live USDT consumer. The collector's `force_capture` test hook
// makes the early-exit (semaphore-cold) path always proceed, so we can
// observe behavior in this environment.

#define _GNU_SOURCE // dladdr
#include <cupti.h>
#include <dlfcn.h>
#include <gnu/libc-version.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NVTX_NO_IMPL
#include <nvtx3/nvToolsExt.h>

#include "../src/nvtx.h"

// From mock_cupti.c, which this test links: the callback parcagpu subscribed
// and whether it enabled a (domain, cbid), as real CUPTI would dispatch it.
extern CUpti_CallbackFunc __cupti_runtime_api_callback;
extern void *__cupti_runtime_api_userdata;
extern int __mock_cupti_is_callback_enabled(CUpti_CallbackDomain domain,
                                            CUpti_CallbackId cbid);

// ---- A fake NVTX client ----------------------------------------------------

typedef struct {
  NvtxFunctionPointer core[NVTX_CBID_CORE_SIZE];
  NvtxFunctionPointer core2[NVTX_CBID_CORE2_SIZE];
  NvtxFunctionPointer cuda[NVTX_CBID_CUDA_SIZE];
  NvtxFunctionPointer cudart[NVTX_CBID_CUDART_SIZE];
  NvtxFunctionPointer *coreTbl[NVTX_CBID_CORE_SIZE];
  NvtxFunctionPointer *core2Tbl[NVTX_CBID_CORE2_SIZE];
  NvtxFunctionPointer *cudaTbl[NVTX_CBID_CUDA_SIZE];
  NvtxFunctionPointer *cudartTbl[NVTX_CBID_CUDART_SIZE];
} Client;

// GetModuleFunctionTable has no context argument, so the export table of
// whichever client is initializing is selected through this global.
static Client *g_initClient;

static int getModuleFunctionTable(NvtxCallbackModule m, NvtxFunctionTable *out,
                                  unsigned int *size) {
  Client *c = g_initClient;
  switch (m) {
  case NVTX_CB_MODULE_CORE:
    *out = c->coreTbl;
    *size = NVTX_CBID_CORE_SIZE;
    return 1;
  case NVTX_CB_MODULE_CORE2:
    *out = c->core2Tbl;
    *size = NVTX_CBID_CORE2_SIZE;
    return 1;
  case NVTX_CB_MODULE_CUDA:
    *out = c->cudaTbl;
    *size = NVTX_CBID_CUDA_SIZE;
    return 1;
  case NVTX_CB_MODULE_CUDART:
    *out = c->cudartTbl;
    *size = NVTX_CBID_CUDART_SIZE;
    return 1;
  default:
    return 0;
  }
}

static const NvtxExportTableCallbacks g_callbacks = {
    sizeof(NvtxExportTableCallbacks), getModuleFunctionTable};

static const void *getExportTable(uint32_t id) {
  return id == NVTX_ETID_CALLBACKS ? &g_callbacks : NULL;
}

static void clientInit(Client *c) {
  memset(c, 0, sizeof(*c));
  for (int i = 0; i < NVTX_CBID_CORE_SIZE; ++i)
    c->coreTbl[i] = &c->core[i];
  for (int i = 0; i < NVTX_CBID_CORE2_SIZE; ++i)
    c->core2Tbl[i] = &c->core2[i];
  for (int i = 0; i < NVTX_CBID_CUDA_SIZE; ++i)
    c->cudaTbl[i] = &c->cuda[i];
  for (int i = 0; i < NVTX_CBID_CUDART_SIZE; ++i)
    c->cudartTbl[i] = &c->cudart[i];
}

// Typed views of the installed slots.
typedef void (*MarkA_t)(const char *);
typedef int (*PushA_t)(const char *);
typedef int (*PushEx_t)(const nvtxEventAttributes_t *);
typedef int (*Pop_t)(void);
typedef nvtxRangeId_t (*StartA_t)(const char *);
typedef void (*End_t)(nvtxRangeId_t);
typedef void (*NameOsThreadA_t)(uint32_t, const char *);
typedef nvtxDomainHandle_t (*DomainCreateA_t)(const char *);
typedef nvtxStringHandle_t (*RegisterStringA_t)(nvtxDomainHandle_t,
                                                const char *);
typedef int (*DomainPushEx_t)(nvtxDomainHandle_t,
                              const nvtxEventAttributes_t *);
typedef int (*DomainPop_t)(nvtxDomainHandle_t);
typedef void (*NameCudaStreamA_t)(void *, const char *);

// ---- Library hooks
// -----------------------------------------------------------

typedef int (*InitNvtx_t)(NvtxGetExportTableFunc_t);
typedef int (*InitFn_t)(void);
typedef void (*ForceCapFn_t)(int);
typedef uint64_t (*StatFn_t)(void);
typedef void (*ResetFn_t)(void);
typedef const char *(*LastEventFn_t)(struct nvtx_event *);

// Fires a driver launch's ENTER and EXIT through parcagpu's CUPTI callback.
static void driverLaunch(CUpti_CallbackId cbid, uint32_t correlationId) {
  CUpti_CallbackData cb;
  memset(&cb, 0, sizeof(cb));
  cb.correlationId = correlationId;
  cb.functionName = "cuLaunchKernel";
  cb.symbolName = "mock_kernel";
  cb.callbackSite = CUPTI_API_ENTER;
  __cupti_runtime_api_callback(__cupti_runtime_api_userdata,
                               CUPTI_CB_DOMAIN_DRIVER_API, cbid, &cb);
  cb.callbackSite = CUPTI_API_EXIT;
  __cupti_runtime_api_callback(__cupti_runtime_api_userdata,
                               CUPTI_CB_DOMAIN_DRIVER_API, cbid, &cb);
}

static PushA_t g_threadPush;
static Pop_t g_threadPop;

static void *pushOnFreshThread(void *arg) {
  (void)arg;
  g_threadPush("other_thread");
  g_threadPop();
  return NULL;
}

static void fail(const char *what) {
  fprintf(stderr, "FAIL: %s\n", what);
  exit(1);
}

#define EXPECT(cond, what)                                                     \
  do {                                                                         \
    if (!(cond))                                                               \
      fail(what);                                                              \
  } while (0)

int main(void) {
  const char *libpath = getenv("PARCAGPU_TEST_LIB");
  if (!libpath)
    libpath = "./libparcagpucupti.so";
  unsetenv("NVTX_INJECTION64_PATH");

  void *h = dlopen(libpath, RTLD_NOW | RTLD_GLOBAL);
  if (!h)
    fail(dlerror());

  InitNvtx_t initNvtx = (InitNvtx_t)dlsym(h, "InitializeInjectionNvtx2");
  InitFn_t initCuda = (InitFn_t)dlsym(h, "InitializeInjection");
  ForceCapFn_t force =
      (ForceCapFn_t)dlsym(h, "parcagpu_nvtx_test_force_capture");
  StatFn_t events = (StatFn_t)dlsym(h, "parcagpu_nvtx_test_events_captured");
  StatFn_t batches = (StatFn_t)dlsym(h, "parcagpu_nvtx_test_batches_fired");
  StatFn_t names =
      (StatFn_t)dlsym(h, "parcagpu_nvtx_test_resource_names_fired");
  ResetFn_t reset = (ResetFn_t)dlsym(h, "parcagpu_nvtx_test_reset");
  LastEventFn_t last = (LastEventFn_t)dlsym(h, "parcagpu_nvtx_test_last_event");
  int (*consumerAttached)(void) =
      (int (*)(void))dlsym(h, "parcagpu_nvtx_test_consumer_attached");
  if (!initNvtx || !initCuda || !force || !events || !batches || !names ||
      !reset || !last || !consumerAttached)
    fail("missing library entry points");

  force(1);

  // -------- Case 1: injection installs handlers into a client --------
  // Like an NVTX client at its first call, typically before cuInit.
  static Client a;
  clientInit(&a);
  g_initClient = &a;
  EXPECT(initNvtx(getExportTable) == 1, "InitializeInjectionNvtx2 != 1");
  EXPECT(a.core[NVTX_CBID_CORE_RangePushA] != NULL, "RangePushA not installed");
  EXPECT(a.core2[NVTX_CBID_CORE2_DomainRangePushEx] != NULL,
         "DomainRangePushEx not installed");
  EXPECT(a.core[NVTX_CBID_CORE_RangePushW] == NULL,
         "RangePushW should stay unassigned (no-op)");

  struct nvtx_event ev;
  const char *msg;

  // -------- Case 2: stacked push/pop + mark, before CUDA init --------
  reset();
  PushA_t pushA = (PushA_t)a.core[NVTX_CBID_CORE_RangePushA];
  Pop_t pop = (Pop_t)a.core[NVTX_CBID_CORE_RangePop];
  MarkA_t markA = (MarkA_t)a.core[NVTX_CBID_CORE_MarkA];
  EXPECT(pushA("iter_0") == 0, "first push level != 0");
  markA("checkpoint");
  msg = last(&ev);
  EXPECT(ev.kind == NVTX_KIND_MARK && strcmp(msg, "checkpoint") == 0,
         "mark not captured");
  EXPECT(ev.domain_id == 0, "core API should use default domain");
  EXPECT(ev.device_id == UINT32_MAX, "device resolved before cuInit");
  EXPECT(pop() == 0, "pop level != 0");
  EXPECT(events() == 3, "case2 count");
  EXPECT(batches() == 0, "case2 should not have fired yet");

  // -------- Case 3: non-stacked start/end, range ids from the injection ----
  reset();
  StartA_t startA = (StartA_t)a.core[NVTX_CBID_CORE_RangeStartA];
  End_t end = (End_t)a.core[NVTX_CBID_CORE_RangeEnd];
  nvtxRangeId_t r1 = startA("phase_A");
  nvtxRangeId_t r2 = startA("phase_B");
  EXPECT(r1 != 0 && r2 != 0 && r1 != r2, "range ids not unique");
  end(r1);
  last(&ev);
  EXPECT(ev.kind == NVTX_KIND_RANGE_END && ev.range_id == r1, "end range id");
  EXPECT(events() == 3, "case3 count");

  // -------- Case 4: Ex variant with color + payload --------
  reset();
  nvtxEventAttributes_t attr;
  memset(&attr, 0, sizeof(attr));
  attr.version = NVTX_VERSION;
  attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
  attr.colorType = NVTX_COLOR_ARGB;
  attr.color = 0xff112233u;
  attr.payloadType = NVTX_PAYLOAD_TYPE_UNSIGNED_INT64;
  attr.payload.ullValue = 0xdeadbeefcafef00dULL;
  attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
  attr.message.ascii = "ex_event";
  ((PushEx_t)a.core[NVTX_CBID_CORE_RangePushEx])(&attr);
  msg = last(&ev);
  EXPECT(ev.color == 0xff112233u, "ex color");
  EXPECT(ev.payload == 0xdeadbeefcafef00dULL, "ex payload");
  EXPECT(strcmp(msg, "ex_event") == 0, "ex message");
  pop();

  // -------- Case 5: domains + registered strings (Python nvtx's path) -------
  reset();
  DomainCreateA_t createA =
      (DomainCreateA_t)a.core2[NVTX_CBID_CORE2_DomainCreateA];
  RegisterStringA_t regA =
      (RegisterStringA_t)a.core2[NVTX_CBID_CORE2_DomainRegisterStringA];
  DomainPushEx_t dpush =
      (DomainPushEx_t)a.core2[NVTX_CBID_CORE2_DomainRangePushEx];
  DomainPop_t dpop = (DomainPop_t)a.core2[NVTX_CBID_CORE2_DomainRangePop];

  nvtxDomainHandle_t d = createA("TensorRT-LLM");
  EXPECT(d != NULL, "domain create");
  EXPECT(names() == 1, "domain name should be announced on create");
  nvtxStringHandle_t s = regA(d, "forward_step");
  EXPECT(s != NULL && regA(d, "forward_step") == s, "registered string dedup");

  memset(&attr, 0, sizeof(attr));
  attr.version = NVTX_VERSION;
  attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
  attr.messageType = NVTX_MESSAGE_TYPE_REGISTERED;
  attr.message.registered = s;
  dpush(d, &attr);
  msg = last(&ev);
  EXPECT(ev.kind == NVTX_KIND_RANGE_PUSH, "domain push kind");
  EXPECT(ev.domain_id != 0, "domain push should carry the domain id");
  EXPECT(strcmp(msg, "forward_step") == 0, "registered string not resolved");
  uint32_t trtDomain = ev.domain_id;
  dpop(d);
  last(&ev);
  EXPECT(ev.kind == NVTX_KIND_RANGE_POP && ev.domain_id == trtDomain,
         "domain pop");
  EXPECT(events() == 2, "case5 count");
  EXPECT(names() == 1, "no re-announce within the interval");

  // -------- Case 6: a second client copy shares domains --------
  // E.g. torch and the Python nvtx package in the same process.
  reset();
  static Client b;
  clientInit(&b);
  g_initClient = &b;
  EXPECT(initNvtx(getExportTable) == 1, "second client init");
  nvtxDomainHandle_t d2 =
      ((DomainCreateA_t)b.core2[NVTX_CBID_CORE2_DomainCreateA])("TensorRT-LLM");
  EXPECT(d2 == d, "same domain name should map to the same handle");
  EXPECT(names() == 0, "existing domain should not be re-announced on create");

  // -------- Case 7: resource naming fires nvtx_resource_name --------
  reset();
  ((NameOsThreadA_t)a.core[NVTX_CBID_CORE_NameOsThreadA])(1234, "worker");
  ((NameCudaStreamA_t)a.cudart[NVTX_CBID_CUDART_NameCudaStreamA])(
      (void *)(uintptr_t)0xabc, "compute_stream");
  EXPECT(names() == 2, "case7 names");
  EXPECT(events() == 0, "case7 should not capture events");

  // -------- Case 8: batch fires when full --------
  reset();
  // The default batch size from CMakeLists.txt is 256. Push that many
  // events on this thread; that should fire exactly one batch.
  for (int i = 0; i < 256; ++i)
    markA("x");
  EXPECT(events() == 256, "case8 events");
  EXPECT(batches() == 1, "case8 batches");
  // One more event — should sit in a new batch, not fire yet.
  markA("tail");
  EXPECT(events() == 257, "case8 tail event");
  EXPECT(batches() == 1, "case8 should still be 1 batch");

  // -------- Case 8b: a batch also fires once its oldest event is stale ------
  reset();
  usleep(150 * 1000); // > kMaxBatchAgeNs; "tail" above is now stale
  markA("late");
  EXPECT(batches() == 1, "stale batch should fire on the next event");

  // -------- Case 8c: long messages, truncation and the message arena -------
  // Messages up to 1023 bytes arrive intact; longer ones are cut there.
  static char longMsg[2001];
  memset(longMsg, 'x', 600);
  longMsg[600] = '\0';
  reset();
  markA(longMsg);
  msg = last(&ev);
  EXPECT(strlen(msg) == 600 && memcmp(msg, longMsg, 600) == 0,
         "600-byte message intact");
  memset(longMsg, 'y', 2000);
  longMsg[2000] = '\0';
  markA(longMsg);
  msg = last(&ev);
  EXPECT(strlen(msg) == 1023 && memcmp(msg, longMsg, 1023) == 0,
         "2000-byte message truncated to 1023");
  // The pending batch's messages share a 64 KB arena; a batch fires early
  // once it might not fit another 1024-byte message, well before 256 events.
  // Case 8b left the batch empty, so it now holds the 601 + 1024 bytes
  // above; at 601 bytes per message the first flush comes 105 events later
  // and the next one 108 after that.
  memset(longMsg, 'x', 600);
  longMsg[600] = '\0';
  reset();
  for (int i = 0; i < 105; ++i)
    markA(longMsg);
  EXPECT(batches() == 0, "arena not yet full");
  markA(longMsg);
  EXPECT(batches() == 1, "full arena fires the batch");
  for (int i = 0; i < 107; ++i)
    markA(longMsg);
  EXPECT(batches() == 1, "second arena not yet full");
  markA(longMsg);
  EXPECT(batches() == 2, "second full arena fires the batch");

  // -------- Case 9: force-capture off restores cold path --------
  force(0);
  reset();
  pushA("skipped");
  pop();
  // Without force-capture nothing should run past the early exit, unless a
  // USDT consumer has the probe armed: a parca-agent on the host attaches to
  // any process carrying parcagpu's probes, this one included.
  if (consumerAttached())
    fprintf(stderr, "SKIP: case9 cold path (a USDT consumer is attached)\n");
  else
    EXPECT(events() == 0, "case9 cold path");

  // -------- Case 10: cuInit points NVTX_INJECTION64_PATH at the library ----
  // only on glibc 2.41 and later, where setenv is safe against other threads
  // reading the environment; older versions leave it unset.
  EXPECT(initCuda() == 1, "InitializeInjection returned non-1");
  Dl_info info;
  EXPECT(dladdr((void *)initNvtx, &info) && info.dli_fname, "dladdr");
  const char *inj = getenv("NVTX_INJECTION64_PATH");
  int major = 0, minor = 0;
  sscanf(gnu_get_libc_version(), "%d.%d", &major, &minor);
  if (major > 2 || (major == 2 && minor >= 41))
    EXPECT(inj && strcmp(inj, info.dli_fname) == 0,
           "NVTX_INJECTION64_PATH should point at libparcagpucupti.so");
  else
    EXPECT(inj == NULL, "NVTX_INJECTION64_PATH should stay unset before glibc "
                        "2.41");

  // -------- Case 11: launches come from driver callbacks only, and NVTX ----
  // events carry the correlation ID of their thread's latest launch.
  EXPECT(__cupti_runtime_api_callback != NULL, "no CUPTI subscription");
  EXPECT(
      __mock_cupti_is_callback_enabled(CUPTI_CB_DOMAIN_DRIVER_API,
                                       CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel),
      "driver cuLaunchKernel should be subscribed");
  EXPECT(__mock_cupti_is_callback_enabled(
             CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch),
         "driver cuGraphLaunch should be subscribed");
  EXPECT(!__mock_cupti_is_callback_enabled(
             CUPTI_CB_DOMAIN_RUNTIME_API,
             CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000),
         "runtime cudaLaunchKernel should not be subscribed");
  EXPECT(!__mock_cupti_is_callback_enabled(
             CUPTI_CB_DOMAIN_RUNTIME_API,
             CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000),
         "runtime cudaGraphLaunch should not be subscribed");

  force(1);
  reset();
  pushA("before_launch");
  last(&ev);
  EXPECT(ev.correlation_id == 0, "no launch yet, correlation id should be 0");
  pop();

  driverLaunch(CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, 4242);
  pushA("after_launch");
  last(&ev);
  EXPECT(ev.correlation_id == 4242,
         "event after a launch should carry its correlation id");
  pop();
  last(&ev);
  EXPECT(ev.correlation_id == 4242, "still the latest launch at pop");

  driverLaunch(CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, 4243);
  markA("after_graph_launch");
  last(&ev);
  EXPECT(ev.correlation_id == 4243,
         "event after a graph launch should carry its correlation id");

  // A thread that never launched carries 0, not another thread's launch.
  g_threadPush = pushA;
  g_threadPop = pop;
  pthread_t t;
  EXPECT(pthread_create(&t, NULL, pushOnFreshThread, NULL) == 0,
         "pthread_create");
  pthread_join(t, NULL);
  last(&ev);
  EXPECT(ev.kind == NVTX_KIND_RANGE_POP && ev.correlation_id == 0,
         "a thread with no launch should carry correlation id 0");
  force(0);

  fprintf(stderr, "PASS\n");
  return 0;
}
