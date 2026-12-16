#include <cuda.h>
#include <cupti.h>
#include <cupti_pcsampling.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

// Define callback function types if not already defined by CUPTI headers
#ifndef CUpti_BufferRequestFunc
typedef void (*CUpti_BufferRequestFunc)(uint8_t **buffer, size_t *size,
                                        size_t *maxNumRecords);
#endif

#ifndef CUpti_BufferCompletedFunc
typedef void (*CUpti_BufferCompletedFunc)(CUcontext ctx, uint32_t streamId,
                                          uint8_t *buffer, size_t size,
                                          size_t validSize);
#endif

// Global storage for registered callbacks (exported for test access)
CUpti_CallbackFunc __cupti_runtime_api_callback = NULL;
void *__cupti_runtime_api_userdata = NULL;
CUpti_BufferRequestFunc __cupti_buffer_requested_callback = NULL;
CUpti_BufferCompletedFunc __cupti_buffer_completed_callback = NULL;

// Mock implementations of CUPTI APIs used by cupti-prof.c

CUptiResult cuptiActivityFlushPeriod(uint32_t period) {
  fprintf(stderr, "[MOCK_CUPTI] cuptiActivityFlushPeriod(%u)\n", period);
  return CUPTI_SUCCESS;
}

CUptiResult cuptiGetResultString(CUptiResult result, const char **str) {
  static const char *success = "CUPTI_SUCCESS";
  static const char *error = "CUPTI_ERROR";
  *str = (result == CUPTI_SUCCESS) ? success : error;
  return CUPTI_SUCCESS;
}

static int __cupti_subscribed = 0;
static void __pc_state_subscribed(void);
static void __pc_state_finalized(void);

CUptiResult cuptiSubscribe(CUpti_SubscriberHandle *subscriber,
                           CUpti_CallbackFunc callback, void *userdata) {
  fprintf(stderr, "[MOCK_CUPTI] cuptiSubscribe()\n");
  // Another CUPTI client holding the subscriber slot, etc.
  const char *fail = getenv("MOCK_CUPTI_SUBSCRIBE_RESULT");
  if (fail && atoi(fail) != 0)
    return (CUptiResult)atoi(fail);
  // CUPTI takes one subscriber per process.
  if (__cupti_subscribed)
    return CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED;
  __cupti_subscribed = 1;
  __cupti_runtime_api_callback = callback;
  __cupti_runtime_api_userdata = userdata;
  *subscriber = (CUpti_SubscriberHandle)0x1234;
  __pc_state_subscribed();
  return CUPTI_SUCCESS;
}

// Subscribed (domain, cbid) pairs, so the harness can mirror real CUPTI
// dispatch.
#define MOCK_MAX_ENABLED 512
static struct {
  CUpti_CallbackDomain domain;
  CUpti_CallbackId cbid;
} __enabled_cbs[MOCK_MAX_ENABLED];
static size_t __enabled_cb_count = 0;

// Domains enabled as a whole (cuptiEnableDomain), by domain number.
static int __enabled_domains[CUPTI_CB_DOMAIN_SIZE];

static void __pc_state_driver_domain(uint32_t on);

CUptiResult cuptiEnableDomain(uint32_t enable,
                              CUpti_SubscriberHandle subscriber,
                              CUpti_CallbackDomain domain) {
  (void)subscriber;
  fprintf(stderr, "[MOCK_CUPTI] cuptiEnableDomain(enable=%u, domain=%u)\n",
          enable, domain);
  if (domain >= CUPTI_CB_DOMAIN_SIZE)
    return CUPTI_ERROR_INVALID_PARAMETER;
  __enabled_domains[domain] = enable != 0;
  if (domain == CUPTI_CB_DOMAIN_DRIVER_API)
    __pc_state_driver_domain(enable != 0);
  return CUPTI_SUCCESS;
}

int __mock_cupti_is_callback_enabled(CUpti_CallbackDomain domain,
                                     CUpti_CallbackId cbid) {
  if (domain < CUPTI_CB_DOMAIN_SIZE && __enabled_domains[domain])
    return 1;
  for (size_t i = 0; i < __enabled_cb_count; i++) {
    if (__enabled_cbs[i].domain == domain && __enabled_cbs[i].cbid == cbid) {
      return 1;
    }
  }
  return 0;
}

CUptiResult cuptiEnableCallback(uint32_t enable,
                                CUpti_SubscriberHandle subscriber,
                                CUpti_CallbackDomain domain,
                                CUpti_CallbackId cbid) {
  (void)subscriber; // Mark as intentionally unused
  fprintf(stderr,
          "[MOCK_CUPTI] cuptiEnableCallback(enable=%u, domain=%u, cbid=%u)\n",
          enable, domain, cbid);
  if (enable) {
    if (!__mock_cupti_is_callback_enabled(domain, cbid) &&
        __enabled_cb_count < MOCK_MAX_ENABLED) {
      __enabled_cbs[__enabled_cb_count].domain = domain;
      __enabled_cbs[__enabled_cb_count].cbid = cbid;
      __enabled_cb_count++;
    }
  } else {
    for (size_t i = 0; i < __enabled_cb_count; i++) {
      if (__enabled_cbs[i].domain == domain && __enabled_cbs[i].cbid == cbid) {
        __enabled_cbs[i] = __enabled_cbs[--__enabled_cb_count];
        break;
      }
    }
  }
  return CUPTI_SUCCESS;
}

// The process that registered the activity callbacks, where CUPTI's worker
// thread runs. A fork() child has no such thread.
static pid_t __activity_pid;

CUptiResult
cuptiActivityRegisterCallbacks(CUpti_BufferRequestFunc funcBufferRequested,
                               CUpti_BufferCompletedFunc funcBufferCompleted) {
  fprintf(stderr, "[MOCK_CUPTI] cuptiActivityRegisterCallbacks()\n");
  __activity_pid = getpid();
  __cupti_buffer_requested_callback = funcBufferRequested;
  __cupti_buffer_completed_callback = funcBufferCompleted;
  return CUPTI_SUCCESS;
}

CUptiResult cuptiActivityEnable(CUpti_ActivityKind kind) {
  fprintf(stderr, "[MOCK_CUPTI] cuptiActivityEnable(kind=%u)\n", kind);
  return CUPTI_SUCCESS;
}

// MOCK_CUBIN_CRC_DELAY_MS=<ms>: cuptiGetCubinCrc takes that long, so the
// module load callback that calls it is still running while another thread
// goes on. __mock_cubin_crc_running counts the calls in progress, and
// __mock_flushes_during_crc the activity flushes made meanwhile.
int __mock_cubin_crc_running;
int __mock_flushes_during_crc;

// PC sampling enabled on how many contexts (cuptiPCSamplingEnable minus
// cuptiPCSamplingDisable), forced activity flushes so far, and the first
// of the two when the first forced flush came (-1 before it).
int __mock_pc_enabled_count;
int __mock_forced_flushes;
int __mock_pc_enabled_at_flush = -1;

CUptiResult cuptiActivityFlushAll(uint32_t flag) {
  fprintf(stderr, "[MOCK_CUPTI] cuptiActivityFlushAll(flag=%u)\n", flag);
  // CUPTI waits for its worker thread to do the flush. In a fork() child of
  // the process that set CUPTI up that thread doesn't exist, and the wait
  // never ends.
  if (__activity_pid && getpid() != __activity_pid) {
    fprintf(stderr, "[MOCK_CUPTI] cuptiActivityFlushAll in a forked child: "
                    "waiting forever, as CUPTI does\n");
    for (;;)
      pause();
  }
  if (flag & CUPTI_ACTIVITY_FLAG_FLUSH_FORCED) {
    if (__atomic_fetch_add(&__mock_forced_flushes, 1, __ATOMIC_ACQ_REL) == 0)
      __atomic_store_n(
          &__mock_pc_enabled_at_flush,
          __atomic_load_n(&__mock_pc_enabled_count, __ATOMIC_ACQUIRE),
          __ATOMIC_RELEASE);
  }
  if (__atomic_load_n(&__mock_cubin_crc_running, __ATOMIC_ACQUIRE)) {
    fprintf(stderr, "[MOCK_CUPTI] cuptiActivityFlushAll while a callback is "
                    "in cuptiGetCubinCrc\n");
    __atomic_fetch_add(&__mock_flushes_during_crc, 1, __ATOMIC_RELEASE);
  }
  // Don't actually call any callbacks during flush to avoid issues during
  // cleanup
  (void)flag;
  return CUPTI_SUCCESS;
}

// Track iteration state per buffer
typedef struct {
  uint8_t *buffer;
  size_t offset;
} BufferIterState;

static BufferIterState iter_state = {NULL, 0};

CUptiResult cuptiActivityGetNextRecord(uint8_t *buffer,
                                       size_t validBufferSizeBytes,
                                       CUpti_Activity **record) {
  // Reset state if this is a new buffer
  if (iter_state.buffer != buffer) {
    iter_state.buffer = buffer;
    iter_state.offset = 0;
  }

  // Check if we've reached the end
  if (iter_state.offset >= validBufferSizeBytes) {
    iter_state.buffer = NULL;
    iter_state.offset = 0;
    return CUPTI_ERROR_MAX_LIMIT_REACHED;
  }

  // Get the record at current offset
  CUpti_Activity *activity = (CUpti_Activity *)(buffer + iter_state.offset);

  // Determine record size based on kind
  size_t recordSize = 0;
  switch (activity->kind) {
  case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL:
  case CUPTI_ACTIVITY_KIND_KERNEL:
    // Use CUpti_ActivityKernel5 which includes graphId and graphNodeId
    recordSize = sizeof(CUpti_ActivityKernel5);
    break;
  case CUPTI_ACTIVITY_KIND_GRAPH_TRACE:
    recordSize = sizeof(CUpti_ActivityGraphTrace);
    break;
  default:
    // Unknown kind, can't continue
    iter_state.buffer = NULL;
    iter_state.offset = 0;
    return CUPTI_ERROR_INVALID_KIND;
  }

  // Advance offset for next call
  iter_state.offset += recordSize;

  *record = activity;
  return CUPTI_SUCCESS;
}

CUptiResult cuptiActivityGetNumDroppedRecords(CUcontext context,
                                              uint32_t streamId,
                                              size_t *dropped) {
  (void)context; // Mark as intentionally unused
  (void)streamId;
  *dropped = 0;
  return CUPTI_SUCCESS;
}

static void __pc_state_getid(void);

CUptiResult cuptiGetContextId(CUcontext context, uint32_t *contextId) {
  __pc_state_getid();
  // Mock contexts are small integers (1 + GPU index, see test_cupti_prof),
  // so the context pointer doubles as its ID. NULL keeps the old fixed ID.
  *contextId = context ? (uint32_t)(uintptr_t)context : 1;
  return CUPTI_SUCCESS;
}

// Detaches CUPTI: the callbacks enabled so far are gone, as in real CUPTI.
CUptiResult cuptiFinalize(void) {
  fprintf(stderr, "[MOCK_CUPTI] cuptiFinalize()\n");
  __enabled_cb_count = 0;
  memset(__enabled_domains, 0, sizeof(__enabled_domains));
  __pc_state_driver_domain(0);
  __pc_state_finalized();
  return CUPTI_SUCCESS;
}

CUptiResult cuptiUnsubscribe(CUpti_SubscriberHandle subscriber) {
  (void)subscriber; // Mark as intentionally unused
  fprintf(stderr, "[MOCK_CUPTI] cuptiUnsubscribe()\n");
  __cupti_subscribed = 0;
  return CUPTI_SUCCESS;
}

// =========================================================================
// PC Sampling mock — uses a real cubin from pc_sample_toy for realistic
// CRC, offsets, and source-line correlation.
// =========================================================================

// Real cubin loaded from file (set MOCK_CUBIN_PATH, or auto-detected).
static char *__cubin_data = NULL;
static size_t __cubin_size = 0;
static uint64_t __cubin_crc = 0;

// CRC function shared between cuptiGetCubinCrc and internal use.
static uint64_t __compute_crc(const void *data, size_t size) {
  const uint8_t *bytes = (const uint8_t *)data;
  uint64_t crc = 0xDEADBEEFULL;
  for (size_t i = 0; i < size; i++)
    crc = crc * 31 + bytes[i];
  return crc;
}

static void __load_cubin(void) {
  if (__cubin_data)
    return;
  const char *path = getenv("MOCK_CUBIN_PATH");
  if (!path) {
    fprintf(stderr, "[MOCK_CUPTI] MOCK_CUBIN_PATH not set, no cubin loaded\n");
    return;
  }
  FILE *f = fopen(path, "rb");
  if (!f) {
    fprintf(stderr, "[MOCK_CUPTI] Failed to open cubin: %s\n", path);
    return;
  }
  fseek(f, 0, SEEK_END);
  __cubin_size = (size_t)ftell(f);
  fseek(f, 0, SEEK_SET);
  __cubin_data = (char *)malloc(__cubin_size);
  if (fread(__cubin_data, 1, __cubin_size, f) != __cubin_size) {
    fprintf(stderr, "[MOCK_CUPTI] Short read on cubin: %s\n", path);
    free(__cubin_data);
    __cubin_data = NULL;
    __cubin_size = 0;
    fclose(f);
    return;
  }
  fclose(f);
  __cubin_crc = __compute_crc(__cubin_data, __cubin_size);
  fprintf(stderr, "[MOCK_CUPTI] Loaded cubin: %s (%zu bytes, crc=0x%lx)\n",
          path, __cubin_size, __cubin_crc);
}

CUptiResult cuptiGetVersion(uint32_t *version) {
  *version = 24;
  return CUPTI_SUCCESS;
}

// Per-context PC sampling state, like real CUPTI: start/stop take a context,
// and starting a started context or stopping a stopped one is an error. The
// counters are printed by __mock_pc_report so tests can assert
// the profiler never stops a context it did not start.
#define MOCK_MAX_CTX 64
static int __pc_started[MOCK_MAX_CTX + 1];
static int __pc_starts, __pc_stops, __pc_bad_starts, __pc_bad_stops;
static int __pc_cur_started, __pc_max_started;
static int __pc_getdata_unknown;
// cuptiGetSassToSourceCorrelation calls, and those passed a module's copy of
// the cubin after that module was unloaded (MOCK_CUBIN_RELOAD).
static int __sass_lookups, __sass_unloaded_cubin;
static const char *__unloaded_cubin;
// MOCK_PC_UNKNOWN_CTX=<id>: GetData on that context returns
// CUPTI_ERROR_UNKNOWN, as real CUPTI does when another process is already
// sampling the GPU. Starts on it are counted to check the profiler backs off.
static int __pc_unknown_ctx = -1;
static int __pc_unknown_ctx_starts;
// Sampling period set per context (0 = not set).
static uint32_t __pc_period[MOCK_MAX_CTX + 1];
// cuptiPCSamplingEnable calls made inside a CONTEXT_CREATED callback. Real
// CUPTI's first enable dlopens libnvperf_host there, while the driver holds
// its context lock, which deadlocks against a thread inside dlopen whose
// constructor creates a context.
static __thread int __in_context_created;
static int __pc_enables_in_context_created;

// MOCK_PC_STATE_FILE=<path>: a shared mapping of the per-context state, for
// tests that watch it from outside the process: for each context index i
// (0..MOCK_MAX_CTX), uint32 [2i] = sampling now, [2i+1] = starts so far;
// then bad starts, bad stops, and cuptiGetContextId calls; then, per context
// index, whether PC sampling is enabled; then, per context index, the
// hardware buffer size set, MB (0 = not set since enabled); then whether the
// driver API domain is enabled as a whole (the PC sampling gate's callbacks);
// then cuptiFinalize calls, cuptiSubscribe calls, and 1 + the cuptiFinalize
// calls made before the first cuptiPCSamplingEnable (0 = no enable yet).
static uint32_t *__pc_state_file;
#define MOCK_PC_ENABLED_WORD (2 * (MOCK_MAX_CTX + 1) + 3)
#define MOCK_PC_HWBUF_WORD (MOCK_PC_ENABLED_WORD + MOCK_MAX_CTX + 1)
#define MOCK_PC_DRIVER_DOMAIN_WORD (MOCK_PC_HWBUF_WORD + MOCK_MAX_CTX + 1)
#define MOCK_PC_FINALIZE_WORD (MOCK_PC_DRIVER_DOMAIN_WORD + 1)
#define MOCK_PC_SUBSCRIBE_WORD (MOCK_PC_FINALIZE_WORD + 1)
#define MOCK_PC_FIRST_ENABLE_WORD (MOCK_PC_SUBSCRIBE_WORD + 1)
#define MOCK_PC_STATE_WORDS (MOCK_PC_FIRST_ENABLE_WORD + 1)

static void __pc_state_count(int word) {
  if (__pc_state_file)
    __atomic_fetch_add(&__pc_state_file[word], 1, __ATOMIC_RELEASE);
}

static void __pc_state_subscribed(void) {
  __pc_state_count(MOCK_PC_SUBSCRIBE_WORD);
}

static void __pc_state_finalized(void) {
  __pc_state_count(MOCK_PC_FINALIZE_WORD);
}

static void __pc_state_driver_domain(uint32_t on) {
  if (__pc_state_file)
    __atomic_store_n(&__pc_state_file[MOCK_PC_DRIVER_DOMAIN_WORD], on,
                     __ATOMIC_RELEASE);
}

static void __pc_state_enabled(CUcontext ctx, uint32_t on);

static void __pc_state_getid(void) {
  if (__pc_state_file)
    __atomic_fetch_add(&__pc_state_file[2 * (MOCK_MAX_CTX + 1) + 2], 1,
                       __ATOMIC_RELEASE);
}

static void __pc_state_bad(int stop) {
  if (__pc_state_file)
    __atomic_fetch_add(&__pc_state_file[2 * (MOCK_MAX_CTX + 1) + stop], 1,
                       __ATOMIC_RELEASE);
}

static void __pc_state_set(int i, int started) {
  if (!__pc_state_file)
    return;
  __atomic_store_n(&__pc_state_file[2 * i], (uint32_t)started,
                   __ATOMIC_RELEASE);
  if (started)
    __atomic_fetch_add(&__pc_state_file[2 * i + 1], 1, __ATOMIC_RELEASE);
}

static int __mock_ctx_index(CUcontext ctx) {
  uintptr_t id = ctx ? (uintptr_t)ctx : 1;
  return id <= MOCK_MAX_CTX ? (int)id : 0;
}

__attribute__((constructor)) static void __mock_pc_init(void) {
  const char *e = getenv("MOCK_PC_UNKNOWN_CTX");
  if (e)
    __pc_unknown_ctx = atoi(e);
  const char *f = getenv("MOCK_PC_STATE_FILE");
  if (f) {
    size_t size = MOCK_PC_STATE_WORDS * sizeof(uint32_t);
    int fd = open(f, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd >= 0 && ftruncate(fd, (off_t)size) == 0) {
      void *m = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
      if (m != MAP_FAILED)
        __pc_state_file = (uint32_t *)m;
    }
    if (fd >= 0)
      close(fd);
  }
}

static void __pc_state_enabled(CUcontext ctx, uint32_t on) {
  if (__pc_state_file)
    __atomic_store_n(
        &__pc_state_file[MOCK_PC_ENABLED_WORD + __mock_ctx_index(ctx)], on,
        __ATOMIC_RELEASE);
}

static void __pc_state_hwbuf(CUcontext ctx, uint32_t mb) {
  if (__pc_state_file)
    __atomic_store_n(
        &__pc_state_file[MOCK_PC_HWBUF_WORD + __mock_ctx_index(ctx)], mb,
        __ATOMIC_RELEASE);
}

// Exported: test_cupti_prof ends in _exit(), which skips destructors, so the
// harness calls this explicitly.
void __mock_pc_report(void) {
  fprintf(stderr,
          "[MOCK_CUPTI] pc_sampling summary: starts=%d stops=%d "
          "bad_starts=%d bad_stops=%d max_concurrent=%d still_started=%d "
          "getdata_unknown=%d unknown_ctx_starts=%d "
          "enables_in_context_created=%d sass_lookups=%d "
          "sass_unloaded_cubin=%d\n",
          __pc_starts, __pc_stops, __pc_bad_starts, __pc_bad_stops,
          __pc_max_started, __pc_cur_started, __pc_getdata_unknown,
          __pc_unknown_ctx_starts, __pc_enables_in_context_created,
          __sass_lookups, __sass_unloaded_cubin);
}

// MOCK_PC_ENABLE_ATEXIT=1: the first cuptiPCSamplingEnable registers an
// exit handler, as the real one does when it loads libnvperf_host
// (NVPW_CUDA_LoadDriver). __mock_nvperf_exit_ran is set when it runs, and
// __mock_nvperf_exit_flushes holds the forced activity flushes made before.
int __mock_nvperf_exit_ran;
int __mock_nvperf_exit_flushes = -1;

static void __mock_nvperf_exit(void) {
  __atomic_store_n(&__mock_nvperf_exit_flushes,
                   __atomic_load_n(&__mock_forced_flushes, __ATOMIC_ACQUIRE),
                   __ATOMIC_RELEASE);
  __atomic_store_n(&__mock_nvperf_exit_ran, 1, __ATOMIC_RELEASE);
  fprintf(stderr, "[MOCK_CUPTI] libnvperf_host exit handler\n");
}

CUptiResult cuptiPCSamplingEnable(CUpti_PCSamplingEnableParams *params) {
  static int registered;
  if (getenv("MOCK_PC_ENABLE_ATEXIT") &&
      !__atomic_exchange_n(&registered, 1, __ATOMIC_ACQ_REL))
    atexit(__mock_nvperf_exit);
  __atomic_fetch_add(&__mock_pc_enabled_count, 1, __ATOMIC_ACQ_REL);
  __pc_state_enabled(params->ctx, 1);
  if (__pc_state_file) {
    uint32_t zero = 0;
    __atomic_compare_exchange_n(
        &__pc_state_file[MOCK_PC_FIRST_ENABLE_WORD], &zero,
        1 + __atomic_load_n(&__pc_state_file[MOCK_PC_FINALIZE_WORD],
                            __ATOMIC_ACQUIRE),
        0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
  }
  if (__in_context_created)
    __atomic_fetch_add(&__pc_enables_in_context_created, 1, __ATOMIC_RELAXED);
  fprintf(stderr, "[MOCK_CUPTI] cuptiPCSamplingEnable()\n");
  return CUPTI_SUCCESS;
}

CUptiResult cuptiPCSamplingDisable(CUpti_PCSamplingDisableParams *params) {
  __atomic_fetch_sub(&__mock_pc_enabled_count, 1, __ATOMIC_ACQ_REL);
  __pc_period[__mock_ctx_index(params->ctx)] = 0;
  __pc_state_enabled(params->ctx, 0);
  __pc_state_hwbuf(params->ctx, 0);
  fprintf(stderr, "[MOCK_CUPTI] cuptiPCSamplingDisable()\n");
  return CUPTI_SUCCESS;
}

CUptiResult cuptiPCSamplingStart(CUpti_PCSamplingStartParams *params) {
  int i = __mock_ctx_index(params->ctx);
  if (i == __pc_unknown_ctx)
    __atomic_fetch_add(&__pc_unknown_ctx_starts, 1, __ATOMIC_RELAXED);
  if (__atomic_exchange_n(&__pc_started[i], 1, __ATOMIC_ACQ_REL)) {
    __atomic_fetch_add(&__pc_bad_starts, 1, __ATOMIC_RELAXED);
    __pc_state_bad(0);
    return CUPTI_ERROR_INVALID_OPERATION;
  }
  __atomic_fetch_add(&__pc_starts, 1, __ATOMIC_RELAXED);
  __pc_state_set(i, 1);
  int cur = __atomic_add_fetch(&__pc_cur_started, 1, __ATOMIC_ACQ_REL);
  int max = __atomic_load_n(&__pc_max_started, __ATOMIC_RELAXED);
  while (cur > max &&
         !__atomic_compare_exchange_n(&__pc_max_started, &max, cur, 0,
                                      __ATOMIC_RELAXED, __ATOMIC_RELAXED))
    ;
  return CUPTI_SUCCESS;
}

CUptiResult cuptiPCSamplingStop(CUpti_PCSamplingStopParams *params) {
  int i = __mock_ctx_index(params->ctx);
  if (!__atomic_exchange_n(&__pc_started[i], 0, __ATOMIC_ACQ_REL)) {
    __atomic_fetch_add(&__pc_bad_stops, 1, __ATOMIC_RELAXED);
    __pc_state_bad(1);
    return CUPTI_ERROR_INVALID_OPERATION;
  }
  __atomic_fetch_add(&__pc_stops, 1, __ATOMIC_RELAXED);
  __pc_state_set(i, 0);
  __atomic_sub_fetch(&__pc_cur_started, 1, __ATOMIC_ACQ_REL);
  return CUPTI_SUCCESS;
}

// Sampling period the mock reports, like a GB10's CUPTI default (2^10
// cycles). MOCK_PC_PERIOD overrides; 0 makes the getter fail.
CUptiResult cuptiPCSamplingGetConfigurationAttribute(
    CUpti_PCSamplingConfigurationInfoParams *params) {
  const char *e = getenv("MOCK_PC_PERIOD");
  uint32_t period = e ? (uint32_t)atoi(e) : 10;
  uint32_t set = __pc_period[__mock_ctx_index(params->ctx)];
  if (set && period)
    period = set;
  for (size_t i = 0; i < params->numAttributes; i++) {
    CUpti_PCSamplingConfigurationInfo *info =
        &params->pPCSamplingConfigurationInfo[i];
    if (info->attributeType !=
        CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_PERIOD)
      continue;
    if (period == 0) {
      info->attributeStatus = CUPTI_ERROR_NOT_SUPPORTED;
      return CUPTI_ERROR_NOT_SUPPORTED;
    }
    info->attributeData.samplingPeriodData.samplingPeriod = period;
    info->attributeStatus = CUPTI_SUCCESS;
  }
  return CUPTI_SUCCESS;
}

CUptiResult cuptiPCSamplingSetConfigurationAttribute(
    CUpti_PCSamplingConfigurationInfoParams *params) {
  for (size_t i = 0; i < params->numAttributes; i++) {
    CUpti_PCSamplingConfigurationInfo *info =
        &params->pPCSamplingConfigurationInfo[i];
    if (info->attributeType ==
        CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_PERIOD)
      __pc_period[__mock_ctx_index(params->ctx)] =
          info->attributeData.samplingPeriodData.samplingPeriod;
    else if (info->attributeType ==
             CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_HARDWARE_BUFFER_SIZE)
      __pc_state_hwbuf(params->ctx,
                       (uint32_t)(info->attributeData.hardwareBufferSizeData
                                      .hardwareBufferSize >>
                                  20));
  }
  fprintf(stderr, "[MOCK_CUPTI] cuptiPCSamplingSetConfigurationAttribute()\n");
  return CUPTI_SUCCESS;
}

CUptiResult cuptiPCSamplingGetNumStallReasons(
    CUpti_PCSamplingGetNumStallReasonsParams *params) {
  *params->numStallReasons = 3;
  return CUPTI_SUCCESS;
}

static const char *__mock_stall_names[] = {
    "smsp__pcsamp_warps_issue_stalled_not_selected",
    "smsp__pcsamp_warps_issue_stalled_math_pipe_throttle",
    "smsp__pcsamp_warps_issue_stalled_barrier",
};

CUptiResult
cuptiPCSamplingGetStallReasons(CUpti_PCSamplingGetStallReasonsParams *params) {
  size_t n = params->numStallReasons < 3 ? params->numStallReasons : 3;
  for (size_t i = 0; i < n; i++) {
    strncpy(params->stallReasons[i], __mock_stall_names[i],
            CUPTI_STALL_REASON_STRING_SIZE - 1);
    params->stallReasons[i][CUPTI_STALL_REASON_STRING_SIZE - 1] = '\0';
    params->stallReasonIndex[i] = (uint32_t)i;
  }
  return CUPTI_SUCCESS;
}

// ---------------------------------------------------------------------------
// Synthetic PC samples using real offsets from pc_sample_toy.cu kernels.
// Offsets extracted from nvdisasm -g on the sm_121 cubin.
// ---------------------------------------------------------------------------

typedef struct {
  const char *functionName;
  uint32_t functionIndex;
  uint64_t pcOffset;
  // Expected source correlation for this offset:
  uint32_t lineNumber;
  const char *fileName;
  const char *dirName;
} MockPCSample;

// Representative offsets covering all three kernels and distinct source lines.
// Offsets and line numbers from: nvdisasm -g -c pc_sample_toy.sm_121.cubin
static MockPCSample __mock_samples[] = {
    // shmem_bounce — shared-memory bouncing kernel
    {"_Z12shmem_bouncePfiy", 0, 0x00b0, 54, "pc_sample_toy.cu",
     "/home/tpr/src/parcagpu-proton/microbenchmarks"}, // STS [R2], R3
    {"_Z12shmem_bouncePfiy", 0, 0x00d0, 55, "pc_sample_toy.cu",
     "/home/tpr/src/parcagpu-proton/microbenchmarks"}, // BAR.SYNC
    {"_Z12shmem_bouncePfiy", 0, 0x01f0, 58, "pc_sample_toy.cu",
     "/home/tpr/src/parcagpu-proton/microbenchmarks"}, // LDS (inner loop)
    {"_Z12shmem_bouncePfiy", 0, 0x0230, 58, "pc_sample_toy.cu",
     "/home/tpr/src/parcagpu-proton/microbenchmarks"}, // FFMA (inner loop)
    {"_Z12shmem_bouncePfiy", 0, 0x0250, 59, "pc_sample_toy.cu",
     "/home/tpr/src/parcagpu-proton/microbenchmarks"}, // BAR.SYNC (inner loop)

    // hash_churn — integer bit-twiddling kernel
    {"_Z10hash_churnPjiy", 1, 0x0050, 34, "pc_sample_toy.cu",
     "/home/tpr/src/parcagpu-proton/microbenchmarks"}, // IMAD (idx calc)
    {"_Z10hash_churnPjiy", 1, 0x0080, 39, "pc_sample_toy.cu",
     "/home/tpr/src/parcagpu-proton/microbenchmarks"}, // LDCU (loop start)
    {"_Z10hash_churnPjiy", 1, 0x0180, 40, "pc_sample_toy.cu",
     "/home/tpr/src/parcagpu-proton/microbenchmarks"}, // IMAD.SHL (h ^= h <<
                                                       // 13)

    // trig_storm — FP math kernel
    {"_Z10trig_stormPfiy", 2, 0x0050, 21, "pc_sample_toy.cu",
     "/home/tpr/src/parcagpu-proton/microbenchmarks"}, // IMAD (idx calc)
    {"_Z10trig_stormPfiy", 2, 0x00b0, 25, "pc_sample_toy.cu",
     "/home/tpr/src/parcagpu-proton/microbenchmarks"}, // FMUL (x * 0.001f)
    {"_Z10trig_stormPfiy", 2, 0x0f30, 27, "pc_sample_toy.cu",
     "/home/tpr/src/parcagpu-proton/microbenchmarks"}, // FMUL (sinf*cosf inner)
};
#define NUM_MOCK_SAMPLES (sizeof(__mock_samples) / sizeof(__mock_samples[0]))

static int __pc_get_data_calls = 0;
// Per-sample stall reason storage.  Allocated once and reused — pointers
// into this array are placed in each CUpti_PCSamplingPCData.
#define MAX_PC_DATA 16
static CUpti_PCSamplingStallReason __pc_stall_storage[MAX_PC_DATA][3];

// Most recent correlation ID from kernel launches.  The test harness
// updates this via __mock_pc_enqueue_correlation on every launch.
// cuptiPCSamplingGetData assigns recent IDs (counting back from the latest)
// so they overlap with traces still in the gpuTraceFixer's pcTraces map.
static volatile uint32_t __pc_latest_correlation = 0;

void __mock_pc_enqueue_correlation(uint32_t correlation_id) {
  __pc_latest_correlation = correlation_id;
}

CUptiResult cuptiPCSamplingGetData(CUpti_PCSamplingGetDataParams *params) {
  CUpti_PCSamplingData *data = params->pcSamplingData;

  if (__mock_ctx_index(params->ctx) == __pc_unknown_ctx) {
    __atomic_fetch_add(&__pc_getdata_unknown, 1, __ATOMIC_RELAXED);
    return CUPTI_ERROR_UNKNOWN;
  }

  if (data->collectNumPcs == 0) {
    data->totalNumPcs = 0;
    data->remainingNumPcs = 0;
    return CUPTI_SUCCESS;
  }

  // Cycle through the sample table, emitting a batch each time.
  static size_t sample_cursor = 0;
  size_t count = data->collectNumPcs < 4 ? data->collectNumPcs : 4;
  if (count > NUM_MOCK_SAMPLES)
    count = NUM_MOCK_SAMPLES;
  if (count > MAX_PC_DATA)
    count = MAX_PC_DATA;

  data->totalNumPcs = count;
  data->remainingNumPcs = 0;
  data->totalSamples = count * 9;

  for (size_t i = 0; i < count; i++) {
    MockPCSample *s = &__mock_samples[(sample_cursor + i) % NUM_MOCK_SAMPLES];
    CUpti_PCSamplingPCData *pc = &data->pPcData[i];
    pc->size = sizeof(CUpti_PCSamplingPCData);
    pc->cubinCrc = __cubin_crc;
    pc->pcOffset = s->pcOffset;
    pc->functionIndex = s->functionIndex;
    pc->functionName = (char *)s->functionName;
    pc->stallReasonCount = 3;
    pc->stallReason = __pc_stall_storage[i];
    for (size_t j = 0; j < 3; j++) {
      pc->stallReason[j].pcSamplingStallReasonIndex = (uint32_t)j;
      pc->stallReason[j].samples = (uint32_t)(5 - j * 2);
    }
    // Assign a correlation ID from recent-but-not-too-recent launches.
    // Offset by 20 from the latest to ensure the cuda_correlation BPF
    // probe has had time to fire and the trace is in pcTraces.
    uint32_t latest = __pc_latest_correlation;
    uint32_t back = 20 + (uint32_t)(count - 1 - i);
    pc->correlationId = (latest > back) ? latest - back : 0;
  }
  sample_cursor = (sample_cursor + count) % NUM_MOCK_SAMPLES;
  return CUPTI_SUCCESS;
}

CUptiResult cuptiGetCubinCrc(CUpti_GetCubinCrcParams *params) {
  const char *delay = getenv("MOCK_CUBIN_CRC_DELAY_MS");
  if (delay) {
    long ms = atol(delay);
    struct timespec ts = {ms / 1000, (ms % 1000) * 1000000L};
    __atomic_fetch_add(&__mock_cubin_crc_running, 1, __ATOMIC_ACQ_REL);
    nanosleep(&ts, NULL);
    __atomic_fetch_sub(&__mock_cubin_crc_running, 1, __ATOMIC_ACQ_REL);
  }
  params->cubinCrc = __compute_crc(params->cubin, params->cubinSize);
  return CUPTI_SUCCESS;
}

// Source correlation: look up the offset in our known table.
// Falls back to zeros if the offset isn't in the table (same as real CUPTI
// when debug info is missing).
CUptiResult cuptiGetSassToSourceCorrelation(
    CUpti_GetSassToSourceCorrelationParams *params) {
  __atomic_fetch_add(&__sass_lookups, 1, __ATOMIC_RELAXED);
  if (__unloaded_cubin && params->cubin == __unloaded_cubin)
    __atomic_fetch_add(&__sass_unloaded_cubin, 1, __ATOMIC_RELAXED);
  for (size_t i = 0; i < NUM_MOCK_SAMPLES; i++) {
    MockPCSample *s = &__mock_samples[i];
    if (params->pcOffset == s->pcOffset && params->functionName &&
        strcmp(params->functionName, s->functionName) == 0) {
      params->lineNumber = s->lineNumber;
      params->fileName = strdup(s->fileName);
      params->dirName = strdup(s->dirName);
      return CUPTI_SUCCESS;
    }
  }
  // Unknown offset — no source info available.
  params->lineNumber = 0;
  params->fileName = NULL;
  params->dirName = NULL;
  return CUPTI_SUCCESS;
}

// MOCK_CUBIN_RELOAD=1: after the module above, load the same cubin into a
// second module and unload the first, as a JIT or a multi-device process can.
// CUPTI hands each module its own copy of the cubin and frees it when that
// module unloads; lookups through the first module's copy are counted.
static void __mock_reload_module(CUpti_ResourceData *resData,
                                 CUpti_ModuleResourceData *modData) {
  char *copy = (char *)malloc(modData->cubinSize);
  memcpy(copy, modData->pCubin, modData->cubinSize);
  fprintf(stderr, "[MOCK_CUPTI] Loading the cubin again (%p), unloading %p\n",
          (void *)copy, (const void *)modData->pCubin);
  CUpti_ModuleResourceData second = *modData;
  second.pCubin = copy;
  resData->resourceDescriptor = &second;
  __cupti_runtime_api_callback(__cupti_runtime_api_userdata,
                               CUPTI_CB_DOMAIN_RESOURCE,
                               CUPTI_CBID_RESOURCE_MODULE_LOADED, resData);
  resData->resourceDescriptor = modData;
  __cupti_runtime_api_callback(
      __cupti_runtime_api_userdata, CUPTI_CB_DOMAIN_RESOURCE,
      CUPTI_CBID_RESOURCE_MODULE_UNLOAD_STARTING, resData);
  __unloaded_cubin = modData->pCubin;
}

// =========================================================================
// Resource callback helper — called from test harness after init.
// Fires CONTEXT_CREATED and MODULE_LOADED with the real cubin.
// =========================================================================

void __mock_cupti_fire_resource_callbacks(int num_contexts) {
  if (!__cupti_runtime_api_callback)
    return;

  __load_cubin();

  fprintf(stderr, "[MOCK_CUPTI] Firing resource callbacks (%d contexts)\n",
          num_contexts);

  // 1. CONTEXT_CREATED, one context per simulated GPU (ctx = 1 + index).
  CUpti_ResourceData resData;
  if (num_contexts < 1)
    num_contexts = 1;
  for (int c = 1; c <= num_contexts && c <= MOCK_MAX_CTX; c++) {
    memset(&resData, 0, sizeof(resData));
    resData.context = (CUcontext)(uintptr_t)c;
    __in_context_created = 1;
    __cupti_runtime_api_callback(__cupti_runtime_api_userdata,
                                 CUPTI_CB_DOMAIN_RESOURCE,
                                 CUPTI_CBID_RESOURCE_CONTEXT_CREATED, &resData);
    __in_context_created = 0;
  }
  memset(&resData, 0, sizeof(resData));
  resData.context = (CUcontext)(uintptr_t)0x1;

  // 2. MODULE_LOADED with the real cubin.
  CUpti_ModuleResourceData modData;
  memset(&modData, 0, sizeof(modData));
  if (__cubin_data) {
    modData.pCubin = __cubin_data;
    modData.cubinSize = __cubin_size;
  } else {
    // Fallback: minimal fake cubin if no file was loaded.
    static const char fake[] = {0x7f, 'E', 'L', 'F', 0, 0, 0, 0,
                                0,    0,   0,   0,   0, 0, 0, 0};
    modData.pCubin = fake;
    modData.cubinSize = sizeof(fake);
  }
  resData.resourceDescriptor = &modData;
  // Inside cuModuleLoad, as the driver does for a module loaded from a file.
  CUmodule module = NULL;
  cuModuleLoad_params loadParams = {&module, "/proc/self/exe"};
  CUpti_CallbackData loadCb;
  memset(&loadCb, 0, sizeof(loadCb));
  loadCb.functionParams = &loadParams;
  loadCb.context = resData.context;
  int loadEnabled = __mock_cupti_is_callback_enabled(
      CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuModuleLoad);
  loadCb.callbackSite = CUPTI_API_ENTER;
  if (loadEnabled)
    __cupti_runtime_api_callback(__cupti_runtime_api_userdata,
                                 CUPTI_CB_DOMAIN_DRIVER_API,
                                 CUPTI_DRIVER_TRACE_CBID_cuModuleLoad, &loadCb);
  __cupti_runtime_api_callback(__cupti_runtime_api_userdata,
                               CUPTI_CB_DOMAIN_RESOURCE,
                               CUPTI_CBID_RESOURCE_MODULE_LOADED, &resData);
  loadCb.callbackSite = CUPTI_API_EXIT;
  if (loadEnabled)
    __cupti_runtime_api_callback(__cupti_runtime_api_userdata,
                                 CUPTI_CB_DOMAIN_DRIVER_API,
                                 CUPTI_DRIVER_TRACE_CBID_cuModuleLoad, &loadCb);
  if (getenv("MOCK_CUBIN_RELOAD"))
    __mock_reload_module(&resData, &modData);
}

CUptiResult cuptiActivityDisable(CUpti_ActivityKind kind) {
  (void)kind;
  return CUPTI_SUCCESS;
}
