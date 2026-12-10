/*
 * Mock CUDA Driver API for testing
 * Provides minimal implementation of cuDriverGetVersion for test environment
 */

#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Mock implementation of cuDriverGetVersion
// Returns CUDA 12.8.1 (12081) to enable PC sampling in tests
CUresult cuDriverGetVersion(int *driverVersion) {
  if (driverVersion == NULL) {
    return CUDA_ERROR_INVALID_VALUE;
  }

  // Version format: major * 1000 + minor * 10 + patch
  // 12.8.1 = 12 * 1000 + 8 * 10 + 1 = 12081
  *driverVersion = 12081;

  if (getenv("PARCAGPU_DEBUG") != NULL) {
    fprintf(stderr, "[MOCK_CUDA] cuDriverGetVersion() -> 12.8.1 (12081)\n");
  }

  return CUDA_SUCCESS;
}

// Mock cuCtxSynchronize — no-op in test (no real GPU work to wait for)
CUresult cuCtxSynchronize(void) { return CUDA_SUCCESS; }

static __thread CUcontext mock_ctx_stack[8];
static __thread int mock_ctx_depth;

// Mock cuCtxGetDevice — mock contexts are 1 + device index (as in
// test_cupti_prof and mock_cupti); with no context current, device 0.
CUresult cuCtxGetDevice(CUdevice *device) {
  if (device == NULL) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  CUcontext c = mock_ctx_depth ? mock_ctx_stack[mock_ctx_depth - 1] : NULL;
  *device = c ? (CUdevice)((uintptr_t)c - 1) : 0;
  return CUDA_SUCCESS;
}

// Mock cuDeviceGetAttribute — return plausible H100-class values for the
// attributes parcagpu queries at context init. Anything not enumerated
// returns 0 (still success), so callers see a non-error but inert value.
CUresult cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib,
                              CUdevice dev) {
  (void)dev;
  if (pi == NULL) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  switch (attrib) {
  case CU_DEVICE_ATTRIBUTE_CLOCK_RATE:
    *pi = 1830000; // 1.83 GHz, H100 boost
    break;
  case CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT:
    *pi = 132; // H100 SXM5
    break;
  default:
    *pi = 0;
    break;
  }
  return CUDA_SUCCESS;
}

// Mock context stack (for cuCtxGetDevice); the harness never makes a context
// current, parcagpu pushes one to query its device.
CUresult cuCtxPushCurrent(CUcontext ctx) {
  if (mock_ctx_depth == 8) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mock_ctx_stack[mock_ctx_depth++] = ctx;
  return CUDA_SUCCESS;
}

CUresult cuCtxPopCurrent(CUcontext *ctx) {
  if (mock_ctx_depth == 0) {
    return CUDA_ERROR_INVALID_CONTEXT;
  }
  CUcontext c = mock_ctx_stack[--mock_ctx_depth];
  if (ctx) {
    *ctx = c;
  }
  return CUDA_SUCCESS;
}

// A UUID per device: "MOCKGPU-", zeros, then the device index in byte 15.
// parcagpu dlsyms cuDeviceGetUuid_v2 by name, as real drivers export both.
// Only CUDA 13+ headers map cuDeviceGetUuid to _v2, so define each explicitly
// to get the same exports whichever headers the mock is built against.
#undef cuDeviceGetUuid
CUresult cuDeviceGetUuid_v2(CUuuid *uuid, CUdevice dev) {
  if (uuid == NULL) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  memcpy(uuid->bytes, "MOCKGPU-", 8);
  memset(uuid->bytes + 8, 0, 8);
  uuid->bytes[15] = (char)dev;
  return CUDA_SUCCESS;
}

CUresult cuDeviceGetUuid(CUuuid *uuid, CUdevice dev) {
  return cuDeviceGetUuid_v2(uuid, dev);
}

CUresult cuDeviceGetPCIBusId(char *pciBusId, int len, CUdevice dev) {
  if (pciBusId == NULL || len < 13) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  snprintf(pciBusId, len, "0000:%02x:00.0", 0x10 + dev);
  return CUDA_SUCCESS;
}

// CUDA events for parcagpu's event timing. An event records the
// CLOCK_MONOTONIC time of its cuEventRecord; work "completes" at once, so
// elapsed times are the host time between the two records.
#include <time.h>

struct mock_event {
  uint64_t ns;
  int recorded;
};

static uint64_t mock_now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

CUresult cuEventCreate(CUevent *ev, unsigned int flags) {
  (void)flags;
  struct mock_event *e = calloc(1, sizeof(*e));
  if (!ev || !e)
    return CUDA_ERROR_INVALID_VALUE;
  *ev = (CUevent)e;
  return CUDA_SUCCESS;
}

CUresult cuEventDestroy_v2(CUevent ev) {
  free(ev);
  return CUDA_SUCCESS;
}

CUresult cuEventRecord(CUevent ev, CUstream stream) {
  (void)stream;
  struct mock_event *e = (struct mock_event *)ev;
  if (!e)
    return CUDA_ERROR_INVALID_HANDLE;
  e->ns = mock_now_ns();
  e->recorded = 1;
  return CUDA_SUCCESS;
}

CUresult cuEventQuery(CUevent ev) {
  return ev ? CUDA_SUCCESS : CUDA_ERROR_INVALID_HANDLE;
}

CUresult cuEventElapsedTime(float *ms, CUevent start, CUevent end) {
  struct mock_event *s = (struct mock_event *)start;
  struct mock_event *e = (struct mock_event *)end;
  if (!ms || !s || !e || !s->recorded || !e->recorded)
    return CUDA_ERROR_INVALID_HANDLE;
  *ms = (float)((double)((int64_t)(e->ns - s->ns)) / 1e6);
  return CUDA_SUCCESS;
}

CUresult cuStreamCreate(CUstream *stream, unsigned int flags) {
  (void)flags;
  static int dummy;
  if (!stream)
    return CUDA_ERROR_INVALID_VALUE;
  *stream = (CUstream)&dummy;
  return CUDA_SUCCESS;
}

// MOCK_CUDA_CAPTURING=1: every stream reports an active capture.
CUresult cuStreamIsCapturing(CUstream stream, CUstreamCaptureStatus *status) {
  (void)stream;
  if (!status)
    return CUDA_ERROR_INVALID_VALUE;
  *status = getenv("MOCK_CUDA_CAPTURING") ? CU_STREAM_CAPTURE_STATUS_ACTIVE
                                          : CU_STREAM_CAPTURE_STATUS_NONE;
  return CUDA_SUCCESS;
}

CUresult cuThreadExchangeStreamCaptureMode(CUstreamCaptureMode *mode) {
  static __thread CUstreamCaptureMode current = CU_STREAM_CAPTURE_MODE_GLOBAL;
  if (!mode)
    return CUDA_ERROR_INVALID_VALUE;
  CUstreamCaptureMode prev = current;
  current = *mode;
  *mode = prev;
  return CUDA_SUCCESS;
}
