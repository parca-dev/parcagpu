/*
 * Mock CUDA Driver API for testing
 * Provides minimal implementation of cuDriverGetVersion for test environment
 */

#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

// Mock cuCtxSynchronize: returns at once (no GPU work to wait for), or,
// with MOCK_CTX_SYNC_MS=<ms>, after that long, like a context whose GPU
// work waits for another process.
CUresult cuCtxSynchronize(void) {
  const char *e = getenv("MOCK_CTX_SYNC_MS");
  if (e) {
    long ms = atol(e);
    struct timespec ts = {ms / 1000, (ms % 1000) * 1000000L};
    nanosleep(&ts, NULL);
  }
  return CUDA_SUCCESS;
}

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
