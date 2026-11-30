// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0
//
// Unit test for callback_name.h: symbolName is only read for kernel
// launches. No GPU needed.

#include "callback_name.h"

#include <cstdio>

using namespace parcagpu;

static int failures = 0;

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
      failures++;                                                              \
    }                                                                          \
  } while (0)

int main() {
  // A bad pointer, like the one CUPTI can leave in symbolName for calls
  // that aren't kernel launches. Only compared, never read.
  const char *bad = reinterpret_cast<const char *>(0x1);
  const char *kernel = "my_kernel";
  const char *func = "someApi";

  CUpti_CallbackData cb{};
  cb.functionName = func;

  // Kernel launches use the kernel name.
  cb.symbolName = kernel;
  CHECK(callbackName(CUPTI_CB_DOMAIN_RUNTIME_API,
                     CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000,
                     &cb) == kernel);
  CHECK(callbackName(CUPTI_CB_DOMAIN_RUNTIME_API,
                     CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060,
                     &cb) == kernel);
  CHECK(callbackName(CUPTI_CB_DOMAIN_DRIVER_API,
                     CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, &cb) == kernel);
  CHECK(callbackName(CUPTI_CB_DOMAIN_DRIVER_API,
                     CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
                     &cb) == kernel);

  // ... and the function name if CUPTI left symbolName null.
  cb.symbolName = nullptr;
  CHECK(callbackName(CUPTI_CB_DOMAIN_RUNTIME_API,
                     CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000,
                     &cb) == func);

  // Everything else ignores symbolName.
  cb.symbolName = bad;
  CHECK(callbackName(CUPTI_CB_DOMAIN_RUNTIME_API,
                     CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000,
                     &cb) == func);
  CHECK(callbackName(CUPTI_CB_DOMAIN_RUNTIME_API,
                     CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000,
                     &cb) == func);
  CHECK(callbackName(CUPTI_CB_DOMAIN_DRIVER_API,
                     CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch, &cb) == func);
  CHECK(callbackName(CUPTI_CB_DOMAIN_DRIVER_API,
                     CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz, &cb) == func);
  CHECK(callbackName(CUPTI_CB_DOMAIN_RUNTIME_API,
                     CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy_v3020, &cb) == func);
  CHECK(callbackName(CUPTI_CB_DOMAIN_DRIVER_API,
                     CUPTI_DRIVER_TRACE_CBID_cuMemAlloc_v2, &cb) == func);

  if (failures) {
    fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  printf("PASS\n");
  return 0;
}
