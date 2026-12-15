// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

#ifndef PARCAGPU_CALLBACK_NAME_H_
#define PARCAGPU_CALLBACK_NAME_H_

#include <cupti.h>

#include "Profiler/Cupti/CuptiCallbacks.h"

namespace parcagpu {

// Whether a runtime or driver API callback launches a kernel.
inline bool isKernelLaunch(CUpti_CallbackDomain domain, CUpti_CallbackId cbid) {
  if (domain == CUPTI_CB_DOMAIN_DRIVER_API)
    return proton::isKernel(cbid);
  if (domain != CUPTI_CB_DOMAIN_RUNTIME_API)
    return false;
  switch (cbid) {
  case CUPTI_RUNTIME_TRACE_CBID_cudaLaunch_v3020:
  case CUPTI_RUNTIME_TRACE_CBID_cudaLaunch_ptsz_v7000:
  case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000:
  case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000:
  case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_v11060:
  case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernelExC_ptsz_v11060:
  case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_v9000:
  case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernel_ptsz_v9000:
  case CUPTI_RUNTIME_TRACE_CBID_cudaLaunchCooperativeKernelMultiDevice_v9000:
    return true;
  default:
    return false;
  }
}

// The name to report for a runtime or driver API callback: the kernel name for
// a kernel launch, else the API function name. CUPTI's symbolName is only
// trustworthy for driver kernel launches. For other calls, such as
// cudaGraphLaunch, it isn't always null and can point anywhere. For runtime
// kernel launches it can be garbage too: the first cudaLaunchKernel on a new
// thread has been seen with symbolName 0x8000000001 at both ENTER and EXIT,
// while the cuLaunchKernel under it had the right name. So a runtime launch
// takes driverName, the name callbackName gave the driver launch it made (same
// correlation ID), or null if there was none; symbolName is never read.
inline const char *callbackName(CUpti_CallbackDomain domain,
                                CUpti_CallbackId cbid,
                                const CUpti_CallbackData *cbdata,
                                const char *driverName) {
  if (!isKernelLaunch(domain, cbid))
    return cbdata->functionName;
  if (domain == CUPTI_CB_DOMAIN_RUNTIME_API)
    return driverName ? driverName : cbdata->functionName;
  return cbdata->symbolName ? cbdata->symbolName : cbdata->functionName;
}

} // namespace parcagpu

#endif // PARCAGPU_CALLBACK_NAME_H_
