// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0
//
// A wait that runs when the calling thread exits, and when it calls exit()
// before any exit handler, until a condition clears or a timeout passes.
#ifndef PARCAGPU_THREAD_EXIT_WAIT_H_
#define PARCAGPU_THREAD_EXIT_WAIT_H_

#include <cstdint>

namespace parcagpu {

// When the calling thread exits, or calls exit() (which runs the thread's
// thread_local destructors before any exit handler), waits while `busy()`
// is true, at most `timeoutNs`. Registering takes the dynamic loader's lock:
// call it at initialization, never on a callback path. It lives in its own
// file because a thread_local with a destructor registers on the first use
// of any thread_local in its file that needs dynamic initialization.
void waitOnThreadExit(bool (*busy)(), uint64_t timeoutNs);

} // namespace parcagpu

#endif // PARCAGPU_THREAD_EXIT_WAIT_H_
