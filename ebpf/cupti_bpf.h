// SPDX-License-Identifier: GPL-2.0
// Copyright 2026 The Parca Authors
//
// CUPTI BPF definitions — shared between test/bpf/ and production cuda.ebpf.c.
//
// Contains BPF-side layouts for:
//   - CUpti_ActivityKernel5 (kernel activity records)
//   - CUpti_PCSamplingPCData (PC sampling records)
//   - CUpti_PCSamplingStallReason (stall reason entries)

#ifndef CUPTI_BPF_H
#define CUPTI_BPF_H

// ---------------------------------------------------------------------------
// Kernel activity records
// ---------------------------------------------------------------------------

// CUpti_ActivityKind values we care about
#define CUPTI_ACTIVITY_KIND_KERNEL 3
#define CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL 10

// Matches the layout of CUpti_ActivityKernel5 exactly.
// Explicit padding replaces __packed__ to avoid unnecessary unaligned-access
// handling in BPF.  The struct uses aligned(8) and a static size assert.
struct cupti_activity_kernel5 {
  u32 kind;            // offset 0   - CUpti_ActivityKind
  u8 _pad1[12];        // offset 4   - cacheConfig, sharedMemConfig,
                       //              registersPerThread,
                       //              partitionedGlobalCache x2
  u64 start;           // offset 16  - kernel start timestamp (ns)
  u64 end;             // offset 24  - kernel end timestamp (ns)
  u64 completed;       // offset 32  - completion timestamp
  u32 device_id;       // offset 40
  u32 context_id;      // offset 44
  u32 stream_id;       // offset 48
  u8 _pad2[40];        // offset 52  - gridX/Y/Z, blockX/Y/Z,
                       //              staticSharedMemory,
                       //              dynamicSharedMemory,
                       //              localMemoryPerThread,
                       //              localMemoryTotal
  u32 correlation_id;  // offset 92
  s64 grid_id;         // offset 96
  u64 name_ptr;        // offset 104 - const char* (user-space pointer)
  u64 _reserved0;      // offset 112
  u64 queued;          // offset 120
  u64 submitted;       // offset 128
  u8 _pad3[8];         // offset 136 - launchType, isSharedMemoryCarveout,
                       //              sharedMemoryCarveoutRequested,
                       //              padding, sharedMemoryExecuted
  u64 graph_node_id;   // offset 144
  u32 shmem_limit_cfg; // offset 152 - CUpti_FuncShmemLimitConfig
  u32 graph_id;        // offset 156
} __attribute__((aligned(8)));

_Static_assert(sizeof(struct cupti_activity_kernel5) == 160,
               "cupti_activity_kernel5 size mismatch");

// ---------------------------------------------------------------------------
// PC sampling records
// ---------------------------------------------------------------------------

#define STALL_REASON_NAME_LEN 64
#define MAX_STALL_REASONS 64
#define MAX_PC_BATCH_SIZE 512
#define MAX_FUNC_NAME 128

// Matches CUpti_PCSamplingStallReason (packed, aligned 8).
struct cupti_stall_reason {
  u32 stall_reason_index;
  u32 samples;
};

// Matches CUpti_PCSamplingPCData (packed, aligned 8).
// Contains user-space pointers that BPF chases with bpf_probe_read_user.
// We read the base 56-byte struct, then conditionally read correlationId
// if the size field indicates CUPTI 12.4+ / v22+ (size > 56).
struct cupti_pc_data {
  u64 size; // struct size (56 = pre-12.4, 60+ = CUDA 12.4+)
  u64 cubin_crc;
  u64 pc_offset;
  u32 function_index;
  u32 _pc_pad;
  u64 function_name_ptr; // const char* in user-space
  u64 stall_reason_count;
  u64 stall_reason_ptr; // CUpti_PCSamplingStallReason* in user-space
} __attribute__((__packed__)) __attribute__((aligned(8)));

#define CUPTI_PC_DATA_BASE_SIZE 56

// ---------------------------------------------------------------------------
// NVTX events
// ---------------------------------------------------------------------------
//
// BPF-side mirror of struct nvtx_event from parcagpu/src/nvtx.h. The host
// collector batches records of this exact layout and exposes them via the
// `nvtx_event_batch` USDT probe (pointer-array of count records). The BPF
// reader follows each pointer, copies the record, and chases `message` via
// bpf_probe_read_user_str up to NVTX_MAX_MSG_LEN bytes (including the NUL).
// Messages are mostly short, so readers should forward only the bytes the
// read returned (bpf_ringbuf_output from a scratch buffer) rather than
// reserving NVTX_MAX_MSG_LEN per record. Layout must stay in lockstep with
// parcagpu's src/nvtx.h.
//
// The `message` field is a user pointer (8 bytes on the platforms we care
// about). It points into the producing thread's per-thread message arena,
// guaranteed to be live until the batch fires, so this BPF-side read is
// safe even though batching defers the probe call.

#define NVTX_KIND_RANGE_PUSH 1
#define NVTX_KIND_RANGE_POP 2
#define NVTX_KIND_RANGE_START 3
#define NVTX_KIND_RANGE_END 4
#define NVTX_KIND_MARK 5

#define NVTX_RESOURCE_OS_THREAD 1
#define NVTX_RESOURCE_CUDA_STREAM 2
#define NVTX_RESOURCE_CUDA_DEVICE 3
#define NVTX_RESOURCE_CUDA_KERNEL 4
#define NVTX_RESOURCE_DOMAIN 5

// Must match parcagpu/src/nvtx_collector.cpp kMsgCap.
#define NVTX_MAX_MSG_LEN 1024

struct cupti_nvtx_event {
  u64 timestamp_ns; // offset 0   - CLOCK_MONOTONIC (not wall clock) at the NVTX
                    // call
  u32 tid;          // offset 8
  u32 correlation_id; // offset 12
  u32 domain_id;      // offset 16  - 0 = default; else see NVTX_RESOURCE_DOMAIN
  u16 kind;           // offset 20  - NVTX_KIND_*
  u16 flags;          // offset 22  - reserved; 0 in v1
  u32 color;          // offset 24  - ARGB; 0 if unset
  u32 device_id;   // offset 28  - thread's current device; UINT32_MAX unknown
  u64 payload;     // offset 32
  u64 range_id;    // offset 40  - RANGE_START/END pairing
  u64 message_ptr; // offset 48  - user pointer; BPF resolves via probe_read
} __attribute__((aligned(8)));

_Static_assert(sizeof(struct cupti_nvtx_event) == 56,
               "cupti_nvtx_event size mismatch with parcagpu/src/nvtx.h");

// ---------------------------------------------------------------------------
// Kernel execution stats (kernel_stats probe)
// ---------------------------------------------------------------------------

// Must match parcagpu/src/kernel_stats.h kMaxEntriesPerFiring.
#define KERNEL_STATS_MAX_ENTRIES 256

// arg0 of kernel_stats. Timestamps are CUPTI kernel timestamps.
struct cupti_kernel_stats_header {
  u64 start_ns; // offset 0  - earliest kernel start in the interval
  u64 end_ns;   // offset 8  - latest kernel end in the interval
  u32 seq;      // offset 16 - per-process firing counter
  u32 flags;    // offset 20 - KERNEL_STATS_FLAG_* (0 in older shims)
} __attribute__((aligned(8)));

// Entry name_ptr is CUPTI's own name string, which CUPTI never frees: it may
// be read after the probe returns. Without this flag the name is a copy freed
// when the probe returns, so it must be read during the probe.
#define KERNEL_STATS_FLAG_STABLE_NAMES (1u << 0)
// Counts and durations are estimates scaled up from the launches made while
// CUPTI was attached, not exact (see parcagpu/src/kernel_stats.h
// kFlagSampled).
#define KERNEL_STATS_FLAG_SAMPLED (1u << 1)

_Static_assert(
    sizeof(struct cupti_kernel_stats_header) == 24,
    "cupti_kernel_stats_header size mismatch with parcagpu/src/kernel_stats.h");

// arg1 of kernel_stats points to arg2 pointers to these. Each is a delta for
// one (device, stream, kernel name) since the previous firing.
struct cupti_kernel_stats_entry {
  u32 device_id;  // offset 0  - CUDA ordinal
  u32 stream_id;  // offset 4
  u64 executions; // offset 8  - kernel records, graph kernel nodes included
  u64 total_ns;   // offset 16 - sum of end - start
  u64 name_ptr;   // offset 24 - user pointer to the NUL-terminated mangled name
} __attribute__((aligned(8)));

_Static_assert(
    sizeof(struct cupti_kernel_stats_entry) == 32,
    "cupti_kernel_stats_entry size mismatch with parcagpu/src/kernel_stats.h");

#endif // CUPTI_BPF_H
