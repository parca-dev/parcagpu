// SPDX-License-Identifier: GPL-2.0
// eBPF program that reads CUPTI activity records via USDT probe.
// Attaches to the parcagpu:activity_batch USDT probe site(s) in
// the target shared library. The probe fires with
// (const void **ptrs, uint32_t num_activities) where ptrs is an array
// of pointers to raw CUPTI activity records of any kind.
// This program filters for kernel activities and sends them to user-space
// via ring buffer. Other activity kinds are skipped.
//
// Argument locations vary per probe site (encoded in .note.stapsdt).
// The Go loader parses the ELF notes, populates __bpf_usdt_specs,
// and attaches uprobes with a cookie carrying the spec ID so
// bpf_usdt_arg() reads from the correct register/memory at each site.

#include "vmlinux.h"
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>

// usdt_compat.h provides macros and guards so the otel-ebpf-profiler
// usdt headers compile in our vmlinux.h-based environment.
#include "usdt_compat.h"

#include "usdt_args.h"

#include "cupti_bpf.h"

// Program section for a parcagpu USDT probe. cilium/ebpf and libbpf accept
// "usdt/..."; aya does not, so the Rust parser (test/bpf-rs) builds this file
// with -DUSDT_SEC_PREFIX='"uprobe/"'.
#ifndef USDT_SEC_PREFIX
#define USDT_SEC_PREFIX "usdt/"
#endif
#define USDT_SEC(probe) SEC(USDT_SEC_PREFIX "parcagpu/" probe)

#define MAX_BATCH_SIZE 128
#define MAX_KERNEL_NAME 128
#define MAX_SYMBOL_BYTES 16384
#define SYMBOL_BUFFER_SIZE (MAX_SYMBOL_BYTES + 2)
#define MAX_CUBIN_SIZE (64 * 1024 * 1024) // 64MB safety cap

// USDT spec map — populated by Go loader before uprobe attachment.
// Keyed by spec ID (uint32); value is struct bpf_usdt_spec.
struct usdt_specs_t {
  __uint(type, BPF_MAP_TYPE_HASH);
  __type(key, u32);
  __type(value, struct bpf_usdt_spec);
  __uint(max_entries, 256);
} __bpf_usdt_specs SEC(".maps");

// Event sent to user-space for each kernel activity found.
struct kernel_event {
  u32 event_type; // EVENT_TYPE_KERNEL
#ifdef PARCAGPU_EXTENDED_PROBES
  u32 name_truncated;
#else
  u32 _pad;
#endif
  u64 start;
  u64 end;
  u32 correlation_id;
  u32 device_id;
  u32 stream_id;
  u32 graph_id;
  u64 graph_node_id;
#ifdef PARCAGPU_EXTENDED_PROBES
  s32 grid[3];
  s32 block[3];
  s32 static_smem;
  s32 dynamic_smem;
  u32 registers;
  u32 _launch_pad;
  char name[SYMBOL_BUFFER_SIZE];
#else
  char name[MAX_KERNEL_NAME];
#endif
};

// Cubin load/unload events — Go reads actual bytes via /proc/pid/mem.
struct cubin_event {
  u32 event_type; // EVENT_TYPE_CUBIN_LOADED or EVENT_TYPE_CUBIN_UNLOADED
  u32 _pad;
  u64 cubin_crc;
  u64 cubin_ptr; // user-space address (for /proc/pid/mem read)
  u64 cubin_size;
};

// Event type tags for the ring buffer.
#define EVENT_TYPE_KERNEL 1
#define EVENT_TYPE_CUBIN_LOADED 2
#define EVENT_TYPE_CUBIN_UNLOADED 3
#define EVENT_TYPE_PC_SAMPLE 4
#define EVENT_TYPE_ERROR 5
#define EVENT_TYPE_NVTX 6
#define EVENT_TYPE_NVTX_NAME 7
#define EVENT_TYPE_CUDA_BLOCKING_CALL 8

// Host blocking-call sample (cuda_blocking_call probe): one CUDA API call that
// blocked the calling thread (GPU wait, allocation, pinning, module load, ...).
struct cuda_blocking_call_event {
  u32 event_type;  // EVENT_TYPE_CUDA_BLOCKING_CALL
  s32 signed_cbid; // >0 runtime cbid, <0 driver cbid
  u64 start_ns;    // CLOCK_MONOTONIC at API ENTER
  u64 end_ns;      // CLOCK_MONOTONIC at API EXIT
  u64 weight_ns;   // blocked time this sample stands for
  u32 device_id;   // UINT32_MAX if unknown
  u32 tid;
};

// PC sample event sent to user-space.
struct pc_sample_event {
  u32 event_type; // EVENT_TYPE_PC_SAMPLE
  u32 stall_reason_count;
  u64 cubin_crc;
  u64 pc_offset;
  u32 function_index;
  u32 correlation_id; // kernel correlation ID (CUDA 12.4+ / CUPTI v22+, else 0)
#ifndef PARCAGPU_EXTENDED_PROBES
  char function_name[MAX_FUNC_NAME];
#endif
  struct cupti_stall_reason stall_reasons[MAX_STALL_REASONS];
#ifdef PARCAGPU_EXTENDED_PROBES
  u32 device_id;
  u32 name_truncated;
  char function_name[SYMBOL_BUFFER_SIZE];
#endif
};

// Error event sent to user-space.
#define MAX_ERROR_MSG 256
#define MAX_ERROR_COMPONENT 64
struct error_event {
  u32 event_type; // EVENT_TYPE_ERROR
  s32 error_code;
  char message[MAX_ERROR_MSG];
  char component[MAX_ERROR_COMPONENT];
};

// NVTX event sent to user-space: the collector's record plus its message.
// Records are variable-length: only the message bytes actually read (through
// the NUL) are sent.
struct nvtx_event {
  u32 event_type; // EVENT_TYPE_NVTX
  u32 _pad;
  struct cupti_nvtx_event data;
  char message[NVTX_MAX_MSG_LEN];
};

// NVTX resource name (thread, stream, device, domain).
#define MAX_NVTX_NAME 128
struct nvtx_name_event {
  u32 event_type; // EVENT_TYPE_NVTX_NAME
  u32 kind;       // NVTX_RESOURCE_*
  u64 id;
  char name[MAX_NVTX_NAME];
};

// Upper bound on events per nvtx_event_batch fire. Matches the largest
// PARCAGPU_NVTX_BATCH_SIZE CMake allows; larger batches are truncated and
// counted in STAT_NVTX_TRUNCATED.
#define MAX_NVTX_BATCH 1024

// Scratch space for building a variable-length nvtx_event before copying it
// to the ring buffer; too big for the BPF stack.
struct {
  __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
  __type(key, u32);
  __type(value, struct nvtx_event);
  __uint(max_entries, 1);
} nvtx_scratch SEC(".maps");

#ifdef PARCAGPU_EXTENDED_PROBES
struct cuda_correlation_event {
  u32 event_type;
  u32 correlation_id;
  s32 signed_cbid;
  u32 name_truncated;
  char name[SYMBOL_BUFFER_SIZE];
};

// Build long-symbol records off-stack and emit only the bytes actually read.
union symbol_event {
  struct kernel_event kernel;
  struct pc_sample_event pc;
  struct cuda_correlation_event correlation;
};

struct {
  __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
  __type(key, u32);
  __type(value, union symbol_event);
  __uint(max_entries, 1);
} symbol_scratch SEC(".maps");

static __always_inline union symbol_event *get_symbol_scratch(void) {
  u32 zero = 0;
  return bpf_map_lookup_elem(&symbol_scratch, &zero);
}
#endif

// Ring buffer for sending events to user-space.
struct {
  __uint(type, BPF_MAP_TYPE_RINGBUF);
  __uint(max_entries, 1 << 20); // 1 MB
} events SEC(".maps");

#ifdef PARCAGPU_EXTENDED_PROBES
static __always_inline int submit_symbol_event(void *event, u32 header_size,
                                               u32 *truncated, u64 user_ptr) {
  char *name = (char *)event + header_size;
  long len = user_ptr ? bpf_probe_read_user_str(name, SYMBOL_BUFFER_SIZE,
                                                (void *)user_ptr)
                      : 0;
  *truncated = 0;
  if (len <= 0) {
    name[0] = '\0';
    len = 1;
  } else if (len > MAX_SYMBOL_BYTES + 1) {
    // The extra byte distinguishes an exact fit from a longer input.
    *truncated = 1;
    name[MAX_SYMBOL_BYTES] = '\0';
    len = MAX_SYMBOL_BYTES + 1;
  }
  return bpf_ringbuf_output(&events, event, header_size + len, 0);
}

#define SUBMIT_SYMBOL(evt, field, ptr)                                         \
  submit_symbol_event(evt, offsetof(typeof(*evt), field),                      \
                      &evt->name_truncated, ptr)
#endif

// CUPTI returns a list of hardware indices. The highest index can exceed
// the number of reason/sample pairs in any one record.
#ifdef PARCAGPU_EXTENDED_PROBES
#define STALL_NAME_SLOTS 1024
#define STALL_MAP_METADATA_SLOTS 2
#else
#define STALL_NAME_SLOTS MAX_STALL_REASONS
#define STALL_MAP_METADATA_SLOTS 1
#endif

// Stall reason name table — indexed by stall reason index.
// Value is a 64-byte null-terminated string.
struct {
  __uint(type, BPF_MAP_TYPE_ARRAY);
  __type(key, u32);
  __type(value, char[STALL_REASON_NAME_LEN]);
  __uint(max_entries, STALL_NAME_SLOTS);
} stall_reasons SEC(".maps");

// Refresh generation at index 0. The Rust build stores the slot count at 1.
struct {
  __uint(type, BPF_MAP_TYPE_ARRAY);
  __type(key, u32);
  __type(value, u32);
  __uint(max_entries, STALL_MAP_METADATA_SLOTS);
} stall_map_loaded SEC(".maps");

// Stats counters.
struct {
  __uint(type, BPF_MAP_TYPE_ARRAY);
  __type(key, u32);
  __type(value, u64);
  __uint(max_entries, 8);
} stats SEC(".maps");

enum stat_key {
  STAT_BATCHES = 0,         // number of batch probe invocations
  STAT_ACTIVITIES = 1,      // total activity records scanned
  STAT_KERNELS = 2,         // kernel activities emitted
  STAT_DROPS = 3,           // ring buffer full (events dropped)
  STAT_NVTX_BATCHES = 4,    // nvtx_event_batch probe invocations
  STAT_NVTX_EVENTS = 5,     // NVTX records read from batches
  STAT_NVTX_TRUNCATED = 6,  // NVTX records past MAX_NVTX_BATCH (skipped)
  STAT_BLOCKING_EVENTS = 7, // cuda_blocking_call probe fires
};

static __always_inline void add_stat(enum stat_key key, u64 n) {
  u32 k = key;
  u64 *val = bpf_map_lookup_elem(&stats, &k);
  if (val)
    __sync_fetch_and_add(val, n);
}

static __always_inline void bump_stat(enum stat_key key) { add_stat(key, 1); }

// The Rust collector uses these counters for probe invocations, including
// batches that emitted no records and repeated stall map notifications.
#ifdef PARCAGPU_EXTENDED_PROBES
enum probe_id {
  PROBE_ACTIVITY_BATCH,
  PROBE_STALL_REASON_MAP,
  PROBE_CUBIN_LOADED,
  PROBE_CUBIN_UNLOADED,
  PROBE_PC_SAMPLE_BATCH,
  PROBE_ERROR,
  PROBE_NVTX_EVENT_BATCH,
  PROBE_NVTX_RESOURCE_NAME,
  PROBE_KERNEL_EXECUTED,
  PROBE_CUDA_CORRELATION,
  PROBE_CUBIN_LOADED_FILE,
  PROBE_GPU_CONFIG,
  PROBE_DEVICE_INFO,
  PROBE_COUNT,
};

struct {
  __uint(type, BPF_MAP_TYPE_ARRAY);
  __uint(max_entries, PROBE_COUNT);
  __type(key, u32);
  __type(value, u64);
} probe_counts SEC(".maps");

static __always_inline void count_probe(u32 key) {
  u64 *val = bpf_map_lookup_elem(&probe_counts, &key);
  if (val)
    __sync_fetch_and_add(val, 1);
}
#define COUNT_PROBE(probe) count_probe(PROBE_##probe)
#else
#define COUNT_PROBE(probe) ((void)0)
#endif

USDT_SEC("activity_batch")
int BPF_USDT(handle_activity_batch, u64 ptrs_base, u32 num_activities) {
  COUNT_PROBE(ACTIVITY_BATCH);
#ifdef PARCAGPU_EXTENDED_PROBES
  union symbol_event *scratch = get_symbol_scratch();
  if (!scratch)
    return 0;
#endif

  bump_stat(STAT_BATCHES);

  if (num_activities > MAX_BATCH_SIZE)
    num_activities = MAX_BATCH_SIZE;

  // Iterate through pointers in the batch.
  // The loop bound is a compile-time constant so the verifier accepts it.
  for (u32 i = 0; i < MAX_BATCH_SIZE; i++) {
    if (i >= num_activities)
      break;

    // Read the i-th pointer from the array: ptrs[i]
    u64 record_ptr = 0;
    int ret = bpf_probe_read_user(&record_ptr, sizeof(record_ptr),
                                  (void *)(ptrs_base + (u64)i * sizeof(u64)));
    if (ret != 0 || record_ptr == 0)
      break;

    bump_stat(STAT_ACTIVITIES);

    // Read just the kind field first to decide how to handle this record.
    u32 kind = 0;
    ret = bpf_probe_read_user(&kind, sizeof(kind), (void *)record_ptr);
    if (ret != 0)
      continue;

    // Only process kernel activities; skip memcpy, memset, etc.
    if (kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL &&
        kind != CUPTI_ACTIVITY_KIND_KERNEL)
      continue;

    // Read the full kernel activity record.
    struct cupti_activity_kernel5 record = {};
    ret = bpf_probe_read_user(&record, sizeof(record), (void *)record_ptr);
    if (ret != 0)
      continue;

    bump_stat(STAT_KERNELS);

#ifdef PARCAGPU_EXTENDED_PROBES
    struct kernel_event *evt = &scratch->kernel;
#else
    // Reserve space in the ring buffer for the event.
    struct kernel_event *evt = bpf_ringbuf_reserve(&events, sizeof(*evt), 0);
    if (!evt) {
      bump_stat(STAT_DROPS);
      continue;
    }
#endif

    evt->event_type = EVENT_TYPE_KERNEL;
    evt->start = record.start;
    evt->end = record.end;
    evt->correlation_id = record.correlation_id;
    evt->device_id = record.device_id;
    evt->stream_id = record.stream_id;
    evt->graph_id = record.graph_id;
    evt->graph_node_id = record.graph_node_id;
#ifdef PARCAGPU_EXTENDED_PROBES
    __builtin_memcpy(evt->grid, record.grid, sizeof(evt->grid));
    __builtin_memcpy(evt->block, record.block, sizeof(evt->block));
    evt->static_smem = record.static_smem;
    evt->dynamic_smem = record.dynamic_smem;
    evt->registers = record.registers_per_thread;
    evt->_launch_pad = 0;
    if (SUBMIT_SYMBOL(evt, name, record.name_ptr) != 0)
      bump_stat(STAT_DROPS);
#else
    // Read kernel name string from user-space pointer.
    if (record.name_ptr) {
      bpf_probe_read_user_str(evt->name, sizeof(evt->name),
                              (void *)record.name_ptr);
    } else {
      evt->name[0] = '\0';
    }

    bpf_ringbuf_submit(evt, 0);
#endif
  }

  return 0;
}

#ifdef PARCAGPU_EXTENDED_PROBES
static long copy_stall_name(u32 index, void *data) {
  u64 *base = data;
  char name[STALL_REASON_NAME_LEN] = {};
  if (bpf_probe_read_user(name, sizeof(name),
                          (void *)(*base + (u64)index * sizeof(name))) != 0)
    name[0] = '\0';
  bpf_map_update_elem(&stall_reasons, &index, name, BPF_ANY);
  return 0;
}
#endif

USDT_SEC("stall_reason_map")
int BPF_USDT(handle_stall_reason_map, u64 names_base, u32 count) {
  COUNT_PROBE(STALL_REASON_MAP);
  u32 zero = 0;
  u32 *loaded = bpf_map_lookup_elem(&stall_map_loaded, &zero);
  if (!loaded)
    return 0;
#ifdef PARCAGPU_EXTENDED_PROBES
  if (!names_base || count == 0)
    return 0;
  if (count > STALL_NAME_SLOTS)
    count = STALL_NAME_SLOTS;
  bpf_loop(count, copy_stall_name, &names_base, 0);
  u32 one = 1;
  bpf_map_update_elem(&stall_map_loaded, &one, &count, BPF_ANY);
  __sync_fetch_and_add(loaded, 1);
#else
  if (*loaded)
    return 0;

  if (count > MAX_STALL_REASONS)
    count = MAX_STALL_REASONS;

  // Read each 64-byte name slot and store in the BPF map.
  for (u32 i = 0; i < MAX_STALL_REASONS; i++) {
    if (i >= count)
      break;

    char name[STALL_REASON_NAME_LEN] = {};
    int ret = bpf_probe_read_user(
        name, sizeof(name),
        (void *)(names_base + (u64)i * STALL_REASON_NAME_LEN));
    if (ret != 0)
      continue;

    bpf_map_update_elem(&stall_reasons, &i, name, BPF_ANY);
  }

  u32 one = 1;
  bpf_map_update_elem(&stall_map_loaded, &zero, &one, BPF_ANY);
#endif
  return 0;
}

USDT_SEC("cubin_loaded")
int BPF_USDT(handle_cubin_loaded, u64 cubin_crc, u64 cubin_ptr,
             u64 cubin_size) {
  COUNT_PROBE(CUBIN_LOADED);
  if (cubin_size == 0 || cubin_size > MAX_CUBIN_SIZE)
    return 0;

  struct cubin_event *evt = bpf_ringbuf_reserve(&events, sizeof(*evt), 0);
  if (!evt) {
    bump_stat(STAT_DROPS);
    return 0;
  }

  evt->event_type = EVENT_TYPE_CUBIN_LOADED;
  evt->cubin_crc = cubin_crc;
  evt->cubin_ptr = cubin_ptr;
  evt->cubin_size = cubin_size;
  bpf_ringbuf_submit(evt, 0);
  return 0;
}

USDT_SEC("cubin_unloaded")
int BPF_USDT(handle_cubin_unloaded, u64 cubin_crc) {
  COUNT_PROBE(CUBIN_UNLOADED);
  struct cubin_event *evt = bpf_ringbuf_reserve(&events, sizeof(*evt), 0);
  if (!evt) {
    bump_stat(STAT_DROPS);
    return 0;
  }

  evt->event_type = EVENT_TYPE_CUBIN_UNLOADED;
  evt->cubin_crc = cubin_crc;
  evt->cubin_ptr = 0;
  evt->cubin_size = 0;
  bpf_ringbuf_submit(evt, 0);
  return 0;
}

USDT_SEC("pc_sample_batch")
int BPF_USDT(handle_pc_sample_batch, u64 ptrs_base, u32 count) {
  COUNT_PROBE(PC_SAMPLE_BATCH);
#ifdef PARCAGPU_EXTENDED_PROBES
  union symbol_event *scratch = get_symbol_scratch();
  if (!scratch)
    return 0;
#endif
#ifdef PARCAGPU_EXTENDED_PROBES
  long device_id;
  if (bpf_usdt_arg(ctx, 2, &device_id) != 0)
    device_id = (u32)-1;
#endif
  if (count > MAX_PC_BATCH_SIZE)
    count = MAX_PC_BATCH_SIZE;

  for (u32 i = 0; i < MAX_PC_BATCH_SIZE; i++) {
    if (i >= count)
      break;

    // Read the i-th pointer from the array.
    u64 rec_ptr = 0;
    int ret = bpf_probe_read_user(&rec_ptr, sizeof(rec_ptr),
                                  (void *)(ptrs_base + (u64)i * sizeof(u64)));
    if (ret != 0 || rec_ptr == 0)
      continue;

    // Chase the pointer to read the CUPTI PC data record.
    struct cupti_pc_data rec = {};
    ret = bpf_probe_read_user(&rec, sizeof(rec), (void *)rec_ptr);
    if (ret != 0)
      continue;

#ifdef PARCAGPU_EXTENDED_PROBES
    struct pc_sample_event *evt = &scratch->pc;
#else
    // Reserve ring buffer space for the event.
    struct pc_sample_event *evt = bpf_ringbuf_reserve(&events, sizeof(*evt), 0);
    if (!evt) {
      bump_stat(STAT_DROPS);
      continue;
    }
#endif

    evt->event_type = EVENT_TYPE_PC_SAMPLE;
    evt->cubin_crc = rec.cubin_crc;
    evt->pc_offset = rec.pc_offset;
    evt->function_index = rec.function_index;
#ifdef PARCAGPU_EXTENDED_PROBES
    evt->device_id = device_id;

#endif

    // Read correlationId if the struct is large enough (CUDA 12.4+).
    // It sits right after the stallReason pointer at offset 56.
    evt->correlation_id = 0;
    if (rec.size > CUPTI_PC_DATA_BASE_SIZE) {
      u32 corr = 0;
      bpf_probe_read_user(&corr, sizeof(corr),
                          (void *)(rec_ptr + CUPTI_PC_DATA_BASE_SIZE));
      evt->correlation_id = corr;
    }

    // Chase the stall reason pointer.
    u32 sr_count = rec.stall_reason_count;
    if (sr_count > MAX_STALL_REASONS)
      sr_count = MAX_STALL_REASONS;
    evt->stall_reason_count = sr_count;

#ifdef PARCAGPU_EXTENDED_PROBES
    // Scratch records are reused. Never attribute stale counts after a read
    // error.
    if (!rec.stall_reason_ptr ||
        (sr_count > 0 &&
         bpf_probe_read_user(evt->stall_reasons,
                             sr_count * sizeof(struct cupti_stall_reason),
                             (void *)rec.stall_reason_ptr) != 0))
      evt->stall_reason_count = 0;
    if (SUBMIT_SYMBOL(evt, function_name, rec.function_name_ptr) != 0)
      bump_stat(STAT_DROPS);
#else
    if (rec.stall_reason_ptr && sr_count > 0) {
      bpf_probe_read_user(evt->stall_reasons,
                          sr_count * sizeof(struct cupti_stall_reason),
                          (void *)rec.stall_reason_ptr);
    }
    if (rec.function_name_ptr) {
      bpf_probe_read_user_str(evt->function_name, sizeof(evt->function_name),
                              (void *)rec.function_name_ptr);
    } else {
      evt->function_name[0] = '\0';
    }
    bpf_ringbuf_submit(evt, 0);
#endif
  }

  return 0;
}

USDT_SEC("error")
int BPF_USDT(handle_error, s32 code, u64 message_ptr, u64 component_ptr) {
  COUNT_PROBE(ERROR);
  struct error_event *evt = bpf_ringbuf_reserve(&events, sizeof(*evt), 0);
  if (!evt) {
    bump_stat(STAT_DROPS);
    return 0;
  }

  evt->event_type = EVENT_TYPE_ERROR;
  evt->error_code = code;
  evt->message[0] = '\0';
  evt->component[0] = '\0';
  if (message_ptr)
    bpf_probe_read_user_str(evt->message, sizeof(evt->message),
                            (void *)message_ptr);
  if (component_ptr)
    bpf_probe_read_user_str(evt->component, sizeof(evt->component),
                            (void *)component_ptr);
  bpf_ringbuf_submit(evt, 0);
  return 0;
}

struct nvtx_loop_ctx {
  u64 ptrs_base;
  struct nvtx_event *evt;
};

// bpf_loop callback: forwards record i of the batch. bpf_loop keeps the
// verifier from walking every iteration of the variable-length copy.
static long nvtx_forward_one(u64 i, void *data) {
  struct nvtx_loop_ctx *c = data;
  struct nvtx_event *evt = c->evt;

  u64 rec_ptr = 0;
  if (bpf_probe_read_user(&rec_ptr, sizeof(rec_ptr),
                          (void *)(c->ptrs_base + i * sizeof(u64))) != 0 ||
      rec_ptr == 0)
    return 0;
  if (bpf_probe_read_user(&evt->data, sizeof(evt->data), (void *)rec_ptr) != 0)
    return 0;
  bump_stat(STAT_NVTX_EVENTS);
  evt->event_type = EVENT_TYPE_NVTX;
  evt->_pad = 0;
  long len = 0;
  if (evt->data.message_ptr)
    len = bpf_probe_read_user_str(evt->message, sizeof(evt->message),
                                  (void *)evt->data.message_ptr);
  if (len <= 0) {
    evt->message[0] = '\0';
    len = 1;
  }
  if (len > NVTX_MAX_MSG_LEN)
    len = NVTX_MAX_MSG_LEN;
  if (bpf_ringbuf_output(&events, evt,
                         offsetof(struct nvtx_event, message) + len, 0) != 0)
    bump_stat(STAT_DROPS);
  return 0;
}

USDT_SEC("nvtx_event_batch")
int BPF_USDT(handle_nvtx_event_batch, u64 ptrs_base, u32 count) {
  COUNT_PROBE(NVTX_EVENT_BATCH);
  bump_stat(STAT_NVTX_BATCHES);

  if (count > MAX_NVTX_BATCH) {
    add_stat(STAT_NVTX_TRUNCATED, count - MAX_NVTX_BATCH);
    count = MAX_NVTX_BATCH;
  }

  u32 zero = 0;
  struct nvtx_loop_ctx c = {
      .ptrs_base = ptrs_base,
      .evt = bpf_map_lookup_elem(&nvtx_scratch, &zero),
  };
  if (!c.evt)
    return 0;
  bpf_loop(count, nvtx_forward_one, &c, 0);
  return 0;
}

USDT_SEC("nvtx_resource_name")
int BPF_USDT(handle_nvtx_resource_name, u32 kind, u64 id, u64 name_ptr) {
  COUNT_PROBE(NVTX_RESOURCE_NAME);
  struct nvtx_name_event *evt = bpf_ringbuf_reserve(&events, sizeof(*evt), 0);
  if (!evt) {
    bump_stat(STAT_DROPS);
    return 0;
  }
  evt->event_type = EVENT_TYPE_NVTX_NAME;
  evt->kind = kind;
  evt->id = id;
  evt->name[0] = '\0';
  if (name_ptr)
    bpf_probe_read_user_str(evt->name, sizeof(evt->name), (void *)name_ptr);
  bpf_ringbuf_submit(evt, 0);
  return 0;
}

USDT_SEC("cuda_blocking_call")
int BPF_USDT(handle_cuda_blocking_call, u64 start_ns, u64 end_ns,
             s32 signed_cbid, u32 device_id, u64 weight_ns) {
  bump_stat(STAT_BLOCKING_EVENTS);
  struct cuda_blocking_call_event *evt =
      bpf_ringbuf_reserve(&events, sizeof(*evt), 0);
  if (!evt) {
    bump_stat(STAT_DROPS);
    return 0;
  }
  evt->event_type = EVENT_TYPE_CUDA_BLOCKING_CALL;
  evt->signed_cbid = signed_cbid;
  evt->start_ns = start_ns;
  evt->end_ns = end_ns;
  evt->weight_ns = weight_ns;
  evt->device_id = device_id;
  evt->tid = (u32)bpf_get_current_pid_tgid();
  bpf_ringbuf_submit(evt, 0);
  return 0;
}

#ifdef PARCAGPU_EXTENDED_PROBES
#define EVENT_TYPE_KERNEL_EXECUTED 9
#define EVENT_TYPE_CUDA_CORRELATION 10
#define EVENT_TYPE_CUBIN_LOADED_FILE 11
#define EVENT_TYPE_GPU_CONFIG 12
#define EVENT_TYPE_DEVICE_INFO 13

struct cubin_file_event {
  struct cubin_event cubin;
  char path[4096];
};

struct gpu_config_event {
  u32 event_type;
  u32 device_id;
  u32 sampling_factor;
  u32 clock_khz;
  u32 sm_count;
};

struct device_info_event {
  u32 event_type;
  u32 device_id;
  u8 uuid[16];
  char pci_bus_id[32];
};

USDT_SEC("kernel_executed")
int BPF_USDT(handle_kernel_executed, u64 start, u64 end, u32 correlation_id,
             u32 device_id, u32 stream_id, u32 graph_id, u64 graph_node_id,
             u64 name_ptr) {
  COUNT_PROBE(KERNEL_EXECUTED);
  union symbol_event *scratch = get_symbol_scratch();
  if (!scratch)
    return 0;
  struct kernel_event *evt = &scratch->kernel;
  evt->event_type = EVENT_TYPE_KERNEL_EXECUTED;
  evt->start = start;
  evt->end = end;
  evt->correlation_id = correlation_id;
  evt->device_id = device_id;
  evt->stream_id = stream_id;
  evt->graph_id = graph_id;
  evt->graph_node_id = graph_node_id;
  __builtin_memset(evt->grid, 0, sizeof(evt->grid));
  __builtin_memset(evt->block, 0, sizeof(evt->block));
  evt->static_smem = 0;
  evt->dynamic_smem = 0;
  evt->registers = 0;
  evt->_launch_pad = 0;
  if (SUBMIT_SYMBOL(evt, name, name_ptr) != 0)
    bump_stat(STAT_DROPS);
  return 0;
}

USDT_SEC("cuda_correlation")
int BPF_USDT(handle_cuda_correlation, u32 correlation_id, s32 signed_cbid,
             u64 name_ptr) {
  COUNT_PROBE(CUDA_CORRELATION);
  union symbol_event *scratch = get_symbol_scratch();
  if (!scratch)
    return 0;
  struct cuda_correlation_event *evt = &scratch->correlation;
  evt->event_type = EVENT_TYPE_CUDA_CORRELATION;
  evt->correlation_id = correlation_id;
  evt->signed_cbid = signed_cbid;
  if (SUBMIT_SYMBOL(evt, name, name_ptr) != 0)
    bump_stat(STAT_DROPS);
  return 0;
}

USDT_SEC("cubin_loaded_file")
int BPF_USDT(handle_cubin_loaded_file, u64 cubin_crc, u64 cubin_ptr,
             u64 cubin_size, u64 path_ptr) {
  COUNT_PROBE(CUBIN_LOADED_FILE);
  if (cubin_size == 0 || cubin_size > MAX_CUBIN_SIZE)
    return 0;

  struct cubin_file_event *evt = bpf_ringbuf_reserve(&events, sizeof(*evt), 0);
  if (!evt) {
    bump_stat(STAT_DROPS);
    return 0;
  }
  evt->cubin.event_type = EVENT_TYPE_CUBIN_LOADED_FILE;
  evt->cubin._pad = 0;
  evt->cubin.cubin_crc = cubin_crc;
  evt->cubin.cubin_ptr = cubin_ptr;
  evt->cubin.cubin_size = cubin_size;
  evt->path[0] = '\0';
  if (path_ptr)
    bpf_probe_read_user_str(evt->path, sizeof(evt->path), (void *)path_ptr);
  bpf_ringbuf_submit(evt, 0);
  return 0;
}

USDT_SEC("gpu_config")
int BPF_USDT(handle_gpu_config, u32 device_id, u32 sampling_factor,
             u32 clock_khz, u32 sm_count) {
  COUNT_PROBE(GPU_CONFIG);
  struct gpu_config_event *evt = bpf_ringbuf_reserve(&events, sizeof(*evt), 0);
  if (!evt) {
    bump_stat(STAT_DROPS);
    return 0;
  }
  *evt = (struct gpu_config_event){
      .event_type = EVENT_TYPE_GPU_CONFIG,
      .device_id = device_id,
      .sampling_factor = sampling_factor,
      .clock_khz = clock_khz,
      .sm_count = sm_count,
  };
  bpf_ringbuf_submit(evt, 0);
  return 0;
}

USDT_SEC("device_info")
int BPF_USDT(handle_device_info, u32 device_id, u64 uuid_ptr,
             u64 pci_bus_id_ptr) {
  COUNT_PROBE(DEVICE_INFO);
  struct device_info_event *evt = bpf_ringbuf_reserve(&events, sizeof(*evt), 0);
  if (!evt) {
    bump_stat(STAT_DROPS);
    return 0;
  }
  evt->event_type = EVENT_TYPE_DEVICE_INFO;
  evt->device_id = device_id;
  if (bpf_probe_read_user(evt->uuid, sizeof(evt->uuid), (void *)uuid_ptr) !=
      0) {
    bpf_ringbuf_discard(evt, 0);
    return 0;
  }
  evt->pci_bus_id[0] = '\0';
  if (pci_bus_id_ptr)
    bpf_probe_read_user_str(evt->pci_bus_id, sizeof(evt->pci_bus_id),
                            (void *)pci_bus_id_ptr);
  bpf_ringbuf_submit(evt, 0);
  return 0;
}
#endif

char LICENSE[] SEC("license") = "GPL";
