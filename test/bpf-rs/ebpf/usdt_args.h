// Copyright The Parca Authors
// SPDX-License-Identifier: Apache-2.0
//
// USDT argument helpers (bpf_usdt_arg, BPF_USDT). Drop-in replacement for
// parca-dev/usdt's ebpf/usdt_args.h: it declares __bpf_usdt_specs but does not
// define it, so a program that defines the map itself (as parca-style programs
// do) can include this. To get the map defined for you, include usdt.bpf.h.
//
// Needs the same prelude as usdt.bpf.h (vmlinux.h + bpf_helpers.h).

#ifndef AYA_USDT_ARGS_H
#define AYA_USDT_ARGS_H

#include "usdt_defs.h"

#ifndef EBPF_INLINE
#define EBPF_INLINE inline __attribute__((always_inline))
#endif
#ifndef UNUSED
#define UNUSED __attribute__((unused))
#endif

extern struct usdt_specs_t __bpf_usdt_specs;

// Byte offset in pt_regs of a register ID (enum bpf_usdt_register).
static EBPF_INLINE int __bpf_usdt_get_reg_off(u8 reg_id) {
#if defined(__TARGET_ARCH_x86) ||                                              \
    (!defined(__TARGET_ARCH_arm64) && defined(__x86_64__))
  switch (reg_id) {
  case BPF_USDT_REG_RAX:
    return __builtin_offsetof(struct pt_regs, ax);
  case BPF_USDT_REG_RBX:
    return __builtin_offsetof(struct pt_regs, bx);
  case BPF_USDT_REG_RCX:
    return __builtin_offsetof(struct pt_regs, cx);
  case BPF_USDT_REG_RDX:
    return __builtin_offsetof(struct pt_regs, dx);
  case BPF_USDT_REG_RSI:
    return __builtin_offsetof(struct pt_regs, si);
  case BPF_USDT_REG_RDI:
    return __builtin_offsetof(struct pt_regs, di);
  case BPF_USDT_REG_RBP:
    return __builtin_offsetof(struct pt_regs, bp);
  case BPF_USDT_REG_RSP:
    return __builtin_offsetof(struct pt_regs, sp);
  case BPF_USDT_REG_R8:
    return __builtin_offsetof(struct pt_regs, r8);
  case BPF_USDT_REG_R9:
    return __builtin_offsetof(struct pt_regs, r9);
  case BPF_USDT_REG_R10:
    return __builtin_offsetof(struct pt_regs, r10);
  case BPF_USDT_REG_R11:
    return __builtin_offsetof(struct pt_regs, r11);
  case BPF_USDT_REG_R12:
    return __builtin_offsetof(struct pt_regs, r12);
  case BPF_USDT_REG_R13:
    return __builtin_offsetof(struct pt_regs, r13);
  case BPF_USDT_REG_R14:
    return __builtin_offsetof(struct pt_regs, r14);
  case BPF_USDT_REG_R15:
    return __builtin_offsetof(struct pt_regs, r15);
  case BPF_USDT_REG_RIP:
    return __builtin_offsetof(struct pt_regs, ip);
  default:
    return -1;
  }
#elif defined(__TARGET_ARCH_arm64) || defined(__aarch64__)
  if (reg_id >= BPF_USDT_REG_X0 && reg_id <= BPF_USDT_REG_X30)
    return __builtin_offsetof(struct pt_regs, regs[0]) +
           (reg_id - BPF_USDT_REG_X0) * 8;
  if (reg_id == BPF_USDT_REG_SP)
    return __builtin_offsetof(struct pt_regs, sp);
  if (reg_id == BPF_USDT_REG_PC)
    return __builtin_offsetof(struct pt_regs, pc);
  return -1;
#else
#error "aya-usdt: define __TARGET_ARCH_x86 or __TARGET_ARCH_arm64"
#endif
}

static EBPF_INLINE int __bpf_usdt_get_reg_val(struct pt_regs *ctx, u8 reg_id,
                                              unsigned long *val) {
  int reg_off = __bpf_usdt_get_reg_off(reg_id);
  if (reg_off < 0)
    return -1;
  // probe_read_kernel instead of a direct load: the verifier rejects ctx
  // accesses at a variable offset.
  return bpf_probe_read_kernel(val, sizeof(*val), (void *)ctx + reg_off);
}

// The attach cookie is (spec ID << 32) | user cookie.
static EBPF_INLINE u32 __bpf_usdt_spec_id(struct pt_regs *ctx) {
  return (u32)(bpf_get_attach_cookie(ctx) >> 32);
}

// The user cookie passed to Usdt::attach_with_cookie.
static EBPF_INLINE UNUSED u32 bpf_usdt_cookie(struct pt_regs *ctx) {
  return (u32)bpf_get_attach_cookie(ctx);
}

// Number of arguments at this probe site, or a negative error.
static EBPF_INLINE UNUSED int bpf_usdt_arg_cnt(struct pt_regs *ctx) {
  u32 spec_id = __bpf_usdt_spec_id(ctx);
  struct bpf_usdt_spec *spec = bpf_map_lookup_elem(&__bpf_usdt_specs, &spec_id);
  if (!spec)
    return -1;
  return spec->arg_cnt;
}

// libbpf-compatible: fetch argument arg_num (0-based), sign- or zero-extended
// to 64 bits. Returns 0 on success.
static EBPF_INLINE UNUSED int bpf_usdt_arg(struct pt_regs *ctx, u64 arg_num,
                                           long *res) {
  struct bpf_usdt_spec *spec;
  struct bpf_usdt_arg_spec *arg_spec;
  unsigned long val;
  int err;
  u32 spec_id;

  *res = 0;
  spec_id = __bpf_usdt_spec_id(ctx);
  spec = bpf_map_lookup_elem(&__bpf_usdt_specs, &spec_id);
  if (!spec)
    return -1;
  if (arg_num >= BPF_USDT_MAX_ARG_CNT || arg_num >= spec->arg_cnt)
    return -1;
  arg_spec = &spec->args[arg_num];

  // Copy to locals to keep the verifier happy.
  u32 arg_type = arg_spec->arg_type;
  u64 val_off = arg_spec->val_off;
  u8 reg_id = arg_spec->reg_id;
  bool arg_signed = arg_spec->arg_signed;
  s8 arg_bitshift = arg_spec->arg_bitshift;

  switch (arg_type) {
  case BPF_USDT_ARG_CONST:
    val = val_off;
    break;
  case BPF_USDT_ARG_REG:
    err = __bpf_usdt_get_reg_val(ctx, reg_id, &val);
    if (err)
      return err;
    break;
  case BPF_USDT_ARG_REG_DEREF:
    err = __bpf_usdt_get_reg_val(ctx, reg_id, &val);
    if (err)
      return err;
    err = bpf_probe_read_user(&val, sizeof(val), (void *)val + val_off);
    if (err)
      return err;
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    val >>= arg_bitshift;
#endif
    break;
  default:
    return -1;
  }

  // Truncate to the argument width, then sign- or zero-extend.
  val <<= arg_bitshift;
  if (arg_signed)
    val = ((long)val) >> arg_bitshift;
  else
    val = val >> arg_bitshift;
  *res = val;
  return 0;
}

// clang-format off
#ifndef ___bpf_concat
#define ___bpf_concat(a, b) a##b
#endif
#ifndef ___bpf_apply
#define ___bpf_apply(fn, n) ___bpf_concat(fn, n)
#endif
#ifndef ___bpf_nth
#define ___bpf_nth(_, _1, _2, _3, _4, _5, _6, _7, _8, _9, _a, _b, _c, N, ...) N
#endif
#ifndef ___bpf_narg
#define ___bpf_narg(...) \
	___bpf_nth(_, ##__VA_ARGS__, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0)
#endif

#define ___bpf_usdt_args0() ctx
#define ___bpf_usdt_args1(x) ___bpf_usdt_args0(), ({ long _x; bpf_usdt_arg(ctx, 0, &_x); _x; })
#define ___bpf_usdt_args2(x, args...) ___bpf_usdt_args1(args), ({ long _x; bpf_usdt_arg(ctx, 1, &_x); _x; })
#define ___bpf_usdt_args3(x, args...) ___bpf_usdt_args2(args), ({ long _x; bpf_usdt_arg(ctx, 2, &_x); _x; })
#define ___bpf_usdt_args4(x, args...) ___bpf_usdt_args3(args), ({ long _x; bpf_usdt_arg(ctx, 3, &_x); _x; })
#define ___bpf_usdt_args5(x, args...) ___bpf_usdt_args4(args), ({ long _x; bpf_usdt_arg(ctx, 4, &_x); _x; })
#define ___bpf_usdt_args6(x, args...) ___bpf_usdt_args5(args), ({ long _x; bpf_usdt_arg(ctx, 5, &_x); _x; })
#define ___bpf_usdt_args7(x, args...) ___bpf_usdt_args6(args), ({ long _x; bpf_usdt_arg(ctx, 6, &_x); _x; })
#define ___bpf_usdt_args8(x, args...) ___bpf_usdt_args7(args), ({ long _x; bpf_usdt_arg(ctx, 7, &_x); _x; })
#define ___bpf_usdt_args9(x, args...) ___bpf_usdt_args8(args), ({ long _x; bpf_usdt_arg(ctx, 8, &_x); _x; })
#define ___bpf_usdt_args10(x, args...) ___bpf_usdt_args9(args), ({ long _x; bpf_usdt_arg(ctx, 9, &_x); _x; })
#define ___bpf_usdt_args11(x, args...) ___bpf_usdt_args10(args), ({ long _x; bpf_usdt_arg(ctx, 10, &_x); _x; })
#define ___bpf_usdt_args12(x, args...) ___bpf_usdt_args11(args), ({ long _x; bpf_usdt_arg(ctx, 11, &_x); _x; })
#define ___bpf_usdt_args(args...) ___bpf_apply(___bpf_usdt_args, ___bpf_narg(args))(args)

// BPF_USDT(name, args...): like libbpf's. The handler receives the probe's
// arguments already decoded; the original context is still `ctx`.
#define BPF_USDT(name, args...)						    \
name(struct pt_regs *ctx);						    \
static EBPF_INLINE typeof(name(0))					    \
____##name(UNUSED struct pt_regs *ctx, ##args);				    \
typeof(name(0)) name(struct pt_regs *ctx)				    \
{									    \
        _Pragma("GCC diagnostic push")					    \
        _Pragma("GCC diagnostic ignored \"-Wint-conversion\"")		    \
        return ____##name(___bpf_usdt_args(args));			    \
        _Pragma("GCC diagnostic pop")					    \
}									    \
static EBPF_INLINE typeof(name(0))					    \
____##name(UNUSED struct pt_regs *ctx, ##args)
// clang-format on

#endif // AYA_USDT_ARGS_H
