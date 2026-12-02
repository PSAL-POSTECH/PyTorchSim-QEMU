/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * PyTorchSim: scalar F and D instructions on the host FPU, RNE, no fflags.
 */

#include "qemu/osdep.h"
#include "cpu.h"
#include "exec/helper-proto.h"
#include "pytorchsim_hardfloat.h"

#if defined(__has_attribute)
#if __has_attribute(zero_call_used_regs)
#define SFP __attribute__((zero_call_used_regs("skip")))
#endif
#endif
#ifndef SFP
#define SFP
#endif

static inline float hard_check_nanbox_s(uint64_t f)
{
    return hard_make_float32(f >> 32 == UINT32_MAX ? (uint32_t)f : F32_DNAN);
}

static inline uint64_t hard_nanbox_s(uint32_t f)
{
    return f | 0xffffffff00000000ull;
}

/* RTZ to a bits-wide integer, saturated, NaN -> max: the host truncates. */
static inline int64_t hard_float64_to_int_round_to_zero(double x, int bits)
{
    double b = (double)(1ull << (bits - 1));
    int64_t hi = (int64_t)((1ull << (bits - 1)) - 1);

    if (x != x || x >= b) {
        return hi;
    }
    if (x <= -b - 1.0) {
        return -hi - 1;
    }
    return (int64_t)x;
}

static inline uint64_t hard_float64_to_uint_round_to_zero(double x, int bits)
{
    double b = bits == 64 ? 18446744073709551616.0 : (double)(1ull << bits);
    uint64_t hi = bits == 64 ? UINT64_MAX : (1ull << bits) - 1;

    if (x != x || x >= b) {
        return hi;
    }
    if (x <= -1.0) {
        return 0;
    }
    return (uint64_t)x;
}

#define IN_s(x) hard_check_nanbox_s(x)
#define IN_d(x) hard_make_float64(x)
#define OUT_s(r) hard_nanbox_s(hard_canonical_nan32(r))
#define OUT_d(r) hard_canonical_nan64(r)
#define INT_OUT_s(r) hard_nanbox_s(hard_float32_val(r))
#define INT_OUT_d(r) hard_float64_val(r)

#define SFP_ARITH(T)                                                          \
SFP uint64_t HELPER(pytorchsim_fadd_##T)(uint64_t a, uint64_t b)              \
{                                                                             \
    return OUT_##T(IN_##T(a) + IN_##T(b));                                    \
}                                                                             \
SFP uint64_t HELPER(pytorchsim_fsub_##T)(uint64_t a, uint64_t b)              \
{                                                                             \
    return OUT_##T(IN_##T(a) - IN_##T(b));                                    \
}                                                                             \
SFP uint64_t HELPER(pytorchsim_fmul_##T)(uint64_t a, uint64_t b)              \
{                                                                             \
    return OUT_##T(IN_##T(a) * IN_##T(b));                                    \
}                                                                             \
SFP uint64_t HELPER(pytorchsim_fdiv_##T)(uint64_t a, uint64_t b)              \
{                                                                             \
    return OUT_##T(IN_##T(a) / IN_##T(b));                                    \
}                                                                             \
SFP uint64_t HELPER(pytorchsim_fmadd_##T)(uint64_t a, uint64_t b, uint64_t c) \
{                                                                             \
    return OUT_##T(FMA_##T(IN_##T(a), IN_##T(b), IN_##T(c)));                 \
}                                                                             \
SFP uint64_t HELPER(pytorchsim_fmsub_##T)(uint64_t a, uint64_t b, uint64_t c) \
{                                                                             \
    return OUT_##T(FMA_##T(IN_##T(a), IN_##T(b), -IN_##T(c)));                \
}                                                                             \
SFP uint64_t HELPER(pytorchsim_fnmsub_##T)(uint64_t a, uint64_t b, uint64_t c) \
{                                                                             \
    return OUT_##T(FMA_##T(-IN_##T(a), IN_##T(b), IN_##T(c)));                \
}                                                                             \
SFP uint64_t HELPER(pytorchsim_fnmadd_##T)(uint64_t a, uint64_t b, uint64_t c) \
{                                                                             \
    return OUT_##T(FMA_##T(-IN_##T(a), IN_##T(b), -IN_##T(c)));               \
}                                                                             \
SFP uint64_t HELPER(pytorchsim_fsqrt_##T)(uint64_t a)                         \
{                                                                             \
    return OUT_##T(SQRT_##T(IN_##T(a)));                                      \
}                                                                             \
SFP uint64_t HELPER(pytorchsim_fmin_##T)(uint64_t a, uint64_t b)              \
{                                                                             \
    F##T##_TYPE x = IN_##T(a), y = IN_##T(b);                                 \
    F##T##_TYPE r = x != x ? y : y != y ? x :                                 \
                    x == y ? (SIGNBIT_##T(x) ? x : y) : x < y ? x : y;        \
    return OUT_##T(r);                                                        \
}                                                                             \
SFP uint64_t HELPER(pytorchsim_fmax_##T)(uint64_t a, uint64_t b)              \
{                                                                             \
    F##T##_TYPE x = IN_##T(a), y = IN_##T(b);                                 \
    F##T##_TYPE r = x != x ? y : y != y ? x :                                 \
                    x == y ? (SIGNBIT_##T(x) ? y : x) : x > y ? x : y;        \
    return OUT_##T(r);                                                        \
}                                                                             \
SFP target_ulong HELPER(pytorchsim_feq_##T)(uint64_t a, uint64_t b)           \
{                                                                             \
    return IN_##T(a) == IN_##T(b);                                            \
}                                                                             \
SFP target_ulong HELPER(pytorchsim_flt_##T)(uint64_t a, uint64_t b)           \
{                                                                             \
    return IN_##T(a) < IN_##T(b);                                             \
}                                                                             \
SFP target_ulong HELPER(pytorchsim_fle_##T)(uint64_t a, uint64_t b)           \
{                                                                             \
    return IN_##T(a) <= IN_##T(b);                                            \
}                                                                             \
SFP target_ulong HELPER(pytorchsim_fcvt_w_##T)(uint64_t a)                    \
{                                                                             \
    return (int32_t)hard_float64_to_int(IN_##T(a), 32);                       \
}                                                                             \
SFP target_ulong HELPER(pytorchsim_fcvt_wu_##T)(uint64_t a)                   \
{                                                                             \
    return (int32_t)hard_float64_to_uint(IN_##T(a), 32);                      \
}                                                                             \
SFP target_ulong HELPER(pytorchsim_fcvt_l_##T)(uint64_t a)                    \
{                                                                             \
    return hard_float64_to_int(IN_##T(a), 64);                                \
}                                                                             \
SFP target_ulong HELPER(pytorchsim_fcvt_lu_##T)(uint64_t a)                   \
{                                                                             \
    return hard_float64_to_uint(IN_##T(a), 64);                               \
}                                                                             \
SFP target_ulong HELPER(pytorchsim_fcvt_w_##T##_rtz)(uint64_t a)              \
{                                                                             \
    return (int32_t)hard_float64_to_int_round_to_zero(IN_##T(a), 32);         \
}                                                                             \
SFP target_ulong HELPER(pytorchsim_fcvt_wu_##T##_rtz)(uint64_t a)             \
{                                                                             \
    return (int32_t)hard_float64_to_uint_round_to_zero(IN_##T(a), 32);        \
}                                                                             \
SFP target_ulong HELPER(pytorchsim_fcvt_l_##T##_rtz)(uint64_t a)              \
{                                                                             \
    return hard_float64_to_int_round_to_zero(IN_##T(a), 64);                  \
}                                                                             \
SFP target_ulong HELPER(pytorchsim_fcvt_lu_##T##_rtz)(uint64_t a)             \
{                                                                             \
    return hard_float64_to_uint_round_to_zero(IN_##T(a), 64);                 \
}                                                                             \
SFP uint64_t HELPER(pytorchsim_fcvt_##T##_w)(target_ulong a)                  \
{                                                                             \
    return INT_OUT_##T((F##T##_TYPE)(int32_t)a);                              \
}                                                                             \
SFP uint64_t HELPER(pytorchsim_fcvt_##T##_wu)(target_ulong a)                 \
{                                                                             \
    return INT_OUT_##T((F##T##_TYPE)(uint32_t)a);                             \
}                                                                             \
SFP uint64_t HELPER(pytorchsim_fcvt_##T##_l)(target_ulong a)                  \
{                                                                             \
    return INT_OUT_##T((F##T##_TYPE)(int64_t)a);                              \
}                                                                             \
SFP uint64_t HELPER(pytorchsim_fcvt_##T##_lu)(target_ulong a)                 \
{                                                                             \
    return INT_OUT_##T((F##T##_TYPE)(uint64_t)a);                             \
}

#define Fs_TYPE float
#define Fd_TYPE double
#define FMA_s __builtin_fmaf
#define FMA_d __builtin_fma
#define SQRT_s __builtin_sqrtf
#define SQRT_d __builtin_sqrt
#define SIGNBIT_s(x) (hard_float32_val(x) >> 31)
#define SIGNBIT_d(x) (hard_float64_val(x) >> 63)

SFP_ARITH(s)
SFP_ARITH(d)

SFP uint64_t HELPER(pytorchsim_fcvt_s_d)(uint64_t a)
{
    return OUT_s((float)hard_make_float64(a));
}

SFP uint64_t HELPER(pytorchsim_fcvt_d_s)(uint64_t a)
{
    return OUT_d((double)hard_check_nanbox_s(a));
}
