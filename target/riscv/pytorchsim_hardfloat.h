/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * FP on the host FPU for the compute-kernel range; the rest is softfloat's.
 */
#ifndef RISCV_PYTORCHSIM_HARDFLOAT_H
#define RISCV_PYTORCHSIM_HARDFLOAT_H

#include "fpu/softfloat.h"

#if !HOST_BIG_ENDIAN && !defined(__FAST_MATH__) && \
    defined(__GNUC__) && !defined(__clang__)
#define FP_HARD 1
#else
#define FP_HARD 0
#endif

#if defined(__x86_64__) && defined(__ELF__) && defined(__GNUC__)
#define HARD_FP_DISPATCH(LINK, FN, FORM, ...)                                 \
    typedef void glue(FN, _fn)(FORM##_ARGS);                                  \
    static __attribute__((target("avx2,fma")))                                \
    void glue(FN, _v3)(FORM##_ARGS) { __VA_ARGS__ }                           \
    static void glue(FN, _v0)(FORM##_ARGS) { __VA_ARGS__ }                    \
    static glue(FN, _fn) *glue(FN, _resolve)(void)                            \
    {                                                                         \
        __builtin_cpu_init();                                                 \
        return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") \
               ? glue(FN, _v3) : glue(FN, _v0);                               \
    }                                                                         \
    LINK void FN(FORM##_ARGS)                                                 \
        __attribute__((ifunc(stringify(glue(FN, _resolve)))));
#else
#define HARD_FP_DISPATCH(LINK, FN, FORM, ...)                                 \
    LINK void FN(FORM##_ARGS) { __VA_ARGS__ }
#endif

#define F32_EXP   0x7f800000u
#define F32_ABS   0x7fffffffu
#define F32_DNAN  0x7fc00000u
#define F64_DNAN  0x7ff8000000000000ull

static inline float hard_make_float32(uint32_t u)
{
    float f;

    memcpy(&f, &u, 4);
    return f;
}

static inline uint32_t hard_float32_val(float f)
{
    uint32_t u;

    memcpy(&u, &f, 4);
    return u;
}

static inline double hard_make_float64(uint64_t u)
{
    double f;

    memcpy(&f, &u, 8);
    return f;
}

static inline uint64_t hard_float64_val(double f)
{
    uint64_t u;

    memcpy(&u, &f, 8);
    return u;
}

static inline uint32_t hard_canonical_nan32(float r)
{
    return r != r ? F32_DNAN : hard_float32_val(r);
}

static inline uint64_t hard_canonical_nan64(double r)
{
    return r != r ? F64_DNAN : hard_float64_val(r);
}

/*
 * x rounded to nearest even to a signed integer, saturating as RISC-V's fcvt.
 */
static inline int64_t hard_float64_to_int(double x, int bits)
{
    double b = (double)(1ull << (bits - 1));
    int64_t hi = (int64_t)((1ull << (bits - 1)) - 1);

    if (x != x) {
        return hi;
    }
    x = __builtin_rint(x);
    if (x >= b) {
        return hi;
    }
    if (x < -b) {
        return -hi - 1;
    }
    return (int64_t)x;
}

/* The same to an unsigned integer: below zero gives 0. */
static inline uint64_t hard_float64_to_uint(double x, int bits)
{
    double b = bits == 64 ? 18446744073709551616.0 : (double)(1ull << bits);
    uint64_t hi = bits == 64 ? UINT64_MAX : (1ull << bits) - 1;

    if (x != x) {
        return hi;
    }
    x = __builtin_rint(x);
    if (x >= b) {
        return hi;
    }
    if (x < 0) {
        return 0;
    }
    return (uint64_t)x;
}

#endif
