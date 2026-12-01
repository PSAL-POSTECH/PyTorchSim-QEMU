/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * PyTorchSim: vector FP helpers on the host FPU, softfloat otherwise.
 */

#include "qemu/osdep.h"
#include "cpu.h"
#include "exec/helper-proto.h"
#include "fpu/softfloat.h"
#include "internals.h"
#include "vector_internals.h"

#include "pytorchsim_hardfloat.h"

#if FP_HARD

#define VFP_MAX_VL 512

/*
 * Host-SIMD path: compute-kernel range, fp_hard on, from element 0, vl in
 * range.
 */
static inline QEMU_ALWAYS_INLINE
bool vfp_can_use_hard(CPURISCVState *env, uint32_t desc, bool rounds)
{
    return vext_lanes(desc) && env->pytorchsim.fp_hard &&
           env->vstart == 0 && env->vl > 0 && env->vl <= VFP_MAX_VL &&
           (!rounds || get_float_rounding_mode(&env->fp_status) ==
                       float_round_nearest_even);
}

/*
 * Lane l's copy of the register at byte offset off of lane 0's file.
 */
static inline void *vfp_reg(CPURISCVState *env, uint32_t l, uintptr_t off)
{
    return vext_lane_ptr(env, (uint8_t *)env->vreg + off, l);
}

#define VOFF(p) ((uintptr_t)(p) - (uintptr_t)env->vreg)

static inline bool vfp_hard_mask_bit(const uint64_t *m, uint32_t i)
{
    return (m[i / 64] >> (i % 64)) & 1;
}

typedef double vfp_hard_f64 __attribute__((vector_size(16)));
typedef uint64_t vfp_hard_u64 __attribute__((vector_size(16)));
typedef int64_t vfp_hard_i64 __attribute__((vector_size(16)));
typedef float vfp_hard_f32 __attribute__((vector_size(16)));
typedef uint32_t vfp_hard_u32 __attribute__((vector_size(16)));
typedef int32_t vfp_hard_i32 __attribute__((vector_size(16)));
typedef uint8_t vfp_hard_v16u8 __attribute__((vector_size(16)));

enum {
    VFP_HARD_ADD, VFP_HARD_SUB, VFP_HARD_RSUB, VFP_HARD_MUL, VFP_HARD_DIV,
    VFP_HARD_RDIV, VFP_HARD_SQRT,
    VFP_HARD_MIN, VFP_HARD_MAX, VFP_HARD_SGNJ, VFP_HARD_SGNJN, VFP_HARD_SGNJX,
    VFP_HARD_MACC, VFP_HARD_NMACC, VFP_HARD_MSAC, VFP_HARD_NMSAC,
    VFP_HARD_MADD, VFP_HARD_NMADD, VFP_HARD_MSUB, VFP_HARD_NMSUB,
    VFP_HARD_CVT_X_F, VFP_HARD_CVT_XU_F, VFP_HARD_CVT_F_X, VFP_HARD_CVT_F_XU,
    VFP_HARD_MERGE, VFP_HARD_SLIDE1UP, VFP_HARD_SLIDE1DOWN,
    VFP_HARD_EQ, VFP_HARD_NE, VFP_HARD_LT, VFP_HARD_LE, VFP_HARD_GT,
    VFP_HARD_GE,
};

static inline QEMU_ALWAYS_INLINE
vfp_hard_f32 VFP_HARD_FMA32(vfp_hard_f32 a, vfp_hard_f32 b, vfp_hard_f32 c)
{
    for (int k = 0; k < 4; k++) {
        a[k] = __builtin_fmaf(a[k], b[k], c[k]);
    }
    return a;
}

static inline QEMU_ALWAYS_INLINE
vfp_hard_f64 VFP_HARD_FMA64(vfp_hard_f64 a, vfp_hard_f64 b, vfp_hard_f64 c)
{
    for (int k = 0; k < 2; k++) {
        a[k] = __builtin_fma(a[k], b[k], c[k]);
    }
    return a;
}

static inline QEMU_ALWAYS_INLINE vfp_hard_f32 VFP_HARD_SQRT32(vfp_hard_f32 a)
{
    for (int k = 0; k < 4; k++) {
        a[k] = __builtin_sqrtf(a[k]);
    }
    return a;
}

static inline QEMU_ALWAYS_INLINE vfp_hard_f64 VFP_HARD_SQRT64(vfp_hard_f64 a)
{
    for (int k = 0; k < 2; k++) {
        a[k] = __builtin_sqrt(a[k]);
    }
    return a;
}

#define VFP_HARD_WIDTH(W, FT, UT, IT, N, IDX, DNAN, EXP)                      \
static inline QEMU_ALWAYS_INLINE                                              \
vfp_hard_u##W vfp_hard_splat##W(UT x)                                         \
{                                                                             \
    return (vfp_hard_u##W){ 0 } + x;                                          \
}                                                                             \
                                                                              \
static inline QEMU_ALWAYS_INLINE                                              \
vfp_hard_u##W vfp_hard_select##W(vfp_hard_i##W m, vfp_hard_u##W a,            \
                                 vfp_hard_u##W b)                             \
{                                                                             \
    return (vfp_hard_u##W)((m & (vfp_hard_i##W)a) | (~m & (vfp_hard_i##W)b)); \
}                                                                             \
                                                                              \
static inline QEMU_ALWAYS_INLINE                                              \
vfp_hard_u##W vfp_hard_canonical_nan##W(vfp_hard_f##W r)                      \
{                                                                             \
    return vfp_hard_select##W(r != r, vfp_hard_splat##W(DNAN),                \
                              (vfp_hard_u##W)r);                              \
}                                                                             \
                                                                              \
static inline QEMU_ALWAYS_INLINE                                              \
vfp_hard_u##W vfp_hard_load##W(const UT *p, uint32_t i, uint32_t n)           \
{                                                                             \
    vfp_hard_u##W v = { 0 };                                                  \
                                                                              \
    if (likely(i + N <= n)) {                                                 \
        memcpy(&v, p + i, 16);                                                \
    } else {                                                                  \
        for (uint32_t k = 0; i + k < n; k++) {                                \
            v[k] = p[i + k];                                                  \
        }                                                                     \
    }                                                                         \
    return v;                                                                 \
}                                                                             \
                                                                              \
static inline QEMU_ALWAYS_INLINE                                              \
void vfp_hard_store##W(UT *p, uint32_t i, uint32_t n, vfp_hard_u##W v)        \
{                                                                             \
    if (likely(i + N <= n)) {                                                 \
        memcpy(p + i, &v, 16);                                                \
    } else {                                                                  \
        for (uint32_t k = 0; i + k < n; k++) {                                \
            p[i + k] = v[k];                                                  \
        }                                                                     \
    }                                                                         \
}                                                                             \
                                                                              \
/* Mask bits i..i+N-1 of v0 as lane masks (i a multiple of N). */             \
static inline QEMU_ALWAYS_INLINE                                              \
vfp_hard_i##W vfp_hard_expand_mask##W(const uint64_t *m, uint32_t i)          \
{                                                                             \
    vfp_hard_u##W b = vfp_hard_splat##W((UT)(m[i / 64] >> (i % 64)));         \
                                                                              \
    return (b & (vfp_hard_splat##W(1) << (vfp_hard_u##W)IDX)) != 0;           \
}                                                                             \
                                                                              \
static inline QEMU_ALWAYS_INLINE                                              \
uint64_t vfp_hard_pack_mask##W(vfp_hard_i##W m)                               \
{                                                                             \
    uint64_t r = 0;                                                           \
                                                                              \
    for (int k = 0; k < N; k++) {                                             \
        r |= (uint64_t)(m[k] & 1) << k;                                       \
    }                                                                         \
    return r;                                                                 \
}                                                                             \
                                                                              \
/* RISC-V fmin/fmax: -0 below +0, a NaN gives the other, two the canonical. */\
static inline QEMU_ALWAYS_INLINE                                              \
vfp_hard_u##W vfp_hard_minmax##W(vfp_hard_u##W a, vfp_hard_u##W b, bool max)  \
{                                                                             \
    UT sign = (UT)1 << (W - 1);                                               \
    vfp_hard_i##W na = (a & ~sign) > EXP, nb = (b & ~sign) > EXP;             \
    vfp_hard_i##W sa = (vfp_hard_i##W)a < 0, sb = (vfp_hard_i##W)b < 0;       \
    vfp_hard_u##W ka = vfp_hard_select##W(sa, ~a, a | sign);                  \
    vfp_hard_u##W kb = vfp_hard_select##W(sb, ~b, b | sign);                  \
    vfp_hard_u##W r = vfp_hard_select##W(max ? ka >= kb : ka <= kb, a, b);    \
                                                                              \
    r = vfp_hard_select##W(na, b, r);                                         \
    r = vfp_hard_select##W(nb, a, r);                                         \
    return vfp_hard_select##W(na & nb, vfp_hard_splat##W(DNAN), r);           \
}                                                                             \
                                                                              \
static inline QEMU_ALWAYS_INLINE                                              \
vfp_hard_u##W vfp_hard_op##W(int op, vfp_hard_u##W a, vfp_hard_u##W b,        \
                            vfp_hard_u##W c)                                  \
{                                                                             \
    vfp_hard_f##W fa = (vfp_hard_f##W)a, fb = (vfp_hard_f##W)b,               \
                  fc = (vfp_hard_f##W)c;                                      \
    UT sign = (UT)1 << (W - 1);                                               \
    vfp_hard_u##W r;                                                          \
                                                                              \
    switch (op) {                                                             \
    case VFP_HARD_ADD:                                                        \
        return vfp_hard_canonical_nan##W(fa + fb);                            \
    case VFP_HARD_SUB:                                                        \
        return vfp_hard_canonical_nan##W(fa - fb);                            \
    case VFP_HARD_RSUB:                                                       \
        return vfp_hard_canonical_nan##W(fb - fa);                            \
    case VFP_HARD_MUL:                                                        \
        return vfp_hard_canonical_nan##W(fa * fb);                            \
    case VFP_HARD_DIV:                                                        \
        return vfp_hard_canonical_nan##W(fa / fb);                            \
    case VFP_HARD_RDIV:                                                       \
        return vfp_hard_canonical_nan##W(fb / fa);                            \
    case VFP_HARD_SQRT:                                                       \
        return vfp_hard_canonical_nan##W(VFP_HARD_SQRT##W(fa));               \
    case VFP_HARD_MIN:                                                        \
        return vfp_hard_minmax##W(a, b, false);                               \
    case VFP_HARD_MAX:                                                        \
        return vfp_hard_minmax##W(a, b, true);                                \
    case VFP_HARD_SGNJ:                                                       \
        return (a & ~sign) | (b & sign);                                      \
    case VFP_HARD_SGNJN:                                                      \
        return (a & ~sign) | (~b & sign);                                     \
    case VFP_HARD_SGNJX:                                                      \
        return a ^ (b & sign);                                                \
    case VFP_HARD_MACC:                                                       \
        return vfp_hard_canonical_nan##W(VFP_HARD_FMA##W(fa, fb, fc));        \
    case VFP_HARD_NMACC:                                                      \
        return vfp_hard_canonical_nan##W(VFP_HARD_FMA##W(-fa, fb, -fc));      \
    case VFP_HARD_MSAC:                                                       \
        return vfp_hard_canonical_nan##W(VFP_HARD_FMA##W(fa, fb, -fc));       \
    case VFP_HARD_NMSAC:                                                      \
        return vfp_hard_canonical_nan##W(VFP_HARD_FMA##W(-fa, fb, fc));       \
    case VFP_HARD_MADD:                                                       \
        return vfp_hard_canonical_nan##W(VFP_HARD_FMA##W(fc, fb, fa));        \
    case VFP_HARD_NMADD:                                                      \
        return vfp_hard_canonical_nan##W(VFP_HARD_FMA##W(-fc, fb, -fa));      \
    case VFP_HARD_MSUB:                                                       \
        return vfp_hard_canonical_nan##W(VFP_HARD_FMA##W(fc, fb, -fa));       \
    case VFP_HARD_NMSUB:                                                      \
        return vfp_hard_canonical_nan##W(VFP_HARD_FMA##W(-fc, fb, fa));       \
    case VFP_HARD_CVT_X_F:                                                    \
        for (int k = 0; k < N; k++) {                                         \
            r[k] = (UT)hard_float64_to_int(fa[k], W);                         \
        }                                                                     \
        return r;                                                             \
    case VFP_HARD_CVT_XU_F:                                                   \
        for (int k = 0; k < N; k++) {                                         \
            r[k] = (UT)hard_float64_to_uint(fa[k], W);                        \
        }                                                                     \
        return r;                                                             \
    case VFP_HARD_CVT_F_X:                                                    \
        return (vfp_hard_u##W)__builtin_convertvector(                        \
            (vfp_hard_i##W)a, vfp_hard_f##W);                                 \
    default:                                                                  \
        return (vfp_hard_u##W)__builtin_convertvector(a, vfp_hard_f##W);      \
    }                                                                         \
}                                                                             \
                                                                              \
static inline QEMU_ALWAYS_INLINE                                              \
vfp_hard_i##W vfp_hard_cmp##W(int op, vfp_hard_u##W a, vfp_hard_u##W b)       \
{                                                                             \
    vfp_hard_f##W fa = (vfp_hard_f##W)a, fb = (vfp_hard_f##W)b;               \
                                                                              \
    switch (op) {                                                             \
    case VFP_HARD_EQ:                                                         \
        return fa == fb;                                                      \
    case VFP_HARD_NE:                                                         \
        return fa != fb;                                                      \
    case VFP_HARD_LT:                                                         \
        return fa < fb;                                                       \
    case VFP_HARD_LE:                                                         \
        return fa <= fb;                                                      \
    case VFP_HARD_GT:                                                         \
        return fa > fb;                                                       \
    default:                                                                  \
        return fa >= fb;                                                      \
    }                                                                         \
}                                                                             \
                                                                              \
/* vs2[i + d] with s1 at index e (slide1up: d = -1, e = 0; down: 1, vl-1). */ \
static inline QEMU_ALWAYS_INLINE                                              \
vfp_hard_u##W vfp_hard_slide##W(const UT *a, uint32_t i, uint32_t n,          \
                                    int d, uint32_t e, UT s1)                 \
{                                                                             \
    vfp_hard_u##W v = { 0 };                                                  \
                                                                              \
    if (likely((int64_t)i + d >= 0 && i + N + d <= n &&                       \
               (e < i || e >= i + N))) {                                      \
        memcpy(&v, a + i + d, 16);                                            \
    } else {                                                                  \
        for (uint32_t k = 0; k < N && i + k < n; k++) {                       \
            v[k] = i + k == e ? s1 : a[i + k + d];                            \
        }                                                                     \
    }                                                                         \
    return v;                                                                 \
}                                                                             \
                                                                              \
/* Elements i..i+N-1 of an element-wise form (vfp_hard_rows), not yet         \
* stored. */                                                                  \
static inline QEMU_ALWAYS_INLINE                                              \
vfp_hard_u##W vfp_hard_elem##W(int op, bool vf, uint32_t vm, uint32_t vma,    \
                     const UT *a,                                             \
                     const UT *b, const UT *d, const uint64_t *m, uint32_t i, \
                     uint32_t vl, vfp_hard_u##W bs, UT s1)                    \
{                                                                             \
    vfp_hard_u##W c = vfp_hard_load##W(d, i, vl), r;                          \
                                                                              \
    if (op == VFP_HARD_MERGE) {                                               \
        return vm ? bs                                                        \
                  : vfp_hard_select##W(vfp_hard_expand_mask##W(m, i),         \
                                       bs, vfp_hard_load##W(a, i, vl));       \
    }                                                                         \
    if (op == VFP_HARD_SLIDE1UP || op == VFP_HARD_SLIDE1DOWN) {               \
        r = op == VFP_HARD_SLIDE1UP ? vfp_hard_slide##W(a, i, vl, -1, 0, s1)  \
                               : vfp_hard_slide##W(a, i, vl, 1, vl - 1, s1);  \
    } else {                                                                  \
        r = vfp_hard_op##W(op, vfp_hard_load##W(a, i, vl),                    \
                      vf ? bs : vfp_hard_load##W(b, i, vl), c);               \
    }                                                                         \
    if (!vm) {                                                                \
        r = vfp_hard_select##W(vfp_hard_expand_mask##W(m, i), r,              \
                       vma ? vfp_hard_splat##W((UT)-1) : c);                  \
    }                                                                         \
    return r;                                                                 \
}                                                                             \
                                                                              \
                                                                              \
/*                                                                            \
 * The whole-vector rows: vl a multiple of 2N.                                \
 */                                                                           \
static inline QEMU_ALWAYS_INLINE                                              \
vfp_hard_u##W vfp_hard_ldf##W(const UT *p, uint32_t i)                        \
{                                                                             \
    vfp_hard_u##W v;                                                          \
                                                                              \
    memcpy(&v, p + i, 16);                                                    \
    return v;                                                                 \
}                                                                             \
                                                                              \
static inline QEMU_ALWAYS_INLINE                                              \
void vfp_hard_stf##W(UT *p, uint32_t i, vfp_hard_u##W v)                      \
{                                                                             \
    memcpy(p + i, &v, 16);                                                    \
}                                                                             \
                                                                              \
/*                                                                            \
 * Compare results x and y as mask bits 0..2N-1.                              \
 */                                                                           \
static inline QEMU_ALWAYS_INLINE                                              \
uint64_t vfp_hard_pack##W(vfp_hard_i##W x, vfp_hard_i##W y)                   \
{                                                                             \
    const int e = W / 8;                                                      \
    vfp_hard_v16u8 g = __builtin_shuffle(                                     \
        (vfp_hard_v16u8)x, (vfp_hard_v16u8)y,                                 \
        (vfp_hard_v16u8){ 0, e, 2 * e, 3 * e, 4 < 2 * N ? 4 * e : 0,          \
                     5 < 2 * N ? 5 * e : 0, 6 < 2 * N ? 6 * e : 0,            \
                     7 < 2 * N ? 7 * e : 0 });                                \
    uint64_t lo = ((vfp_hard_u64)g)[0] &                                      \
                  (0x0101010101010101ull >> (64 - 16 * N));                   \
                                                                              \
    return (lo * 0x0102040810204080ull) >> 56;                                \
}                                                                             \
                                                                              \
/* vfp_hard_elem##W on whole vectors, the slides excepted. */                 \
static inline QEMU_ALWAYS_INLINE                                              \
vfp_hard_u##W vfp_hard_elemf##W(int op, bool vf, uint32_t vm, uint32_t vma,   \
                      const UT *a, const UT *b, const UT *d,                  \
                      const uint64_t *m, uint32_t i, vfp_hard_u##W bs)        \
{                                                                             \
    vfp_hard_u##W c = vfp_hard_ldf##W(d, i), r;                               \
                                                                              \
    if (op == VFP_HARD_MERGE) {                                               \
        return vm ? bs :                                                      \
               vfp_hard_select##W(vfp_hard_expand_mask##W(m, i), bs,          \
                                  vfp_hard_ldf##W(a, i));                     \
    }                                                                         \
    r = vfp_hard_op##W(op, vfp_hard_ldf##W(a, i),                             \
                       vf ? bs : vfp_hard_ldf##W(b, i), c);                   \
    if (!vm) {                                                                \
        r = vfp_hard_select##W(vfp_hard_expand_mask##W(m, i), r,              \
                       vma ? vfp_hard_splat##W((UT)-1) : c);                  \
    }                                                                         \
    return r;                                                                 \
}                                                                             \
                                                                              \
/* One lane's row of a whole-vector form: its vd, vs2, vs1 and v0. */         \
static inline QEMU_ALWAYS_INLINE                                              \
void vfp_hard_rowf##W(int op, bool vf, uint32_t vm, uint32_t vma, UT *d,      \
                 const UT *a, const UT *b, const uint64_t *m, uint32_t vl,    \
                 vfp_hard_u##W bs)                                            \
{                                                                             \
    for (uint32_t i = 0; i < vl; i += 2 * N) {                                \
        vfp_hard_u##W r0 = vfp_hard_elemf##W(op, vf, vm, vma, a, b, d, m, i,  \
                                             bs);                             \
        vfp_hard_u##W r1 = vfp_hard_elemf##W(op, vf, vm, vma, a, b, d, m,     \
                                             i + N, bs);                      \
                                                                              \
        vfp_hard_stf##W(d, i, r0);                                            \
        vfp_hard_stf##W(d, i + N, r1);                                        \
    }                                                                         \
}                                                                             \
                                                                              \
/*                                                                            \
 * The whole-vector rows on every lane, pointers moved per lane.              \
 */                                                                           \
static inline QEMU_ALWAYS_INLINE                                              \
void vfp_hard_lanesf##W(int op, bool vf, uint32_t vm, uint32_t vma,           \
                   CPURISCVState *env, uint32_t desc, void *vd, void *v0,     \
                   void *vs1, void *vs2, uint32_t vl, vfp_hard_u##W bs)       \
{                                                                             \
    UT *d = vd;                                                               \
    const UT *a = vs2, *b = vs1;                                              \
    const uint64_t *m = v0;                                                   \
                                                                              \
    VEXT_FOR_LANES_NOVS(l, env, desc, d, a, b, m) {                           \
        vfp_hard_rowf##W(op, vf, vm, vma, d, a, b, m, vl, bs);                \
    }                                                                         \
}                                                                             \
                                                                              \
/*                                                                            \
 * The whole-vector compares on every lane, unmasked.                         \
 */                                                                           \
static inline QEMU_ALWAYS_INLINE                                              \
void vfp_hard_cmpsf##W(int op, bool vf, CPURISCVState *env, uint32_t desc,    \
                  void *vd, void *vs1, void *vs2, uint32_t vl,                \
                  vfp_hard_u##W bs)                                           \
{                                                                             \
    uint64_t *d = vd;                                                         \
    const UT *a = vs2, *b = vs1;                                              \
                                                                              \
    VEXT_FOR_LANES_NOVS(l, env, desc, d, a, b) {                              \
        for (uint32_t lo = 0; lo < vl; lo += 64) {                            \
            uint32_t n = vl - lo < 64 ? vl - lo : 64;                         \
            uint64_t bits = 0, valid = n == 64 ? ~0ull : (1ull << n) - 1;     \
                                                                              \
            for (uint32_t i = lo; i < lo + n; i += 2 * N) {                   \
                vfp_hard_i##W x = vfp_hard_cmp##W(op, vfp_hard_ldf##W(a, i),  \
                                        vf ? bs : vfp_hard_ldf##W(b, i));     \
                vfp_hard_i##W y = vfp_hard_cmp##W(op,                         \
                                        vfp_hard_ldf##W(a, i + N),            \
                                        vf ? bs : vfp_hard_ldf##W(b, i + N)); \
                                                                              \
                bits |= vfp_hard_pack##W(x, y) << (i - lo);                   \
            }                                                                 \
            d[lo / 64] = (d[lo / 64] & ~valid) | bits;                        \
        }                                                                     \
    }                                                                         \
}                                                                             \
/*                                                                            \
 * An element-wise form on every lane: vd = op(vs2, vs1 or rs1, vd).          \
 */                                                                           \
static inline QEMU_ALWAYS_INLINE                                              \
void vfp_hard_rows##W(int op, bool vf, void *vd, void *v0, void *vs1,         \
                 uint64_t s1,                                                 \
                 void *vs2, CPURISCVState *env, uint32_t desc)                \
{                                                                             \
    uint32_t vl = env->vl;                                                    \
    uint32_t vm = vext_vm(desc), vma = vext_vma(desc), vta = vext_vta(desc);  \
    uint32_t total = vext_get_total_elems(env, desc, W / 8);                  \
    UT *d = vd;                                                               \
    const UT *a = vs2, *b = vs1;                                              \
    const uint64_t *m = v0;                                                   \
    vfp_hard_u##W bs = vfp_hard_splat##W((UT)s1);                             \
                                                                              \
    if (op != VFP_HARD_SLIDE1UP && op != VFP_HARD_SLIDE1DOWN && !vta &&       \
        vl % (2 * N) == 0) {                                                  \
        if (vl == 2 * N && vm) {                                              \
            vfp_hard_lanesf##W(op, vf, 1, vma, env, desc, vd, v0, vs1,        \
                          vs2, 2 * N, bs);                                    \
        } else if (vl == 2 * N) {                                             \
            vfp_hard_lanesf##W(op, vf, 0, vma, env, desc, vd, v0, vs1,        \
                          vs2, 2 * N, bs);                                    \
        } else {                                                              \
            vfp_hard_lanesf##W(op, vf, vm, vma, env, desc, vd, v0, vs1,       \
                          vs2, vl, bs);                                       \
        }                                                                     \
        env->vstart = 0;                                                      \
        return;                                                               \
    }                                                                         \
                                                                              \
    VEXT_FOR_LANES_NOVS(l, env, desc, d, a, b, m) {                           \
        uint32_t i = 0;                                                       \
                                                                              \
        for (; i + 2 * N <= vl; i += 2 * N) {                                 \
            vfp_hard_u##W r0 = vfp_hard_elem##W(op, vf, vm, vma, a, b, d, m,  \
                                      i, vl,                                  \
                                      bs, s1);                                \
            vfp_hard_u##W r1 = vfp_hard_elem##W(op, vf, vm, vma, a, b, d, m,  \
                                      i + N, vl,                              \
                                      bs, s1);                                \
                                                                              \
            vfp_hard_store##W(d, i, vl, r0);                                  \
            vfp_hard_store##W(d, i + N, vl, r1);                              \
        }                                                                     \
        for (; i < vl; i += N) {                                              \
            vfp_hard_store##W(d, i, vl,                                       \
                              vfp_hard_elem##W(op, vf, vm, vma, a, b, d, m,   \
                                               i, vl, bs, s1));               \
        }                                                                     \
        if (vta) {                                                            \
            vext_set_elems_1s(d, vta, vl * (W / 8), total * (W / 8));         \
        }                                                                     \
    }                                                                         \
    env->vstart = 0;                                                          \
}                                                                             \
                                                                              \
/*                                                                            \
 * A compare into a mask on every lane, as GEN_VEXT_CMP_VV_ENV.               \
 */                                                                           \
static inline QEMU_ALWAYS_INLINE                                              \
void vfp_hard_cmps##W(int op, bool vf, void *vd, void *v0, void *vs1,         \
                 uint64_t s1,                                                 \
                 void *vs2, CPURISCVState *env, uint32_t desc)                \
{                                                                             \
    uint32_t vl = env->vl;                                                    \
    uint32_t vm = vext_vm(desc), vma = vext_vma(desc);                        \
    uint32_t vta = vext_vta_all_1s(desc);                                     \
    uint32_t words = riscv_cpu_cfg(env)->vlenb / 8;                           \
    uint64_t *d = vd;                                                         \
    const UT *a = vs2, *b = vs1;                                              \
    const uint64_t *m = v0;                                                   \
    vfp_hard_u##W bs = vfp_hard_splat##W((UT)s1);                             \
                                                                              \
    if (vm && !vta && vl % (2 * N) == 0) {                                    \
        if (vl == 2 * N) {                                                    \
            vfp_hard_cmpsf##W(op, vf, env, desc, vd, vs1, vs2, 2 * N, bs);    \
        } else {                                                              \
            vfp_hard_cmpsf##W(op, vf, env, desc, vd, vs1, vs2, vl, bs);       \
        }                                                                     \
        env->vstart = 0;                                                      \
        return;                                                               \
    }                                                                         \
                                                                              \
    VEXT_FOR_LANES_NOVS(l, env, desc, d, a, b, m) {                           \
        uint32_t w;                                                           \
                                                                              \
        for (w = 0; w * 64 < vl; w++) {                                       \
            uint32_t lo = w * 64, n = vl - lo < 64 ? vl - lo : 64;            \
            uint64_t valid = n == 64 ? ~0ull : (1ull << n) - 1;               \
            uint64_t bits = 0, wm = valid;                                    \
                                                                              \
            for (uint32_t i = lo; i < lo + n; i += N) {                       \
                bits |= vfp_hard_pack_mask##W(vfp_hard_cmp##W(op,             \
                                    vfp_hard_load##W(a, i, vl),               \
                                    vf ? bs : vfp_hard_load##W(b, i, vl)))    \
                        << (i - lo);                                          \
            }                                                                 \
            if (!vm) {                                                        \
                uint64_t mk = m[w] & valid;                                   \
                                                                              \
                bits = (bits & mk) | (vma ? ~mk & valid : 0);                 \
                wm = vma ? valid : mk;                                        \
            }                                                                 \
            if (vta && n < 64) {                                              \
                bits |= ~valid;                                               \
                wm = ~0ull;                                                   \
            }                                                                 \
            d[w] = (d[w] & ~wm) | (bits & wm);                                \
        }                                                                     \
        if (vta) {                                                            \
            for (; w < words; w++) {                                          \
                d[w] = ~0ull;                                                 \
            }                                                                 \
        }                                                                     \
    }                                                                         \
    env->vstart = 0;                                                          \
}                                                                             \
                                                                              \
/*                                                                            \
 * vfred{u,o}sum / vfredmin / vfredmax on every lane, in element order.       \
 */                                                                           \
static inline QEMU_ALWAYS_INLINE                                              \
void vfp_hard_reduce##W(int op, bool unord, void *vd, void *v0, void *vs1,    \
                void *vs2, CPURISCVState *env, uint32_t desc)                 \
{                                                                             \
    uint32_t lanes = vext_nlanes(env, desc), vl = env->vl;                    \
    uint32_t vm = vext_vm(desc), vta = vext_vta(desc);                        \
    uint32_t vlenb = simd_maxsz(desc);                                        \
    uintptr_t od = VOFF(vd), o0 = VOFF(v0), o1 = VOFF(vs1), o2 = VOFF(vs2);   \
                                                                              \
    for (uint32_t g = 0; g < lanes; g += N) {                                 \
        const UT *x[N];                                                       \
        const uint64_t *mk[N];                                                \
        vfp_hard_u##W acc;                                                    \
        vfp_hard_i##W any = { 0 };                                            \
        uint32_t k, cnt = lanes - g < N ? lanes - g : N;                      \
                                                                              \
        for (k = 0; k < N; k++) {                                             \
            uint32_t l = g + (k < cnt ? k : 0);                               \
                                                                              \
            x[k] = vfp_reg(env, l, o2);                                       \
            mk[k] = vfp_reg(env, l, o0);                                      \
            acc[k] = *(const UT *)vfp_reg(env, l, o1);                        \
        }                                                                     \
        for (uint32_t i = 0; i < vl; i++) {                                   \
            vfp_hard_u##W e, r;                                               \
                                                                              \
            for (k = 0; k < N; k++) {                                         \
                e[k] = x[k][i];                                               \
            }                                                                 \
            r = op == VFP_HARD_ADD                                            \
                ? (vfp_hard_u##W)((vfp_hard_f##W)acc + (vfp_hard_f##W)e)      \
                : vfp_hard_minmax##W(acc, e, op == VFP_HARD_MAX);             \
            if (!vm) {                                                        \
                vfp_hard_i##W on;                                             \
                                                                              \
                for (k = 0; k < N; k++) {                                     \
                    on[k] = -(IT)vfp_hard_mask_bit(mk[k], i);                 \
                }                                                             \
                r = vfp_hard_select##W(on, r, acc);                           \
                any |= on;                                                    \
            }                                                                 \
            acc = r;                                                          \
        }                                                                     \
        if (op == VFP_HARD_ADD) {                                             \
            vfp_hard_u##W canon =                                             \
                vfp_hard_canonical_nan##W((vfp_hard_f##W)acc);                \
                                                                              \
            acc = vm || unord ? canon : vfp_hard_select##W(any, canon, acc);  \
        }                                                                     \
        for (k = 0; k < cnt; k++) {                                           \
            UT *d = vfp_reg(env, g + k, od);                                  \
                                                                              \
            d[0] = acc[k];                                                    \
            if (vta) {                                                        \
                vext_set_elems_1s(d, vta, W / 8, vlenb);                      \
            }                                                                 \
        }                                                                     \
    }                                                                         \
    env->vstart = 0;                                                          \
}

VFP_HARD_WIDTH(32, float, uint32_t, int32_t, 4, ((vfp_hard_u32){ 0, 1, 2, 3 }),
          F32_DNAN, F32_EXP)
VFP_HARD_WIDTH(64, double, uint64_t, int64_t, 2, ((vfp_hard_u64){ 0, 1 }),
          F64_DNAN, 0x7ff0000000000000ull)

/*
 * vfp_hard_reduce32, unmasked with vl a multiple of 4: transposed chains.
 */
static inline QEMU_ALWAYS_INLINE
vfp_hard_u32 vfp_hard_reduce32_step(int op, vfp_hard_u32 acc, vfp_hard_u32 e)
{
    return op == VFP_HARD_ADD
           ? (vfp_hard_u32)((vfp_hard_f32)acc + (vfp_hard_f32)e)
           : vfp_hard_minmax32(acc, e, op == VFP_HARD_MAX);
}

static inline QEMU_ALWAYS_INLINE
void vfp_hard_reduce32_transposed(int op, void *vd, void *vs1, void *vs2,
                                  CPURISCVState *env, uint32_t desc)
{
    uint32_t lanes = vext_nlanes(env, desc), vl = env->vl;
    uint32_t vta = vext_vta(desc), vlenb = simd_maxsz(desc);
    uintptr_t od = VOFF(vd), o1 = VOFF(vs1), o2 = VOFF(vs2);

    for (uint32_t g = 0; g < lanes; g += 4) {
        const uint32_t *x[4];
        vfp_hard_u32 acc;
        uint32_t k, cnt = lanes - g < 4 ? lanes - g : 4;

        for (k = 0; k < 4; k++) {
            uint32_t l = g + (k < cnt ? k : 0);

            x[k] = vfp_reg(env, l, o2);
            acc[k] = *(const uint32_t *)vfp_reg(env, l, o1);
        }
        for (uint32_t i = 0; i < vl; i += 4) {
            vfp_hard_u32 r0 = vfp_hard_ldf32(x[0], i),
                         r1 = vfp_hard_ldf32(x[1], i);
            vfp_hard_u32 r2 = vfp_hard_ldf32(x[2], i),
                         r3 = vfp_hard_ldf32(x[3], i);
            vfp_hard_u32 t0 = __builtin_shuffle(r0, r1,
                                                (vfp_hard_u32){ 0, 4, 1, 5 });
            vfp_hard_u32 t1 = __builtin_shuffle(r0, r1,
                                                (vfp_hard_u32){ 2, 6, 3, 7 });
            vfp_hard_u32 t2 = __builtin_shuffle(r2, r3,
                                                (vfp_hard_u32){ 0, 4, 1, 5 });
            vfp_hard_u32 t3 = __builtin_shuffle(r2, r3,
                                                (vfp_hard_u32){ 2, 6, 3, 7 });

            acc = vfp_hard_reduce32_step(op, acc, __builtin_shuffle(t0, t2,
                                     (vfp_hard_u32){ 0, 1, 4, 5 }));
            acc = vfp_hard_reduce32_step(op, acc, __builtin_shuffle(t0, t2,
                                     (vfp_hard_u32){ 2, 3, 6, 7 }));
            acc = vfp_hard_reduce32_step(op, acc, __builtin_shuffle(t1, t3,
                                     (vfp_hard_u32){ 0, 1, 4, 5 }));
            acc = vfp_hard_reduce32_step(op, acc, __builtin_shuffle(t1, t3,
                                     (vfp_hard_u32){ 2, 3, 6, 7 }));
        }
        if (op == VFP_HARD_ADD) {
            acc = vfp_hard_canonical_nan32((vfp_hard_f32)acc);
        }
        for (k = 0; k < cnt; k++) {
            uint32_t *d = vfp_reg(env, g + k, od);

            d[0] = acc[k];
            if (vta) {
                vext_set_elems_1s(d, vta, 4, vlenb);
            }
        }
    }
    env->vstart = 0;
}

#define VFP_HARD_ELEMS(TD, TA, TB, VF, B1, S1, EXPR)                          \
    uint32_t vl = env->vl;                                                    \
    uint32_t vm = vext_vm(desc), vma = vext_vma(desc), vta = vext_vta(desc);  \
    uint32_t total = vext_get_total_elems(env, desc, sizeof(TD));             \
    TD *d = vd;                                                               \
    const TA *pa = vs2;                                                       \
    const TB *pb = B1;                                                        \
    const uint64_t *m = v0;                                                   \
                                                                              \
    VEXT_FOR_LANES_NOVS(l, env, desc, d, pa, pb, m) {                         \
        for (uint32_t i = 0; i < vl; i++) {                                   \
            TA a = pa[i];                                                     \
            TB b = VF ? (TB)(S1) : pb[i];                                     \
            TD c = d[i];                                                      \
                                                                              \
            if (!vm && !vfp_hard_mask_bit(m, i)) {                            \
                if (vma) {                                                    \
                    d[i] = (TD)-1;                                            \
                }                                                             \
                continue;                                                     \
            }                                                                 \
            d[i] = (EXPR);                                                    \
            (void)a; (void)b; (void)c;                                        \
        }                                                                     \
        if (vta) {                                                            \
            vext_set_elems_1s(d, vta, vl * sizeof(TD), total * sizeof(TD));   \
        }                                                                     \
    }                                                                         \
    env->vstart = 0;

static inline float vfp_hard_bfloat16_to_float32(uint16_t h)
{
    return hard_make_float32((uint32_t)h << 16);
}

static inline uint16_t vfp_hard_float32_to_bfloat16(uint32_t x)
{
    if ((x & F32_ABS) > F32_EXP) {
        return 0x7fc0;
    }
    return (x + 0x7fff + ((x >> 16) & 1)) >> 16;
}

typedef uint16_t vfp_hard_u16 __attribute__((vector_size(16)));

static inline QEMU_ALWAYS_INLINE
vfp_hard_u32 vfp_hard_float32_to_bfloat16_x4(vfp_hard_u32 x)
{
    vfp_hard_u32 r = (x + 0x7fff + ((x >> 16) & 1)) >> 16;

    return vfp_hard_select32((x & F32_ABS) > F32_EXP,
                             vfp_hard_splat32(0x7fc0), r);
}

static inline QEMU_ALWAYS_INLINE
void vfp_hard_ncvt_bf16_rows(void *vd, void *vs2, CPURISCVState *env,
                             uint32_t desc)
{
    uint32_t vl = env->vl;
    uint16_t *d = vd;
    const uint32_t *a = vs2;

    VEXT_FOR_LANES_NOVS(l, env, desc, d, a) {
        for (uint32_t i = 0; i < vl; i += 8) {
            vfp_hard_u16 h = __builtin_shuffle(
                (vfp_hard_u16)vfp_hard_float32_to_bfloat16_x4(
                    vfp_hard_ldf32(a, i)),
                (vfp_hard_u16)vfp_hard_float32_to_bfloat16_x4(
                    vfp_hard_ldf32(a, i + 4)),
                (vfp_hard_u16){ 0, 2, 4, 6, 8, 10, 12, 14 });

            memcpy(d + i, &h, 16);
        }
    }
    env->vstart = 0;
}


#define VV_ARGS     void *vd, void *v0, void *vs1, void *vs2,                 \
                    CPURISCVState *env, uint32_t desc
#define VF_ARGS     void *vd, void *v0, uint64_t s1, void *vs2,               \
                    CPURISCVState *env, uint32_t desc
#define V_ARGS      void *vd, void *v0, void *vs2, CPURISCVState *env,        \
                    uint32_t desc

#define VFP_ONE_LANE(desc)                                                    \
    ((desc) & ~(uint32_t)(R_VDATA_ALL_LANES_MASK << SIMD_DATA_SHIFT))
#define LP(p, x)    ((void *)((uint8_t *)(p) + VOFF(x)))
#define VV_SOFT(N)  glue(pytorchsim_vfp_soft_, N)(vd, v0, vs1, vs2, env, desc)
#define VF_SOFT(N)  glue(pytorchsim_vfp_soft_, N)(vd, v0, s1, vs2, env, desc)
#define V_SOFT(N)   glue(pytorchsim_vfp_soft_, N)(vd, v0, vs2, env, desc)
#define VV_SOFT1(N, p)                                                        \
    glue(pytorchsim_vfp_soft_, N)(LP(p, vd), LP(p, v0), LP(p, vs1),           \
                                  LP(p, vs2), env, VFP_ONE_LANE(desc))
#define VF_SOFT1(N, p)                                                        \
    glue(pytorchsim_vfp_soft_, N)(LP(p, vd), LP(p, v0), s1, LP(p, vs2), env,  \
                                  VFP_ONE_LANE(desc))
#define V_SOFT1(N, p)                                                         \
    glue(pytorchsim_vfp_soft_, N)(LP(p, vd), LP(p, v0), LP(p, vs2), env,      \
                                  VFP_ONE_LANE(desc))

#define GEN_VFP_HARD(FORM, NAME, ROUNDS, ...)                                 \
void glue(pytorchsim_vfp_soft_, NAME)(FORM##_ARGS);                           \
HARD_FP_DISPATCH(, HELPER(NAME), FORM,                                        \
    if (vfp_can_use_hard(env, desc, ROUNDS)) {                                \
        __VA_ARGS__;                                                          \
        return;                                                               \
    }                                                                         \
    FORM##_SOFT(NAME);)

#define GEN_VFP_HARD_VV(NAME, W, OP, ROUNDS)                                  \
    GEN_VFP_HARD(VV, NAME, ROUNDS,                                            \
            vfp_hard_rows##W(OP, false, vd, v0, vs1, 0, vs2, env, desc))
#define GEN_VFP_HARD_VF(NAME, W, OP, ROUNDS)                                  \
    GEN_VFP_HARD(VF, NAME, ROUNDS,                                            \
            vfp_hard_rows##W(OP, true, vd, v0, NULL, s1, vs2, env, desc))
#define GEN_VFP_HARD_V(NAME, W, OP, ROUNDS)                                   \
    GEN_VFP_HARD(V, NAME, ROUNDS,                                             \
            vfp_hard_rows##W(OP, false, vd, v0, vs2, 0, vs2, env, desc))
#define GEN_VFP_HARD_CMP_VV(NAME, W, OP)                                      \
    GEN_VFP_HARD(VV, NAME, false,                                             \
            vfp_hard_cmps##W(OP, false, vd, v0, vs1, 0, vs2, env, desc))
#define GEN_VFP_HARD_CMP_VF(NAME, W, OP)                                      \
    GEN_VFP_HARD(VF, NAME, false,                                             \
            vfp_hard_cmps##W(OP, true, vd, v0, NULL, s1, vs2, env, desc))
#define GEN_VFP_HARD_RED(NAME, W, OP, UNORD, ROUNDS)                          \
    GEN_VFP_HARD(VV, NAME, ROUNDS,                                            \
            vfp_hard_reduce##W(OP, UNORD, vd, v0, vs1, vs2, env, desc))
#define GEN_VFP_HARD_RED32(NAME, OP, UNORD, ROUNDS)                           \
    GEN_VFP_HARD(VV, NAME, ROUNDS,                                            \
            if (vext_vm(desc) && env->vl % 4 == 0) {                          \
                vfp_hard_reduce32_transposed(OP, vd, vs1, vs2, env, desc);    \
            } else {                                                          \
                vfp_hard_reduce32(OP, UNORD, vd, v0, vs1, vs2, env, desc);    \
            })

#define GEN_VFP_HARD_EVV(NAME, ROUNDS, TD, TA, TB, EXPR)                      \
    GEN_VFP_HARD(VV, NAME, ROUNDS, ({                                         \
        VFP_HARD_ELEMS(TD, TA, TB, 0, vs1, 0, EXPR) }))
#define GEN_VFP_HARD_EVF(NAME, ROUNDS, TD, TA, TB, EXPR)                      \
    GEN_VFP_HARD(VF, NAME, ROUNDS, ({                                         \
        VFP_HARD_ELEMS(TD, TA, TB, 1, vs2, s1, EXPR) }))
#define GEN_VFP_HARD_EV(NAME, ROUNDS, TD, TA, EXPR)                           \
    GEN_VFP_HARD(V, NAME, ROUNDS, ({                                          \
        VFP_HARD_ELEMS(TD, TA, TA, 0, vs2, 0, EXPR) }))

#define GEN_VFP_HARD_VV2(N, OP, R)                                            \
    GEN_VFP_HARD_VV(N##_w, 32, OP, R) GEN_VFP_HARD_VV(N##_d, 64, OP, R)
#define GEN_VFP_HARD_VF2(N, OP, R)                                            \
    GEN_VFP_HARD_VF(N##_w, 32, OP, R) GEN_VFP_HARD_VF(N##_d, 64, OP, R)

GEN_VFP_HARD_VV(vfadd_vv_w, 32, VFP_HARD_ADD, true)
GEN_VFP_HARD_VF(vfadd_vf_w, 32, VFP_HARD_ADD, true)
GEN_VFP_HARD_VV(vfsub_vv_w, 32, VFP_HARD_SUB, true)
GEN_VFP_HARD_VF(vfsub_vf_w, 32, VFP_HARD_SUB, true)
GEN_VFP_HARD_VV(vfmul_vv_w, 32, VFP_HARD_MUL, true)
GEN_VFP_HARD_VF(vfmul_vf_w, 32, VFP_HARD_MUL, true)
GEN_VFP_HARD_VV(vfdiv_vv_w, 32, VFP_HARD_DIV, true)
GEN_VFP_HARD_VF(vfdiv_vf_w, 32, VFP_HARD_DIV, true)
GEN_VFP_HARD_VV(vfmacc_vv_w, 32, VFP_HARD_MACC, true)
GEN_VFP_HARD_VF(vfmacc_vf_w, 32, VFP_HARD_MACC, true)
GEN_VFP_HARD_VV(vfmadd_vv_w, 32, VFP_HARD_MADD, true)
GEN_VFP_HARD_VF(vfmadd_vf_w, 32, VFP_HARD_MADD, true)
GEN_VFP_HARD_RED32(vfredusum_vs_w, VFP_HARD_ADD, true, true)
GEN_VFP_HARD_RED32(vfredosum_vs_w, VFP_HARD_ADD, false, true)

GEN_VFP_HARD(V, vfncvtbf16_f_f_w, true,
        if (vext_vm(desc) && !vext_vta(desc) && env->vl % 8 == 0) {
            vfp_hard_ncvt_bf16_rows(vd, vs2, env, desc);
            return;
        }
        VFP_HARD_ELEMS(uint16_t, uint32_t, uint32_t, 0, vs2, 0,
                       vfp_hard_float32_to_bfloat16(a)))

GEN_VFP_HARD_VV(vfadd_vv_d, 64, VFP_HARD_ADD, true)
GEN_VFP_HARD_VF(vfadd_vf_d, 64, VFP_HARD_ADD, true)
GEN_VFP_HARD_VV(vfsub_vv_d, 64, VFP_HARD_SUB, true)
GEN_VFP_HARD_VF(vfsub_vf_d, 64, VFP_HARD_SUB, true)
GEN_VFP_HARD_VF2(vfrsub_vf, VFP_HARD_RSUB, true)
GEN_VFP_HARD_VV(vfmul_vv_d, 64, VFP_HARD_MUL, true)
GEN_VFP_HARD_VF(vfmul_vf_d, 64, VFP_HARD_MUL, true)
GEN_VFP_HARD_VV(vfdiv_vv_d, 64, VFP_HARD_DIV, true)
GEN_VFP_HARD_VF(vfdiv_vf_d, 64, VFP_HARD_DIV, true)
GEN_VFP_HARD_VF2(vfrdiv_vf, VFP_HARD_RDIV, true)
GEN_VFP_HARD_VV(vfmacc_vv_d, 64, VFP_HARD_MACC, true)
GEN_VFP_HARD_VF(vfmacc_vf_d, 64, VFP_HARD_MACC, true)
GEN_VFP_HARD_VV(vfmadd_vv_d, 64, VFP_HARD_MADD, true)
GEN_VFP_HARD_VF(vfmadd_vf_d, 64, VFP_HARD_MADD, true)
GEN_VFP_HARD_VV2(vfnmacc_vv, VFP_HARD_NMACC, true)
GEN_VFP_HARD_VF2(vfnmacc_vf, VFP_HARD_NMACC, true)
GEN_VFP_HARD_VV2(vfmsac_vv, VFP_HARD_MSAC, true)
GEN_VFP_HARD_VF2(vfmsac_vf, VFP_HARD_MSAC, true)
GEN_VFP_HARD_VV2(vfnmsac_vv, VFP_HARD_NMSAC, true)
GEN_VFP_HARD_VF2(vfnmsac_vf, VFP_HARD_NMSAC, true)
GEN_VFP_HARD_VV2(vfnmadd_vv, VFP_HARD_NMADD, true)
GEN_VFP_HARD_VF2(vfnmadd_vf, VFP_HARD_NMADD, true)
GEN_VFP_HARD_VV2(vfmsub_vv, VFP_HARD_MSUB, true)
GEN_VFP_HARD_VF2(vfmsub_vf, VFP_HARD_MSUB, true)
GEN_VFP_HARD_VV2(vfnmsub_vv, VFP_HARD_NMSUB, true)
GEN_VFP_HARD_VF2(vfnmsub_vf, VFP_HARD_NMSUB, true)
GEN_VFP_HARD_V(vfsqrt_v_w, 32, VFP_HARD_SQRT, true)
GEN_VFP_HARD_V(vfsqrt_v_d, 64, VFP_HARD_SQRT, true)
GEN_VFP_HARD_VV2(vfmin_vv, VFP_HARD_MIN, false)
GEN_VFP_HARD_VF2(vfmin_vf, VFP_HARD_MIN, false)
GEN_VFP_HARD_VV2(vfmax_vv, VFP_HARD_MAX, false)
GEN_VFP_HARD_VF2(vfmax_vf, VFP_HARD_MAX, false)
GEN_VFP_HARD_VV2(vfsgnj_vv, VFP_HARD_SGNJ, false)
GEN_VFP_HARD_VF2(vfsgnj_vf, VFP_HARD_SGNJ, false)
GEN_VFP_HARD_VV2(vfsgnjn_vv, VFP_HARD_SGNJN, false)
GEN_VFP_HARD_VF2(vfsgnjn_vf, VFP_HARD_SGNJN, false)
GEN_VFP_HARD_VV2(vfsgnjx_vv, VFP_HARD_SGNJX, false)
GEN_VFP_HARD_VF2(vfsgnjx_vf, VFP_HARD_SGNJX, false)
GEN_VFP_HARD_VF(vfmerge_vfm_w, 32, VFP_HARD_MERGE, false)
GEN_VFP_HARD_VF(vfmerge_vfm_d, 64, VFP_HARD_MERGE, false)
GEN_VFP_HARD_VF(vfslide1up_vf_w, 32, VFP_HARD_SLIDE1UP, false)
GEN_VFP_HARD_VF(vfslide1up_vf_d, 64, VFP_HARD_SLIDE1UP, false)
GEN_VFP_HARD_VF(vfslide1down_vf_w, 32, VFP_HARD_SLIDE1DOWN, false)
GEN_VFP_HARD_VF(vfslide1down_vf_d, 64, VFP_HARD_SLIDE1DOWN, false)
GEN_VFP_HARD_V(vfcvt_x_f_v_w, 32, VFP_HARD_CVT_X_F, true)
GEN_VFP_HARD_V(vfcvt_x_f_v_d, 64, VFP_HARD_CVT_X_F, true)
GEN_VFP_HARD_V(vfcvt_xu_f_v_w, 32, VFP_HARD_CVT_XU_F, true)
GEN_VFP_HARD_V(vfcvt_xu_f_v_d, 64, VFP_HARD_CVT_XU_F, true)
GEN_VFP_HARD_V(vfcvt_f_x_v_w, 32, VFP_HARD_CVT_F_X, true)
GEN_VFP_HARD_V(vfcvt_f_x_v_d, 64, VFP_HARD_CVT_F_X, true)
GEN_VFP_HARD_V(vfcvt_f_xu_v_w, 32, VFP_HARD_CVT_F_XU, true)
GEN_VFP_HARD_V(vfcvt_f_xu_v_d, 64, VFP_HARD_CVT_F_XU, true)

#define GEN_VFP_HARD_CMP2(N, OP)                                              \
    GEN_VFP_HARD_CMP_VV(N##_vv_w, 32, OP)                                     \
    GEN_VFP_HARD_CMP_VV(N##_vv_d, 64, OP)                                     \
    GEN_VFP_HARD_CMP_VF(N##_vf_w, 32, OP) GEN_VFP_HARD_CMP_VF(N##_vf_d, 64, OP)
GEN_VFP_HARD_CMP2(vmfeq, VFP_HARD_EQ)
GEN_VFP_HARD_CMP2(vmfne, VFP_HARD_NE)
GEN_VFP_HARD_CMP2(vmflt, VFP_HARD_LT)
GEN_VFP_HARD_CMP2(vmfle, VFP_HARD_LE)
GEN_VFP_HARD_CMP_VF(vmfgt_vf_w, 32, VFP_HARD_GT)
GEN_VFP_HARD_CMP_VF(vmfgt_vf_d, 64, VFP_HARD_GT)
GEN_VFP_HARD_CMP_VF(vmfge_vf_w, 32, VFP_HARD_GE)
GEN_VFP_HARD_CMP_VF(vmfge_vf_d, 64, VFP_HARD_GE)

GEN_VFP_HARD_RED(vfredusum_vs_d, 64, VFP_HARD_ADD, true, true)
GEN_VFP_HARD_RED(vfredosum_vs_d, 64, VFP_HARD_ADD, false, true)
GEN_VFP_HARD_RED32(vfredmax_vs_w, VFP_HARD_MAX, false, false)
GEN_VFP_HARD_RED(vfredmax_vs_d, 64, VFP_HARD_MAX, false, false)
GEN_VFP_HARD_RED32(vfredmin_vs_w, VFP_HARD_MIN, false, false)
GEN_VFP_HARD_RED(vfredmin_vs_d, 64, VFP_HARD_MIN, false, false)

#define WF(x) ((double)hard_make_float32(x))
#define WD(x) hard_make_float64(x)
#define F64R(x) hard_canonical_nan64(x)
#define GEN_VFP_HARD_W(N, EXPR)                                               \
    GEN_VFP_HARD_EVV(N##_vv_w, true, uint64_t, uint32_t, uint32_t, EXPR)      \
    GEN_VFP_HARD_EVF(N##_vf_w, true, uint64_t, uint32_t, uint32_t, EXPR)
#define GEN_VFP_HARD_WW(N, EXPR)                                              \
    GEN_VFP_HARD_EVV(N##_wv_w, true, uint64_t, uint64_t, uint32_t, EXPR)      \
    GEN_VFP_HARD_EVF(N##_wf_w, true, uint64_t, uint64_t, uint32_t, EXPR)
GEN_VFP_HARD_W(vfwadd, F64R(WF(a) + WF(b)))
GEN_VFP_HARD_W(vfwsub, F64R(WF(a) - WF(b)))
GEN_VFP_HARD_WW(vfwadd, F64R(WD(a) + WF(b)))
GEN_VFP_HARD_WW(vfwsub, F64R(WD(a) - WF(b)))
GEN_VFP_HARD_W(vfwmul, F64R(WF(a) * WF(b)))
GEN_VFP_HARD_W(vfwmacc, F64R(__builtin_fma(WF(a), WF(b), WD(c))))
GEN_VFP_HARD_W(vfwnmacc, F64R(__builtin_fma(-WF(a), WF(b), -WD(c))))
GEN_VFP_HARD_W(vfwmsac, F64R(__builtin_fma(WF(a), WF(b), -WD(c))))
GEN_VFP_HARD_W(vfwnmsac, F64R(__builtin_fma(-WF(a), WF(b), WD(c))))

GEN_VFP_HARD_EV(vfwcvt_f_f_v_w, false, uint64_t, uint32_t, F64R(WF(a)))
GEN_VFP_HARD_EV(vfwcvtbf16_f_f_v, false, uint32_t, uint16_t,
           hard_canonical_nan32(vfp_hard_bfloat16_to_float32(a)))
GEN_VFP_HARD_EV(vfwcvt_x_f_v_w, true, uint64_t, uint32_t,
           hard_float64_to_int(WF(a), 64))
GEN_VFP_HARD_EV(vfwcvt_xu_f_v_w, true, uint64_t, uint32_t,
           hard_float64_to_uint(WF(a), 64))
GEN_VFP_HARD_EV(vfwcvt_f_x_v_h, false, uint32_t, uint16_t,
           hard_float32_val((float)(int16_t)a))
GEN_VFP_HARD_EV(vfwcvt_f_xu_v_h, false, uint32_t, uint16_t,
           hard_float32_val((float)a))
GEN_VFP_HARD_EV(vfwcvt_f_x_v_w, false, uint64_t, uint32_t,
           hard_float64_val((double)(int32_t)a))
GEN_VFP_HARD_EV(vfwcvt_f_xu_v_w, false, uint64_t, uint32_t,
           hard_float64_val((double)a))
GEN_VFP_HARD_EV(vfncvt_f_f_w_w, true, uint32_t, uint64_t,
           hard_canonical_nan32((float)WD(a)))
GEN_VFP_HARD_EV(vfncvt_x_f_w_h, true, uint16_t, uint32_t,
           hard_float64_to_int(WF(a), 16))
GEN_VFP_HARD_EV(vfncvt_xu_f_w_h, true, uint16_t, uint32_t,
           hard_float64_to_uint(WF(a), 16))
GEN_VFP_HARD_EV(vfncvt_x_f_w_w, true, uint32_t, uint64_t,
           hard_float64_to_int(WD(a), 32))
GEN_VFP_HARD_EV(vfncvt_xu_f_w_w, true, uint32_t, uint64_t,
           hard_float64_to_uint(WD(a), 32))
GEN_VFP_HARD_EV(vfncvt_f_x_w_w, true, uint32_t, uint64_t,
           hard_float32_val((float)(int64_t)a))
GEN_VFP_HARD_EV(vfncvt_f_xu_w_w, true, uint32_t, uint64_t,
           hard_float32_val((float)a))

#endif
