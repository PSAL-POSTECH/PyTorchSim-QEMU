/*
 * RISC-V Vector Extension Internals
 *
 * Copyright (c) 2020 T-Head Semiconductor Co., Ltd. All rights reserved.
 *
 * This program is free software; you can redistribute it and/or modify it
 * under the terms and conditions of the GNU General Public License,
 * version 2 or later, as published by the Free Software Foundation.
 *
 * This program is distributed in the hope it will be useful, but WITHOUT
 * ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
 * FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License for
 * more details.
 *
 * You should have received a copy of the GNU General Public License along with
 * this program.  If not, see <http://www.gnu.org/licenses/>.
 */

#ifndef TARGET_RISCV_VECTOR_INTERNALS_H
#define TARGET_RISCV_VECTOR_INTERNALS_H

#include "qemu/bitops.h"
#include "hw/registerfields.h"
#include "cpu.h"
#include "tcg/tcg-gvec-desc.h"
#include "internals.h"

#define VSTART_CHECK_EARLY_EXIT(env, vl) do { \
    if (env->vstart >= vl) {                  \
        env->vstart = 0;                      \
        return;                               \
    }                                         \
} while (0)

static inline uint32_t vext_nf(uint32_t desc)
{
    return FIELD_EX32(simd_data(desc), VDATA, NF);
}

/*
 * Note that vector data is stored in host-endian 64-bit chunks,
 * so addressing units smaller than that needs a host-endian fixup.
 */
#if HOST_BIG_ENDIAN
#define H1(x)   ((x) ^ 7)
#define H1_2(x) ((x) ^ 6)
#define H1_4(x) ((x) ^ 4)
#define H2(x)   ((x) ^ 3)
#define H4(x)   ((x) ^ 1)
#define H8(x)   ((x))
#else
#define H1(x)   (x)
#define H1_2(x) (x)
#define H1_4(x) (x)
#define H2(x)   (x)
#define H4(x)   (x)
#define H8(x)   (x)
#endif

/*
 * Encode LMUL to lmul as following:
 *     LMUL    vlmul    lmul
 *      1       000       0
 *      2       001       1
 *      4       010       2
 *      8       011       3
 *      -       100       -
 *     1/8      101      -3
 *     1/4      110      -2
 *     1/2      111      -1
 */
static inline int32_t vext_lmul(uint32_t desc)
{
    return sextract32(FIELD_EX32(simd_data(desc), VDATA, LMUL), 0, 3);
}

/* In a compute kernel (pytorchsim_state.h): the helper runs once per lane. */
static inline uint32_t vext_lanes(uint32_t desc)
{
    return FIELD_EX32(simd_data(desc), VDATA, ALL_LANES);
}

static inline uint32_t vext_vm(uint32_t desc)
{
    return FIELD_EX32(simd_data(desc), VDATA, VM);
}

static inline uint32_t vext_vma(uint32_t desc)
{
    return FIELD_EX32(simd_data(desc), VDATA, VMA);
}

static inline uint32_t vext_vta(uint32_t desc)
{
    return FIELD_EX32(simd_data(desc), VDATA, VTA);
}

static inline uint32_t vext_vta_all_1s(uint32_t desc)
{
    return FIELD_EX32(simd_data(desc), VDATA, VTA_ALL_1S);
}

/*
 * In a compute kernel (pytorchsim_state.h): an instruction runs on lanes
 * 0..lanes-1.
 */
static inline uint32_t vext_nlanes(CPURISCVState *env, uint32_t desc)
{
#ifdef VEXT_ONE_LANE
    return 1;
#else
    return vext_lanes(desc) ? env->pytorchsim.lanes : 1;
#endif
}

/*
 * env as an opaque value, so each lane loop loads its lane data afresh.
 */
static inline CPURISCVState *vext_opaque_env(CPURISCVState *env)
{
    asm volatile("" : "+r"(env));
    return env;
}

/* Bytes from lane 0's register file to lane 1's. */
static inline uintptr_t vext_lane_first_step(CPURISCVState *env)
{
    return (uintptr_t)env->pytorchsim.lane_vreg - (uintptr_t)env->vreg;
}

/*
 * Lane l's copy of lane 0's register pointer p.
 */
static inline void *vext_lane_ptr(CPURISCVState *env, void *p, uint32_t l)
{
    return l ? (uint8_t *)p + vext_lane_first_step(env) +
               (uintptr_t)(l - 1) * env->pytorchsim.lane_stride
             : p;
}

#define VEXT_MOVE_(s, p)        ((p) = (void *)((uintptr_t)(p) + (s)))
#define VEXT_MOVE1(s, a)        VEXT_MOVE_(s, a)
#define VEXT_MOVE2(s, a, b)     VEXT_MOVE1(s, a), VEXT_MOVE_(s, b)
#define VEXT_MOVE3(s, a, b, c)  VEXT_MOVE2(s, a, b), VEXT_MOVE_(s, c)
#define VEXT_MOVE4(s, a, b, c, d) VEXT_MOVE3(s, a, b, c), VEXT_MOVE_(s, d)
#define VEXT_NARGS_(a, b, c, d, n, ...) n
#define VEXT_MOVE(s, ...)                                                     \
    glue(VEXT_MOVE, VEXT_NARGS_(__VA_ARGS__, 4, 3, 2, 1, 0))(s, __VA_ARGS__)

#define VEXT_VSTART_BACK(env, v)                                              \
    ((env)->vstart != (v) ? (void)((env)->vstart = (v)) : (void)0)
#define VEXT_LANES_(l, env, desc, VS, ...)                                   \
    for (uintptr_t l##_step_ = vext_lane_first_step(vext_opaque_env(env)),    \
                   l##_s_ = vext_opaque_env(env)->pytorchsim.lane_stride,     \
                   l##_n_ = vext_nlanes(vext_opaque_env(env), desc),          \
                   l##_vstart_ = (env)->vstart, l = 0;                        \
         l < l##_n_;                                                          \
         l++, (void)(VEXT_MOVE(l##_step_, __VA_ARGS__)), l##_step_ = l##_s_,  \
         VS ? VEXT_VSTART_BACK(env, l##_vstart_) : (void)l##_vstart_)
#define VEXT_FOR_LANES(l, env, desc, ...)                                     \
    VEXT_LANES_(l, env, desc, 1, __VA_ARGS__)
#define VEXT_FOR_LANES_NOVS(l, env, desc, ...)                                \
    VEXT_LANES_(l, env, desc, 0, __VA_ARGS__)

/*
 * Earlier designs (pre-0.9) had a varying number of bits
 * per mask value (MLEN). In the 0.9 design, MLEN=1.
 * (Section 4.5)
 */
static inline int vext_elem_mask(void *v0, int index)
{
    int idx = index / 64;
    int pos = index  % 64;
    return (((uint64_t *)v0)[idx] >> pos) & 1;
}

/*
 * Get number of total elements, including prestart, body and tail elements.
 * Note that when LMUL < 1, the tail includes the elements past VLMAX that
 * are held in the same vector register.
 */
static inline uint32_t vext_get_total_elems(CPURISCVState *env, uint32_t desc,
                                            uint32_t esz)
{
    uint32_t vlenb = simd_maxsz(desc);
    uint32_t sew = 1 << FIELD_EX64(env->vtype, VTYPE, VSEW);
    int8_t emul = ctzl(esz) - ctzl(sew) + vext_lmul(desc) < 0 ? 0 :
                  ctzl(esz) - ctzl(sew) + vext_lmul(desc);
    return (vlenb << emul) / esz;
}

/* set agnostic elements to 1s */
void vext_set_elems_1s(void *base, uint32_t is_agnostic, uint32_t cnt,
                       uint32_t tot);

/* expand macro args before macro */
#define RVVCALL(macro, ...)  macro(__VA_ARGS__)

/* (TD, T2, TX2) */
#define OP_UU_B uint8_t, uint8_t, uint8_t
#define OP_UU_H uint16_t, uint16_t, uint16_t
#define OP_UU_W uint32_t, uint32_t, uint32_t
#define OP_UU_D uint64_t, uint64_t, uint64_t

/* (TD, T1, T2, TX1, TX2) */
#define OP_UUU_B uint8_t, uint8_t, uint8_t, uint8_t, uint8_t
#define OP_UUU_H uint16_t, uint16_t, uint16_t, uint16_t, uint16_t
#define OP_UUU_W uint32_t, uint32_t, uint32_t, uint32_t, uint32_t
#define OP_UUU_D uint64_t, uint64_t, uint64_t, uint64_t, uint64_t

#define OPIVV1(NAME, TD, T2, TX2, HD, HS2, OP)         \
static void do_##NAME(void *vd, void *vs2, int i)      \
{                                                      \
    TX2 s2 = *((T2 *)vs2 + HS2(i));                    \
    *((TD *)vd + HD(i)) = OP(s2);                      \
}

#define GEN_VEXT_V(NAME, ESZ)                          \
void HELPER(NAME)(void *vd, void *v0, void *vs2,       \
                  CPURISCVState *env, uint32_t desc)   \
{                                                      \
    uint32_t vm = vext_vm(desc);                       \
    uint32_t vl = env->vl;                             \
    uint32_t total_elems =                             \
        vext_get_total_elems(env, desc, ESZ);          \
    uint32_t vta = vext_vta(desc);                     \
    uint32_t vma = vext_vma(desc);                     \
    uint32_t i;                                        \
                                                       \
    VSTART_CHECK_EARLY_EXIT(env, vl);                  \
                                                       \
    VEXT_FOR_LANES(l, env, desc, vd, v0, vs2) {        \
        for (i = env->vstart; i < vl; i++) {           \
            if (!vm && !vext_elem_mask(v0, i)) {       \
                /* set masked-off elements to 1s */    \
                vext_set_elems_1s(vd, vma, i * ESZ,    \
                                  (i + 1) * ESZ);      \
                continue;                              \
            }                                          \
            do_##NAME(vd, vs2, i);                     \
        }                                              \
        /* set tail elements to 1s */                  \
        vext_set_elems_1s(vd, vta, vl * ESZ,           \
                          total_elems * ESZ);          \
    }                                                  \
    env->vstart = 0;                                   \
}

/* operation of two vector elements */
typedef void opivv2_fn(void *vd, void *vs1, void *vs2, int i);

#define OPIVV2(NAME, TD, T1, T2, TX1, TX2, HD, HS1, HS2, OP)    \
static void do_##NAME(void *vd, void *vs1, void *vs2, int i)    \
{                                                               \
    TX1 s1 = *((T1 *)vs1 + HS1(i));                             \
    TX2 s2 = *((T2 *)vs2 + HS2(i));                             \
    *((TD *)vd + HD(i)) = OP(s2, s1);                           \
}

#define PYTORCHSIM_ROW_BYTES 32
typedef void opivv_row_fn(void *vd, void *vs1, void *vs2, uint32_t n);
typedef void opivx_row_fn(void *vd, target_long s1, void *vs2, uint32_t n);

/*
 * Inline, so that fn and row are inlined too.
 */
static inline QEMU_ALWAYS_INLINE void
do_vext_vv_row(void *vd, void *v0, void *vs1, void *vs2,
               CPURISCVState *env, uint32_t desc,
               opivv2_fn *fn, opivv_row_fn *row, uint32_t esz)
{
    uint32_t vm = vext_vm(desc);
    uint32_t vl = env->vl;
    uint32_t total_elems = vext_get_total_elems(env, desc, esz);
    uint32_t vta = vext_vta(desc);
    uint32_t vma = vext_vma(desc);
    uint32_t i;

    VSTART_CHECK_EARLY_EXIT(env, vl);

    if (row && !HOST_BIG_ENDIAN && vm && !vta && env->vstart == 0 &&
        vl * esz == PYTORCHSIM_ROW_BYTES) {
        VEXT_FOR_LANES_NOVS(l, env, desc, vd, vs1, vs2) {
            row(vd, vs1, vs2, PYTORCHSIM_ROW_BYTES);
        }
    } else if (row && !HOST_BIG_ENDIAN && vm && !vta && env->vstart == 0) {
        VEXT_FOR_LANES_NOVS(l, env, desc, vd, vs1, vs2) {
            row(vd, vs1, vs2, vl * esz);
        }
    } else if (vm) {
        VEXT_FOR_LANES(l, env, desc, vd, vs1, vs2) {
            for (i = env->vstart; i < vl; i++) {
                fn(vd, vs1, vs2, i);
            }
            /* set tail elements to 1s */
            vext_set_elems_1s(vd, vta, vl * esz, total_elems * esz);
        }
    } else {
        VEXT_FOR_LANES(l, env, desc, vd, v0, vs1, vs2) {
            for (i = env->vstart; i < vl; i++) {
                if (!vext_elem_mask(v0, i)) {
                    /* set masked-off elements to 1s */
                    vext_set_elems_1s(vd, vma, i * esz, (i + 1) * esz);
                    continue;
                }
                fn(vd, vs1, vs2, i);
            }
            /* set tail elements to 1s */
            vext_set_elems_1s(vd, vta, vl * esz, total_elems * esz);
        }
    }
    env->vstart = 0;
}

void do_vext_vv(void *vd, void *v0, void *vs1, void *vs2,
                CPURISCVState *env, uint32_t desc,
                opivv2_fn *fn, uint32_t esz);

/* generate the helpers for OPIVV */
#define GEN_VEXT_VV(NAME, ESZ)                            \
void HELPER(NAME)(void *vd, void *v0, void *vs1,          \
                  void *vs2, CPURISCVState *env,          \
                  uint32_t desc)                          \
{                                                         \
    do_vext_vv(vd, v0, vs1, vs2, env, desc,               \
               do_##NAME, ESZ);                           \
}

typedef void opivx2_fn(void *vd, target_long s1, void *vs2, int i);

/*
 * (T1)s1 gives the real operator type.
 * (TX1)(T1)s1 expands the operator type of widen or narrow operations.
 */
#define OPIVX2(NAME, TD, T1, T2, TX1, TX2, HD, HS2, OP)             \
static void do_##NAME(void *vd, target_long s1, void *vs2, int i)   \
{                                                                   \
    TX2 s2 = *((T2 *)vs2 + HS2(i));                                 \
    *((TD *)vd + HD(i)) = OP(s2, (TX1)(T1)s1);                      \
}

/* Inline for the reason do_vext_vv_row is. */
static inline QEMU_ALWAYS_INLINE void
do_vext_vx_row(void *vd, void *v0, target_long s1, void *vs2,
               CPURISCVState *env, uint32_t desc,
               opivx2_fn fn, opivx_row_fn *row, uint32_t esz)
{
    uint32_t vm = vext_vm(desc);
    uint32_t vl = env->vl;
    uint32_t total_elems = vext_get_total_elems(env, desc, esz);
    uint32_t vta = vext_vta(desc);
    uint32_t vma = vext_vma(desc);
    uint32_t i;

    VSTART_CHECK_EARLY_EXIT(env, vl);

    if (row && !HOST_BIG_ENDIAN && vm && !vta && env->vstart == 0 &&
        vl * esz == PYTORCHSIM_ROW_BYTES) {
        VEXT_FOR_LANES_NOVS(l, env, desc, vd, vs2) {
            row(vd, s1, vs2, PYTORCHSIM_ROW_BYTES);
        }
    } else if (row && !HOST_BIG_ENDIAN && vm && !vta && env->vstart == 0) {
        VEXT_FOR_LANES_NOVS(l, env, desc, vd, vs2) {
            row(vd, s1, vs2, vl * esz);
        }
    } else if (vm) {
        VEXT_FOR_LANES(l, env, desc, vd, vs2) {
            for (i = env->vstart; i < vl; i++) {
                fn(vd, s1, vs2, i);
            }
            /* set tail elements to 1s */
            vext_set_elems_1s(vd, vta, vl * esz, total_elems * esz);
        }
    } else {
        VEXT_FOR_LANES(l, env, desc, vd, v0, vs2) {
            for (i = env->vstart; i < vl; i++) {
                if (!vext_elem_mask(v0, i)) {
                    /* set masked-off elements to 1s */
                    vext_set_elems_1s(vd, vma, i * esz, (i + 1) * esz);
                    continue;
                }
                fn(vd, s1, vs2, i);
            }
            /* set tail elements to 1s */
            vext_set_elems_1s(vd, vta, vl * esz, total_elems * esz);
        }
    }
    env->vstart = 0;
}

void do_vext_vx(void *vd, void *v0, target_long s1, void *vs2,
                CPURISCVState *env, uint32_t desc,
                opivx2_fn fn, uint32_t esz);

/* generate the helpers for OPIVX */
#define GEN_VEXT_VX(NAME, ESZ)                            \
void HELPER(NAME)(void *vd, void *v0, target_ulong s1,    \
                  void *vs2, CPURISCVState *env,          \
                  uint32_t desc)                          \
{                                                         \
    do_vext_vx(vd, v0, s1, vs2, env, desc,                \
               do_##NAME, ESZ);                           \
}

/* Three of the widening shortening macros: */
/* (TD, T1, T2, TX1, TX2) */
#define WOP_UUU_B uint16_t, uint8_t, uint8_t, uint16_t, uint16_t
#define WOP_UUU_H uint32_t, uint16_t, uint16_t, uint32_t, uint32_t
#define WOP_UUU_W uint64_t, uint32_t, uint32_t, uint64_t, uint64_t

#endif /* TARGET_RISCV_VECTOR_INTERNALS_H */
