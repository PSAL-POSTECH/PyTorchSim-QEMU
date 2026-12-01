/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * Zvfp8 vector helpers, included at the end of vector_helper.c.
 */
#include "pytorchsim_fp8.h"

#define FP8_E5M2() extract64(env->vtype, 8, 1)

#define fp8_to_f16_op(a, s) pytorchsim_fp8_to_f16(a, FP8_E5M2(), s)
#define fp8_to_bf16_op(a, s) pytorchsim_fp8_to_bf16(a, FP8_E5M2(), s)

RVVCALL(OPFVV1, vfwcvt_f_f_v_b, WOP_UU_B, H2, H1, fp8_to_f16_op)
RVVCALL(OPFVV1, vfwcvtbf16_f_f_v_b, WOP_UU_B, H2, H1, fp8_to_bf16_op)
GEN_VEXT_V_ENV(vfwcvt_f_f_v_b, 2)
GEN_VEXT_V_ENV(vfwcvtbf16_f_f_v_b, 2)

#define f16_to_fp8_op(a, s) pytorchsim_f16_to_fp8(a, FP8_E5M2(), s)
#define bf16_to_fp8_op(a, s) \
    pytorchsim_bf16_to_fp8(a, FP8_E5M2(), false, s)
#define bf16_to_fp8_sat_op(a, s) \
    pytorchsim_bf16_to_fp8(a, FP8_E5M2(), true, s)
#define f32_to_fp8_op(a, s) pytorchsim_f32_to_fp8(a, FP8_E5M2(), false, s)
#define f32_to_fp8_sat_op(a, s) pytorchsim_f32_to_fp8(a, FP8_E5M2(), true, s)

#define QOP_UU_B uint8_t, uint32_t, uint32_t

RVVCALL(OPFVV1, vfncvt_f_f_w_b, NOP_UU_B, H1, H2, f16_to_fp8_op)
RVVCALL(OPFVV1, vfncvtbf16_f_f_w_b, NOP_UU_B, H1, H2, bf16_to_fp8_op)
RVVCALL(OPFVV1, vfncvtbf16_sat_f_f_w_b, NOP_UU_B, H1, H2, bf16_to_fp8_sat_op)
RVVCALL(OPFVV1, vfncvt_f_f_q_b, QOP_UU_B, H1, H4, f32_to_fp8_op)
RVVCALL(OPFVV1, vfncvt_sat_f_f_q_b, QOP_UU_B, H1, H4, f32_to_fp8_sat_op)
GEN_VEXT_V_ENV(vfncvt_f_f_w_b, 1)
GEN_VEXT_V_ENV(vfncvtbf16_f_f_w_b, 1)
GEN_VEXT_V_ENV(vfncvtbf16_sat_f_f_w_b, 1)
GEN_VEXT_V_ENV(vfncvt_f_f_q_b, 1)
GEN_VEXT_V_ENV(vfncvt_sat_f_f_q_b, 1)
