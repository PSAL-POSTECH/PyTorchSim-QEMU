/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * Zvfp8: SEW=8 fp8 (E4M3/E5M2) conversions; see pytorchsim_fp8.c.
 */
#ifndef TARGET_RISCV_PYTORCHSIM_FP8_H
#define TARGET_RISCV_PYTORCHSIM_FP8_H

#include "fpu/softfloat.h"

uint8_t pytorchsim_f32_to_fp8(uint32_t a, bool e5m2, bool sat, float_status *s);
uint16_t pytorchsim_fp8_to_f16(uint8_t a, bool e5m2, float_status *s);
uint16_t pytorchsim_fp8_to_bf16(uint8_t a, bool e5m2, float_status *s);
uint8_t pytorchsim_f16_to_fp8(uint16_t a, bool e5m2, float_status *s);
uint8_t pytorchsim_bf16_to_fp8(uint16_t a, bool e5m2, bool sat,
                               float_status *s);

#endif
