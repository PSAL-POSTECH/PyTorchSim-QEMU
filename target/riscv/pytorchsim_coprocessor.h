/* SPDX-License-Identifier: GPL-2.0-or-later */
/* The Coprocessor model's adapter: custom-1 and custom-2 run through it. */
#ifndef RISCV_PYTORCHSIM_COPROCESSOR_H
#define RISCV_PYTORCHSIM_COPROCESSOR_H

#include <stdint.h>
#include <stdbool.h>

struct CPUArchState;

bool pytorchsim_is_coprocessor_enabled(void);

/* Load and check the model and create its instance; no-op without a model. */
void pytorchsim_initialize_coprocessor(struct CPUArchState *env);

bool pytorchsim_is_coprocessor_instruction(uint32_t insn);

#endif
