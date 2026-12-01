/* SPDX-License-Identifier: GPL-2.0-or-later */
/* PyTorchSim machine on QEMU: the per-hart lane and Coprocessor state. */
#ifndef RISCV_PYTORCHSIM_STATE_H
#define RISCV_PYTORCHSIM_STATE_H

#include <stdint.h>
#include <stdbool.h>


typedef struct PyTorchSimState {
    uint32_t lanes;
    uint64_t compute_kernel_addr_lo;
    uint64_t compute_kernel_addr_hi;
    uint64_t spad_base;
    uint64_t spad_lane_bytes;
    uint64_t spad_lane_step;
    const char *model_path;
    const char *base_path;
} PyTorchSimState;




struct CPUArchState;

/* Fill env->pytorchsim from the machine file and the ELF's compute-kernel
 * symbols. */
void pytorchsim_initialize_state(struct CPUArchState *env,
                                 const char *elf_path, uint64_t bias);

#endif
