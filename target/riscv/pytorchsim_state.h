/* SPDX-License-Identifier: GPL-2.0-or-later */
/* PyTorchSim machine on QEMU: the per-hart lane and Coprocessor state. */
#ifndef RISCV_PYTORCHSIM_STATE_H
#define RISCV_PYTORCHSIM_STATE_H

#include <stdint.h>
#include <stdbool.h>

struct cp_descriptor;

typedef struct PyTorchSimState {
    uint32_t lanes;
    uint32_t vlenb;
    uint64_t compute_kernel_addr_lo;
    uint64_t compute_kernel_addr_hi;
    uint64_t spad_base;
    uint64_t spad_lane_bytes;
    uint64_t spad_lane_step;
    uint8_t *lane_vreg;
    uint64_t lane_stride;
    const struct cp_descriptor *descriptor;
    void *instance;
    const char *model_path;
    const char *base_path;
    bool fp_hard;
} PyTorchSimState;

#define PYTORCHSIM_LANE_PAD 64

#define PYTORCHSIM_NO_LANE_OFFSET_BELOW 0x01000000ull
#define PYTORCHSIM_EXIT_INVALID_SPAD 200
#define PYTORCHSIM_EXIT_FFLAGS 202

/*
 * Whether pc is in the compute-kernel range
 * [compute_kernel_addr_lo, compute_kernel_addr_hi).
 */
static inline bool pytorchsim_is_compute_kernel_pc(const PyTorchSimState *t,
                                                   uint64_t pc)
{
    return t->lanes >= 1 && pc >= t->compute_kernel_addr_lo &&
           pc < t->compute_kernel_addr_hi;
}

struct CPUArchState;

/* Fill env->pytorchsim from the machine file and the ELF's compute-kernel
 * symbols. */
void pytorchsim_initialize_state(struct CPUArchState *env,
                                 const char *elf_path, uint64_t bias);

#endif
