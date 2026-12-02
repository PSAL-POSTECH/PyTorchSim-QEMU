/* SPDX-License-Identifier: GPL-2.0-or-later */
/* The PyTorchSim machine file, parsed once into a MachineConfig. */
#ifndef RISCV_PYTORCHSIM_MACHINE_CONFIG_H
#define RISCV_PYTORCHSIM_MACHINE_CONFIG_H

#include <stdint.h>
#include <glib.h>

typedef struct MachineConfig {
    const char *path;
    uint64_t lanes, vlen_bits, spad_base, spad_kib, pad;
    char *isa;
    GHashTable *values;
} MachineConfig;

/* The file PYTORCHSIM_MACHINE_CONFIG names, parsed once; NULL when unset. */
const MachineConfig *pytorchsim_parse_machine_config(void);

/* The -cpu property string of the machine file, or NULL without one. */
const char *pytorchsim_derive_cpu_properties(void);

#endif
