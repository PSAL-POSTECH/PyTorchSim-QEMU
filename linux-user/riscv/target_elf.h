/*
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License version 2 as
 * published by the Free Software Foundation, or (at your option) any
 * later version. See the COPYING file in the top-level directory.
 */

#ifndef RISCV_TARGET_ELF_H
#define RISCV_TARGET_ELF_H
#include "target/riscv/pytorchsim_machine_config.h"

static inline const char *cpu_get_model(uint32_t eflags)
{
    const char *model = pytorchsim_derive_cpu_properties();

    return model ? model : "max";
}
#endif
