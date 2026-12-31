/* SPDX-License-Identifier: GPL-2.0-or-later */
/* The Coprocessor model's adapter, ported from Spike. */
#include "qemu/osdep.h"
#include <dlfcn.h>
#include "cpu.h"
#include "accel/tcg/cpu-ldst.h"
#include "accel/tcg/getpc.h"
#include "exec/page-protection.h"
#include "user/guest-host.h"
#ifdef CONFIG_USER_ONLY
#include "user/page-protection.h"
#endif
#include "exec/helper-proto.h"
#include "exec/target_page.h"
#include "coprocessor.h"
#include "internals.h"
#include "vector_internals.h"
#include "pytorchsim_state.h"
#include "pytorchsim_machine_config.h"
#include "pytorchsim_coprocessor.h"

#define OPCODE_MASK     0x7f
#define OPCODE_CUSTOM_1 0x2b
#define OPCODE_CUSTOM_2 0x5b

/* Spike:21 "coprocessor: ..." and exit(1). */
static void G_GNUC_NORETURN G_GNUC_PRINTF(1, 2)
report_model_error(const char *fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    fprintf(stderr, "coprocessor: ");
    vfprintf(stderr, fmt, args);
    fprintf(stderr, "\n");
    va_end(args);
    exit(1);
}

static const cp_descriptor *loaded_descriptor;

bool pytorchsim_is_coprocessor_enabled(void)
{
    const char *s = getenv("PYTORCHSIM_EXTLIB");
    return s && *s;
}

/* Spike:33 load_model(): the same checks on the descriptor, in the same order. */
static const cp_descriptor *load_descriptor_library(const char *path)
{
    void *lib_handle = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    if (!lib_handle) {
        report_model_error("cannot load %s: %s", path, dlerror());
    }
    void *symbol = dlsym(lib_handle, "cp_get_descriptor");
    if (!symbol) {
        report_model_error("%s does not export cp_get_descriptor()", path);
    }
    const char *lib = path;
    const cp_descriptor *m = ((const cp_descriptor *(*)(void))symbol)();
    if (!m) {
        report_model_error("%s: cp_get_descriptor() returned no descriptor", lib);
    }
    if (m->abi_version != CP_ABI_VERSION) {
        report_model_error("%s has ABI %u, QEMU has %u", lib, m->abi_version,
               CP_ABI_VERSION);
    }
    if (!m->name) {
        report_model_error("%s: the descriptor has no name", lib);
    }
    if (!m->create || !m->destroy || !m->execute) {
        report_model_error("%s: %s: create, destroy or execute is NULL", lib,
                           m->name);
    }
    if (m->num_encodings && !m->encodings) {
        report_model_error("%s: %s: the descriptor counts %zu encodings and has "
                           "none", lib, m->name, m->num_encodings);
    }
    for (size_t i = 0; i < m->num_encodings; i++) {
        const cp_encoding *e = &m->encodings[i];
        if (!e->name) {
            report_model_error("%s: %s: encoding %zu has no name", lib,
                               m->name, i);
        }
        const uint32_t opcode = e->match & OPCODE_MASK;
        if ((e->mask & OPCODE_MASK) != OPCODE_MASK ||
            (opcode != OPCODE_CUSTOM_1 && opcode != OPCODE_CUSTOM_2)) {
            report_model_error("%s: %s: encoding %s (match 0x%08x mask "
                               "0x%08x) is not in custom-1 or custom-2", lib,
                               m->name, e->name, e->match, e->mask);
        }
    }
    return m;
}

typedef struct ConfigLookup {
    const MachineConfig *machine;
    const char *base_path;
} ConfigLookup;

/* The machine file's value of key; run_base_path is the simulator's. */
static const char *lookup_config_value(void *ctx, const char *key)
{
    const ConfigLookup *lookup = ctx;

    if (!strcmp(key, "run_base_path")) {
        return lookup->base_path;
    }
    return lookup->machine ? g_hash_table_lookup(lookup->machine->values, key)
                           : NULL;
}

void pytorchsim_initialize_coprocessor(CPURISCVState *env)
{
    PyTorchSimState *t = &env->pytorchsim;

    if (!t->model_path || !*t->model_path) {
        return;
    }
    loaded_descriptor = t->descriptor = load_descriptor_library(t->model_path);
    setvbuf(stdout, NULL, _IOLBF, 0);

    ConfigLookup lookup = { pytorchsim_parse_machine_config(), t->base_path };
    cp_params params = { &lookup, lookup_config_value };
    char error[256] = "";
    t->instance = loaded_descriptor->create(&params, error, sizeof(error));
    if (!t->instance) {
        report_model_error("%s: %s", loaded_descriptor->name, error);
    }
}

bool pytorchsim_is_coprocessor_instruction(uint32_t insn)
{
    return loaded_descriptor && cp_decode(loaded_descriptor, insn);
}

typedef struct CopContext {
    CPURISCVState *env;
    uintptr_t ra;
    vaddr rd_lo, rd_hi, wr_lo, wr_hi;
    /* The registers the model's 5-bit numbers name, read and written */
    uint8_t read_reg[32], write_reg[32];
} CopContext;

/* A register a model asks for that does not exist is the model's bug. */
static void validate_register_index(const char *what, uint32_t index,
                                    uint32_t count)
{
    if (index >= count) {
        report_model_error("%s: asked for %s %u of %u", loaded_descriptor->name,
                           what, index, count);
    }
}

static uint32_t host_num_lanes(void *c)
{
    return ((CopContext *)c)->env->pytorchsim.lanes;
}

static uint32_t host_vlen_bits(void *c)
{
    return ((CopContext *)c)->env->pytorchsim.vlenb * 8;
}

static void *host_vreg(void *c, uint32_t lane, uint32_t reg, int will_write)
{
    CPURISCVState *env = ((CopContext *)c)->env;
    validate_register_index("lane", lane, env->pytorchsim.lanes);
    validate_register_index("vector register", reg, 32);
    reg = will_write ? ((CopContext *)c)->write_reg[reg]
                     : ((CopContext *)c)->read_reg[reg];
    return vext_lane_ptr(env, (uint8_t *)env->vreg +
                              (size_t)reg * env->pytorchsim.vlenb, lane);
}

static uint64_t host_read_xreg(void *c, uint32_t reg)
{
    validate_register_index("x register", reg, 32);
    return ((CopContext *)c)->env->gpr[reg];
}

static void host_write_xreg(void *c, uint32_t reg, uint64_t value)
{
    validate_register_index("x register", reg, 32);
    if (reg) {
        ((CopContext *)c)->env->gpr[reg] = value;
    }
}

static uint64_t host_read_freg(void *c, uint32_t reg)
{
    validate_register_index("f register", reg, 32);
    return ((CopContext *)c)->env->fpr[reg];
}

/* A CSR as the hart holds it; a missing one ends the run. */
static uint64_t host_read_csr(void *c, uint32_t csr)
{
    CPURISCVState *env = ((CopContext *)c)->env;
    target_ulong v = 0;
    if (csr > 0xfff || riscv_csrr(env, csr, &v) != RISCV_EXCP_NONE) {
        report_model_error("%s: asked for CSR 0x%x, which this hart does not "
                           "have", loaded_descriptor->name, csr);
    }
    return v;
}

#ifdef CONFIG_USER_ONLY
static const vaddr pytorchsim_page_windows[] = { 64u << 20, 1u << 20 };

/* Whether [addr, addr + bytes) lies in pages with `flags`. */
static bool probe_host_pages(vaddr addr, size_t bytes, int flags,
                             vaddr *lo, vaddr *hi)
{
    vaddr last = addr + bytes - 1, plo, phi;
    if (last < addr) {
        return false;
    }
    if (addr >= *lo && last < *hi) {
        return true;
    }
    for (int i = 0; i < ARRAY_SIZE(pytorchsim_page_windows); i++) {
        plo = addr & ~(pytorchsim_page_windows[i] - 1);
        phi = plo + pytorchsim_page_windows[i];
        if (last < phi && page_check_range(plo, phi - plo, flags)) {
            *lo = plo;
            *hi = phi;
            return true;
        }
    }
    plo = addr & TARGET_PAGE_MASK;
    phi = (last | ~TARGET_PAGE_MASK) + 1;
    if (!page_check_range(plo, phi - plo, flags)) {
        return false;
    }
    *lo = plo;
    *hi = phi;
    return true;
}
#endif

/* Guest memory as the hart sees it; unmapped bytes fault as a guest access. */
static void host_read_mem(void *c, uint64_t addr, void *dst, size_t bytes)
{
    CopContext *h = c;
    if (!bytes) {
        return;
    }
#ifdef CONFIG_USER_ONLY
    if (probe_host_pages(addr, bytes, PAGE_READ, &h->rd_lo, &h->rd_hi)) {
        memcpy(dst, g2h_untagged(addr), bytes);
        return;
    }
#endif
    for (size_t i = 0; i < bytes; i++) {
        ((uint8_t *)dst)[i] = cpu_ldub_data_ra(h->env, addr + i, h->ra);
    }
}

static void host_write_mem(void *c, uint64_t addr, const void *src,
                           size_t bytes)
{
    CopContext *h = c;
    if (!bytes) {
        return;
    }
#ifdef CONFIG_USER_ONLY
    if (probe_host_pages(addr, bytes, PAGE_WRITE, &h->wr_lo, &h->wr_hi)) {
        memcpy(g2h_untagged(addr), src, bytes);
        return;
    }
#endif
    for (size_t i = 0; i < bytes; i++) {
        cpu_stb_data_ra(h->env, addr + i, ((const uint8_t *)src)[i], h->ra);
    }
}

/*
 * The model knows 5-bit register numbers. One it reads whose number another
 * operand has, with other bits 7-5, goes to it under a number none has.
 */
static uint32_t name_registers(CopContext *h, uint32_t bits, uint32_t wide)
{
    static const int field[3] = { 7, 20, 15 };      /* vd, vs2, vs1 */
    static const int high[3] = { 7, 13, 10 };       /* bits 7-5, in wide */
    uint32_t shape = extract32(bits, 28, 4), taken = 0;
    const bool read[3] = { shape == 0xa || shape == 0xf, shape != 0,
                           extract32(bits, 12, 3) == 0 };
    uint32_t number[3];

    for (int i = 0; i < 32; i++) {
        h->read_reg[i] = h->write_reg[i] = i;
    }
    if (!wide) {
        return bits;
    }
    for (int i = 0; i < 3; i++) {
        number[i] = extract32(bits, field[i], 5);
        taken |= read[i] ? 1u << number[i] : 0;
    }
    h->write_reg[number[0]] = number[0] | extract32(wide, 7, 3) << 5;
    for (int i = 0, named = 0; i < 3; i++) {
        uint32_t reg = number[i] | extract32(wide, high[i], 3) << 5;
        uint32_t name = number[i];

        if (!read[i]) {
            continue;
        }
        if ((named >> name & 1) && h->read_reg[name] != reg) {
            name = ctz32(~taken);
            taken |= 1u << name;
            bits = deposit32(bits, field[i], 5, name);
        }
        named |= 1u << name;
        h->read_reg[name] = reg;
    }
    return bits;
}

/* Spike:150 dispatch(): hand the instruction to the model, then vstart = 0.
   reexecute is 0: under linux-user a faulting access leaves by siglongjmp
   and the instruction does not run again. */
void helper_pytorchsim_coprocessor(CPURISCVState *env, uint32_t bits,
                                   uint32_t wide)
{
    CopContext h = { env, GETPC(), 0, 0, 0, 0 };
    cp_exec_context context = {
        &h, 0, host_num_lanes, host_vlen_bits, host_vreg, host_read_xreg,
        host_write_xreg, host_read_freg, host_read_csr, host_read_mem,
        host_write_mem,
    };
    int vlmul = env->vtype & 0x7;
    bits = name_registers(&h, bits, wide);
    cp_insn decoded = {
        bits, (uint32_t)env->vl,
        8u << FIELD_EX64(env->vtype, VTYPE, VSEW),
        vlmul >= 4 ? vlmul - 8 : vlmul,
    };

    loaded_descriptor->execute(env->pytorchsim.instance, &context, &decoded);

    env->vstart = 0;
}
