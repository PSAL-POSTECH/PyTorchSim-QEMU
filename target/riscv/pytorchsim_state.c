/* SPDX-License-Identifier: GPL-2.0-or-later */
/* PyTorchSim machine on QEMU: the state behind lane-replicated RVV. */
#include "qemu/osdep.h"
#include "qemu/error-report.h"
#include "cpu.h"
#include "elf.h"
#include "pytorchsim_state.h"
#include "pytorchsim_machine_config.h"
#include "pytorchsim_coprocessor.h"

/* The ELF's compute-kernel range from its symbols; none without them. */
static void resolve_compute_kernel_symbols(const char *path, uint64_t bias,
                                           uint64_t *lo, uint64_t *hi)
{
    GMappedFile *f = g_mapped_file_new(path, false, NULL);
    const uint8_t *img;
    size_t size;
    bool have_lo = false, have_hi = false;

    if (!f) {
        return;
    }
    img = (const uint8_t *)g_mapped_file_get_contents(f);
    size = g_mapped_file_get_length(f);
    if (size >= sizeof(Elf64_Ehdr) && !memcmp(img, ELFMAG, SELFMAG) &&
        img[EI_CLASS] == ELFCLASS64 && img[EI_DATA] == ELFDATA2LSB) {
        const Elf64_Ehdr *eh = (const Elf64_Ehdr *)img;
        uint64_t shoff = eh->e_shoff, shnum = eh->e_shnum;

        if (eh->e_shentsize == sizeof(Elf64_Shdr) &&
            shoff <= size && shnum <= (size - shoff) / sizeof(Elf64_Shdr)) {
            const Elf64_Shdr *sh = (const Elf64_Shdr *)(img + shoff);

            for (uint64_t i = 0; i < shnum; i++) {
                const Elf64_Shdr *sym = &sh[i], *str;
                uint64_t n;

                if (sym->sh_type != SHT_SYMTAB || sym->sh_link >= shnum ||
                    sym->sh_offset > size ||
                    sym->sh_size > size - sym->sh_offset ||
                    sym->sh_entsize != sizeof(Elf64_Sym)) {
                    continue;
                }
                str = &sh[sym->sh_link];
                if (str->sh_offset > size ||
                    str->sh_size > size - str->sh_offset) {
                    continue;
                }
                n = sym->sh_size / sizeof(Elf64_Sym);
                for (uint64_t k = 0; k < n; k++) {
                    const Elf64_Sym *s =
                        (const Elf64_Sym *)(img + sym->sh_offset) + k;
                    const char *name;

                    if (s->st_name >= str->sh_size) {
                        continue;
                    }
                    name = (const char *)img + str->sh_offset + s->st_name;
                    if (strnlen(name, str->sh_size - s->st_name) ==
                        str->sh_size - s->st_name) {
                        continue;
                    }
                    if (!strcmp(name, "__start_pytorchsim_compute_kernel")) {
                        *lo = s->st_value + bias;
                        have_lo = true;
                    } else if (!strcmp(name,
                                       "__stop_pytorchsim_compute_kernel")) {
                        *hi = s->st_value + bias;
                        have_hi = true;
                    }
                }
            }
        }
    }
    g_mapped_file_unref(f);
    if (have_lo != have_hi) {
        error_report("%s defines only one of "
                     "__start_pytorchsim_compute_kernel and "
                     "__stop_pytorchsim_compute_kernel", path);
        exit(1);
    }
    if (have_lo && *hi < *lo) {
        error_report("%s: __stop_pytorchsim_compute_kernel is below "
                     "__start_pytorchsim_compute_kernel", path);
        exit(1);
    }
    if (!have_lo) {
        *lo = *hi = 0;
    }
}

/* PYTORCHSIM_FP_HARD: unset or 1 (on), 0 (off); 0 is said once on stderr. */
static bool parse_fp_hard_mode(void)
{
    static bool said;
    const char *s = getenv("PYTORCHSIM_FP_HARD");
    bool off = s && !strcmp(s, "0");

    if (s && strcmp(s, "1") && !off) {
        error_report("PYTORCHSIM_FP_HARD must be 0 or 1, not '%s'", s);
        exit(1);
    }

    if (off && !said) {
        said = true;
        fprintf(stderr, "pytorchsim: PYTORCHSIM_FP_HARD=0: compute-kernel FP "
                "runs on softfloat, with fflags\n");
    }
    return !off;
}

/* Fill env->pytorchsim from the machine file and the ELF's compute-kernel
 * symbols. */
void pytorchsim_initialize_state(CPUArchState *env, const char *elf_path,
                                 uint64_t bias)
{
    PyTorchSimState *t = &env->pytorchsim;
    const MachineConfig *m = pytorchsim_parse_machine_config();
    RISCVCPU *cpu = env_archcpu(env);

    memset(t, 0, sizeof(*t));
    t->vlenb = cpu->cfg.vlenb;
    t->model_path = getenv("PYTORCHSIM_EXTLIB");
    t->base_path = getenv("PYTORCHSIM_BASE_PATH");
    if (!t->base_path || !*t->base_path) {
        t->base_path = g_get_current_dir();
    }
    resolve_compute_kernel_symbols(elf_path, bias, &t->compute_kernel_addr_lo,
                                   &t->compute_kernel_addr_hi);
    t->fp_hard = parse_fp_hard_mode();

    t->lanes = 1;
    if (m) {
        if (cpu->cfg.vlenb * 8 != m->vlen_bits) {
            error_report("machine file %s: vpu_vector_length_bits %" PRIu64
                         " is not the CPU's vlen %u", m->path, m->vlen_bits,
                         cpu->cfg.vlenb * 8);
            exit(1);
        }
        t->lanes = m->lanes;
        t->spad_base = m->spad_base;
        t->spad_lane_bytes = m->spad_kib * 1024;
        t->spad_lane_step = t->spad_lane_bytes + m->pad;
        if (t->lanes > 1 && t->spad_lane_bytes == 0) {
            error_report("machine file %s: vpu_num_lanes > 1 needs "
                         "vpu_spad_size_kb_per_lane", m->path);
            exit(1);
        }
    }

    t->lane_stride = (uint64_t)RV_VREGS * t->vlenb + PYTORCHSIM_LANE_PAD;
    if (t->lanes > 1) {
        t->lane_vreg = g_malloc0((t->lanes - 1) * t->lane_stride);
    }
    pytorchsim_initialize_coprocessor(env);
}
