/* SPDX-License-Identifier: GPL-2.0-or-later */
/* The PyTorchSim machine file: parsed once, the CPU properties derived. */
#include "qemu/osdep.h"
#include "qemu/cutils.h"
#include "qemu/error-report.h"
#include "cpu.h"
#include "exec/target_page.h"
#include "pytorchsim_machine_config.h"

static const char *const required_keys[] = {
    "vpu_num_lanes", "vpu_spad_size_kb_per_lane", "vpu_spad_base_vaddr",
    "vpu_vector_length_bits", "isa",
};

static G_GNUC_NORETURN G_GNUC_PRINTF(2, 3)
void report_config_error(const MachineConfig *m, const char *fmt, ...)
{
    va_list args;
    char *what;

    va_start(args, fmt);
    what = g_strdup_vprintf(fmt, args);
    va_end(args);
    error_report("machine file %s: %s", m->path, what);
    exit(1);
}

/* A mapping member's value: a scalar as written, else the file is refused. */
static void add_member(GHashTable *values, const char *path, const char *key,
                       const char *name, char *val)
{
    size_t vn;

    val = g_strstrip(val);
    vn = strlen(val);
    if (*val == '[' || *val == '{' || *val == '|' || *val == '>' ||
        *val == '&' || *val == '*') {
        fprintf(stderr, "--machine-config=%s: %s.%s is not a scalar: a "
                "mapping holds scalars one level deep\n", path, key, name);
        exit(1);
    }
    if (!vn || !strcmp(val, "~") || !strcmp(val, "null") ||
        !strcmp(val, "Null") || !strcmp(val, "NULL")) {
        return;
    }
    if (vn >= 2 && (*val == '"' || *val == '\'') && val[vn - 1] == *val) {
        val[vn - 1] = 0;
        val++;
    }
    g_hash_table_replace(values, g_strdup_printf("%s.%s", key, name),
                         g_strdup(val));
}

/* A flow mapping `{a: 1, b: 2}` of a key: one entry `key.a` for each member. */
static void add_flow_mapping(GHashTable *values, const char *path,
                             const char *key, char *val)
{
    size_t n = strlen(val);
    char **members;

    if (val[n - 1] != '}') {
        fprintf(stderr, "--machine-config=%s: %s: a flow mapping on one "
                "line, ending in }\n", path, key);
        exit(1);
    }
    val[n - 1] = 0;
    members = g_strsplit(val + 1, ",", -1);
    for (char **m = members; *m; m++) {
        char *colon = strchr(*m, ':');

        if (!colon) {
            if (*g_strstrip(*m)) {
                fprintf(stderr, "--machine-config=%s: %s: '%s' is not "
                        "name: value\n", path, key, *m);
                exit(1);
            }
            continue;
        }
        *colon = 0;
        add_member(values, path, key, g_strstrip(*m), colon + 1);
    }
    g_strfreev(members);
}

/*
 * The top-level scalars of a `key: value` YAML file, as written; a key whose
 * value is a one-level mapping gives one entry `key.member` per member.
 */
static GHashTable *read_config_table(const char *path)
{
    char *block = NULL;
    size_t block_indent = 0;

    GHashTable *values = g_hash_table_new_full(g_str_hash, g_str_equal,
                                               g_free, g_free);
    char *text, **lines;
    GError *err = NULL;

    if (!g_file_get_contents(path, &text, NULL, &err)) {
        fprintf(stderr, "--machine-config=%s: %s\n", path, err->message);
        exit(1);
    }
    lines = g_strsplit(text, "\n", -1);
    bool content = false;
    for (char **l = lines; *l; l++) {
        char *line = *l, *colon, *key, *val;
        size_t n = strlen(line);
        while (n && (line[n - 1] == '\r' || line[n - 1] == ' ' ||
                     line[n - 1] == '\t')) {
            line[--n] = 0;
        }
        if (!strcmp(line, "---") || g_str_has_prefix(line, "--- ")) {
            if (l != lines) {
                break;
            }
            continue;
        }
        if (!strcmp(line, "...")) {
            break;
        }
        if (block && n && (line[0] == ' ' || line[0] == '\t')) {
            char *text = line + strspn(line, " \t");
            size_t indent = text - line;

            if (*text == '#' || !*text) {
                continue;
            }
            if (!block_indent) {
                block_indent = indent;
            }
            colon = strstr(text, ": ");
            if (indent > block_indent) {
                fprintf(stderr, "--machine-config=%s: %s: a mapping holds "
                        "scalars one level deep\n", path, block);
                exit(1);
            }
            if (colon && text[0] != '-') {
                *colon = 0;
                add_member(values, path, block, g_strstrip(text), colon + 2);
            }
            continue;
        }
        if (!n || line[0] == ' ' || line[0] == '\t' || line[0] == '#' ||
            line[0] == '%') {
            continue;
        }
        g_free(block);
        block = NULL;
        block_indent = 0;
        if (line[0] == '-') {
            if (!content && (n == 1 || line[1] == ' ')) {
                fprintf(stderr, "--machine-config=%s: the top level is a "
                        "sequence, not a mapping\n", path);
                exit(1);
            }
            content = true;
            continue;
        }
        content = true;
        colon = strstr(line, ": ");
        if (!colon && line[n - 1] == ':') {
            line[n - 1] = 0;
            block = g_strdup(g_strstrip(line));
            continue;
        }
        if (!colon) {
            continue;
        }
        *colon = 0;
        key = g_strstrip(line);
        val = colon + 2;
        if (*val != '"' && *val != '\'') {
            char *hash = strstr(val, " #");
            if (hash) {
                *hash = 0;
            }
        }
        val = g_strstrip(val);
        size_t vn = strlen(val);
        if (*val == '{') {
            add_flow_mapping(values, path, key, val);
            continue;
        }
        if (!strcmp(key, "run_base_path")) {
            fprintf(stderr, "--machine-config=%s: run_base_path is the "
                    "simulator's key (PYTORCHSIM_BASE_PATH), not the "
                    "machine's\n", path);
            exit(1);
        }
        if (!vn || !strcmp(val, "~") || !strcmp(val, "null") ||
            !strcmp(val, "Null") || !strcmp(val, "NULL") ||
            *val == '[' || *val == '{' || *val == '|' ||
            *val == '>' || *val == '&' || *val == '*') {
            continue;
        }
        if (vn >= 2 && (*val == '"' || *val == '\'') &&
            val[vn - 1] == *val) {
            val[vn - 1] = 0;
            val++;
        }
        g_hash_table_replace(values, g_strdup(key), g_strdup(val));
    }
    g_free(block);
    g_strfreev(lines);
    g_free(text);
    return values;
}

/* A machine file number, decimal or 0x hex; required unless def is given. */
static uint64_t parse_config_u64(const MachineConfig *m, const char *key,
                                 const uint64_t *def)
{
    const char *v = g_hash_table_lookup(m->values, key);
    uint64_t n;

    if (!v) {
        if (!def) {
            report_config_error(m, "required key %s is absent", key);
        }
        return *def;
    }
    if (v[0] == '0' && (v[1] == 'x' || v[1] == 'X')) {
        if (!g_ascii_isxdigit(v[2]) || qemu_strtou64(v + 2, NULL, 16, &n)) {
            report_config_error(m, "%s: '%s' is not a hexadecimal number",
                                key, v);
        }
    } else if (!g_ascii_isdigit(*v) || (v[0] == '0' && v[1]) ||
               qemu_strtou64(v, NULL, 10, &n)) {
        report_config_error(m, "%s: '%s' is not an unsigned decimal number",
                            key, v);
    }
    return n;
}

static bool is_supported_extension(const char *name)
{
    const RISCVCPUMultiExtConfig *tables[] = {
        riscv_cpu_extensions, riscv_cpu_vendor_exts,
        riscv_cpu_experimental_exts,
    };
    for (int i = 0; i < ARRAY_SIZE(tables); i++) {
        for (const RISCVCPUMultiExtConfig *e = tables[i]; e->name; e++) {
            if (!strcmp(e->name, name)) {
                return true;
            }
        }
    }
    return false;
}

/* The scratchpad window, rounded up to a page, must fit in 64 bits. */
static void validate_scratchpad_window(const MachineConfig *m)
{
    uint64_t step;

    if (m->spad_kib > UINT64_MAX / 1024 ||
        m->pad > UINT64_MAX - m->spad_kib * 1024 ||
        m->spad_base > UINT64_MAX - TARGET_PAGE_SIZE) {
        report_config_error(m, "the scratchpad window does not fit in 64 "
                            "bits");
    }
    step = m->spad_kib * 1024 + m->pad;
    if (step && m->lanes > (UINT64_MAX - TARGET_PAGE_SIZE - m->spad_base) /
                           step) {
        report_config_error(m, "the scratchpad window does not fit in 64 "
                            "bits");
    }
}

/* The machine file, parsed once; NULL when it is not named. */
const MachineConfig *pytorchsim_parse_machine_config(void)
{
    static MachineConfig config;
    static bool parsed;
    const char *path = getenv("PYTORCHSIM_MACHINE_CONFIG");

    if (!path || !*path) {
        return NULL;
    }
    if (!parsed) {
        const uint64_t zero = 0;

        config.path = path;
        config.values = read_config_table(path);
        for (int i = 0; i < ARRAY_SIZE(required_keys); i++) {
            if (!g_hash_table_lookup(config.values, required_keys[i])) {
                report_config_error(&config, "required key %s is absent",
                                    required_keys[i]);
            }
        }
        config.lanes = parse_config_u64(&config, "vpu_num_lanes", NULL);
        if (config.lanes == 0 || config.lanes > UINT32_MAX) {
            report_config_error(&config, "vpu_num_lanes: %" PRIu64
                                " is not a lane count", config.lanes);
        }
        config.vlen_bits = parse_config_u64(&config,
                                            "vpu_vector_length_bits", NULL);
        config.spad_base = parse_config_u64(&config, "vpu_spad_base_vaddr",
                                            NULL);
        config.spad_kib = parse_config_u64(&config,
                                           "vpu_spad_size_kb_per_lane", NULL);
        config.pad = parse_config_u64(&config, "vpu_spad_lane_pad_bytes",
                                      &zero);
        validate_scratchpad_window(&config);
        config.isa = g_strdup(g_hash_table_lookup(config.values, "isa"));
        parsed = true;
    }
    return &config;
}

/* The -cpu string of the machine's isa and vector length, built once. */
const char *pytorchsim_derive_cpu_properties(void)
{
    static char *properties;
    const MachineConfig *m = pytorchsim_parse_machine_config();
    char *isa;
    char **parts;
    GString *model;
    bool on[128] = { false };
    const char *base;

    if (!m || properties) {
        return properties;
    }
    isa = g_ascii_strdown(m->isa, -1);
    parts = g_strsplit(isa, "_", -1);
    model = g_string_new("rv64");
    base = parts[0];
    if (!g_str_has_prefix(base, "rv64")) {
        report_config_error(m, "isa: '%s' does not start with rv64", m->isa);
    }
    for (const char *c = base + 4; *c; c++) {
        if (*c == 'g') {
            on['i'] = on['m'] = on['a'] = on['f'] = on['d'] = true;
        } else if (strchr("imafdcvbhsu", *c)) {
            on[(int)*c] = true;
        } else {
            report_config_error(m, "isa: '%s': the base extension '%c' is "
                                "not known", m->isa, *c);
        }
    }
    if (!on['i']) {
        report_config_error(m, "isa: '%s' has no base (i or g)", m->isa);
    }
    for (const char *c = "mafdcvbhsu"; *c; c++) {
        if (on[(int)*c] || strchr("mafdc", *c)) {
            g_string_append_printf(model, ",%c=%s", *c,
                                   on[(int)*c] ? "true" : "false");
        }
    }
    for (char **p = parts + 1; *p; p++) {
        if (!**p || !is_supported_extension(*p)) {
            report_config_error(m, "isa: the extension '%s' is not known to "
                                "this QEMU", *p);
        }
        g_string_append_printf(model, ",%s=true", *p);
    }
    g_string_append_printf(model, ",vlen=%" PRIu64 ",elen=64,"
                           "rvv_ta_all_1s=false,rvv_ma_all_1s=false",
                           m->vlen_bits);
    g_strfreev(parts);
    g_free(isa);
    properties = g_string_free(model, false);
    return properties;
}
