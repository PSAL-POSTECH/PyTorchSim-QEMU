/* SPDX-License-Identifier: GPL-2.0-or-later */
/* The functional prefix of the Coprocessor repository's include/coprocessor.h (ABI 13): a model's
   coprocessor_model() table down to execute, and what execute is given. */
#ifndef COPROCESSOR_H
#define COPROCESSOR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define COPROCESSOR_ABI_VERSION 13u

/* The model owns an instruction when (bits & mask) == match. `name` is never NULL. */
typedef struct vcix_encoding {
  uint32_t match;
  uint32_t mask;
  const char *name;
} vcix_encoding;

/* A vector operand is a group of 2^lmul_log2 registers when lmul_log2 > 0, one otherwise. */
typedef struct vcix_insn {
  uint32_t bits;
  uint32_t vl;
  uint32_t sew_bits;
  int32_t lmul_log2;
} vcix_insn;

/* get(key): a non-null top-level scalar as written, else NULL. Valid only until create returns. */
typedef struct vcix_config {
  void *ctx;
  const char *(*get)(void *ctx, const char *key);
} vcix_config;

/* What execute may ask of the simulator. */
typedef struct vcix_host {
  void *ctx;
  uint32_t (*lanes)(void *ctx);
  uint32_t (*vlen_bits)(void *ctx);
  /* The vlen_bits/8 bytes of vector register `reg` in `lane`. */
  void *(*vreg)(void *ctx, uint32_t lane, uint32_t reg, int will_write);
  uint64_t (*xreg_read)(void *ctx, uint32_t reg);
  void (*xreg_write)(void *ctx, uint32_t reg, uint64_t value);
  uint64_t (*freg_bits)(void *ctx, uint32_t reg);
  /* The value of CSR number `csr` now, whatever the privilege mode. A CSR the hart lacks ends the run. */
  uint64_t (*csr_read)(void *ctx, uint32_t csr);
  void (*mem_read)(void *ctx, uint64_t addr, void *dst, size_t bytes);
  void (*mem_write)(void *ctx, uint64_t addr, const void *src, size_t bytes);
} vcix_host;

/* Valid while the library is loaded. Read abi_version first, and nothing else if it differs. */
typedef struct vcix_model {
  uint32_t abi_version;
  const char *name;

  /* May be NULL when num_encodings is 0. */
  const vcix_encoding *encodings;
  size_t num_encodings;

  /* A new instance, or NULL with the reason in `error`. Instances share no state. */
  void *(*create)(const vcix_config *config, char *error, size_t error_size);
  void (*destroy)(void *self);

  /* Functional simulator only. */
  void (*execute)(void *self, const vcix_host *host, const vcix_insn *insn);
} vcix_model;

const vcix_model *coprocessor_model(void);

static inline const vcix_encoding *vcix_owner(const vcix_model *model, uint32_t insn) {
  for (size_t i = 0; i < model->num_encodings; i++) {
    const vcix_encoding *e = &model->encodings[i];
    if ((insn & e->mask) == e->match) return e;
  }
  return NULL;
}

#ifdef __cplusplus
}
#endif

#endif
