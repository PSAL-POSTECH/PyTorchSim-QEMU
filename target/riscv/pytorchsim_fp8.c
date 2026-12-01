/* SPDX-License-Identifier: GPL-2.0-or-later */
/*
 * Zvfp8: SEW=8 fp8 conversions, bit-exact with the PSAL Spike fork.
 */
#include "qemu/osdep.h"
#include "qemu/bitops.h"
#include "pytorchsim_fp8.h"

#define F32_DEFAULT_NAN 0x7FC00000u
#define F8_DEFAULT_NAN  0x7F

static inline bool f32_is_snan(uint32_t a)
{
    return ((a & 0x7FC00000u) == 0x7F800000u) && (a & 0x003FFFFFu);
}

static inline bool fp8_is_snan(uint8_t a, bool e5m2)
{
    return e5m2 && ((a & 0x7E) == 0x7C) && (a & 0x01);
}

static inline bool fp8_is_nan(uint8_t a, bool e5m2)
{
    return e5m2 ? ((a & 0x7C) == 0x7C) && (a & 0x03) : (a & 0x7F) == 0x7F;
}

static uint32_t shift_right_jam32(uint32_t a, uint32_t dist)
{
    return (dist < 31) ? (a >> dist) | ((uint32_t)(a << (-dist & 31)) != 0)
                       : (a != 0);
}

/* S/f8_to_f32.c:13-84: exact; only the NaN/infinity mapping depends on e5m2 */
static uint32_t fp8_to_f32(uint8_t a, bool e5m2, float_status *s)
{
    bool sign = (a & 0x80) != 0;
    int exp;
    uint32_t frac, hidden, shift;
    int32_t exp_offset;
    bool is_nan, is_inf;

    if (!e5m2) {
        exp = (a >> 3) & 0x0F;
        frac = a & 0x07;
        is_nan = (a & 0x7F) == 0x7F;
        is_inf = false;
        hidden = 0x08;
        exp_offset = 0x78;
        shift = 20;
    } else {
        exp = (a >> 2) & 0x1F;
        frac = a & 0x03;
        is_nan = (exp == 0x1F) && frac;
        is_inf = (exp == 0x1F) && !frac;
        hidden = 0x04;
        exp_offset = 0x70;
        shift = 21;
    }
    if (is_nan) {
        if (fp8_is_snan(a, e5m2)) {
            float_raise(float_flag_invalid, s);
        }
        return F32_DEFAULT_NAN;
    }
    if (is_inf) {
        return ((uint32_t)sign << 31) | 0x7F800000u;
    }
    if (!exp) {
        if (!frac) {
            return (uint32_t)sign << 31;
        }
        exp = 1;
        do {
            --exp;
            frac <<= 1;
        } while (!(frac & hidden));
        frac &= hidden - 1;
    }
    return ((uint32_t)sign << 31) + ((uint32_t)(exp + exp_offset) << 23) +
           (frac << shift);
}

/* S/f32_to_f8.c:12-111, the one fp8 rounding */
uint8_t pytorchsim_f32_to_fp8(uint32_t a, bool e5m2, bool sat, float_status *s)
{
    bool sign = a >> 31;
    int32_t exp = (a >> 23) & 0xFF;
    uint32_t frac = a & 0x007FFFFF;
    uint32_t mant_bits, shift_dist, hidden, carry, sig_overflow, sig;
    int32_t exp_offset, exp_max;
    uint8_t ui_max, ui_inf, ui_z;
    uint32_t round_increment, round_bits;
    int rm = s->float_rounding_mode;
    bool round_near_even, is_tiny;

    assert(rm != float_round_to_odd);
    if (!e5m2) {
        mant_bits = 3;
        shift_dist = 16;
        hidden = 0x80;
        exp_offset = 0x79;
        exp_max = 0x0E;
        sig_overflow = 0x0F;
    } else {
        mant_bits = 2;
        shift_dist = 17;
        hidden = 0x40;
        exp_offset = 0x71;
        exp_max = 0x1D;
        sig_overflow = 0x08;
    }
    carry = hidden << 1;
    ui_max = ((uint8_t)sign << 7) | (!e5m2 ? 0x7E : 0x7B);
    ui_inf = !e5m2 ? F8_DEFAULT_NAN : (((uint8_t)sign << 7) | 0x7C);

    if (exp == 0xFF) {
        if (frac) {
            if (f32_is_snan(a)) {
                float_raise(float_flag_invalid, s);
            }
            ui_z = F8_DEFAULT_NAN;
        } else {
            ui_z = sat ? ui_max : ui_inf;
        }
        return ui_z;
    }
    sig = (frac >> shift_dist) |
          ((frac & (((uint32_t)1 << shift_dist) - 1)) != 0);
    if (!(exp | sig)) {
        return (uint8_t)sign << 7;
    }
    sig |= hidden;
    exp -= exp_offset;
    round_near_even = (rm == float_round_nearest_even);
    round_increment = 0x8;
    if (!round_near_even && rm != float_round_ties_away) {
        round_increment =
            (rm == (sign ? float_round_down : float_round_up)) ? 0xF : 0;
    }
    round_bits = sig & 0xF;
    if (exp < 0) {
        is_tiny = (exp < -1) || (sig + round_increment < carry);
        sig = shift_right_jam32(sig, -exp);
        exp = 0;
        round_bits = sig & 0xF;
        if (is_tiny && round_bits) {
            float_raise(float_flag_underflow, s);
        }
    }
    sig = (sig + round_increment) >> 4;
    sig &= ~(uint32_t)(!(round_bits ^ 8) & round_near_even);
    if ((exp_max < exp) || ((exp == exp_max) && (sig_overflow <= sig))) {
        float_raise(float_flag_overflow | float_flag_inexact, s);
        return (sat || !round_increment) ? ui_max : ui_inf;
    }
    if (round_bits) {
        float_raise(float_flag_inexact, s);
    }
    if (!sig) {
        exp = 0;
    }
    return (uint8_t)(((uint8_t)sign << 7) + ((uint32_t)exp << mant_bits) +
                     (uint8_t)sig);
}

/* S/f8_convert.c:12-17: f8 -> f32 -> f16, exact; NaN -> 0x7E00 */
uint16_t pytorchsim_fp8_to_f16(uint8_t a, bool e5m2, float_status *s)
{
    uint32_t f = fp8_to_f32(a, e5m2, s);

    if ((f & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0x7E00;
    }
    return float32_to_float16(f, true, s);
}

/* S/f8_convert.c:53-62: exact and silent; any NaN is the canonical bf16 NaN */
uint16_t pytorchsim_fp8_to_bf16(uint8_t a, bool e5m2, float_status *s)
{
    uint32_t f;

    if (fp8_is_nan(a, e5m2)) {
        return 0x7FC0;
    }
    f = fp8_to_f32(a, e5m2, s);
    return f >> 16;
}

/* S/f8_convert.c:26-30 */
uint8_t pytorchsim_f16_to_fp8(uint16_t a, bool e5m2, float_status *s)
{
    return pytorchsim_f32_to_fp8(float16_to_float32(a, true, s), e5m2, false,
                                 s);
}

/* S/f8_convert.c:39-49 */
uint8_t pytorchsim_bf16_to_fp8(uint16_t a, bool e5m2, bool sat, float_status *s)
{
    return pytorchsim_f32_to_fp8(bfloat16_to_float32(a, s), e5m2, sat, s);
}
