// tf_simd.h -- internal: portable 8-lane float vector (F8) and 8-lane int32 vector (I8)
// used by every floating-point routine of the transformer engine.
//
// Determinism contract (normative for src/tf, mirrored by train/tf_reference.py):
//   * An F8 is eight IEEE single lanes.  On AVX2 it is one __m256, on NEON two float32x4_t
//     (lanes 0-3 in .a, 4-7 in .b), in the scalar build an array of eight floats.
//   * Every operation is lane-wise and correctly rounded: add, sub, mul, div, sqrt, min, max,
//     floor, and fma (one rounding: a*b+c), fnma (one rounding: c-a*b).  Hence the three
//     back ends produce identical bits, also across machines.
//   * The translation units must be compiled WITHOUT floating-point contraction
//     (-ffp-contract=off; clang also honours the pragma below) and without -ffast-math.
//     The engine verifies at construction that a plain a*b+c in its own TU was not fused.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__AVX2__) && defined(__FMA__) && !defined(TF_FORCE_SCALAR)
#define TF_AVX2 1
#include <immintrin.h>
#elif (defined(__ARM_NEON) || defined(__ARM_NEON__)) && defined(__aarch64__) && !defined(TF_FORCE_SCALAR)
#define TF_NEON 1
#include <arm_neon.h>
#if defined(__ARM_FEATURE_DOTPROD)
#define TF_NEON_DOT 1
#endif
#else
#define TF_SCALAR 1
#endif

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

namespace tf {
namespace simd {

inline const char* backend_name() {
#if defined(TF_AVX2)
  return "avx2+fma";
#elif defined(TF_NEON_DOT)
  return "neon+dotprod";
#elif defined(TF_NEON)
  return "neon";
#else
  return "scalar";
#endif
}

// software prefetch (no numerical effect)
inline void prefetch(const void* p) { __builtin_prefetch(p, 0, 3); }
// streamed weights (a non-temporal hint was measured slower on the x86 host)
inline void prefetch_stream(const void* p) { __builtin_prefetch(p, 0, 3); }

inline float as_float(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t as_u32(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

#if defined(TF_AVX2)
struct F8 { __m256 v; };
struct I8 { __m256i v; };
inline F8 load(const float* p) { return {_mm256_loadu_ps(p)}; }
inline void store(float* p, F8 x) { _mm256_storeu_ps(p, x.v); }
inline F8 splat(float f) { return {_mm256_set1_ps(f)}; }
inline F8 zero() { return {_mm256_setzero_ps()}; }
inline F8 operator+(F8 a, F8 b) { return {_mm256_add_ps(a.v, b.v)}; }
inline F8 operator-(F8 a, F8 b) { return {_mm256_sub_ps(a.v, b.v)}; }
inline F8 operator*(F8 a, F8 b) { return {_mm256_mul_ps(a.v, b.v)}; }
inline F8 operator/(F8 a, F8 b) { return {_mm256_div_ps(a.v, b.v)}; }
inline F8 fma(F8 a, F8 b, F8 c) { return {_mm256_fmadd_ps(a.v, b.v, c.v)}; }
inline F8 fnma(F8 a, F8 b, F8 c) { return {_mm256_fnmadd_ps(a.v, b.v, c.v)}; }
// min/max: callers never pass NaN; for equal operands either is returned (same value).
inline F8 vmin(F8 a, F8 b) { return {_mm256_min_ps(a.v, b.v)}; }
inline F8 vmax(F8 a, F8 b) { return {_mm256_max_ps(a.v, b.v)}; }
inline F8 vsqrt(F8 a) { return {_mm256_sqrt_ps(a.v)}; }
inline F8 vfloor(F8 a) { return {_mm256_floor_ps(a.v)}; }
inline F8 vabs(F8 a) { return {_mm256_andnot_ps(_mm256_set1_ps(-0.0f), a.v)}; }
inline F8 neg(F8 a) { return {_mm256_xor_ps(_mm256_set1_ps(-0.0f), a.v)}; }
inline F8 copysign_from(F8 mag, F8 sgn) {
  __m256 s = _mm256_and_ps(sgn.v, _mm256_set1_ps(-0.0f));
  return {_mm256_or_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), mag.v), s)};
}
struct M8 { __m256 m; };
inline M8 lt(F8 a, F8 b) { return {_mm256_cmp_ps(a.v, b.v, _CMP_LT_OQ)}; }
inline M8 gt(F8 a, F8 b) { return {_mm256_cmp_ps(a.v, b.v, _CMP_GT_OQ)}; }
inline M8 ge(F8 a, F8 b) { return {_mm256_cmp_ps(a.v, b.v, _CMP_GE_OQ)}; }
inline M8 eq(F8 a, F8 b) { return {_mm256_cmp_ps(a.v, b.v, _CMP_EQ_OQ)}; }
inline F8 select(M8 m, F8 t, F8 f) { return {_mm256_blendv_ps(f.v, t.v, m.m)}; }
inline bool any(M8 m) { return _mm256_movemask_ps(m.m) != 0; }
// float -> int32, value already integral (truncation is exact)
inline I8 to_int_exact(F8 a) { return {_mm256_cvttps_epi32(a.v)}; }
// float -> int32 round half to even (MXCSR default)
inline I8 to_int_rne(F8 a) { return {_mm256_cvtps_epi32(a.v)}; }
inline F8 to_float(I8 a) { return {_mm256_cvtepi32_ps(a.v)}; }
inline I8 iadd(I8 a, int k) { return {_mm256_add_epi32(a.v, _mm256_set1_epi32(k))}; }
inline I8 isub(I8 a, I8 b) { return {_mm256_sub_epi32(a.v, b.v)}; }
inline I8 ishl23(I8 a) { return {_mm256_slli_epi32(a.v, 23)}; }
inline I8 isrl23(I8 a) { return {_mm256_srli_epi32(a.v, 23)}; }
inline I8 iand(I8 a, uint32_t k) { return {_mm256_and_si256(a.v, _mm256_set1_epi32((int)k))}; }
inline I8 ior(I8 a, uint32_t k) { return {_mm256_or_si256(a.v, _mm256_set1_epi32((int)k))}; }
inline F8 bits_to_float(I8 a) { return {_mm256_castsi256_ps(a.v)}; }
inline I8 float_to_bits(F8 a) { return {_mm256_castps_si256(a.v)}; }
inline void store_int(int32_t* p, I8 a) { _mm256_storeu_si256((__m256i*)p, a.v); }
inline I8 load_int(const int32_t* p) { return {_mm256_loadu_si256((const __m256i*)p)}; }
inline I8 load_i16_as_i32(const int16_t* p) { return {_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)p))}; }
inline I8 iadd(I8 a, I8 b) { return {_mm256_add_epi32(a.v, b.v)}; }
inline int32_t hsum_int(I8 a) {  // exact (integer)
  __m128i t = _mm_add_epi32(_mm256_castsi256_si128(a.v), _mm256_extracti128_si256(a.v, 1));
  t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4E));
  t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1));
  return _mm_cvtsi128_si32(t);
}
// 16 int32 lanes in [0, 65535] -> 16 uint16 in order
inline void store_u16x16(uint16_t* p, I8 a, I8 b) {
  __m256i x = _mm256_permute4x64_epi64(_mm256_packus_epi32(a.v, b.v), 0xD8);
  _mm256_storeu_si256((__m256i*)p, x);
}
// 32 int32 lanes already in [-128, 127] -> 32 bytes in order
inline void store_i8x32(int8_t* p, I8 a, I8 b, I8 c, I8 d) {
  __m256i x = _mm256_packs_epi16(_mm256_packs_epi32(a.v, b.v), _mm256_packs_epi32(c.v, d.v));
  x = _mm256_permutevar8x32_epi32(x, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
  _mm256_storeu_si256((__m256i*)p, x);
}
// 32 int32 lanes already in [0, 255] -> 32 unsigned bytes in order
inline void store_u8x32(uint8_t* p, I8 a, I8 b, I8 c, I8 d) {
  __m256i x = _mm256_packus_epi16(_mm256_packs_epi32(a.v, b.v), _mm256_packs_epi32(c.v, d.v));
  x = _mm256_permutevar8x32_epi32(x, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
  _mm256_storeu_si256((__m256i*)p, x);
}
// Lane tree of the format: ((l0+l4)+(l2+l6))+((l1+l5)+(l3+l7))
inline float reduce_tree(F8 x) {
  __m128 lo = _mm256_castps256_ps128(x.v), hi = _mm256_extractf128_ps(x.v, 1);
  __m128 t = _mm_add_ps(lo, hi);                 // t0=l0+l4 t1=l1+l5 t2=l2+l6 t3=l3+l7
  __m128 u = _mm_add_ps(t, _mm_movehl_ps(t, t));  // u0=t0+t2 u1=t1+t3
  __m128 w = _mm_add_ss(u, _mm_shuffle_ps(u, u, 1));
  return _mm_cvtss_f32(w);
}
#elif defined(TF_NEON)
struct F8 { float32x4_t a, b; };
struct I8 { int32x4_t a, b; };
inline F8 load(const float* p) { return {vld1q_f32(p), vld1q_f32(p + 4)}; }
inline void store(float* p, F8 x) { vst1q_f32(p, x.a); vst1q_f32(p + 4, x.b); }
inline F8 splat(float f) { return {vdupq_n_f32(f), vdupq_n_f32(f)}; }
inline F8 zero() { return splat(0.0f); }
inline F8 operator+(F8 x, F8 y) { return {vaddq_f32(x.a, y.a), vaddq_f32(x.b, y.b)}; }
inline F8 operator-(F8 x, F8 y) { return {vsubq_f32(x.a, y.a), vsubq_f32(x.b, y.b)}; }
inline F8 operator*(F8 x, F8 y) { return {vmulq_f32(x.a, y.a), vmulq_f32(x.b, y.b)}; }
inline F8 operator/(F8 x, F8 y) { return {vdivq_f32(x.a, y.a), vdivq_f32(x.b, y.b)}; }
inline F8 fma(F8 x, F8 y, F8 c) { return {vfmaq_f32(c.a, x.a, y.a), vfmaq_f32(c.b, x.b, y.b)}; }
inline F8 fnma(F8 x, F8 y, F8 c) { return {vfmsq_f32(c.a, x.a, y.a), vfmsq_f32(c.b, x.b, y.b)}; }
inline F8 vmin(F8 x, F8 y) { return {vminq_f32(x.a, y.a), vminq_f32(x.b, y.b)}; }
inline F8 vmax(F8 x, F8 y) { return {vmaxq_f32(x.a, y.a), vmaxq_f32(x.b, y.b)}; }
inline F8 vsqrt(F8 x) { return {vsqrtq_f32(x.a), vsqrtq_f32(x.b)}; }
inline F8 vfloor(F8 x) { return {vrndmq_f32(x.a), vrndmq_f32(x.b)}; }
inline F8 vabs(F8 x) { return {vabsq_f32(x.a), vabsq_f32(x.b)}; }
inline F8 neg(F8 x) { return {vnegq_f32(x.a), vnegq_f32(x.b)}; }
inline F8 copysign_from(F8 mag, F8 sgn) {
  uint32x4_t m = vdupq_n_u32(0x80000000u);
  return {vbslq_f32(m, sgn.a, mag.a), vbslq_f32(m, sgn.b, mag.b)};
}
struct M8 { uint32x4_t a, b; };
inline M8 lt(F8 x, F8 y) { return {vcltq_f32(x.a, y.a), vcltq_f32(x.b, y.b)}; }
inline M8 gt(F8 x, F8 y) { return {vcgtq_f32(x.a, y.a), vcgtq_f32(x.b, y.b)}; }
inline M8 ge(F8 x, F8 y) { return {vcgeq_f32(x.a, y.a), vcgeq_f32(x.b, y.b)}; }
inline M8 eq(F8 x, F8 y) { return {vceqq_f32(x.a, y.a), vceqq_f32(x.b, y.b)}; }
inline F8 select(M8 m, F8 t, F8 f) { return {vbslq_f32(m.a, t.a, f.a), vbslq_f32(m.b, t.b, f.b)}; }
inline bool any(M8 m) { return vmaxvq_u32(vorrq_u32(m.a, m.b)) != 0; }
inline I8 to_int_exact(F8 x) { return {vcvtq_s32_f32(x.a), vcvtq_s32_f32(x.b)}; }
inline I8 to_int_rne(F8 x) { return {vcvtnq_s32_f32(x.a), vcvtnq_s32_f32(x.b)}; }
inline F8 to_float(I8 x) { return {vcvtq_f32_s32(x.a), vcvtq_f32_s32(x.b)}; }
inline I8 iadd(I8 x, int k) { return {vaddq_s32(x.a, vdupq_n_s32(k)), vaddq_s32(x.b, vdupq_n_s32(k))}; }
inline I8 isub(I8 x, I8 y) { return {vsubq_s32(x.a, y.a), vsubq_s32(x.b, y.b)}; }
inline I8 ishl23(I8 x) { return {vshlq_n_s32(x.a, 23), vshlq_n_s32(x.b, 23)}; }
inline I8 isrl23(I8 x) {
  return {vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32(x.a), 23)),
          vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32(x.b), 23))};
}
inline I8 iand(I8 x, uint32_t k) {
  int32x4_t m = vreinterpretq_s32_u32(vdupq_n_u32(k));
  return {vandq_s32(x.a, m), vandq_s32(x.b, m)};
}
inline I8 ior(I8 x, uint32_t k) {
  int32x4_t m = vreinterpretq_s32_u32(vdupq_n_u32(k));
  return {vorrq_s32(x.a, m), vorrq_s32(x.b, m)};
}
inline F8 bits_to_float(I8 x) { return {vreinterpretq_f32_s32(x.a), vreinterpretq_f32_s32(x.b)}; }
inline I8 float_to_bits(F8 x) { return {vreinterpretq_s32_f32(x.a), vreinterpretq_s32_f32(x.b)}; }
inline void store_int(int32_t* p, I8 x) { vst1q_s32(p, x.a); vst1q_s32(p + 4, x.b); }
inline I8 load_int(const int32_t* p) { return {vld1q_s32(p), vld1q_s32(p + 4)}; }
inline I8 load_i16_as_i32(const int16_t* p) { return {vmovl_s16(vld1_s16(p)), vmovl_s16(vld1_s16(p + 4))}; }
inline I8 iadd(I8 x, I8 y) { return {vaddq_s32(x.a, y.a), vaddq_s32(x.b, y.b)}; }
inline int32_t hsum_int(I8 x) { return vaddvq_s32(vaddq_s32(x.a, x.b)); }
inline void store_u16x16(uint16_t* p, I8 a, I8 b) {
  vst1q_u16(p, vcombine_u16(vqmovun_s32(a.a), vqmovun_s32(a.b)));
  vst1q_u16(p + 8, vcombine_u16(vqmovun_s32(b.a), vqmovun_s32(b.b)));
}
inline int8x8_t narrow_i8(I8 x) { return vmovn_s16(vcombine_s16(vmovn_s32(x.a), vmovn_s32(x.b))); }
inline void store_i8x32(int8_t* p, I8 a, I8 b, I8 c, I8 d) {
  vst1q_s8(p, vcombine_s8(narrow_i8(a), narrow_i8(b)));
  vst1q_s8(p + 16, vcombine_s8(narrow_i8(c), narrow_i8(d)));
}
inline uint8x8_t narrow_u8(I8 x) { return vqmovn_u16(vcombine_u16(vqmovun_s32(x.a), vqmovun_s32(x.b))); }
inline void store_u8x32(uint8_t* p, I8 a, I8 b, I8 c, I8 d) {
  vst1q_u8(p, vcombine_u8(narrow_u8(a), narrow_u8(b)));
  vst1q_u8(p + 16, vcombine_u8(narrow_u8(c), narrow_u8(d)));
}
inline float reduce_tree(F8 x) {
  float32x4_t t = vaddq_f32(x.a, x.b);  // t0=l0+l4 ...
  float u0 = vgetq_lane_f32(t, 0) + vgetq_lane_f32(t, 2);
  float u1 = vgetq_lane_f32(t, 1) + vgetq_lane_f32(t, 3);
  return u0 + u1;
}
#else
struct F8 { float v[8]; };
struct I8 { int32_t v[8]; };
#define TF_L8(expr) for (int i = 0; i < 8; i++) { expr; }
inline F8 load(const float* p) { F8 r; TF_L8(r.v[i] = p[i]); return r; }
inline void store(float* p, F8 x) { TF_L8(p[i] = x.v[i]); }
inline F8 splat(float f) { F8 r; TF_L8(r.v[i] = f); return r; }
inline F8 zero() { return splat(0.0f); }
inline F8 operator+(F8 x, F8 y) { F8 r; TF_L8(r.v[i] = x.v[i] + y.v[i]); return r; }
inline F8 operator-(F8 x, F8 y) { F8 r; TF_L8(r.v[i] = x.v[i] - y.v[i]); return r; }
inline F8 operator*(F8 x, F8 y) { F8 r; TF_L8(r.v[i] = x.v[i] * y.v[i]); return r; }
inline F8 operator/(F8 x, F8 y) { F8 r; TF_L8(r.v[i] = x.v[i] / y.v[i]); return r; }
inline F8 fma(F8 x, F8 y, F8 c) { F8 r; TF_L8(r.v[i] = std::fma(x.v[i], y.v[i], c.v[i])); return r; }
inline F8 fnma(F8 x, F8 y, F8 c) { F8 r; TF_L8(r.v[i] = std::fma(-x.v[i], y.v[i], c.v[i])); return r; }
inline F8 vmin(F8 x, F8 y) { F8 r; TF_L8(r.v[i] = x.v[i] < y.v[i] ? x.v[i] : y.v[i]); return r; }
inline F8 vmax(F8 x, F8 y) { F8 r; TF_L8(r.v[i] = x.v[i] > y.v[i] ? x.v[i] : y.v[i]); return r; }
inline F8 vsqrt(F8 x) { F8 r; TF_L8(r.v[i] = std::sqrt(x.v[i])); return r; }
inline F8 vfloor(F8 x) { F8 r; TF_L8(r.v[i] = std::floor(x.v[i])); return r; }
inline F8 vabs(F8 x) { F8 r; TF_L8(r.v[i] = std::fabs(x.v[i])); return r; }
inline F8 neg(F8 x) { F8 r; TF_L8(r.v[i] = -x.v[i]); return r; }
inline F8 copysign_from(F8 mag, F8 sgn) { F8 r; TF_L8(r.v[i] = std::copysign(mag.v[i], sgn.v[i])); return r; }
struct M8 { bool v[8]; };
inline M8 lt(F8 x, F8 y) { M8 r; TF_L8(r.v[i] = x.v[i] < y.v[i]); return r; }
inline M8 gt(F8 x, F8 y) { M8 r; TF_L8(r.v[i] = x.v[i] > y.v[i]); return r; }
inline M8 ge(F8 x, F8 y) { M8 r; TF_L8(r.v[i] = x.v[i] >= y.v[i]); return r; }
inline M8 eq(F8 x, F8 y) { M8 r; TF_L8(r.v[i] = x.v[i] == y.v[i]); return r; }
inline F8 select(M8 m, F8 t, F8 f) { F8 r; TF_L8(r.v[i] = m.v[i] ? t.v[i] : f.v[i]); return r; }
inline bool any(M8 m) { bool r = false; TF_L8(r |= m.v[i]); return r; }
inline I8 to_int_exact(F8 x) { I8 r; TF_L8(r.v[i] = (int32_t)x.v[i]); return r; }
inline I8 to_int_rne(F8 x) { I8 r; TF_L8(r.v[i] = (int32_t)std::nearbyint(x.v[i])); return r; }
inline F8 to_float(I8 x) { F8 r; TF_L8(r.v[i] = (float)x.v[i]); return r; }
inline I8 iadd(I8 x, int k) { I8 r; TF_L8(r.v[i] = x.v[i] + k); return r; }
inline I8 isub(I8 x, I8 y) { I8 r; TF_L8(r.v[i] = x.v[i] - y.v[i]); return r; }
inline I8 ishl23(I8 x) { I8 r; TF_L8(r.v[i] = (int32_t)((uint32_t)x.v[i] << 23)); return r; }
inline I8 isrl23(I8 x) { I8 r; TF_L8(r.v[i] = (int32_t)((uint32_t)x.v[i] >> 23)); return r; }
inline I8 iand(I8 x, uint32_t k) { I8 r; TF_L8(r.v[i] = (int32_t)((uint32_t)x.v[i] & k)); return r; }
inline I8 ior(I8 x, uint32_t k) { I8 r; TF_L8(r.v[i] = (int32_t)((uint32_t)x.v[i] | k)); return r; }
inline F8 bits_to_float(I8 x) { F8 r; TF_L8(r.v[i] = as_float((uint32_t)x.v[i])); return r; }
inline I8 float_to_bits(F8 x) { I8 r; TF_L8(r.v[i] = (int32_t)as_u32(x.v[i])); return r; }
inline void store_int(int32_t* p, I8 x) { TF_L8(p[i] = x.v[i]); }
inline I8 load_int(const int32_t* p) { I8 r; TF_L8(r.v[i] = p[i]); return r; }
inline I8 load_i16_as_i32(const int16_t* p) { I8 r; TF_L8(r.v[i] = p[i]); return r; }
inline I8 iadd(I8 x, I8 y) { I8 r; TF_L8(r.v[i] = x.v[i] + y.v[i]); return r; }
inline int32_t hsum_int(I8 x) { int32_t s = 0; TF_L8(s += x.v[i]); return s; }
inline void store_u16x16(uint16_t* p, I8 a, I8 b) { TF_L8(p[i] = (uint16_t)a.v[i]; p[8 + i] = (uint16_t)b.v[i]); }
inline void store_i8x32(int8_t* p, I8 a, I8 b, I8 c, I8 d) {
  TF_L8(p[i] = (int8_t)a.v[i]; p[8 + i] = (int8_t)b.v[i]; p[16 + i] = (int8_t)c.v[i]; p[24 + i] = (int8_t)d.v[i]);
}
inline void store_u8x32(uint8_t* p, I8 a, I8 b, I8 c, I8 d) {
  TF_L8(p[i] = (uint8_t)a.v[i]; p[8 + i] = (uint8_t)b.v[i]; p[16 + i] = (uint8_t)c.v[i]; p[24 + i] = (uint8_t)d.v[i]);
}
inline float reduce_tree(F8 x) {
  float t0 = x.v[0] + x.v[4], t1 = x.v[1] + x.v[5], t2 = x.v[2] + x.v[6], t3 = x.v[3] + x.v[7];
  return (t0 + t2) + (t1 + t3);
}
#undef TF_L8
#endif

// ---------------------------------------------------------------------------------------------
// Reductions of the format.  n must be a multiple of 16.  Two 8-lane accumulators: group g
// (elements 8g..8g+7) goes to accumulator g&1; both start at +0 and every group is one fused
// multiply-add (vdot) or one add (vsum); then acc0+acc1 lane-wise, then reduce_tree.
inline float vdot(const float* a, const float* b, int n) {
  F8 s0 = zero(), s1 = zero();
  for (int i = 0; i < n; i += 16) {
    s0 = fma(load(a + i), load(b + i), s0);
    s1 = fma(load(a + i + 8), load(b + i + 8), s1);
  }
  return reduce_tree(s0 + s1);
}
// Shared-query multi-dot: exact same F8 accumulation order per output as calling vdot separately.
inline void vdot3(const float* a, const float* b0, const float* b1, const float* b2, int n, float* out) {
  F8 s00 = zero(), s01 = zero(), s10 = zero(), s11 = zero(), s20 = zero(), s21 = zero();
  for (int i = 0; i < n; i += 16) {
    F8 a0 = load(a + i), a1 = load(a + i + 8);
    s00 = fma(a0, load(b0 + i), s00);
    s01 = fma(a1, load(b0 + i + 8), s01);
    s10 = fma(a0, load(b1 + i), s10);
    s11 = fma(a1, load(b1 + i + 8), s11);
    s20 = fma(a0, load(b2 + i), s20);
    s21 = fma(a1, load(b2 + i + 8), s21);
  }
  out[0] = reduce_tree(s00 + s01);
  out[1] = reduce_tree(s10 + s11);
  out[2] = reduce_tree(s20 + s21);
}
inline void vdot4(const float* a, const float* b0, const float* b1, const float* b2, const float* b3, int n,
                  float* out) {
  F8 s00 = zero(), s01 = zero(), s10 = zero(), s11 = zero();
  F8 s20 = zero(), s21 = zero(), s30 = zero(), s31 = zero();
  for (int i = 0; i < n; i += 16) {
    F8 a0 = load(a + i), a1 = load(a + i + 8);
    s00 = fma(a0, load(b0 + i), s00);
    s01 = fma(a1, load(b0 + i + 8), s01);
    s10 = fma(a0, load(b1 + i), s10);
    s11 = fma(a1, load(b1 + i + 8), s11);
    s20 = fma(a0, load(b2 + i), s20);
    s21 = fma(a1, load(b2 + i + 8), s21);
    s30 = fma(a0, load(b3 + i), s30);
    s31 = fma(a1, load(b3 + i + 8), s31);
  }
  out[0] = reduce_tree(s00 + s01);
  out[1] = reduce_tree(s10 + s11);
  out[2] = reduce_tree(s20 + s21);
  out[3] = reduce_tree(s30 + s31);
}
inline float vsum(const float* a, int n) {
  F8 s0 = zero(), s1 = zero();
  for (int i = 0; i < n; i += 16) {
    s0 = s0 + load(a + i);
    s1 = s1 + load(a + i + 8);
  }
  return reduce_tree(s0 + s1);
}
inline float vmaxall(const float* a, int n) {  // n multiple of 8; max is exact in any order
  F8 m = load(a);
  for (int i = 8; i < n; i += 8) m = vmax(m, load(a + i));
  float t[8];
  store(t, m);
  float r = t[0];
  for (int i = 1; i < 8; i++) r = t[i] > r ? t[i] : r;
  return r;
}

}  // namespace simd
}  // namespace tf
