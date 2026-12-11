// half.h - IEEE binary16 storage for mixer weights (PRED_WEIGHTS_F16) with
// deterministic stochastic rounding.  Lane-for-lane identical on NEON, AVX2
// (F16C) and the scalar fallback: half->float is exact everywhere and
// float->half is IEEE round-to-nearest-even with subnormals in all three.
#ifndef NEIF_PREDICTOR_HALF_H
#define NEIF_PREDICTOR_HALF_H

#include <cstdint>
#include <cstring>

#include "simd.h"

namespace neif {
namespace pred {
namespace half {

// ------------------------------------------------------------ scalar forms
static inline float H2F(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000) << 16;
  uint32_t e = (h >> 10) & 31, m = h & 0x3ff;
  float f;
  if (e == 0) {
    f = (float)m * 5.9604644775390625e-8f;  // m * 2^-24, exact
    uint32_t b;
    std::memcpy(&b, &f, 4);
    b |= sign;
    std::memcpy(&f, &b, 4);
    return f;
  }
  uint32_t b = e == 31 ? (sign | 0x7f800000u | (m << 13)) : (sign | ((e + 112) << 23) | (m << 13));
  std::memcpy(&f, &b, 4);
  return f;
}

static inline uint16_t F2H(float f) {  // round to nearest even
  uint32_t x;
  std::memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000, a = x & 0x7fffffffu;
  if (a >= 0x7f800000u) return (uint16_t)(sign | (a > 0x7f800000u ? 0x7e00 : 0x7c00));
  if (a >= 0x477ff000u) return (uint16_t)(sign | 0x7c00);  // >= 65520 -> inf
  if (a < 0x38800000u) {                                     // below 2^-14
    if (a < 0x33000000u) return (uint16_t)sign;              // below 2^-25
    uint32_t e = a >> 23, m = (a & 0x7fffff) | 0x800000;
    uint32_t s = 126 - e;  // 14..24
    uint32_t q = m >> s, rem = m & ((1u << s) - 1), hf = 1u << (s - 1);
    if (rem > hf || (rem == hf && (q & 1))) q++;
    return (uint16_t)(sign | q);
  }
  uint32_t h = (a >> 13) - (112u << 10), rem = a & 0x1fff;
  if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) h++;
  return (uint16_t)(sign | h);
}

// Dither in [-0.5, 0.5) for element index i under seed (counter-based hash).
static inline float DitherS(uint32_t seed, uint32_t i) {
  uint32_t x = i * 0x9E3779B1u + seed;
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return (float)(int32_t)(x >> 8) * (1.0f / 16777216.0f) - 0.5f;
}
// Spacing of the half values around |w|: 2^(exp(w)-10), at least 2^-24.
static inline float UlpS(float w) {
  uint32_t b;
  std::memcpy(&b, &w, 4);
  int ex = (int)((b >> 23) & 255);
  if (ex < 113) ex = 113;
  uint32_t ub = (uint32_t)(ex - 10) << 23;
  float u;
  std::memcpy(&u, &ub, 4);
  return u;
}
// Stochastic rounding: RN(w + d*ulp(w)).  Unbiased up to the boundaries of
// the binades, so tiny weight updates are kept in expectation.
static inline uint16_t F2HSR(float w, float d) {
  float t = d * UlpS(w);
  return F2H(w + t);
}

// ------------------------------------------------------------ vector forms
using simd::V8;

#if defined(PRED_SIMD_NEON)
static inline V8 LoadH(const uint16_t* p) {
  return {vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p))),
          vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p + 4)))};
}
static inline void StoreH(uint16_t* p, V8 a) {
  vst1_u16(p, vreinterpret_u16_f16(vcvt_f16_f32(a.lo)));
  vst1_u16(p + 4, vreinterpret_u16_f16(vcvt_f16_f32(a.hi)));
}
static inline uint32x4_t Hash4(uint32x4_t x) {
  x = veorq_u32(x, vshrq_n_u32(x, 16));
  x = vmulq_u32(x, vdupq_n_u32(0x7feb352du));
  x = veorq_u32(x, vshrq_n_u32(x, 15));
  x = vmulq_u32(x, vdupq_n_u32(0x846ca68bu));
  x = veorq_u32(x, vshrq_n_u32(x, 16));
  return x;
}
static inline V8 Dither(uint32_t seed, uint32_t i0) {
  const uint32_t k = 0x9E3779B1u;
  uint32x4_t base = vaddq_u32(vmulq_u32(vaddq_u32(vdupq_n_u32(i0), (uint32x4_t){0, 1, 2, 3}), vdupq_n_u32(k)),
                              vdupq_n_u32(seed));
  uint32x4_t base2 =
      vaddq_u32(vmulq_u32(vaddq_u32(vdupq_n_u32(i0), (uint32x4_t){4, 5, 6, 7}), vdupq_n_u32(k)), vdupq_n_u32(seed));
  const float32x4_t sc = vdupq_n_f32(1.0f / 16777216.0f), hf = vdupq_n_f32(0.5f);
  float32x4_t a = vsubq_f32(vmulq_f32(vcvtq_f32_s32(vreinterpretq_s32_u32(vshrq_n_u32(Hash4(base), 8))), sc), hf);
  float32x4_t b = vsubq_f32(vmulq_f32(vcvtq_f32_s32(vreinterpretq_s32_u32(vshrq_n_u32(Hash4(base2), 8))), sc), hf);
  return {a, b};
}
static inline float32x4_t Ulp4(float32x4_t w) {
  uint32x4_t ex = vandq_u32(vshrq_n_u32(vreinterpretq_u32_f32(w), 23), vdupq_n_u32(255));
  ex = vmaxq_u32(ex, vdupq_n_u32(113));
  return vreinterpretq_f32_u32(vshlq_n_u32(vsubq_u32(ex, vdupq_n_u32(10)), 23));
}
static inline void StoreHSR(uint16_t* p, V8 w, V8 d) {
  float32x4_t a = vaddq_f32(w.lo, vmulq_f32(d.lo, Ulp4(w.lo)));
  float32x4_t b = vaddq_f32(w.hi, vmulq_f32(d.hi, Ulp4(w.hi)));
  StoreH(p, V8{a, b});
}

#elif defined(PRED_SIMD_AVX2)
static inline V8 LoadH(const uint16_t* p) {
  return {_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)p))};
}
static inline void StoreH(uint16_t* p, V8 a) {
  _mm_storeu_si128((__m128i*)p, _mm256_cvtps_ph(a.v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}
static inline V8 Dither(uint32_t seed, uint32_t i0) {
  __m256i x = _mm256_add_epi32(_mm256_set1_epi32((int)i0), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
  x = _mm256_add_epi32(_mm256_mullo_epi32(x, _mm256_set1_epi32((int)0x9E3779B1u)), _mm256_set1_epi32((int)seed));
  x = _mm256_xor_si256(x, _mm256_srli_epi32(x, 16));
  x = _mm256_mullo_epi32(x, _mm256_set1_epi32((int)0x7feb352du));
  x = _mm256_xor_si256(x, _mm256_srli_epi32(x, 15));
  x = _mm256_mullo_epi32(x, _mm256_set1_epi32((int)0x846ca68bu));
  x = _mm256_xor_si256(x, _mm256_srli_epi32(x, 16));
  __m256 f = _mm256_cvtepi32_ps(_mm256_srli_epi32(x, 8));
  return {_mm256_sub_ps(_mm256_mul_ps(f, _mm256_set1_ps(1.0f / 16777216.0f)), _mm256_set1_ps(0.5f))};
}
static inline void StoreHSR(uint16_t* p, V8 w, V8 d) {
  __m256i ex = _mm256_and_si256(_mm256_srli_epi32(_mm256_castps_si256(w.v), 23), _mm256_set1_epi32(255));
  ex = _mm256_max_epi32(ex, _mm256_set1_epi32(113));
  __m256 ulp = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(ex, _mm256_set1_epi32(10)), 23));
  StoreH(p, V8{_mm256_add_ps(w.v, _mm256_mul_ps(d.v, ulp))});
}

#else
static inline V8 LoadH(const uint16_t* p) {
  V8 r;
  for (int l = 0; l < 8; l++) r.f[l] = H2F(p[l]);
  return r;
}
static inline void StoreH(uint16_t* p, V8 a) {
  for (int l = 0; l < 8; l++) p[l] = F2H(a.f[l]);
}
static inline V8 Dither(uint32_t seed, uint32_t i0) {
  V8 r;
  for (int l = 0; l < 8; l++) r.f[l] = DitherS(seed, i0 + (uint32_t)l);
  return r;
}
static inline void StoreHSR(uint16_t* p, V8 w, V8 d) {
  for (int l = 0; l < 8; l++) {
    float t = d.f[l] * UlpS(w.f[l]);
    p[l] = F2H(w.f[l] + t);
  }
}
#endif

}  // namespace half
}  // namespace pred
}  // namespace neif

#endif
