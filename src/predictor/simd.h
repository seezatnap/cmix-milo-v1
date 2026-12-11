// simd.h - portable 8-lane float vector with a FIXED order of operations.
//
// Every operation is lane-wise IEEE single precision (add, sub, mul, fused
// multiply-add, min, max, floor), so the NEON, AVX2+FMA and scalar back ends
// produce bit-identical results for the same sequence of calls.  The
// horizontal reduction is one fixed tree (see HSum).  This makes the predictor
// not only encoder/decoder-symmetric on one machine but also portable between
// arm64 and x86-64 builds, as long as the remaining scalar code is compiled
// without contraction (-ffp-contract=off) and without fast-math.
//
// Back end selection is at compile time:
//   PRED_SIMD_SCALAR=1 forces the scalar fallback (std::fma per lane).
#ifndef NEIF_PREDICTOR_SIMD_H
#define NEIF_PREDICTOR_SIMD_H

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__FAST_MATH__)
#error "src/predictor must not be compiled with -ffast-math (bit-exactness)"
#endif

#if !defined(PRED_SIMD_SCALAR)
#if defined(__aarch64__) && defined(__ARM_NEON)
#define PRED_SIMD_NEON 1
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#define PRED_SIMD_AVX2 1
#include <immintrin.h>
#endif
#endif

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

// Code-size helpers.  PRED_COLD: start-up, table building, loaders, error
// paths - never inlined, optimised for size, placed out of the hot text.
#if defined(__clang__)
#define PRED_COLD __attribute__((cold, noinline, minsize))
#elif defined(__GNUC__)
#define PRED_COLD __attribute__((cold, noinline))
#else
#define PRED_COLD
#endif
// a loop that must not be unrolled or vectorised (per-byte / one-time work)
#if defined(__clang__)
#define PRED_NOUNROLL _Pragma("clang loop unroll(disable) vectorize(disable)")
#elif defined(__GNUC__)
#define PRED_NOUNROLL _Pragma("GCC unroll 1")
#else
#define PRED_NOUNROLL
#endif

namespace neif {
namespace pred {
// Fatal error: prints "E<code>" and aborts (no message text in the binary).
// Codes of this module: E610 base-logit bounds, E611 neutral value not +0,
// E612 text model reports too many active outputs, E613 mapping failed,
// E614 BITLSTM stage-one row width.
[[noreturn]] PRED_COLD void Fatal(int code);
namespace simd {

#if defined(PRED_SIMD_NEON)

struct V8 {
  float32x4_t lo, hi;
};
static inline V8 Zero() { return {vdupq_n_f32(0.f), vdupq_n_f32(0.f)}; }
static inline V8 Set1(float a) { return {vdupq_n_f32(a), vdupq_n_f32(a)}; }
static inline V8 Load(const float* p) { return {vld1q_f32(p), vld1q_f32(p + 4)}; }
static inline void Store(float* p, V8 a) {
  vst1q_f32(p, a.lo);
  vst1q_f32(p + 4, a.hi);
}
static inline V8 Add(V8 a, V8 b) { return {vaddq_f32(a.lo, b.lo), vaddq_f32(a.hi, b.hi)}; }
static inline V8 Sub(V8 a, V8 b) { return {vsubq_f32(a.lo, b.lo), vsubq_f32(a.hi, b.hi)}; }
static inline V8 Mul(V8 a, V8 b) { return {vmulq_f32(a.lo, b.lo), vmulq_f32(a.hi, b.hi)}; }
static inline V8 Div(V8 a, V8 b) { return {vdivq_f32(a.lo, b.lo), vdivq_f32(a.hi, b.hi)}; }
static inline V8 Min(V8 a, V8 b) { return {vminq_f32(a.lo, b.lo), vminq_f32(a.hi, b.hi)}; }
static inline V8 Max(V8 a, V8 b) { return {vmaxq_f32(a.lo, b.lo), vmaxq_f32(a.hi, b.hi)}; }
static inline V8 Sqrt(V8 a) { return {vsqrtq_f32(a.lo), vsqrtq_f32(a.hi)}; }
static inline V8 Floor(V8 a) { return {vrndmq_f32(a.lo), vrndmq_f32(a.hi)}; }
// a*b + c, fused (single rounding)
static inline V8 Fma(V8 a, V8 b, V8 c) {
  return {vfmaq_f32(c.lo, a.lo, b.lo), vfmaq_f32(c.hi, a.hi, b.hi)};
}
// c - a*b, fused
static inline V8 Fnma(V8 a, V8 b, V8 c) {
  return {vfmsq_f32(c.lo, a.lo, b.lo), vfmsq_f32(c.hi, a.hi, b.hi)};
}
// 2^n for integral-valued float n in [-126, 127]
static inline V8 Pow2i(V8 n) {
  int32x4_t a = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n.lo), vdupq_n_s32(127)), 23);
  int32x4_t b = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n.hi), vdupq_n_s32(127)), 23);
  return {vreinterpretq_f32_s32(a), vreinterpretq_f32_s32(b)};
}
// Fixed reduction tree: s_i = l_i + l_{i+4} (i<4); then (s0+s2) + (s1+s3).
static inline float HSum(V8 a) {
  float32x4_t s = vaddq_f32(a.lo, a.hi);                // s_i = l_i + l_{i+4}
  float32x2_t t = vadd_f32(vget_low_f32(s), vget_high_f32(s));  // (s0+s2, s1+s3)
  return vaddv_f32(t);                                   // (s0+s2) + (s1+s3)
}
static inline void Prefetch(const void* p) { __builtin_prefetch(p, 0, 3); }
static inline void PrefetchW(const void* p) { __builtin_prefetch(p, 1, 3); }
static constexpr const char* kName = "neon";

#elif defined(PRED_SIMD_AVX2)

struct V8 {
  __m256 v;
};
static inline V8 Zero() { return {_mm256_setzero_ps()}; }
static inline V8 Set1(float a) { return {_mm256_set1_ps(a)}; }
static inline V8 Load(const float* p) { return {_mm256_loadu_ps(p)}; }
static inline void Store(float* p, V8 a) { _mm256_storeu_ps(p, a.v); }
static inline V8 Add(V8 a, V8 b) { return {_mm256_add_ps(a.v, b.v)}; }
static inline V8 Sub(V8 a, V8 b) { return {_mm256_sub_ps(a.v, b.v)}; }
static inline V8 Mul(V8 a, V8 b) { return {_mm256_mul_ps(a.v, b.v)}; }
static inline V8 Div(V8 a, V8 b) { return {_mm256_div_ps(a.v, b.v)}; }
// NOTE: x86 min/max return the second operand when either is NaN; NEON
// propagates NaN.  Inputs here are never NaN (clamped upstream).
static inline V8 Min(V8 a, V8 b) { return {_mm256_min_ps(a.v, b.v)}; }
static inline V8 Max(V8 a, V8 b) { return {_mm256_max_ps(a.v, b.v)}; }
static inline V8 Sqrt(V8 a) { return {_mm256_sqrt_ps(a.v)}; }
static inline V8 Floor(V8 a) { return {_mm256_floor_ps(a.v)}; }
static inline V8 Fma(V8 a, V8 b, V8 c) { return {_mm256_fmadd_ps(a.v, b.v, c.v)}; }
static inline V8 Fnma(V8 a, V8 b, V8 c) { return {_mm256_fnmadd_ps(a.v, b.v, c.v)}; }
static inline V8 Pow2i(V8 n) {
  __m256i e = _mm256_slli_epi32(
      _mm256_add_epi32(_mm256_cvttps_epi32(n.v), _mm256_set1_epi32(127)), 23);
  return {_mm256_castsi256_ps(e)};
}
static inline float HSum(V8 a) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(a.v), _mm256_extractf128_ps(a.v, 1));
  __m128 t = _mm_add_ps(s, _mm_movehl_ps(s, s));        // (s0+s2, s1+s3, ..)
  __m128 u = _mm_add_ss(t, _mm_movehdup_ps(t));         // (s0+s2) + (s1+s3)
  return _mm_cvtss_f32(u);
}
static inline void Prefetch(const void* p) { _mm_prefetch((const char*)p, _MM_HINT_T0); }
static inline void PrefetchW(const void* p) { _mm_prefetch((const char*)p, _MM_HINT_T0); }
static constexpr const char* kName = "avx2";

#else  // scalar fallback, lane-for-lane identical

struct V8 {
  float f[8];
};
static inline V8 Zero() {
  V8 r;
  for (int i = 0; i < 8; i++) r.f[i] = 0.f;
  return r;
}
static inline V8 Set1(float a) {
  V8 r;
  for (int i = 0; i < 8; i++) r.f[i] = a;
  return r;
}
static inline V8 Load(const float* p) {
  V8 r;
  std::memcpy(r.f, p, sizeof(r.f));
  return r;
}
static inline void Store(float* p, V8 a) { std::memcpy(p, a.f, sizeof(a.f)); }
#define PRED_V8_BIN(name, expr)              \
  static inline V8 name(V8 a, V8 b) {        \
    V8 r;                                    \
    for (int i = 0; i < 8; i++) {            \
      float x = a.f[i], y = b.f[i];          \
      r.f[i] = (expr);                       \
    }                                        \
    return r;                                \
  }
PRED_V8_BIN(Add, x + y)
PRED_V8_BIN(Sub, x - y)
PRED_V8_BIN(Mul, x* y)
PRED_V8_BIN(Div, x / y)
PRED_V8_BIN(Min, x < y ? x : y)
PRED_V8_BIN(Max, x > y ? x : y)
#undef PRED_V8_BIN
static inline V8 Sqrt(V8 a) {
  V8 r;
  for (int i = 0; i < 8; i++) r.f[i] = std::sqrt(a.f[i]);
  return r;
}
static inline V8 Floor(V8 a) {
  V8 r;
  for (int i = 0; i < 8; i++) r.f[i] = std::floor(a.f[i]);
  return r;
}
static inline V8 Fma(V8 a, V8 b, V8 c) {
  V8 r;
  for (int i = 0; i < 8; i++) r.f[i] = std::fma(a.f[i], b.f[i], c.f[i]);
  return r;
}
static inline V8 Fnma(V8 a, V8 b, V8 c) {
  V8 r;
  for (int i = 0; i < 8; i++) r.f[i] = std::fma(-a.f[i], b.f[i], c.f[i]);
  return r;
}
static inline V8 Pow2i(V8 n) {
  V8 r;
  for (int i = 0; i < 8; i++) {
    int32_t e = ((int32_t)n.f[i] + 127) << 23;
    std::memcpy(&r.f[i], &e, 4);
  }
  return r;
}
static inline float HSum(V8 a) {
  float s0 = a.f[0] + a.f[4], s1 = a.f[1] + a.f[5];
  float s2 = a.f[2] + a.f[6], s3 = a.f[3] + a.f[7];
  float p = s0 + s2;
  float q = s1 + s3;
  return p + q;
}
static inline void Prefetch(const void* p) { __builtin_prefetch(p, 0, 3); }
static inline void PrefetchW(const void* p) { __builtin_prefetch(p, 1, 3); }
static constexpr const char* kName = "scalar";

#endif

// Scalar fused multiply-add with the same semantics as the vector one.
static inline float FmaS(float a, float b, float c) { return std::fma(a, b, c); }

// Dot product of n floats (n multiple of 8) with one 8-lane FMA accumulator,
// reduced by HSum.  This is the "one eight-lane FMA accumulator over the padded
// length" kernel used by the final mixer and BITLSTM.
static inline float Dot8(const float* a, const float* b, int n) {
  V8 acc = Zero();
  for (int j = 0; j < n; j += 8) acc = Fma(Load(a + j), Load(b + j), acc);
  return HSum(acc);
}

// 8-lane exponential after avx_mathfun (Cephes expf): clamp to +-88.376,
// n = floor(x*log2e + 0.5), two-part ln2 subtraction (fused), degree-5
// polynomial in Horner form (fused), scale by 2^n.
static inline V8 Exp8(V8 x) {
  const V8 hi = Set1(88.3762626647949f), lo = Set1(-88.3762626647949f);
  x = Min(x, hi);
  x = Max(x, lo);
  V8 fx = Mul(x, Set1(1.44269504088896341f));
  fx = Add(fx, Set1(0.5f));
  fx = Floor(fx);
  x = Fnma(fx, Set1(0.693359375f), x);
  x = Fnma(fx, Set1(-2.12194440e-4f), x);
  V8 z = Mul(x, x);
  V8 y = Set1(1.9875691500E-4f);
  y = Fma(y, x, Set1(1.3981999507E-3f));
  y = Fma(y, x, Set1(8.3334519073E-3f));
  y = Fma(y, x, Set1(4.1665795894E-2f));
  y = Fma(y, x, Set1(1.6666665459E-1f));
  y = Fma(y, x, Set1(5.0000001201E-1f));
  y = Fma(y, z, x);
  y = Add(y, Set1(1.0f));
  // n in [-128, 128]; split the scaling so 2^n never leaves the normal range
  // of Pow2i (n = 128 or -127/-128 occur only at the clamps).
  V8 n1 = Floor(Mul(fx, Set1(0.5f)));
  V8 n2 = Sub(fx, n1);
  return Mul(Mul(y, Pow2i(n1)), Pow2i(n2));
}
// logistic 1/(1+exp(-x))
static inline V8 Logistic8(V8 x) {
  V8 e = Exp8(Sub(Zero(), x));
  return Div(Set1(1.0f), Add(Set1(1.0f), e));
}
// tanh via (1-e)/(1+e), e = exp(-2x)
static inline V8 Tanh8(V8 x) {
  V8 e = Exp8(Mul(x, Set1(-2.0f)));
  return Div(Sub(Set1(1.0f), e), Add(Set1(1.0f), e));
}

}  // namespace simd
}  // namespace pred
}  // namespace neif

#endif
