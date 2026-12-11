// semcache_math.h - SEMCACHE's own transcendental functions (internal).
//
// The original calls the C library's exp, exp2 and sqrt here.  To make the
// results independent of the C library:
//   * Exp: own routine, fixed operation order (below).
//   * exp2 / log2 of the trigger: not needed at all.  The original computes
//     the miss cost -log2(rest/sum) in single precision and then
//     p1 = 1 - 2^-cost, i.e. p1 = 1 - rest/sum up to two roundings; we use
//     p1 = 1 - rest/sum directly (one IEEE division), which is what the
//     detour approximates.
//   * Sqrt: an IEEE-754 basic operation, correctly rounded by definition on
//     every conforming target (arm64 fsqrt, x86 sqrtsd); with -fno-math-errno
//     __builtin_sqrt compiles to the instruction and never reaches libm.  So
//     it is deterministic as is; no polynomial needed.
//
// This file must be compiled without -ffast-math and with contraction off
// (the Makefile passes -ffp-contract=off; the pragma below repeats it).
#ifndef NEIF_SEMCACHE_MATH_H
#define NEIF_SEMCACHE_MATH_H

#include <cstdint>
#include <cstring>

#if defined(__FAST_MATH__)
#error "semcache must not be compiled with -ffast-math"
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace neif {
namespace semcache {
namespace sm {

inline double Sqrt(double x) { return __builtin_sqrt(x); }

// e^x.  x = k ln2 + r with k = round(x log2 e) (half away from zero), ln2
// split into a 32-bit-exact high part and a low part (fdlibm constants, so
// k*ln2hi is exact for |k| < 2^20), |r| <= 0.347; e^r by the degree-13
// Taylor polynomial in Horner form (truncation error < 2^-56), scaled by 2^k
// built from the exponent bits.  Results below 2^-1022 flush to zero (never
// needed here: weights are e^(rel/T) with rel/T >= -400).
inline double Exp(double x) {
  if (x != x) return x;
  if (x > 709.0) return __builtin_inf();
  if (x < -708.0) return 0.0;
  const double kLog2e = 1.4426950408889634074;
  const double kLn2Hi = 6.93147180369123816490e-01;
  const double kLn2Lo = 1.90821492927058770002e-10;
  double t = x * kLog2e;
  int k = (int)(t < 0.0 ? t - 0.5 : t + 0.5);
  double r = x - (double)k * kLn2Hi;
  r = r - (double)k * kLn2Lo;
  double p = 1.0 / 6227020800.0;     // 1/13!
  p = p * r + 1.0 / 479001600.0;     // 1/12!
  p = p * r + 1.0 / 39916800.0;      // 1/11!
  p = p * r + 1.0 / 3628800.0;       // 1/10!
  p = p * r + 1.0 / 362880.0;        // 1/9!
  p = p * r + 1.0 / 40320.0;         // 1/8!
  p = p * r + 1.0 / 5040.0;          // 1/7!
  p = p * r + 1.0 / 720.0;           // 1/6!
  p = p * r + 1.0 / 120.0;           // 1/5!
  p = p * r + 1.0 / 24.0;            // 1/4!
  p = p * r + 1.0 / 6.0;             // 1/3!
  p = p * r + 0.5;                   // 1/2!
  p = p * r + 1.0;
  p = p * r + 1.0;
  uint64_t bits = (uint64_t)(int64_t)(k + 1023) << 52;
  double s;
  std::memcpy(&s, &bits, 8);
  return p * s;
}

// Natural log for the readout helper only (tests / non-predictor users): the
// predictor computes its own readout with its own log.  Range reduction to
// m in [sqrt(1/2), sqrt(2)), then 2*atanh((m-1)/(m+1)) by its odd series to
// degree 19 (error < 2^-54 for |z| <= 0.172).
inline double Log(double x) {
  if (!(x > 0.0)) return x == 0.0 ? -__builtin_inf() : (x - x) / (x - x);
  if (x == __builtin_inf()) return x;
  uint64_t b;
  std::memcpy(&b, &x, 8);
  int e = (int)((b >> 52) & 0x7ff);
  if (e == 0) {  // subnormal: scale up
    x = x * 18014398509481984.0;  // 2^54
    std::memcpy(&b, &x, 8);
    e = (int)((b >> 52) & 0x7ff) - 54;
  }
  e -= 1023;
  b = (b & 0x000fffffffffffffull) | 0x3ff0000000000000ull;
  double m;
  std::memcpy(&m, &b, 8);
  if (m > 1.4142135623730951) {
    m = m * 0.5;
    e += 1;
  }
  double z = (m - 1.0) / (m + 1.0);
  double z2 = z * z;
  double s = 1.0 / 19.0;
  s = s * z2 + 1.0 / 17.0;
  s = s * z2 + 1.0 / 15.0;
  s = s * z2 + 1.0 / 13.0;
  s = s * z2 + 1.0 / 11.0;
  s = s * z2 + 1.0 / 9.0;
  s = s * z2 + 1.0 / 7.0;
  s = s * z2 + 1.0 / 5.0;
  s = s * z2 + 1.0 / 3.0;
  s = s * z2 + 1.0;
  double lm = 2.0 * z * s;
  const double kLn2Hi = 6.93147180369123816490e-01;
  const double kLn2Lo = 1.90821492927058770002e-10;
  return ((double)e * kLn2Hi + lm) + (double)e * kLn2Lo;
}

}  // namespace sm
}  // namespace semcache
}  // namespace neif

#endif
