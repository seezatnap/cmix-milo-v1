// detmath.cpp - deterministic exp/log (no libm).  Island unit: compile with
// -ffp-contract=off (the pragma enforces it under clang).
#include "detmath.h"

#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace neif {
namespace pred {
namespace dm {

namespace {

inline uint64_t Bits(double x) {
  uint64_t u;
  std::memcpy(&u, &x, 8);
  return u;
}
inline double FromBits(uint64_t u) {
  double x;
  std::memcpy(&x, &u, 8);
  return x;
}
inline double Pow2(int k) {  // k in [-1022, 1023]
  return FromBits((uint64_t)(k + 1023) << 52);
}
inline double Floor(double x) {
  // exact floor without libm: values beyond 2^52 are already integral
  if (!(x < 4503599627370496.0 && x > -4503599627370496.0)) return x;
  double t = (double)(int64_t)x;
  return t > x ? t - 1.0 : t;
}

constexpr double kLn2Hi = 6.93147180369123816490e-01; /* 0x3fe62e42 fee00000 */
constexpr double kLn2Lo = 1.90821492927058770002e-10; /* 0x3dea39ef 35793c76 */
constexpr double kInvLn2 = 1.44269504088896338700e+00;
constexpr double kTwo54 = 1.80143985094819840000e+16;
constexpr double Lg1 = 6.666666666666735130e-01;
constexpr double Lg2 = 3.999999999940941908e-01;
constexpr double Lg3 = 2.857142874366239149e-01;
constexpr double Lg4 = 2.222219843214978396e-01;
constexpr double Lg5 = 1.818357216161805012e-01;
constexpr double Lg6 = 1.531383769920937332e-01;
constexpr double Lg7 = 1.479819860511658591e-01;

}  // namespace

// noinline: one copy of each kernel; the wrappers below call it (gcc otherwise
// inlined Log into Log2, LogF and LogOdds: four copies).
__attribute__((noinline)) double Exp(double x) {
  if (x != x) return x;
  if (x > 709.782712893384) return std::numeric_limits<double>::infinity();
  if (x < -745.1332191019411) return 0.0;
  double kd = Floor(x * kInvLn2 + 0.5);
  int k = (int)kd;
  // k*kLn2Hi is exact (kLn2Hi has 21 trailing zero bits, |k| < 1100)
  double r = (x - kd * kLn2Hi) - kd * kLn2Lo;
  // Taylor series to degree 13, Horner, fixed order.
  constexpr double c2 = 1.0 / 2.0, c3 = 1.0 / 6.0, c4 = 1.0 / 24.0, c5 = 1.0 / 120.0,
                   c6 = 1.0 / 720.0, c7 = 1.0 / 5040.0, c8 = 1.0 / 40320.0,
                   c9 = 1.0 / 362880.0, c10 = 1.0 / 3628800.0, c11 = 1.0 / 39916800.0,
                   c12 = 1.0 / 479001600.0, c13 = 1.0 / 6227020800.0;
  double p = c13;
  p = p * r + c12;
  p = p * r + c11;
  p = p * r + c10;
  p = p * r + c9;
  p = p * r + c8;
  p = p * r + c7;
  p = p * r + c6;
  p = p * r + c5;
  p = p * r + c4;
  p = p * r + c3;
  p = p * r + c2;
  p = p * r + 1.0;
  p = p * r + 1.0;
  // scale by 2^k without leaving the normal range of Pow2
  if (k > 1000) {
    p *= Pow2(1000);
    k -= 1000;
  } else if (k < -1000) {
    p *= Pow2(-1000);
    k += 1000;
  }
  return p * Pow2(k);
}

__attribute__((noinline)) double Log(double x) {
  uint64_t u = Bits(x);
  int32_t hx = (int32_t)(u >> 32);
  uint32_t lx = (uint32_t)u;
  int32_t k = 0;
  if (hx < 0x00100000) { /* x < 2**-1022 */
    if (((hx & 0x7fffffff) | (int32_t)lx) == 0) return -std::numeric_limits<double>::infinity();
    if (hx < 0) return std::numeric_limits<double>::quiet_NaN();
    k -= 54;
    x *= kTwo54;
    u = Bits(x);
    hx = (int32_t)(u >> 32);
  }
  if (hx >= 0x7ff00000) return x + x;
  k += (hx >> 20) - 1023;
  hx &= 0x000fffff;
  int32_t i = (hx + 0x95f64) & 0x100000;
  u = Bits(x);
  u = ((uint64_t)(uint32_t)(hx | (i ^ 0x3ff00000)) << 32) | (u & 0xffffffffu);
  x = FromBits(u); /* normalize x or x/2 */
  k += (i >> 20);
  double f = x - 1.0;
  double dk;
  if ((0x000fffff & (2 + hx)) < 3) { /* |f| < 2**-20 */
    if (f == 0.0) {
      if (k == 0) return 0.0;
      dk = (double)k;
      return dk * kLn2Hi + dk * kLn2Lo;
    }
    double R = f * f * (0.5 - 0.33333333333333333 * f);
    if (k == 0) return f - R;
    dk = (double)k;
    return dk * kLn2Hi - ((R - dk * kLn2Lo) - f);
  }
  double s = f / (2.0 + f);
  dk = (double)k;
  double z = s * s;
  i = hx - 0x6147a;
  double w = z * z;
  int32_t j = 0x6b851 - hx;
  double t1 = w * (Lg2 + w * (Lg4 + w * Lg6));
  double t2 = z * (Lg1 + w * (Lg3 + w * (Lg5 + w * Lg7)));
  i |= j;
  double R = t2 + t1;
  if (i > 0) {
    double hfsq = 0.5 * f * f;
    if (k == 0) return f - (hfsq - s * (hfsq + R));
    return dk * kLn2Hi - ((hfsq - (s * (hfsq + R) + dk * kLn2Lo)) - f);
  }
  if (k == 0) return f - s * (f - R);
  return dk * kLn2Hi - ((s * (f - R) - dk * kLn2Lo) - f);
}

double Log1p(double x) {
  double u = 1.0 + x;
  if (u == 1.0) return x;
  if (u <= 0.0) return u == 0.0 ? -std::numeric_limits<double>::infinity()
                                : std::numeric_limits<double>::quiet_NaN();
  double d = u - 1.0;
  return Log(u) * (x / d);
}

double Exp2(double x) { return Exp(x * 6.93147180559945309417e-01); }
double Log2(double x) { return Log(x) * 1.44269504088896340736e+00; }

float ExpF(float x) {
  if (x > 88.8f) return std::numeric_limits<float>::infinity();
  if (x < -104.0f) return 0.0f;
  return (float)Exp((double)x);
}
float LogF(float x) { return (float)Log((double)x); }
float LogisticF(float x) { return 1.0f / (1.0f + ExpF(-x)); }
double Logistic(double x) { return 1.0 / (1.0 + Exp(-x)); }
double LogOdds(double p) {
  if (!(p > 0.0)) return -40.0;
  if (!(p < 1.0)) return 40.0;
  // log p - log1p(-p) == log(p/(1-p)); one logarithm.  1-p is exact for the
  // inputs used here (p from 32-bit or float probabilities, p >= 2^-33).
  double r = Log(p / (1.0 - p));
  if (r > 40.0) r = 40.0;
  if (r < -40.0) r = -40.0;
  return r;
}

}  // namespace dm
}  // namespace pred
}  // namespace neif
