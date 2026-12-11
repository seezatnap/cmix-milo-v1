// census_detmath.h - deterministic elementary functions for the census number coder.
// Only IEEE add/mul/div and exact operations are used, so results are identical on every
// platform as long as floating-point contraction is off (see the pragmas below; the
// integrator should also compile src/census with -ffp-contract=off).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace census {
namespace detail {
namespace dm {

// The functions run once per coded value (never per bit): keep one out-of-line copy each.
#if defined(__clang__)
#define CENSUS_COLD __attribute__((noinline, minsize))
#else
#define CENSUS_COLD __attribute__((noinline))
#endif

constexpr double kLn2Hi = 6.93147180369123816490e-01;
constexpr double kLn2Lo = 1.90821492927058770002e-10;
constexpr double kPi = 3.14159265358979323846;

// natural logarithm, |rel err| ~ 1e-15 for normal positive x
CENSUS_COLD inline double log(double x) {
  if (!(x > 0)) return x == 0 ? -INFINITY : NAN;
  if (x == INFINITY) return x;
  int e;
  double m = std::frexp(x, &e);  // exact: x = m * 2^e, m in [0.5,1)
  if (m < 0.70710678118654752440) { m *= 2; --e; }
  // log(m) = 2 atanh(s), s = (m-1)/(m+1), |s| <= 0.1716
  double s = (m - 1) / (m + 1);
  double s2 = s * s;
  double t = 1.0 / 23;
  for (int k = 21; k >= 1; k -= 2) t = t * s2 + 1.0 / k;
  double lm = 2 * s * t;
  return (double)e * kLn2Hi + ((double)e * kLn2Lo + lm);
}

CENSUS_COLD inline double exp(double x) {
  if (x != x) return x;
  if (x > 709.0) return INFINITY;
  if (x < -745.0) return 0.0;
  double kd = std::nearbyint(x / 0.69314718055994530942);
  double r = (x - kd * kLn2Hi) - kd * kLn2Lo;  // |r| <= 0.35
  double t = 1.0, term = 1.0;
  for (int k = 1; k <= 18; ++k) {
    term = term * r / k;
    t += term;
  }
  return std::ldexp(t, (int)kd);
}

CENSUS_COLD inline double log1p(double x) {
  // accurate enough for the coder: log(1+x) with the classic correction
  double u = 1.0 + x;
  if (u == 1.0) return x;
  return log(u) * (x / (u - 1.0));
}

CENSUS_COLD inline double cos(double x) {
  // range reduction by 2*pi multiples (inputs are latitudes in radians, |x| < 2)
  double k = std::nearbyint(x / (2 * kPi));
  double r = x - k * (2 * kPi);
  double r2 = r * r;
  double t = 1.0, term = 1.0;
  for (int i = 1; i <= 14; ++i) {
    term = -term * r2 / ((2 * i - 1) * (2 * i));
    t += term;
  }
  return t;
}

CENSUS_COLD inline double log2(double x) { return log(x) / 0.69314718055994530942; }

}  // namespace dm
}  // namespace detail
}  // namespace census
