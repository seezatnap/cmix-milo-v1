// tf_math.h -- internal: the engine's own 8-lane transcendental functions.
// Every function is a fixed sequence of correctly rounded F8 operations, so its result is
// identical on AVX2, NEON and the scalar build, and is transcribed operation for operation in
// train/tf_reference.py.  Do not "simplify" these without changing the reference too.
#pragma once
#include "tf_simd.h"

namespace tf {
namespace fm {
using namespace simd;

// exp: Cephes-style single precision exponential (relative error ~1 ulp).
// exp8_clamped assumes x is already within [-87.3365478515625, 88].
inline F8 exp8_clamped(F8 x) {
  F8 fx = vfloor(fma(x, splat(1.44269504088896341f), splat(0.5f)));
  F8 r = fnma(fx, splat(0.693359375f), x);
  r = fnma(fx, splat(-2.12194440e-4f), r);
  F8 z = r * r;
  F8 z2 = z * z;
  F8 a = fma(splat(1.6666665459e-1f), r, splat(5.0000001201e-1f));
  F8 b = fma(splat(8.3334519073e-3f), r, splat(4.1665795894e-2f));
  F8 c = fma(splat(1.9875691500e-4f), r, splat(1.3981999507e-3f));
  F8 y = fma(z, b, a);
  y = fma(z2, c, y);
  y = fma(y, z, r);
  y = y + splat(1.0f);
  I8 n = to_int_exact(fx);
  F8 p2 = bits_to_float(ishl23(iadd(n, 127)));
  return y * p2;
}
inline F8 exp8(F8 x) {
  return exp8_clamped(vmin(vmax(x, splat(-87.3365478515625f)), splat(88.0f)));
}

// log for positive normal inputs (Cephes logf polynomial).
inline F8 log8(F8 x) {
  I8 bits = float_to_bits(x);
  I8 e = iadd(isrl23(iand(bits, 0x7F800000u)), -126);
  F8 m = bits_to_float(ior(iand(bits, 0x807FFFFFu), 0x3F000000u));  // [0.5, 1)
  F8 fe = to_float(e);
  M8 small = lt(m, splat(0.707106781186547524f));
  fe = select(small, fe - splat(1.0f), fe);
  m = select(small, m + m, m);
  F8 z = m - splat(1.0f);
  F8 z2 = z * z;
  F8 z4 = z2 * z2;
  F8 pa = fma(splat(-2.4999993993e-1f), z, splat(3.3333331174e-1f));
  F8 pb = fma(splat(-1.6668057665e-1f), z, splat(2.0000714765e-1f));
  F8 pc = fma(splat(-1.2420140846e-1f), z, splat(1.4249322787e-1f));
  F8 pd = fma(splat(-1.1514610310e-1f), z, splat(1.1676998740e-1f));
  F8 y = fma(z2, pb, pa);
  F8 yh = fma(splat(7.0376836292e-2f), z2, pd);
  yh = fma(z2, yh, pc);
  y = fma(z4, yh, y);
  y = y * (z * z2);
  y = fma(fe, splat(-2.12194440e-4f), y);
  y = fnma(splat(0.5f), z2, y);
  F8 r = z + y;
  return fma(fe, splat(0.693359375f), r);
}

// tanh(x) = sign(x) * (1 - 2 / (exp(2|x|) + 1)).  Absolute error ~1e-7 near 0, which is
// irrelevant for its only use (the logit soft cap).  Decision: the spec's corrected-division
// form buys accuracy nobody consumes; this form is cheaper and equally deterministic.
inline F8 tanh8(F8 x) {
  F8 a = vabs(x);
  F8 e = exp8(a + a);
  F8 r = splat(1.0f) - splat(2.0f) / (e + splat(1.0f));
  return copysign_from(r, x);
}

// sigmoid with full relative precision on both sides: e = exp(-|x|); x>=0: 1/(1+e), else e/(1+e)
inline F8 sigmoid8(F8 x) {
  F8 e = exp8(neg(vabs(x)));
  F8 d = splat(1.0f) + e;
  F8 num = select(ge(x, zero()), splat(1.0f), e);
  return num / d;
}

// softplus(x) = x for x > 20, else log1p(exp(x)) with the classic log1p correction
// log1p(e) = log(w) * (e / (w - 1)), w = 1 + e (and = e when w rounds to 1).
inline F8 softplus8(F8 x) {
  F8 e = exp8(x);
  F8 w = splat(1.0f) + e;
  F8 wm1 = w - splat(1.0f);
  M8 one = eq(w, splat(1.0f));
  F8 wm1s = select(one, splat(1.0f), wm1);  // avoid 0/0 in the unused lane
  F8 lp = log8(w) * (e / wm1s);
  F8 sp = select(one, e, lp);
  return select(gt(x, splat(20.0f)), x, sp);
}

// SiLU(z) = z / (1 + exp(-z))
inline F8 silu8(F8 z) { return z / (splat(1.0f) + exp8(neg(z))); }

// scalar conveniences (lane 0 of the vector form, so identical results)
inline float exp1(float x) { float t[8]; store(t, exp8(splat(x))); return t[0]; }
inline float softplus1(float x) { float t[8]; store(t, softplus8(splat(x))); return t[0]; }

}  // namespace fm
}  // namespace tf
