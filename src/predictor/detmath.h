// detmath.h - the predictor's own transcendental functions.
//
// None of these call the system maths library, so encoder and decoder (and
// builds on different C libraries) agree bit for bit.  All are pure IEEE
// double/float arithmetic compiled with -ffp-contract=off (the clang pragma
// below enforces it for this unit).  sqrt is not here: IEEE sqrt is correctly
// rounded on every target and std::sqrt compiles to the instruction.
#ifndef NEIF_PREDICTOR_DETMATH_H
#define NEIF_PREDICTOR_DETMATH_H

namespace neif {
namespace pred {
namespace dm {

// e^x.  Range reduction x = k*ln2 + r with ln2 split in two parts, then a
// fixed-order degree-13 Taylor polynomial in Horner form.  |rel err| < 2 ulp.
double Exp(double x);
// natural log, fdlibm e_log algorithm (same constants and evaluation order).
double Log(double x);
// log(1+x) with Kahan's correction (u = 1+x; log(u) * x/(u-1)).
double Log1p(double x);
double Exp2(double x);
double Log2(double x);
// float forms go through the double routines; ExpF has cut-offs at 88.8
// (returns +inf) and -104 (returns 0) as in the original.
float ExpF(float x);
float LogF(float x);
// logistic in float: 1/(1+ExpF(-x))
float LogisticF(float x);
// logistic in double: 1/(1+Exp(-x))
double Logistic(double x);
// log-odds log(p) - log1p(-p), guarded to +-40 at the extremes (end stages)
double LogOdds(double p);

}  // namespace dm
}  // namespace pred
}  // namespace neif

#endif
