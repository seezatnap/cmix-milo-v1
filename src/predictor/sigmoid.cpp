#include "sigmoid.h"
#include "simd.h"

#include <cstdlib>

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace neif {
namespace pred {

float Sigmoid::table_[2945];
bool Sigmoid::init_ = false;

PRED_COLD float Sigmoid::LogitBase(double p) {
  double s = p * 100001.0;
  int idx = s < 0.0 ? 0 : (s >= 100000.0 ? 100000 : (int)s);
  // The bin centre is formed in single precision; this is what makes the two
  // bounds asymmetric (-0x1.86983p+3 / +0x1.868cfep+3), reverse-engineered
  // from the constants the spec quotes.
  float c = ((float)idx + 0.5f) / 100001.0f;
  double cd = (double)c;
  return (float)dm::Log(cd / (1.0 - cd));
}

PRED_COLD void Sigmoid::Init() {
  if (init_) return;
  if (LogitBase(0.0) != kStretchLo || LogitBase(1.0) != kStretchHi) Fatal(610);
  for (int i = 0; i < 2945; i++) {
    uint32_t lb = (uint32_t)(i + 13184) << 16;
    uint32_t ub = (uint32_t)(i + 13184 + 1) << 16;
    float l, u;
    std::memcpy(&l, &lb, 4);
    std::memcpy(&u, &ub, 4);
    double c = 0.5 * ((double)l + (double)u);
    table_[i] = (float)dm::Log(c / (1.0 - c));
  }
  table_[2944] = 0.0f;  // x == 0.5 exactly
  init_ = true;
}

}  // namespace pred
}  // namespace neif
