// sigmoid.h - stretch (logit) and squash (logistic) of the predictor, and the
// layer-0 input row writer (MixerInput).
#ifndef NEIF_PREDICTOR_SIGMOID_H
#define NEIF_PREDICTOR_SIGMOID_H

#include <cstdint>
#include <cstring>

#include "detmath.h"

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace neif {
namespace pred {

// The two stretched bounds of the mixer inputs: LogitBase(0) and LogitBase(1)
// (-0x1.86983p+3 and 0x1.868cfep+3).  Verified at start-up (Sigmoid::Init).
constexpr float kStretchLo = -0x1.86983p+3f;   // about -12.2061
constexpr float kStretchHi = 0x1.868cfep+3f;   // about +12.2047
constexpr float kProbEps = 1e-6f;

class Sigmoid {
 public:
  // Builds the run-time logit table; aborts if the base logit does not give
  // exactly the two compiled-in bounds.  Idempotent, not thread-safe on first
  // call (call once before use; Predictor's constructor does).
  static void Init();

  // Base logit: quantise p to one of 100,001 bins, logit of the bin centre in
  // double.  Init-time tables only.
  static float LogitBase(double p);

  // Run-time logit: table indexed by the float bit pattern of min(p, 1-p)
  // (exponent + top 7 mantissa bits), 2,945 entries from 2^-24 to 0.5; the
  // sign is set when p > 0.5.
  static inline float Logit(float p) {
    float x = 1.0f - p;
    x = p < x ? p : x;
    uint32_t b;
    std::memcpy(&b, &x, 4);
    int32_t idx = (int32_t)(b >> 16) - 13184;
    idx = idx < 0 ? 0 : (idx > 2944 ? 2944 : idx);
    float v = table_[idx];
    float d = 0.5f - p;
    uint32_t vb, db;
    std::memcpy(&vb, &v, 4);
    std::memcpy(&db, &d, 4);
    vb ^= (db & 0x80000000u);
    std::memcpy(&v, &vb, 4);
    return v;
  }

  // Logistic used in the main path: 1/(1+expf(-x)) with the own expf.
  static inline float Logistic(float x) { return dm::LogisticF(x); }

  static inline float ClampStretch(float x) {
    return x < kStretchLo ? kStretchLo : (x > kStretchHi ? kStretchHi : x);
  }

 private:
  static float table_[2945];
  static bool init_;
};

// Writer for the layer-0 input row (MixerInput).  Sources set their columns
// through these inline setters; nothing here is virtual.
class RowWriter {
 public:
  explicit RowWriter(float* row) : row_(row) {}
  // probability of a 1: clamp to [1e-6, 1-1e-6], run-time logit (|x| <= ~13.8)
  inline void SetProb(int c, float p) {
    if (!(p == p)) p = 0.5f;  // NaN guard
    p = p < kProbEps ? kProbEps : (p > 1.0f - kProbEps ? 1.0f - kProbEps : p);
    row_[c] = Sigmoid::Logit(p);
  }
  // already stretched: clamp to the stretched bounds
  inline void SetStretch(int c, float x) { row_[c] = Sigmoid::ClampStretch(x); }
  // already stretched, taken from a pre-clamped table
  inline void SetStretchUnchecked(int c, float x) { row_[c] = x; }
  inline void SetZero(int c) { row_[c] = 0.0f; }
  inline float Get(int c) const { return row_[c]; }
  inline float* Data() { return row_; }

 private:
  float* row_;
};

}  // namespace pred
}  // namespace neif

#endif
