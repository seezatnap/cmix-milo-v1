// mixer.cpp - layer-0 bank kernel, preconditioner and final rows.
//
// Order of operations (fixed, identical on every back end, see simd.h):
//  * bank dot product: per row one 8-lane FMA accumulator over columns
//    0..559, reduced by simd::HSum, then columns 560, 561, 562 added one by
//    one (multiply, then add);
//  * cascade sum: plain loop over the earlier outputs in mixer order
//    (multiply, then add), added to the main sum;
//  * weight update: fused negative multiply-add per eight columns, the last
//    three columns with a scalar fused negative multiply-add; cascade weights
//    likewise fused.
#include "mixer.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

#include "half.h"
#include "sigmoid.h"

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace neif {
namespace pred {

using namespace simd;

namespace {
inline uint32_t HashKey(uint32_t k) { return k * 0x9E3779B1u; }
}  // namespace

// ---------------------------------------------------------------- WeightStore

// every slot empty (idx -1)
PRED_COLD WeightStore::Slot* WeightStore::NewSlots(size_t n) {
  void* p = std::malloc(n * sizeof(Slot));
  if (!p) Fatal(613);
  std::memset(p, 0xff, n * sizeof(Slot));
  return (Slot*)p;
}

PRED_COLD WeightStore::~WeightStore() { std::free(slots_); }

PRED_COLD void WeightStore::Init(int stride, int max_records, int color) {
  stride_ = stride;
  max_records_ = max_records;
  count_ = 0;
  size_t off = (size_t)color * 64;  // floats
  region_.Reserve(((size_t)(max_records + 1) * stride + off) * sizeof(float));
  base_ = region_.As<float>() + off;
  std::free(slots_);
  nslots_ = 256;
  slots_ = NewSlots(nslots_);
  mask_ = 255;
  shift_ = 24;
  has_last_ = false;
}

PRED_COLD void WeightStore::Grow() {
  Slot* old = slots_;
  const size_t on = nslots_;
  nslots_ = on * 2;
  slots_ = NewSlots(nslots_);
  mask_ = (uint32_t)nslots_ - 1;
  shift_ = 32 - __builtin_ctz((unsigned)nslots_);
  PRED_NOUNROLL
  for (size_t i = 0; i < on; i++) {
    const Slot s = old[i];
    if (s.idx < 0) continue;
    uint32_t h = HashKey(s.key) >> shift_;
    while (slots_[h].idx >= 0) h = (h + 1) & mask_;
    slots_[h] = s;
  }
  std::free(old);
}

float* WeightStore::ResolveSlow(uint32_t key) {
  uint32_t h = HashKey(key) >> shift_;
  float* rec;
  for (;;) {
    const Slot& s = slots_[h];
    if (s.idx < 0) {
      if (count_ >= max_records_) {
        rec = base_;
      } else {
        slots_[h] = Slot{key, count_};
        rec = base_ + (size_t)(count_ + 1) * stride_;
        count_++;
        if ((size_t)count_ * 2 > nslots_) Grow();
        // 1024 records (~2.3 MB for a layer-0 row): from here on huge pages
        // cut TLB misses without inflating small runs.
        if (count_ == 1024) region_.AdviseHuge();
      }
      break;
    }
    if (s.key == key) {
      rec = base_ + (size_t)(s.idx + 1) * stride_;
      break;
    }
    h = (h + 1) & mask_;
  }
  has_last_ = true;
  last_key_ = key;
  last_rec_ = rec;
  return rec;
}

PRED_COLD void WeightStore::ForgetRecords() {
  for (size_t i = 0; i < nslots_; i++) slots_[i].idx = -1;
  if (count_) std::memset(base_ + stride_, 0, (size_t)count_ * stride_ * sizeof(float));
  count_ = 0;
  has_last_ = false;
}

const float* WeightStore::Peek(uint32_t key) const {
  if (has_last_ && key == last_key_) return last_rec_;
  for (uint32_t h = HashKey(key) >> shift_;; h = (h + 1) & mask_) {
    const Slot& s = slots_[h];
    if (s.idx < 0) return count_ >= max_records_ ? base_ : nullptr;
    if (s.key == key) return base_ + (size_t)(s.idx + 1) * stride_;
  }
}

// DECISION (w118): w054's preconditioner floor (W54_RFLOOR=100 on cols 558/559/561) reverted;
// it won on cold S15 but reversed on T2t (-76 B raw / -94 B art / -0.003%).
// -------------------------------------------------------------------- Precond

PRED_COLD Precond::Precond() {
  for (int i = 0; i < kL0Pad; i++) {
    v_[i] = i < kL0Cols ? 1.0f : 0.0f;
    r_[i] = 1.0f;
  }
}

void Precond::Step(const float* x, float* xs, float e) {
  // v = v*(1 - 1/16384) + x*x/16384   (multiply, multiply, multiply, add);
  // then, every 64 trained bits (starting with the first), the factors r are
  // refreshed from the new v; then xs = x*r.  On the 63 bits out of 64
  // without a refresh both are done in one pass (same operations).
  const V8 c1 = Set1(1.0f - 1.0f / 16384.0f), c2 = Set1(1.0f / 16384.0f);
  const bool refresh = (n_ & 63) == 0;
  n_++;
#if PRED_PRECOND_GRAD
  // w026: v tracks (e*x)^2 (x times e, then squared); in-run shadow banks on T1 s0 (z loss):
  // -0.012% alone, -0.010% on top of the cascade step x8..x12; T2 -0.035% together with
  // PRED_CASC_NORM.
  const V8 ev = Set1(e);
#else
  (void)e;
#endif
  if (!refresh) {
    for (int j = 0; j < kL0Pad; j += 8) {
      V8 xv = Load(x + j);
#if PRED_PRECOND_GRAD
      V8 gv = Mul(xv, ev);
#else
      V8 gv = xv;
#endif
      V8 a = Mul(Load(v_ + j), c1);
      V8 b = Mul(Mul(gv, gv), c2);
      Store(v_ + j, Add(a, b));
      Store(xs + j, Mul(xv, Load(r_ + j)));
    }
    return;
  }
  for (int j = 0; j < kL0Pad; j += 8) {
#if PRED_PRECOND_GRAD
    V8 xv = Mul(Load(x + j), ev);
#else
    V8 xv = Load(x + j);
#endif
    V8 a = Mul(Load(v_ + j), c1);
    V8 b = Mul(Mul(xv, xv), c2);
    Store(v_ + j, Add(a, b));
  }
  // Decision: the mean is summed in double, in column order (the spec gives
  // the order, not the precision); the per-column factor is evaluated in
  // single precision, lane-wise (IEEE sqrt and division are exact-rounded).
  double sm = 0.0;
  for (int j = 0; j < kL0Cols; j++) sm += (double)v_[j];
  const V8 num = Set1((float)std::sqrt(sm / (double)kL0Cols + 1e-12));
  const V8 eps = Set1(1e-12f), lo = Set1(1.0f / 32.0f), hi = Set1(32.0f);
  for (int j = 0; j < kL0Pad; j += 8) {
    V8 r = Div(num, Sqrt(Add(Load(v_ + j), eps)));
    simd::Store(r_ + j, Min(Max(r, lo), hi));
  }
  for (int j = 0; j < kL0Pad; j += 8) Store(xs + j, Mul(Load(x + j), Load(r_ + j)));
}

// ------------------------------------------------------------------ MixerBank

const float MixerBank::kBaseRate[kNumL0] = {
    0.005f, 0.0005f, 0.002f, 0.0007f, 0.0005f, 0.002f, 0.0005f, 0.001f, 0.001f, 0.005f,
    0.001f, 0.001f,  0.005f, 0.001f,  0.001f,  0.005f, 0.005f,  0.005f, 0.005f, 0.005f};

// Record layout.  fp32 (default): 568 main weights, then the cascade weights.
// PRED_WEIGHTS_F16: 568 half-precision main weights in the first 1152 bytes
// (288 floats), then the fp32 cascade weights; 18-20 cache lines per record
// instead of 36-37.
#if defined(PRED_WEIGHTS_F16)
static constexpr int kMainFloats = 288;
typedef uint16_t WT;
static inline V8 LoadW(const WT* p) { return half::LoadH(p); }
static inline float GetW(const WT* p, int j) { return half::H2F(p[j]); }
#else
static constexpr int kMainFloats = kL0Pad;
typedef float WT;
static inline V8 LoadW(const WT* p) { return Load(p); }
static inline float GetW(const WT* p, int j) { return p[j]; }
#endif
static inline int CascOff() { return kMainFloats; }
static inline int StrideFor(int ncasc) {
  int s = kMainFloats + ((ncasc + 7) & ~7);
  return (s + 15) & ~15;
}

// INTEGRATOR (round 5): see mixer.h
ScaleKnobs g_scale;
PRED_COLD void SetScale(double div, int max_records) {
  static const ScaleKnobs spec;
  for (int k = 0; k < 3; k++) {
    g_scale.stair[k] = div > 1.0 ? uint64_t(double(spec.stair[k]) / div + 0.5) : spec.stair[k];
    g_scale.stair_u[k] = div > 1.0 ? uint64_t(double(spec.stair_u[k]) / div + 0.5) : spec.stair_u[k];
  }
  g_scale.max_records = max_records < 64 ? 64 : (max_records > kMaxRecords ? kMaxRecords : max_records);
}

PRED_COLD MixerBank::MixerBank() {
  std::memset(pad_, 0, sizeof(pad_));
#if PRED_CASC_NORM
  for (int i = 0; i < kNumL0; i++) cv_[i] = 1.0f;
#endif
  for (int i = 0; i < kNumL0; i++) {
    store_[i].Init(StrideFor(i), g_scale.max_records, i);
    rec_[i] = nullptr;
    steps_[i] = 0;
    raw_[i] = out_[i] = 0.0f;
  }
}

PRED_COLD size_t MixerBank::BytesAllocated() const {
  size_t s = 0;
  for (int i = 0; i < kNumL0; i++) s += store_[i].BytesAllocated();
  return s;
}

PRED_COLD void MixerBank::PrefetchRows(const uint32_t sel[kNumL0], int lines) const {
  for (int i = 0; i < kNumL0; i++) {
    const float* r = store_[i].Peek(sel[i]);
    if (!r) continue;
    for (int l = 0; l < lines; l++) __builtin_prefetch(r + 16 * l, 0, 2);
  }
}

PRED_COLD void MixerBank::ForgetRecords() {
  for (int i = 0; i < kNumL0; i++) store_[i].ForgetRecords();
  primed_ = false;
}

void MixerBank::Prime(const uint32_t sel[kNumL0]) {
  for (int i = 0; i < kNumL0; i++) store_[i].PrefetchSlot(sel[i]);
  for (int i = 0; i < kNumL0; i++) {
    float* r = store_[i].Resolve(sel[i]);
    rec_[i] = r;
    Prefetch(r);
    Prefetch(r + 16);
  }
  primed_ = true;
}

// R rows at a time share each load of the input row.  Every row keeps its own
// accumulator, so the grouping does not change any result; it only provides
// enough independent FMA chains (8 rows = 16 NEON / 8 AVX2 chains) to hide
// the FMA latency.
template <int R>
__attribute__((noinline)) static void BankDots(float* const* recf, const float* x, int s, int e, float* dot) {
  const WT* rec[R];
  for (int r = 0; r < R; r++) rec[r] = (const WT*)recf[r];
  V8 a[R];
  for (int r = 0; r < R; r++) a[r] = Zero();
  for (int j = 0; j < s; j += 8) {
    V8 xv = Load(x + j);
    for (int r = 0; r < R; r++) a[r] = Fma(LoadW(rec[r] + j), xv, a[r]);
  }
  for (int j = e; j < kL0Vec; j += 8) {
    V8 xv = Load(x + j);
    for (int r = 0; r < R; r++) a[r] = Fma(LoadW(rec[r] + j), xv, a[r]);
  }
  for (int r = 0; r < R; r++) {
    float t = HSum(a[r]);
    for (int j = kL0Vec; j < kL0Cols; j++) {
      float m = GetW(rec[r], j) * x[j];
      t = t + m;
    }
    dot[r] = t;
  }
}

// Columns [s, e) (multiples of 8) are known to be exactly zero: the inactive
// tail of the text-model outputs, which carries the neutral value 0.  Those
// blocks are skipped in the dot products and in the weight update.  This is
// bit-identical to the dense loop: an accumulator lane starts at +0 and can
// never become -0 (x + (+-0) == x for x != 0 and +0 + (+-0) == +0 under
// round-to-nearest), so adding w*0 never changes it; and w - u*0 == w for
// every weight (weights can never be -0 either: an exact cancellation yields
// +0).  (Measured with the real fxcm: about 13 of 563 inputs are zero per bit,
// scattered, so a general zero-block scan does not pay; only this known tail
// is used.)  Define PRED_NO_ZERO_SKIP to use the dense loop.
void MixerBank::SetZeroRange(int s, int e) {
#if defined(PRED_NO_ZERO_SKIP)
  s = e = kL0Vec;
#endif
  s = (s + 7) & ~7;
  e &= ~7;
  if (s > kL0Vec) s = kL0Vec;
  if (e < s) e = s;
  zs_ = s;
  ze_ = e;
}

void MixerBank::Forward(const float* x, float* out) {
  static_assert(kNumL0 == 20, "row grouping assumes 20 mixers");
  float dot[kNumL0];
  BankDots<10>(rec_, x, zs_, ze_, dot);
  BankDots<10>(rec_ + 10, x, zs_, ze_, dot + 10);
  for (int i = 0; i < kNumL0; i++) {
    const float* c = rec_[i] + CascOff();
    float cs = 0.0f;
    for (int k = 0; k < i; k++) {
      float m = c[k] * out_[k];
      cs = cs + m;
    }
    float r = dot[i] + cs;
    raw_[i] = r;
    out_[i] = Sigmoid::ClampStretch(r);
    out[i] = out_[i];
  }
}

#if defined(__clang__)
#define PRED_UNROLL _Pragma("clang loop unroll(full)")
#elif defined(__GNUC__)
#define PRED_UNROLL _Pragma("GCC unroll 20")
#else
#define PRED_UNROLL
#endif

void MixerBank::Gradient(const float* fin_main, const float* fin_add, float* gamma) const {
  // gamma_i = (main_i + add_i) + sum_{k>i} gamma_k * C_k[i], zero when mixer
  // i's raw output is outside the stretched bounds.  "Push" form: once
  // gamma_k is final it is added into every lower g_i (vector multiply, then
  // add, per lane exactly the scalar operations), so the terms of gamma_i are
  // added in descending k.  The spec leaves this order open.  Lanes >= k of
  // the last vector only see the zero padding of the cascade row (and are
  // final already).  Compact (about 300 bytes); the fully unrolled scalar
  // form spilled on x86 (16 registers for 20 accumulators) at 6.8 KB.
  alignas(32) float g[kNumL0 + 4];
  for (int i = 0; i < kNumL0; i++) g[i] = fin_main[i] + fin_add[i];
  for (int i = kNumL0; i < kNumL0 + 4; i++) g[i] = 0.0f;
  for (int k = kNumL0 - 1; k >= 0; k--) {
    const float gk = (raw_[k] < kStretchLo || raw_[k] > kStretchHi) ? 0.0f : g[k];
    gamma[k] = gk;
    const float* cw = rec_[k] + CascOff();  // k weights, zero-padded to a multiple of 8
    const V8 gv = Set1(gk);
    for (int i = 0; i < k; i += 8) simd::Store(g + i, Add(Load(g + i), Mul(Load(cw + i), gv)));
  }
}

template <int R>
static inline void LearnRows(float* const* rows, const float* us, const float* xs, int s, int e,
                             uint32_t seed) {
  V8 u[R];
  for (int r = 0; r < R; r++) u[r] = Set1(us[r]);
#if defined(PRED_WEIGHTS_F16)
  // w <- SR16(w - u*xs): the fused update in fp32, then stochastic rounding
  // to half with a dither shared by the rows of this bit (per column).
  for (int pass = 0; pass < 2; pass++) {
    const int j0 = pass ? e : 0, j1 = pass ? kL0Vec : s;
    for (int j = j0; j < j1; j += 8) {
      V8 xv = Load(xs + j);
      V8 d = half::Dither(seed, (uint32_t)j);
      for (int r = 0; r < R; r++) {
        uint16_t* h = (uint16_t*)rows[r] + j;
        half::StoreHSR(h, Fnma(u[r], xv, half::LoadH(h)), d);
      }
    }
  }
#else
  (void)seed;
  for (int j = 0; j < s; j += 8) {
    V8 xv = Load(xs + j);
    for (int r = 0; r < R; r++) Store(rows[r] + j, Fnma(u[r], xv, Load(rows[r] + j)));
  }
  for (int j = e; j < kL0Vec; j += 8) {
    V8 xv = Load(xs + j);
    for (int r = 0; r < R; r++) Store(rows[r] + j, Fnma(u[r], xv, Load(rows[r] + j)));
  }
#endif
}

void MixerBank::Learn(float e, const float* gamma, const float* xs) {
  // Speed option (changes the maths; off unless learn_skip_err_ > 0): when
  // the final error is tiny the layer-0 rows are not stepped at all (their
  // counters still advance, as for an offered bit).
  if (learn_skip_err_ > 0.0f && std::fabs(e) < learn_skip_err_) {
    for (int i = 0; i < kNumL0; i++) steps_[i]++;
    primed_ = false;
    return;
  }
  float* rows[kNumL0 + 4];
  float us[kNumL0 + 4];
  int nl = 0;
  const uint32_t seed = (uint32_t)(learn_n_++ * 0x85EBCA6Bull) ^ 0x5bd1e995u;  // dither seed (F16)
  (void)seed;
#if PRED_CASC_NORM
  // w026: the cascade inputs' own RMS preconditioner (see mixer.h); scalar, fixed order.
  // rc[k] = clamp(sqrt(mean power)/sqrt(power_k), 1/32, 32) * out_k.
  float rc[kNumL0];
  {
    const float c2s = 1.0f / 16384.0f;
    float sm = 0.0f;
    for (int k = 0; k < kNumL0; k++) {
      float a = cv_[k] * (1.0f - c2s);
      float b = (out_[k] * out_[k]) * c2s;
      cv_[k] = a + b;
      sm += cv_[k];
    }
    const float num = std::sqrt(sm / kNumL0 + 1e-12f);
    for (int k = 0; k < kNumL0; k++) {
      float r = num / std::sqrt(cv_[k] + 1e-12f);
      r = r < 1.0f / 32.0f ? 1.0f / 32.0f : (r > 32.0f ? 32.0f : r);
      rc[k] = r * out_[k];
    }
  }
  const float* cin = rc;
#else
  const float* cin = out_;
#endif
  for (int i = 0; i < kNumL0; i++) {
    float decay = StairDecay(steps_[i]);
    steps_[i]++;
    float err = e * gamma[i];
    float ru = kBaseRate[i] * err;
    if (i > 0 && std::fabs(ru) < 5e-12f) continue;
    float u = (ru * decay) * kGain;
    if (u == 0.0f) continue;  // exact no-op (w - 0*x == w)
    float* w = rec_[i];
#if defined(PRED_WEIGHTS_F16)
    {
      uint16_t* h = (uint16_t*)w;
      for (int j = kL0Vec; j < kL0Cols; j++)
        h[j] = half::F2HSR(FmaS(-u, xs[j], half::H2F(h[j])), half::DitherS(seed, (uint32_t)(j + 1024 * i)));
    }
#else
    for (int j = kL0Vec; j < kL0Cols; j++) w[j] = FmaS(-u, xs[j], w[j]);
#endif
    float* cw = w + CascOff();
#if PRED_CASC_STEP != 1
    const float uc = u * (float)PRED_CASC_STEP;  // w026: see mixer.h
#else
    const float uc = u;
#endif
    for (int k = 0; k < i; k++) cw[k] = FmaS(-uc, cin[k], cw[k]);
    rows[nl] = w;
    us[nl] = u;
    nl++;
  }
  // The main rows: groups of eight (or a final four) rows share each load of
  // the scaled row.  Every weight still gets exactly w - u*xs (one fused
  // operation), so the grouping does not change any value.  A short last
  // group is padded with the scratch row and u = 0 (only two kernel sizes
  // are instantiated).
  while (nl & 3) {
    rows[nl] = pad_;
    us[nl] = 0.0f;
    nl++;
  }
  int r0 = 0;
  for (; nl - r0 >= 8; r0 += 8) LearnRows<8>(rows + r0, us + r0, xs, zs_, ze_, seed);
  if (nl - r0 == 4) LearnRows<4>(rows + r0, us + r0, xs, zs_, ze_, seed);
  primed_ = false;
}

// ------------------------------------------------------------------- FinalRow

float FinalRow::Dot(const float* x) const {
#if W341_L1_FREE
  // w341: column 24 after the 24-column dot (fixed order; -ffp-contract=off: multiply, then add)
  return Dot8(rec_, x, kL1Cols) + rec_[24] * x[24];
#else
  return Dot8(rec_, x, kL1Cols);
#endif
}

void FinalRow::Learn(float e, const float* x) {
  float decay = StairDecay(steps_);
  steps_++;
  float u = ((kRate * e) * decay) * kGain;
#if PRED_FIN_CNT_N0 > 0
  {
    // w029: see mixer.h; float, fixed order: n0 / (n0 + n), times (hi - lo), plus lo, times u
    static_assert(kL1Cols < 32, "the visit count lives in column 31 of the 32-float row");
    uint32_t nv;
    std::memcpy(&nv, rec_ + 31, sizeof(nv));
    const uint32_t n1 = nv + (nv < 0x7fffffffu ? 1u : 0u);
    std::memcpy(rec_ + 31, &n1, sizeof(n1));
    const float fn0 = (float)PRED_FIN_CNT_N0;
    const float flo = (float)(PRED_FIN_CNT_LO_PCT / 100.0), fhi = (float)(PRED_FIN_CNT_HI_PCT / 100.0);
    u = u * (flo + (fhi - flo) * (fn0 / (fn0 + (float)nv)));
  }
#endif
  const V8 uv = Set1(u);
  for (int j = 0; j < kL1Cols; j += 8) simd::Store(rec_ + j, Fnma(uv, Load(x + j), Load(rec_ + j)));
#if W341_L1_FREE
  static_assert(kL1In <= 31, "column 24 must stay below the visit count in column 31");
  rec_[24] = rec_[24] - u * x[24];  // w341 (see mixer.h)
#endif
}

}  // namespace pred
}  // namespace neif
