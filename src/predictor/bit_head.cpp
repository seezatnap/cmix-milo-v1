// bit_head.cpp - BITLSTM inference.  Island unit (precise FP, no contraction;
// all fused operations are explicit).
//
// Per bit (order fixed):
//   proj[c] = Dot8(wp[c], in, 88) + bp[c];  act = proj * logistic(proj)
//   pre[g]  = (Dot8(wx[g], act, 32) + Dot8(wh[g], h, 32)) + bg[g]
//   i,f,o = logistic(pre), cand = tanh(pre)        (8-lane avx_mathfun exp)
//   c' = fma(f, c, i*cand);  h' = o * tanh(c')
//   delta = Dot8(wo, h', 32) + bo
#include "bit_head.h"

#include <cstdlib>
#include <cstring>

#include "detmath.h"
#include "gate.h"
#include "simd.h"

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace neif {
namespace pred {

using namespace simd;

// Keep one out-of-line copy of Logistic8/Tanh8 so -O2 does not duplicate Exp8 6x in ForwardFull.
static __attribute__((noinline)) V8 BhLog8(V8 x) { return Logistic8(x); }
static __attribute__((noinline)) V8 BhTanh8(V8 x) { return Tanh8(x); }

void BitHead::Project() {
  // proj[r] = sum over c in column order of m[r][c]*h[c] (multiply, then add).
  // Evaluated for the 32 rows at once from the transposed matrix: lane r of
  // the accumulators performs exactly the scalar sequence of row r.
  const float* hv = hidden_ ? hidden_ : zeros_;
  V8 a0 = Zero(), a1 = Zero(), a2 = Zero(), a3 = Zero();
  for (int c = 0; c < kHidden; c++) {
    const float* m = pmt_ + c * kProj;
    V8 h = Set1(hv[c]);
    a0 = Add(a0, Mul(Load(m), h));
    a1 = Add(a1, Mul(Load(m + 8), h));
    a2 = Add(a2, Mul(Load(m + 16), h));
    a3 = Add(a3, Mul(Load(m + 24), h));
  }
  simd::Store(proj_, a0);
  simd::Store(proj_ + 8, a1);
  simd::Store(proj_ + 16, a2);
  simd::Store(proj_ + 24, a3);
}

// Full 32-cell, 88-input path (shipped sets): 4-row input dot + resident act/h_ gate dot.
static float ForwardFull(const float (*wp)[BitHead::kIn], const float* bp,
                         const float (*wx)[BitHead::kCells], const float (*wh)[BitHead::kCells],
                         const float* bg, const float* wo, float bo, const float* in, float* h_,
                         float* c_) {
  constexpr int C = BitHead::kCells;
  alignas(64) float act[C];
  // 4 rows at a time so `in` is loaded once per 4 rows (exact same per-row FMA order as Dot8).
  for (int c = 0; c < C; c += 4) {
    V8 a0 = Zero(), a1 = Zero(), a2 = Zero(), a3 = Zero();
    for (int j = 0; j < BitHead::kIn; j += 8) {
      V8 x = Load(in + j);
      a0 = Fma(Load(wp[c] + j), x, a0);
      a1 = Fma(Load(wp[c + 1] + j), x, a1);
      a2 = Fma(Load(wp[c + 2] + j), x, a2);
      a3 = Fma(Load(wp[c + 3] + j), x, a3);
    }
    act[c] = HSum(a0) + bp[c];
    act[c + 1] = HSum(a1) + bp[c + 1];
    act[c + 2] = HSum(a2) + bp[c + 2];
    act[c + 3] = HSum(a3) + bp[c + 3];
  }
  for (int c = 0; c < C; c += 8) {
    V8 p = Load(act + c);
    Store(act + c, Mul(p, BhLog8(p)));
  }
  alignas(64) float pre[4 * C];
  // Hold act[0..31] and h_[0..31] in 8 vector registers across all 128 gate rows.
  const V8 x0 = Load(act), x1 = Load(act + 8), x2 = Load(act + 16), x3 = Load(act + 24);
  const V8 h0 = Load(h_), h1 = Load(h_ + 8), h2 = Load(h_ + 16), h3 = Load(h_ + 24);
  for (int g = 0; g < 4 * C; g++) {
    V8 a = Fma(Load(wx[g]), x0, Zero());
    V8 b = Fma(Load(wh[g]), h0, Zero());
    a = Fma(Load(wx[g] + 8), x1, a);
    b = Fma(Load(wh[g] + 8), h1, b);
    a = Fma(Load(wx[g] + 16), x2, a);
    b = Fma(Load(wh[g] + 16), h2, b);
    a = Fma(Load(wx[g] + 24), x3, a);
    b = Fma(Load(wh[g] + 24), h3, b);
    pre[g] = (HSum(a) + HSum(b)) + bg[g];
  }
  for (int c = 0; c < C; c += 8) {
    V8 ig = BhLog8(Load(pre + c));
    V8 fg = BhLog8(Load(pre + C + c));
    V8 cg = BhTanh8(Load(pre + 2 * C + c));
    V8 og = BhLog8(Load(pre + 3 * C + c));
    V8 cn = Fma(fg, Load(c_ + c), Mul(ig, cg));
    Store(c_ + c, cn);
    Store(h_ + c, Mul(og, BhTanh8(cn)));
  }
  return Dot8(wo, h_, C) + bo;
}

// Live-extent path for smaller sets (cold: shipped sets are full).
PRED_COLD static float ForwardSparse(const float (*wp)[BitHead::kIn], const float* bp,
                                     const float (*wx)[BitHead::kCells], const float (*wh)[BitHead::kCells],
                                     const float* bg, const float* wo, float bo, int H, int nib,
                                     const uint8_t* ib, const float* in, float* h_, float* c_) {
  constexpr int C = BitHead::kCells;
  alignas(64) float act[C];
  for (int c = 0; c < H; c++) {
    V8 acc = Zero();
    for (int b = 0; b < nib; b++) {
      const int j = ib[b] * 8;
      acc = Fma(Load(wp[c] + j), Load(in + j), acc);
    }
    act[c] = HSum(acc) + bp[c];
  }
  for (int c = 0; c < H; c += 8) {
    V8 p = Load(act + c);
    Store(act + c, Mul(p, BhLog8(p)));
  }
  alignas(64) float pre[4 * C];
  for (int q = 0; q < 4; q++)
    for (int c = 0; c < H; c++) {
      const int g = q * C + c;
      pre[g] = (Dot8(wx[g], act, H) + Dot8(wh[g], h_, H)) + bg[g];
    }
  for (int c = 0; c < H; c += 8) {
    V8 ig = BhLog8(Load(pre + c));
    V8 fg = BhLog8(Load(pre + C + c));
    V8 cg = BhTanh8(Load(pre + 2 * C + c));
    V8 og = BhLog8(Load(pre + 3 * C + c));
    V8 cn = Fma(fg, Load(c_ + c), Mul(ig, cg));
    Store(c_ + c, cn);
    Store(h_ + c, Mul(og, BhTanh8(cn)));
  }
  return Dot8(wo, h_, H) + bo;
}

float BitHead::Forward(const float* in) {
  const Set* s = set_[slot_];
  if (s->h8 == kCells && s->nib == kIn / 8)
    return ForwardFull(s->wp, s->bp, s->wx, s->wh, s->bg, s->wo, s->bo, in, h_, c_);
  return ForwardSparse(s->wp, s->bp, s->wx, s->wh, s->bg, s->wo, s->bo, s->h8, s->nib, s->ib, in, h_, c_);
}

uint16_t BitHead::Adjust(uint16_t p16, const float* st, int width, float z, bool override) {
  if (width != kStage1) Fatal(614);
  // weight-set switch detection (per seen bit), executed at a window start
  int zone = gate_ ? gate_->zone : 0;
  if (slot_ == 0) {
    if (zone == 3) seen_zone3_ = true;
    else if (seen_zone3_) armed_ = true;
  } else if (slot_ == 1) {
    if (gate_ && gate_->pages >= switch_page_) armed_ = true;
  }
  if ((bits_ % kWindow) == 0) {
    // w192: the recurrent state is carried across 1,024-bit windows and reset
    // only when a new weight set takes over (research-2026 ticket 5, after
    // ex-girlfriend 2.0's README section 4; idea only, no code adopted).  The
    // weights were trained on zero-started windows; the state at a window's
    // end is in their distribution all the same.  -DPRED_BH_WINDOW_RESET
    // restores the reset at every window (the pre-w192 behaviour).
#if defined(PRED_BH_WINDOW_RESET)
    constexpr bool kResetEveryWindow = true;
#else
    constexpr bool kResetEveryWindow = false;
#endif
    bool reset = kResetEveryWindow || bits_ == 0;
    if (armed_ && slot_ < kSlots - 1) {
      slot_++;
      switch_bit_[slot_] = bits_;
      armed_ = false;
      prev_bit_ = 0.5f;
      reset = true;
    }
    if (reset) {
      std::memset(h_, 0, sizeof(h_));
      std::memset(c_, 0, sizeof(c_));
    }
  }
  // The projection only feeds a loaded set or the trace (w039: skipped in an
  // empty slot, e.g. the metadata slot of a text-only set; a set only takes
  // over at a window start, which is a block start, so both sides recompute
  // it at the same bit).
  if ((loaded_[slot_] || trace_) && (int64_t)(bits_ >> 3) != proj_block_) {
    proj_block_ = (int64_t)(bits_ >> 3);
    Project();
  }

  float p = (float)p16 / 65536.0f;
  float t = dm::LogF(p / (1.0f - p));

#if defined(PRED_BITHEAD_TRACE)
  if (trace_) TraceAdjust(p16, st, z, override, zone);
#endif

  if (!loaded_[slot_]) {
    delta_ = 0.0f;
    return p16;
  }

  // input vector (88 slots)
  int o = 0;
  for (int c = 1; c <= 22; c++) in_[o++] = st[c];
  for (int c = 24; c <= 38; c++) in_[o++] = st[c];
  in_[37] = z;
  float ts = t / 12.203f;
  in_[38] = ts;
  in_[39] = ts * ts;
  in_[40] = t > 0.0f ? 1.0f : (t < 0.0f ? -1.0f : 0.0f);
  int bp = (int)st[23];
  bp = bp < 0 ? 0 : (bp > 7 ? 7 : bp);
  for (int k = 0; k < 8; k++) in_[41 + k] = k == bp ? 1.0f : 0.0f;
  in_[49] = prev_bit_;
  for (int k = 0; k < kProj; k++) in_[50 + k] = proj_[k];
  for (int k = 0; k < 6; k++) in_[82 + k] = extra_[k];

  float d = Forward(in_);
  if (override) {
    delta_ = 0.0f;
    return p16;
  }
  d = d > 8.0f ? 8.0f : (d < -8.0f ? -8.0f : d);
  delta_ = d;
  applied_++;
  float q = dm::LogisticF(t + d);
  int r = 1 + (int)(65534.0f * q);
  r = r < 1 ? 1 : (r > 65535 ? 65535 : r);
  return (uint16_t)r;
}

void BitHead::Observe(int bit) {
#if defined(PRED_BITHEAD_TRACE)
  if (trace_ && rec_pending_) TraceObserve(bit);
#endif
  prev_bit_ = (float)bit;
  slot_bits_[slot_]++;
  bits_++;
}

}  // namespace pred
}  // namespace neif
