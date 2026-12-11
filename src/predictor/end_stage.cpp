// end_stage.cpp - SEMCACHE end stage and top-1 path stage (double precision,
// own exp/log; island unit).
#ifndef W050_IN
#define W050_IN 63  // w050 final blend inputs: 1 final, 2 tf slot, 4 bias, 8 predictor p, 16 tf-final split, 32 z; 0 = off
#endif
#ifndef W050_LR
#define W050_LR 0.0002  // w050 final blend SGD rate
#endif
#include "end_stage.h"

#include <cmath>
#include <cstring>

#include "detmath.h"
#include "slot.h"

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace neif {
namespace pred {

namespace {
constexpr double kTwo32 = 4294967296.0;
inline double Clamp(double v, double a) { return v > a ? a : (v < -a ? -a : v); }
inline uint32_t ToP32(double p) {
  double r = p * kTwo32 + 0.5;
  if (!(r >= 1.0)) return 1u;
  if (r >= kTwo32 - 1.0) return 0xffffffffu;
  return (uint32_t)(uint64_t)r;
}
inline double FromP32(uint32_t p) { return (double)p / kTwo32; }
inline double LogOddsF(float p) { return dm::LogOdds((double)p); }
// DECISION (w098): upper age class cut at 16,384 (spec: 1,048,576).  At 3.6 MB
// ring span (T2t with ring=2^21, where >=1M is 14.2 % of calls), neighbour
// precision is flat from 256K to >=2M while dropping sharply over 2K..64K;
// cutting at 2K / 16K separates in-window (<2K), local article/cluster
// (2K..16K), and global (>=16K) at every scale.  Alone: S15 x3 -0.0019 % (3/3),
// T1t -26 B (-0.005 %), T2t -157 B (-0.005 %).
inline int AgeClass(uint32_t a) { return a < 2048 ? 0 : (a < 16384 ? 1 : 2); }
inline bool IsLetter(int c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
// Byte class of the previous byte (coder-stream form, after the byte
// permutation of ch. 4: 0x4A..0x53 and 0x58 are punctuation there).
// Decision for "bracket and bar characters": [ ] and the permuted { | } < >.
inline int ByteClass(int c) {
  if (c >= 'a' && c <= 'z') return 0;
  if (c == '[' || c == ']' || c == 0x50 || c == 0x51 || c == 0x52 || c == 0x4C || c == 0x4E)
    return 6;
  if (c >= 'A' && c <= 'Z' && !(c >= 0x4A && c <= 0x53) && c != 0x58) return 1;
  if (c >= '0' && c <= '9') return 2;
  if (c == ' ') return 3;
  if (c == '\n') return 4;
  if (c >= 0x80) return 5;
  return 7;
}
inline int RunClass(int n) {
  return n == 0 ? 0 : n <= 2 ? 1 : n <= 4 ? 2 : n <= 6 ? 3 : n <= 8 ? 4 : n <= 10 ? 5 : n <= 13 ? 6 : 7;
}
inline double Dot(const double* w, const double* f, int n) {
  double s = 0.0;
  for (int i = 0; i < n; i++) {
    double m = w[i] * f[i];
    s = s + m;
  }
  return s;
}
inline void AdaStep(double* w, double* g2, const double* f, int n, double err, double lr) {
  for (int i = 0; i < n; i++) {
    double g = err * f[i];
    g2[i] = g2[i] + g * g;
    w[i] = w[i] - lr * g / (std::sqrt(g2[i]) + 1e-6);
  }
}
}  // namespace

void SemSplitMasses(const SemByteInfo* info, EndBitInputs* b) {
  for (int k = 0; k < 7; k++) b->m0[k] = b->m1[k] = 0.0f;
  b->sem_any = false;
  if (!info || !info->has_neighbours) return;
  int j = b->bitctx, k = b->bitpos;
  for (int i = 0; i < info->n_groups; i++) {
    const SemGroup& g = info->groups[i];
    if (!InNode(g.byte, j, k)) continue;
    float* m = ((g.byte >> (7 - k)) & 1) ? b->m1 : b->m0;
    for (int q = 0; q < 7; q++) m[q] += g.m[q];
  }
  b->sem_any = (b->m0[0] + b->m1[0]) > 0.0f;
}

void SemKindReadout(const SemByteInfo* info, const EndBitInputs& b, int kind, double* x,
                    double* c) {
  *x = 0.0;
  *c = 0.0;
  if (!info || !info->has_neighbours) return;
  double T = info->total[kind];
  double m0 = b.m0[kind], m1 = b.m1[kind];
  if (!(T > 0.0) || !(m0 + m1 > 0.0)) return;
  *x = dm::Log((m1 / T + 0.01) / (m0 / T + 0.01));
  *c = (m0 + m1) / T;
}

// ---------------------------------------------------------------- SEMCACHE

PRED_COLD SemEndStage::SemEndStage(const SemEndParams& p) : prm_(p) {
  const double g0 = p.g0;
  for (int a = 0; a < 8; a++)
    for (int s = 0; s < 8; s++) {
      lam_[a][s] = 1.0;
      lg_[a][s] = 0.0;
    }
  const int cells[3] = {384, 2048, 4096};
  for (int m = 0; m < 3; m++) {
    if (!Legacy() && m != 1) continue;
    w_[m].Reserve((size_t)cells[m] * 20 * sizeof(double));
    g_[m].Reserve((size_t)cells[m] * 20 * sizeof(double));
    init_[m].assign(cells[m], 0);
  }
  for (int b = 0; b < 8; b++)
    for (int i = 0; i < 4; i++) {
      cw_[b][i] = Legacy() ? (i < 3 ? 1.0 / 3.0 : 0.0) : (i < 2 ? .5 : 0.0);
      cg_[b][i] = g0;
    }
}

void SemEndStage::ByteStart(uint8_t prev, const SemByteInfo* info, int match_byte, int fw_top,
                            int ppmd_top, int tf_top) {
  if (last_had_) hit_ += (((int)prev == last_top_ ? 1.0 : 0.0) - hit_) / 64.0;
  // letter run before the byte about to be coded
  run_ = IsLetter(prev) ? (run_ < 15 ? run_ + 1 : 15) : 0;
  prev_ = prev;
  info_ = info;
  match_ = match_byte;
  fw_top_ = fw_top;
  ppmd_top_ = ppmd_top;
  tf_top_ = tf_top;
  last_had_ = info && info->has_neighbours;
  last_top_ = last_had_ ? info->top_byte : -1;
  active_ = false;
}

uint32_t SemEndStage::Correct(uint32_t p32, const EndBitInputs& b) {
  double x, c;
  SemKindReadout(info_, b, 0, &x, &c);
  return Correct(p32, b, x, c);
}

uint32_t SemEndStage::Correct(uint32_t p32, const EndBitInputs& b, double x, double c) {
  active_ = false;
  if (!info_ || !info_->has_neighbours) return p32;
  // DECISION (w086): skip only when one value is at least 0.999 (spec 0.99):
  // S15 x3 tf-on -0.0011 % alone, -0.0010 % inside the w086 set (3/3).
  if (p32 <= 4294967u || p32 >= 0xffffffffu - 4294967u) return p32;
  const int j = b.bitctx, k = b.bitpos;
  bool cons = c > 0.0;
  double f[20];
  f[0] = Clamp(dm::LogOdds(FromP32(p32)), 30.0);
  f[1] = x;
  f[2] = 1.0;
  f[3] = x * c;
  f[4] = Clamp(LogOddsF(b.tf_p), 30.0);
  f[5] = Clamp(LogOddsF(b.fw_p), 30.0);
  f[6] = Clamp((double)b.ppmd_x, 30.0);
  f[7] = Clamp((double)b.aux_x, 30.0);
  double t, cc;
  SemKindReadout(info_, b, 1, &t, &cc);
  f[8] = t;
  SemKindReadout(info_, b, 2, &t, &cc);
  f[9] = t;
  {
    int nb = info_->nn_byte;
    if (nb >= 0 && InNode(nb, j, k)) {
      bool one = (nb >> (7 - k)) & 1;
      f[10] = one ? 4.6151205168412594 : -4.6151205168412594;
    } else {
      f[10] = 0.0;
    }
  }
  f[11] = x;
  SemKindReadout(info_, b, 5, &t, &cc);
  f[12] = t;
  SemKindReadout(info_, b, 6, &t, &cc);
  f[13] = t;
  int top = info_->top_byte;
  double vote = 0.0;
  if (top >= 0 && InNode(top, j, k)) vote = ((top >> (7 - k)) & 1) ? 1.0 : -1.0;
  f[14] = (top >= 0 && match_ == top) ? vote : 0.0;
  f[15] = (top >= 0 && fw_top_ == top) ? vote : 0.0;
  f[16] = (top >= 0 && ppmd_top_ == top) ? vote : 0.0;
  f[17] = cons ? x * (hit_ - 0.4) : 0.0;
  SemKindReadout(info_, b, 3, &t, &cc);
  f[18] = t;
  SemKindReadout(info_, b, 4, &t, &cc);
  f[19] = t;
  std::memcpy(f_, f, sizeof(f));

  const int agree = top >= 0 && top == tf_top_;
  const int sc = std::clamp(info_->sim_class, 1, 3);
  sa_ = cons ? sc * 2 + agree : 0;
  cell_[1] = k * 256 + prev_;
  if (Legacy()) {
    const bool whitespace = prev_ == ' ' || prev_ == '\n' || prev_ == 0x40;
    cell_[0] = k * 48 + (whitespace ? 3 : 0) + AgeClass(info_->nn_age) + sa_ * 6;
    cell_[2] = k * 512 + ByteClass(prev_) * 8 + RunClass(run_) + sa_ * 64;
  }
  bp_ = k;
  if (!Legacy()) {
    o_[0] = irls_.Predict(f_, k * 8 + sa_);
    o_[2] = 0.0;
  }
  for (int m = Legacy() ? 0 : 1; m < (Legacy() ? 3 : 2); ++m) {
    double* w = w_[m].As<double>() + (size_t)cell_[m] * 20;
    if (!init_[m][cell_[m]]) {
      w[0] = 1.0;  // "coder unchanged"
      if (prm_.g0 != 0.0) {
        double* g = g_[m].As<double>() + (size_t)cell_[m] * 20;
        for (int i = 0; i < 20; i++) g[i] = prm_.g0;
      }
      init_[m][cell_[m]] = 1;
    }
    o_[m] = Clamp(Dot(w, f_, 20), 30.0);
  }
  const double* cw = cw_[k];
  double zc = cw[0] * o_[0];
  zc = zc + cw[1] * o_[1];
  zc = zc + cw[2] * o_[2];
  zc = zc + cw[3];
  zc_ = Clamp(zc, 30.0);
  active_ = true;
  if (prm_.gate) {
    zin_ = f_[0];
    dz_ = zc_ - zin_;
    zg_ = Clamp(zin_ + lam_[k][sa_] * dz_, 30.0);
    gate_q_ = dm::Logistic(zg_);
    return ToP32(Legacy() ? gate_q_ : evidence_.Predict(zg_, *info_, j, k));
  }
  return ToP32(Legacy() ? dm::Logistic(zc_) : evidence_.Predict(zc_, *info_, j, k));
}

void SemEndStage::Learn(int bit) {
  if (!active_) return;
  if (!Legacy()) irls_.Learn(bit);
  for (int m = Legacy() ? 0 : 1; m < (Legacy() ? 3 : 2); ++m) {
    double err = dm::Logistic(o_[m]) - (double)bit;
    AdaStep(w_[m].As<double>() + (size_t)cell_[m] * 20, g_[m].As<double>() + (size_t)cell_[m] * 20,
            f_, 20, err, prm_.lr);
  }
  double cf[4] = {o_[0], o_[1], o_[2], 1.0};
  double err = dm::Logistic(zc_) - (double)bit;
  AdaStep(cw_[bp_], cg_[bp_], cf, 4, err, prm_.lr_c);
  if (prm_.gate) {
    // lambda follows the gradient of the log loss of the gated output
    double g = (gate_q_ - (double)bit) * dz_;
    double& G = lg_[bp_][sa_];
    G = G + g * g;
    double& l = lam_[bp_][sa_];
    l = l - prm_.gate_eta * g / (std::sqrt(G) + 1e-9);
    l = l < 0.0 ? 0.0 : (l > 1.0 ? 1.0 : l);
  }
  if (!Legacy()) evidence_.Learn(bit);
  active_ = false;
}

// ------------------------------------------------------------- w050 final blend

#if W312_FB_RLS
#ifndef W312_LAM_PPB
#define W312_LAM_PPB 1000  // 1 - lambda in parts per billion (1000: lambda = 1 - 1e-6)
#endif
namespace {
constexpr double kFbLam = 1.0 - (double)W312_LAM_PPB * 1e-9;
constexpr double kFbP0 = 0.01, kFbHMin = 1e-4;
}  // namespace
#endif

PRED_COLD FinalBlend::FinalBlend() {
#if W312_FB_RLS
  for (int r = 0; r < kRows; r++) {
    for (int i = 0; i < kN; i++) w_[r][i] = 0.0;
    for (int i = 0; i < kN * kN; i++) P_[r][i] = 0.0;
    for (int i = 0; i < kN; i++) P_[r][i * kN + i] = kFbP0;
    w_[r][0] = 1.0;  // start as the identity on the final logit
  }
  for (int i = 0; i < kN; i++) f_[i] = 0.0;
#else
  for (int i = 0; i < kN; i++) w_[i] = f_[i] = 0.0;
  w_[0] = 1.0;
#endif
}

// w312: the RLS row compiled for size under GCC (as SemCorrect): its fully unrolled 10 x 10 loops cost
// about 0.6 KB per program at -O3.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("Os")))
#endif
uint32_t FinalBlend::Correct(uint32_t p32, bool tf_live, float tf_p, float pr, float z,
                            uint32_t head_p32, bool fw_live, float fw_p, float ppmd_x, float aux_x,
                            int row, float free_x) {
#if W312_FB_RLS
  const double xf = Clamp(dm::LogOdds(FromP32(p32)), 20.0);
  const double xt = tf_live ? Clamp(LogOddsF(tf_p), 20.0) : 0.0;
  f_[0] = xf;
  f_[1] = xt;
  f_[2] = 0.25;
  f_[3] = Clamp(LogOddsF(pr), 20.0);
  int k = 4;
#if W333_FB_SET == 0 || W333_FB_SET == 3
  (void)free_x;
  const double d = tf_live ? xt - xf : 0.0;
  f_[k++] = d > 0.0 ? d : 0.0;
  f_[k++] = d < 0.0 ? d : 0.0;
#else
  f_[k++] = Clamp((double)free_x, 20.0);
#endif
#if W333_FB_SET == 2
  f_[k++] = Clamp((double)z, 20.0);
#endif
  f_[k++] = 8.0 * (xf - Clamp(dm::LogOdds(FromP32(head_p32)), 20.0));
  f_[k++] = fw_live ? Clamp(LogOddsF(fw_p), 20.0) : 0.0;
  f_[k++] = Clamp((double)ppmd_x, 20.0);
  f_[k++] = Clamp((double)aux_x, 20.0);
#if W333_FB_SET == 3
  f_[k++] = Clamp((double)z, 20.0);
#endif
#if W333_FB_SET == 0 || W333_FB_SET == 1
  (void)z;
#endif
  row_ = row < 0 ? 0 : (row >= kRows ? kRows - 1 : row);
  q_ = dm::Logistic(Clamp(Dot(w_[row_], f_, kN), 30.0));
  return ToP32(q_);
#else
  (void)fw_live; (void)fw_p; (void)ppmd_x; (void)aux_x; (void)row; (void)free_x;
  if (!W050_IN) return p32;
  const double xf = Clamp(dm::LogOdds(FromP32(p32)), 20.0);
  const double xt = tf_live ? Clamp(LogOddsF(tf_p), 20.0) : 0.0;
  f_[0] = (W050_IN & 1) ? xf : 0.0;
  f_[1] = (W050_IN & 2) ? xt : 0.0;
  f_[2] = (W050_IN & 4) ? 0.25 : 0.0;
  f_[3] = (W050_IN & 8) ? Clamp(LogOddsF(pr), 20.0) : 0.0;
  const double d = tf_live ? xt - xf : 0.0;
  f_[4] = (W050_IN & 16) && d > 0.0 ? d : 0.0;
  f_[5] = (W050_IN & 16) && d < 0.0 ? d : 0.0;
#ifdef REFORGE_PRE_W117
  f_[6] = (W050_IN & 32) ? Clamp((double)z, 30.0) : 0.0;
#else
  // The retrained bit head supplies the anchor. Let the blend learn how much of the
  // ensuing SEMCACHE and top-1 correction to retain, using their log-odds difference.
  f_[6] = (W050_IN & 32) ? 8.0 * (xf - Clamp(dm::LogOdds(FromP32(head_p32)), 20.0)) : 0.0;
#endif
  q_ = dm::Logistic(Clamp(Dot(w_, f_, kN), 30.0));
  return ToP32(q_);
#endif
}

// w312: the RLS row compiled for size under GCC (as SemCorrect): its fully unrolled 10 x 10 loops cost
// about 0.6 KB per program at -O3.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("Os")))
#endif
void FinalBlend::Learn(int bit) {
#if W312_FB_RLS
  const double e = (double)bit - q_;
  double* w = w_[row_];
  double* P = P_[row_];
  double g[kN];
  for (int i = 0; i < kN; i++) {
    double s = 0.0;
    for (int j = 0; j < kN; j++) s = s + P[i * kN + j] * f_[j];
    g[i] = s;
  }
  double u = 0.0, tr = 0.0;
  for (int i = 0; i < kN; i++) {
    u = u + f_[i] * g[i];
    tr = tr + P[i * kN + i];
  }
  double h = q_ * (1.0 - q_);
  if (h < kFbHMin) h = kFbHMin;
  const double den = kFbLam + h * u;
  const double il = tr < kFbP0 * kN ? 1.0 / kFbLam : 1.0;
  const double c = h / den;
  for (int i = 0; i < kN; i++) {
    w[i] = w[i] + (g[i] / den) * e;
    for (int j = i; j < kN; j++) {
      const double v = (P[i * kN + j] - c * g[i] * g[j]) * il;
      P[i * kN + j] = v;
      P[j * kN + i] = v;
    }
  }
#else
  if (!W050_IN) return;
  const double e = (double)bit - q_;
#ifdef REFORGE_PRE_W117
  constexpr double global_lr = W050_LR;
#else
  // DECISION (w140): halve FinalBlend SGD rate to 5e-5 (W050_LR * 0.25) after T2t-judged
  // coordinate descent; reduces steady-state SGD variance across S15, T1t, and T2t.
  constexpr double global_lr = W050_LR * 0.25;
#endif
  for (int i = 0; i < kN; i++) w_[i] = w_[i] + global_lr * e * f_[i];
#endif
}

}  // namespace pred
}  // namespace neif
