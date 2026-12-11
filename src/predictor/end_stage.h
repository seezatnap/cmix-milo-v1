// Semantic end stage and final probability blend.
#ifndef NEIF_PREDICTOR_END_STAGE_H
#define NEIF_PREDICTOR_END_STAGE_H

#include <cstdint>
#include <vector>

#include "pmem.h"
#include "sources.h"
#include "sem_irls.h"

namespace neif {
namespace pred {

// Per-bit inputs assembled by the predictor at Predict time.
struct EndBitInputs {
  int bitctx = 1, bitpos = 0;
  float tf_p = 0.5f, fw_p = 0.5f;   // slot bit probabilities
  float ppmd_x = 0.0f;              // PPMd layer-0 input (logit)
  float aux_x = 0.0f;               // text model final prediction (logit)
  bool skipped = false;             // adaptive depth skipped this bit
  // SEMCACHE per-kind masses consistent with the prefix, split by next bit
  double main_logit = 0.0, main_mass = 0.0;
  bool sem_any = false;
  float m0[7] = {0, 0, 0, 0, 0, 0, 0}, m1[7] = {0, 0, 0, 0, 0, 0, 0};
};

// Readout of one mass kind: log((m1/T+0.01)/(m0/T+0.01)), c = (m0+m1)/T;
// zero when there is no consistent mass.
void SemKindReadout(const SemByteInfo* info, const EndBitInputs& b, int kind, double* x,
                    double* c);
// Fill b.m0/m1 for partial byte b.bitctx.
void SemSplitMasses(const SemByteInfo* info, EndBitInputs* b);

// The default combines a 64-cell, full-covariance logistic fit with a
// 2,048-cell AdaGrad expert, a context gate and four top-neighbour feature
// tables. Spec() retains the three historical AdaGrad experts.
struct SemEndParams {
  double lr = 0.02, lr_c = 0.004;  // AdaGrad rates for the experts and combiner
  // DECISION (w118): restored to 3000 (w086 lowered to 100 on S15 pre-w094/w098).
  // On post-w094/w098 main, g0 = 100 loses on S15 (-0.009% s0, -26 B art),
  // T1t (-0.004%, -24 B art) and T2t articles (-5 B art, -0.000% delta).
  double g0 = 3000.0;              // initial AdaGrad accumulator (spec 0)
  bool gate = true;                // lambda gate (spec: none)
  double gate_eta = 0.02;          // its AdaGrad rate
  bool legacy = false;            // preserve the requested historical AdaGrad-only reference
  static SemEndParams Spec() {
    SemEndParams p;
    p.legacy = true;
    p.g0 = 0.0;
    p.gate = false;
    return p;
  }
};

class SemEndStage {
 public:
  explicit SemEndStage(const SemEndParams& p = SemEndParams());
  // Byte start: info may be null (no neighbours).  match_byte/fw_top/ppmd_top
  // are the most probable bytes of those models (-1 none), tf_top the
  // transformer's top byte (-1 none).
  void ByteStart(uint8_t prev, const SemByteInfo* info, int match_byte, int fw_top, int ppmd_top,
                 int tf_top);
  uint32_t Correct(uint32_t p32, const EndBitInputs& b);
  uint32_t Correct(uint32_t p32, const EndBitInputs& b, double main_logit, double main_mass);
  uint64_t Resets() const { return irls_.Resets(); }
  void Learn(int bit);
  double HitRate() const { return hit_; }
  bool Active() const { return active_; }
  double GateLam() const { return active_ ? lam_[bp_][sa_] : 0.0; }

 private:
  bool Legacy() const { return prm_.legacy; }
  SemIrls irls_;
  SemCandidateModel evidence_;
  double gate_q_ = .5;
  const SemByteInfo* info_ = nullptr;
  int match_ = -1, fw_top_ = -1, ppmd_top_ = -1, tf_top_ = -1;
  int last_top_ = -1;
  bool last_had_ = false;
  double hit_ = 0.4;
  int run_ = 0;
  int prev_ = 0;
  // models
  // weights and AdaGrad accumulators per model, lazily committed; a cell gets
  // its initial row (weight 1 on feature 0) on first use (init_ flags).
  ZeroRegion w_[3], g_[3];
  std::vector<uint8_t> init_[3];
  double cw_[8][4], cg_[8][4];
  SemEndParams prm_;
  // gate
  double lam_[8][8], lg_[8][8];
  int sa_ = 0;
  double zin_ = 0.0, dz_ = 0.0, zg_ = 0.0;
  // pending
  bool active_ = false;
  int cell_[3] = {0, 0, 0};
  int bp_ = 0;
  double f_[20];
  double o_[3];
  double zc_ = 0.0;
};

// A byte row with its most probable byte (-1 none) and its sum.
struct RowStat {
  const float* row = nullptr;
  int top = -1;
  float sum = 0.0f;
};

// NOT the spec.  w050: the last stage before the coder.  One logistic row (plain SGD, rate 2e-4)
// over the stretched final probability (after the top-1 stage), the transformer slot's bit
// probability, a bias, the predictor's own output (before BITLSTM and the end stages), the slot's
// disagreement with the final probability split by sign, and the final-mixer logit.  It takes back
// what the end stages overshoot and lets the slot in once more.  S15 (transformer on), 3 samples:
// -316 / -294 / -247 B (-0.068% extrapolated); with only final + slot + bias + predictor p
// -269 / -247 / -206.  A row keyed by token class x region (previous byte class, letter run, slot 2 /
// redirect block / pages) or by bit position does worse than the single row, and keyed residual
// rows on top of it add 0..-19 B: each key sees too few bits.  work/w050/NOTES.md.
// w117 uses the post-head correction distance in place of the final-mixer logit.
// w054's keyed residual rows (W54_FB_KEY=2) were reverted in w118 (lost on T1t & T2t).
// w312: the row is fitted by online second-order logistic regression (recursive least squares on the
// Bernoulli curvature, i.e. online IRLS with forgetting) instead of plain SGD, over three more experts (fast-weight
// slot, PPMd, fxcm final) and with three rows (zone-0 pages mixed / zone-0 pages adaptive-depth skipped / other
// zones).  Per row: w (kN), P (kN x kN, the inverse curvature), P0 = kP0 I; per bit g = P x, u = x.g,
// h = max(q(1-q), kHMin), w += (y - q) g / (lam + h u), P = (P - h g g^T / (lam + h u)) / lam, the forgetting
// suspended while trace(P) >= kN kP0 (no wind-up along unexcited directions).  Plain f64 + - * / in a fixed
// order: bit-identical wherever IEEE-754 double is (no FMA contraction: -ffp-contract=off).
// Measured with FinalBlend as the last stage (81f3740 + EndGate / Top1 removed): T2o -290 / -278 B, T2t -335 B
// against the SGD row; +0.22 % run time (Zen 4 section timers, encoder and decoder alike), A+B +112 B; the 10 x 10
// state is 2.6 KB.  The fxcm match-model features of research/finalblend-irls-and-fxcm-match.md added nothing
// (shadow probe, work/w312/NOTES.md).
#ifndef W312_FB_RLS
#define W312_FB_RLS 1
#endif
// w333: the RLS row's input set (research/finalblend-rls-free-and-z.md; work/w333/NOTES.md), same 3 rows and
// constants for all: 0 = w312 (final, tf, bias, pre-head p, tf - final split +/-, correction, fw, PPMd, fxcm);
// 1 = d9_free (the split replaced by the prior-free static transformer logit free_in, 9 inputs); 2 = d10_fz (the
// split replaced by free_in and the final-mixer logit z); 3 = f_z_only (w312 + z, 11 inputs).
// Default 2 REPLACES the feature set of the merged w312 row (set 0 keeps it, byte-identical to 74cbd711): on
// 74cbd711 T2o -748 / -732 B, T2t -1,361 B (all 24 eighths negative in the shadow screen), A+B +8 B, FinalBlend's
// section +0.00 % of run time on Intel 6/85, +0.04 % on AMD 25/1 (section timers); 8e9-step replay stable,
// x86-64 = arm64 state hashes (work/w333/NOTES.md).
#ifndef W333_FB_SET
#define W333_FB_SET 2
#endif
class FinalBlend {
 public:
  FinalBlend();
  // tf_live: the transformer slot has a live row (tf_p is its bit probability); pr: the
  // predictor probability before the bit head; head_p32: after its adjustment, before
  // SEMCACHE and top-1. The preceding blend used the final-mixer logit z.
  // w312: fw_live / fw_p the fast-weight slot, ppmd_x / aux_x the PPMd and fxcm-final logits, row 0..2.
  // w333: free_x the prior-free static transformer logit on mixed bits (0 elsewhere); z (0 on non-mixed bits).
  uint32_t Correct(uint32_t p32, bool tf_live, float tf_p, float pr, float z, uint32_t head_p32,
                   bool fw_live, float fw_p, float ppmd_x, float aux_x, int row, float free_x);
  void Learn(int bit);

 private:
#if W312_FB_RLS
  static constexpr int kN = W333_FB_SET == 1 ? 9 : (W333_FB_SET == 3 ? 11 : 10), kRows = 3;
  double w_[kRows][kN], P_[kRows][kN * kN], f_[kN];
  int row_ = 0;
#else
  static constexpr int kN = 7;
  double w_[kN], f_[kN];
#endif
  double q_ = 0.5;
};

}  // namespace pred
}  // namespace neif

#endif
