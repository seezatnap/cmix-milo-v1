// stages.h - small per-bit stages: adaptive-depth pre-stage, the Bayesian
// four-expert term, the SSE (two interpolating tables + two integer mixers)
// and the SSE/mixer blend.
#ifndef NEIF_PREDICTOR_STAGES_H
#define NEIF_PREDICTOR_STAGES_H

#include <cstdint>
#include <vector>

#include "pmem.h"
#include "simd.h"

namespace neif {
namespace pred {

// ------------------------------------------------------------ adaptive depth
// Online logistic regression over 32 features (constant 1, column 0, the
// auxiliary input, columns 532..560), AdaGrad rate 0.01, eps 1e-8.
class AdaptiveDepth {
 public:
  static constexpr int kFeatures = 32;
  static constexpr int kMax = 64;
  static constexpr float kThreshold = 7.0f;  // 7000 per mille
  AdaptiveDepth();
  // f: kFeatures values (padded to 64 with zeros internally)
  float Predict(const float* f);  // returns z (clamped to +-30); P = Prob()
  float Prob() const { return p_; }
  float Logit() const { return z_; }
  bool Skip() const { return z_ > kThreshold || z_ < -kThreshold; }
  void Update(int bit);

 private:
  alignas(64) float w_[kMax];
  alignas(64) float g2_[kMax];
  alignas(64) float f_[kMax];
  float z_ = 0.0f, p_ = 0.5f;
};

// ------------------------------------------------------------- Bayesian term
// Four experts (transformer slot, fast-weight slot, PPMd, text-model final),
// each the logistic of its stretched value clamped to [1e-6, 1-1e-6]; posterior
// weights with fixed share 0.01; contributes w * logit(mixture) to z.
class BayesTerm {
 public:
  BayesTerm();
  // st: the four stretched expert values.  Returns w*s.
  float Predict(const float st[4]);
  // e: final error (logistic(z) - bit), main_steps: step counter of the main
  // final row (for the unscaled staircase).
  void Update(float e, int bit, uint64_t main_steps);
  float S() const { return s_; }
  float W() const { return w_; }

 private:
  // Decision: the normalised posterior weights are kept directly instead of
  // as logarithms (softmax of log-weights after renormalisation and fixed
  // share is the identity up to rounding); this removes 12 transcendental
  // calls per bit and is the same mathematics.
  double wk_[4];
  double pk_[4];
  float s_ = 0.0f;
  float w_ = 0.0f;
};

// ------------------------------------------------------------------ the SSE
// After Shelwien's mod_ppmd SSE, 15-bit integer arithmetic on P(bit==0).
class Sse {
 public:
  Sse();
  ~Sse();
  Sse(const Sse&) = delete;
  Sse& operator=(const Sse&) = delete;
  // p1: probability of a 1 (logistic of the final-mixer logit).  Returns the
  // refined probability of a 1.
  float Predict(float p1);
  void Update(int bit);        // learn, then advance the context
  void ContextOnly(int bit);   // only advance the context (skipped/forced)

  // 15-bit stretch / squash (base-2 log-odds, 1024 per unit, centre 16384)
  static int Stretch(int p) { return stretch_[p]; }
  static int Squash(int s) { return squash_[s]; }

 private:
  void Advance(int bit);
  static int Extrap(int s, int c);
  static void InitTables();
  static int16_t stretch_[32768];
  static int16_t squash_[32768];
  static bool tables_;

  // context
  int j_ = 1, pc_ = 0;
  uint32_t ffl_ = 0;
  // tables
  // 8 slots per row (7 knots used).  INTEGRATOR edit (memory scaling): rows
  // get their initial knots on first use (slot 7, never read as a knot, marks
  // an initialised row) instead of initialising all 6.3M rows at start-up.
  // Predictor edit (memory scaling, round 2): the rows of one byte context
  // (class, flag history, previous byte) form a 4 KB block; blocks are placed
  // in a lazily committed arena in order of first use, so a run makes only
  // the blocks it uses resident, densely (a direct layout touches one page
  // per context).  The mixer weights are stored as offsets from their
  // initial values in zero-filled lazy memory.  Values read are unchanged.
  struct Blocks {
    // sub-blocks of 16 rows (256 bytes): a byte's path through the partial
    // byte touches 5 of the 16 sub-blocks of its context
    ZeroRegion arena;
    ZeroRegion idx;  // per (context, row/16): sub-block number + 1, 0 = none
    int n = 0;
    void Init(int contexts) {
      arena.Reserve((size_t)contexts * 256 * 8 * sizeof(uint16_t));
      idx.Reserve((size_t)contexts * 16 * sizeof(int32_t));
      n = 0;
    }
    inline uint16_t* Row(int ctx, int r) {
      int32_t& e = idx.As<int32_t>()[ctx * 16 + (r >> 4)];
      if (e == 0) {
        e = ++n;
        if (n == 8192) arena.AdviseHuge();  // 2 MB of sub-blocks in use
      }
      return arena.As<uint16_t>() + ((size_t)(e - 1) * 16 + (r & 15)) * 8;
    }
  };
  Blocks t1_, t2_;
  ZeroRegion m1_, m2_;  // int32 offsets from 16384+7649 / 16384+2561
  uint16_t* r1_ = nullptr;
  uint16_t* r2_ = nullptr;
  // pending state of the last Predict
  uint32_t im1_ = 0, im2_ = 0;
  int k1_ = 0, f1_ = 0, k2_ = 0, f2_ = 0;
  int v1_ = 0, v2_ = 0;
  int x1_ = 0, y1_ = 0, mo1_ = 0, x2_ = 0, y2_ = 0, mo2_ = 0;
};

// SseMix: logistic(0.4*logit(clamp(p_sse, 1e-6)) + 0.6*z), double precision.
// (The spec's blend; replaced by EndMix below, kept for reference/tests.)
float SseBlend(float p_sse, float z);

// ------------------------------------------------------------------ EndMix
// NOT the spec (spec: the fixed 0.4/0.6 SseBlend).  Hill-climb w003: the
// fixed blend under-weights the SSE (best fixed weights are 1.2/-0.2), and
// the final probability is mis-calibrated after a surprise: once a bit of
// the current byte (or the previous byte) was coded expensively, the models
// that predicted the wrong byte stay wrong for the rest of it.  EndMix
// replaces the blend by
//   * four interpolating APMs on the final logit z (24 intervals over +-9),
//     each in a context that includes the "coding cost" state:
//       cur  = cost of the current byte's bits so far (4 classes)
//       prev = cost of the previous byte (4 classes),  ec = prev*4 + cur
//     contexts: (ec8, last byte, partial byte), (cur, word-flag selector),
//     (per-bit miss history, partial byte), (ec8, PPMd logit bucket, partial
//     byte); ec8 = (prev >= 2) * 4 + cur;
//   * two small mixers over [z, logit(sse), pre-stage logit, text-model
//     logit, PPMd logit, the four APM logits], weight sets selected by bit
//     position and by (ec, bit position), outputs averaged in the logit
//     domain.
// The same cost state also keys the final mixer's add row (predictor.cpp).
// Measured offline on per-bit traces of the three T1 corpora and confirmed by
// real runs (work/w003/NOTES.md): T1 -0.30%, transformer off.  Double
// precision, own exp/log, no fused operations: encoder and decoder compute
// identical values.
// Memory: lazily committed, at most 76.2 MB (52.4 + 13.1 + 6.6 + 4.1), paid
// for by the old SSE's tables (2 flag-history bits instead of 4: -76.7 MB).
class EndMix {
 public:
  static constexpr int kNB = 24;       // intervals per APM row
  static constexpr int kKnots = kNB + 1;
  static constexpr int kApms = 4;
  static constexpr int kIn = 5 + kApms;
  EndMix();
  // z: final-mixer logit; p_sse: SSE output P(1); adz: pre-stage logit; aux:
  // text model final logit; ppmd: PPMd column (stretched); wf: mixer selector
  // 9 (word flags x 256 + partial byte).  Returns P(1).
  float Predict(float z, float p_sse, float adz, float aux, float ppmd, uint32_t wf);
  void Update(int bit);        // learn, then advance the context
  void ContextOnly(int bit);   // only advance the context (skipped/forced)
  // cost state of the bit about to be predicted: cur (0..3), prev*4+cur (0..15)
  int Cur() const { return prod_ > 0.9330329915368074 ? 0 : (prod_ > 0.5 ? 1 : (prod_ > 0.125 ? 2 : 3)); }
  int CostCtx() const { return (int)prev_ * 4 + Cur(); }
  float SseLogit() const { return (float)x_[1]; }
  double O1() const { return o1_; }
  double O2() const { return o2_; }

 private:
  void Advance(int bit);
  // Hill-climb w019 (memory): rows sit in a lazily committed arena in order
  // of first use (idx: row number + 1 per context, 0 = never used), so a run
  // makes resident only the rows it uses, densely; the direct layout touched
  // one 4 KB page per 100-byte row (w003: +62 MB resident at T1).  Rows exist
  // only for contexts that are coded on the mixer path, i.e. at branching
  // nodes of the alphabet's bit tree (207 of 255 partial bytes for the
  // 208-value alphabet).  Values read are unchanged (bit-identical).
  struct Apm {
    ZeroRegion mem;        // rows of kKnots uint32: probability (22 bits) << 10 | count
    ZeroRegion idx;        // int32 per context
    int32_t n = 0;         // rows in use
    void Reserve(size_t contexts) {
      mem.Reserve(contexts * kKnots * sizeof(uint32_t));
      idx.Reserve(contexts * sizeof(int32_t));
    }
    uint32_t* row = nullptr;
    int lo = 0;
    double w = 0.0;
  };
  double ApmPredict(Apm& a, uint32_t ctx, double pos);
  void ApmUpdate(Apm& a, int bit);
  Apm apm_[kApms];

  uint32_t init_[kKnots];
  double recip_[256];
  double w_bp_[8][kIn];
  double w_ec_[128][kIn];
  double* r1_ = nullptr;
  double* r2_ = nullptr;
  double x_[kIn];
  double o1_ = 0.0, o2_ = 0.0, pf_ = 0.5;
  // context
  int j_ = 1, bitpos_ = 0, c1_ = 0;
  uint32_t miss_ = 0;    // per-bit miss history (mixer-path bits)
  uint32_t prev_ = 0;    // cost class of the previous byte
  double prod_ = 1.0;    // probability given to the current byte's bits so far
};

}  // namespace pred
}  // namespace neif

#endif
