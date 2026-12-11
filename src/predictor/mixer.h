// mixer.h - layer-0 mixer bank (20 chained mixers over the 563-column row),
// the column preconditioner and the two final-mixer weight stores.
#ifndef NEIF_PREDICTOR_MIXER_H
#define NEIF_PREDICTOR_MIXER_H

#include <cstddef>
#include <cstdint>

#include "pmem.h"
#include "simd.h"

namespace neif {
namespace pred {

constexpr int kL0Cols = 563;
constexpr int kL0Pad = 568;     // row padded to a multiple of 8
constexpr int kL0Vec = 560;     // columns done by the 8-lane kernel; 560..562 scalar
constexpr int kNumL0 = 20;
// HILL-CLIMB (w016) switch: layer-0 selector 16 keyed by the word-code structure (predictor.h).
#ifndef PRED_SEL16_CODE
#define PRED_SEL16_CODE 1
#endif
// HILL-CLIMB (w026): step multiplier of the layer-0 cascade weights (spec: 1, the same update
// scalar as the main weights).  The main weights step with the RMS-preconditioned row (Precond),
// the <= 19 cascade inputs (earlier mixers' logits) with their raw values, so the cascade learned
// far slower than the main row: in-run shadow banks (work/w026) gave, in z log-loss on T1 s0,
// x2 -0.042%, x4 -0.099%, x8 -0.162%, x0.5 +0.036%.  1 = spec.
#ifndef PRED_CASC_STEP
#define PRED_CASC_STEP 8
#endif
// HILL-CLIMB (w026) switches, both on by default:
//  PRED_PRECOND_GRAD: the preconditioner's power estimate v tracks the squared GRADIENT column
//    (e*x)^2 instead of x^2 (an Adagrad/RMSprop-like scale, still one array shared by all mixers
//    and weight sets): columns that are large where the mixer is wrong get smaller steps.
//  PRED_CASC_NORM: the cascade inputs are stepped with their own RMS normalisation (power EMA per
//    earlier mixer, window 16,384 bits, factor sqrt(mean)/sqrt(power) clamped to [1/32, 32]),
//    like the main row (Precond); spec: raw clamped outputs.
#ifndef PRED_PRECOND_GRAD
#define PRED_PRECOND_GRAD 1
#endif
#ifndef PRED_CASC_NORM
#define PRED_CASC_NORM 1
#endif
// HILL-CLIMB (w029): count-based step of the final-mixer rows: the spec step (rate 0.0003, gain 5,
// staircase) times lo + (hi - lo) * n0 / (n0 + n), n = the row's own visit count (an integer in
// column 31, which no weight uses; zero on creation and on replacement), hi = 2, lo = 0.5 (percent
// below): new rows learn faster, trained rows slower.  With the cascade stepping 8x faster (w026)
// the final rows were over-stepped.  In-run shadow banks (work/w029), z log-loss vs HEAD: T1 s0
// -0.034%, T2 -0.035% (a plain x0.7 / x0.5 gains less: -0.022 / -0.024% at T2, and loses in the
// last quarter of T2).  Real: T1t -0.021%, T2 -0.026%.  0 = off (spec).
#ifndef PRED_FIN_CNT_N0
#define PRED_FIN_CNT_N0 1024
#endif
#ifndef PRED_FIN_CNT_HI_PCT
#define PRED_FIN_CNT_HI_PCT 200
#endif
#ifndef PRED_FIN_CNT_LO_PCT
#define PRED_FIN_CNT_LO_PCT 50
#endif
// HILL-CLIMB (w046): step of the final rows' weight on the transformer slot (l1[21]) in percent
// of the common final-row step (100 = spec).  The transformer column became much sharper with the
// spec match channel (w040), and the final rows over-react to it: S15 (three samples, transformer
// on), enwik9-extrapolated delta: 20% -0.020, 10% -0.033, 5% -0.038 (3/3: -0.035/-0.049/-0.031),
// 0% -0.032.  Raising the layer-0 step of column 559 instead gains too (x32 -0.036) but the two do
// not add.  work/w046/NOTES.md.
#ifndef PRED_FIN_TF_STEP_PCT
#define PRED_FIN_TF_STEP_PCT 5
#endif
// w341 (research/l1-free-tf-padding-slot.md; work/w341/NOTES.md): the final rows get a 25th input, the
// prior-free static transformer logit free_in_ (Predictor; also BITLSTM slot 82), in column 24 of the
// 32-float record (unused padding until now; zero on creation).  Its weight steps at W341_L1_FREE_STEP_PCT
// percent of the common final-row step (column 21, the same head with the PPMd prior, steps at 5 %: w046;
// L1t: 5 / 25 / 100 / 200 / 400 % = -47 / -80 / -103 / -109 / -104 B, a plateau from 100 %).
// On e15b0d3e: T2o -101 / -150 B, T2t -387 B; on 623d39ad's predictor: T2o +1 / -182, T2t -401 B; A+B +74 / -71 B
// (packing noise), +0.002 % instructions, no memory; 8e9-step replay stable, x86-64 = arm64 state hashes
// (work/w341/NOTES.md).  0 = off (byte-identical to the build without it).
#ifndef W341_L1_FREE
#define W341_L1_FREE 1
#endif
#ifndef W341_L1_FREE_STEP_PCT
#define W341_L1_FREE_STEP_PCT 100
#endif
constexpr int kL1Cols = 24;
constexpr int kL1In = kL1Cols + (W341_L1_FREE ? 1 : 0);  // final-row inputs (l1_ length)
constexpr int kMaxRecords = 10000;

// INTEGRATOR (round 5, hill-climbing proxies, REFORGE_SCALE): the staircase
// thresholds and the record cap below are run-time values (defaults = the
// constants of the spec); SetScale divides the thresholds by 2^s and sets the
// cap.  Called before a Predictor is constructed (MixerBank reads the cap).
struct ScaleKnobs {
  // HILL-CLIMB (w002): thresholds x4 (spec: 16M/80M/400M).  The layer-0 rows were
  // under-trained late in the stream: T1 -0.100% (3 replicas), T2 -0.063%.  More
  // (x16) gains nothing further, and raising the gain instead costs the text start.
  uint64_t stair[3] = {64000000ull, 320000000ull, 1600000000ull};
  uint64_t stair_u[3] = {1000000ull, 5000000ull, 25000000ull};
  int max_records = kMaxRecords;
};
extern ScaleKnobs g_scale;
void SetScale(double div, int max_records);  // div = 1, max_records = kMaxRecords: spec

// Staircase decay of the mixer rows (inherited 1M/5M/25M thresholds x64, final
// factor 0.1).
static inline float StairDecay(uint64_t steps) {
  return steps < g_scale.stair[0] ? 1.0f
         : steps < g_scale.stair[1] ? 0.7f
         : steps < g_scale.stair[2] ? 0.3f
                                    : 0.1f;
}
// Unscaled staircase of the Bayesian weight.
static inline float StairDecayUnscaled(uint64_t steps) {
  return steps < g_scale.stair_u[0] ? 1.0f
         : steps < g_scale.stair_u[1] ? 0.7f
         : steps < g_scale.stair_u[2] ? 0.3f
                                      : 0.1f;
}

// Hash map from a 32-bit context key to a zero-initialised, 64-byte aligned
// weight record.  At most max_records records; after that unseen contexts
// share the overflow record.  The last lookup is cached.
//
// Memory: the records live in one lazily committed region reserved for
// max_records + 1 records and are handed out in creation order, so a run
// touches (makes resident) exactly the records it creates, densely.  The hash
// index starts small and doubles (rehash) as records are created; probing
// order never influences which record a key maps to, so results do not
// depend on the index size.
class WeightStore {
 public:
  WeightStore() = default;
  ~WeightStore();
  WeightStore(const WeightStore&) = delete;
  WeightStore& operator=(const WeightStore&) = delete;

  // stride: floats per record (multiple of 16).  color: the region base is
  // offset by color*256 bytes so that the rows of different mixers do not all
  // map to the same L1 sets.
  void Init(int stride, int max_records = kMaxRecords, int color = 0);
  inline void PrefetchSlot(uint32_t key) const {
    if (!has_last_ || key != last_key_)
      simd::Prefetch(slots_ + ((key * 0x9E3779B1u) >> shift_));
  }
  inline float* Resolve(uint32_t key) {
    if (has_last_ && key == last_key_) return last_rec_;
    return ResolveSlow(key);
  }
  // Lookup without side effects (no record created, cache untouched); the
  // overflow record when the key is unknown and the store is full, else null.
  const float* Peek(uint32_t key) const;
  float* Overflow() { return base_; }
  // Forget every record (index emptied, weights zeroed); the overflow record
  // and the reserved region stay.  w083: see MixerBank::ForgetRecords.
  void ForgetRecords();
  int Count() const { return count_; }
  int Stride() const { return stride_; }
  // bytes of records created so far (resident), plus the index
  size_t BytesAllocated() const {
    return (size_t)(count_ + 1) * stride_ * sizeof(float) + nslots_ * sizeof(Slot);
  }

 private:
  struct Slot {
    uint32_t key;
    int32_t idx;  // -1 empty
  };
  float* ResolveSlow(uint32_t key);
  void Grow();
  static Slot* NewSlots(size_t n);

  int stride_ = 0, max_records_ = 0, count_ = 0;
  ZeroRegion region_;
  float* base_ = nullptr;  // overflow record; record k at base_ + (k+1)*stride
  Slot* slots_ = nullptr;  // open-addressing index, nslots_ (power of 2)
  size_t nslots_ = 0;
  uint32_t mask_ = 0;
  int shift_ = 24;
  bool has_last_ = false;
  uint32_t last_key_ = 0;
  float* last_rec_ = nullptr;
};

// Column preconditioner shared by the twenty layer-0 mixers: per-column power
// estimate v (window 16,384 trained bits), factor r = sqrt(mean v)/sqrt(v)
// clamped to [1/32, 32], refreshed every 64 trained bits.
class Precond {
 public:
  Precond();
  // Update v with row x (with PRED_PRECOND_GRAD: with e*x, e = final error), refresh r if due,
  // write the scaled row xs = x*r.
  void Step(const float* x, float* xs, float e = 1.0f);
  const float* R() const { return r_; }

 private:
  alignas(64) float v_[kL0Pad];
  alignas(64) float r_[kL0Pad];
  uint64_t n_ = 0;
};

// The twenty chained layer-0 mixers.
class MixerBank {
 public:
  MixerBank();
  // Resolve (and prefetch) the record of every mixer for the current bit.
  void Prime(const uint32_t sel[kNumL0]);
  // NOT the spec (w083).  Called once, at the end of the text start: every
  // layer-0 record is forgotten, so the page text gets its own max_records
  // contexts per mixer.  Without it the metadata block, the census line and
  // the dictionary article have claimed the 10,000 records of the large
  // selectors before page 0 (S15: mixers 0 / 1 / 5 resolve 49 / 53 / 74 % of
  // the mixer-path page bits to the shared overflow record).
  void ForgetRecords();
  // Early prefetch of the rows the next bit will probably use (into L2).
  // Pure hint: nothing is created or changed.
  void PrefetchRows(const uint32_t sel[kNumL0], int lines) const;
  // Forward pass over the input row x (kL0Pad floats, 64-byte aligned).
  // Writes the clamped outputs to out[0..19] and keeps the raw outputs.
  void Forward(const float* x, float* out);
  // End-to-end gradient: gamma_i from the final rows' weights on column i.
  void Gradient(const float* fin_main, const float* fin_add, float* gamma) const;
  // Learn with final error e and the factors gamma, using the scaled row xs.
  void Learn(float e, const float* gamma, const float* xs);
  // Clear pending rows (skipped / forced bits).
  void Clear() { primed_ = false; }
  bool Primed() const { return primed_; }
  void ResetSteps() {
    for (auto& s : steps_) s = 0;
  }
  float Raw(int i) const { return raw_[i]; }
  uint64_t Steps(int i) const { return steps_[i]; }
  int Records(int i) const { return store_[i].Count(); }
  size_t BytesAllocated() const;
  static const float kBaseRate[kNumL0];
  static constexpr float kGain = 2.2f;

 private:
  WeightStore store_[kNumL0];
  float* rec_[kNumL0];
  uint64_t steps_[kNumL0];
  uint64_t learn_n_ = 0;  // trained bits (dither seed of PRED_WEIGHTS_F16)
  alignas(64) float pad_[kL0Pad];  // scratch row for padded learn groups
  float raw_[kNumL0];
  float out_[kNumL0];
  bool primed_ = false;
  int zs_ = kL0Vec, ze_ = kL0Vec;
  float learn_skip_err_ = 0.0f;
#if PRED_CASC_NORM
  float cv_[kNumL0];  // power of the cascade inputs (w026)
#endif

 public:
  // columns [s, e) are exactly zero for this bit (see mixer.cpp)
  void SetZeroRange(int s, int e);
  void SetLearnSkip(float t) { learn_skip_err_ = t; }
  int ActiveBlocks() const { return (zs_ + (kL0Vec - ze_)) / 8; }
};

// A final-mixer weight row store (24 inputs, no cascade), with its own step
// counter.  Base rate 0.0003, gain 5.0 (w029: times the count factor, PRED_FIN_CNT_N0).
class FinalRow {
 public:
  FinalRow() { store_.Init(32, g_scale.max_records); }  // INTEGRATOR (round 5): cap from SetScale
  void Prime(uint32_t key) { rec_ = store_.Resolve(key); }
  float Dot(const float* x) const;
  // w -= (rate*e*decay*gain) * x ; advances the step counter
  void Learn(float e, const float* x);
  const float* Weights() const { return rec_; }
  WeightStore& Store() { return store_; }
  uint64_t Steps() const { return steps_; }
  void ResetSteps() { steps_ = 0; }
  static constexpr float kRate = 0.0003f;
  static constexpr float kGain = 5.0f;

 private:
  WeightStore store_;
  float* rec_ = nullptr;
  uint64_t steps_ = 0;
};

}  // namespace pred
}  // namespace neif

#endif
