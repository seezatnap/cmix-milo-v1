// integ_internal.h - the source adapters of src/integ (not a public header).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "integ.h"
#include "models/models.h"
#include "predictor/sources.h"

#ifdef INTEG_HAVE_FXCM
#include "fxcm/fxcm.h"
#endif
#ifdef INTEG_HAVE_PPMD
#include "ppmd/ppmd.h"
#endif
#ifdef INTEG_HAVE_TFDRIVER
#include "tfdriver/census_feed.h"
#include "tfdriver/tfdriver.h"
#endif
#ifdef INTEG_HAVE_SEMCACHE
#include "semcache/semcache.h"  // after predictor/sources.h: defines SemCacheAdapter
#endif

namespace integ {

#ifdef INTEG_HAVE_SEMCACHE
namespace semcache = neif::semcache;
#endif

// ------------------------------------------------ ch.7 context models (28 columns)
// out28 index i -> layer-0 column models::kLayer0Column[i]
//   (0 -> 0 bracket, 1 -> 532 direct, 2..11 -> 533..542 match, 12 -> 543 grammar
//    match, 13..25 -> 544..556 indirect, 26 -> 557 run map, 27 -> 560 word label)
// Selectors (pred::MixerSelectors::sel[k] <- models::Selectors field):
//   0 mx9, 1 mx10, 2 recent2, 3 line_break, 4 longest_match, 5 mx19cxt
//   (overwritten by the predictor from the text model when one is attached),
//   7 mx18, 8 mx7, 9 wordscxt, 10 b2streamcxt, 11 mx5, 12 mx6, 13 b3streamcxt,
//   14 mx8, 15 mx17, 16 mx16, 17 mx14, 18 mx15.  [6] and [19] are the
//   predictor's own.
class ModelsSource final : public pred::ContextModelSource {
 public:
  ModelsSource(const models::Config& cfg) : layer_(cfg) {}
  void Predict(const pred::BitInfo& bi, pred::RowWriter& row, pred::MixerSelectors& sel) override;
  void Perceive(int bit, uint16_t p16) override;
  void LongestHashedMatch(int* byte, int* len) override;
  void TfMatchChannel(int* byte, int* len) override;
  void RenewWordLabel() override { layer_.resetWordLabel(); }
  bool PeekSelectors(int next_bitctx, pred::MixerSelectors* sel) override;
  models::ModelLayer& layer() { return layer_; }
  // fxcm's wrtcxt, copied into the layer before each update (its mx19cxt copy)
  const uint32_t* wrtcxt_src = nullptr;

 private:
  static void CopySelectors(const models::Selectors& s, pred::MixerSelectors* sel);
  models::ModelLayer layer_;
  alignas(64) float out_[models::kNumColumns];
};

#ifdef INTEG_HAVE_FXCM
// ------------------------------------------------ ch.8 fxcm (columns 1..531)
// fxcm output index k -> layer-0 column 1 + k.  The predictor fills 1..529
// from rawPredictions() (529 exported raw values), 530 (fxcm 529, neutral +
// identifier-exclusion delta) and 531 (fxcm 530, the final prediction) itself.
class FxcmSource final : public pred::TextModelSource {
 public:
  explicit FxcmSource(const fxcm::FxcmConfig& c) : fx_(c) {}
  double SquashRaw(int raw) override { return fxcm::rawToProbability(raw); }
  // predict(nullptr): the predictor reads the int16 raw outputs and maps them
  // through its own table, so fxcm's float export (out531, incl. the
  // linearLogit variant) is never computed.
  // (per-bit methods are defined in sources_models.cpp, the hot -O3 file)
  void PredictBit() override;
  void PredictBitSkipMixer() override;
  int Outputs(const int16_t** raw) override;
  int FinalP12() override;
  uint32_t WordCodeCtx() override;
  // ISBN / unit rule (ch.2 "Corpus invariants", ch.6 rule stages), from the
  // invariants of src/coder: the ISBN state over completed stream bytes, the
  // unit conversion over fxcm's decoded text (OnDecodedChar).  ISBN first.
  int RuleValue() override;
  void Perceive(int bit) override;
  // Rule setup: the stream form of "isbn" and of the letter x (dictionary).
  void SetupRules(const dict::Dictionary* d, const coder::Bitset256& vocab);
  // fxcm's decoded text (not injected): the unit rule.
  void OnDecodedChar(uint8_t ch);
  void SetInjected(bool on) { injected_ = on; }
  fxcm::Fxcm& fx() { return fx_; }
  const uint32_t* wrtcxt_ptr() const { return &wrtcxt_; }

 private:
  fxcm::Fxcm fx_;
  uint32_t wrtcxt_ = 0;
  int ctx_ = 1;
  bool rules_ = false, injected_ = false;
  coder::inv::IsbnState isbn_;
  coder::inv::UnitConv unit_;
  int unit_byte_ = -1;
};
#endif

#ifdef INTEG_HAVE_PPMD
// ------------------------------------------------ ch.9 PPMd (column 558 + byte row)
class PpmdSource final : public pred::ByteModelSource {
 public:
  explicit PpmdSource(const ppmd::Config& c) : m_(c) {}
  float PredictBit() override;
  // the stretched value from PPMd's integer masses (PredictorOptions::ppmd_stretched)
  bool HasStretched() const override { return true; }
  float PredictBitStretched() override;
  void Perceive(int bit) override;
  const float* ByteRow() override;
  ppmd::Model& model() { return m_; }

 private:
  ppmd::Model m_;
  int ctx_ = 1;
};
#endif

// ------------------------------------------------ gate only (no transformer)
// A TransformerSource that only publishes the gate zone of the stream units;
// its slot rows are off (neutral in a gated zone), so the predictor's
// transformer columns stay silent.
class ZoneOnlySource final : public pred::TransformerSource {
 public:
  explicit ZoneOnlySource(const pred::GateCtx* g) : g_(g) {}
  const pred::GateCtx* Gate() override { return g_; }
  const float* LastHidden() override { return zeros_; }
  pred::SlotRows InitialRows() override { return pred::SlotRows(); }
  pred::SlotRows StepByte(uint8_t, bool, const float*, int, int) override { return pred::SlotRows(); }
  void TfOnlyByte(uint8_t, const float*) override {}

 private:
  const pred::GateCtx* g_;
  float zeros_[192] = {};
};

// ------------------------------------------------ ch.11 transformer driver
// Owned by src/tfdriver/ (another engineer; header src/tfdriver/tfdriver.h).
// INTEGRATOR hook, see Pred::Pred in pred.cpp: with INTEG_HAVE_TFDRIVER the
// session builds the driver (it owns the tf::Engine), sets
// PredictorSources::tf to it and passes its last-layer MLP read
// (tf::Engine::last_key(), NOT TransformerSource::LastHidden()) to SEMCACHE.
// Without it the predictor runs with has_transformer = false.

}  // namespace integ
