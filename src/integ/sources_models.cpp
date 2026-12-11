// sources_models.cpp - models::ModelLayer as pred::ContextModelSource.
#include "integ_internal.h"

namespace integ {

static_assert(models::kNumColumns == 28, "28 context-model columns");

void ModelsSource::CopySelectors(const models::Selectors& s, pred::MixerSelectors* o) {
  uint32_t* v = o->sel;
  v[0] = s.mx9;
  v[1] = s.mx10;
  v[2] = s.recent2;
  v[3] = s.line_break;
  v[4] = s.longest_match;
  v[5] = s.mx19cxt;
  // v[6] auxiliary_context_: the predictor's
  v[7] = s.mx18;
  v[8] = s.mx7;
  v[9] = s.wordscxt;
  v[10] = s.b2streamcxt;
  v[11] = s.mx5;
  v[12] = s.mx6;
  v[13] = s.b3streamcxt;
  v[14] = s.mx8;
  v[15] = s.mx17;
  v[16] = s.mx16;
  v[17] = s.mx14;
  v[18] = s.mx15;
  // v[19] lx1_agree: the predictor's
}

void ModelsSource::Predict(const pred::BitInfo&, pred::RowWriter& row, pred::MixerSelectors& sel) {
  layer_.predict(out_);
  // The layer writes stretched values already clamped to its own bounds
  // (models::kStretchMin/Max, the same +-12.2 as the predictor's to 4
  // decimals); SetStretch re-clamps to the predictor's exact bounds.
  for (int i = 0; i < models::kNumColumns; i++) row.SetStretch(models::kLayer0Column[i], out_[i]);
  CopySelectors(layer_.selectors(), &sel);
}

void ModelsSource::Perceive(int bit, uint16_t) {
  // p16 would feed the page-surprise tracker; fxcm runs its own (see
  // FxcmExternal::useExternalSurprise), so it is not needed here.
  if (wrtcxt_src) layer_.setWrtCxt(*wrtcxt_src);
  layer_.update(bit);
}

void ModelsSource::LongestHashedMatch(int* byte, int* len) {
  models::MatchChannel m = layer_.matchChannel();
  if (m.length > 0) {
    *byte = m.byte;
    *len = m.length;
  } else {
    *byte = -1;
    *len = 0;
  }
}

void ModelsSource::TfMatchChannel(int* byte, int* len) {
#ifdef MODELS_LEGACY_TF_CHANNEL  // w040 switch: the verified channel of LongestHashedMatch
  LongestHashedMatch(byte, len);
#else
  const models::MatchChannel m = layer_.tfMatchChannel();
  *byte = m.byte;
  *len = m.length;
#endif
}

bool ModelsSource::PeekSelectors(int, pred::MixerSelectors* sel) {
  // Called at the end of Predictor::Perceive, i.e. after layer_.update():
  // selectors() already describe the next bit.
  CopySelectors(layer_.selectors(), sel);
  return true;
}

// ------------------------------------------------------------ fxcm (hot)
#ifdef INTEG_HAVE_FXCM
void FxcmSource::PredictBit() { fx_.predict(nullptr); }
void FxcmSource::PredictBitSkipMixer() { fx_.predictSkipMixer(); }
int FxcmSource::Outputs(const int16_t** raw) {
  *raw = fx_.rawPredictions();
  return fx_.activePredictions();
}
int FxcmSource::FinalP12() { return fx_.finalPrediction(); }
uint32_t FxcmSource::WordCodeCtx() { return fx_.wrtcxt(); }
int FxcmSource::RuleValue() {
  if (!rules_) return 0;
  int v = isbn_.Rule(ctx_);
  if (v) return v;
  const int nb = unit_byte_;
  if (nb < 0) return 0;
  // is the expected byte still consistent with the bits of this byte?
  const int k = 31 - __builtin_clz(unsigned(ctx_));  // bits known
  if (((nb | 256) >> (8 - k)) != ctx_) return 0;
  return 1 + ((nb >> (7 - k)) & 1);
}
void FxcmSource::Perceive(int bit) {
  fx_.update(bit);
  wrtcxt_ = fx_.wrtcxt();
  ctx_ = ctx_ * 2 + bit;
  if (ctx_ >= 256) {
    if (rules_ && !injected_) isbn_.OnByte(ctx_ - 256);
    ctx_ = 1;
  }
}
void FxcmSource::OnDecodedChar(uint8_t ch) {
  if (!rules_ || injected_) return;
  unit_.OnChar(ch);
  const int c = unit_.Next();
  // digits, '.', ',', blank are their own stream bytes (no permutation)
  unit_byte_ = (c >= 0 && dict::Permute(uint8_t(c)) == c && dict::InFrozenSet(uint8_t(c))) ? c : -1;
}
#endif

// ------------------------------------------------------------ PPMd (hot)
#ifdef INTEG_HAVE_PPMD
float PpmdSource::PredictBit() { return m_.p1(unsigned(ctx_)); }
float PpmdSource::PredictBitStretched() { return m_.predict_bit(unsigned(ctx_)); }
void PpmdSource::Perceive(int bit) {
  ctx_ = ctx_ * 2 + bit;
  if (ctx_ >= 256) {
    m_.update(uint8_t(ctx_ - 256));
    ctx_ = 1;
  }
}
const float* PpmdSource::ByteRow() { return m_.distribution(); }
#endif

}  // namespace integ
