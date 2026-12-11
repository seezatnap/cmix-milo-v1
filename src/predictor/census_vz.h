// census_vz.h - the sign rule of the census region (invariants::CensusVz):
// a small all-integer corrector of the final probability on the one "field"
// byte that follows ", and " in a racial-makeup or age-distribution sentence.
//
// Compile-time option PRED_CENSUS_VZ (default OFF).  The control bytes it
// predicts (0x02 / 0x04 / 0x05) exist only with the census owner's legacy
// number transform (CENSUS_LEGACY, also off by default); without it the rule
// still arms on plain race/age sentences where its classes carry no
// information.  Off: the predictor never calls it and census_vz.cpp compiles
// to the constructor only.  The class layout is the same either way, so
// translation units built with and without the macro still agree on
// Predictor's layout.
#ifndef NEIF_PREDICTOR_CENSUS_VZ_H
#define NEIF_PREDICTOR_CENSUS_VZ_H

#include <cstdint>

namespace neif {
namespace pred {

class CensusVz {
 public:
  CensusVz();
  // One decoded character of the text model (printable, tab, line feed).
  void FeedChar(int c);
  bool Armed() const { return armed_; }
  int Context() const { return ctx_; }
  // Replace p (mixer path only) for partial byte j.
  float Apply(float p, int j);
  void Learn(int bit);  // only after Apply
  void ByteEnd() { armed_ = false; }

  static int Squash(int d);
  static int Stretch(int p) { return stretch_[p]; }

 private:
  void ResetPage();
  void Trigger();
  bool EndsWith(const char* s) const;

  // text window
  char win_[64];
  int wn_ = 0;
  // page state
  int64_t total_ = -1, people_ = -1;
  int pop_state_ = 0;  // 0 idle, 1 "total population of" digits
  int ppl_state_ = 0;  // 0 idle, 1 digits after "there are", 2 expecting "people"
  int64_t num_ = 0;
  bool num_digits_ = false;
  // sentence
  int kind_ = -1;  // -1 none, 0 race (2 decimals), 1 age (1 decimal)
  bool bad_ = false;
  int nperc_ = 0;
  int64_t perc_[16];
  int64_t tok_ = 0;
  int tok_digits_ = 0, tok_dec_ = -1;  // tok_dec_: digits after '.', -1 no '.'
  // field
  bool armed_ = false;
  int ctx_ = 0;
  uint16_t q_[32][256];
  uint8_t n_[32][256];
  int32_t w_[32][2];
  // pending
  bool applied_ = false;
  int j_ = 1, st1_ = 0, st2_ = 0, pout_ = 2048;

  static int16_t stretch_[4096];
  static bool tables_;
};

}  // namespace pred
}  // namespace neif

#endif
