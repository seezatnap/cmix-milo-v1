// census_vz.cpp - census sign rule (SPEC ch. 5 "The sign rule of the census
// region", ch. 6).  All-integer state.
#include "census_vz.h"

#include <cstring>

#include "simd.h"

namespace neif {
namespace pred {

#if !defined(PRED_CENSUS_VZ)

CensusVz::CensusVz() {}  // the rule is compiled out (see census_vz.h)

#else

int16_t CensusVz::stretch_[4096];
bool CensusVz::tables_ = false;

int CensusVz::Squash(int d) {  // lpaq1: 33-knot interpolation, 12 bits
  static const int t[33] = {1,    2,    3,    6,    10,   16,   27,   45,   73,   120,  194,
                            310,  488,  747,  1101, 1546, 2047, 2549, 2994, 3348, 3607, 3785,
                            3901, 3975, 4022, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094};
  if (d > 2047) return 4095;
  if (d < -2047) return 0;
  int w = d & 127;
  d = (d >> 7) + 16;
  return (t[d] * (128 - w) + t[d + 1] * w + 64) >> 7;
}

PRED_COLD CensusVz::CensusVz() {
  if (!tables_) {
    int pi = 0;
    for (int x = -2047; x <= 2047; x++) {
      int v = Squash(x);
      for (int i = pi; i <= v; i++) stretch_[i] = (int16_t)x;
      pi = v + 1;
    }
    for (int i = pi; i < 4096; i++) stretch_[i] = 2047;
    tables_ = true;
  }
  for (int c = 0; c < 32; c++) {
    for (int j = 0; j < 256; j++) {
      q_[c][j] = 32768;
      n_[c][j] = 0;
    }
    w_[c][0] = 65536;  // 1.0 in 16.16
    w_[c][1] = 0;
  }
  std::memset(win_, 0, sizeof(win_));
  ResetPage();
}

PRED_COLD void CensusVz::ResetPage() {
  total_ = people_ = -1;
  pop_state_ = ppl_state_ = 0;
  kind_ = -1;
  bad_ = false;
  nperc_ = 0;
  tok_ = 0;
  tok_digits_ = 0;
  tok_dec_ = -1;
}

// One out-of-line compare (not inlined per phrase); callers test the last
// character first, so it runs only on candidate positions.
__attribute__((noinline)) bool CensusVz::EndsWith(const char* s) const {
  int n = (int)std::strlen(s);
  if (n > wn_) return false;
  PRED_NOUNROLL
  for (int i = 0; i < n; i++)
    if (win_[(wn_ - n + i) & 63] != s[i]) return false;
  return true;
}

namespace {
// round half to even of a/b, b > 0, any sign of a
int64_t DivRoundEven(int64_t a, int64_t b) {
  bool neg = a < 0;
  if (neg) a = -a;
  int64_t q = a / b, r = a % b;
  if (2 * r > b || (2 * r == b && (q & 1))) q++;
  return neg ? -q : q;
}
}  // namespace

PRED_COLD void CensusVz::Trigger() {
  const int64_t U = kind_ == 0 ? 10000 : 1000;  // 100 % in units of the last decimal
  int64_t P = people_ >= 0 ? people_ : total_;
  int conf = P < 0 ? 3 : (P < U ? 0 : (P < 4 * U ? 1 : 2));
  int pred = 3;
  if (P > 0) {
    int64_t sum_s = 0, sum_c = 0;
    for (int i = 0; i < nperc_; i++) {
      sum_s += perc_[i];
      sum_c += DivRoundEven(perc_[i] * P, U);
    }
    int64_t Q = DivRoundEven((P - sum_c) * U, P);
    int64_t E = U - sum_s;
    pred = Q == E ? 0 : (Q == E + 1 ? 1 : (Q == E - 1 ? 2 : 3));
  }
  ctx_ = (kind_ & 1) | (conf << 1) | (pred << 3);
  armed_ = true;
}

void CensusVz::FeedChar(int c) {
  win_[wn_ & 63] = (char)c;
  wn_++;
  if (wn_ > 1 << 30) wn_ = 64 + (wn_ & 63);

  if (c == '\n') {
    kind_ = -1;
    pop_state_ = ppl_state_ = 0;
  }
  if (c == '>' && EndsWith("</page>")) {
    ResetPage();
    return;
  }

  // population figures
  bool digit = c >= '0' && c <= '9';
  if (pop_state_ == 1) {
    if (digit) {
      num_ = num_ * 10 + (c - '0');
      num_digits_ = true;
    } else if (c != ',') {
      if (num_digits_ && total_ < 0) total_ = num_;
      pop_state_ = 0;
    }
  }
  if (ppl_state_ == 1) {
    if (digit) {
      num_ = num_ * 10 + (c - '0');
      num_digits_ = true;
    } else if (c == ' ') {
      ppl_state_ = 2;
    } else if (c != ',') {
      ppl_state_ = 0;
    }
  } else if (ppl_state_ == 2) {
    if (c == 'e' && EndsWith("people")) {
      people_ = num_digits_ ? num_ : total_;  // two spaces: intro population
      ppl_state_ = 0;
    } else if (!(c >= 'a' && c <= 'z') && c != ' ') {
      ppl_state_ = 0;
    }
  }
  const bool sp = c == ' ';
  if (sp && EndsWith("total population of ")) {
    pop_state_ = 1;
    num_ = 0;
    num_digits_ = false;
  }
  if (sp && (EndsWith("there are ") || EndsWith("there were "))) {
    ppl_state_ = 1;
    num_ = 0;
    num_digits_ = false;
  }

  // sentences
  if (sp && EndsWith("racial makeup of the ")) {
    kind_ = 0;
    bad_ = false;
    nperc_ = 0;
  } else if (sp && EndsWith("population is spread out with ")) {
    kind_ = 1;
    bad_ = false;
    nperc_ = 0;
  }
  if (kind_ < 0) return;
  if (digit) {
    tok_ = tok_ * 10 + (c - '0');
    tok_digits_++;
    if (tok_dec_ >= 0) tok_dec_++;
  } else if (c == '.' && tok_digits_ > 0 && tok_dec_ < 0) {
    tok_dec_ = 0;
  } else {
    if (c == '%' && tok_digits_ > 0) {
      int dec = tok_dec_ < 0 ? 0 : tok_dec_;
      if (dec != (kind_ == 0 ? 2 : 1)) bad_ = true;
      else if (nperc_ < 16) perc_[nperc_++] = tok_;
    }
    tok_ = 0;
    tok_digits_ = 0;
    tok_dec_ = -1;
  }
  // Decision: ch. 6 says the text ", and " triggers, ch. 5 says ", and " plus
  // a space; the six characters ", and " are used.
  if (sp && !bad_ && nperc_ >= 4 && EndsWith(", and ")) Trigger();
}

float CensusVz::Apply(float p, int j) {
  int p12 = (int)(p * 4096.0f);
  p12 = p12 < 0 ? 0 : (p12 > 4095 ? 4095 : p12);
  j_ = j;
  st1_ = stretch_[p12];
  st2_ = stretch_[q_[ctx_][j] >> 4];
  int64_t dot = ((int64_t)w_[ctx_][0] * st1_ + (int64_t)w_[ctx_][1] * st2_) >> 16;
  int d = dot > 2047 ? 2047 : (dot < -2047 ? -2047 : (int)dot);
  pout_ = Squash(d);
  applied_ = true;
  return (float)pout_ / 4096.0f;
}

void CensusVz::Learn(int bit) {
  if (!applied_) return;
  applied_ = false;
  uint16_t& q = q_[ctx_][j_];
  uint8_t& n = n_[ctx_][j_];
  int target = bit ? 65535 : 0;
  q = (uint16_t)((int)q + (target - (int)q) / ((int)n + 2));
  if (n < 255) n++;
  int err = (bit << 12) - pout_;
  for (int k = 0; k < 2; k++) {
    int st = k == 0 ? st1_ : st2_;
    int64_t w = (int64_t)w_[ctx_][k] + (((int64_t)st * err) >> 14);
    const int64_t lim = (int64_t)8 << 16;
    w_[ctx_][k] = (int32_t)(w > lim ? lim : (w < -lim ? -lim : w));
  }
}

#endif  // PRED_CENSUS_VZ

}  // namespace pred
}  // namespace neif
