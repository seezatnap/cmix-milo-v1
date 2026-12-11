// census_signrule.cpp - the sign rule of the census region (SPEC 5, invariants::CensusVz).
//
// Serves the control byte of the legacy rule M6 (last share of the race / age sentence:
// 0x02 = 100 % minus the others, 0x04 = one unit more, 0x05 = one unit less). It reads the
// decoded characters of the main text model, recognises the two sentences, and for the one
// stream byte behind ", and " mixes the model's probability with an adaptive probability in
// a context of sentence kind, confidence (population size) and a prediction recomputed from
// head counts. All state is integer.
#include "census.h"
#if CENSUS_LEGACY

#include <cstring>

namespace census {

namespace {
int squash(int d) {
  if (d > 2047) return 4095;
  if (d < -2047) return 0;
  static const int t[33] = {1,    2,    3,    6,    10,   16,   27,   45,   73,   120,  194,
                            310,  488,  747,  1101, 1546, 2047, 2549, 2994, 3348, 3607, 3785,
                            3901, 3975, 4022, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094};
  int w = d & 127;
  d = (d >> 7) + 16;
  return (t[d] * (128 - w) + t[d + 1] * w + 64) >> 7;
}
struct Stretch {
  short t[4096];
  Stretch() {
    int pi = 0;
    for (int x = -2047; x <= 2047; ++x) {
      int v = squash(x);
      for (int i = pi; i <= v; ++i) t[i] = (short)x;
      pi = v + 1;
    }
    for (int i = pi; i < 4096; ++i) t[i] = 2047;
  }
};
const Stretch& stretch_tab() {
  static const Stretch s;
  return s;
}
inline int stretch(int p) { return stretch_tab().t[p < 0 ? 0 : p > 4095 ? 4095 : p]; }
inline bool dig(char c) { return c >= '0' && c <= '9'; }
inline bool ends(const std::string& s, const char* x) {
  size_t l = strlen(x);
  return s.size() >= l && memcmp(s.data() + s.size() - l, x, l) == 0;
}
}  // namespace

CensusSignRule::CensusSignRule() {
  for (auto& r : q_)
    for (auto& v : r) v = 2048;
  memset(n_, 0, sizeof n_);
  for (auto& w : w_) { w[0] = 1 << 16; w[1] = 0; }
}

// number directly in front of position e of tail_ (digits, commas, one point)
static bool num_before(const std::string& t, size_t e, long& units, int& dec, size_t& b) {
  size_t i = e;
  while (i > 0 && (dig(t[i - 1]) || t[i - 1] == ',' || t[i - 1] == '.')) --i;
  if (i == e) return false;
  b = i;
  long v = 0;
  dec = -1;
  for (size_t k = i; k < e; ++k) {
    char c = t[k];
    if (c == ',') continue;
    if (c == '.') {
      if (dec >= 0) return false;
      dec = 0;
      continue;
    }
    if (v > 100000000000L) return false;
    v = v * 10 + (c - '0');
    if (dec >= 0) ++dec;
  }
  if (dec < 0) dec = 0;
  units = v;
  return true;
}

void CensusSignRule::observe_char(uint8_t ch) {
  char c = (char)ch;
  tail_ += c;
  if (tail_.size() > 96) tail_.erase(0, tail_.size() - 64);
  if (ends(tail_, "</page>")) {
    intro_pop_ = people_ = -1;
    sent_ = 0;
    shares_.clear();
    return;
  }
  if (c == '\n') {
    sent_ = 0;
    shares_.clear();
  }
  // intro population: number behind "total population of "
  if (!dig(c) && c != ',') {
    size_t e = tail_.size() - 1;
    long u;
    int d;
    size_t b;
    if (num_before(tail_, e, u, d, b) && d == 0 && b >= 20 &&
        tail_.compare(b - 20, 20, "total population of ") == 0 && intro_pop_ < 0)
      intro_pop_ = u;
  }
  if (ends(tail_, " people")) {
    size_t e = tail_.size() - 7;
    long u;
    int d;
    size_t b;
    if (num_before(tail_, e, u, d, b) && d == 0) {
      if ((b >= 10 && tail_.compare(b - 10, 10, "there are ") == 0) ||
          (b >= 11 && tail_.compare(b - 11, 11, "there were ") == 0))
        people_ = u;
    } else if (ends(tail_, "there are  people") || ends(tail_, "there were  people")) {
      people_ = intro_pop_;
    }
  }
  if (ends(tail_, "racial makeup of the ")) { sent_ = 1; bad_ = false; shares_.clear(); }
  if (ends(tail_, "population is spread out with ")) { sent_ = 2; bad_ = false; shares_.clear(); }
  if (sent_ && c == '%') {
    long u;
    int d;
    size_t b;
    if (num_before(tail_, tail_.size() - 1, u, d, b)) {
      int want = sent_ == 1 ? 2 : 1;
      if (d != want) bad_ = true;
      else if (shares_.size() < 16) shares_.push_back(u);
    }
  }
  if (sent_ && !bad_ && shares_.size() >= 4 && ends(tail_, ", and ")) {
    armed_ = true;
    int kind = sent_ == 1 ? 0 : 1;
    long full = sent_ == 1 ? 10000 : 1000;
    long pop = people_ >= 0 ? people_ : intro_pop_;
    int conf = pop < 0 ? 3 : pop < full ? 0 : pop < 4 * full ? 1 : 2;
    ctx_ = kind << 4 | conf << 2 | predict_class();
    partial_ = 1;
  }
}

int CensusSignRule::predict_class() const {
  long full = sent_ == 1 ? 10000 : 1000;  // 100 % in units of the last decimal
  long pop = people_ >= 0 ? people_ : intro_pop_;
  if (pop <= 0) return 3;
  long sum = 0, cnt = 0;
  for (long s : shares_) {
    sum += s;
    // rounded head count s / full * pop, half up, in integers
    cnt += (s * pop * 2 + full) / (2 * full);
  }
  long rest = pop - cnt;
  if (rest < 0) return 3;
  long Q = (rest * full * 2 + pop) / (2 * pop);
  long R = full - sum;
  if (Q == R) return 0;
  if (Q == R + 1) return 1;
  if (Q == R - 1) return 2;
  return 3;
}

int CensusSignRule::refine(int p12, int partial) {
  if (!armed_) return p12;
  partial_ = partial & 255;
  int st0 = stretch(p12), st1 = stretch(q_[ctx_][partial_]);
  long long dot = (long long)w_[ctx_][0] * st0 + (long long)w_[ctx_][1] * st1;
  int p = squash((int)(dot >> 16));
  last_st_[0] = st0;
  last_st_[1] = st1;
  last_p_ = p;
  return p < 1 ? 1 : p > 4095 ? 4095 : p;
}

void CensusSignRule::update(int bit) {
  if (!armed_) return;
  int err = ((bit << 12) - last_p_);
  for (int k = 0; k < 2; ++k) {
    long w = w_[ctx_][k] + ((long)last_st_[k] * err >> 14);
    if (w > (8L << 16)) w = 8L << 16;
    if (w < -(8L << 16)) w = -(8L << 16);
    w_[ctx_][k] = (int32_t)w;
  }
  uint16_t& q = q_[ctx_][partial_];
  int n = n_[ctx_][partial_];
  q = (uint16_t)(q + (((bit << 12) - (int)q) / (n + 2)));
  if (n < 255) n_[ctx_][partial_] = (uint8_t)(n + 1);
}

void CensusSignRule::byte_done() {
  armed_ = false;
  partial_ = 1;
}

}  // namespace census
#endif  // CENSUS_LEGACY
