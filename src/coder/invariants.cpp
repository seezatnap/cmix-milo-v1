// invariants.cpp - see invariants.h.
#include "invariants.h"

#include <cstdio>
#include <cstring>

namespace coder {
namespace inv {

bool g_injected = false;
bool g_tail = false;
int g_isbn_rule = 0;

// ---------------------------------------------------------------------------
int Squash(int d) {
  static const int t[33] = {1,    2,    3,    6,    10,   16,   27,   45,   73,   120,  194,
                            310,  488,  747,  1101, 1546, 2047, 2549, 2994, 3348, 3607, 3785,
                            3901, 3975, 4022, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094};
  if (d > 2047) return 4095;
  if (d < -2047) return 0;
  int w = d & 127;
  d = (d >> 7) + 16;
  return (t[d] * (128 - w) + t[d + 1] * w + 64) >> 7;
}

namespace {
struct StretchTable {
  short t[4096];
  StretchTable() {
    int pi = 0;
    for (int x = -2047; x <= 2047; ++x) {
      int v = Squash(x);
      for (int i = pi; i <= v; ++i) t[i] = short(x);
      pi = v + 1;
    }
    for (int i = pi; i < 4096; ++i) t[i] = 2047;
  }
};
const StretchTable& Stretches() {
  static const StretchTable s;
  return s;
}
inline bool IsDigit(int c) { return c >= '0' && c <= '9'; }
}  // namespace

int Stretch(int p) { return Stretches().t[p < 0 ? 0 : p > 4095 ? 4095 : p]; }

// ---------------------------------------------------------------------------
// IsbnState
void IsbnState::SetVocab(const Bitset256& v) {
  vocab_ = v;
  Bitset256 nd = v;
  for (int c = '0'; c <= '9'; ++c) nd.Clear(c);
  MakeForcedRow(nd, &nodigit_);
  Bitset256 x;
  x.Set(x_byte_);
  MakeForcedRow(x, &xrow_);
}

void IsbnState::SetKeyword(const uint8_t* code, int n) {
  kwn_ = n < 0 ? 0 : n > 3 ? 3 : n;
  for (int i = 0; i < kwn_; ++i) kw_[i] = code[i];
  match_ = 0;
  SetVocab(vocab_);
}

void IsbnState::OnByte(int c) {
  if (g_injected) return;
  if (due_ == 1) { due_ = (c == 0x40) ? 3 : 0; return; }
  if (due_ == 3) { due_ = 0; return; }
  if (due_ == 2) { due_ = (c == 0x20 || c == 0x2D) ? 1 : 0; return; }
  if (state_ == 1 || state_ == 2) {
    const bool digit = IsDigit(c);
    const bool sep_body = c == 0x20 || c == 0x2D || c == 0x0C;
    const bool sep_pre = sep_body || c == 0x4A || c == 0x4D || c == 0x09;
    if (state_ == 1 && seps_ == 0 && digits_ == 0 && ((c >= 'a' && c <= 'z') || c >= 0x80)) {
      state_ = 0;  // keyword continued: not the word "isbn"
    } else if (digit) {
      state_ = 2;
      seps_ = 0;
      if (++digits_ == 9) { due_ = separated_ ? 2 : 1; state_ = 0; }
      return;
    } else if ((state_ == 1 && sep_pre) || (state_ == 2 && sep_body)) {
      if (state_ == 2) separated_ = true;
      if (++seps_ > 3) state_ = 0;
      return;
    } else {
      state_ = 0;
    }
  }
  if (kwn_ == 0) return;
  if (c == kw_[match_]) {
    if (++match_ == kwn_) {
      match_ = 0;
      state_ = 1; digits_ = 0; seps_ = 0; separated_ = false;
    }
  } else {
    match_ = (c == kw_[0]) ? 1 : 0;
  }
}

int IsbnState::Rule(int ctx) const {
  const ForcedRow* r = due_ == 1 ? &nodigit_ : due_ == 3 ? &xrow_ : nullptr;
  if (!r) return 0;
  int v = r->v[ctx & 255];
  return v < 0 ? 0 : v + 1;
}

// ---------------------------------------------------------------------------
// UnitConv
namespace {
uint32_t Hash31(const char* s) {
  uint32_t h = 0;
  for (; *s; ++s) h = h * 31 + uint8_t(*s);
  return h;
}
std::string Group(const std::string& ip) {  // thousands separators
  std::string o;
  int n = int(ip.size());
  for (int i = 0; i < n; ++i) {
    o.push_back(ip[i]);
    int rest = n - 1 - i;
    if (rest > 0 && rest % 3 == 0) o.push_back(',');
  }
  return o;
}
}  // namespace

UnitConv::UnitConv() {
  // Decision: our own unit list (the spec lists the families only): factor =
  // value of one source unit in the target unit, as a fraction.
  struct U { const char* w; int64_t n, d; };
  static const U kU[] = {
      {"km", 15625, 25146}, {"kilometres", 15625, 25146}, {"kilometers", 15625, 25146},
      {"mi", 25146, 15625}, {"miles", 25146, 15625},      {"mile", 25146, 15625},
      {"m", 1250, 381},     {"metres", 1250, 381},        {"meters", 1250, 381},
      {"ft", 381, 1250},    {"feet", 381, 1250},          {"foot", 381, 1250},
      {"kg", 100000000, 45359237}, {"kilograms", 100000000, 45359237},
      {"lb", 45359237, 100000000}, {"lbs", 45359237, 100000000}, {"pounds", 45359237, 100000000},
  };
  for (const U& u : kU) units_.push_back({Hash31(u.w), u.n, u.d});
  Reset();
}

void UnitConv::Reset() {
  phase_ = 0;
  unit_ = -1;
  word_hash_ = 0;
  word_len_ = 0;
  cands_.clear();
  pos_ = 0;
  next_ = -1;
}

void UnitConv::StartCandidates(int unit) {
  cands_.clear();
  // value = num_ as a fraction
  int64_t ip = 0, fp = 0, fden = 1;
  bool dot = false;
  for (char ch : num_) {
    if (ch == '.') { dot = true; continue; }
    if (!dot) { if (ip > (int64_t(1) << 40)) return; ip = ip * 10 + (ch - '0'); }
    else { if (fden >= 1000000) continue; fp = fp * 10 + (ch - '0'); fden *= 10; }
  }
  __int128 n = (__int128(ip) * fden + fp) * units_[unit].fnum;
  __int128 d = __int128(fden) * units_[unit].fden;
  if (d == 0) return;
  for (int dec = 0; dec <= 3; ++dec) {
    __int128 scale = 1;
    for (int i = 0; i < dec; ++i) scale *= 10;
    __int128 trunc = n * scale / d;
    __int128 round = (n * scale * 2 + d) / (2 * d);
    for (int r = 0; r < 2; ++r) {
      __int128 v = r ? round : trunc;
      int64_t iv = int64_t(v / scale), fv = int64_t(v % scale);
      std::string is = std::to_string(iv);
      std::string fs;
      if (dec) {
        char buf[8];
        snprintf(buf, sizeof(buf), "%0*lld", dec, (long long)fv);
        fs = std::string(".") + buf;
      }
      cands_.push_back(is + fs);
      std::string g = Group(is) + fs;
      if (g != cands_.back()) cands_.push_back(g);
    }
  }
  pos_ = 0;
  phase_ = 4;
  Recompute();
}

void UnitConv::Recompute() {
  next_ = -1;
  if (cands_.empty()) return;
  int c = -1;
  for (auto& s : cands_) {
    if (s.size() <= pos_) return;  // a candidate is complete: next undetermined
    if (c < 0) c = uint8_t(s[pos_]);
    else if (c != uint8_t(s[pos_])) return;
  }
  next_ = c;
}

void UnitConv::OnChar(int c) {
  if (g_injected) return;
  if (phase_ == 4) {
    std::vector<std::string> keep;
    for (auto& s : cands_)
      if (s.size() > pos_ && uint8_t(s[pos_]) == c) keep.push_back(s);
    cands_.swap(keep);
    ++pos_;
    if (cands_.empty()) Reset();
    else { Recompute(); return; }
  }
  const bool digit = IsDigit(c);
  if (digit || ((c == '.' || c == ',') && !num_.empty() && !num_done_)) {
    if (num_done_ || phase_ != 0) { num_.clear(); num_done_ = false; phase_ = 0; }
    if (c != ',') num_.push_back(char(c));
    return;
  }
  if (!num_.empty() && !num_done_) { num_done_ = true; phase_ = 1; }
  if (phase_ == 1 || phase_ == 2) {
    if (c >= 'a' && c <= 'z') {
      word_hash_ = (phase_ == 1 ? 0 : word_hash_) * 31 + uint32_t(c);
      word_len_ = phase_ == 1 ? 1 : word_len_ + 1;
      phase_ = 2;
      return;
    }
    if (phase_ == 1 && (c == ' ' || c == '\t')) return;
    if (phase_ == 2) {
      unit_ = -1;
      for (size_t i = 0; i < units_.size(); ++i)
        if (units_[i].hash == word_hash_) unit_ = int(i);
      if (unit_ >= 0) { phase_ = 3; if (c == '(') StartCandidates(unit_); return; }
    }
    phase_ = 0;
    num_.clear();
    num_done_ = false;
    return;
  }
  if (phase_ == 3) {
    if (c == ' ') return;
    if (c == '(') { StartCandidates(unit_); return; }
    phase_ = 0;
  }
  if (phase_ == 0 && num_done_) { num_.clear(); num_done_ = false; }
}

// ---------------------------------------------------------------------------
// CensusVz
CensusVz::CensusVz() {
  for (int i = 0; i < 32; ++i) {
    for (int j = 0; j < 256; ++j) { q_[i][j] = 32768; n_[i][j] = 0; }
    w_[i][0] = 65536;
    w_[i][1] = 0;
  }
  ResetPage();
}

void CensusVz::ResetPage() {
  pop_ = intro_pop_ = people_pending_ = -1;
  kind_ = -1;
  bad_ = false;
  pcts_.clear();
  num_.clear();
}

namespace {
bool EndsWith(const std::string& s, const char* t) {
  size_t n = strlen(t);
  return s.size() >= n && s.compare(s.size() - n, n, t) == 0;
}
int64_t ParseInt(const std::string& s) {
  int64_t v = 0;
  bool any = false;
  for (char ch : s)
    if (IsDigit(ch)) { v = v * 10 + (ch - '0'); any = true; if (v > (int64_t(1) << 40)) return -1; }
  return any ? v : -1;
}
}  // namespace

void CensusVz::OnChar(int c) {
  if (g_injected) return;
  tail_.push_back(char(c));
  if (tail_.size() > 64) tail_.erase(0, tail_.size() - 48);

  // number tokens
  const bool numch = IsDigit(c) || ((c == '.' || c == ',') && !num_.empty());
  if (numch) {
    num_.push_back(char(c));
  } else {
    if (!num_.empty()) {
      std::string n = num_;
      while (!n.empty() && (n.back() == '.' || n.back() == ',')) n.pop_back();
      if (c == '%' && kind_ >= 0) {
        size_t dot = n.find('.');
        int dec = dot == std::string::npos ? 0 : int(n.size() - dot - 1);
        if (dec != (kind_ == 0 ? 2 : 1) || pcts_.size() >= 16) bad_ = true;
        else pcts_.push_back(ParseInt(n));
      }
      // "total population of N" / "there are|were N people"
      size_t at = tail_.size() - 1 - num_.size();
      std::string before = tail_.substr(0, at);
      if (EndsWith(before, "total population of ") && intro_pop_ < 0) intro_pop_ = ParseInt(n);
      if (EndsWith(before, "there are ") || EndsWith(before, "there were ")) people_pending_ = ParseInt(n);
    }
    num_.clear();
  }
  if (c == '\n') EndSentence();
  if (EndsWith(tail_, "</page>")) ResetPage();
  if (EndsWith(tail_, "there are  ") || EndsWith(tail_, "there were  ")) people_pending_ = intro_pop_;
  if (EndsWith(tail_, " people") && people_pending_ >= 0) { pop_ = people_pending_; people_pending_ = -1; }
  if (EndsWith(tail_, "racial makeup of the ")) { kind_ = 0; bad_ = false; pcts_.clear(); }
  if (EndsWith(tail_, "population is spread out with ")) { kind_ = 1; bad_ = false; pcts_.clear(); }
  if (kind_ >= 0 && !bad_ && pcts_.size() >= 4 && EndsWith(tail_, ", and ")) Fire();
}

void CensusVz::Fire() {
  const int64_t U = kind_ == 0 ? 10000 : 1000;
  const int64_t pop = pop_ >= 0 ? pop_ : intro_pop_;
  int conf = pop < 0 ? 3 : pop < U ? 0 : pop < 4 * U ? 1 : 2;
  int pred = 3;
  if (pop > 0) {
    int64_t sum = 0, heads = 0;
    for (int64_t s : pcts_) {
      sum += s;
      heads += (2 * s * pop + U) / (2 * U);
    }
    int64_t rem = pop - heads;
    if (rem >= 0) {
      int64_t q = (2 * rem * U + pop) / (2 * pop);
      int64_t expect = U - sum;
      pred = q == expect ? 0 : q == expect + 1 ? 1 : q == expect - 1 ? 2 : 3;
    }
  }
  ctx_ = (kind_ << 4) | (conf << 2) | pred;
  EndSentence();
}

int CensusVz::Refine(int p12, int c0) {
  ci_ = ctx_ & 31;
  c0_ = c0 & 255;
  st0_ = Stretch(p12);
  st1_ = Stretch(q_[ci_][c0_] >> 4);
  int64_t dot = (int64_t(w_[ci_][0]) * st0_ + int64_t(w_[ci_][1]) * st1_) >> 16;
  int d = int(dot < -2047 ? -2047 : dot > 2047 ? 2047 : dot);
  pout_ = Squash(d);
  if (pout_ < 1) pout_ = 1;
  if (pout_ > 4095) pout_ = 4095;
  pending_ = true;
  return pout_;
}

void CensusVz::Update(int bit) {
  if (!pending_) return;
  pending_ = false;
  const int err = (bit << 12) - pout_;
  const int32_t lim = 8 << 16;
  for (int i = 0; i < 2; ++i) {
    int st = i ? st1_ : st0_;
    int32_t w = w_[ci_][i] + ((st * err) >> 14);
    w_[ci_][i] = w > lim ? lim : w < -lim ? -lim : w;
  }
  int n = n_[ci_][c0_];
  int q = q_[ci_][c0_];
  q += (((bit << 16) - (bit ? 1 : 0)) - q) / (n + 2);
  q_[ci_][c0_] = uint16_t(q < 0 ? 0 : q > 65535 ? 65535 : q);
  if (n < 255) n_[ci_][c0_] = uint8_t(n + 1);
}

}  // namespace inv
}  // namespace coder
