// dict_run.cpp - see dict_run.h.
#include "dict_run.h"

#include <algorithm>

namespace coder {

namespace {

inline uint32_t Fnv(const char* p, size_t n) {
  uint32_t h = 2166136261u;
  for (size_t i = 0; i < n; ++i) h = (h ^ uint8_t(p[i])) * 16777619u;
  return h;
}

inline bool IsPrefix(const std::string& a, const std::string& b) {  // a proper-or-equal prefix of b
  return a.size() <= b.size() && b.compare(0, a.size(), a) == 0;
}

}  // namespace

void DictRunRule::Reset() {
  words_.clear();
  table_.assign(1 << 17, 0);
  mask_ = (1u << 17) - 1;
  has7_lead_.assign(256, 0);
  cur_.clear();
  nopen_ = 0;
  runmark_ = false;
  after_letter_ = false;
  ended_ = 0;
}

int DictRunRule::Lookup(const std::string& s) const {
  for (uint32_t h = Fnv(s.data(), s.size()) & mask_;; h = (h + 1) & mask_) {
    uint32_t v = table_[h];
    if (v == 0) return -1;
    if (words_[v - 1] == s) return int(v - 1);
  }
}

void DictRunRule::Insert(int rank) {
  if ((words_.size() + 1) * 2 > table_.size()) {  // grow, keep load <= 1/2
    std::vector<uint32_t> old;
    old.swap(table_);
    table_.assign(old.size() * 2, 0);
    mask_ = uint32_t(table_.size() - 1);
    for (uint32_t v : old)
      if (v) {
        const std::string& w = words_[v - 1];
        uint32_t h = Fnv(w.data(), w.size()) & mask_;
        while (table_[h]) h = (h + 1) & mask_;
        table_[h] = v;
      }
  }
  const std::string& w = words_[rank];
  uint32_t h = Fnv(w.data(), w.size()) & mask_;
  while (table_[h]) {
    if (words_[table_[h] - 1] == w) return;  // duplicate: keep the first
    h = (h + 1) & mask_;
  }
  table_[h] = uint32_t(rank + 1);
}

bool DictRunRule::CandidateOk(int r) const {
  const int idx = int(words_.size());
  if (r < 0 || r >= idx) return false;
  const std::string& t = words_[r];
  if (t.size() < 7) return false;  // T1
  if (idx < kRunRuleFirst) return true;
  const std::string& p = words_.back();
  // The code begins the word, so the word so far (empty) is a prefix of P.
  if (runmark_) return t < p;                       // the word must end up < P
  return !(t < p && !IsPrefix(t, p));               // the word must end up > P
}

bool DictRunRule::AnyCandidate(int r0, int n) const {
  if (r0 < 0) return false;
  int e = std::min<int>(r0 + n, int(words_.size()));
  for (int r = r0; r < e; ++r)
    if (CandidateOk(r)) return true;
  return false;
}

bool DictRunRule::CodeLeadOk(int b) const { return has7_lead_[b] != 0; }

void DictRunRule::Allowed(Bitset256* out) const {
  *out = Bitset256();
  if (ended_ >= 1) { out->Set(kSlotEnd); return; }
  const int idx = int(words_.size());
  const bool rule = idx >= kRunRuleFirst;
  static const std::string kEmpty;
  const std::string& p = idx > 0 ? words_.back() : kEmpty;

  if (nopen_ > 0) {  // inside an open code word: no letters
    const bool wide = nopen_ == 1 && open_[0] >= 0xF0;
    const int hi = wide ? 0xFF : 0xCF;
    for (int b = 0x80; b <= hi; ++b) {
      bool ok;
      if (nopen_ == 1) ok = b <= 0xCF ? CandidateOk(Rank2(open_[0], b))
                                      : AnyCandidate(Rank3(open_[0], b, 0x80), 80);
      else ok = CandidateOk(Rank3(open_[0], open_[1], b));
      if (ok) out->Set(b);
    }
    return;
  }

  if (cur_.empty()) {  // start of a word
    if (idx >= kCodePlanSize) { out->Set(kSlotEnd); return; }
    for (int b = 0x80; b <= 0xFF; ++b)
      if (CodeLeadOk(b)) out->Set(b);
    if (runmark_) {
      // letters up to P's first letter (strictly below if P has one letter)
      int top = p.empty() ? 'z' : (p.size() == 1 ? uint8_t(p[0]) - 1 : uint8_t(p[0]));
      for (int c = 'a'; c <= top && c <= 'z'; ++c) out->Set(c);
    } else {
      out->Set(kSlotEnd);
      if (rule) out->Set('\n');
      int lo = (rule && !p.empty()) ? uint8_t(p[0]) : 'a';
      for (int c = lo; c <= 'z'; ++c) out->Set(c);
    }
    // T2 for one-letter words is vacuous (< 7 letters).
    return;
  }

  // Inside a word: letters, line feed only after a letter; no code bytes.
  int lo = 'a', hi = 'z';
  bool lf = after_letter_;
  const size_t k = cur_.size();
  if (rule && IsPrefix(cur_, p)) {
    if (!runmark_) {
      lf = false;                                   // the word would be a prefix of P
      if (k < p.size()) lo = uint8_t(p[k]);
    } else {
      if (k < p.size()) hi = (k + 1 == p.size()) ? uint8_t(p[k]) - 1 : uint8_t(p[k]);
      else { hi = 'a' - 1; lf = false; }            // word == P after a run mark: dead end
    }
  }
  if (lf && Lookup(cur_) >= 0) lf = false;          // T3
  if (lf) out->Set('\n');
  if (k + 1 >= 7) {
    std::string t = cur_;
    t.push_back('a');
    for (int c = lo; c <= hi; ++c) {
      t.back() = char(c);
      if (Lookup(t) < 0) out->Set(c);              // T2
    }
  } else {
    for (int c = lo; c <= hi; ++c) out->Set(c);
  }
}

bool DictRunRule::Push(int c) {
  c &= 255;
  if (ended_ >= 1) { if (c != kSlotEnd) return false; ++ended_; return true; }
  if (c == kSlotEnd) {
    if (!cur_.empty() || nopen_) return false;
    ended_ = 1;
    return true;
  }
  if (nopen_ > 0 || (cur_.empty() && c >= 0x80)) {
    if (c < 0x80 || nopen_ >= 3) return false;
    open_[nopen_++] = uint8_t(c);
    if (c <= 0xCF) {
      int r = nopen_ == 1 ? Rank1(open_[0]) : nopen_ == 2 ? Rank2(open_[0], open_[1])
                                                          : Rank3(open_[0], open_[1], open_[2]);
      nopen_ = 0;
      if (r < 0 || r >= int(words_.size())) return false;
      cur_ = words_[r];
      after_letter_ = false;
    }
    return true;
  }
  if (c == '\n') {
    if (cur_.empty()) {
      if (runmark_) return false;
      runmark_ = true;
      return true;
    }
    int rank = int(words_.size());
    words_.push_back(cur_);
    Insert(rank);
    if (cur_.size() >= 7) {
      uint8_t code[3];
      if (CodeWord(rank, code)) has7_lead_[code[0]] = 1;
    }
    cur_.clear();
    runmark_ = false;
    after_letter_ = false;
    return true;
  }
  if (c < 'a' || c > 'z') return false;
  cur_.push_back(char(c));
  after_letter_ = true;
  return true;
}

std::string DictRunRule::Encode(const WordList& wl) {
  std::string out;
  // earlier words by text -> rank
  DictRunRule seen;
  for (size_t i = 0; i < wl.words.size(); ++i) {
    const std::string& w = wl.words[i];
    if (int(i) >= kRunRuleFirst && !(w > wl.words[i - 1])) out.push_back('\n');
    size_t from = 0;
    if (w.size() > 7) {
      for (size_t n = w.size() - 1; n >= 7; --n) {
        int r = seen.Lookup(w.substr(0, n));
        if (r >= 0) {
          uint8_t code[3];
          int m = CodeWord(r, code);
          out.append(reinterpret_cast<char*>(code), m);
          from = n;
          break;
        }
      }
    }
    out.append(w, from, std::string::npos);
    out.push_back('\n');
    seen.words_.push_back(w);
    seen.Insert(int(i));
  }
  return out;
}

}  // namespace coder
