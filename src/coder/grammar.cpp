// grammar.cpp - see grammar.h.
#include "grammar.h"

#include <algorithm>

namespace coder {

namespace {

constexpr int kEsc = 0x0C, kUpFlag = 0x07, kCapFlag = 0x40, kEndUp = 0x06;

inline bool IsLower(int r) { return r >= 'a' && r <= 'z'; }
inline bool IsUpper(int r) { return r >= 'A' && r <= 'Z'; }
inline bool IsControl(int r) { return r == kEsc || r == kUpFlag || r == kCapFlag || r == kEndUp; }

inline uint32_t ShortHash(uint32_t key) { return (key * 2654435761u) >> 16; }

}  // namespace

bool Grammar::ShortHas(uint32_t key) const {
  if (key == 0 || short_set_.empty()) return false;
  for (uint32_t h = ShortHash(key);; h = (h + 1) & 0xffff) {
    uint32_t v = short_set_[h];
    if (v == key) return true;
    if (v == 0) return false;
  }
}

bool Grammar::Init(const WordList& dict, const Bitset256& vocab, bool strict_utf8) {
  ready_ = false;
  strict_ = strict_utf8;
  size_ = std::min<int>(int(dict.words.size()), kCodePlanSize);
  if (size_ == 0) return false;

  // ---- dictionary data
  wordlen_.assign(size_, 0);
  int maxlen = 0;
  for (int r = 0; r < size_; ++r) {
    int n = int(dict.words[r].size());
    wordlen_[r] = uint8_t(std::min(n, 255));
    maxlen = std::max(maxlen, n);
  }
  long_ = std::min(maxlen, 254) + 1;
  short_set_.assign(65536, 0);
  int filled = 0;
  for (int r = 0; r < size_ && filled < 32768; ++r) {
    const std::string& w = dict.words[r];
    if (w.empty() || w.size() >= 7) continue;
    uint32_t key = 0;
    bool ok = true;
    for (char ch : w) {
      if (!IsLower(uint8_t(ch))) { ok = false; break; }
      key = key * 32 + uint32_t(ch - 'a' + 1);
    }
    if (!ok) continue;
    uint32_t h = ShortHash(key);
    while (short_set_[h] != 0 && short_set_[h] != key) h = (h + 1) & 0xffff;
    if (short_set_[h] == 0) { short_set_[h] = key; ++filled; }
  }
  // Partly used last group of three-byte codes.
  partial_ = (size_ > kBand3First && size_ < kCodePlanSize) ? (size_ - kBand3First) % 80 : 0;

  // ---- raw class sets
  Bitset256 L, N, C, E, U, K, X, HIGH;
  for (int r = 0; r < 256; ++r) {
    if (IsLower(r)) L.Set(r);
    else if (r < 0x80 && !IsUpper(r) && !IsControl(r)) N.Set(r);
    if (r >= 0x80) {
      HIGH.Set(r);
      uint8_t b = uint8_t(r);
      int mr = MinRankWithPrefix(&b, 1);
      if (mr >= 0 && mr < size_) C.Set(r);
    }
  }
  E.Set(kEsc); U.Set(kUpFlag); K.Set(kCapFlag); X.Set(kEndUp);

  std::vector<Bitset256> raw(kNumMasks);
  raw[M_START] = N | E | U | K | L | C;
  raw[M_LET_NC] = N | E | U | K | L;
  raw[M_FLAG] = L | C;
  raw[M_UPLET_NC] = N | E | X | L;
  raw[M_UPLET_LONG] = N | E | X | L | C | U | K;
  raw[M_AC_N] = N | E | U | K | L;
  raw[M_AC_U] = N | E | X | L;
  raw[M_AC_N_SHORT] = N | E | U | K;
  raw[M_AC_U_SHORT] = N | E | X;
  raw[M_AC_N_LONG] = N | E | U | K | L | C;
  raw[M_AC_U_LONG] = N | E | X | L | C;
  raw[M_ONLY_L] = L;
  raw[M_ONLY_ESC] = E;
  raw[M_ESC_BASIC] = X | U | K | E | HIGH;
  {
    Bitset256 m = X | U | K | E;
    m.SetRange(0xC2, 0xF4);
    raw[M_ESC_NOPEND] = m;
  }
  raw[M_CONT_ANY].SetRange(0x80, 0xBF);
  raw[M_CONT_E0].SetRange(0xA0, 0xBF);
  raw[M_CONT_ED].SetRange(0x80, 0x9F);
  raw[M_CONT_F0].SetRange(0x90, 0xBF);
  raw[M_CONT_F4].SetRange(0x80, 0x8F);
  for (int lead = 0xD0; lead <= 0xFF; ++lead) {
    Bitset256& m = raw[M_SECOND0 + (lead - 0xD0)];
    for (int b = 0x80; b <= 0xFF; ++b) {
      int r = b <= 0xCF ? Rank2(lead, b) : Rank3(lead, b, 0x80);
      if (r >= 0 && r < size_) m.Set(b);
    }
  }
  raw[M_THIRD_FULL].SetRange(0x80, 0xCF);
  if (partial_ > 0) raw[M_THIRD_PARTIAL].SetRange(0x80, 0x80 + partial_ - 1);
  else raw[M_THIRD_PARTIAL] = raw[M_THIRD_FULL];

  // ---- to stream space, intersected with the alphabet
  masks_.assign(kNumMasks, Bitset256());
  rows_.assign(kNumMasks, ForcedRow());
  for (int id = 0; id < kNumMasks; ++id) {
    Bitset256 m;
    for (int s = 0; s < 256; ++s)
      if (vocab.Has(s) && raw[id].Has(PermByte(s))) m.Set(s);
    masks_[id] = m;
    MakeForcedRow(m, &rows_[id]);
  }

  // ---- parser state
  st_ = S_START; flag_ = F_NONE; endupper_ = false; len_ = 0; key_ = 0;
  c1_ = c2_ = 0; pend_ = 0; lead_ = 0; first_cont_ = false;
  id_ = M_START;
  ready_ = true;
  return true;
}

void Grammar::Advance(int s) {
  const int r = PermByte(s & 255);
  switch (st_) {
    case S_CODE2:
      if (r >= 0xD0) { c2_ = r; st_ = S_CODE3; }
      else { len_ += WordLen(Rank2(c1_, r)); st_ = S_AC; }
      break;
    case S_CODE3:
      len_ += WordLen(Rank3(c1_, c2_, r));
      st_ = S_AC;
      break;
    case S_ESC:
      if (strict_) {
        if (pend_ > 0) { --pend_; first_cont_ = false; }
        else if (r >= 0xC2 && r <= 0xF4) {
          pend_ = r <= 0xDF ? 1 : r <= 0xEF ? 2 : 3;
          lead_ = r;
          first_cont_ = true;
        }
      }
      st_ = S_START; flag_ = F_NONE; len_ = 0;
      break;
    default:
      endupper_ = false;
      if (r == kEsc) {
        st_ = S_ESC;
      } else if (r == kUpFlag) {
        flag_ = F_UP; len_ = 0; key_ = 0; st_ = S_FLAG;
      } else if (r == kCapFlag) {
        flag_ = F_CAP; len_ = 0; key_ = 0; st_ = S_FLAG;
      } else if (IsLower(r)) {
        if (st_ == S_START) { flag_ = F_NONE; len_ = 0; key_ = 0; }
        ++len_;
        if (st_ != S_AC) {
          st_ = S_LET;
          if (len_ <= 6) key_ = key_ * 32 + uint32_t(r - 'a' + 1);
        }
      } else if (r >= 0x80) {
        if (st_ == S_AC) { flag_ = F_NONE; len_ = 0; }
        if (r <= 0xCF) { len_ += WordLen(r - 0x80); st_ = S_AC; }
        else { c1_ = r; st_ = S_CODE2; }
      } else {
        // end-upper, every non-letter (and the never-allowed raw capitals)
        flag_ = F_NONE; len_ = 0; st_ = S_START;
        endupper_ = (r == kEndUp);
      }
      break;
  }
  ComputeId();
}

void Grammar::ComputeId() {
  if (strict_ && pend_ > 0) {
    if (st_ == S_ESC) {
      if (first_cont_) {
        id_ = lead_ == 0xE0 ? M_CONT_E0 : lead_ == 0xED ? M_CONT_ED
            : lead_ == 0xF0 ? M_CONT_F0 : lead_ == 0xF4 ? M_CONT_F4 : M_CONT_ANY;
      } else {
        id_ = M_CONT_ANY;
      }
    } else {
      id_ = M_ONLY_ESC;
    }
    return;
  }
  switch (st_) {
    case S_START: id_ = endupper_ ? M_FLAG : M_START; break;
    case S_FLAG: id_ = M_FLAG; break;
    case S_LET:
      if (flag_ == F_UP && len_ == 1) id_ = M_ONLY_L;                 // rule 3
      else if (len_ <= 6 && ShortHas(key_)) id_ = M_ONLY_L;           // rule 4
      else if (flag_ == F_UP) id_ = len_ >= long_ ? M_UPLET_LONG : M_UPLET_NC;
      else id_ = len_ >= long_ ? M_START : M_LET_NC;                  // rule 5
      break;
    case S_AC: {
      bool lng = len_ >= long_, shrt = len_ < 7;                      // rule 6
      if (flag_ == F_UP) id_ = lng ? M_AC_U_LONG : shrt ? M_AC_U_SHORT : M_AC_U;
      else id_ = lng ? M_AC_N_LONG : shrt ? M_AC_N_SHORT : M_AC_N;
      break;
    }
    case S_ESC: id_ = strict_ ? M_ESC_NOPEND : M_ESC_BASIC; break;
    case S_CODE2: id_ = M_SECOND0 + (c1_ - 0xD0); break;
    case S_CODE3: {
      int base = Rank3(c1_, c2_, 0x80);
      id_ = (partial_ > 0 && base + 80 > size_) ? M_THIRD_PARTIAL : M_THIRD_FULL;
      break;
    }
  }
}

}  // namespace coder
