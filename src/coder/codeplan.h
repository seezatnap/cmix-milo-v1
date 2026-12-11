// codeplan.h - the code plan of the dictionary transform (SPEC ch.4 "Code
// words", ch.2 "dictionary-run rule"), and a minimal word-list container.
//
//   band 1: ranks     0..79     : 0x80+r
//   band 2: ranks    80..3919   : 0xD0 + r'/80, 0x80 + r'%80            (r'=r-80)
//   band 3: ranks  3920..44879  : 0xF0 + r'/2560, 0xD0 + (r'/80)%32, 0x80 + r'%80
//   band 4: ranks 44880..65359  : 0xF0 + r'/1280, 0xF0 + (r'/80)%16, 0x80 + r'%80
//
// The last byte of every code is in 0x80..0xCF, every non-final byte in
// 0xD0..0xFF.  The canonical implementation of this plan belongs to the
// dictionary module (src/dict); this copy is what the runner's automata use.
// The integrator may alias one to the other; they must agree bit for bit.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace coder {

constexpr int kBand2First = 80;
constexpr int kBand3First = 3920;
constexpr int kBand4First = 44880;
constexpr int kCodePlanSize = 65360;
constexpr int kDictWords = 54857;  // DICT_WORDS of the shipped word list
static_assert(kDictWords <= kCodePlanSize, "dictionary exceeds code plan");
static_assert(kBand4First - kBand3First == 512 * 80, "bands 3/4 are whole groups of 80");

// Writes the code word of rank r into out[0..n), returns n (1..3), 0 if none.
inline int CodeWord(int r, uint8_t out[3]) {
  if (r < 0) return 0;
  if (r < kBand2First) { out[0] = uint8_t(0x80 + r); return 1; }
  if (r < kBand3First) {
    int q = r - kBand2First;
    out[0] = uint8_t(0xD0 + q / 80); out[1] = uint8_t(0x80 + q % 80); return 2;
  }
  if (r < kBand4First) {
    int q = r - kBand3First;
    out[0] = uint8_t(0xF0 + q / 2560); out[1] = uint8_t(0xD0 + (q / 80) % 32);
    out[2] = uint8_t(0x80 + q % 80); return 3;
  }
  if (r < kCodePlanSize) {
    int q = r - kBand4First;
    out[0] = uint8_t(0xF0 + q / 1280); out[1] = uint8_t(0xF0 + (q / 80) % 16);
    out[2] = uint8_t(0x80 + q % 80); return 3;
  }
  return 0;
}

// Rank of a complete code (only well-formed codes of the plan; -1 otherwise).
inline int Rank1(int b0) { return (b0 >= 0x80 && b0 <= 0xCF) ? b0 - 0x80 : -1; }
inline int Rank2(int b0, int b1) {
  if (b0 < 0xD0 || b1 < 0x80 || b1 > 0xCF) return -1;
  return kBand2First + 80 * (b0 - 0xD0) + (b1 - 0x80);
}
inline int Rank3(int b0, int b1, int b2) {
  if (b0 < 0xF0 || b1 < 0xD0 || b2 < 0x80 || b2 > 0xCF) return -1;
  if (b1 < 0xF0) return kBand3First + (b0 - 0xF0) * 2560 + (b1 - 0xD0) * 80 + (b2 - 0x80);
  return kBand4First + (b0 - 0xF0) * 1280 + (b1 - 0xF0) * 80 + (b2 - 0x80);
}

// Smallest rank of any code that begins with the given bytes (n = 1 or 2),
// or -1 if no code of the plan begins with them.
inline int MinRankWithPrefix(const uint8_t* b, int n) {
  if (n == 1) {
    if (b[0] < 0x80) return -1;
    if (b[0] <= 0xCF) return b[0] - 0x80;
    return Rank2(b[0], 0x80);  // band 2 ranks of a lead are below its band 3/4 ranks
  }
  if (n == 2) {
    if (b[1] <= 0xCF) return Rank2(b[0], b[1]);
    return Rank3(b[0], b[1], 0x80);
  }
  return -1;
}

// A word list: rank -> lower-case word.
struct WordList {
  std::vector<std::string> words;
  int MaxLen() const {
    size_t m = 0;
    for (auto& w : words) m = w.size() > m ? w.size() : m;
    return int(m);
  }
  // Every maximal run of a..z is one word; anything else separates (spec ch.4).
  static WordList Parse(const uint8_t* p, size_t n) {
    WordList wl;
    std::string cur;
    for (size_t i = 0; i < n; ++i) {
      uint8_t c = p[i];
      if (c >= 'a' && c <= 'z') cur.push_back(char(c));
      else if (!cur.empty()) { wl.words.push_back(cur); cur.clear(); }
    }
    if (!cur.empty()) wl.words.push_back(cur);
    return wl;
  }
  std::string ToText() const {
    std::string s;
    for (auto& w : words) { s += w; s += '\n'; }
    return s;
  }
};

}  // namespace coder
