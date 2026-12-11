// generic_format.h - the generic container's constants and helpers, shared
// by generic_enc.cpp (compressor only) and generic_dec.cpp (not a public
// header).  Layout: integ.h.
#pragma once
#include <cstdio>
#include <cstring>

#include "integ_internal.h"

namespace integ {
namespace gfmt {

constexpr uint8_t kMagic = 's';  // 'r' = round-1 layout (no longer read)
enum : uint8_t {
  kFlagWrt = 4,
  kFlagGrammar = 8,
  kFlagStrict = 16,
  kFlagZone = 32,
  kFlagDict = 64,
  kFlagHdr = 128,  // the WRT segment header (6 bytes) is not coded: rebuilt from N
};
enum : uint8_t {
  kSrcFlagWrtOn = 32,  // byte 2, bit 5: the WRT flag byte 0x07 is not coded
  kSrcFlagIsbn = 64,   // byte 2, bit 6: IsbnPack ran before the WRT
  kSrcFlagShift = 128, // byte 2, bit 7: an fxcm memShift byte follows (override; bits 0-3,
                       // 15 = rule; bit 7 of it: a 16-bit ScaleKnobs field follows)
};

inline uint8_t DictCheck(const dict::Dictionary& d) {
  dict::Bytes t = d.ToText();
  uint64_t h = 14695981039346656037ull;
  for (uint8_t c : t) h = (h ^ c) * 1099511628211ull;
  h ^= h >> 32;
  h ^= h >> 16;
  h ^= h >> 8;
  return uint8_t(h);
}

inline coder::WordList ToWordList(const dict::Dictionary& d) {
  coder::WordList wl;
  wl.words = d.words();
  return wl;
}

// Does the grammar automaton accept every byte of s[lo, n)?
inline bool GrammarAccepts(const coder::WordList& wl, const coder::Bitset256& vocab, bool strict,
                    const std::vector<uint8_t>& s, size_t lo) {
  coder::Grammar g;
  if (!g.Init(wl, vocab, strict)) return false;
  g.SetZone(lo, s.size());
  for (size_t i = lo; i < s.size(); i++) {
    if (!g.Allowed(s[i])) return false;
    g.Advance(s[i]);
  }
  return true;
}

inline void PutVarint(std::vector<uint8_t>* o, uint64_t v) {
  while (v >= 0x80) {
    o->push_back(uint8_t(v | 0x80));
    v >>= 7;
  }
  o->push_back(uint8_t(v));
}
inline bool GetVarint(const std::vector<uint8_t>& in, size_t* off, uint64_t* v) {
  uint64_t r = 0;
  for (int sh = 0; sh < 64; sh += 7) {
    if (*off >= in.size()) return false;
    uint8_t c = in[(*off)++];
    r |= uint64_t(c & 0x7f) << sh;
    if (!(c & 0x80)) {
      *v = r;
      return true;
    }
  }
  return false;
}

// WRT segment header of a single segment holding all n input bytes:
// type 7, five length bytes 0x80 | 7 bits (most significant first).
inline void WrtSegHeader(uint64_t n, uint8_t h[6]) {
  h[0] = 7;
  for (int i = 0; i < 5; i++) h[1 + i] = uint8_t(0x80 | ((n >> (28 - 7 * i)) & 0x7F));
}
constexpr uint64_t kMaxSegment = 0x7FFFFFFF;
constexpr size_t kTfTrialLimit = 4096;  // dict::WrtOptions::max_segment default
constexpr uint8_t kWrtFlagOn = 0x07;           // the flag byte of a plain text segment

// Transformer settings <-> 1 or 2 container bytes (only when tf runs).
//   A: bit 0 plain form (else XML view), bits 1-3 prior_q + 1 (0..5),
//      bits 4-5 page rows (0..2), bit 7 byte B follows
//   B: switches that are OFF: bit 0 match, 1 prev, 2 fw, 3 hide, 4 entities,
//      5 brackets, 6 remap, 7 ppmd prior
inline void EncodeTf(const TfSetup& t, std::vector<uint8_t>* o) {
  uint8_t a = uint8_t((t.xml_view ? 0 : 1) | ((t.prior_q + 1) & 7) << 1 | (t.page_rows & 3) << 4);
  uint8_t b = uint8_t((!t.match) | (!t.prev) << 1 | (!t.fw) << 2 | (!t.hide) << 3 |
                      (!t.entities) << 4 | (!t.brackets) << 5 | (!t.remap) << 6 |
                      (!t.ppmd_prior) << 7);
  if (b) a |= 0x80;
  o->push_back(a);
  if (b) o->push_back(b);
}
inline bool DecodeTf(const std::vector<uint8_t>& in, size_t* off, TfSetup* t) {
  if (*off >= in.size()) return false;
  uint8_t a = in[(*off)++], b = 0;
  if (a & 0x80) {
    if (*off >= in.size()) return false;
    b = in[(*off)++];
  }
  t->xml_view = !(a & 1);
  t->prior_q = int((a >> 1) & 7) - 1;
  t->page_rows = (a >> 4) & 3;
  t->match = !(b & 1);
  t->prev = !(b & 2);
  t->fw = !(b & 4);
  t->hide = !(b & 8);
  t->entities = !(b & 16);
  t->brackets = !(b & 32);
  t->remap = !(b & 64);
  t->ppmd_prior = !(b & 128);
  return t->prior_q <= 4 && t->page_rows <= 2;
}

inline uint32_t Usable(uint32_t want, const coder::Bitset256& vocab, const Options& o, bool verbose) {
  uint32_t m = want & CompiledSources();
  if ((m & kSrcTf) && !o.tf_dict_ok && !o.tf_force) {
    if (verbose) std::fprintf(stderr, "E317\n");
    m &= ~kSrcTf;
  }
  if (m & kSrcTf) {
    // the transformer models the 208-value frozen alphabet only
    if (!(vocab & ~coder::kFrozenSet).Empty()) m &= ~kSrcTf;
    else if (o.weights_path.empty()) {
      if (verbose) std::fprintf(stderr, "E318\n");
      m &= ~kSrcTf;
    } else if (FILE* f = std::fopen(o.weights_path.c_str(), "rb")) {
      std::fclose(f);
    } else {
      if (verbose) std::fprintf(stderr, "E319\n");
      m &= ~kSrcTf;
    }
  }
  if (!(m & kSrcTf)) m &= ~kSrcSem;  // SEMCACHE is keyed by transformer states
  return m;
}

}  // namespace gfmt
}  // namespace integ
