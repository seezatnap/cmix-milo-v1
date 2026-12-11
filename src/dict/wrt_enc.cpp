// wrt_enc.cpp - the word replacing transform, encoder (compressor only; cold) (SPEC 4 "The dictionary transform (WRT)").
//
// Encoder = chapter 4 tokenisation + EncodeWord + escapes + permutation, with these decisions
// where the spec is silent or the original is not total:
//
// 1. Letter-run cut.  Fixed at 59 letters (kRunCut), independent of the dictionary, so that the
//    chapter-2 grammar automaton (which hard-codes 59) agrees for any dictionary.
//
// 2. Upper mode across a cut.  An all-capitals run of 59+ letters directly followed by a
//    capitalised word ("AAAA...ABcd") is written by the original as 0x07 <59 letters> 0x40 ...;
//    its decoder keeps upper mode on through the 0x40 and returns "BCD".  We make the decoder's
//    capitalised flag 0x40 also END upper mode.  Streams of the original encoder are decoded
//    identically otherwise (the original never emits 0x40 while upper mode is on in any other
//    situation), and the grammar allows 0x40 there.
//
// 3. Generic escape ("PUA escape"), making the transform total over all 256 byte values while
//    staying inside the frozen 208-value alphabet AND inside the chapter-2 grammar:
//      * a raw byte that has no frozen-set image (0x00, 0x08, 0x0D..0x1F, 0x7F) and every byte
//        >= 0x80 that is not part of a well-formed UTF-8 sequence (the grammar only admits
//        escaped well-formed UTF-8) is written as the escaped UTF-8 form of the private-use
//        code point U+F700 + byte: 0C EF 0C (9C + b>>6) 0C (80 + b&63), six stream bytes;
//      * a literal code point U+F700..U+F7FF of the input is preceded by the meta symbol
//        U+F720 (escaped, six bytes); U+F720 cannot mean "raw byte 0x20" since a blank is never
//        escaped.  So every PUA symbol in the stream is unambiguous.
//    enwik9 (valid UTF-8, no such control bytes) never triggers it.
//
// 4. Generic byte swaps (flag byte 0x02, optional, see WrtOptions::generic_swaps): when a
//    segment contains raw bytes without a frozen image, each of them (most frequent first) is
//    swapped with a frozen-alphabet non-letter value that does not occur in the segment, so
//    CR/LF text costs one byte per CR instead of six.  Header: 0x02, 0x80+k, k pairs
//    (0x80+excluded, 0x80+target).
//
// 5. The "WRT off" flag (0x01) and default blocks are decoded but never produced: raw text
//    contains capital letters, which are outside the frozen set, so an untransformed block is
//    not codable.  Every segment is a text block with the transform on.
#include <cstdint>
#include <cstring>
#include <utility>

#include "internal.h"

namespace dict {

DICT_COLD_BEGIN

int Dictionary::LongestPrefix(const char* w, size_t n, size_t minlen, size_t maxlen,
                              size_t* plen) const {
  if (words_.empty()) return -1;
  if (maxlen > n) maxlen = n;
  if (maxlen > size_t(max_len_)) maxlen = size_t(max_len_);
  if (maxlen < minlen) return -1;
  uint32_t hs[kMaxWordLen + 1];
  uint32_t h = 2166136261u;  // FNV-1a is prefix-incremental: one pass for all prefixes
  for (size_t i = 0; i < maxlen; i++) {
    h = (h ^ uint8_t(w[i])) * 16777619u;
    hs[i + 1] = h;
  }
  for (size_t k = maxlen; k >= minlen && k > 0; k--) {
    uint32_t s = hs[k] & mask_;
    while (uint32_t v = table_[s]) {
      const std::string& o = words_[v - 1];
      if (o.size() == k && memcmp(o.data(), w, k) == 0) {
        *plen = k;
        return int(v - 1);
      }
      s = (s + 1) & mask_;
    }
  }
  return -1;
}

namespace {

// Length of a well-formed UTF-8 sequence at p (exactly the forms the grammar admits), 0 if
// p[0] does not start one.
size_t Utf8Len(const uint8_t* p, size_t avail) {
  uint8_t c = p[0];
  if (c < 0xC2 || c > 0xF4) return 0;
  size_t need = c <= 0xDF ? 1 : c <= 0xEF ? 2 : 3;
  if (avail < need + 1) return 0;
  uint8_t lo = 0x80, hi = 0xBF;
  if (c == 0xE0) lo = 0xA0;
  else if (c == 0xED) hi = 0x9F;
  else if (c == 0xF0) lo = 0x90;
  else if (c == 0xF4) hi = 0x8F;
  if (p[1] < lo || p[1] > hi) return 0;
  for (size_t k = 2; k <= need; k++)
    if (p[k] < 0x80 || p[k] > 0xBF) return 0;
  return need + 1;
}

class Encoder {
 public:
  Encoder(const Dictionary& d, in::Sink& o, const uint8_t* swap) : d_(d), o_(o), swap_(swap) {}

  void Run(const uint8_t* p, size_t n) {
    const uint8_t* cls = in::Tab().cls;
    for (size_t i = 0; i < n;) {
      uint8_t c = p[i];
      uint8_t k = cls[c];
      if (k == 1 || k == 2) {
        bool up = k == 2;
        if (len_ > 0 && (len_ >= kRunCut || (!up && nup_ > 1) || (up && nlow_ > 0))) Flush(!up);
        w_[len_++] = char(c | 0x20);
        if (up) nup_++;
        else nlow_++;
        i++;
        continue;
      }
      if (len_) Flush(false);
      i++;
      if (k == 0) {
        Put(c);
      } else if (k == 3) {
        Put(kEscape);
        Put(c);
      } else if (k == 4) {
        if (swap_ && swap_[c] != c) Put(swap_[c]);
        else Pua(c);
      } else {  // high byte
        size_t L = Utf8Len(p + i - 1, n - i + 1);
        if (L == 0) {
          Pua(c);
        } else {
          if (L == 3 && c == 0xEF && p[i] >= 0x9C && p[i] <= 0x9F) Pua(in::kMetaPua);
          for (size_t j = 0; j < L; j++) {
            Put(kEscape);
            Put(p[i - 1 + j]);
          }
          i += L - 1;
        }
      }
    }
    if (len_) Flush(false);
  }

 private:
  inline void Put(uint8_t raw) { o_.Put(in::Tab().perm[raw]); }
  void Pua(uint8_t b) {
    const uint8_t s[6] = {kEscape, 0xEF, kEscape, uint8_t(0x9C + (b >> 6)), kEscape,
                          uint8_t(0x80 + (b & 63))};
    o_.Put(s, 6);  // all < 0x40 or >= 0x80: the permutation leaves them unchanged
  }
  void Code(int r) {
    uint8_t c[3];
    o_.Put(c, size_t(CodeWord(r, c)));
  }
  // EncodeWord: flag, body (whole-word code / partial-word rule / letters), end-upper.
  void Flush(bool next_is_lower) {
    if (nup_ > 1) Put(kUpperFlag);
    else if (nup_ == 1) Put(kCapFlag);
    size_t n = size_t(len_);
    int r = d_.Find(w_, n);
    size_t start = 0;
    if (r >= 0) {
      Code(r);
      start = n;
    } else if (n > size_t(kSubMin) && !(nup_ > 1 && n >= size_t(kRunCut))) {
      // An all-capitals chunk cut at 59 letters is written as plain letters: the chapter-2
      // grammar admits a case flag after the letters of a long upper-case word but not after
      // an upper-case code word (mask "after a code word, upper-case" has no flags), and the
      // next chunk may start with 0x07 or 0x40.
      size_t pl = 0;
      r = d_.LongestPrefix(w_, n, size_t(kSubMin), n - 1, &pl);
      if (r >= 0) {
        Code(r);
        start = pl;
      }
    }
    o_.Put(reinterpret_cast<const uint8_t*>(w_) + start, n - start);
    if (nup_ > 1 && next_is_lower) Put(kEndUpper);
    len_ = nup_ = nlow_ = 0;
  }

  const Dictionary& d_;
  in::Sink& o_;
  const uint8_t* swap_;
  char w_[kRunCut + 1];
  int len_ = 0, nup_ = 0, nlow_ = 0;
};

}  // namespace

Bytes WrtEncodeBody(const uint8_t* p, size_t n, const Dictionary& d) {
  Bytes out;
  in::Sink o(&out);
  Encoder(d, o, nullptr).Run(p, n);
  o.Done();
  return out;
}

Bytes WrtEncode(const uint8_t* p, size_t n, const Dictionary& d, const WrtOptions& opt) {
  Bytes out;
  in::Sink o(&out);
  const in::Tables& t = in::Tab();
  size_t seg = opt.max_segment && opt.max_segment < 0x7FFFFFFF ? opt.max_segment : 0x7FFFFFFF;
  size_t off = 0;
  do {
    size_t m = n - off < seg ? n - off : seg;
    const uint8_t* q = p + off;
    // header: type 7 and the original length in five 7-bit groups, most significant first
    o.Put(in::kTypeText);
    for (int s = 28; s >= 0; s -= 7) o.Put(uint8_t(0x80 | ((m >> s) & 0x7F)));
    // byte swaps for values without a frozen image (decision 4)
    uint8_t swap[256];
    int k = 0;
    if (opt.generic_swaps) {
      uint64_t cnt[256] = {0};
      for (size_t i = 0; i < m; i++) cnt[q[i]]++;
      int need[128], nn = 0, fr[128], nf = 0;
      for (int c = 0; c < 128; c++)
        if (t.cls[c] == 4 && cnt[c]) need[nn++] = c;
      // most frequent first (ties by value): insertion sort
      for (int a = 1; a < nn; a++)
        for (int b = a; b > 0 && cnt[need[b]] > cnt[need[b - 1]]; b--) std::swap(need[b], need[b - 1]);
      // free targets: frozen non-letter values written as one byte, rare ones first
      static const uint8_t pref[] = {0x01, 0x02, 0x03, 0x04, 0x05, 0x0B, 0x09, 0x0A};
      for (uint8_t v : pref)
        if (!cnt[v]) fr[nf++] = v;
      for (int v = 0x20; v < 0x80; v++)
        if (t.cls[v] == 0 && !cnt[v]) fr[nf++] = v;
      for (int v = 0; v < 256; v++) swap[v] = uint8_t(v);
      k = nn < nf ? nn : nf;
      if (k > 0) {
        o.Put(in::kFlagSwaps);
        o.Put(uint8_t(0x80 + k));
        for (int j = 0; j < k; j++) {
          swap[need[j]] = uint8_t(fr[j]);
          o.Put(uint8_t(0x80 + need[j]));
          o.Put(uint8_t(0x80 + fr[j]));
        }
      }
    }
    if (k == 0) o.Put(in::kFlagOn);
    Encoder(d, o, k ? swap : nullptr).Run(q, m);
    off += m;
  } while (off < n);
  o.Done();
  return out;
}

DICT_COLD_END

}  // namespace dict
