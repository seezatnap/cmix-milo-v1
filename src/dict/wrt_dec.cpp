// wrt_dec.cpp - inverse of the word replacing transform (SPEC 4 "Decoding").  Decompressor
// side; the encoder and the design notes (cut at 59 letters, 0x40 ending upper mode, the PUA
// escape, generic byte swaps) are in wrt_enc.cpp.  Cold.
#include "internal.h"

namespace dict {

DICT_COLD_BEGIN

namespace {

constexpr uint64_t kUntilEnd = ~uint64_t(0);

// Decodes s[*pos..) into o until `want` output bytes were produced (or the stream end for
// kUntilEnd).  Returns false on a malformed stream.
bool Run(const uint8_t* s, size_t n, size_t* pos, uint64_t want, in::Sink& o, const Dictionary& d,
         const uint8_t* unswap) {
  const uint8_t* perm = in::Tab().perm;
  const uint8_t* cls = in::Tab().cls;
  size_t i = *pos;
  const bool to_end = want == kUntilEnd;
  const size_t target = to_end ? SIZE_MAX : o.n + size_t(want);
  bool upper = false, capnext = false;
  while (to_end ? i < n : o.n < target) {
    if (i >= n) return false;
    uint8_t c = perm[s[i]];
    if (c == kEscape) {
      upper = false;
      if (i + 1 >= n) return false;
      uint8_t b = s[i + 1];
      if (b == 0xEF && i + 5 < n && s[i + 2] == kEscape && s[i + 3] >= 0x9C && s[i + 3] <= 0x9F &&
          s[i + 4] == kEscape && s[i + 5] >= 0x80 && s[i + 5] <= 0xBF) {
        // PUA symbol U+F700 + v
        uint8_t v = uint8_t(((s[i + 3] - 0x9C) << 6) | (s[i + 5] - 0x80));
        i += 6;
        uint8_t lit[3] = {0xEF, uint8_t(0x9C + (v >> 6)), uint8_t(0x80 + (v & 63))};
        if (v == in::kMetaPua) {  // a literal U+F7xx follows as an escaped sequence
          if (!(i + 5 < n && s[i] == kEscape && s[i + 1] == 0xEF && s[i + 2] == kEscape &&
                s[i + 4] == kEscape))
            return false;
          lit[1] = s[i + 3];
          lit[2] = s[i + 5];
          i += 6;
          o.Put(lit, 3);
        } else if (v >= 0x80 || cls[v] == 4) {
          o.Put(v);  // a raw byte
        } else {
          o.Put(lit, 3);  // never produced; keep the code point verbatim
        }
        continue;
      }
      o.Put(perm[b]);
      i += 2;
      continue;
    }
    if (c == kUpperFlag || c == kCapFlag || c == kEndUpper) {
      upper = c == kUpperFlag;  // 0x40 also ends upper mode (wrt_enc.cpp, decision 2)
      if (c == kCapFlag) capnext = true;
      i++;
      continue;
    }
    if (c >= 0x80) {
      int len = 0;
      int r = ParseCode(s + i, n - i, &len);
      if (r < 0 || size_t(r) >= d.size()) return false;
      const std::string& w = d.word(size_t(r));
      for (size_t j = 0; j < w.size(); j++) {
        uint8_t ch = uint8_t(w[j]);
        if (upper || (j == 0 && capnext)) ch &= 0xDF;
        o.Put(ch);
      }
      capnext = false;
      i += size_t(len);
      continue;
    }
    // literal
    if (c >= 'a' && c <= 'z') {
      if (upper || capnext) c &= 0xDF;
    } else {
      upper = false;
      if (unswap) c = unswap[c];
    }
    capnext = false;
    o.Put(c);
    i++;
  }
  if (!to_end && o.n != target) return false;
  *pos = i;
  return true;
}

}  // namespace

bool WrtDecodeBody(const uint8_t* p, size_t n, const Dictionary& d, Bytes* out) {
  in::Sink o(out);
  size_t pos = 0;
  bool ok = Run(p, n, &pos, kUntilEnd, o, d, nullptr) && pos == n;
  o.Done();
  return ok;
}

bool WrtDecode(const uint8_t* s, size_t n, const Dictionary& d, Bytes* out, std::string* err) {
  out->clear();
  in::Sink o(out);
  size_t i = 0;
  bool ok = true;
  while (ok && i < n) {
    ok = false;
    if (i + 6 > n) break;
    uint8_t type = s[i];
    uint64_t len = 0;
    int k = 1;
    for (; k <= 5 && s[i + k] >= 0x80; k++) len = (len << 7) | (s[i + k] & 0x7F);
    if (k <= 5) break;
    i += 6;
    // a default block (type != 7) and a text block with the transform off: raw bytes
    uint8_t flag = 0;
    if (type == in::kTypeText) {
      if (i >= n) break;
      flag = s[i++];
    }
    if (type != in::kTypeText || flag == in::kFlagOff) {
      if (n - i < len) break;
      o.Put(s + i, size_t(len));
      i += size_t(len);
      ok = true;
      continue;
    }
    uint8_t unswap[256];
    if (flag == in::kFlagSwaps) {
      if (i >= n) break;
      size_t m = s[i++] - 0x80u;
      if (m > 128 || i + 2 * m > n) break;
      for (int v = 0; v < 256; v++) unswap[v] = uint8_t(v);
      for (size_t j = 0; j < m; j++, i += 2) unswap[uint8_t(s[i + 1] - 0x80)] = uint8_t(s[i] - 0x80);
    } else if (flag != in::kFlagOn) {
      break;
    }
    ok = Run(s, n, &i, len, o, d, flag == in::kFlagSwaps ? unswap : nullptr);
  }
  o.Done();
  if (!ok && err) *err = "E1";
  return ok;
}

size_t WrtHeaderLength(const uint8_t* p, size_t n) {
  if (n < 7) return n;
  if (p[0] != in::kTypeText) return 6;
  if (p[6] == in::kFlagSwaps && n > 7) return 8 + 2 * size_t(p[7] - 0x80u);
  return 7;
}

DICT_COLD_END

}  // namespace dict
