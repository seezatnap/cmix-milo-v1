// model_byte.cpp — the per-byte part of the layer of SPEC chapter 7: the context manager's
// byte step (UpdateContexts, UpdateWords, context hashes, table addresses and prefetches),
// the bracket context and the second-nibble addressing. The parsers of the bracket byte
// model and the grammar match are in model_parse.cpp.
#include <cstring>

#include "layer.h"

namespace models {
namespace detail {

// ------------------------------------------------------------------ bracket context
void BracketContext::update(uint8_t c) {
  if (depth) {
    if (c == closer(op[top]) || dist[top] >= kLimit - 1) {
      depth--;
      top = (top - 1) & 255;
    } else {
      dist[top]++;
    }
  }
  if (cls(c)) {
    top = (top + 1) & 255;
    op[top] = c;
    dist[top] = 0;
    if (depth < 256) depth++;
  }
  if (depth) {
    value = 256ull * (uint64_t(op[top]) + 1) + dist[top];
    row = cls(op[top]) * 256 + dist[top];
  } else {
    value = 0;
    row = 0;
  }
}



}  // namespace detail

void ModelLayer::Impl::updateWords(int c) {
  const uint8_t prev = recent[0];
  const uint32_t k = cls[c];
  const uint32_t k2 = k & 3, k3 = (k >> 2) & 7, k4 = (k >> 5) & 15, k5 = k >> 9;
  if (c == 'R' || c == 'P' || c == ']')
    b3 = (b3 & 0xFFFFFFF8ull) | 3;
  else if (c == 'M')
    b3 = (b3 & 0xFFFFFFF8ull) | 4;
  b2 = b2 * 4 + k2;
  b3 = b3 * 8 + k3;
  // stream3bR: maintained by the original, read by nothing -> omitted
  if (c == 10 || c == ')') b3 <<= 6;
  if (c == 'Q') b3 = b3 * 8 + k3;
  sel.b2streamcxt = uint32_t(b2 & 0x3FF);
  sel.b3streamcxt = uint32_t(b3 & 0x1FF);
  if (k2 != (cls[prev] & 3u)) s2R = s2R * 4 + k2;
  b4 = b4 * 16 + k4;
  mx18cxt = mx18cxt * 16 + k5;
  sel.mx18 = uint32_t(mx18cxt & 0xFF);
  wflags <<= 1;
  const bool lower = c >= 'a' && c <= 'z';
  if (lower || c >= 0x80) {
    words[7] = words[7] * 15952 + uint64_t(c);
    if (prev != 12) wflags |= 1;
  } else {
    words[7] = 0;
  }
  if (lower || (c >= '0' && c <= '9') || c == 8 || c == 6 || c >= 0x80) {
    words[0] = (words[0] * 15952 + uint64_t(c)) & 0xFFFFFFFull;
    words[1] = words[1] * 8416 + uint64_t(c);
  } else {
    for (int i = 6; i >= 2; i--) words[i] = words[i - 1];
    words[1] = 0;
  }
  if (c == 10)
    wflags = 0xFFFC;
  else if (c == '.' || c == ',')
    wflags |= 0xFFC;
  sel.mx5 = uint32_t(b2 & 0xFFFF);
  sel.mx7 = uint32_t(b4 & 0xFF);
  mx8 = (mx8 * 4 + uint32_t(b3 & 63)) & 0x3FFF;
  sel.mx8 = mx8;
  mx9cxt = (mx9cxt * 16 + uint32_t(c)) & 0xFF;
  sel.mx14 = uint32_t(c) * 256 + prev;
  sel.mx15 = uint32_t(prev) * 256 + recent[1];
  // first double-indirect context: follower of the previous occurrence of the last 3 bytes.
  // Decision: index a 2^24 table by the three bytes directly instead of the spec's 209^3
  // dense-digit table: same function for the 208-value alphabet, also correct for any
  // vocabulary, no multiplications, 7 MB more.
  ind1tab[ind1idx] = uint8_t(c);
  ind1idx = ((uint32_t(recent[1]) << 16) | (uint32_t(prev) << 8) | uint32_t(c)) & 0xFFFFFF;
  ind1v = ind1tab[ind1idx];
  // second double-indirect context: 30-bit rolling hash of the followers of the last byte
  ind5tab[prev] = uint32_t((ind5v * 64 + uint64_t(c)) & 0x3FFFFFFF);
  ind5v = ind5tab[c];
}

void ModelLayer::Impl::byteStep(int c) {
  // ---- context manager (UpdateContexts at a byte boundary)
  longest = 0;
  lineBreak = c == 10 ? 0 : (lineBreak < 99 ? lineBreak + 1 : 99);
  hist[pos & hmask] = uint8_t(c);
  pos++;
  updateWords(c);
  {  // recent_bytes_ shift as one 64-bit register (little endian: recent[0] lowest)
    uint64_t r;
    std::memcpy(&r, recent, 8);
    r = (r << 8) | uint64_t(c);
    std::memcpy(recent, &r, 8);
  }
  // wrt_context_: read by nothing -> omitted
  // context hashes (order n, b bits per byte): v = (v << b) + c mod 2^(n*b)
  const uint64_t cc = uint64_t(c);
  ch[0] = 0;                                              // order 0
  ch[1] = cc;                                             // order 1, 8 bits
  ch[2] = ((ch[2] << 4) + cc) & ((1ull << 28) - 1);       // order 7, 4 bits
  ch[3] = ((ch[3] << 3) + cc) & ((1ull << 33) - 1);       // order 11, 3 bits
  ch[4] = ((ch[4] << 2) + cc) & ((1ull << 26) - 1);       // order 13, 2 bits
  // sparse contexts over words_: w[i] + 256 w[j] + 899 w[k] for the index lists
  // (0) (0,1) (1) (1,2) (1,3) (2,3) (3,4) (1,2,4) (2,3,4) (2) (1,2,3) (7,2)
  const uint64_t w0 = words[0], w1 = words[1], w2 = words[2], w3 = words[3], w4 = words[4];
  sp[0] = w0;
  sp[1] = w0 + 256 * w1;
  sp[2] = w1;
  sp[3] = w1 + 256 * w2;
  sp[4] = w1 + 256 * w3;
  sp[5] = w2 + 256 * w3;
  sp[6] = w3 + 256 * w4;
  sp[7] = w1 + 256 * w2 + 899 * w4;
  sp[8] = w2 + 256 * w3 + 899 * w4;
  sp[9] = w2;
  sp[10] = w1 + 256 * w2 + 899 * w3;
  sp[11] = words[7] + 256 * w2;
  bctx.update(uint8_t(c));
  dirRowP = dirP + size_t(bctx.row) * kDirRow;
  dirRowN = dirN + size_t(bctx.row) * kDirRow;
  prefetchW(dirRowP);
  prefetchW(dirRowN);
  // ---- byte updates of the models
  bracket.byteUpdate(uint8_t(c));
  // phase 1: every table address of this byte, prefetched before anything is read
  for (int m = 0; m < kNumMatch; m++) {
    MatchModel& M = mm[m];
    if (M.shift) {
      const uint64_t h = mix64(*M.ctx ^ M.salt);
      M.slot = h >> M.shift;
      M.chk = uint32_t(h >> 8) & 0xFFFFFF;
    } else {
      M.slot = *M.ctx & M.imask;
    }
    prefetchW(M.table + M.slot);
  }
  if (flags & kSpecIndirect) {
    specIndirectRows();
  } else {
    for (int i = 0; i < kNumIndirect; i++) {
      IndirectModel& I = im[i];
      I.h = mix64(*I.ctx ^ I.salt);
      I.bucket = itab + ((I.h >> (64 - ibits)) << 6);
      prefetchW(I.bucket);
    }
  }
  pending = true;
  // longest_match_ only depends on lengths, which a lookup does not raise
  for (int m = 0; m < kNumMatch; m++) {
    const uint32_t l = uint32_t(mm[m].len) >> 5;
    if (l > longest) longest = l;
  }
  // phase 2 (reading the candidates) is deferred to the first predict() or matchChannel()
  // call, so that the integrator's work in between (PPMd byte update...) hides the misses.
  mpending = true;
  gm.byteUpdate(uint8_t(c));
}

// Second-nibble bucket addresses of the indirect models (once per byte, after bit 4).
void ModelLayer::Impl::nibbleStep() {
  const uint64_t n1 = (bitctx & 15) + 1;
  for (int i = 0; i < kNumIndirect; i++) {
    IndirectModel& I = im[i];
    const uint64_t h2 = mix64(I.h + n1 * 0x9E3779B97F4A7C15ull);
    I.h = h2;
    I.bucket = itab + ((h2 >> (64 - ibits)) << 6);
    prefetchW(I.bucket);
  }
  pending = true;
}

}  // namespace models

