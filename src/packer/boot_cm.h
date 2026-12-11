// boot_cm.h - the stage-1 bootstrap coder: a count-mixing coder over byte
// masks in the manner of Crinkler / oneKpaq (SPEC ch.13 "The stage-1
// context mixer over byte masks").  C reference of the hand-written decoder
// in stub1_decode.inc; the two are checked against each other by
// tests/packer_stub_test.cpp (under Rosetta on macOS, natively on Linux).
//
//   state: 64-bit history (last 8 bytes, newest lowest), partial byte with
//          leading 1, 2^22 slots of two 8-bit counts (n0, n1).
//   slot:  h = partial; for each set mask bit j (increasing distance):
//          h = h*0x100000001B3 + byte(j+1 back); h += i*0x9E3779B97F4A7C15;
//          h *= 0x2545F4914F6CDD1D; slot = h >> 42.
//   p1:    s0 = s1 = 3; per model: if exactly one count is zero double the
//          other; s += count << weight;  p = s1*4096/(s0+s1), clamped 1..4095
//          (the upper clamp never triggers because s0 >= 3).
//   update: seen count +1 up to 255; other count, if > 1, becomes n/2+1.
//   coder: the stage-2 coder with 12-bit probabilities.
#pragma once
#include <stdint.h>
#include <stddef.h>

namespace packer {
namespace boot {

enum { kModels = 9, kTableBits = 22 };

struct Models {
  uint8_t mask[kModels];
  uint8_t weight[kModels];
};

// The spec's tuned list (found for the original stage 2).  Our stage 2 is a
// different program, so the build re-searches (Search() below); this list
// is only the starting point and the fallback.
static const Models kDefaultModels = {{0x01, 0x02, 0x03, 0x04, 0x00, 0x11, 0x06, 0x05, 0x09},
                                      {2, 1, 3, 0, 0, 3, 2, 3, 2}};

struct State {
  uint8_t* table;  // 2 << kTableBits bytes, zeroed
  uint64_t hist;
  uint32_t partial;
  uint8_t* slot[kModels];
};

static inline int Predict(State* s, const Models& m, int nmodels) {
  uint64_t s0 = 3, s1 = 3;
  for (int i = 0; i < nmodels; i++) {
    uint64_t h = s->partial;
    uint64_t hh = s->hist;
    for (int j = 0; j < 8; j++, hh >>= 8)
      if (m.mask[i] >> j & 1) h = h * 0x100000001B3ull + (hh & 0xFF);
    h += uint64_t(i) * 0x9E3779B97F4A7C15ull;
    h *= 0x2545F4914F6CDD1Dull;
    uint8_t* p = s->table + (h >> (64 - kTableBits)) * 2;
    s->slot[i] = p;
    uint64_t n0 = p[0], n1 = p[1];
    if (n0 == 0) n1 <<= 1;
    if (n1 == 0) n0 <<= 1;
    s0 += n0 << m.weight[i];
    s1 += n1 << m.weight[i];
  }
  uint64_t p = (s1 << 12) / (s0 + s1);
  if (p < 1) p = 1;
  if (p > 4095) p = 4095;
  return int(p);
}

static inline void Update(State* s, int nmodels, int y) {
  for (int i = 0; i < nmodels; i++) {
    uint8_t* p = s->slot[i];
    if (p[y] < 255) p[y]++;
    if (p[y ^ 1] > 1) p[y ^ 1] = uint8_t((p[y ^ 1] >> 1) + 1);
  }
  s->partial = (s->partial << 1) | uint32_t(y);
  if (s->partial >= 256) {
    s->hist = (s->hist << 8) | (s->partial & 0xFF);
    s->partial = 1;
  }
}

static inline void Reset(State* s, uint8_t* table) {
  s->table = table;
  s->hist = 0;
  s->partial = 1;
}

// Encode n bytes; out must hold at least 2*n + 8 bytes.  Returns length.
static inline size_t Encode(const uint8_t* in, size_t n, uint8_t* out, uint8_t* table,
                            const Models& m, int nmodels = kModels) {
  State s;
  Reset(&s, table);
  uint32_t x1 = 0, x2 = 0xFFFFFFFFu;
  size_t o = 0;
  for (size_t i = 0; i < n; i++)
    for (int b = 7; b >= 0; b--) {
      int y = (in[i] >> b) & 1;
      int p = Predict(&s, m, nmodels);
      uint32_t xm = x1 + uint32_t((uint64_t(x2 - x1) * uint32_t(p)) >> 12);
      if (y) x2 = xm;
      else x1 = xm + 1;
      while (((x1 ^ x2) & 0xFF000000u) == 0) {
        out[o++] = uint8_t(x2 >> 24);
        x1 <<= 8;
        x2 = (x2 << 8) | 255;
      }
      Update(&s, nmodels, y);
    }
  for (int i = 0; i < 4; i++) {
    out[o++] = uint8_t(x1 >> 24);
    x1 <<= 8;
  }
  return o;
}

// Incremental decoder (the host unpacker decodes the stage-2 descriptor
// first to learn the length).
struct Dec {
  State s;
  Models m;
  uint32_t x1, x2, x;
  const uint8_t* in;
  size_t n, pos;
  uint32_t Next() { uint32_t c = pos < n ? in[pos] : 0; pos++; return c; }
  void Init(const uint8_t* src, size_t len, uint8_t* table, const Models& models) {
    Reset(&s, table);
    m = models;
    in = src; n = len; pos = 0;
    x1 = 0; x2 = 0xFFFFFFFFu; x = 0;
    for (int i = 0; i < 4; i++) x = (x << 8) | Next();
  }
  int Byte() {
    for (int b = 0; b < 8; b++) {
      int p = Predict(&s, m, kModels);
      uint32_t xm = x1 + uint32_t((uint64_t(x2 - x1) * uint32_t(p)) >> 12);
      int y = x <= xm;
      if (y) x2 = xm;
      else x1 = xm + 1;
      while (((x1 ^ x2) & 0xFF000000u) == 0) {
        x1 <<= 8;
        x2 = (x2 << 8) | 255;
        x = (x << 8) | Next();
      }
      Update(&s, kModels, y);
    }
    return int(s.hist & 0xFF);
  }
};

}  // namespace boot
}  // namespace packer
