// vocab.h - the frozen 208-value byte set, 256-bit byte masks, forced-bit rows,
// and the stream/raw alphabet permutation (SPEC ch.2 "Alphabet permutation",
// ch.4 "The resulting alphabet of 208 values", ch.11 "Vocabulary").
#pragma once
#include <cstdint>
#include <cstring>

namespace coder {

// ---------------------------------------------------------------------------
// Bitset256: a set of byte values.  Bit v of word v>>6.
struct Bitset256 {
  uint64_t w[4] = {0, 0, 0, 0};

  constexpr Bitset256() = default;
  constexpr bool Has(int v) const { return (w[v >> 6] >> (v & 63)) & 1; }
  void Set(int v) { w[v >> 6] |= 1ull << (v & 63); }
  void Clear(int v) { w[v >> 6] &= ~(1ull << (v & 63)); }
  void SetRange(int lo, int hi) {  // inclusive
    for (int v = lo; v <= hi; ++v) Set(v);
  }
  int Count() const {
    return __builtin_popcountll(w[0]) + __builtin_popcountll(w[1]) +
           __builtin_popcountll(w[2]) + __builtin_popcountll(w[3]);
  }
  bool Empty() const { return (w[0] | w[1] | w[2] | w[3]) == 0; }
  Bitset256 operator|(const Bitset256& o) const {
    Bitset256 r;
    for (int i = 0; i < 4; ++i) r.w[i] = w[i] | o.w[i];
    return r;
  }
  Bitset256 operator&(const Bitset256& o) const {
    Bitset256 r;
    for (int i = 0; i < 4; ++i) r.w[i] = w[i] & o.w[i];
    return r;
  }
  Bitset256 operator~() const {
    Bitset256 r;
    for (int i = 0; i < 4; ++i) r.w[i] = ~w[i];
    return r;
  }
  Bitset256& operator|=(const Bitset256& o) { return *this = *this | o; }
  Bitset256& operator&=(const Bitset256& o) { return *this = *this & o; }
  bool operator==(const Bitset256& o) const {
    return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2] && w[3] == o.w[3];
  }
  // Any member in [a, a+len) ; len is a power of two, a is len-aligned.
  bool AnyIn(int a, int len) const {
    if (len >= 64) {
      for (int k = a >> 6, e = (a + len) >> 6; k < e; ++k)
        if (w[k]) return true;
      return false;
    }
    return ((w[a >> 6] >> (a & 63)) & ((1ull << len) - 1)) != 0;
  }
  // 32-byte little-endian bitmap form (bit v%8 of byte v/8), as in the spec.
  void ToBytes(uint8_t out[32]) const {
    for (int v = 0; v < 256; ++v)
      if (Has(v)) out[v >> 3] |= uint8_t(1u << (v & 7));
      else out[v >> 3] &= uint8_t(~(1u << (v & 7)));
  }
  static Bitset256 FromBytes(const uint8_t in[32]) {
    Bitset256 r;
    for (int v = 0; v < 256; ++v)
      if ((in[v >> 3] >> (v & 7)) & 1) r.Set(v);
    return r;
  }
};

// The frozen set: 0x01-0x07, 0x09-0x0C, 0x20-0x39, 0x40, 0x4A-0x53, 0x58,
// 0x5B-0x5F, 0x61-0x7A, 0x80-0xFF  (208 values).
constexpr Bitset256 MakeFrozenSet() {
  Bitset256 s{};
  auto set = [&s](int lo, int hi) {
    for (int v = lo; v <= hi; ++v) s.w[v >> 6] |= 1ull << (v & 63);
  };
  set(0x01, 0x07); set(0x09, 0x0C); set(0x20, 0x39); set(0x40, 0x40);
  set(0x4A, 0x53); set(0x58, 0x58); set(0x5B, 0x5F); set(0x61, 0x7A);
  set(0x80, 0xFF);
  return s;
}
constexpr Bitset256 kFrozenSet = MakeFrozenSet();
static_assert(__builtin_popcountll(kFrozenSet.w[0]) + __builtin_popcountll(kFrozenSet.w[1]) +
                  __builtin_popcountll(kFrozenSet.w[2]) + __builtin_popcountll(kFrozenSet.w[3]) ==
              208, "frozen set must have 208 members");
static_assert(!kFrozenSet.Has(0), "byte 0 must be outside the alphabet");

inline Bitset256 FullSet() {
  Bitset256 s;
  s.w[0] = s.w[1] = s.w[2] = s.w[3] = ~0ull;
  return s;
}

// Token index of a set byte = number of members below it.
inline int VocabRank(const Bitset256& s, int v) {
  int r = 0;
  for (int k = 0; k < (v >> 6); ++k) r += __builtin_popcountll(s.w[k]);
  if (v & 63) r += __builtin_popcountll(s.w[v >> 6] & ((1ull << (v & 63)) - 1));
  return r;
}

// ---------------------------------------------------------------------------
// The stream <-> raw permutation of the dictionary transform (an involution):
// 0x7B..0x7E <-> 0x50..0x53, 0x3A..0x3F <-> 0x4A..0x4F (xor 0x70), 0x58 <-> 0x60.
constexpr int PermByte(int v) {
  return (v >= 0x7B && v <= 0x7E) ? v - 0x2B
       : (v >= 0x50 && v <= 0x53) ? v + 0x2B
       : (v >= 0x3A && v <= 0x3F) ? (v ^ 0x70)
       : (v >= 0x4A && v <= 0x4F) ? (v ^ 0x70)
       : v == 0x58 ? 0x60 : v == 0x60 ? 0x58 : v;
}
static_assert(PermByte(PermByte(0x3A)) == 0x3A && PermByte(0x7C) == 0x51 && PermByte(0x58) == 0x60,
              "permutation");

// ---------------------------------------------------------------------------
// Forced-bit rows.  A row is indexed by the partial-byte context ctx (1..255:
// a leading 1 followed by the bits already known, MSB first).  Entry -1: the
// bit is free; 0 / 1: every allowed value with this prefix has that next bit.
// If no allowed value shares the prefix the bit is free (spec).
struct ForcedRow {
  int8_t v[256];
};

inline void MakeForcedRow(const Bitset256& allowed, ForcedRow* row) {
  row->v[0] = -1;
  for (int ctx = 1; ctx < 256; ++ctx) {
    int i = 31 - __builtin_clz(unsigned(ctx));  // number of known bits
    int len = 256 >> i;                          // values sharing the prefix
    int a = (ctx - (1 << i)) * len;
    int half = len >> 1;
    bool any0 = allowed.AnyIn(a, half), any1 = allowed.AnyIn(a + half, half);
    row->v[ctx] = (any0 && !any1) ? 0 : (any1 && !any0) ? 1 : -1;
  }
}

// Forced bit computed on the fly from a mask (for one-off sets).
inline int ForcedBitOf(const Bitset256& allowed, int ctx) {
  int i = 31 - __builtin_clz(unsigned(ctx));
  int len = 256 >> i, a = (ctx - (1 << i)) * len, half = len >> 1;
  bool any0 = allowed.AnyIn(a, half), any1 = allowed.AnyIn(a + half, half);
  return (any0 && !any1) ? 0 : (any1 && !any0) ? 1 : -1;
}

}  // namespace coder
