// z3_math.h - shared helpers for zone-3 (metadata block & census line) coding.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

namespace z3 {

// Time-bounded (tau = 1200 s, max 64 entries) Part B2 timestamp forecast ring.
struct B2Ring {
  static constexpr int kMax = 64;
  static constexpr int64_t kTau = 1200;
  uint64_t r[kMax] = {};
  int64_t t[kMax] = {};
  int n = 0;

  void add(uint64_t rev, int64_t ts) {
    if (n == kMax) {
      std::memmove(r, r + 1, (kMax - 1) * sizeof(uint64_t));
      std::memmove(t, t + 1, (kMax - 1) * sizeof(int64_t));
      --n;
    }
    r[n] = rev;
    t[n] = ts;
    ++n;
  }

  int64_t forecast_dt(uint64_t rn) const {
    if (n < 2) return 0;
    int last = n - 1, j = 0;
    while (j + 2 < n && t[last] - t[j] > kTau) ++j;
    int64_t span_r = (int64_t)r[last] - (int64_t)r[j];
    int64_t span_t = t[last] - t[j];
    if (span_r <= 0) return 0;
    __int128 num = (__int128)((int64_t)rn - (int64_t)r[last]) * span_t;
    __int128 q = num / span_r;
    if ((num % span_r != 0) && ((num < 0) != (span_r < 0))) --q;
    if (q < -200000000) q = -200000000;
    if (q > 200000000) q = 200000000;
    return (int64_t)q;
  }
};

inline int u64_bitlen(uint64_t a) {
  int bl = 0;
  while (a > 0) { ++bl; a >>= 1; }
  return bl;
}

// Self-delimiting signed binary-prefix int in 0x80..0xFF (all in kFrozenSet):
//   0x80       : 0
//   0x81..0x8F : +1..+15
//   0x90..0x9E : -1..-15
//   0x9F..0xD6 : bl=5..32, sign s in {0,1}, followed by ceil((bl-1)/7) bytes in 0x80..0xFF
inline bool encode_signed(int64_t r, std::string& out) {
  uint64_t a = r < 0 ? (uint64_t)0 - (uint64_t)r : (uint64_t)r;
  if (a == 0) { out.push_back((char)0x80); return true; }
  if (a <= 15) {
    out.push_back((char)(r > 0 ? (0x80 + a) : (0x8F + a)));
    return true;
  }
  int bl = u64_bitlen(a);
  if (bl < 5 || bl > 32) return false;
  out.push_back((char)(0x9F + (bl - 5) * 2 + (r < 0 ? 1 : 0)));
  uint64_t m = a - (1ULL << (bl - 1));
  int left = bl - 1;
  while (left > 0) {
    int take = left >= 7 ? 7 : left;
    left -= take;
    out.push_back((char)(0x80u | ((m >> left) & ((1u << take) - 1u))));
  }
  return true;
}

struct BinHdr {
  int nbits = 0, sign = 0;
  int64_t val = 0;
};

inline BinHdr decode_signed_hdr(uint8_t h) {
  BinHdr r;
  if (h == 0x80) return r;
  if (h <= 0x8F) { r.val = (int64_t)(h - 0x80); return r; }
  if (h <= 0x9E) { r.val = -(int64_t)(h - 0x8F); return r; }
  int k = h - 0x9F;
  int bl = 5 + (k >> 1);
  r.sign = k & 1;
  r.nbits = bl - 1;
  r.val = (int64_t)(1ULL << (bl - 1));
  return r;
}

inline bool decode_signed(std::string_view s, size_t& pos, int64_t& val) {
  if (pos >= s.size()) return false;
  uint8_t h = (uint8_t)s[pos++];
  if (h < 0x80 || h > 0xD6) return false;
  BinHdr bh = decode_signed_hdr(h);
  if (bh.nbits == 0) { val = bh.val; return true; }
  uint64_t m = 0;
  int left = bh.nbits;
  while (left > 0) {
    if (pos >= s.size()) return false;
    uint8_t c = (uint8_t)s[pos++];
    int take = left >= 7 ? 7 : left;
    if (c < 0x80 || (c & 0x7Fu) >= (1u << take)) return false;
    m = (m << take) | (uint64_t)(c & 0x7Fu);
    left -= take;
  }
  uint64_t a = (uint64_t)bh.val + m;
  val = bh.sign ? -(int64_t)a : (int64_t)a;
  return true;
}

struct HdrClass { int cls, sign, n_in_cls; };

inline HdrClass hdr_class(uint8_t h) {
  if (h == 0x80) return {0, -1, 1};
  if (h <= 0x8F) { int bl = u64_bitlen((uint64_t)(h - 0x80)); return {bl, 0, 1 << (bl - 1)}; }
  if (h <= 0x9E) { int bl = u64_bitlen((uint64_t)(h - 0x8F)); return {bl, 1, 1 << (bl - 1)}; }
  int k = h - 0x9F;
  return {5 + (k >> 1), k & 1, 1};
}

// Exact P(bit==1 | partial byte bitctx) from symbol weights w[0..n-1] for bytes base..base+n-1.
inline float hist_bit_prob(const double* w, int base, int n, int bitctx) {
  int depth = 31 - __builtin_clz((unsigned)bitctx);
  int prefix = bitctx - (1 << depth);
  int s = prefix << (8 - depth);
  int mid = s + (1 << (7 - depth));
  int e = s + (1 << (8 - depth));
  int lo = s > base ? s : base;
  int hi = e < base + n ? e : base + n;
  if (lo >= hi) return -1.0f;
  double w0 = 0.0, w1 = 0.0;
  for (int b = lo; b < hi; ++b) {
    if (b < mid) w0 += w[b - base];
    else w1 += w[b - base];
  }
  double tot = w0 + w1;
  return tot > 0.0 ? (float)(w1 / tot) : -1.0f;
}

inline float blend_prob(float p_field, float p_cm, float w_field) {
  auto cl = [](float x) { return x < 1e-5f ? 1e-5f : (x > 1.0f - 1e-5f ? 1.0f - 1e-5f : x); };
  p_field = cl(p_field);
  p_cm = cl(p_cm);
  double lf = std::log((double)p_field / (1.0 - (double)p_field));
  double lc = std::log((double)p_cm / (1.0 - (double)p_cm));
  double z = (double)w_field * lf + (1.0 - (double)w_field) * lc;
  return (float)(1.0 / (1.0 + std::exp(-z)));
}

}  // namespace z3
