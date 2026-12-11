// semcache_simd.h - integer kernels of SEMCACHE behind a portable wrapper
// (NEON arm64 / AVX2 x86-64 / scalar).  Internal to src/semcache.
//
// All kernels are exact integer arithmetic with no possible overflow for the
// value ranges used (|x| <= 127, signs +-1, 4-bit values in [-8, 7]), so the
// three implementations return identical results by construction; the order
// of the (associative) integer sums is nonetheless fixed in each.
//
// Define SEMCACHE_SCALAR to force the scalar path (tests compare against it).
#ifndef NEIF_SEMCACHE_SIMD_H
#define NEIF_SEMCACHE_SIMD_H

#include <cstdint>
#include <cstring>

#if !defined(SEMCACHE_SCALAR) && defined(__AVX2__)
#include <immintrin.h>
#define SEMCACHE_AVX2 1
#elif !defined(SEMCACHE_SCALAR) && (defined(__ARM_NEON) || defined(__aarch64__))
#include <arm_neon.h>
#define SEMCACHE_NEON 1
#endif

namespace neif {
namespace semcache {
namespace simd {

inline const char* Backend() {
#if defined(SEMCACHE_AVX2)
  return "avx2";
#elif defined(SEMCACHE_NEON)
#if defined(__ARM_FEATURE_DOTPROD)
  return "neon-dotprod";
#else
  return "neon";
#endif
#else
  return "scalar";
#endif
}

// ---------------------------------------------------------------- scalar
inline int32_t SignDotScalar(const int8_t* x, const int8_t* s, int n) {
  int32_t a = 0;
  for (int i = 0; i < n; i++) a += (int32_t)x[i] * (int32_t)s[i];
  return a;
}
inline void NibbleDotScalar(const int8_t* qe, const int8_t* qo, const uint8_t* p, int32_t* dot,
                            int32_t* nrm) {
  int32_t d = 0, q = 0;
  for (int i = 0; i < 64; i++) {
    int lo = (int)(int8_t)(uint8_t)(p[i] << 4) >> 4;
    int hi = (int)(int8_t)p[i] >> 4;
    d += qe[i] * lo + qo[i] * hi;
    q += lo * lo + hi * hi;
  }
  *dot = d;
  *nrm = q;
}

// ------------------------------------------------------------ dispatchers
// Dot products of x (n values, n a multiple of 32, |x| <= 127) with `rows`
// rows of +-1 signs (row r at s + r*n); out[r].  Four rows per pass so x is
// loaded once per four rows.
inline void SignDotRows(const int8_t* x, const int8_t* s, int rows, int n, int32_t* out) {
#if defined(SEMCACHE_AVX2)
  // sign-flip x by the row, add adjacent bytes into 16-bit sums (maddubs with
  // ones; |sum| <= 254), widen pairs to 32 bits (madd with ones), accumulate.
  const __m256i one8 = _mm256_set1_epi8(1), one16 = _mm256_set1_epi16(1);
  int r = 0;
  // Each maddubs(1, sign(x, s)) lane is in [-254, 254]; over <= 64 chunks (2048 bytes)
  // the int16 sum stays within +-16256 (< 32767), so widen to int32 once per 2048 bytes.
  for (; r + 4 <= rows; r += 4) {
    const int8_t* s0 = s + (size_t)r * n;
    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
    for (int i0 = 0; i0 < n; i0 += 2048) {
      int i1 = i0 + 2048 < n ? i0 + 2048 : n;
      __m256i t0 = _mm256_setzero_si256(), t1 = t0, t2 = t0, t3 = t0;
      for (int i = i0; i < i1; i += 32) {
        __m256i xv = _mm256_loadu_si256((const __m256i*)(x + i));
        t0 = _mm256_add_epi16(t0, _mm256_maddubs_epi16(one8, _mm256_sign_epi8(xv, _mm256_loadu_si256((const __m256i*)(s0 + i)))));
        t1 = _mm256_add_epi16(t1, _mm256_maddubs_epi16(one8, _mm256_sign_epi8(xv, _mm256_loadu_si256((const __m256i*)(s0 + n + i)))));
        t2 = _mm256_add_epi16(t2, _mm256_maddubs_epi16(one8, _mm256_sign_epi8(xv, _mm256_loadu_si256((const __m256i*)(s0 + 2 * n + i)))));
        t3 = _mm256_add_epi16(t3, _mm256_maddubs_epi16(one8, _mm256_sign_epi8(xv, _mm256_loadu_si256((const __m256i*)(s0 + 3 * n + i)))));
      }
      a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(t0, one16));
      a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(t1, one16));
      a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(t2, one16));
      a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(t3, one16));
    }
    __m256i h01 = _mm256_hadd_epi32(a0, a1), h23 = _mm256_hadd_epi32(a2, a3);
    __m256i h = _mm256_hadd_epi32(h01, h23);  // per lane: r0 r1 r2 r3
    __m128i t = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
    _mm_storeu_si128((__m128i*)(out + r), t);
  }
  for (; r < rows; r++) out[r] = SignDotScalar(x, s + (size_t)r * n, n);
#elif defined(SEMCACHE_NEON)
  int r = 0;
  for (; r + 4 <= rows; r += 4) {
    const int8_t* s0 = s + (size_t)r * n;
    int32x4_t a0 = vdupq_n_s32(0), a1 = a0, a2 = a0, a3 = a0;
    for (int i = 0; i < n; i += 16) {
      int8x16_t xv = vld1q_s8(x + i);
#if defined(__ARM_FEATURE_DOTPROD)
      a0 = vdotq_s32(a0, xv, vld1q_s8(s0 + i));
      a1 = vdotq_s32(a1, xv, vld1q_s8(s0 + n + i));
      a2 = vdotq_s32(a2, xv, vld1q_s8(s0 + 2 * n + i));
      a3 = vdotq_s32(a3, xv, vld1q_s8(s0 + 3 * n + i));
#else
      int8x16_t v0 = vld1q_s8(s0 + i), v1 = vld1q_s8(s0 + n + i);
      int8x16_t v2 = vld1q_s8(s0 + 2 * n + i), v3 = vld1q_s8(s0 + 3 * n + i);
      a0 = vpadalq_s16(a0, vmlal_high_s8(vmull_s8(vget_low_s8(xv), vget_low_s8(v0)), xv, v0));
      a1 = vpadalq_s16(a1, vmlal_high_s8(vmull_s8(vget_low_s8(xv), vget_low_s8(v1)), xv, v1));
      a2 = vpadalq_s16(a2, vmlal_high_s8(vmull_s8(vget_low_s8(xv), vget_low_s8(v2)), xv, v2));
      a3 = vpadalq_s16(a3, vmlal_high_s8(vmull_s8(vget_low_s8(xv), vget_low_s8(v3)), xv, v3));
#endif
    }
    int32x4_t h = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
    vst1q_s32(out + r, h);
  }
  for (; r < rows; r++) out[r] = SignDotScalar(x, s + (size_t)r * n, n);
#else
  for (int r = 0; r < rows; r++) out[r] = SignDotScalar(x, s + (size_t)r * n, n);
#endif
}

// Cosine parts of a query key against one stored entry: qe/qo are the even
// and odd components of the 128-value int8 query (64 each), p the 64 packed
// bytes (two 4-bit two's-complement values, even component in the low half).
// dot = sum q*v, nrm = sum v*v over the 128 unpacked values.
inline void NibbleDotBias(const int8_t* qe, const int8_t* qo, int32_t qsum8, const uint8_t* p,
                          int32_t* dot, int32_t* nrm) {
#if defined(SEMCACHE_AVX2)
  const __m256i m4 = _mm256_set1_epi8(0x0F), b8 = _mm256_set1_epi8(8);
  const __m256i one16 = _mm256_set1_epi16(1), z = _mm256_setzero_si256();
  // (n - 8)^2 for offset nibble n = (raw_nibble ^ 8) in [0, 15]
  const __m256i sq_lut = _mm256_setr_epi8(
      64, 49, 36, 25, 16, 9, 4, 1, 0, 1, 4, 9, 16, 25, 36, 49,
      64, 49, 36, 25, 16, 9, 4, 1, 0, 1, 4, 9, 16, 25, 36, 49);
  __m256i d16 = z, q64 = z;
  for (int i = 0; i < 64; i += 32) {
    __m256i b = _mm256_loadu_si256((const __m256i*)(p + i));
    // lo_off = (raw ^ 8) = signed + 8, unsigned in [0, 15]: maddubs directly, no abs/sign
    __m256i lo_off = _mm256_xor_si256(_mm256_and_si256(b, m4), b8);
    __m256i hi_off = _mm256_xor_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), m4), b8);
    __m256i e = _mm256_loadu_si256((const __m256i*)(qe + i));
    __m256i o = _mm256_loadu_si256((const __m256i*)(qo + i));
    // 4 maddubs sums per lane <= 4 * 2 * 15 * 128 = 15360 < 32767: exact in int16
    d16 = _mm256_add_epi16(d16, _mm256_maddubs_epi16(lo_off, e));
    d16 = _mm256_add_epi16(d16, _mm256_maddubs_epi16(hi_off, o));
    __m256i sq = _mm256_add_epi8(_mm256_shuffle_epi8(sq_lut, lo_off),
                                 _mm256_shuffle_epi8(sq_lut, hi_off));
    q64 = _mm256_add_epi64(q64, _mm256_sad_epu8(sq, z));
  }
  __m256i d32 = _mm256_madd_epi16(d16, one16);
  __m128i dt = _mm_add_epi32(_mm256_castsi256_si128(d32), _mm256_extracti128_si256(d32, 1));
  dt = _mm_add_epi32(dt, _mm_shuffle_epi32(dt, 0x4E));
  dt = _mm_add_epi32(dt, _mm_shuffle_epi32(dt, 0xB1));
  *dot = _mm_cvtsi128_si32(dt) - qsum8;
  __m128i qt = _mm_add_epi64(_mm256_castsi256_si128(q64), _mm256_extracti128_si256(q64, 1));
  qt = _mm_add_epi64(qt, _mm_unpackhi_epi64(qt, qt));
  *nrm = _mm_cvtsi128_si32(qt);
#elif defined(SEMCACHE_NEON)
  (void)qsum8;
  int32x4_t d = vdupq_n_s32(0), q = d;
  for (int i = 0; i < 64; i += 16) {
    int8x16_t b = vreinterpretq_s8_u8(vld1q_u8(p + i));
    int8x16_t lo = vshrq_n_s8(vshlq_n_s8(b, 4), 4);
    int8x16_t hi = vshrq_n_s8(b, 4);
    int8x16_t e = vld1q_s8(qe + i), o = vld1q_s8(qo + i);
#if defined(__ARM_FEATURE_DOTPROD)
    d = vdotq_s32(d, e, lo);
    d = vdotq_s32(d, o, hi);
    q = vdotq_s32(q, lo, lo);
    q = vdotq_s32(q, hi, hi);
#else
    d = vpadalq_s16(d, vmlal_high_s8(vmull_s8(vget_low_s8(e), vget_low_s8(lo)), e, lo));
    d = vpadalq_s16(d, vmlal_high_s8(vmull_s8(vget_low_s8(o), vget_low_s8(hi)), o, hi));
    q = vpadalq_s16(q, vmlal_high_s8(vmull_s8(vget_low_s8(lo), vget_low_s8(lo)), lo, lo));
    q = vpadalq_s16(q, vmlal_high_s8(vmull_s8(vget_low_s8(hi), vget_low_s8(hi)), hi, hi));
#endif
  }
  *dot = vaddvq_s32(d);
  *nrm = vaddvq_s32(q);
#else
  (void)qsum8;
  NibbleDotScalar(qe, qo, p, dot, nrm);
#endif
}

inline void NibbleDot(const int8_t* qe, const int8_t* qo, const uint8_t* p, int32_t* dot,
                      int32_t* nrm) {
#if defined(SEMCACHE_AVX2)
  int32_t s = 0;
  for (int i = 0; i < 64; i++) s += (int32_t)qe[i] + (int32_t)qo[i];
  NibbleDotBias(qe, qo, s * 8, p, dot, nrm);
#else
  NibbleDotBias(qe, qo, 0, p, dot, nrm);
#endif
}

// Index of the slot with the smallest 32-bit counter among the valid slots of a
// bucket (slot stride 16 bytes, counter in the first 4), the lowest index on
// ties; empty slots have counter 0 and therefore come first.
inline int OldestSlot(const uint8_t* bucket, int slots) {
  int best = 0;
  uint32_t bc;
  std::memcpy(&bc, bucket, 4);
  for (int i = 1; i < slots; i++) {
    uint32_t c;
    std::memcpy(&c, bucket + 16 * i, 4);
    if (c < bc) {
      bc = c;
      best = i;
    }
  }
  return best;
}

// Bit-identical partial counting-sort scatter: for i in [0, nc), if cdist[i] <= cut,
// append cidx[i] to order[start[cdist[i]]++].  Caller pads cdist[nc .. ((nc+31)&~31)-1] = 255
// (cut < 96 < 255).  Preserves exact visiting order across AVX2, NEON, and scalar.
inline void ScatterLeq(const uint8_t* cdist, const uint32_t* cidx, int nc, uint8_t cut,
                       int* start, uint32_t* order) {
#if defined(SEMCACHE_AVX2)
  const __m256i vcut = _mm256_set1_epi8((char)cut);
  for (int i = 0; i < nc; i += 32) {
    __m256i v = _mm256_loadu_si256((const __m256i*)(cdist + i));
    uint32_t mask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_min_epu8(v, vcut), v));
    while (mask) {
      int j = __builtin_ctz(mask);
      mask &= mask - 1;
      int k = i + j;
      order[start[cdist[k]]++] = cidx[k];
    }
  }
#elif defined(SEMCACHE_NEON) && defined(__aarch64__)
  const uint8x16_t vcut = vdupq_n_u8(cut);
  static constexpr uint8_t kBitW[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  const uint8x16_t bw = vld1q_u8(kBitW);
  for (int i = 0; i < nc; i += 16) {
    uint8x16_t m = vandq_u8(vcleq_u8(vld1q_u8(cdist + i), vcut), bw);
    uint32_t mask = (uint32_t)vaddv_u8(vget_low_u8(m)) | ((uint32_t)vaddv_u8(vget_high_u8(m)) << 8);
    while (mask) {
      int j = __builtin_ctz(mask);
      mask &= mask - 1;
      int k = i + j;
      order[start[cdist[k]]++] = cidx[k];
    }
  }
#else
  for (int i = 0; i < nc; i++) {
    uint8_t d = cdist[i];
    if (d <= cut) order[start[d]++] = cidx[i];
  }
#endif
}

}  // namespace simd
}  // namespace semcache
}  // namespace neif

#endif
