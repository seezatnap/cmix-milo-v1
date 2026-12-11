// tf_kernels.cpp -- exact integer kernels of the engine (dense 4-bit matvec, sparse column
// matvec, attention score and value products).  All results are exact integers, so the
// NEON / AVX2 / scalar versions agree bit for bit whatever their internal order.
#include <cstring>

#include "tf_internal.h"
#include "tf_simd.h"

namespace tf {
namespace kern {
using simd::prefetch;
using simd::prefetch_stream;
// Stagger AVX2 dense weight prefetches 2 KiB ahead for the two 64-byte cache lines per output group.
#ifndef TF_PF_DIST
#define TF_PF_DIST 2048
#endif
constexpr int kPf = TF_PF_DIST;

// ============================================================================ dense
size_t dense_bytes(int rows, int cols) { return (size_t)rows * cols / 2; }

// (hot: called once from the cold loader, but it walks every weight; gcc would size-optimise it)
__attribute__((hot)) void dense_pack(const int8_t* q, int rows, int cols, uint8_t* dst) {
#if defined(TF_AVX2)
  // AVX2 layout ("lane per row"): groups of 8 rows; per group and column octet o (8 columns),
  // 32 bytes: byte 4r+j holds (w[r][8o+j]+8) | (w[r][8o+4+j]+8) << 4.  maddubs against the
  // broadcast activation quad gives (row, column pair) int16 lanes; madd(1) then yields one int32
  // lane per row: no horizontal reductions.
  for (int g = 0; g < rows / 8; g++)
    for (int o = 0; o < cols / 8; o++)
      for (int r = 0; r < 8; r++)
        for (int j = 0; j < 4; j++) {
          const int8_t* src = q + (size_t)(8 * g + r) * cols + 8 * o;
          dst[((size_t)g * (cols / 8) + o) * 32 + 4 * r + j] = (uint8_t)((src[j] + 8) | ((src[4 + j] + 8) << 4));
        }
  return;
#endif
  int nb = cols / 64;
  for (int g = 0; g < rows / 4; g++)
    for (int k = 0; k < nb; k++)
      for (int r = 0; r < 4; r++) {
        const int8_t* src = q + (size_t)(4 * g + r) * cols + 64 * k;
        uint8_t* d = dst + (((size_t)g * nb + k) * 4 + r) * 32;
        for (int j = 0; j < 32; j++) d[j] = (uint8_t)((src[j] + 8) | ((src[32 + j] + 8) << 4));
      }
}

static inline int32_t act_sum(const int8_t* a, int n) {
  int32_t s = 0;
  for (int i = 0; i < n; i++) s += a[i];
  return s;
}

#if defined(TF_NEON)
static inline int32x4_t dot4(int32x4_t acc, int8x16_t a, int8x16_t b) {
#if defined(TF_NEON_DOT)
  return vdotq_s32(acc, a, b);
#else
  int16x8_t lo = vmull_s8(vget_low_s8(a), vget_low_s8(b));
  int16x8_t hi = vmull_high_s8(a, b);
  return vaddq_s32(acc, vpaddq_s32(vpaddlq_s16(lo), vpaddlq_s16(hi)));
#endif
}
template <int L>
static inline int32x4_t dot4_lane(int32x4_t acc, int8x16_t a, int8x16_t q) {
#if defined(TF_NEON_DOT)
  return vdotq_laneq_s32(acc, a, q, L);
#else
  int8x16_t b = vreinterpretq_s8_s32(vdupq_laneq_s32(vreinterpretq_s32_s8(q), L));
  return dot4(acc, a, b);
#endif
}

// 8 output rows (two groups) at once: 16 independent accumulator chains.
static inline void dense8(const uint8_t* p, const int8_t* a, int nb, int32_t* out, int32_t corr) {
  const uint8x16_t m = vdupq_n_u8(15);
  int32x4_t z = vdupq_n_s32(0);
  int32x4_t c[8], d[8];
  for (int r = 0; r < 8; r++) c[r] = d[r] = z;
  const uint8_t* p0 = p;
  const uint8_t* p1 = p + (size_t)nb * 128;
  for (int i = 0; i < nb * 256; i += 64) prefetch_stream(p + kPf + i);
  for (int k = 0; k < nb; k++, p0 += 128, p1 += 128, a += 64) {
    int8x16_t a0 = vld1q_s8(a), a1 = vld1q_s8(a + 16), a2 = vld1q_s8(a + 32), a3 = vld1q_s8(a + 48);
#define TF_ROW(i, base)                                                   \
  {                                                                       \
    uint8x16_t w0 = vld1q_u8(base), w1 = vld1q_u8(base + 16);             \
    c[i] = dot4(c[i], vreinterpretq_s8_u8(vandq_u8(w0, m)), a0);          \
    d[i] = dot4(d[i], vreinterpretq_s8_u8(vandq_u8(w1, m)), a1);          \
    c[i] = dot4(c[i], vreinterpretq_s8_u8(vshrq_n_u8(w0, 4)), a2);        \
    d[i] = dot4(d[i], vreinterpretq_s8_u8(vshrq_n_u8(w1, 4)), a3);        \
  }
    TF_ROW(0, p0) TF_ROW(1, p0 + 32) TF_ROW(2, p0 + 64) TF_ROW(3, p0 + 96)
    TF_ROW(4, p1) TF_ROW(5, p1 + 32) TF_ROW(6, p1 + 64) TF_ROW(7, p1 + 96)
#undef TF_ROW
  }
  for (int r = 0; r < 8; r++) c[r] = vaddq_s32(c[r], d[r]);
  int32x4_t s0 = vpaddq_s32(vpaddq_s32(c[0], c[1]), vpaddq_s32(c[2], c[3]));
  int32x4_t s1 = vpaddq_s32(vpaddq_s32(c[4], c[5]), vpaddq_s32(c[6], c[7]));
  int32x4_t cv = vdupq_n_s32(corr);
  vst1q_s32(out, vsubq_s32(s0, cv));
  vst1q_s32(out + 4, vsubq_s32(s1, cv));
}
#elif defined(TF_AVX2)
typedef int32_t __attribute__((may_alias)) ai32_t;
// 1 group of 8 rows (lane-per-row 4-bit layout): 5 YMM regs (zero spills) and a single sequential
// L3 stream; measured -14.4% faster than NG=2 on AMD EPYC Milan (43.80 vs 51.15 us/row).
static inline __m256i dense_r8_one(const uint8_t* g, const int8_t* a, int no, __m256i corr) {
  const __m256i m = _mm256_set1_epi8(15);
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i c0 = _mm256_setzero_si256();
  for (int o0 = 0; o0 < no; o0 += 4) {
#if TF_PF_DIST > 0
    prefetch_stream(g + 32 * o0 + kPf);
    prefetch_stream(g + 32 * o0 + 64 + kPf);
#endif
    __m256i s0;
#define TF_OCT(t)                                                                                          \
  {                                                                                                        \
    int o = o0 + (t);                                                                                      \
    __m256i bl = _mm256_set1_epi32(*(const ai32_t*)(a + 8 * o));                                           \
    __m256i bh = _mm256_set1_epi32(*(const ai32_t*)(a + 8 * o + 4));                                       \
    __m256i w = _mm256_loadu_si256((const __m256i*)(g + 32 * o));                                          \
    __m256i p = _mm256_add_epi16(_mm256_maddubs_epi16(_mm256_and_si256(w, m), bl),                         \
                                 _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(w, 4), m), bh)); \
    s0 = ((t) == 0) ? p : _mm256_add_epi16(s0, p);                                                         \
  }
    TF_OCT(0) TF_OCT(1) TF_OCT(2) TF_OCT(3)
#undef TF_OCT
    c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(s0, ones));
  }
  return _mm256_sub_epi32(c0, corr);
}
// Batched 1 group of 8 rows x 2 activations (10 YMM regs -> zero spills): unpacks each weight ONCE.
static inline void dense_r8_b2(const uint8_t* g, const int8_t* const* a, int no, int32_t* const* out, int goff,
                               const int32_t* cs) {
  const __m256i m = _mm256_set1_epi8(15);
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i c0 = _mm256_setzero_si256(), c1 = c0;
  const int8_t *a0 = a[0], *a1 = a[1];
  for (int o0 = 0; o0 < no; o0 += 4) {
#if TF_PF_DIST > 0
    prefetch_stream(g + 32 * o0 + kPf);
    prefetch_stream(g + 32 * o0 + 64 + kPf);
#endif
    __m256i s0, s1;
#define TF_BOCT(t)                                                                                       \
  {                                                                                                      \
    int o = o0 + t;                                                                                      \
    __m256i w = _mm256_loadu_si256((const __m256i*)(g + 32 * o));                                        \
    __m256i wl = _mm256_and_si256(w, m);                                                                 \
    __m256i wh = _mm256_and_si256(_mm256_srli_epi16(w, 4), m);                                           \
    __m256i p0 = _mm256_add_epi16(_mm256_maddubs_epi16(wl, _mm256_set1_epi32(*(const ai32_t*)(a0 + 8 * o))), \
                                  _mm256_maddubs_epi16(wh, _mm256_set1_epi32(*(const ai32_t*)(a0 + 8 * o + 4)))); \
    s0 = (t == 0) ? p0 : _mm256_add_epi16(s0, p0);                                                       \
    __m256i p1 = _mm256_add_epi16(_mm256_maddubs_epi16(wl, _mm256_set1_epi32(*(const ai32_t*)(a1 + 8 * o))), \
                                  _mm256_maddubs_epi16(wh, _mm256_set1_epi32(*(const ai32_t*)(a1 + 8 * o + 4)))); \
    s1 = (t == 0) ? p1 : _mm256_add_epi16(s1, p1);                                                       \
  }
    TF_BOCT(0) TF_BOCT(1) TF_BOCT(2) TF_BOCT(3)
#undef TF_BOCT
    c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(s0, ones));
    c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(s1, ones));
  }
  _mm256_storeu_si256((__m256i*)(out[0] + goff), _mm256_sub_epi32(c0, _mm256_set1_epi32(cs[0])));
  _mm256_storeu_si256((__m256i*)(out[1] + goff), _mm256_sub_epi32(c1, _mm256_set1_epi32(cs[1])));
}
static inline int32_t act_sum_avx(const int8_t* a, int n) {
  const __m256i o8 = _mm256_set1_epi8(1), o16 = _mm256_set1_epi16(1);
  __m256i s16 = _mm256_setzero_si256();
  for (int i = 0; i < n; i += 32)
    s16 = _mm256_add_epi16(s16, _mm256_maddubs_epi16(o8, _mm256_loadu_si256((const __m256i*)(a + i))));
  __m256i s = _mm256_madd_epi16(s16, o16);
  __m128i t = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
  t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4E));
  t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xB1));
  return _mm_cvtsi128_si32(t);
}
#define act_sum act_sum_avx
#endif

#if defined(TF_SCALAR)
static void dense_group_scalar(const uint8_t* p, const int8_t* a, int nb, int32_t* out4) {
  for (int r = 0; r < 4; r++) {
    int32_t s = 0;
    for (int k = 0; k < nb; k++) {
      const uint8_t* w = p + ((size_t)k * 4 + r) * 32;
      for (int j = 0; j < 32; j++) {
        s += ((w[j] & 15) - 8) * a[64 * k + j];
        s += ((w[j] >> 4) - 8) * a[64 * k + 32 + j];
      }
    }
    out4[r] = s;
  }
}
#endif

void dense_dots(const Dense& m, const int8_t* a, int32_t* out) {
  int nb = m.cols / 64;
  size_t gstride = (size_t)nb * 128;
#if defined(TF_NEON)
  int32_t corr = 8 * act_sum(a, m.cols);
  for (int g = 0; g < m.rows / 4; g += 2) dense8(m.w + g * gstride, a, nb, out + 4 * g, corr);
#elif defined(TF_AVX2)
  (void)gstride;
  __m256i corr = _mm256_set1_epi32(8 * act_sum(a, m.cols));
  int no = m.cols / 8;
  size_t gs = (size_t)m.cols * 4;  // bytes per group of 8 rows
  int ng = m.rows / 8;
  for (int g = 0; g < ng; g++)
    _mm256_storeu_si256((__m256i*)(out + 8 * g), dense_r8_one(m.w + (size_t)g * gs, a, no, corr));
#else
  for (int g = 0; g < m.rows / 4; g++) dense_group_scalar(m.w + g * gstride, a, nb, out + 4 * g);
#endif
}

void dense_dots_multi(const Dense& m, const int8_t* const* a, int B, int32_t* const* out) {
  if (B == 1) {
    dense_dots(m, a[0], out[0]);
    return;
  }
  int nb = m.cols / 64;
  size_t gstride = (size_t)nb * 128;
#if defined(TF_NEON)
  int32_t corr[kMaxQueue + 1];
  for (int b = 0; b < B; b++) corr[b] = 8 * act_sum(a[b], m.cols);
  for (int g = 0; g < m.rows / 4; g += 2)
    for (int b = 0; b < B; b++) dense8(m.w + g * gstride, a[b], nb, out[b] + 4 * g, corr[b]);
#elif defined(TF_AVX2)
  (void)gstride;
  int32_t cs[kMaxQueue + 1];
  for (int b = 0; b < B; b++) cs[b] = 8 * act_sum(a[b], m.cols);
  int no = m.cols / 8;
  size_t gs = (size_t)m.cols * 4;
  int ng = m.rows / 8;
  for (int g = 0; g < ng; g++) {
    const uint8_t* gw = m.w + g * gs;
    int b = 0;
    for (; b + 2 <= B; b += 2) dense_r8_b2(gw, a + b, no, out + b, 8 * g, cs + b);
    if (b < B)
      _mm256_storeu_si256((__m256i*)(out[b] + 8 * g), dense_r8_one(gw, a[b], no, _mm256_set1_epi32(cs[b])));
  }
#else
  for (int g = 0; g < m.rows / 4; g++)
    for (int b = 0; b < B; b++) dense_group_scalar(m.w + g * gstride, a[b], nb, out[b] + 4 * g);
#endif
}

// ============================================================================ columns
// Column c occupies rows/2 bytes; chunk j (rows 32j..32j+31) is bytes 16j..16j+15 with
// (w[32j+b]+8) in the low and (w[32j+16+b]+8) in the high nibble.  Passes of 3 chunks.
size_t cols_bytes(int rows, int cols) {
#if defined(TF_AVX2)
  return (size_t)rows * cols;  // AVX2: plain int8 columns (pairs interleaved at run time)
#else
  return (size_t)rows * cols / 2;
#endif
}

__attribute__((hot)) void cols_pack(const int8_t* q, int rows, int cols, uint8_t* dst) {
#if defined(TF_AVX2)
  for (int c = 0; c < cols; c++)
    for (int r = 0; r < rows; r++) dst[(size_t)c * rows + r] = (uint8_t)q[(size_t)r * cols + c];
  return;
#endif
  size_t cb = (size_t)rows / 2;
  for (int c = 0; c < cols; c++)
    for (int j = 0; j < rows / 32; j++)
      for (int b = 0; b < 16; b++) {
        int lo = q[(size_t)(32 * j + b) * cols + c] + 8;
        int hi = q[(size_t)(32 * j + 16 + b) * cols + c] + 8;
        dst[(size_t)c * cb + 16 * j + b] = (uint8_t)(lo | (hi << 4));
      }
}


#if defined(TF_AVX2)
// int8 columns, two listed columns per step: their bytes interleaved (unpack) and multiplied by
// the activation pair with one maddubs (codes 0..127 unsigned x weights -7..7 signed); each
// int16 lane is aA*wA + aB*wB, |.| <= 1778, so 16 pairs accumulate safely before widening.
// NC chunks of 32 rows starting at row r0, widened into out[0 .. 32*NC) every 16 pairs (w327: one
// pass of 6 chunks covers D = 192, so the list is walked and each 192 B column fetched once).
// Row order inside a chunk after unpack: lo = rows 0-7 | 16-23, hi = rows 8-15 | 24-31.
template <int NC>
static void cols8_pass(const int8_t* W8, int rows, int r0, const uint8_t* a, const uint16_t* list, int n, int32_t* out) {
  __m256i* s = (__m256i*)out;
  for (int i = 0; i < 4 * NC; i++) _mm256_storeu_si256(s + i, _mm256_setzero_si256());
#if W356_HP_ACT
  // w356: codes in 0..255 -> |aA*wA + aB*wB| <= 2*255*7 = 3570 -> 8 pairs (16 cols) <= 28560 < 32767.
  constexpr int kBlk = 16;
#else
  constexpr int kBlk = 32;
#endif
  for (int i0 = 0; i0 < n; i0 += kBlk) {
    int i1 = i0 + kBlk < n ? i0 + kBlk : n;
    __m256i u[2 * NC];
    for (int t = 0; t < 2 * NC; t++) u[t] = _mm256_setzero_si256();
    for (int i = i0; i < i1; i += 2) {
      if (i + 16 < n) {  // the listed columns are scattered: fetch them ahead
        const int8_t* fa = W8 + (size_t)list[i + 16] * rows + r0;
        const int8_t* fb = W8 + (size_t)list[i + 17 < n ? i + 17 : i + 16] * rows + r0;
        for (int l = 0; l < 32 * NC; l += 64) {
          prefetch(fa + l);
          prefetch(fb + l);
        }
      }
      int ca = list[i], cbb = i + 1 < i1 ? list[i + 1] : ca;
      int aa = a[ca], ab = i + 1 < i1 ? a[cbb] : 0;
      __m256i ap = _mm256_set1_epi16((short)(uint16_t)(aa | (ab << 8)));
      const int8_t* pa = W8 + (size_t)ca * rows + r0;
      const int8_t* pb = W8 + (size_t)cbb * rows + r0;
      for (int t = 0; t < NC; t++) {
        __m256i x = _mm256_loadu_si256((const __m256i*)(pa + 32 * t));
        __m256i y = _mm256_loadu_si256((const __m256i*)(pb + 32 * t));
        u[2 * t + 0] = _mm256_add_epi16(u[2 * t + 0], _mm256_maddubs_epi16(ap, _mm256_unpacklo_epi8(x, y)));
        u[2 * t + 1] = _mm256_add_epi16(u[2 * t + 1], _mm256_maddubs_epi16(ap, _mm256_unpackhi_epi8(x, y)));
      }
    }
    for (int t = 0; t < NC; t++) {
      __m256i lo = u[2 * t], hi = u[2 * t + 1];
      // s[4t+0] rows 0-7, s[4t+1] rows 8-15, s[4t+2] rows 16-23, s[4t+3] rows 24-31
      __m256i w[4] = {_mm256_cvtepi16_epi32(_mm256_castsi256_si128(lo)), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(hi)),
                      _mm256_cvtepi16_epi32(_mm256_extracti128_si256(lo, 1)), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(hi, 1))};
      for (int k = 0; k < 4; k++) _mm256_storeu_si256(s + 4 * t + k, _mm256_add_epi32(_mm256_loadu_si256(s + 4 * t + k), w[k]));
    }
  }
}
#endif

void cols_dots(const Cols& m, const uint8_t* a, const uint16_t* list, int n, int32_t* out) {
#if defined(TF_NEON)
  int32_t asum = 0;
  for (int i = 0; i < n; i++) asum += a[list[i]];
#endif
  const int nch = m.rows / 32;
  const size_t cb = (size_t)m.rows / 2;
#if defined(TF_NEON)
  // u16 accumulation: for 0..127, 34*15*127 <= 64770; for w356 0..255, 16*15*255 = 61200 < 65536.
#if W356_HP_ACT
  constexpr int kNeonBlk = 16;
#else
  constexpr int kNeonBlk = 34;
#endif
  const uint8x16_t mk = vdupq_n_u8(15);
  for (int j0 = 0; j0 < nch; j0 += 3) {
    int nc = nch - j0 < 3 ? nch - j0 : 3;
    int32x4_t s32[24];
    for (int i = 0; i < 24; i++) s32[i] = vdupq_n_s32(0);
    for (int i0 = 0; i0 < n; i0 += kNeonBlk) {
      int i1 = i0 + kNeonBlk < n ? i0 + kNeonBlk : n;
      uint16x8_t acc[12];
      for (int i = 0; i < 12; i++) acc[i] = vdupq_n_u16(0);
      for (int i = i0; i < i1; i++) {
        int c = list[i];
        const uint8_t* p = m.w + (size_t)c * cb + 16 * j0;
        if (i + 16 < n) prefetch(m.w + (size_t)list[i + 16] * cb + 16 * j0);
        uint8x16_t ad = vdupq_n_u8(a[c]);
        uint8x8_t a8 = vget_low_u8(ad);
        for (int t = 0; t < 3; t++) {
          if (t >= nc) break;
          uint8x16_t v = vld1q_u8(p + 16 * t);
          uint8x16_t l = vandq_u8(v, mk), h = vshrq_n_u8(v, 4);
          acc[4 * t + 0] = vmlal_u8(acc[4 * t + 0], vget_low_u8(l), a8);
          acc[4 * t + 1] = vmlal_high_u8(acc[4 * t + 1], l, ad);
          acc[4 * t + 2] = vmlal_u8(acc[4 * t + 2], vget_low_u8(h), a8);
          acc[4 * t + 3] = vmlal_high_u8(acc[4 * t + 3], h, ad);
        }
      }
      for (int i = 0; i < 4 * nc; i++) {
        s32[2 * i] = vreinterpretq_s32_u32(vaddw_u16(vreinterpretq_u32_s32(s32[2 * i]), vget_low_u16(acc[i])));
        s32[2 * i + 1] = vreinterpretq_s32_u32(vaddw_high_u16(vreinterpretq_u32_s32(s32[2 * i + 1]), acc[i]));
      }
    }
    int32x4_t cv = vdupq_n_s32(8 * asum);
    for (int i = 0; i < 8 * nc; i++) vst1q_s32(out + 32 * j0 + 4 * i, vsubq_s32(s32[i], cv));
  }
#elif defined(TF_AVX2)
  (void)nch;
  (void)cb;
  const int8_t* W8 = (const int8_t*)m.w;
  int j0 = 0;
  // Single pass NC=6 covers D=192 (measured -20% faster than NC=4+2 on Milan).
  for (; j0 + 6 <= m.rows / 32; j0 += 6) cols8_pass<6>(W8, m.rows, 32 * j0, a, list, n, out + 32 * j0);
  for (; j0 < m.rows / 32; j0++) cols8_pass<1>(W8, m.rows, 32 * j0, a, list, n, out + 32 * j0);
#else
  for (int r = 0; r < m.rows; r++) out[r] = 0;
  for (int i = 0; i < n; i++) {
    int c = list[i];
    const uint8_t* p = m.w + (size_t)c * cb;
    for (int j = 0; j < nch; j++)
      for (int b = 0; b < 16; b++) {
        uint8_t v = p[16 * j + b];
        out[32 * j + b] += ((v & 15) - 8) * a[c];
        out[32 * j + 16 + b] += ((v >> 4) - 8) * a[c];
      }
  }
#endif
}

// ============================================================================ validation
bool all_in_pm7(const int8_t* q, size_t n) {
  size_t i = 0;
#if defined(TF_AVX2)
  __m256i lo = _mm256_set1_epi8(-7), bad = _mm256_setzero_si256();
  for (; i + 32 <= n; i += 32) {
    __m256i v = _mm256_loadu_si256((const __m256i*)(q + i));
    bad = _mm256_or_si256(bad, _mm256_or_si256(_mm256_cmpgt_epi8(lo, v), _mm256_cmpgt_epi8(v, _mm256_set1_epi8(7))));
  }
  if (!_mm256_testz_si256(bad, bad)) return false;
#elif defined(TF_NEON)
  int8x16_t mn = vdupq_n_s8(0), mx = vdupq_n_s8(0);
  for (; i + 16 <= n; i += 16) {
    int8x16_t v = vld1q_s8(q + i);
    mn = vminq_s8(mn, v);
    mx = vmaxq_s8(mx, v);
  }
  if (vminvq_s8(mn) < -7 || vmaxvq_s8(mx) > 7) return false;
#endif
  for (; i < n; i++)
    if (q[i] < -7 || q[i] > 7) return false;
  return true;
}
bool all_finite(const float* f, size_t n) {
  const uint32_t* u = (const uint32_t*)f;
  uint32_t bad = 0;
  for (size_t i = 0; i < n; i++) bad |= (uint32_t)((u[i] & 0x7F800000u) == 0x7F800000u);
  return bad == 0;
}

// ============================================================================ non-zero list
int nonzero_list(const uint8_t* v, int n, uint16_t* out) {
  int c = 0;
#if defined(TF_AVX2)
  const __m256i z = _mm256_setzero_si256();
  for (int i = 0; i < n; i += 32) {
    uint32_t m = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)(v + i)), z));
    while (m) {
      out[c++] = (uint16_t)(i + __builtin_ctz(m));
      m &= m - 1;
    }
  }
#elif defined(TF_NEON)
  for (int i = 0; i < n; i += 16) {
    uint8x16_t nzb = vtstq_u8(vld1q_u8(v + i), vld1q_u8(v + i));  // 0xFF where non-zero
    uint64_t m = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(nzb), 4)), 0);  // nibble/byte
    while (m) {
      out[c++] = (uint16_t)(i + (__builtin_ctzll(m) >> 2));
      m &= ~(0xFull << (__builtin_ctzll(m) & ~3));
    }
  }
#else
  for (int i = 0; i < n; i++)
    if (v[i]) out[c++] = (uint16_t)i;
#endif
  return c;
}

// ============================================================================ ring
#if defined(TF_NEON)
// K: 16-slot blocks of 1024 B; (dim group of 4, slot quad) -> 16 B = 4 slots x 4 dims.
static inline size_t koff(int s, int d) {
  return (size_t)(s >> 4) * 1024 + (d >> 2) * 64 + ((s & 15) >> 2) * 16 + (s & 3) * 4 + (d & 3);
}
// V: 4-slot blocks of 256 B; 16 B = 4 dims x 4 slots.
static inline size_t voff(int, int s, int d) { return (size_t)(s >> 2) * 256 + (d >> 2) * 16 + (d & 3) * 4 + (s & 3); }
#elif defined(TF_AVX2)
// K: 8-slot blocks of 512 uint8 elements (k + 128); 32 bytes = 8 slots x 4 dims (one vpmaddubsw).
static inline size_t koff(int s, int d) { return (size_t)(s >> 3) * 512 + (d >> 2) * 32 + (s & 7) * 4 + (d & 3); }
// V: four contiguous 16-dim quarters of int8_t [qtr = 0..3][sp = 0..W/2-1][32 bytes = 16 dims x 2 slots],
// keeping all 4 layers (512 KB total) inside Milan's 512 KB L2 cache.
static inline size_t voff(int W, int s, int d) {
  return ((size_t)(d >> 4) * (size_t)(W >> 1) + (size_t)(s >> 1)) * 32 + ((d >> 3) & 1) * 16 + (d & 7) * 2 + (s & 1);
}
#else
static inline size_t koff(int s, int d) { return (size_t)s * 64 + d; }
static inline size_t voff(int, int s, int d) { return (size_t)s * 64 + d; }
#endif

void ring_store(int8_t* K, int8_t* V, int W, int slot, const int8_t* k, const int8_t* v) {
#if defined(TF_AVX2)
  uint8_t* Ku = (uint8_t*)K;
  for (int d = 0; d < 64; d++) {
    Ku[koff(slot, d)] = (uint8_t)((int)k[d] + 128);
    V[voff(W, slot, d)] = v[d];
  }
#else
  for (int d = 0; d < 64; d++) {
    K[koff(slot, d)] = k[d];
    V[voff(W, slot, d)] = v[d];
  }
#endif
}

#if defined(TF_NEON)
template <int GL, int NH>
static inline void score_step(const int8_t* base, const int8x16_t* qv, int32x4_t (&acc)[4][4]) {
  for (int sub = 0; sub < 4; sub++) {
    int8x16_t kv = vld1q_s8(base + 16 * sub);
    for (int h = 0; h < NH; h++) acc[h][sub] = dot4_lane<GL>(acc[h][sub], kv, qv[h]);
  }
}
template <int NH>
static void scores_neon(const int8_t* K, int npad, const int8_t* q, int32_t* sc) {
  for (int blk = 0; blk < npad / 16; blk++) {
    const int8_t* kb = K + (size_t)blk * 1024;
    int32x4_t acc[4][4];
    for (int h = 0; h < 4; h++)
      for (int s = 0; s < 4; s++) acc[h][s] = vdupq_n_s32(0);
    for (int G = 0; G < 4; G++) {
      int8x16_t qv[4];
      for (int h = 0; h < NH; h++) qv[h] = vld1q_s8(q + 64 * h + 16 * G);
      const int8_t* b = kb + (4 * G) * 64;
      score_step<0, NH>(b, qv, acc);
      score_step<1, NH>(b + 64, qv, acc);
      score_step<2, NH>(b + 128, qv, acc);
      score_step<3, NH>(b + 192, qv, acc);
    }
    for (int h = 0; h < NH; h++)
      for (int s = 0; s < 4; s++) vst1q_s32(sc + h * npad + blk * 16 + 4 * s, acc[h][s]);
  }
}
#endif

#if defined(TF_AVX2)
static inline int32_t hmax_i32(__m256i v) {
  __m128i t = _mm_max_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  t = _mm_max_epi32(t, _mm_shuffle_epi32(t, 0x4E));
  t = _mm_max_epi32(t, _mm_shuffle_epi32(t, 0xB1));
  return _mm_cvtsi128_si32(t);
}
static inline int32_t pack4_i8(const int8_t x[4]) {
  return (int32_t)((uint32_t)(uint8_t)x[0] | ((uint32_t)(uint8_t)x[1] << 8) | ((uint32_t)(uint8_t)x[2] << 16) |
                   ((uint32_t)(uint8_t)x[3] << 24));
}
// Out-of-line query packing shared by scores_avx<3> and scores_avx<1> (compiled at -O2 under GCC:
// avoids both -Os/cold slowdown and -O3 nested-loop unroll code bloat while keeping full speed).
#if defined(__GNUC__) && !defined(__clang__)
static __attribute__((noinline, optimize("O2"))) void pack_score_query(const int8_t* qh, int32_t* qm, int32_t* bias,
                                                                       uint8_t* fq_off, int32_t* fq_val, int* nf_out) {
#else
static __attribute__((noinline)) void pack_score_query(const int8_t* qh, int32_t* qm, int32_t* bias,
                                                       uint8_t* fq_off, int32_t* fq_val, int* nf_out) {
#endif
  int32_t sq = 0;
  for (int d = 0; d < 64; d++) sq += (int32_t)qh[d];
  *bias = -128 * sq;
  auto take_val = [](int16_t& v, int& pb, int& nb) -> int8_t {
    int take = 0;
    if (v > 0) {
      take = v <= pb ? v : pb;
      pb -= take;
    } else if (v < 0) {
      int av = -v;
      take = -(av <= nb ? av : nb);
      nb += take;
    }
    v = (int16_t)(v - take);
    return (int8_t)take;
  };
  int nf = 0;
  for (int p = 0; p < 8; p++) {
    int16_t rem[2][4];
    int8_t m[2][4];
    for (int qi = 0; qi < 2; qi++)
      for (int j = 0; j < 4; j++) rem[qi][j] = qh[(2 * p + qi) * 4 + j];
    for (int pair = 0; pair < 2; pair++) {
      int pb = 128, nb = 128;
      for (int qi = 0; qi < 2; qi++)
        for (int j = 0; j < 2; j++) m[qi][2 * pair + j] = take_val(rem[qi][2 * pair + j], pb, nb);
    }
    qm[2 * p] = pack4_i8(m[0]);
    qm[2 * p + 1] = pack4_i8(m[1]);
    for (int qi = 0; qi < 2; qi++) {
      while (rem[qi][0] | rem[qi][1] | rem[qi][2] | rem[qi][3]) {
        int8_t f4[4];
        for (int pair = 0; pair < 2; pair++) {
          int pb = 128, nb = 128;
          for (int j = 0; j < 2; j++) f4[2 * pair + j] = take_val(rem[qi][2 * pair + j], pb, nb);
        }
        fq_off[nf] = (uint8_t)(2 * p + qi);
        fq_val[nf] = pack4_i8(f4);
        nf++;
      }
    }
  }
  *nf_out = nf;
}
// Exact 2-quad vpmaddubsw + vpaddw + vpmaddwd(ones) over ku = k + 128 in [0, 255].
// Per-head branch-free fix lists and 1-block-at-a-time scan (10 YMM regs -> zero spills;
// measured -19.6% vs int16 widening in real TF and -8.2% vs 2-block unrolling).
template <int NH>
static void scores_avx(const int8_t* K8, int npad, const int8_t* q, int32_t* sc, int n_valid, int32_t* max_out) {
  alignas(32) int32_t qm[3][16];
  int32_t bias[3] = {0, 0, 0};
  uint8_t fq_off[3][64];
  int32_t fq_val[3][64];
  int nf[3] = {0, 0, 0};
  for (int h = 0; h < NH; h++) pack_score_query(q + 64 * h, qm[h], &bias[h], fq_off[h], fq_val[h], &nf[h]);
  const int nf_tot = nf[0] + (NH > 1 ? nf[1] : 0) + (NH > 2 ? nf[2] : 0);
  const int nb = npad / 8;
  const int full_v = (n_valid >= 0 ? n_valid : npad) / 8;
  const __m256i ones = _mm256_set1_epi16(1);
  const __m256i b0 = _mm256_set1_epi32(bias[0]);
  const __m256i b1 = NH > 1 ? _mm256_set1_epi32(bias[1]) : b0;
  const __m256i b2 = NH > 2 ? _mm256_set1_epi32(bias[2]) : b0;
  __m256i mx0 = _mm256_set1_epi32(INT32_MIN), mx1 = mx0, mx2 = mx0;
  for (int blk = 0; blk < nb; blk++) {
    const uint8_t* kb = (const uint8_t*)K8 + (size_t)blk * 512;
    __m256i a0 = b0, a1 = b1, a2 = b2;
    for (int p = 0; p < 8; p++) {
      __m256i k0 = _mm256_loadu_si256((const __m256i*)(kb + 64 * p));
      __m256i k1 = _mm256_loadu_si256((const __m256i*)(kb + 64 * p + 32));
      __m256i t0 = _mm256_add_epi16(_mm256_maddubs_epi16(k0, _mm256_set1_epi32(qm[0][2 * p])),
                                    _mm256_maddubs_epi16(k1, _mm256_set1_epi32(qm[0][2 * p + 1])));
      a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(t0, ones));
      if (NH > 1) {
        __m256i t1 = _mm256_add_epi16(_mm256_maddubs_epi16(k0, _mm256_set1_epi32(qm[1][2 * p])),
                                      _mm256_maddubs_epi16(k1, _mm256_set1_epi32(qm[1][2 * p + 1])));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(t1, ones));
      }
      if (NH > 2) {
        __m256i t2 = _mm256_add_epi16(_mm256_maddubs_epi16(k0, _mm256_set1_epi32(qm[2][2 * p])),
                                      _mm256_maddubs_epi16(k1, _mm256_set1_epi32(qm[2][2 * p + 1])));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(t2, ones));
      }
    }
    if (nf_tot) {
      for (int f = 0; f < nf[0]; f++) {
        __m256i kv = _mm256_loadu_si256((const __m256i*)(kb + (size_t)fq_off[0][f] * 32));
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(kv, _mm256_set1_epi32(fq_val[0][f])), ones));
      }
      if (NH > 1) {
        for (int f = 0; f < nf[1]; f++) {
          __m256i kv = _mm256_loadu_si256((const __m256i*)(kb + (size_t)fq_off[1][f] * 32));
          a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(kv, _mm256_set1_epi32(fq_val[1][f])), ones));
        }
      }
      if (NH > 2) {
        for (int f = 0; f < nf[2]; f++) {
          __m256i kv = _mm256_loadu_si256((const __m256i*)(kb + (size_t)fq_off[2][f] * 32));
          a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(kv, _mm256_set1_epi32(fq_val[2][f])), ones));
        }
      }
    }
    _mm256_storeu_si256((__m256i*)(sc + 8 * blk), a0);
    if (NH > 1) _mm256_storeu_si256((__m256i*)(sc + npad + 8 * blk), a1);
    if (NH > 2) _mm256_storeu_si256((__m256i*)(sc + 2 * npad + 8 * blk), a2);
    if (max_out && blk < full_v) {
      mx0 = _mm256_max_epi32(mx0, a0);
      if (NH > 1) mx1 = _mm256_max_epi32(mx1, a1);
      if (NH > 2) mx2 = _mm256_max_epi32(mx2, a2);
    }
  }
  if (max_out) {
    const int nv = n_valid >= 0 ? n_valid : npad;
    int32_t m0 = hmax_i32(mx0), m1 = hmax_i32(mx1), m2 = hmax_i32(mx2);
    for (int s = full_v * 8; s < nv; s++) {
      if (sc[s] > m0) m0 = sc[s];
      if (NH > 1 && sc[npad + s] > m1) m1 = sc[npad + s];
      if (NH > 2 && sc[2 * npad + s] > m2) m2 = sc[2 * npad + s];
    }
    max_out[0] = m0;
    if (NH > 1) max_out[1] = m1;
    if (NH > 2) max_out[2] = m2;
  }
}
#endif

void ring_scores(const int8_t* K, int npad, const int8_t* q, int nh, int32_t* sc, int n_valid, int32_t* max_out) {
#if defined(TF_NEON)
  // heads in groups of at most 3 (12 accumulators + key + queries fit the register file)
  for (int h0 = 0; h0 < nh; h0 += 3) {
    int g = nh - h0 < 3 ? nh - h0 : 3;
    const int8_t* qh = q + 64 * h0;
    int32_t* sh = sc + (size_t)h0 * npad;
    if (g == 3) scores_neon<3>(K, npad, qh, sh);
    else if (g == 2) scores_neon<2>(K, npad, qh, sh);
    else scores_neon<1>(K, npad, qh, sh);
  }
  if (max_out) {
    int nv = n_valid >= 0 ? n_valid : npad;
    for (int h = 0; h < nh; h++) {
      const int32_t* s = sc + (size_t)h * npad;
      int32_t m = s[0];
      for (int i = 1; i < nv; i++) if (s[i] > m) m = s[i];
      max_out[h] = m;
    }
  }
#elif defined(TF_AVX2)
  for (int h0 = 0; h0 < nh; h0 += 3) {
    int g = nh - h0 < 3 ? nh - h0 : 3;
    int32_t* mo = max_out ? max_out + h0 : nullptr;
    if (g == 3) scores_avx<3>(K, npad, q + 64 * h0, sc + (size_t)h0 * npad, n_valid, mo);
    else for (int h = 0; h < g; ++h)
      scores_avx<1>(K, npad, q + 64 * (h0 + h), sc + (size_t)(h0 + h) * npad, n_valid, mo ? mo + h : nullptr);
  }
#else
  int nv = n_valid >= 0 ? n_valid : npad;
  for (int h = 0; h < nh; h++) {
    int32_t m = INT32_MIN;
    for (int s = 0; s < npad; s++) {
      int32_t t = 0;
      for (int d = 0; d < 64; d++) t += q[64 * h + d] * K[koff(s, d)];
      sc[h * npad + s] = t;
      if (s < nv && t > m) m = t;
    }
    if (max_out) max_out[h] = m;
  }
#endif
}

#if defined(TF_AVX2)
template <int NH>
static void values_avx(const int8_t* V, int W, int npad, const uint16_t* w, int32_t* out) {
  const int nsp = npad / 2;
  const size_t qtr_stride = (size_t)(W >> 1) * 32;
  typedef int32_t __attribute__((may_alias)) ai32;
  const ai32* wp0 = (const ai32*)w;
  const ai32* wp1 = (const ai32*)(w + npad);
  const ai32* wp2 = (const ai32*)(w + 2 * npad);
  // Four passes of 16 contiguous int8 dims over live slot pairs (32B/sp = 1 cache line per 2 sp):
  // keeps all 4 layers (512 KB) inside Milan's L2 cache with 11 YMM regs (zero spills).
  for (int qtr = 0; qtr < 4; qtr++) {
    const int8_t* Vq = V + (size_t)qtr * qtr_stride;
    __m256i a0 = _mm256_setzero_si256(), a1 = a0;
    __m256i b0 = a0, b1 = a0;
    __m256i c0 = a0, c1 = a0;
    for (int sp = 0; sp < nsp; sp++) {
      const int8_t* vb = Vq + (size_t)sp * 32;
      __m256i w0 = _mm256_set1_epi32(wp0[sp]);
      __m256i w1 = NH > 1 ? _mm256_set1_epi32(wp1[sp]) : w0;
      __m256i w2 = NH > 2 ? _mm256_set1_epi32(wp2[sp]) : w0;
      __m256i v0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)vb));
      a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(v0, w0));
      if (NH > 1) b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(v0, w1));
      if (NH > 2) c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(v0, w2));
      __m256i v1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(vb + 16)));
      a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(v1, w0));
      if (NH > 1) b1 = _mm256_add_epi32(b1, _mm256_madd_epi16(v1, w1));
      if (NH > 2) c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(v1, w2));
    }
    __m256i* o = (__m256i*)(out + 16 * qtr);
    _mm256_storeu_si256(o, a0);
    _mm256_storeu_si256(o + 1, a1);
    if (NH > 1) {
      _mm256_storeu_si256(o + 8, b0);
      _mm256_storeu_si256(o + 9, b1);
    }
    if (NH > 2) {
      _mm256_storeu_si256(o + 16, c0);
      _mm256_storeu_si256(o + 17, c1);
    }
  }
}
#endif

void ring_values(const int8_t* V, int W, int npad, const uint16_t* w, int nh, int32_t* out, void* scratch) {
  (void)W;
  // The final sums fit int32 (|sum| <= 2048*8191*128 < 2^31); partial wrap-around is harmless
  // because all accumulation is modulo 2^32.
#if defined(TF_NEON)
  // 4-slot blocks; per block 16 bytes of high parts (w >> 7) and 16 of low parts (w & 127),
  // lane h (bytes 4h..4h+3) = head h, slots 0..3.  Blocks whose weights are all zero are skipped.
  int nsb = npad / 4;
  uint32_t* WH = (uint32_t*)scratch;
  uint32_t* WL = WH + (size_t)nsb * 4;
  uint16_t* list = (uint16_t*)(WL + (size_t)nsb * 4);
  int nl = 0;
  const uint16x8_t m127 = vdupq_n_u16(127);
  for (int it = 0; it < npad / 16; it++) {  // 4 slot blocks per iteration
    uint32x4x4_t vh, vl;
    for (int h = 0; h < 4; h++) {
      uint8x16_t hb = vdupq_n_u8(0), lb = hb;
      if (h < nh) {
        uint16x8_t x0 = vld1q_u16(w + (size_t)h * npad + 16 * it), x1 = vld1q_u16(w + (size_t)h * npad + 16 * it + 8);
        hb = vcombine_u8(vshrn_n_u16(x0, 7), vshrn_n_u16(x1, 7));
        lb = vcombine_u8(vmovn_u16(vandq_u16(x0, m127)), vmovn_u16(vandq_u16(x1, m127)));
      }
      vh.val[h] = vreinterpretq_u32_u8(hb);
      vl.val[h] = vreinterpretq_u32_u8(lb);
    }
    vst4q_u32(WH + 16 * it, vh);  // -> [block][head]
    vst4q_u32(WL + 16 * it, vl);
    for (int j = 0; j < 4; j++) {
      int sb = 4 * it + j;
      uint32x4_t any = vorrq_u32(vld1q_u32(WH + 4 * sb), vld1q_u32(WL + 4 * sb));
      list[nl] = (uint16_t)sb;
      nl += vmaxvq_u32(any) != 0;
    }
  }
  for (int dgp = 0; dgp < 8; dgp++) {
    int32x4_t hi[4][2], lo[4][2];
    for (int h = 0; h < 4; h++) hi[h][0] = hi[h][1] = lo[h][0] = lo[h][1] = vdupq_n_s32(0);
    for (int i = 0; i < nl; i++) {
      int sb = list[i];
      int8x16_t wh = vreinterpretq_s8_u32(vld1q_u32(WH + 4 * sb)), wl = vreinterpretq_s8_u32(vld1q_u32(WL + 4 * sb));
      const int8_t* vb = V + (size_t)sb * 256 + (2 * dgp) * 16;
      int8x16_t v0 = vld1q_s8(vb), v1 = vld1q_s8(vb + 16);
      hi[0][0] = dot4_lane<0>(hi[0][0], v0, wh);
      hi[0][1] = dot4_lane<0>(hi[0][1], v1, wh);
      lo[0][0] = dot4_lane<0>(lo[0][0], v0, wl);
      lo[0][1] = dot4_lane<0>(lo[0][1], v1, wl);
      if (nh > 1) {
        hi[1][0] = dot4_lane<1>(hi[1][0], v0, wh);
        hi[1][1] = dot4_lane<1>(hi[1][1], v1, wh);
        lo[1][0] = dot4_lane<1>(lo[1][0], v0, wl);
        lo[1][1] = dot4_lane<1>(lo[1][1], v1, wl);
      }
      if (nh > 2) {
        hi[2][0] = dot4_lane<2>(hi[2][0], v0, wh);
        hi[2][1] = dot4_lane<2>(hi[2][1], v1, wh);
        lo[2][0] = dot4_lane<2>(lo[2][0], v0, wl);
        lo[2][1] = dot4_lane<2>(lo[2][1], v1, wl);
      }
      if (nh > 3) {
        hi[3][0] = dot4_lane<3>(hi[3][0], v0, wh);
        hi[3][1] = dot4_lane<3>(hi[3][1], v1, wh);
        lo[3][0] = dot4_lane<3>(lo[3][0], v0, wl);
        lo[3][1] = dot4_lane<3>(lo[3][1], v1, wl);
      }
    }
    for (int h = 0; h < nh; h++)
      for (int j = 0; j < 2; j++)
        vst1q_s32(out + 64 * h + 8 * dgp + 4 * j, vaddq_s32(vshlq_n_s32(hi[h][j], 7), lo[h][j]));
  }
#elif defined(TF_AVX2)
  // Two passes of 32 contiguous dims over the live slot pairs (64 B = 1 cache line per sp):
  // halves V cache line fetches and halves weight broadcasts compared to 4 passes of 16 dims.
  (void)scratch;
  for (int h0 = 0; h0 < nh; h0 += 3) {
    int g = nh - h0 < 3 ? nh - h0 : 3;
    const uint16_t* wh = w + (size_t)h0 * npad;
    int32_t* oh = out + 64 * h0;
    if (g == 3) values_avx<3>(V, W, npad, wh, oh);
    else if (g == 2) values_avx<2>(V, W, npad, wh, oh);
    else values_avx<1>(V, W, npad, wh, oh);
  }
#else
  (void)scratch;
  for (int h = 0; h < nh; h++)
    for (int d = 0; d < 64; d++) {
      uint32_t t = 0;
      for (int s = 0; s < npad; s++) t += (uint32_t)((int32_t)w[h * npad + s] * V[voff(W, s, d)]);
      out[64 * h + d] = (int32_t)t;
    }
#endif
}

}  // namespace kern
}  // namespace tf
