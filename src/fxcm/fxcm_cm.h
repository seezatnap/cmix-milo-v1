// fxcm_cm.h - hashed context maps (ContextMap3 / ContextMap4), direct state maps,
// stationary maps and the run map of the fxcm text model (SPEC ch. 8).
#pragma once
#include "fxcm_prim.h"

namespace fxcm {

void* bigAlloc(size_t bytes);  // zeroed, lazily touched
void bigFree(void* p, size_t bytes);
void bigZero(void* p, size_t bytes);

FXCM_INLINE uint16_t ld16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
FXCM_INLINE void st16(uint8_t* p, uint16_t v) { std::memcpy(p, &v, 2); }
FXCM_INLINE void st32u(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
FXCM_INLINE uint64_t ld64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }
FXCM_INLINE void st64(uint8_t* p, uint64_t v) { std::memcpy(p, &v, 8); }

// bit mask of the 16 bytes equal to c
FXCM_INLINE uint32_t eqmask16(const uint8_t* p, uint8_t c) {
#if FXCM_NEON
  static const uint8_t wts[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  uint8x16_t x = vandq_u8(vceqq_u8(vld1q_u8(p), vdupq_n_u8(c)), vld1q_u8(wts));
  return (uint32_t)vaddv_u8(vget_low_u8(x)) | ((uint32_t)vaddv_u8(vget_high_u8(x)) << 8);
#elif (defined(__SSE2__) || defined(FXCM_AVX2)) && !defined(FXCM_FORCE_SCALAR)
  return (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128((const __m128i*)p), _mm_set1_epi8((char)c)));
#else
  uint32_t r = 0;
  for (int i = 0; i < 16; i++) r |= (uint32_t)(p[i] == c) << i;
  return r;
#endif
}

// ---------------------------------------------------------------------------
// Bucket helpers
// ---------------------------------------------------------------------------
#if FXCM_EXPERIMENTS
// ContextMap3 bucket: 128 bytes, 16 slots: 11 five-byte (bit 0) + 5 seven-byte (bits 2/5).
// [0..15] check bytes, [16..70] 5-byte slots, [71..105] 7-byte slots, [106..113] tags (3 bits
// each, bits 0..47) + MRU queue (4 nibbles, newest lowest, bits 48..63), [114..125] sixteen
// 6-bit use counters, [126..127] unused.
struct B128 {
  static FXCM_INLINE int slotOff(int j) { return j < 11 ? 16 + 5 * j : 71 + 7 * (j - 11); }
  static FXCM_INLINE int cnt(const uint8_t* b, int j) {
    int bit = 6 * j;
    return (ld16(b + 114 + (bit >> 3)) >> (bit & 7)) & 63;
  }
  static FXCM_INLINE void setCnt(uint8_t* b, int j, int v) {
    int bit = 6 * j;
    uint8_t* p = b + 114 + (bit >> 3);
    uint16_t w = ld16(p);
    w = (uint16_t)((w & ~(63u << (bit & 7))) | ((unsigned)v << (bit & 7)));
    st16(p, w);
  }
  static FXCM_INLINE void bump(uint8_t* b, int j) {
    int c = cnt(b, j);
    if (c >= 63) {
      for (int k = 0; k < 16; k++) setCnt(b, k, cnt(b, k) >> 1);
      c = cnt(b, j);
    }
    setCnt(b, j, c + 1);
  }
  // MRU queue push.  Spec pushes duplicates; we move an existing entry to the front instead
  // so that the queue protects four distinct slots.
  static FXCM_INLINE uint64_t push(uint64_t hdr, int j) {
    uint64_t q = hdr >> 48, nq = (uint64_t)j;
    int k = 1;
    for (int e = 0; e < 4 && k < 4; e++) {
      uint64_t v = (q >> (4 * e)) & 15;
      if (v == (uint64_t)j) continue;
      nq |= v << (4 * k++);
    }
    for (; k < 4; k++) nq |= (uint64_t)j << (4 * k);
    return (hdr & 0x0000FFFFFFFFFFFFull) | (nq << 48);
  }
  // kind 0: slots 0..10, kind 1: slots 11..15
  static FXCM_INLINE uint8_t* find(uint8_t* b, uint8_t chk, int tag, int kind) {
    const int lo = kind ? 11 : 0, hi = kind ? 16 : 11;
    uint64_t hdr = ld64(b + 106);
    int q0 = (int)((hdr >> 48) & 15);
    if (q0 >= lo && q0 < hi && b[q0] == chk && (int)((hdr >> (3 * q0)) & 7) == tag) {
      bump(b, q0);
      return b + slotOff(q0);
    }
#if FXCM_NEON
    // nibble mask: 4 bits per check byte
    uint64_t m = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(
                     vreinterpretq_u16_u8(vceqq_u8(vld1q_u8(b), vdupq_n_u8(chk))), 4)), 0);
    m &= kind ? 0xFFFFF00000000000ull : 0x00000FFFFFFFFFFFull;
    while (m) {
      int j = __builtin_ctzll(m) >> 2;
      if ((int)((hdr >> (3 * j)) & 7) == tag) {
        bump(b, j);
        st64(b + 106, push(hdr, j));
        return b + slotOff(j);
      }
      m &= ~(0xFull << (4 * j));
    }
#else
    uint32_t m = eqmask16(b, chk) & (kind ? 0xF800u : 0x07FFu);
    while (m) {
      int j = __builtin_ctz(m);
      if ((int)((hdr >> (3 * j)) & 7) == tag) {
        bump(b, j);
        st64(b + 106, push(hdr, j));
        return b + slotOff(j);
      }
      m &= m - 1;
    }
#endif
    uint32_t inq = 0;
    for (int k = 0; k < 4; k++) inq |= 1u << ((hdr >> (48 + 4 * k)) & 15);
    // all sixteen 6-bit counters with one 128-bit load (bytes 112..127, counters at bit 16)
    unsigned __int128 cv;
    std::memcpy(&cv, b + 112, 16);
    cv >>= 16;
    int best = -1, bestKey = 1 << 30;
    for (int pass = 0; pass < 2 && best < 0; pass++)
      for (int j = lo; j < hi; j++) {
        if (!pass && (inq >> j & 1)) continue;
        int key = (int)((cv >> (6 * j)) & 63) * 256 + b[slotOff(j)];
        if (key < bestKey) { bestKey = key; best = j; }
      }
    b[best] = chk;
    hdr = (hdr & ~(7ull << (3 * best))) | ((uint64_t)tag << (3 * best));
    hdr = push(hdr, best);
    st64(b + 106, hdr);
    setCnt(b, best, 1);
    uint8_t* s = b + slotOff(best);
    s[0] = s[1] = s[2] = s[3] = s[4] = 0;
    if (kind) s[5] = s[6] = 0;
    return s;
  }
};

#endif  // FXCM_EXPERIMENTS

// Lean ContextMap3 bucket (decision, replaces the spec's counted bucket by default):
// 128 bytes, 16 slots: [0..31] sixteen 16-bit checks, [32..] N0 5-byte slots (bit 0), then
// 16 - N0 7-byte slots (bits 2/5), then the MRU queue of 4 slot numbers (newest lowest; inside
// the check words when the slots fill the bucket, see QC).  The victim of a miss is the slot of the kind, not in the queue, with the lowest
// visit level, then the smallest first state byte (the paq8 priority).  16-bit check words
// instead of 11 bits + use counters.
// Visit level (w018): the top 4 bits of each check word count the slot's visits on a log scale
// (Morris counter, base sqrt(2): a hit raises level c with probability 2^(-c/2), drawn from a
// per-map LCG, so encoder and decoder agree), leaving 12 check bits.  The state byte alone is a
// *discounted* count: a context visited often but with mixed bits looks as young as a new one.
// At enwik9 load every table is full and ~25% of lookups replace a slot; ranking victims by
// visits first: T1 -0.035% (3 replicas agree), T2 see work/w018/NOTES.md.  Measured there too:
// 3-bit base-2 levels -0.029%, an exact count capped at 7 0.000% (the log scale matters), a
// perfect check gains nothing, 8-bit checks cost +0.12% (12-bit: ~0.08% false hits of lookups).
// FXCM_LFU=0 restores the plain state priority with full 16-bit checks.
// FXCM_B128_N0: bit-0 slots per bucket (9..12 fit, the rest are mid-byte slots).
// Hill climb 2026-11-22: 9 bit-0 + 7 mid slots (was 11 + 5).  With deferred expansion only
// contexts seen twice need mid slots, yet they are the ones that predict: T1 -0.139% +-0.006
// (3 replicas), T2 -0.143%; 10/6 gave -0.074 / -0.086%, 12/4 +0.10% (T1 s1).  Same code, same
// memory and speed.
// HILL-CLIMB (w027): 8 bit-0 + 8 mid slots.  32 + 40 + 56 bytes fill the bucket, so the MRU
// queue (16 bits) moves into the check words: queue bit n is bit 11 of check word n (QC), and the
// checks shrink from 12 to 11 bits.  Selected automatically when the slots leave no room for
// the queue bytes.
#ifndef FXCM_B128_N0
#define FXCM_B128_N0 8
#endif
#ifndef FXCM_LFU
#define FXCM_LFU 1
#endif
struct B128L {
  static constexpr int N0 = FXCM_B128_N0;
  static constexpr int MID0 = 32 + 5 * N0;                     // first mid slot
  static constexpr bool QC = MID0 + 7 * (16 - N0) > 126;       // queue in the check words
  static constexpr int QBIT = FXCM_LFU ? 11 : 15;              // its bit in each check word
  static constexpr uint16_t QB = QC ? (uint16_t)(1u << QBIT) : 0;
  static constexpr uint16_t CM = (FXCM_LFU ? 0x0FFF : 0xFFFF) & ~QB;  // check bits of a check word
  static constexpr int LS = 12;                                // first visit-level bit
  // a hit: raise the visit level c (bits 12..15, capped at 14) with probability 2^(-c/2)
  static FXCM_INLINE void bump(uint8_t* b, int j, uint32_t& rng) {
    static constexpr uint16_t thr[16] = {65535, 46341, 32768, 23170, 16384, 11585, 8192, 5793,
                                         4096, 2896, 2048, 1448, 1024, 724, 0, 0};
    const uint32_t w = ld16(b + 2 * j);
    rng = rng * 1664525u + 1013904223u;
    if ((rng >> 16) < thr[w >> 12]) st16(b + 2 * j, (uint16_t)(w + 0x1000));
  }
  static constexpr int MRU = QC ? 128 : (N0 == 11 ? 122 : 126);  // MRU queue position (bytes)
  static_assert(MID0 + 7 * (16 - N0) <= MRU && MRU <= 128, "bucket layout");
  // the MRU queue (4 nibbles, newest lowest)
  static FXCM_INLINE uint32_t ldq(const uint8_t* b) {
    if (!QC) return ld16(b + MRU);
#if FXCM_NEON
    static const int16_t sh[16] = {0 - QBIT, 1 - QBIT, 2 - QBIT, 3 - QBIT, 4 - QBIT, 5 - QBIT, 6 - QBIT, 7 - QBIT,
                                   8 - QBIT, 9 - QBIT, 10 - QBIT, 11 - QBIT, 12 - QBIT, 13 - QBIT, 14 - QBIT, 15 - QBIT};
    const uint16x8_t m = vdupq_n_u16(QB);
    uint16x8_t lo = vshlq_u16(vandq_u16(vld1q_u16((const uint16_t*)b), m), vld1q_s16(sh));
    uint16x8_t hi = vshlq_u16(vandq_u16(vld1q_u16((const uint16_t*)(b + 16)), m), vld1q_s16(sh + 8));
    return vaddvq_u16(vorrq_u16(lo, hi));  // distinct bits: the sum is the or
#elif defined(FXCM_AVX2) && !defined(FXCM_FORCE_SCALAR)
    __m256i v = _mm256_slli_epi16(_mm256_loadu_si256((const __m256i*)b), 15 - QBIT);  // queue bit -> sign
    __m128i p = _mm_packs_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    return (uint32_t)_mm_movemask_epi8(p);
#else
    uint32_t q = 0;
    for (int i = 0; i < 16; i++) q |= (uint32_t)((ld16(b + 2 * i) >> QBIT) & 1) << i;
    return q;
#endif
  }
  static FXCM_INLINE void stq(uint8_t* b, uint32_t q) {
    if (!QC) { st16(b + MRU, (uint16_t)q); return; }
#if FXCM_NEON
    static const uint16_t bits[16] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768};
    const uint16x8_t qv = vdupq_n_u16((uint16_t)q), m = vdupq_n_u16(QB);
    uint16x8_t lo = vld1q_u16((const uint16_t*)b), hi = vld1q_u16((const uint16_t*)(b + 16));
    lo = vbslq_u16(m, vtstq_u16(qv, vld1q_u16(bits)), lo);
    hi = vbslq_u16(m, vtstq_u16(qv, vld1q_u16(bits + 8)), hi);
    vst1q_u16((uint16_t*)b, lo);
    vst1q_u16((uint16_t*)(b + 16), hi);
#elif defined(FXCM_AVX2) && !defined(FXCM_FORCE_SCALAR)
    const __m256i bits = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384,
                                           (short)32768);
    const __m256i m = _mm256_set1_epi16((short)QB);
    __m256i t = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16((short)q), bits), bits);
    __m256i w = _mm256_loadu_si256((const __m256i*)b);
    w = _mm256_or_si256(_mm256_andnot_si256(m, w), _mm256_and_si256(m, t));
    _mm256_storeu_si256((__m256i*)b, w);
#else
    for (int i = 0; i < 16; i++)
      st16(b + 2 * i, (uint16_t)((ld16(b + 2 * i) & ~QB) | (((q >> i) & 1) ? QB : 0)));
#endif
  }
  static constexpr uint32_t RANGE0 = (1u << N0) - 1, RANGE1 = 0xFFFFu & ~RANGE0;
  static FXCM_INLINE int slotOff(int j) { return j < N0 ? 32 + 5 * j : MID0 + 7 * (j - N0); }
  static FXCM_INLINE uint32_t eqmask(const uint8_t* b, uint16_t chk) {
#if FXCM_NEON
    uint16x8_t c = vdupq_n_u16(chk);
#if FXCM_LFU
    const uint16x8_t km = vdupq_n_u16(CM);
    uint8x8_t lo = vmovn_u16(vceqq_u16(vandq_u16(vld1q_u16((const uint16_t*)b), km), c));
    uint8x8_t hi = vmovn_u16(vceqq_u16(vandq_u16(vld1q_u16((const uint16_t*)(b + 16)), km), c));
#else
    uint8x8_t lo = vmovn_u16(vceqq_u16(vld1q_u16((const uint16_t*)b), c));
    uint8x8_t hi = vmovn_u16(vceqq_u16(vld1q_u16((const uint16_t*)(b + 16)), c));
#endif
    static const uint8_t wts[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    uint8x16_t x = vandq_u8(vcombine_u8(lo, hi), vld1q_u8(wts));
    return (uint32_t)vaddv_u8(vget_low_u8(x)) | ((uint32_t)vaddv_u8(vget_high_u8(x)) << 8);
#elif defined(FXCM_AVX2) && !defined(FXCM_FORCE_SCALAR)
#if FXCM_LFU
    __m256i e = _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_loadu_si256((const __m256i*)b), _mm256_set1_epi16((short)CM)),
                                   _mm256_set1_epi16((short)chk));
#else
    __m256i e = _mm256_cmpeq_epi16(_mm256_loadu_si256((const __m256i*)b), _mm256_set1_epi16((short)chk));
#endif
    __m128i p = _mm_packs_epi16(_mm256_castsi256_si128(e), _mm256_extracti128_si256(e, 1));
    return (uint32_t)_mm_movemask_epi8(p);
#else
    uint32_t r = 0;
    for (int i = 0; i < 16; i++) r |= (uint32_t)((ld16(b + 2 * i) & CM) == chk) << i;
    return r;
#endif
  }
  // MRU push without branches: remove the first occurrence of j (or the oldest entry when
  // j is absent) and put j in front.
  static FXCM_INLINE uint32_t mruPush(uint32_t q, uint32_t j) {
    const uint32_t x = q ^ (j * 0x1111u);
    const uint32_t z = (x - 0x1111u) & ~x & 0x8888u;  // lowest set bit marks the first match
    const uint32_t p = z ? (uint32_t)__builtin_ctz(z) >> 2 : 4u;
    const uint32_t low = (1u << (4 * p)) - 1;
    const uint32_t rest = p < 4 ? (q >> (4 * p + 4)) << (4 * p) : 0u;
    return ((((q & low) | rest) << 4) | j) & 0xFFFFu;
  }
#if FXCM_NEON
  struct Idx { uint8_t a[16], b[16]; };
  static constexpr Idx victimIdx() {
    Idx r{};
    for (int j = 0; j < 16; j++) {
      r.a[j] = j < N0 ? (uint8_t)(5 * j) : 255;
      r.b[j] = j < N0 ? 255 : (uint8_t)(MID0 + 7 * (j - N0) - 64);
    }
    return r;
  }
#endif
  // first state byte of every slot of a kind, for the victim choice
  static FXCM_OUTLINE int victim(const uint8_t* b, uint32_t cand, int kind) {
#if FXCM_NEON
    // kind 0: slots at 32 + 5j (j < N0), table = bytes 32..95; kind 1: MID0 + 7k, table 64..127
    // compile-time table (a function-local static with a constructor costs a guard check per call)
    static constexpr Idx ix = victimIdx();
    const uint8_t* idx0 = ix.a;
    const uint8_t* idx1 = ix.b;
    uint8x16_t v;
    if (!kind) {
      uint8x16x4_t tb = {{vld1q_u8(b + 32), vld1q_u8(b + 48), vld1q_u8(b + 64), vld1q_u8(b + 80)}};
      v = vqtbl4q_u8(tb, vld1q_u8(idx0));
    } else {
      uint8x16x4_t tb = {{vld1q_u8(b + 64), vld1q_u8(b + 80), vld1q_u8(b + 96), vld1q_u8(b + 112)}};
      v = vqtbl4q_u8(tb, vld1q_u8(idx1));
    }
    // key = state*16 + lane; lanes not in cand get 0xFFFF
    static const uint16_t lanes[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    static const uint16_t bits[16] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768};
    uint16x8_t cm = vdupq_n_u16((uint16_t)cand);
    uint16x8_t k0 = vorrq_u16(vshlq_n_u16(vmovl_u8(vget_low_u8(v)), 4), vld1q_u16(lanes));
    uint16x8_t k1 = vorrq_u16(vshlq_n_u16(vmovl_u8(vget_high_u8(v)), 4), vld1q_u16(lanes + 8));
#if FXCM_LFU
    // visit level (check bits 12..15) above the state: key = level << 12 | state << 4 | lane
    k0 = vorrq_u16(k0, vshlq_n_u16(vshrq_n_u16(vld1q_u16((const uint16_t*)b), LS), 12));
    k1 = vorrq_u16(k1, vshlq_n_u16(vshrq_n_u16(vld1q_u16((const uint16_t*)(b + 16)), LS), 12));
#endif
    uint16x8_t in0 = vtstq_u16(cm, vld1q_u16(bits)), in1 = vtstq_u16(cm, vld1q_u16(bits + 8));
    k0 = vorrq_u16(k0, vmvnq_u16(in0));
    k1 = vorrq_u16(k1, vmvnq_u16(in1));
    return vminvq_u16(vminq_u16(k0, k1)) & 15;
#elif defined(FXCM_AVX2) && !defined(FXCM_FORCE_SCALAR)
    if (N0 == 8) {
      // kind 0: slots 0..7 at 32+5j (32..67); kind 1: slots 8..15 at 72+7k (72..121).
      __m128i st8;
      if (!kind) {
        __m128i v0 = _mm_shuffle_epi8(
            _mm_loadu_si128((const __m128i*)(b + 32)),
            _mm_setr_epi8(0, 5, 10, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1));
        __m128i v1 = _mm_shuffle_epi8(
            _mm_loadu_si128((const __m128i*)(b + 52)),
            _mm_setr_epi8(-1, -1, -1, -1, 0, 5, 10, 15, -1, -1, -1, -1, -1, -1, -1, -1));
        st8 = _mm_or_si128(v0, v1);
      } else {
        __m128i v0 = _mm_shuffle_epi8(
            _mm_loadu_si128((const __m128i*)(b + 72)),
            _mm_setr_epi8(0, 7, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1));
        __m128i v1 = _mm_shuffle_epi8(
            _mm_loadu_si128((const __m128i*)(b + 93)),
            _mm_setr_epi8(-1, -1, -1, 0, 7, 14, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1));
        __m128i v2 = _mm_shuffle_epi8(
            _mm_loadu_si128((const __m128i*)(b + 112)),
            _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 9, -1, -1, -1, -1, -1, -1, -1, -1));
        st8 = _mm_or_si128(_mm_or_si128(v0, v1), v2);
      }
      __m128i k = _mm_slli_epi16(_mm_cvtepu8_epi16(st8), 4);
#if FXCM_LFU
      __m128i lvl = _mm_and_si128(_mm_loadu_si128((const __m128i*)(b + (kind ? 16 : 0))),
                                  _mm_set1_epi16((short)0xF000));
      k = _mm_or_si128(k, lvl);
#endif
      uint16_t cm = (uint16_t)(kind ? (cand >> 8) : cand);
      const __m128i bits = _mm_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128);
      __m128i excl = _mm_cmpeq_epi16(_mm_and_si128(_mm_set1_epi16((short)cm), bits), _mm_setzero_si128());
      k = _mm_or_si128(k, excl);
      return (kind ? 8 : 0) + (_mm_extract_epi16(_mm_minpos_epu16(k), 1) & 7);
    }
    int j = -1, bk = 1 << 30;
    while (cand) {
      int k = __builtin_ctz(cand);
      cand &= cand - 1;
      int key = (FXCM_LFU ? (ld16(b + 2 * k) >> LS) * 4096 : 0) + b[slotOff(k)] * 16 + k;
      if (key < bk) { bk = key; j = k; }
    }
    return j;
#else
    int j = -1, bk = 1 << 30;
    while (cand) {
      int k = __builtin_ctz(cand);
      cand &= cand - 1;
      int key = (FXCM_LFU ? (ld16(b + 2 * k) >> LS) * 4096 : 0) + b[slotOff(k)] * 16 + k;
      if (key < bk) { bk = key; j = k; }
    }
    (void)kind;
    return j;
#endif
  }
  static FXCM_INLINE uint8_t* find(uint8_t* b, uint16_t chk, int kind) {  // tests: a fixed random source
    uint32_t rng = 0x9E3779B9u;
    return find(b, chk, kind, rng);
  }
  static FXCM_INLINE uint8_t* find(uint8_t* b, uint16_t chk, int kind, uint32_t& rng) {
#ifdef FXCM_EXP_TRIVFIND
    (void)chk; return b + slotOff(kind ? N0 : 0);
#endif
    (void)rng;
    chk &= CM;
    const uint32_t range = kind ? RANGE1 : RANGE0;
    const uint32_t q = ldq(b);
    const int q0 = (int)(q & 15);
    if (((range >> q0) & 1) && (ld16(b + 2 * q0) & CM) == chk) {
      if (FXCM_LFU) bump(b, q0, rng);
      return b + slotOff(q0);
    }
    const uint32_t m = eqmask(b, chk) & range;
    int j;
    if (m) {
      j = __builtin_ctz(m);
      if (FXCM_LFU) bump(b, j, rng);
    } else {
      const uint32_t inq = (1u << (q & 15)) | (1u << ((q >> 4) & 15)) | (1u << ((q >> 8) & 15)) | (1u << ((q >> 12) & 15));
      uint32_t cand = range & ~inq;
      if (!cand) cand = range;
      j = victim(b, cand, kind);
      st16(b + 2 * j, chk);
      uint8_t* s = b + slotOff(j);
      if (kind) { st32u(s, 0); st16(s + 4, 0); s[6] = 0; }
      else { st32u(s, 0); s[4] = 0; }
    }
    // (a replaced slot's check word lost its queue bit: stq rewrites all sixteen)
    const uint32_t nq = mruPush(q, (uint32_t)j);
    if (!QC || nq != q || !m) stq(b, nq);
    return b + slotOff(j);
  }
};

// ContextMap4 bucket: 32 bytes: three 7-byte slots [0..20], three 16-bit checks [21..26],
// recency byte [27] (bits 0-1 newest slot, bits 2-3 second newest).
struct B32 {
  static FXCM_INLINE uint8_t* find(uint8_t* b, uint16_t chk) {
    int rec = b[27];
    int n0 = rec & 3;
    if (n0 < 3 && ld16(b + 21 + 2 * n0) == chk) return b + 7 * n0;
    for (int j = 0; j < 3; j++)
      if (ld16(b + 21 + 2 * j) == chk) {
        b[27] = (uint8_t)(((rec << 2) | j) & 15);
        return b + 7 * j;
      }
    int n1 = (rec >> 2) & 3;
    int best = -1, bk = 1 << 30;
    for (int j = 0; j < 3; j++) {
      if (j == n0 || j == n1) continue;
      if (b[7 * j] < bk) { bk = b[7 * j]; best = j; }
    }
    if (best < 0) best = (n0 + 1) % 3;
    st16(b + 21 + 2 * best, chk);
    uint8_t* z = b + 7 * best;
    z[0] = z[1] = z[2] = z[3] = z[4] = z[5] = z[6] = 0;
    b[27] = (uint8_t)(((rec << 2) | best) & 15);
    return b + 7 * best;
  }
};

// ---------------------------------------------------------------------------
// Hashed context map (both classes).  Kind 3 = ContextMap3, kind 4 = ContextMap4.
// ---------------------------------------------------------------------------
struct CMSlot {
  uint8_t* cp;    // bit-history byte for the current bit (never null: dummy when none)
  uint8_t* s0;    // bit-0 slot (bytes 3,4 = run record); kZeroRec when skipped
  uint8_t* base;  // slot walked by the current bit group (s0, the mid slot, or dummy)
  uint8_t* runp;  // run record of the previous byte's context
  uint32_t cx;    // context hash of this byte
  uint32_t ncx;   // pending context for the next byte
  uint16_t chk;   // check (CM4) or check byte | tag<<8 (CM3) or 16-bit check (lean)
  uint8_t skip, nskip;
  uint8_t sUsed;  // state used for the last prediction
  uint8_t pad;
  uint16_t expB;  // lazy expansion: recorded byte | 256 of a once-seen context (0 = none)
  uint16_t runB;  // recorded byte | 256 (0 = no run record)
  int16_t runV;   // run input magnitude
  uint8_t dummy[8];  // zero history block for slots without a slot
};
alignas(8) inline uint8_t kZeroRec[8] = {0, 0, 0, 0, 0, 0, 0, 0};

struct ContextMap {
  int kind = 3;
  int nslots = 0, nset = 0;
  bool extra = false;
  const StateTable* sta = nullptr;
  int16_t st32[256];
  uint8_t* tbl = nullptr;
  size_t tblBytes = 0;
  uint32_t mask = 0;       // bucket mask
  CMSlot slot[8];
  int16_t* out = nullptr;  // input vector position
  int nin = 0;             // inputs per slot
  int lastCount = 0;
  uint32_t slotLimit = 127;
  uint32_t lfuRng = 0x9E3779B9u;  // pseudo-random source of the visit levels (B128L::bump)
  uint32_t sts[8][256];    // per-slot counting state maps (22-bit p, 10-bit count)
  uint8_t act[8];          // slots with possibly nonzero inputs for the rest of the byte
  int nact = 0;
  struct Pend { uint8_t i, byte; };
  Pend pend[8];            // deferred expansions of this byte
  int npend = 0;
#if FXCM_EXPERIMENTS
  // non-default variants, compiled only for experiments (FxcmConfig documents them)
  uint32_t ts[256];        // spec: one slow adaptive state table per map
  int tsRate = 18;
  bool slotMaps = true;
  bool lean = true;
  bool lazyExpand = false;
#else
  static constexpr bool slotMaps = true, lean = true, lazyExpand = false;
#endif

  // cold (fxcm_init.cpp)
  void init(int kind_, size_t nominalBytes, int nslots_, int staIdx, int cms3, int cms4, bool extra_, int memShift);
  void release();
  void zero();
  int ninputs() const { return nin * nslots; }

  FXCM_INLINE uint8_t* bucket(uint32_t idx) const {
    return tbl + (size_t)(idx & mask) * (kind == 3 ? 128 : 32);
  }
  // SPEC set(): cx = cx*987654323 + i; swap halves; cx*123456791 + i  (per byte, out of line)
  FXCM_NOINLINE void set(uint32_t cx) {
    int i = nset++;
    cx = cx * 987654323u + (uint32_t)i;
    cx = (cx << 16) | (cx >> 16);
    cx = cx * 123456791u + (uint32_t)i;
    CMSlot& s = slot[i];
    s.ncx = cx;
    s.nskip = 0;
    // w285: a ContextMap3 bucket is two cache lines (128 bytes): the bit-0 slots end in the
    // second one and a miss reads it for the victim choice; fetch both (hint only)
    uint8_t* b = bucket(cx + 1);
    FXCM_PREFETCH(b);
    if (kind == 3) FXCM_PREFETCH(b + 64);
  }
  FXCM_INLINE void sets() { slot[nset++].nskip = 1; }
  void beginByte() { nset = 0; }
  // the bucket of the next mid-byte lookup, issued from update() as soon as the bit is known
  // (w285: both lines of a ContextMap3 bucket; its mid slots are in the second one)
  FXCM_INLINE void prefetchLookup(int c0) const {
    for (int i = 0; i < nslots; i++) {
      const CMSlot& s = slot[i];
      if (!s.skip && s.s0[3]) {
        uint8_t* b = bucket(s.cx + (uint32_t)c0);
        FXCM_PREFETCH(b);
        if (kind == 3) FXCM_PREFETCH(b + 64);
      }
    }
  }

  static FXCM_INLINE uint16_t check16(uint32_t cx, int i) {
    uint32_t h = (cx ^ (cx >> 15)) * 2654435761u + (uint32_t)i;
    h ^= h >> 13;
    h *= 0x85ebca6bu;
    h ^= h >> 16;
    return (uint16_t)(h >> 16);
  }
#if FXCM_EXPERIMENTS
  static FXCM_INLINE uint16_t check3(uint32_t cx, int i) {
    uint32_t h = (cx ^ (cx >> 15)) * 2654435761u + (uint32_t)i;
    h ^= h >> 13;
    h *= 0x85ebca6bu;
    h ^= h >> 16;
    h >>= 21;  // 11 bits: low 8 check byte, top 3 tag
    return (uint16_t)((h & 255) | ((h >> 8) << 8));
  }
#endif
  // mid-byte slot (kind 1) of a bucket
  FXCM_INLINE uint8_t* findMid(uint8_t* b, const CMSlot& s) {
    if (kind == 4) return B32::find(b, s.chk);
#if FXCM_EXPERIMENTS
    if (!lean) return B128::find(b, (uint8_t)s.chk, s.chk >> 8, 1);
#endif
    return B128L::find(b, s.chk, 1, lfuRng);
  }

  // Deferred expansion: write the path of the once-seen byte into the two mid slots.
  FXCM_NOINLINE void expand(CMSlot& s, int byte) {
    for (int half = 0; half < 2; half++) {
      int c0 = half == 0 ? (4 | (byte >> 6)) : (32 | (byte >> 3));
      uint8_t* m = findMid(bucket(s.cx + (uint32_t)c0), s);
      int sh = half == 0 ? 5 : 2;  // bit index of the first bit of this group
      int b0 = (byte >> sh) & 1, b1 = (byte >> (sh - 1)) & 1, b2 = (byte >> (sh - 2)) & 1;
      if (!m[0]) m[0] = (uint8_t)(1 + b0);
      uint8_t& m1 = m[1 + b0];
      if (!m1) m1 = (uint8_t)(1 + b1);
      uint8_t& m2 = m[3 + b0 * 2 + b1];
      if (!m2) m2 = (uint8_t)(1 + b2);
    }
  }
  FXCM_INLINE void flushExpand() {
    for (int k = 0; k < npend; k++) expand(slot[pend[k].i], pend[k].byte);
    npend = 0;
  }

  // bit-0 lookup of one active slot: find the slot, record a deferred expansion, update the
  // run record of the previous byte's context (out of line: once per slot and byte)
  template <int K>
  FXCM_INLINE void lookup0(CMSlot& s, int i, int c1) {
    uint8_t* b = bucket(s.cx + 1);
    uint8_t* sl;
    if (K == 3) {
#if FXCM_EXPERIMENTS
      if (!lean) { s.chk = check3(s.cx, i); sl = B128::find(b, (uint8_t)s.chk, s.chk >> 8, 0); }
      else
#endif
      { s.chk = check16(s.cx, i); sl = B128L::find(b, s.chk, 0, lfuRng); }
    } else {
      s.chk = (uint16_t)((s.cx >> 16) ^ (uint32_t)i);
      sl = B32::find(b, s.chk);
    }
#ifndef FXCM_EXP_NOEXPAND
    if (lazyExpand) s.expB = sl[3] == 2 ? (uint16_t)(sl[4] | 256) : 0;
    else if (sl[3] == 2) {
      // deferred expansion, executed after all maps' bit-0 lookups (flushExpand) so that
      // its two bucket misses are prefetched meanwhile
      const int byte = sl[4];
      pend[npend].i = (uint8_t)i;
      pend[npend++].byte = (uint8_t)byte;
      uint8_t* e0 = bucket(s.cx + (uint32_t)(4 | (byte >> 6)));
      uint8_t* e1 = bucket(s.cx + (uint32_t)(32 | (byte >> 3)));
      FXCM_PREFETCH(e0);
      FXCM_PREFETCH(e1);
      if (K == 3) {  // w285: the mid slots live in the second line
        FXCM_PREFETCH(e0 + 64);
        FXCM_PREFETCH(e1 + 64);
      }
    }
#endif
    {
      uint8_t* r = s.runp;  // a scratch record when the previous byte had no context
      const int r0 = r[0];
      const int same = r[1] == (uint8_t)c1;
      const int inc = r0 < 254 ? r0 + 2 : r0;
      r[0] = (uint8_t)(r0 == 0 ? 2 : (same ? inc : 1));
      r[1] = (uint8_t)c1;
    }
    s.runp = sl + 3;
    s.s0 = sl;
    s.base = sl;
    s.runB = sl[3] ? (uint16_t)(sl[4] | 256) : 0;
    s.runV = T.rcpr[sl[3]];
  }
  // mid-byte lookup (bpos 2 / 5) of one active slot that has a completed byte context
  template <int K>
  FXCM_INLINE void lookupMid(CMSlot& s, int bpos, int c0) {
    uint8_t* b = bucket(s.cx + (uint32_t)c0);
    uint8_t* m;
    if (K == 4) m = B32::find(b, s.chk);
#if FXCM_EXPERIMENTS
    else if (!lean) m = B128::find(b, (uint8_t)s.chk, s.chk >> 8, 1);
#endif
    else m = B128L::find(b, s.chk, 1, lfuRng);
    s.base = m;
    if (lazyExpand) {
      // lazy deferred expansion: the half of the once-seen byte that this byte visits
      const int eb = s.expB, sh = bpos == 2 ? 6 : 3;
      if (eb && (eb >> sh) == c0) {
        const int g = sh - 1;  // bit index of the first bit of this group
        const int b0 = (eb >> g) & 1, b1 = (eb >> (g - 1)) & 1, b2 = (eb >> (g - 2)) & 1;
        if (!m[0]) m[0] = (uint8_t)(1 + b0);
        if (!m[1 + b0]) m[1 + b0] = (uint8_t)(1 + b1);
        if (!m[3 + b0 * 2 + b1]) m[3 + b0 * 2 + b1] = (uint8_t)(1 + b2);
      }
    }
  }

  // One fused step per bit: (1) advance the history byte used for the previous bit with y
  // and train the state->probability map (adv=false before the first prediction), (2) locate
  // the history byte for the new bit, (3) produce the inputs.  Returns #slots with state!=0.
  // The walk phases (bpos 1,3,4,6,7) are branch-free: missing histories point at a zeroed
  // per-slot dummy, state 0 maps to zero inputs, skipped slots read a zero run record.
  // Decision: the spec deduplicates the ts updates of equal states of one map with a
  // bitmap; here each slot updates its own state map (see FxcmConfig::slotMaps).
  template <int K, bool SM>
  FXCM_INLINE void advance(CMSlot& s, int i, int y, const StateTable* st, uint32_t lim) {
    uint8_t* cp = s.cp;
    *cp = st->ns[*cp][y];
    if (K == 3) {
      const uint32_t su = s.sUsed;
      if (SM) {
        // per-slot counting state map: 22-bit p, 10-bit count, rate 1/(n+2), count capped
        uint32_t& c = sts[i][su];
        const uint32_t c0v = c;
        const uint32_t n = c0v & 1023, pr = c0v >> 10;
        uint32_t cn = c0v + (n < lim ? 1u : 0u);
        const int64_t d = (((int64_t)y << 22) - pr) * T.dt[n] >> 12;
        cn = (uint32_t)((int64_t)cn + d * 1024);
        c = su ? cn : c0v;  // state 0 is never trained (its inputs are zero)
      }
#if FXCM_EXPERIMENTS
      else if (su) {
        uint32_t v = ts[su];
        if (y) { uint32_t inc = (1u << (32 - tsRate)) - (v >> tsRate); v = (v + inc < v) ? 0xFFFFFFFFu : v + inc; }
        else v -= v >> tsRate;
        ts[su] = v;
      }
#endif
    }
  }
  // X (the "extra input" flag) is a runtime value: one instance per map class (code size)
  template <int K, bool SM>
  FXCM_INLINE int emit(CMSlot& s, int i, int16_t* o, int bpos, int c0, const StateTable* st, bool X, int NIN) {
    const int sv = *s.cp;
    s.sUsed = (uint8_t)sv;
    if (K == 3) {
#if FXCM_EXPERIMENTS
      const int p = (int)((SM ? sts[i][sv] : ts[sv]) >> 20);
#else
      const int p = (int)(sts[i][sv] >> 20);
#endif
      o[0] = T.st1[p];
      if (X) { o[1] = T.st2[p]; o[2] = st32[sv]; }
      else o[1] = st32[sv];
    } else {
      if (X) { o[0] = st->st9[sv]; o[1] = st32[sv]; }
      else o[0] = st32[sv];
    }
    const int rb = s.runB;
    const int v = ((rb >> (7 - bpos)) & 1) ? s.runV : -s.runV;
    o[NIN - 1] = (int16_t)((rb >> (8 - bpos)) == c0 ? v : 0);
    return sv != 0;
  }
  template <int K, bool SM, bool X>
  FXCM_INLINE int walk(int y, bool adv, int bpos, int c0) {
    constexpr int NIN = K == 3 ? (X ? 4 : 3) : (X ? 3 : 2);
    const StateTable* const st = sta;
    const uint32_t lim = slotLimit;
    const int off = (bpos == 1 || bpos == 3 || bpos == 6) ? 1 + (c0 & 1) : 3 + (c0 & 3);
    int count = 0;
    for (int k = 0; k < nact; k++) {
      const int i = act[k];
      CMSlot& s = slot[i];
      if (adv) advance<K, SM>(s, i, y, st, lim);
      s.cp = s.base + off;
      count += emit<K, SM>(s, i, out + i * NIN, bpos, c0, st, X, NIN);
    }
    return count;
  }
  template <int K>
  FXCM_INLINE int step(int y, bool adv, int bpos, int c0, int c1) {
#if FXCM_EXPERIMENTS
    if (K == 3 && !slotMaps) return stepT<K, false>(y, adv, bpos, c0, c1);
#endif
    return stepT<K, K == 3>(y, adv, bpos, c0, c1);
  }
  template <int K, bool SM>
  FXCM_INLINE int stepT(int y, bool adv, int bpos, int c0, int c1) {
    const bool X = extra;
    const int NIN = nin;
#ifdef FXCM_EXP_NOCM
    (void)y; (void)adv; (void)bpos; (void)c0; (void)c1; lastCount = 0; return 0;
#endif
    int count = 0;
    const int ns = nslots;
    const StateTable* const st = sta;
    const uint32_t lim = slotLimit;
    if (bpos == 0) {
      int na = 0;
      int16_t* o = out;
      for (int i = 0; i < ns; i++, o += NIN) {
        CMSlot& s = slot[i];
        if (adv) advance<K, SM>(s, i, y, st, lim);
        s.skip = s.nskip;
        s.cx = s.ncx;
        std::memset(s.dummy, 0, 8);
        if (s.skip) {
          s.s0 = kZeroRec;
          s.base = s.dummy;
          s.runp = s.dummy + 4;  // scratch run record
          s.runB = 0;
          s.runV = 0;
        } else {
          act[na++] = (uint8_t)i;
          lookup0<K>(s, i, c1);
        }
        s.cp = s.base;
        count += emit<K, SM>(s, i, o, bpos, c0, st, X, NIN);
      }
      nact = na;
    } else if (bpos == 2 || bpos == 5) {
      // only slots that are still active; a slot whose byte context was never completed
      // (run code 0) has no mid-byte history: it writes zero inputs once and drops out
      int na = 0;
      for (int k = 0; k < nact; k++) {
        const int i = act[k];
        CMSlot& s = slot[i];
        if (adv) advance<K, SM>(s, i, y, st, lim);
        std::memset(s.dummy, 0, 8);
        if (s.s0[3] == 0) {
          s.base = s.dummy;
        } else {
          act[na++] = (uint8_t)i;
          lookupMid<K>(s, bpos, c0);
        }
        s.cp = s.base;
        count += emit<K, SM>(s, i, out + i * NIN, bpos, c0, st, X, NIN);
      }
      nact = na;
    } else {
      // walk bits (5 of 8): the extra-input flag as a template parameter again (speed)
      count = X ? walk<K, SM, true>(y, adv, bpos, c0) : walk<K, SM, false>(y, adv, bpos, c0);
    }
    lastCount = count;
    return count;
  }
};

// ---------------------------------------------------------------------------
// Direct state map: byte array of STA7 states, per slot a StateMap and a Mix.
// ---------------------------------------------------------------------------
struct DirectStateMap {
  uint8_t* t = nullptr;
  size_t bytes = 0;
  uint32_t mask = 0;
  int n = 0;
  uint32_t base[8];
  bool raw[8];        // index without the factor 256 (base + c0 directly)
  uint32_t prev[8];
  StateMapF sm[8];
  Mix2 mx[8];
  int16_t* inPre = nullptr;  // internal inputs (n)
  int16_t* inOut = nullptr;  // exported input (1)
  void init(int bits, int slots, int memShift);  // cold (fxcm_init.cpp)
  void release() { if (t) bigFree(t, bytes); t = nullptr; }
  // set at byte boundary
  FXCM_INLINE void set(int i, uint32_t cx) {
    raw[i] = false;
    base[i] = (finalize32(cx) << 8) & mask;
    // w285: all four lines of the 256-byte row (bpos 0-5 read line 0, bpos 6 line 1, bpos 7
    // line 2 or 3); hint only
    uint8_t* r = t + base[i];
    FXCM_PREFETCH(r);
    FXCM_PREFETCH(r + 64);
    FXCM_PREFETCH(r + 128);
    FXCM_PREFETCH(r + 192);
  }
  FXCM_INLINE void setRaw(int i, uint32_t cx) {
    raw[i] = true;
    base[i] = cx;
    FXCM_PREFETCH(t + (cx & mask));
  }
  FXCM_INLINE void update(int y) {
    const StateTable& st = STAS[STA7];
    for (int i = 0; i < n; i++) {
      t[prev[i]] = st.next(t[prev[i]], y);
      sm[i].update(y, K.dsmR);
      if (i) mx[i - 1].update(y);
    }
  }
  FXCM_INLINE void predict(int c0) {
    const StateTable& st = STAS[STA7];
    int pu = 0;
    for (int i = 0; i < n; i++) {
      uint32_t idx = (base[i] + (uint32_t)c0) & mask;
      prev[i] = idx;
      int s = t[idx];
      int v = stretch(sm[i].p(s));
      inPre[i] = st.pre1[s];
      if (i == 0) pu = v;
      else pu = clp(mx[i - 1].p(pu, v, s));
    }
    inOut[0] = (int16_t)(pu >> 2);
  }
};

// ---------------------------------------------------------------------------
// StationaryMap: 2^bits rows of 255 cells (22-bit p, 10-bit count), lazily initialised
// (stored XOR the initial value so that zeroed memory reads as initialised).
// ---------------------------------------------------------------------------
struct StationaryMap {
  static constexpr uint32_t INIT = 0x7FFu << 20;
  uint32_t* t = nullptr;
  size_t bytes = 0;
  uint32_t rowMask = 0;
  uint32_t* row = nullptr;
  uint32_t* cell = nullptr;
  int16_t* in = nullptr;
  void init(int bits);  // cold
  void release() { if (t) bigFree(t, bytes); t = nullptr; }
  FXCM_INLINE void set(uint32_t cx) {
    row = t + (size_t)(finalize32(cx) & rowMask) * 255;
    FXCM_PREFETCH(row);
  }
  FXCM_INLINE void update(int y) {
    if (!cell) return;
    uint32_t p0 = *cell ^ INIT;
    int n = p0 & 1023;
    int64_t pr = p0 >> 13;
    if (n < 1023) p0++;
    int64_t d = K.statR == 0 ? (((int64_t)y << 19) - pr) * T.dt[n]
                              : ((((int64_t)y << 22) - (p0 >> 10)) * T.dt[n]) >> (2 + K.statR);
    p0 = (uint32_t)((int64_t)p0 + (d & ~(int64_t)1023));
    *cell = p0 ^ INIT;
  }
  FXCM_INLINE void predict(int c0) {
    cell = row + (c0 - 1);
    int P = (int)((*cell ^ INIT) >> 20);
    in[0] = (int16_t)(stretch(P) >> 2);
    in[1] = (int16_t)((P - 2048) >> 3);
  }
};

// SmallStationaryContextMap: 16-bit cells, tree walk, rounded shift 7 (8 later)
struct SmallStationaryMap {
  uint16_t* t = nullptr;
  uint32_t ctxMask = 0;
  uint32_t base = 0;
  uint16_t* cell = nullptr;
  int16_t* inExp = nullptr;
  int16_t* inInt = nullptr;
  void init(int ctxBits);  // cold
  void release() { bigFree(t, sizeof(uint16_t) * 256 * (ctxMask + 1)); t = nullptr; }
  FXCM_INLINE void set(uint32_t cx) { base = (cx & ctxMask) * 256; }
  FXCM_INLINE void update(int y, int rate) {
    if (!cell) return;
    int v = *cell ^ 0x7FFF;
    v += (((y << 16) - v) + (1 << (rate - 1))) >> rate;
    if (v < 0) v = 0;
    if (v > 65535) v = 65535;
    *cell = (uint16_t)(v ^ 0x7FFF);
  }
  FXCM_INLINE void predict(int c0) {
    cell = t + base + c0;
    int P = (*cell ^ 0x7FFF) >> 4;
    inExp[0] = (int16_t)(stretch(P) >> 2);
    inInt[0] = (int16_t)((P - 2048) >> 3);
  }
};

// RunContextMap: 4-byte elements (16-bit check, count, byte) in groups of four.
struct RunMap {
  uint8_t* t = nullptr;
  size_t bytes = 0;
  uint32_t gmask = 0;
  uint8_t* cur = nullptr;
  int16_t* in = nullptr;
  void init(size_t nbytes, int memShift);  // cold
  void release() { if (t) bigFree(t, bytes); t = nullptr; }
  // at byte boundary: update the element of the previous context with c1, then look up cx
  FXCM_NOINLINE void set(uint32_t cx, int c1) {  // per byte
    if (cur) {
      if (cur[2] == 0) { cur[2] = 2; cur[3] = (uint8_t)c1; }
      else if (cur[3] != (uint8_t)c1) { cur[2] = 1; cur[3] = (uint8_t)c1; }
      else if (cur[2] < 254) cur[2] += 2;
    }
    uint16_t chk = (uint16_t)((cx >> 16) ^ (cx & 0xffff));
    uint8_t* g = t + (size_t)(cx & gmask) * 16;
    int hit = -1;
    for (int k = 0; k < 4; k++) {
      if (ld16(g + 4 * k) == chk || g[4 * k + 2] == 0) { hit = k; break; }
    }
    uint8_t e[4];
    if (hit < 0) {
      hit = (g[3 * 4 + 2] > g[2 * 4 + 2]) ? 2 : 3;
      st16(e, chk); e[2] = 0; e[3] = 0;
    } else {
      std::memcpy(e, g + 4 * hit, 4);
      if (e[2] == 0) { st16(e, chk); e[3] = 0; }
    }
    std::memmove(g + 4, g, 4 * hit);
    std::memcpy(g, e, 4);
    cur = g;
  }
  FXCM_INLINE void predict(int bpos, int c0) {
    int v = 0;
    if (cur && cur[2]) {
      int rb = cur[3] | 256;
      if ((rb >> (8 - bpos)) == c0) {
        int c = cur[2];
        v = T.ilog[c] * K.runK;
        if (!(c & 1)) v = v * K.runEven / 4;
        if (!((rb >> (7 - bpos)) & 1)) v = -v;
      }
    }
    in[0] = (int16_t)clp(v);
  }
};

}  // namespace fxcm
