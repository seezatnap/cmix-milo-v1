// fxcm_prim.h - primitive tables and elementary predictors of the fxcm text model
// (SPEC chapter 8, "Arithmetic conventions and primitive tables", "Bit-history state
// machines", "Elementary predictors", "Mixer primitive", "SSE chain").
//
// Everything on the per-bit path is integer arithmetic; floating point is used only to
// build tables at start-up.  All SIMD kernels are exact implementations of integer
// formulas, so NEON / AVX2 / scalar give bit-identical results.
#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cstdlib>

// Non-default model variants (spec bucket, per-map state tables, lazy expansion, ...) are
// compiled only with -DFXCM_EXPERIMENTS=1; the shipping build contains the defaults only.
#ifndef FXCM_EXPERIMENTS
#define FXCM_EXPERIMENTS 0
#endif

#if defined(FXCM_FORCE_SCALAR)
// portable scalar kernels only
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define FXCM_NEON 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define FXCM_AVX2 1
#endif

// keep a loop rolled (several objects of one type: one inlined body instead of N copies)
#if defined(__clang__)
#define FXCM_NOUNROLL _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__)
#define FXCM_NOUNROLL _Pragma("GCC unroll 1")
#else
#define FXCM_NOUNROLL
#endif

#if defined(FXCM_PROFILE)
#define FXCM_INLINE inline __attribute__((noinline))
#define FXCM_NOINLINE __attribute__((noinline))
#define FXCM_OUTLINE inline __attribute__((noinline))
#define FXCM_LIKELY(x) (x)
#define FXCM_UNLIKELY(x) (x)
#define FXCM_PREFETCH(p) __builtin_prefetch((const void*)(p), 1, 3)
#define FXCM_PREFETCH_R(p) __builtin_prefetch((const void*)(p), 0, 3)
#elif defined(__GNUC__) || defined(__clang__)
#define FXCM_INLINE inline __attribute__((always_inline))
#define FXCM_NOINLINE __attribute__((noinline))
// a single out-of-line copy of a header function (called a few times per bit)
#define FXCM_OUTLINE inline __attribute__((noinline))
#define FXCM_LIKELY(x) __builtin_expect(!!(x), 1)
#define FXCM_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define FXCM_PREFETCH(p) __builtin_prefetch((const void*)(p), 1, 3)
#define FXCM_PREFETCH_R(p) __builtin_prefetch((const void*)(p), 0, 3)
#else
#define FXCM_INLINE inline
#define FXCM_NOINLINE
#define FXCM_OUTLINE inline
#define FXCM_LIKELY(x) (x)
#define FXCM_UNLIKELY(x) (x)
#define FXCM_PREFETCH(p) ((void)0)
#define FXCM_PREFETCH_R(p) ((void)0)
#endif

namespace fxcm {

void* bigAlloc(size_t bytes);  // zeroed, untouched pages cost nothing (mmap >= 64 KiB)
void bigFree(void* p, size_t bytes);

// SIZE RULE for every table: a table of specBytes at memShift s gets
//   max(specBytes >> s, min(specBytes, 16 MiB >> s))
// so the large tables shrink first and the small ones only for small inputs.
// INTEGRATOR (round 5): plus an extra exact shrink by gScaleShift (FxcmConfig::scaleShift,
// set only while the model is constructed; 0 = the rule above).
extern int gScaleShift;
inline size_t scaledBytes(size_t spec, int s) {
  size_t r = spec;
  if (s > 0) {
    size_t a = spec >> s, f = (size_t)16 << 20 >> s;
    size_t b = spec < f ? spec : f;
    r = a > b ? a : b;
  }
  return gScaleShift >= 0 ? r >> gScaleShift : r << -gScaleShift;  // < 0: budget moved here
}
// number of index bits of a table of 2^specBits elements
inline int scaledBits(int specBits, int s) {
  size_t n = scaledBytes((size_t)1 << specBits, s);
  int b = 0;
  while (((size_t)2 << b) <= n) b++;
  return b < 6 ? 6 : b;
}

// ---------------------------------------------------------------------------
// Tuning knobs (hill climbing).  Built with -DFXCM_KNOBS they are read once from
// REFORGE_FX_<NAME> when a model is constructed (fxcm_init.cpp); that costs ~2.8% instructions
// in the per-bit code (loads instead of immediates).  Without it (the shipped build) K is a
// constexpr of the defaults, so the code folds to the constants and the knob table and the
// alternative branches compile away.
// ---------------------------------------------------------------------------
struct Knobs {
  int slotLim = 127;    // SLOTLIM  count limit of the per-slot state maps
  int apmBase = 6;      // APMR     APM rate before the two position steps
  int apm0Rate = 3;     // APM0R    rate of apmA0
  int puW = 1;          // PUW      weight of apmA0 against its input, of 8
  int finW = 2;         // FINW     weight of the last-stage mixer chain in the final p, of 8
  int l1Sh = 100;       // L1SH     layer-1 output scales, percent
  int l1G = 100;        // L1G      layer-1 error gains, percent
  int l2Sh = 6, l2G = 4;    // L2SH L2G  layers 2-3 (mxA1)
  int l3Sh = 30, l3G = 14;  // L3SH L3G  last stage (mxA2)
  int mxInit = 129;     // MXINIT   initial weight of a new weight set
  int sm1Lim = 1023;    // SM1LIM   count limit of the counting state maps (match, numbers)
  int dsmR = 14;        // DSMR     rate shift of the direct maps' state maps
  int scmR = 7;         // SCMR     rate shift of the small stationary maps (+1 after rateStep1)
  int runK = 8;         // RUNK     run-map input: ilog(count) * RUNK
  int runEven = 6;      // RUNEVEN  ... times RUNEVEN/4 when only one byte was seen
  int matchK = 32;      // MATCHK   match input: expected-bit sign * MATCHK * length
  int st1 = 36;         // ST1      ContextMap3 stretch075 input scale (of 128)
  int st2 = 13;         // ST2      ContextMap3 linear input scale (of 128)
  int st32 = 100;       // ST32     scale of the deterministic-state inputs (cms3/cms4), percent
  int cm2x = 0;         // CM2X     extra table shift of the 21 cmC2 maps (<0 grows)
  int cmox = 0;         // CMOX     extra table shift of the other hashed maps
  // Hill climb 2026-11-22: "budget2" (STRONGX=-1 DSMX=2 SKIPMAP=0x3FE000000000E: table budget
  // from the direct maps and 12 near-idle maps to the 7 strongest maps) gave -0.130% +-0.012 at
  // T1 (3 replicas) but +0.006% raw / -0.012% at T2: NOT accepted (the value fades with size).
  int dsmx = 0;         // DSMX     extra table shift of the direct state maps
  int statR = 0;        // STATR    stationary-map rate: 0 = spec (half the counting rate), k = 1/2^k of it
  int elimRule = -1;    // ELIMR    first-layer dead-zone rule (-1 = FxcmConfig's)
  int elimFloor = -1;   // ELIMF    dead-zone floor (-1 = FxcmConfig's)
  int l3bpos = 0;       // L3BPOS   1: the last stage's c1/c2-selected mixers also select by bpos
  int apm1d = 1;        // APM1D    apmA1 rate = APM rate + APM1D
  int colSc = 100;      // COLSC    scale of the exported columns' logits (outer inputs), percent
  // SKIPMAP  maps (mixing-order index bits) that are switched off: never stepped, no table.
  uint64_t skipMaps = 0;
  // CTXALT  0 = the spec's context set.  1, 2: alternatives for cmC2[1..3] (no gain).  3..7: the
  // sparse / indirect skip maps cmcr[0..8] (near idle on this stream: switching all nine off
  // cost < 0.01%) get stream-specific contexts instead: 3 word successor + template fields +
  // section heading, 4 section instead of template fields, 5 + line-aligned words of the
  // previous line and the article title (first bold phrase), 6 + more title contexts,
  // 7 + the article kind (name of its first template).
  // With 3..7, cmC2[2..3] (orders 8, 13) become a stem skip-gram and word bigram + punctuation
  // history, and cmcr keeps the spec contexts until the dictionary is installed (header,
  // metadata, census line, dictionary article: the sparse contexts suit those record lines).
  // Hill climb 2026-11-22 (w005): 7 is the default.  T1 -0.201% +-0.006 (3 replicas), T2 -0.145%.
  int ctxAlt = 7;
  int strongX = 0;      // STRONGX  extra table shift of cmC2[0,4,6,8,10,11,18] (<0 grows)
};
#ifdef FXCM_KNOBS
extern Knobs K;
void initKnobs();  // cold, fxcm_init.cpp
#else
constexpr Knobs K{};
inline void initKnobs() {}
#endif

// ---------------------------------------------------------------------------
// Primitive tables (built once, see fxcm_tables.cpp)
// ---------------------------------------------------------------------------
struct Tables {
  int16_t sqt[4095];        // squash(d) for d=-2047..2047
  int16_t strt[4096];       // stretch(p)
  int16_t st075[4096];      // stretch075 (sharpened stretch, k=0.75)
  int16_t st1[4096];        // clp(sc(36*stretch075(p)))
  int16_t st2[4096];        // clp(sc(13*(p-2048)))
  uint8_t ilog[256];
  uint16_t dt[1024];
  int16_t rcpr[256];        // run-record input magnitude per count code
  float sqf[4096];          // squash(raw)/4095 as float (outer predictor table)
  float rawLogit[4095];     // outer conversion of a raw fxcm stretch value to a logit
  float prLogit[4096];      // outer conversion of the final 12-bit probability
};
extern Tables T;
void initTables();  // idempotent

FXCM_INLINE int squash(int d) {
  if (d > 2047) return 4095;
  if (d < -2047) return 1;
  return T.sqt[d + 2047];
}
FXCM_INLINE int stretch(int p) { return T.strt[p]; }
FXCM_INLINE int clp(int v) { return v > 2047 ? 2047 : (v < -2047 ? -2047 : v); }
FXCM_INLINE int clp1(int v) { return v > 4095 ? 4095 : (v < 0 ? 0 : v); }
FXCM_INLINE int sc(int v) { return v / 128; }  // truncating toward zero

FXCM_INLINE uint32_t hash3(uint32_t a, uint32_t b, uint32_t c = 0xffffffffu) {
  uint32_t h = a * 110002499u + b * 30005491u + c * 50004239u;
  return h ^ (h >> 9) ^ (a >> 3) ^ (b >> 3) ^ (c >> 4);
}
FXCM_INLINE uint32_t hash5(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e = 0) {
  return hash3(hash3(a, b, c), d, e);
}
FXCM_INLINE uint32_t finalize32(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
  return x;
}

// ---------------------------------------------------------------------------
// Bit-history state tables (paq8 StateTable generator, parametrised)
// ---------------------------------------------------------------------------
struct StateTable {
  uint8_t ns[256][4];   // next on 0, next on 1, n0, n1
  int16_t pre[256];     // prior probability ((3*n1+1)<<12)/(3*n0+3*n1+2)
  int16_t pre1[256];    // stretch(pre)/4 (arithmetic shift)
  int16_t st9[256];     // clp(sc(22*(pre-2048)))
  int numStates;
  FXCM_INLINE uint8_t next(int s, int y) const { return ns[s][y]; }
};
enum { STA1 = 0, STA2, STA4, STA5, STA6, STA7, NSTA };
extern StateTable STAS[NSTA];
// st32 for a given table and scale constants (see SPEC "The table st32").
void buildSt32(const StateTable& st, int cms3, int cms4, int16_t* out256);

// ---------------------------------------------------------------------------
// Counting state map (StateMap1): 22-bit probability over 10-bit count.
// Spec quirk "trains the previously used cell at the next set()" is NOT kept: callers
// train with the bit that actually followed the prediction (a clear modelling fix).
// ---------------------------------------------------------------------------
struct StateMap1 {
  uint32_t* t = nullptr;
  uint32_t mask = 0;
  uint32_t idx = 0;
  bool armed = false;
  // cells are stored XOR the initial value (p = 1/2, n = 0) so zeroed memory is initialised
  static constexpr uint32_t INIT = 1u << 31;
  size_t bytes = 0;
  void init(int bits);  // cold (fxcm_init.cpp)
  void release();
  FXCM_INLINE int p(uint32_t cx) { idx = cx & mask; armed = true; return (t[idx] ^ INIT) >> 20; }
  FXCM_INLINE void update(int y, int limit) {
    if (!armed) return;
    armed = false;
    uint32_t p0 = t[idx] ^ INIT;
    int n = p0 & 1023;
    int64_t pr = p0 >> 12;  // 20 bits
    if (n < limit) p0++;
    int64_t d = (((int64_t)y << 20) - pr) * T.dt[n] + 512;
    p0 = (uint32_t)((int64_t)p0 + (d & ~(int64_t)1023));
    t[idx] = p0 ^ INIT;
  }
};

// Fixed-rate state map indexed by a bit-history state (StateMap).
struct StateMapF {
  uint32_t t[256];
  int idx = 0;
  void init(const StateTable& st) { for (int i = 0; i < 256; i++) t[i] = (uint32_t)st.pre[i] << 20; }
  FXCM_INLINE int p(int s) { idx = s; return t[s] >> 20; }
  FXCM_INLINE void update(int y, int r) { t[idx] += (uint32_t)(y << (32 - r)) - (t[idx] >> r); }
};

// Two-input mixer with 256 weight pairs (Mix).
struct Mix2 {
  int32_t w[256][2];
  int x1 = 0, x2 = 0, sel = 0, out = 0;
  bool armed = false;
  void init() { for (int i = 0; i < 256; i++) w[i][0] = w[i][1] = 1 << 23; }
  FXCM_INLINE int p(int a, int b, int s) {
    x1 = a; x2 = b; sel = s & 255; armed = true;
    out = (x1 * (w[sel][0] >> 16) + x2 * (w[sel][1] >> 16) + 128) >> 8;
    return out;
  }
  FXCM_INLINE void update(int y) {
    if (!armed) return;
    armed = false;
    int err = 4096 * y - squash(out);
    int32_t* ww = w[sel];
    if ((ww[0] & 3) < 3) { ww[0]++; err *= 4 - (ww[0] & 3); }
    err = (err + 8) >> 4;
    ww[0] += (x1 * err) & ~3;
    ww[1] += x2 * err;
  }
};

// ---------------------------------------------------------------------------
// APM with 33 interpolation points per context (SSE stage).
// ---------------------------------------------------------------------------
struct APM33 {
  // points are stored as the difference to their initial value (squash((j-16)*128)*16),
  // so a zeroed (untouched) row is an initialised row
  uint16_t* t = nullptr;
  uint32_t n = 0;
  uint32_t idx = 0;
  int lo = 0;
  bool armed = false;
  size_t bytes = 0;
  static uint16_t init0[34];
  void init(int bits);
  void release() { bigFree(t, bytes); t = nullptr; }
  FXCM_INLINE void prefetch(uint32_t cx) const {
    const uint16_t* r = t + (size_t)(cx & (n - 1)) * 33;
    FXCM_PREFETCH(r);
    FXCM_PREFETCH(r + 32);
  }
  FXCM_INLINE int pp(int pr, uint32_t cx) {
    int s = (stretch(pr) + 2048) * 32;  // 0..131040
    lo = s >> 12;
    int wt = s & 4095;
    idx = (cx & (n - 1)) * 33 + lo;
    armed = true;
    const int a = (uint16_t)(t[idx] + init0[lo]), b = (uint16_t)(t[idx + 1] + init0[lo + 1]);
    return (a * (4096 - wt) + b * wt) >> 16;
  }
  FXCM_INLINE void update(int y, int rate) {
    if (!armed) return;
    armed = false;
    int g = (y << 16) + (y << rate) - y - y;
    const int a = (uint16_t)(t[idx] + init0[lo]), b = (uint16_t)(t[idx + 1] + init0[lo + 1]);
    t[idx] = (uint16_t)(a + ((g - a) >> rate) - init0[lo]);
    t[idx + 1] = (uint16_t)(b + ((g - b) >> rate) - init0[lo + 1]);
  }
};

// ---------------------------------------------------------------------------
// SIMD kernels (exact integer formulas, fixed results across ISAs)
// dot:  sum over pairs ((x0*w0 + x1*w1) >> 8), n multiple of 16
// train: w = sat(w + ((sat(2x)*err >> 16) + 1) >> 1), n multiple of 16
// ---------------------------------------------------------------------------
// Decision: the spec shifts every pair sum by 8 before adding (paq8 SSE2 idiom).  Here the
// dot product is the exact sum of all products (64-bit) shifted by 8 once: fewer
// operations on NEON and AVX2, and still bit-identical across ISAs because it is an exact
// integer result.
FXCM_INLINE int32_t dot16(const int16_t* x, const int16_t* w, int n) {
#ifdef FXCM_EXP_NODOT
  return x[0] * w[0] + n;
#endif
#if FXCM_NEON
  int64x2_t acc0 = vdupq_n_s64(0), acc1 = vdupq_n_s64(0);
  for (int i = 0; i < n; i += 16) {
    int16x8_t a0 = vld1q_s16(x + i), b0 = vld1q_s16(w + i);
    int16x8_t a1 = vld1q_s16(x + i + 8), b1 = vld1q_s16(w + i + 8);
    int32x4_t p = vmull_s16(vget_low_s16(a0), vget_low_s16(b0));
    int32x4_t q = vmull_s16(vget_low_s16(a1), vget_low_s16(b1));
    p = vmlal_high_s16(p, a0, b0);
    q = vmlal_high_s16(q, a1, b1);
    acc0 = vpadalq_s32(acc0, p);
    acc1 = vpadalq_s32(acc1, q);
  }
  int64_t s = vaddvq_s64(vaddq_s64(acc0, acc1));
#elif FXCM_AVX2
  __m256i acc = _mm256_setzero_si256();
  for (int i = 0; i < n; i += 16) {
    __m256i p = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i*)(x + i)),
                                  _mm256_loadu_si256((const __m256i*)(w + i)));
    acc = _mm256_add_epi64(acc, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(p)));
    acc = _mm256_add_epi64(acc, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(p, 1)));
  }
  __m128i r = _mm_add_epi64(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
  int64_t s = _mm_cvtsi128_si64(r) + _mm_extract_epi64(r, 1);
#else
  int64_t s = 0;
  for (int i = 0; i < n; i++) s += (int32_t)x[i] * w[i];
#endif
  s >>= 8;
  if (s > 0x7fffffff) s = 0x7fffffff;
  if (s < -0x7fffffff) s = -0x7fffffff;
  return (int32_t)s;
}

FXCM_INLINE int32_t clampDot(int64_t s) {
  s >>= 8;
  if (s > 0x7fffffff) s = 0x7fffffff;
  if (s < -0x7fffffff) s = -0x7fffffff;
  return (int32_t)s;
}


FXCM_INLINE int16_t sat16(int v) { return (int16_t)(v > 32767 ? 32767 : (v < -32768 ? -32768 : v)); }

// Training (decision: replaces the spec's w += ((sat(2x)*err >> 16) + 1) >> 1):
//   w = sat16(w + ((2*x*e + 2^15) >> 16)),  e = err >> 1
// i.e. one rounding doubling multiply-high (NEON vqrdmulh, AVX2 mulhrs), the same value as
// the spec formula up to err's lowest bit.  |x| <= 2047 so no lane saturates in the multiply.
FXCM_INLINE int trainDelta(int x, int e) { return (2 * x * e + 32768) >> 16; }

FXCM_INLINE void train16(const int16_t* x, int16_t* w, int n, int err) {
#ifdef FXCM_EXP_NOTRAIN
  return;
#endif
  const int e = err >> 1;
#if FXCM_NEON
  int16x8_t ev = vdupq_n_s16((int16_t)e);
  for (int i = 0; i < n; i += 8)
    vst1q_s16(w + i, vqaddq_s16(vld1q_s16(w + i), vqrdmulhq_s16(vld1q_s16(x + i), ev)));
#elif FXCM_AVX2
  __m256i ev = _mm256_set1_epi16((int16_t)e);
  for (int i = 0; i < n; i += 16) {
    __m256i* wp = (__m256i*)(w + i);
    __m256i t = _mm256_mulhrs_epi16(_mm256_loadu_si256((const __m256i*)(x + i)), ev);
    _mm256_storeu_si256(wp, _mm256_adds_epi16(_mm256_loadu_si256(wp), t));
  }
#else
  for (int i = 0; i < n; i++) w[i] = sat16(w[i] + trainDelta(x[i], e));
#endif
}

// Fused kernels over a list of 16-input blocks that are not all zero (zero blocks
// contribute nothing to a dot product and leave the weights unchanged: exact).
// Four dot products: int32 lanes take at most 32 products (|x|<=2047, |w|<=32768 keeps
// the lane below 2^31) before they are widened, so the sums are exact.
FXCM_INLINE void dot16x4b(const int16_t* x, const int16_t* const* w, const uint8_t* blk, int nb, int32_t* out) {
#ifdef FXCM_EXP_NODOT
  out[0] = out[1] = out[2] = out[3] = x[0] + nb + w[0][0]; return;
#endif
#if FXCM_NEON
  // two independent int32 accumulators per row (short dependency chains); each lane takes
  // 2 products per block, widened every 16 blocks (32 products)
  int64x2_t A[4];
  int32x4_t p[4], q[4];
  for (int r = 0; r < 4; r++) { A[r] = vdupq_n_s64(0); p[r] = q[r] = vdupq_n_s32(0); }
  int c = 0;
  for (int k = 0; k < nb; k++) {
    const int i = blk[k] * 16;
    const int16x8_t x0 = vld1q_s16(x + i), x1 = vld1q_s16(x + i + 8);
    const int16x4_t x0l = vget_low_s16(x0), x1l = vget_low_s16(x1);
    for (int r = 0; r < 4; r++) {
      const int16x8_t b0 = vld1q_s16(w[r] + i), b1 = vld1q_s16(w[r] + i + 8);
      p[r] = vmlal_s16(p[r], x0l, vget_low_s16(b0));
      q[r] = vmlal_high_s16(q[r], x0, b0);
      p[r] = vmlal_s16(p[r], x1l, vget_low_s16(b1));
      q[r] = vmlal_high_s16(q[r], x1, b1);
    }
    if (++c == 16) {
      for (int r = 0; r < 4; r++) {
        A[r] = vpadalq_s32(vpadalq_s32(A[r], p[r]), q[r]);
        p[r] = q[r] = vdupq_n_s32(0);
      }
      c = 0;
    }
  }
  for (int r = 0; r < 4; r++) out[r] = clampDot(vaddvq_s64(vpadalq_s32(vpadalq_s32(A[r], p[r]), q[r])));
#elif FXCM_AVX2
  // Chunked by 16 blocks (eliminates per-iter widen branch and duplicate epilogue).
  const int16_t *w0 = w[0], *w1 = w[1], *w2 = w[2], *w3 = w[3];
  __m256i A0 = _mm256_setzero_si256(), A1 = A0, A2 = A0, A3 = A0;
  for (int k0 = 0; k0 < nb; k0 += 16) {
    const int k1 = k0 + 16 < nb ? k0 + 16 : nb;
    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
    for (int k = k0; k < k1; k++) {
      const int i = blk[k] * 16;
      const __m256i xv = _mm256_loadu_si256((const __m256i*)(x + i));
      a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(xv, _mm256_loadu_si256((const __m256i*)(w0 + i))));
      a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(xv, _mm256_loadu_si256((const __m256i*)(w1 + i))));
      a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(xv, _mm256_loadu_si256((const __m256i*)(w2 + i))));
      a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(xv, _mm256_loadu_si256((const __m256i*)(w3 + i))));
    }
#define FXCM_W(A, a)                                                                   \
    A = _mm256_add_epi64(A, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(a)));        \
    A = _mm256_add_epi64(A, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(a, 1)));
    FXCM_W(A0, a0) FXCM_W(A1, a1) FXCM_W(A2, a2) FXCM_W(A3, a3)
#undef FXCM_W
  }
#define FXCM_H(A) ([&]() { __m128i q = _mm_add_epi64(_mm256_castsi256_si128(A), _mm256_extracti128_si256(A, 1)); \
                           return _mm_cvtsi128_si64(q) + _mm_extract_epi64(q, 1); }())
  out[0] = clampDot(FXCM_H(A0));
  out[1] = clampDot(FXCM_H(A1));
  out[2] = clampDot(FXCM_H(A2));
  out[3] = clampDot(FXCM_H(A3));
#undef FXCM_H
#else
  for (int r = 0; r < 4; r++) {
    int64_t sum = 0;
    for (int k = 0; k < nb; k++)
      for (int j = blk[k] * 16; j < blk[k] * 16 + 16; j++) sum += (int32_t)x[j] * w[r][j];
    out[r] = clampDot(sum);
  }
#endif
}

// Train up to four rows (nr) over the same inputs; err[] are the raw mixer errors.
FXCM_INLINE void train16x4b(const int16_t* x, int16_t* const* w, const int* err, int nr, const uint8_t* blk, int nb) {
#ifdef FXCM_EXP_NOTRAIN
  return;
#endif
#if FXCM_NEON
  int16x8_t e[4];
  for (int r = 0; r < 4; r++) e[r] = vdupq_n_s16((int16_t)(r < nr ? err[r] >> 1 : 0));
  for (int k = 0; k < nb; k++) {
    const int i = blk[k] * 16;
    const int16x8_t x0 = vld1q_s16(x + i), x1 = vld1q_s16(x + i + 8);
    for (int r = 0; r < nr; r++) {
      int16_t* wp = w[r] + i;
      vst1q_s16(wp, vqaddq_s16(vld1q_s16(wp), vqrdmulhq_s16(x0, e[r])));
      vst1q_s16(wp + 8, vqaddq_s16(vld1q_s16(wp + 8), vqrdmulhq_s16(x1, e[r])));
    }
  }
#elif FXCM_AVX2
  __m256i e[4];
  for (int r = 0; r < 4; r++) e[r] = _mm256_set1_epi16((int16_t)(r < nr ? err[r] >> 1 : 0));
  for (int k = 0; k < nb; k++) {
    const int i = blk[k] * 16;
    const __m256i xv = _mm256_loadu_si256((const __m256i*)(x + i));
    for (int r = 0; r < nr; r++) {
      __m256i* wp = (__m256i*)(w[r] + i);
      _mm256_storeu_si256(wp, _mm256_adds_epi16(_mm256_loadu_si256(wp), _mm256_mulhrs_epi16(xv, e[r])));
    }
  }
#else
  for (int r = 0; r < nr; r++) {
    const int ev = err[r] >> 1;
    for (int k = 0; k < nb; k++)
      for (int j = blk[k] * 16; j < blk[k] * 16 + 16; j++) w[r][j] = sat16(w[r][j] + trainDelta(x[j], ev));
  }
#endif
}

// indices of the 16-input blocks of x[0..n) that contain a nonzero value
FXCM_INLINE int nonzeroBlocks(const int16_t* x, int n, uint8_t* blk) {
  int nb = 0;
  for (int i = 0; i < n; i += 16) {
#if FXCM_NEON
    int16x8_t o = vorrq_s16(vld1q_s16(x + i), vld1q_s16(x + i + 8));
    const bool nz = vmaxvq_u16(vreinterpretq_u16_s16(o)) != 0;
#elif FXCM_AVX2
    __m256i v = _mm256_loadu_si256((const __m256i*)(x + i));
    const bool nz = !_mm256_testz_si256(v, v);
#else
    bool nz = false;
    for (int j = 0; j < 16; j++) nz |= x[i + j] != 0;
#endif
    blk[nb] = (uint8_t)(i >> 4);
    nb += nz ? 1 : 0;
  }
  return nb;
}

// ---------------------------------------------------------------------------
// Mixer1: N 16-bit inputs, M lazily initialised weight sets (init 129).
// ---------------------------------------------------------------------------
struct Mixer1 {
  // Weight sets are allocated on first selection from an arena of 256-row chunks, so only
  // touched sets cost memory; rowIdx maps a set to 1 + its row number (0 = not yet used).
  int n = 0;           // padded input count (multiple of 16)
  uint32_t nsets = 0;
  uint32_t* rowIdx = nullptr;
  size_t rowIdxBytes = 0;
  int16_t** chunks = nullptr;
  uint32_t nchunks = 0, capChunks = 0, rows = 0;
  int shift1 = 0, elim = 0, uperr = 0;
  int foldBits = 0;    // >0: selector hashed into 2^foldBits sets (size hint)
  const int16_t* x = nullptr;
  int16_t* wsel = nullptr;
  int prSq = 2048, prSt = 0;
  bool armed = false;
  static constexpr int CHUNK = 256;
  // cold (fxcm_init.cpp)
  void init(int ninputs, uint32_t sets, int sh, int el, int gain, const int16_t* inputs);
  void release();
  size_t usedBytes() const { return (size_t)nchunks * CHUNK * n * 2 + rowIdxBytes; }
  FXCM_INLINE int16_t* row(uint32_t r) const { return chunks[r / CHUNK] + (size_t)(r % CHUNK) * n; }
  FXCM_NOINLINE int16_t* newRow(uint32_t s) {
    if (rows == nchunks * CHUNK) {
      if (nchunks == capChunks) {
        capChunks = capChunks ? capChunks * 2 : 8;
        chunks = (int16_t**)std::realloc(chunks, sizeof(int16_t*) * capChunks);
      }
      chunks[nchunks++] = (int16_t*)std::malloc(sizeof(int16_t) * (size_t)CHUNK * n);
    }
    int16_t* w = row(rows);
    for (int i = 0; i < n; i++) w[i] = (int16_t)K.mxInit;
    rowIdx[s] = ++rows;
    return w;
  }
  FXCM_INLINE uint32_t fold(uint32_t s) const {
    if (foldBits) return (s * 2654435761u) >> (32 - foldBits);
    return s >= nsets ? s % nsets : s;
  }
  void setCap(uint32_t cap);  // call right after init (cold)
  FXCM_INLINE void select(uint32_t s) {
    s = fold(s);
    uint32_t r = rowIdx[s];
    wsel = r ? row(r - 1) : newRow(s);
  }
  FXCM_INLINE void prefetchWsel() const {  // w337: the selected row
    const char* p = (const char*)wsel;
    for (int i = 0; i < n * 2; i += 64) FXCM_PREFETCH(p + i);
  }
  FXCM_INLINE void prefetchSel(uint32_t s) const {
    s = fold(s);
    uint32_t r = rowIdx[s];
    if (!r) return;
    const char* p = (const char*)row(r - 1);
    for (int i = 0; i < n * 2; i += 64) FXCM_PREFETCH(p + i);
  }
  // returns clamped stretch output (p1())
  FXCM_INLINE int p1() { return finish(dot16(x, wsel, n)); }  // small mixers only
  FXCM_INLINE int finish(int32_t dp) {
    int v = (int)(((int64_t)dp * shift1) >> 11);
    v = clp(v);
    prSt = v;
    prSq = squash(v);
    armed = true;
    return v;
  }
  FXCM_INLINE int error(int y) const {
    int err = ((4096 * y - prSq) * uperr) / 4;
    if (err > 32767) err = 32767;
    if (err < -32768) err = -32768;
    return err;
  }
  FXCM_INLINE void update(int y) {
    if (!armed) return;
    armed = false;
    int err = error(y);
    if (err <= elim && err >= -elim) return;
    train16(x, wsel, n, err);
  }
};

}  // namespace fxcm
