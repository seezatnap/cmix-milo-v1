// tf_engine.cpp -- the transformer inference engine (SPEC chapter 10), clean-room.
//
// This file is the normative definition of the forward pass; train/tf_reference.py mirrors
// it operation by operation.  Conventions (see also tf_simd.h / tf_math.h):
//   rmsnorm(x, n, eps):  ss = vdot(x,x,n); r = sqrt(ss / n + eps); y_i = x_i / r
//                        (eps = FLT_EPSILON unless stated)
//   invrms(x):           1 / sqrt(vdot(x,x,D) / D + 1e-6)   (attention residual logits)
//   quantize(x, s):      rint_half_even(clamp(x / s, -128, 127)) as int8
//   matrix site:         y_r = float(exact int dot) * fold_r,  fold_r = act_scale * row_scale
//                        (both decoded from bfloat16, multiplied in float at load)
//   "a + b*c" written below is two roundings unless it says fma.
// The geometry comes from the container (Geometry); D = width, KH = kda_heads*64,
// QH = heads*64, M = mlp width, W = window.
//
// Decisions where SPEC ch.10 is silent, ambiguous or where a faster equivalent exists are
// marked "DECISION".
#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

#if defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(TF_PROFILE)
#include <chrono>
#endif

#include "tf.h"
#include "tf_internal.h"
#include "tf_math.h"
#include "tf_simd.h"

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

namespace tf {

using namespace simd;

// w342: the window layers' output projection (their write to the residual stream) is scaled by
// TF_WIN_O_MILLI / 1000 at load time (1000 = the trained scale).  0.95 measured on 74cbd711:
// T2o -527 / -507 B, T2t -1,214 B, L1t -0.063 % (late half -0.062 %), nearly all of it before
// the BITLSTM head; 0.925 is better on L1t but worse on T2o.  The KDA forget-gate / key scales of
// the same note were a loss on T2o and are not included.
#ifndef TF_WIN_O_MILLI
#define TF_WIN_O_MILLI 950
#endif

// w366: decayed KDA recurrent state carry across same-group clustered pages in begin_article()
// (per research/kda-clustered-state-carry.md).  Scales all 12 KDA layers' S matrices by
// TF_KDA_CARRY_MILLI / 1000 when keep is true, while still zeroing all causal conv rings.
// 0 = off (byte-identical to main 447ffe9b).
#ifndef TF_KDA_CARRY_MILLI
#define TF_KDA_CARRY_MILLI 250
#endif

// w351: int16 hashed conjunction fast-weight bank reusing gx[192] (slots=524288, tag=0).
#ifndef TF_FWC
#define TF_FWC 1
#endif

#if defined(TF_PROFILE)
// Build with -DTF_PROFILE to get a per-section time breakdown (printed at engine destruction).
namespace prof {
enum { EMBED, DM, KPROJ, KCONV, KSWEEP, KOUT, WPROJ, WSCORE, WEXP, WVAL, MUP, MEPI, MDOWN, HEAD, MCOLS, WMM, NSEC };
static const char* names[NSEC] = {"embed",     "depth-mix", "kda-proj",   "kda-conv/gates", "kda-sweep",
                                  "kda-outnorm", "win-proj", "win-scores", "win-exp",        "win-values",
                                  "mlp-up",    "mlp-epi",   "mlp-down",   "head", "(mlp-cols)", "(win-matmul)"};
static double acc[NSEC];
static double cnt_slots, cnt_live, cnt_mlp, cnt_nnz, cnt_hlive[8][4], cnt_hslots[8];
struct T {
  int s;
  std::chrono::steady_clock::time_point t0;
  explicit T(int s_) : s(s_), t0(std::chrono::steady_clock::now()) {}
  ~T() { acc[s] += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(); }
};
}  // namespace prof
#define TF_PROF(sec) prof::T tf_prof_##sec(prof::sec)
#else
#define TF_PROF(sec)
#endif

namespace {

constexpr float kEps = FLT_EPSILON;  // 1.1920928955078125e-07
constexpr float kLogitCap = 15.0f;
constexpr float kPriorBias = 0.5413248546129181f;  // softplus^-1(1)
// DECISION (w201): step factor 0.6 and leak 1e-6 (w049 had 0.35 / 3e-6, tuned on samples in our old order;
// SPEC and the original: 1 / 0).  On three 30 MB shards of the original's article order (w175, transformer on,
// main b68417a with the topic marks off): 0.6 / 1e-6 -965 / -812 / -815 B (late half -456 / -479 / -530),
// 1 / 1e-6 -507 / -238 / -143, 1 / 2e-6 -649 / -212 / -134, 1 / 0 +4.0..+4.9 KB a shard (work/w201/NOTES.md).
constexpr double kFwLr = 0.6;      // fast-weight step size factor (w201; SPEC: 1)
constexpr double kFwLeak = 1e-6;   // fast-weight shrink per update (w201; SPEC: 0)
// DECISION (w218, updating w085): the fast-weight head gives the PPMd prior logits 0.5 x the weight its
// own vector asks for (SPEC: x1; w085 lowered to 0.2 on cold S15 -0.205 %, shrinking to -0.113 % on T1t).
// On the true warm 57M full-enwik9 prefix (scale=0, native w175 order + w180 index, pre-w201 lr=0.35/3e-6),
// 0.5 beats 0.2 monotonically from 15M to 57M: -2,991 B (-0.031 %) over 0..57M (-64 B front, -90 B redir,
// -2,837 B normal), accelerating to -1,379 B (-0.0507 %, -91.9 B/MB) on warm 42..57M (~-37..-44 KB on
// enwik9; cfw -183.5 KB, c16 -1,206 B, cbl -7,843 B; 0 B RSS/code delta).  On cold 30 MB new-order shards
// (scale=4.85) 0.5 loses +278 B mean on lr=0.35/3e-6 (+251 B on w201 lr=0.6/1e-6 on t04, 106 B more
// favorable than lr=0.35/3e-6): work/w218/NOTES.md.
constexpr double kFwPriorWeight = 0.5;
#if TF_FWC
constexpr int kFwcSlots = 524288;
constexpr int kFwcTag = 0;
constexpr int kFwcMaxF = 10;
constexpr double kFwcLr = 0.0012;
constexpr double kFwcLeak = 3e-06;
constexpr double kFwcVDecay = 0.9999;
constexpr float kFwcQ = 32768.0f;
constexpr float kFwcInvQ = 1.0f / 32768.0f;

__attribute__((noinline)) uint64_t fwc_h(uint64_t a, uint64_t b) {
  uint64_t h = (a ^ 0x9e3779b97f4a7c15ULL) * 0xbf58476d1ce4e5b9ULL;
  h = ((h ^ (h >> 30)) ^ b) * 0x94d049bb133111ebULL;
  return h ^ (h >> 31);
}
inline void store_i16x8(int16_t* p, I8 x) {
#if defined(TF_AVX2)
  __m128i lo = _mm256_castsi256_si128(x.v), hi = _mm256_extracti128_si256(x.v, 1);
  _mm_storeu_si128((__m128i*)p, _mm_packs_epi32(lo, hi));
#elif defined(TF_NEON)
  vst1q_s16(p, vcombine_s16(vqmovn_s32(x.a), vqmovn_s32(x.b)));
#else
  for (int i = 0; i < 8; i++) p[i] = (int16_t)x.v[i];
#endif
}
#endif
// w401: drop mlp.down dynamic u8 codes <= W401_MLP_DZ (0 = keep all >= 1, 1 = drop u8==1).
#ifndef W401_MLP_DZ
#define W401_MLP_DZ 0
#endif

constexpr float kWeightOne = 8191.0f;              // 13-bit attention weights
// w401: degree-3 Chebyshev approximation of 2^f on [0, 1) (max rel err 9.97e-5), deterministic across AVX2/NEON/scalar.
inline F8 exp8_win_fast(F8 x) {
  constexpr float kSF = kWeightOne / 8192.0f;
  F8 xc = vmax(x, splat(-15.0f));
  F8 fx = vfloor(xc);
  F8 f = xc - fx;
  F8 y = fma(splat(0.078967257f * kSF), f, splat(0.224693156f * kSF));
  y = fma(y, f, splat(0.696324771f * kSF));
  y = fma(y, f, splat(0.999900288f * kSF));
  I8 n = to_int_exact(fx);
  return y * bits_to_float(ishl23(iadd(n, 140)));
}
inline F8 exp8_fast(F8 x) {
  F8 xc = vmin(vmax(x * splat(1.44269504088896341f), splat(-126.0f)), splat(126.0f));
  F8 fx = vfloor(xc);
  F8 f = xc - fx;
  F8 y = fma(splat(0.078967257f), f, splat(0.224693156f));
  y = fma(y, f, splat(0.696324771f));
  y = fma(y, f, splat(0.999900288f));
  I8 n = to_int_exact(fx);
  return y * bits_to_float(ishl23(iadd(n, 127)));
}
inline F8 silu8_fast(F8 z) { return z / (splat(1.0f) + exp8_fast(neg(z))); }
inline F8 sigmoid8_fast(F8 x) {
  F8 e = exp8_fast(neg(vabs(x)));
  return select(ge(x, zero()), splat(1.0f), e) / (splat(1.0f) + e);
}
inline F8 tanh8_fast(F8 x) {
  F8 a = vabs(x);
  F8 e = exp8_fast(a + a);
  return copysign_from(splat(1.0f) - splat(2.0f) / (e + splat(1.0f)), x);
}
inline F8 softplus8_fast(F8 x) {
  F8 e = exp8_fast(x);
  F8 sp = select(lt(x, splat(-8.0f)), e, fm::log8(splat(1.0f) + e));
  return select(gt(x, splat(20.0f)), x, sp);
}
#if !W356_HP_ACT
// DECISION: the MLP-down kernel switches from the sparse column kernel to the dense row kernel
// above this fraction (in 1/1024) of non-zero codes.  Both are exact: a pure speed knob.
#if defined(TF_AVX2)
constexpr int kDenseDownPer1024 = 700;
#else
constexpr int kDenseDownPer1024 = 580;
#endif
#endif

// ----------------------------------------------------------------------------- helpers
void rmsnorm(const float* x, int n, float eps, float* y) {
  float ss = vdot(x, x, n);
  F8 inv = splat(1.0f / std::sqrt(ss / (float)n + eps));
  for (int i = 0; i < n; i += 8) store(y + i, load(x + i) * inv);
}
float invrms(const float* x, int n) {
  float ss = vdot(x, x, n);
  return 1.0f / std::sqrt(ss / (float)n + 1e-6f);
}
// int8 quantisation; n % 32 == 0.  Defined as rint(clamp(x / s, -128, 127)) with a true
// division.  Exact faster equivalent: t = x * RN(1/s) differs from RN(x/s) by at most
// ~1.8e-7 |x/s|, so rint(clamp(t)) equals rint(clamp(RN(x/s))) unless t lies within that
// margin of a half-integer; vectors with such a lane (about 1 in 10^3) take the division.
inline I8 q8div(F8 v, F8 sv, F8 lo, F8 hi) { return to_int_rne(vmin(vmax(v / sv, lo), hi)); }
#if !W356_HP_ACT
#if defined(TF_AVX2)
inline bool fast_scale(float s) { return s > 1e-20f && s < 1e20f; }  // 1/s and v*(1/s) stay finite
#else
inline bool fast_scale(float) { return false; }
#endif
inline I8 q8(F8 v, F8 sv, F8 inv, F8 lo, F8 hi, bool fast) {
  if (!fast) return q8div(v, sv, lo, hi);
  F8 c = vmin(vmax(v * inv, lo), hi);
  I8 k = to_int_rne(c);
  F8 dist = vabs(c - to_float(k));  // <= 0.5
  F8 margin = splat(0.5f) - (vabs(c) * splat(4e-7f) + splat(1e-6f));
  if (any(gt(dist, margin))) return q8div(v, sv, lo, hi);
  return k;
}
#endif
__attribute__((noinline)) void quantize(const float* x, int n, float s, int8_t* q) {
  F8 sv = splat(s), inv = splat(1.0f / s), lo = splat(-128.0f), hi = splat(127.0f);
  if (s > 1e-20f && s < 1e20f) {
    auto qf = [&](int off) { return to_int_rne(vmin(vmax(load(x + off) * inv, lo), hi)); };
    for (int i = 0; i < n; i += 32) store_i8x32(q + i, qf(i), qf(i + 8), qf(i + 16), qf(i + 24));
    return;
  }
  for (int i = 0; i < n; i += 32)
    store_i8x32(q + i, q8div(load(x + i), sv, lo, hi), q8div(load(x + i + 8), sv, lo, hi),
                q8div(load(x + i + 16), sv, lo, hi), q8div(load(x + i + 24), sv, lo, hi));
}
// y = float(dot) * fold
void epi_store(const int32_t* d, const float* fold, int n, float* y) {
  for (int i = 0; i < n; i += 8) store(y + i, to_float(load_int(d + i)) * load(fold + i));
}
// gate epilogue: quantize(float(dot) * fold, s_next)
__attribute__((noinline)) void epi_gate(const int32_t* d, const float* fold, int n, float s, int8_t* q) {
  F8 sv = splat(s), inv = splat(1.0f / s), lo = splat(-128.0f), hi = splat(127.0f);
  if (s > 1e-20f && s < 1e20f) {
    auto g = [&](int i) { return to_int_rne(vmin(vmax((to_float(load_int(d + i)) * load(fold + i)) * inv, lo), hi)); };
    for (int i = 0; i < n; i += 32) store_i8x32(q + i, g(i), g(i + 8), g(i + 16), g(i + 24));
    return;
  }
  auto g = [&](int i) { return q8div(to_float(load_int(d + i)) * load(fold + i), sv, lo, hi); };
  for (int i = 0; i < n; i += 32) store_i8x32(q + i, g(i), g(i + 8), g(i + 16), g(i + 24));
}
#if W356_HP_ACT
#if defined(TF_AVX2)
static inline int rne_scalar(float x) { return _mm_cvtss_si32(_mm_set_ss(x)); }
#endif
// w356: per-row dynamic u8 (0..255) MLP epilogue: h = max(v, 0)^2, s_row = max(max(h)/255, 1e-30),
// code = rint(min(h / s_row, 255)), plus ascending non-zero list.
// Pass 1 finds max(v) (monotonic -> max(v^2) == max(v)^2 bit-identically) without squaring;
// Pass 2 scans for v >= sqrt(0.499*s) (skipping the ~85% guaranteed-zero entries).
__attribute__((noinline)) int epi_mlp_dyn(const int32_t* d, const float* fold, int n, float* hbuf, uint8_t* code,
                                          uint16_t* nz, float* out_s, bool fill_zeros) {
  const F8 z = zero();
  F8 mx0 = z, mx1 = z;
  for (int i = 0; i < n; i += 16) {
    F8 v0 = to_float(load_int(d + i)) * load(fold + i);
    F8 v1 = to_float(load_int(d + i + 8)) * load(fold + i + 8);
    store(hbuf + i, v0);
    store(hbuf + i + 8, v1);
    mx0 = vmax(mx0, v0);
    mx1 = vmax(mx1, v1);
  }
  alignas(32) float mt[8];
  store(mt, vmax(mx0, mx1));
  float vmax_f = mt[0];
  for (int i = 1; i < 8; i++) vmax_f = mt[i] > vmax_f ? mt[i] : vmax_f;
  if (vmax_f <= 0.0f) {
    *out_s = 1.0f;
    if (fill_zeros) std::memset(code, 0, (size_t)n);
    return 0;
  }
  float hmax = vmax_f * vmax_f;
  if (hmax <= 0.0f) {
    *out_s = 1.0f;
    if (fill_zeros) std::memset(code, 0, (size_t)n);
    return 0;
  }
  float s = hmax / 255.0f;
  if (s < 1e-30f) s = 1e-30f;
  *out_s = s;
  const float inv_s = 1.0f / s;
  const bool fast_ok = (s > 1e-20f && s < 1e20f);
#if defined(TF_AVX2)
  if (fast_ok) {
    if (__builtin_expect(fill_zeros, 0)) std::memset(code, 0, (size_t)n);
    const __m256 vthr = _mm256_set1_ps(std::sqrt(((float)W401_MLP_DZ + 0.499f) * s));
    int cnt = 0;
    for (int i = 0; i < n; i += 32) {
      uint32_t m = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(hbuf + i), vthr, _CMP_GE_OQ)) |
                   ((uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(hbuf + i + 8), vthr, _CMP_GE_OQ)) << 8) |
                   ((uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(hbuf + i + 16), vthr, _CMP_GE_OQ)) << 16) |
                   ((uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(hbuf + i + 24), vthr, _CMP_GE_OQ)) << 24);
      while (m) {
        int idx = i + __builtin_ctz(m);
        m &= m - 1;
        float vv = hbuf[idx];
        float c = (vv * vv) * inv_s;
        if (c > 255.0f) c = 255.0f;
        int k = rne_scalar(c);
        code[idx] = (uint8_t)(k > W401_MLP_DZ ? k : 0);
        nz[cnt] = (uint16_t)idx;
        cnt += (k > W401_MLP_DZ);
      }
    }
    return cnt;
  }
#endif
  const F8 sv = splat(s), inv = splat(inv_s), hi = splat(255.0f);
  auto c = [&](int i) {
    F8 v = vmax(load(hbuf + i), z);
    if (fast_ok) return to_int_rne(vmin((v * v) * inv, hi));
    return q8div(v * v, sv, z, hi);
  };
  for (int i = 0; i < n; i += 32) store_u8x32(code + i, c(i), c(i + 8), c(i + 16), c(i + 24));
#if W401_MLP_DZ > 0
  int cnt = 0;
  for (int i = 0; i < n; i++) {
    if (code[i] > W401_MLP_DZ) nz[cnt++] = (uint16_t)i;
    else code[i] = 0;
  }
  return cnt;
#else
  return kern::nonzero_list(code, n, nz);
#endif
}
#else
// MLP epilogue: code = rint(min(max(v,0)^2 / s_down, 127)), plus ascending non-zero list
__attribute__((noinline)) int epi_mlp(const int32_t* d, const float* fold, int n, float s, uint8_t* code, uint16_t* nz) {
  F8 sv = splat(s), inv = splat(1.0f / s), z = zero(), hi = splat(127.0f), lo = splat(-128.0f);
  bool f = fast_scale(s);
#if defined(TF_AVX2)
  if (f) {
    const __m256i iz = _mm256_setzero_si256();
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const F8 half = splat(0.5f), c4e7 = splat(4e-7f), c1e6 = splat(1e-6f);
    int cnt = 0;
    auto eval8 = [&](int off, __m256& anyb) -> I8 {
      F8 v = vmax(to_float(load_int(d + off)) * load(fold + off), z);
      F8 c = vmin((v * v) * inv, hi);
      I8 k = to_int_rne(c);
      F8 dist = vabs(c - to_float(k));
      F8 margin = half - (c * c4e7 + c1e6);
      anyb = _mm256_or_ps(anyb, gt(dist, margin).m);
      return k;
    };
    auto exact8 = [&](int off) -> I8 {
      F8 v = vmax(to_float(load_int(d + off)) * load(fold + off), z);
      return q8div(v * v, sv, lo, hi);
    };
    for (int i = 0; i < n; i += 32) {
      __m256 anyb = _mm256_setzero_ps();
      I8 k0 = eval8(i, anyb), k1 = eval8(i + 8, anyb), k2 = eval8(i + 16, anyb), k3 = eval8(i + 24, anyb);
      if (__builtin_expect(_mm256_movemask_ps(anyb) != 0, 0)) {
        k0 = exact8(i);
        k1 = exact8(i + 8);
        k2 = exact8(i + 16);
        k3 = exact8(i + 24);
      }
      __m256i x = _mm256_packs_epi16(_mm256_packs_epi32(k0.v, k1.v), _mm256_packs_epi32(k2.v, k3.v));
      x = _mm256_permutevar8x32_epi32(x, perm);
      _mm256_storeu_si256((__m256i*)(code + i), x);
      uint32_t m = ~(uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(x, iz));
      while (m) {
        nz[cnt++] = (uint16_t)(i + __builtin_ctz(m));
        m &= m - 1;
      }
    }
    return cnt;
  }
#endif
  auto c = [&](int i) {
    F8 v = vmax(to_float(load_int(d + i)) * load(fold + i), z);
    return q8(v * v, sv, inv, lo, hi, f);  // = rint(min(v*v / s, 127)) (v*v >= 0)
  };
  for (int i = 0; i < n; i += 32) store_i8x32((int8_t*)code + i, c(i), c(i + 8), c(i + 16), c(i + 24));
  return kern::nonzero_list(code, n, nz);
}
#endif

// Deterministic double-precision sine/cosine (no libm: identical on every machine; reproduced
// exactly by the numpy reference).  Accurate to ~1e-16 for |x| < 1e6.
void dsincos(double x, double* s, double* c) {
  const double P1 = 1.57079632673412561417e+00;  // first 33 bits of pi/2
  const double P2 = 6.07710050650619224932e-11;  // pi/2 - P1
  double k = std::nearbyint(x * 0.63661977236758134308);
  double r = (x - k * P1) - k * P2;
  double r2 = r * r;
  double sp = 1.0 / 1307674368000.0;  // 1/15!
  sp = sp * -r2 + 1.0 / 6227020800.0;
  sp = sp * -r2 + 1.0 / 39916800.0;
  sp = sp * -r2 + 1.0 / 362880.0;
  sp = sp * -r2 + 1.0 / 5040.0;
  sp = sp * -r2 + 1.0 / 120.0;
  sp = sp * -r2 + 1.0 / 6.0;
  double sn = r - (r * r2) * sp;
  double cp = 1.0 / 20922789888000.0;  // 1/16!
  cp = cp * -r2 + 1.0 / 87178291200.0;
  cp = cp * -r2 + 1.0 / 479001600.0;
  cp = cp * -r2 + 1.0 / 3628800.0;
  cp = cp * -r2 + 1.0 / 40320.0;
  cp = cp * -r2 + 1.0 / 720.0;
  cp = cp * -r2 + 1.0 / 24.0;
  cp = cp * -r2 + 0.5;
  double cs = 1.0 - r2 * cp;
  int64_t q = (int64_t)k & 3;
  if (q == 0) { *s = sn; *c = cs; }
  else if (q == 1) { *s = cs; *c = -sn; }
  else if (q == 2) { *s = -sn; *c = -cs; }
  else { *s = -cs; *c = sn; }
}

TF_COLD void* big_alloc(size_t bytes) {
  size_t al = 2u << 20;
  bytes = (bytes + al - 1) / al * al;
  void* p = nullptr;
  if (posix_memalign(&p, al, bytes) != 0) fatal(190, "out of memory");
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  madvise(p, bytes, MADV_HUGEPAGE);
#endif
  std::memset(p, 0, bytes);
  return p;
}

// Guard against a build that contracts a*b+c into an fma in this translation unit.
TF_COLD bool contraction_detected() {
  volatile float va = 1.0f + 0x1p-13f, vc = -(1.0f + 0x1p-12f);
  float a = va, c = vc;
  float r = a * a + c;  // unfused: exactly 0; fused: 2^-26
  return r != 0.0f;
}

}  // namespace

// ============================================================================ model data
struct Site {  // quantised matrix site
  kern::Dense m;
  float* fold = nullptr;
  float act = 1.0f;
};

struct KdaLayer {
  Site q, k, v, fu, fd, gu, gd, o;
  float* convw;  // [3 streams][4 taps][KH], tap 3 = current row
  float* beta;   // [kda_heads][D]
  float* dtb;    // [KH]
  float negrate[16];  // -exp(log_baseline_decay_rate)
  float gain[64];
  int state;     // index of its recurrent state
  int layer;
};
struct WinLayer {
  Site q, k, v, o;
  float qs[4], ks, vs;
  float coef[4];  // (0.125 * qs[h]) * ks
  float c0, c1;
  float* ve;  // [208][64] dequantised value embedding
  int state;
  int layer;
};
struct Layer {
  bool window;
  KdaLayer kda;
  WinLayer win;
  Site up, down;     // down: dense row-major variant
  kern::Cols downc;  // down: column variant (same folds as down)
  float* qmix;
  float* qmlp;
};

// Per-row workspace (the block path keeps up to kMaxQueue of these), carved from one block.
struct Row {
  int token;
  SideChannel sc;
  const float* prior;
  int64_t pos;
  bool read;
  const float *rc = nullptr, *rs = nullptr;  // rotary cos/sin of this row
  float rc_buf[32], rs_buf[32];              // fallback when pos >= kRopeCache
  // attention residual sources
  float* x0;
  float inv0;
  float* blk;  // [nblk][D]
  float binv[64];
  int nb;
  float* part;
  float pinv;
  bool has_part;
  // scratch
  float *xr, *xn;
  int8_t* qa;     // [5][max width]
  int32_t* dots;  // [3][max width]
  float *fq, *fk, *fv, *fg, *og, *o, *f;
  int8_t *ga, *oq;
  float beta[16];
  uint8_t* code;
  uint16_t* nz;
  int nnz;
#if W356_HP_ACT
  float mlp_s;
#endif
};

struct Engine::Impl {
  Geometry g;
  int D, KH, QH, M, W, GW, NL, NKH, NQH, nblk_max, wmax;
  // Cross-page continuation (w185; see begin_article): rows of the previous page kept in the
  // front slots [0, carry) of every window ring; retained = how many are live for this page.
  static constexpr int kCarry = 16;
  int carry = 0, retained = 0, group = -1;
  // ---------------------------------------------------------------- weights
  uint8_t* arena = nullptr;
  size_t arena_size = 0, arena_used = 0;
  std::unique_ptr<Layer[]> layers;
  float* qfinal = nullptr;
  float* emb = nullptr;     // [216][D]
  float* lastf = nullptr;   // [434][16]
  float* matchf = nullptr;  // [225][16]
  Site lproj, mproj;        // side-channel projections (only act/fold used; dots precomputed below)
  // Precomputed integer partial dot products for side-channel embeddings (exact int32; safe for Z31).
  int32_t* lproj0 = nullptr;  // [kNoPred+1][D]
  int32_t* lproj1 = nullptr;  // [kNoPred+1][D]
  int32_t* mproj0 = nullptr;  // [kNoMatch+1][D]
  int32_t* mproj1 = nullptr;  // [kMatchClasses][D]
  static constexpr int kRopeCache = 4096;
  float* rope_c = nullptr;    // [kRopeCache][32]
  float* rope_s = nullptr;    // [kRopeCache][32]
  uint8_t rope_valid[kRopeCache] = {};
#if W356_HP_ACT
  float* prior_f = nullptr;  // [D/64][kVocab][64] strip-transposed dequantised prior embedding
#else
  kern::Cols prior;         // D x 208 columns
  float* prior_fold = nullptr;
  float prior_act = 1.0f;
#endif
  Site unemb;
  uint8_t* unemb_q = nullptr;  // [kVocab][D] int8 (NEON/scalar) or uint8+31 (AVX2) for Z31 unembedding
  float* unemb_f = nullptr;    // [D/64][208][64] strip-transposed float copy for fast-weight gradient
  float* lmh = nullptr;
  float invf[32];
  // ---------------------------------------------------------------- state
  float* kS = nullptr;     // per KDA layer: [heads][64][64] state + [3][4][KH] conv ring
  size_t kstride = 0;      // floats per KDA layer state
  int nkda = 0, nwin = 0;
  int8_t* rings = nullptr;  // per window layer: K then V
  int64_t pos = 0;
  int64_t rope_off = 0;
  // queue of unread rows
  int nq = 0;
  int qtok[kMaxQueue];
  SideChannel qsc[kMaxQueue];
  float qprior[kMaxQueue][kVocab];
  Row rows[kMaxQueue];
  uint8_t* rowmem = nullptr;
  // exports
  float logits[kVocab], fwp[kVocab], freep[kVocab];
  float *hidden = nullptr, *key = nullptr;
#if SEMCACHE_CATKEY
  std::vector<float> layer_key;
#endif
  bool have_read = false;
  // fast weights
  int fwl0 = 0;          // first fast-weight layer
  float* fw = nullptr;   // [kFwBlocks][M][D], column-major (column j of block b contiguous)
  float* mom = nullptr;  // [kFwBlocks][M]
  float mrms[kFwBlocks] = {};
  int64_t fw_count = 0;
  double fw_scale = 1.0;  // the fast weights are fw_scale x the stored columns (leak, w049)
  double mom_scale = 1.0; // lazy 0.999^t decay scale for mom (w401)
  double fw_lr_mul = 1.0, fw_leak_mul = 1.0;
  float* fw_saved = nullptr;
  double fw_saved_scale = 1.0;
  int64_t fw_saved_count = 0;
  bool fw_in_census = false;
  int nsel[kFwBlocks];
  uint16_t sel[kFwBlocks][kFwTopK];
  float selh[kFwBlocks][kFwTopK];
#if TF_FWC
  int fw_top1[kFwBlocks];
  int16_t* fwc = nullptr;     // [kFwcSlots][D]
  float* fwc_v = nullptr;     // [kFwcSlots]
  uint32_t* fwc_kt = nullptr; // [kFwcSlots] when kFwcTag > 0
  double fwc_scale = 1.0;
  double fwc_vscale = 1.0;
  uint16_t tok_hist[7] = {kNoPred, kNoPred, kNoPred, kNoPred, kNoPred, kNoPred, kNoPred};
  int fwc_nf = 0;
  uint32_t fwc_slot[kFwcMaxF];
  uint32_t fwc_ktag[kFwcMaxF];
  float fwc_sgn[kFwcMaxF];
#endif
  float cap2[kVocab];
  float* xn2 = nullptr;
  float invr2 = 0;
  // scratch
  int32_t* sc_int = nullptr;  // [heads][W]
  uint16_t* aw = nullptr;
  void* ring_scratch = nullptr;
  Trace* trace = nullptr;
  explicit Impl(const Container& c);
  ~Impl();
  uint8_t* carve(size_t bytes) {
    size_t off = (arena_used + 63) & ~(size_t)63;
    if (off + bytes > arena_size) fatal(190, "arena overflow");
    arena_used = off + bytes;
    return arena + off;
  }
  float* carvef(size_t n) { return (float*)carve(sizeof(float) * n); }
  void load_site(const Container& c, const char* n, Site* s, int pad_cols = 0);
  void load_fold(const Container& c, const char* n, Site* s);
  void load_cols(const Container& c, const char* n, kern::Cols* m, float** fold, float* act);
  float* dequant(const Container& c, const char* n, int R, int C);
  char nm_[192];  // name scratch of the loader
  const char* ln(int l, const char* suf, int i = -1, const char* tail = "");

  // forward
  void embed(Row& r);
  void dm_read(Row& r, const float* q, float* out) const;
  void dm_fold(Row& r);
  void dm_freeze(Row& r);
  void run_block(Row** rs, int B);
  void kda_layer(int l, Row** rs, int B);
  void kda_step(const KdaLayer& K, Row& r);  // convolution, norms, decay, beta
  void kda_sweep(const KdaLayer& K, Row** rs, int B);
  void kda_out(const KdaLayer& K, Row& r);
  void win_layer(int l, Row** rs, int B);
  void win_scan(const WinLayer& w, Row& r, const int8_t* q, float* out);
  void mlp(int l, Row** rs, int B);
  void head(Row& r, float* probs);
  void fw_capture(int blk, const Row& r);
  void flush();
  void setup_row(Row& r, int token, const SideChannel& sc, const float* prior, int64_t p, bool read) {
    r.token = token;
    r.sc = sc;
    r.prior = prior;
    r.pos = p;
    r.read = read;
  }
};

static float bf(const Tensor* t, size_t i) { return bf16_to_float(t->bf16()[i]); }

// "blocks.<l>.<suffix>" (l >= 0) or "<suffix><i><tail>" (l < 0), in the loader's name buffer
TF_COLD const char* Engine::Impl::ln(int l, const char* suf, int i, const char* tail) {
  if (l >= 0) std::snprintf(nm_, sizeof nm_, "blocks.%d.%s", l, suf);
  else std::snprintf(nm_, sizeof nm_, "%s%d%s", suf, i, tail);
  return nm_;
}
// tensor "<n><suffix>"
TF_COLD static const Tensor* tens(const Container& c, const char* n, const char* suffix) {
  char b[224];
  std::snprintf(b, sizeof b, "%s%s", n, suffix);
  return c.find(b);
}

TF_COLD float* Engine::Impl::dequant(const Container& c, const char* n, int R, int C) {
  const Tensor* q = tens(c, n, ".weight.q");
  const Tensor* s = tens(c, n, ".weight.scale");
  float* o = carvef((size_t)R * C);
  for (int r = 0; r < R; r++)
    for (int k = 0; k < C; k++) o[(size_t)r * C + k] = (float)q->i8()[(size_t)r * C + k] * bf(s, r);
  return o;
}

TF_COLD void Engine::Impl::load_site(const Container& c, const char* n, Site* s, int pad_cols) {
  const Tensor* q = tens(c, n, ".weight.q");
  const Tensor* sc = tens(c, n, ".weight.scale");
  const Tensor* a = tens(c, n, ".quantize_activation.scale");
  int R = (int)q->shape[0], C = (int)q->shape[1];
  int Cp = pad_cols ? pad_cols : C;
  if (R % 8 != 0 || Cp % 64 != 0) fatal(195, "shape");
  uint8_t* w = carve(kern::dense_bytes(R, Cp));
  if (Cp == C) {
    kern::dense_pack(q->i8(), R, Cp, w);
  } else {  // zero-padded columns (side-channel projections)
    std::vector<int8_t> tmp((size_t)R * Cp, 0);
    for (int r = 0; r < R; r++) std::memcpy(&tmp[(size_t)r * Cp], q->i8() + (size_t)r * C, C);
    kern::dense_pack(tmp.data(), R, Cp, w);
  }
  s->m.w = w;
  s->m.rows = R;
  s->m.cols = Cp;
  s->act = bf(a, 0);
  s->fold = carvef(R);
  for (int r = 0; r < R; r++) s->fold[r] = s->act * bf(sc, r);
}

TF_COLD void Engine::Impl::load_fold(const Container& c, const char* n, Site* s) {
  const Tensor* sc = tens(c, n, ".weight.scale");
  const Tensor* a = tens(c, n, ".quantize_activation.scale");
  int R = (int)sc->shape[0];
  s->act = bf(a, 0);
  s->fold = carvef(R);
  for (int r = 0; r < R; r++) s->fold[r] = s->act * bf(sc, r);
}

TF_COLD void Engine::Impl::load_cols(const Container& c, const char* n, kern::Cols* m, float** fold, float* act) {
  const Tensor* q = tens(c, n, ".weight.q");
  const Tensor* sc = tens(c, n, ".weight.scale");
  const Tensor* a = tens(c, n, ".quantize_activation.scale");
  int R = (int)q->shape[0], C = (int)q->shape[1];
  uint8_t* w = carve(kern::cols_bytes(R, C));
  kern::cols_pack(q->i8(), R, C, w);
  m->w = w;
  m->rows = R;
  m->cols = C;
  *act = bf(a, 0);
  *fold = carvef(R);
  for (int r = 0; r < R; r++) (*fold)[r] = *act * bf(sc, r);
}

TF_COLD Engine::Impl::Impl(const Container& c) {
  if (contraction_detected()) fatal(196, "fp");
  std::string err;
  if (!validate_container(c, &err)) {
    int code = err.rfind("E184", 0) == 0 ? 184 : err.rfind("E185", 0) == 0 ? 185 : 186;
    fatal(code, err.c_str());
  }
  c.geometry(&g, nullptr);
  D = g.width;
  NL = g.layers;
  NKH = g.kda_heads;
  NQH = g.heads;
  KH = NKH * 64;
  QH = NQH * 64;
  M = g.mlp;
  carry = g.window >= 4 * kCarry && g.window % 16 == 0 ? kCarry : 0;
  W = g.window + carry;
  GW = 64;  // low-rank gate width (validated by the inventory)
  nblk_max = NL / 2 + 1;
  wmax = std::max({D, KH, QH, M, kVocab + 8});
  layers.reset(new Layer[NL]);
  for (int l = 0; l < NL; l++) (g.kda[l] ? nkda : nwin)++;
  fwl0 = NL >= kFwBlocks ? NL - kFwBlocks : 0;

  // arena size: every site packed at 4 bits plus folds, MLP down cols, tables in float
  arena_size = 64 << 10;
  for (const Tensor& t : c.tensors) {
    if (t.dtype != DType::I8) continue;
#if W356_HP_ACT
    if (std::strstr(t.name.c_str(), "mlp.down") || std::strstr(t.name.c_str(), "prior_embedding")) continue;
#endif
    arena_size += t.numel() / 2 + 4 * t.shape[0] + 128;
  }
  for (int l = 0; l < NL; l++) arena_size += kern::cols_bytes(D, M) + 4 * (size_t)D + 128;
#if W356_HP_ACT
  arena_size += 4 * (size_t)kVocab * D;
#else
  arena_size += kern::cols_bytes(D, kVocab);
#endif
  arena_size += 4 * ((size_t)kEmbRows * D + 434 * 16 + 225 * 16 + (size_t)nwin * kVocab * 64 + (size_t)kVocab * D);
  arena_size += (size_t)NL * (3 * 4 * KH + NKH * D + KH + 2 * D + 64) * 4 + 3 * (size_t)D * 64 + 8 * (size_t)D;
  arena_size += 4 * (size_t)(2 * (kNoPred + 1) + (kNoMatch + 1) + kMatchClasses) * D + (size_t)kVocab * D + 4 * 2 * (size_t)kRopeCache * 32 + 4096;
  arena = (uint8_t*)big_alloc(arena_size);
  // Arenas in consumption order: prior columns, then per layer mixer sites and MLP, then the
  // unembedding; the rarely/irregularly read tables after that.
#if W356_HP_ACT
  {
    const Tensor* pq = tens(c, "prior_embedding", ".weight.q");
    const Tensor* ps = tens(c, "prior_embedding", ".weight.scale");
    prior_f = carvef((size_t)kVocab * D);
    const int nstrips = D / 64;
    for (int st = 0; st < nstrips; st++)
      for (int k = 0; k < kVocab; k++) {
        float* dst = prior_f + ((size_t)st * kVocab + k) * 64;
        for (int i = 0; i < 64; i++) {
          int r = 64 * st + i;
          dst[i] = (float)pq->i8()[(size_t)r * kVocab + k] * bf(ps, r);
        }
      }
  }
#else
  load_cols(c, "prior_embedding", &prior, &prior_fold, &prior_act);
#endif
  int ik = 0, iw = 0;
  for (int l = 0; l < NL; l++) {
    Layer& L = layers[l];
    L.window = !g.kda[l];
    if (!L.window) {
      KdaLayer& K = L.kda;
      K.state = ik++;
      K.layer = l;
      load_site(c, ln(l, "attention.query_projection"), &K.q);
      load_site(c, ln(l, "attention.key_projection"), &K.k);
      load_site(c, ln(l, "attention.value_projection"), &K.v);
      load_site(c, ln(l, "attention.forget_gate_projection.up"), &K.fu);
      load_site(c, ln(l, "attention.forget_gate_projection.down"), &K.fd);
      load_site(c, ln(l, "attention.output_gate_projection.up"), &K.gu);
      load_site(c, ln(l, "attention.output_gate_projection.down"), &K.gd);
      K.convw = carvef(3 * 4 * (size_t)KH);
      const char* cn[3] = {"attention.query_convolution.weight", "attention.key_convolution.weight", "attention.value_convolution.weight"};
      for (int s = 0; s < 3; s++) {
        const float* w = c.find(ln(l, cn[s]))->f32();
        for (int ch = 0; ch < KH; ch++)
          for (int t = 0; t < 4; t++) K.convw[((size_t)s * 4 + t) * KH + ch] = w[ch * 4 + t];
      }
      K.beta = carvef((size_t)NKH * D);
      std::memcpy(K.beta, c.find(ln(l, "attention.beta_projection.weight"))->f32(), sizeof(float) * NKH * D);
      K.dtb = carvef(KH);
      std::memcpy(K.dtb, c.find(ln(l, "attention.dt_bias"))->f32(), sizeof(float) * KH);
      std::memcpy(K.gain, c.find(ln(l, "attention.output_fused_norm_gate.weight"))->f32(), sizeof K.gain);
      const float* al = c.find(ln(l, "attention.log_baseline_decay_rate"))->f32();
      // DECISION: the engine's own exp (not libm) so the constant is machine independent.
      for (int h = 0; h < NKH; h++) K.negrate[h] = -fm::exp1(al[h]);
      load_site(c, ln(l, "attention.output_projection"), &K.o);
    } else {
      WinLayer& Wl = L.win;
      Wl.state = iw;
      Wl.layer = l;
      load_site(c, ln(l, "attention.query_projection"), &Wl.q);
      load_site(c, ln(l, "attention.key_projection"), &Wl.k);
      load_site(c, ln(l, "attention.value_projection"), &Wl.v);
      const Tensor* qq = c.find(ln(l, "attention.quantize_queries.scale"));
      for (int h = 0; h < NQH; h++) Wl.qs[h] = bf(qq, h);
      Wl.ks = bf(c.find(ln(l, "attention.quantize_keys.scale")), 0);
      Wl.vs = bf(c.find(ln(l, "attention.quantize_values.scale")), 0);
      for (int h = 0; h < NQH; h++) Wl.coef[h] = (0.125f * Wl.qs[h]) * Wl.ks;
      load_site(c, ln(l, "attention.output_projection"), &Wl.o);
#if TF_WIN_O_MILLI != 1000
      for (int i = 0; i < D; i++) Wl.o.fold[i] *= TF_WIN_O_MILLI / 1000.0f;
#endif
      const float* vc = c.find(ln(l, "attention.value_embedding_coefficients.value"))->f32();
      Wl.c0 = vc[0];
      Wl.c1 = vc[1];
      iw++;
    }
    load_site(c, ln(l, "mlp.up"), &L.up);
#if W356_HP_ACT
    {
      float dact;
      float* dfold;
      load_cols(c, ln(l, "mlp.down"), &L.downc, &dfold, &dact);
      const Tensor* dsc = tens(c, ln(l, "mlp.down"), ".weight.scale");
      for (int r = 0; r < D; r++) dfold[r] = bf(dsc, r);  // raw row scale; dynamic act scale applied per row
      L.down.fold = dfold;
      L.down.act = 1.0f;
    }
#else
    load_site(c, ln(l, "mlp.down"), &L.down);
    float dact;
    float* dfold;
    load_cols(c, ln(l, "mlp.down"), &L.downc, &dfold, &dact);  // folds equal L.down's
#endif
    L.qmix = carvef(D);
    L.qmlp = carvef(D);
    std::memcpy(L.qmix, c.find(ln(l, "q_mix.w"))->f32(), sizeof(float) * D);
    std::memcpy(L.qmlp, c.find(ln(l, "q_mlp.w"))->f32(), sizeof(float) * D);
  }
  qfinal = carvef(D);
  std::memcpy(qfinal, c.find(ln(NL - 1, "q_final.w"))->f32(), sizeof(float) * D);
  load_fold(c, "unembedding", &unemb);
  {
    const int8_t* uq = tens(c, "unembedding", ".weight.q")->i8();
    unemb_q = carve((size_t)kVocab * D);
    for (size_t i = 0; i < (size_t)kVocab * D; i++)
#if defined(TF_AVX2)
      unemb_q[i] = (uint8_t)(uq[i] + 31);
#else
      unemb_q[i] = (uint8_t)uq[i];
#endif
  }
  carve(4096);  // slack
  load_fold(c, "embedding.last_projection", &lproj);
  load_fold(c, "embedding.match_projection", &mproj);
  auto deq = [&](const char* n, int R, int C) { return dequant(c, n, R, C); };
  emb = deq("embedding", kEmbRows, D);
  lastf = deq("embedding.last_table", 2 * (kNoPred + 1), 16);
  matchf = deq("embedding.match_table", kNoMatch + 1 + kMatchClasses, 16);
  // Precompute exact int32 partial dots for the two 16-col halves of lproj and mproj (safe for Z31).
  {
    auto precomp = [&](const char* wname, float act, const float* tbl, int nrows, int col_off) TF_COLD -> int32_t* {
      const int8_t* wq = tens(c, wname, ".weight.q")->i8();
      int32_t* dst = (int32_t*)carve(sizeof(int32_t) * (size_t)nrows * D);
      alignas(32) float feat[32] = {};
      alignas(32) int8_t fq[32];
      for (int idx = 0; idx < nrows; idx++) {
        std::memcpy(feat, tbl + (size_t)idx * 16, 64);
        quantize(feat, 32, act, fq);
        int32_t* row = dst + (size_t)idx * D;
        for (int r = 0; r < D; r++) {
          int32_t s = 0;
          const int8_t* wr = wq + (size_t)r * 32 + col_off;
          for (int k = 0; k < 16; k++) s += (int32_t)wr[k] * (int32_t)fq[k];
          row[r] = s;
        }
      }
      return dst;
    };
    lproj0 = precomp("embedding.last_projection", lproj.act, lastf, kNoPred + 1, 0);
    lproj1 = precomp("embedding.last_projection", lproj.act, lastf + (size_t)(kNoPred + 1) * 16, kNoPred + 1, 16);
    mproj0 = precomp("embedding.match_projection", mproj.act, matchf, kNoMatch + 1, 0);
    mproj1 = precomp("embedding.match_projection", mproj.act, matchf + (size_t)(kNoMatch + 1) * 16, kMatchClasses, 16);
  }
  rope_c = carvef((size_t)kRopeCache * 32);
  rope_s = carvef((size_t)kRopeCache * 32);
  iw = 0;
  for (int l = 0; l < NL; l++)
    if (layers[l].window) layers[l].win.ve = deq(ln(-1, "value_embeddings.", iw++, ".inner"), kVocab, 64);
  {
    // Store unemb_f in 64-float strips [strip][k][64] so fw_update streams sequentially with g in registers.
    const Tensor* q = tens(c, "unembedding", ".weight.q");
    const Tensor* s = tens(c, "unembedding", ".weight.scale");
    unemb_f = carvef((size_t)kVocab * D);
    const int nstrips = D / 64;
    for (int st = 0; st < nstrips; st++)
      for (int k = 0; k < kVocab; k++) {
        float sc = bf(s, k);
        const int8_t* qr = q->i8() + (size_t)k * D + 64 * st;
        float* dst = unemb_f + ((size_t)st * kVocab + k) * 64;
        for (int i = 0; i < 64; i++) dst[i] = (float)qr[i] * sc;
      }
  }
  lmh = carvef(D);
  std::memcpy(lmh, c.find("logit_mixing_head.weight")->f32(), sizeof(float) * D);
  std::memcpy(invf, c.find("rope.inv_freq")->f32(), sizeof(float) * 32);
  hidden = carvef(D);
  key = carvef(D);
#if SEMCACHE_CATKEY
  layer_key.assign(D < 192 ? D : 192, 0.0f);
#endif
  xn2 = carvef(D);

  // state
  kstride = (size_t)NKH * 64 * 64 + 3 * 4 * (size_t)KH;
  size_t st_bytes = sizeof(float) * kstride * nkda + 2 * kern::ring_bytes(W) * nwin +
                    sizeof(float) * kFwBlocks * (size_t)M * D + sizeof(float) * kFwBlocks * M + 4096;
  uint8_t* sp = (uint8_t*)big_alloc(st_bytes);
  kS = (float*)sp;
  sp += sizeof(float) * kstride * nkda;
  rings = (int8_t*)sp;
  sp += 2 * kern::ring_bytes(W) * nwin;
  fw = (float*)sp;
  sp += sizeof(float) * kFwBlocks * (size_t)M * D;
  mom = (float*)sp;
  // rows
  size_t row_bytes = 4 * ((size_t)D * (4 + nblk_max) + (size_t)wmax * 7) + 4 * 3 * (size_t)wmax + 6 * (size_t)wmax +
                     2 * GW + 3 * (size_t)M + 32 * 24;
  row_bytes = (row_bytes + 63) & ~(size_t)63;
  rowmem = (uint8_t*)big_alloc(row_bytes * kMaxQueue);
  for (int b = 0; b < kMaxQueue; b++) {
    uint8_t* q = rowmem + row_bytes * b;
    auto take = [&](size_t n) {
      uint8_t* r = q;
      q += (n + 31) & ~(size_t)31;
      return r;
    };
    Row& r = rows[b];
    r.x0 = (float*)take(4 * (size_t)D);
    r.blk = (float*)take(4 * (size_t)D * nblk_max);
    r.part = (float*)take(4 * (size_t)D);
    r.xr = (float*)take(4 * (size_t)D);
    r.xn = (float*)take(4 * (size_t)D);
    r.fq = (float*)take(4 * (size_t)wmax);
    r.fk = (float*)take(4 * (size_t)wmax);
    r.fv = (float*)take(4 * (size_t)wmax);
    r.fg = (float*)take(4 * (size_t)wmax);
    r.og = (float*)take(4 * (size_t)wmax);
    r.o = (float*)take(4 * (size_t)wmax);
    r.f = (float*)take(4 * (size_t)wmax);
    r.dots = (int32_t*)take(4 * 3 * (size_t)wmax);
    r.qa = (int8_t*)take(5 * (size_t)wmax);
    r.ga = (int8_t*)take(2 * GW);
    r.oq = (int8_t*)take(wmax);
    r.code = (uint8_t*)take(M);
    r.nz = (uint16_t*)take(2 * (size_t)M);
    if ((size_t)(q - (rowmem + row_bytes * b)) > row_bytes) fatal(190, "row workspace overflow");
  }
  sc_int = new int32_t[(size_t)NQH * W];
  aw = new uint16_t[(size_t)NQH * W];
  ring_scratch = std::malloc(kern::ring_scratch_bytes(W));
  for (int b = 0; b < kFwBlocks; b++) nsel[b] = 0;
#if TF_FWC
  for (int b = 0; b < kFwBlocks; b++) fw_top1[b] = -1;
  {
    const size_t wbytes = sizeof(int16_t) * (size_t)kFwcSlots * (size_t)D;
    const size_t vbytes = sizeof(float) * (size_t)kFwcSlots;
    const size_t tbytes = kFwcTag ? sizeof(uint32_t) * (size_t)kFwcSlots : 0;
    uint8_t* cp = (uint8_t*)big_alloc(wbytes + vbytes + tbytes);
    fwc = (int16_t*)cp;
    fwc_v = (float*)(cp + wbytes);
    if (kFwcTag) fwc_kt = (uint32_t*)(cp + wbytes + vbytes);
  }
#endif
}

TF_COLD Engine::Impl::~Impl() {
#if defined(TF_PROFILE)
  double tot = 0;
  for (int i = 0; i < prof::NSEC; i++) tot += prof::acc[i];
  for (int i = 0; i < prof::NSEC; i++)
    std::fprintf(stderr, "prof %-15s %10.0f us  %5.1f%%\n", prof::names[i], prof::acc[i], 100 * prof::acc[i] / tot);
  std::fprintf(stderr, "prof attention slots with a non-zero weight: %.3f; MLP codes non-zero: %.3f\n",
               prof::cnt_live / (prof::cnt_slots + 1e-9), prof::cnt_nnz / (prof::cnt_mlp + 1e-9));
  for (int w = 0; w < nwin && w < 8; w++)
    std::fprintf(stderr, "prof window layer %d live fraction per head: %.3f %.3f %.3f\n", w,
                 prof::cnt_hlive[w][0] / (prof::cnt_hslots[w] + 1e-9), prof::cnt_hlive[w][1] / (prof::cnt_hslots[w] + 1e-9),
                 prof::cnt_hlive[w][2] / (prof::cnt_hslots[w] + 1e-9));
#endif
  std::free(arena);
  std::free(kS);
  std::free(rowmem);
  std::free(fw_saved);
#if TF_FWC
  std::free(fwc);
#endif
  delete[] sc_int;
  delete[] aw;
  std::free(ring_scratch);
}

// ============================================================================ embedding
void Engine::Impl::embed(Row& r) {
  TF_PROF(EMBED);
  float* tok = r.f;  // scratch
  // token embedding + precomputed exact int32 side-channel projections (same order: emb + lproj + mproj)
  const float* er = emb + (size_t)r.token * D;
  const int32_t* lp0 = lproj0 + (size_t)r.sc.prev1 * D;
  const int32_t* lp1 = lproj1 + (size_t)r.sc.prev2 * D;
  const int32_t* mp0 = mproj0 + (size_t)r.sc.match_byte * D;
  const int32_t* mp1 = mproj1 + (size_t)r.sc.match_class * D;
  for (int i = 0; i < D; i += 8) {
    I8 dl = iadd(load_int(lp0 + i), load_int(lp1 + i));
    I8 dm = iadd(load_int(mp0 + i), load_int(mp1 + i));
    F8 v = load(er + i) + to_float(dl) * load(lproj.fold + i);
    v = v + to_float(dm) * load(mproj.fold + i);
    store(tok + i, v);
  }
  float* tn = r.xn;
  rmsnorm(tok, D, kEps, tn);
#if W356_HP_ACT
  // w356: exact f32 prior embedding (zero u7 quantization loss on PPMd tail probabilities).
  float* y = r.xr;
  {
    uint8_t pk_idx[kVocab];
    int np = 0;
    for (int k = 0; k < kVocab; k++)
      if (r.prior[k] != 0.0f) pk_idx[np++] = (uint8_t)k;
    const int nstrips = D / 64;
    for (int st = 0; st < nstrips; st++) {
      F8 a0 = zero(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
      const float* base = prior_f + (size_t)st * kVocab * 64;
      for (int j = 0; j < np; j++) {
        int k = pk_idx[j];
        F8 pk = splat(r.prior[k]);
        const float* u = base + (size_t)k * 64;
        a0 = fma(load(u), pk, a0);
        a1 = fma(load(u + 8), pk, a1);
        a2 = fma(load(u + 16), pk, a2);
        a3 = fma(load(u + 24), pk, a3);
        a4 = fma(load(u + 32), pk, a4);
        a5 = fma(load(u + 40), pk, a5);
        a6 = fma(load(u + 48), pk, a6);
        a7 = fma(load(u + 56), pk, a7);
      }
      float* ys = y + 64 * st;
      store(ys, a0);
      store(ys + 8, a1);
      store(ys + 16, a2);
      store(ys + 24, a3);
      store(ys + 32, a4);
      store(ys + 40, a5);
      store(ys + 48, a6);
      store(ys + 56, a7);
    }
  }
#else
  // prior: raw bytes 0..127, sparse columns
  alignas(32) uint8_t pq[kVocab];
  alignas(32) uint16_t list[kVocab];
  int n = 0;
  {
    F8 sv = splat(prior_act), z = zero(), hi = splat(127.0f);
    alignas(32) int32_t t[8];
    for (int i = 0; i < kVocab; i += 8) {
      store_int(t, to_int_rne(vmin(vmax(load(r.prior + i) / sv, z), hi)));
      for (int j = 0; j < 8; j++) {
        pq[i + j] = (uint8_t)t[j];
        list[n] = (uint16_t)(i + j);
        n += t[j] != 0;
      }
    }
  }
  int32_t* d = r.dots;
  kern::cols_dots(prior, pq, list, n, d);
  float* y = r.xr;
  epi_store(d, prior_fold, D, y);
#endif
  float ry = std::sqrt(vdot(y, y, D) / (float)D + kEps);
  F8 rv = splat(ry);
  for (int i = 0; i < D; i += 8) store(r.x0 + i, load(tn + i) + load(y + i) / rv);
  r.inv0 = invrms(r.x0, D);
  r.nb = 0;
  r.has_part = false;
  // Rotary angles: lazy-cached for positions 0..kRopeCache-1 (exact same dsincos formula).
  int64_t p = rope_off + r.pos;
  if ((uint64_t)p < (uint64_t)kRopeCache) {
    if (!rope_valid[p]) {
      float pf = (float)p;
      float* rc = rope_c + (size_t)p * 32;
      float* rs = rope_s + (size_t)p * 32;
      for (int i = 0; i < 32; i++) {
        double s, cc;
        dsincos((double)(pf * invf[i]), &s, &cc);
        rs[i] = (float)s;
        rc[i] = (float)cc;
      }
      rope_valid[p] = 1;
    }
    r.rc = rope_c + (size_t)p * 32;
    r.rs = rope_s + (size_t)p * 32;
  } else {
    float pf = (float)p;
    for (int i = 0; i < 32; i++) {
      double s, cc;
      dsincos((double)(pf * invf[i]), &s, &cc);
      r.rs_buf[i] = (float)s;
      r.rc_buf[i] = (float)cc;
    }
    r.rc = r.rc_buf;
    r.rs = r.rs_buf;
  }
}

// ============================================================================ attention residuals
// Read with query q over the sources [x0, completed block sums..., partial sum (if any)]:
// logit_j = vdot(q, s_j) * invrms(s_j); m = max; e_j = exp(logit_j - m); Z = e_0 + e_1 + ...
// (sequential); out = (e_0/Z) s_0, then out = fma(e_j/Z, s_j, out) for j = 1, 2, ...
// DECISION: evaluated directly per read instead of the spec's online-softmax bookkeeping; the
// cost is of the same order and the definition is simpler to mirror.
void Engine::Impl::dm_read(Row& r, const float* q, float* out) const {
  TF_PROF(DM);
  const float* src[66];
  float inv[66];
  int n = 0;
  src[n] = r.x0;
  inv[n++] = r.inv0;
  for (int j = 0; j < r.nb; j++) {
    src[n] = r.blk + (size_t)j * D;
    inv[n++] = r.binv[j];
  }
  if (r.has_part) {
    src[n] = r.part;
    inv[n++] = r.pinv;
  }
  if (n == 1) {
    std::memcpy(out, r.x0, sizeof(float) * D);
    return;
  }
  alignas(32) float lg[72], e[72], w[72];
  int j = 0;
  for (; j + 4 <= n; j += 4) {
    float d4[4];
    vdot4(q, src[j], src[j + 1], src[j + 2], src[j + 3], D, d4);
    lg[j] = d4[0] * inv[j];
    lg[j + 1] = d4[1] * inv[j + 1];
    lg[j + 2] = d4[2] * inv[j + 2];
    lg[j + 3] = d4[3] * inv[j + 3];
  }
  for (; j < n; j++) lg[j] = vdot(q, src[j], D) * inv[j];
  int npad = (n + 7) & ~7;
  for (int k = n; k < npad; k++) lg[k] = 0.0f;
  float m = lg[0];
  for (int k = 1; k < n; k++) m = lg[k] > m ? lg[k] : m;
  F8 mv = splat(m);
  for (int k = 0; k < n; k += 8) store(e + k, exp8_fast(load(lg + k) - mv));
  float Z = e[0];
  for (int k = 1; k < n; k++) Z = Z + e[k];
  F8 iZv = splat(1.0f / Z);
  for (int k = 0; k < n; k += 8) store(w + k, load(e + k) * iZv);
  // Register-tiled weighted sum in 64-float strips: keeps out in 8 F8 regs across j = 0..n-1.
  for (int i0 = 0; i0 < D; i0 += 64) {
    F8 w0 = splat(w[0]);
    const float* s0 = src[0] + i0;
    F8 a0 = w0 * load(s0), a1 = w0 * load(s0 + 8), a2 = w0 * load(s0 + 16), a3 = w0 * load(s0 + 24);
    F8 a4 = w0 * load(s0 + 32), a5 = w0 * load(s0 + 40), a6 = w0 * load(s0 + 48), a7 = w0 * load(s0 + 56);
    for (int k = 1; k < n; k++) {
      F8 wk = splat(w[k]);
      const float* sk = src[k] + i0;
      a0 = fma(wk, load(sk), a0);
      a1 = fma(wk, load(sk + 8), a1);
      a2 = fma(wk, load(sk + 16), a2);
      a3 = fma(wk, load(sk + 24), a3);
      a4 = fma(wk, load(sk + 32), a4);
      a5 = fma(wk, load(sk + 40), a5);
      a6 = fma(wk, load(sk + 48), a6);
      a7 = fma(wk, load(sk + 56), a7);
    }
    store(out + i0, a0);
    store(out + i0 + 8, a1);
    store(out + i0 + 16, a2);
    store(out + i0 + 24, a3);
    store(out + i0 + 32, a4);
    store(out + i0 + 40, a5);
    store(out + i0 + 48, a6);
    store(out + i0 + 56, a7);
  }
}
void Engine::Impl::dm_fold(Row& r) {
  TF_PROF(DM);
  if (!r.has_part) {
    std::memcpy(r.part, r.f, sizeof(float) * D);
    r.has_part = true;
  } else {
    for (int i = 0; i < D; i += 8) store(r.part + i, load(r.part + i) + load(r.f + i));
  }
  r.pinv = invrms(r.part, D);
}
void Engine::Impl::dm_freeze(Row& r) {
  std::memcpy(r.blk + (size_t)r.nb * D, r.part, sizeof(float) * D);
  r.binv[r.nb] = r.pinv;
  r.nb++;
  r.has_part = false;
}

// ============================================================================ KDA layer
void Engine::Impl::kda_layer(int l, Row** rs, int B) {
  const KdaLayer& K = layers[l].kda;
  const int8_t* a[kMaxQueue] = {};
  int32_t* o[kMaxQueue] = {};
  for (int b = 0; b < B; b++) {
    Row& r = *rs[b];
    dm_read(r, layers[l].qmix, r.xr);
#if SEMCACHE_CATKEY && !SEMCACHE_CATKEY_MLP
    if (l == (SEMCACHE_CATKEY_LAYER < NL - 1 ? SEMCACHE_CATKEY_LAYER : NL - 1) && r.read)
      std::memcpy(layer_key.data(), r.xr, sizeof(float) * layer_key.size());
#endif
    rmsnorm(r.xr, D, kEps, r.xn);
    quantize(r.xn, D, K.q.act, r.qa + 0 * wmax);
    quantize(r.xn, D, K.k.act, r.qa + 1 * wmax);
    quantize(r.xn, D, K.v.act, r.qa + 2 * wmax);
    quantize(r.xn, D, K.fu.act, r.qa + 3 * wmax);
    quantize(r.xn, D, K.gu.act, r.qa + 4 * wmax);
  }
  {
    TF_PROF(KPROJ);
    auto run = [&](const Site& s, int qi, int di) {
      for (int b = 0; b < B; b++) {
        a[b] = rs[b]->qa + qi * wmax;
        o[b] = rs[b]->dots + di * wmax;
      }
      kern::dense_dots_multi(s.m, a, B, o);
    };
    // Execute in arena order (q, k, v, fu, fd, gu, gd) so trailing dense_r8 prefetches warm the next site.
    run(K.q, 0, 0);
    for (int b = 0; b < B; b++) epi_store(rs[b]->dots, K.q.fold, KH, rs[b]->fq);
    run(K.k, 1, 0);
    for (int b = 0; b < B; b++) epi_store(rs[b]->dots, K.k.fold, KH, rs[b]->fk);
    run(K.v, 2, 0);
    for (int b = 0; b < B; b++) epi_store(rs[b]->dots, K.v.fold, KH, rs[b]->fv);
    run(K.fu, 3, 0);
    for (int b = 0; b < B; b++) {
      epi_gate(rs[b]->dots, K.fu.fold, GW, K.fd.act, rs[b]->ga);
      a[b] = rs[b]->ga;
      o[b] = rs[b]->dots;
    }
    kern::dense_dots_multi(K.fd.m, a, B, o);
    for (int b = 0; b < B; b++) epi_store(rs[b]->dots, K.fd.fold, KH, rs[b]->fg);
    run(K.gu, 4, 0);
    for (int b = 0; b < B; b++) {
      epi_gate(rs[b]->dots, K.gu.fold, GW, K.gd.act, rs[b]->ga + GW);
      a[b] = rs[b]->ga + GW;
      o[b] = rs[b]->dots;
    }
    kern::dense_dots_multi(K.gd.m, a, B, o);
    for (int b = 0; b < B; b++) epi_store(rs[b]->dots, K.gd.fold, KH, rs[b]->og);
  }
  // recurrent part: per-row preparation (convolution ring) in stream order, then the state sweep
  for (int b = 0; b < B; b++) kda_step(K, *rs[b]);
  kda_sweep(K, rs, B);
  for (int b = 0; b < B; b++) kda_out(K, *rs[b]);
  TF_PROF(KPROJ);
  for (int b = 0; b < B; b++) {
    a[b] = rs[b]->oq;
    o[b] = rs[b]->dots;
  }
  kern::dense_dots_multi(K.o.m, a, B, o);
  for (int b = 0; b < B; b++) epi_store(rs[b]->dots, K.o.fold, D, rs[b]->f);
}

void Engine::Impl::kda_step(const KdaLayer& K, Row& r) {
  float* S0 = kS + kstride * K.state;
  // Prefetch the first half of head 0's recurrent state while conv/gates compute.
  for (int i = 0; i < 512; i += 32) prefetch(S0 + i);
  float* ring = S0 + (size_t)NKH * 4096;  // [3][4][KH]
  int slot = (int)(r.pos & 3);
  float* raw[3] = {r.fq, r.fk, r.fv};
  float* cv[3] = {r.fq, r.fk, r.fv};  // convolved values overwrite the raw projections
  float* dec = r.fg;                  // decay overwrites the raw forget-gate values
  {
    TF_PROF(KCONV);
    // causal depthwise conv over the last four rows (zeros before the article), then SiLU:
    // y = w0*x[t-3]; y = fma(w1, x[t-2], y); y = fma(w2, x[t-1], y); y = fma(w3, x[t], y)
    for (int s = 0; s < 3; s++) {
      float* rg = ring + (size_t)s * 4 * KH;
      const float* x3 = rg + (size_t)((slot + 1) & 3) * KH;
      const float* x2 = rg + (size_t)((slot + 2) & 3) * KH;
      const float* x1 = rg + (size_t)((slot + 3) & 3) * KH;
      float* x0 = rg + (size_t)slot * KH;
      const float* w = K.convw + (size_t)s * 4 * KH;
      for (int i = 0; i < KH; i += 8) {
        F8 cur = load(raw[s] + i);
        store(x0 + i, cur);
        F8 y = load(w + i) * load(x3 + i);
        y = fma(load(w + KH + i), load(x2 + i), y);
        y = fma(load(w + 2 * KH + i), load(x1 + i), y);
        y = fma(load(w + 3 * KH + i), cur, y);
        store(cv[s] + i, silu8_fast(y));
      }
    }
    // L2 normalisation per head: n = sqrt(sum sq + 1e-6); k /= n; q = (q / n) * 0.125
    for (int h = 0; h < NKH; h++) {
      float* qh = cv[0] + 64 * h;
      float* kh = cv[1] + 64 * h;
      F8 inq = splat(0.125f / std::sqrt(vdot(qh, qh, 64) + 1e-6f));
      F8 ink = splat(1.0f / std::sqrt(vdot(kh, kh, 64) + 1e-6f));
      for (int i = 0; i < 64; i += 8) {
        store(kh + i, load(kh + i) * ink);
        store(qh + i, load(qh + i) * inq);
      }
    }
    // decay = exp(negrate_h * softplus(f + dt_bias)), per key channel
    for (int h = 0; h < NKH; h++) {
      F8 nr = splat(K.negrate[h]);
      for (int i = 64 * h; i < 64 * h + 64; i += 8) {
        F8 x = load(r.fg + i) + load(K.dtb + i);
        F8 gg = softplus8_fast(x) * nr;
        store(dec + i, exp8_fast(gg));
      }
    }
    // beta = sigmoid(vdot(xn, beta_row_h))
    alignas(32) float bl[16] = {0};
    if (NKH == 3) {
      vdot3(r.xn, K.beta, K.beta + D, K.beta + 2 * D, D, bl);
    } else {
      for (int h = 0; h < NKH; h++) bl[h] = vdot(r.xn, K.beta + (size_t)h * D, D);
    }
    store(r.beta, sigmoid8_fast(load(bl)));
    if (NKH > 8) store(r.beta + 8, sigmoid8_fast(load(bl + 8)));
  }
}

// Gated delta rule over the rows of a block, per head h and per row b (stream order):
//   pass 1: S_i = S_i * dec_i;  rv = fma(k_i, S_i, rv)       (i ascending)
//   u = (v - rv) * beta
//   pass 2: S_i = fma(k_i, u, S_i);  o = fma(q_i, S_i, o)     (i ascending)
// Every operation is column-wise (columns = value dims) and heads are independent, so the
// sweep runs head by head, in two halves of 32 columns (accumulators in registers, the 8 KiB
// state slice in L1 for all rows of the block), and fuses pass 2 of row b with pass 1 of row
// b+1 (the state is loaded and stored once per row).  Same operations in the same order per
// value: bit-identical to the plain two-pass form.
void Engine::Impl::kda_sweep(const KdaLayer& K, Row** rs, int B) {
  TF_PROF(KSWEEP);
  float* S0 = kS + kstride * K.state;
  const int nhalves = NKH * 2;
  // Each head's 64x64 state is stored as two contiguous 64x32 halves [half][i][32] (8 KiB each,
  // stride 128 B = 2 cache lines) for clean sequential streaming with zero wasted lines.
  for (int h = 0; h < NKH; h++) {
    float* S = S0 + (size_t)h * 4096;
    for (int half = 0; half < 2; half++) {
      const int c0 = 32 * half;
      float* Sh = S + (size_t)half * 2048;
      const bool has_next = (2 * h + half + 1) < nhalves;
      float* Snext = Sh + 2048;
      // pass 1 of row 0
      F8 r0 = zero(), r1 = r0, r2 = r0, r3 = r0;
      {
        const float* kh = rs[0]->fk + 64 * h;
        const float* dh = rs[0]->fg + 64 * h;
        for (int i = 0; i < 64; i++) {
          F8 d = splat(dh[i]), kk = splat(kh[i]);
          float* Si = Sh + 32 * i;
          F8 s0 = load(Si) * d, s1 = load(Si + 8) * d, s2 = load(Si + 16) * d, s3 = load(Si + 24) * d;
          store(Si, s0);
          store(Si + 8, s1);
          store(Si + 16, s2);
          store(Si + 24, s3);
          r0 = fma(kk, s0, r0);
          r1 = fma(kk, s1, r1);
          r2 = fma(kk, s2, r2);
          r3 = fma(kk, s3, r3);
        }
      }
      for (int b = 0; b < B; b++) {
        Row& r = *rs[b];
        const float* kh = r.fk + 64 * h;
        const float* qh = r.fq + 64 * h;
        const float* vh = r.fv + 64 * h + c0;
        F8 bv = splat(r.beta[h]);
        F8 u0 = (load(vh) - r0) * bv, u1 = (load(vh + 8) - r1) * bv, u2 = (load(vh + 16) - r2) * bv,
           u3 = (load(vh + 24) - r3) * bv;
        F8 o0 = zero(), o1 = o0, o2 = o0, o3 = o0;
        if (b + 1 < B) {  // pass 2 of row b fused with pass 1 of row b+1
          const float* kn = rs[b + 1]->fk + 64 * h;
          const float* dn = rs[b + 1]->fg + 64 * h;
          r0 = zero(), r1 = r0, r2 = r0, r3 = r0;
          for (int i = 0; i < 64; i++) {
            F8 kk = splat(kh[i]), qq = splat(qh[i]), d = splat(dn[i]), kx = splat(kn[i]);
            float* Si = Sh + 32 * i;
            F8 s0 = fma(kk, u0, load(Si)), s1 = fma(kk, u1, load(Si + 8)), s2 = fma(kk, u2, load(Si + 16)),
               s3 = fma(kk, u3, load(Si + 24));
            o0 = fma(qq, s0, o0);
            o1 = fma(qq, s1, o1);
            o2 = fma(qq, s2, o2);
            o3 = fma(qq, s3, o3);
            s0 = s0 * d;
            s1 = s1 * d;
            s2 = s2 * d;
            s3 = s3 * d;
            store(Si, s0);
            store(Si + 8, s1);
            store(Si + 16, s2);
            store(Si + 24, s3);
            r0 = fma(kx, s0, r0);
            r1 = fma(kx, s1, r1);
            r2 = fma(kx, s2, r2);
            r3 = fma(kx, s3, r3);
          }
        } else {
          for (int i = 0; i < 64; i++) {
            if (has_next) {
              prefetch(Snext + 32 * i);
              prefetch(Snext + 32 * i + 16);
            }
            F8 kk = splat(kh[i]), qq = splat(qh[i]);
            float* Si = Sh + 32 * i;
            F8 s0 = fma(kk, u0, load(Si)), s1 = fma(kk, u1, load(Si + 8)), s2 = fma(kk, u2, load(Si + 16)),
               s3 = fma(kk, u3, load(Si + 24));
            store(Si, s0);
            store(Si + 8, s1);
            store(Si + 16, s2);
            store(Si + 24, s3);
            o0 = fma(qq, s0, o0);
            o1 = fma(qq, s1, o1);
            o2 = fma(qq, s2, o2);
            o3 = fma(qq, s3, o3);
          }
        }
        float* oo = r.o + 64 * h + c0;
        store(oo, o0);
        store(oo + 8, o1);
        store(oo + 16, o2);
        store(oo + 24, o3);
      }
    }
  }
}

void Engine::Impl::kda_out(const KdaLayer& K, Row& r) {
  TF_PROF(KOUT);
  // gated output norm: o = ((o * inv) * gain) * sigmoid(og), inv = 1/sqrt(ss/64 + 1e-5)
  for (int h = 0; h < NKH; h++) {
    float* oh = r.o + 64 * h;
    F8 inv = splat(1.0f / std::sqrt(vdot(oh, oh, 64) / 64.0f + 1e-5f));
    for (int i = 0; i < 64; i += 8)
      store(oh + i, ((load(oh + i) * inv) * load(K.gain + i)) * sigmoid8_fast(load(r.og + 64 * h + i)));
  }
  quantize(r.o, KH, K.o.act, r.oq);
}

// ============================================================================ window layer
// Rotary encoding of one 64-wide head, pairs (2i, 2i+1) at frequency i, as the spec states:
// e' = fma(e, cos, o*sin), o' = fma(o, cos, -(e*sin)).
static void rope64(float* x, const float* c, const float* s) {
#if defined(TF_AVX2)
  const __m256 sign = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
  for (int i = 0; i < 32; i += 4) {
    __m128 c4 = _mm_loadu_ps(c + i), s4 = _mm_loadu_ps(s + i);
    __m256 cc = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_unpacklo_ps(c4, c4)), _mm_unpackhi_ps(c4, c4), 1);
    __m256 ss = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_unpacklo_ps(s4, s4)), _mm_unpackhi_ps(s4, s4), 1);
    __m256 v = _mm256_loadu_ps(x + 2 * i);
    __m256 vs = _mm256_permute_ps(v, 0xB1);
    __m256 tu = _mm256_xor_ps(_mm256_mul_ps(vs, ss), sign);
    _mm256_storeu_ps(x + 2 * i, _mm256_fmadd_ps(v, cc, tu));
  }
#elif defined(TF_NEON)
  for (int i = 0; i < 32; i += 4) {
    float32x4x2_t eo = vld2q_f32(x + 2 * i);
    float32x4_t cv = vld1q_f32(c + i), sv = vld1q_f32(s + i);
    float32x4_t t = vmulq_f32(eo.val[1], sv);
    float32x4_t u = vmulq_f32(eo.val[0], sv);
    float32x4x2_t out;
    out.val[0] = vfmaq_f32(t, eo.val[0], cv);
    out.val[1] = vfmaq_f32(vnegq_f32(u), eo.val[1], cv);
    vst2q_f32(x + 2 * i, out);
  }
#else
  for (int i = 0; i < 32; i++) {
    float e = x[2 * i], o = x[2 * i + 1];
    float t = o * s[i], u = e * s[i];
    x[2 * i] = std::fma(e, c[i], t);
    x[2 * i + 1] = std::fma(o, c[i], -u);
  }
#endif
}

void Engine::Impl::win_layer(int l, Row** rs, int B) {
  TF_PROF(WPROJ);
  const WinLayer& Wl = layers[l].win;
  int8_t* K = rings + 2 * kern::ring_bytes(W) * Wl.state;
  int8_t* V = K + kern::ring_bytes(W);
  bool last = l == NL - 1;
  const int8_t* a[kMaxQueue] = {};
  int32_t* o[kMaxQueue] = {};
  Row* full[kMaxQueue];
  int nf = 0;
  for (int b = 0; b < B; b++) {
    Row& r = *rs[b];
    dm_read(r, layers[l].qmix, r.xr);
#if SEMCACHE_CATKEY && !SEMCACHE_CATKEY_MLP
    if (l == (SEMCACHE_CATKEY_LAYER < NL - 1 ? SEMCACHE_CATKEY_LAYER : NL - 1) && r.read)
      std::memcpy(layer_key.data(), r.xr, sizeof(float) * layer_key.size());
#endif
    rmsnorm(r.xr, D, kEps, r.xn);
    quantize(r.xn, D, Wl.k.act, r.qa + 1 * wmax);
    quantize(r.xn, D, Wl.v.act, r.qa + 2 * wmax);
    // in the last layer an unread row only needs its key and value
    if (!last || r.read) {
      quantize(r.xn, D, Wl.q.act, r.qa);
      full[nf++] = &r;
    }
  }
  for (int b = 0; b < B; b++) {
    a[b] = rs[b]->qa + wmax;
    o[b] = rs[b]->dots + wmax;
  }
  {
    TF_PROF(WMM);
    kern::dense_dots_multi(Wl.k.m, a, B, o);
  }
  for (int b = 0; b < B; b++) {
    a[b] = rs[b]->qa + 2 * wmax;
    o[b] = rs[b]->dots + 2 * wmax;
  }
  {
    TF_PROF(WMM);
    kern::dense_dots_multi(Wl.v.m, a, B, o);
  }
  for (int b = 0; b < nf; b++) {
    a[b] = full[b]->qa;
    o[b] = full[b]->dots;
  }
  {
    TF_PROF(WMM);
    if (nf) kern::dense_dots_multi(Wl.q.m, a, nf, o);
  }
  for (int b = 0; b < B; b++) {
    Row& r = *rs[b];
    alignas(32) float kf[64], vf[64], t[64];
    epi_store(r.dots + wmax, Wl.k.fold, 64, t);
    rmsnorm(t, 64, kEps, kf);
    rope64(kf, r.rc, r.rs);
    epi_store(r.dots + 2 * wmax, Wl.v.fold, 64, vf);
    // value embedding: v = c0*v + c1*ve[min(token,207)] (two rounded products, then add)
    const float* ve = Wl.ve + (size_t)std::min(r.token, kVocab - 1) * 64;
    for (int i = 0; i < 64; i += 8) store(vf + i, splat(Wl.c0) * load(vf + i) + splat(Wl.c1) * load(ve + i));
    alignas(32) int8_t kq[64], vq[64];
    quantize(kf, 64, Wl.ks, kq);
    quantize(vf, 64, Wl.vs, vq);
    kern::ring_store(K, V, W, retained + (int)(r.pos & (g.window - 1)), kq, vq);  // inserted before the scan
    if (last && !r.read) continue;
    float* qraw = r.fq;
    float* qf = r.fk;
    epi_store(r.dots, Wl.q.fold, QH, qraw);
    alignas(32) int8_t q3[256];
    for (int h = 0; h < NQH; h++) {
      rmsnorm(qraw + 64 * h, 64, kEps, qf + 64 * h);
      rope64(qf + 64 * h, r.rc, r.rs);
      quantize(qf + 64 * h, 64, Wl.qs[h], q3 + 64 * h);
    }
    win_scan(Wl, r, q3, r.o);
    quantize(r.o, QH, Wl.o.act, r.oq);
  }
  for (int b = 0; b < nf; b++) {
    a[b] = full[b]->oq;
    o[b] = full[b]->dots;
  }
  {
    TF_PROF(WMM);
    if (nf) kern::dense_dots_multi(Wl.o.m, a, nf, o);
  }
  for (int b = 0; b < nf; b++) epi_store(full[b]->dots, Wl.o.fold, D, full[b]->f);
}

// Scores s = float(int dot) * coef_h over the valid slots (the current row included, scanned
// in memory order); weights w = rint(exp(s - max) * 8191) (13 bits; the max slot gets 8191);
// out = float(sum_s w*v) * (vs / float(sum_s w)).
void Engine::Impl::win_scan(const WinLayer& Wl, Row& r, const int8_t* q, float* out) {
  const int8_t* K = rings + 2 * kern::ring_bytes(W) * Wl.state;
  const int8_t* V = K + kern::ring_bytes(W);
  int ret = 0;
  if (retained) {
    // kept rows expire in whole 16-row tiles (valid for every ring layout), oldest first, before
    // their distance to this row could exceed the trained window: n never exceeds g.window
    const int64_t room = g.window - (r.pos + 1);
    ret = room <= 0 ? 0 : (int)std::min<int64_t>(retained, room & ~int64_t(15));
    const int off = retained - ret;
    K += (size_t)off * 64;
#if defined(TF_AVX2)
    V += (size_t)off * 16;
#else
    V += (size_t)off * 64;
#endif
  }
  int n = ret + (r.pos + 1 < g.window ? (int)r.pos + 1 : g.window);
  int npad = (n + 15) & ~15;
  int32_t norms[4], max_int[4];
  {
    TF_PROF(WSCORE);
    kern::ring_scores(K, npad, q, NQH, sc_int, n, max_int);
  }
  {
    TF_PROF(WEXP);
    const F8 ninf = splat(-FLT_MAX);
    const int n16 = n & ~15;
    for (int h = 0; h < NQH; h++) {
      const int32_t* si = sc_int + (size_t)h * npad;
      const float cf2s = Wl.coef[h] * 1.44269504088896341f;
      float m2;
      if (Wl.coef[h] >= 0.0f) {
        m2 = (float)max_int[h] * cf2s;
      } else {
        m2 = (float)si[0] * cf2s;
        for (int j = 1; j < n; j++) {
          float v = (float)si[j] * cf2s;
          if (v > m2) m2 = v;
        }
      }
      uint16_t* w = aw + (size_t)h * npad;
      I8 nsum = to_int_exact(zero());
      const F8 cf2 = splat(cf2s);
      const F8 mv2 = splat(m2);
      for (int j = 0; j < n16; j += 16) {
        I8 w0 = to_int_rne(exp8_win_fast(to_float(load_int(si + j)) * cf2 - mv2));
        I8 w1 = to_int_rne(exp8_win_fast(to_float(load_int(si + j + 8)) * cf2 - mv2));
        nsum = iadd(iadd(nsum, w0), w1);
        store_u16x16(w + j, w0, w1);
      }
      if (n < npad) {
        int j = n16;
        alignas(32) float m0[8], m1[8];
        for (int u = 0; u < 8; u++) {
          m0[u] = j + u < n ? 0.0f : 1.0f;
          m1[u] = j + 8 + u < n ? 0.0f : 1.0f;
        }
        F8 x0 = select(gt(load(m0), zero()), ninf, to_float(load_int(si + j)) * cf2 - mv2);
        F8 x1 = select(gt(load(m1), zero()), ninf, to_float(load_int(si + j + 8)) * cf2 - mv2);
        I8 w0 = to_int_rne(exp8_win_fast(x0));
        I8 w1 = to_int_rne(exp8_win_fast(x1));
        nsum = iadd(iadd(nsum, w0), w1);
        store_u16x16(w + j, w0, w1);
      }
      norms[h] = hsum_int(nsum);
    }
  }
  alignas(32) int32_t isum[256];
  {
    TF_PROF(WVAL);
    kern::ring_values(V, W, npad, aw, NQH, isum, ring_scratch);
  }
#if defined(TF_PROFILE)
  for (int j = 0; j < npad; j++) {
    prof::cnt_slots += 1;
    bool live = false;
    for (int h = 0; h < NQH; h++) live |= aw[(size_t)h * npad + j] != 0;
    prof::cnt_live += live;
    for (int h = 0; h < NQH && h < 4; h++) prof::cnt_hlive[Wl.state][h] += aw[(size_t)h * npad + j] != 0;
    prof::cnt_hslots[Wl.state] += 1;
  }
#endif
  for (int h = 0; h < NQH; h++) {
    int32_t norm = norms[h];
    F8 fct = splat(Wl.vs / (float)norm);
    for (int i = 0; i < 64; i += 8) store(out + 64 * h + i, to_float(load_int(isum + 64 * h + i)) * fct);
  }
}

// ============================================================================ MLP
void Engine::Impl::mlp(int l, Row** rs, int B) {
  const Layer& L = layers[l];
  const int8_t* a[kMaxQueue] = {};
  int32_t* o[kMaxQueue] = {};
  for (int b = 0; b < B; b++) {
    Row& r = *rs[b];
    dm_read(r, L.qmlp, r.xr);
#if SEMCACHE_CATKEY && SEMCACHE_CATKEY_MLP
    if (r.read) {
      const int lk = SEMCACHE_CATKEY_LAYER < NL - 1 ? SEMCACHE_CATKEY_LAYER : NL - 1;
#if SEMCACHE_CATKEY_BLEND_PREV
      if (l == lk - 1)
        std::memcpy(layer_key.data(), r.xr, sizeof(float) * layer_key.size());
      else if (l == lk)
        for (size_t i = 0; i < layer_key.size(); ++i) layer_key[i] = layer_key[i] + r.xr[i];
#else
      if (l == lk)
        std::memcpy(layer_key.data(), r.xr, sizeof(float) * layer_key.size());
#endif
    }
#endif
    if (l == NL - 1 && r.read) std::memcpy(key, r.xr, sizeof(float) * D);
    rmsnorm(r.xr, D, kEps, r.xn);
    quantize(r.xn, D, L.up.act, r.qa);
    a[b] = r.qa;
    o[b] = r.dots;
  }
  {
    TF_PROF(MUP);
    kern::dense_dots_multi(L.up.m, a, B, o);
  }
  TF_PROF(MDOWN);
#if W356_HP_ACT
  for (int b = 0; b < B; b++) {
    Row& r = *rs[b];
    {
      TF_PROF(MEPI);
      r.nnz = epi_mlp_dyn(r.dots, L.up.fold, M, r.fq, r.code, r.nz, &r.mlp_s, trace != nullptr);
#if defined(TF_PROFILE)
      prof::cnt_mlp += M;
      prof::cnt_nnz += r.nnz;
#endif
    }
    {
      TF_PROF(MCOLS);
      kern::cols_dots(L.downc, r.code, r.nz, r.nnz, r.dots + wmax);
    }
  }
  for (int b = 0; b < B; b++) {
    Row& r = *rs[b];
    F8 sv = splat(r.mlp_s);
    for (int i = 0; i < D; i += 8)
      store(r.f + i, to_float(load_int(r.dots + wmax + i)) * (load(L.down.fold + i) * sv));
    if (l >= fwl0 && l - fwl0 < kFwBlocks && r.read) fw_capture(l - fwl0, r);
  }
#else
  int nd = 0;
  for (int b = 0; b < B; b++) {
    Row& r = *rs[b];
    {
      TF_PROF(MEPI);
      r.nnz = epi_mlp(r.dots, L.up.fold, M, L.down.act, r.code, r.nz);
#if defined(TF_PROFILE)
      prof::cnt_mlp += M;
      prof::cnt_nnz += r.nnz;
#endif
    }
    if (r.nnz * 1024 > kDenseDownPer1024 * M) {
      a[nd] = (const int8_t*)r.code;  // codes are 0..127: valid int8
      o[nd++] = r.dots + wmax;
    } else {
      TF_PROF(MCOLS);
      kern::cols_dots(L.downc, r.code, r.nz, r.nnz, r.dots + wmax);
    }
  }
  if (nd) kern::dense_dots_multi(L.down.m, a, nd, o);

  for (int b = 0; b < B; b++) {
    Row& r = *rs[b];
    epi_store(r.dots + wmax, L.down.fold, D, r.f);
    if (l >= fwl0 && l - fwl0 < kFwBlocks && r.read) fw_capture(l - fwl0, r);
  }
#endif
}

// Fast-weight code of one block: the non-zero codes, at most kFwTopK: the largest, ties at the
// threshold to lower indices, kept in ascending index order; h = float(code) * act(mlp.down).
void Engine::Impl::fw_capture(int blk, const Row& r) {
  int n = 0;
#if W356_HP_ACT
  float sd = r.mlp_s;
  constexpr int kHistN = 256;
#else
  float sd = layers[fwl0 + blk].down.act;
  constexpr int kHistN = 128;
#endif
  if (r.nnz <= kFwTopK) {
    for (int i = 0; i < r.nnz; i++) sel[blk][n++] = r.nz[i];
  } else {
    int hist[kHistN] = {0};
    for (int i = 0; i < r.nnz; i++) hist[r.code[r.nz[i]]]++;
    int thr = kHistN - 1, above = 0;
    while (above + hist[thr] < kFwTopK) above += hist[thr--];
    int take_eq = kFwTopK - above;  // entries equal to thr, lowest indices first
    for (int i = 0; i < r.nnz; i++) {
      int c = r.code[r.nz[i]];
      if (c > thr || (c == thr && take_eq-- > 0)) sel[blk][n++] = r.nz[i];
    }
  }
  nsel[blk] = n;
#if TF_FWC
  int best_c = -1, best_i = -1;
  for (int i = 0; i < n; i++) {
    int c = (int)r.code[sel[blk][i]];
    selh[blk][i] = (float)c * sd;
    if (c > best_c) { best_c = c; best_i = (int)sel[blk][i]; }
  }
  fw_top1[blk] = best_i;
#else
  for (int i = 0; i < n; i++) selh[blk][i] = (float)r.code[sel[blk][i]] * sd;
#endif
}

// ============================================================================ head
static void softmax208(const float* lg, float* p) {
  float m = vmaxall(lg, kVocab);
  alignas(32) float e[kVocab];
  for (int i = 0; i < kVocab; i += 8) store(e + i, exp8_fast(load(lg + i) - splat(m)));
  float z = vsum(e, kVocab);
  F8 izv = splat(1.0f / z);
  for (int i = 0; i < kVocab; i += 8) store(p + i, load(e + i) * izv);
}

void Engine::Impl::head(Row& r, float* probs) {
  TF_PROF(HEAD);
  float* fin = r.xr;
  dm_read(r, qfinal, fin);
  if (trace) std::memcpy(trace->final_read.data(), fin, sizeof(float) * D);
  rmsnorm(fin, D, kEps, hidden);
  // prior logits: lp = max(log(max(p, FLT_MIN)), -12); centred by their mean
  alignas(32) float lpc[kVocab];
  for (int i = 0; i < kVocab; i += 8)
    store(lpc + i, vmax(fm::log8(vmax(load(r.prior + i), splat(FLT_MIN))), splat(-12.0f)));
  float mean = vsum(lpc, kVocab) / 208.0f;
  for (int i = 0; i < kVocab; i += 8) store(lpc + i, load(lpc + i) - splat(mean));
  // fast-weight head: x2 = final read + sum over blocks and selected features of col * h
  // Computed before unembedding so both heads share one dense_dots_multi(unemb.m) pass.
#if TF_FWC
  fwc_nf = 0;
  if (!fw_in_census) {
    const uint32_t smask = (uint32_t)(kFwcSlots - 1);
    int nf = 0;
    auto push = [&](uint64_t h) {
      uint32_t s = (uint32_t)h & smask;
      uint32_t kt = (uint32_t)(h >> 32);
      if (kt == 0) kt = 1;
      fwc_slot[nf] = s;
      fwc_ktag[nf] = kt;
      fwc_sgn[nf] = (!kFwcTag && (h & (1ULL << 63))) ? -1.0f : 1.0f;
      if (!kFwcTag) {
        const int16_t* pf = fwc + (size_t)s * D;
        prefetch(pf);
        prefetch(pf + 96);
      } else {
        prefetch(fwc_kt + (s & ~3u));
      }
      nf++;
    };
    const uint64_t t2 = fwc_h(fwc_h((uint64_t)r.token, (uint64_t)r.sc.prev1), (uint64_t)r.sc.prev2 + 1);
    const uint64_t h3 = fwc_h(t2, (uint64_t)tok_hist[2] + 1);
    const uint64_t h4 = fwc_h(h3, (uint64_t)tok_hist[3] + 1);
    const uint64_t h5 = fwc_h(h4, (uint64_t)tok_hist[4] + 1);
    const uint64_t h6 = fwc_h(h5, (uint64_t)tok_hist[5] + 1);
    const uint64_t h7 = fwc_h(h6, (uint64_t)tok_hist[6] + 1);
    if (fw_top1[7] >= 0) {
      push(fwc_h(t2, (uint64_t)fw_top1[7] + 1025));
      push(fwc_h(h3, (uint64_t)fw_top1[7] + 2049));
      push(fwc_h(h4, (uint64_t)fw_top1[7] + 3073));
    }
    if (fw_top1[6] >= 0) {
      push(fwc_h(t2, (uint64_t)fw_top1[6] + 4097));
      push(fwc_h(h3, (uint64_t)fw_top1[6] + 5121));
    }
    push(fwc_h(h3, 1));
    push(fwc_h(h4, 2));
    push(fwc_h(h5, 3));
    push(fwc_h(h6, 4));
    push(fwc_h(h7, 5));
    fwc_nf = nf;
  }
#endif
  float* corr = r.o;
  for (int i = 0; i < D; i++) corr[i] = 0.0f;
  for (int b = 0; b < kFwBlocks; b++) {
    const float* fb = fw + (size_t)b * M * D;
    const int ns = nsel[b];
    for (int s = 0; s < ns; s++) {
      if (s + 2 < ns) {
        const float* pf = fb + (size_t)sel[b][s + 2] * D;
        prefetch(pf);
        prefetch(pf + 64);
        prefetch(pf + 128);
      }
      const float* col = fb + (size_t)sel[b][s] * D;
      F8 hv = splat(selh[b][s]);
      for (int i = 0; i < D; i += 8) store(corr + i, load(corr + i) + load(col + i) * hv);
    }
  }
  if (fw_scale != 1.0) {
    F8 ws = splat(float(fw_scale));
    for (int i = 0; i < D; i += 8) store(corr + i, load(corr + i) * ws);
  }
#if TF_FWC
  if (fwc_nf > 0) {
    const float sc = (float)fwc_scale * kFwcInvQ;
    for (int m = 0; m < fwc_nf; m++) {
      int s = (int)fwc_slot[m];
      if (kFwcTag) {
        uint32_t s0 = fwc_slot[m] & ~3u;
        s = -1;
        for (uint32_t i = 0; i < 4; i++)
          if (fwc_kt[s0 + i] == fwc_ktag[m]) { s = (int)(s0 + i); break; }
        if (s < 0) continue;
      }
      const int16_t* col = fwc + (size_t)s * D;
      F8 hv = splat(fwc_sgn[m] * sc);
      for (int i = 0; i < D; i += 8) store(corr + i, load(corr + i) + to_float(load_i16_as_i32(col + i)) * hv);
    }
  }
#endif
  float* x2 = r.fq;
  for (int i = 0; i < D; i += 8) store(x2 + i, load(fin + i) + load(corr + i));
  float r2 = std::sqrt(vdot(x2, x2, D) / (float)D + kEps);
  invr2 = 1.0f / r2;
  F8 rv = splat(invr2);
  for (int i = 0; i < D; i += 8) store(xn2 + i, load(x2 + i) * rv);
  // Fuse both unembedding matmuls into a single 2-vector int8 pass over unemb_q (exact for Z7 and Z31).
  int8_t* q1 = r.qa;
  int8_t* q2 = r.qa + wmax;
  int32_t* d1 = r.dots;
  int32_t* d2 = r.dots + wmax;
  quantize(hidden, D, unemb.act, q1);
  quantize(xn2, D, unemb.act, q2);
  {
#if defined(TF_AVX2)
    const __m256i ones = _mm256_set1_epi16(1);
    int32_t s1 = 0, s2 = 0;
    for (int k = 0; k < D; k++) { s1 += q1[k]; s2 += q2[k]; }
    s1 *= 31; s2 *= 31;
    const __m128i sv1 = _mm_set1_epi32(s1), sv2 = _mm_set1_epi32(s2);
    for (int row = 0; row < kVocab; row += 4) {
      const uint8_t* w0 = unemb_q + (size_t)row * D;
      const uint8_t* w1 = w0 + D, *w2 = w1 + D, *w3 = w2 + D;
      __m256i c10 = _mm256_setzero_si256(), c11 = c10, c12 = c10, c13 = c10;
      __m256i c20 = c10, c21 = c10, c22 = c10, c23 = c10;
      for (int k = 0; k < D; k += 32) {
        __m256i a1 = _mm256_loadu_si256((const __m256i*)(q1 + k));
        __m256i a2 = _mm256_loadu_si256((const __m256i*)(q2 + k));
        __m256i r0 = _mm256_loadu_si256((const __m256i*)(w0 + k));
        c10 = _mm256_add_epi32(c10, _mm256_madd_epi16(_mm256_maddubs_epi16(r0, a1), ones));
        c20 = _mm256_add_epi32(c20, _mm256_madd_epi16(_mm256_maddubs_epi16(r0, a2), ones));
        __m256i r1 = _mm256_loadu_si256((const __m256i*)(w1 + k));
        c11 = _mm256_add_epi32(c11, _mm256_madd_epi16(_mm256_maddubs_epi16(r1, a1), ones));
        c21 = _mm256_add_epi32(c21, _mm256_madd_epi16(_mm256_maddubs_epi16(r1, a2), ones));
        __m256i r2 = _mm256_loadu_si256((const __m256i*)(w2 + k));
        c12 = _mm256_add_epi32(c12, _mm256_madd_epi16(_mm256_maddubs_epi16(r2, a1), ones));
        c22 = _mm256_add_epi32(c22, _mm256_madd_epi16(_mm256_maddubs_epi16(r2, a2), ones));
        __m256i r3 = _mm256_loadu_si256((const __m256i*)(w3 + k));
        c13 = _mm256_add_epi32(c13, _mm256_madd_epi16(_mm256_maddubs_epi16(r3, a1), ones));
        c23 = _mm256_add_epi32(c23, _mm256_madd_epi16(_mm256_maddubs_epi16(r3, a2), ones));
      }
      auto red4 = [](__m256i a, __m256i b, __m256i c, __m256i d, __m128i sv) -> __m128i {
        __m256i s = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
        return _mm_sub_epi32(_mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1)), sv);
      };
      _mm_storeu_si128((__m128i*)(d1 + row), red4(c10, c11, c12, c13, sv1));
      _mm_storeu_si128((__m128i*)(d2 + row), red4(c20, c21, c22, c23, sv2));
    }
#elif defined(TF_NEON_DOT)
    const int8_t* uq = (const int8_t*)unemb_q;
    for (int row = 0; row < kVocab; row++) {
      const int8_t* wr = uq + (size_t)row * D;
      int32x4_t c1 = vdupq_n_s32(0), c2 = c1;
      for (int k = 0; k < D; k += 16) {
        int8x16_t w = vld1q_s8(wr + k);
        c1 = vdotq_s32(c1, w, vld1q_s8(q1 + k));
        c2 = vdotq_s32(c2, w, vld1q_s8(q2 + k));
      }
      d1[row] = vaddvq_s32(c1);
      d2[row] = vaddvq_s32(c2);
    }
#else
    const int8_t* uq = (const int8_t*)unemb_q;
    for (int row = 0; row < kVocab; row++) {
      const int8_t* wr = uq + (size_t)row * D;
      int32_t s1 = 0, s2 = 0;
      for (int k = 0; k < D; k++) { int32_t w = wr[k]; s1 += w * q1[k]; s2 += w * q2[k]; }
      d1[row] = s1; d2[row] = s2;
    }
#endif
  }
  auto finish_head = [&](const float* xn, const int32_t* d, float* cap, float* lg, float* p, bool fwh) __attribute__((noinline)) {
    const F8 kcap = splat(kLogitCap), icap = splat(1.0f / kLogitCap);
    for (int i = 0; i < kVocab; i += 8) {
      F8 raw = to_float(load_int(d + i)) * load(unemb.fold + i);
      store(cap + i, tanh8_fast(raw * icap) * kcap);
    }
    float wdot = vdot(lmh, xn, D) + kPriorBias;
    float pw = fm::softplus1(wdot);
    if (fwh) pw = float(double(pw) * kFwPriorWeight);
    F8 pwv = splat(pw);
    for (int i = 0; i < kVocab; i += 8) store(lg + i, fma(pwv, load(lpc + i), load(cap + i)));
    softmax208(lg, p);
  };
  alignas(32) float cap[kVocab];
  finish_head(hidden, d1, cap, logits, probs, false);
  // DECISION (w088): a third view of the same forward pass, the static head without the PPMd prior term
  // (softmax of the capped logits alone); the predictor gives it to the BITLSTM.
  softmax208(cap, freep);
  alignas(32) float lg2[kVocab];
  finish_head(xn2, d2, cap2, lg2, fwp, true);
  have_read = true;
}

// One NLMS-style step of the fast weights on the last read row (SPEC "Update", steps 1-7).
// DECISION: column updates are applied immediately (the spec's lazy application has the same
// arithmetic; 128 columns x D per update is cheap).
void Engine::fw_update(int y) {
  Impl& I = *m_;
  if (!I.have_read) return;
  if (y < 0 || y >= kVocab) fatal(194, "fw_update target out of range");
  // w402: skip fw_update + fwc on already-solved tokens (p_y >= 0.99); preserves scale/mom/weights.
  if (I.fwp[y] >= 0.99f) return;
  const int D = I.D, M = I.M;
#if TF_FWC
  for (int m = 0; m < I.fwc_nf; m++) {
    if (!kFwcTag) {
      const int16_t* pf = I.fwc + (size_t)I.fwc_slot[m] * D;
      prefetch(pf);
      prefetch(pf + 96);
    } else {
      prefetch(I.fwc_kt + (I.fwc_slot[m] & ~3u));
    }
  }
#endif
  // 1. gradient at the logits through the soft cap: (p - onehot) * (1 - (cap/15)^2)
  alignas(32) float gl[kVocab];
  for (int i = 0; i < kVocab; i += 8) {
    F8 t = load(I.cap2 + i) * splat(1.0f / kLogitCap);
    F8 dd = splat(1.0f) - t * t;
    store(gl + i, load(I.fwp + i) * dd);
  }
  {
    float t = I.cap2[y] * (1.0f / kLogitCap);
    float dd = 1.0f - t * t;
    gl[y] = (I.fwp[y] - 1.0f) * dd;
  }
  // 2. back through the unembedding: g = sum_k U[k] * gl[k] (skip negligible tail |gl[k]| < 2e-4)
  // Strip-tiled over 64-float strips of unemb_f ([strip][k][64]) with g[0..63] in 8 F8 regs.
  float* g = I.rows[0].fv;
  float* gx = I.rows[0].fg;
  const int nstrips = D / 64;
  uint8_t gl_idx[kVocab];
  int ngl = 0;
  for (int k = 0; k < kVocab; k++)
    if (std::fabs(gl[k]) >= 1e-4f) gl_idx[ngl++] = (uint8_t)k;
  for (int st = 0; st < nstrips; st++) {
    F8 a0 = zero(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    const float* ubase = I.unemb_f + (size_t)st * kVocab * 64;
    for (int j = 0; j < ngl; j++) {
      int k = gl_idx[j];
      F8 gk = splat(gl[k]);
      const float* u = ubase + (size_t)k * 64;
      a0 = fma(load(u), gk, a0);
      a1 = fma(load(u + 8), gk, a1);
      a2 = fma(load(u + 16), gk, a2);
      a3 = fma(load(u + 24), gk, a3);
      a4 = fma(load(u + 32), gk, a4);
      a5 = fma(load(u + 40), gk, a5);
      a6 = fma(load(u + 48), gk, a6);
      a7 = fma(load(u + 56), gk, a7);
    }
    float* gs = g + 64 * st;
    store(gs, a0);
    store(gs + 8, a1);
    store(gs + 16, a2);
    store(gs + 24, a3);
    store(gs + 32, a4);
    store(gs + 40, a5);
    store(gs + 48, a6);
    store(gs + 56, a7);
  }
  // 3. back through the RMS norm: gx = (g - xn2*m) * invr2, m = vdot(g, xn2)/D
  float m = vdot(g, I.xn2, D) / (float)D;
  F8 mv = splat(m), iv = splat(I.invr2);
  for (int i = 0; i < D; i += 8) store(gx + i, (load(g + i) - load(I.xn2 + i) * mv) * iv);
  // 4. feature second moments via lazy mom_scale *= 0.999, block mean RMS renewed every 16th update
  const float c1 = 1.0f - 0.999f;
  I.mom_scale *= 0.999;
  if (I.mom_scale < 1e-3) {
    const F8 ms = splat((float)I.mom_scale);
    for (int b = 0; b < kFwBlocks; b++) {
      float* mo = I.mom + (size_t)b * M;
      for (int j = 0; j < M; j += 8) store(mo + j, load(mo + j) * ms);
    }
    I.mom_scale = 1.0;
  }
  const float inv_ms = (float)(1.0 / I.mom_scale);
  const float sqrt_ms = (float)std::sqrt(I.mom_scale);
  for (int b = 0; b < kFwBlocks; b++) {
    float* mo = I.mom + (size_t)b * M;
    for (int s = 0; s < I.nsel[b]; s++) {
      float h = I.selh[b][s];
      mo[I.sel[b][s]] = mo[I.sel[b][s]] + ((c1 * h) * h) * inv_ms;
    }
  }
  if (I.fw_count % 16 == 0) {
    float* sq = (float*)I.rows[0].dots;
    for (int b = 0; b < kFwBlocks; b++) {
      const float* mo = I.mom + (size_t)b * M;
      for (int j = 0; j < M; j += 8) store(sq + j, vsqrt(load(mo + j)));
      I.mrms[b] = (vsum(sq, M) / (float)M) * sqrt_ms;
    }
  }
  // 5./6. preconditioned features and the joint NLMS step
  float sh[kFwBlocks][kFwTopK];
  float acc = 0.0f;
  for (int b = 0; b < kFwBlocks; b++) {
    float mr = I.mrms[b];
    for (int s = 0; s < I.nsel[b]; s++) {
      float h = I.selh[b][s];
      float den = (std::sqrt(I.mom[(size_t)b * M + I.sel[b][s]]) * sqrt_ms + 0.001f * mr) + 1e-12f;
      sh[b][s] = (h * mr) / den;
      acc = acc + h * sh[b][s];
    }
  }
  // DECISION (w049): SPEC's kappa (0.0015 + 0.0045 / (1 + n/8000)) times kFwLr = 0.35, and a leak:
  // the fast weights shrink by (1 - kFwLeak) per update (kept as a scale factor, the stored columns
  // are renormalised when it falls below 1e-3).  Measured on S15 (3 samples, fast-weight row alone,
  // replay of the engine's rows): SPEC's rule is 0.28% worse than the frozen head (the learner
  // overshoots), this one 0.65% better; see work/w049/NOTES.md.
  double kappa = kFwLr * I.fw_lr_mul * (0.0015 + 0.0045 / (1.0 + (double)I.fw_count / 8000.0));
  float step = (float)(kappa / (1.0 + (double)acc));
  I.fw_scale *= (1.0 - kFwLeak * I.fw_leak_mul);
  if (I.fw_scale < 1e-3) {
    const size_t n = (size_t)kFwBlocks * (size_t)M * (size_t)D;
    for (size_t i = 0; i < n; i++) I.fw[i] = float(I.fw[i] * I.fw_scale);
    I.fw_scale = 1.0;
  }
  const float inv = I.fw_scale != 1.0 ? float(1.0 / I.fw_scale) : 1.0f;
  // 7. column update: col = fnma(step*sh/scale, gx, col)
  for (int b = 0; b < kFwBlocks; b++) {
    float* fb = I.fw + (size_t)b * M * D;
    const int ns = I.nsel[b];
    for (int s = 0; s < ns; s++) {
      if (s + 2 < ns) {
        const float* pf = fb + (size_t)I.sel[b][s + 2] * D;
        prefetch(pf);
        prefetch(pf + 64);
        prefetch(pf + 128);
      }
      float* col = fb + (size_t)I.sel[b][s] * D;
      F8 cf = splat(step * sh[b][s] * inv);
      for (int i = 0; i < D; i += 8) store(col + i, fnma(cf, load(gx + i), load(col + i)));
    }
  }
#if TF_FWC
  if (I.fwc_nf > 0) {
    I.fwc_scale *= (1.0 - kFwcLeak);
    if (I.fwc_scale < 0.25) {
      const F8 scv = splat((float)I.fwc_scale);
      const size_t n = (size_t)kFwcSlots * (size_t)D;
      for (size_t i = 0; i < n; i += 8) store_i16x8(I.fwc + i, to_int_rne(to_float(load_i16_as_i32(I.fwc + i)) * scv));
      I.fwc_scale = 1.0;
    }
    I.fwc_vscale *= kFwcVDecay;
    if (I.fwc_vscale < 1e-3) {
      const float vs = (float)I.fwc_vscale;
      for (size_t i = 0; i < (size_t)kFwcSlots; i++) I.fwc_v[i] *= vs;
      I.fwc_vscale = 1.0;
    }
    const float inv = (float)(1.0 / I.fwc_scale) * kFwcQ;
    const float vinv = (float)(1.0 / I.fwc_vscale);
    const float vs = (float)I.fwc_vscale;
    int resolved[kFwcMaxF];
    bool is_new[kFwcMaxF];
    float pfs[kFwcMaxF];
    float acc_c = 0.0f;
    for (int m = 0; m < I.fwc_nf; m++) {
      is_new[m] = false;
      int s = (int)I.fwc_slot[m];
      if (kFwcTag) {
        uint32_t s0 = I.fwc_slot[m] & ~3u;
        s = -1;
        for (uint32_t i = 0; i < 4; i++)
          if (I.fwc_kt[s0 + i] == I.fwc_ktag[m]) { s = (int)(s0 + i); break; }
        if (s < 0) {
          uint32_t cand = s0;
          for (uint32_t i = 0; i < 4; i++) {
            if (I.fwc_kt[s0 + i] == 0) { cand = s0 + i; break; }
            if (I.fwc_v[s0 + i] < I.fwc_v[cand]) cand = s0 + i;
          }
          I.fwc_kt[cand] = I.fwc_ktag[m];
          I.fwc_v[cand] = vinv;
          s = (int)cand;
          is_new[m] = true;
        } else {
          I.fwc_v[s] = I.fwc_v[s] + vinv;
        }
      } else {
        I.fwc_v[s] = I.fwc_v[s] + vinv;
      }
      resolved[m] = s;
      float pre_f = 1.0f / (I.fwc_v[s] * vs + 1.0f);
      pfs[m] = pre_f;
      acc_c = acc_c + pre_f;
    }
    const float eff_lr = (float)(kFwcLr / (1.0 + (double)acc_c));
    const F8 lo = splat(-32767.0f), hi = splat(32767.0f), z = zero();
    for (int m = 0; m < I.fwc_nf; m++) {
      int16_t* col = I.fwc + (size_t)resolved[m] * D;
      F8 cf = splat(eff_lr * pfs[m] * I.fwc_sgn[m] * inv);
      if (is_new[m]) {
        for (int i = 0; i < D; i += 8) store_i16x8(col + i, to_int_rne(vmin(vmax(fnma(cf, load(gx + i), z), lo), hi)));
      } else {
        for (int i = 0; i < D; i += 8)
          store_i16x8(col + i, to_int_rne(vmin(vmax(fnma(cf, load(gx + i), to_float(load_i16_as_i32(col + i))), lo), hi)));
      }
    }
  }
#endif
  I.fw_count++;
}

// ============================================================================ block driver
void Engine::Impl::run_block(Row** rs, int B) {
  for (int b = 0; b < B; b++) embed(*rs[b]);
  Row* rd = rs[B - 1]->read ? rs[B - 1] : nullptr;
  if (rd && trace) std::memcpy(trace->x0.data(), rd->x0, sizeof(float) * D);
  for (int l = 0; l < NL; l++) {
    for (int b = 0; b < B; b++)
      if ((l & 1) == 0 && rs[b]->has_part) dm_freeze(*rs[b]);
    if (layers[l].window)
      win_layer(l, rs, B);
    else
      kda_layer(l, rs, B);
    if (l == NL - 1) {  // unread rows are done once the last mixer has advanced their state
      if (!rd) break;
      rs = &rs[B - 1];
      B = 1;
    }
    for (int b = 0; b < B; b++) dm_fold(*rs[b]);
    if (rd && trace) std::memcpy(&trace->sub[(size_t)2 * l * D], rd->f, sizeof(float) * D);
    mlp(l, rs, B);
    for (int b = 0; b < B; b++) dm_fold(*rs[b]);
    if (rd && trace) {
      std::memcpy(&trace->sub[(size_t)(2 * l + 1) * D], rd->f, sizeof(float) * D);
      std::memcpy(&trace->mlp_code[(size_t)l * M], rd->code, M);
    }
  }
}

void Engine::Impl::flush() {
  if (nq == 0) return;
  Row* rs[kMaxQueue];
  int64_t p0 = pos - nq;
  for (int b = 0; b < nq; b++) {
    setup_row(rows[b], qtok[b], qsc[b], qprior[b], p0 + b, false);
    rs[b] = &rows[b];
  }
  run_block(rs, nq);
  nq = 0;
}

// ============================================================================ public
TF_COLD Engine::Engine(const Container& c) : m_(new Impl(c)) {}
TF_COLD Engine::~Engine() = default;
const char* Engine::backend() { return simd::backend_name(); }
const Geometry& Engine::geometry() const { return m_->g; }
int Engine::hidden_size() const { return m_->D; }

void Engine::step(int token, const float* prior, const SideChannel& sc, float* probs, bool read) {
  Impl& I = *m_;
  if (token < 0 || token >= kEmbRows || sc.prev1 < 0 || sc.prev1 > kNoPred || sc.prev2 < 0 ||
      sc.prev2 > kNoPred || sc.match_byte < 0 || sc.match_byte > kNoMatch || sc.match_class < 0 ||
      sc.match_class >= kMatchClasses)
    fatal(194, "row input out of range");
  if (!read) {
#if TF_FWC
    for (int i = 6; i > 0; i--) I.tok_hist[i] = I.tok_hist[i - 1];
    I.tok_hist[0] = (uint16_t)token;
#endif
    I.qtok[I.nq] = token;
    I.qsc[I.nq] = sc;
    std::memcpy(I.qprior[I.nq], prior, sizeof(float) * kVocab);
    I.nq++;
    I.pos++;
    I.have_read = false;
    if (I.nq == kMaxQueue) I.flush();
    return;
  }
  // the read row joins the queued unread rows as the last row of one block
  Row* rs[kMaxQueue];
  int64_t p0 = I.pos - I.nq;
  int B = I.nq + 1;
  for (int b = 0; b < I.nq; b++) {
    I.setup_row(I.rows[b], I.qtok[b], I.qsc[b], I.qprior[b], p0 + b, false);
    rs[b] = &I.rows[b];
  }
  Row& r = I.rows[I.nq];
  I.setup_row(r, token, sc, prior, I.pos, true);
  rs[I.nq] = &r;
  I.nq = 0;
  I.pos++;
  if (I.trace) {
    I.trace->x0.resize(I.D);
    I.trace->sub.resize((size_t)2 * I.NL * I.D);
    I.trace->mlp_code.resize((size_t)I.NL * I.M);
    I.trace->final_read.resize(I.D);
  }
  I.run_block(rs, B);
  I.head(r, probs);
#if TF_FWC
  for (int i = 6; i > 0; i--) I.tok_hist[i] = I.tok_hist[i - 1];
  I.tok_hist[0] = (uint16_t)token;
#endif
}

void Engine::flush() { m_->flush(); }

// DECISION (w107): census pages form a distinct, near-template block. Snapshotting the global
// fast-weight head at bounds.census, halving its scale, resetting fw_count and boosting lr x2 /
// leak x3 lets the head specialise rapidly to census stubs and state/county clusters without
// polluting the articles behind bounds.image (where the snapshot is restored).
TF_COLD void Engine::fw_enter_census() {
  Impl& I = *m_;
  if (I.fw_in_census) return;
  const size_t bytes = (size_t)kFwBlocks * (size_t)I.M * (size_t)I.D * sizeof(float);
  I.fw_saved = (float*)std::malloc(bytes);
  if (!I.fw_saved) fatal(190, "oom");
  std::memcpy(I.fw_saved, I.fw, bytes);
  I.fw_saved_scale = I.fw_scale;
  I.fw_saved_count = I.fw_count;
  I.fw_in_census = true;
  I.fw_scale *= 0.5;
  I.fw_count = 0;
  I.fw_lr_mul = 2.0;
  I.fw_leak_mul = 3.0;
}

TF_COLD void Engine::fw_leave_census() {
  Impl& I = *m_;
  if (!I.fw_in_census) return;
  const size_t bytes = (size_t)kFwBlocks * (size_t)I.M * (size_t)I.D * sizeof(float);
  if (I.fw_saved) {
    std::memcpy(I.fw, I.fw_saved, bytes);
    std::free(I.fw_saved);
    I.fw_saved = nullptr;
  }
  I.fw_scale = I.fw_saved_scale;
  I.fw_count = I.fw_saved_count;
  I.fw_lr_mul = 1.0;
  I.fw_leak_mul = 1.0;
  I.fw_in_census = false;
}

TF_COLD void Engine::begin_article(int rope_offset, int group) {
  Impl& I = *m_;
  I.flush();
  // Cross-page continuation (w185, work/w185/NOTES.md): a page that continues a run of related
  // pages (same group, given by the driver) keeps the last tiles of the previous page's K/V and
  // continues its rotary phase; everything else starts fresh as before.
  const int64_t cont = I.rope_off + I.pos;
  const bool keep = I.carry && group >= 0 && group == I.group && rope_offset == 0 && I.pos >= I.carry &&
                    cont < (int64_t(1) << 16);
  const int old = I.retained;
  I.retained = 0;
  if (keep) {
    const int64_t start = (I.pos & ~int64_t(15)) - I.carry;
    alignas(32) int8_t tmp[2 * Impl::kCarry * 64];
    for (int layer = 0; layer < I.nwin; ++layer) {
      int8_t* k = I.rings + 2 * (size_t)layer * kern::ring_bytes(I.W);
      int8_t* v = k + kern::ring_bytes(I.W);
      for (int dir = 0; dir < 2; ++dir) {  // save every tile first, then write them to the front
        auto move = [dir](int8_t* ring, int8_t* saved, size_t len) {
          if (dir == 0) std::memcpy(saved, ring, len); else std::memcpy(ring, saved, len);
        };
        for (int i = 0; i < I.carry; i += 16) {
          const int slot = dir ? i : old + (int)((start + i) & (I.g.window - 1));
          move(k + (size_t)slot * 64, tmp + i * 64, 16 * 64);
#if defined(TF_AVX2)
          for (int q = 0; q < 4; ++q) move(v + ((size_t)q * I.W + slot) * 16, tmp + (I.carry + i) * 64 + q * 256, 256);
#else
          move(v + (size_t)slot * 64, tmp + (I.carry + i) * 64, 16 * 64);
#endif
        }
      }
    }
    I.retained = I.carry;
  }
  I.group = group;
#if TF_KDA_CARRY_MILLI > 0
  if (keep) {
    const size_t nS = (size_t)I.NKH * 4096;
    const size_t nConv = 3 * 4 * (size_t)I.KH;
    const F8 gv = splat(TF_KDA_CARRY_MILLI / 1000.0f);
    for (int k = 0; k < I.nkda; ++k) {
      float* S0 = I.kS + I.kstride * (size_t)k;
      for (size_t i = 0; i < nS; i += 8) store(S0 + i, load(S0 + i) * gv);
      std::memset(S0 + nS, 0, sizeof(float) * nConv);
    }
  } else {
    std::memset(I.kS, 0, sizeof(float) * I.kstride * I.nkda);
  }
#else
  std::memset(I.kS, 0, sizeof(float) * I.kstride * I.nkda);
#endif
  I.pos = 0;
  I.rope_off = I.retained ? cont : rope_offset;
  I.have_read = false;
#if TF_FWC
  for (int i = 0; i < 7; i++) I.tok_hist[i] = kNoPred;
#endif
}

const float* Engine::last_logits() const { return m_->logits; }
const float* Engine::last_hidden() const { return m_->hidden; }
#if SEMCACHE_CATKEY
const float* Engine::layer_key() const { return m_->layer_key.data(); }
#endif
const float* Engine::last_key() const { return m_->key; }
const float* Engine::fw_probs() const { return m_->fwp; }
const float* Engine::free_probs() const { return m_->freep; }
int64_t Engine::position() const { return m_->pos; }
void Engine::set_trace(Trace* t) { m_->trace = t; }

TF_COLD void Engine::token_row(int token, const SideChannel& sc, float* out) const {
  Impl& I = const_cast<Impl&>(*m_);
  static const float zp[kVocab] = {0};
  Row& r = I.rows[kMaxQueue - 1];
  I.setup_row(r, token, sc, zp, 0, false);
  I.embed(r);
  std::memcpy(out, r.x0, sizeof(float) * I.D);
}

}  // namespace tf
