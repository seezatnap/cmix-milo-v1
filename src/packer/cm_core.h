// cm_core.h - the stage-2 codec: an x86-64-aware context mixer plus a
// carry-less binary arithmetic coder (SPEC ch.13 "The stage-2 codec" up to
// "Warm-up").  Freestanding and header-only: the host pack tool and the
// stage-2 stub include this one file, so encoder and decoder are mirror
// images by construction.  Integer arithmetic only.  Platform assumptions:
// arithmetic right shift of negative integers, truncating division, little
// endian (the latter only for the stub; the model itself is byte-exact).
//
// Where the spec gives only prose ("the exact packing follows the source")
// the packing below is our own; it is self-consistent, which is all that
// matters because nothing outside this packer reads the stream.  Decisions
// that deviate from the spec on purpose are marked "Decision:".
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "packer/x86p.h"
#include "packer/x86t.h"

// System headers only at file scope (never inside the namespaces below).
#if !defined(__x86_64__) && defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define PK_MIX_NEON 1
#endif

namespace packer {
namespace cm {

// ---------------------------------------------------------------- params
// Tuned values from SPEC "Parameters" unless noted.
enum : uint32_t {
  kMaxN = 1u << 22,        // max image / warm-up length.  Decision: 4 MiB
                           // instead of 2 MiB (our linked image may grow).
  kJmapN = kMaxN + 4096,   // jump map with margin
};
enum : int {
  kRM = 16,                // run/byte-history slots: 2^16 x 8 bytes
                           // (2^20 measured: no gain)
  kNCtx = 47,              // defined contexts (slots 0..46)
  kNInMax = kNCtx * 5 + 4, // mixer inputs at most
  kNInPad = (kNInMax + 15) & ~15,  // padded to a multiple of 16 (SIMD)
  kJW = 1024,              // jump window (jtw 10)
  kJB = 128,               // near/far split (jtb 7)
};
static const int kW2Init = 65536 / 10; // second-layer initial weight

// Model profiles (stored in the stage-2 descriptor, so a package says how it
// was coded).  "max" is the full spec model; "fast" trades a few per cent of
// stream for a several times faster unpack (see the measurements at
// kProfiles).
struct Profile {
  bool enhanced;
  uint8_t nctx;
  uint8_t ctx[kNCtx];  // slots (0..37, the order of ComputeContexts) in use
  uint16_t mix;        // bit m: first-layer mixer m (0..8) in use
  uint8_t in;          // per-context inputs besides the slow map: 1 fast map,
                       // 2 single-value copy, 4 run, 8 byte history
  uint8_t jt;          // jump-target input
  uint8_t quick;       // lean per-bit path (profile "quick", see PQuick):
                       // bit 0 on, 2 second mixer, 4 second APM, 8 fast map
};

// Table sizes, derived from the image length (CfgFor), so a small image
// does not pay for the spec's 1.5 GiB (2^29 nodes, 2^25-entry match tables,
// 2^18-row mixer).  Both sides derive the same values from image_len, which
// the header carries unchanged in the full and the cut package.
struct Cfg {
  uint8_t sh;    // hash table 2^sh two-byte nodes            (spec 29)
  uint8_t mmb;   // match tables 2^mmb positions each         (spec 25)
  uint8_t smb;   // structural-match table 2^smb positions     (spec 20)
  uint8_t m8b;   // mixer 8: 2^m8b hash rows x 8 bit positions (spec 15)
};

// Measured on a 493,184-byte x86-64 image (stream bytes / peak RSS of the
// host encoder; spec sizes = 104,888 B / 1,462 MiB):
//   match 2^21, struct 2^18, mixer-8 2^12 rows : +0.10%, 1,096 MiB (hash 2^29)
//   hash 2^26: +0.22% 200 MiB   2^24: +1.1% 104 MiB   2^23: +2.3% 88 MiB
//   hash 2^22: +4.2%  80 MiB    2^21: +6.6%  76 MiB   2^20: +9.4% 74 MiB
// Knee: hash = 2^(ceil(log2 n) + 7) nodes (~1 KiB of table per 2 image
// bytes), match tables ~4 entries per byte, mixer-8 rows ~n/128.  For an
// 0.8 MB image: hash 2^27 (256 MiB), match 2^22, struct 2^20, mixer 2^13.
static inline Cfg CfgFor(uint32_t n) {
  int lg = 0;
  while (lg < 31 && (1u << lg) < n) lg++;
  auto clamp = [](int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; };
  Cfg c;
  c.sh = uint8_t(clamp(lg + 7, 18, 29));
  c.mmb = uint8_t(clamp(lg + 2, 16, 25));
  c.smb = uint8_t(clamp(lg + 1, 14, 20));
  c.m8b = uint8_t(clamp(lg - 7, 9, 15));
  return c;
}

// Profile 0 "max": every context, mixer and input.  Profile 1 "fast": the
// context subset found by greedy backward elimination (4 at a time, then 2;
// on a 200 KB slice of a 493 KB x86-64 image), all mixers and inputs.
// Curve on the whole 493 KB image (stream bytes, host encoder CPU time;
// int16 mixer, nibble lines; slots as in ComputeContexts):
//   38 ctx 105,064 B 1.00x | 22 +1.05% 0.57x | 18 +1.83% 0.46x (fast)
//   14 +3.01% 0.38x | 10 +5.16% 0.33x | 8 +6.5% 0.26x
// Other levers at 14 contexts: per-context inputs slow+bh only +2.3% for
// 0.80x; no jump-target input +1.6% for 0.91x; without mixer 8 +0.4%.
// Floor: one context, one mixer, slow map only is still 0.08x of max.
enum { kProfileMax = 0, kProfileFast = 1, kProfileQuick = 2, kProfileEnhanced = 3, kNumProfiles = 4 };
static constexpr uint8_t kFastCtx[] = {5, 9, 10, 11, 12, 13, 15, 17, 19, 20, 24, 26, 27, 31, 32, 33, 35, 36};
// Profile 2 "quick" (lean path, PQuick).  Measured on the 493 KB image
// (stream vs max 105,064 B; host CPU s on the Mac, x ~4.3 = VM s for 0.85 MB):
//   8 ctx, 1 mixer, 1 APM            123,472 +17.5%  0.43 s
//   10 ctx + 2nd mixer               120,724 +14.9%  0.54 s
//   + jump input                     118,387 +12.7%  0.71 s
//   + run input            (chosen)  115,814 +10.2%  0.98 s
//   + byte-history input             114,882  +9.3%  1.15 s
//   + fast map, 2nd APM              114,169  +8.7%  1.28 s
static constexpr uint8_t kQuickCtx[] = {9, 13, 15, 17, 20, 24, 31, 32, 33, 36};
// Profile 0 "max" (w045): slots 38-46 added (field-value dictionaries,
// per-register displacement and opcode history, instruction two back), and
// eight slots dropped that the larger set made redundant (1, 3, 15, 18, 25:
// dropping each alone helped; 0, 30, 35: each worth < 10 B).  Measured on the
// 679,272-byte gcc-13 image: 210,643 -> 205,755 B of stream with the
// big-endian fields, one more context than before.
static constexpr uint8_t kMaxCtx[] = {2,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 16, 17, 19, 20, 21, 22, 23, 24,
                                  26, 27, 28, 29, 31, 32, 33, 34, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46};
// A stub is built for one profile: the hashing code of slots that profile
// does not use is compiled out (stage-2 size counts twice in the score).
#if defined(PACKER_STUB_PROFILE)
static constexpr bool SlotUsed(int slot) {
  const uint8_t* l = PACKER_STUB_PROFILE == 2 ? kQuickCtx : PACKER_STUB_PROFILE == 1 ? kFastCtx : kMaxCtx;
  int n = PACKER_STUB_PROFILE == 2 ? int(sizeof(kQuickCtx)) : PACKER_STUB_PROFILE == 1 ? int(sizeof(kFastCtx))
                                                                                       : int(sizeof(kMaxCtx));
  for (int i = 0; i < n; i++)
    if (l[i] == slot) return true;
  return false;
}
#define PK_CASE(n) \
  case n:          \
    if (!SlotUsed(n)) break;
#else
#define PK_CASE(n) case n:
#endif
static inline Profile ProfileById(uint32_t id) {
  Profile p;
  p.enhanced = id == kProfileEnhanced;
  p.mix = 0x1FF;
  p.in = 15;
  p.jt = 1;
  p.quick = 0;
  if (id == kProfileQuick) {
    p.nctx = uint8_t(sizeof(kQuickCtx));
    for (int i = 0; i < p.nctx; i++) p.ctx[i] = kQuickCtx[i];
    p.mix = 1;
    p.in = 4;
    p.jt = 1;
    p.quick = 3;
  } else if (id == kProfileFast) {
    p.nctx = uint8_t(sizeof(kFastCtx));
    for (int i = 0; i < p.nctx; i++) p.ctx[i] = kFastCtx[i];
  } else {
    p.nctx = uint8_t(sizeof(kMaxCtx));
    for (int i = 0; i < p.nctx; i++) p.ctx[i] = kMaxCtx[i];
  }
  return p;
}

// ---------------------------------------------------------------- hashes
// In the stub (size counts twice in the score) the hashes are calls; on the
// host they inline.  Pure functions, so the results are identical.
// PACKER_STUB_FAST (with gcc): the two per-bit functions are compiled at
// -O2 inside the size-optimised stub and the helpers inline into them.  Pure
// code-generation choices: the results are identical in every variant.
#if defined(PACKER_STUB) && !defined(PACKER_STUB_FAST)
#define PK_SMALL __attribute__((noinline))
#else
#define PK_SMALL inline
#endif
#if defined(PACKER_STUB_FAST) && defined(__GNUC__) && !defined(__clang__)
#define PK_HOT __attribute__((optimize("O2")))
#else
#define PK_HOT
#endif
static PK_SMALL uint32_t Hash2(uint32_t a, uint32_t b) {
  uint32_t h = a * 2654435761u + b * 2246822519u + 0x9E3779B1u;
  h ^= h >> 15;
  h *= 2246822519u;
  h ^= h >> 13;
  return h;
}
static PK_SMALL uint32_t Hash3(uint32_t a, uint32_t b, uint32_t c) { return Hash2(Hash2(a, b), c); }
// Context hash with the formula id hashed in (all contexts share one table).
static PK_SMALL uint32_t HC(uint32_t id, uint32_t a) { return Hash2(0xC0DE0000u + id, a); }
static PK_SMALL uint32_t HC(uint32_t id, uint32_t a, uint32_t b) { return Hash3(0xC0DE0000u + id, a, b); }
static PK_SMALL uint32_t HC(uint32_t id, uint32_t a, uint32_t b, uint32_t c) {
  return Hash2(Hash3(0xC0DE0000u + id, a, b), c);
}

// ------------------------------------------------------- stretch / squash
struct Logistic {
  int16_t st[4096];
  static PK_SMALL int Squash(int d) {
    static const int16_t t[33] = {1,    2,    3,    6,    10,   16,   27,   45,   73,
                                  120,  194,  310,  488,  747,  1101, 1546, 2047, 2549,
                                  2994, 3348, 3607, 3785, 3901, 3975, 4022, 4050, 4068,
                                  4079, 4085, 4089, 4092, 4093, 4094};
    if (d > 2047) return 4095;
    if (d < -2047) return 0;
    int w = d & 127;
    int i = (d >> 7) + 16;
    return (t[i] * (128 - w) + t[i + 1] * w + 64) >> 7;
  }
  void Init() {
    int pi = 0;
    for (int d = -2047; d <= 2047; d++) {
      int v = Squash(d);
      while (pi <= v && pi < 4096) st[pi++] = int16_t(d);
    }
    while (pi < 4096) st[pi++] = 2047;
  }
  int Stretch(int p12) const { return st[p12]; }
};

// Adaptive probability with a confidence count: p moves toward the target
// by (target-p)/(n+2), n counts up to a limit.
struct AMap {
  uint16_t p, n;
};
// Decision (speed): the spec divides by (n+2); we multiply by a reciprocal
// table rt[n] = 65536/(n+2) and shift, truncating toward zero like the
// division (flooring instead biases p downward: measured +1% size).  Divisions were ~80 per coded bit and dominated the run time; the
// size effect is noise (measured).  |(target-p)*rt| < 2^31, and the result
// stays in [0, 65535] because rt[n] <= 32768.
enum { kRtN = 8194 };
static PK_SMALL void AMapUpdate(AMap* m, int y, int limit, const uint16_t* rt) {
  int target = y ? 65535 : 0;
  int p = m->p;
  int d = (target - p) * int(rt[m->n]);
  p += d >= 0 ? (d >> 16) : -((-d) >> 16);  // truncate toward zero (floor: +1% size)
  m->p = uint16_t(p);
  if (m->n < limit) m->n++;
}

// ------------------------------------------------- first-layer mixer math
// int16 inputs (stretch, |x| <= 2047) and int16 weights (16384 = 1.0, stored
// minus the implicit initial weight).  Exact integer semantics, identical in
// the AVX2, NEON and scalar versions (n is a multiple of 16):
//   Dot = sum over pairs of (x[2i]*w[2i] + x[2i+1]*w[2i+1]) >> 8
//         (no overflow: |pair| < 2^27, |sum| < 2^26; addition is exact, so
//         the order of the additions does not matter)
//   Upd: w = saturate16(w + ((x*e + 0x4000) >> 15))   (= pmulhrsw + paddsw;
//         NEON vqrdmulh equals it because |x| < 32768)
// Decision (speed): the spec's mixer is int32 weights with int64 sums,
// which do not vectorise; this one does (16 lanes per AVX2 instruction).
// The stub requires AVX2 (the main program does anyway).
// AVX2 without any intrinsics header: <immintrin.h> drags in mm_malloc.h /
// <stdlib.h>, which a freestanding build does not have (gcc 13).  GCC and
// clang vector extensions plus the two builtins below, which both compilers
// provide under these names (they are what their _mm256_madd_epi16 and
// _mm256_mulhrs_epi16 expand to).  The saturating add is written with plain
// vector operations (clang has no __builtin_ia32_paddsw256 any more).
#if defined(__x86_64__) && (defined(__AVX2__) || defined(PACKER_STUB))
#define PK_MIX_AVX2 1
#define PK_TGT __attribute__((target("avx2")))
typedef short pk_v16hi __attribute__((vector_size(32)));
typedef int pk_v8si __attribute__((vector_size(32)));
typedef short pk_v16hi_u __attribute__((vector_size(32), aligned(2), may_alias));
#elif defined(PK_MIX_NEON)
#define PK_TGT
#else
#define PK_TGT
#endif

static PK_TGT inline int MixDot(const int16_t* x, const int16_t* w, int n) {
#if defined(PK_MIX_AVX2)
  pk_v8si acc = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int i = 0; i < n; i += 16) {
    pk_v16hi a = *(const pk_v16hi_u*)(x + i), b = *(const pk_v16hi_u*)(w + i);
    pk_v8si p = (pk_v8si)__builtin_ia32_pmaddwd256(a, b);  // pair sums, exact
    acc += p >> 8;
  }
  return acc[0] + acc[1] + acc[2] + acc[3] + acc[4] + acc[5] + acc[6] + acc[7];
#elif defined(PK_MIX_NEON)
  int32x4_t acc = vdupq_n_s32(0);
  for (int i = 0; i < n; i += 8) {
    int16x8_t a = vld1q_s16(x + i), b = vld1q_s16(w + i);
    int32x4_t lo = vmull_s16(vget_low_s16(a), vget_low_s16(b));
    int32x4_t hi = vmull_high_s16(a, b);
    acc = vaddq_s32(acc, vshrq_n_s32(vpaddq_s32(lo, hi), 8));
  }
  return vaddvq_s32(acc);
#else
  int acc = 0;
  for (int i = 0; i < n; i += 2) acc += (int(x[i]) * w[i] + int(x[i + 1]) * w[i + 1]) >> 8;
  return acc;
#endif
}

static PK_TGT inline void MixUpd(const int16_t* x, int16_t* w, int n, int e) {
#if defined(PK_MIX_AVX2)
  pk_v16hi ev = {short(e), short(e), short(e), short(e), short(e), short(e), short(e), short(e),
                 short(e), short(e), short(e), short(e), short(e), short(e), short(e), short(e)};
  const pk_v16hi kMax = {32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767,
                         32767, 32767, 32767, 32767, 32767, 32767, 32767, 32767};
  for (int i = 0; i < n; i += 16) {
    pk_v16hi_u* wp = (pk_v16hi_u*)(w + i);
    pk_v16hi a = *wp;
    pk_v16hi d = __builtin_ia32_pmulhrsw256(*(const pk_v16hi_u*)(x + i), ev);  // (x*e+0x4000)>>15
    // saturating a + d: wrap-around add, then fix the lanes that overflowed
    // (a, d same sign, sum of the other sign) to 32767 / -32768.
    pk_v16hi s = (pk_v16hi)((unsigned short __attribute__((vector_size(32))))a +
                            (unsigned short __attribute__((vector_size(32))))d);
    pk_v16hi ovf = ((a ^ s) & (d ^ s)) >> 15;   // -1 where overflowed
    pk_v16hi sat = kMax ^ (a >> 15);            // 32767 if a >= 0, -32768 if a < 0
    *wp = (s & ~ovf) | (sat & ovf);
  }
#elif defined(PK_MIX_NEON)
  int16x8_t ev = vdupq_n_s16(int16_t(e));
  for (int i = 0; i < n; i += 8) {
    int16x8_t d = vqrdmulhq_s16(vld1q_s16(x + i), ev);
    vst1q_s16(w + i, vqaddq_s16(vld1q_s16(w + i), d));
  }
#else
  for (int i = 0; i < n; i++) {
    int v = w[i] + ((int(x[i]) * e + 0x4000) >> 15);
    w[i] = int16_t(v > 32767 ? 32767 : v < -32768 ? -32768 : v);
  }
#endif
}

// ----------------------------------------------------- memory provider
struct Mem {
  void* (*alloc)(size_t bytes, void* ctx);  // must return zeroed memory
  void* ctx;
};

// ---------------------------------------------------------------- model
class Model {
 public:
  // Returns false if memory is unavailable.
  bool Init(const Mem& mem, const Cfg& cfg, const Profile& prof);

  // Probability of a 1 for the next bit, 16-bit scale (16..65520).
  int P();
  void Update(int y);

  // Warm-up over data the unpacker holds (stage-2 flat image, its code part
  // already address-transformed for base 0x10000000), then reset for the
  // image (SPEC "Warm-up").  code_len bytes from offset 0 are one code range.
  void Warmup(const uint8_t* d, uint32_t n, uint32_t code_len, uint32_t delta);
  // Start the image (also used without warm-up).
  void BeginImage();

  uint32_t pos() const { return pos_; }

 private:
  // Profile 3 records the improved max model in the existing descriptor.
  // The host also reads already packed images using their original model.
  bool Enhanced() const {
#ifdef PACKER_STUB_PROFILE
    return PACKER_STUB_PROFILE == kProfileEnhanced;
#else
    return pr_.enhanced;
#endif
  }
  void ByteDone(int c);
  void NextByte();      // steps 9-13 of the per-byte bookkeeping
  void ComputeContexts();
  void JumpSetup();
  void JumpByteWeights();
  void JumpAfter(int c);
  int ExtRole() const;
  int RoleClass() const;
  uint32_t Key() const;
  int JClass(int64_t t, int64_t f) const;

  Logistic lg_;
  Cfg cfg_;
  Profile pr_;
  int nin_;      // mixer inputs in use (padded to 16 with zeros)
  int w0_;       // implicit initial first-layer weight
  uint16_t rt_[kRtN];
  X86Parser px_;
  // per-byte history
  uint8_t* hist_;
  uint32_t pos_;
  uint32_t c4_, c8_, wordh_, field_;
  uint8_t lastd8_[16];   // last 8-bit displacement per base register
  uint16_t lastop_[8];   // opcode of the last instruction per ModRM reg field
  int c0_, bp_;
  // code ranges
  CodeRange rng_[kMaxRanges];
  int nrng_;
  int rstate_;  // 0 waiting, 1 done, -1 gave up, 2 fixed (warm-up)
  int incode_;
  uint32_t delta_;
  int cur_range_;
  // shared hash table
  uint8_t* ht_;             // 16-byte lines: check + 15 nibble states
  uint8_t* line_[kNCtx];
  uint8_t* node_[kNCtx];
  void LookupLines();
  int PQuick();
  void QuickRunInputs(int i, int rc, uint32_t c0, int sh, int* x);
  int JumpInput(uint32_t c0);
  void UQuick(int y);
  uint32_t base_[kNCtx];
  // state maps
  AMap* sms_;   // [kNCtx][4096]
  AMap* smf_;
  // run / byte history
  uint64_t* rs_;           // 2^kRM slots
  uint32_t rslot_[kNCtx];
  uint64_t rval_[kNCtx];   // slot content if valid else 0
  AMap* rmap_;             // [kNCtx][1024]
  AMap* bhmap_;            // [kNCtx][2048]
  int ridx_[kNCtx];        // run map index used (-1 none)
  int rpb_[kNCtx];
  int bhidx_[kNCtx];
  int sidx_[kNCtx];
  // match models
  uint32_t* mmt_[2];
  uint32_t mptr_[2], mlen_[2];
  AMap mmap_[2][64];
  int mmidx_[2], mmpb_[2];
  // structural match / indirect / last-field
  uint32_t* smt_;
  int spred_;
  uint16_t* ind_;
  uint32_t ind_idx_;
  uint8_t lastf_[1024][8];
  // jump-target model
  uint8_t* jmap_;
  uint32_t jhs_[5], jhn_[11];
  int jmode_;        // 0 none, 1 short field, 2 near field
  int64_t jf_;       // field position (first byte)
  uint8_t jcls_[2 * kJW + 1];
  uint8_t jscls_[256];
  uint64_t jcw_[11];
  uint64_t jtree_[512];
  int jinput_;
  // mixers
  int16_t x_[kNInPad];
  int16_t* mw_[10];  // weights minus w0_; mixer 9 == mixer 3
  uint32_t mrow_[10];
  int mst_[10], mp_[10];
  int32_t* w2_;
  uint32_t w2row_;
  int x2_[11];
  int pm_;
  // APMs
  uint16_t* apm_[4];
  uint32_t actx_[4];
  int aidx_[4];
  int pfinal_;
  int sumx_;
  int conf_;
  int rag_;
};

// =================================================================== impl

static inline void* Alloc(const Mem& m, size_t n) { return m.alloc(n, m.ctx); }

inline bool Model::Init(const Mem& mem, const Cfg& cfg, const Profile& prof) {
  lg_.Init();
  cfg_ = cfg;
  pr_ = prof;
  if (pr_.nctx < 1 || pr_.nctx > kNCtx) return false;
  {
    int per = 1 + (pr_.in & 1) + ((pr_.in >> 1) & 1) + ((pr_.in >> 2) & 1) + ((pr_.in >> 3) & 1);
    int qper = 1 + ((pr_.quick & 8) ? 1 : 0) + ((pr_.in >> 2) & 1) + ((pr_.in >> 3) & 1);
    int n = pr_.quick ? pr_.nctx * qper + 2 + (pr_.jt ? 1 : 0)
                      : pr_.nctx * per + 2 + (pr_.jt ? 1 : 0) + 1;
    nin_ = (n + 15) & ~15;
    w0_ = 3 * 16384 / n;  // initial weights sum to ~3 (spec: 194 x 1/64)
  }
  const int nc = pr_.nctx;
  for (int i = 0; i < kRtN; i++) rt_[i] = uint16_t(65536 / (i + 2));
  // One zeroed block for all tables (one mapping in the stub: smaller code,
  // one failure check).  Every size is a multiple of 64 bytes.
  const size_t kSz[] = {
      kMaxN,                                    // hist_
      (size_t(1) << cfg.sh) * 2,                // ht_
      sizeof(AMap) * nc * 4096,                 // sms_
      sizeof(AMap) * nc * 4096,                 // smf_
      sizeof(uint64_t) << kRM,                  // rs_
      sizeof(AMap) * nc * 1024,                 // rmap_
      sizeof(AMap) * nc * 2048,                 // bhmap_
      sizeof(uint32_t) << cfg.mmb,              // mmt_[0]
      sizeof(uint32_t) << cfg.mmb,              // mmt_[1]
      sizeof(uint32_t) << cfg.smb,              // smt_
      sizeof(uint16_t) << 16,                   // ind_
      kJmapN,                                   // jmap_
      sizeof(int32_t) * 12 * 65536,             // w2_
      (sizeof(int16_t) * nin_ * 8) << cfg.m8b,  // mw_[8]  (rows of nin_: compact,
      sizeof(int16_t) * nin_ * 4096 * 8,        // mw_[0..7] cache-friendly)
      sizeof(uint16_t) * 33 * 256,              // apm_[0]
      sizeof(uint16_t) * 33 * 4096,             // apm_[1]
      sizeof(uint16_t) * 33 * 8192,             // apm_[2]
      sizeof(uint16_t) * 33 * 65536,            // apm_[3]
  };
  size_t total = 0;
  for (size_t s : kSz) total += s;
  uint8_t* p = (uint8_t*)Alloc(mem, total);
  if (!p) return false;
  void** dst[] = {(void**)&hist_,   (void**)&ht_,     (void**)&sms_,    (void**)&smf_,
                  (void**)&rs_,     (void**)&rmap_,   (void**)&bhmap_,  (void**)&mmt_[0],
                  (void**)&mmt_[1], (void**)&smt_,    (void**)&ind_,    (void**)&jmap_,
                  (void**)&w2_,     (void**)&mw_[8],  (void**)&mw_[0],  (void**)&apm_[0],
                  (void**)&apm_[1], (void**)&apm_[2], (void**)&apm_[3]};
  for (int i = 0; i < 19; i++) {
    *dst[i] = p;
    p += kSz[i];
  }
  for (int m = 1; m < 8; m++) mw_[m] = mw_[m - 1] + size_t(nin_) * 4096;
  mw_[9] = mw_[3];
  static const uint32_t an[4] = {256, 4096, 8192, 65536};

  // State maps: p = (2*n1+1)/(2*(n0+n1)+2), count 0.
  for (int c = 0; c < nc; c++)
    for (int j = 0; j < 4096; j++) {
      int s = j & 255, n0 = s >> 4, n1 = s & 15;
      uint16_t p = uint16_t(((2 * n1 + 1) * 65536) / (2 * (n0 + n1) + 2));
      sms_[c * 4096 + j].p = smf_[c * 4096 + j].p = p;
    }
  // Run maps: 32768 + 2000 * bits 3..7 of the index, capped at 64000.
  for (int c = 0; c < nc; c++)
    for (int j = 0; j < 1024; j++) {
      int v = 32768 + 2000 * ((j >> 3) & 31);
      rmap_[c * 1024 + j].p = uint16_t(v > 64000 ? 64000 : v);
    }
  for (int j = 0; j < nc * 2048; j++) bhmap_[j].p = 32768;
  // Match confidence: Decision: distinct length codes 0..19 (the spec's
  // code reuses 12..15 for long matches, which aliases them with short
  // ones); initial confidence rises with the length code.
  for (int k = 0; k < 2; k++)
    for (int j = 0; j < 64; j++) {
      int lc = j >> 1;
      mmap_[k][j].p = uint16_t(65535 - 32768 / (lc + 1));
      mmap_[k][j].n = 0;
    }
  for (int i = 0; i < 4; i++)
    for (uint32_t c = 0; c < an[i]; c++)
      for (int j = 0; j < 33; j++) apm_[i][c * 33 + j] = uint16_t(Logistic::Squash((j - 16) * 128) * 16);
  for (int i = 0; i < 5; i++) jhs_[i] = 0;
  for (int i = 0; i < 11; i++) jhn_[i] = 0;
  for (int i = 0; i < 1024; i++)
    for (int j = 0; j < 8; j++) lastf_[i][j] = 0;
  pos_ = 0;
  c4_ = c8_ = wordh_ = field_ = 0;
  for (int i = 0; i < 16; i++) lastd8_[i] = 0;
  for (int i = 0; i < 8; i++) lastop_[i] = 0;
  mptr_[0] = mptr_[1] = mlen_[0] = mlen_[1] = 0;
  spred_ = 0;
  incode_ = 0;
  delta_ = 0;
  cur_range_ = -1;
  jmode_ = 0;
  px_.Reset();
  nrng_ = 0;
  rstate_ = 0;
  return true;
}

inline int Model::ExtRole() const {
  if (!incode_) return 9;
  if (px_.role == kRoleOp && px_.op >= 0x400) return 8;
  return px_.role;
}
inline int Model::RoleClass() const {
  int r = ExtRole();
  if (r <= 5) return r;
  int fi = px_.idx > 3 ? 3 : px_.idx;
  if (r == 6) return 6 + fi;
  if (r == 7) return 10 + fi;
  return r == 8 ? 14 : 15;
}
inline uint32_t Model::Key() const {
  uint32_t ri = uint32_t(ExtRole()) * 8 + (px_.idx > 7 ? 7 : px_.idx);
  return (ri << 20) | (uint32_t(px_.op) << 9) | px_.modrm;
}

inline void Model::BeginImage() {
  pos_ = 0;
  px_.Reset();
  nrng_ = 0;
  rstate_ = 0;
  // Decision: the spec carries in-code flag / delta / field register over
  // unreset to save code; we reset them, which costs nothing in C.
  incode_ = 0;
  delta_ = 0;
  cur_range_ = -1;
  field_ = 0;
  mlen_[0] = mlen_[1] = 0;
  c0_ = 1;
  bp_ = 0;
  NextByte();
}

inline void Model::Warmup(const uint8_t* d, uint32_t n, uint32_t code_len, uint32_t delta) {
  if (n > kMaxN) n = kMaxN;
  pos_ = 0;
  px_.Reset();
  rng_[0].lo = 0;
  rng_[0].hi = code_len;
  rng_[0].delta = delta;
  nrng_ = 1;
  rstate_ = 2;
  c0_ = 1;
  bp_ = 0;
  NextByte();
  for (uint32_t i = 0; i < n; i++) {
    int c = d[i];
    for (int b = 7; b >= 0; b--) {
      P();
      Update((c >> b) & 1);
    }
  }
}

// Jump-target class of candidate t for a field whose first byte is at f.
inline int Model::JClass(int64_t t, int64_t f) const {
  if (t < 0 || t >= int64_t(kJmapN)) return 3;
  int m = jmap_[t];
  bool ahead = t > f;
  if (m & 2) return ahead ? 4 : 0;
  if (ahead) return 2;
  if (m & 1) return 1;
  return 3;
}

inline void Model::JumpSetup() {
  jmode_ = 0;
  if (!incode_ || px_.role != kRoleImm || px_.idx != 0) return;
  uint16_t op = px_.op;
  int64_t f = pos_;
  if (px_.fsize == 1 && ((op >= 0x70 && op <= 0x7F) || op == 0xEB || (op >= 0xE0 && op <= 0xE3))) {
    uint32_t cnt[5] = {0, 0, 0, 0, 0};
    for (int v = 0; v < 256; v++) {
      int k = JClass(f + 1 + int8_t(v), f);
      jscls_[v] = uint8_t(k);
      cnt[k]++;
    }
    for (int v = 0; v < 256; v++) {
      int k = jscls_[v];
      jtree_[256 + v] = (uint64_t(jhs_[k]) + 1) * 1024 / cnt[k];
    }
    jmode_ = 1;
    jf_ = f;
  } else if (px_.fsize == 4 && (op == 0xE9 || (op >= 0x180 && op <= 0x18F))) {
    int64_t end = f + 4;
    uint32_t cnt[11];
    for (int k = 0; k < 11; k++) cnt[k] = 0;
    for (int i = 0; i <= 2 * kJW; i++) {
      int64_t t = end - kJW + i;
      int k = JClass(t, f);
      int64_t dd = t - end;
      if (dd < 0) dd = -dd;
      if (dd >= kJB) k += 6;
      jcls_[i] = uint8_t(k);
      cnt[k]++;
    }
    for (int k = 0; k < 11; k++) {
      uint64_t w = (uint64_t(jhn_[k]) + 1) << 30;
      if (k != 5 && cnt[k]) w /= cnt[k];
      jcw_[k] = w;
    }
    jmode_ = 2;
    jf_ = f;
  } else {
    return;
  }
  if (jmode_ == 2) JumpByteWeights();
  else
    for (int i = 255; i >= 1; i--) jtree_[i] = jtree_[2 * i] + jtree_[2 * i + 1];
}

// Byte-value weights for byte j = px_.idx of a near field.
inline void Model::JumpByteWeights() {
  int j = px_.idx;
  uint64_t b = (jcw_[5] >> (8 * (j + 1))) + 1;
  for (int v = 0; v < 256; v++) jtree_[256 + v] = b;
  // The field arrives most significant byte first (x86t.h): field_ holds
  // the j high bytes coded so far.
  uint32_t mask = j == 0 ? 0 : (0xFFFFFFFFu << (8 * (4 - j)));
  uint32_t pre = j == 0 ? 0 : field_ << (8 * (4 - j));
  int64_t end = jf_ + 4;
  for (int i = 0; i <= 2 * kJW; i++) {
    int64_t t = end - kJW + i;
    if (t < 0) continue;
    uint32_t a = uint32_t(t) + delta_;
    if ((a & mask) != pre) continue;
    jtree_[256 + ((a >> (8 * (3 - j))) & 0xFF)] += jcw_[jcls_[i]];
  }
  for (int i = 255; i >= 1; i--) jtree_[i] = jtree_[2 * i] + jtree_[2 * i + 1];
}

// Bookkeeping after a jump-field byte c (parser state still describes c).
inline void Model::JumpAfter(int c) {
  if (jmode_ == 1) {
    jhs_[jscls_[c]]++;
    int64_t t = jf_ + 1 + int8_t(c);
    if (t >= 0 && t < int64_t(kJmapN)) jmap_[t] |= 2;
    jmode_ = 0;
  } else if (jmode_ == 2 && px_.idx == 3) {
    uint32_t a = (field_ << 8) | uint32_t(c);  // most significant byte first
    int64_t end = jf_ + 4;
    int64_t t = int64_t(int32_t(a - delta_ - uint32_t(end))) + end;
    int64_t dd = t - end;
    if (dd < -int64_t(kJW) || dd > int64_t(kJW)) jhn_[5]++;
    else jhn_[jcls_[dd + kJW]]++;
    if (t >= 0 && t < int64_t(kJmapN)) jmap_[t] |= 2;
    jmode_ = 0;
  }
}

inline void Model::ComputeContexts() {
  const X86Parser& p = px_;
  uint32_t R = uint32_t(ExtRole());
  uint32_t fi7 = p.idx > 7 ? 7 : p.idx;
  uint32_t RI = R * 8 + fi7;
  uint32_t OP = p.op, MRM = p.modrm, PFX = p.pfx;
  uint32_t KEY = Key();
  uint32_t RO = (RI << 12) | OP;
  uint32_t PREV = (uint32_t(p.prev_op) << 9) | p.prev_mrm;
  uint32_t c1 = c4_ & 0xFF, c2 = c4_ & 0xFFFF, c3 = c4_ & 0xFFFFFF;
  uint32_t fk = (p.idx & 3) + (R == kRoleImm ? 4 : 0);
  const uint8_t* lf = lastf_[OP & 0x3FF];
  uint32_t va = pos_ + delta_;
  // bit position of this field byte in the value (4-byte fields arrive
  // most significant byte first, x86t.h)
  uint32_t vsh = 8 * (p.fsize == 4 ? 3 - (p.idx & 3) : (p.idx & 3));
  uint32_t rex4 = p.rex & 15;
  uint32_t pos7 = pos_ & 7;
  uint32_t b4 = pos_ >= 4 ? hist_[pos_ - 4] : 0;
  uint32_t b8 = pos_ >= 16 ? hist_[pos_ - 8] : 0;
  uint32_t b16 = pos_ >= 16 ? hist_[pos_ - 16] : 0;
  uint32_t ml = mlen_[0] > 15 ? 15 : mlen_[0];
  uint32_t mb = mlen_[0] ? uint32_t(hist_[mptr_[0]]) + 1 : 0;
  uint32_t ip = p.ipos < 0 ? 0 : (p.ipos > 15 ? 15 : uint32_t(p.ipos));
  uint32_t ind = ind_[ind_idx_];
  uint32_t BREG = (MRM & 0xC7) | ((rex4 & 1) << 8);  // mod + base register
  // Only the profile's contexts are hashed (slot = position in this list,
  // the formula id is the number hashed in, as SPEC's context table).
  for (int a = 0; a < pr_.nctx; a++) {
    uint32_t h = 1;
    switch (pr_.ctx[a]) {
      PK_CASE(0) h = 0x30000000u; break;                                        // 0  order 0
      PK_CASE(1) h = HC(1, c1); break;                                          // 1
      PK_CASE(2) h = HC(5, c4_ ^ ((c8_ & 0xFF) << 4)); break;                   // 5
      PK_CASE(3) h = HC(6, c4_ ^ (c8_ << 3)); break;                            // 6
      // Decision: id 8 hashes c4 and c8 separately (an order-8 context); the
      // spec's plain XOR folds two words into one and loses information.
      PK_CASE(4) h = HC(8, c4_, c8_); break;                                    // 8
      PK_CASE(5) h = HC(9, c4_ & 0xFF00FF00u); break;                           // 9  sparse 2,4
      PK_CASE(6) h = HC(10, (c4_ & 0xFF) | ((c4_ >> 8) & 0xFF00)); break;       // 10 sparse 1,3
      PK_CASE(7) h = HC(11, wordh_); break;                                     // 11
      PK_CASE(8) h = HC(13, c3, c8_ & 0xFFFF); break;                           // 13
      PK_CASE(9) h = HC(15, (R << 8) | ((c4_ >> 8) & 0xFF)); break;             // 15
      PK_CASE(10) h = HC(16, RI, (OP << 8) | PFX); break;                        // 16
      PK_CASE(11) h = HC(18, RO, p.ophist & 0xFFFFFF); break;                    // 18
      PK_CASE(12) h = HC(20, RO, p.ophist & 0xFFFF) ^ Hash2(c1, MRM); break;     // 20
      PK_CASE(13) h = HC(21, RI, p.ophist); break;                               // 21
      PK_CASE(14) h = HC(22, KEY, c3 | (PFX << 24)); break;                      // 22
      PK_CASE(15) h = HC(23, (RI << 8) | c1); break;                             // 23
      PK_CASE(16) h = HC(24, RI, c2); break;                                     // 24
      PK_CASE(17) h = HC(25, KEY, PREV); break;                                  // 25
      PK_CASE(18) h = HC(27, KEY, field_, lf[fk]); break;                        // 27
      PK_CASE(19) h = HC(28, KEY, lf[fk] | (uint32_t(lf[fk ^ 1]) << 8)); break;  // 28
      PK_CASE(20) h = HC(31, RO, field_, p.ophist & 0xFF); break;                // 31
      PK_CASE(21) h = HC(32, RO, field_ ^ (((va >> vsh) & 0xFF) << 24)); break;  // 32
      PK_CASE(22) h = HC(33, KEY, (va >> (vsh + 4)) & 0xFFF); break;             // 33
      PK_CASE(23) h = HC(34, (OP << 9) | MRM, PREV, (c2 << 8) | RI); break;      // 34
      PK_CASE(24) h = HC(35, (R << 16) | (pos7 << 8) | c1); break;               // 35
      PK_CASE(25) h = HC(36, (pos7 << 16) | c2); break;                          // 36
      PK_CASE(26) h = HC(38, (mb << 8) | (ml << 16) | c1); break;                // 38
      PK_CASE(27) h = HC(40, RI, (uint32_t(spred_) << 8) | c1); break;           // 40
      PK_CASE(28) h = HC(41, ((pos_ & 3) << 9) | (uint32_t(incode_) << 8) | b4); break;          // 41
      PK_CASE(29) h = HC(42, (pos7 << 17) | (uint32_t(incode_) << 16) | (b8 << 8) | b16); break;  // 42
      PK_CASE(30) h = HC(46, (ip << 8) | R, (OP << 8) | c1); break;              // 46
      PK_CASE(31) h = HC(48, KEY, rex4 | (PFX << 4)); break;                     // 48
      PK_CASE(32) h = HC(49, KEY, rex4, uint32_t(p.prev_mrm) | (uint32_t(p.prev2_mrm) << 9)); break;  // 49
      PK_CASE(33) h = HC(51, RO, p.reghist & 0xFFFFFF, rex4); break;             // 51
      PK_CASE(34) h = HC(52, KEY, p.vex); break;                                 // 52
      PK_CASE(35) h = HC(53, RO, ((p.reghist & 0xFFFF) << 8) | c1); break;       // 53
      PK_CASE(36) h = HC(59, KEY, ind); break;                                   // 59
      PK_CASE(37) h = HC(60, RO, (ind << 8) | c1); break;                        // 60
      // w045.  Field-value dictionaries: the bytes of this field so far
      // (most significant first) without the opcode, with the current
      // address's neighbourhood, and per base register.
      PK_CASE(38) h = HC(63, (RI << 4) | p.fsize, field_); break;                                        // 63
      PK_CASE(39) h = HC(65, (RI << 4) | p.fsize, field_, va >> 16); break;                              // 65
      PK_CASE(40) h = HC(66, (RI << 4) | p.fsize, field_, va >> 12); break;                              // 66
      PK_CASE(41) h = HC(79, BREG | (RI << 12) | (uint32_t(p.fsize) << 24), field_); break;              // 79
      // Last 8-bit displacement used with this base register (stack slots,
      // structure members).
      PK_CASE(42) h = HC(68, BREG | (RI << 12), lastd8_[(MRM & 7) | ((rex4 & 1) << 3)]); break;         // 68
      // The instruction two back; register history with the last opcode.
      PK_CASE(43) h = HC(71, KEY, p.prev2_op, p.prev2_mrm); break;                                      // 71
      PK_CASE(44) h = HC(76, RO, p.reghist & 0xFFFF, p.ophist & 0xFFFF); break;                          // 76
      PK_CASE(45) h = HC(72, KEY, p.reghist & 0xFF, p.ophist & 0xFF); break;                             // 72
      // Opcodes that last wrote the registers named by this ModRM.
      PK_CASE(46) h = HC(81, KEY, lastop_[MRM & 7], lastop_[(MRM >> 3) & 7]); break;                     // 81
      default: h = 1; break;
    }
    base_[a] = h ? h : 1;
  }
  if (pr_.in & 12)
    for (int i = 0; i < pr_.nctx; i++) {
      uint32_t rh = Hash2(base_[i], 0x52B1);
      uint32_t si = rh >> (32 - kRM);
      rslot_[i] = si;
      uint64_t v = rs_[si];
      bool ok = uint32_t(v >> 48) == (rh & 0xFFFF) && ((v >> 24) & 0xFF) != 0;
      rval_[i] = ok ? v : 0;
    }
  if (pr_.jt) JumpSetup();
  else jmode_ = 0;
}

inline void Model::NextByte() {
  // 9. in-code flag and delta for the new position.
  int in = 0;
  int ri = -1;
  for (int i = 0; i < nrng_; i++)
    if (pos_ >= rng_[i].lo && pos_ < rng_[i].hi) { ri = i; break; }
  in = ri >= 0;
  bool ended = false;
  if (in) {
    if (ri == cur_range_ && incode_ && pos_ > 0) {
      px_.Step(hist_[pos_ - 1]);
      ended = px_.ended != 0;
      if (ended && (px_.prev_mrm & 0x100)) lastop_[(px_.prev_mrm >> 3) & 7] = px_.prev_op;
    } else {
      // Decision: entering a range restarts the instruction parse (same
      // alignment as the address transform's walk), keeping histories.
      px_.Park();
      px_.rex = 0; px_.dlen = 0; px_.ilen = 0; px_.vexn = 0; px_.sib = 0; px_.vex = 0;
      px_.ipos = -1;
      ended = true;
    }
    delta_ = rng_[ri].delta;
  } else {
    px_.Park();
  }
  incode_ = in;
  cur_range_ = ri;
  // 10.
  if (ended && pos_ < kJmapN) jmap_[pos_] |= 1;
  // 11. match models.
  static const uint32_t kMin[2] = {4, 2};
  for (int k = 0; k < 2; k++) {
    if (pos_ == 0) { mlen_[k] = 0; continue; }
    int c = hist_[pos_ - 1];
    // The pointer predicted the byte just coded (at pos-1); it must lie
    // strictly before it.
    if (mlen_[k] && mptr_[k] + 1 < pos_ && hist_[mptr_[k]] == c) {
      mptr_[k]++;
      mlen_[k]++;
    } else {
      mlen_[k] = 0;
    }
    if (pos_ >= kMin[k]) {
      uint32_t hh = 0;
      for (uint32_t i = 0; i < kMin[k]; i++) hh = (hh + hist_[pos_ - 1 - i] + 1) * 0x2F0B4C6Du;
      hh ^= hh >> 15;
      hh >>= 32 - cfg_.mmb;
      uint32_t e = mmt_[k][hh];
      if (!mlen_[k] && e && e < pos_) { mptr_[k] = e; mlen_[k] = 1; }
      mmt_[k][hh] = pos_;
    }
  }
  // 12. structural match.
  {
    uint32_t si = Hash3(0x5157, Key(), px_.ophist & 0xFFFFFF) >> (32 - cfg_.smb);
    uint32_t e = smt_[si];
    spred_ = (e && e < kMaxN) ? int(hist_[e]) + 1 : 0;
    smt_[si] = pos_;
  }
  // indirect index for this byte
  ind_idx_ = Hash2(Key(), 0x77) >> 16;
  // 13.
  c0_ = 1;
  bp_ = 0;
  ComputeContexts();
}

inline void Model::ByteDone(int c) {
  // 1.
  if (pos_ < kMaxN) hist_[pos_] = uint8_t(c);
  pos_++;
  // 2. run / byte-history slots.
  for (int i = 0; i < ((pr_.in & 12) ? pr_.nctx : 0); i++) {
    uint32_t rh = Hash2(base_[i], 0x52B1);
    uint64_t v = rval_[i];
    uint64_t nv;
    if (v) {
      uint32_t b0 = uint32_t(v & 0xFF);
      uint32_t run = uint32_t((v >> 24) & 0xFF);
      uint32_t cnt = uint32_t((v >> 32) & 3);
      run = (uint32_t(c) == b0) ? (run < 255 ? run + 1 : 255) : 1;
      if (cnt < 3) cnt++;
      nv = (uint64_t(c)) | ((v & 0xFFFF) << 8) | (uint64_t(run) << 24) | (uint64_t(cnt) << 32);
    } else {
      nv = uint64_t(c) | (uint64_t(1) << 24) | (uint64_t(1) << 32);
    }
    nv |= uint64_t(rh & 0xFFFF) << 48;
    rs_[rslot_[i]] = nv;
  }
  // 3.
  ind_[ind_idx_] = uint16_t((ind_[ind_idx_] << 8) | c);
  // 4.
  c8_ = (c8_ << 8) | (c4_ >> 24);
  c4_ = (c4_ << 8) | uint32_t(c);
  // 5.
  bool wc = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
  wordh_ = wc ? wordh_ * 0x6F + uint32_t(c) + 1 : 0;
  // 6.
  if (rstate_ == 0) {
    int r = ReadCodeRanges(hist_, pos_, rng_, &nrng_);
    if (r == 1) rstate_ = 1;
    else if (r < 0) { rstate_ = -1; nrng_ = 0; }
    else nrng_ = 0;
  }
  // 7. jump targets (parser state still describes c).
  if (jmode_) JumpAfter(c);
  // 8. field tracking.
  if (incode_ && (px_.role == kRoleDisp || px_.role == kRoleImm)) {
    uint32_t cell = (px_.idx & 3) + (px_.role == kRoleImm ? 4 : 0);
    lastf_[px_.op & 0x3FF][cell] = uint8_t(c);
    field_ = (field_ << 8) | uint32_t(c);
    if (px_.fsize == 1 && px_.role == kRoleDisp) lastd8_[(px_.modrm & 7) | ((px_.rex & 1) << 3)] = uint8_t(c);
  } else {
    field_ = 0;
  }
  bool near_cont = jmode_ == 2;
  NextByte();
  // A near field continues: the parser now describes byte idx+1 of it.
  if (near_cont && pr_.jt && incode_ && px_.role == kRoleImm && px_.idx > 0) {
    jmode_ = 2;
    JumpByteWeights();
  }
}

// Decision (speed): the spec probes a 2-node bucket per context and BIT
// (8 random memory accesses per context and byte, the dominant cost).  We
// use paq-style nibble lines: per context and nibble one 64-byte bucket of
// four 16-byte lines (8-bit check + the 15 bit states of a nibble); the
// line with the smallest count sum in its first state is replaced.  Same
// memory, a quarter of the random accesses.
inline void Model::LookupLines() {
  const uint32_t bbits = cfg_.sh - 5;  // 2^(sh+1) bytes / 64-byte buckets
  for (int i = 0; i < pr_.nctx; i++) {
    uint32_t h = Hash2(base_[i], bp_ ? (0x51ED0000u | uint32_t(c0_)) : 0x51ED0001u);
    uint8_t chk = uint8_t(h);
    uint8_t* b = ht_ + (size_t(h >> (32 - bbits)) << 6);
    uint8_t* l = nullptr;
    for (int j = 0; j < 4; j++)
      if (b[16 * j] == chk) { l = b + 16 * j; break; }
    if (!l) {
      l = b;
      int best = 99;
      for (int j = 0; j < 4; j++) {
        int st = b[16 * j + 1], pr = (st >> 4) + (st & 15);
        if (pr < best) { best = pr; l = b + 16 * j; }
      }
      for (int k = 0; k < 16; k++) l[k] = 0;
      l[0] = chk;
    }
    line_[i] = l;
  }
}

// Run and byte-history inputs of context i (as in P), appended at *x.
inline void Model::QuickRunInputs(int i, int rc, uint32_t c0, int sh, int* x) {
  uint64_t rv = rval_[i];
  ridx_[i] = -1;
  if (pr_.in & 4) {
    int v = 0;
    if (rv) {
      uint32_t b0 = uint32_t(rv & 0xFF);
      if (((b0 | 0x100) >> (sh + 1)) == c0) {
        uint32_t run = uint32_t((rv >> 24) & 0xFF), cnt = uint32_t((rv >> 32) & 3);
        int idx = int((run > 15 ? 15 : run) * 16 + uint32_t(rc));
        if (cnt >= 2 && ((rv >> 8) & 0xFF) != b0) idx += 512;
        int pb = (b0 >> sh) & 1;
        int st = lg_.Stretch(rmap_[i * 1024 + idx].p >> 4);
        v = pb ? st : -st;
        ridx_[i] = idx;
        rpb_[i] = pb;
      }
    }
    x_[(*x)++] = int16_t(v);
  }
  if (pr_.in & 8) {
    int hc = 0;
    if (rv) {
      uint32_t cnt = uint32_t((rv >> 32) & 3);
      int bb0 = int((rv >> sh) & 1), bb1 = int((rv >> (8 + sh)) & 1), bb2 = int((rv >> (16 + sh)) & 1);
      if (cnt == 1) hc = 2 + bb0;
      else if (cnt == 2) hc = 4 + (bb0 << 1) + bb1;
      else hc = 8 + (bb0 << 2) + (bb1 << 1) + bb2;
    }
    int s = *node_[i];
    int bi = bp_ | (hc << 3) | (((s >> 4) && (s & 15)) ? 128 : 0) | ((rc > 7 ? 7 : rc) << 8);
    bhidx_[i] = bi;
    x_[(*x)++] = int16_t(lg_.Stretch(bhmap_[i * 2048 + bi].p >> 4));
  }
}

inline int Model::JumpInput(uint32_t c0) {
  if (!jmode_) return 0;
  uint64_t s0 = jtree_[2 * c0], s1 = jtree_[2 * c0 + 1];
  uint64_t t = s0 + s1;
  int ex = 0;
  while ((t >> ex) >= (uint64_t(1) << 40)) ex++;
  s0 >>= ex;
  s1 >>= ex;
  t = s0 + s1;
  int p = t ? int((s1 * 4096) / t) : 2048;
  if (p < 1) p = 1;
  if (p > 4095) p = 4095;
  return lg_.Stretch(p);
}

// Profile "quick": the lean per-bit path.  Per bit: the profile's contexts
// (nibble lines, slow state map only), the first match model, one mixer
// (rows: partial byte x extended role, the spec's mixer 3 selector), one APM
// (partial byte x role class), p = (mixer + 3 APM) / 4.  No second layer,
// no run / byte-history / jump inputs.  Per-byte bookkeeping is shared.
inline PK_HOT int Model::PQuick() {
  int rc = RoleClass();
  uint32_t c0 = uint32_t(c0_);
  int sh = 7 - bp_;
  if ((bp_ & 3) == 0) LookupLines();
  int jn = bp_ & 3;
  uint32_t nidx = (1u << jn) | (c0 & ((1u << jn) - 1));
  const int nc = pr_.nctx;
  int x = 0;
  for (int i = 0; i < nc; i++) {
    uint8_t* n = line_[i] + nidx;
    node_[i] = n;
    int j = *n + 256 * rc;
    sidx_[i] = j;
    x_[x++] = int16_t(lg_.Stretch(sms_[i * 4096 + j].p >> 4));
    if (pr_.quick & 8) x_[x++] = int16_t(lg_.Stretch(smf_[i * 4096 + j].p >> 4));
    if (pr_.in & 12) QuickRunInputs(i, rc, c0, sh, &x);
  }
  mmidx_[0] = mmidx_[1] = -1;
  int v = 0;
  if (mlen_[0]) {
    uint32_t e = hist_[mptr_[0]];
    uint32_t L = mlen_[0];
    int lc = L < 16 ? int(L) : L < 32 ? 16 : L < 64 ? 17 : L < 128 ? 18 : 19;
    int pb = int((e >> sh) & 1);
    int idx = lc * 2 + pb;
    int st = lg_.Stretch(mmap_[0][idx].p >> 4);
    v = pb ? st : -st;
    mmidx_[0] = idx;
    mmpb_[0] = pb;
  }
  x_[x++] = int16_t(v);
  if (pr_.jt) x_[x++] = int16_t(JumpInput(c0));
  x_[x++] = 256;
  while (x < nin_) x_[x++] = 0;
  int sx = 0;
  for (int i = 0; i < nin_; i++) sx += x_[i];
  int R = ExtRole();
  mrow_[0] = c0 + 256 * uint32_t(R > 8 ? 8 : R);
  int d = (MixDot(x_, mw_[0] + size_t(mrow_[0]) * nin_, nin_) + ((w0_ * sx) >> 8)) >> 6;
  d = d > 2047 ? 2047 : d < -2047 ? -2047 : d;
  mp_[0] = Logistic::Squash(d);
  if (pr_.quick & 2) {
    uint32_t op = px_.op;
    mrow_[1] = ((((op & 0xFF) ^ ((op >> 8) * 0x3B)) & 0xFF) << 3) | uint32_t(bp_);
    int d2 = (MixDot(x_, mw_[1] + size_t(mrow_[1]) * nin_, nin_) + ((w0_ * sx) >> 8)) >> 6;
    d2 = d2 > 2047 ? 2047 : d2 < -2047 ? -2047 : d2;
    mp_[1] = Logistic::Squash(d2);
    d = (d + d2) >> 1;
  }
  pm_ = Logistic::Squash(d);
  int s = lg_.Stretch(pm_) + 2048;
  int ai = s >> 7, aw = s & 127;
  uint32_t ac = (uint32_t(rc) << 8) | c0;  // 4096 contexts (in the 8192-entry stage-3 table)
  const uint16_t* t = apm_[2] + ac * 33;
  int a = (int(t[ai]) * (128 - aw) + int(t[ai + 1]) * aw) >> 7;
  aidx_[0] = int(ac * 33) + ai + (aw >= 64 ? 1 : 0);
  int pf;
  if (pr_.quick & 4) {
    uint32_t ac2 = Hash2(c4_ & 0xFFFF, c0) >> 16;  // order 2 (65536 contexts)
    const uint16_t* t2 = apm_[3] + ac2 * 33;
    int a2 = (int(t2[ai]) * (128 - aw) + int(t2[ai + 1]) * aw) >> 7;
    aidx_[1] = int(ac2 * 33) + ai + (aw >= 64 ? 1 : 0);
    pf = (pm_ * 32 + 3 * a + 3 * a2) >> 3;
  } else {
    pf = (pm_ * 16 + 3 * a) >> 2;
  }
  if (pf < 16) pf = 16;
  if (pf > 65520) pf = 65520;
  return pf;
}

inline PK_HOT void Model::UQuick(int y) {
  const int nc = pr_.nctx;
  for (int i = 0; i < nc; i++) {
    uint8_t* n = node_[i];
    int s = *n;
    AMapUpdate(&sms_[i * 4096 + sidx_[i]], y, 1023, rt_);
    if (pr_.quick & 8) AMapUpdate(&smf_[i * 4096 + sidx_[i]], y, 32, rt_);
    int n0 = s >> 4, n1 = s & 15;
    if (y) {
      if (n1 < 15) n1++;
      if (n0 > 3) n0 = 3 + ((n0 - 3) >> 1);
    } else {
      if (n0 < 15) n0++;
      if (n1 > 3) n1 = 3 + ((n1 - 3) >> 1);
    }
    *n = uint8_t((n0 << 4) | n1);
  }
  if (pr_.in & 12)
    for (int i = 0; i < nc; i++) {
      if ((pr_.in & 4) && ridx_[i] >= 0) AMapUpdate(&rmap_[i * 1024 + ridx_[i]], rpb_[i] == y, 32, rt_);
      if (pr_.in & 8) AMapUpdate(&bhmap_[i * 2048 + bhidx_[i]], y, 32, rt_);
    }
  if (mmidx_[0] >= 0) AMapUpdate(&mmap_[0][mmidx_[0]], mmpb_[0] == y, 1023, rt_);
  MixUpd(x_, mw_[0] + size_t(mrow_[0]) * nin_, nin_, (((y << 12) - mp_[0]) * 6) >> 1);
  if (pr_.quick & 2) MixUpd(x_, mw_[1] + size_t(mrow_[1]) * nin_, nin_, (((y << 12) - mp_[1]) * 6) >> 1);
  uint16_t* t = apm_[2] + aidx_[0];
  int v = *t;
  *t = uint16_t(v + (((y ? 65535 : 0) - v) >> 6));
  if (pr_.quick & 4) {
    t = apm_[3] + aidx_[1];
    v = *t;
    *t = uint16_t(v + (((y ? 65535 : 0) - v) >> 6));
  }
  c0_ = (c0_ << 1) | y;
  bp_++;
  if (bp_ == 8) ByteDone(c0_ & 0xFF);
}

// A stub is built for one profile (-DPACKER_STUB_PROFILE=id): the other
// per-bit path compiles away (stage-2 size counts twice in the score).
#if defined(PACKER_STUB_PROFILE)
#define PK_QUICK_PATH (PACKER_STUB_PROFILE == 2)
#else
#define PK_QUICK_PATH (pr_.quick != 0)
#endif

inline PK_HOT int Model::P() {
  if (PK_QUICK_PATH) return PQuick();
  int rc = RoleClass();
  int x = 0;
  int known = 0, v1 = 0, v0 = 0;
  uint32_t c0 = uint32_t(c0_);
  int sh = 7 - bp_;
  int rc7 = rc > 7 ? 7 : rc;
  if ((bp_ & 3) == 0) LookupLines();
  int jn = bp_ & 3;
  uint32_t nidx = (1u << jn) | (c0 & ((1u << jn) - 1));  // partial nibble, 1..15
  const int nc = pr_.nctx, in = pr_.in;
  for (int i = 0; i < nc; i++) {
    uint8_t* n = line_[i] + nidx;
    node_[i] = n;
    int s = *n;
    int n0 = s >> 4, n1 = s & 15;
    if (s) known++;
    int j = s + 256 * rc;
    sidx_[i] = j;
    int ps = lg_.Stretch(sms_[i * 4096 + j].p >> 4);
    x_[x++] = int16_t(ps);
    if (in & 1) x_[x++] = int16_t(lg_.Stretch(smf_[i * 4096 + j].p >> 4));
    if (in & 2) x_[x++] = int16_t((s && (n0 == 0 || n1 == 0)) ? ps : 0);
    uint64_t rv = (in & 12) ? rval_[i] : 0;
    ridx_[i] = -1;
    if (in & 4) {
      int v = 0;
      if (rv) {
        uint32_t b0 = uint32_t(rv & 0xFF);
        if (((b0 | 0x100) >> (sh + 1)) == c0) {
          uint32_t run = uint32_t((rv >> 24) & 0xFF);
          uint32_t cnt = uint32_t((rv >> 32) & 3);
          int idx = int((run > 15 ? 15 : run) * 16 + uint32_t(rc));
          if (cnt >= 2 && ((rv >> 8) & 0xFF) != b0) idx += 512;
          int pb = (b0 >> sh) & 1;
          int st = lg_.Stretch(rmap_[i * 1024 + idx].p >> 4);
          v = pb ? st : -st;
          ridx_[i] = idx;
          rpb_[i] = pb;
          if (pb) v1++;
          else v0++;
        }
      }
      x_[x++] = int16_t(v);
    }
    if (in & 8) {
      int hc = 0;
      if (rv) {
        uint32_t cnt = uint32_t((rv >> 32) & 3);
        int bb0 = int((rv >> sh) & 1), bb1 = int((rv >> (8 + sh)) & 1), bb2 = int((rv >> (16 + sh)) & 1);
        if (cnt == 1) hc = 2 + bb0;
        else if (cnt == 2) hc = 4 + (bb0 << 1) + bb1;
        else hc = 8 + (bb0 << 2) + (bb1 << 1) + bb2;
      }
      int bi = bp_ | (hc << 3) | ((n0 && n1) ? 128 : 0) | (rc7 << 8);
      bhidx_[i] = bi;
      x_[x++] = int16_t(lg_.Stretch(bhmap_[i * 2048 + bi].p >> 4));
    }
  }
  // match inputs
  for (int k = 0; k < 2; k++) {
    mmidx_[k] = -1;
    int v = 0;
    if (mlen_[k]) {
      uint32_t e = hist_[mptr_[k]];
      // As the spec: the predicted bit is not re-validated within a byte.
      // (We tried dropping the prediction after the first wrong bit: 0.02%
      // larger - the mixer weights per length/bit context use it anyway.)
      {
        uint32_t L = mlen_[k];
        int lc = L < 16 ? int(L) : L < 32 ? 16 : L < 64 ? 17 : L < 128 ? 18 : 19;
        int pb = int((e >> sh) & 1);
        int idx = lc * 2 + pb;
        int st = lg_.Stretch(mmap_[k][idx].p >> 4);
        v = pb ? st : -st;
        mmidx_[k] = idx;
        mmpb_[k] = pb;
      }
    }
    x_[x++] = int16_t(v);
  }
  // jump-target input
  jinput_ = 0;
  if (pr_.jt && jmode_) {
    uint64_t s0 = jtree_[2 * c0], s1 = jtree_[2 * c0 + 1];
    uint64_t t = s0 + s1;
    int ex = 0;
    while ((t >> ex) >= (uint64_t(1) << 40)) ex++;
    s0 >>= ex;
    s1 >>= ex;
    t = s0 + s1;
    int p = t ? int((s1 * 4096) / t) : 2048;
    if (p < 1) p = 1;
    if (p > 4095) p = 4095;
    jinput_ = lg_.Stretch(p);
  }
  if (pr_.jt) x_[x++] = int16_t(jinput_);
  x_[x++] = 256;
  while (x < nin_) x_[x++] = 0;
  int sx = 0;
  for (int i = 0; i < nin_; i++) sx += x_[i];
  sumx_ = sx;
  conf_ = known;
  int o1 = v1 > 7 ? 7 : v1, o0 = v0 > 7 ? 7 : v0;
  rag_ = (o1 << 3) | o0;

  // ---- first layer
  int R = ExtRole();
  int fi3 = px_.idx > 3 ? 3 : px_.idx;
  int R8 = R > 8 ? 8 : R, R7 = R > 7 ? 7 : R;
  int bp = bp_;
  uint32_t m0 = mlen_[0];
  int mlb = m0 == 0 ? 0 : m0 < 16 ? 1 : m0 < 32 ? 2 : 3;
  int mpb = mmidx_[0] >= 0 ? mmpb_[0] : 0;
  uint32_t op = px_.op;
  uint32_t opf = ((op & 0xFF) ^ ((op >> 8) * 0x3B)) & 0xFF;
  mrow_[0] = 0;
  mrow_[1] = ((c4_ & 0xFF) << 3) | bp;
  mrow_[2] = ((((R * 4 + fi3) * 4 + mlb) * 2 + mpb) << 3) | bp;
  mrow_[3] = c0 + 256 * R8;
  mrow_[4] = ((R * 4 + fi3) << 3) | bp;
  mrow_[5] = (opf << 3) | bp;
  mrow_[6] = ((((known * 16) / (nc + 1)) * 9 + R8) << 3) | bp;
  mrow_[7] = ((rag_ * 8 + R7) << 3) | bp;
  mrow_[8] = ((Hash3(uint32_t(R * 4 + fi3), px_.prev_op, op) >> (32 - cfg_.m8b)) << 3) | bp;
  for (int m = 0; m < 9; m++) {
    if (!((pr_.mix >> m) & 1)) {
      mst_[m] = 0;
      mp_[m] = 2048;
      continue;
    }
    const int16_t* w = mw_[m] + size_t(mrow_[m]) * nin_;
    int d = (MixDot(x_, w, nin_) + ((w0_ * sx) >> 8)) >> 6;  // weights: 16384 = 1.0
    int v = d > 2047 ? 2047 : d < -2047 ? -2047 : d;
    mst_[m] = v;
    mp_[m] = Logistic::Squash(v);
  }
  mst_[9] = mst_[3];
  mp_[9] = mp_[3];
  // ---- second layer
  uint32_t fi7 = px_.idx > 7 ? 7 : px_.idx;
  w2row_ = ((Hash2(uint32_t(R) * 8 + fi7, op) >> 19) << 3) | bp;
  {
    const int32_t* w = w2_ + size_t(w2row_) * 12;
    int64_t dot = 0;
    for (int m = 0; m < 10; m++) {
      x2_[m] = mst_[m];
      dot += int64_t(w[m] + kW2Init) * mst_[m];
    }
    x2_[10] = 256;
    dot += int64_t(w[10] + kW2Init) * 256;
    int64_t d = dot >> 16;
    int v = d > 2047 ? 2047 : d < -2047 ? -2047 : int(d);
    pm_ = Logistic::Squash(v);
  }
  // ---- APMs
  // Stage contexts as the spec: c1 (256), a 12-bit hash of c2 (4096), role/
  // op/field/partial (8192), role/prev op/op/partial (65536); weights
  // 4, 5, 10, 13 of 32.  (We tried adding the partial byte to stages 1 and
  // 2: 0.06% larger.)
  actx_[0] = c4_ & 0xFF;
  actx_[1] = Hash2(c4_ & 0xFFFF, 0x2) >> 20;
  actx_[2] = Hash3(uint32_t(R), op, (fi3 << 8) | c0) >> 19;  // field index 4 values
  actx_[3] = Hash3(uint32_t(R), (uint32_t(px_.prev_op) << 12) | op, c0) >> 16;
  int s = lg_.Stretch(pm_) + 2048;
  int ai = s >> 7, aw = s & 127;
  static const int kAw[4] = {4, 5, 10, 13};
  int acc = 0;
  for (int i = 0; i < 4; i++) {
    const uint16_t* t = apm_[i] + actx_[i] * 33;
    int v = (int(t[ai]) * (128 - aw) + int(t[ai + 1]) * aw) >> 7;
    aidx_[i] = int(actx_[i] * 33) + ai + (!Enhanced() && aw >= 64);
    acc += kAw[i] * v;
  }
  int pf = acc >> 5;
  if (pf < 16) pf = 16;
  if (pf > 65520) pf = 65520;
  pfinal_ = pf;
  return pf;
}

inline PK_HOT void Model::Update(int y) {
  if (PK_QUICK_PATH) {
    UQuick(y);
    return;
  }
  // contexts
  const int nc = pr_.nctx, in = pr_.in;
  for (int i = 0; i < nc; i++) {
    uint8_t* n = node_[i];
    int s = *n;
    int j = sidx_[i];
    AMapUpdate(&sms_[i * 4096 + j], y, 8192, rt_);
    if (in & 1) AMapUpdate(&smf_[i * 4096 + j], y, 32, rt_);
    int n0 = s >> 4, n1 = s & 15;
    // w045: the opposite count is halved above 6 (was 3): -50 B.
    if (y) {
      if (n1 < 15) n1++;
      if (n0 > 6) n0 = 6 + ((n0 - 6) >> 1);
    } else {
      if (n0 < 15) n0++;
      if (n1 > 6) n1 = 6 + ((n1 - 6) >> 1);
    }
    *n = uint8_t((n0 << 4) | n1);
    if ((in & 4) && ridx_[i] >= 0) AMapUpdate(&rmap_[i * 1024 + ridx_[i]], rpb_[i] == y, 32, rt_);
    if (in & 8) AMapUpdate(&bhmap_[i * 2048 + bhidx_[i]], y, 32, rt_);
  }
  for (int k = 0; k < 2; k++)
    if (mmidx_[k] >= 0) AMapUpdate(&mmap_[k][mmidx_[k]], mmpb_[k] == y, 8192, rt_);
  // first layer: e = err * 2.5, which matches the spec's rate (errmul 5,
  // mixlr 14 on weights scaled 2^16) for weights scaled 2^14.
  for (int m = 0; m < 9; m++) {
    if (!((pr_.mix >> m) & 1)) continue;
    int e = (((y << 12) - mp_[m]) * 5) >> 1;
    MixUpd(x_, mw_[m] + size_t(mrow_[m]) * nin_, nin_, e);
  }
  // second layer
  {
    int err = ((y << 12) - pm_) * 5;
    int32_t* w = w2_ + size_t(w2row_) * 12;
    for (int m = 0; m < 11; m++) w[m] += (x2_[m] * err) >> 16;
  }
  // APMs: the nearer node moves 1/64 toward the bit.
  for (int i = 0; i < 4; i++) {
    uint16_t* t = apm_[i] + aidx_[i];
    if (Enhanced()) {
      // The two endpoints bracket the prediction and share its observation.
      int target = y * 65535;
      t[0] += (target - int(t[0]) + 32) >> 6;
      t[1] += (target - int(t[1]) + 32) >> 6;
    } else {
      int v = *t;
      v += ((y ? 65535 : 0) - v) >> 6;
      *t = uint16_t(v);
    }
  }
  c0_ = (c0_ << 1) | y;
  bp_++;
  if (bp_ == 8) ByteDone(c0_ & 0xFF);
}

// ======================================================= arithmetic coder
// Carry-less, 32-bit bounds, 16-bit probability of a 1 (SPEC "Arithmetic
// coder").
template <class Sink>
struct Encoder {
  uint32_t x1 = 0, x2 = 0xFFFFFFFFu;
  Sink* out;
  explicit Encoder(Sink* o) : out(o) {}
  void Code(int y, int p16) {
    uint32_t xm = x1 + uint32_t((uint64_t(x2 - x1) * uint32_t(p16)) >> 16);
    if (y) x2 = xm;
    else x1 = xm + 1;
    while (((x1 ^ x2) & 0xFF000000u) == 0) {
      out->Put(uint8_t(x2 >> 24));
      x1 <<= 8;
      x2 = (x2 << 8) | 255;
    }
  }
  void Flush() {
    for (int i = 0; i < 4; i++) {
      out->Put(uint8_t(x1 >> 24));
      x1 <<= 8;
    }
  }
};

struct Decoder {
  uint32_t x1 = 0, x2 = 0xFFFFFFFFu, x = 0;
  const uint8_t* in;
  uint32_t n, pos = 0;
  void Init(const uint8_t* p, uint32_t len) {
    in = p; n = len; pos = 0; x1 = 0; x2 = 0xFFFFFFFFu; x = 0;
    for (int i = 0; i < 4; i++) x = (x << 8) | Next();
  }
  uint32_t Next() { uint32_t c = pos < n ? in[pos] : 0; pos++; return c; }
  int Code(int p16) {
    uint32_t xm = x1 + uint32_t((uint64_t(x2 - x1) * uint32_t(p16)) >> 16);
    int y = x <= xm;
    if (y) x2 = xm;
    else x1 = xm + 1;
    while (((x1 ^ x2) & 0xFF000000u) == 0) {
      x1 <<= 8;
      x2 = (x2 << 8) | 255;
      x = (x << 8) | Next();
    }
    return y;
  }
};

}  // namespace cm
}  // namespace packer
