// semcache.cpp - SEMCACHE (SPEC chapter 12).  See semcache.h.
//
// Decisions where the spec is silent, ambiguous or (for us) suboptimal are
// marked "DECISION".
#include "code_size.h"
#include "semcache/semcache.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "semcache/semcache_math.h"
#include "semcache/semcache_simd.h"

#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#define SEMCACHE_MMAP 1
#endif

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

#if defined(SEMCACHE_PROF)
#include <chrono>
double g_semcache_prof[16];
static std::chrono::steady_clock::time_point g_prof_t;
#define PROF(i)                                                                          \
  do {                                                                                   \
    auto _n = std::chrono::steady_clock::now();                                          \
    if ((i) > 0) g_semcache_prof[(i)] += std::chrono::duration<double>(_n - g_prof_t).count(); \
    g_prof_t = _n;                                                                       \
  } while (0)
#else
#define PROF(i) \
  do {          \
  } while (0)
#endif

// w331: W331_MP 1 = multi-probe choice of the 7 extra buckets (see step 7);
// 0 (default) = the 7 single-bit flips of main
#ifndef W331_MP
#define W331_MP 1
#endif
// w361: deeper exact Lv et al. shift-expand multi-probe (kProbes=16, kRerank=384)
#ifndef W361_SEMP
#define W361_SEMP 1
#endif
// w367: bit-identical partial counting-sort cutoff in Lookup() (SIMD ScatterLeq + scan span)
#ifndef W367_PSORT
#define W367_PSORT 1
#endif
// w397: bit-identical fast SEMCACHE kernels (rerank early-reject + scan register hoist)
#ifndef W397_FAST
#define W397_FAST 1
#endif
// w384/w397: uncertainty-allocated dynamic (n_probes, n_rerank) keyed on p1 (no skip95)
#ifndef W384_DYN
#define W384_DYN 1
#endif
#ifndef W384_T1_MILLI
#define W384_T1_MILLI 900
#endif
#ifndef W384_T2_MILLI
#define W384_T2_MILLI 650
#endif
#ifndef W384_P1
#define W384_P1 4
#endif
#ifndef W384_R1
#define W384_R1 128
#endif
#ifndef W384_P2
#define W384_P2 12
#endif
#ifndef W384_R2
#define W384_R2 256
#endif
#ifndef W384_P3
#define W384_P3 24
#endif
#ifndef W384_R3
#define W384_R3 384
#endif

namespace neif {
namespace semcache {

namespace {

constexpr int kKeyDim = 128;        // values of a key
constexpr int kTables = 16;         // LSH tables
constexpr int kMaxBits = 18;        // hyperplanes generated per table
constexpr int kMaxSlots = 24;       // full -e uses 24 (w223); legacy archives use 16
#if W361_SEMP
#if W384_DYN
constexpr int kProbes = (W384_P3 >= W384_P2 && W384_P3 >= W384_P1) ? W384_P3
                      : (W384_P2 >= W384_P1 ? W384_P2 : W384_P1);
#else
constexpr int kProbes = 16;         // own bucket + 15 multi-probe buckets (w361)
#endif
#else
constexpr int kProbes = 8;          // own bucket + 7 flipped (w223; spec: 4)
#endif
constexpr int kNeighbours = 32;
constexpr int kSketchBits = 96;
#ifndef SEMCACHE_CATKEY
#define SEMCACHE_CATKEY 1
#endif
#if SEMCACHE_CATKEY
constexpr int kSketchRows = kSketchBits;  // last generated signs; reclaims 4 KiB (w324/w349)
#else
constexpr int kSketchRows = 128;    // generated (first 96 used)
#endif
#if W361_SEMP
#if W384_DYN
constexpr int kRerank = (W384_R3 >= W384_R2 && W384_R3 >= W384_R1) ? W384_R3
                      : (W384_R2 >= W384_R1 ? W384_R2 : W384_R1);
#else
constexpr int kRerank = 384;        // (w361; w223: 256)
#endif
constexpr int kSetSize = kRerank <= 256 ? 1024 : (kRerank <= 512 ? 2048 : 4096);
constexpr int kSetShift = kSetSize == 1024 ? 22 : (kSetSize == 2048 ? 21 : 20);
#else
constexpr int kRerank = 256;        // (w223; spec: 128)
constexpr int kSetSize = 1024;      // open-addressing dedup table (>= 4 * kRerank)
constexpr int kSetShift = 22;       // 32 - log2(kSetSize)
#endif
// DECISION (w086): weight temperature 0.03 instead of the spec's 0.02 (S15 x3,
// transformer on, with the other w086 settings: 0.01 +0.008 %, 0.04 -0.0009 %
// worse than 0.03, 0.06 +0.004 %).  The sharp weight stays w^4 (temperature
// kTemp / 4).
constexpr double kTemp = 0.03;
// sharp temperature = kTemp / 4 (computed as w^4, see BuildList)
constexpr double kClass1 = 0.833, kClass2 = 0.927;
constexpr uint32_t kMinDist = 1024;
constexpr int kGens = 4;            // older follower generations
constexpr uint32_t kFollowLen = 24;
#if SEMCACHE_CATKEY
constexpr int kBookmarks = kMinDist;      // only offsets <= 1023 read (incl. XPAGE); reclaims 12 KiB
#else
constexpr int kBookmarks = 4096;
#endif
constexpr uint64_t kSeed = 0x5EC0CAC4E2ull;
constexpr int kMaxCand = kTables * kProbes * kMaxSlots;  // 1024
constexpr int kMaxList = kNeighbours * (1 + kGens);   // 160
// DECISION (w098): near/far split at 16,384 stream bytes (spec: 65,536).
// Diagnostics on T2t (ring 2^18, 450 KB span) and big-ring T2t (ring 2^21,
// 3.6 MB span) show precision peaking over 2K..16K (same article / local
// cluster) and flattening by 64K..128K; 16,384 sharpens the near/far contrast
// (alone: T1t -25 B / -0.003 %, T2t -201 B / -0.007 % vs 65,536).
constexpr uint32_t kNearAge = 16384;
// DECISION (w098): bounded recency bonus +kRecencyBonus / (1 + age / kRecencyTau)
// added to the re-rank cosine (carried into softmax weights and sim_class).
// Matches the empirical precision curve (steep decay over 2K..64K, flat plateau
// from 256K to >=2M) without penalising 1M..14M global matches relative to 256K.
// Alone: S15 x3 -0.0013 % (3/3), T2t -318 B (-0.011 %).
constexpr double kRecencyBonus = 0.03;
constexpr double kRecencyTau = 16384.0;

// xorshift64*: state ^= state>>12, ^= state<<25, ^= state>>27; output the
// upper 32 bits of state * 0x2545F4914F6CDD1D; a sign is +1 when the top bit
// of the output is set.
struct Gen64 {
  uint64_t s;
  uint32_t Next() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return (uint32_t)((s * 0x2545F4914F6CDD1Dull) >> 32);
  }
  int8_t Sign() { return (Next() & 0x80000000u) ? 1 : -1; }
};

#ifndef SEMCACHE_HPROJ
#define SEMCACHE_HPROJ 1
#endif
#if SEMCACHE_HPROJ
// w332 (switch SEMCACHE_HPROJ, default off): an exactly row-orthogonal +-1 key projection
// instead of i.i.d. signs: kKeyDim distinct rows of the Hadamard matrix H_W = H_12 (x) H_2^k
// (W = width = 12 * 2^k; Sylvester H_W when W is a power of two), random column signs, rows
// chosen by a seeded shuffle.  Integer only (same on every platform); the projection is still
// one int8 sign matrix, so the per-lookup work is unchanged.  H_12: Paley construction for
// q = 11 (quadratic residues {1, 3, 4, 5, 9} = mask 0x23A), H_12 H_12^T = 12 I (checked).
// Other widths keep the random signs.  Returns false (proj untouched) for those.
COLD_SIZE_ATTR bool OrthoProj(int8_t* proj, int width, int wpad) {
  int k = 0, w = width;
  while (w > 1 && !(w & 1)) w >>= 1, k++;
  const bool paley = w == 3 && k >= 2;
  if (paley) k -= 2;
  else if (w != 1 || width < kKeyDim) return false;
  const int mask = (1 << k) - 1;
  std::vector<int> perm(width);
  std::vector<int8_t> d(width);
  Gen64 g{kSeed ^ 0x0A7E0A7E0A7Eull};
  for (int i = 0; i < width; i++) perm[i] = i, d[i] = g.Sign();
  for (int i = width - 1; i > 0; i--) {
    const int j = (int)(g.Next() % (uint32_t)(i + 1));
    const int x = perm[i];
    perm[i] = perm[j];
    perm[j] = x;
  }
  for (int r = 0; r < kKeyDim; r++) {
    const int pr = perm[r];
    for (int c = 0; c < width; c++) {
      int s = __builtin_popcount((unsigned)(pr & mask & c)) & 1 ? -1 : 1;
      if (paley) {
        const int a = pr >> k, b = c >> k;
        if (a && b) {
          const int q = (b - a + 11) % 11;
          if (!((0x23Au >> q) & 1u)) s = -s;
        }
      }
      proj[(size_t)r * wpad + c] = (int8_t)(s * d[c]);
    }
  }
  return true;
}
#endif

inline int RoundHalfAway(float v) {
  // exact: v - trunc(v) is exact in float
  int r = (int)v;
  float f = v - (float)r;
  if (f >= 0.5f) r++;
  else if (f <= -0.5f) r--;
  return r;
}

struct Slot {
  uint32_t ctr;   // entry index + 1 (0 = empty)
  uint32_t skhi;  // sketch bits 64..95
  uint64_t sklo;  // sketch bits 0..63
};
static_assert(sizeof(Slot) == 16, "slot");

struct Member {
  uint32_t pos;  // stream position of the byte that followed its state
  float cos;
  bool alive;
  double w, ws;  // main and sharp weight (fixed for the member's lifetime)
};
struct Generation {
  uint32_t lpos = 0;  // stream position of its lookup
  float best = 0.0f;  // best cosine of its lookup
  int n = 0;
  Member m[kNeighbours];
};

COLD_SIZE_ATTR void* MapZero(size_t bytes) {
#if defined(SEMCACHE_MMAP)
  // anonymous mappings are zero-filled and become resident only when
  // touched; ask for transparent huge pages where available.
  void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
  if (p == MAP_FAILED) return nullptr;
#if defined(MADV_HUGEPAGE)
  madvise(p, bytes, MADV_HUGEPAGE);
#endif
  return p;
#else
  return std::calloc(bytes, 1);
#endif
}
COLD_SIZE_ATTR void Unmap(void* p, size_t bytes) {
  if (!p) return;
#if defined(SEMCACHE_MMAP)
  munmap(p, bytes);
#else
  (void)bytes;
  std::free(p);
#endif
}

inline int CeilLog2(uint64_t n) {
  int l = 0;
  while (l < 63 && ((uint64_t)1 << l) < n) l++;
  return l;
}

inline bool InNode(int byte, int bitctx, int bitpos) {
  // bitctx = 1 followed by the bitpos coded bits
  return ((byte | 256) >> (8 - bitpos)) == bitctx;
}

}  // namespace

// ------------------------------------------------------------------ Impl
struct SemCache::Impl {
  int width = 192, wpad = 192;
  std::vector<int8_t> proj;                 // 128 x wpad signs
  alignas(64) int8_t planes[kTables * kMaxBits * kKeyDim];
  alignas(64) int8_t sketch[kSketchRows * kKeyDim];

  // running mean
  std::vector<double> msum;
  std::vector<float> mean;
  uint32_t mcount = 0;
  bool mean_dirty = false;
  std::vector<float> conv;      // centred vector (Reduce scratch)
  std::vector<float> i8;        // int8 state converted to float
  std::vector<int8_t> x8;       // first scaling, wpad

  uint32_t bm[kBookmarks];

  // pending entry
  bool pend = false;
  uint8_t pkey[64];
  uint32_t pskhi = 0;
  uint64_t psklo = 0;
  uint32_t pbucket[kTables];
  uint32_t ppos = 0;

  // current query
  int32_t qnorm = 0;
  int32_t qsum8 = 0;
  uint8_t qpack[64];
  uint32_t qskhi = 0;
  uint64_t qsklo = 0;
  uint32_t probe[kTables][kProbes];

  // candidates
  uint32_t cidx[kMaxCand];
  uint8_t cdist[kMaxCand + 32];
  uint32_t order[kMaxCand];
  int nc = 0;
  uint32_t sel[kRerank];
  int nsel = 0;
  uint64_t set[kSetSize];
  uint32_t stamp = 0;

  // ranking
  uint32_t top_idx[kNeighbours];
  double top_cos[kNeighbours];
  int ntop = 0;

  // followers
  Generation newest;
  Generation older[kGens];
  int head = 0;  // older[head] is the most recent older generation

  // neighbour list / groups
  Neighbour nb[kMaxList];
  int nn = 0;
  Group groups[256];
  double acc[256][kKinds];
  uint64_t touched[4];
};

// ------------------------------------------------------------------ Diag
// Diagnostics build only (-DSEMCACHE_DIAG, then env SEMCACHE_DIAG=1): the
// shipping build has an empty record and none of this code.
#if defined(SEMCACHE_DIAG)
struct SemCache::Diag {
  double bytes = 0, nb = 0;
  double rank_n[kNeighbours] = {}, rank_hit[kNeighbours] = {};
  double cos_n[12] = {}, cos_hit[12] = {}, cos_top_hit[12] = {};
  double fol_n[kFollowLen + 1] = {}, fol_hit[kFollowLen + 1] = {};
  double top_hit = 0, tf_hit = 0, both = 0, cache_only = 0;
  double sum_best = 0;
  int tf_top = -1;
};

void SemCache::DiagByte(uint8_t actual) {
  Diag& d = *diag_;
  d.bytes++;
  if (!info_.has_neighbours) return;
  d.nb++;
  int fr = 0;
  const Impl& m = *im_;
  for (int i = 0; i < info_.n_neighbours; i++) {
    const Neighbour& n = m.nb[i];
    bool hit = n.byte == actual;
    if (n.fresh) {
      d.rank_n[fr] += 1;
      d.rank_hit[fr] += hit;
      fr++;
    }
  }
  // followers by age since their lookup: recover d from list order is not
  // possible here; count all followers in bucket 0
  for (int i = info_.n_fresh; i < info_.n_neighbours; i++) {
    d.fol_n[0] += 1;
    d.fol_hit[0] += m.nb[i].byte == actual;
  }
  double b = info_.best_cos;
  int cb = b < 0.5 ? 0 : (int)((b - 0.5) / 0.05) + 1;
  if (cb > 11) cb = 11;
  d.cos_n[cb] += 1;
  d.cos_hit[cb] += info_.nn_byte == actual;
  d.cos_top_hit[cb] += info_.top_byte == actual;
  d.sum_best += b;
  bool ch = info_.top_byte == actual, th = info_.tf_top == actual;
  d.top_hit += ch;
  d.tf_hit += th;
  d.both += ch && th;
  d.cache_only += ch && !th;
}

#else
struct SemCache::Diag {};
void SemCache::DiagByte(uint8_t) {}
#endif

// ---------------------------------------------------------------- Config
Config Config::ForStreamLength(uint64_t n, int key_width) {
  Config c;
  c.key_width = key_width;
  int l = CeilLog2(n < 1 ? 1 : n);
  c.ring_log2 = l < 12 ? 12 : (l > 24 ? 24 : l);
  c.history_log2 = l < 12 ? 12 : (l > 25 ? 25 : l);
  int tb = c.ring_log2 - 6;
  c.table_bits = tb < 10 ? 10 : (tb > kMaxBits ? kMaxBits : tb);
  return c;
}

// ------------------------------------------------------------- lifecycle
COLD_SIZE_ATTR SemCache::SemCache(const Config& cfg) : cfg_(cfg), im_(new Impl) {
  if (cfg_.bucket_slots < 15 || cfg_.bucket_slots > kMaxSlots) cfg_.bucket_slots = 16;
  if (cfg_.table_bits < 3) cfg_.table_bits = 3;  // three flippable bits
  if (cfg_.table_bits > kMaxBits) cfg_.table_bits = kMaxBits;
  if (cfg_.ring_log2 < 1) cfg_.ring_log2 = 1;
  if (cfg_.ring_log2 > 31) cfg_.ring_log2 = 31;
  // w270: (32 + ring_extra) << (ring_log2 - 5) entries; below 2^31
  if (cfg_.ring_extra < 0 || cfg_.ring_log2 < 5 || cfg_.ring_log2 > 30 || cfg_.ring_extra > 32) cfg_.ring_extra = 0;
  ring_n_ = cfg_.ring_extra ? (uint32_t)(32 + cfg_.ring_extra) << (cfg_.ring_log2 - 5)
                            : (uint32_t)((uint64_t)1 << cfg_.ring_log2);
  // the followers read up to 24 bytes past an entry that is >= 1,024 back
  if (cfg_.history_log2 < 11) cfg_.history_log2 = 11;
  if (cfg_.history_log2 > 31) cfg_.history_log2 = 31;
  if (cfg_.key_width < 1) cfg_.key_width = 1;
#if defined(SEMCACHE_EXPERIMENT_ENV)
  // Experiment hooks (they change the code; builds for experiments only):
  // SEMCACHE_LOOKUP / _STORE / _FOLLOW override the three p1 thresholds.
  if (const char* e = std::getenv("SEMCACHE_LOOKUP")) cfg_.lookup_below = std::atof(e);
  if (const char* e = std::getenv("SEMCACHE_STORE")) cfg_.store_below = std::atof(e);
  if (const char* e = std::getenv("SEMCACHE_FOLLOW")) cfg_.follow_below = std::atof(e);
#endif
#if defined(SEMCACHE_DIAG)
  if (std::getenv("SEMCACHE_DIAG")) diag_.reset(new Diag());
#endif
  Impl& m = *im_;
  m.width = cfg_.key_width;
  m.wpad = (m.width + 31) & ~31;
  m.proj.assign((size_t)kKeyDim * m.wpad, 0);
  m.msum.assign(m.width, 0.0);
  m.mean.assign(m.width, 0.0f);
  m.conv.assign(m.width, 0.0f);
  m.i8.assign(m.width, 0.0f);
  m.x8.assign(m.wpad, 0);
  std::memset(m.bm, 0, sizeof(m.bm));
  std::memset(m.set, 0, sizeof(m.set));
  std::memset(m.touched, 0, sizeof(m.touched));
  std::memset(m.acc, 0, sizeof(m.acc));

  // One generator, in this order: projection (128 rows of width), table
  // hyperplanes (16 x 18 rows of 128), sketch hyperplanes (128 rows of 128).
  // DECISION: with table_bits < 18 a table uses the first table_bits of its
  // 18 rows, so the generator sequence never depends on the configuration.
  Gen64 g{kSeed};
  for (int r = 0; r < kKeyDim; r++)
    for (int i = 0; i < m.width; i++) m.proj[(size_t)r * m.wpad + i] = g.Sign();
  // Generate all kTables * kMaxBits plane rows in canonical order, keeping only the
  // active first table_bits rows per table contiguously in m.planes.
  const int B = cfg_.table_bits;
  for (int tb = 0; tb < kTables; tb++)
    for (int j = 0; j < kMaxBits; j++) {
      int8_t* dst = j < B ? (m.planes + (tb * B + j) * kKeyDim) : nullptr;
      for (int i = 0; i < kKeyDim; i++) {
        int8_t sg = g.Sign();
        if (dst) dst[i] = sg;
      }
    }
  for (int r = 0; r < kSketchRows; r++)
    for (int i = 0; i < kKeyDim; i++) m.sketch[r * kKeyDim + i] = g.Sign();
#if SEMCACHE_HPROJ
  OrthoProj(m.proj.data(), m.width, m.wpad);  // after the shared generator: planes, sketch unchanged
#endif
  std::memset(qkey_, 0, sizeof(qkey_));
}

COLD_SIZE_ATTR SemCache::~SemCache() {
#if defined(SEMCACHE_DIAG)
  if (diag_) {
    const Diag& d = *diag_;
    double nb = d.nb > 0 ? d.nb : 1;
    std::fprintf(stderr,
                 "semcache-diag: bytes %.0f with neighbours %.0f; cache top right %.3f, tf top "
                 "right %.3f, both %.3f, cache only %.3f; mean best cos %.3f\n",
                 d.bytes, d.nb, d.top_hit / nb, d.tf_hit / nb, d.both / nb, d.cache_only / nb,
                 d.sum_best / nb);
    std::fprintf(stderr, "semcache-diag: fresh precision by rank:");
    for (int r = 0; r < kNeighbours; r += (r < 4 ? 1 : 4))
      std::fprintf(stderr, " r%d=%.3f", r + 1, d.rank_n[r] > 0 ? d.rank_hit[r] / d.rank_n[r] : 0.0);
    std::fprintf(stderr, "; followers %.3f (n %.0f)\n",
                 d.fol_n[0] > 0 ? d.fol_hit[0] / d.fol_n[0] : 0.0, d.fol_n[0]);
    std::fprintf(stderr, "semcache-diag: by best cos [share nn-right top-right]:");
    for (int i = 0; i < 12; i++)
      if (d.cos_n[i] > 0)
        std::fprintf(stderr, " %s%.2f:[%.3f %.3f %.3f]", i == 0 ? "<" : ">=",
                     i == 0 ? 0.5 : 0.5 + 0.05 * (i - 1), d.cos_n[i] / nb, d.cos_hit[i] / d.cos_n[i],
                     d.cos_top_hit[i] / d.cos_n[i]);
    std::fprintf(stderr, "\n");
  }
#endif
  Unmap(ring_, sz_ring_);
  Unmap(follow_, sz_follow_);
  Unmap(epos_, sz_epos_);
  Unmap(hist_, sz_hist_);
  Unmap(buckets_, sz_buckets_);
}

COLD_SIZE_ATTR void SemCache::Allocate() {
  size_t R = ring_n_;
  sz_ring_ = R * 64;
  sz_follow_ = R;
  sz_epos_ = R * 4;
  sz_hist_ = (size_t)1 << cfg_.history_log2;
  sz_buckets_ = (size_t)kTables * ((size_t)1 << cfg_.table_bits) * (cfg_.bucket_slots * sizeof(Slot));
  ring_ = (uint8_t*)MapZero(sz_ring_);
  follow_ = (uint8_t*)MapZero(sz_follow_);
  epos_ = (uint32_t*)MapZero(sz_epos_);
  hist_ = (uint8_t*)MapZero(sz_hist_);
  buckets_ = (uint8_t*)MapZero(sz_buckets_);
  if (!ring_ || !follow_ || !epos_ || !hist_ || !buckets_) {
    std::fprintf(stderr, "E553\n");  // failed allocation stops the run
    std::exit(1);
  }
}

size_t SemCache::BytesMapped() const {
  return sz_ring_ + sz_follow_ + sz_epos_ + sz_hist_ + sz_buckets_;
}

COLD_SIZE_ATTR void SemCache::Prefault() {
  if (!ring_) Allocate();
  std::memset(ring_, 0, sz_ring_);
  std::memset(follow_, 0, sz_follow_);
  std::memset(epos_, 0, sz_epos_);
  std::memset(hist_, 0, sz_hist_);
  std::memset(buckets_, 0, sz_buckets_);
}

// --------------------------------------------------------------- the key
// Steps 6 (first scaling, projection, second scaling).  The mean is the
// current one (the caller updates the sum first).
void SemCache::Reduce(const float* v, int8_t* key) const {
  Impl& m = *im_;
  const int w = m.width;
  // centred vector and its largest absolute component (single precision)
  float mx = 0.0f;
  float* c = m.conv.data();
  for (int i = 0; i < w; i++) {
    float x = cfg_.centre ? v[i] - m.mean[i] : v[i];
    if (!(x == x) || x > 3.0e38f || x < -3.0e38f) x = 0.0f;  // non-finite -> 0
    c[i] = x;
    float a = x < 0.0f ? -x : x;
    if (a > mx) mx = a;
  }
  float s = mx > 0.0f ? 127.0f / mx : 1.0f;
  int8_t* x8 = m.x8.data();
  for (int i = 0; i < w; i++) {
    float y = c[i] * s;
    if (y > 127.0f) y = 127.0f;
    if (y < -127.0f) y = -127.0f;
    x8[i] = (int8_t)RoundHalfAway(y);  // DECISION: ties away from zero
  }
  for (int i = w; i < m.wpad; i++) x8[i] = 0;
  // projection: exact integer sums with the signs of one row (|y| <= 24,384
  // for width 192; < 2^31 for any width below 16 M)
  alignas(64) int32_t y[kKeyDim];
  simd::SignDotRows(x8, m.proj.data(), kKeyDim, m.wpad, y);
  uint32_t M = 0;
  for (int i = 0; i < kKeyDim; i++) {
    uint32_t a = (uint32_t)(y[i] < 0 ? -y[i] : y[i]);
    if (a > M) M = a;
  }
  if (M == 0) {
    std::memset(key, 0, kKeyDim);
    return;
  }
  // second scaling: sign(y) * floor(|y| * 127 / M).  Exact by reciprocal
  // when |y|*127 < 2^22 and M < 2^15 (the spec's case, width <= 258); plain
  // integer division otherwise.  Both give the same integer.
  if (M < 65536u) {
    uint64_t rcp = (((uint64_t)1 << 40) + M - 1) / M;
    for (int i = 0; i < kKeyDim; i++) {
      uint32_t a = (uint32_t)(y[i] < 0 ? -y[i] : y[i]);
      int q = (int)(((uint64_t)a * 127u * rcp) >> 40);
      key[i] = (int8_t)(y[i] < 0 ? -q : q);
    }
  } else {
    for (int i = 0; i < kKeyDim; i++) {
      uint64_t a = (uint64_t)(y[i] < 0 ? -(int64_t)y[i] : y[i]);
      int q = (int)(a * 127u / M);
      key[i] = (int8_t)(y[i] < 0 ? -q : q);
    }
  }
}

void SemCache::ReduceForTest(const float* v, int8_t out[128]) const {
  Impl& m = *im_;
  if (m.mean_dirty && m.mcount > 0) {
    for (int i = 0; i < m.width; i++) m.mean[i] = (float)(m.msum[i] / (double)m.mcount);
    m.mean_dirty = false;
  }
  Reduce(v, out);
}

// ------------------------------------------------------------- insertion
void SemCache::StorePending(uint8_t following) {
  Impl& m = *im_;
  const uint32_t idx = ins_;
  const size_t r = wpos_;
  std::memcpy(ring_ + r * 64, m.pkey, 64);
  follow_[r] = following;
  epos_[r] = m.ppos;
  // In each table, in the key's own bucket, replace the slot with the
  // smallest counter (empty first, lowest slot on ties).
  for (int t = 0; t < kTables; t++) {
    uint8_t* b = buckets_ + (((size_t)t << cfg_.table_bits) | m.pbucket[t]) * (cfg_.bucket_slots * sizeof(Slot));
    int s = simd::OldestSlot(b, cfg_.bucket_slots);
    Slot sl{idx + 1, m.pskhi, m.psklo};  // 32-bit counter: streams < 2^32 bytes
    std::memcpy(b + 16 * s, &sl, 16);
  }
  ins_++;
  if (++wpos_ == ring_n_) wpos_ = 0;
  stats_.inserts = ins_;
  m.pend = false;
}

// ------------------------------------------------------------- followers
void SemCache::ClearFollowers() {
  Impl& m = *im_;
  m.newest.n = 0;
  for (int g = 0; g < kGens; g++) m.older[g].n = 0;
}

// Step 3 (second half): at the byte start of position pos_ (prev is the byte
// at pos_-1), age every generation; members whose continuation differs from
// the coded byte die.  A member of a lookup at L predicted the byte at its
// own position p for L, so at L+d it is checked against history[p + d - 1].
void SemCache::AdvanceFollowers(uint8_t prev) {
  Impl& m = *im_;
  const uint32_t hmask = (uint32_t)(((uint64_t)1 << cfg_.history_log2) - 1);
  Generation* gs[1 + kGens] = {&m.newest, &m.older[0], &m.older[1], &m.older[2], &m.older[3]};
  for (Generation* g : gs) {
    if (g->n == 0) continue;
    uint32_t d = pos_ - g->lpos;
    if (d > kFollowLen) {
      g->n = 0;
      continue;
    }
    for (int i = 0; i < g->n; i++) {
      Member& mb = g->m[i];
      if (mb.alive && hist_[(mb.pos + d - 1) & hmask] != prev) mb.alive = false;
    }
  }
}

// ---------------------------------------------------------------- lookup
// Steps 7-10 for the key in qkey_ (bucket numbers and sketch are already
// computed into the Impl).
void SemCache::Lookup(int n_probes, int n_rerank) {
  Impl& m = *im_;
  const int B = cfg_.table_bits;
  const uint64_t R = ring_n_;
  // Only entries whose byte lies at least 1,024 back: the bookmark of the
  // position 1,023 before the current one counts the entries before it.
  // DECISION: entry index < bookmark (the spec phrases it as "counter below
  // the bookmark" with counter = index + 1, which drops one extra entry; we
  // take the stated intent, "at least 1,024 stream bytes back").
  uint32_t limit = pos_ >= kMinDist - 1 ? m.bm[(pos_ - (kMinDist - 1)) & (kBookmarks - 1)] : 0;
#if SEMCACHE_XPAGE
  // w336: early in a document the cut is the document start minus SEMCACHE_XPAGE (only ever
  // later than the kMinDist cut, so pos_ - cut < kMinDist - 1 < kBookmarks)
  if (doc_start_ >= (uint32_t)SEMCACHE_XPAGE) {
    const uint32_t cut = doc_start_ - (uint32_t)SEMCACHE_XPAGE;
    if (cut + (kMinDist - 1) > pos_) limit = m.bm[cut & (kBookmarks - 1)];
  }
#endif
  m.nc = 0;
  m.nsel = 0;
  m.ntop = 0;
#if W367_PSORT
  const uint32_t min_idx = ins_ > R ? (uint32_t)(ins_ - R) : 0u;
  if (limit <= min_idx) return;
  const uint32_t span = limit - min_idx;
#else
  if (limit == 0) return;
#endif

  // Sliding prefetch 4 buckets ahead so LFBs stay saturated without thrashing.
  constexpr int kMaxTotalBuckets = kTables * kProbes;
  const int total_buckets = kTables * n_probes;
  constexpr int kPfAhead = 4;
  const bool wide_bucket = cfg_.bucket_slots > 16;
#if W361_SEMP
  const uint8_t* bptrs[kMaxTotalBuckets];
  const size_t bstride = (size_t)cfg_.bucket_slots * sizeof(Slot);
  for (int t = 0; t < kTables; t++) {
    const uint8_t* tbase = buckets_ + ((size_t)t << B) * bstride;
    for (int p = 0; p < n_probes; p++) bptrs[t * n_probes + p] = tbase + (size_t)m.probe[t][p] * bstride;
  }
  auto bucket_ptr = [&](int idx) -> const uint8_t* { return bptrs[idx]; };
#else
  auto bucket_ptr = [&](int idx) -> const uint8_t* {
    int t = idx >> 3, p = idx & 7;
    return buckets_ + (((size_t)t << B) | m.probe[t][p]) * (cfg_.bucket_slots * sizeof(Slot));
  };
#endif
  for (int k = 0; k < kPfAhead; k++) {
    const uint8_t* b = bucket_ptr(k);
    __builtin_prefetch(b);
    __builtin_prefetch(b + 64);
    __builtin_prefetch(b + 128);
    __builtin_prefetch(b + 192);
    if (wide_bucket) {
      __builtin_prefetch(b + 256);
      __builtin_prefetch(b + 320);
    }
  }
  int cnt[kSketchBits + 1];
  std::memset(cnt, 0, sizeof(cnt));
  const uint64_t qlo = m.qsklo;
  const uint32_t qhi = m.qskhi;
  const int bslots = cfg_.bucket_slots;
  uint32_t* __restrict cidx = m.cidx;
  uint8_t* __restrict cdist = m.cdist;
  int nc = 0;
  for (int k = 0; k < total_buckets; k++) {
    if (k + kPfAhead < total_buckets) {
      const uint8_t* pf = bucket_ptr(k + kPfAhead);
      __builtin_prefetch(pf);
      __builtin_prefetch(pf + 64);
      __builtin_prefetch(pf + 128);
      __builtin_prefetch(pf + 192);
      if (wide_bucket) {
        __builtin_prefetch(pf + 256);
        __builtin_prefetch(pf + 320);
      }
    }
    const Slot* s = (const Slot*)bucket_ptr(k);
    for (int i = 0; i < bslots; i++) {
      uint32_t ctr = s[i].ctr;
      if (ctr == 0) break;  // OldestSlot fills empty slots left-to-right
      uint32_t idx = ctr - 1;
      uint32_t ok = (uint32_t)((idx - min_idx) < span);
      int d = __builtin_popcountll(s[i].sklo ^ qlo) + __builtin_popcount(s[i].skhi ^ qhi);
      cidx[nc] = idx;
      cdist[nc] = (uint8_t)d;
      cnt[d] += (int)ok;
      nc += (int)ok;
    }
  }
  m.nc = nc;
  PROF(8);
  if (m.nc == 0) return;
#if W367_PSORT
  // w367: bit-identical partial counting sort + dedup in Hamming-distance bands
  const int nc_pad = (m.nc + 31) & ~31;
  for (int i = m.nc; i < nc_pad; i++) m.cdist[i] = 255;
  m.stamp++;
  if (m.stamp == 0) {  // wrapped: clear
    std::memset(m.set, 0, sizeof(m.set));
    m.stamp = 1;
  }
  const uint64_t st = (uint64_t)m.stamp << 32;
  int d_lo = 0;
  int start[kSketchBits + 1];
  const int band_mult = n_probes >= 24 ? 4 : 3;
  while (d_lo <= kSketchBits && m.nsel < n_rerank) {
    const int need = (n_rerank - m.nsel) * band_mult + 128;
    int d_hi = d_lo;
    int band_acc = 0;
    for (; d_hi <= kSketchBits; d_hi++) {
      start[d_hi] = band_acc;
      band_acc += cnt[d_hi];
      if (band_acc >= need) break;
    }
    if (d_hi > kSketchBits) d_hi = kSketchBits;
    if (band_acc > 0) {
      if (d_lo == 0 && d_hi == kSketchBits) {
        for (int i = 0; i < m.nc; i++) m.order[start[m.cdist[i]]++] = m.cidx[i];
      } else if (d_lo == 0) {
        simd::ScatterLeq(m.cdist, m.cidx, m.nc, (uint8_t)d_hi, start, m.order);
      } else {
#if defined(SEMCACHE_PROF)
        g_semcache_prof[14] += 1.0;
#endif
        for (int i = 0; i < m.nc; i++) {
          int d = m.cdist[i];
          if (d >= d_lo && d <= d_hi) m.order[start[d]++] = m.cidx[i];
        }
      }
      PROF(9);
      for (int i = 0; i < band_acc && m.nsel < n_rerank; i++) {
        uint32_t idx = m.order[i];
        uint32_t h = (uint32_t)((idx * 0x9E3779B1u) >> kSetShift);
        uint64_t want = st | idx;
        for (;;) {
          uint64_t v = m.set[h];
          if ((v & 0xffffffff00000000ull) != st) {
            m.set[h] = want;
            m.sel[m.nsel++] = idx;
            break;
          }
          if (v == want) break;
          h = (h + 1) & (kSetSize - 1);
        }
      }
      PROF(10);
    }
    d_lo = d_hi + 1;
  }
#else
  // counting sort by Hamming distance, stable in visiting order
  int start[kSketchBits + 1];
  int acc = 0;
  for (int d = 0; d <= kSketchBits; d++) {
    start[d] = acc;
    acc += cnt[d];
  }
  for (int i = 0; i < m.nc; i++) m.order[start[m.cdist[i]]++] = m.cidx[i];
  PROF(9);
  // first kRerank distinct entries (open-addressing set of kSetSize, per-lookup stamp)
  m.stamp++;
  if (m.stamp == 0) {  // wrapped: clear
    std::memset(m.set, 0, sizeof(m.set));
    m.stamp = 1;
  }
  const uint64_t st = (uint64_t)m.stamp << 32;
  for (int i = 0; i < m.nc && m.nsel < n_rerank; i++) {
    uint32_t idx = m.order[i];
    uint32_t h = (uint32_t)((idx * 0x9E3779B1u) >> kSetShift);
    uint64_t want = st | idx;
    for (;;) {
      uint64_t v = m.set[h];
      if ((v & 0xffffffff00000000ull) != st) {  // free place: new entry
        m.set[h] = want;
        m.sel[m.nsel++] = idx;
        break;
      }
      if (v == want) break;  // met again from another table
      h = (h + 1) & (kSetSize - 1);
    }
  }
  PROF(10);
#endif
  // re-rank by cosine: sliding prefetch of stored keys, then exact integer dot and
  // norm, one double division by the two norms
  constexpr int kKeyPf = 8;
  for (int i = 0; i < m.nsel && i < kKeyPf; i++) {
    __builtin_prefetch(ring_ + RingAt(m.sel[i]) * 64);
    __builtin_prefetch(epos_ + RingAt(m.sel[i]));
  }
  const double qn = (double)m.qnorm;
  constexpr double kInvRecencyTau = 1.0 / kRecencyTau;  // exact 2^-14 in IEEE-754
  double cut_mul = -1.0;
  for (int i = 0; i < m.nsel; i++) {
    if (i + kKeyPf < m.nsel) {
      __builtin_prefetch(ring_ + RingAt(m.sel[i + kKeyPf]) * 64);
      __builtin_prefetch(epos_ + RingAt(m.sel[i + kKeyPf]));
    }
    uint32_t idx = m.sel[i];
    const size_t ri = RingAt(idx);
    int32_t dot, nrm;
    simd::NibbleDotBias(qeven_, qodd_, m.qsum8, ring_ + ri * 64, &dot, &nrm);
    // Bit-identical early reject: skips sqrt + 2 double divisions on ~80% of candidates.
    if (cut_mul > 0.0) {
      if (dot <= 0) continue;
      double dd = (double)dot;
      if (dd * dd < cut_mul * (double)nrm) continue;
    }
    double cs = (nrm == 0 || m.qnorm == 0) ? 0.0 : (double)dot / sm::Sqrt(qn * (double)nrm);
    uint32_t age = pos_ - epos_[ri];
    cs += kRecencyBonus / (1.0 + (double)age * kInvRecencyTau);
    // keep the 32 largest, descending; an equal value stays behind the
    // earlier one
    if (m.ntop == kNeighbours && !(cs > m.top_cos[kNeighbours - 1])) continue;
    int j = m.ntop < kNeighbours ? m.ntop++ : kNeighbours - 1;
    while (j > 0 && cs > m.top_cos[j - 1]) {
      m.top_cos[j] = m.top_cos[j - 1];
      m.top_idx[j] = m.top_idx[j - 1];
      j--;
    }
    m.top_cos[j] = cs;
    m.top_idx[j] = idx;
    if (m.ntop == kNeighbours) {
      double th = m.top_cos[kNeighbours - 1] - kRecencyBonus - 1e-12;
      cut_mul = th > 0.0 ? (th * th * qn) : -1.0;
    }
  }
  for (int i = 0; i < m.ntop; i++) {
    __builtin_prefetch(follow_ + RingAt(m.top_idx[i]));
    __builtin_prefetch(epos_ + RingAt(m.top_idx[i]));
  }
}

// ---------------------------------------------------- neighbours (11-13)
void SemCache::BuildList(bool start_gen) {
  Impl& m = *im_;
  const uint32_t H = (uint32_t)((uint64_t)1 << cfg_.history_log2);
  const uint32_t hmask = H - 1;
  m.nn = 0;
  const double best_fresh = m.ntop > 0 ? m.top_cos[0] : 0.0;

  // fresh neighbours
  for (int i = 0; i < m.ntop; i++) {
    size_t r = RingAt(m.top_idx[i]);
    Neighbour& n = m.nb[m.nn++];
    n.byte = follow_[r];
    n.fresh = true;
    n.depth = 0;
    n.cos = (float)m.top_cos[i];
    n.rel = (float)(m.top_cos[i] - best_fresh);
    n.age = pos_ - epos_[r];
    n.w = sm::Exp((m.top_cos[i] - best_fresh) / kTemp);
    // exp(rel / 0.005) = exp(rel / 0.02)^4: two multiplications, no exp
    n.ws = n.w * n.w;
    n.ws = n.ws * n.ws;
  }
  info_.n_fresh = m.ntop;

  // generations
  const Generation* followed[kGens];
  if (start_gen) {
    if (m.newest.n > 0) {
      m.head = (m.head + 1) & (kGens - 1);
      m.older[m.head] = m.newest;
    }
    Generation& g = m.newest;
    g.lpos = pos_;
    g.best = (float)best_fresh;
    g.n = m.ntop;
    for (int i = 0; i < m.ntop; i++) {
      size_t r = RingAt(m.top_idx[i]);
      g.m[i].pos = epos_[r];
      g.m[i].cos = (float)m.top_cos[i];
      // alive if its whole continuation still lies inside the history ring
      g.m[i].alive = (uint64_t)(pos_ - epos_[r]) + kFollowLen + 1 <= H;
      g.m[i].w = m.nb[i].w;  // weights relative to this lookup's best cosine
      g.m[i].ws = m.nb[i].ws;
    }
    for (int k = 0; k < kGens; k++) followed[k] = &m.older[(m.head - k) & (kGens - 1)];
  } else {
    followed[0] = &m.newest;
    for (int k = 1; k < kGens; k++) followed[k] = &m.older[(m.head - (k - 1)) & (kGens - 1)];
  }

  // followers; the weights are relative to the best cosine of the member's
  // own lookup, computed once when the generation starts
  double best_follow = 0.0;
  bool have_follow = false;
  for (int k = 0; k < kGens; k++) {
    const Generation* g = followed[k];
    if (g->n == 0) continue;
    uint32_t d = pos_ - g->lpos;  // 1..24
    bool any = false;
    for (int i = 0; i < g->n; i++) {
      const Member& mb = g->m[i];
      if (!mb.alive) continue;
      Neighbour& n = m.nb[m.nn++];
      n.byte = hist_[(mb.pos + d) & hmask];
      n.fresh = false;
      n.depth = static_cast<uint8_t>(d);
      n.cos = mb.cos;
      n.rel = mb.cos - g->best;
      n.age = g->lpos - mb.pos;
      n.w = mb.w;
      n.ws = mb.ws;
      any = true;
    }
    if (any && !have_follow) {
      have_follow = true;
      best_follow = g->best;
    }
  }

  info_.n_neighbours = m.nn;
  info_.neighbours = m.nb;
  if (m.nn == 0) return;

  // group sums, groups in ascending byte order; totals in list order
  double tot[kKinds] = {0, 0, 0, 0, 0, 0, 0};
  for (int i = 0; i < m.nn; i++) {
    const Neighbour& n = m.nb[i];
    double v[kKinds];
    v[kMain] = n.w;
    v[kSharp] = n.ws;
    v[kEqual] = 1.0;
    v[kFresh] = n.fresh ? n.w : 0.0;
    v[kFollowed] = n.fresh ? 0.0 : n.w;
    v[kNear] = n.age < kNearAge ? n.w : 0.0;
    v[kFar] = n.age < kNearAge ? 0.0 : n.w;
    double* a = m.acc[n.byte];
    m.touched[n.byte >> 6] |= (uint64_t)1 << (n.byte & 63);
    for (int k = 0; k < kKinds; k++) {
      a[k] = a[k] + v[k];
      tot[k] = tot[k] + v[k];
    }
  }
  int ng = 0, top = -1;
  double topm = -1.0;
  for (int w = 0; w < 4; w++) {
    uint64_t bits = m.touched[w];
    while (bits) {
      int b = w * 64 + __builtin_ctzll(bits);
      bits &= bits - 1;
      Group& g = m.groups[ng++];
      g.byte = (uint8_t)b;
      for (int k = 0; k < kKinds; k++) {
        g.m[k] = (float)m.acc[b][k];
        m.acc[b][k] = 0.0;
      }
      if (g.m[kMain] > topm) {  // strict: the smaller byte wins ties
        topm = g.m[kMain];
        top = b;
      }
    }
    m.touched[w] = 0;
  }
  // DECISION: top byte chosen on the float group masses the predictor sees
  for (int k = 0; k < kKinds; k++) info_.total[k] = (float)tot[k];
  info_.has_neighbours = true;
  info_.n_groups = ng;
  info_.groups = m.groups;
  info_.top_byte = top;
  info_.nn_byte = m.nb[0].byte;
  info_.nn_age = m.nb[0].age;
  double best = m.ntop > 0 ? best_fresh : best_follow;
  info_.best_cos = best;
  info_.sim_class = best < kClass1 ? 1 : (best < kClass2 ? 2 : 3);
  double sc = (best - 0.9) * 10.0;
  info_.sim_col = (float)(sc > 1.0 ? 1.0 : (sc < -1.0 ? -1.0 : sc));
}

// ------------------------------------------------------------ byte start
const ByteInfo* SemCache::ByteStart(uint8_t prev, const Trigger& t, const int8_t* key) {
  Impl& m = *im_;
  if (!key) return ByteStart(prev, t, (const float*)nullptr);
  for (int i = 0; i < m.width; i++) m.i8[i] = (float)key[i];  // exact
  return ByteStart(prev, t, m.i8.data());
}

const ByteInfo* SemCache::ByteStart(uint8_t prev, const Trigger& t, const float* key) {
  if (!ring_) Allocate();
  Impl& m = *im_;
  // reset the summary (pointers stay valid until the next call)
  if (started_ && diag_) DiagByte(prev);  // the previous byte's summary, before the reset
  info_ = ByteInfo();
  stats_.bytes++;

  if (started_) {
    // 1. store the pending entry with the byte that followed it
    PROF(0);
    if (m.pend) StorePending(prev);
    PROF(1);
    // 2./3. advance the position, write the history, age the followers.
    // (The hit rate and the previous-byte features of step 2 belong to the
    // end stage, src/predictor/end_stage.cpp.)
    hist_[pos_ & (uint32_t)(((uint64_t)1 << cfg_.history_log2) - 1)] = prev;
    pos_++;
    AdvanceFollowers(prev);
  } else {
    // DECISION: the 0 passed before the first byte is not a stream byte; it
    // is neither stored as a following byte nor written to the history.
    started_ = true;
    m.pend = false;
  }
  // 4. bookmark: entries whose byte lies before this position
  m.bm[pos_ & (kBookmarks - 1)] = ins_;
#if SEMCACHE_DOCSRC
  if (doc_src_ && *doc_src_ != doc_seen_) {  // w336: a document started since the last byte
    doc_seen_ = *doc_src_;
    doc_start_ = pos_;
  }
#endif

  // 5. trigger
  if (t.zone != 0 || !t.tf_live || !t.tf_row) {
    ClearFollowers();
    return &info_;
  }
  const float* row = t.tf_row;
  int t1 = 0;
  for (int i = 1; i < 256; i++)
    if (row[i] > row[t1]) t1 = i;
  double sum = 0.0, rest = 0.0;
  for (int i = 0; i < 256; i++) {
    sum = sum + (double)row[i];
    if (i != t1) rest = rest + (double)row[i];
  }
  info_.tf_sum = sum;
  info_.triggered = true;
  info_.tf_top = t1;
  stats_.triggered++;
  if (!(sum > 0.0)) return &info_;  // not a distribution; nothing happens
  // DECISION: p1 = 1 - rest/sum (see semcache_math.h; the original goes
  // through a single-precision -log2 and exp2 for the same quantity)
  double p1 = 1.0 - rest / sum;
  info_.p1 = p1;
  const bool look = p1 < cfg_.lookup_below;
  const bool store = p1 < cfg_.store_below;
  const bool gen = p1 < cfg_.follow_below;
  if (!look && !store) return &info_;  // followers keep ageing
#if W361_SEMP && W384_DYN
  int n_probes = 1;
  int n_rerank = 0;
  if (look) {
    if (p1 >= W384_T1_MILLI * 0.001) {
      n_probes = W384_P1;
      n_rerank = W384_R1;
    } else if (p1 >= W384_T2_MILLI * 0.001) {
      n_probes = W384_P2;
      n_rerank = W384_R2;
    } else {
      n_probes = W384_P3;
      n_rerank = W384_R3;
    }
  }
#else
  const int n_probes = look ? kProbes : 1;
  const int n_rerank = look ? kRerank : 0;
#endif
  info_.looked_up = look;
  info_.stored = store;
  info_.generation = gen;
  stats_.lookups += look;
  stats_.stores += store;
  stats_.generations += gen;

  // 6. the key
  const float* src = key ? key : key_src_;
  if (!src) return &info_;  // no state available: behave as no neighbours
  if (gen && m.mcount < cfg_.mean_count) {
    for (int i = 0; i < m.width; i++) {
      float x = src[i];
      if (!(x == x) || x > 3.0e38f || x < -3.0e38f) x = 0.0f;
      m.msum[i] = m.msum[i] + (double)x;
    }
    m.mcount++;
    m.mean_dirty = true;
  }
  // the mean is sum/count rounded to float per component; once the count
  // reaches its limit it is converted one last time and stays fixed
  if (m.mean_dirty && m.mcount > 0) {
    for (int i = 0; i < m.width; i++) m.mean[i] = (float)(m.msum[i] / (double)m.mcount);
    m.mean_dirty = false;
  }
  PROF(0);
  Reduce(src, qkey_);
  PROF(2);
  int32_t qn = 0, qsum = 0;
  int kmax = 0;
  for (int i = 0; i < kKeyDim; i++) {
    qn += qkey_[i] * qkey_[i];
    qsum += qkey_[i];
    int a = qkey_[i] < 0 ? -qkey_[i] : qkey_[i];
    if (a > kmax) kmax = a;
  }
  m.qnorm = qn;
  m.qsum8 = qsum * 8;
  for (int i = 0; i < 64; i++) {
    qeven_[i] = qkey_[2 * i];
    qodd_[i] = qkey_[2 * i + 1];
  }

  // 7. bucket numbers (+ the three least certain bits flipped)
  const int B = cfg_.table_bits;
  alignas(64) int32_t pd[kTables * kMaxBits];
  simd::SignDotRows(qkey_, m.planes, kTables * B, kKeyDim, pd);
  // DECISION (w086): the spec xors a hash of the previous stream byte into
  // every bucket number, so a query only meets states that followed the same
  // byte.  The transformer state already encodes that byte; keying the
  // buckets on it only splits the memory.  Without it: S15 x3 (transformer
  // on) -0.0084 % alone, all three samples (previous byte's class instead:
  // -0.0063 %).
  for (int tb = 0; tb < kTables; tb++) {
    const int32_t* d = pd + tb * B;
    uint32_t num = 0;
    for (int j = 0; j < B; j++) num |= (uint32_t)(d[j] > 0) << (B - 1 - j);
    m.probe[tb][0] = num;
    // three least certain hyperplanes: smallest |dot|, ties to the earlier
    // hyperplane.  DECISION: "lower bit position" read as hyperplane index.
    // Branchless: sort keys |dot| * 32 + j are distinct and order ties by
    // j; three passes of a minimum above the previous one.
    uint32_t key[kMaxBits];
    for (int j = 0; j < B; j++) key[j] = ((uint32_t)(d[j] < 0 ? -d[j] : d[j]) << 5) | (uint32_t)j;
#if W361_SEMP
    // w361/w397: exact Lv et al. (2007) shift-expand multi-probe for runtime n_probes,
    // with exact O(B) fast paths for n_probes == 1, 2, 4.
    if (n_probes <= 1) continue;
    if (n_probes == 2) {
      uint32_t mn = key[0];
      for (int j = 1; j < B; j++)
        if (key[j] < mn) mn = key[j];
      m.probe[tb][1] = num ^ (1u << (B - 1 - (int)(mn & 31)));
      continue;
    }
    const int ma = B < n_probes - 1 ? B : n_probes - 1;
    for (int i = 1; i < B; i++) {
      uint32_t v = key[i];
      if (i >= ma && key[ma - 1] <= v) continue;
      int j = i < ma ? i : ma;
      while (j > 0 && key[j - 1] > v) {
        key[j] = key[j - 1];
        j--;
      }
      key[j] = v;
    }
    uint64_t sq[kMaxBits];
    uint32_t bit[kMaxBits];
    for (int q = 0; q < ma; q++) {
      uint64_t a = key[q] >> 5;
      sq[q] = a * a;
      bit[q] = 1u << (B - 1 - (int)(key[q] & 31));
    }
    if (n_probes == 4 && ma >= 3) {
      m.probe[tb][1] = num ^ bit[0];
      m.probe[tb][2] = num ^ bit[1];
      uint64_t k01 = ((sq[0] + sq[1]) << 23) | ((uint64_t)(bit[0] | bit[1]) << 5) | 1u;
      uint64_t k2 = (sq[2] << 23) | ((uint64_t)bit[2] << 5) | 2u;
      m.probe[tb][3] = num ^ (k01 < k2 ? (bit[0] | bit[1]) : bit[2]);
      continue;
    }
    uint64_t heap[kProbes * 2];
    int hn = 0;
    auto hpush = [&](uint64_t val) {
      int c = hn++;
      while (c > 0) {
        int par = (c - 1) >> 1;
        if (heap[par] <= val) break;
        heap[c] = heap[par];
        c = par;
      }
      heap[c] = val;
    };
    if (ma > 0) hpush((sq[0] << 23) | ((uint64_t)bit[0] << 5) | 0u);
    for (int q = 0; q < n_probes - 1; q++) {
      if (hn == 0) {
        m.probe[tb][1 + q] = num;
        continue;
      }
      uint64_t top = heap[0];
      uint64_t last = heap[--hn];
      if (hn > 0) {
        int c = 0;
        for (;;) {
          int l = 2 * c + 1;
          if (l >= hn) break;
          if (l + 1 < hn && heap[l + 1] < heap[l]) l++;
          if (last <= heap[l]) break;
          heap[c] = heap[l];
          c = l;
        }
        heap[c] = last;
      }
      uint64_t sc = top >> 23;
      uint32_t mk = (uint32_t)((top >> 5) & 0x3FFFFu);
      int mx = (int)(top & 31u);
      m.probe[tb][1 + q] = num ^ mk;
      if (q + 1 < n_probes - 1 && mx + 1 < ma) {
        uint64_t nx = (uint64_t)(mx + 1);
        hpush(((sc - sq[mx] + sq[mx + 1]) << 23) | ((uint64_t)((mk ^ bit[mx]) | bit[mx + 1]) << 5) | nx);
        hpush(((sc + sq[mx + 1]) << 23) | ((uint64_t)(mk | bit[mx + 1]) << 5) | nx);
      }
    }
#elif W331_MP
    uint32_t lo = 0;
    // w331: multi-probe LSH (Lv et al. 2007).  The 7 extra buckets are the 7
    // most likely perturbation sets of the 7 smallest-margin hyperplanes,
    // scored by the sum of squared margins.  By dominance (dropping a member
    // or swapping it for a smaller-margin one never raises the score) only 12
    // sets can be among the best 7: singles {0}..{6}, pairs {0,1} {0,2}
    // {0,3} {1,2}, triple {0,1,2}.  Keys score << 4 | set index are distinct;
    // ties go to the lower index.  Missing hyperplanes (B < 7): score
    // saturated, the probe repeats the own bucket.  Same 8 bucket reads.
    uint64_t sq[kProbes - 1];
    uint32_t bit[kProbes - 1];
    for (int q = 0; q < kProbes - 1; q++) {
      uint32_t mn = 0xffffffffu;
      for (int j = 0; j < B; j++) {
        uint32_t k = key[j] >= lo ? key[j] : 0xffffffffu;
        mn = k < mn ? k : mn;
      }
      const bool ok = mn != 0xffffffffu;
      const uint64_t a = mn >> 5;
      sq[q] = ok ? a * a : (uint64_t)1 << 40;
      bit[q] = ok ? 1u << (B - 1 - (int)(mn & 31)) : 0u;
      lo = mn + 1;
    }
    // set index -> (score, mask); order: {0} {1} {2} {0,1} {3} {0,2} {4}
    // {0,3} {1,2} {5} {0,1,2} {6}
    constexpr int kSets = 12;
    const uint64_t big = (uint64_t)1 << 40;
    uint64_t sc[kSets];
    uint32_t mk[kSets];
    sc[0] = sq[0], mk[0] = bit[0];
    sc[1] = sq[1], mk[1] = bit[1];
    sc[2] = sq[2], mk[2] = bit[2];
    sc[3] = sq[0] + sq[1], mk[3] = bit[0] | bit[1];
    sc[4] = sq[3], mk[4] = bit[3];
    sc[5] = sq[0] + sq[2], mk[5] = bit[0] | bit[2];
    sc[6] = sq[4], mk[6] = bit[4];
    sc[7] = sq[0] + sq[3], mk[7] = bit[0] | bit[3];
    sc[8] = sq[1] + sq[2], mk[8] = bit[1] | bit[2];
    sc[9] = sq[5], mk[9] = bit[5];
    sc[10] = sq[0] + sq[1] + sq[2], mk[10] = bit[0] | bit[1] | bit[2];
    sc[11] = sq[6], mk[11] = bit[6];
    uint64_t sk[kSets];
    for (int s = 0; s < kSets; s++) sk[s] = ((sc[s] >= big ? big : sc[s]) << 4) | (uint64_t)s;
    uint64_t slo = 0;
    for (int q = 0; q < kProbes - 1; q++) {
      uint64_t mn = ~(uint64_t)0;
      for (int s = 0; s < kSets; s++) {
        uint64_t k = sk[s] >= slo ? sk[s] : ~(uint64_t)0;
        mn = k < mn ? k : mn;
      }
      m.probe[tb][1 + q] = (mn >> 4) < big ? num ^ mk[mn & 15] : num;
      slo = mn + 1;
    }
#else
    uint32_t lo = 0;
    for (int q = 0; q < kProbes - 1; q++) {
      uint32_t mn = 0xffffffffu;
      for (int j = 0; j < B; j++) {
        uint32_t k = key[j] >= lo ? key[j] : 0xffffffffu;
        mn = k < mn ? k : mn;
      }
      // fewer than kProbes - 1 hyperplanes: repeat the own bucket
      m.probe[tb][1 + q] = mn != 0xffffffffu ? num ^ (1u << (B - 1 - (int)(mn & 31))) : num;
      lo = mn + 1;
    }
#endif
  }

  PROF(3);
  // 8. sketch
  alignas(64) int32_t sd[kSketchBits];
  simd::SignDotRows(qkey_, m.sketch, kSketchBits, kKeyDim, sd);
  uint64_t lo = 0;
  uint32_t hi = 0;
  for (int i = 0; i < 64; i++) lo |= (uint64_t)(sd[i] > 0) << i;
  for (int i = 64; i < kSketchBits; i++) hi |= (uint32_t)(sd[i] > 0) << (i - 64);
  m.qsklo = lo;
  m.qskhi = hi;

  if (store) {
    // storage form: 7 / max|k|, rounded to nearest (ties away), two 4-bit
    // two's-complement values per byte, even component in the low half
    for (int i = 0; i < 64; i++) {
      int v2[2];
      for (int h = 0; h < 2; h++) {
        int k = qkey_[2 * i + h];
        int a = k < 0 ? -k : k;
        int q = kmax ? (a * 14 + kmax) / (2 * kmax) : 0;
        v2[h] = k < 0 ? -q : q;
      }
      m.pkey[i] = (uint8_t)((v2[0] & 15) | ((v2[1] & 15) << 4));
    }
    m.pend = true;
    m.psklo = lo;
    m.pskhi = hi;
    for (int tb = 0; tb < kTables; tb++) m.pbucket[tb] = m.probe[tb][0];
    m.ppos = pos_;
  }

  // 9./10. candidates and ranking
  PROF(4);
  if (look) Lookup(n_probes, n_rerank);
  else m.ntop = 0;
  PROF(11);
  info_.candidates = m.nc;
  info_.selected = m.nsel;
  stats_.candidates += m.nc;
  stats_.selected += m.nsel;

  // 11.-13. followers, neighbour list, groups
  BuildList(gen);
  PROF(6);
  if (info_.has_neighbours) {
    stats_.with_neighbours++;
    stats_.fresh += info_.n_fresh;
    stats_.followers += info_.n_neighbours - info_.n_fresh;
  }
  return &info_;
}

// --------------------------------------------------------------- readouts
bool SemCache::BitReadout(const ByteInfo* info, int bitctx, int bitpos, int kind, double* x,
                          double* c) {
  *x = 0.0;
  *c = 0.0;
  if (!info || !info->has_neighbours) return false;
  float m0 = 0.0f, m1 = 0.0f;  // same float summation as the predictor
  for (int i = 0; i < info->n_groups; i++) {
    const Group& g = info->groups[i];
    if (!InNode(g.byte, bitctx, bitpos)) continue;
    if ((g.byte >> (7 - bitpos)) & 1) m1 += g.m[kind];
    else m0 += g.m[kind];
  }
  double T = info->total[kind];
  if (!(T > 0.0) || !((double)m0 + (double)m1 > 0.0)) return false;
  *x = sm::Log(((double)m1 / T + 0.01) / ((double)m0 / T + 0.01));
  *c = ((double)m0 + (double)m1) / T;
  return true;
}

bool SemCache::ByteDistribution(const ByteInfo* info, double eps, float out[256]) {
  if (!info || !info->has_neighbours || !(info->total[kMain] > 0.0f)) {
    for (int i = 0; i < 256; i++) out[i] = 1.0f / 256.0f;
    return false;
  }
  double T = info->total[kMain];
  double base = eps / (1.0 + 256.0 * eps);
  for (int i = 0; i < 256; i++) out[i] = (float)base;
  for (int i = 0; i < info->n_groups; i++)
    out[info->groups[i].byte] =
        (float)(((double)info->groups[i].m[kMain] / T + eps) / (1.0 + 256.0 * eps));
  return true;
}

}  // namespace semcache
}  // namespace neif
