// internal.h — implementation details of src/models (not part of the public interface;
// included by the module's .cpp files and by tests/models_unit.cpp).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "models.h"

namespace models {
namespace detail {

// ---------------------------------------------------------------- memory
// Zero-filled, page-aligned, lazily committed (anonymous mmap). On Linux the interior
// is advised for transparent huge pages (this replaces the spec's allocation registry,
// which only ever affected speed).
void* bigAlloc(size_t bytes);  // exits with E40 on failure
[[noreturn]] void fail(const char* code);
void bigFree(void* p, size_t bytes);

inline void prefetch(const void* p) { __builtin_prefetch(p, 0, 3); }
inline void prefetchW(const void* p) { __builtin_prefetch(p, 1, 3); }

// ---------------------------------------------------------------- hashing
inline uint64_t mix64(uint64_t x) {  // splitmix64 finaliser
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 31;
  return x;
}

// ---------------------------------------------------------------- stretch
// log2 for normal x > 0: exponent plus a degree-5 least-squares polynomial of the mantissa
// fraction (max abs error 2.9e-5, exact 0 at powers of two). No divisions, no branches,
// elementwise, so it auto-vectorises and the vector and scalar forms agree bit for bit.
// Precision note: the stretched inputs feed a mixer; 4e-5 nats of error are far below
// anything that changes a weight decision, and this costs ~1/5 of an exact logf.
inline float fastLog2(float x) {
  uint32_t b;
  std::memcpy(&b, &x, 4);
  const float e = float(int(b >> 23) - 127);
  const uint32_t mb = (b & 0x007FFFFFu) | 0x3F800000u;
  float f;
  std::memcpy(&f, &mb, 4);
  f -= 1.0f;
  float y = 0.0458871838f;
  y = y * f - 0.194426288f;
  y = y * f + 0.41542466f;
  y = y * f - 0.708682904f;
  y = y * f + 1.44182587f;
  return e + y * f;
}

// e^x for |x| <= ~80 by 2^i * 2^f with a degree-7 polynomial for 2^f, f in [-0.5, 0.5]
// (relative error ~2e-9). Pure IEEE arithmetic, so it does not depend on the C library.
inline double fastExp(double x) {
  const double y = x * 1.4426950408889634;  // log2(e)
  const double i = __builtin_floor(y + 0.5);
  const double f = (y - i) * 0.6931471805599453;  // back to natural units, |f| <= 0.347
  double p = 1.0 / 5040;
  p = p * f + 1.0 / 720;
  p = p * f + 1.0 / 120;
  p = p * f + 1.0 / 24;
  p = p * f + 1.0 / 6;
  p = p * f + 0.5;
  p = p * f + 1.0;
  p = p * f + 1.0;
  const int64_t bits = (int64_t(i) + 1023) << 52;
  double s;
  std::memcpy(&s, &bits, 8);
  return p * s;
}

// ln(p/(1-p)) with p clamped to [1e-6, 1-1e-6] and the result clamped to the stretch
// bounds, for n values (n a multiple of 4 avoids a scalar tail).
inline void stretchBatch(const float* p, float* out, int n) {
  for (int i = 0; i < n; i++) {
    float x = p[i];
    x = x < 1e-6f ? 1e-6f : x;
    x = x > 0.999999f ? 0.999999f : x;
    float v = (fastLog2(x) - fastLog2(1.0f - x)) * 0.693147180559945f;
    v = v < kStretchMin ? kStretchMin : v;
    v = v > kStretchMax ? kStretchMax : v;
    out[i] = v;
  }
}

// ---------------------------------------------------------------- state machines
extern const uint8_t kNsNext[256][2];  // nonstationary table (SPEC 7), verbatim

inline uint8_t runMapNext(uint8_t s, int bit) {
  if (bit) return s < 128 ? 128 : (s == 255 ? 255 : uint8_t(s + 1));
  return s >= 128 ? 0 : (s == 127 ? 127 : uint8_t(s + 1));
}
inline float runMapInit(int s) { return s < 128 ? float(128 - s) / 256.0f : float(s) / 256.0f; }

// ---------------------------------------------------------------- bracket context
// Context value 256*(opener+1)+distance (SPEC 7 "Bracket context", distance limit 256).
// The spec's stack is unbounded (its trimming test is dead). Decision: keep the newest 256
// entries in a ring; this differs from the spec only when more than 256 openers are open at
// once (entries below the top do not age, so that needs 256 nested unclosed openers).
struct BracketContext {
  static constexpr int kLimit = 256;
  uint8_t op[256];
  uint16_t dist[256];
  uint32_t depth = 0;  // number of live entries (<= 256)
  uint32_t top = 0;    // ring index of the top entry
  uint64_t value = 0;
  int row = 0;  // compact row for the direct model: class(1..4)*256 + distance, 0 = empty

  static int cls(uint8_t c) {  // 0 = not an opener
    return c == '(' ? 1 : c == 'P' ? 2 : c == '[' ? 3 : c == 'L' ? 4 : 0;
  }
  static uint8_t closer(uint8_t o) { return o == '(' ? ')' : o == 'P' ? 'R' : o == '[' ? ']' : 'N'; }
  void update(uint8_t c);
};

// ---------------------------------------------------------------- bracket byte model
// SPEC 7 "Bracket model". The distribution is always "uniform" or "mass ps on one closer
// byte, q on every other byte", restricted to the vocabulary, so the bit probability is
// computed in O(1) from a prefix count of the vocabulary instead of summing 256 values.
struct BracketByteModel {
  static constexpr int kDistLimit = 200, kStackLimit = 10;
  static constexpr uint32_t kStatLimit = 100000;
  uint32_t closings[6][kDistLimit];
  uint32_t opportunities[6][kDistLimit];
  uint8_t sop[kStackLimit + 1];
  uint16_t sdist[kStackLimit + 1];
  int depth = 0;
  // current distribution
  int special = -1;  // byte with mass ps, -1 = uniform
  float ps = 0, q = 1;
  uint16_t vcount[257];  // prefix counts of the vocabulary
  uint8_t vocab[256];

  void init(const uint8_t* vocab256);
  static int opIndex(uint8_t c) {
    switch (c) {
      case '(': return 0;
      case 'P': return 1;
      case '[': return 2;
      case 'L': return 3;
      case '\'': return 4;
      case '"': return 5;
      default: return -1;
    }
  }
  static uint8_t closerOf(uint8_t c) {
    return c == '(' ? ')' : c == 'P' ? 'R' : c == '[' ? ']' : c == 'L' ? 'N' : c;
  }
  void setFrom(int oi, uint8_t opener, int d);
  void byteUpdate(uint8_t c);
  float mass(int lo, int hi) const {
    float m = q * float(vcount[hi + 1] - vcount[lo]);
    if (special >= lo && special <= hi && vocab[special]) m += ps - q;
    return m;
  }
  // P(next bit = 1) given the partial byte with leading 1.
  float bitProb(uint32_t bitctx) const {
    int k = 31 - __builtin_clz(bitctx);  // bits known
    int lo = int((bitctx - (1u << k)) << (8 - k));
    int hi = lo + (1 << (8 - k)) - 1;
    int mid = lo + ((hi - lo) >> 1);
    float tot = mass(lo, hi);
    if (!(tot > 0.0f)) return 0.5f;
    return mass(mid + 1, hi) / tot;
  }
};

// ---------------------------------------------------------------- grammar match
// SPEC 7 "Grammar match model": title echo (KMP) and piped-link copy tracker.
struct GrammarMatch {
  // bit level
  bool has = false;
  uint8_t expected = 0;
  int sidx = 0;
  int bitpos = 7;  // bit of expected byte under the mask
  float conf[256];
  uint16_t cnt[256];
  float rate[202];
  // title tracker
  uint64_t last8 = 0;
  bool capturing = false;
  uint8_t cap[256];
  int caplen = 0;
  uint8_t title[256];
  int tlen = 0;
  int fail[256];
  int echo = 0;
  // bracket tracker
  enum { IDLE, TARGET, LABEL, POST, SCAN } bs = IDLE;
  uint8_t target[512];
  int targlen = 0;
  int copypos = 0;
  int labelcount = 0;

  GrammarMatch();
  float p() const {  // only meaningful when has
    int e = (expected >> bitpos) & 1;
    return e ? conf[sidx] : 1.0f - conf[sidx];
  }
  void learn(int bit);
  void byteUpdate(uint8_t c);
  static bool isAbort(uint8_t c) { return c <= 5 || c == 8 || c == 10 || (c >= 14 && c <= 16); }
};

// ---------------------------------------------------------------- word label model
// SPEC 7 "The word-label model": online log-bilinear model over dictionary code words.
class WordLabel {
 public:
  static constexpr int D = 96;
  static constexpr int kRanks = 54857;
  static constexpr int kNodes = 131072;
  static constexpr int kCtx = 16;

  WordLabel();
  ~WordLabel();
  void reset();          // back to the initial state (re-seeds the embeddings)
  float predict();       // clamped logit, exactly 0 when silent
  void update(int bit);  // learn + byte assembly + token parsing
  // diagnostics
  int lastRank() const { return ring_[0]; }
  uint64_t wordsCompleted() const { return words_; }

 private:
  void rebuildContext();
  int nodeIndex() const;
  void completeWord(int rank);
  void abortToken();
  void parseByte(int b);

  float* block_ = nullptr;  // one allocation: emb | node | bias
  float* emb_ = nullptr;
  float* node_ = nullptr;
  float* bias_ = nullptr;
  alignas(64) float topic_[D];
  alignas(64) float cvec_[D];
  alignas(64) float acc_[D];
  float decay_[kCtx];
  int ring_[kCtx];
  bool stale_ = true;
  // byte assembly / parse
  int tok_ = 0;  // 0 boundary, 1 after one prefix, 2 after two prefixes, 3 escaped literal
  int p1_ = 0, p2_ = 0;
  int nbits_ = 0, partial_ = 0;
  bool active_ = false;
  int bytepos_ = 0;
  int idx_ = 1;
  // current prediction
  int cur_node_ = -1;
  float cur_p_ = 0.5f;
  uint64_t words_ = 0;
};

}  // namespace detail
}  // namespace models
