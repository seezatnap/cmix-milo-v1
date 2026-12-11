// semcache.h - SEMCACHE (SPEC chapter 12): a nearest-neighbour memory over
// transformer states.
//
// For a stream byte the transformer is unsure about, the state that feeds the
// transformer's last MLP (192 floats, tf::Engine::last_key()) is reduced to a
// 128-value int8 key, looked up through 16 locality-sensitive hash tables in a
// ring of earlier keys, and the bytes that followed the most similar earlier
// states (plus the continuations of earlier lookups, "followers") give a
// second opinion on the next byte.
//
// Division of labour (matches src/predictor):
//   * this module: memory, key reduction, insertion, lookup, ranking,
//     followers, neighbour list, the per-byte group masses and summary
//     (everything chapter 12 steps 1-13 describe);
//   * src/predictor: the per-bit readout used for the row (log-odds column
//     562, BITLSTM columns 35-38) and the SEMCACHE end stage + top-1 stage
//     (chapter 6), which read the ByteInfo returned here.  BitReadout() below
//     computes the same readout for tests and for anyone not using the
//     predictor's copy.
//
// Calling discipline: ByteStart() once per *stream* byte (both directions,
// never for injected bytes), before the byte's first bit, with the previous
// stream byte (0 on the very first call; that value is ignored).  The key
// vector must be the transformer state of the last *read* row, i.e. the state
// that predicted the byte about to be coded.
//
// Determinism: integer arithmetic from the scaled key to the candidate order;
// floating point only in the element-wise mean subtraction / scalings, the
// cosine division and the weights, all in a fixed order and with the module's
// own exp (no libm).  SIMD kernels (NEON / AVX2 / scalar) are integer-only, so
// every build computes identical results.
//
// If src/predictor/sources.h has been included before this header, the
// adapter class SemCacheAdapter (a pred::SemCacheSource) is defined at the
// bottom; nothing here depends on the predictor otherwise.
#ifndef NEIF_SEMCACHE_SEMCACHE_H
#define NEIF_SEMCACHE_SEMCACHE_H

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

// w336 (switch SEMCACHE_XPAGE, default 0 = off): at a transformer document start the
// minimum-distance rule (kMinDist) stops at the document's first byte minus SEMCACHE_XPAGE
// stream bytes, so the previous document's tail (which the transformer's window has just
// dropped, except w185's carried rows) is visible to the first ~1 KB of lookups of the new
// one.  Lookups more than kMinDist into a document are unchanged.  The document starts come
// from the driver's document counter (SetDocSource); no per-entry field.
#ifndef SEMCACHE_XPAGE
#define SEMCACHE_XPAGE 16
#endif
#if SEMCACHE_XPAGE || defined(W336_CNT)
#define SEMCACHE_DOCSRC 1
#else
#define SEMCACHE_DOCSRC 0
#endif

namespace neif {
namespace semcache {

// ------------------------------------------------------------------ config
struct Config {
  // Ring of stored keys: 2^ring_log2 entries of 64 + 1 + 4 bytes.  Spec: 24.
  int ring_log2 = 24;
  // w270: extra ring entries in units of 2^(ring_log2 - 5): the ring holds
  // (32 + ring_extra) << (ring_log2 - 5) entries (0: the power of two above).
  int ring_extra = 0;
  // Buckets per LSH table: each slot holds a 16-byte counter/sketch record.
  int table_bits = 18;
  // History ring of stream bytes for the followers: 2^history_log2.  Spec: 25.
  int history_log2 = 25;
  // Width of the source vector (the transformer width).  Spec: 192.
  int key_width = 192;
  // Trigger thresholds on p1, the transformer's top-byte probability.
  double lookup_below = 0.99;
  double store_below = 0.95;
  double follow_below = 0.90;   // starts a follower generation, enters the mean
  // The running mean of the source vectors freezes after this many vectors.
  // DECISION (w086): never (spec 2^20).  2^20 vectors are ~0.4 % of enwik9's
  // stream, so the spec's mean is frozen on the first few MB; a cumulative mean
  // over the whole stream costs nothing on S15 (where 2^20 is barely reached)
  // and freezing early is measurably worse there (65,536: +0.0045 %); on T2t
  // (where 2^20 is ~15 % of the stream) never freezing gains -49 B.
  uint32_t mean_count = 1u << 31;
  // Mean subtraction on/off (test hook; spec: on).
  bool centre = true;
  int bucket_slots = 16;  // generic/legacy format; full -e uses 24 (384 bytes per bucket, w223)

  // Defaults scaled to a stream of n bytes so that small inputs do not map
  // gigabytes: ring and history = next power of two >= n (clamped to the spec
  // sizes 2^24 / 2^25, at least 2^12), table bits = ring_log2 - 6 (the spec's
  // ratio 2^24 / 2^18) clamped to [10, 18].  Lookups only ever see entries at
  // least 1,024 bytes back, so nothing a larger table would hold is lost.
  static Config ForStreamLength(uint64_t n, int key_width = 192);
};

// ------------------------------------------------------------------ output
// Mass kinds of a group (same order as pred::SemGroup / the predictor's end
// stage): main weight, sharp weight (temperature 0.005), equal weight (plain
// count), fresh only, followed only, near only (age < 65,536), far only.
enum Kind : int { kMain = 0, kSharp, kEqual, kFresh, kFollowed, kNear, kFar, kKinds };

// One byte value's summed masses (layout identical to pred::SemGroup).
struct Group {
  uint8_t byte;
  float m[kKinds];
};

// One entry of the neighbour list (fresh neighbours first, then followers).
struct Neighbour {
  uint8_t byte;    // the byte it votes for
  uint8_t depth;   // follower distance, zero for a fresh neighbour
  bool fresh;      // from this byte's own lookup (else a follower)
  float cos;       // its cosine with its lookup's query
  float rel;       // cos minus the best cosine of its lookup (<= 0)
  uint32_t age;    // stream distance back at the time of its lookup
  double w;        // main weight exp(rel / 0.02)
  double ws;       // sharp weight exp(rel / 0.005), computed as w^4
};

struct ByteInfo {
  // --- consumed by the predictor (mirrors pred::SemByteInfo) ---
  bool has_neighbours = false;
  int n_groups = 0;
  const Group* groups = nullptr;      // ascending byte order
  float total[kKinds] = {0, 0, 0, 0, 0, 0, 0};
  int top_byte = -1;                  // greatest main mass (smaller byte on ties)
  int nn_byte = -1;                   // first neighbour of the list
  uint32_t nn_age = 0;
  int sim_class = 0;                  // 1 (< 0.833), 2 (< 0.927), 3; 0 none
  float sim_col = 0.0f;               // (best cos - 0.9) * 10 clamped to +-1
  // --- diagnostics / extras ---
  double tf_sum = 0;  // in the same f64 order as the per-byte trigger
  int n_neighbours = 0;
  const Neighbour* neighbours = nullptr;
  int n_fresh = 0;
  double best_cos = 0.0;              // the cosine behind sim_class
  bool triggered = false;             // zone 0 and live row
  bool looked_up = false;             // p1 < lookup_below
  bool stored = false;                // p1 < store_below (entry pending)
  bool generation = false;            // p1 < follow_below (started followers)
  double p1 = 0.0;                    // transformer top-byte probability
  int tf_top = -1;                    // transformer top byte (first largest)
  int candidates = 0;                 // valid slots met in the 64 buckets
  int selected = 0;                   // distinct entries re-ranked
};

// What the predictor knows at the byte start.
struct Trigger {
  int zone = 0;                 // the mixer's copy of the gate zone
  bool tf_live = false;         // the transformer slot holds a live row
  const float* tf_row = nullptr;  // its 256 entries by byte value
};

struct Stats {
  uint64_t bytes = 0, triggered = 0, lookups = 0, stores = 0, generations = 0;
  uint64_t with_neighbours = 0, candidates = 0, selected = 0, fresh = 0, followers = 0;
  uint64_t inserts = 0;  // insertion counter
};

class SemCache {
 public:
  explicit SemCache(const Config& cfg = Config());
  ~SemCache();
  SemCache(const SemCache&) = delete;
  SemCache& operator=(const SemCache&) = delete;

  // A stable pointer to the source vector (key_width floats), read at every
  // ByteStart that triggers (e.g. tf::Engine::last_key()).  Not needed when a
  // vector is passed to ByteStart directly.
  void SetKeySource(const float* v) { key_src_ = v; }
#if SEMCACHE_DOCSRC
  // A stable pointer to a counter that changes at every transformer document start (the
  // driver's Stats::docs), read at every ByteStart.
  void SetDocSource(const uint64_t* d) { doc_src_ = d; }
#endif

  // The byte start (steps 1-13 of chapter 12).  `key` (key_width values) is
  // the transformer state for the byte about to be coded; null = the key
  // source.  The returned pointer stays valid until the next call.
  const ByteInfo* ByteStart(uint8_t prev, const Trigger& t, const float* key = nullptr);
  // Same with an int8 state (converted to float exactly, then identical).
  const ByteInfo* ByteStart(uint8_t prev, const Trigger& t, const int8_t* key);

  const ByteInfo* Info() const { return &info_; }

  // Per-bit readout of one mass kind for the partial byte (bitctx = leading 1
  // followed by the bitpos bits already coded): groups consistent with the
  // prefix split by the next bit into m0/m1, then
  //   x = ln((m1/T + 0.01) / (m0/T + 0.01)),  c = (m0 + m1) / T
  // (T the kind's total); x = c = 0 when nothing is consistent.  x is the
  // value of row column 562 (clamp to the stretch bounds) and BITLSTM column
  // 35; c is column 36.  Returns c > 0.
  static bool BitReadout(const ByteInfo* info, int bitctx, int bitpos, int kind, double* x,
                         double* c);
  // Next-byte distribution: (main mass + eps*T) / (T*(1 + 256*eps)), or
  // uniform when the byte has no neighbours.  Returns has_neighbours.
  static bool ByteDistribution(const ByteInfo* info, double eps, float out[256]);

  // Make all tables resident now (writes zeros once, as the original does
  // after its pool grants room).  Optional; values are zero either way.
  void Prefault();
  // Bytes mapped for the five big tables (allocated at the first ByteStart).
  size_t BytesMapped() const;
  bool Allocated() const { return ring_ != nullptr; }
  const Stats& stats() const { return stats_; }
  const Config& config() const { return cfg_; }

  // Test hooks: the 128-value key of the last trigger and its 4-bit form.
  const int8_t* LastKey() const { return qkey_; }
  // Reduce a vector to the int8 key exactly as a lookup does, using the
  // current mean (does not change any state).
  void ReduceForTest(const float* v, int8_t out[128]) const;

  struct Impl;  // internal tables (semcache.cpp)

 private:
  void Allocate();
  void StorePending(uint8_t following);
  void AdvanceFollowers(uint8_t prev);
  void ClearFollowers();
  void Reduce(const float* v, int8_t* key) const;
  void Lookup(int n_probes, int n_rerank);
  void BuildList(bool start_gen);

  Config cfg_;
  std::unique_ptr<Impl> im_;
  const float* key_src_ = nullptr;
  ByteInfo info_;
  Stats stats_;

  // big tables (mmap'd lazily at the first ByteStart)
  uint8_t* ring_ = nullptr;      // 64 bytes per entry (packed 4-bit key)
  uint8_t* follow_ = nullptr;    // following byte per entry
  uint32_t* epos_ = nullptr;     // stream position per entry
  uint8_t* hist_ = nullptr;      // history ring
  uint8_t* buckets_ = nullptr;   // 16 tables x 2^bits x bucket_slots x 16 bytes
  size_t sz_ring_ = 0, sz_follow_ = 0, sz_epos_ = 0, sz_hist_ = 0, sz_buckets_ = 0;

  // Builds with -DSEMCACHE_DIAG and env SEMCACHE_DIAG=1: neighbour precision
  // by rank / cosine, printed at destruction (observes only; the default
  // build has an empty record).
  struct Diag;
  std::unique_ptr<Diag> diag_;
  void DiagByte(uint8_t actual);

  bool started_ = false;
  uint32_t pos_ = 0;       // stream position of the byte about to be coded
  uint32_t ins_ = 0;       // insertion counter (entries stored)
  uint32_t ring_n_ = 0;    // ring entries R (w270: need not be a power of two)
  uint32_t wpos_ = 0;      // ins_ mod R: the ring place the next entry takes
#if SEMCACHE_DOCSRC
  const uint64_t* doc_src_ = nullptr;
  uint64_t doc_seen_ = 0;  // last value read from doc_src_
  uint32_t doc_start_ = 0; // stream position of the current document's first byte
#endif
  // ring place of entry idx (ins_ - R <= idx < ins_): wpos_ - (ins_ - idx), wrapped
  size_t RingAt(uint32_t idx) const {
    const uint32_t d = ins_ - idx;
    return wpos_ >= d ? wpos_ - d : wpos_ + ring_n_ - d;
  }

  alignas(64) int8_t qkey_[128];
  alignas(64) int8_t qeven_[64], qodd_[64];
};

// ----------------------------------------------- optional predictor adapter
#if defined(NEIF_PREDICTOR_SOURCES_H)
// Wraps SemCache as the predictor's pred::SemCacheSource.  The predictor's
// TransformerSource exposes LastHidden() (the normalised final read); the
// spec's key source is the *last layer's MLP read* (tf::Engine::last_key()),
// so the integrator passes that pointer here, not LastHidden().
class SemCacheAdapter : public pred::SemCacheSource {
 public:
  SemCacheAdapter(SemCache* c, const float* key_src) : c_(c) { c_->SetKeySource(key_src); }
  const pred::SemByteInfo* ByteStart(uint8_t prev, const pred::SemTrigger& t) override {
    Trigger tr;
    tr.zone = t.zone;
    tr.tf_live = t.tf_live;
    tr.tf_row = t.tf_row;
    const ByteInfo* s = c_->ByteStart(prev, tr);
    static_assert(sizeof(pred::SemGroup) == sizeof(Group), "SemGroup layout");
    for (int i = 0; i < s->n_groups; i++) {
      g_[i].byte = s->groups[i].byte;
      for (int k = 0; k < kKinds; k++) g_[i].m[k] = s->groups[i].m[k];
    }
    SetEvidence(*s, t.tf_row);
    o_.has_neighbours = s->has_neighbours;
    o_.n_groups = s->n_groups;
    o_.groups = g_;
    for (int k = 0; k < kKinds; k++) o_.total[k] = s->total[k];
    o_.top_byte = s->top_byte;
    o_.nn_byte = s->nn_byte;
    o_.nn_age = s->nn_age;
    o_.sim_class = s->sim_class;
    o_.sim_col = s->sim_col;
    return &o_;
  }

 private:
  SemCache* c_;
  pred::SemGroup g_[256];
  void SetEvidence(const ByteInfo& info, const float* tf_row) {
    o_.evidence_count = 0;
    if (!info.has_neighbours) return;
    int index[8], count = 0;
    const Neighbour* neighbours = info.neighbours;
    // Fresh rows are already sorted. The stable insertion also preserves ties across generations.
    for (int i = 0; i < info.n_neighbours; ++i) {
      if (i == 8 && info.n_fresh > 8) i = info.n_fresh;
      if (i == info.n_neighbours) break;
      const double weight = neighbours[i].w;
      if (count == 8 && weight <= neighbours[index[7]].w) continue;
      int slot = count < 8 ? count++ : 7;
      while (slot > 0 && weight > neighbours[index[slot - 1]].w) {
        index[slot] = index[slot - 1];
        --slot;
      }
      index[slot] = i;
    }
    o_.evidence_count = count;
    for (int i = 0; i < count; ++i) {
      const Neighbour& n = neighbours[index[i]];
      const int depth = n.fresh ? 0 : n.depth <= 3 ? 1 : 2;
      const int cosine = n.cos < .80f ? 0 : n.cos < .88f ? 1 : n.cos < .94f ? 2 : 3;
      const int age = n.age < 2048 ? 0 : n.age < 16384 ? 1 : n.age < 131072 ? 2 : 3;
      const int rank = i == 0 ? 0 : i <= 2 ? 1 : 2;
      int same = 0;
      for (int j = 0; j < count; ++j) same += j != i && neighbours[index[j]].byte == n.byte;
      same = same == 0 ? 0 : same <= 2 ? 1 : 2;
      // Half-integer quantizer boundaries for -8*log2(tf) and -8*log(weight).
      const double p = tf_row && info.tf_sum > 0 ? tf_row[n.byte] / info.tf_sum : 0;
      const int tf = p > 0x1.0b5586cf9890fp-2 ? 0 : p > 0x1.0b5586cf98910p-4 ? 1 : p > 0x1.0b5586cf98910p-8 ? 2 : 3;
      const int w = n.w > 0x1.4a9271936fd08p-1 ? 0 : n.w > 0x1.270ad903100b9p-3 ? 1 : n.w > 0x1.59d953aa29890p-9 ? 2 : 3;
      o_.evidence[i] = {n.byte, static_cast<uint8_t>(((cosine * 4 + age) * 3 + depth) * 3 + rank),
          static_cast<uint8_t>(144 + (tf * 3 + same) * 3 + rank), static_cast<uint8_t>(depth * 4 + cosine),
          static_cast<uint8_t>(2 * w + n.fresh)};
    }
  }

  pred::SemByteInfo o_;
};
#endif

}  // namespace semcache
}  // namespace neif

#endif
