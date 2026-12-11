// models.h — public interface of the cmix-derived context-model layer (SPEC chapter 7).
//
// The layer produces the 28 non-fxcm columns of the 563-column layer-0 prediction row:
//
//   out28 index   layer-0 column   model
//   0             0                bracket byte model
//   1             532              direct model on the bracket context
//   2..6          533..537         match models on sparse word contexts (0) (1) (1,3) (1,2,3) (7,2)
//   7..11         538..542         match models on context hashes, orders 0, 1, 7, 11, 13
//   12            543              grammar match (exact 0 when it has no expectation)
//   13            544              indirect (nonstationary) on the bracket context
//   14..23        545..554         indirect (nonstationary) on sparse word contexts
//                                  (0) (0,1) (1) (1,2) (1,3) (2,3) (3,4) (1,2,4) (2,3,4) (2)
//   24, 25        555, 556         indirect (nonstationary) on ind1, ind5 (double-indirect)
//   26            557              indirect (run map) on sparse (1), the current word
//   27            560              word-label model (raw logit; exact 0 when silent)
//
// All values are in the stretched (logit, natural log) domain, clamped to
// [kStretchMin, kStretchMax]. A silent column is exactly 0.0f.
//
// Timing contract (per bit of the model stream, coded or not — forced, fixed and injected
// bits must be fed too):
//     layer.predict(out28);      // reads the state left by the previous update
//     ... coder / mixers ...
//     layer.update(bit);         // all models learn, contexts advance; on the 8th bit the
//                                // byte-level updates of all models run as well
// After update() of the 8th bit, byteDone() is true, lastByte() is the completed byte,
// bitContext() is already 1 again and matchChannel()/selectors() describe the new byte.
//
// Determinism: everything is a pure function of the bit sequence and the Config. Floating
// point is single precision with a fixed operation order (no reductions whose order depends
// on the compiler), so encoder and decoder built from the same binary agree bit for bit.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>

namespace models {

constexpr int kNumColumns = 28;

enum Column : int {
  kColBracket = 0,
  kColDirect = 1,
  kColMatchFirst = 2,       // 10 match columns, 2..11
  kColMatchCtxFirst = 7,    // the five context-hash match models, 7..11
  kColGrammar = 12,
  kColIndirectFirst = 13,   // 13 nonstationary indirect columns, 13..25
  kColRunMap = 26,
  kColWordLabel = 27,
};

// Layer-0 column of each out28 index (see the table above).
extern const int kLayer0Column[kNumColumns];
// Short human-readable names, for diagnostics.
extern const char* const kColumnName[kNumColumns];

constexpr float kStretchMin = -12.2061f;
constexpr float kStretchMax = 12.2047f;

struct Config {
  // Byte values that can occur in the model stream (the predictor's "vocabulary").
  // Used by the bracket byte model to zero impossible bytes. Default: all 256 allowed.
  // (For the real coder stream pass the frozen 208-value alphabet, see frozenAlphabet().)
  uint8_t vocab[256];
  // log2 sizes of the large tables (defaults are the production sizes).
  int history_bits = 26;      // history ring: 2^26 = 64 MiB (spec: 60,000,000 bytes)
  int indirect_bits = 27;     // shared nibble-slot table for the 14 indirect models: 128 MiB
  int match_bits = 21;        // per hashed match model: 2^21 entries of 8 bytes = 16 MiB
  // Experiment switches restoring the spec's literal behaviour (default 0 = tuned layer):
  uint32_t flags = 0;
  Config();
};
// Match models exactly as specified: no candidate verification, prediction continues from
// length 0 after a miss, length kept across a re-lookup.
constexpr uint32_t kSpecMatch = 1u << 0;
// Indirect models on the spec's shared map of overlapping 256-byte rows (row = 257*ctx +
// per-model offset, no check) instead of checked nibble slots in LRU buckets.
constexpr uint32_t kSpecIndirect = 1u << 1;

// Fills vocab[] with the frozen 208-value alphabet of the coder stream (SPEC 7, dense index).
void frozenAlphabet(uint8_t vocab[256]);

// Mixer selectors maintained by the context manager (SPEC 7 "Per-bit selectors" and the
// byte-level selectors of UpdateWords). Valid after every update(). The selectors that the
// predictor itself writes (auxiliary_context_, lx1_agree, tf1_gate_ctx1) are not here.
struct Selectors {
  uint32_t mx9;            // mixer 0
  uint32_t mx10;           // mixer 1
  uint32_t recent2;        // mixer 2: recent_bytes_[2], third most recent byte
  uint32_t line_break;     // mixer 3
  uint32_t longest_match;  // mixer 4: max over the 10 match models of length/32 (0..7)
  uint32_t mx19cxt;        // mixer 5: copy of fxcm's wrtcxt (see setWrtCxt)
  uint32_t mx18;           // mixer 7
  uint32_t mx7;            // mixer 8
  uint32_t wordscxt;       // mixer 9
  uint32_t b2streamcxt;    // mixer 10
  uint32_t mx5;            // mixer 11
  uint32_t mx6;            // mixer 12
  uint32_t b3streamcxt;    // mixer 13
  uint32_t mx8;            // mixer 14
  uint32_t mx17;           // mixer 15
  uint32_t mx16;           // mixer 16
  uint32_t mx14;           // mixer 17
  uint32_t mx15;           // mixer 18
  uint32_t long_bit_context;  // partial byte with leading 1; 1 at a byte boundary
};

// Match hint for the transformer and the cache-hit corrector: among the five
// context-hash match models, the first one with the greatest length (SPEC 7, match model).
struct MatchChannel {
  int byte;    // predicted next byte (0..255); meaningless when length == 0
  int length;  // match length in bits, 0..255 (0 = no verified candidate)
};

class ModelLayer {
 public:
  explicit ModelLayer(const Config& cfg = Config());
  ~ModelLayer();
  ModelLayer(const ModelLayer&) = delete;
  ModelLayer& operator=(const ModelLayer&) = delete;

  // Writes the 28 stretched predictions for the next bit.
  void predict(float* out28);
  // Learns the bit and advances all contexts (see timing contract above).
  void update(int bit);

  bool byteDone() const;      // true right after the update of the 8th bit of a byte
  int lastByte() const;       // the most recently completed byte
  int bitContext() const;     // 1..255, partial byte with leading 1, for the next bit
  uint64_t bytePosition() const;  // number of completed bytes
  const Selectors& selectors() const;
  MatchChannel matchChannel() const;
  // The transformer's match channel, spec-literal (unverified, length kept; always carries a byte).
  MatchChannel tfMatchChannel() const;
  // The shared history ring (byte i of the stream at [i & historyMask()]).
  const uint8_t* history() const;
  uint64_t historyMask() const;

  // ---- external context ----
  // fxcm's decoded-code context (`wrtcxt`). It is copied into Selectors::mx19cxt at every
  // update(); call it whenever fxcm changes it (before update()).
  void setWrtCxt(uint32_t v);
  // Replaces the word-label model by a freshly initialised one. The runner calls this at the
  // end of the metadata block and at the end of text-start slot 2 (contributor article).
  void resetWordLabel();

  size_t memoryBytes() const;  // bytes allocated by the layer (virtual; tables are lazily touched)

  struct Impl;
 private:
  std::unique_ptr<Impl> impl_;
};

// ----------------------------------------------------------------------------------------
// Helpers of SPEC 7 that feed the text model (fxcm), not the 28 columns. Small, standalone.

// Surprise tracker (page_contexts.h "Surprise"): cost of recent bytes.
class SurpriseTracker {
 public:
  SurpriseTracker();
  // p16: the predictor's 16-bit probability of a 1 (1..65535) for this bit; last: true on
  // the 8th bit of a byte.
  void update(uint32_t p16, int bit, bool last);
  int value3() const { return v3_; }      // s1*2 + (s16 >= 1), 0..7 (consumed by fxcm)
  int mixerValue() const { return mx_; }  // (s1*3 + s4)*2 + (distance class == 0), 0..23
 private:
  uint32_t byte_cost_ = 0;
  uint32_t ring_[17];
  int head_ = 0;
  uint64_t since_big_ = 1u << 30;
  int v3_ = 0, mx_ = 0;
};

// Link tracker (page_contexts.h "Links seen in the current article").
class LinkTracker {
 public:
  LinkTracker();
  ~LinkTracker();
  void begin();             // enter link mode (new link target starts)
  void feed(uint8_t byte);  // one target byte (ignored after commit until leave())
  void commit();            // on '|' or ']'
  void leave();             // condition ended: state returns to 0
  void newArticle();        // at the closing page tag
  int state() const { return state_; }  // 0 none, 1 new, 2 prefix of a seen target, 3 seen target
 private:
  void mark(uint32_t h, uint8_t f);
  uint8_t flags(uint32_t h) const;
  struct Slot { uint16_t epoch; uint8_t flags; uint8_t pad; };
  Slot* tab_;
  uint16_t epoch_ = 1;
  bool in_link_ = false, committed_ = false;
  uint32_t hash_ = 0;
  uint32_t pref_[48];
  int npref_ = 0;
  int state_ = 0;
};

// Word recency (word_recency.h): distance class since a word prefix hash was last seen.
class WordRecency {
 public:
  WordRecency();
  ~WordRecency();
  // Returns the bucket 0..7 and records the position. hash == 0 gives 0.
  int lookup(uint32_t hash, uint32_t pos);
 private:
  uint32_t* tab_;
};

}  // namespace models
