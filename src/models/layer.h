// layer.h — internal: the state of ModelLayer (shared by the hot, per-byte and cold
// translation units of the layer; not part of the public interface).
#pragma once
#include <cstddef>
#include <cstdint>

#include "internal.h"
#include "models.h"

namespace models {
namespace detail {

// byte class table (wrt_2b | wrt_3b << 2 | wrt_4b << 5 | wrt_5b << 9), built at start-up
void buildClassTable(uint16_t cls[256]);


constexpr int kNumMatch = 10;
constexpr int kNumIndirect = 14;  // 13 nonstationary + 1 run map (last)
constexpr int kNumSparse = 12;
constexpr int kMatchLimit = 200;
// Indirect models: the adaptive probability of a state is per (bit position, state)
// instead of per state (spec): 8x the parameters, learned at the same rate. Measured on a
// 50 MB slice (35 MB pseudo stream): 2.4061 -> 2.4002 bits/byte mixed (-0.25%).
constexpr bool kStateMapPerBit = true;
constexpr int kDirRow = 272;
constexpr size_t kDirCells = size_t(5 * 256) * kDirRow;


struct MatchModel {
  uint64_t* table = nullptr;
  uint64_t imask = 0;  // index mask (unhashed tables)
  int shift = 0;       // >0: hashed table, index = hash >> shift
  const uint64_t* ctx = nullptr;
  uint64_t salt = 0;
  uint64_t slot = 0;
  uint32_t chk = 0;
  uint64_t cand = 0;  // stream position of the predicted byte
  int pred = 0;
  int len = 0;
  uint32_t active = 0;  // not bool: char-typed stores alias everything
  float conf[256];
  uint16_t cnt[256];
};

struct IndirectModel {
  const uint64_t* ctx = nullptr;
  uint64_t salt = 0;
  uint64_t h = 0;
  uint8_t* bucket = nullptr;
  uint8_t* slot = nullptr;
  uint8_t* cellp = nullptr;  // state cell used by the current bit (set in predict)
  uint8_t st = 0;            // its state at prediction time
  float* pp = nullptr;       // the probability used at prediction time
  uint64_t offset = 0;  // spec layout only
  float rate = 0;
  bool runmap = false;
  float prob[8 * 256];  // [bit position][state]; only row 0 used when !kStateMapPerBit
};

// 4-way LRU bucket of 16-byte slots, most recent first. Returns slot 0 holding `chk`;
// on a miss the least recent slot is dropped and a zeroed slot (all states 0) is inserted.
// Note: two models of the same byte that land in the same bucket can see their slot moved
// by the other's lookup; both then share one slot for that nibble. This is deterministic
// and rare (~14^2/2 / 2^21 per nibble), so it is accepted rather than paid for.
struct Slot16 {
  uint64_t a, b;
};
inline uint8_t* lruLookup(uint8_t* bp, uint8_t chk) {
  if (bp[0] == chk) return bp;
  Slot16* s = reinterpret_cast<Slot16*>(bp);
  Slot16 t;
  if (bp[16] == chk) {
    t = s[1];
    s[1] = s[0];
  } else if (bp[32] == chk) {
    t = s[2];
    s[2] = s[1];
    s[1] = s[0];
  } else {
    if (bp[48] == chk) {
      t = s[3];
    } else {
      t.a = chk;  // little endian: check byte first, 15 zero states
      t.b = 0;
    }
    s[3] = s[2];
    s[2] = s[1];
    s[1] = s[0];
  }
  s[0] = t;
  return bp;
}

}  // namespace detail

using namespace detail;

struct ModelLayer::Impl {
  Config cfg;
  uint32_t flags = 0;
  size_t mem = 0;
  // ---- history / bit state
  uint8_t* hist = nullptr;
  uint64_t hsize = 0, hmask = 0;
  uint64_t pos = 0;
  uint32_t bitctx = 1, nib = 1;
  int bits = 0;  // bits of the current byte already seen
  bool done = false;
  int lastc = 0;
  // ---- manager contexts
  uint64_t words[8] = {};
  uint8_t recent[8] = {};
  uint64_t b2 = 0, b3 = 0, b4 = 0, mx18cxt = 0, s2R = 0;
  uint32_t wflags = 0, mx8 = 0, mx9cxt = 0;
  uint32_t lineBreak = 0;
  uint8_t* ind1tab = nullptr;  // 2^24 entries indexed by the last three bytes
  uint32_t ind1idx = 0;
  uint32_t ind5tab[256] = {};
  uint64_t ind1v = 0, ind5v = 0;
  uint64_t ch[5] = {};
  uint64_t sp[kNumSparse] = {};
  BracketContext bctx;
  Selectors sel{};
  uint32_t wrtcxt = 0;
  uint16_t cls[256];  // byte classes: wrt_2b | wrt_3b << 2 | wrt_4b << 5 | wrt_5b << 9
  uint32_t longest = 0;
  // ---- models
  BracketByteModel bracket;
  float* dirP = nullptr;
  uint8_t* dirN = nullptr;
  float* dirRowP = nullptr;    // row of the current bracket context
  uint8_t* dirRowN = nullptr;
  uint32_t dbase = 0;          // 0 in the first nibble, 16 + 16*nibble1 in the second
  bool mpending = false;       // match candidates not yet resolved for this byte
  bool predicted = false;
  float dirRate[32];
  MatchModel mm[kNumMatch];
  uint64_t* mtab = nullptr;
  size_t mtabBytes = 0;
  float mrate[kMatchLimit + 2];
  uint8_t* itab = nullptr;
  size_t itabBytes = 0;
  int ibits = 0;  // bucket index bits
  IndirectModel im[kNumIndirect];
  bool pending = false;
  GrammarMatch gm;
  WordLabel wl;

  // The transformer's match channel as SPEC 7 defines it (w040): a shadow of the five context-hash
  // match models (mm[5..9]) with the spec's literal behaviour, read from the same position tables:
  // no verification of a looked-up candidate, the length (bits, saturating at 255) is kept across
  // a re-lookup, and after a mispredicted bit the shadow keeps predicting the rest of the byte from
  // length 0.  The frozen transformer weights were trained on this channel; our verified models
  // (above) stay as they are for the mixer columns.  Decision: the predicted byte of a fresh lookup
  // is the byte stored with the table entry (the spec re-reads the history, which differs only for
  // entries older than the history ring).
  struct SpecChannel {
    uint64_t cand = 0;  // stream position of the predicted byte
    int pred = 0;
    int len = 0;
  };
  SpecChannel spc[5];

  explicit Impl(const Config& c);
  ~Impl();
  void predict(float* out);
  void update(int bit);
  void byteStep(int c);
  void updateWords(int c);
  void selectorsPerBit();
  void resolveSlots();
  void resolveMatches();
  void nibbleStep();
  void specIndirectRows();
};

}  // namespace models
