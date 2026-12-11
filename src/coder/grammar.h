// grammar.h - the grammar automaton `run_mode` (SPEC ch.2 "The grammar
// automaton"): follows the word structure of the dictionary-transformed
// stream and fixes bits whose value the transform's output grammar implies.
//
// Usage (runner): Init() from the word list, set the zone, then per stream
// byte inside the zone: row = Row(); code/observe the 8 bits through row;
// Advance(byte).  Row()[ctx] is -1 (free) / 0 / 1 (forced) for the partial
// byte context ctx (1..255).
//
// Decisions beyond the spec (all keep the grammar a superset of what the
// dictionary transform emits; both sides compute the same):
//  * "long word" is a running length >= longest dictionary word + 1 (the
//    spec's 59 for the shipped list), derived from the loaded list because
//    the WRT cuts a pending word when it is longer than the longest word.
//  * The class "code byte" admits only first bytes that begin a code of an
//    existing rank, and the second-byte masks are exact for every lead
//    (0xD0..0xFF), not only for the 16 leads 0xF0+n.  Identical to the spec
//    for the 54,857-word list; tighter for smaller lists.
//  * UTF-8 strictness (rule 1) can be switched off for inputs that are not
//    valid UTF-8 (generic mode); the enwik9 pipeline always uses strict.
#pragma once
#include <cstdint>
#include <vector>

#include "codeplan.h"
#include "vocab.h"

namespace coder {

class Grammar {
 public:
  Grammar() = default;

  // Builds the dictionary data and all mask rows.  vocab: the stream
  // alphabet (frozen set, or all 256 values for full-alphabet streams).
  // Returns false (automaton stays inactive) for an empty word list.
  bool Init(const WordList& dict, const Bitset256& vocab, bool strict_utf8 = true);
  bool Ready() const { return ready_; }

  // Zone handling: half-open [lo, hi) of stream positions.
  void SetZone(uint64_t lo, uint64_t hi) { lo_ = lo; hi_ = hi; }
  void Lock() { lo_ = ~0ull; }
  void Open(uint64_t pos) { lo_ = pos; }
  inline bool Active(uint64_t pos) const { return ready_ && pos >= lo_ && pos < hi_; }

  // Forced row and allowed set for the next byte.
  inline const int8_t* Row() const { return rows_[id_].v; }
  inline bool Allowed(int c) const { return masks_[id_].Has(c); }
  const Bitset256& Mask() const { return masks_[id_]; }
  int CurMaskId() const { return id_; }
  void Advance(int stream_byte);

  // Statistics (the runner counts; the spec's report is empty).
  uint64_t free_bits = 0, known_bits = 0;

  // Mask slot ids (public for tests).
  enum MaskSlot : int {
    M_START = 0,     // start; letters of a normal/capitalised long word
    M_LET_NC,        // letters of a normal/capitalised word < long (no code)
    M_FLAG,          // after a word flag; after an unescaped end-upper
    M_UPLET_NC,      // letters of an upper-case word < long
    M_UPLET_LONG,    // letters of an upper-case long word
    M_AC_N,          // after a code word, normal, len 7..long-1
    M_AC_U,
    M_AC_N_SHORT,    // after a code word, len < 7: no letter
    M_AC_U_SHORT,
    M_AC_N_LONG,     // after a code word, long: plus code byte
    M_AC_U_LONG,
    M_ONLY_L,        // rules 3, 4
    M_ONLY_ESC,      // UTF-8 continuation pending, outside escape
    M_ESC_BASIC,     // after escape (non-strict)
    M_ESC_NOPEND,    // after escape, strict, nothing pending: controls + UTF-8 leads
    M_CONT_ANY,      // continuation 0x80..0xBF
    M_CONT_E0, M_CONT_ED, M_CONT_F0, M_CONT_F4,
    M_SECOND0,       // + (lead - 0xD0), 48 slots
    M_THIRD_FULL = M_SECOND0 + 48,
    M_THIRD_PARTIAL,
    kNumMasks
  };

 private:
  enum State : uint8_t { S_START, S_FLAG, S_LET, S_AC, S_ESC, S_CODE2, S_CODE3 };
  enum Flag : uint8_t { F_NONE, F_CAP, F_UP };

  int WordLen(int rank) const {
    return (rank >= 0 && rank < int(wordlen_.size())) ? wordlen_[rank] : 0;
  }
  bool ShortHas(uint32_t key) const;
  void ComputeId();

  bool ready_ = false;
  bool strict_ = true;
  uint64_t lo_ = 7, hi_ = 0;
  int size_ = 0;          // dictionary words (capped to the code plan)
  int long_ = 59;         // "long word" threshold
  int partial_ = 0;       // count of the last, partly used group of 3-byte codes (0: none)
  std::vector<uint8_t> wordlen_;
  std::vector<uint32_t> short_set_;  // 65,536 slots, 0 = empty
  std::vector<Bitset256> masks_;
  std::vector<ForcedRow> rows_;

  // parser state
  State st_ = S_START;
  Flag flag_ = F_NONE;
  bool endupper_ = false;
  int len_ = 0;
  uint32_t key_ = 0;
  int c1_ = 0, c2_ = 0;
  int pend_ = 0;          // UTF-8 continuations pending
  int lead_ = 0;          // UTF-8 lead of the pending sequence
  bool first_cont_ = false;
  int id_ = M_START;
};

}  // namespace coder
