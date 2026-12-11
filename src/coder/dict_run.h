// dict_run.h - the dictionary-run rule of slot 1 (SPEC ch.2 "The
// dictionary-run rule of slot 1", ch.3 "The dictionary article").
//
// Slot 1 is the word list in code form: one word per line; a word may start
// with the code word of an earlier word (a prefix reference) followed by
// letters; from word index kRunRuleFirst on, words come in sorted runs and an
// empty line in front of a word starts a new run (the word is then smaller
// than its predecessor, otherwise greater).  0x0B 0x0B ends the slot.
// Before each byte the rule computes the set of bytes that can follow; the
// runner turns it into a forced-bit row.  After the slot the decoded word
// list is available (Words()), which is how both sides rebuild `.dict`.
//
// Exactness decisions (beyond the spec's set, all implied by the writer's
// rule "the longest proper prefix of at least seven letters that equals an
// earlier word is replaced by that word's code word"; all words distinct):
//  T1  a code word may only name an earlier word of >= 7 letters;
//  T2  a letter is excluded if the word so far plus that letter has >= 7
//      letters and equals an earlier word (it would have been coded, or the
//      word would repeat an earlier one);
//  T3  the line feed is excluded if the word so far equals an earlier word.
// Fix of a spec flaw: inside an open code word within a run (no run mark),
// the spec admits only candidates T >= P; but T a proper prefix of P can be
// continued by letters to a word > P, so such candidates are admitted too.
// Relaxation: the end mark is also allowed at the very start (empty slot).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "codeplan.h"
#include "vocab.h"

namespace coder {

// First word index that the run/order rule applies to (band 3 starts at
// 3,920; word 3,920 is not compared with the last band-2 word).
constexpr int kRunRuleFirst = 3921;
constexpr int kSlotEnd = 0x0B;

class DictRunRule {
 public:
  DictRunRule() { Reset(); }
  void Reset();
  // The set of bytes that can follow (stream values).
  void Allowed(Bitset256* out) const;
  // Consume the next slot byte.  Returns false if the byte was not allowed
  // by the structure (the encoder reports E542 before calling this).
  bool Push(int c);
  bool Ended() const { return ended_ >= 2; }
  const std::vector<std::string>& Words() const { return words_; }
  WordList TakeWordList() const { WordList w; w.words = words_; return w; }

  // Writer side (tests, and a reference for the dictionary module): the
  // slot-1 text of a word list, without the closing 0x0B 0x0B.
  static std::string Encode(const WordList& wl);

 private:
  int Lookup(const std::string& s) const;  // rank of an earlier word or -1
  void Insert(int rank);
  bool CandidateOk(int rank) const;        // T1 + order test of a code candidate
  bool AnyCandidate(int r0, int n) const;
  bool CodeLeadOk(int b) const;            // word-start code byte

  std::vector<std::string> words_;
  std::vector<uint32_t> table_;   // open addressing: rank + 1, 0 = empty
  uint32_t mask_ = 0;
  std::vector<uint8_t> has7_lead_;    // 256: some finished word >= 7 letters with this lead
  std::string cur_;
  uint8_t open_[3] = {0, 0, 0};
  int nopen_ = 0;
  bool runmark_ = false;
  bool after_letter_ = false;
  int ended_ = 0;  // number of end-mark bytes seen
};

}  // namespace coder
