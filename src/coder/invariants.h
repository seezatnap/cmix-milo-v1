// invariants.h - small per-stream rule states the models consult (SPEC ch.2
// "Corpus invariants shared with the models", ch.4 "ISBN-10 check digits",
// ch.5/ch.6 "The sign rule of the census region").  All integer, identical in
// both directions, driven only by already-known bytes.
//
// Who drives what (INTEGRATOR):
//  * g_injected: set by the predictor's SetInjected() (runner brackets known
//    bytes with it); the states below ignore injected bytes.
//  * IsbnState::OnByte: every completed *stream* byte (predictor Perceive at a
//    byte boundary).  Rule(ctx): per bit, 0 silent / 1 expects 0 / 2 expects 1.
//  * UnitConv::OnChar and CensusVz::OnChar: the decoded plain text of the
//    text model (fxcm cwbuf feed: printable, tab, line feed).
//  * g_tail: set by the text model per byte (article tail section reached).
//  * g_isbn_rule: per-bit rule value the text model publishes (ISBN or unit).
// The exact per-bit use of these values is the predictor's (ch.6 blend).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "vocab.h"

namespace coder {
namespace inv {

extern bool g_injected;
extern bool g_tail;
extern int g_isbn_rule;

// lpaq1 tables shared by the integer rules (and the stub predictor).
int Squash(int d);            // -2047..2047 -> 0..4095 (33-knot interpolation)
int Stretch(int p);           // 0..4095 -> -2047..2047 (tabulated inverse)

// ---------------------------------------------------------------------------
// ISBN-10 state over stream bytes (post-WRT).  Arms on the code word of the
// dictionary word "isbn" (SetKeyword), counts digits through separators
// (hyphen, blank, escape; before the first digit also the stream forms of
// colon 0x4A, equals 0x4D and tab), and after nine digits is "due": at the
// check position it predicts "no digit" (the stage before the WRT removed
// correct check digits and marks genuine nine-digit numbers with 0x0B); if
// the check position holds the capitalised flag, the next byte is predicted
// to be the letter x (stream form given by SetX).
class IsbnState {
 public:
  void SetKeyword(const uint8_t* code, int n);   // code word of "isbn" (1..3 bytes)
  void SetX(int first_byte_of_x) { x_byte_ = first_byte_of_x; }
  void SetVocab(const Bitset256& v);
  void OnByte(int c);
  // Rule value for the next bit given the partial-byte context.
  int Rule(int ctx) const;
  bool Due() const { return due_ == 1 || due_ == 3; }  // the rule speaks for the next byte

 private:
  uint8_t kw_[3] = {0, 0, 0};
  int kwn_ = 0;
  int match_ = 0;        // bytes of the keyword matched so far
  int state_ = 0;        // 0 idle, 1 armed (before first digit), 2 in digits
  int digits_ = 0, seps_ = 0;
  bool separated_ = false;
  int due_ = 0;          // 0 no; 1 next byte is P; 2 next byte is the separator before P; 3 expect x
  int x_byte_ = 'x';
  ForcedRow nodigit_{}, xrow_{};
  Bitset256 vocab_ = kFrozenSet;
};

// ---------------------------------------------------------------------------
// Unit conversion: "<number> <unit> (" -> predicts the converted value.
// 16 candidates: 0..3 decimals x rounded/truncated x with/without thousands
// separators.  Exact rational arithmetic in 64-bit integers.
class UnitConv {
 public:
  UnitConv();
  void OnChar(int c);
  // Predicted next character (>= 0) while all surviving candidates agree, else -1.
  int Next() const { return next_; }

 private:
  struct Unit { uint32_t hash; int64_t fnum, fden; };
  void Reset();
  void StartCandidates(int unit);
  void Recompute();
  std::vector<Unit> units_;
  // parser
  std::string num_;          // digits and '.' of the last number (commas dropped)
  bool num_done_ = false;
  uint32_t word_hash_ = 0;
  int word_len_ = 0;
  int unit_ = -1;
  int phase_ = 0;            // 0 scan, 1 after number+space, 2 in unit word, 3 after unit, 4 emitting
  std::vector<std::string> cands_;
  size_t pos_ = 0;
  int next_ = -1;
};

// ---------------------------------------------------------------------------
// Census sign rule (CensusVz): watches the decoded text, and for the one
// stream byte after ", and " in a clean race/age sentence with >= 4
// percentages forms a 5-bit context and refines the final probability.
class CensusVz {
 public:
  CensusVz();
  void OnChar(int c);         // decoded text (ignored while g_injected)
  bool Active() const { return ctx_ >= 0; }
  int Ctx() const { return ctx_; }
  // Per bit while Active(): p12 in 1..4095, partial-byte context c0.
  int Refine(int p12, int c0);
  void Update(int bit);       // after the bit (only if Refine ran)
  void ByteDone() { ctx_ = -1; }

 private:
  void ResetPage();
  void EndSentence() { kind_ = -1; }
  void Fire();
  std::string tail_;          // last characters seen (for phrase matching)
  int64_t pop_ = -1;          // population of the page
  int64_t intro_pop_ = -1;
  int64_t people_pending_ = -1;
  int kind_ = -1;             // -1 none, 0 race (2 decimals), 1 age (1 decimal)
  bool bad_ = false;
  std::vector<int64_t> pcts_; // in units of the last decimal
  std::string num_;
  int ctx_ = -1;
  // per-bit model
  uint16_t q_[32][256];
  uint8_t n_[32][256];
  int32_t w_[32][2];
  int st0_ = 0, st1_ = 0, pout_ = 2048, ci_ = 0, c0_ = 1;
  bool pending_ = false;
};

}  // namespace inv
}  // namespace coder
