// computed.h -- the computed-values automaton (private; see computed.cpp).
//
// Code size: no std::string / std::vector: every text of the automaton is bounded (the last 128
// decoded characters, a number of 24 characters, 48 characters around it, a value of at most
// 40 bytes), so fixed buffers do (see Buf).
#pragma once
#include <cstdint>

#include "dict/dict.h"

namespace tfdriver {

// A bounded byte string.  Appends beyond the capacity are dropped (never reached: every use
// is bounded well below it).
struct Buf {
  static constexpr int kCap = 256;
  char a[kCap];
  int n = 0;
  void clear() { n = 0; }
  void push(char c) {
    if (n < kCap) a[n++] = c;
  }
  char back() const { return a[n - 1]; }
  void add(const char* p, int len);
  void add(const Buf& b) { add(b.a, b.n); }
  void set(const char* p, int len) {
    n = 0;
    add(p, len);
  }
  bool ends(const char* s) const;  // ends with the NUL-terminated s
  bool eq(const char* s) const;
  bool eq(const Buf& b) const;
};

class Computed {
 public:
  Computed();  // out of line: one copy of the member initialisation (code size)
  void Init(const dict::Dictionary* d);
  void NewPage();
  // One page byte (stream form).  allow: a block may be produced behind this byte (the
  // automaton always updates its state).  Returns true with *out = the value bytes (stream
  // form, without the 215/214 marks) if a block is due.
  bool Byte(uint8_t b, bool allow, Buf* out);
  uint64_t blocks() const { return blocks_; }

  struct Num {
    uint64_t value = 0;  // digits as an integer
    int ndigits = 0, decimals = 0, sig = 1, int_digits = 0;
    bool commas = false, dec_comma = false, neg = false;
    uint64_t end_char = 0;
  };
  // exposed for the tests
  static bool ParseNumber(const Buf& s, Num* n);
  static bool Convert(const Num& x, int unit, int to, int extra_sig, Buf* out);
  static void Normalise(const char* s, int len, Buf* out);  // empty = no spelling

 private:
  void Char(char c, uint64_t spos, bool allow, Buf* out);
  void EndNumber(const Num& n);
  void Field(char c, bool allow, Buf* out);
  void Trigger(bool allow, Buf* out);
  void LearnEnding(uint64_t close_spos);
  void Years(char c, bool allow, Buf* out);
  uint8_t RawAt(uint64_t p) const;
  void Word(int rank, uint64_t spos, bool allow, Buf* out);

  const dict::Dictionary* dict_ = nullptr;
  // decoding
  uint8_t code_[3] = {0, 0, 0};
  int code_n_ = 0;
  bool esc_ = false;
  uint8_t raw_[256];
  uint64_t raw_n_ = 0;
  // text: the last decoded characters and the stream position each came from
  Buf txt_;
  uint64_t tpos_[130];
  uint64_t nchars_ = 0;
  // numbers
  bool in_num_ = false, num_neg_ = false, have_prev_ = false;
  Buf num_, between_, between_acc_;
  uint64_t num_start_ = 0, num_spos_ = 0, prev_spos_end_ = 0;
  Num prev_, low_, last_num_, field_value_;
  bool range_ = false, compound_ = false;
  int compound_unit_ = -1;
  uint32_t field_stem_ = 0;
  int field_unit_ = -1;
  uint64_t field_gap_ = 0, field_number_ = 0;
  uint8_t sep_raw_[8];
  int sep_n_ = 0;
  Buf after_;
  bool after_on_ = false;
  // learned endings: one per unit spelling (66 spellings)
  bool bracket_fired_ = false;
  uint64_t bracket_at_ = 0;
  int bracket_spelling_ = -1;  // index into the spelling table
  int bracket_target_ = -1;
  uint8_t ending_len_[66] = {0};
  char ending_[66][16];
  // years
  int lead_ = 0, lead_chars_ = 0, depth_ = 0;
  int years_[2] = {0, 0};
  int nyears_ = 0;
  bool span_word_ = false, birth_word_ = false, category_done_ = false;
  int birth_ = -1, death_ = -1, last_year_ = -1;
  uint64_t last_year_at_ = 0, para_at_ = 0;
  int64_t died_at_ = -1000000;
  uint64_t blocks_ = 0;
};

}  // namespace tfdriver
