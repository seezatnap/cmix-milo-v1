// isbn_dec.cpp - (decompressor side: IsbnUnpack and the shared recogniser) removal and restoration of ISBN-10 check characters (SPEC 4 "ISBN-10 check
// digits").
//
// Both directions drive one recogniser with the same byte sequence: the original text with the
// dropped check characters removed and without the marks.  The decision at the check position
// P is made with one or two bytes of lookahead ("ends the number"), which both sides see
// identically because a later site needs at least a keyword and nine digits.  This is the
// buffer form of the spec's online filter (whose "held separator" is just that lookahead).
//
// Totality on arbitrary input: a literal 0x0B at P gets a mark in front (the decoder drops the
// first 0x0B at P and passes the second), and a correct check character is not dropped when
// the byte behind it is 0x0B, exactly as specified.  Abandoning a number re-reads the byte that
// abandoned it as a keyword byte (the spec does not say; any fixed choice works).
#include "internal.h"

namespace dict {

DICT_COLD_BEGIN
namespace in {

namespace {
enum { kKw, kPre, kDig, kSep };
inline bool IsLetter(uint8_t c) { return uint8_t((c | 0x20) - 'a') < 26; }
inline bool IsDigit(uint8_t c) { return uint8_t(c - '0') < 10; }
inline bool IsSepBH(uint8_t c) { return c == ' ' || c == '-'; }
}  // namespace

// Feeds one byte; returns true if the NEXT byte is a check position P.
bool IsbnRec::Feed(uint8_t c) {
  if (st_ == kKw) return Kw(c);
  if (IsDigit(c) && st_ != kSep) {
    if (st_ == kPre) {  // first digit
      st_ = kDig;
      ndig_ = 0;
      sum_ = 0;
      sep_ = false;
    }
    ndig_++;
    sum_ += ndig_ * (c - '0');
    nsep_ = 0;
    if (ndig_ == 9) {
      if (!sep_) {
        Reset();
        return true;
      }
      st_ = kSep;
    }
    return false;
  }
  // separators: before the first digit blank, hyphen, colon, '=', tab; between digits blank
  // and hyphen; at most three in a row.  After a separated ninth digit one blank or hyphen.
  bool sep = IsSepBH(c) || (st_ == kPre && (c == ':' || c == '=' || c == '\t'));
  if (st_ == kSep) {
    if (IsSepBH(c)) {
      Reset();
      return true;
    }
  } else if (sep) {
    if (st_ == kDig) sep_ = true;
    if (++nsep_ <= 3) return false;
  }
  Abandon(c);
  return false;
}

uint8_t IsbnRec::Expected() const {
  int m = sum_ % 11;
  return m == 10 ? uint8_t('X') : uint8_t('0' + m);
}

void IsbnRec::Reset() {
  st_ = kKw;
  run_ = 0;
  match_ = true;
}

bool IsbnRec::Kw(uint8_t c) {
  if (IsLetter(c)) {
    if (!(run_ < 4 && match_ && (c | 0x20) == "isbn"[run_])) match_ = false;
    if (run_ < 5) run_++;
    return false;
  }
  bool hit = run_ == 4 && match_;
  run_ = 0;
  match_ = true;
  if (!hit) return false;
  st_ = kPre;
  nsep_ = 0;
  return Feed(c);
}

void IsbnRec::Abandon(uint8_t c) {
  Reset();
  Kw(c);
}

// "A byte ends the number if it is not a digit, not X or x, and not a blank or hyphen followed
// by a digit, X or x."  The end of the text ends it.
bool IsbnEnds(const uint8_t* p, size_t n, size_t j) {
  auto cont = [](uint8_t c) { return IsDigit(c) || c == 'X' || c == 'x'; };
  if (j >= n) return true;
  if (cont(p[j])) return false;
  return !(IsSepBH(p[j]) && j + 1 < n && cont(p[j + 1]));
}

}  // namespace in

Bytes IsbnUnpack(const uint8_t* q, size_t n) {
  Bytes out;
  in::Sink o(&out);
  in::IsbnRec r;
  for (size_t j = 0; j < n;) {
    uint8_t c = q[j++];
    o.Put(c);
    if (!r.Feed(c)) continue;
    if (j < n && q[j] == kIsbnMark) j++;            // a mark: no check character here
    else if (in::IsbnEnds(q, n, j)) o.Put(r.Expected());  // the check character was dropped
  }
  o.Done();
  return out;
}

DICT_COLD_END

}  // namespace dict
