// internal.h - shared internals of src/dict (not part of the public interface).
//
// Translation units and which side needs them (the compressor-only block can be cut from the
// decompressor):
//   decompressor (and compressor): dictionary.cpp  code plan, alphabet, Dictionary, article
//                                                  reading, byte sink, file helpers
//                                  wrt_dec.cpp     WrtDecode, WrtDecodeBody, WrtHeaderLength
//                                  isbn_dec.cpp    IsbnUnpack + the shared recogniser
//                                  rules_dec.cpp   the three stages (both directions),
//                                                  RuleDecoder, RulesDecode, RuleRegionStart,
//                                                  PageAnchor
//   compressor only:               wrt_enc.cpp     WrtEncode, WrtEncodeBody, LongestPrefix
//                                  isbn_enc.cpp    IsbnPack
//                                  rules_enc.cpp   RulesEncode (incl. its self-check)
//                                  article_enc.cpp DictToArticle
//   tool only (never needed with frozen/english.dic): derive.cpp  DeriveDictionary
// All of them are cold (one-time transforms; nothing here is on the per-bit path).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "dict.h"

// Everything in this module is cold (one-time transforms, or the rule view's few calls per
// stream byte next to the model's per-byte cost): out of line and optimised for size.
// DICT_COLD_BEGIN / DICT_COLD_END bracket the body of each file (after its includes): under
// clang every function inside is `cold`, which optimises it for size even in an -O3 build
// (measured: smaller than -Os).  GCC has no attribute region; the Makefile compiles src/dict
// at -Os (COLD_MODULES), which gives the same.  Functions that other modules call per byte
// (InFrozenSet, FrozenIndex, ParseCode, CodeWord, RuleDecoder::Push/Take/Finish/released)
// stay outside the region so their callers' code layout is unaffected.
#if defined(__clang__)
#define DICT_COLD __attribute__((cold, noinline, minsize))
#define DICT_COLD_BEGIN _Pragma("clang attribute push (__attribute__((cold, minsize)), apply_to = function)")
#define DICT_COLD_END _Pragma("clang attribute pop")
#elif defined(__GNUC__)
#define DICT_COLD __attribute__((cold, noinline))
#define DICT_COLD_BEGIN
#define DICT_COLD_END
#else
#define DICT_COLD
#define DICT_COLD_BEGIN
#define DICT_COLD_END
#endif

namespace dict {
namespace in {

// Raw byte classes for the WRT: 0 other non-letter (written as itself), 1 lower letter,
// 2 upper letter, 3 escaped control (0x06 0x07 0x0C 0x40), 4 no frozen image (PUA escape),
// 5 byte >= 0x80.  perm = the involution.
struct Tables {
  uint8_t perm[256];
  uint8_t cls[256];
};
const Tables& Tab();

constexpr uint8_t kTypeText = 7;
constexpr uint8_t kFlagOn = 0x07, kFlagOff = 0x01, kFlagSwaps = 0x02;
constexpr uint8_t kMetaPua = 0x20;  // U+F720 = "a literal U+F7xx follows"

// Append-only writer into a Bytes: the fast path is inline (one compare and a store), growth
// is out of line, so the many output sites cost a few bytes each instead of an inlined
// std::vector::push_back.  Done() trims the vector to the bytes written.
struct Sink {
  Bytes* v;
  uint8_t* p;
  size_t n, cap;
  explicit Sink(Bytes* b) : v(b), p(b->data()), n(b->size()), cap(b->size()) {}
  inline void Put(uint8_t c) {
    if (n == cap) Grow(1);
    p[n++] = c;
  }
  void Put(const uint8_t* s, size_t k);
  void Grow(size_t k);
  void Done();
};

// Out-of-line appends for the cold paths.
void Put1(Bytes* v, uint8_t c);
void PutN(Bytes* v, const uint8_t* s, size_t k);
inline void PutB(Bytes* v, const Bytes& b) { PutN(v, b.data(), b.size()); }
void Assign(Bytes* v, const uint8_t* s, size_t k);

// ISBN recogniser shared by IsbnPack and IsbnUnpack (isbn_dec.cpp).
class IsbnRec {
 public:
  bool Feed(uint8_t c);  // true if the NEXT byte is a check position
  uint8_t Expected() const;
  void Reset();

 private:
  bool Kw(uint8_t c);
  void Abandon(uint8_t c);
  int st_ = 0, run_ = 0;
  bool match_ = true;
  int nsep_ = 0, ndig_ = 0, sum_ = 0;
  bool sep_ = false;
};
bool IsbnEnds(const uint8_t* p, size_t n, size_t j);

// One rule stage (0 a/an, 1 title, 2 link) in the encoding direction over a complete input,
// which it consumes; appends to *out and adds to *st (rules_dec.cpp, used by RulesEncode).
void EncodeStage(int which, const Dictionary& d, size_t start, const RuleOptions& o, Bytes* input,
                 Bytes* out, RuleStats* st);

}  // namespace in
}  // namespace dict
