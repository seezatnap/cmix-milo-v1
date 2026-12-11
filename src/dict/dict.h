// dict.h - public interface of the dictionary subsystem (SPEC chapter 4).
//
//   * Dictionary         : the word list (one lower-case word per line), rank -> code word
//   * code plan          : CodeWord / ParseCode (1/2/3-byte code words, four bands)
//   * WRT                : WrtEncode / WrtDecode (segment header, case flags, escapes, byte
//                          permutation into the frozen 208-value alphabet), total over all
//                          256 byte values (see "generic escape" in wrt.cpp)
//   * ISBN-10            : IsbnPack / IsbnUnpack (check-character removal / restoration)
//   * article form       : DictToArticle / DictFromArticle (slot-1 form of the word list)
//   * rule stages        : RulesEncode / RulesDecode / RuleDecoder (a/an, title, link)
//   * derivation         : DeriveDictionary (word statistics of the corpus -> word list)
//
// Stream conventions: every function that produces "stream" bytes produces the PERMUTED form
// (what the models see).  Positions are byte offsets.  Nothing here is thread-unsafe except
// that a Dictionary must not be modified while in use.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace dict {

using Bytes = std::vector<uint8_t>;

// ---------------------------------------------------------------------------------------------
// Code plan (SPEC 4 "Code words").
constexpr int kBand1End = 80;        // ranks 0..79      : 1 byte 0x80+r
constexpr int kBand2End = 3920;      // ranks 80..3919   : 2 bytes
constexpr int kBand3End = 44880;     // ranks 3920..44879: 3 bytes, second byte 0xD0..0xEF
constexpr int kMaxCoded = 65360;     // ranks 44880..65359: 3 bytes, second byte 0xF0..0xFF
constexpr int kDefaultDictWords = 54857;  // DICT_WORDS of the original
// Longest dictionary word, and the letter-run cut of the transform.  The original cuts a run
// "when the pending word is longer than the longest dictionary word"; the grammar automaton of
// chapter 2 hard-codes 59.  We fix both to the constant (dictionary words are limited to 58
// letters) so the transform and the grammar can never disagree for another dictionary.
constexpr int kMaxWordLen = 58;
constexpr int kRunCut = kMaxWordLen + 1;  // a letter run is cut after 59 letters
constexpr int kSubMin = 7;                 // kWrtSubMin: shortest prefix of the partial-word rule

// Writes the code of `rank` into out[0..len) and returns len (1..3); 0 if rank has no code.
int CodeWord(int rank, uint8_t out[3]);
inline int CodeLength(int rank) {
  return rank < 0 ? 0 : rank < kBand1End ? 1 : rank < kBand2End ? 2 : rank < kMaxCoded ? 3 : 0;
}
// Parses a code word starting at p (avail bytes present).  Returns the rank and sets *len;
// returns -1 for a malformed code (first byte below 0x80, the never-produced "fifth band"
// form) and -2 if more bytes are needed.
int ParseCode(const uint8_t* p, size_t avail, int* len);

// ---------------------------------------------------------------------------------------------
// Byte alphabet (SPEC 4 "The byte permutation", "The resulting alphabet of 208 values").
inline uint8_t Permute(uint8_t c) {  // the involution raw <-> stream
  if (c >= 0x7B && c <= 0x7E) return c - 0x2B;
  if (c >= 0x50 && c <= 0x53) return c + 0x2B;
  if (c >= 0x3A && c <= 0x3F) return c ^ 0x70;
  if (c >= 0x4A && c <= 0x4F) return c ^ 0x70;
  if (c == 0x58) return 0x60;
  if (c == 0x60) return 0x58;
  return c;
}
bool InFrozenSet(uint8_t stream_byte);       // the 208-value set (stream form)
int FrozenIndex(uint8_t stream_byte);        // index 0..207 of a member, -1 otherwise
const uint8_t* FrozenBitmap();               // 32-byte bitmap, bit v%8 of byte v/8

// Raw WRT control values (before permutation).
constexpr uint8_t kEndUpper = 0x06, kUpperFlag = 0x07, kEscape = 0x0C, kCapFlag = 0x40;
// Marks used by stages in this module.
constexpr uint8_t kCopyMark = 0x01;  // title / link copy rule
constexpr uint8_t kIsbnMark = 0x0B;  // "no check character here"

// ---------------------------------------------------------------------------------------------
// The word list.
class Dictionary {
 public:
  Dictionary();
  ~Dictionary();
  Dictionary(const Dictionary&);
  Dictionary& operator=(const Dictionary&);

  // Parses a word list: every maximal run of a..z is one word, anything else separates.
  // Fails (returns false, *err set) on duplicates, words longer than kMaxWordLen, more than
  // kMaxCoded words.  An empty list is allowed (the transform then only folds case/escapes).
  bool LoadText(const uint8_t* p, size_t n, std::string* err = nullptr);
  bool LoadFile(const std::string& path, std::string* err = nullptr);
  bool SetWords(const std::vector<std::string>& words, std::string* err = nullptr);
  Bytes ToText() const;  // one word per line, each closed by a line feed
  bool SaveFile(const std::string& path) const;

  size_t size() const { return words_.size(); }
  bool empty() const { return words_.empty(); }
  const std::string& word(size_t rank) const { return words_[rank]; }
  const std::vector<std::string>& words() const { return words_; }
  int max_len() const { return max_len_; }
  // Rank of the lower-case word w[0..n), -1 if absent (or rank >= kMaxCoded).
  int Find(const char* w, size_t n) const;
  int Find(const std::string& w) const { return Find(w.data(), w.size()); }
  // Code bytes (stream form = raw form, code bytes are >= 0x80) of a rank.
  int Code(int rank, uint8_t out[3]) const { return CodeWord(rank, out); }
  // Longest prefix w[0..k) with minlen <= k <= maxlen that is a word; returns its rank and
  // sets *plen, or -1.  One pass of prefix hashes (FNV-1a is prefix-incremental).
  int LongestPrefix(const char* w, size_t n, size_t minlen, size_t maxlen, size_t* plen) const;

 private:
  bool BuildIndex();  // false on a duplicate word
  std::vector<std::string> words_;
  std::vector<uint32_t> table_;  // open addressing, rank+1, 0 = empty
  uint32_t mask_ = 0;
  int max_len_ = 0;
};

// ---------------------------------------------------------------------------------------------
// WRT (word replacing transform).
struct WrtOptions {
  // Generic mode byte swaps (an extension, flag byte 0x02): if the input contains raw bytes
  // outside the frozen alphabet (0x00, 0x08, 0x0D..0x1F, 0x7F), up to 21 of them are swapped
  // with raw byte values the segment does not use, so e.g. CR costs one byte instead of six.
  // Without free values the PUA escape (always available) is used.  Never triggers on enwik9.
  bool generic_swaps = true;
  // Segment size (the original cuts at 2^31-1).  Tests use small values to exercise the
  // multi-segment path.
  size_t max_segment = 0x7FFFFFFF;
};

// Transforms plain text into the stream form: per segment the 6-byte header (type 7, five
// length bytes), the flag byte, then the permuted transformed text.  Total for any input and
// any (possibly empty) dictionary; the output contains only frozen-set values.
Bytes WrtEncode(const uint8_t* p, size_t n, const Dictionary& d, const WrtOptions& o = {});
inline Bytes WrtEncode(const Bytes& b, const Dictionary& d, const WrtOptions& o = {}) {
  return WrtEncode(b.data(), b.size(), d, o);
}
// Inverse.  Returns false on a malformed stream.
bool WrtDecode(const uint8_t* p, size_t n, const Dictionary& d, Bytes* out, std::string* err = nullptr);
inline bool WrtDecode(const Bytes& b, const Dictionary& d, Bytes* out, std::string* err = nullptr) {
  return WrtDecode(b.data(), b.size(), d, out, err);
}
// Length of the header of the first segment of a stream (7 normally; longer with a generic
// swap table).  This is the lower bound of the grammar zone.
size_t WrtHeaderLength(const uint8_t* p, size_t n);

// Transforms only the body (no header, no swaps): the exact chapter-4 encoder of one text
// block, followed by the permutation.  Used by the rule-stage tests and other modules that
// need the code form of a short string (e.g. the WRT form of "  </page>\n").
Bytes WrtEncodeBody(const uint8_t* p, size_t n, const Dictionary& d);
inline Bytes WrtEncodeBody(const std::string& s, const Dictionary& d) {
  return WrtEncodeBody(reinterpret_cast<const uint8_t*>(s.data()), s.size(), d);
}
bool WrtDecodeBody(const uint8_t* p, size_t n, const Dictionary& d, Bytes* out);

// ---------------------------------------------------------------------------------------------
// ISBN-10 check characters (SPEC 4 "ISBN-10 check digits").  Plain text in, plain text out.
struct IsbnStats { size_t sites = 0, dropped = 0, marked = 0, kept = 0; };
Bytes IsbnPack(const uint8_t* p, size_t n, IsbnStats* st = nullptr);
inline Bytes IsbnPack(const Bytes& b, IsbnStats* st = nullptr) { return IsbnPack(b.data(), b.size(), st); }
Bytes IsbnUnpack(const uint8_t* p, size_t n);
inline Bytes IsbnUnpack(const Bytes& b) { return IsbnUnpack(b.data(), b.size()); }

// ---------------------------------------------------------------------------------------------
// Dictionary article (slot 1 of the text start, SPEC 3 "The dictionary article", 4 "How the
// decompressor obtains the dictionary").  Stream-form bytes: lower-case letters, code bytes,
// line feeds; no end mark (the text-start packer adds 0x0B 0x0B).
Bytes DictToArticle(const Dictionary& d);
bool DictFromArticle(const uint8_t* p, size_t n, Dictionary* d, std::string* err = nullptr);

// ---------------------------------------------------------------------------------------------
// Reversible rule stages (SPEC 4 "The reversible rule stages").  They act on the stream form
// from `start` on (bytes before are copied).  Compressor order a/an, title, link; the inverse
// runs link, title, a/an.
struct RuleOptions {
  bool a_an = true;
  bool title = true;
  bool link = true;
  // Extension (off = exact spec behaviour): the link stage also offers, behind the spec's
  // seven candidates, the first word and the last word of p (see rules_dec.cpp).  Both sides
  // must agree on this flag; it changes the stream format.
  bool link_extra = false;
};
struct RuleStats {
  size_t aan_sites = 0, aan_marked = 0;              // sites, sites written as 0xC6
  size_t title_spans = 0, title_hits = 0;            // considered / replaced by the copy rule
  size_t link_spans = 0, link_hits = 0;
  int64_t title_saved = 0, link_saved = 0;           // bytes removed
};
// Position behind the `anchor_count`-th page anchor (WRT form of "  </page>\n"); 0 for
// anchor_count 0; the stream end if there are fewer anchors.  The original uses 71,361.
size_t RuleRegionStart(const uint8_t* s, size_t n, const Dictionary& d, uint64_t anchor_count);
// The WRT form of the page anchor for this dictionary.
Bytes PageAnchor(const Dictionary& d);

// Batch encoder.  Self-checks by decoding; returns false (and leaves *out empty) if the round
// trip fails, which would be a bug.
bool RulesEncode(const uint8_t* s, size_t n, const Dictionary& d, size_t start,
                 const RuleOptions& o, Bytes* out, RuleStats* st = nullptr);
bool RulesDecode(const uint8_t* s, size_t n, const Dictionary& d, size_t start,
                 const RuleOptions& o, Bytes* out);

// Online inverse chain (the basis of the "rule view"): push coder-stream bytes as they become
// known, Run() releases the original bytes that are certain.  Finish() flushes at the end.
class RuleDecoder {
 public:
  RuleDecoder(const Dictionary& d, size_t start, const RuleOptions& o);
  ~RuleDecoder();
  RuleDecoder(const RuleDecoder&) = delete;
  RuleDecoder& operator=(const RuleDecoder&) = delete;
  // Feeds bytes; returns false on a malformed stream.
  bool Push(const uint8_t* p, size_t n);
  bool Finish();
  // Original bytes released so far that have not been taken yet.
  Bytes Take();
  uint64_t released() const;  // total original bytes released

 private:
  struct Impl;
  Impl* impl_;
};

// ---------------------------------------------------------------------------------------------
// Dictionary derivation (SPEC 4 "Dictionary derivation in the compressor"), hint-free.
struct DeriveOptions {
  size_t target_words = kDefaultDictWords;  // final size (short words included)
  size_t candidates = 145000;               // step 2 candidate pool (spec value)
  size_t short_pool = 1024;                 // step 3 short-word pool (spec value)
  // Selection policy (our replacement of the hint bits), see derive.cpp.
  // 0 = plain score order (count-2)*(len-3); 1 = marginal byte saving (whole words and the
  // partial-word rule); 2 = marginal saving of whole-word codes only; 3 = reference-like
  // (first-100-MB score, the best simple fit to frozen/english.dic; default)
  int policy = 3;
  size_t short_words = 278;  // policy 3: number of words of <= 3 letters
  int iterations = 6;        // fixed-point iterations of policy 1
  double spread_beta = 1.0;  // <1: weight repeated occurrences within a page by beta
  int count_mode = 0;        // 0 = raw corpus (spec, default); 1 = skip XML tags / entities
  bool band_by_total = false; // band order by whole-file count (default: first 100 MB, spec)
  bool order_runs = true;    // bands 3/4: similarity clusters (else alphabetical)
  bool order_band2 = true;   // bands 1/2: similarity order (else count / suffix order)
  bool pin_spec_ranks = true;  // a, an, redirect, page, title at the spec's ranks if in band
  int verbose = 0;
  std::string stats_path;    // if set: TSV of word, count, count100, cap, upper, pages, first
};
struct DeriveReport {
  size_t distinct_tokens = 0, candidates = 0, kept_long = 0, kept_short = 0;
  size_t clusters = 0, segments_used = 0;
  double seconds_count = 0, seconds_select = 0, seconds_order = 0;
  std::string log;
};
bool DeriveDictionary(const uint8_t* corpus, size_t n, const DeriveOptions& o,
                      std::vector<std::string>* words, DeriveReport* rep = nullptr);

// ---------------------------------------------------------------------------------------------
// Decode a corpus-relative hint block and verify the reconstructed dictionary.
bool RestoreHints(const char* corpus, const char* hints, const char* destination);

// File helpers.
bool ReadFile(const std::string& path, Bytes* out);
bool WriteFile(const std::string& path, const Bytes& b);

}  // namespace dict
