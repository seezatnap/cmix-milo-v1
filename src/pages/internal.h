// internal.h -- helpers shared by the files of src/pages (not public).
//
// Code-size layout of the module (see the comment in pages.h):
//   shared/decoder/loop files:  util.cpp dec_form.cpp automata.cpp idexclude.cpp
//   compressor-only files:      enc_xml.cpp enc_form.cpp enc_order.cpp
//   optional (PAGES_NATIVE_FORM=1): native.cpp
// Containers are kept to a few non-template helpers (StrTab, U64Tab, qsort)
// so that no std::unordered_map / std::sort instantiations are emitted.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <string>
#include <string_view>
#include <vector>

#include "pages.h"

#if defined(__clang__)
#define PAGES_COLD __attribute__((cold, noinline, minsize))
#else
#define PAGES_COLD __attribute__((cold, noinline))
#endif

namespace pages {
namespace detail {

inline bool starts_with(std::string_view s, std::string_view p) {
  return s.size() >= p.size() && memcmp(s.data(), p.data(), p.size()) == 0;
}
inline bool ends_with(std::string_view s, std::string_view p) {
  return s.size() >= p.size() &&
         memcmp(s.data() + s.size() - p.size(), p.data(), p.size()) == 0;
}
inline bool is_digit(uint8_t c) { return c >= '0' && c <= '9'; }
inline bool is_lower(uint8_t c) { return c >= 'a' && c <= 'z'; }
inline bool is_alpha(uint8_t c) { return (uint8_t)((c | 32) - 'a') < 26; }
inline bool is_alnum(uint8_t c) { return is_alpha(c) || is_digit(c); }

// Canonical unsigned decimal (no sign, no leading zeros unless "0").
bool parse_u64(std::string_view s, uint64_t& v);
// Canonical signed decimal ("-" only for negatives, "0" for zero).
bool parse_i64(std::string_view s, int64_t& v);
void put_u64(std::string& o, uint64_t v);
void put_i64(std::string& o, int64_t v);
// Zero-padded decimal of fixed width.
void put_fixed(std::string& o, uint64_t v, int width);

inline int64_t floordiv(int64_t a, int64_t b) {
  int64_t q = a / b;
  if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
  return q;
}

// The page separator of the page form.
constexpr std::string_view kSep = "  </page>\n";

// Strict check + split of a "YYYY-MM-DDTHH:MM:SSZ" timestamp.
bool parse_iso_ts(std::string_view ts, int& year, int& dayval, int& sod);
void iso_ts(std::string& o, int year, int dayval, int sod);

constexpr uint64_t kMaxPageId = 999999999ULL;
constexpr uint64_t kMaxRevId = 999999999999ULL;

// Redirect-mark recoding of a page-form body (redirect block only).
void redirect_encode(std::string_view body, std::string& out);
void redirect_decode(std::string_view coded, std::string& out);

// Base-100 helpers of the coder form.
void put_b100(std::string& o, uint64_t v, int bytes);
inline bool is_b100(uint8_t c) { return c >= 0x80 && c < 0x80 + 100; }

// UTF-8 of a code point (2..4 bytes, cp >= 0x80) and its strict reading
// (only forms with 255 < cp <= 0x10FFFF, no surrogates).
void put_utf8(std::string& o, uint32_t cp);
bool get_utf8(const uint8_t* p, size_t n, uint32_t& cp, size_t& len);
// Runs of exactly one / two of { } [ ] swapped (self-inverse).
void bracket_swap(std::string& s);

// Lines and tab fields.
bool get_line(std::string_view s, size_t& pos, std::string_view& line);
// Tab fields of a line into f[0..max); returns the count, or -1 if more.
int split_tabs(std::string_view line, std::string_view* f, int max);
// Cursor over tab fields: false behind the last field.
bool next_field(std::string_view line, size_t& pos, std::string_view& f);

// Lines of the metadata block in a stream.
struct BlockLayout {
  bool ok = false;
  Head head;
  size_t h1 = 0, a0 = 0, b0 = 0, end = 0, head_end = 0;
};
BlockLayout find_block(std::string_view s, size_t skip);

// Splits a coder-form part-B line (timestamp field, name, optional third).
struct BLine {
  std::string_view ts, name, third;
  bool has_third = false;
};
bool split_b(std::string_view line, bool b1, BLine& b);

// Appends c to the window (kept at the separator's length); true and
// clears the window when it then equals the separator.
bool sep_step(std::string& win, uint8_t c, const std::string& sep);

// Coder-form readers shared by meta_unpack and MetaUnit.
// Part A: the page-id difference (pid += diff; *dlen = its length) and the
// revision id (residual against ri, which is updated, or four base-100
// bytes). Returns the offset behind the revision field, 0 on error.
size_t coder_a(std::string_view l, uint64_t& pid, RevInterp& ri, uint64_t& rev, size_t* dlen);
// Part B timestamp field (B1: six base-100 bytes; B2: signed difference or
// binary-prefix residual against forecast f_dt). Returns the offset of the tab
// behind it, 0 on error.
size_t coder_b_time(std::string_view l, bool b1, int64_t& t, int64_t f_dt = 0);

// Stable order of indices by a key (< 2^40) with ties by index (n < 2^24).
void rank_by_key(const uint64_t* key, size_t n, std::vector<uint32_t>& out);
void sort_u64(uint64_t* a, size_t n);
void sort_i64(int64_t* a, size_t n);

// Heading names of a page text (cmtidx, both directions).
// Walks the headings: with idx >= 0 stores heading idx in *got and returns
// idx; with idx < 0 returns the index of the first heading equal to name;
// -1 if none.
int64_t heading_find(std::string_view text, std::string_view name, int64_t idx,
                     std::string_view* got);

// Field transforms of the SPEC form, per line.
extern const char* const kHent2Name[9];
extern const char* const kHent2Code[9];

// String -> dense id table (ids in insertion order), keys in one arena.
class StrTab {
 public:
  // Returns the id of s; inserts it if absent (*added tells).
  uint32_t intern(std::string_view s, bool* added = nullptr);
  int64_t find(std::string_view s) const;  // -1 if absent
  std::string_view key(uint32_t id) const {
    return std::string_view(arena_).substr(off_[id], off_[id + 1] - off_[id]);
  }
  size_t size() const { return off_.size() - 1; }
  void clear();
 private:
  void grow();
  std::string arena_;
  std::vector<uint32_t> off_{0};
  std::vector<uint32_t> slot_;  // id + 1, 0 = empty
};

// uint64 -> uint32 value table (open addressing). One array of slot pairs:
// key, then (value << 1 | used).
class U64Tab {
 public:
  uint32_t* get(uint64_t k);              // nullptr if absent
  const uint32_t* get(uint64_t k) const;
  uint32_t& at(uint64_t k, uint32_t init, bool* added = nullptr);  // insert if absent
  size_t size() const { return n_; }
  void clear();
 private:
  int64_t find_slot(uint64_t k) const;   // slot of k, or -(free slot)-1
  void grow();
  std::vector<uint64_t> s_;  // 2 * capacity entries
  std::vector<uint32_t> v_;  // values (separate: references must stay uint32_t&)
  size_t n_ = 0;
};

}  // namespace detail
}  // namespace pages
