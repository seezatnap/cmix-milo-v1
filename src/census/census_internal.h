// census_internal.h - internal declarations shared by the census module's .cpp files.
// Not part of the public interface (see census.h).
#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace census {
namespace detail {

// ---------------------------------------------------------------- tables
const char* state_name(int i);   // 0..51
const char* postal_code(int i);  // two letters (not terminated)
const char* type_word(int i);    // index 0 = none, 1..16 with leading space
extern const char* const kKindWords[8];    // "county","city",...,"" (x)
extern const char kKindLetters[9];         // "kctvpsbx"
extern const char* const kCountySuffix[5]; // " County"," Parish"," Borough"," Census Area"," Township"
extern const char* const kDirections[8];

int state_index(const char* p, size_t n);   // -1 if not a state name

// ---------------------------------------------------------------- placeholders
enum : uint8_t {
  PH_NUM = 1, PH_SLOT = 2, PH_REP = 3, PH_NAME = 4, PH_STATE = 5, PH_TITLE = 6,
  PH_POSTAL = 8, PH_DIR = 14, PH_DIRC = 15, PH_COUNTY = 16, PH_MEMBER = 17,
  PH_NEIGH = 18, PH_OWN = 19
};
inline bool is_value_ph(uint8_t b) { return b == 1 || (b >= 14 && b <= 18); }
inline bool is_ph(uint8_t b) { return b < 0x09 || (b >= 14 && b <= 19); }

// ---------------------------------------------------------------- field labels
enum Field : int {
  F_X = 0, F_POP_I, F_POP, F_PV, F_LAT, F_LON, F_LAT_D, F_LAT_M, F_LAT_S, F_LON_D, F_LON_M, F_LON_S,
  F_MLAT, F_MLON, F_TOT_KM, F_TOT_MI, F_LAND_KM, F_LAND_MI, F_WAT_KM, F_WAT_MI, F_WAT_PCT, F_WAT_PCT2,
  F_DENS_KM, F_DENS_MI, F_HH, F_HH2, F_FAM, F_HU, F_HUD_KM, F_HUD_MI,
  F_R0, F_R1, F_R2, F_R3, F_R4, F_R5, F_R6, F_HISP,
  F_HH_KID, F_HH_MAR, F_HH_FEM, F_HH_NF, F_HH_IND, F_HH_65, F_HHS, F_FS,
  F_A0, F_A1, F_A2, F_A3, F_A4, F_MED, F_M100, F_M18,
  F_INC_PC, F_INC_HH, F_INC_FAM, F_INC_M, F_INC_F,
  F_POV, F_POV_FAM, F_POV_U18, F_POV_65, F_KREIS, F_GLIED, F_NACHBAR,
  F_COUNT  // = 66 (kFelder)
};
extern const char* const kFieldNames[F_COUNT];

// ---------------------------------------------------------------- base-100 digits
inline void put_w(std::string& o, long v, int n) {
  // n base-100 digits, most significant first (caller guarantees range)
  char buf[8];
  for (int i = n - 1; i >= 0; --i) { buf[i] = (char)(0x80 + v % 100); v /= 100; }
  o.append(buf, n);
}
inline bool get_w(const std::string& s, size_t& p, int n, long& v) {
  v = 0;
  for (int i = 0; i < n; ++i) {
    if (p >= s.size()) return false;
    uint8_t c = (uint8_t)s[p++];
    if (c < 0x80 || c > 0xE3) return false;
    v = v * 100 + (c - 0x80);
  }
  return true;
}

// ---------------------------------------------------------------- page parsing
struct PageSpan { size_t b, e; };  // [b,e): from '<' of <page> to after '>' of </page>
std::vector<PageSpan> find_pages(const std::string& s);

struct PageSplit {
  size_t title_b = 0, title_e = 0;  // title content (page-relative offsets)
  size_t body_b = 0, body_e = 0;    // text body
  std::string name;                 // name part (before last ", ")
  int state = -1;
  int tw = 0;                       // type word code
  std::string short_title;
};
// Teile: title "<name>, <state>" plus a non-empty-element <text ...>...</text>.
bool teile(const char* pg, size_t n, PageSplit& ps);
// the body of the first non-self-closing <text ...>...</text> at or behind `from`
bool find_text(const char* pg, size_t n, size_t from, size_t& bb, size_t& be);
// Title split for an arbitrary title string (used by the decoder for stub titles too).
bool split_title(const char* t, size_t n, std::string& name, int& state);
int type_word_of(const std::string& name);
const char* memfind(const char* h, size_t hn, const char* n, size_t nn);  // longest-listed first match, name longer than word
// Nimmt: teile succeeds and body has the three literals.
bool nimmt_body(const char* body, size_t n);
int kind_of_body(const char* body, size_t n);

// Units (Einheiten): end offsets (body-relative) of consecutive units.
void einheiten(const char* body, size_t n, std::vector<uint32_t>& ends);

inline bool is_alnum(uint8_t c) {
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}
inline bool is_digit(uint8_t c) { return c >= '0' && c <= '9'; }

// ---------------------------------------------------------------- small generic helpers
// One out-of-line stable merge sort of an index array for every sort site of the module
// (instead of one std::sort instantiation per element type). All comparators used are strict
// total orders, so any correct sort gives the same result.
typedef bool (*IdxLess)(int a, int b, const void* ctx);
void sort_idx(std::vector<int>& idx, IdxLess less, const void* ctx);
// 0..n-1 sorted
std::vector<int> sorted_order(int n, IdxLess less, const void* ctx);

// Open-addressing map from a 64-bit key to an int (the dense index of the entry), one
// non-template type for all integer-keyed lookups of the module.
class U64Map {
 public:
  int find(uint64_t k) const;              // -1 if absent
  int insert(uint64_t k, int v);           // returns existing value if present, else stores v
  size_t size() const { return n_; }
  void clear();
 private:
  std::vector<uint64_t> keys_;
  std::vector<int> vals_;
  size_t n_ = 0;
  void grow();
};

// String -> int map (compressor only, census_common_enc.cpp): FNV-1a hash in a U64Map plus
// a collision chain, so equal hashes of different strings stay distinct.
class StrMap {
 public:
  int find(const std::string& k) const;     // -1 if absent
  int insert(const std::string& k, int v);  // existing value, or stores v
  void set(const std::string& k, int v);     // stores v (overwrites)
 private:
  U64Map h_;
  std::vector<std::string> keys_;
  std::vector<int> vals_, next_;
};

bool read_file(const std::string& p, std::string& s);
bool write_file(const std::string& p, const std::string& s);

// ---------------------------------------------------------------- frozen alphabet
// The 208-value coder alphabet (SPEC chapter 6): 1-7, 9-12, 32-57, 64, 74-83, 88, 91-95,
// 97-122, 128-255.
bool in_default_alphabet(uint8_t c);

}  // namespace detail
}  // namespace census
