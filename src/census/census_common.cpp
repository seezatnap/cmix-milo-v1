// census_common.cpp - tables, page parsing and unit cutting shared by both census transforms.
#include "census_internal.h"

#include <cstdio>

namespace census {
namespace detail {

// Packed string tables (one blob instead of a pointer table each).
static const char kStatesP[] =
    "Alabama\0"
    "Alaska\0"
    "Arizona\0"
    "Arkansas\0"
    "California\0"
    "Colorado\0"
    "Connecticut\0"
    "Delaware\0"
    "Florida\0"
    "Georgia\0"
    "Hawaii\0"
    "Idaho\0"
    "Illinois\0"
    "Indiana\0"
    "Iowa\0"
    "Kansas\0"
    "Kentucky\0"
    "Louisiana\0"
    "Maine\0"
    "Maryland\0"
    "Massachusetts\0"
    "Michigan\0"
    "Minnesota\0"
    "Mississippi\0"
    "Missouri\0"
    "Montana\0"
    "Nebraska\0"
    "Nevada\0"
    "New Hampshire\0"
    "New Jersey\0"
    "New Mexico\0"
    "New York\0"
    "North Carolina\0"
    "North Dakota\0"
    "Ohio\0"
    "Oklahoma\0"
    "Oregon\0"
    "Pennsylvania\0"
    "Rhode Island\0"
    "South Carolina\0"
    "South Dakota\0"
    "Tennessee\0"
    "Texas\0"
    "Utah\0"
    "Vermont\0"
    "Virginia\0"
    "Washington\0"
    "West Virginia\0"
    "Wisconsin\0"
    "Wyoming\0"
    "District of Columbia\0"
    "Puerto Rico";
static const char kTypeWordsP[] =
    "\0"
    " City and Borough\0"
    " Census Area\0"
    " Charter Township\0"
    " County\0"
    " Parish\0"
    " Borough\0"
    " Township\0"
    " Municipality\0"
    " (city)\0"
    " (town)\0"
    " (village)\0"
    " (CDP)\0"
    " (township)\0"
    " (borough)\0"
    " (census-designated place)\0"
    " (municipality)";
static const char kPostalP[] = "ALAKAZARCACOCTDEFLGAHIIDILINIAKSKYLAMEMDMAMIMNMSMOMTNENVNHNJNMNYNCNDOHOKORPARISCSDTNTXUTVTVAWAWVWIWYDCPR";
static const char* nth(const char* p, int i) {
  while (i-- > 0) p += strlen(p) + 1;
  return p;
}
const char* state_name(int i) { return nth(kStatesP, i); }
const char* type_word(int i) { return nth(kTypeWordsP, i); }
const char* postal_code(int i) { return kPostalP + 2 * i; }
const char kKindLetters[9] = "kctvpsbx";

const char* const kFieldNames[F_COUNT] = {
    "X", "POP_I", "POP", "PV", "LAT", "LON", "LAT_D", "LAT_M", "LAT_S", "LON_D", "LON_M",
    "LON_S", "MLAT", "MLON", "TOT_KM", "TOT_MI", "LAND_KM", "LAND_MI", "WAT_KM", "WAT_MI",
    "WAT_PCT", "WAT_PCT2", "DENS_KM", "DENS_MI", "HH", "HH2", "FAM", "HU", "HUD_KM", "HUD_MI",
    "R0", "R1", "R2", "R3", "R4", "R5", "R6", "HISP", "HH_KID", "HH_MAR", "HH_FEM", "HH_NF",
    "HH_IND", "HH_65", "HHS", "FS", "A0", "A1", "A2", "A3", "A4", "MED", "M100", "M18",
    "INC_PC", "INC_HH", "INC_FAM", "INC_M", "INC_F", "POV", "POV_FAM", "POV_U18", "POV_65",
    "KREIS", "GLIED", "NACHBAR"};

int state_index(const char* p, size_t n) {
  for (int i = 0; i < 52; ++i) {
    const char* s = state_name(i);
    if (strlen(s) == n && memcmp(p, s, n) == 0) return i;
  }
  return -1;
}


std::vector<PageSpan> find_pages(const std::string& s) {
  std::vector<PageSpan> v;
  size_t p = 0;
  for (;;) {
    size_t b = s.find("<page>", p);
    if (b == std::string::npos) break;
    size_t e = s.find("</page>", b + 6);
    if (e == std::string::npos) break;
    v.push_back({b, e + 7});
    p = e + 7;
  }
  return v;
}

const char* memfind(const char* h, size_t hn, const char* n, size_t nn) {
  if (nn == 0) return h;
  if (hn < nn) return nullptr;
  const char* end = h + hn - nn + 1;
  const char* p = h;
  while (p < end) {
    p = (const char*)memchr(p, n[0], end - p);
    if (!p) return nullptr;
    if (memcmp(p, n, nn) == 0) return p;
    ++p;
  }
  return nullptr;
}

bool split_title(const char* t, size_t n, std::string& name, int& state) {
  // last ", " separates name part and state
  if (n < 3) return false;
  size_t k = std::string::npos;
  for (size_t i = n - 1; i-- > 0;)
    if (t[i] == ',' && t[i + 1] == ' ') { k = i; break; }
  if (k == std::string::npos || k == 0) return false;
  int s = state_index(t + k + 2, n - k - 2);
  if (s < 0) return false;
  name.assign(t, k);
  state = s;
  return true;
}

int type_word_of(const std::string& name) {
  for (int i = 1; i <= 16; ++i) {
    const char* w = type_word(i);
    size_t l = strlen(w);
    if (name.size() > l && memcmp(name.data() + name.size() - l, w, l) == 0) return i;
  }
  return 0;
}

bool find_text(const char* pg, size_t n, size_t from, size_t& bb, size_t& be) {
  const char* p = pg + from;
  size_t rest = n - from;
  for (;;) {
    const char* x = memfind(p, rest, "<text", 5);
    if (!x) return false;
    size_t off = x - pg;
    if (off + 5 >= n) return false;
    char c = pg[off + 5];
    if (c == '>' || c == ' ') {
      const char* gt = (const char*)memchr(x, '>', n - off);
      if (!gt || gt[-1] == '/') return false;  // missing or self-closing
      bb = gt + 1 - pg;
      const char* ce = memfind(gt + 1, n - bb, "</text>", 7);
      if (!ce) return false;
      be = ce - pg;
      return true;
    }
    p = x + 5;
    rest = n - (p - pg);
  }
}

bool teile(const char* pg, size_t n, PageSplit& ps) {
  const char* t = memfind(pg, n, "<title>", 7);
  if (!t) return false;
  const char* te = memfind(t + 7, n - (t + 7 - pg), "</title>", 8);
  if (!te) return false;
  ps.title_b = t + 7 - pg;
  ps.title_e = te - pg;
  if (!split_title(t + 7, te - (t + 7), ps.name, ps.state)) return false;
  ps.tw = type_word_of(ps.name);
  ps.short_title = ps.name.substr(0, ps.name.size() - strlen(type_word(ps.tw)));
  return find_text(pg, n, ps.title_e + 8, ps.body_b, ps.body_e);
}




// ---------------------------------------------------------------- helpers
static void msort(int* a, int* t, int n, IdxLess less, const void* ctx) {
  if (n < 2) return;
  int h = n / 2;
  msort(a, t, h, less, ctx);
  msort(a + h, t, n - h, less, ctx);
  int i = 0, j = h, k = 0;
  while (i < h && j < n) t[k++] = less(a[j], a[i], ctx) ? a[j++] : a[i++];
  while (i < h) t[k++] = a[i++];
  while (j < n) t[k++] = a[j++];
  memcpy(a, t, sizeof(int) * (size_t)n);
}
void sort_idx(std::vector<int>& idx, IdxLess less, const void* ctx) {
  std::vector<int> t(idx.size());
  msort(idx.data(), t.data(), (int)idx.size(), less, ctx);
}
std::vector<int> sorted_order(int n, IdxLess less, const void* ctx) {
  std::vector<int> v((size_t)n);
  for (int i = 0; i < n; ++i) v[i] = i;
  sort_idx(v, less, ctx);
  return v;
}

static inline size_t hslot(uint64_t k, size_t mask) {
  return (size_t)((k * 0x9E3779B97F4A7C15ULL) >> 20) & mask;
}
int U64Map::find(uint64_t k) const {
  if (keys_.empty()) return -1;
  size_t m = keys_.size() - 1;
  for (size_t i = hslot(k, m);; i = (i + 1) & m) {
    if (vals_[i] < 0) return -1;
    if (keys_[i] == k) return vals_[i];
  }
}
void U64Map::grow() {
  std::vector<uint64_t> ok;
  std::vector<int> ov;
  ok.swap(keys_);
  ov.swap(vals_);
  size_t cap = ok.empty() ? 64 : ok.size() * 2;
  keys_.assign(cap, 0);
  vals_.assign(cap, -1);
  n_ = 0;
  for (size_t i = 0; i < ok.size(); ++i)
    if (ov[i] >= 0) insert(ok[i], ov[i]);
}
int U64Map::insert(uint64_t k, int v) {
  if ((n_ + 1) * 2 > keys_.size()) grow();
  size_t m = keys_.size() - 1;
  for (size_t i = hslot(k, m);; i = (i + 1) & m) {
    if (vals_[i] < 0) {
      keys_[i] = k;
      vals_[i] = v;
      ++n_;
      return v;
    }
    if (keys_[i] == k) return vals_[i];
  }
}
void U64Map::clear() {
  keys_.clear();
  vals_.clear();
  n_ = 0;
}

bool read_file(const std::string& p, std::string& s) {
  FILE* f = fopen(p.c_str(), "rb");
  if (!f) return false;
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  s.resize(n > 0 ? (size_t)n : 0);
  bool ok = n == 0 || fread(&s[0], 1, (size_t)n, f) == (size_t)n;
  fclose(f);
  return ok;
}
bool write_file(const std::string& p, const std::string& s) {
  FILE* f = fopen(p.c_str(), "wb");
  if (!f) return false;
  bool ok = s.empty() || fwrite(s.data(), 1, s.size(), f) == s.size();
  ok = (fclose(f) == 0) && ok;
  return ok;
}

}  // namespace detail
}  // namespace census
