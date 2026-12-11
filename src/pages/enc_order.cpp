// enc_order.cpp -- COMPRESSOR ONLY (never linked into the decompressor,
// which restores the order by sorting on the page id): the article order (SPEC 3 "The article order"): redirect
// block, page classes, calendar block, features and the cluster vote, the
// order residual (its head and its arithmetic-coded symbols) and our own
// search for an order.
//
// Why there is a search at all: the decompressor never needs the order --
// it sorts the pages back by page id. The original ships a residual only
// because its order was searched offline; the compressor here computes the
// order from the input itself, deterministically, and needs no residual.
// The residual is still supported in both directions (decode for a given
// file, encode of our own order) so that a fixed order can be shipped and
// so that the format is exercised.
//
// Our search ("greedy vote"): the SPEC's own vote is used as the
// similarity rule. Units are processed in file order; a unit joins the best
// voted cluster when that cluster's normalised vote (before the recency
// bonus) reaches a threshold, otherwise it opens a new cluster. While
// voting, every unit adds its votes for the other clusters to a sparse
// cluster-affinity graph; the cluster axis is then a greedy chain through
// that graph (start at cluster 0, always continue with the unvisited
// cluster of highest affinity to the chain end, else the oldest unvisited
// cluster). Pages of the project namespaces form one cluster at the end of
// the axis, placed behind the census and image blocks (n_split), which is
// where the SPEC's documentation says its order puts them.
#include <algorithm>
#include <cmath>
#include <numeric>

#include "order_internal.h"

namespace pages {
using namespace detail;
using namespace ordx;

bool is_redirect_text(std::string_view t) {
  return starts_with(t, "#REDIRECT") || starts_with(t, "#redirect") ||
         starts_with(t, "#Redirect") || starts_with(t, "#REdirect") ||
         starts_with(t, "{{softredirect");
}

namespace ordx {

#ifdef PAGES_HC_KNOBS
Knobs g_knobs;

void read_knobs() {
  g_knobs = Knobs();
  if (const char* e = getenv("PAGES_ORDER_THR")) g_knobs.thr = atoll(e);
  if (const char* e = getenv("PAGES_ORDER_INNER")) g_knobs.inner_asc = !strcmp(e, "asc");
  if (const char* e = getenv("PAGES_ORDER_AXIS")) g_knobs.axis_seq = !strcmp(e, "seq");
  if (const char* e = getenv("PAGES_ORDER_DFMAX")) g_knobs.dfmax = atoi(e);
  if (const char* e = getenv("PAGES_ORDER_SMOOTH")) g_knobs.smooth = atoi(e);
  if (const char* e = getenv("PAGES_ORDER_NORM")) g_knobs.norm = atoi(e);
  if (const char* e = getenv("PAGES_ORDER_REDIR"))
    g_knobs.redir = !strcmp(e, "target") ? 1 : !strcmp(e, "title") ? 2 : 0;
  if (const char* e = getenv("PAGES_ORDER_TSORT")) {
    std::string_view v = e;
    if (v.find("census") != std::string_view::npos) g_knobs.tsort |= 1u << kCensus;
    if (v.find("image") != std::string_view::npos) g_knobs.tsort |= 1u << kImage;
    if (v.find("dis") != std::string_view::npos)
      g_knobs.tsort |= 1u << kDisambig | 1u << kGeoDisambig | 1u << kNameDisambig;
  }
}
#endif  // PAGES_HC_KNOBS


// --------------------------------------------------------------- classes

bool census_text(std::string_view t) {
  static const char* kOpen[] = {
      "According to the [[United States Census Bureau]],",
      "As of the [[2000]] census,",
      "As of the census of 2000,",
      "As of the 2000 ",
      "According to the [[United States Census Bureau|U.S. Census Bureau]],",
      "According to the [[United States Census Bureau|Census Bureau]],",
      "According to the [[U.S. Census Bureau]],",
      "According to the United States Census Bureau,",
      "According to the [[US Census Bureau]],",
  };
  for (const char* o : kOpen)
    if (t.find(o) != std::string_view::npos) return true;
  return false;
}

bool disam_template(std::string_view t) {
  size_t p = 0;
  for (;;) {
    size_t a = t.find("{{", p);
    if (a == std::string_view::npos) return false;
    if (t.compare(a + 2, 5, "Disam") == 0 || t.compare(a + 2, 5, "disam") == 0) {
      size_t c = t.find('}', a + 2);
      if (c != std::string_view::npos && c + 1 < t.size() && t[c + 1] == '}') return true;
    }
    p = a + 2;
  }
}

int base_class(const Page& p) {
  int cls = 0;
  if (census_text(p.text)) cls = kCensus;
  if (starts_with(p.title, "Image:")) cls = kImage;
  bool geo = p.text.find("{{geodis}}") != std::string::npos;
  bool hn = p.text.find("{{hndis") != std::string::npos;
  if (p.title.find("(disambiguation)") != std::string::npos || disam_template(p.text) || geo || hn)
    cls = kDisambig;
  if (geo) cls = kGeoDisambig;
  if (hn) cls = kNameDisambig;
  return cls;
}

bool project_title(std::string_view t) {
  static const char* kNs[] = {"Wikipedia:", "Template:", "Help:", "Portal:", "Category:",
                              "MediaWiki:"};
  for (const char* n : kNs)
    if (starts_with(t, n)) return true;
  return false;
}

// Calendar key (group, value) of a title, SPEC table.
bool calendar_key(std::string_view t, int& group, int64_t& value) {
  static const char* kMonths[] = {"January", "February", "March", "April", "May", "June", "July",
                                  "August", "September", "October", "November", "December"};
  auto num = [](std::string_view s, size_t& i, int64_t& v, size_t maxd) {
    size_t a = i;
    v = 0;
    while (i < s.size() && is_digit(s[i]) && i - a < 7) v = v * 10 + (s[i++] - '0');
    return i > a && i - a <= maxd;
  };
  auto bc = [](std::string_view s, size_t i, bool& isbc) {
    if (i == s.size()) { isbc = false; return true; }
    if (s.substr(i) == " BC") { isbc = true; return true; }
    return false;
  };
  auto yv = [](int64_t n, bool isbc) { return isbc ? -2 * n - 1 : 2 * n; };
  size_t i = 0;
  int64_t n;
  bool isbc;
  if (!t.empty() && is_digit(t[0])) {
    if (!num(t, i, n, 6)) return false;
    if (i <= 4 && bc(t, i, isbc) && i <= 4) {  // group 0: at most four digits
      if (i == t.size() || isbc) { group = 0; value = yv(n, isbc); return true; }
    }
    if (i < t.size() && t[i] == 's' && t[i - 1] == '0' && bc(t, i + 1, isbc)) {
      group = 1; value = yv(n, isbc); return true;
    }
    static const char* kOrd[] = {"st", "nd", "rd", "th"};
    for (const char* o : kOrd) {
      if (t.compare(i, 2, o) == 0) {
        size_t j = i + 2;
        if (t.compare(j, 8, " century") == 0 && bc(t, j + 8, isbc)) {
          group = 2; value = yv(n, isbc); return true;
        }
        if (t.compare(j, 11, " millennium") == 0 && bc(t, j + 11, isbc)) {
          group = 3; value = yv(n, isbc); return true;
        }
      }
    }
    return false;
  }
  for (int m = 0; m < 12; ++m) {
    size_t l = strlen(kMonths[m]);
    if (t.compare(0, l, kMonths[m]) != 0) continue;
    if (t.size() == l) { group = 5; value = m; return true; }
    if (t[l] != ' ') return false;
    i = l + 1;
    if (!num(t, i, n, 6) || i != t.size()) return false;
    size_t digits = t.size() - l - 1;
    if (digits <= 2) { group = 4; value = (m + 1) * 32 + n; return true; }
    if (digits == 4) { group = 6; value = n * 16 + m; return true; }
    return false;
  }
  if (t.size() <= 14 && (starts_with(t, "Deaths in ") || starts_with(t, "Births in "))) {
    i = 10;
    if (num(t, i, n, 6) && i == t.size()) {
      group = 7; value = 2 * n + (t[0] == 'B'); return true;
    }
  }
  return false;
}

// -------------------------------------------------------------- features

inline uint64_t fnv_ch(char ch) {
  uint64_t h = 0xcbf29ce484222325ULL;
  h ^= (uint8_t)ch;
  h *= 0x100000001b3ULL;
  return h;
}
inline uint64_t fnv_more(uint64_t h, std::string_view s) {
  for (uint8_t c : s) { h ^= c; h *= 0x100000001b3ULL; }
  return h;
}
inline char lower(char c) { return (c >= 'A' && c <= 'Z') ? char(c + 32) : c; }
std::string_view strip(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
  return s;
}

void link_targets(std::string_view s, char ch, size_t cut, size_t max_n,
                  std::vector<uint64_t>& out) {
  size_t cnt = 0, p = 0;
  while (cnt < max_n) {
    size_t a = s.find("[[", p);
    if (a == std::string_view::npos) break;
    size_t b = a + 2, e = b;
    while (e < s.size() && e - b < 81 && s[e] != ']' && s[e] != '|' && s[e] != ':' &&
           s[e] != '#' && s[e] != '\n')
      ++e;
    if (e < s.size() && e > b && e - b <= 80 && (s[e] == ']' || s[e] == '|')) {
      std::string_view t = strip(s.substr(b, e - b));
      if (t.size() > cut) t = t.substr(0, cut);
      if (!t.empty()) { out.push_back(fnv_more(fnv_ch(ch), t)); ++cnt; }
    }
    p = a + 2;
  }
}

void features(const Page& p, std::vector<uint64_t>& f) {
  const size_t base = f.size();  // this page's features are f[base ..]
  // W: title tokens.
  {
    std::string_view t = p.title;
    for (size_t i = 0; i < t.size();) {
      if (!is_alnum(t[i])) { ++i; continue; }
      size_t j = i;
      while (j < t.size() && is_alnum(t[j])) ++j;
      if (j - i >= 2) {
        std::string w;
        for (size_t k = i; k < j && w.size() < 63; ++k) w += lower(t[k]);
        f.push_back(fnv_more(fnv_ch('W'), w));
      }
      i = j;
    }
  }
  // The first 600 bytes of the body, lines without their line feeds.
  std::string head;
  for (char c : p.text) {
    if (head.size() >= 600) break;
    if (c != '\n') head += c;
  }
  link_targets(head, 'l', 60, SIZE_MAX, f);
  {
    size_t cnt = 0;
    for (size_t i = 0; i < head.size() && cnt < 160;) {
      if (!is_alpha(head[i])) { ++i; continue; }
      size_t j = i;
      while (j < head.size() && is_alpha(head[j])) ++j;
      if (j - i >= 5) {
        std::string w;
        for (size_t k = i; k < j; ++k) w += lower(head[k]);
        f.push_back(fnv_more(fnv_ch('w'), w));
        ++cnt;
      }
      i = j;
    }
  }
  std::string_view t = p.text;
  for (size_t q = t.find("[[Category:"); q != std::string_view::npos;
       q = t.find("[[Category:", q + 2)) {
    size_t b = q + 11, e = b;
    while (e < t.size() && e - b < 120 && t[e] != ']' && t[e] != '|' && t[e] != '#') ++e;
    std::string_view c = strip(t.substr(b, e - b));
    if (!c.empty()) f.push_back(fnv_more(fnv_ch('C'), c));
  }
  for (size_t q = t.find("{{"); q != std::string_view::npos; q = t.find("{{", q + 2)) {
    size_t b = q + 2;
    if (b >= t.size() || !is_alpha(t[b])) continue;
    size_t e = b;
    while (e < t.size() && e - b < 61 && t[e] != '}' && t[e] != '|') ++e;
    std::string_view c = t.substr(b, e - b);
    size_t br = c.find('{');
    if (br != std::string_view::npos) c = c.substr(0, br);
    c = strip(c);
    std::string w;
    for (char ch : c) { if (w.size() >= 40) break; w += lower(ch); }
    if (!w.empty()) f.push_back(fnv_more(fnv_ch('T'), w));
  }
  link_targets(t, 'L', 60, 200, f);
  sort_u64(f.data() + base, f.size() - base);
  size_t m = base;
  for (size_t i = base; i < f.size(); ++i)
    if (m == base || f[m - 1] != f[i]) f[m++] = f[i];
  f.resize(m);
}

// Deterministic 256*ln(x) for x >= 1 in fixed point (no libm): log2 by
// repeated squaring in Q32, times ln 2.
int64_t ln256(uint64_t num, uint64_t den) {
  // log2(num/den) = log2(num) - log2(den)
  auto log2q = [](uint64_t v) -> int64_t {  // log2(v) in Q24
    int ip = 63 - __builtin_clzll(v);
    // mantissa m in [1,2) as Q31
    uint64_t m = ip >= 31 ? (v >> (ip - 31)) : (v << (31 - ip));
    int64_t r = (int64_t)ip << 24;
    for (int b = 23; b >= 0; --b) {
      m = (m * m) >> 31;
      if (m >= (2ULL << 31)) { m >>= 1; r += (int64_t)1 << b; }
    }
    return r;
  };
  int64_t l2 = log2q(num) - log2q(den);
  // 256 * ln2 * l2 / 2^24, rounded. ln2 in Q32 = 2977044472.
  __int128 v = (__int128)l2 * 256 * 2977044472LL;
  int64_t sh = (int64_t)(v >> 55);  // >>24 >>32, keep one bit
  return (sh + 1) >> 1;
}

// ------------------------------------------------------------------ vote

int cmp_rank(const void* x, const void* y) {  // score descending, cluster ascending
  const Rank& a = *(const Rank*)x;
  const Rank& b = *(const Rank*)y;
  if (a.s != b.s) return a.s > b.s ? -1 : 1;
  return a.c < b.c ? -1 : a.c > b.c;
}

// ------------------------------------------------------------- assembly

struct StrIdx { const char* s; uint32_t idx; };
int cmp_str_idx(const void* a, const void* b) {
  const StrIdx *x = (const StrIdx*)a, *y = (const StrIdx*)b;
  int c = strcmp(x->s, y->s);
  return c ? c : (x->idx > y->idx) - (x->idx < y->idx);
}
int cmp_stri_idx(const void* a, const void* b) {
  const StrIdx *x = (const StrIdx*)a, *y = (const StrIdx*)b;
  const char *p = x->s, *q = y->s;
  while (*p && *q) {
    int d = (unsigned char)lower(*p++) - (unsigned char)lower(*q++);
    if (d) return d;
  }
  int d = (unsigned char)lower(*p) - (unsigned char)lower(*q);
  return d ? d : (x->idx > y->idx) - (x->idx < y->idx);
}

int cmp_cal(const void* x, const void* y) {
  const Cal& a = *(const Cal*)x;
  const Cal& b = *(const Cal*)y;
  if (a.g != b.g) return a.g < b.g ? -1 : 1;
  if (a.v != b.v) return a.v < b.v ? -1 : 1;
  return a.u < b.u ? -1 : a.u > b.u;
}
void sort_cal(std::vector<Cal>& c) {
  if (c.size() > 1) qsort(c.data(), c.size(), sizeof(Cal), cmp_cal);
  size_t m = 0;
  for (size_t i = 0; i < c.size(); ++i)
    if (!m || cmp_cal(&c[m - 1], &c[i]) != 0) c[m++] = c[i];
  c.resize(m);
}


Units classify(const std::vector<Page>& pages, bool project_class) {
  Units U;
  U.pages = &pages;
  for (uint32_t i = 0; i < pages.size(); ++i) {
    const Page& p = pages[i];
    if (!p.text_self_closing && is_redirect_text(p.text)) { U.redirect.push_back(i); continue; }
    U.unit_page.push_back(i);
    U.cls.push_back(base_class(p));
  }
  for (uint32_t u = 0; u < U.unit_page.size(); ++u) {
    const Page& p = pages[U.unit_page[u]];
    int g;
    int64_t v;
    if (U.cls[u] == 0 && calendar_key(p.title, g, v)) {
      U.cls[u] = kCalendar;
      U.cal.push_back({g, v, u});
    } else if (U.cls[u] == 0 && project_class && project_title(p.title)) {
      U.cls[u] = kProject;
    }
  }
  sort_cal(U.cal);
  return U;
}

// Builds the final order from cluster assignments (SPEC assembly).
OrderResult assemble(const Units& U, const std::vector<uint32_t>& normal_units,
                     const std::vector<int32_t>& cl, const std::vector<uint32_t>& axis,
                     size_t n_kal, size_t n_split, const std::vector<uint8_t>& excluded,
                     size_t npages) {
  OrderResult r;
  // Normal articles: clusters in axis order, units descending inside
  // (counting sort of the units by cluster).
  size_t K = axis.size(), nu = normal_units.size();
  std::vector<uint32_t> start(K + 1, 0), mem(nu);
  for (size_t i = 0; i < nu; ++i) ++start[cl[i] + 1];
  for (size_t c = 1; c <= K; ++c) start[c] += start[c - 1];
  {
    std::vector<uint32_t> fill(start.begin(), start.end() - 1);
    for (size_t i = 0; i < nu; ++i) mem[fill[cl[i]]++] = normal_units[i];
  }
  std::vector<uint32_t> normal;
  normal.reserve(nu);
  for (uint32_t c : axis)
    if (g_knobs.inner_asc)
      for (size_t k = start[c]; k < start[c + 1]; ++k) normal.push_back(mem[k]);
    else
      for (size_t k = start[c + 1]; k-- > start[c];) normal.push_back(mem[k]);
  // Units of class c, descending, as page indices (not excluded).
  std::vector<uint32_t> list;
  list.reserve(U.cls.size());
  auto add_class = [&](int c) {
    size_t from = list.size();
    for (size_t u = U.cls.size(); u-- > 0;)
      if (U.cls[u] == c && !excluded[u]) list.push_back(U.unit_page[u]);
    if ((c == kCensus || c == kImage) && U.pages && list.size() - from > 1) {
      // w202: group census pages by state suffix (-12,869 B on all 36,526 enwik9 census
      // pages) and image pages by lowercase file extension (-581 B on all 13,908 enwik9
      // image pages), preserving descending unit/page-id order within each group.
      // Flat StrIdx + qsort avoids instantiating std::sort on pair<string, uint32_t> (~1 KB packed A).
      size_t m = list.size() - from;
      std::vector<StrIdx> v(m);
      for (size_t i = 0; i < m; ++i) {
        const std::string& t = (*U.pages)[list[from + i]].title;
        const char* s;
        if (c == kCensus) {
          size_t k = t.rfind(", ");
          s = k == std::string::npos ? "~" : t.c_str() + k + 2;
        } else {
          size_t d = t.rfind('.');
          s = d == std::string::npos ? "" : t.c_str() + d + 1;
        }
        v[i] = {s, (uint32_t)i};
      }
      qsort(v.data(), m, sizeof(StrIdx), c == kCensus ? cmp_str_idx : cmp_stri_idx);
      std::vector<uint32_t> old(list.begin() + (long)from, list.end());
      for (size_t i = 0; i < m; ++i) list[from + i] = old[v[i].idx];
    }
    if ((g_knobs.tsort >> c & 1) && U.pages) {
      // By title (census: state, then name part), ties by descending unit.
      auto key = [&](uint32_t pg) {
        const std::string& t = (*U.pages)[pg].title;
        size_t k = c == kCensus ? t.rfind(", ") : std::string::npos;
        return k == std::string::npos ? t : t.substr(k + 2) + '\x01' + t.substr(0, k);
      };
      std::vector<std::pair<std::string, uint32_t>> v;
      for (size_t i = from; i < list.size(); ++i) v.push_back({key(list[i]), (uint32_t)(i - from)});
      std::sort(v.begin(), v.end());
      std::vector<uint32_t> old(list.begin() + (long)from, list.end());
      for (size_t i = 0; i < v.size(); ++i) list[from + i] = old[v[i].second];
    }
  };
  size_t nn = normal.size();
  if (n_split == 0 || n_split >= nn) n_split = nn;
  if (n_kal > nn) n_kal = nn;
  ClassBounds& b = r.bounds;  // relative to list, shifted by R below
  for (size_t i = 0; i <= nn; ++i) {
    if (i == n_kal) {
      b.calendar = list.size();
      for (auto& k : U.cal)
        if (!excluded[k.u] && U.cls[k.u] == kCalendar) list.push_back(U.unit_page[k.u]);
    }
    if (i == n_split) {
      b.census = list.size(); add_class(kCensus);
      b.image = list.size(); add_class(kImage);
      b.project = list.size();
    }
    if (i < nn) list.push_back(U.unit_page[normal[i]]);
  }
  b.disambig = list.size(); add_class(kDisambig);
  b.geo = list.size(); add_class(kGeoDisambig);
  b.name = list.size(); add_class(kNameDisambig);
  // The redirect block: every page not listed, in original order.
  std::vector<uint8_t> used(npages, 0);
  for (uint32_t p : list) used[p] = 1;
  for (uint32_t i = 0; i < npages; ++i) if (!used[i]) r.order.push_back(i);
  if (g_knobs.redir && U.pages) {
    // Redirect block by target (lower-cased link target of the redirect
    // mark), then title; or by title. Ties by page id.
    auto key = [&](uint32_t pg) {
      const Page& p = (*U.pages)[pg];
      std::string k;
      if (g_knobs.redir == 1) {
        size_t a = p.text.find("[[");
        size_t b = a == std::string::npos ? a : p.text.find_first_of("]|#\n", a + 2);
        if (b != std::string::npos)
          for (size_t i = a + 2; i < b; ++i) k += (char)tolower((unsigned char)p.text[i]);
        k += '\x01';
      }
      return k + p.title;
    };
    std::vector<std::pair<std::string, uint32_t>> v;
    for (uint32_t pg : r.order) v.push_back({key(pg), pg});
    std::sort(v.begin(), v.end());
    for (size_t i = 0; i < v.size(); ++i) r.order[i] = v[i].second;
  }
  size_t R = r.redirect_block = r.order.size();
  for (uint32_t p : list) r.order.push_back(p);
  size_t* f[7] = {&b.calendar, &b.census, &b.image, &b.project, &b.disambig, &b.geo, &b.name};
  for (size_t* x : f) *x += R;
  b.normal = R;
  b.end = r.order.size();
  r.clusters = axis.size();
  return r;
}


Search search_order(Voter& V, const std::vector<uint8_t>& is_project, int64_t thr, bool verbose) {
  Search S;
  size_t n = V.units();
  // Affinity graph: (c, o) -> edge index into w; per cluster a list of its
  // edges (head[c], then enext[] of the edges), the far end in eto[].
  U64Tab aff;
  std::vector<int64_t> w;
  std::vector<int32_t> head, enext, eto;
  auto add_aff = [&](int32_t a, int32_t b, int64_t s) {
    bool added;
    uint32_t& ix = aff.at((uint64_t)(uint32_t)a << 32 | (uint32_t)b, (uint32_t)w.size(), &added);
    if (added) {
      w.push_back(0);
      eto.push_back(b);
      enext.push_back(head[a]);
      head[a] = (int32_t)ix;
    }
    w[ix] += s;
  };
  for (size_t t = 0; t < n; ++t) {
    int32_t c;
    if (is_project[t]) {
      if (S.project_cluster < 0) { S.project_cluster = V.new_cluster(); head.push_back(-1); }
      c = S.project_cluster;
    } else {
      V.vote(t);
      c = -1;
      for (auto& r : V.ranking)
        if (r.c != S.project_cluster) { c = r.c; break; }
      if (c < 0 || V.raw_best < thr) {
        c = V.new_cluster();
        head.push_back(-1);
      }
      // Affinity of the chosen cluster to the others this unit voted for.
      for (size_t k = 0; k < V.ranking.size() && k < 16; ++k) {
        int32_t o = V.ranking[k].c;
        if (o == c || o == S.project_cluster) continue;
        add_aff(c, o, V.ranking[k].s);
        add_aff(o, c, V.ranking[k].s);
      }
    }
    V.assign(t, c);
  }
  // Greedy chain over the affinity graph.
  size_t K = V.clusters();
  std::vector<uint8_t> vis(K, 0);
  if (S.project_cluster >= 0) vis[S.project_cluster] = true;
  size_t next_unvisited = 0;
  int32_t cur = -1;
  for (;;) {
    int32_t nx = -1;
    if (cur >= 0) {
      int64_t best = 0;
      for (int32_t e = head[cur]; e >= 0; e = enext[e]) {
        int32_t o = eto[e];
        int64_t wo = w[e];
        if (!vis[o] && (wo > best || (wo == best && o < nx))) {
          best = wo;
          nx = o;
        }
      }
    }
    if (g_knobs.axis_seq) nx = -1;
    if (nx < 0) {
      while (next_unvisited < K && vis[next_unvisited]) ++next_unvisited;
      if (next_unvisited == K) break;
      nx = (int32_t)next_unvisited;
    }
    vis[nx] = true;
    S.axis.push_back((uint32_t)nx);
    cur = nx;
  }
  size_t normal_count = 0;
  for (size_t t = 0; t < n; ++t) if (!is_project[t]) ++normal_count;
  S.n_split = normal_count;  // project cluster stands behind it
  if (S.project_cluster >= 0) S.axis.push_back((uint32_t)S.project_cluster);
  S.cl = V.cl;
  (void)verbose;
  return S;
}


void prepare(const std::vector<Page>& pages, bool project_class, Prepared& P) {
  P.U = classify(pages, project_class);
  P.fh.clear();
  P.fo.assign(1, 0);
  for (uint32_t u = 0; u < P.U.cls.size(); ++u) {
    int c = P.U.cls[u];
    if (c == 0 || c == kProject) {
      P.normal_units.push_back(u);
      P.is_project.push_back(c == kProject);
      features(pages[P.U.unit_page[u]], P.fh);
      P.fo.push_back((uint32_t)P.fh.size());
    }
  }
  P.V.build(P.fh, P.fo);
}

namespace {

struct CEdge { int32_t u, v; double w; };
struct CAdj { int32_t to; double w; };
struct IdKey { uint64_t id; int32_t c; };

int cmp_i32(const void* a, const void* b) {
  int32_t x = *(const int32_t*)a, y = *(const int32_t*)b;
  return (x > y) - (x < y);
}
int cmp_adj_w_desc(const void* a, const void* b) {
  const CAdj *x = (const CAdj*)a, *y = (const CAdj*)b;
  if (x->w != y->w) return x->w > y->w ? -1 : 1;
  return (x->to > y->to) - (x->to < y->to);
}
int cmp_adj_to(const void* a, const void* b) {
  int32_t x = ((const CAdj*)a)->to, y = ((const CAdj*)b)->to;
  return (x > y) - (x < y);
}
int cmp_edge_uv(const void* a, const void* b) {
  const CEdge *x = (const CEdge*)a, *y = (const CEdge*)b;
  if (x->u != y->u) return x->u < y->u ? -1 : 1;
  if (x->v != y->v) return x->v < y->v ? -1 : 1;
  return x->w > y->w ? -1 : (x->w < y->w ? 1 : 0);
}
int cmp_edge_w_desc(const void* a, const void* b) {
  const CEdge *x = (const CEdge*)a, *y = (const CEdge*)b;
  if (x->w != y->w) return x->w > y->w ? -1 : 1;
  if (x->u != y->u) return x->u < y->u ? -1 : 1;
  return (x->v > y->v) - (x->v < y->v);
}
int cmp_id_desc(const void* a, const void* b) {
  const IdKey *x = (const IdKey*)a, *y = (const IdKey*)b;
  if (x->id != y->id) return x->id > y->id ? -1 : 1;
  return (x->c > y->c) - (x->c < y->c);
}
void rev_i32(int32_t* p, size_t n) {
  for (size_t i = 0; i < n / 2; ++i) {
    int32_t t = p[i];
    p[i] = p[n - 1 - i];
    p[n - 1 - i] = t;
  }
}
uint64_t abs_u64(uint64_t a, uint64_t b) { return a > b ? a - b : b - a; }

// w103: Rebuilds the between-cluster chain S.axis using a finalized broad-DF
// cluster-IDF similarity graph over core clusters (size >= 4) via Multi-Fragment
// path merging + 3-hop window 2-opt (soft page-ID penalty 0.003), attaching
// satellite clusters (size < 4) above cosine 0.07 directly behind their best
// core cluster and keeping weak orphans in descending median page-ID order.
// Flat CSR arrays + qsort/sort_u64 for minimal comp9 code size. Compressor-only.
void chain_core_sat(const Prepared& P, const std::vector<Page>& pages, Search& S) {
  constexpr double kAttTau = 0.07;
  constexpr double kIdPen = 0.003;

  const size_t K_all = P.V.clusters();
  std::vector<int32_t> cl_map(K_all, -1), cl_unmap;
  cl_unmap.reserve(K_all);
  for (size_t c = 0; c < K_all; ++c) {
    if ((int32_t)c == S.project_cluster) continue;
    cl_map[c] = (int32_t)cl_unmap.size();
    cl_unmap.push_back((int32_t)c);
  }
  const size_t K = cl_unmap.size();
  if (K < 8) return;

  const size_t n = P.normal_units.size();
  std::vector<int32_t> unit_cl(n, -1);
  std::vector<uint32_t> id_off(K + 1, 0);
  std::vector<uint64_t> min_id(K, UINT64_MAX), max_id(K, 0), med_id(K, 0);
  for (size_t i = 0; i < n; ++i) {
    int32_t c = cl_map[S.cl[i]];
    unit_cl[i] = c;
    if (c < 0) continue;
    id_off[c + 1]++;
    uint64_t pid = pages[P.U.unit_page[P.normal_units[i]]].id;
    if (pid < min_id[c]) min_id[c] = pid;
    if (pid > max_id[c]) max_id[c] = pid;
  }
  for (size_t c = 1; c <= K; ++c) id_off[c] += id_off[c - 1];
  {
    std::vector<uint64_t> ids(id_off[K]);
    std::vector<uint32_t> fill(id_off.begin(), id_off.end() - 1);
    for (size_t i = 0; i < n; ++i)
      if (unit_cl[i] >= 0) ids[fill[unit_cl[i]]++] = pages[P.U.unit_page[P.normal_units[i]]].id;
    for (size_t c = 0; c < K; ++c) {
      uint32_t a = id_off[c], m = id_off[c + 1] - a;
      if (m) {
        sort_u64(ids.data() + a, m);
        med_id[c] = ids[a + m / 2];
      }
    }
  }

  std::vector<int32_t> core_idx(K, -1), core_nodes;
  for (size_t c = 0; c < K; ++c) {
    if (id_off[c + 1] - id_off[c] >= 4) {
      core_idx[c] = (int32_t)core_nodes.size();
      core_nodes.push_back((int32_t)c);
    }
  }
  const size_t nc = core_nodes.size();
  if (nc == 0) return;

  // Map raw feature hashes with df >= 2 (not capped at Voter's dfmax=175).
  std::vector<uint64_t> all(P.fh);
  sort_u64(all.data(), all.size());
  U64Tab fid_tab;
  uint32_t nf = 0;
  for (size_t i = 0; i < all.size();) {
    size_t j = i;
    while (j < all.size() && all[j] == all[i]) ++j;
    if (j - i >= 2) fid_tab.at(all[i], nf++);
    i = j;
  }
  std::vector<uint64_t>().swap(all);

  std::vector<uint32_t> fcnt(nf + 1, 0);
  for (size_t u = 0; u < n; ++u) {
    if (unit_cl[u] < 0) continue;
    for (size_t k = P.fo[u]; k < P.fo[u + 1]; ++k) {
      const uint32_t* it = fid_tab.get(P.fh[k]);
      if (it) fcnt[*it + 1]++;
    }
  }
  for (uint32_t f = 1; f <= nf; ++f) fcnt[f] += fcnt[f - 1];
  std::vector<int32_t> f_post(fcnt[nf]);
  {
    std::vector<uint32_t> fill(fcnt.begin(), fcnt.end() - 1);
    for (size_t u = 0; u < n; ++u) {
      int32_t c = unit_cl[u];
      if (c < 0) continue;
      for (size_t k = P.fo[u]; k < P.fo[u + 1]; ++k) {
        const uint32_t* it = fid_tab.get(P.fh[k]);
        if (it) f_post[fill[*it]++] = c;
      }
    }
  }

  // Two-pass flat CSR build of core-only inverted index and cluster feature vectors.
  const size_t cdf_max = (K / 3 > 500) ? 500 : (K / 3 < 100 ? 100 : K / 3);
  std::vector<uint32_t> cp_off(nf + 1, 0), cf_off(nc + 1, 0), sf_off(K + 1, 0);
  std::vector<double> f_cidf(nf, 0.0);
  std::vector<uint8_t> f_multi_core(nf, 0);

  for (uint32_t f = 0; f < nf; ++f) {
    uint32_t a = fcnt[f], b = fcnt[f + 1];
    if (b - a < 2) continue;
    qsort(f_post.data() + a, b - a, sizeof(int32_t), cmp_i32);
    size_t ncl = 0, n_core = 0;
    for (uint32_t i = a; i < b;) {
      uint32_t j = i;
      while (j < b && f_post[j] == f_post[i]) ++j;
      ncl++;
      if (core_idx[f_post[i]] >= 0) n_core++;
      i = j;
    }
    if (ncl < 2 || ncl > cdf_max || n_core == 0) continue;
    double cidf = std::log((double)K / (double)ncl);
    if (cidf <= 0.0) continue;
    f_cidf[f] = cidf;
    f_multi_core[f] = (n_core >= 2);
    for (uint32_t i = a; i < b;) {
      uint32_t j = i;
      while (j < b && f_post[j] == f_post[i]) ++j;
      int32_t c = f_post[i], ci = core_idx[c];
      if (ci >= 0) {
        cp_off[f + 1]++;
        if (n_core >= 2) cf_off[ci + 1]++;
      } else {
        sf_off[c + 1]++;
      }
      i = j;
    }
  }
  for (uint32_t f = 1; f <= nf; ++f) cp_off[f] += cp_off[f - 1];
  for (size_t i = 1; i <= nc; ++i) cf_off[i] += cf_off[i - 1];
  for (size_t c = 1; c <= K; ++c) sf_off[c] += sf_off[c - 1];

  std::vector<int32_t> cp_ci(cp_off[nf]);
  std::vector<float> cp_val(cp_off[nf]);
  std::vector<uint32_t> cf_f(cf_off[nc]), sf_f(sf_off[K]);
  std::vector<float> cf_val(cf_off[nc]), sf_val(sf_off[K]);
  std::vector<double> core_norm2(nc, 0.0), sat_norm2(K, 0.0);
  {
    std::vector<uint32_t> cp_fill(cp_off.begin(), cp_off.end() - 1);
    std::vector<uint32_t> cf_fill(cf_off.begin(), cf_off.end() - 1);
    std::vector<uint32_t> sf_fill(sf_off.begin(), sf_off.end() - 1);
    for (uint32_t f = 0; f < nf; ++f) {
      if (f_cidf[f] <= 0.0) continue;
      double cidf = f_cidf[f];
      uint32_t a = fcnt[f], b = fcnt[f + 1];
      for (uint32_t i = a; i < b;) {
        uint32_t j = i;
        while (j < b && f_post[j] == f_post[i]) ++j;
        int32_t c = f_post[i], ci = core_idx[c];
        double val = std::log(1.0 + (double)(j - i)) * cidf;
        float fv = (float)val;
        if (ci >= 0) {
          core_norm2[ci] += val * val;
          uint32_t p = cp_fill[f]++;
          cp_ci[p] = ci;
          cp_val[p] = fv;
          if (f_multi_core[f]) {
            uint32_t q = cf_fill[ci]++;
            cf_f[q] = f;
            cf_val[q] = fv;
          }
        } else {
          sat_norm2[c] += val * val;
          uint32_t q = sf_fill[c]++;
          sf_f[q] = f;
          sf_val[q] = fv;
        }
        i = j;
      }
    }
  }
  std::vector<int32_t>().swap(f_post);
  std::vector<uint32_t>().swap(fcnt);
  std::vector<double>().swap(f_cidf);
  std::vector<uint8_t>().swap(f_multi_core);

  std::vector<double> inv_cn(nc, 0.0);
  for (size_t i = 0; i < nc; ++i)
    inv_cn[i] = core_norm2[i] > 0.0 ? 1.0 / std::sqrt(core_norm2[i]) : 0.0;

  // 1. Core-to-core sparse cosine graph (top-64 per core, flat CSR adjacency).
  std::vector<CEdge> edges;
  std::vector<double> dot(nc, 0.0);
  std::vector<int32_t> touched;
  std::vector<CAdj> top;
  for (size_t a = 0; a < nc; ++a) {
    touched.clear();
    for (uint32_t k = cf_off[a]; k < cf_off[a + 1]; ++k) {
      uint32_t f = cf_f[k];
      double va = cf_val[k];
      for (uint32_t q = cp_off[f]; q < cp_off[f + 1]; ++q) {
        int32_t b = cp_ci[q];
        if (b == (int32_t)a) continue;
        if (dot[b] == 0.0) touched.push_back(b);
        dot[b] += va * (double)cp_val[q];
      }
    }
    top.clear();
    for (int32_t b : touched) {
      double s = dot[b] * inv_cn[a] * inv_cn[b];
      dot[b] = 0.0;
      if (s > 1e-6) top.push_back({b, s});
    }
    if (top.size() > 1) qsort(top.data(), top.size(), sizeof(CAdj), cmp_adj_w_desc);
    if (top.size() > 64) top.resize(64);
    for (const auto& kv : top) {
      int32_t u = (int32_t)a < kv.to ? (int32_t)a : kv.to;
      int32_t v = (int32_t)a < kv.to ? kv.to : (int32_t)a;
      edges.push_back({u, v, kv.w});
    }
  }
  if (edges.size() > 1) qsort(edges.data(), edges.size(), sizeof(CEdge), cmp_edge_uv);
  {
    size_t m = 0;
    for (size_t i = 0; i < edges.size(); ++i)
      if (!m || edges[m - 1].u != edges[i].u || edges[m - 1].v != edges[i].v) edges[m++] = edges[i];
    edges.resize(m);
  }
  std::vector<uint32_t> adj_off(nc + 1, 0);
  for (const auto& e : edges) {
    adj_off[e.u + 1]++;
    adj_off[e.v + 1]++;
  }
  for (size_t i = 1; i <= nc; ++i) adj_off[i] += adj_off[i - 1];
  std::vector<CAdj> adj_buf(adj_off[nc]);
  {
    std::vector<uint32_t> fill(adj_off.begin(), adj_off.end() - 1);
    for (const auto& e : edges) {
      adj_buf[fill[e.u]++] = {e.v, e.w};
      adj_buf[fill[e.v]++] = {e.u, e.w};
    }
  }
  for (size_t c = 0; c < nc; ++c) {
    uint32_t a = adj_off[c], m = adj_off[c + 1] - a;
    if (m > 1) qsort(adj_buf.data() + a, m, sizeof(CAdj), cmp_adj_to);
  }

  auto csim = [&](int32_t a, int32_t b) -> double {
    if (a == b || a < 0 || b < 0) return 0.0;
    uint32_t lo = adj_off[a], hi = adj_off[a + 1];
    while (lo < hi) {
      uint32_t m = (lo + hi) >> 1;
      if (adj_buf[m].to < b) lo = m + 1;
      else hi = m;
    }
    return (lo < adj_off[a + 1] && adj_buf[lo].to == b) ? adj_buf[lo].w : 0.0;
  };

  // 2. Multi-Fragment path merging over core clusters (with soft page-ID penalty).
  std::vector<uint64_t> cmax(nc), cmin(nc);
  for (size_t i = 0; i < nc; ++i) {
    cmax[i] = max_id[core_nodes[i]];
    cmin[i] = min_id[core_nodes[i]];
  }
  for (auto& e : edges) {
    uint64_t d1 = abs_u64(cmin[e.u], cmax[e.v]), d2 = abs_u64(cmin[e.v], cmax[e.u]);
    e.w -= kIdPen * std::log2(1.0 + (double)(d1 < d2 ? d1 : d2));
  }
  if (edges.size() > 1) qsort(edges.data(), edges.size(), sizeof(CEdge), cmp_edge_w_desc);
  std::vector<int32_t> nb0(nc, -1), nb1(nc, -1), comp_end(nc);
  for (size_t i = 0; i < nc; ++i) comp_end[i] = (int32_t)i;
  for (const auto& e : edges) {
    if (e.w <= 0.0) break;
    int32_t u = e.u, v = e.v;
    if ((nb0[u] >= 0 && nb1[u] >= 0) || (nb0[v] >= 0 && nb1[v] >= 0) || comp_end[u] == v) continue;
    int32_t eu = comp_end[u], ev = comp_end[v];
    if (nb0[u] < 0) nb0[u] = v; else nb1[u] = v;
    if (nb0[v] < 0) nb0[v] = u; else nb1[v] = u;
    comp_end[eu] = ev;
    comp_end[ev] = eu;
  }
  std::vector<uint8_t> vis(nc, 0);
  std::vector<uint32_t> f_off(1, 0);
  std::vector<int32_t> f_buf;
  f_buf.reserve(nc);
  for (size_t i = 0; i < nc; ++i) {
    if (vis[i] || (nb0[i] >= 0 && nb1[i] >= 0)) continue;
    int32_t prev = -1, cur = (int32_t)i;
    while (cur >= 0) {
      vis[cur] = 1;
      f_buf.push_back(cur);
      int32_t nx = (nb0[cur] != prev) ? nb0[cur] : nb1[cur];
      prev = cur;
      cur = nx;
    }
    f_off.push_back((uint32_t)f_buf.size());
  }
  const size_t nfrags = f_off.size() - 1;
  std::vector<int32_t> co;
  co.reserve(nc);
  if (nfrags > 0) {
    std::vector<uint8_t> used(nfrags, 0);
    used[0] = 1;
    for (uint32_t k = f_off[0]; k < f_off[1]; ++k) co.push_back(f_buf[k]);
    for (size_t step = 1; step < nfrags; ++step) {
      int32_t tail = co.back();
      size_t best_f = 0;
      bool best_rev = false;
      double best_s = -1e18;
      for (size_t i = 0; i < nfrags; ++i) {
        if (used[i]) continue;
        for (int rev = 0; rev < 2; ++rev) {
          int32_t hd = rev ? f_buf[f_off[i + 1] - 1] : f_buf[f_off[i]];
          double s = csim(tail, hd) - kIdPen * std::log2(1.0 + (double)abs_u64(cmin[tail], cmax[hd]));
          if (s > best_s) {
            best_s = s;
            best_f = i;
            best_rev = (rev == 1);
          }
        }
      }
      used[best_f] = 1;
      if (best_rev)
        for (uint32_t k = f_off[best_f + 1]; k-- > f_off[best_f];) co.push_back(f_buf[k]);
      else
        for (uint32_t k = f_off[best_f]; k < f_off[best_f + 1]; ++k) co.push_back(f_buf[k]);
    }
  }

  // 3. 3-hop window 2-opt over core chain.
  if (co.size() >= 4) {
    auto cut = [&](size_t pos) -> double {
      double s = 0.0;
      for (int h = 1; h <= 3; ++h)
        for (int off = 0; off < h; ++off) {
          int64_t l = (int64_t)pos - off, r = l + h;
          if (l >= 0 && r < (int64_t)nc) {
            double e = csim(co[l], co[r]);
            if (h == 2) e *= 0.5;
            else if (h == 3) e *= 0.25;
            else e -= kIdPen * std::log2(1.0 + (double)abs_u64(cmin[co[l]], cmax[co[r]]));
            s += e;
          }
        }
      return s;
    };
    std::vector<size_t> pos_of(nc);
    for (int pass = 0; pass < 8; ++pass) {
      for (size_t i = 0; i < nc; ++i) pos_of[co[i]] = i;
      int moves = 0;
      for (size_t i = 0; i + 1 < nc; ++i) {
        int32_t a = co[i];
        for (uint32_t q = adj_off[a]; q < adj_off[a + 1]; ++q) {
          size_t j = pos_of[adj_buf[q].to];
          if (j <= i + 1) continue;
          double before = cut(i) + (j + 1 < nc ? cut(j) : 0.0);
          rev_i32(co.data() + i + 1, j - i);
          double after = cut(i) + (j + 1 < nc ? cut(j) : 0.0);
          if (after > before + 1e-9) {
            for (size_t k = i + 1; k <= j; ++k) pos_of[co[k]] = k;
            moves++;
            break;
          } else {
            rev_i32(co.data() + i + 1, j - i);
          }
        }
      }
      if (moves == 0) break;
    }
  }

  // Orient core chain so older (lower median ID) hubs precede newer clusters (LinkContext).
  if (co.size() >= 2) {
    double sf = 0.0, sl = 0.0;
    size_t half = co.size() / 2;
    for (size_t i = 0; i < half; ++i) sf += (double)med_id[core_nodes[co[i]]];
    for (size_t i = half; i < co.size(); ++i) sl += (double)med_id[core_nodes[co[i]]];
    if (sf > sl) rev_i32(co.data(), co.size());
  }

  // 4. Attach satellites (size < 4) above kAttTau behind their best core cluster.
  std::vector<int32_t> sat_core(K, -1);
  std::vector<uint32_t> att_off(K + 1, 0);
  std::vector<IdKey> orphans;
  for (size_t c = 0; c < K; ++c) {
    if (core_idx[c] >= 0) continue;
    int32_t best_ci = -1;
    double best_s = kAttTau;
    if (sat_norm2[c] > 0.0) {
      double inv_sn = 1.0 / std::sqrt(sat_norm2[c]);
      touched.clear();
      for (uint32_t k = sf_off[c]; k < sf_off[c + 1]; ++k) {
        uint32_t f = sf_f[k];
        double vs = sf_val[k];
        for (uint32_t q = cp_off[f]; q < cp_off[f + 1]; ++q) {
          int32_t ci = cp_ci[q];
          if (dot[ci] == 0.0) touched.push_back(ci);
          dot[ci] += vs * (double)cp_val[q];
        }
      }
      for (int32_t ci : touched) {
        double s = dot[ci] * inv_sn * inv_cn[ci];
        dot[ci] = 0.0;
        if (s > best_s || (s == best_s && best_ci >= 0 && ci < best_ci)) {
          best_s = s;
          best_ci = ci;
        }
      }
    }
    if (best_ci >= 0) {
      int32_t cc = core_nodes[best_ci];
      sat_core[c] = cc;
      att_off[cc + 1]++;
    } else {
      orphans.push_back({med_id[c], (int32_t)c});
    }
  }
  for (size_t c = 1; c <= K; ++c) att_off[c] += att_off[c - 1];
  std::vector<IdKey> att_buf(att_off[K]);
  {
    std::vector<uint32_t> fill(att_off.begin(), att_off.end() - 1);
    for (size_t c = 0; c < K; ++c)
      if (sat_core[c] >= 0) att_buf[fill[sat_core[c]]++] = {med_id[c], (int32_t)c};
  }

  S.axis.clear();
  S.axis.reserve(K_all);
  for (int32_t ci : co) {
    int32_t c = core_nodes[ci];
    S.axis.push_back((uint32_t)cl_unmap[c]);
    uint32_t a = att_off[c], m = att_off[c + 1] - a;
    if (m > 1) qsort(att_buf.data() + a, m, sizeof(IdKey), cmp_id_desc);
    for (uint32_t k = a; k < a + m; ++k) S.axis.push_back((uint32_t)cl_unmap[att_buf[k].c]);
  }
  if (orphans.size() > 1) qsort(orphans.data(), orphans.size(), sizeof(IdKey), cmp_id_desc);
  for (const auto& o : orphans) S.axis.push_back((uint32_t)cl_unmap[o.c]);
  if (S.project_cluster >= 0) S.axis.push_back((uint32_t)S.project_cluster);
}

}  // namespace

// w221: the pages inside each of the original's clusters in a similarity chain (work/w203
// cluster_lab "tsp_2opt_bnd", measured in work/w221: 30 MB shards of the original's order,
// transformer on).  The original keeps a cluster's pages in descending page id; here each
// cluster's pages are chained by cosine similarity of their order features (chain_features:
// ordx::features plus up to 3000 words of the whole body, w233; idf over the clustered pages, features in
// 2..20000 pages), the first page pulled towards the previous cluster and the last towards the
// next one (centroid similarity, weight 4): greedy nearest-neighbour start, then up to 8
// passes of 2-opt reversals and single-page moves on a score of the 1- to 8-step neighbours
// (weights kH below).  w233 tuned the body words, the horizon, its weights, the boundary weight
// and the df cap on zstd proxies over all of N and confirmed them transformer on (work/w233).
// blk[0..n): page indices in the original's order; sizes: run lengths of its clusters in blk.
// Compressor only: the decoder reads the order from part A.  Deterministic on one machine
// (floating point: the archive may differ between platforms, never its decoding).
// w233: the chain's features = ordx::features plus the first 3000 words (>= 5 letters, at most 63
// kept, lower case, as 'w' features) of the whole body; f[base..] sorted and unique.
#ifndef W357_LOO_DIST
#define W357_LOO_DIST 1
#endif

#ifndef W362_GLOBAL_KNN
#define W362_GLOBAL_KNN 1
#endif

#if W357_LOO_DIST
#if W362_GLOBAL_KNN
// w362: Global article ordering Round 2 beyond w357 (loo1_dist):
//  1. Extended binary-IDF features (df in 2..20000): w357 features + lead-600B words (kind 5,
//     weight 0.8) + 3-letter words & 4-digit years (kind 6, weight 1.0), plus direct in-N links.
//  2. 2-pass distance-penalized exact algebraic LOO spherical cosine rescue with argmax(gain-req)
//     (thr = 0.015 / 0.025 + 0.004 * log2(1 + |dc|), max cluster size 250).
//  3. Wide-horizon H=24 (kH[1..8] + 0.09*0.88^(h-8)) fast intra-cluster chaining (precomputed
//     cut_cache + O(M*H) difference-array stretch table).
//  4. 2 alternating rounds of Global Sparse k-NN H=24 page relocation (top-48 rare features
//     df<=400 + direct wikilinks -> top-16 global candidates, exact H=24 seam gain minus distance
//     penalty) + overlapping H=24 seam polish (win=224, stride=112, ctx=+-24). Compressor only.
static inline uint64_t fnv_fold(uint8_t kind, std::string_view s) {
  uint64_t h = 0xcbf29ce484222325ULL ^ ((uint64_t)kind * 0x9e3779b97f4a7c15ULL);
  for (unsigned char c : s) {
    if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + 32);
    else if (c == '_') c = ' ';
    h ^= c; h *= 0x100000001b3ULL;
  }
  h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
  return (h & ((1ULL << 61) - 1)) | ((uint64_t)kind << 61);
}
static void loo_features(const Page& p, uint32_t self_idx, const U64Tab& redir_idx,
                         const std::vector<uint64_t>& redir_tgt, const U64Tab& title_idx,
                         std::vector<uint64_t>& f, std::vector<uint32_t>& links) {
  const size_t base = f.size(), lbase = links.size();
  // 1: title tokens (>= 2 alnum) + title bigrams
  {
    std::string_view t = p.title;
    uint64_t prev = 0;
    for (size_t i = 0; i < t.size();) {
      if (!is_alnum(t[i])) { ++i; continue; }
      size_t j = i + 1;
      while (j < t.size() && is_alnum(t[j])) ++j;
      if (j - i >= 2) {
        uint64_t h = fnv_fold(1, t.substr(i, std::min<size_t>(j - i, 63)));
        f.push_back(h);
        if (prev) {
          uint64_t bh = (prev * 0x9e3779b97f4a7c15ULL) ^ h;
          f.push_back((bh & ((1ULL << 61) - 1)) | (1ULL << 61));
        }
        prev = h;
      }
      i = j;
    }
  }
  std::string_view txt = p.text;
  // 0: full-body words (>= 4 alpha, cap 6000), 5: lead-600B words, 6: 3-char alpha + 4-digit years (cap 1000)
  for (size_t i = 0, cnt = 0, scnt = 0; i < txt.size() && cnt < 6000;) {
    if (is_alpha(txt[i])) {
      size_t j = i + 1;
      while (j < txt.size() && is_alpha(txt[j])) ++j;
      const size_t len = j - i;
      if (len >= 4) {
        std::string_view tok = txt.substr(i, std::min<size_t>(len, 48));
        f.push_back(fnv_fold(0, tok));
        if (i < 600) f.push_back(fnv_fold(5, tok));
        ++cnt;
      } else if (len == 3 && scnt < 1000) {
        f.push_back(fnv_fold(6, txt.substr(i, 3)));
        ++scnt;
      }
      i = j;
    } else if (is_digit(txt[i])) {
      size_t j = i + 1;
      while (j < txt.size() && is_digit(txt[j])) ++j;
      if (j - i == 4 && scnt < 1000) {
        f.push_back(fnv_fold(6, txt.substr(i, 4)));
        ++scnt;
      }
      i = j;
    } else {
      ++i;
    }
  }
  // 2: categories (+ category tokens >= 3 alnum) and 4: redirect-resolved wikilinks (cap 800)
  for (size_t q = txt.find("[["), lcnt = 0; q != std::string_view::npos && lcnt < 800;) {
    size_t e = txt.find("]]", q + 2);
    if (e == std::string_view::npos) break;
    std::string_view inner = txt.substr(q + 2, std::min<size_t>(e - q - 2, 240));
    if (inner.size() > 9 && ((unsigned char)inner[0] | 32) == 'c' &&
        inner.compare(1, 8, "ategory:") == 0) {
      std::string_view cn = inner.substr(9);
      size_t cut = cn.find_first_of("|#\n");
      if (cut != std::string_view::npos) cn = cn.substr(0, cut);
      cn = strip(cn);
      if (!cn.empty()) {
        f.push_back(fnv_fold(2, cn));
        for (size_t a = 0; a < cn.size();) {
          if (!is_alnum(cn[a])) { ++a; continue; }
          size_t b = a + 1;
          while (b < cn.size() && is_alnum(cn[b])) ++b;
          if (b - a >= 3) f.push_back(fnv_fold(2, cn.substr(a, std::min<size_t>(b - a, 48))));
          a = b;
        }
      }
    } else {
      size_t cut = inner.find_first_of("|#\n");
      std::string_view tgt = strip(cut == std::string_view::npos ? inner : inner.substr(0, cut));
      if (!tgt.empty() && tgt.size() <= 100 && tgt.find(':') == std::string_view::npos) {
        uint64_t lh = fnv_fold(4, tgt);
        if (const uint32_t* ri = redir_idx.get(lh)) lh = redir_tgt[*ri];
        f.push_back(lh);
        if (const uint32_t* ti = title_idx.get(lh))
          if (*ti != self_idx) links.push_back(*ti);
        ++lcnt;
      }
    }
    q = txt.find("[[", q + 2);
  }
  // 3: templates (cap 300)
  for (size_t q = txt.find("{{"), tcnt = 0; q != std::string_view::npos && tcnt < 300;
       q = txt.find("{{", q + 2)) {
    size_t b = q + 2;
    if (b >= txt.size() || !is_alpha(txt[b])) continue;
    size_t e = b;
    while (e < txt.size() && e - b < 64 && txt[e] != '}' && txt[e] != '|' && txt[e] != '\n' && txt[e] != '{')
      ++e;
    std::string_view tn = strip(txt.substr(b, e - b));
    if (!tn.empty()) { f.push_back(fnv_fold(3, tn)); ++tcnt; }
  }
  sort_u64(f.data() + base, f.size() - base);
  size_t m = base;
  for (size_t i = base; i < f.size(); ++i)
    if (m == base || f[m - 1] != f[i]) f[m++] = f[i];
  f.resize(m);
  if (links.size() > lbase + 1) {
    qsort(links.data() + lbase, links.size() - lbase, sizeof(uint32_t), cmp_i32);
    size_t lm = lbase;
    for (size_t i = lbase; i < links.size(); ++i)
      if (lm == lbase || links[lm - 1] != links[i]) links[lm++] = links[i];
    links.resize(lm);
  }
}

struct LooMove { float g; uint32_t u, dst; };
static int cmp_loo_move(const void* a, const void* b) {
  const LooMove *x = (const LooMove*)a, *y = (const LooMove*)b;
  if (x->g != y->g) return x->g > y->g ? -1 : 1;
  return (x->u > y->u) - (x->u < y->u);
}
struct KnnScore { float s; uint32_t id; };
static int cmp_knn_score(const void* a, const void* b) {
  const KnnScore *x = (const KnnScore*)a, *y = (const KnnScore*)b;
  if (x->s != y->s) return x->s > y->s ? -1 : 1;
  return (x->id > y->id) - (x->id < y->id);
}
struct KnnMove { float g; uint32_t u, src, dst; };
static int cmp_knn_move(const void* a, const void* b) {
  const KnnMove *x = (const KnnMove*)a, *y = (const KnnMove*)b;
  if (x->g != y->g) return x->g > y->g ? -1 : 1;
  return (x->u > y->u) - (x->u < y->u);
}

static void loo_rescue_pass(size_t N, size_t KC, size_t NF,
                            const std::vector<uint32_t>& uoff, const std::vector<uint32_t>& ufid,
                            const std::vector<float>& idf, const std::vector<float>& inv,
                            std::vector<uint32_t>& cl, std::vector<uint32_t>& sz,
                            float thr, float alpha) {
  std::vector<uint32_t> cs(KC + 1, 0);
  for (size_t c = 0; c < KC; ++c) cs[c + 1] = cs[c] + sz[c];
  std::vector<uint32_t> mem(N);
  {
    std::vector<uint32_t> fill(cs.begin(), cs.end() - 1);
    for (size_t u = 0; u < N; ++u) mem[fill[cl[u]]++] = (uint32_t)u;
  }
  std::vector<uint32_t> sc_off(KC + 1, 0), sc_f, coff(NF + 1, 0);
  std::vector<float> sc_v, cinv_sph(KC, 0.0f);
  std::vector<double> cnorm2(KC, 0.0);
  {
    std::vector<float> acc(NF, 0.0f);
    std::vector<uint32_t> touched;
    for (size_t c = 0; c < KC; ++c) {
      touched.clear();
      for (uint32_t idx = cs[c]; idx < cs[c + 1]; ++idx) {
        const uint32_t u = mem[idx];
        const float inu = inv[u];
        if (inu <= 0.0f) continue;
        for (uint32_t k = uoff[u]; k < uoff[u + 1]; ++k) {
          const uint32_t f = ufid[k];
          if (acc[f] == 0.0f) touched.push_back(f);
          acc[f] += idf[f] * inu;
        }
      }
      double n2 = 0.0;
      for (uint32_t f : touched) {
        const float v = acc[f];
        acc[f] = 0.0f;
        sc_f.push_back(f);
        sc_v.push_back(v);
        n2 += (double)v * v;
        ++coff[f + 1];
      }
      sc_off[c + 1] = (uint32_t)sc_f.size();
      cnorm2[c] = n2;
      cinv_sph[c] = n2 > 0.0 ? (float)(1.0 / std::sqrt(n2)) : 0.0f;
    }
  }
  for (size_t f = 1; f <= NF; ++f) coff[f] += coff[f - 1];
  std::vector<uint32_t> cpost_c(coff[NF]);
  std::vector<float> cpost_v(coff[NF]);
  {
    std::vector<uint32_t> fill(coff.begin(), coff.end() - 1);
    for (size_t c = 0; c < KC; ++c)
      for (uint32_t k = sc_off[c]; k < sc_off[c + 1]; ++k) {
        const uint32_t dst = fill[sc_f[k]]++;
        cpost_c[dst] = (uint32_t)c;
        cpost_v[dst] = sc_v[k];
      }
  }
  std::vector<uint32_t>().swap(sc_f);
  std::vector<float>().swap(sc_v);
  std::vector<uint32_t>().swap(sc_off);

  std::vector<LooMove> mvs;
  std::vector<float> dot(KC, 0.0f);
  std::vector<uint32_t> ctouched;
  for (size_t u = 0; u < N; ++u) {
    const uint32_t oc = cl[u];
    const float inu = inv[u];
    if (inu <= 0.0f) continue;
    ctouched.clear();
    for (uint32_t k = uoff[u]; k < uoff[u + 1]; ++k) {
      const uint32_t f = ufid[k];
      const float pv = idf[f] * inu;
      for (uint32_t p = coff[f]; p < coff[f + 1]; ++p) {
        const uint32_t c = cpost_c[p];
        if (dot[c] == 0.0f) ctouched.push_back(c);
        dot[c] += pv * cpost_v[p];
      }
    }
    const double d_oc = (double)dot[oc];
    const double n2_loo = cnorm2[oc] - 2.0 * d_oc + 1.0;
    const float cs_u = (sz[oc] > 1 && n2_loo > 1e-6) ? (float)((d_oc - 1.0) / std::sqrt(n2_loo)) : -1.0f;
    uint32_t bc = oc;
    float bnet = 0.0f;
    for (uint32_t c : ctouched) {
      if (c != oc && sz[c] > 0) {
        const float s = dot[c] * cinv_sph[c];
        const uint32_t dc = c > oc ? c - oc : oc - c;
        const float net = (s - cs_u) - (thr + alpha * std::log2(1.0f + (float)dc));
        if (net > bnet || (net == bnet && net > 0.0f && c < bc)) { bnet = net; bc = c; }
      }
      dot[c] = 0.0f;
    }
    if (bc != oc) mvs.push_back({bnet, (uint32_t)u, bc});
  }
  if (mvs.size() > 1) qsort(mvs.data(), mvs.size(), sizeof(LooMove), cmp_loo_move);
  for (const auto& mv : mvs) {
    const uint32_t src = cl[mv.u];
    if (sz[mv.dst] >= 250 || sz[src] <= 1) continue;
    cl[mv.u] = mv.dst;
    --sz[src];
    ++sz[mv.dst];
  }
}

static void build_window_sim(const uint32_t* idx, size_t m,
                             const std::vector<uint32_t>& uoff, const std::vector<uint32_t>& ufid,
                             const std::vector<float>& idf, const std::vector<float>& inv,
                             std::vector<std::pair<uint32_t, uint32_t>>& occ, std::vector<float>& sim) {
  sim.assign(m * m, 0.0f);
  occ.clear();
  for (size_t i = 0; i < m; ++i) {
    const uint32_t u = idx[i];
    for (uint32_t k = uoff[u]; k < uoff[u + 1]; ++k) occ.push_back({ufid[k], (uint32_t)i});
  }
  std::sort(occ.begin(), occ.end());
  for (size_t a = 0; a < occ.size();) {
    size_t b = a + 1;
    while (b < occ.size() && occ[b].first == occ[a].first) ++b;
    const float w2 = idf[occ[a].first] * idf[occ[a].first];
    for (size_t x = a; x < b; ++x) {
      const size_t ix = occ[x].second;
      float* row = sim.data() + ix * m;
      for (size_t y = x + 1; y < b; ++y) row[occ[y].second] += w2;
    }
    a = b;
  }
  for (size_t i = 0; i < m; ++i) {
    sim[i * m + i] = 0.0f;
    const float ini = inv[idx[i]];
    for (size_t j = i + 1; j < m; ++j) {
      const float v = sim[i * m + j] * ini * inv[idx[j]];
      sim[i * m + j] = sim[j * m + i] = v;
    }
  }
}

static constexpr int kOptH = 24;
static void init_kh24(float* kH) {
  static const float kH8[9] = {0.0f, 1.0f, 0.7f, 0.5f, 0.35f, 0.25f, 0.18f, 0.12f, 0.09f};
  for (int h = 0; h <= 8; ++h) kH[h] = kH8[h];
  float v = 0.09f;
  for (int h = 9; h <= kOptH; ++h) { v *= 0.88f; kH[h] = v; }
}

static void opt_h24_window(const std::vector<float>& sim, size_t M, size_t a0, size_t b0,
                           const float* bprev, const float* bnext, const float* kH,
                           std::vector<uint32_t>& p, std::vector<uint32_t>& q,
                           std::vector<float>& cut_cache, std::vector<float>& stretch,
                           int max_passes) {
  constexpr float kB = 4.0f;
  const float* sm = sim.data();
  auto cut_at = [&](size_t pos) {
    float s = 0.0f;
    for (int h = 1; h <= kOptH; ++h) {
      const float kh = kH[h];
      const int64_t l0 = std::max<int64_t>(0, (int64_t)pos - h + 1);
      const int64_t l1 = std::min<int64_t>((int64_t)pos, (int64_t)M - 1 - h);
      for (int64_t l = l0; l <= l1; ++l) s += kh * sm[p[(size_t)l] * M + p[(size_t)(l + h)]];
    }
    return s;
  };
  auto ends = [&](size_t lo, size_t hi) {
    if (!bprev) return 0.0f;
    return (lo == 0 ? kB * bprev[p[0]] : 0.0f) + (hi + 1 == M ? kB * bnext[p[M - 1]] : 0.0f);
  };
  auto rev_delta = [&](size_t i, size_t j) {
    if (j - i < (size_t)kOptH + 1) {
      const size_t lo = i >= (size_t)kOptH ? i - (size_t)kOptH : 0;
      const size_t hi = std::min(M - 1, j + (size_t)kOptH);
      auto win = [&]() {
        float w = ends(lo, hi);
        for (size_t k = lo; k <= hi; ++k) {
          const float* row = sm + p[k] * M;
          const size_t hmax = std::min<size_t>((size_t)kOptH, hi - k);
          for (size_t h = 1; h <= hmax; ++h) w += kH[h] * row[p[k + h]];
        }
        return w;
      };
      const float b0s = win();
      std::reverse(p.begin() + (long)i, p.begin() + (long)j + 1);
      const float a0s = win();
      std::reverse(p.begin() + (long)i, p.begin() + (long)j + 1);
      return a0s - b0s;
    }
    if (!bprev || (i > 0 && j + 1 < M)) {
      float bs = 0.0f;
      if (i > 0) {
        const float* rj = sm + p[j] * M;
        bs += rj[p[i - 1]] + (i > 1 ? rj[p[i - 2]] : 0.0f);
      }
      if (j + 1 < M) {
        const float* ri = sm + p[i] * M;
        bs += ri[p[j + 1]] + (j + 2 < M ? ri[p[j + 2]] : 0.0f);
      }
      if (bs < 0.02f) return -1.0f;
    }
    const float bef = (i > 0 ? cut_cache[i - 1] : 0.0f) + (j + 1 < M ? cut_cache[j] : 0.0f) + ends(i, j);
    std::reverse(p.begin() + (long)i, p.begin() + (long)j + 1);
    const float aft = (i > 0 ? cut_at(i - 1) : 0.0f) + (j + 1 < M ? cut_at(j) : 0.0f) + ends(i, j);
    std::reverse(p.begin() + (long)i, p.begin() + (long)j + 1);
    return aft - bef;
  };
  const bool do_ins = (b0 - a0 + 1) <= 300;
  cut_cache.resize(M);
  stretch.resize(M + 1);
  for (int pass = 0; pass < max_passes; ++pass) {
    bool improved = false;
    for (size_t pos = 0; pos + 1 < M; ++pos) cut_cache[pos] = cut_at(pos);
    for (size_t i = a0; i < b0; ++i)
      for (size_t j = i + 1; j <= b0; ++j)
        if (rev_delta(i, j) > 1e-5f) {
          std::reverse(p.begin() + (long)i, p.begin() + (long)j + 1);
          const size_t cl = i >= (size_t)kOptH ? i - (size_t)kOptH : 0;
          const size_t ch = std::min(M - 2, j + (size_t)kOptH);
          for (size_t pos = cl; pos <= ch; ++pos) cut_cache[pos] = cut_at(pos);
          improved = true;
        }
    if (do_ins) {
      for (size_t i = a0; i <= b0; ++i) {
        const uint32_t u = p[i];
        q = p;
        q.erase(q.begin() + (long)i);
        const size_t nq = q.size();
        std::fill(stretch.begin(), stretch.begin() + (long)(nq + 1), 0.0f);
        for (size_t l = 0; l < nq; ++l) {
          const float* row = sm + q[l] * M;
          const size_t dmax = std::min<size_t>((size_t)kOptH, nq - 1 - l);
          for (size_t d = 1; d <= dmax; ++d) {
            const float s = row[q[l + d]];
            if (s == 0.0f) continue;
            const float v = ((d < (size_t)kOptH ? kH[d + 1] : 0.0f) - kH[d]) * s;
            stretch[l + 1] += v;
            if (l + d + 1 <= nq) stretch[l + d + 1] -= v;
          }
        }
        for (size_t j = 1; j <= nq; ++j) stretch[j] += stretch[j - 1];
        const float* urow = sm + u * M;
        auto ins_g = [&](size_t j) {
          float g = stretch[j];
          if (bprev) {
            if (j == 0) { g += kB * bprev[u]; if (nq > 0) g -= kB * bprev[q[0]]; }
            if (j == nq) { g += kB * bnext[u]; if (nq > 0) g -= kB * bnext[q[nq - 1]]; }
          }
          const size_t hl = std::min<size_t>((size_t)kOptH, j);
          for (size_t h = 1; h <= hl; ++h) g += kH[h] * urow[q[j - h]];
          const size_t hr = std::min<size_t>((size_t)kOptH, nq - j);
          for (size_t h = 1; h <= hr; ++h) g += kH[h] * urow[q[j + h - 1]];
          return g;
        };
        size_t bj = i;
        float bg = ins_g(i);
        for (size_t j = a0; j <= b0; ++j) {
          if (j == i) continue;
          const float g = ins_g(j);
          if (g > bg + 1e-5f) { bg = g; bj = j; }
        }
        q.insert(q.begin() + (long)bj, u);
        p.swap(q);
        if (bj != i) improved = true;
      }
    }
    if (!improved) break;
  }
}

static void run_knn_passes(size_t N, size_t NF,
                           const std::vector<uint32_t>& uoff, const std::vector<uint32_t>& ufid,
                           const std::vector<float>& idf, const std::vector<float>& inv,
                           const std::vector<uint32_t>& cand_off, const std::vector<uint32_t>& cand_v,
                           const float* kH, std::vector<uint32_t>& ord,
                           int max_passes, float thr, float dist_alpha) {
  std::vector<uint32_t> pos(N), seen_gen(N, 0), seams, next_ord;
  std::vector<float> ubuf(NF, 0.0f), sim_cache(N, 0.0f), rem_nb(N), ins_nb(N + 1), cur_self(N);
  std::vector<KnnMove> moves;
  std::vector<uint8_t> locked(N + 1), removed(N);
  std::vector<uint32_t> ins_head(N + 1), ins_next, ins_val;
  uint32_t gen = 0;

  auto get_sim = [&](uint32_t w, float inu) {
    if (seen_gen[w] == gen) return sim_cache[w];
    float d = 0.0f;
    for (uint32_t k = uoff[w]; k < uoff[w + 1]; ++k) d += ubuf[ufid[k]];
    d *= inu * inv[w];
    seen_gen[w] = gen;
    sim_cache[w] = d;
    return d;
  };

  for (int pass = 0; pass < max_passes; ++pass) {
    for (size_t i = 0; i < N; ++i) pos[ord[i]] = (uint32_t)i;
    std::fill(rem_nb.begin(), rem_nb.end(), 0.0f);
    std::fill(ins_nb.begin(), ins_nb.end(), 0.0f);
    std::fill(cur_self.begin(), cur_self.end(), 0.0f);

    for (size_t i = 0; i < N; ++i) {
      const uint32_t u = ord[i];
      const float inu = inv[u];
      if (inu <= 0.0f) continue;
      for (uint32_t k = uoff[u]; k < uoff[u + 1]; ++k) {
        const uint32_t f = ufid[k];
        ubuf[f] = idf[f] * idf[f];
      }
      for (int d = 1; d <= kOptH + 1 && i + (size_t)d < N; ++d) {
        const uint32_t v = ord[i + (size_t)d];
        float s = 0.0f;
        for (uint32_t k = uoff[v]; k < uoff[v + 1]; ++k) s += ubuf[ufid[k]];
        s *= inu * inv[v];
        if (s == 0.0f) continue;
        if (d <= kOptH) {
          const float w = kH[d] * s;
          cur_self[i] += w;
          cur_self[i + (size_t)d] += w;
        }
        if (d >= 2) {
          const float dr = ((d - 1 <= kOptH ? kH[d - 1] : 0.0f) - (d <= kOptH ? kH[d] : 0.0f)) * s;
          for (size_t m = i + 1; m < i + (size_t)d; ++m) rem_nb[m] += dr;
        }
        if (d <= kOptH) {
          const float di = ((d + 1 <= kOptH ? kH[d + 1] : 0.0f) - kH[d]) * s;
          for (size_t j = i + 1; j <= i + (size_t)d; ++j) ins_nb[j] += di;
        }
      }
      for (uint32_t k = uoff[u]; k < uoff[u + 1]; ++k) ubuf[ufid[k]] = 0.0f;
    }

    moves.clear();
    for (size_t i = 0; i < N; ++i) {
      const uint32_t u = ord[i];
      const float inu = inv[u];
      if (inu <= 0.0f || cand_off[u] == cand_off[u + 1]) continue;
      if (++gen == 0) { std::fill(seen_gen.begin(), seen_gen.end(), 0); gen = 1; }
      for (uint32_t k = uoff[u]; k < uoff[u + 1]; ++k) {
        const uint32_t f = ufid[k];
        ubuf[f] = idf[f] * idf[f];
      }
      seams.clear();
      for (uint32_t k = cand_off[u]; k < cand_off[u + 1]; ++k) {
        const uint32_t v = cand_v[k], pv = pos[v];
        if ((size_t)pv + (size_t)kOptH + 2 >= i && i + (size_t)kOptH + 2 >= (size_t)pv) continue;
        if (get_sim(v, inu) < 0.035f) continue;
        seams.push_back(pv);
        seams.push_back(pv + 1);
      }
      if (!seams.empty()) {
        qsort(seams.data(), seams.size(), sizeof(uint32_t), cmp_i32);
        size_t sm = 0;
        for (size_t k = 0; k < seams.size(); ++k)
          if (!sm || seams[sm - 1] != seams[k]) seams[sm++] = seams[k];
        seams.resize(sm);
        const float rem_delta = rem_nb[i] - cur_self[i];
        float best_net = 0.0f;
        uint32_t best_seam = UINT32_MAX;
        for (uint32_t j : seams) {
          if ((size_t)j + (size_t)kOptH + 2 >= i && i + (size_t)kOptH + 2 >= (size_t)j) continue;
          float add_self = 0.0f;
          const size_t hl = std::min<size_t>((size_t)kOptH, (size_t)j);
          for (size_t h = 1; h <= hl; ++h) add_self += kH[h] * get_sim(ord[(size_t)j - h], inu);
          const size_t hr = std::min<size_t>((size_t)kOptH, N - (size_t)j);
          for (size_t h = 1; h <= hr; ++h) add_self += kH[h] * get_sim(ord[(size_t)j + h - 1], inu);
          const uint32_t dist = (size_t)j > i ? (uint32_t)((size_t)j - i) : (uint32_t)(i - (size_t)j);
          const float net = (add_self + ins_nb[j] + rem_delta) - (thr + dist_alpha * std::log2(1.0f + (float)dist));
          if (net > best_net) { best_net = net; best_seam = j; }
        }
        if (best_seam != UINT32_MAX) moves.push_back({best_net, u, (uint32_t)i, best_seam});
      }
      for (uint32_t k = uoff[u]; k < uoff[u + 1]; ++k) ubuf[ufid[k]] = 0.0f;
    }

    if (moves.size() > 1) qsort(moves.data(), moves.size(), sizeof(KnnMove), cmp_knn_move);
    std::fill(locked.begin(), locked.end(), 0);
    std::fill(removed.begin(), removed.end(), 0);
    std::fill(ins_head.begin(), ins_head.end(), UINT32_MAX);
    ins_next.clear();
    ins_val.clear();
    auto chk_lock = [&](uint32_t p0, bool set) {
      const size_t lo = p0 >= 3 ? (size_t)p0 - 3 : 0;
      const size_t hi = std::min(N, (size_t)p0 + 3);
      if (!set) {
        for (size_t x = lo; x <= hi; ++x) if (locked[x]) return true;
        return false;
      }
      for (size_t x = lo; x <= hi; ++x) locked[x] = 1;
      return false;
    };
    int accepted = 0;
    for (const auto& mv : moves) {
      if (chk_lock(mv.src, false) || chk_lock(mv.dst, false)) continue;
      chk_lock(mv.src, true);
      chk_lock(mv.dst, true);
      removed[mv.src] = 1;
      ins_next.push_back(ins_head[mv.dst]);
      ins_val.push_back(mv.u);
      ins_head[mv.dst] = (uint32_t)(ins_val.size() - 1);
      ++accepted;
    }
    next_ord.clear();
    next_ord.reserve(N);
    for (size_t i = 0; i <= N; ++i) {
      for (uint32_t e = ins_head[i]; e != UINT32_MAX; e = ins_next[e]) next_ord.push_back(ins_val[e]);
      if (i < N && !removed[i]) next_ord.push_back(ord[i]);
    }
    ord.swap(next_ord);
    if (accepted < 250) break;
  }
}

void chain_clusters(const std::vector<Page>& pages, uint32_t* blk, const std::vector<uint32_t>& sizes) {
  const size_t N = std::accumulate(sizes.begin(), sizes.end(), size_t(0));
  if (N < 2) return;
  std::vector<uint64_t> fh;
  std::vector<uint32_t> fo(N + 1, 0), loff(N + 1, 0), lto;
  {
    U64Tab redir_idx, title_idx;
    std::vector<uint64_t> redir_tgt;
    for (const Page& p : pages) {
      if (p.text_self_closing || !is_redirect_text(p.text)) continue;
      std::string_view txt = p.text;
      size_t a = txt.find("[[");
      if (a == std::string_view::npos) continue;
      size_t b = txt.find_first_of("]|#\n", a + 2);
      if (b == std::string_view::npos || b <= a + 2) continue;
      std::string_view tgt = strip(txt.substr(a + 2, b - a - 2));
      if (tgt.empty() || tgt.size() > 160) continue;
      bool added;
      uint32_t& ix = redir_idx.at(fnv_fold(4, p.title), (uint32_t)redir_tgt.size(), &added);
      if (added) redir_tgt.push_back(fnv_fold(4, tgt));
      else redir_tgt[ix] = fnv_fold(4, tgt);
    }
    for (size_t i = 0; i < N; ++i) {
      uint64_t th = fnv_fold(4, pages[blk[i]].title);
      if (const uint32_t* ri = redir_idx.get(th)) th = redir_tgt[*ri];
      title_idx.at(th, (uint32_t)i);
    }
    for (size_t i = 0; i < N; ++i) {
      loo_features(pages[blk[i]], (uint32_t)i, redir_idx, redir_tgt, title_idx, fh, lto);
      fo[i + 1] = (uint32_t)fh.size();
      loff[i + 1] = (uint32_t)lto.size();
    }
  }
  // idf over clustered pages: kept 2 <= df <= 20000; kind 5 (lead) weighted 0.8
  std::vector<uint64_t> keys;
  std::vector<float> idf;
  std::vector<uint32_t> fdf;
  {
    std::vector<uint64_t> uh(fh);
    sort_u64(uh.data(), uh.size());
    for (size_t i = 0; i < uh.size();) {
      size_t j = i;
      while (j < uh.size() && uh[j] == uh[i]) ++j;
      if (j - i >= 2 && j - i <= 20000) {
        keys.push_back(uh[i]);
        const float tw = ((uh[i] >> 61) == 5) ? 0.8f : 1.0f;
        idf.push_back(tw * (float)std::log((double)N / (double)(j - i)));
        fdf.push_back((uint32_t)(j - i));
      }
      i = j;
    }
  }
  const size_t NF = idf.size();
  std::vector<uint32_t> uoff(N + 1, 0), ufid;
  std::vector<float> inv(N, 0.0f);
  for (size_t i = 0; i < N; ++i) {
    double n2 = 0.0;
    for (uint32_t k = fo[i]; k < fo[i + 1]; ++k) {
      auto it = std::lower_bound(keys.begin(), keys.end(), fh[k]);
      if (it == keys.end() || *it != fh[k]) continue;
      const uint32_t f = (uint32_t)(it - keys.begin());
      ufid.push_back(f);
      n2 += (double)idf[f] * idf[f];
    }
    uoff[i + 1] = (uint32_t)ufid.size();
    inv[i] = n2 > 0.0 ? (float)(1.0 / std::sqrt(n2)) : 0.0f;
  }
  std::vector<uint64_t>().swap(fh);
  std::vector<uint64_t>().swap(keys);
  std::vector<uint32_t>().swap(fo);

  const size_t KC = sizes.size();
  std::vector<uint32_t> cl(N, 0), sz(sizes.begin(), sizes.end());
  {
    size_t pos = 0;
    for (size_t c = 0; c < KC; ++c)
      for (uint32_t j = 0; j < sizes[c]; ++j) cl[pos++] = (uint32_t)c;
  }
  if (KC > 1 && NF > 0) {
    loo_rescue_pass(N, KC, NF, uoff, ufid, idf, inv, cl, sz, 0.015f, 0.004f);
    loo_rescue_pass(N, KC, NF, uoff, ufid, idf, inv, cl, sz, 0.025f, 0.004f);
  }

  std::vector<uint32_t> cs(KC + 1, 0), ord(N);
  for (size_t c = 0; c < KC; ++c) cs[c + 1] = cs[c] + sz[c];
  {
    std::vector<uint32_t> fill(cs.begin(), cs.end() - 1);
    for (size_t u = 0; u < N; ++u) ord[fill[cl[u]]++] = (uint32_t)u;
  }
  std::vector<uint32_t>().swap(cl);

  float kH[kOptH + 1];
  init_kh24(kH);
  std::vector<float> sim, bprev, bnext, cut_cache, stretch;
  std::vector<std::pair<uint32_t, uint32_t>> occ;
  std::vector<uint32_t> p, q, desc, mem;
  {
    std::vector<std::vector<std::pair<uint32_t, float>>> cvec(KC);
    std::vector<double> cinv(KC, 0.0);
    {
      std::vector<uint32_t> cdf(NF, 0), tmp;
      auto gather = [&](size_t c) {
        tmp.clear();
        for (size_t i = cs[c]; i < cs[c + 1]; ++i) {
          const uint32_t u = ord[i];
          tmp.insert(tmp.end(), ufid.begin() + uoff[u], ufid.begin() + uoff[u + 1]);
        }
        if (tmp.size() > 1) qsort(tmp.data(), tmp.size(), sizeof(uint32_t), cmp_i32);
      };
      for (size_t c = 0; c < KC; ++c) {
        gather(c);
        tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
        for (uint32_t f : tmp) ++cdf[f];
      }
      for (size_t c = 0; c < KC; ++c) {
        gather(c);
        double n2 = 0.0;
        for (size_t i = 0; i < tmp.size();) {
          size_t j = i + 1;
          while (j < tmp.size() && tmp[j] == tmp[i]) ++j;
          const uint32_t f = tmp[i];
          if (cdf[f] >= 2 && cdf[f] <= 500) {
            const double v = std::log(1.0 + (double)(j - i)) * std::log((double)KC / (double)cdf[f]);
            cvec[c].push_back({f, (float)v});
            n2 += v * v;
          }
          i = j;
        }
        cinv[c] = n2 > 0.0 ? 1.0 / std::sqrt(n2) : 0.0;
      }
    }
    std::vector<float> cbuf(NF, 0.0f);
    constexpr float kB = 4.0f;
    for (size_t c = 0; c < KC; ++c) {
      const size_t m = sz[c];
      if (m < 2) continue;
      const size_t base = cs[c];
      build_window_sim(ord.data() + base, m, uoff, ufid, idf, inv, occ, sim);
      bprev.assign(m, 0.0f);
      bnext.assign(m, 0.0f);
      for (int side = 0; side < 2; ++side) {
        const size_t o = side == 0 ? c - 1 : c + 1;
        if ((side == 0 && c == 0) || (side == 1 && c + 1 >= KC) || cinv[o] == 0.0) continue;
        for (const auto& kv : cvec[o]) cbuf[kv.first] = kv.second;
        for (size_t i = 0; i < m; ++i) {
          const uint32_t u = ord[base + i];
          double d = 0.0;
          for (uint32_t k = uoff[u]; k < uoff[u + 1]; ++k) d += (double)idf[ufid[k]] * cbuf[ufid[k]];
          (side == 0 ? bprev : bnext)[i] = (float)(d * inv[u] * cinv[o]);
        }
        for (const auto& kv : cvec[o]) cbuf[kv.first] = 0.0f;
      }
      auto score = [&](const std::vector<uint32_t>& v) {
        float s = kB * (bprev[v[0]] + bnext[v[m - 1]]);
        for (size_t i = 0; i < m; ++i)
          for (int h = 1; h <= kOptH && i + (size_t)h < m; ++h)
            s += kH[h] * sim[v[i] * m + v[i + (size_t)h]];
        return s;
      };
      desc.resize(m);
      std::iota(desc.begin(), desc.end(), 0u);
      if (m == 2) {
        p = {1, 0};
        if (!(score(p) > score(desc) + 1e-6f)) p = desc;
      } else {
        uint32_t st = 0;
        float best = -1e18f;
        for (size_t i = 0; i < m; ++i) {
          float v = bprev[i];
          for (size_t j = 0; j < m; ++j) v += 0.05f * sim[i * m + j];
          if (v > best) { best = v; st = (uint32_t)i; }
        }
        std::vector<uint8_t> vis(m, 0);
        p.assign(1, st);
        vis[st] = 1;
        for (size_t step = 1; step < m; ++step) {
          const uint32_t cur = p.back();
          uint32_t nx = 0;
          float bs = -1e18f;
          for (uint32_t j = 0; j < m; ++j) {
            if (vis[j]) continue;
            float v = sim[cur * m + j];
            if (p.size() >= 2) v += 0.5f * sim[p[p.size() - 2] * m + j];
            if (v > bs) { bs = v; nx = j; }
          }
          p.push_back(nx);
          vis[nx] = 1;
        }
        if (score(desc) > score(p)) p = desc;
        opt_h24_window(sim, m, 0, m - 1, bprev.data(), bnext.data(), kH, p, q, cut_cache, stretch,
                       m <= 250 ? 6 : 3);
      }
      mem.assign(ord.begin() + (long)base, ord.begin() + (long)(base + m));
      for (size_t i = 0; i < m; ++i) ord[base + i] = mem[p[i]];
    }
  }

  // Build global top-16 candidate graph ONCE (top-48 rare features df<=400 + direct in/out links)
  std::vector<uint32_t> cand_off(N + 1, 0), cand_v;
  if (N > 64 && NF > 0) {
    std::vector<uint32_t> top_off(N + 1, 0), top_f, ioff(NF + 1, 0);
    std::vector<float> top_v;
    std::vector<KnnScore> buf;
    for (size_t u = 0; u < N; ++u) {
      const float inu = inv[u];
      buf.clear();
      if (inu > 0.0f) {
        for (uint32_t k = uoff[u]; k < uoff[u + 1]; ++k) {
          const uint32_t f = ufid[k];
          if (fdf[f] <= 400) buf.push_back({idf[f] * inu, f});
        }
      }
      if (buf.size() > 48) {
        qsort(buf.data(), buf.size(), sizeof(KnnScore), cmp_knn_score);
        buf.resize(48);
      }
      for (const auto& kv : buf) {
        top_f.push_back(kv.id);
        top_v.push_back(kv.s);
        ++ioff[kv.id + 1];
      }
      top_off[u + 1] = (uint32_t)top_f.size();
    }
    for (size_t f = 1; f <= NF; ++f) ioff[f] += ioff[f - 1];
    std::vector<uint32_t> ipost_u(ioff[NF]);
    std::vector<float> ipost_v(ioff[NF]);
    {
      std::vector<uint32_t> fill(ioff.begin(), ioff.end() - 1);
      for (size_t u = 0; u < N; ++u)
        for (uint32_t k = top_off[u]; k < top_off[u + 1]; ++k) {
          const uint32_t dst = fill[top_f[k]]++;
          ipost_u[dst] = (uint32_t)u;
          ipost_v[dst] = top_v[k];
        }
    }
    std::vector<uint32_t> in_off(N + 1, 0), in_from;
    for (uint32_t v : lto) ++in_off[v + 1];
    for (size_t u = 1; u <= N; ++u) in_off[u] += in_off[u - 1];
    in_from.resize(in_off[N]);
    {
      std::vector<uint32_t> fill(in_off.begin(), in_off.end() - 1);
      for (size_t u = 0; u < N; ++u)
        for (uint32_t k = loff[u]; k < loff[u + 1]; ++k) in_from[fill[lto[k]]++] = (uint32_t)u;
    }
    cand_v.reserve(N * 16);
    std::vector<float> sc(N, 0.0f);
    std::vector<uint32_t> touched;
    for (size_t u = 0; u < N; ++u) {
      touched.clear();
      for (uint32_t k = top_off[u]; k < top_off[u + 1]; ++k) {
        const uint32_t f = top_f[k];
        const float vu = top_v[k];
        for (uint32_t pi = ioff[f]; pi < ioff[f + 1]; ++pi) {
          const uint32_t v = ipost_u[pi];
          if (v == (uint32_t)u) continue;
          if (sc[v] == 0.0f) touched.push_back(v);
          sc[v] += vu * ipost_v[pi];
        }
      }
      for (uint32_t k = loff[u]; k < loff[u + 1]; ++k) {
        const uint32_t v = lto[k];
        if (sc[v] == 0.0f) touched.push_back(v);
        sc[v] += 0.05f;
      }
      for (uint32_t k = in_off[u]; k < in_off[u + 1]; ++k) {
        const uint32_t v = in_from[k];
        if (sc[v] == 0.0f) touched.push_back(v);
        sc[v] += 0.05f;
      }
      buf.clear();
      for (uint32_t v : touched) { buf.push_back({sc[v], v}); sc[v] = 0.0f; }
      if (buf.size() > 16) {
        qsort(buf.data(), buf.size(), sizeof(KnnScore), cmp_knn_score);
        buf.resize(16);
      }
      for (const auto& kv : buf) cand_v.push_back(kv.id);
      cand_off[u + 1] = (uint32_t)cand_v.size();
    }
  }
  std::vector<uint32_t>().swap(loff);
  std::vector<uint32_t>().swap(lto);
  std::vector<uint32_t>().swap(fdf);

  auto seam_pass = [&](int passes) {
    for (int pass = 0; pass < passes; ++pass) {
      const size_t start = (pass % 2 == 0) ? 56 : 0;
      for (size_t lo = start; lo < N; lo += 112) {
        const size_t hi = std::min(N, lo + 224);
        const size_t m = hi - lo;
        if (m < 4) continue;
        const size_t ctx_lo = lo >= (size_t)kOptH ? lo - (size_t)kOptH : 0;
        const size_t ctx_hi = std::min(N, hi + (size_t)kOptH);
        const size_t a0 = lo - ctx_lo, b0 = a0 + m - 1, M = ctx_hi - ctx_lo;
        build_window_sim(ord.data() + ctx_lo, M, uoff, ufid, idf, inv, occ, sim);
        p.resize(M);
        std::iota(p.begin(), p.end(), 0u);
        opt_h24_window(sim, M, a0, b0, nullptr, nullptr, kH, p, q, cut_cache, stretch, 2);
        mem.assign(ord.begin() + (long)ctx_lo, ord.begin() + (long)ctx_hi);
        for (size_t i = a0; i <= b0; ++i) ord[ctx_lo + i] = mem[p[i]];
      }
    }
  };

  if (N > 64 && NF > 0) {
    run_knn_passes(N, NF, uoff, ufid, idf, inv, cand_off, cand_v, kH, ord, 5, 0.010f, 0.004f);
    seam_pass(2);
    run_knn_passes(N, NF, uoff, ufid, idf, inv, cand_off, cand_v, kH, ord, 3, 0.015f, 0.005f);
    seam_pass(1);
  } else {
    seam_pass(1);
  }

  mem.assign(blk, blk + N);
  for (size_t i = 0; i < N; ++i) blk[i] = mem[ord[i]];
}
#else  // W362_GLOBAL_KNN == 0 (exact w357 loo1_dist)
// w357: global 1-pass distance-penalized exact-LOO spherical cosine rescue across
// neif clusters (thr = 0.015 + 0.004 * log2(1 + |dc|), max cluster size 250) +
// intra-cluster H8 chaining + 1-pass overlapping H8 seam polish (win=96, stride=48)
// over full-body binary-IDF features (df in 2..20000). Compressor only.
static inline uint64_t fnv_fold(uint8_t kind, std::string_view s) {
  uint64_t h = 0xcbf29ce484222325ULL ^ ((uint64_t)kind * 0x9e3779b97f4a7c15ULL);
  for (unsigned char c : s) {
    if (c >= 'A' && c <= 'Z') c = (unsigned char)(c + 32);
    else if (c == '_') c = ' ';
    h ^= c; h *= 0x100000001b3ULL;
  }
  h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
  return (h & ((1ULL << 61) - 1)) | ((uint64_t)kind << 61);
}
static void loo_features(const Page& p, const U64Tab& redir_idx, const std::vector<uint64_t>& redir_tgt,
                         std::vector<uint64_t>& f) {
  const size_t base = f.size();
  // 1: title tokens (>= 2 alnum) + title bigrams
  {
    std::string_view t = p.title;
    uint64_t prev = 0;
    for (size_t i = 0; i < t.size();) {
      if (!is_alnum(t[i])) { ++i; continue; }
      size_t j = i + 1;
      while (j < t.size() && is_alnum(t[j])) ++j;
      if (j - i >= 2) {
        uint64_t h = fnv_fold(1, t.substr(i, std::min<size_t>(j - i, 63)));
        f.push_back(h);
        if (prev) {
          uint64_t bh = (prev * 0x9e3779b97f4a7c15ULL) ^ h;
          f.push_back((bh & ((1ULL << 61) - 1)) | (1ULL << 61));
        }
        prev = h;
      }
      i = j;
    }
  }
  std::string_view txt = p.text;
  // 0: full-body words (>= 4 alpha, cap 6000)
  for (size_t i = 0, cnt = 0; i < txt.size() && cnt < 6000;) {
    if (!is_alpha(txt[i])) { ++i; continue; }
    size_t j = i + 1;
    while (j < txt.size() && is_alpha(txt[j])) ++j;
    if (j - i >= 4) {
      f.push_back(fnv_fold(0, txt.substr(i, std::min<size_t>(j - i, 48))));
      ++cnt;
    }
    i = j;
  }
  // 2: categories (+ category tokens >= 3 alnum) and 4: redirect-resolved wikilinks (cap 800)
  for (size_t q = txt.find("[["), lcnt = 0; q != std::string_view::npos && lcnt < 800;) {
    size_t e = txt.find("]]", q + 2);
    if (e == std::string_view::npos) break;
    std::string_view inner = txt.substr(q + 2, std::min<size_t>(e - q - 2, 240));
    if (inner.size() > 9 && ((unsigned char)inner[0] | 32) == 'c' &&
        inner.compare(1, 8, "ategory:") == 0) {
      std::string_view cn = inner.substr(9);
      size_t cut = cn.find_first_of("|#\n");
      if (cut != std::string_view::npos) cn = cn.substr(0, cut);
      cn = strip(cn);
      if (!cn.empty()) {
        f.push_back(fnv_fold(2, cn));
        for (size_t a = 0; a < cn.size();) {
          if (!is_alnum(cn[a])) { ++a; continue; }
          size_t b = a + 1;
          while (b < cn.size() && is_alnum(cn[b])) ++b;
          if (b - a >= 3) f.push_back(fnv_fold(2, cn.substr(a, std::min<size_t>(b - a, 48))));
          a = b;
        }
      }
    } else {
      size_t cut = inner.find_first_of("|#\n");
      std::string_view tgt = strip(cut == std::string_view::npos ? inner : inner.substr(0, cut));
      if (!tgt.empty() && tgt.size() <= 100 && tgt.find(':') == std::string_view::npos) {
        uint64_t lh = fnv_fold(4, tgt);
        if (const uint32_t* ri = redir_idx.get(lh)) lh = redir_tgt[*ri];
        f.push_back(lh);
        ++lcnt;
      }
    }
    q = txt.find("[[", q + 2);
  }
  // 3: templates (cap 300)
  for (size_t q = txt.find("{{"), tcnt = 0; q != std::string_view::npos && tcnt < 300;
       q = txt.find("{{", q + 2)) {
    size_t b = q + 2;
    if (b >= txt.size() || !is_alpha(txt[b])) continue;
    size_t e = b;
    while (e < txt.size() && e - b < 64 && txt[e] != '}' && txt[e] != '|' && txt[e] != '\n' && txt[e] != '{')
      ++e;
    std::string_view tn = strip(txt.substr(b, e - b));
    if (!tn.empty()) { f.push_back(fnv_fold(3, tn)); ++tcnt; }
  }
  sort_u64(f.data() + base, f.size() - base);
  size_t m = base;
  for (size_t i = base; i < f.size(); ++i)
    if (m == base || f[m - 1] != f[i]) f[m++] = f[i];
  f.resize(m);
}

struct LooMove { float g; uint32_t u, dst; };
static int cmp_loo_move(const void* a, const void* b) {
  const LooMove *x = (const LooMove*)a, *y = (const LooMove*)b;
  if (x->g != y->g) return x->g > y->g ? -1 : 1;
  return (x->u > y->u) - (x->u < y->u);
}

static void build_window_sim(const uint32_t* idx, size_t m,
                             const std::vector<uint32_t>& uoff, const std::vector<uint32_t>& ufid,
                             const std::vector<float>& idf, const std::vector<float>& inv,
                             std::vector<std::pair<uint32_t, uint32_t>>& occ, std::vector<float>& sim) {
  sim.assign(m * m, 0.0f);
  occ.clear();
  for (size_t i = 0; i < m; ++i) {
    const uint32_t u = idx[i];
    for (uint32_t k = uoff[u]; k < uoff[u + 1]; ++k) occ.push_back({ufid[k], (uint32_t)i});
  }
  std::sort(occ.begin(), occ.end());
  for (size_t a = 0; a < occ.size();) {
    size_t b = a + 1;
    while (b < occ.size() && occ[b].first == occ[a].first) ++b;
    const float w2 = idf[occ[a].first] * idf[occ[a].first];
    for (size_t x = a; x < b; ++x) {
      const size_t ix = occ[x].second;
      float* row = sim.data() + ix * m;
      for (size_t y = x + 1; y < b; ++y) row[occ[y].second] += w2;
    }
    a = b;
  }
  for (size_t i = 0; i < m; ++i) {
    sim[i * m + i] = 0.0f;
    const float ini = inv[idx[i]];
    for (size_t j = i + 1; j < m; ++j) {
      const float v = sim[i * m + j] * ini * inv[idx[j]];
      sim[i * m + j] = sim[j * m + i] = v;
    }
  }
}

static void opt_h8_window(const std::vector<float>& sim, size_t M, size_t a0, size_t b0,
                          const float* bprev, const float* bnext,
                          std::vector<uint32_t>& p, std::vector<uint32_t>& q, int max_passes) {
  constexpr int H = 8;
  static const double kH[H + 1] = {0.0, 1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.09};
  constexpr double kB = 4.0;
  auto pw = [&](uint32_t a, uint32_t b, int h) { return kH[h] * sim[a * M + b]; };
  auto cut = [&](size_t pos) {
    double s = 0.0;
    for (int h = 1; h <= H; ++h)
      for (int off = 0; off < h; ++off) {
        const int64_t l = (int64_t)pos - off, r = l + h;
        if (l >= 0 && r < (int64_t)M) s += pw(p[(size_t)l], p[(size_t)r], h);
      }
    return s;
  };
  auto ends = [&](size_t lo, size_t hi) {
    if (!bprev) return 0.0;
    return (lo == 0 ? kB * bprev[p[0]] : 0.0) + (hi + 1 == M ? kB * bnext[p[M - 1]] : 0.0);
  };
  auto rev_delta = [&](size_t i, size_t j) {
    if (j - i < (size_t)H + 1) {
      const size_t lo = i >= (size_t)H ? i - (size_t)H : 0, hi = std::min(M - 1, j + (size_t)H);
      auto win = [&]() {
        double w = ends(lo, hi);
        for (size_t k = lo; k <= hi; ++k)
          for (int h = 1; h <= H; ++h)
            if (k + (size_t)h <= hi) w += pw(p[k], p[k + (size_t)h], h);
        return w;
      };
      const double b0s = win();
      std::reverse(p.begin() + (long)i, p.begin() + (long)j + 1);
      const double a0s = win();
      std::reverse(p.begin() + (long)i, p.begin() + (long)j + 1);
      return a0s - b0s;
    }
    const double bef = (i > 0 ? cut(i - 1) : 0.0) + (j + 1 < M ? cut(j) : 0.0) + ends(i, j);
    std::reverse(p.begin() + (long)i, p.begin() + (long)j + 1);
    const double aft = (i > 0 ? cut(i - 1) : 0.0) + (j + 1 < M ? cut(j) : 0.0) + ends(i, j);
    std::reverse(p.begin() + (long)i, p.begin() + (long)j + 1);
    return aft - bef;
  };
  auto ins_gain = [&](uint32_t u, size_t j) {
    const size_t nq = q.size();
    double add = 0.0, rem = 0.0;
    if (bprev) {
      if (j == 0) { add += kB * bprev[u]; if (nq > 0) rem += kB * bprev[q[0]]; }
      if (j == nq) { add += kB * bnext[u]; if (nq > 0) rem += kB * bnext[q[nq - 1]]; }
    }
    for (int h = 1; h <= H; ++h) {
      if (j >= (size_t)h) add += pw(q[j - (size_t)h], u, h);
      if (j + (size_t)h - 1 < nq) add += pw(u, q[j + (size_t)h - 1], h);
    }
    for (int d = 1; d <= H; ++d)
      for (int off = 1; off <= d; ++off)
        if (j >= (size_t)off) {
          const size_t l = j - (size_t)off, r = l + (size_t)d;
          if (r < nq) {
            rem += pw(q[l], q[r], d);
            if (d + 1 <= H) add += pw(q[l], q[r], d + 1);
          }
        }
    return add - rem;
  };
  const bool do_ins = (b0 - a0 + 1) <= 300;
  for (int pass = 0; pass < max_passes; ++pass) {
    bool improved = false;
    for (size_t i = a0; i < b0; ++i)
      for (size_t j = i + 1; j <= b0; ++j)
        if (rev_delta(i, j) > 1e-7) {
          std::reverse(p.begin() + (long)i, p.begin() + (long)j + 1);
          improved = true;
        }
    if (do_ins) {
      for (size_t i = a0; i <= b0; ++i) {
        const uint32_t u = p[i];
        q = p;
        q.erase(q.begin() + (long)i);
        size_t bj = i;
        double bg = ins_gain(u, i);
        for (size_t j = a0; j <= b0; ++j) {
          if (j == i) continue;
          const double g = ins_gain(u, j);
          if (g > bg + 1e-7) { bg = g; bj = j; }
        }
        q.insert(q.begin() + (long)bj, u);
        p.swap(q);
        if (bj != i) improved = true;
      }
    }
    if (!improved) break;
  }
}

void chain_clusters(const std::vector<Page>& pages, uint32_t* blk, const std::vector<uint32_t>& sizes) {
  const size_t N = std::accumulate(sizes.begin(), sizes.end(), size_t(0));
  if (N < 2) return;
  // Build redirect title -> target hash map for link resolution
  std::vector<uint64_t> fh;
  std::vector<uint32_t> fo(N + 1, 0);
  {
    U64Tab redir_idx;
    std::vector<uint64_t> redir_tgt;
    for (const Page& p : pages) {
      if (p.text_self_closing || !is_redirect_text(p.text)) continue;
      std::string_view txt = p.text;
      size_t a = txt.find("[[");
      if (a == std::string_view::npos) continue;
      size_t b = txt.find_first_of("]|#\n", a + 2);
      if (b == std::string_view::npos || b <= a + 2) continue;
      std::string_view tgt = strip(txt.substr(a + 2, b - a - 2));
      if (tgt.empty() || tgt.size() > 160) continue;
      bool added;
      uint32_t& ix = redir_idx.at(fnv_fold(4, p.title), (uint32_t)redir_tgt.size(), &added);
      if (added) redir_tgt.push_back(fnv_fold(4, tgt));
      else redir_tgt[ix] = fnv_fold(4, tgt);
    }
    for (size_t i = 0; i < N; ++i) {
      loo_features(pages[blk[i]], redir_idx, redir_tgt, fh);
      fo[i + 1] = (uint32_t)fh.size();
    }
  }
  // idf over clustered pages: kept 2 <= df <= 20000
  std::vector<uint64_t> keys;
  std::vector<float> idf;
  {
    std::vector<uint64_t> uh(fh);
    sort_u64(uh.data(), uh.size());
    for (size_t i = 0; i < uh.size();) {
      size_t j = i;
      while (j < uh.size() && uh[j] == uh[i]) ++j;
      if (j - i >= 2 && j - i <= 20000) {
        keys.push_back(uh[i]);
        idf.push_back((float)std::log((double)N / (double)(j - i)));
      }
      i = j;
    }
  }
  const size_t NF = idf.size();
  std::vector<uint32_t> uoff(N + 1, 0), ufid;
  std::vector<float> inv(N, 0.0f);
  for (size_t i = 0; i < N; ++i) {
    double n2 = 0.0;
    for (uint32_t k = fo[i]; k < fo[i + 1]; ++k) {
      auto it = std::lower_bound(keys.begin(), keys.end(), fh[k]);
      if (it == keys.end() || *it != fh[k]) continue;
      const uint32_t f = (uint32_t)(it - keys.begin());
      ufid.push_back(f);
      n2 += (double)idf[f] * idf[f];
    }
    uoff[i + 1] = (uint32_t)ufid.size();
    inv[i] = n2 > 0.0 ? (float)(1.0 / std::sqrt(n2)) : 0.0f;
  }
  std::vector<uint64_t>().swap(fh);
  std::vector<uint64_t>().swap(keys);
  std::vector<uint32_t>().swap(fo);

  const size_t KC = sizes.size();
  std::vector<uint32_t> cl(N, 0), sz(sizes.begin(), sizes.end());
  {
    size_t pos = 0;
    for (size_t c = 0; c < KC; ++c)
      for (uint32_t j = 0; j < sizes[c]; ++j) cl[pos++] = (uint32_t)c;
  }

  // 1-pass distance-penalized exact algebraic LOO spherical cosine rescue across all KC clusters
  if (KC > 1 && NF > 0) {
    std::vector<uint32_t> sc_off(KC + 1, 0), sc_f, coff(NF + 1, 0);
    std::vector<float> sc_v, cinv_sph(KC, 0.0f);
    std::vector<double> cnorm2(KC, 0.0);
    {
      std::vector<float> acc(NF, 0.0f);
      std::vector<uint32_t> touched;
      size_t pos = 0;
      for (size_t c = 0; c < KC; ++c) {
        touched.clear();
        for (uint32_t j = 0; j < sizes[c]; ++j, ++pos) {
          const float inu = inv[pos];
          if (inu <= 0.0f) continue;
          for (uint32_t k = uoff[pos]; k < uoff[pos + 1]; ++k) {
            const uint32_t f = ufid[k];
            if (acc[f] == 0.0f) touched.push_back(f);
            acc[f] += idf[f] * inu;
          }
        }
        double n2 = 0.0;
        for (uint32_t f : touched) {
          const float v = acc[f];
          acc[f] = 0.0f;
          sc_f.push_back(f);
          sc_v.push_back(v);
          n2 += (double)v * v;
          ++coff[f + 1];
        }
        sc_off[c + 1] = (uint32_t)sc_f.size();
        cnorm2[c] = n2;
        cinv_sph[c] = n2 > 0.0 ? (float)(1.0 / std::sqrt(n2)) : 0.0f;
      }
    }
    for (size_t f = 1; f <= NF; ++f) coff[f] += coff[f - 1];
    std::vector<uint32_t> cpost_c(coff[NF]);
    std::vector<float> cpost_v(coff[NF]);
    {
      std::vector<uint32_t> fill(coff.begin(), coff.end() - 1);
      for (size_t c = 0; c < KC; ++c)
        for (uint32_t k = sc_off[c]; k < sc_off[c + 1]; ++k) {
          const uint32_t dst = fill[sc_f[k]]++;
          cpost_c[dst] = (uint32_t)c;
          cpost_v[dst] = sc_v[k];
        }
    }
    std::vector<uint32_t>().swap(sc_f);
    std::vector<float>().swap(sc_v);
    std::vector<uint32_t>().swap(sc_off);

    std::vector<LooMove> mvs;
    std::vector<float> dot(KC, 0.0f);
    std::vector<uint32_t> ctouched;
    for (size_t u = 0; u < N; ++u) {
      const uint32_t oc = cl[u];
      const float inu = inv[u];
      if (inu <= 0.0f) continue;
      ctouched.clear();
      for (uint32_t k = uoff[u]; k < uoff[u + 1]; ++k) {
        const uint32_t f = ufid[k];
        const float pv = idf[f] * inu;
        for (uint32_t p = coff[f]; p < coff[f + 1]; ++p) {
          const uint32_t c = cpost_c[p];
          if (dot[c] == 0.0f) ctouched.push_back(c);
          dot[c] += pv * cpost_v[p];
        }
      }
      const double d_oc = (double)dot[oc];
      const double n2_loo = cnorm2[oc] - 2.0 * d_oc + 1.0;
      const float cs = (sz[oc] > 1 && n2_loo > 1e-6) ? (float)((d_oc - 1.0) / std::sqrt(n2_loo)) : -1.0f;
      uint32_t bc = oc;
      float bs = cs;
      for (uint32_t c : ctouched) {
        if (c != oc && sz[c] > 0) {
          const float s = dot[c] * cinv_sph[c];
          if (s > bs || (s == bs && c < bc)) { bs = s; bc = c; }
        }
        dot[c] = 0.0f;
      }
      if (bc != oc) {
        const uint32_t dc = bc > oc ? bc - oc : oc - bc;
        const float req = 0.015f + 0.004f * std::log2(1.0f + (float)dc);
        const float g = bs - cs;
        if (g >= req) mvs.push_back({g, (uint32_t)u, bc});
      }
    }
    if (mvs.size() > 1) qsort(mvs.data(), mvs.size(), sizeof(LooMove), cmp_loo_move);
    for (const auto& mv : mvs) {
      const uint32_t src = cl[mv.u];
      if (sz[mv.dst] >= 250 || sz[src] <= 1) continue;
      cl[mv.u] = mv.dst;
      --sz[src];
      ++sz[mv.dst];
    }
  }

  // Group 0..N-1 by updated cluster cl[] into ord[]
  std::vector<uint32_t> cs(KC + 1, 0);
  for (size_t c = 0; c < KC; ++c) cs[c + 1] = cs[c] + sz[c];
  std::vector<uint32_t> ord(N);
  {
    std::vector<uint32_t> fill(cs.begin(), cs.end() - 1);
    for (size_t u = 0; u < N; ++u) ord[fill[cl[u]]++] = (uint32_t)u;
  }

  // cluster centroids: log(1 + count) x log(KC / cluster df), cluster df in 2..500
  std::vector<std::vector<std::pair<uint32_t, float>>> cvec(KC);
  std::vector<double> cinv(KC, 0.0);
  {
    std::vector<uint32_t> cdf(NF, 0), tmp;
    auto gather = [&](size_t c) {
      tmp.clear();
      for (size_t i = cs[c]; i < cs[c + 1]; ++i) {
        const uint32_t u = ord[i];
        tmp.insert(tmp.end(), ufid.begin() + uoff[u], ufid.begin() + uoff[u + 1]);
      }
      std::sort(tmp.begin(), tmp.end());
    };
    for (size_t c = 0; c < KC; ++c) {
      gather(c);
      tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
      for (uint32_t f : tmp) ++cdf[f];
    }
    for (size_t c = 0; c < KC; ++c) {
      gather(c);
      double n2 = 0.0;
      for (size_t i = 0; i < tmp.size();) {
        size_t j = i;
        while (j < tmp.size() && tmp[j] == tmp[i]) ++j;
        const uint32_t f = tmp[i];
        if (cdf[f] >= 2 && cdf[f] <= 500) {
          const double v = std::log(1.0 + (double)(j - i)) * std::log((double)KC / (double)cdf[f]);
          cvec[c].push_back({f, (float)v});
          n2 += v * v;
        }
        i = j;
      }
      cinv[c] = n2 > 0.0 ? 1.0 / std::sqrt(n2) : 0.0;
    }
  }

  std::vector<float> cbuf(NF, 0.0f), sim, bprev, bnext;
  std::vector<std::pair<uint32_t, uint32_t>> occ;
  std::vector<uint32_t> p, q, desc, mem;
  constexpr int H = 8;
  static const double kH[H + 1] = {0.0, 1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.09};
  constexpr double kB = 4.0;
  for (size_t c = 0; c < KC; ++c) {
    const size_t m = sz[c];
    if (m < 2) continue;
    const size_t base = cs[c];
    build_window_sim(ord.data() + base, m, uoff, ufid, idf, inv, occ, sim);
    bprev.assign(m, 0.0f);
    bnext.assign(m, 0.0f);
    for (int side = 0; side < 2; ++side) {
      const size_t o = side == 0 ? c - 1 : c + 1;
      if ((side == 0 && c == 0) || (side == 1 && c + 1 >= KC) || cinv[o] == 0.0) continue;
      for (const auto& kv : cvec[o]) cbuf[kv.first] = kv.second;
      for (size_t i = 0; i < m; ++i) {
        const uint32_t u = ord[base + i];
        double d = 0.0;
        for (uint32_t k = uoff[u]; k < uoff[u + 1]; ++k) d += (double)idf[ufid[k]] * cbuf[ufid[k]];
        (side == 0 ? bprev : bnext)[i] = (float)(d * inv[u] * cinv[o]);
      }
      for (const auto& kv : cvec[o]) cbuf[kv.first] = 0.0f;
    }
    auto score = [&](const std::vector<uint32_t>& v) {
      double s = kB * (bprev[v[0]] + bnext[v[m - 1]]);
      for (size_t i = 0; i < m; ++i)
        for (int h = 1; h <= H; ++h)
          if (i + (size_t)h < m) s += kH[h] * sim[v[i] * m + v[i + (size_t)h]];
      return s;
    };
    desc.resize(m);
    std::iota(desc.begin(), desc.end(), 0u);
    if (m == 2) {
      p = {1, 0};
      if (!(score(p) > score(desc) + 1e-9)) p = desc;
    } else {
      uint32_t st = 0;
      double best = -1e18;
      for (size_t i = 0; i < m; ++i) {
        double v = bprev[i];
        for (size_t j = 0; j < m; ++j) v += 0.05 * sim[i * m + j];
        if (v > best) { best = v; st = (uint32_t)i; }
      }
      std::vector<uint8_t> vis(m, 0);
      p.assign(1, st);
      vis[st] = 1;
      for (size_t step = 1; step < m; ++step) {
        const uint32_t cur = p.back();
        uint32_t nx = 0;
        double bs = -1e18;
        for (uint32_t j = 0; j < m; ++j) {
          if (vis[j]) continue;
          double v = sim[cur * m + j];
          if (p.size() >= 2) v += 0.5 * sim[p[p.size() - 2] * m + j];
          if (v > bs) { bs = v; nx = j; }
        }
        p.push_back(nx);
        vis[nx] = 1;
      }
      if (score(desc) > score(p)) p = desc;
      opt_h8_window(sim, m, 0, m - 1, bprev.data(), bnext.data(), p, q, m <= 250 ? 8 : 3);
    }
    mem.assign(ord.begin() + (long)base, ord.begin() + (long)(base + m));
    for (size_t i = 0; i < m; ++i) ord[base + i] = mem[p[i]];
  }
  std::vector<std::vector<std::pair<uint32_t, float>>>().swap(cvec);
  std::vector<float>().swap(cbuf);

  // 1-pass overlapping H8 seam polish (win_sz=96, stride=48, context +-8)
  for (size_t lo = 24; lo < N; lo += 48) {
    const size_t hi = std::min(N, lo + 96);
    const size_t m = hi - lo;
    if (m < 4) continue;
    const size_t ctx_lo = lo >= 8 ? lo - 8 : 0;
    const size_t ctx_hi = std::min(N, hi + 8);
    const size_t a0 = lo - ctx_lo, b0 = a0 + m - 1, M = ctx_hi - ctx_lo;
    build_window_sim(ord.data() + ctx_lo, M, uoff, ufid, idf, inv, occ, sim);
    p.resize(M);
    std::iota(p.begin(), p.end(), 0u);
    opt_h8_window(sim, M, a0, b0, nullptr, nullptr, p, q, 3);
    mem.assign(ord.begin() + (long)ctx_lo, ord.begin() + (long)ctx_hi);
    for (size_t i = a0; i <= b0; ++i) ord[ctx_lo + i] = mem[p[i]];
  }

  mem.assign(blk, blk + N);
  for (size_t i = 0; i < N; ++i) blk[i] = mem[ord[i]];
}
#endif  // W362_GLOBAL_KNN
#else
static void chain_features(const Page& p, std::vector<uint64_t>& f) {
  const size_t base = f.size();
  features(p, f);
  std::string_view t = p.text;
  for (size_t i = 0, cnt = 0; i < t.size() && cnt < 3000;) {
    if (!is_alpha(t[i])) { ++i; continue; }
    size_t j = i;
    while (j < t.size() && is_alpha(t[j])) ++j;
    if (j - i >= 5) {
      std::string w;
      for (size_t k = i; k < j && w.size() < 63; ++k) w += lower(t[k]);
      f.push_back(fnv_more(fnv_ch('w'), w));
      ++cnt;
    }
    i = j;
  }
  sort_u64(f.data() + base, f.size() - base);
  f.erase(std::unique(f.begin() + (long)base, f.end()), f.end());
}

void chain_clusters(const std::vector<Page>& pages, uint32_t* blk, const std::vector<uint32_t>& sizes) {
  const size_t N = std::accumulate(sizes.begin(), sizes.end(), size_t(0));
  if (N < 2) return;
  std::vector<uint64_t> fh;
  std::vector<uint32_t> fo(N + 1, 0);
  for (size_t i = 0; i < N; ++i) {
    chain_features(pages[blk[i]], fh);
    fo[i + 1] = (uint32_t)fh.size();
  }
  // idf over the clustered pages: df counts every occurrence; kept 2 <= df <= 20000
  std::vector<uint64_t> uh(fh);
  std::sort(uh.begin(), uh.end());
  std::vector<uint64_t> keys;
  std::vector<float> idf;
  for (size_t i = 0; i < uh.size();) {
    size_t j = i;
    while (j < uh.size() && uh[j] == uh[i]) ++j;
    if (j - i >= 2 && j - i <= 20000) { keys.push_back(uh[i]); idf.push_back((float)std::log((double)N / (double)(j - i))); }
    i = j;
  }
  std::vector<uint64_t>().swap(uh);
  const size_t NF = idf.size();
  std::vector<uint32_t> uoff(N + 1, 0), ufid;
  std::vector<float> inv(N, 0.0f);
  for (size_t i = 0; i < N; ++i) {
    double n2 = 0.0;
    for (uint32_t k = fo[i]; k < fo[i + 1]; ++k) {
      auto it = std::lower_bound(keys.begin(), keys.end(), fh[k]);
      if (it == keys.end() || *it != fh[k]) continue;
      const uint32_t f = (uint32_t)(it - keys.begin());
      ufid.push_back(f);
      n2 += (double)idf[f] * idf[f];
    }
    uoff[i + 1] = (uint32_t)ufid.size();
    inv[i] = n2 > 0.0 ? (float)(1.0 / std::sqrt(n2)) : 0.0f;
  }
  std::vector<uint64_t>().swap(fh);
  const size_t KC = sizes.size();
  std::vector<size_t> cs(KC + 1, 0);
  for (size_t c = 0; c < KC; ++c) cs[c + 1] = cs[c] + sizes[c];
  // cluster centroids: log(1 + count) x log(KC / cluster df), cluster df in 2..500
  std::vector<std::vector<std::pair<uint32_t, float>>> cvec(KC);
  std::vector<double> cinv(KC, 0.0);
  {
    std::vector<uint32_t> cdf(NF, 0), tmp;
    auto gather = [&](size_t c) {
      tmp.clear();
      for (size_t u = cs[c]; u < cs[c + 1]; ++u) tmp.insert(tmp.end(), ufid.begin() + uoff[u], ufid.begin() + uoff[u + 1]);
      std::sort(tmp.begin(), tmp.end());
    };
    for (size_t c = 0; c < KC; ++c) {
      gather(c);
      tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
      for (uint32_t f : tmp) ++cdf[f];
    }
    for (size_t c = 0; c < KC; ++c) {
      gather(c);
      double n2 = 0.0;
      for (size_t i = 0; i < tmp.size();) {
        size_t j = i;
        while (j < tmp.size() && tmp[j] == tmp[i]) ++j;
        const uint32_t f = tmp[i];
        if (cdf[f] >= 2 && cdf[f] <= 500) {
          const double v = std::log(1.0 + (double)(j - i)) * std::log((double)KC / (double)cdf[f]);
          cvec[c].push_back({f, (float)v});
          n2 += v * v;
        }
        i = j;
      }
      cinv[c] = n2 > 0.0 ? 1.0 / std::sqrt(n2) : 0.0;
    }
  }
  std::vector<float> cbuf(NF, 0.0f), sim, bprev, bnext;
  std::vector<std::pair<uint32_t, uint32_t>> occ;   // (feature, local page) of one cluster
  std::vector<uint32_t> p, q, desc, mem;
  constexpr int H = 8;
  const double kH[H + 1] = {0.0, 1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.09}, kB = 4.0;
  for (size_t c = 0; c < KC; ++c) {
    const size_t m = sizes[c];
    if (m < 2) continue;
    const size_t base = cs[c];
    sim.assign(m * m, 0.0f);
    occ.clear();
    for (size_t i = 0; i < m; ++i)
      for (uint32_t k = uoff[base + i]; k < uoff[base + i + 1]; ++k) occ.push_back({ufid[k], (uint32_t)i});
    std::sort(occ.begin(), occ.end());
    for (size_t a = 0; a < occ.size();) {
      size_t b = a;
      while (b < occ.size() && occ[b].first == occ[a].first) ++b;
      const float w2 = idf[occ[a].first] * idf[occ[a].first];
      for (size_t x = a; x < b; ++x)
        for (size_t y = x + 1; y < b; ++y) {
          sim[occ[x].second * m + occ[y].second] += w2;
          sim[occ[y].second * m + occ[x].second] += w2;
        }
      a = b;
    }
    for (size_t i = 0; i < m; ++i) {
      for (size_t j = 0; j < m; ++j) sim[i * m + j] *= inv[base + i] * inv[base + j];
      sim[i * m + i] = 0.0f;
    }
    bprev.assign(m, 0.0f);
    bnext.assign(m, 0.0f);
    for (int side = 0; side < 2; ++side) {
      const size_t o = side == 0 ? c - 1 : c + 1;
      if ((side == 0 && c == 0) || (side == 1 && c + 1 >= KC) || cinv[o] == 0.0) continue;
      for (const auto& kv : cvec[o]) cbuf[kv.first] = kv.second;
      for (size_t i = 0; i < m; ++i) {
        double d = 0.0;
        for (uint32_t k = uoff[base + i]; k < uoff[base + i + 1]; ++k) d += (double)idf[ufid[k]] * cbuf[ufid[k]];
        (side == 0 ? bprev : bnext)[i] = (float)(d * inv[base + i] * cinv[o]);
      }
      for (const auto& kv : cvec[o]) cbuf[kv.first] = 0.0f;
    }
    auto pw = [&](uint32_t a, uint32_t b, int h) { return kH[h] * sim[a * m + b]; };
    auto score = [&](const std::vector<uint32_t>& v) {
      double s = kB * (bprev[v[0]] + bnext[v[m - 1]]);
      for (size_t i = 0; i < m; ++i)
        for (int h = 1; h <= H; ++h)
          if (i + (size_t)h < m) s += pw(v[i], v[i + (size_t)h], h);
      return s;
    };
    auto cut = [&](size_t pos) {   // pairs across the gap pos | pos+1
      double s = 0.0;
      for (int h = 1; h <= H; ++h)
        for (int off = 0; off < h; ++off) {
          const int64_t l = (int64_t)pos - off, r = l + h;
          if (l >= 0 && r < (int64_t)m) s += pw(p[(size_t)l], p[(size_t)r], h);
        }
      return s;
    };
    auto ends = [&](size_t lo, size_t hi) {
      return (lo == 0 ? kB * bprev[p[0]] : 0.0) + (hi + 1 == m ? kB * bnext[p[m - 1]] : 0.0);
    };
    auto rev_delta = [&](size_t i, size_t j) {   // score change of reversing p[i..j]
      if (j - i < (size_t)H + 1) {
        const size_t lo = i >= (size_t)H ? i - (size_t)H : 0, hi = std::min(m - 1, j + (size_t)H);
        auto win = [&]() {
          double w = ends(lo, hi);
          for (size_t k = lo; k <= hi; ++k)
            for (int h = 1; h <= H; ++h)
              if (k + (size_t)h <= hi) w += pw(p[k], p[k + (size_t)h], h);
          return w;
        };
        const double b0 = win();
        std::reverse(p.begin() + (long)i, p.begin() + (long)j + 1);
        const double a0 = win();
        std::reverse(p.begin() + (long)i, p.begin() + (long)j + 1);
        return a0 - b0;
      }
      const double bef = (i > 0 ? cut(i - 1) : 0.0) + (j + 1 < m ? cut(j) : 0.0) + ends(i, j);
      std::reverse(p.begin() + (long)i, p.begin() + (long)j + 1);
      const double aft = (i > 0 ? cut(i - 1) : 0.0) + (j + 1 < m ? cut(j) : 0.0) + ends(i, j);
      std::reverse(p.begin() + (long)i, p.begin() + (long)j + 1);
      return aft - bef;
    };
    auto ins_gain = [&](uint32_t u, size_t j) {   // insert u at q[j] (q = p without u)
      const size_t nq = q.size();
      double add = 0.0, rem = 0.0;
      if (j == 0) { add += kB * bprev[u]; if (nq > 0) rem += kB * bprev[q[0]]; }
      if (j == nq) { add += kB * bnext[u]; if (nq > 0) rem += kB * bnext[q[nq - 1]]; }
      for (int h = 1; h <= H; ++h) {
        if (j >= (size_t)h) add += pw(q[j - (size_t)h], u, h);
        if (j + (size_t)h - 1 < nq) add += pw(u, q[j + (size_t)h - 1], h);
      }
      for (int d = 1; d <= H; ++d)
        for (int off = 1; off <= d; ++off)
          if (j >= (size_t)off) {
            const size_t l = j - (size_t)off, r = l + (size_t)d;
            if (r < nq) {
              rem += pw(q[l], q[r], d);
              if (d + 1 <= H) add += pw(q[l], q[r], d + 1);
            }
          }
      return add - rem;
    };
    desc.resize(m);
    std::iota(desc.begin(), desc.end(), 0u);
    if (m == 2) {
      p = {1, 0};
      if (!(score(p) > score(desc) + 1e-9)) p = desc;
    } else {
      // greedy nearest-neighbour chain from the page most similar to the previous cluster
      uint32_t st = 0;
      double best = -1e18;
      for (size_t i = 0; i < m; ++i) {
        double v = bprev[i];
        for (size_t j = 0; j < m; ++j) v += 0.05 * sim[i * m + j];
        if (v > best) { best = v; st = (uint32_t)i; }
      }
      std::vector<uint8_t> vis(m, 0);
      p.assign(1, st);
      vis[st] = 1;
      for (size_t step = 1; step < m; ++step) {
        const uint32_t cur = p.back();
        uint32_t nx = 0;
        double bs = -1e18;
        for (uint32_t j = 0; j < m; ++j) {
          if (vis[j]) continue;
          double v = sim[cur * m + j];
          if (p.size() >= 2) v += 0.5 * sim[p[p.size() - 2] * m + j];
          if (v > bs) { bs = v; nx = j; }
        }
        p.push_back(nx);
        vis[nx] = 1;
      }
      if (score(desc) > score(p)) p = desc;
      for (int pass = 0; pass < 8; ++pass) {
        bool improved = false;
        for (size_t i = 0; i + 1 < m; ++i)
          for (size_t j = i + 1; j < m; ++j)
            if (rev_delta(i, j) > 1e-7) {
              std::reverse(p.begin() + (long)i, p.begin() + (long)j + 1);
              improved = true;
            }
        for (size_t i = 0; i < m; ++i) {
          const uint32_t u = p[i];
          q = p;
          q.erase(q.begin() + (long)i);
          const double cur = ins_gain(u, i);
          size_t bj = i;
          double bg = cur;
          for (size_t j = 0; j <= q.size(); ++j) {
            if (j == i) continue;
            const double g = ins_gain(u, j);
            if (g > bg + 1e-7) { bg = g; bj = j; }
          }
          q.insert(q.begin() + (long)bj, u);
          p.swap(q);
          if (bj != i) improved = true;
        }
        if (!improved) break;
      }
    }
    mem.assign(blk + base, blk + base + m);
    for (size_t i = 0; i < m; ++i) blk[base + i] = mem[p[i]];
  }
}
#endif  // W357_LOO_DIST

}  // namespace ordx

int page_class(const Page& p) {
  int c = base_class(p);
  int g;
  int64_t v;
  if (c == 0 && calendar_key(p.title, g, v)) return kCalendar;
  if (c == 0 && project_title(p.title)) return kProject;
  return c;
}

OrderResult compute_order(const std::vector<Page>& pages, const OrderOptions& opt) {
  OrderResult r;
  if (opt.residual) {
    if (opt.residual_decoder && opt.residual_decoder(pages, *opt.residual, r)) return r;
    r = OrderResult();
    r.error = "residual not used; searched instead";
  }
  read_knobs();
  Prepared P;
  prepare(pages, true, P);
  int64_t thr = opt.join_threshold >= 0 ? opt.join_threshold
                : g_knobs.thr >= 0          ? g_knobs.thr
                                            : kDefaultThreshold;
  Search S = search_order(P.V, P.is_project, thr, opt.verbose);
  if (!g_knobs.axis_seq) chain_core_sat(P, pages, S);
  std::vector<uint8_t> excluded(P.U.cls.size(), 0);
  std::string err = r.error;
  r = assemble(P.U, P.normal_units, S.cl, S.axis, S.n_split, S.n_split, excluded, pages.size());
  r.error = err;
  r.threshold = thr;
  if (opt.orig_ids) {
    // w175 + w202: apply the original's article order (cmix-neif-2.0, decoded from
    // src/readalike_prepr/data/new_article_order by orig_order.cpp) to both the normal
    // block [normal, calendar) and the project/namespace block [project, disambig), then
    // place the calendar block at orig_cal_at inside normal (as in cmix-neif-2.0's
    // article_reorder.h; meta_page_index already maps [normal, census) to page + orig_extra
    // when bounds.calendar == normal + orig_cal_at).
    std::vector<std::pair<uint64_t, uint32_t>> rank;
    rank.reserve(opt.orig_ids->size());
    for (size_t i = 0; i < opt.orig_ids->size(); ++i) rank.push_back({(*opt.orig_ids)[i], (uint32_t)i});
    std::sort(rank.begin(), rank.end());
    const uint32_t kNone = UINT32_MAX;
    auto reorder_block = [&](size_t from, size_t to, std::vector<uint32_t>* ranks) -> size_t {
      auto b = r.order.begin() + (long)from, e = r.order.begin() + (long)to;
      std::vector<std::pair<uint32_t, uint32_t>> kv;
      kv.reserve(to - from);
      for (auto it = b; it != e; ++it) {
        auto ri = std::lower_bound(rank.begin(), rank.end(), std::make_pair(pages[*it].id, 0u));
        uint32_t k = ri != rank.end() && ri->first == pages[*it].id ? ri->second : kNone;
        kv.push_back({k, (uint32_t)(it - b)});
      }
      std::sort(kv.begin(), kv.end());  // rank, then our position (unranked: our order)
      std::vector<uint32_t> blk(b, e);
      size_t ranked = 0;
      for (size_t i = 0; i < kv.size(); ++i) {
        b[(long)i] = blk[kv[i].second];
        ranked += kv[i].first != kNone;
        if (ranks && kv[i].first != kNone) ranks->push_back(kv[i].first);
      }
      return ranked;
    };
    std::vector<uint32_t> nrank;   // ranks of the placed normal pages, ascending
    r.orig_ranked = reorder_block(r.bounds.normal, r.bounds.calendar, &nrank);
    if (opt.orig_clusters && !opt.orig_clusters->empty()) {
      // w221: the original's clusters as runs of the ranked pages (pages it ranks that are not
      // in our normal block are missing from their run; empty runs are dropped).  Runs stay in
      // the first orig_ranked pages.  The calendar placement below (w202) counts positions; on
      // enwik9 it falls between two clusters, so no page crosses it (checked in work/w221m).
      std::vector<uint32_t> end_rank;   // cumulative cluster ends in rank space
      uint32_t acc = 0;
      for (uint32_t s : *opt.orig_clusters) end_rank.push_back(acc += s);
      std::vector<uint32_t> runs;
      size_t prev = SIZE_MAX;
      for (uint32_t k : nrank) {
        const size_t c = (size_t)(std::upper_bound(end_rank.begin(), end_rank.end(), k) - end_rank.begin());
        if (c != prev) runs.push_back(0);
        ++runs.back();
        prev = c;
      }
      if (acc == opt.orig_ids->size()) ordx::chain_clusters(pages, r.order.data() + r.bounds.normal, runs);
    }
    reorder_block(r.bounds.project, r.bounds.disambig, nullptr);
    if (opt.orig_cal_at > 0 && opt.orig_cal_at < r.bounds.calendar - r.bounds.normal &&
        r.bounds.census > r.bounds.calendar) {
      auto rev = [&](size_t lo, size_t hi) {
        while (lo + 1 < hi) std::swap(r.order[lo++], r.order[--hi]);
      };
      size_t dst = r.bounds.normal + opt.orig_cal_at;
      rev(dst, r.bounds.calendar);
      rev(r.bounds.calendar, r.bounds.census);
      rev(dst, r.bounds.census);
      r.bounds.calendar = dst;
    }
  }
  return r;
}

}  // namespace pages
