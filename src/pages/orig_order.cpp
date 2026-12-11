// orig_order.cpp - the article order of cmix-neif-2.0 on enwik9 (compressor only).
//
// Adopted code (GPL-3.0, this repository is GPL-3: LICENSE, NOTICE.md), w175:
//   cmix-neif-2.0 src/readalike_prepr/order_codec.h   feature extraction (Extractor),
//       IDF, the cluster vote (ORDV3Vote), the residual head, DecodeOrderV3; its notice:
//       "The base order is the fx2-cmix article order (Byron Knoll; inherited through
//       cmix-lex in the revision of Kaido Orav's fxcm_v26 archive).  The page classes
//       and their detection strings follow the manual sort step of that pipeline."
//   cmix-neif-2.0 src/readalike_prepr/cmtidx_transform.h   the comment-index page
//       encoder (their features are read after it, so it is needed to decode)
//   cmix-neif-2.0 src/readalike_prepr/page_stream.h   page_find
//   cmix-neif-2.0 src/preprocess/hd_cm.h + dict_derive.cpp   the hd_cm reader ("the squash
//       table with its interpolation, stretch as its inverse, the binary arithmetic
//       coder and the counter rate 1/(n + 1.5) follow lpaq1 by Matt Mahoney (GPL)"),
//       ReadVarint, SortU64, SortByScore
//   cmix-neif-2.0 src/readalike_prepr/article_reorder.h   unit numbering (STARLIT /
//       fx2-cmix / cmix-lex lineage)
//   data: orig_order_data.h (their residual file, verbatim)
// Changes: streaming over the input in memory instead of files, std::vector instead of
// malloc, unit -> page id directly (the u-th non-redirect page), the class blocks and the
// final assembly are left to our own order (enc_order.cpp uses the ranks of the normal
// articles only).  Any inconsistency returns false and our own order stands.
#include "pages.h"

#if PAGES_ORIG_ORDER
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "orig_order_data.h"

namespace pages {
namespace {

// ------------------------------------------------ page_stream.h / dict_derive.cpp helpers
long page_find(const char* h, long n, long from, const char* nd, long m) {
  if (from < 0) from = 0;
  if (m <= 0) return from <= n ? from : -1;
  while (from + m <= n) {
    const char* p = (const char*)memchr(h + from, nd[0], (size_t)(n - from - m + 1));
    if (!p) return -1;
    long i = (long)(p - h);
    if (memcmp(h + i, nd, (size_t)m) == 0) return i;
    from = i + 1;
  }
  return -1;
}
const void* mem_mem(const void* h, size_t n, const void* nd, size_t m) {
  long r = page_find((const char*)h, (long)n, 0, (const char*)nd, (long)m);
  return r < 0 ? nullptr : (const char*)h + r;
}

uint64_t ReadVarint(const uint8_t* p, size_t& pos, size_t len) {
  uint64_t x = 0; int sh = 0;
  for (;;) {
    if (pos >= len || sh > 63) return ~0ull;
    uint8_t b = p[pos++];
    x |= (uint64_t)(b & 0x7F) << sh;
    if (!(b & 0x80)) return x;
    sh += 7;
  }
}
}  // namespace
// SortU64 and the hd_cm reader below are shared with dict/hint_codec.cpp (w250), which declares them.
void SortU64(uint64_t* a, size_t n) {
  struct { size_t lo, hi; } stk[128];
  int sp = 0;
  stk[sp].lo = 0; stk[sp].hi = n; ++sp;
  while (sp) {
    --sp;
    size_t lo = stk[sp].lo, hi = stk[sp].hi;
    while (hi - lo > 16) {
      size_t mid = lo + (hi - lo) / 2;
      if (a[mid] < a[lo]) { uint64_t t = a[mid]; a[mid] = a[lo]; a[lo] = t; }
      if (a[hi - 1] < a[mid]) {
        uint64_t t = a[hi - 1]; a[hi - 1] = a[mid]; a[mid] = t;
        if (a[mid] < a[lo]) { t = a[mid]; a[mid] = a[lo]; a[lo] = t; }
      }
      uint64_t piv = a[mid];
      size_t i = lo, j = hi - 1;
      for (;;) {
        while (a[i] < piv) ++i;
        while (piv < a[j]) --j;
        if (i >= j) break;
        uint64_t t = a[i]; a[i] = a[j]; a[j] = t;
        ++i; --j;
      }
      if (j + 1 - lo < hi - (j + 1)) { stk[sp].lo = j + 1; stk[sp].hi = hi; ++sp; hi = j + 1; }
      else { stk[sp].lo = lo; stk[sp].hi = j + 1; ++sp; lo = j + 1; }
    }
    for (size_t i = lo + 1; i < hi; ++i) {
      uint64_t v = a[i]; size_t j = i;
      while (j > lo && v < a[j - 1]) { a[j] = a[j - 1]; --j; }
      a[j] = v;
    }
  }
}
namespace {
// a[0..n) by score[a[i]] descending, then a[i] ascending (a total order: any sort gives it)
const int64_t* g_score;
int cmp_score(const void* x, const void* y) {
  const uint32_t a = *(const uint32_t*)x, b = *(const uint32_t*)y;
  if (g_score[a] != g_score[b]) return g_score[a] > g_score[b] ? -1 : 1;
  return (a > b) - (a < b);
}
void SortByScore(uint32_t* a, uint32_t n, const int64_t* score) {
  g_score = score;
  qsort(a, n, sizeof(uint32_t), cmp_score);
}

}  // namespace
// ------------------------------------------------ hd_cm reader (hd_cm.h, dict_derive.cpp)
namespace hdcm {
const int kIn = 8, kTabBits = 16;
struct Cm {
  uint32_t t[1 << kTabBits];
  int32_t w[32][kIn + 1];
  int st[kIn + 1];
  uint32_t ix[kIn];
  int n, lim, lr;
  uint32_t x1, x2, x;
  const uint8_t* p;
  const uint8_t* end;
};
int16_t g_stretch[4096];
int Squash(int d) {
  static const int16_t T[33] = {1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546,
      2047, 2549, 2994, 3348, 3607, 3785, 3901, 3975, 4024, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094};
  if (d > 2047) d = 2047;
  if (d < -2047) d = -2047;
  int w = d & 127;
  d = (d >> 7) + 16;
  return (T[d] * (128 - w) + T[d + 1] * w + 64) >> 7;
}
void Init(Cm* c, const uint8_t* buf, size_t len, int lim, int lr) {
  int pi = 0;
  for (int x = -2047; x <= 2047; ++x) {
    int v = Squash(x);
    for (int i = pi; i <= v; ++i) g_stretch[i] = (int16_t)x;
    pi = v + 1;
  }
  for (int i = pi; i < 4096; ++i) g_stretch[i] = 2047;
  for (int i = 0; i < (1 << kTabBits); ++i) c->t[i] = 0x80000000u;
  for (int s = 0; s < 32; ++s)
    for (int i = 0; i <= kIn; ++i) c->w[s][i] = 19661;
  c->n = 0; c->lim = lim; c->lr = lr;
  c->x1 = 0; c->x2 = 0xffffffffu; c->x = 0;
  c->p = buf; c->end = buf + len;
  for (int i = 0; i < 4; ++i) c->x = (c->x << 8) | (c->p < c->end ? *c->p++ : 0);
}
inline void Ctx(Cm* c, int i, uint32_t h) {
  h = (h + (uint32_t)i * 0x9E3779B1u) * 0x85EBCA6Bu;
  c->ix[i] = h >> (32 - kTabBits);
  if (i >= c->n) c->n = i + 1;
}
int Code(Cm* c, int pr) {
  const uint32_t xmid = c->x1 + (uint32_t)(((uint64_t)(c->x2 - c->x1) * (uint32_t)pr) >> 12);
  int y = c->x <= xmid;
  y ? (c->x2 = xmid) : (c->x1 = xmid + 1);
  while (((c->x1 ^ c->x2) & 0xff000000u) == 0) {
    c->x1 <<= 8; c->x2 = (c->x2 << 8) | 255;
    c->x = (c->x << 8) | (c->p < c->end ? *c->p++ : 0);
  }
  return y;
}
void Perm(Cm* c, uint32_t* r, uint32_t n) {
  std::vector<uint8_t> used(n, 0);
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t lo = 0, hi = n - i;
    while (hi - lo > 1) {
      const uint32_t mid = lo + (hi - lo) / 2;
      if (Code(c, (int)(((uint64_t)(hi - mid) << 12) / (hi - lo)))) lo = mid;
      else hi = mid;
    }
    uint32_t j = 0;
    for (;; ++j) if (!used[j] && !lo--) break;
    r[i] = j; used[j] = 1;
  }
}
int Bit(Cm* c, int ws) {
  const int n = c->n;
  int64_t dot = 0;
  for (int i = 0; i < n; ++i) {
    c->st[i] = g_stretch[c->t[c->ix[i]] >> 20];
    dot += (int64_t)c->st[i] * c->w[ws][i];
  }
  c->st[n] = 256;
  dot += (int64_t)256 * c->w[ws][n];
  int pr = Squash((int)(dot >> 16));
  if (pr < 1) pr = 1;
  if (pr > 4095) pr = 4095;
  int y = Code(c, pr);
  const int err = ((y << 12) - pr) * c->lr;
  for (int i = 0; i <= n; ++i) c->w[ws][i] += (c->st[i] * err) >> 14;
  for (int i = 0; i < n; ++i) {
    uint32_t& e = c->t[c->ix[i]];
    int p = (int)(e >> 16), k = (int)(e & 255);
    p += ((y ? 65535 : 0) - p) * 2 / (2 * k + 3);
    if (k < c->lim) ++k;
    e = ((uint32_t)p << 16) | (uint32_t)k;
  }
  c->n = 0;
  return y;
}
inline uint32_t K(uint32_t h, uint32_t v) { return (h ^ v) * 16777619u + 0x9E37u; }
inline int Lg(uint64_t x, int cap) { int r = 0; while (x) { ++r; x >>= 1; } return r > cap ? cap : r; }
inline int R8(int64_t a, int64_t b) {
  if (a <= 0) return 0;
  int64_t v = 8 * b / a;
  return 1 + (v > 7 ? 7 : (int)v);
}
int Bits(Cm* c, int nb, uint32_t base) {
  int r = 1;
  for (int b = nb - 1; b >= 0; --b) {
    Ctx(c, 0, K(base, (uint32_t)r));
    r = r * 2 + Bit(c, 31);
  }
  return r - (1 << nb);
}
int Rank(Cm* c, int kmax, int nbesc, uint32_t a, uint32_t b, uint32_t d, int ws0) {
  for (int i = 0; i < kmax; ++i) {
    Ctx(c, 0, K(a, i)); Ctx(c, 1, K(b, i)); Ctx(c, 2, K(d, i));
    if (!Bit(c, ws0 + (i < 7 ? i : 7))) return i;
  }
  return kmax + Bits(c, nbesc, 7);
}
}  // namespace hdcm
namespace {

// ------------------------------------------------ order_codec.h
int64_t IlnQ57(uint64_t x) {
  static const int64_t LN2_Q57 = 99893036290645744LL;
  static const int64_t LN1P_Q62[53] = { 0LL,
    1869877770022571008LL,1029067995697975552LL,543178378744478080LL,279581720803300544LL,
    141909228037287936LL,71500440275001120LL,35888788270063140LL,17979305495762816LL,
    8998414598213862LL,4501402034722952LL,2251250236762820LL,1125762490254678LL,
    562915596478891LL,281466387125573LL,140735340915370LL,70368207312213LL,
    35184237871787LL,17592152490069LL,8796084633611LL,4398044413953LL,
    2199022731264LL,1099511496704LL,549755781120LL,274877898752LL,
    137438951424LL,68719476224LL,34359738240LL,17179869152LL,
    8589934584LL,4294967294LL,2147483648LL,1073741824LL,
    536870912LL,268435456LL,134217728LL,67108864LL,
    33554432LL,16777216LL,8388608LL,4194304LL,
    2097152LL,1048576LL,524288LL,262144LL,
    131072LL,65536LL,32768LL,16384LL,
    8192LL,4096LL,2048LL,1024LL };
  int k = 63; while (!((x >> k) & 1)) --k;
  uint64_t m = x << (62 - k);
  uint64_t r = 1ULL << 62; int64_t acc = 0;
  for (int j = 1; j <= 52; ++j) {
    uint64_t t = r + (r >> j);
    if (t <= m) { r = t; acc += LN1P_Q62[j]; }
  }
  return (int64_t)k * LN2_Q57 + ((acc + 16) >> 5);
}
int64_t Idf(uint64_t n, uint64_t df) {
  int64_t d = IlnQ57(n) - IlnQ57(df);
  return (d + (1LL << 48)) >> 49;
}
uint64_t Fnv1a(uint8_t type, const char* s, size_t len) {
  uint64_t h = 1469598103934665603ULL ^ type;
  h *= 1099511628211ULL;
  for (size_t i = 0; i < len; ++i) { h ^= (uint8_t)s[i]; h *= 1099511628211ULL; }
  return h;
}
void StripSpan(const char*& a, const char*& b) {
  while (a < b && (uint8_t)*a <= ' ') ++a;
  while (b > a && (uint8_t)b[-1] <= ' ') --b;
}
inline bool IsAlphaA(char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
inline bool IsAlnumA(char c) { return IsAlphaA(c) || (c >= '0' && c <= '9'); }
const size_t ORD_LEADCHARS = 600;
const int ORD_MAXCW = 160;
#define ORD_TEXT_OPEN "      <text xml:space=\"preserve\">"
const char kRedir[] = "#REDIRECT\0#redirect\0#Redirect\0#REdirect\0{{softredirect";
const char kCen[] =
  "According to the [[United States Census Bureau]],\0"
  "According to the [[U.S. Census Bureau]],\0"
  "As of the [[2000]] census,\0"
  "According to the [[2000]] census, \0"
  "According to the [[United States Census Bureau|U.S. Census Bureau]],\0"
  "According to the [[US Census Bureau]], \0"
  "According to the U.S. Census,\0"
  "As of the 2000 \0"
  "As of the census of 2000,";
bool IsRedirLine(const char* s, size_t n) {
  if (n < 33 || memcmp(s, ORD_TEXT_OPEN, 33)) return false;
  for (const char* w = kRedir; w < kRedir + sizeof kRedir; ) {
    const size_t l = strlen(w);
    if (n - 33 >= l && !memcmp(s + 33, w, l)) return true;
    w += l + 1;
  }
  return false;
}
const char kKalTxt[] =
  "January\0February\0March\0April\0May\0June\0July\0August\0September\0"
  "October\0November\0December\0Deaths in \0Births in \0 century\0 millennium";
bool KalNum(const char* p, size_t m, int64_t* v) {
  if (m == 0 || m > 6) return false;
  int64_t x = 0;
  for (size_t i = 0; i < m; ++i) {
    if (p[i] < '0' || p[i] > '9') return false;
    x = x * 10 + (p[i] - '0');
  }
  *v = x;
  return true;
}
inline int64_t KalMk(int64_t g, int64_t v) { return (g << 32) | (int64_t)(uint32_t)(v + (1 << 30)); }
int64_t KalKey(const char* s, size_t n) {
  int64_t v;
  const char* w = kKalTxt;
  for (int mo = 0; mo < 12; ++mo) {
    const size_t l = strlen(w);
    if (n >= l && memcmp(s, w, l) == 0) {
      if (n == l) return KalMk(5, mo);
      if (s[l] != ' ' || !KalNum(s + l + 1, n - l - 1, &v)) return -1;
      if (n - l - 1 <= 2) return KalMk(4, (mo + 1) * 32 + v);
      if (n - l - 1 == 4) return KalMk(6, v * 16 + mo);
      return -1;
    }
    w += l + 1;
  }
  if (n > 10 && (memcmp(s, w, 10) == 0 || memcmp(s, w + 11, 10) == 0))
    return (n <= 14 && KalNum(s + 10, n - 10, &v)) ? KalMk(7, 2 * v + (s[0] == 'B')) : -1;
  const bool bc = n > 3 && s[n - 3] == ' ' && s[n - 2] == 'B' && s[n - 1] == 'C';
  const size_t m = bc ? n - 3 : n;
  size_t i = 0;
  while (i < m && s[i] >= '0' && s[i] <= '9') ++i;
  if (i == 0 || !KalNum(s, i, &v)) return -1;
  const int64_t sv = bc ? -2 * v - 1 : 2 * v;
  if (i == m) return i <= 4 ? KalMk(0, sv) : -1;
  if (i + 1 == m && s[i] == 's' && s[i - 1] == '0') return KalMk(1, sv);
  if (m - i > 2 && ((s[i] == 's' && s[i + 1] == 't') || (s[i] == 'n' && s[i + 1] == 'd') ||
                    (s[i] == 'r' && s[i + 1] == 'd') || (s[i] == 't' && s[i + 1] == 'h'))) {
    const char* r = s + i + 2;
    const size_t rl = m - i - 2;
    if (rl == 8 && memcmp(r, w + 22, 8) == 0) return KalMk(2, sv);
    if (rl == 11 && memcmp(r, w + 31, 11) == 0) return KalMk(3, sv);
  }
  return -1;
}

struct PageScan {
  bool is_redirect = false;
  int klass = 0;
  int64_t kal = -1;
};

struct Extractor {
  bool in_page = false, in_text = false;
  bool f_cen = false, f_dis = false, f_geo = false, f_hnd = false;
  bool f_img = false, f_distitle = false, redirect = false;
  int n_links = 0;
  std::vector<uint64_t> fa;
  size_t p0 = 0;
  int n_cw = 0;
  size_t lead_used = 0;
  int64_t kal = -1;
  long id = -1;   // w175: the page id (first <id> of the page, as article_reorder.h loadFile)

  void Push(uint64_t h) { fa.push_back(h); }

  void Title(const char* a, const char* b) {
    size_t n = (size_t)(b - a);
    kal = KalKey(a, n);
    if (n >= 6 && memcmp(a, "Image:", 6) == 0) f_img = true;
    for (size_t i = 0; i + 16 <= n; ++i)
      if (memcmp(a + i, "(disambiguation)", 16) == 0) { f_distitle = true; break; }
    char buf[64];
    size_t i = 0;
    while (i < n) {
      while (i < n && !IsAlnumA(a[i])) ++i;
      size_t s = i;
      while (i < n && IsAlnumA(a[i])) ++i;
      size_t len = i - s;
      if (len >= 2) {
        if (len > 63) len = 63;
        for (size_t t = 0; t < len; ++t) {
          char c = a[s + t];
          buf[t] = (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c;
        }
        Push(Fnv1a('W', buf, len));
      }
    }
  }

  void LeadLine(const char* s, size_t n) {
    if (lead_used >= ORD_LEADCHARS) return;
    size_t budget = ORD_LEADCHARS - lead_used;
    size_t m = (n < budget) ? n : budget;
    for (size_t i = 0; i + 2 <= m; ) {
      const char* hit = (const char*)mem_mem(s + i, m - i, "[[", 2);
      if (!hit) break;
      size_t a = (size_t)(hit - s) + 2, b = a;
      while (b < m && b - a < 81 && s[b] != ']' && s[b] != '|' && s[b] != ':' && s[b] != '#') ++b;
      size_t rl = b - a;
      if (rl >= 1 && rl <= 80 && b < m && (s[b] == ']' || s[b] == '|')) {
        const char* x = s + a; const char* y = s + b;
        StripSpan(x, y);
        size_t len = (size_t)(y - x);
        if (len) { if (len > 60) len = 60; Push(Fnv1a('l', x, len)); }
        i = b + 1;
      } else i = a - 1;
    }
    char buf[64];
    size_t i = 0;
    while (i < m && n_cw < ORD_MAXCW) {
      while (i < m && !IsAlphaA(s[i])) ++i;
      size_t st = i;
      while (i < m && IsAlphaA(s[i])) ++i;
      size_t len = i - st;
      if (len >= 5) {
        if (len > 63) len = 63;
        for (size_t t = 0; t < len; ++t) {
          char c = s[st + t];
          buf[t] = (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c;
        }
        Push(Fnv1a('w', buf, len));
        ++n_cw;
      }
    }
    lead_used += m;
  }

  void FlagsLine(const char* s, size_t n) {
    if (!f_cen)
      for (const char* w = kCen; w < kCen + sizeof kCen; ) {
        const size_t l = strlen(w);
        if (mem_mem(s, n, w, l)) { f_cen = true; break; }
        w += l + 1;
      }
    if (!f_hnd && mem_mem(s, n, "{{hndis", 7)) f_hnd = true;
    if (!f_geo && mem_mem(s, n, "{{geodis}}", 10)) f_geo = true;
    if (!f_dis) {
      for (size_t i = 0; i + 7 <= n; ++i) {
        if (s[i] == '{' && s[i+1] == '{' && (s[i+2] == 'D' || s[i+2] == 'd')
            && i + 6 <= n && memcmp(s + i + 3, "isam", 4) == 0) {
          size_t j = i + 7;
          while (j < n && s[j] != '}') ++j;
          if (j + 1 < n && s[j] == '}' && s[j+1] == '}') { f_dis = true; break; }
          i = j;
        }
      }
    }
  }

  void FeatsLine(const char* s, size_t n) {
    for (size_t i = 0; i + 11 <= n; ) {
      const char* hit = (const char*)mem_mem(s + i, n - i, "[[Category:", 11);
      if (!hit) break;
      size_t a = (size_t)(hit - s) + 11, b = a;
      while (b < n && b - a < 120 && s[b] != ']' && s[b] != '|' && s[b] != '#') ++b;
      if (b > a) {
        const char* x = s + a; const char* y = s + b;
        StripSpan(x, y);
        Push(Fnv1a('C', x, (size_t)(y - x)));
      }
      i = (b > a) ? b : a;
    }
    for (size_t i = 0; i + 3 <= n; ) {
      const char* hit = (const char*)mem_mem(s + i, n - i, "{{", 2);
      if (!hit) break;
      size_t a = (size_t)(hit - s) + 2;
      if (a >= n || !((s[a] >= 'A' && s[a] <= 'Z') || (s[a] >= 'a' && s[a] <= 'z'))) {
        i = (size_t)(hit - s) + 1;
        continue;
      }
      size_t b = a + 1;
      while (b < n && b - a < 61 && s[b] != '}' && s[b] != '|') ++b;
      const char* x = s + a; const char* y = s + b;
      StripSpan(x, y);
      const char* z = x;
      while (z < y && *z != '{') ++z;
      size_t len = (size_t)(z - x);
      if (len > 40) len = 40;
      if (len) {
        char buf[40];
        for (size_t t = 0; t < len; ++t) {
          char c = x[t];
          buf[t] = (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c;
        }
        Push(Fnv1a('T', buf, len));
      }
      i = b;
    }
    for (size_t i = 0; i + 2 <= n && n_links < 200; ) {
      const char* hit = (const char*)mem_mem(s + i, n - i, "[[", 2);
      if (!hit) break;
      size_t a = (size_t)(hit - s) + 2, b = a;
      while (b < n && b - a < 81 && s[b] != ']' && s[b] != '|' && s[b] != ':' && s[b] != '#') ++b;
      size_t rl = b - a;
      if (rl >= 1 && rl <= 80 && b < n && (s[b] == ']' || s[b] == '|')) {
        const char* x = s + a; const char* y = s + b;
        StripSpan(x, y);
        size_t len = (size_t)(y - x);
        if (len) {
          if (len > 60) len = 60;
          Push(Fnv1a('L', x, len));
          ++n_links;
        }
        i = b + 1;
      } else {
        i = a - 1;
      }
    }
  }

  bool Line(const char* s, size_t n, PageScan* out) {
    if (n >= 8 && memcmp(s, "  <page>", 8) == 0) {
      in_page = true; in_text = false;
      f_cen = f_dis = f_geo = f_hnd = f_img = f_distitle = redirect = false;
      n_links = 0; fa.resize(p0);
      n_cw = 0; lead_used = 0;
      kal = -1; id = -1;
      return false;
    }
    if (!in_page) return false;
    if (n >= 9 && memcmp(s, "  </page>", 9) == 0) {
      in_page = false;
      out->is_redirect = redirect;
      out->kal = kal;
      int k = 0;
      bool dis = f_distitle || f_dis || f_hnd || f_geo;
      if (f_cen) k = 1;
      if (f_img) k = 2;
      if (dis)   k = 3;
      if (f_geo) k = 4;
      if (f_hnd) k = 5;
      out->klass = k;
      SortU64(fa.data() + p0, fa.size() - p0);
      size_t w = p0;
      for (size_t i = p0; i < fa.size(); ++i)
        if (w == p0 || fa[i] != fa[w - 1]) fa[w++] = fa[i];
      fa.resize(w);
      return true;
    }
    if (id < 0)
      if (const char* t = (const char*)mem_mem(s, n, "<id>", 4)) id = atol(t + 4);
    if (IsRedirLine(s, n)) redirect = true;
    if (const char* t = (const char*)mem_mem(s, n, "<title>", 7)) {
      const char* e = (const char*)mem_mem(t + 7, n - (size_t)(t + 7 - s), "</title>", 8);
      if (e) Title(t + 7, e);
    }
    bool text_open = n >= 33 && memcmp(s, ORD_TEXT_OPEN, 33) == 0;
    if (text_open) in_text = true;
    if (in_text) {
      FlagsLine(s, n);
      const char* e = (const char*)mem_mem(s, n, "</text>", 7);
      size_t from = text_open ? 33 : 0;
      size_t to = e ? (size_t)(e - s) : n;
      if (to > from) LeadLine(s + from, to - from);
      if (e) in_text = false;
    }
    FeatsLine(s, n);
    return false;
  }
};

const int   ORDV3_DFMAX = 175;
const int   ORDV3_AXISK = 8;
const int   ORDV3_AXISW = 2;
const int   ORDV3_NORMK = 16;
const int64_t ORDV3_R_ESC = 4096;
const int64_t ORDV4_TAG = 0x1FFFFE;

struct ORDV3Vote {
  int32_t nrun = 0, nt = 0;
  std::vector<int64_t> clscore, smear;
  std::vector<int32_t> clstamp, smstamp, axis_of_seq, fill, cltouch;
  const int32_t* seq_of_axis = nullptr;

  bool Init(int32_t nr, const int32_t* starts) {
    nrun = nr;
    const size_t m = (size_t)nrun + 2;
    clscore.assign(m, 0); smear.assign(m, 0);
    clstamp.assign(m, -1); smstamp.assign(m, -1); axis_of_seq.assign(m, -1);
    fill.assign(m, 0); cltouch.assign(m, 0);
    for (int32_t a = 0; a < nrun; ++a) {
      int32_t s = starts[a];
      if (s < 0 || s >= nrun || axis_of_seq[s] != -1) return false;
      axis_of_seq[s] = a;
    }
    seq_of_axis = starts;
    return true;
  }
  void Score(int32_t t, const uint64_t* nfeat, size_t nn, const int32_t* post,
             const uint32_t* poff, const int64_t* idf, const int32_t* clus_of_dense, int32_t n_seen) {
    nt = 0;
    for (size_t i = 0; i < nn; ++i) {
      int32_t f = (int32_t)nfeat[i];
      int64_t w = idf[f];
      if (w <= 0) continue;
      for (uint32_t k = poff[f]; k < poff[f + 1]; ++k) {
        int32_t j = post[k];
        if (j >= t) break;
        int32_t cs = clus_of_dense[j];
        if (clstamp[cs] != t) { clstamp[cs] = t; clscore[cs] = 0; cltouch[nt++] = cs; }
        clscore[cs] += w;
      }
    }
    if (nt) {
      const int32_t nbase = nt;
      for (int32_t bi = 0; bi < nbase; ++bi) {
        int32_t cs = cltouch[bi];
        int32_t a = axis_of_seq[cs];
        int64_t w = (clscore[cs] * ORDV3_AXISW) >> 4;
        for (int d = 1; d <= ORDV3_AXISK && w > 0; ++d, w >>= 1) {
          for (int sgn = -1; sgn <= 1; sgn += 2) {
            int32_t ax = a + sgn * d;
            if (ax < 0 || ax >= nrun) continue;
            int32_t nb = seq_of_axis[ax];
            if (nb >= n_seen) continue;
            if (clstamp[nb] != t) { clstamp[nb] = t; clscore[nb] = 0; cltouch[nt++] = nb; }
            if (smstamp[nb] != t) { smstamp[nb] = t; smear[nb] = 0; }
            smear[nb] += w;
          }
        }
      }
      for (int32_t k = 0; k < nt; ++k) {
        int32_t cs = cltouch[k];
        if (smstamp[cs] == t) { clscore[cs] += smear[cs]; smstamp[cs] = -1; }
      }
    }
    for (int32_t k = 0; k < nt; ++k) {
      int32_t cs = cltouch[k];
      clscore[cs] = clscore[cs] * 64 / (fill[cs] + ORDV3_NORMK);
    }
  }
  void Commit(int32_t cl) { ++fill[cl]; }
  void Recent(int32_t t, const int32_t* clus_of_dense) {
    if (t == 0) return;
    int64_t mx = 0;
    for (int32_t k = 0; k < nt; ++k) if (clscore[cltouch[k]] > mx) mx = clscore[cltouch[k]];
    const int32_t p1 = clus_of_dense[t - 1];
    Add(p1, mx * 3 / 16);
    if (t > 1 && clus_of_dense[t - 2] != p1) Add(clus_of_dense[t - 2], mx * 2 / 16);
  }
  void Add(int32_t c, int64_t b) {
    bool have = false;
    for (int32_t k = 0; k < nt; ++k) if (cltouch[k] == c) { have = true; break; }
    if (!have) { cltouch[nt++] = c; clscore[c] = 0; }
    clscore[c] += b > 1 ? b : 1;
  }
};

int64_t OrdSym(hdcm::Cm* cm, const ORDV3Vote& V, int32_t n_seen, int64_t prev, int nf) {
  using namespace hdcm;
  int64_t s1 = 0, s2 = 0, s3 = 0;
  for (int32_t k = 0; k < V.nt; ++k) {
    const int64_t v = V.clscore[V.cltouch[k]];
    if (v > s1) { s3 = s2; s2 = s1; s1 = v; }
    else if (v > s2) { s3 = s2; s2 = v; }
    else if (v > s3) s3 = v;
  }
  const size_t nt = (size_t)V.nt;
  const int r8 = R8(s1, s2), lnt = Lg(nt, 6), ls = Lg((uint64_t)s1, 50);
  const int pv = prev == 0 ? 0 : (prev == 1 ? 1 : 2);
  Ctx(cm, 0, K(K(31, r8), lnt)); Ctx(cm, 1, K(32, ls / 2)); Ctx(cm, 2, K(K(33, pv), nt == 0));
  if (Bit(cm, 20)) return 0;
  Ctx(cm, 0, K(K(34, r8), lnt)); Ctx(cm, 1, K(35, pv));
  if (Bit(cm, 21))
    return ORDV3_R_ESC + Bits(cm, Lg((uint64_t)n_seen, 20), 9);
  return 1 + Rank(cm, 24, 12, K(K(36, r8), lnt), K(K(37, R8(s1, s3)), ls / 3),
                  K(K(38, pv), Lg((uint64_t)nf, 8)), 22);
}

// ------------------------------------------------ cmtidx_transform.h (page encoder)
const char CMT_MARK = 0x02, CMT_ESC = 0x03;
int cmt_isws(char c) { return c == ' ' || c == '\t'; }
int cmt_find_comment(const char* p, long n, long* ls, long* le, long* bs, long* be) {
  long at = 0;
  for (;;) {
    long c = page_find(p, n, at, "<comment>", 9);
    if (c < 0) return 0;
    at = c + 1;
    long q = c;
    while (q > 0 && p[q-1] == ' ') --q;
    if (q == 0 || p[q-1] != '\n') continue;
    long e = c + 9;
    for (;;) {
      long t = page_find(p, n, e, "</comment>", 10);
      if (t < 0) break;
      if (t + 10 < n && p[t+10] == '\n') {
        *ls = q; *le = t + 11; *bs = c + 9; *be = t;
        return 1;
      }
      e = t + 1;
    }
  }
}
int cmt_seccanon(const char* b, long bn, long* ss, long* sn, long* mend) {
  if (bn < 7) return 0;
  if (b[0] != '/' || b[1] != '*' || b[2] != ' ') return 0;
  long lineend = bn;
  for (long i = 0; i < bn; ++i) if (b[i] == '\n') { lineend = i; break; }
  for (long k = (lineend < bn - 2 ? lineend : bn - 3); k >= 4; --k) {
    if (k + 3 > bn) continue;
    if (b[k] != ' ' || b[k+1] != '*' || b[k+2] != '/') continue;
    char first = b[3], last = b[k-1];
    if (first == ' ' || first == '\n') continue;
    if (last == ' ' || last == '\n') continue;
    long pos = k + 3;
    if (pos < bn && b[pos] == ' ' && pos + 1 < bn && b[pos+1] != '\n') {
      *ss = 3; *sn = k - 3; *mend = pos + 1;
      return 1;
    }
    if (pos == bn || (pos == bn - 1 && b[pos] == '\n')) {
      *ss = 3; *sn = k - 3; *mend = pos;
      return 1;
    }
  }
  return 0;
}
long cmt_line_after(const char* p, long n, long from) {
  long i = from;
  while (i < n && p[i] != '\n') ++i;
  return i < n ? i + 1 : -1;
}
int cmt_find_text(const char* p, long n, long* tbs, long* tbe, long* tend) {
  long at = 0;
  for (;;) {
    long t = page_find(p, n, at, "<text", 5);
    if (t < 0) return 0;
    at = t + 1;
    long j = t + 5;
    while (j < n && p[j] != '>') ++j;
    if (j >= n) continue;
    long e = page_find(p, n, j + 1, "</text>\n", 8);
    if (e < 0) continue;
    *tbs = j + 1; *tbe = e; *tend = e + 8;
    return 1;
  }
}
int cmt_head_of_line(const char* L, long n, long* hs, long* hn) {
  for (int k = 6; k >= 1; --k) {
    if (n < k) continue;
    int ok = 1;
    for (int i = 0; i < k; ++i) if (L[i] != '=') { ok = 0; break; }
    if (!ok) continue;
    long w1max = k;
    while (w1max < n && cmt_isws(L[w1max])) ++w1max;
    for (long w1 = w1max; w1 >= k; --w1) {
      for (long gend = w1; gend <= n; ++gend) {
        long w2max = gend;
        while (w2max < n && cmt_isws(L[w2max])) ++w2max;
        for (long w2 = w2max; w2 >= gend; --w2) {
          if (w2 + k > n) continue;
          int hit = 1;
          for (int i = 0; i < k; ++i) if (L[w2+i] != '=') { hit = 0; break; }
          if (!hit) continue;
          long q = w2 + k;
          while (q < n && cmt_isws(L[q])) ++q;
          if (q != n) continue;
          *hs = w1; *hn = gend - w1;
          return 1;
        }
      }
    }
  }
  return 0;
}
long cmt_head_index(const char* body, long bn, const char* sec, long sn) {
  long idx = 0, i = 0;
  while (i <= bn) {
    long j = i;
    while (j < bn && body[j] != '\n') ++j;
    long hs, hn;
    if (cmt_head_of_line(body + i, j - i, &hs, &hn)) {
      if (hn == sn && memcmp(body + i + hs, sec, (size_t)sn) == 0) return idx;
      ++idx;
    }
    if (j >= bn) break;
    i = j + 1;
  }
  return -1;
}
// The page p[0..n) (from "<page>" to "</page>") after the comment index; false = unchanged.
bool cmt_encode_page(const char* p, long n, std::string& ob) {
  long ls, le, bs, be;
  if (!cmt_find_comment(p, n, &ls, &le, &bs, &be)) return false;
  long ss, sn, mend;
  if (!cmt_seccanon(p + bs, be - bs, &ss, &sn, &mend)) return false;
  long tbs, tbe, tend;
  if (!cmt_find_text(p, n, &tbs, &tbe, &tend)) return false;
  const char* sec = p + bs + ss;
  long idx = cmt_head_index(p + tbs, tbe - tbs, sec, sn);
  if (idx < 0)
    for (long i = 0; i < sn; ++i) {
      char c = sec[i];
      if (c == '&' || c == '<' || c == '>' || c == '"') return false;
    }
  std::string ins(1, CMT_MARK), escsec;
  if (idx >= 0) {
    char num[32];
    snprintf(num, sizeof num, "%ld", idx);
    ins += num;
    ins += '\n';
  } else {
    ins += CMT_ESC;
    escsec.assign(sec, (size_t)sn);
  }
  std::string tb(p, (size_t)bs);
  tb.append(p + bs + mend, (size_t)(n - bs - mend));
  const long tn = (long)tb.size();
  long tbs2, tbe2, tend2;
  if (!cmt_find_text(tb.data(), tn, &tbs2, &tbe2, &tend2)) return false;
  long insat = cmt_line_after(tb.data(), tn, tend2);
  if (insat < 0) return false;
  ob.assign(tb.data(), (size_t)insat);
  ob += ins;
  if (idx < 0) { ob += escsec; ob += '\n'; }
  ob.append(tb.data() + insat, (size_t)(tn - insat));
  return true;
}

}  // namespace

// ------------------------------------------------ DecodeOrderV3, streaming over the input
bool orig_order_ids(std::string_view input, std::vector<uint64_t>& ids, size_t* extra, size_t* cal_at,
                    std::vector<uint32_t>* clusters) {
  ids.clear();
  if (clusters) clusters->clear();
  const uint8_t* rb = kOrigOrderResidual;
  const size_t rlen = sizeof kOrigOrderResidual;
  size_t q = 0;
  const uint64_t ne = ReadVarint(rb, q, rlen);
  if (ne > rlen) return false;
  std::vector<int32_t> excl(ne);
  int64_t last = -1;
  for (uint64_t i = 0; i < ne; ++i) { last += (int64_t)ReadVarint(rb, q, rlen); excl[i] = (int32_t)last; }
  const uint64_t nc = ReadVarint(rb, q, rlen);
  if (nc > rlen) return false;
  std::vector<int32_t> corr(2 * nc);
  last = -1;
  for (uint64_t i = 0; i < nc; ++i) {
    last += (int64_t)ReadVarint(rb, q, rlen);
    corr[2 * i] = (int32_t)last;
    corr[2 * i + 1] = (uint8_t)ReadVarint(rb, q, rlen);
  }
  const int64_t n_split = (int64_t)ReadVarint(rb, q, rlen);
  const int64_t n_kal = (int64_t)ReadVarint(rb, q, rlen);
  const int64_t nr = (int64_t)ReadVarint(rb, q, rlen);
  if (nr <= 0 || nr > (1 << 20) || (int64_t)ReadVarint(rb, q, rlen) != ORDV4_TAG || q > rlen) return false;
  (void)n_split;   // class blocks: ours (enc_order.cpp)
  // w180: the original's stream numbering, for the page-index META row (pages::meta_page_index):
  // its front block = the redirects + the ne excluded units; its calendar block follows its
  // n_kal-th normal unit (as its article_reorder.h places it).
  if (extra) *extra = (size_t)ne;
  if (cal_at) *cal_at = (size_t)n_kal;

  // pass over the pages: class per unit, features of the normal units
  const size_t cap = 1 << 22;
  std::vector<uint8_t> klass;
  std::vector<int32_t> uni;      // dense id -> unit
  std::vector<size_t> fo(1, 0);
  std::vector<uint64_t> unit_id;
  Extractor ex;
  {
    PageScan ps;
    size_t ei = 0, ci = 0;
    std::string page, tmp;
    const char* s = input.data();
    const long n = (long)input.size();
    long pos = 0;
    auto feed = [&](const char* a, size_t len) {
      for (const char* p = a, *end = a + len; p < end; ) {
        const char* e = (const char*)memchr(p, '\n', (size_t)(end - p));
        const size_t ln = e ? (size_t)(e - p) : (size_t)(end - p);
        const bool done = ex.Line(p, ln, &ps);
        p += ln + 1;
        if (!done) continue;
        if (ps.is_redirect) { ex.fa.resize(ex.p0); continue; }
        if (klass.size() >= cap || ex.id < 0) return false;
        const int32_t unit = (int32_t)klass.size();
        int k = ps.klass;
        while (ci < nc && corr[2 * ci] < unit) ++ci;
        if (ci < nc && corr[2 * ci] == unit) k = corr[2 * ci + 1];
        while (ei < ne && excl[ei] < unit) ++ei;
        if (ei < ne && excl[ei] == unit) k = 6;
        if (k == 0 && ps.kal >= 0) k = 7;
        klass.push_back((uint8_t)k);
        unit_id.push_back((uint64_t)ex.id);
        if (k == 0) { uni.push_back(unit); ex.p0 = ex.fa.size(); fo.push_back(ex.p0); }
        else ex.fa.resize(ex.p0);
      }
      return true;
    };
    // like page_stream.h: pages ("<page>" .. "</page>") pass the comment index, the rest is
    // copied; the lines of the result are read as the original reads .main
    while (pos < n) {
      long a = page_find(s, n, pos, "<page>", 6);
      if (a < 0) { if (!feed(s + pos, (size_t)(n - pos))) return false; break; }
      long b = page_find(s, n, a, "</page>", 7);
      if (b < 0) { if (!feed(s + pos, (size_t)(n - pos))) return false; break; }
      b += 7;
      // the line that holds "<page>" starts in the gap: feed the gap up to its last line
      // start together with the page (the gap itself has no page lines)
      long ls = a;
      while (ls > pos && s[ls - 1] != '\n') --ls;
      if (ls > pos && !feed(s + pos, (size_t)(ls - pos))) return false;
      page.assign(s + ls, (size_t)(a - ls));
      if (cmt_encode_page(s + a, b - a, tmp)) page += tmp;
      else page.append(s + a, (size_t)(b - a));
      // the rest of the "</page>" line belongs to the page's last line
      long le = b;
      while (le < n && s[le] != '\n') ++le;
      page.append(s + b, (size_t)(le - b));
      if (!feed(page.data(), page.size())) return false;
      pos = le < n ? le + 1 : n;
    }
  }
  const int32_t nkl = (int32_t)klass.size();
  const int32_t nn = (int32_t)uni.size();
  std::vector<uint64_t>& fa = ex.fa;

  // inverted index (order_codec.h DecodeOrderV3)
  const size_t F = fo[nn];
  std::vector<uint64_t> uh(fa.begin(), fa.begin() + (long)F);
  SortU64(uh.data(), F);
  std::vector<int32_t> ufid(F + 1);
  size_t U = 0;
  for (size_t i = 0; i < F; ) {
    size_t j = i;
    while (j < F && uh[j] == uh[i]) ++j;
    uh[U] = uh[i]; ufid[U++] = (int32_t)(j - i);
    i = j;
  }
  std::vector<uint32_t> poff(U + 2);
  int32_t nf = 0;
  poff[0] = 0;
  for (size_t u = 0; u < U; ++u) {
    if (ufid[u] <= ORDV3_DFMAX) { poff[nf + 1] = poff[nf] + (uint32_t)ufid[u]; ufid[u] = nf++; }
    else ufid[u] = -1;
  }
  std::vector<int32_t> post((size_t)poff[nf] + 1);
  std::vector<int64_t> idf((size_t)nf + 1);
  std::vector<uint32_t> pcur((size_t)nf + 1);
  for (int32_t f = 0; f < nf; ++f) {
    idf[f] = Idf((uint64_t)nn, (uint64_t)(poff[f + 1] - poff[f]));
    pcur[f] = poff[f];
  }
  size_t w = 0;
  for (int32_t t = 0; t < nn; ++t) {
    const size_t a = fo[t], b = fo[t + 1];
    fo[t] = w;
    for (size_t i = a; i < b; ++i) {
      size_t lo = 0, hi = U;
      while (lo < hi) { const size_t m = (lo + hi) / 2; if (uh[m] < fa[i]) lo = m + 1; else hi = m; }
      const int32_t f = ufid[lo];
      if (f >= 0) { post[pcur[f]++] = t; fa[w++] = (uint64_t)f; }
    }
  }
  fo[nn] = w;
  std::vector<uint64_t>().swap(uh);
  std::vector<int32_t>().swap(ufid);

  const int32_t nrun = (int32_t)nr;
  std::vector<hdcm::Cm> cmv(1);
  hdcm::Cm* cm = cmv.data();
  hdcm::Init(cm, rb + q, rlen - q, 255, 6);
  std::vector<int32_t> starts((size_t)nrun);
  hdcm::Perm(cm, (uint32_t*)starts.data(), (uint32_t)nrun);
  int64_t prevsym = -1;
  ORDV3Vote V;
  if (!V.Init(nrun, starts.data())) return false;
  std::vector<int32_t> clus((size_t)nn + 1);
  int32_t n_seen = 0;
  for (int32_t t = 0; t < nn; ++t) {
    V.Score(t, fa.data() + fo[t], fo[t + 1] - fo[t], post.data(), poff.data(), idf.data(), clus.data(), n_seen);
    V.Recent(t, clus.data());
    int64_t sym = OrdSym(cm, V, n_seen, prevsym, (int)(fo[t + 1] - fo[t]));
    prevsym = sym;
    int32_t cl;
    if (sym == 0) {
      cl = n_seen++;
      if (cl >= nrun) return false;
    } else if (sym < ORDV3_R_ESC) {
      int64_t r = sym - 1;
      if (r >= (int64_t)V.nt) return false;
      SortByScore((uint32_t*)V.cltouch.data(), (uint32_t)V.nt, V.clscore.data());
      cl = V.cltouch[r];
    } else {
      cl = (int32_t)(sym - ORDV3_R_ESC);
      if (cl >= n_seen) return false;
    }
    clus[t] = cl;
    V.Commit(cl);
  }
  if (n_seen != nrun) return false;
  // normal part in target order: cluster sequence, inside dense id descending
  std::vector<int32_t> cnt((size_t)nrun + 1, 0);
  for (int32_t t = 0; t < nn; ++t) ++cnt[clus[t]];
  int32_t acc = 0;
  for (int32_t a = 0; a < nrun; ++a) {
    const int32_t cs = starts[a], c = cnt[cs];
    if (clusters) clusters->push_back((uint32_t)c);   // w221: cluster sizes along the axis
    cnt[cs] = acc; acc += c;
  }
  std::vector<int32_t> nrm((size_t)nn);
  for (int32_t t = nn - 1; t >= 0; --t) nrm[cnt[clus[t]]++] = uni[t];
  ids.reserve((size_t)nn);
  for (int32_t i = 0; i < nn; ++i) ids.push_back(unit_id[nrm[i]]);
  (void)nkl;
  return true;
}

}  // namespace pages
#endif  // PAGES_ORIG_ORDER
