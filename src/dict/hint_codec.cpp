// hint_codec.cpp - the dictionary hint package (compression only): the word list is derived from the
// corpus itself, steered by a hint block.  Build this same file with -DDICT_HINT_WRITER for the
// offline writer (scripts/bundle.py does); the shipping executable only reads.
//
// Adopted code (GPL-3.0; this repository is GPL-3: LICENSE, NOTICE.md), w250:
//   cmix-neif-2.0 src/preprocess/dict_derive.cpp   the derivation: word count with the WRT
//       tokenisation, the 145,000 score-ranked candidates, H1 deletions, H2 insertions, the
//       short-word list, bands by first-100-MB count with exceptions, the band-1/2 permutations,
//       and DeriveRuns (word features, co-occurrence PPMI, the online segment model, the cluster
//       vote).  Its notice: "Integer arithmetic only, so the result is the same on every machine."
//   cmix-neif-2.0 src/preprocess/hd_cm.h (+ the coder at the end of dict_derive.cpp)   the hd_cm
//       coder: "The squash table with its interpolation, stretch as its inverse, the binary
//       arithmetic coder and the counter rate 1/(n + 1.5) follow lpaq1 by Matt Mahoney (GPL);
//       entry 24 of the table is 4024 here, 4022 in lpaq1."
// Ours (w250): the writer (the original's writer is not published: its training/README.md section 8,
// "Their writers belong to the development tree"), the arithmetic encoder and the flush, the choice
// of the nine segments and of rank or direct cluster number (local search on the exact code length),
// and the block form: 'h' 2, an FNV-64 of the derived word list (a wrong corpus is rejected), then ONE
// hd_cm stream; the original's three raw parts (H2 insertions, H3 band exceptions, the run head as
// varints) are coded inside that stream here, the head as a permutation.  Changes to the adopted
// reader: std::vector for the output, failure instead of exit(), table-overflow guards.
#include "dict/dict.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef DICT_HINT_WRITER
#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <unordered_map>
#endif

#ifndef DICT_HINT_WRITER
// The shipping reader uses the one copy of the hd_cm reader and of SortU64 in pages/orig_order.cpp
// (adopted there by w175 from the same original files); these declarations must match it.
namespace pages {
void SortU64(uint64_t* a, size_t n);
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
void Init(Cm* c, const uint8_t* buf, size_t len, int lim, int lr);
void Perm(Cm* c, uint32_t* r, uint32_t n);
int Bit(Cm* c, int ws);
int Bits(Cm* c, int nb, uint32_t base);
int Rank(Cm* c, int kmax, int nbesc, uint32_t a, uint32_t b, uint32_t d, int ws0);
}  // namespace hdcm
}  // namespace pages
#endif

namespace dict {
namespace {

// ------------------------------------------------------------------------------- hd_cm coder
namespace hdcm {
#ifndef DICT_HINT_WRITER
using pages::hdcm::Cm;
using pages::hdcm::Init;
using pages::hdcm::Perm;
const int kTabBits = pages::hdcm::kTabBits;
inline int Bit(Cm* c, int, int ws) { return pages::hdcm::Bit(c, ws); }
inline int Bits(Cm* c, int, int nb, uint32_t base) { return pages::hdcm::Bits(c, nb, base); }
inline int Rank(Cm* c, int, int kmax, int nbesc, uint32_t a, uint32_t b, uint32_t d, int ws0) {
  return pages::hdcm::Rank(c, kmax, nbesc, a, b, d, ws0);
}
#else
const int kIn = 8;                 // context inputs per bit (plus one bias input)
const int kTabBits = 16;           // counter table: 64 K slots, hashed
struct Cm {
  uint32_t t[1 << kTabBits];       // counter: P(1) in 16 bit << 16 | count
  int32_t w[32][kIn + 1];          // mixer weights (16.16), one set per bit kind
  int st[kIn + 1];
  uint32_t ix[kIn];
  int n, lim, lr;
  uint32_t x1, x2, x;
  const uint8_t* p;
  const uint8_t* end;
#ifdef DICT_HINT_WRITER
  int mode;                        // 0 read, 1 write, 2 count the cost only
  std::vector<uint8_t>* out;
  double cost;                     // bits (mode 2)
#endif
};
inline void Ctx(Cm* c, int i, uint32_t h);
inline uint32_t K(uint32_t h, uint32_t v);
int16_t g_stretch[4096];
int Squash(int d) {                // 4096 / (1 + e^(-d/256)), interpolated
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
  for (int x = -2047; x <= 2047; ++x) {        // stretch = inverse of squash
    int v = Squash(x);
    for (int i = pi; i <= v; ++i) g_stretch[i] = (int16_t)x;
    pi = v + 1;
  }
  for (int i = pi; i < 4096; ++i) g_stretch[i] = 2047;
  for (int i = 0; i < (1 << kTabBits); ++i) c->t[i] = 0x80000000u;
  for (int s = 0; s < 32; ++s)
    for (int i = 0; i <= kIn; ++i) c->w[s][i] = 19661;      // 0.3
  c->n = 0; c->lim = lim; c->lr = lr;
  c->x1 = 0; c->x2 = 0xffffffffu; c->x = 0;
  c->p = buf; c->end = buf + len;
  for (int i = 0; i < 4; ++i) c->x = (c->x << 8) | (c->p < c->end ? *c->p++ : 0);
}
#ifdef DICT_HINT_WRITER
float g_cost[4096];                // -log2(p / 4096)
#endif
// one binary decision with probability pr/4096 of a 1; writer: y is the bit, reader: y is ignored
int Code(Cm* c, int y, int pr) {
#ifdef DICT_HINT_WRITER
  if (c->mode == 2) {
    if (!g_cost[1]) for (int i = 1; i < 4096; ++i) g_cost[i] = (float)-std::log2(i / 4096.0);
    c->cost += g_cost[y ? pr : 4096 - pr];
    return y;
  }
#endif
  const uint32_t xmid = c->x1 + (uint32_t)(((uint64_t)(c->x2 - c->x1) * (uint32_t)pr) >> 12);
#ifdef DICT_HINT_WRITER
  if (c->mode == 0)
#endif
  y = c->x <= xmid;
  y ? (c->x2 = xmid) : (c->x1 = xmid + 1);
  while (((c->x1 ^ c->x2) & 0xff000000u) == 0) {
#ifdef DICT_HINT_WRITER
    if (c->mode == 1) c->out->push_back((uint8_t)(c->x2 >> 24));
#endif
    c->x1 <<= 8; c->x2 = (c->x2 << 8) | 255;
    c->x = (c->x << 8) | (c->p < c->end ? *c->p++ : 0);
  }
  return y;
}
// permutation r[0..n): each element uniform among the values still free (log2 n! bits)
void Perm(Cm* c, uint32_t* r, uint32_t n) {
  std::vector<uint8_t> used(n, 0);
  for (uint32_t i = 0; i < n; ++i) {
    uint32_t v = 0;                     // free values below r[i] (writer)
#ifdef DICT_HINT_WRITER
    if (c->mode) for (uint32_t j = 0; j < r[i]; ++j) v += !used[j];
#endif
    uint32_t lo = 0, hi = n - i;        // v uniform in [lo, hi): binary split
    while (hi - lo > 1) {
      const uint32_t mid = lo + (hi - lo) / 2;
      if (Code(c, v >= mid, (int)(((uint64_t)(hi - mid) << 12) / (hi - lo)))) lo = mid;
      else hi = mid;
    }
    uint32_t j = 0;
    for (;; ++j) if (!used[j] && !lo--) break;
    r[i] = j; used[j] = 1;
  }
}
// one bit with mixer weight set ws (< 32)
int Bit(Cm* c, int y, int ws) {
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
  y = Code(c, y, pr);
  const int err = ((y << 12) - pr) * c->lr;
  for (int i = 0; i <= n; ++i) c->w[ws][i] += (c->st[i] * err) >> 14;
  for (int i = 0; i < n; ++i) {               // counters: rate 1/(k + 1.5)
    uint32_t& e = c->t[c->ix[i]];
    int p = (int)(e >> 16), k = (int)(e & 255);
    p += ((y ? 65535 : 0) - p) * 2 / (2 * k + 3);
    if (k < c->lim) ++k;
    e = ((uint32_t)p << 16) | (uint32_t)k;
  }
  c->n = 0;
  return y;
}
// value v in [0, 2^nb), MSB first, binary-tree context under base
int Bits(Cm* c, int v, int nb, uint32_t base) {
  int r = 1;
  for (int b = nb - 1; b >= 0; --b) {
    Ctx(c, 0, K(base, (uint32_t)r));
    r = r * 2 + Bit(c, (v >> b) & 1, 31);
  }
  return r - (1 << nb);
}
// rank r >= 0: unary flags r > i for i < kmax, then r - kmax in nbesc bits
int Rank(Cm* c, int r, int kmax, int nbesc, uint32_t a, uint32_t b, uint32_t d, int ws0) {
  for (int i = 0; i < kmax; ++i) {
    Ctx(c, 0, K(a, i)); Ctx(c, 1, K(b, i)); Ctx(c, 2, K(d, i));
    if (!Bit(c, r > i, ws0 + (i < 7 ? i : 7))) return i;
  }
  return kmax + Bits(c, r - kmax, nbesc, 7);
}
#endif
inline void Ctx(Cm* c, int i, uint32_t h) {
  h = (h + (uint32_t)i * 0x9E3779B1u) * 0x85EBCA6Bu;
  c->ix[i] = h >> (32 - kTabBits);
  if (i >= c->n) c->n = i + 1;
}
inline uint32_t K(uint32_t h, uint32_t v) { return (h ^ v) * 16777619u + 0x9E37u; }
inline int Lg(uint64_t x, int cap) { int r = 0; while (x) { ++r; x >>= 1; } return r > cap ? cap : r; }
inline int Q(uint64_t num, uint64_t den, int n) {   // num/den in n steps
  if (!den) return 0;
  uint64_t v = (uint64_t)n * num / den;
  return v > (uint64_t)(n - 1) ? n - 1 : (int)v;
}
inline int R8(int64_t a, int64_t b) {               // 0, or 1 + 8 b / a in 1..8
  if (a <= 0) return 0;
  int64_t v = 8 * b / a;
  return 1 + (v > 7 ? 7 : (int)v);
}
// (ours) v < 2^31: its bit length in 5 bits, then the bits below the leading one
uint32_t Num(Cm* c, uint32_t v, uint32_t base) {
  int nb = Bits(c, Lg(v, 31), 5, base);
  if (nb <= 1) return (uint32_t)nb;
  return (1u << (nb - 1)) | (uint32_t)Bits(c, (int)(v & ((1u << (nb - 1)) - 1)), nb - 1, base + 1 + nb);
}
}  // namespace hdcm

// ------------------------------------------------------------------------------- writer plan
#ifdef DICT_HINT_WRITER
struct Plan {
  std::unordered_map<std::string, int> rank;   // dictionary word -> rank
  std::vector<int> run;                        // rank -> run of bands 3+4 (minimal alphabetical runs)
  int nrun = 0;
  std::vector<int> seg;                        // run -> segment (0..8)
  int direct_from = 253;                       // ranks from here on: direct cluster number
  int sweeps = 3;
  int verbose = 1;
} P;
// The segments the local search chose for frozen/english.dic (10 sweeps from one segment; rerun
// with HINT_SWEEPS=n, or start from a file with HINT_SEGFILE): one digit per run in dictionary order,
// used when the word list's FNV-64 matches.
const uint64_t kSegDict = 0x37871e8c8aaae2abull;
const char kSegTable[] =
    "601002222222222233333363333333331313333333333333333333333333333333336333331555555555555888"
    "818111188811815555445555555445544188554516666000588550530660060000000000000000040000006000"
    "000000000003000446640000000000000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000000000063000005000000300040604060000000006007070700000000000000070"
    "000000076000000000000000000000000000000000000000007000000000770000000000000000000000000000"
    "000000077000770000070000000000000000000007077000700000077700700617667766745530343388811111"
    "666461773304444354661664674677767616343377640000077000000774377666655047374053647730311460"
    "47113510";
int RankOf(const char* s) {
  auto it = P.rank.find(s);
  return it == P.rank.end() ? -1 : it->second;
}
#endif

// ------------------------------------------------------------------------------- derivation
const int kCand = 145000;           // candidate words kept after counting
const int kG1 = 80, kG2 = 3840;     // code-length groups
const uint32_t kHashBits = 22;      // 4,194,304 slots for about 1.13 M words
const uint32_t kHashMask = (1u << kHashBits) - 1;
const uint32_t kMaxEnt = 3u << 20;  // (ours) guard: a foreign corpus fails instead of looping

// growing char buffer of NUL-separated words; a word is its offset
struct Arena { char* p; size_t len, cap; };
Arena ar;
uint32_t* slot;                     // hash -> entry index+1
uint32_t* ent_off;                  // entry -> offset in arena
uint32_t* ent_cnt;                  // entry -> frequency
uint32_t n_ent;
bool g_full;                        // (ours) a table overflowed

const size_t kSnapBytes = 100000000ULL;
uint32_t* ent_c100;
int c100_on;
uint32_t* ent_cap;
uint32_t* ent_df;
uint32_t* ent_lp;                   // last page that counted the word
uint32_t g_page;
int g_cap;

inline const char* W(uint32_t off) { return ar.p + off; }

uint32_t Hash(const char* s, size_t n) {
  uint32_t h = 2166136261u;
  for (size_t i = 0; i < n; ++i) h = (h ^ (uint8_t)s[i]) * 16777619u;
  return h;
}

uint32_t ArenaPut(Arena* a, const char* s, size_t n) {
  if (a->len + n + 1 > a->cap) {
    a->cap = a->cap * 2 + n + 1;
    a->p = (char*)realloc(a->p, a->cap);
  }
  uint32_t off = (uint32_t)a->len;
  memcpy(a->p + a->len, s, n);
  a->len += n;
  a->p[a->len++] = 0;
  return off;
}

// full == 0: only the counter of the first 100 MB (the partial word at the 100 MB mark)
void BumpEx(const char* s, size_t n, int full) {
  uint32_t h = Hash(s, n) & kHashMask;
  for (;;) {
    uint32_t e = slot[h];
    if (!e) {
      if (n_ent >= kMaxEnt) { g_full = true; return; }
      uint32_t off = ArenaPut(&ar, s, n);
      ent_off[n_ent] = off;
      ent_cnt[n_ent] = 0;
      ent_c100[n_ent] = 0;
      ent_cap[n_ent] = 0; ent_df[n_ent] = 0; ent_lp[n_ent] = 0xffffffffu;
      e = slot[h] = ++n_ent;
    } else {
      const char* w = W(ent_off[e - 1]);
      if (strlen(w) != n || memcmp(w, s, n)) { h = (h + 1) & kHashMask; continue; }
    }
    if (full) {
      ++ent_cnt[e - 1];
      ent_cap[e - 1] += (uint32_t)g_cap;
      if (ent_lp[e - 1] != g_page) { ent_lp[e - 1] = g_page; ++ent_df[e - 1]; }
    }
    if (c100_on) ++ent_c100[e - 1];
    return;
  }
}
inline void Bump(const char* s, size_t n) { BumpEx(s, n, 1); }
// count of a word; only values >= 2 count
uint32_t CountOf(const char* s, uint32_t* tab) {
  size_t n = strlen(s);
  uint32_t h = Hash(s, n) & kHashMask;
  for (;;) {
    uint32_t e = slot[h];
    if (!e) return 0;
    const char* w = W(ent_off[e - 1]);
    if (strlen(w) == n && !memcmp(w, s, n)) {
      uint32_t c = tab[e - 1];
      return c >= 2 ? c : 0;
    }
    h = (h + 1) & kHashMask;
  }
}

// step 1: counting with the WRT tokenization
bool CountWords(const char* path) {
  FILE* f = fopen(path, "rb");
  if (!f) return false;
  const size_t kBuf = 1 << 20;
  char* buf = (char*)malloc(kBuf);
  char word[80];
  int wl = 0, nu = 0, nl = 0, pgs = 0;
  size_t done = 0;
  c100_on = 1;
  for (;;) {
    size_t got = fread(buf, 1, kBuf, f);
    if (!got) break;
    done += got;
    for (size_t i = 0; i < got; ++i) {
      if (c100_on && done - got + i == kSnapBytes) {
        if (wl) BumpEx(word, wl, 0);      // partial word at the mark
        c100_on = 0;
      }
      int c = (unsigned char)buf[i];
      { static const char kPg[] = "<page>";
        if (c == kPg[pgs]) { if (++pgs == 6) { ++g_page; pgs = 0; } }
        else pgs = (c == '<');
        g_cap = (nu == 1); }
      if (c >= 'a' && c <= 'z') {
        if (nu > 1) { if (wl) Bump(word, wl); wl = nu = nl = 0; }
        ++nl;
        if (wl < 79) word[wl++] = (char)c;
      } else if (c >= 'A' && c <= 'Z') {
        if (nl > 0) { if (wl) Bump(word, wl); wl = nu = nl = 0; }
        ++nu;
        if (wl < 79) word[wl++] = (char)(c - 'A' + 'a');
      } else {
        if (wl) Bump(word, wl);
        wl = nu = nl = 0;
      }
    }
  }
  if (wl) Bump(word, wl);
  free(buf);
  fclose(f);
  c100_on = 0;
  return !g_full;
}

int CmpOff(uint32_t a, uint32_t b) { return strcmp(W(a), W(b)); }
bool OffLess(uint32_t a, uint32_t b) { return CmpOff(a, b) < 0; }
const uint32_t* g_idx;
bool RankOffLess(uint32_t a, uint32_t b) { return CmpOff(ent_off[g_idx[a]], ent_off[g_idx[b]]) < 0; }
bool CntLess(uint32_t a, uint32_t b) {      // count descending, then alphabetically
  if (ent_cnt[a] != ent_cnt[b]) return ent_cnt[a] > ent_cnt[b];
  return CmpOff(ent_off[a], ent_off[b]) < 0;
}
inline uint32_t SKey(const char* w) {       // a word of at most three letters below 27^3
  uint32_t k = 0;
  for (; *w; ++w) k = k * 27 + (uint32_t)(*w - 'a' + 1);
  return k;
}
bool ScoreLess(uint32_t a, uint32_t b) {    // score descending, word ascending
  int64_t sa = (int64_t)(ent_cnt[a] - 2) * ((int64_t)strlen(W(ent_off[a])) - 3);
  int64_t sb = (int64_t)(ent_cnt[b] - 2) * ((int64_t)strlen(W(ent_off[b])) - 3);
  if (sa != sb) return sa > sb;
  return CmpOff(ent_off[a], ent_off[b]) < 0;
}
bool RevLess(uint32_t a, uint32_t b) {      // by reversed word (suffix order)
  const char* x = W(a); const char* y = W(b);
  size_t ia = strlen(x), ib = strlen(y);
  while (ia && ib) {
    unsigned char ca = (unsigned char)x[--ia], cb = (unsigned char)y[--ib];
    if (ca != cb) return ca < cb;
  }
  return strlen(x) < strlen(y);
}
// one sorter for all index lists: every comparison is a total order, so any method gives one list
typedef bool (*LessFn)(uint32_t, uint32_t);
LessFn g_less;
int LessCmp(const void* a, const void* b) {
  const uint32_t x = *(const uint32_t*)a, y = *(const uint32_t*)b;
  return g_less(x, y) ? -1 : g_less(y, x);
}
void Sort(uint32_t* a, uint32_t n, LessFn less) {
  g_less = less;
  qsort(a, n, sizeof(uint32_t), LessCmp);
}

const int kNSeg = 9;
const int kTopK = 256;              // strongest PPMI features per word
const int kNormK = 8;               // fill normalization score*64/(fill+8)
const int kWin = 5;                 // co-occurrence window +-5 tokens
const uint32_t kCtxMinF = 20;       // frequency window of the context vocabulary
const uint32_t kCtxMaxF = 60000;
const uint32_t kOccCap = 2000;      // occurrence cap per word
const int kMaxTok = 1024;

int32_t Log2Q16(uint64_t x) {       // log2(x) * 65536, 17 support points + linear interpolation
  if (!x) return 0;
  int e = 63 - __builtin_clzll(x);
  uint64_t m = (e >= 16) ? (x >> (e - 16)) : (x << (16 - e));
  static const int32_t T[17] = {0, 5732, 11136, 16251, 21109, 25737, 30155,
      34383, 38437, 42331, 46076, 49684, 53164, 56525, 59774, 62919, 65536};
  uint32_t f = (uint32_t)m - 65536u, i = f >> 12, r = f & 4095;
  return e * 65536 + T[i] + (int32_t)(((int64_t)(T[i + 1] - T[i]) * r) >> 12);
}
uint64_t ISqrt64(uint64_t n) {
  if (!n) return 0;
  uint64_t x = n, y = (x + 1) >> 1;
  while (y < x) { x = y; y = (x + n / x) >> 1; }
  return x;
}
int ILog2i(uint32_t x) { int r = 0; while (x > 1) { x >>= 1; ++r; } return r; }

#ifdef DICT_HINT_WRITER
// ascending quicksort on uint64, in place (the pair list is ~700 MB)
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

#else
using pages::SortU64;
#endif

// --- token table: all [A-Za-z]+ types (case folded) of the stream
const uint32_t kTBits = 22, kTMask = (1u << kTBits) - 1;
Arena tar;
uint32_t* t_slot; uint32_t* t_off; uint32_t* t_cnt; uint32_t* t_cid;
uint32_t t_n;

uint32_t TFind(const char* s, size_t n, int add) {   // add==0 -> 0xffffffff if unknown
  uint32_t h = Hash(s, n) & kTMask;
  for (;;) {
    uint32_t e = t_slot[h];
    if (!e) {
      if (!add) return 0xffffffffu;
      if (t_n >= kMaxEnt) { g_full = true; return 0; }
      uint32_t off = ArenaPut(&tar, s, n);
      t_off[t_n] = off; t_cnt[t_n] = 0; t_cid[t_n] = 0xffffffffu;
      t_slot[h] = ++t_n;
      return t_n - 1;
    }
    const char* w = tar.p + t_off[e - 1];
    if (strlen(w) == n && !memcmp(w, s, n)) return e - 1;
    h = (h + 1) & kTMask;
  }
}
bool TOffLess(uint32_t a, uint32_t b) { return strcmp(tar.p + t_off[a], tar.p + t_off[b]) < 0; }

// --- word table of bands 3+4 (alphabetically indexed)
const uint32_t kWBits = 18, kWMask = (1u << kWBits) - 1;
uint32_t* w_slot;
uint32_t* w_off;
uint32_t WFind(const char* s, size_t n) {
  uint32_t h = Hash(s, n) & kWMask;
  for (;;) {
    uint32_t e = w_slot[h];
    if (!e) return 0xffffffffu;
    const char* w = W(w_off[e - 1]);
    if (strlen(w) == n && !memcmp(w, s, n)) return e - 1;
    h = (h + 1) & kWMask;
  }
}
void WInsert(uint32_t idx, uint32_t off) {
  const char* s = W(off);
  size_t n = strlen(s);
  uint32_t h = Hash(s, n) & kWMask;
  while (w_slot[h]) h = (h + 1) & kWMask;
  w_slot[h] = idx + 1;
}

// --- segment table: 128-bit keys -> 9 counters
const uint32_t kSBits = 21, kSMask = (1u << kSBits) - 1;
uint64_t* s_ka; uint64_t* s_kb; uint8_t* s_used; int32_t* s_cnt;
int32_t* SegSlot(uint64_t a, uint64_t b) {
  uint32_t h = (uint32_t)((a * 1000003u) ^ (b * 2654435761u)) & kSMask;
  for (;;) {
    if (!s_used[h]) { s_used[h] = 1; s_ka[h] = a; s_kb[h] = b; return s_cnt + (size_t)h * kNSeg; }
    if (s_ka[h] == a && s_kb[h] == b) return s_cnt + (size_t)h * kNSeg;
    h = (h + 1) & kSMask;
  }
}
uint64_t SufHash(const char* s, size_t len, int k) {   // FNV-1a over the last k letters
  size_t from = ((size_t)k >= len) ? 0 : len - (size_t)k;
  uint64_t h = 1469598103934665603ull;
  for (size_t i = from; i < len; ++i) { h ^= (unsigned char)s[i]; h *= 1099511628211ull; }
  return h;
}

int64_t* v_score;
bool CluLess(uint32_t a, uint32_t b) {
  if (v_score[a] != v_score[b]) return v_score[a] > v_score[b];
  return a < b;
}

// processing order: whole stream descending, ties by word ascending
uint32_t* o_cnt; uint32_t* o_off;
bool OrdLess(uint32_t a, uint32_t b) {
  if (o_cnt[a] != o_cnt[b]) return o_cnt[a] > o_cnt[b];
  return strcmp(W(o_off[a]), W(o_off[b])) < 0;
}

int32_t *f_cb, *f_fb, *f_db, *f_pb;

unsigned Lower(const char* cur, unsigned l, char* low) {
  unsigned n = l < kMaxTok ? l : kMaxTok - 1;
  for (unsigned j = 0; j < n; ++j)
    low[j] = (cur[j] >= 'A' && cur[j] <= 'Z') ? (char)(cur[j] + 32) : cur[j];
  low[n] = 0;
  return n;
}

// one pass: type frequencies + case/DF/first-occurrence statistics; token = maximal [A-Za-z] run
bool ScanFeatures(const char* path, uint32_t n3) {
  int64_t *c0 = (int64_t*)calloc(n3, 8), *c1 = (int64_t*)calloc(n3, 8);
  int64_t *c2 = (int64_t*)calloc(n3, 8), *c3 = (int64_t*)calloc(n3, 8);
  int64_t *dfa = (int64_t*)calloc(n3, 8), *fst = (int64_t*)malloc(8ull * n3);
  int32_t* lastpage = (int32_t*)malloc(4ull * n3);
  for (uint32_t i = 0; i < n3; ++i) { fst[i] = -1; lastpage[i] = -1; }
  FILE* f = fopen(path, "rb");
  if (!f) return false;
  const size_t kBuf = 1 << 22;
  char* buf = (char*)malloc(kBuf);
  char cur[kMaxTok], low[kMaxTok];
  unsigned l = 0;
  int64_t pos = 0, tokstart = 0;
  int page = 0, pgs = 0;
  static const char* PG = "<page>";
  size_t got;
  while ((got = fread(buf, 1, kBuf, f)) > 0) {
    for (size_t i = 0; i < got; ++i, ++pos) {
      int c = (unsigned char)buf[i];
      if (c == PG[pgs]) { if (++pgs == 6) { ++page; pgs = 0; } }
      else pgs = (c == '<') ? 1 : 0;
      int alpha = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
      if (alpha) {
        if (!l) tokstart = pos;
        if (l < kMaxTok - 1) cur[l++] = (char)c;
      } else if (l) {
        unsigned n = Lower(cur, l, low);
        uint32_t te = TFind(low, n, 1);
        ++t_cnt[te];
        uint32_t k = WFind(low, n);
        if (k != 0xffffffffu) {
          int anyup = 0, allup = 1;
          for (unsigned j = 0; j < n; ++j) {
            if (cur[j] >= 'A' && cur[j] <= 'Z') anyup = 1; else allup = 0;
          }
          int form;
          if (!anyup) form = 0;
          else if (allup && n > 1) form = 2;
          else {
            int rest = 1;
            for (unsigned j = 1; j < n; ++j) if (cur[j] >= 'A' && cur[j] <= 'Z') { rest = 0; break; }
            form = (cur[0] >= 'A' && cur[0] <= 'Z' && rest) ? 1 : 3;
          }
          if (form == 0) ++c0[k]; else if (form == 1) ++c1[k];
          else if (form == 2) ++c2[k]; else ++c3[k];
          if (lastpage[k] != page) { lastpage[k] = page; ++dfa[k]; }
          if (fst[k] < 0) fst[k] = tokstart;
        }
        l = 0;
      }
    }
  }
  if (l) {
    unsigned n = Lower(cur, l, low);
    ++t_cnt[TFind(low, n, 1)];
  }
  free(buf);
  fclose(f);
  static const int TH[8] = {10, 50, 150, 350, 600, 800, 950, 990};
  for (uint32_t k = 0; k < n3; ++k) {
    int64_t t = c0[k] + c1[k] + c2[k] + c3[k];
    int64_t capm = t ? (1000 * c1[k]) / t : 0;
    int q = 0;
    for (int j = 0; j < 8; ++j) if (capm >= TH[j]) q = j + 1;
    f_cb[k] = q;
    f_fb[k] = ILog2i((uint32_t)(t > 0 ? t : 1));
    f_db[k] = ILog2i((uint32_t)(dfa[k] > 0 ? dfa[k] : 1));
    f_pb[k] = fst[k] < 0 ? 0 : (int32_t)(fst[k] / 100000000LL > 9 ? 9 : fst[k] / 100000000LL);
  }
  free(c0); free(c1); free(c2); free(c3); free(dfa); free(fst); free(lastpage);
  return !g_full;
}

struct PairRing {
  uint32_t ring[64], ringw[64];
  int64_t p;
  size_t np;
  uint64_t* pairs;
  uint32_t* used;
};
void PairEmit(PairRing* z) {        // the pairs of the token kWin + 1 places back with its window
  int64_t cp = z->p - kWin - 1;
  if (cp >= 0) {
    uint32_t wc = z->ringw[cp & 63];
    if (wc != 0xffffffffu && z->used[wc] < kOccCap) {
      ++z->used[wc];
      for (int d = -kWin; d <= kWin; ++d) {
        if (!d) continue;
        int64_t q = cp + d;
        if (q < 0 || q >= z->p) continue;
        uint32_t cc = z->ring[q & 63];
        if (cc == 0xffffffffu) continue;
        if (z->pairs) z->pairs[z->np] = ((uint64_t)wc << 32) | cc;
        ++z->np;
      }
    }
  }
}
void PairPush(PairRing* z, char* cur, unsigned l) {
  unsigned n = l < kMaxTok ? l : kMaxTok - 1;
  cur[n] = 0;
  uint32_t iw = WFind(cur, n);
  uint32_t te = TFind(cur, n, 0);
  z->ringw[z->p & 63] = iw;
  z->ring[z->p & 63] = (te != 0xffffffffu) ? t_cid[te] : 0xffffffffu;
  ++z->p;
  PairEmit(z);
}
// co-occurrence pairs; pairs == 0 -> count only
size_t ScanPairs(const char* path, uint32_t n3, uint64_t* pairs, uint32_t* used) {
  memset(used, 0, 4ull * n3);
  PairRing z;
  for (int i = 0; i < 64; ++i) { z.ring[i] = 0xffffffffu; z.ringw[i] = 0xffffffffu; }
  z.p = 0;
  z.np = 0;
  z.pairs = pairs;
  z.used = used;
  FILE* f = fopen(path, "rb");
  if (!f) return 0;
  const size_t kBuf = 1 << 22;
  char* buf = (char*)malloc(kBuf);
  char cur[kMaxTok];
  unsigned l = 0;
  size_t got;
  while ((got = fread(buf, 1, kBuf, f)) > 0) {
    for (size_t i = 0; i < got; ++i) {
      int c = (unsigned char)buf[i];
      if (c >= 'A' && c <= 'Z') c += 32;
      if (c >= 'a' && c <= 'z') { if (l < kMaxTok - 1) cur[l++] = (char)c; }
      else if (l) { PairPush(&z, cur, l); l = 0; }
    }
  }
  if (l) { PairPush(&z, cur, l); l = 0; }
  for (int k = 0; k <= kWin; ++k) {
    z.ringw[z.p & 63] = 0xffffffffu; z.ring[z.p & 63] = 0xffffffffu; ++z.p;
    PairEmit(&z);
  }
  free(buf);
  fclose(f);
  return z.np;
}

#ifdef DICT_HINT_WRITER
// --- writer: the segment choice.  With every word of a run in the run's segment, the vote of a word
// over the clusters does not depend on the segments (a segment only filters the clusters), so one
// pass records each word's vote; the code length of any segment assignment is then the replay of the
// segment model and the cluster symbols on a copy of the coder state (cost mode).
struct Rec {
  uint32_t key[11];                 // segment table keys (compact ids)
  uint32_t run, cl;                 // dictionary run, cluster number (first occurrence)
  uint32_t off, len;                // vote list (clusters by score descending)
};
std::vector<Rec> g_rec;
std::vector<uint32_t> g_lcl;        // vote lists: cluster
std::vector<int64_t> g_lsc;         //             normalized score
uint32_t g_nkeys;
std::vector<int> g_runof_cl;        // cluster number -> dictionary run
const int kWt[11] = {8, 64, 512, 4096, 32768, 4, 32, 32, 8, 8, 4};

// code length (bits) of the cluster part for the segment assignment seg (run -> segment)
double Replay(const hdcm::Cm* snap, const std::vector<int>& seg, std::vector<int32_t>& cnt) {
  using namespace hdcm;
  static std::vector<uint8_t> mem;
  mem.assign((const uint8_t*)snap, (const uint8_t*)snap + sizeof(Cm));
  Cm* cm = (Cm*)mem.data();
  cm->mode = 2; cm->cost = 0;
  cnt.assign((size_t)g_nkeys * kNSeg, 0);
  uint32_t nopen = 0;
  for (const Rec& r : g_rec) {
    int64_t sc[kNSeg];
    for (int j = 0; j < kNSeg; ++j) sc[j] = 0;
    for (int k = 0; k < 11; ++k) {
      const int32_t* cc = &cnt[(size_t)r.key[k] * kNSeg];
      for (int j = 0; j < kNSeg; ++j) sc[j] += (int64_t)cc[j] * kWt[k];
    }
    int ordS[kNSeg];
    for (int j = 0; j < kNSeg; ++j) ordS[j] = j;
    for (int a2 = 1; a2 < kNSeg; ++a2) {
      int t3 = ordS[a2], b2 = a2 - 1;
      while (b2 >= 0 && sc[ordS[b2]] < sc[t3]) { ordS[b2 + 1] = ordS[b2]; --b2; }
      ordS[b2 + 1] = t3;
    }
    const int ds = seg[r.run];
    int ys = 0;
    while (ordS[ys] != ds) ++ys;
    int nz = 0;
    for (int j = 0; j < kNSeg; ++j) nz += sc[j] != 0;
    const int64_t s1 = sc[ordS[0]];
    const int r8 = R8(s1, sc[ordS[1]]), top = ordS[0], sec = ordS[1];
    cm->lim = 60; cm->lr = 20;
    int segsym = 0;
    while (segsym < kNSeg - 1) {
      Ctx(cm, 0, K(K(K(11, r8), top), segsym));
      Ctx(cm, 1, K(K(K(K(12, Lg((uint64_t)s1, 40) / 2), nz < 4 ? nz : 4), sec), segsym));
      Ctx(cm, 2, K(K(K(K(13, top), sec), r8 / 2), segsym));
      if (!Bit(cm, ys > segsym, 1 + segsym)) break;
      ++segsym;
    }
    cm->lim = 255; cm->lr = 6;
    for (int k = 0; k < 11; ++k) ++cnt[(size_t)r.key[k] * kNSeg + ds];
    // the vote restricted to the segment
    uint32_t nt = 0; int64_t v1 = 0, v2 = 0, v3 = 0; int rk = -1;
    for (uint32_t i = r.off; i < r.off + r.len; ++i) {
      uint32_t c = g_lcl[i];
      if (seg[g_runof_cl[c]] != ds) continue;
      if (nt == 0) v1 = g_lsc[i]; else if (nt == 1) v2 = g_lsc[i]; else if (nt == 2) v3 = g_lsc[i];
      if (c == r.cl) rk = (int)nt;
      ++nt;
    }
    const int r8b = R8(v1, nt > 1 ? v2 : 0), r83 = R8(v1, nt > 2 ? v3 : 0);
    const int lnt = Lg(nt, 5), ls = Lg((uint64_t)(nt ? v1 : 0), 40) / 3;
    Ctx(cm, 0, K(K(21, r8b), lnt)); Ctx(cm, 1, K(K(22, ls), lnt)); Ctx(cm, 2, K(23, Lg(nopen, 12)));
    const bool isnew = r.cl == nopen;
    if (Bit(cm, isnew, 10)) { ++nopen; continue; }
    Ctx(cm, 0, K(K(24, r8b), lnt)); Ctx(cm, 1, K(25, ls));
    const bool direct = rk < 0 || rk >= P.direct_from || rk >= 253;
    if (Bit(cm, direct, 11)) Bits(cm, (int)r.cl, Lg(nopen, 20), 8);
    else Rank(cm, rk, 24, 8, K(K(26, r8b), lnt), K(K(27, r83), ls), K(K(28, ds), segsym), 12);
  }
  return cm->cost;
}
// local search: one run at a time to the segment with the shortest code
void ChooseSegments(const hdcm::Cm* snap) {
  std::vector<int32_t> cnt;
  std::vector<int>& seg = P.seg;
  double best = Replay(snap, seg, cnt);
  if (P.verbose) fprintf(stderr, "segments: start %.0f bits\n", best);
  for (int sw = 0; sw < P.sweeps; ++sw) {
    double before = best;
    for (int r = 0; r < P.nrun; ++r) {
      const int cur = seg[r];
      int arg = cur;
      for (int s = 0; s < kNSeg; ++s) {
        if (s == cur) continue;
        seg[r] = s;
        double c = Replay(snap, seg, cnt);
        if (c < best - 1e-6) { best = c; arg = s; }
      }
      seg[r] = arg;
    }
    if (P.verbose) fprintf(stderr, "segments: sweep %d %.0f bits\n", sw + 1, best);
    if (before - best < 8) break;
  }
}
#endif

// ---------------------------------------------------------------------------
// core: the run of every word of bands 3+4 from the corpus + the coded cluster symbols.
// sg3 is sorted alphabetically.
bool DeriveRuns(const char* corpus, const uint32_t* sg3, uint32_t n3, uint32_t* run_of,
                uint32_t* nruns_out, hdcm::Cm* cm) {
  // --- word table
  w_slot = (uint32_t*)calloc((size_t)1 << kWBits, 4);
  w_off = (uint32_t*)malloc(4ull * n3);
  if (n3 > (1u << kWBits) / 2) return false;
  for (uint32_t i = 0; i < n3; ++i) { w_off[i] = sg3[i]; WInsert(i, sg3[i]); }

  // --- processing order (whole stream descending)
  uint32_t* order = (uint32_t*)malloc(4ull * n3);
  o_cnt = (uint32_t*)malloc(4ull * n3);
  o_off = (uint32_t*)malloc(4ull * n3);
  for (uint32_t i = 0; i < n3; ++i) {
    order[i] = i; o_off[i] = sg3[i];
    o_cnt[i] = CountOf(W(sg3[i]), ent_cnt);
  }
  Sort(order, n3, OrdLess);

  // --- head: the first-occurrence number of every dictionary run (a permutation)
  uint32_t nrun = 0;
#ifdef DICT_HINT_WRITER
  std::vector<uint32_t> head;
  std::vector<int> wrun(n3);
  if (cm->mode) {
    nrun = (uint32_t)P.nrun;
    head.assign(nrun, 0xffffffffu);
    g_runof_cl.assign(nrun, -1);
    uint32_t k = 0;
    for (uint32_t i = 0; i < n3; ++i) wrun[i] = P.run[RankOf(W(sg3[i]))];
    for (uint32_t oi = 0; oi < n3; ++oi) {
      int r = wrun[order[oi]];
      if (head[r] == 0xffffffffu) { g_runof_cl[k] = r; head[r] = k++; }
    }
    if (k != nrun) return false;
  }
#endif
  nrun = hdcm::Num(cm, nrun, 0x600);
  if (!nrun || nrun > n3) return false;
  uint32_t* dict_of_first = (uint32_t*)malloc(4ull * nrun);
  {
    uint32_t* hd = (uint32_t*)malloc(4ull * nrun);
#ifdef DICT_HINT_WRITER
    if (cm->mode) memcpy(hd, head.data(), 4ull * nrun);
#endif
    hdcm::Perm(cm, hd, nrun);
    for (uint32_t c = 0; c < nrun; ++c) dict_of_first[hd[c]] = c;
    free(hd);
  }

  // --- pass 1: type frequencies + word features
  tar.cap = 1 << 22; tar.p = (char*)malloc(tar.cap); tar.len = 0;
  t_slot = (uint32_t*)calloc((size_t)1 << kTBits, 4);
  t_off = (uint32_t*)malloc(4ull * kMaxEnt);
  t_cnt = (uint32_t*)malloc(4ull * kMaxEnt);
  t_cid = (uint32_t*)malloc(4ull * kMaxEnt);
  t_n = 0;
  f_cb = (int32_t*)calloc(n3, 4); f_fb = (int32_t*)calloc(n3, 4);
  f_db = (int32_t*)calloc(n3, 4); f_pb = (int32_t*)calloc(n3, 4);
  if (!ScanFeatures(corpus, n3)) return false;

  // --- context vocabulary: frequency window, IDs alphabetical
  uint32_t* cv = (uint32_t*)malloc(4ull * t_n);
  uint32_t ncv = 0;
  for (uint32_t i = 0; i < t_n; ++i)
    if (t_cnt[i] >= kCtxMinF && t_cnt[i] <= kCtxMaxF) cv[ncv++] = i;
  Sort(cv, ncv, TOffLess);
  for (uint32_t i = 0; i < ncv; ++i) t_cid[cv[i]] = i;
  const uint32_t NCTX = ncv;
  free(cv);

  // --- passes 2+3: co-occurrence pairs
  uint32_t* used = (uint32_t*)malloc(4ull * n3);
  size_t np = ScanPairs(corpus, n3, 0, used);
  uint64_t* pairs = (uint64_t*)malloc(np * 8 + 8);
  if (!pairs) return false;
  ScanPairs(corpus, n3, pairs, used);
  free(used);
  SortU64(pairs, np);

  // --- PPMI (fixed point Q16)
  uint64_t* Nw = (uint64_t*)calloc(n3, 8);
  uint64_t* Nc = (uint64_t*)calloc(NCTX + 1, 8);
  uint32_t* dfc = (uint32_t*)calloc(NCTX + 1, 4);
  uint64_t T = 0;
  for (size_t s = 0; s < np;) {
    size_t e = s; while (e < np && pairs[e] == pairs[s]) ++e;
    uint32_t w = (uint32_t)(pairs[s] >> 32), c = (uint32_t)pairs[s];
    uint64_t k = e - s;
    Nw[w] += k; Nc[c] += k; T += k; ++dfc[c];
    s = e;
  }
  int32_t lT = Log2Q16(T);
  uint32_t* woff = (uint32_t*)calloc(n3 + 1, 4);
  for (size_t s = 0; s < np;) {
    size_t e = s; while (e < np && pairs[e] == pairs[s]) ++e;
    uint32_t w = (uint32_t)(pairs[s] >> 32), c = (uint32_t)pairs[s];
    if (dfc[c] >= 2) {
      int64_t v = (int64_t)Log2Q16(e - s) + lT - Log2Q16(Nw[w]) - Log2Q16(Nc[c]);
      if (v > 0) ++woff[w + 1];
    }
    s = e;
  }
  for (uint32_t i = 0; i < n3; ++i) woff[i + 1] += woff[i];
  uint64_t* wkey = (uint64_t*)malloc((size_t)woff[n3] * 8 + 8);   // (~pp)<<32 | ctx
  if (!wkey) return false;
  {
    uint32_t* cur = (uint32_t*)malloc(4ull * (n3 + 1));
    memcpy(cur, woff, 4ull * (n3 + 1));
    for (size_t s = 0; s < np;) {
      size_t e = s; while (e < np && pairs[e] == pairs[s]) ++e;
      uint32_t w = (uint32_t)(pairs[s] >> 32), c = (uint32_t)pairs[s];
      if (dfc[c] >= 2) {
        int64_t v = (int64_t)Log2Q16(e - s) + lT - Log2Q16(Nw[w]) - Log2Q16(Nc[c]);
        if (v > 0) wkey[cur[w]++] = ((uint64_t)(0xffffffffu - (uint32_t)v) << 32) | c;
      }
      s = e;
    }
    free(cur);
  }
  free(pairs); free(Nw); free(Nc); free(dfc);

  // --- per word TOPK strongest features, L2-normalized to Q12
  uint32_t* foff = (uint32_t*)calloc(n3 + 1, 4);
  uint32_t* ffe = (uint32_t*)malloc(4ull * n3 * kTopK);
  int32_t* fve = (int32_t*)malloc(4ull * n3 * kTopK);
  if (!ffe || !fve) return false;
  {
    uint32_t nf = 0;
    for (uint32_t i = 0; i < n3; ++i) {
      uint32_t a = woff[i], b = woff[i + 1];
      SortU64(wkey + a, b - a);
      uint32_t m = b - a; if (m > (uint32_t)kTopK) m = kTopK;
      uint64_t ss = 0;
      for (uint32_t k = 0; k < m; ++k) {
        uint32_t val = 0xffffffffu - (uint32_t)(wkey[a + k] >> 32);
        ffe[nf + k] = (uint32_t)wkey[a + k];
        fve[nf + k] = (int32_t)val;
        ss += (uint64_t)val * val;
      }
      uint64_t nr = ISqrt64(ss); if (!nr) nr = 1;
      for (uint32_t k = 0; k < m; ++k)
        fve[nf + k] = (int32_t)((((int64_t)fve[nf + k]) << 12) / (int64_t)nr);
      nf += m;
      foff[i + 1] = nf;
    }
  }
  free(wkey); free(woff);

  // --- inverted index
  uint32_t* ioff = (uint32_t*)calloc(NCTX + 1, 4);
  for (uint32_t i = 0; i < n3; ++i)
    for (uint32_t k = foff[i]; k < foff[i + 1]; ++k) ++ioff[ffe[k] + 1];
  for (uint32_t c = 0; c < NCTX; ++c) ioff[c + 1] += ioff[c];
  uint32_t* ivw = (uint32_t*)malloc(4ull * ioff[NCTX] + 4);
  int32_t* ivv = (int32_t*)malloc(4ull * ioff[NCTX] + 4);
  if (!ivw || !ivv) return false;
  {
    uint32_t* cur = (uint32_t*)malloc(4ull * (NCTX + 1));
    memcpy(cur, ioff, 4ull * (NCTX + 1));
    for (uint32_t i = 0; i < n3; ++i)
      for (uint32_t k = foff[i]; k < foff[i + 1]; ++k) {
        uint32_t z = cur[ffe[k]]++;
        ivw[z] = i; ivv[z] = fve[k];
      }
    free(cur);
  }

  // --- main loop: segment (online model) + cluster (vote)
  s_ka = (uint64_t*)malloc(8ull << kSBits);
  s_kb = (uint64_t*)malloc(8ull << kSBits);
  s_used = (uint8_t*)malloc((size_t)1 << kSBits);
  s_cnt = (int32_t*)malloc(((size_t)kNSeg << kSBits) * 4);
  int64_t* wsim = (int64_t*)calloc(n3, 8);
  v_score = (int64_t*)calloc(nrun, 8);
  int32_t* fill = (int32_t*)malloc(4ull * nrun);
  uint32_t* touch = (uint32_t*)malloc(4ull * nrun);
  uint32_t* tw = (uint32_t*)malloc(4ull * n3);
  uint8_t* placed = (uint8_t*)malloc(n3);
  int32_t* dseg = (int32_t*)malloc(4ull * n3);
  uint32_t* dclu = (uint32_t*)malloc(4ull * n3);
  if (!s_ka || !s_kb || !s_used || !s_cnt) return false;
  uint64_t ka[12], kb[12];
  int wt[12];
#ifdef DICT_HINT_WRITER
  // writer: pass 0 records the votes (all in one segment, nothing coded), then the segments are
  // chosen, then pass 1 codes
  std::vector<uint8_t> snap;
  std::map<std::pair<uint64_t, uint64_t>, uint32_t> keyid;
  for (int pass = cm->mode ? 0 : 1; pass < 2; ++pass) {
    if (cm->mode && pass == 1) {
      snap.assign((const uint8_t*)cm, (const uint8_t*)cm + sizeof(hdcm::Cm));
      g_nkeys = (uint32_t)keyid.size();
      if (P.seg.size() != (size_t)nrun) P.seg.assign(nrun, 0);
      ChooseSegments((const hdcm::Cm*)snap.data());
    }
#endif
  memset(s_used, 0, (size_t)1 << kSBits);
  memset(s_cnt, 0, ((size_t)kNSeg << kSBits) * 4);
  memset(fill, 0, 4ull * nrun);
  memset(placed, 0, n3);
  uint32_t nopen = 0;
  for (uint32_t oi = 0; oi < n3; ++oi) {
    uint32_t w = order[oi];
    const char* s = W(sg3[w]);
    size_t len = strlen(s);
    int nk = 0;
    for (int k = 1; k <= 5; ++k) { ka[nk] = (uint64_t)(0x10 + k); kb[nk] = SufHash(s, len, k); wt[nk] = 1 << (3 * k); ++nk; }
    ka[nk] = 0x20; kb[nk] = (uint64_t)f_cb[w]; wt[nk] = 1 << 2; ++nk;
    ka[nk] = (uint64_t)(0x30 + f_cb[w]); kb[nk] = SufHash(s, len, 2); wt[nk] = 1 << 5; ++nk;
    ka[nk] = (uint64_t)(0x40 + f_cb[w]); kb[nk] = SufHash(s, len, 3); wt[nk] = 1 << 5; ++nk;
    ka[nk] = 0x50; kb[nk] = (uint64_t)(f_cb[w] * 64 + f_fb[w]); wt[nk] = 1 << 3; ++nk;
    ka[nk] = 0x60; kb[nk] = (uint64_t)(f_cb[w] * 64 + f_pb[w]); wt[nk] = 1 << 3; ++nk;
    ka[nk] = 0x70; kb[nk] = (uint64_t)(f_fb[w] * 64 + f_db[w]); wt[nk] = 1 << 2; ++nk;
    int ds, segsym = 0;
#ifdef DICT_HINT_WRITER
    uint32_t wcl = 0;
    if (cm->mode) wcl = head[wrun[w]];
    if (pass == 0) {
      Rec r;
      for (int k = 0; k < nk; ++k) {
        auto it = keyid.emplace(std::make_pair(ka[k], kb[k]), (uint32_t)keyid.size()).first;
        r.key[k] = it->second;
      }
      r.run = (uint32_t)wrun[w]; r.cl = wcl;
      g_rec.push_back(r);
      ds = 0;
    } else
#endif
    {
    int64_t sc[kNSeg];
    for (int j = 0; j < kNSeg; ++j) sc[j] = 0;
    for (int k = 0; k < nk; ++k) {
      int32_t* cc = SegSlot(ka[k], kb[k]);
      for (int j = 0; j < kNSeg; ++j) if (cc[j]) sc[j] += (int64_t)cc[j] * wt[k];
    }
    int ordS[kNSeg];
    for (int j = 0; j < kNSeg; ++j) ordS[j] = j;
    for (int a2 = 1; a2 < kNSeg; ++a2) {          // stable insertion sort
      int t3 = ordS[a2], b2 = a2 - 1;
      while (b2 >= 0 && sc[ordS[b2]] < sc[t3]) { ordS[b2 + 1] = ordS[b2]; --b2; }
      ordS[b2 + 1] = t3;
    }
    { using namespace hdcm;
      int nz = 0;
      for (int j = 0; j < kNSeg; ++j) nz += sc[j] != 0;
      const int64_t s1 = sc[ordS[0]];
      const int r8 = R8(s1, sc[ordS[1]]), top = ordS[0], sec = ordS[1];
      cm->lim = 60; cm->lr = 20;
      int ys = 0;
#ifdef DICT_HINT_WRITER
      if (cm->mode) while (ordS[ys] != P.seg[wrun[w]]) ++ys;
#endif
      while (segsym < kNSeg - 1) {
        Ctx(cm, 0, K(K(K(11, r8), top), segsym));
        Ctx(cm, 1, K(K(K(K(12, Lg((uint64_t)s1, 40) / 2), nz < 4 ? nz : 4), sec), segsym));
        Ctx(cm, 2, K(K(K(K(13, top), sec), r8 / 2), segsym));
        if (!Bit(cm, ys > segsym, 1 + segsym)) break;
        ++segsym;
      }
      cm->lim = 255; cm->lr = 6; }
    ds = ordS[segsym];
    for (int k = 0; k < nk; ++k) SegSlot(ka[k], kb[k])[ds]++;
    }
    dseg[w] = ds;
    // vote
    uint32_t ntw = 0, nt = 0;
    for (uint32_t k = foff[w]; k < foff[w + 1]; ++k) {
      uint32_t fx = ffe[k]; int32_t av = fve[k];
      for (uint32_t j = ioff[fx]; j < ioff[fx + 1]; ++j) {
        uint32_t v = ivw[j];
        if (v == w || !placed[v]) continue;
        if (wsim[v] == 0) tw[ntw++] = v;
        wsim[v] += ((int64_t)av * ivv[j]) >> 12;
      }
    }
    for (uint32_t k = 0; k < ntw; ++k) {
      uint32_t v = tw[k];
      if (wsim[v] > 0 && dseg[v] == ds) {
        uint32_t c = dclu[v];
        if (v_score[c] == 0) touch[nt++] = c;
        v_score[c] += wsim[v];
      }
    }
    for (uint32_t k = 0; k < ntw; ++k) wsim[tw[k]] = 0;
    for (uint32_t k = 0; k < nt; ++k)
      v_score[touch[k]] = (v_score[touch[k]] * 64) / (fill[touch[k]] + kNormK);
    Sort(touch, nt, CluLess);
    uint32_t cl;
#ifdef DICT_HINT_WRITER
    if (pass == 0) {
      Rec& r = g_rec.back();
      r.off = (uint32_t)g_lcl.size(); r.len = nt;
      for (uint32_t k = 0; k < nt; ++k) { g_lcl.push_back(touch[k]); g_lsc.push_back(v_score[touch[k]]); }
      cl = wcl;
      if (cl == nopen) ++nopen;
    } else
#endif
    { using namespace hdcm;
      int ys = 0;
      uint32_t ye = 0;
#ifdef DICT_HINT_WRITER
      if (cm->mode) {
        ye = wcl;
        int rk = -1;
        for (uint32_t k = 0; k < nt; ++k) if (touch[k] == wcl) { rk = (int)k; break; }
        if (wcl == nopen) ys = 253;
        else if (rk < 0 || rk >= P.direct_from || rk >= 253) ys = 254;
        else ys = rk;
      }
#endif
      const int64_t s1 = nt > 0 ? v_score[touch[0]] : 0;
      const int r8 = R8(s1, nt > 1 ? v_score[touch[1]] : 0);
      const int r83 = R8(s1, nt > 2 ? v_score[touch[2]] : 0);
      const int lnt = Lg(nt, 5), ls = Lg((uint64_t)s1, 40) / 3;
      Ctx(cm, 0, K(K(21, r8), lnt)); Ctx(cm, 1, K(K(22, ls), lnt)); Ctx(cm, 2, K(23, Lg(nopen, 12)));
      if (Bit(cm, ys == 253, 10)) cl = nopen++;
      else {
        Ctx(cm, 0, K(K(24, r8), lnt)); Ctx(cm, 1, K(25, ls));
        if (Bit(cm, ys == 254, 11)) cl = (uint32_t)Bits(cm, (int)ye, Lg(nopen, 20), 8);
        else {
          ys = Rank(cm, ys, 24, 8, K(K(26, r8), lnt), K(K(27, r83), ls), K(K(28, ds), segsym), 12);
          if (ys >= (int)nt) return false;
          cl = touch[ys];
        }
      } }
    for (uint32_t k = 0; k < nt; ++k) v_score[touch[k]] = 0;
    if (cl >= nrun) return false;
    dclu[w] = cl; placed[w] = 1; ++fill[cl];
  }
  if (nopen != nrun) return false;
#ifdef DICT_HINT_WRITER
  }
#endif
  for (uint32_t i = 0; i < n3; ++i) run_of[i] = dict_of_first[dclu[i]];
  *nruns_out = nrun;

  free(dict_of_first); free(w_slot); free(w_off);
  free(tar.p); free(t_slot); free(t_off); free(t_cnt); free(t_cid);
  free(f_cb); free(f_fb); free(f_db); free(f_pb);
  free(foff); free(ffe); free(fve); free(ioff); free(ivw); free(ivv);
  free(order); free(o_cnt); free(o_off);
  free(s_ka); free(s_kb); free(s_used); free(s_cnt);
  free(wsim); free(v_score); free(fill); free(touch); free(tw);
  free(placed); free(dseg); free(dclu);
  return true;
}

// The word list from the corpus and the hint stream (cm initialized); appended to text.
bool BuildDict(const char* corpus, hdcm::Cm* cm, std::vector<uint8_t>* text) {
  using namespace hdcm;
  // --- steps 1+2: candidate set
  ar.cap = 1 << 22; ar.p = (char*)malloc(ar.cap); ar.len = 0;
  slot = (uint32_t*)calloc((size_t)1 << kHashBits, 4);
  ent_off = (uint32_t*)malloc(4ull * kMaxEnt);
  ent_cnt = (uint32_t*)malloc(4ull * kMaxEnt);
  ent_c100 = (uint32_t*)malloc(4ull * kMaxEnt);
  ent_cap = (uint32_t*)malloc(4ull * kMaxEnt);
  ent_df = (uint32_t*)malloc(4ull * kMaxEnt);
  ent_lp = (uint32_t*)malloc(4ull * kMaxEnt);
  n_ent = 0; g_page = 0; g_full = false;
  if (!CountWords(corpus)) return false;
  uint32_t* idx = (uint32_t*)malloc(4ull * n_ent + 4);
  uint32_t n_idx = 0;
  for (uint32_t i = 0; i < n_ent; ++i) if (ent_cnt[i] >= 2) idx[n_idx++] = i;
  Sort(idx, n_idx, ScoreLess);
  uint32_t nc = n_idx < (uint32_t)kCand ? n_idx : (uint32_t)kCand;
  uint32_t* cand = (uint32_t*)malloc(4ull * nc + 4);       // offsets in arena
  uint32_t* ridx = (uint32_t*)malloc(4ull * nc + 4);       // alphabetical order of the score ranks
  for (uint32_t i = 0; i < nc; ++i) ridx[i] = i;
  g_idx = idx;
  Sort(ridx, nc, RankOffLess);
  for (uint32_t i = 0; i < nc; ++i) cand[i] = ent_off[idx[ridx[i]]];

  // --- H1: deletion list
  uint8_t* del = (uint8_t*)calloc(nc + 1, 1);
#ifdef DICT_HINT_WRITER
  if (cm->mode) for (uint32_t i = 0; i < nc; ++i) del[i] = RankOf(W(cand[i])) < 0;
#endif
  {
    int prev = 0;
    for (uint32_t i = 0; i < nc; ++i) {
      const uint32_t e = idx[ridx[i]], r = ridx[i] + 1, cnt = ent_cnt[e];
      size_t len = strlen(W(cand[i]));
      if (len > 14) len = 14;
      const int lc = Lg(cnt, 24);
      Ctx(cm, 0, K(1, r / 2000));
      Ctx(cm, 1, K(K(2, lc), (uint32_t)len));
      Ctx(cm, 2, K(K(K(3, r / 8000), (uint32_t)len), prev));
      Ctx(cm, 3, K(K(4, Q(ent_c100[e], cnt, 8)), lc / 2));
      Ctx(cm, 4, K(K(5, Q(ent_df[e], cnt, 8)), lc / 2));
      Ctx(cm, 5, K(K(6, Q(ent_cap[e], cnt, 8)), (uint32_t)len));
      prev = del[i] = (uint8_t)Bit(cm, del[i], 0);
    }
  }
  free(ridx); free(idx);
  uint32_t* kept = (uint32_t*)malloc(4ull * nc + 4);
  uint32_t nk = 0;
  for (uint32_t i = 0; i < nc; ++i) if (!del[i]) kept[nk++] = cand[i];
  free(del); free(cand);
  const uint32_t kShort = 1024;
  uint32_t* sp = (uint32_t*)malloc(4ull * n_ent + 4);
  uint32_t nsp = 0;
  for (uint32_t e = 0; e < n_ent; ++e)
    if (ent_cnt[e] >= 2 && strlen(W(ent_off[e])) <= 3) sp[nsp++] = e;
  Sort(sp, nsp, CntLess);
  if (nsp > kShort) nsp = kShort;
  uint8_t* inl = (uint8_t*)calloc(27 * 27 * 27, 1);

  // --- H2: insertions, merged into the sorted list (ours: coded in the stream, each word as the
  // gap to the previous insertion, the prefix shared with the word before it and the rest)
  uint32_t n_ins = 0;
#ifdef DICT_HINT_WRITER
  std::vector<std::string> ins;     // dictionary words neither kept nor short-listed
  std::vector<uint32_t> ins_at;     // their places in the merged list
  if (cm->mode) {
    std::unordered_map<std::string, int> have;
    for (uint32_t i = 0; i < nk; ++i) have[W(kept[i])] = 1;
    for (uint32_t i = 0; i < nsp; ++i) {
      const char* w = W(ent_off[sp[i]]);
      if (RankOf(w) >= 0 && !have.count(w)) { inl[SKey(w)] = 1; have[w] = 1; }
    }
    for (auto& kv : P.rank) if (!have.count(kv.first)) ins.push_back(kv.first);
    std::sort(ins.begin(), ins.end());
    uint32_t src = 0;
    for (size_t i = 0; i < ins.size(); ++i) {
      while (src < nk && strcmp(W(kept[src]), ins[i].c_str()) < 0) ++src;
      ins_at.push_back(src + (uint32_t)i);
    }
    n_ins = (uint32_t)ins.size();
  }
#endif
  n_ins = Num(cm, n_ins, 0x300);
  uint32_t kTotal = nk + n_ins;
  uint32_t* fin = (uint32_t*)malloc(4ull * (kTotal + nsp) + 4);
  {
    uint32_t src = 0, dst = 0, acc = 0;
    char tmp[80];
    for (uint32_t i = 0; i < n_ins; ++i) {
      uint32_t gap = 0;
#ifdef DICT_HINT_WRITER
      if (cm->mode) gap = ins_at[i] - (i ? ins_at[i - 1] + 1 : 0);
#endif
      acc = (i ? acc + 1 : 0) + Num(cm, gap, 0x400);
      while (dst < acc) {
        if (src >= nk) return false;
        fin[dst++] = kept[src++];
      }
      const char* prev = dst > 0 ? W(fin[dst - 1]) : "";
      uint32_t lcp = 0, plen = (uint32_t)strlen(prev);
#ifdef DICT_HINT_WRITER
      const char* target = cm->mode ? ins[i].c_str() : "";
      if (cm->mode) while (lcp < plen && prev[lcp] == target[lcp]) ++lcp;
#endif
      lcp = (uint32_t)Bits(cm, (int)lcp, 6, 41);
      if (lcp > plen) return false;
      memcpy(tmp, prev, lcp);
      size_t k = lcp;
      for (;;) {                      // letters 1..26, 0 ends the word
        int y = 0;
#ifdef DICT_HINT_WRITER
        if (cm->mode) y = target[k] ? target[k] - 'a' + 1 : 0;
#endif
        y = Bits(cm, y, 5, K(K(42, k ? tmp[k - 1] : 0), k > 1 ? tmp[k - 2] : 0));
        if (!y) break;
        if (y > 26 || k + 1 >= sizeof(tmp)) return false;
        tmp[k++] = (char)('a' + y - 1);
      }
      fin[dst++] = ArenaPut(&ar, tmp, k);
    }
    while (dst < kTotal) {
      if (src >= nk) return false;
      fin[dst++] = kept[src++];
    }
    if (src != nk) return false;
  }
  free(kept);
  {
    uint32_t nm = 0;
    for (uint32_t i = 0; i < nsp; ++i) {
      const char* w = W(ent_off[sp[i]]);
      Ctx(cm, 0, K(7, Lg(i + 1, 12)));
      Ctx(cm, 1, K(K(8, (uint32_t)strlen(w)), Lg(i + 1, 12) / 2));
      if (Bit(cm, inl[SKey(w)], 2)) fin[kTotal + nm++] = ent_off[sp[i]];
    }
    kTotal += nm;
    Sort(fin, kTotal, OffLess);
  }
  free(inl); free(sp);
  for (uint32_t i = 1; i < kTotal; ++i) if (!OffLess(fin[i - 1], fin[i])) return false;

  // --- bands by the first-100-MB count, then the exceptions (ours: coded in the stream)
  uint8_t* band = (uint8_t*)malloc(kTotal + 1);
  { uint32_t* ord = (uint32_t*)malloc(4ull * kTotal + 4);
    o_cnt = (uint32_t*)malloc(4ull * kTotal + 4);
    o_off = (uint32_t*)malloc(4ull * kTotal + 4);
    for (uint32_t i = 0; i < kTotal; ++i) {
      ord[i] = i; o_off[i] = fin[i];
      o_cnt[i] = CountOf(W(fin[i]), ent_c100);
    }
    Sort(ord, kTotal, OrdLess);
    for (uint32_t i = 0; i < kTotal; ++i)
      band[ord[i]] = (uint8_t)(i < (uint32_t)kG1 ? 0 : (i < (uint32_t)(kG1 + kG2) ? 1 : 2));
    free(ord); free(o_cnt); free(o_off); }
  {
    uint32_t ne = 0;
#ifdef DICT_HINT_WRITER
    std::vector<uint32_t> ex;
    if (cm->mode) {
      for (uint32_t i = 0; i < kTotal; ++i) {
        int r = RankOf(W(fin[i]));
        int b = r < kBand1End ? 0 : r < kBand2End ? 1 : 2;
        if (b != band[i]) ex.push_back(i | (uint32_t)b << 30);
      }
      ne = (uint32_t)ex.size();
    }
#endif
    ne = Num(cm, ne, 0x500);
    uint32_t at = 0;
    for (uint32_t i = 0; i < ne; ++i) {
      uint32_t gap = 0, b = 0;
#ifdef DICT_HINT_WRITER
      if (cm->mode) {
        gap = (ex[i] & 0x3fffffff) - (i ? at + 1 : 0);
        b = ex[i] >> 30;
      }
#endif
      at = (i ? at + 1 : 0) + Num(cm, gap, 0x510);
      if (at >= kTotal) return false;
      band[at] = (uint8_t)Bits(cm, (int)b, 2, 52);
    }
  }

  // --- groups and ranks
  uint32_t* sg1 = (uint32_t*)malloc(4ull * kG1);
  uint32_t* sg2 = (uint32_t*)malloc(4ull * kG2);
  uint32_t* sg3 = (uint32_t*)malloc(4ull * kTotal + 4);
  uint32_t n1 = 0, n2 = 0, n3 = 0;
  for (uint32_t i = 0; i < kTotal; ++i) {
    uint8_t g = band[i];
    if (g == 0) { if (n1 == kG1) return false; sg1[n1++] = fin[i]; }
    else if (g == 1) { if (n2 == kG2) return false; sg2[n2++] = fin[i]; }
    else if (g == 2) sg3[n3++] = fin[i];
    else return false;
  }
  free(band);
  if (n1 != kG1 || n2 != kG2 || !n3) return false;
  uint32_t* g1 = (uint32_t*)malloc(4ull * kG1);
  uint32_t* g2 = (uint32_t*)malloc(4ull * kG2);
  uint32_t* rk = (uint32_t*)malloc(4ull * kG2);
#ifdef DICT_HINT_WRITER
  if (cm->mode) for (uint32_t i = 0; i < kG1; ++i) rk[i] = (uint32_t)RankOf(W(sg1[i]));
#endif
  Perm(cm, rk, kG1);
  for (uint32_t i = 0; i < kG1; ++i) g1[rk[i]] = sg1[i];
  uint32_t* ord2 = (uint32_t*)malloc(4ull * n2);
  memcpy(ord2, sg2, 4ull * n2);
  Sort(ord2, n2, RevLess);
#ifdef DICT_HINT_WRITER
  if (cm->mode) for (uint32_t i = 0; i < n2; ++i) rk[i] = (uint32_t)(RankOf(W(ord2[i])) - kG1);
#endif
  Perm(cm, rk, n2);
  for (uint32_t i = 0; i < n2; ++i) g2[rk[i]] = ord2[i];
  free(rk);

  uint32_t* rid32 = (uint32_t*)malloc(4ull * n3);
  uint32_t nruns = 0;
  if (!DeriveRuns(corpus, sg3, n3, rid32, &nruns, cm)) return false;
  uint32_t* start = (uint32_t*)calloc(nruns + 1, 4);
  for (uint32_t i = 0; i < n3; ++i) ++start[rid32[i] + 1];
  for (uint32_t r = 0; r < nruns; ++r) start[r + 1] += start[r];
  uint32_t* g3 = (uint32_t*)malloc(4ull * n3);
  { uint32_t* fillp = (uint32_t*)malloc(4ull * nruns);
    memcpy(fillp, start, 4ull * nruns);
    for (uint32_t i = 0; i < n3; ++i) g3[fillp[rid32[i]]++] = sg3[i];
    free(fillp); }
  free(rid32);

  // --- output
  auto put = [&](uint32_t off) {
    const char* w = W(off);
    text->insert(text->end(), w, w + strlen(w));
    text->push_back('\n');
  };
  for (uint32_t i = 0; i < kG1; ++i) put(g1[i]);
  for (uint32_t i = 0; i < kG2; ++i) put(g2[i]);
  for (uint32_t i = 0; i < n3; ++i) put(g3[i]);

  // give everything back: compression continues straight into the model run
  free(g3); free(start);
  free(g1); free(g2); free(ord2); free(sg1); free(sg2); free(sg3);
  free(fin);
  free(ar.p); ar.p = nullptr; ar.len = ar.cap = 0;
  free(slot); free(ent_off); free(ent_cnt); free(ent_c100); free(ent_cap); free(ent_df); free(ent_lp);
  n_ent = 0;
  return true;
}

uint64_t Fingerprint(const uint8_t* p, size_t n) {
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

bool Input(const char* path, std::vector<uint8_t>& bytes) {
  FILE* f = fopen(path, "rb");
  if (!f) return false;
  long n = fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1;
  bool ok = n > 0 && n <= (16 << 20) && fseek(f, 0, SEEK_SET) == 0;
  if (ok) {
    bytes.resize(size_t(n));
    ok = fread(bytes.data(), 1, bytes.size(), f) == bytes.size();
  }
  fclose(f);
  return ok;
}

bool Output(const char* path, const std::vector<uint8_t>& bytes) {
  FILE* f = fopen(path, "wb");
  if (!f) return false;
  bool ok = fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
  return fclose(f) == 0 && ok;
}

const int kHead = 10;               // 'h' 2, FNV-64 of the word list (little endian)
}  // namespace

#ifndef DICT_HINT_WRITER
bool RestoreHints(const char* corpus, const char* hints, const char* destination) {
  std::vector<uint8_t> data, text;
  if (!Input(hints, data) || data.size() < kHead || data[0] != 'h' || data[1] != 2) return false;
  uint64_t hash = 0;
  for (int i = 0; i < 8; ++i) hash |= uint64_t(data[2 + i]) << (8 * i);
  std::vector<hdcm::Cm> cm(1);
  hdcm::Init(cm.data(), data.data() + kHead, data.size() - kHead, 255, 6);
  return BuildDict(corpus, cm.data(), &text) && Fingerprint(text.data(), text.size()) == hash &&
         Output(destination, text);
}
#else
bool MakeHints(const char* corpus, const char* dictionary, const char* destination) {
  std::vector<uint8_t> text;
  if (!Input(dictionary, text)) return false;
  // the word list: one word per line, a..z only
  std::vector<std::string> words;
  std::string w;
  for (uint8_t c : text) {
    if (c == '\n') {
      if (w.empty() || words.size() == (size_t)kMaxCoded || P.rank.count(w)) return false;
      P.rank[w] = (int)words.size();
      words.push_back(w);
      w.clear();
    } else if (c >= 'a' && c <= 'z' && w.size() < (size_t)kMaxWordLen) w.push_back((char)c);
    else return false;
  }
  if (!w.empty() || words.size() <= (size_t)kBand2End) return false;
  P.run.assign(words.size(), -1);
  int runs = 0;
  for (size_t i = kBand2End; i < words.size(); ++i) {
    if (i > (size_t)kBand2End && !(words[i - 1] < words[i])) ++runs;
    P.run[i] = runs;
  }
  P.nrun = runs + 1;
  if (const char* e = getenv("HINT_SEGFILE")) {      // optional start assignment: one segment per run
    FILE* f = fopen(e, "r");
    int s;
    while (f && fscanf(f, "%d", &s) == 1) P.seg.push_back(s);
    if (f) fclose(f);
    if (P.seg.size() != (size_t)P.nrun) P.seg.clear();
  }
  if (P.seg.empty() && Fingerprint(text.data(), text.size()) == kSegDict &&
      sizeof(kSegTable) - 1 == (size_t)P.nrun) {
    for (int r = 0; r < P.nrun; ++r) P.seg.push_back(kSegTable[r] - '0');
    P.sweeps = 0;
  }
  if (const char* e = getenv("HINT_SWEEPS")) P.sweeps = atoi(e);
  if (const char* e = getenv("HINT_DIRECT")) P.direct_from = atoi(e);
  std::vector<uint8_t> data(kHead), stream, back;
  std::vector<hdcm::Cm> cm(1);
  hdcm::Init(cm.data(), nullptr, 0, 255, 6);
  cm[0].mode = 1; cm[0].out = &stream;
  if (!BuildDict(corpus, cm.data(), &back) || back != text) {
    fprintf(stderr, "writer: the derivation does not give the word list (%zu B)\n", back.size());
    if (const char* e = getenv("HINT_DUMP")) Output(e, back);
    return false;
  }
  // flush: the reader pads with zero bytes, so one byte (or none) closes the interval
  { hdcm::Cm* c = cm.data();
    uint32_t b = (c->x1 & 0xffffffu) ? (c->x1 >> 24) + 1 : (c->x1 >> 24);
    stream.push_back((uint8_t)b);
    while (!stream.empty() && stream.back() == 0) stream.pop_back(); }
  uint64_t hash = Fingerprint(text.data(), text.size());
  data[0] = 'h'; data[1] = 2;
  for (int i = 0; i < 8; ++i) data[2 + i] = uint8_t(hash >> (8 * i));
  data.insert(data.end(), stream.begin(), stream.end());
  if (P.verbose) {
    fprintf(stderr, "writer: %zu words, %d runs, block %zu B\n", words.size(), P.nrun, data.size());
    if (const char* e = getenv("HINT_SEGOUT")) {
      FILE* f = fopen(e, "w");
      for (int s : P.seg) fprintf(f, "%d\n", s);
      if (f) fclose(f);
    }
  }
  return Output(destination, data);
}
#endif
}  // namespace dict

#ifdef DICT_HINT_WRITER
int main(int argc, char** argv) {
  return argc == 4 && dict::MakeHints(argv[1], argv[2], argv[3]) ? 0 : 1;
}
#endif
