// derive.cpp - hint-free dictionary derivation from the corpus (SPEC 4 "Dictionary derivation
// in the compressor").  TOOL ONLY: not needed while frozen/english.dic is used.  No other file
// of src/dict references it, so --gc-sections drops it unless DeriveDictionary is called;
// compiling with -DDICT_NO_DERIVE replaces it by a stub that returns false (for a binary whose
// caller still references it, e.g. src/main.cpp's "-e -" path).
//
// What the original's hint package encodes, and what we do instead
// -----------------------------------------------------------------
// The hints carry (1) a keep/delete bit for each of 145,000 score-ranked candidates, (2) 260
// inserted words, (3) a keep bit for each of 1,024 short words, (4) 48 band exceptions, (5)
// free permutations of band 1 and band 2, (6) a cluster (run) assignment for bands 3/4 with a
// run order.  The models of the hint coder only make those choices cheap to transmit; the
// choices themselves were made offline by the hint builder (in all likelihood they reproduce
// an older hand-tuned word list).  The decompressor never needs them: the dictionary travels
// as the slot-1 article.  So a hint-free derivation needs no hint package at all (zero bytes
// in comp9) and only has to make good choices by itself:
//
//   (1)-(3) selection:  maximise the bytes saved by the transform, exactly as the transform
//           will use the words (whole-word codes plus the partial-word rule with prefixes of
//           >= 7 letters, band-dependent code lengths 1/2/3), by a fixed-point iteration of
//           marginal values ("policy 1").  Policy 0 is the plain spec score order.
//   (4)     bands: by count among the selected words (the spec's band rule), with the count
//           taken over the text the transform will actually see (see count_mode below).
//   (5)     band 1 and band 2 order: words with similar contexts get neighbouring codes, so
//           the lead byte of a code tells the models the word class.  Band 1: a greedy
//           nearest-neighbour chain; band 2: spherical k-means (48 clusters ~ one lead byte
//           each), clusters chained by centroid similarity, words alphabetical inside.
//   (6)     bands 3/4 runs: the spec's two-level structure (a morphological "segment", then a
//           context cluster inside it) made deterministic: 9 segments from suffix and
//           capitalisation, k-means with ~80 words per cluster (the original has 638 runs for
//           ~51k words, i.e. 80 per run = one second-byte group), clusters chained, words
//           alphabetical within a run (which is what the run marks of the article expect).
//   Context vectors: random indexing (sparse +-1 projections, 256 dims) of the left word, the
//   right word and a +-2..4 bag, over the context vocabulary of the spec (tokens with counts
//   20..60,000), idf weighted, first 2,000 occurrences per word, centred and normalised; this
//   replaces the spec's PPMI + inverted index (the same information at a fraction of the cost).
//
// Counting.  count_mode 1 (default) counts the words where the transform will see them: XML
// tags and entity names of raw enwik9 are skipped and every page contributes one "page" (the
// "  </page>" separator line of the page form) and "minor" per <minor/>; count_mode 0 is the
// spec's raw count.  Everything is deterministic (fixed seeds, total orders); unlike the
// original's it need not be bit-identical across machines because only the compressor runs it.
//
// Pins: "a"/"an" are placed at ranks 68/70 and "redirect"/"page"/"title" at 1300/1304/1307
// (the spec's ranks, which other chapters quote as byte constants, e.g. the page anchor
// 20 20 4C 2F DF 98 4E 0A) whenever the word lies in that band anyway.
//
// Code size: one out-of-line heap sort on uint32 indices with a callback comparator replaces the
// std::sort instantiations (every order here is total: ties are broken by the alphabetical rank,
// so any correct sort gives the same result).  The experimental options (policies 0..2, count
// mode 1, banding by whole-file counts, spread weighting, the statistics dump) are compiled only
// with -DDICT_DERIVE_EXPERIMENTS (src/dict/build.sh sets it for the tools); without it they fall
// back to the defaults, which are the shipped behaviour (as do the unordered variants
// order_band2 / order_runs = false).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "internal.h"

#ifndef DICT_NO_DERIVE

namespace dict {

DICT_COLD_BEGIN
namespace {

double Now() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

inline bool IsLetter(uint8_t c) { return uint8_t((c | 0x20) - 'a') < 26; }

// ------------------------------------------------------------------ token table
struct Tok {
  uint64_t h;
  uint32_t off;
  uint8_t len;
  uint32_t cnt = 0, cnt100 = 0, cap = 0, upper = 0, pages = 0, lastpage = 0;
  uint64_t first = UINT64_MAX;
};

class TokTab {
 public:
  TokTab() { Rehash(1 << 22); }
  std::vector<Tok> e;
  std::string arena;

  static uint64_t Hash(const char* w, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) h = (h ^ uint8_t(w[i])) * 1099511628211ull;
    return h;
  }
  // Returns the entry index (inserting if needed).
  uint32_t Get(const char* w, size_t n, uint64_t h) {
    size_t s = size_t(h) & mask_;
    while (uint32_t v = slots_[s]) {
      Tok& t = e[v - 1];
      if (t.h == h && t.len == n && memcmp(arena.data() + t.off, w, n) == 0) return v - 1;
      s = (s + 1) & mask_;
    }
    Tok t;
    t.h = h;
    t.off = uint32_t(arena.size());
    t.len = uint8_t(n);
    arena.append(w, n);
    e.push_back(t);
    slots_[s] = uint32_t(e.size());
    if (e.size() * 2 > slots_.size()) Rehash(slots_.size() * 2);
    return uint32_t(e.size() - 1);
  }
  int64_t Find(const char* w, size_t n) const {
    uint64_t h = Hash(w, n);
    size_t s = size_t(h) & mask_;
    while (uint32_t v = slots_[s]) {
      const Tok& t = e[v - 1];
      if (t.h == h && t.len == n && memcmp(arena.data() + t.off, w, n) == 0) return v - 1;
      s = (s + 1) & mask_;
    }
    return -1;
  }
  std::string Str(uint32_t i) const { return arena.substr(e[i].off, e[i].len); }

 private:
  void Rehash(size_t cap) {
    slots_.assign(cap, 0);
    mask_ = cap - 1;
    for (size_t i = 0; i < e.size(); i++) {
      size_t s = size_t(e[i].h) & mask_;
      while (slots_[s]) s = (s + 1) & mask_;
      slots_[s] = uint32_t(i + 1);
    }
  }
  std::vector<uint32_t> slots_;
  size_t mask_ = 0;
};

// Tokeniser of step 1: a lower-case letter after more than one capital, a capital after a
// lower-case letter, or a non-letter ends the token; folded; letters beyond the 79th dropped.
// count_mode 1 additionally skips XML tags and entity names.  Calls tok(ctx, word, len, ncap,
// start, end) for every token and page(ctx) at every "<page>".  Not a template: one copy.
typedef void (*TokFn)(void* ctx, const char* w, int len, int nup, size_t start, size_t end);
typedef void (*PageFn)(void* ctx);
void Tokenise(const uint8_t* p, size_t n, int mode, TokFn tok, PageFn page, void* ctx) {
  char w[80];
  int len = 0, nup = 0, nlow = 0;
  size_t start = 0;
  bool in_tag = false, in_ent = false;
#ifndef DICT_DERIVE_EXPERIMENTS
  mode = 0;
#endif
  for (size_t i = 0; i < n; i++) {
    uint8_t c = p[i];
    if (mode == 1) {
      if (in_tag) {
        if (c == '>') {
          in_tag = false;
          // "</page>" and "<minor />": count the words the page form keeps
          if (i >= 6 && memcmp(p + i - 6, "</page", 6) == 0) tok(ctx, "page", 4, 0, i, i);
          if (i >= 8 && memcmp(p + i - 8, "<minor /", 8) == 0) tok(ctx, "minor", 5, 0, i, i);
          if (i >= 5 && memcmp(p + i - 5, "<page", 5) == 0 && page) page(ctx);
        }
        continue;
      }
      if (in_ent) {
        if (IsLetter(c)) continue;
        in_ent = false;
        if (c == ';') continue;
      }
      if (c == '<' || c == '&') {
        if (len) tok(ctx, w, len, nup, start, i);
        len = nup = nlow = 0;
        (c == '<' ? in_tag : in_ent) = true;
        continue;
      }
    } else if (c == '>' && i >= 5 && memcmp(p + i - 5, "<page", 5) == 0 && page) {
      page(ctx);
    }
    if (IsLetter(c)) {
      bool up = c < 'a';
      if (len && ((!up && nup > 1) || (up && nlow > 0))) {
        tok(ctx, w, len, nup, start, i);
        len = nup = nlow = 0;
      }
      if (len == 0) start = i;
      if (len < 79) w[len++] = char(c | 0x20);
      if (up) nup++;
      else nlow++;
    } else if (len) {
      tok(ctx, w, len, nup, start, i);
      len = nup = nlow = 0;
    }
  }
  if (len) tok(ctx, w, len, nup, start, n);
}

// ------------------------------------------------------------------ one sort
// Heap sort of a[0..n) by less(x, y, ctx).  Not stable; every caller's order is total.
typedef bool (*LessFn)(uint32_t, uint32_t, const void*);
void SortIdx(uint32_t* a, size_t n, LessFn less, const void* ctx) {
  auto sift = [&](size_t i, size_t m) {
    uint32_t v = a[i];
    for (;;) {
      size_t c = 2 * i + 1;
      if (c >= m) break;
      if (c + 1 < m && less(a[c], a[c + 1], ctx)) c++;
      if (!less(v, a[c], ctx)) break;
      a[i] = a[c];
      i = c;
    }
    a[i] = v;
  };
  for (size_t i = n / 2; i-- > 0;) sift(i, n);
  for (size_t m = n; m > 1; m--) {
    std::swap(a[0], a[m - 1]);
    sift(0, m - 1);
  }
}

// Order by a 64-bit key (descending) with the alphabetical rank (ascending) as tie-break; key
// and rank are indexed by the sorted values.
struct KeyCtx {
  const uint64_t* key;
  const uint32_t* rank;
};
bool LessKeyDesc(uint32_t x, uint32_t y, const void* c) {
  const KeyCtx& k = *static_cast<const KeyCtx*>(c);
  if (k.key[x] != k.key[y]) return k.key[x] > k.key[y];
  return k.rank[x] < k.rank[y];
}
bool LessRank(uint32_t x, uint32_t y, const void* c) {
  const uint32_t* r = static_cast<const uint32_t*>(c);
  return r[x] < r[y];
}
// Orderable bits of a double (equal values, also -0 and +0, give equal keys).
uint64_t DKey(double d) {
  if (d == 0) d = 0;
  uint64_t b;
  memcpy(&b, &d, 8);
  return (b >> 63) ? ~b : b | (uint64_t(1) << 63);
}
// Sorts the values v (indices into key/rank) by key descending, rank ascending.
void SortByKey(std::vector<uint32_t>* v, const uint64_t* key, const uint32_t* rank) {
  KeyCtx k{key, rank};
  SortIdx(v->data(), v->size(), LessKeyDesc, &k);
}

// ------------------------------------------------------------------ random indexing
constexpr int kDim = 256;
constexpr int kNnz = 8;

struct Proj {  // sparse +-1 projection of (slot, context id)
  static void Get(int slot, uint32_t ctx, int* idx, float* sgn) {
    uint64_t x = (uint64_t(slot) << 40) ^ (uint64_t(ctx) * 0x9E3779B97F4A7C15ull) ^ 0x1234567ull;
    for (int k = 0; k < kNnz; k++) {
      x ^= x >> 33;
      x *= 0xff51afd7ed558ccdull;
      x ^= x >> 33;
      x *= 0xc4ceb9fe1a85ec53ull;
      x ^= x >> 33;
      idx[k] = int(x % kDim);
      sgn[k] = (x >> 40) & 1 ? 1.f : -1.f;
      x += 0x632BE59BD9B4E019ull + uint64_t(k);
    }
  }
};

inline float Dot(const float* a, const float* b) {
  float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  for (int i = 0; i < kDim; i += 4) {
    s0 += a[i] * b[i];
    s1 += a[i + 1] * b[i + 1];
    s2 += a[i + 2] * b[i + 2];
    s3 += a[i + 3] * b[i + 3];
  }
  return (s0 + s1) + (s2 + s3);
}
void Normalise(float* v) {
  double s = 0;
  for (int i = 0; i < kDim; i++) s += double(v[i]) * v[i];
  float k = s > 0 ? float(1.0 / std::sqrt(s)) : 0.f;
  for (int i = 0; i < kDim; i++) v[i] *= k;
}

typedef std::vector<uint32_t> U32s;

// Spherical k-means; deterministic init (farthest-point from the most frequent item).
// items are indices into V (row-major kDim floats), given in priority order.  Returns the
// assignment; *cent_out holds k (or 1) normalised centroids.
U32s KMeans(const U32s& items, const std::vector<float>& V, int k, std::vector<float>* cent_out) {
  int n = int(items.size());
  U32s asg(size_t(n), 0);
  if (k <= 1 || n <= 1) {
    cent_out->assign(kDim, 0.f);
    for (int i = 0; i < n; i++)
      for (int d = 0; d < kDim; d++) (*cent_out)[size_t(d)] += V[size_t(items[size_t(i)]) * kDim + size_t(d)];
    Normalise(cent_out->data());
    return asg;
  }
  if (k > n) k = n;
  std::vector<float> C(size_t(k) * kDim);
  // init: first = item 0, then repeatedly the item least similar to its nearest centre among
  // the first min(n, 20k) items (frequent words make better seeds)
  int pool = std::min(n, 20 * k);
  std::vector<float> best(size_t(pool), -2.f);
  int cur = 0;
  for (int c = 0; c < k; c++) {
    memcpy(&C[size_t(c) * kDim], &V[size_t(items[size_t(cur)]) * kDim], kDim * sizeof(float));
    int far = -1;
    float farv = 3.f;
    for (int i = 0; i < pool; i++) {
      float s = Dot(&V[size_t(items[size_t(i)]) * kDim], &C[size_t(c) * kDim]);
      if (s > best[size_t(i)]) best[size_t(i)] = s;
      if (best[size_t(i)] < farv) farv = best[size_t(i)], far = i;
    }
    cur = far < 0 ? 0 : far;
  }
  for (int it = 0; it < 12; it++) {
    bool changed = false;
    for (int i = 0; i < n; i++) {
      const float* v = &V[size_t(items[size_t(i)]) * kDim];
      uint32_t bi = 0;
      float bs = -3.f;
      for (int c = 0; c < k; c++) {
        float s = Dot(v, &C[size_t(c) * kDim]);
        if (s > bs) bs = s, bi = uint32_t(c);
      }
      if (asg[size_t(i)] != bi || it == 0) changed = true;
      asg[size_t(i)] = bi;
    }
    std::fill(C.begin(), C.end(), 0.f);
    for (int i = 0; i < n; i++) {
      float* c = &C[size_t(asg[size_t(i)]) * kDim];
      const float* v = &V[size_t(items[size_t(i)]) * kDim];
      for (int d = 0; d < kDim; d++) c[d] += v[d];
    }
    for (int c = 0; c < k; c++) Normalise(&C[size_t(c) * kDim]);
    if (!changed) break;
  }
  cent_out->swap(C);
  return asg;
}

// Greedy nearest-neighbour chain over the rows of M (kDim floats each), starting at `first`:
// orders clusters by centroid similarity, or the band-1 words by vector similarity.
U32s Chain(const float* M, const U32s& rows, uint32_t first) {
  size_t k = rows.size();
  U32s order;
  std::vector<char> used(k, 0);
  size_t cur = first;
  for (size_t s = 0; s < k; s++) {
    order.push_back(uint32_t(cur));
    used[cur] = 1;
    size_t nb = SIZE_MAX;
    float bs = -3.f;
    for (size_t c = 0; c < k; c++)
      if (!used[c]) {
        float v = Dot(M + size_t(rows[cur]) * kDim, M + size_t(rows[c]) * kDim);
        if (v > bs) bs = v, nb = c;
      }
    if (nb == SIZE_MAX) break;
    cur = nb;
  }
  return order;
}

bool EndsWith(const std::string& w, const char* s) {
  size_t k = strlen(s);
  return w.size() > k + 1 && memcmp(w.data() + w.size() - k, s, k) == 0;
}

// Morphological / capitalisation segment of a band-3/4 word: the first matching suffix of
// this list in order gives the segment digit; "s" stands for the plural test (ends in s, but
// not ss, us, is) which comes between the noun and the adjective suffixes.  (One string
// instead of a pointer table: 384 B of rodata less.)
const char kSuffixes[] =
    "1ing 2ed 3ly 5tion 5sion 5ment 5ness 5ity 5ism 5ance 5ence s 6al 6ic 6ive 6ous 6ful 6less "
    "6able 6ible 6ary 6ian 6an 7er 7or 7ist ";
int Segment(const std::string& w, int capbucket) {
  if (capbucket >= 5) return 0;  // mostly written capitalised: names
  char sfx[8];
  for (const char* q = kSuffixes; *q;) {
    const char* e = strchr(q, ' ');
    if (*q == 's') {
      if (EndsWith(w, "s") && !EndsWith(w, "ss") && !EndsWith(w, "us") && !EndsWith(w, "is")) return 4;
    } else {
      size_t k = size_t(e - q - 1);
      memcpy(sfx, q + 1, k);
      sfx[k] = 0;
      if (EndsWith(w, sfx)) return *q - '0';
    }
    q = e + 1;
  }
  return 8;
}

// Context of the counting pass.
struct CountCtx {
  TokTab* tab;
  uint32_t page = 0;
  bool stop100 = false;
};
const size_t k100 = 100000000;
void CountTok(void* vc, const char* w, int len, int nup, size_t start, size_t end) {
  CountCtx& c = *static_cast<CountCtx*>(vc);
  TokTab& tab = *c.tab;
  uint32_t i = tab.Get(w, size_t(len), TokTab::Hash(w, size_t(len)));
  Tok& t = tab.e[i];
  t.cnt++;
  if (end <= k100) {
    t.cnt100++;
  } else if (!c.stop100 && start < k100) {
    // the word in progress at offset 1e8 is counted there once as a partial word
    size_t pl = std::min<size_t>(size_t(len), k100 - start);
    uint32_t j = tab.Get(w, pl, TokTab::Hash(w, pl));
    tab.e[j].cnt100++;
  }
  if (end > k100) c.stop100 = true;
  Tok& u = tab.e[i];  // (Get may have reallocated)
  if (nup == 1) u.cap++;
  else if (nup > 1) u.upper++;
  if (u.lastpage != c.page + 1) u.pages++, u.lastpage = c.page + 1;
  if (u.first == UINT64_MAX) u.first = start;
}
void CountPage(void* vc) { static_cast<CountCtx*>(vc)->page++; }

// Context of the co-occurrence pass: a ring of the last 9 tokens, centre at -4.
struct CoCtx {
  const TokTab* tab;
  const int32_t *wid, *cid;
  const double* idf;
  float* V;
  uint32_t* seen;
  int32_t rw[9], rc[9];
  int filled = 0;
};
void CoPush(CoCtx& c, int32_t w, int32_t cc) {
  memmove(c.rw, c.rw + 1, sizeof(int32_t) * 8);
  memmove(c.rc, c.rc + 1, sizeof(int32_t) * 8);
  c.rw[8] = w;
  c.rc[8] = cc;
  if (++c.filled < 5) return;
  int32_t m = c.rw[4];
  if (m < 0 || c.seen[size_t(m)] >= 2000) return;
  c.seen[size_t(m)]++;
  float* v = c.V + size_t(m) * kDim;
  for (int k = 0; k < 9; k++) {
    if (k == 4 || c.rc[k] < 0) continue;
    int slot = k == 3 ? 0 : k == 5 ? 1 : 2;
    float wt = float(c.idf[size_t(c.rc[k])]) * (slot == 2 ? 0.5f : 1.f);
    int idx[kNnz];
    float sg[kNnz];
    Proj::Get(slot, uint32_t(c.rc[k]), idx, sg);
    for (int q = 0; q < kNnz; q++) v[idx[q]] += sg[q] * wt;
  }
}
void CoTok(void* vc, const char* w, int len, int, size_t, size_t) {
  CoCtx& c = *static_cast<CoCtx*>(vc);
  int64_t i = c.tab->Find(w, size_t(len));
  if (i < 0) CoPush(c, -1, -1);
  else CoPush(c, c.wid[size_t(i)], c.cid[size_t(i)]);
}

struct StrCtx {
  const TokTab* tab;
};
bool LessAlpha(uint32_t a, uint32_t b, const void* vc) {  // bytewise, a prefix first
  const TokTab& t = *static_cast<const StrCtx*>(vc)->tab;
  const Tok &x = t.e[a], &y = t.e[b];
  int c = memcmp(t.arena.data() + x.off, t.arena.data() + y.off, std::min(x.len, y.len));
  return c != 0 ? c < 0 : x.len < y.len;
}
#ifdef DICT_DERIVE_EXPERIMENTS
bool LessReversed(uint32_t a, uint32_t b, const void* vc) {  // by reversed spelling
  const std::string* S = static_cast<const std::string*>(vc);
  const std::string &x = S[a], &y = S[b];
  return std::lexicographical_compare(x.rbegin(), x.rend(), y.rbegin(), y.rend());
}
#endif

void Append(U32s* to, const U32s& v) {
  size_t n = to->size();
  to->resize(n + v.size());
  if (!v.empty()) memcpy(to->data() + n, v.data(), v.size() * sizeof(uint32_t));
}

}  // namespace

bool DeriveDictionary(const uint8_t* p, size_t n, const DeriveOptions& opt,
                      std::vector<std::string>* out, DeriveReport* rep) {
  DeriveOptions o = opt;
#ifndef DICT_DERIVE_EXPERIMENTS
  // the shipped behaviour only (see the top of the file)
  o.policy = 3;
  o.count_mode = 0;
  o.band_by_total = false;
  o.spread_beta = 1.0;
  o.stats_path.clear();
  o.order_band2 = o.order_runs = true;  // (the unordered variants are comparisons only)
#endif
  DeriveReport R;
  char buf[512];
  auto log = [&](const char* s) {
    R.log += s;
    R.log += '\n';
    if (o.verbose) fprintf(stderr, "%s\n", s);
  };
  const int mode = o.count_mode;
  double t0 = Now();

  // ---------------------------------------------------------------- step 1: counting
  TokTab tab;
  CountCtx cc;
  cc.tab = &tab;
  Tokenise(p, n, mode, CountTok, CountPage, &cc);
  R.distinct_tokens = tab.e.size();
  R.seconds_count = Now() - t0;
  snprintf(buf, sizeof buf, "count: %zu distinct tokens, %u pages, %.1fs", tab.e.size(), cc.page,
           R.seconds_count);
  log(buf);
  auto C2 = [&](uint32_t v) { return v < 2 ? 0u : v; };  // "values below 2 treated as 0"
  const size_t T = tab.e.size();

  // ---------------------------------------------------------------- step 2: candidates
  double t1 = Now();
  U32s cand, shorts;
  for (uint32_t i = 0; i < T; i++) {
    const Tok& t = tab.e[i];
    if (C2(t.cnt) == 0 || t.len > kMaxWordLen) continue;
    (t.len <= 3 ? shorts : cand).push_back(i);
  }
  // alphabetical rank of every token that can be chosen: the tie-break of every order below
  std::vector<uint32_t> arank(T, UINT32_MAX);
  {
    U32s all = cand;
    Append(&all, shorts);
    StrCtx sc{&tab};
    SortIdx(all.data(), all.size(), LessAlpha, &sc);
    for (size_t k = 0; k < all.size(); k++) arank[all[k]] = uint32_t(k);
  }
  std::vector<uint64_t> key(T, 0);  // per-token sort key, reused
  for (uint32_t i : cand) key[i] = (uint64_t(C2(tab.e[i].cnt)) - 2) * uint64_t(tab.e[i].len - 3);
  for (uint32_t i : shorts) key[i] = tab.e[i].cnt;
  SortByKey(&cand, key.data(), arank.data());
  if (cand.size() > o.candidates) cand.resize(o.candidates);
  SortByKey(&shorts, key.data(), arank.data());
  if (shorts.size() > o.short_pool) shorts.resize(o.short_pool);
  U32s pool = cand;
  Append(&pool, shorts);
  R.candidates = pool.size();
#ifdef DICT_DERIVE_EXPERIMENTS
  if (!o.stats_path.empty()) {
    FILE* f = fopen(o.stats_path.c_str(), "w");
    if (f) {
      for (uint32_t i = 0; i < T; i++) {
        const Tok& t = tab.e[i];
        if (t.cnt < 2 || t.len > kMaxWordLen) continue;
        fprintf(f, "%s\t%u\t%u\t%u\t%u\t%u\t%llu\n", tab.Str(i).c_str(), t.cnt, t.cnt100, t.cap,
                t.upper, t.pages, (unsigned long long)t.first);
      }
      fclose(f);
    }
  }
#endif
  const size_t N = std::min(o.target_words, std::min(pool.size(), size_t(kMaxCoded)));
  auto bandcount = [&](uint32_t i) -> uint64_t {
    return o.band_by_total ? tab.e[i].cnt : tab.e[i].cnt100;
  };
  // pool-indexed tie-break ranks
  U32s prank(pool.size());
  for (size_t k = 0; k < pool.size(); k++) prank[k] = arank[pool[k]];
  std::vector<uint64_t> pkey(pool.size());

  // pool index of each token (-1 if not in pool)
  std::vector<int32_t> pidx(T, -1);
  for (size_t k = 0; k < pool.size(); k++) pidx[pool[k]] = int32_t(k);

  std::vector<char> sel(pool.size(), 0);
  if (o.policy == 3) {
    // policy 3, "reference-like": the measured best simple explanation of the original word
    // list (frozen/english.dic): long words ranked by cnt100^0.9 * (len - 3) (the spec score
    // on the first 100 MB, i.e. enwik8 statistics), short words by cnt100 * (len - 1), with a
    // fixed share of short words (the reference has 278) and a, an, s forced.
    size_t nshort = std::min(o.short_words, N);
    U32s lv, sv;
    for (size_t k = 0; k < pool.size(); k++) {
      const Tok& t = tab.e[pool[k]];
      if (t.len <= 3) {
        pkey[k] = DKey(double(t.cnt100) * (t.len - 1));
        sv.push_back(uint32_t(k));
      } else {
        pkey[k] = DKey(std::pow(double(t.cnt100), 0.9) * (t.len - 3));
        lv.push_back(uint32_t(k));
      }
    }
    SortByKey(&lv, pkey.data(), prank.data());
    SortByKey(&sv, pkey.data(), prank.data());
    size_t forced = 0;
    for (const char* f : {"a", "an", "s"}) {
      int64_t t = tab.Find(f, strlen(f));
      if (t >= 0 && pidx[size_t(t)] >= 0 && !sel[size_t(pidx[size_t(t)])]) sel[size_t(pidx[size_t(t)])] = 1, forced++;
    }
    size_t got = forced;
    for (uint32_t x : sv)
      if (got < nshort && !sel[x]) sel[x] = 1, got++;
    for (uint32_t x : lv)
      if (got < N) sel[x] = 1, got++;
  }
#ifdef DICT_DERIVE_EXPERIMENTS
  else if (o.policy == 0) {
    // plain: top by score, short words by count
    U32s v(pool.size());
    for (size_t k = 0; k < pool.size(); k++) {
      const Tok& t = tab.e[pool[k]];
      pkey[k] = t.len <= 3 ? uint64_t(t.cnt) * uint64_t(4 - t.len) / 4 : key[pool[k]];
      v[k] = uint32_t(k);
    }
    SortByKey(&v, pkey.data(), prank.data());
    for (size_t k = 0; k < N && k < v.size(); k++) sel[v[k]] = 1;
  } else {
    // ---------------------------------------------------------- policy 1: marginal savings
    // Prefix structure: for every token longer than 7 letters, the pool words that are proper
    // prefixes of it with at least 7 letters (ascending length).
    struct PL {
      uint32_t tok;
      uint32_t first;  // into plist
      uint8_t n;
    };
    std::vector<PL> pref;
    std::vector<int32_t> plist;
    for (uint32_t i = 0; i < T; i++) {
      const Tok& t = tab.e[i];
      if (t.len <= kSubMin || t.cnt == 0) continue;
      const char* w = tab.arena.data() + t.off;
      PL e{i, uint32_t(plist.size()), 0};
      size_t maxk = std::min<size_t>(t.len - 1, kMaxWordLen);
      for (size_t k = size_t(kSubMin) - 1; k < maxk; k++) {
        int64_t j = tab.Find(w, k + 1);
        if (j >= 0 && pidx[size_t(j)] >= 0) {
          plist.push_back(pidx[size_t(j)]);
          e.n++;
        }
      }
      if (e.n) pref.push_back(e);
    }
    snprintf(buf, sizeof buf, "prefix lists: %zu tokens, %zu entries", pref.size(), plist.size());
    log(buf);
    const int a_tok = int(tab.Find("a", 1)), an_tok = int(tab.Find("an", 2));
    std::vector<uint32_t> pref_of(T, UINT32_MAX);
    for (size_t q = 0; q < pref.size(); q++) pref_of[pref[q].tok] = uint32_t(q);
    // initial selection: top N by count*(len - 2) (rough code length 2)
    std::vector<double> val(pool.size());
    for (size_t k = 0; k < pool.size(); k++) {
      const Tok& t = tab.e[pool[k]];
      val[k] = double(t.cnt) * (double(t.len) - 2.0);
    }
    U32s order(pool.size());
    auto select_top = [&]() {
      for (size_t k = 0; k < pool.size(); k++) order[k] = uint32_t(k), pkey[k] = DKey(val[k]);
      SortByKey(&order, pkey.data(), prank.data());
      std::fill(sel.begin(), sel.end(), 0);
      for (size_t k = 0; k < N; k++) sel[order[k]] = 1;
      if (a_tok >= 0 && pidx[size_t(a_tok)] >= 0) sel[size_t(pidx[size_t(a_tok)])] = 1;
      if (an_tok >= 0 && pidx[size_t(an_tok)] >= 0) sel[size_t(pidx[size_t(an_tok)])] = 1;
      // keep exactly N: drop the weakest extra members
      size_t cnt = 0;
      for (char s : sel) cnt += size_t(s);
      for (size_t k = N; cnt > N && k-- > 0;) {
        uint32_t x = order[k];
        if (int(pool[x]) == a_tok || int(pool[x]) == an_tok) continue;
        if (sel[x]) sel[x] = 0, cnt--;
      }
    };
    select_top();
    std::vector<int> klen(pool.size(), 3);
    for (int iter = 0; iter < o.iterations; iter++) {
      // code lengths of members by band (count order), prospective lengths for others
      U32s mem;
      for (size_t k = 0; k < pool.size(); k++)
        if (sel[k]) mem.push_back(uint32_t(k)), pkey[k] = bandcount(pool[k]);
      SortByKey(&mem, pkey.data(), prank.data());
      uint64_t c80 = mem.size() > 80 ? bandcount(pool[mem[79]]) : 0;
      uint64_t c3920 = mem.size() > 3920 ? bandcount(pool[mem[3919]]) : 0;
      for (size_t r = 0; r < mem.size(); r++) klen[mem[r]] = r < 80 ? 1 : r < 3920 ? 2 : 3;
      for (size_t k = 0; k < pool.size(); k++)
        if (!sel[k]) {
          uint64_t c = bandcount(pool[k]);
          klen[k] = c > c80 ? 1 : c > c3920 ? 2 : 3;
        }
      std::fill(val.begin(), val.end(), 0.0);
      auto prefix_best = [&](uint32_t tok, int32_t excl, int32_t* b1, int32_t* b2) {
        // longest selected prefix (b1) and second longest (b2), excluding pool index excl
        *b1 = *b2 = -1;
        uint32_t q = pref_of[tok];
        if (q == UINT32_MAX) return;
        const PL& e = pref[q];
        for (int k = int(e.n) - 1; k >= 0; k--) {
          int32_t x = plist[e.first + uint32_t(k)];
          if (!sel[size_t(x)] || x == excl) continue;
          if (*b1 < 0) *b1 = x;
          else {
            *b2 = x;
            return;
          }
        }
      };
      auto psave = [&](int32_t x) -> double {  // saving per occurrence using prefix x
        // policy 2 values whole-word codes only (the partial-word rule is treated as giving
        // no benefit), which is what the reference word list behaves like (it keeps plurals)
        if (o.policy == 2) return 0.0;
        return x < 0 ? 0.0 : double(tab.e[pool[size_t(x)]].len) - klen[size_t(x)];
      };
      for (size_t k = 0; k < pool.size(); k++) {  // (a) the word itself
        const Tok& t = tab.e[pool[k]];
        int32_t b1, b2;
        prefix_best(pool[k], int32_t(k), &b1, &b2);
        val[k] += double(t.cnt) * ((double(t.len) - klen[k]) - psave(b1));
      }
      for (const PL& e : pref) {  // (b) as a prefix of tokens that are not selected
        int32_t self = pidx[e.tok];
        if (self >= 0 && sel[size_t(self)]) continue;
        double c = tab.e[e.tok].cnt;
        int32_t b1, b2;
        prefix_best(e.tok, -1, &b1, &b2);
        if (b1 >= 0) val[size_t(b1)] += c * (psave(b1) - psave(b2));
        for (int k = int(e.n) - 1; k >= 0; k--) {  // longer non-selected prefixes
          int32_t x = plist[e.first + uint32_t(k)];
          if (sel[size_t(x)]) break;
          double g = psave(x) - psave(b1);
          if (g > 0) val[size_t(x)] += c * g;
        }
      }
      if (o.spread_beta < 1.0) {
        for (size_t k = 0; k < pool.size(); k++) {
          const Tok& t = tab.e[pool[k]];
          double ce = t.pages + o.spread_beta * (double(t.cnt) - t.pages);
          val[k] *= ce / std::max(1.0, double(t.cnt));
        }
      }
      std::vector<char> old = sel;
      select_top();
      size_t changed = 0;
      double total = 0;
      for (size_t k = 0; k < sel.size(); k++) {
        changed += old[k] != sel[k];
        if (sel[k]) total += val[k];
      }
      snprintf(buf, sizeof buf, "select iter %d: %zu changed, est. saving %.1f MB", iter, changed,
               total / 1e6);
      log(buf);
      if (changed == 0) break;
    }
  }
#endif
  U32s words;  // token indices of the selection
  for (size_t k = 0; k < pool.size(); k++)
    if (sel[k]) words.push_back(pool[k]);
  for (uint32_t t : words) (tab.e[t].len <= 3 ? R.kept_short : R.kept_long)++;
  R.seconds_select = Now() - t1;
  snprintf(buf, sizeof buf, "selected %zu words (%zu short), %.1fs", words.size(), R.kept_short,
           R.seconds_select);
  log(buf);

  // ---------------------------------------------------------------- step 4: bands
  double t2 = Now();
  for (uint32_t x : words) key[x] = bandcount(x);
  SortByKey(&words, key.data(), arank.data());
  const size_t W = words.size();
  U32s wrank(W);  // alphabetical rank by count rank (tie-break and "alphabetical inside")
  for (size_t r = 0; r < W; r++) wrank[r] = arank[words[r]];

  // ---------------------------------------------------------------- context vectors
  // word id of each token (selected words), context id (vocabulary 20..60000)
  std::vector<int32_t> wid(T, -1), cid(T, -1);
  for (size_t r = 0; r < W; r++) wid[words[r]] = int32_t(r);
  uint32_t nctx = 0;
  std::vector<double> idf(T);
  double total_tokens = 0;
  for (const Tok& t : tab.e) total_tokens += t.cnt;
  for (uint32_t i = 0; i < T; i++)
    if (tab.e[i].cnt >= 20 && tab.e[i].cnt <= 60000) {
      cid[i] = int32_t(nctx);
      idf[nctx++] = std::log(total_tokens / tab.e[i].cnt);
    }
  std::vector<float> V(W * kDim, 0.f);
  if (o.order_band2 || o.order_runs) {
    std::vector<uint32_t> seen(W, 0);
    CoCtx co;
    co.tab = &tab;
    co.wid = wid.data();
    co.cid = cid.data();
    co.idf = idf.data();
    co.V = V.data();
    co.seen = seen.data();
    for (int k = 0; k < 9; k++) co.rw[k] = co.rc[k] = -1;
    Tokenise(p, n, mode, CoTok, nullptr, &co);
    for (int k = 0; k < 4; k++) CoPush(co, -1, -1);
    // centre and normalise
    for (size_t r = 0; r < W; r++) Normalise(&V[r * kDim]);
    std::vector<double> mean(kDim, 0.0);
    for (size_t r = 0; r < W; r++)
      for (int d = 0; d < kDim; d++) mean[size_t(d)] += V[r * kDim + size_t(d)];
    for (int d = 0; d < kDim; d++) mean[size_t(d)] /= double(W ? W : 1);
    for (size_t r = 0; r < W; r++) {
      for (int d = 0; d < kDim; d++) V[r * kDim + size_t(d)] -= float(mean[size_t(d)]);
      Normalise(&V[r * kDim]);
    }
  }
  snprintf(buf, sizeof buf, "context vectors: %u context types, %.1fs", nctx, Now() - t2);
  log(buf);

  // ---------------------------------------------------------------- order
  std::vector<std::string> S(W);
  for (size_t r = 0; r < W; r++) S[r] = tab.Str(words[r]);
  U32s final_order;  // indices into words (count rank)
  // clusters (asg into k groups) in chain order, words alphabetical inside; returns the runs
  auto emit_clusters = [&](const U32s& items, const U32s& asg, const U32s& ch, int k) {
    std::vector<U32s> cl(static_cast<size_t>(k));
    for (size_t i = 0; i < items.size(); i++) cl[asg[i]].push_back(items[i]);
    size_t runs = 0;
    for (uint32_t c : ch) {
      if (cl[c].empty()) continue;
      SortIdx(cl[c].data(), cl[c].size(), LessRank, wrank.data());
      Append(&final_order, cl[c]);
      runs++;
    }
    return runs;
  };
  U32s rows;  // identity row list for Chain
  // band 1: greedy chain from the most frequent word
  {
    U32s b;
    for (size_t r = 0; r < W && r < 80; r++) b.push_back(uint32_t(r));
    if (o.order_band2 && b.size() > 2) b = Chain(V.data(), b, 0);  // b[i] == i here
    Append(&final_order, b);
  }
  // band 2: k-means into 48 clusters, chained, alphabetical inside
  {
    U32s b;
    for (size_t r = 80; r < W && r < 3920; r++) b.push_back(uint32_t(r));
    if (o.order_band2 && b.size() > 48) {
      std::vector<float> C;
      U32s asg = KMeans(b, V, 48, &C);
      rows.resize(48);
      for (uint32_t c = 0; c < 48; c++) rows[c] = c;
      emit_clusters(b, asg, Chain(C.data(), rows, asg[0]), 48);
    } else {
#ifdef DICT_DERIVE_EXPERIMENTS
      // spec's reference order: by reversed spelling
      SortIdx(b.data(), b.size(), LessReversed, S.data());
#endif
      Append(&final_order, b);
    }
  }
  // bands 3/4: segments, k-means clusters of ~80 words, chained, alphabetical runs
  {
    U32s b;
    for (size_t r = 3920; r < W; r++) b.push_back(uint32_t(r));
    if (o.order_runs && !b.empty()) {
      std::vector<U32s> seg(9);
      for (uint32_t x : b) {
        const Tok& t = tab.e[words[x]];
        // capitalisation bucket of the spec: thresholds on the per-mille capitalised share
        uint64_t pm = t.cnt ? uint64_t(t.cap) * 1000 / t.cnt : 0;
        static const int th[] = {10, 50, 150, 350, 600, 800, 950, 990};
        int cb = 0;
        for (int v : th) cb += pm >= uint64_t(v);
        seg[size_t(Segment(S[x], cb))].push_back(x);
      }
      size_t runs = 0;
      for (int s = 0; s < 9; s++) {
        U32s& items = seg[size_t(s)];  // count order (frequent first)
        if (items.empty()) continue;
        R.segments_used++;
        int k = int((items.size() + 79) / 80);
        std::vector<float> C;
        U32s asg = KMeans(items, V, k, &C);
        int kk = int(C.size() / kDim);
        U32s ch{0};
        if (kk > 1) {
          rows.resize(size_t(kk));
          for (int c = 0; c < kk; c++) rows[size_t(c)] = uint32_t(c);
          ch = Chain(C.data(), rows, asg[0]);
        }
        runs += emit_clusters(items, asg, ch, kk);
      }
      R.clusters = runs;
    } else {
      SortIdx(b.data(), b.size(), LessRank, wrank.data());
      Append(&final_order, b);
    }
  }

  // pins
  std::vector<std::string> res(final_order.size());
  for (size_t i = 0; i < final_order.size(); i++) res[i].swap(S[final_order[i]]);
  if (o.pin_spec_ranks) {
    static const char* const pw[] = {"a", "an", "redirect", "page", "title"};
    static const uint16_t pr[] = {68, 70, 1300, 1304, 1307};
    for (int q = 0; q < 5; q++) {
      size_t cur = 0, rank = pr[q];
      while (cur < res.size() && res[cur] != pw[q]) cur++;
      if (cur == res.size() || rank >= res.size()) continue;
      int bc = cur < 80 ? 0 : cur < 3920 ? 1 : 2, bt = rank < 80 ? 0 : rank < 3920 ? 1 : 2;
      // Policy 3 moves redirect/page/title into band 2 even from band 1: their raw counts are
      // inflated by the XML tags that the page form removes, and the reference list has them
      // there (part of its 48 band exceptions); it also keeps the spec's page anchor bytes.
      if (bc != bt && !(o.policy == 3 && bt == 1)) continue;
      res[cur].swap(res[rank]);
    }
  }
  R.seconds_order = Now() - t2;
  snprintf(buf, sizeof buf, "ordered: %zu runs in %zu segments, %.1fs", R.clusters, R.segments_used,
           R.seconds_order);
  log(buf);
  out->swap(res);
  if (rep) *rep = R;
  return !out->empty();
}

DICT_COLD_END
}  // namespace dict

#else  // DICT_NO_DERIVE: the shipping binary uses frozen/english.dic; a stub keeps callers linking

namespace dict {
bool DeriveDictionary(const uint8_t*, size_t, const DeriveOptions&, std::vector<std::string>*,
                      DeriveReport*) {
  return false;
}
}  // namespace dict

#endif
