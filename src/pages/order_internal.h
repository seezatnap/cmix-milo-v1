// order_internal.h -- internals of the article order shared by
// enc_order.cpp (classes, features, vote, search, assembly) and
// enc_residual.cpp (the order-residual codec). COMPRESSOR ONLY.
#pragma once
#include "internal.h"

namespace pages {
namespace ordx {
using namespace detail;

// Experiment knobs of the order search (compressor only; read from the
// environment once per compute_order, defaults = the tuned order):
//   PAGES_ORDER_THR=n        join threshold
//   PAGES_ORDER_INNER=asc    units of a cluster in ascending file order
//   PAGES_ORDER_AXIS=seq     clusters in creation order (no affinity chain)
//   PAGES_ORDER_TSORT=list   classes sorted by title instead of descending
//                            unit: census,image,dis,cal (census: by state, then name)
//   PAGES_ORDER_REDIR=target|title  redirect block sorted by redirect target
//                            (then title) or by title, instead of page id
//   PAGES_ORDER_DFMAX=n      features in more than n pages are dropped (175)
//   PAGES_ORDER_SMOOTH=n     axis smoothing share in 1/16 (2)
//   PAGES_ORDER_NORM=n       size normalisation offset (16)
struct Knobs {
  int64_t thr = -1;
  int dfmax = 175, smooth = 2, norm = 16;
  int redir = 0;  // 0 page id, 1 target, 2 title
  bool inner_asc = false, axis_seq = false;
  unsigned tsort = 0;  // bit per PageClass
};
// Compiled in only with -DPAGES_HC_KNOBS (hill-climb builds); otherwise the
// knobs are constants and the experiment code folds away.
#ifdef PAGES_HC_KNOBS
extern Knobs g_knobs;
void read_knobs();
#else
constexpr Knobs g_knobs{};
inline void read_knobs() {}
#endif

int64_t ln256(uint64_t num, uint64_t den);
// Appends the page's features (sorted, distinct) to f.
void features(const Page& p, std::vector<uint64_t>& f);
bool calendar_key(std::string_view t, int& group, int64_t& value);

struct Rank { int64_t s; int32_t c; };
int cmp_rank(const void* x, const void* y);  // score descending, cluster ascending

struct Voter {
  // normal units (dense) -> feature ids, weights; inverted index.
  // CSR arrays: feature ids of unit u are fid[foff[u] .. foff[u+1]); units
  // of feature f (ascending) are pu[poff[f] .. poff[f+1]).
  std::vector<uint32_t> foff, fid, poff, pu;
  std::vector<int64_t> weight;               // per feature id
  size_t units() const { return foff.size() - 1; }
  size_t nfeat(size_t u) const { return foff[u + 1] - foff[u]; }
  // cluster state
  std::vector<int32_t> cl;     // cluster of each unit (-1 none)
  std::vector<int64_t> size;   // per cluster seq
  std::vector<int32_t> axis_pos;  // per cluster seq: axis position
  std::vector<int32_t> at_axis;   // per axis position: cluster seq (or -1)
  bool identity_axis = true;
  // scratch
  std::vector<int64_t> score, smear;
  std::vector<int32_t> touched;
  std::vector<Rank> ranking;
  int64_t raw_best = 0;  // best normalised score before recency
  size_t voted = 0;

  // fh/fo: feature hashes of all units, CSR (unit u: fh[fo[u] .. fo[u+1])).
  void build(const std::vector<uint64_t>& fh, const std::vector<uint32_t>& fo) {
    size_t n = fo.size() - 1;
    // Document frequencies from the sorted multiset of all page features
    // (features are distinct per page); kept features get ids in hash order.
    std::vector<uint64_t> all(fh);
    sort_u64(all.data(), all.size());
    U64Tab id;
    for (size_t i = 0; i < all.size();) {
      size_t j = i;
      while (j < all.size() && all[j] == all[i]) ++j;
      uint32_t df = (uint32_t)(j - i);
      if (df >= 2 && (int)df <= g_knobs.dfmax) {
        id.at(all[i], (uint32_t)weight.size());
        weight.push_back(ln256(n, df));
      }
      i = j;
    }
    std::vector<uint64_t>().swap(all);
    size_t nf = weight.size();
    foff.assign(n + 1, 0);
    poff.assign(nf + 2, 0);
    for (size_t u = 0; u < n; ++u) {
      for (size_t k = fo[u]; k < fo[u + 1]; ++k) {
        const uint32_t* it = id.get(fh[k]);
        if (!it) continue;
        fid.push_back(*it);
        ++poff[*it + 2];
      }
      foff[u + 1] = (uint32_t)fid.size();
    }
    for (size_t f = 2; f < nf + 2; ++f) poff[f] += poff[f - 1];
    pu.resize(fid.size());
    for (size_t u = 0; u < n; ++u)
      for (size_t k = foff[u]; k < foff[u + 1]; ++k) pu[poff[fid[k] + 1]++] = (uint32_t)u;
    poff.pop_back();  // poff[f] .. poff[f+1] now bound feature f
    cl.assign(n, -1);
  }
  size_t clusters() const { return size.size(); }
  int32_t new_cluster() {
    int32_t c = (int32_t)size.size();
    size.push_back(0);
    if (identity_axis) axis_pos.push_back(c);
    score.push_back(0);
    smear.push_back(0);
    return c;
  }
  void set_axis(const std::vector<uint32_t>& perm) {  // perm[pos] = seq
    identity_axis = false;
    axis_pos.assign(perm.size(), -1);
    at_axis.assign(perm.size(), -1);
    for (size_t q = 0; q < perm.size(); ++q) { axis_pos[perm[q]] = (int32_t)q; at_axis[q] = (int32_t)perm[q]; }
  }
  bool exists_at(int64_t q) const {
    if (q < 0) return false;
    if (identity_axis) return q < (int64_t)size.size();
    if (q >= (int64_t)at_axis.size()) return false;
    return at_axis[q] < (int32_t)size.size();
  }
  int32_t cluster_at(int64_t q) const { return identity_axis ? (int32_t)q : at_axis[q]; }

  // Vote for unit t; fills `ranking`.
  void vote(size_t t) {
    touched.clear();
    for (size_t k = foff[t]; k < foff[t + 1]; ++k) {
      uint32_t f = fid[k];
      int64_t w = weight[f];
      for (size_t q = poff[f]; q < poff[f + 1]; ++q) {
        uint32_t u = pu[q];
        if (u >= t) break;
        int32_t c = cl[u];
        if (c < 0) continue;
        if (score[c] == 0 && smear[c] == 0) touched.push_back(c);
        score[c] += w;
      }
    }
    voted = touched.size();
    // Axis smoothing: 2/16 of the score to each side, halving, existing only.
    size_t nv = touched.size();
    for (size_t i = 0; i < nv; ++i) {
      int32_t c = touched[i];
      int64_t a = score[c] * g_knobs.smooth / 16;
      int64_t q = axis_pos[c];
      for (int d = 1; d <= 8 && a > 0; ++d, a /= 2) {
        for (int sgn = -1; sgn <= 1; sgn += 2) {
          int64_t qq = q + sgn * d;
          if (!exists_at(qq)) continue;
          int32_t nb = cluster_at(qq);
          if (score[nb] == 0 && smear[nb] == 0) touched.push_back(nb);
          smear[nb] += a;
        }
      }
    }
    int64_t mx = 0;
    for (int32_t c : touched) {
      score[c] = (score[c] + smear[c]) * 64 / (size[c] + g_knobs.norm);
      smear[c] = 0;
      mx = std::max(mx, score[c]);
    }
    raw_best = mx;
    // Recency.
    auto bonus = [&](int32_t c, int64_t b) {
      if (c < 0) return;
      if (score[c] == 0) touched.push_back(c);
      score[c] += std::max<int64_t>(1, b);
    };
    int32_t c1 = t >= 1 ? cl[t - 1] : -1, c2 = t >= 2 ? cl[t - 2] : -1;
    bonus(c1, mx * 3 / 16);
    if (c2 != c1) bonus(c2, mx * 2 / 16);
    ranking.clear();
    for (int32_t c : touched) {
      if (score[c] > 0) ranking.push_back({score[c], c});
      score[c] = 0;
    }
    // touched may hold duplicates only if a score was 0 after normalisation;
    // dedupe by cluster.
    if (ranking.size() > 1) qsort(ranking.data(), ranking.size(), sizeof(Rank), cmp_rank);
    size_t m = 0;
    for (size_t i = 0; i < ranking.size(); ++i)
      if (!m || ranking[m - 1].c != ranking[i].c) ranking[m++] = ranking[i];
    ranking.resize(m);
  }
  void assign(size_t t, int32_t c) {
    cl[t] = c;
    size[c]++;
  }
};

struct Cal { int g; int64_t v; uint32_t u; };
void sort_cal(std::vector<Cal>& c);


struct Units {
  std::vector<uint32_t> redirect;  // page indices of redirect pages
  std::vector<uint32_t> unit_page; // unit -> page index
  std::vector<int> cls;            // per unit
  std::vector<uint32_t> normal;    // dense normal -> unit
  std::vector<Cal> cal;  // key, unit
  const std::vector<Page>* pages = nullptr;
};

Units classify(const std::vector<Page>& pages, bool project_class);
OrderResult assemble(const Units& U, const std::vector<uint32_t>& normal_units,
                     const std::vector<int32_t>& cl, const std::vector<uint32_t>& axis,
                     size_t n_kal, size_t n_split, const std::vector<uint8_t>& excluded,
                     size_t npages);

// Our search: cluster choices and the axis.
struct Search {
  std::vector<int32_t> cl;
  std::vector<uint32_t> axis;
  size_t n_split = 0;
  int32_t project_cluster = -1;
};
Search search_order(Voter& V, const std::vector<uint8_t>& is_project, int64_t thr, bool verbose);

// Tuned on enwik9 with a locality proxy (sum of xz sizes of independent
// 1 MiB chunks of the page-form area, plus the xz size of the block):
//   original order 254.20 MB, one cluster per unit (pure greedy chain)
//   241.18, threshold 12000 (1,331 clusters) 238.94, 24000 (4,137) 238.03,
//   48000 (14,388) 237.72, 96000 (45,127) 238.84.
constexpr int64_t kDefaultThreshold = 48000;

struct Prepared {
  Units U;
  std::vector<uint32_t> normal_units;  // dense -> unit
  std::vector<uint8_t> is_project;     // dense
  std::vector<uint64_t> fh;            // raw feature hashes before dfmax cut (for cluster chaining)
  std::vector<uint32_t> fo;            // CSR offsets into fh
  Voter V;
};
void prepare(const std::vector<Page>& pages, bool project_class, Prepared& P);

}  // namespace ordx
}  // namespace pages
