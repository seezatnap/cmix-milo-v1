// automata.cpp -- the stream readers of SPEC 3 that run in the coding loop:
// metablock::Grenze/Einheit (+ the text-start tracker), the timestamp
// forecast (ts_progress), the contributor feed (author_block), the redirect
// table, the alias table and alias context. They observe the coder stream
// byte by byte, identically in coder and decoder, and never look ahead.
#include <algorithm>
#include <numeric>

#include "internal.h"
#include "coder/z3_math.h"

// w339 (research/z3-complete-grammar-and-meta-ctx.md), compile-time switches (1 on, 0 = b79d191):
// PAGES_W339_RED: forced rows on the redirect lines of Part A.
#ifndef PAGES_W339_RED
#define PAGES_W339_RED 1
#endif
// PAGES_W339_INJ: context bytes for the metadata coder (the transformer does not see them;
// pipeline/units.cpp injects a Part A/B block as a timestamp-skip span): page class and page-id
// bucket before each A2 revision id, the class before each Part B timestamp and name, the month
// (since 2001) before each user id.
#ifndef PAGES_W339_INJ
#define PAGES_W339_INJ 1
#endif

namespace pages {
using namespace detail;

namespace {
constexpr uint64_t kBinPidMax = (1ULL << 20) - 1;
constexpr int32_t kP1Edges[] = {
  1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 512,
  1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576
};
constexpr int kNP1 = (int)(sizeof(kP1Edges) / sizeof(kP1Edges[0]));
constexpr int kNA = 15;  // dyadic anchor bands 1, 2, 4, ..., 16384

inline int find_p1(int32_t d, int n) {
  int lo = 0, hi = n - 1;
  while (lo < hi) {
    int m = (lo + hi) >> 1;
    if (d <= kP1Edges[m]) hi = m;
    else lo = m + 1;
  }
  return lo;
}
inline int anc_band(int32_t d) {
  return d <= 1 ? 0 : (32 - __builtin_clz((unsigned)(d - 1)));
}

// Lean causal bitwise binary-tree probability model for 3-byte binary Part A page IDs.
// Combines exact remaining-ID exclusion (Fenwick tree), 1024-bin spatial density,
// signed fine-band free-rank diff from prev_1 (4 prev-distance contexts), and
// unified recency-weighted (1/age) multi-anchor (256 recent pages) dyadic free-rank kernels.
struct PidModel {
  static constexpr int kNBins = 1024;
  static constexpr int kBShift = 10;  // 1024 IDs per bin
  static constexpr int kAnc = 256;
  static constexpr int kRingCap = 260;

  bool active = false;
  int32_t maxp = 0, rem = 0;
  std::unique_ptr<int32_t[]> mem;
  int32_t* fen = nullptr;
  uint8_t *used_bits = nullptr, *blk7 = nullptr;
  int32_t bin_free[kNBins] = {};
  float bin_cnt[kNBins] = {}, bin_fen[kNBins + 1] = {};
  float active_sum = 0.0f;

  float dir_cnt[2] = {1.0f, 1.0f};
  float band_cnt[4][2][kNP1] = {};
  float a_bw[kNA] = {};
  float mix_w[3] = {1.0f, 1.0f, 1.0f};

  int32_t prev_id = 0;
  int prev_ctx = 0;
  int32_t ring[kRingCap] = {};
  int ring_head = 0, ring_n = 0;

  int32_t cur_pr = 0;
  float p1_tot_neg = 0.0f;
  float p1_cum[2][kNP1 + 1] = {}, p1_dens[2][kNP1] = {};
  int p1_mbi[2] = {-1, -1};
  int32_t a_ra[kAnc] = {};
  float a_w[kAnc] = {};
  int na_cur = 0;
  float a_dens[kNA] = {}, a_cum[kNA + 1] = {}, a_tail_dens = 0.0f;
  float mw_norm[3] = {};

  void init(uint64_t mp) {
    active = true;
    maxp = (int32_t)mp;
    rem = maxp;
    size_t n_fen = (size_t)maxp + 1;
    size_t n_ub = ((size_t)(maxp >> 3) + 8) / 4;
    size_t n_b7 = ((size_t)(maxp >> 7) + 8) / 4;
    mem.reset(new int32_t[n_fen + n_ub + n_b7]());
    fen = mem.get();
    used_bits = (uint8_t*)(fen + n_fen);
    blk7 = (uint8_t*)(fen + n_fen + n_ub);
    memset(bin_free, 0, sizeof(bin_free));
    for (int32_t i = 1; i <= maxp; ++i) {
      fen[i] += 1;
      int32_t j = i + (i & -i);
      if (j <= maxp) fen[j] += fen[i];
      blk7[i >> 7] += 1;
      bin_free[i >> kBShift] += 1;
    }
    reset_block();
  }
  void release() {
    active = false;
    mem.reset();
    fen = nullptr;
    used_bits = blk7 = nullptr;
  }
  void bin_fen_add(int idx, float delta) {
    for (int i = idx + 1; i <= kNBins; i += i & -i) bin_fen[i] += delta;
  }
  float bin_fen_sum(int idx) const {
    if (idx < 0) return 0.0f;
    if (idx >= kNBins) idx = kNBins - 1;
    float s = 0.0f;
    for (int i = idx + 1; i > 0; i -= i & -i) s += bin_fen[i];
    return s;
  }
  void reset_block() {
    memset(bin_cnt, 0, sizeof(bin_cnt));
    memset(bin_fen, 0, sizeof(bin_fen));
    active_sum = 0.0f;
    for (int b = 0; b < kNBins; ++b) {
      if (bin_free[b] > 0) {
        bin_cnt[b] = (float)bin_free[b] * (0.5f / 1024.0f);
        bin_fen_add(b, bin_cnt[b]);
        active_sum += bin_cnt[b];
      }
    }
    dir_cnt[0] = dir_cnt[1] = 1.0f;
    for (int c = 0; c < 4; ++c)
      for (int d = 0; d < 2; ++d)
        for (int k = 0; k < kNP1; ++k) band_cnt[c][d][k] = 1.0f;
    for (int k = 0; k < kNA; ++k) a_bw[k] = 1.0f;
    mix_w[0] = mix_w[1] = mix_w[2] = 1.0f;
    prev_id = 0;
    prev_ctx = 0;
    ring_head = ring_n = 0;
  }
  int32_t fen_sum(int32_t i) const {
    if (i <= 0) return 0;
    if (i > maxp) i = maxp;
    int32_t s = 0;
    for (; i > 0; i -= i & -i) s += fen[i];
    return s;
  }
  bool is_used(int32_t id) const { return (used_bits[id >> 3] >> (id & 7)) & 1; }
  float anc_dist_mass(int32_t D) const {
    if (D <= 0) return 0.0f;
    if (D >= (1 << (kNA - 1))) return a_cum[kNA];
    int b = anc_band(D);
    int32_t pe = b > 0 ? (1 << (b - 1)) : 0;
    return a_cum[b] + a_dens[b] * (float)(D - pe);
  }
  void prepare_page() {
    if (rem <= 0) return;
    if (prev_id > 0) {
      cur_pr = fen_sum(prev_id);
      int32_t n_neg = cur_pr, n_pos = rem - cur_pr;
      float p_neg = (n_neg > 0 && n_pos > 0) ? (dir_cnt[0] / (dir_cnt[0] + dir_cnt[1]))
                                             : (n_neg > 0 ? 1.0f : 0.0f);
      p1_tot_neg = p_neg;
      for (int dir = 0; dir < 2; ++dir) {
        int32_t md = dir ? n_pos : n_neg;
        float pd = dir ? (1.0f - p_neg) : p_neg;
        p1_cum[dir][0] = 0.0f;
        if (md <= 0) { p1_mbi[dir] = -1; continue; }
        int mbi = find_p1(md, kNP1);
        p1_mbi[dir] = mbi;
        float ws = 0.0f;
        const float* bt = band_cnt[prev_ctx][dir];
        for (int k = 0; k <= mbi; ++k) ws += bt[k];
        int32_t pe = 0;
        for (int k = 0; k <= mbi; ++k) {
          int32_t hi = kP1Edges[k] < md ? kP1Edges[k] : md;
          float mass = pd * (bt[k] / ws);
          p1_dens[dir][k] = hi > pe ? mass / (float)(hi - pe) : 0.0f;
          p1_cum[dir][k + 1] = p1_cum[dir][k] + mass;
          pe = hi;
        }
      }
    }
    na_cur = 0;
    float ws = 1.0f;
    for (int k = 0; k < kNA; ++k) ws += a_bw[k];
    a_cum[0] = 0.0f;
    int32_t pe = 0;
    for (int k = 0; k < kNA; ++k) {
      int32_t e = 1 << k;
      float d = (a_bw[k] / ws) / (float)(2 * (e - pe));
      a_dens[k] = d;
      a_cum[k + 1] = a_cum[k] + d * (float)(e - pe);
      pe = e;
    }
    float wtot = 0.0f;
    for (int age = 1; age <= kAnc && age < ring_n; ++age) {
      int idx = ring_head - 1 - age;
      if (idx < 0) idx += kRingCap;
      float w = 1.0f / (float)age;
      a_ra[na_cur] = fen_sum(ring[idx]);
      a_w[na_cur] = w;
      wtot += w;
      ++na_cur;
    }
    if (na_cur > 0) {
      float mavg = 0.0f;
      for (int j = 0; j < na_cur; ++j) {
        a_w[j] /= wtot;
        mavg += a_w[j] * (anc_dist_mass(rem - a_ra[j]) + anc_dist_mass(a_ra[j]));
      }
      a_tail_dens = (1.0f - mavg) / (float)rem;
    } else {
      a_tail_dens = 0.0f;
    }
    float w0 = mix_w[0], w1 = prev_id > 0 ? mix_w[1] : 0.0f, w2 = na_cur > 0 ? mix_w[2] : 0.0f;
    float mt = w0 + w1 + w2;
    mw_norm[0] = w0 / mt;
    mw_norm[1] = w1 / mt;
    mw_norm[2] = w2 / mt;
  }
  float p1_cdf(int32_t R) const {
    if (R <= 0) return 0.0f;
    if (R >= rem) return 1.0f;
    int dir = R > cur_pr ? 1 : 0;
    int32_t D = dir ? (R - cur_pr) : (cur_pr - R);
    if (D <= 0) return p1_tot_neg;
    int mbi = p1_mbi[dir];
    if (mbi < 0) return dir ? p1_tot_neg : 0.0f;
    int b = find_p1(D, mbi + 1);
    int32_t pe = b > 0 ? kP1Edges[b - 1] : 0;
    float v = p1_cum[dir][b] + p1_dens[dir][b] * (float)(D - pe);
    return dir ? (p1_tot_neg + v) : (p1_tot_neg - v);
  }
  float eval_anc(int32_t R0, int32_t R1) const {
    float tot = a_tail_dens * (float)(R1 - R0);
    constexpr int32_t kMaxE = 1 << (kNA - 1);
    for (int j = 0; j < na_cur; ++j) {
      int32_t ra = a_ra[j];
      if (ra + kMaxE <= R0 || ra - kMaxE >= R1) continue;
      float m = 0.0f;
      if (R0 < ra) {
        int32_t hi = R1 < ra ? R1 : ra;
        m += anc_dist_mass(ra - R0) - anc_dist_mass(ra - hi);
      }
      if (R1 > ra) {
        int32_t lo = R0 > ra ? R0 : ra;
        m += anc_dist_mass(R1 - ra) - anc_dist_mass(lo - ra);
      }
      tot += a_w[j] * m;
    }
    return tot;
  }
  float interval_mass(uint32_t lo, uint32_t hi, int bit_k, int32_t R0, int32_t R1) const {
    int32_t F = R1 - R0;
    if (F <= 0) return 0.0f;
    float p0;
    if (bit_k >= kBShift) {
      p0 = (bin_fen_sum((int)(hi >> kBShift)) - bin_fen_sum((int)(lo >> kBShift) - 1)) / active_sum;
    } else {
      int b = (int)(lo >> kBShift);
      p0 = (bin_cnt[b] / (float)bin_free[b]) * (float)F / active_sum;
    }
    float m = mw_norm[0] * p0;
    if (mw_norm[1] > 0.0f) m += mw_norm[1] * (p1_cdf(R1) - p1_cdf(R0));
    if (mw_norm[2] > 0.0f) m += mw_norm[2] * eval_anc(R0, R1);
    return m;
  }
  float bit_prob(int byte_pos, uint32_t prefix, int bitctx) const {
    if (!active || rem <= 0 || bitctx < 2 || bitctx > 255) return -1.0f;
    int depth = 31 - __builtin_clz((unsigned)bitctx);
    int bit_k = (2 - byte_pos) * 7 + (7 - depth);
    if (bit_k >= 20) return -1.0f;
    uint32_t partial = (uint32_t)(bitctx - (1 << depth)) << (8 - depth);
    uint32_t lo = prefix | ((partial & 0x7Fu) << ((2 - byte_pos) * 7));
    uint32_t half = 1u << bit_k;
    uint32_t mid = lo + half - 1;
    uint32_t hi = lo + (half << 1) - 1;
    int32_t R_lo = lo <= 1 ? 0 : fen_sum((int32_t)lo - 1);
    int32_t R_mid = mid >= (uint32_t)maxp ? rem : fen_sum((int32_t)mid);
    int32_t R_hi = hi >= (uint32_t)maxp ? rem : fen_sum((int32_t)hi);
    if (R_mid <= R_lo || R_hi <= R_mid) return -1.0f;
    float m0 = interval_mass(lo, mid, bit_k, R_lo, R_mid);
    float m1 = interval_mass(mid + 1, hi, bit_k, R_mid, R_hi);
    float mt = m0 + m1;
    return mt > 0.0f ? (m1 / mt) : -1.0f;
  }
  void mark_used(int32_t pid) {
    if (!active || pid < 1 || pid > maxp || is_used(pid)) return;
    used_bits[pid >> 3] |= (uint8_t)(1u << (pid & 7));
    blk7[pid >> 7] -= 1;
    for (int32_t i = pid; i <= maxp; i += i & -i) fen[i] -= 1;
    rem -= 1;
    bin_free[pid >> kBShift] -= 1;
  }
  void observe_pid(int32_t pid) {
    if (!active || pid < 1 || pid > maxp || is_used(pid)) return;
    int32_t r = fen_sum(pid) - 1;
    int bidx = pid >> kBShift;
    float p0 = (bin_cnt[bidx] / (float)bin_free[bidx]) / active_sum;
    float p1 = prev_id > 0 ? (p1_cdf(r + 1) - p1_cdf(r)) : p0;
    float p2 = na_cur > 0 ? eval_anc(r, r + 1) : p0;
    float pm = mw_norm[0] * p0 + mw_norm[1] * p1 + mw_norm[2] * p2;
    if (pm > 0.0f) {
      float ps[3] = {p0, p1, p2};
      for (int c = 0; c < 3; ++c) mix_w[c] = mix_w[c] * 0.996f + (mw_norm[c] * ps[c]) / pm;
    }
    bin_cnt[bidx] += 1.0f;
    bin_fen_add(bidx, 1.0f);
    active_sum += 1.0f;
    if (prev_id > 0) {
      int is_pos = pid > prev_id ? 1 : 0;
      int32_t d = is_pos ? (r - cur_pr + 1) : (cur_pr - r);
      if (cur_pr > 0 && rem - cur_pr > 0) {
        dir_cnt[0] = dir_cnt[0] * 0.995f + (float)(1 - is_pos);
        dir_cnt[1] = dir_cnt[1] * 0.995f + (float)is_pos;
      }
      float* bt = band_cnt[prev_ctx][is_pos];
      for (int k = 0; k < kNP1; ++k) bt[k] *= 0.999f;
      bt[find_p1(d, kNP1)] += 1.0f;
      prev_ctx = d == 1 ? 0 : (d <= 3 ? 1 : (d <= 12 ? 2 : 3));
    }
    if (na_cur > 0) {
      int32_t md = 1 << 30;
      for (int j = 0; j < na_cur; ++j) {
        int32_t ra = a_ra[j];
        int32_t da = r >= ra ? (r - ra + 1) : (ra - r);
        if (da < md) md = da;
      }
      for (int k = 0; k < kNA; ++k) a_bw[k] *= 0.999f;
      if (md <= (1 << (kNA - 1))) a_bw[anc_band(md)] += 1.0f;
    }
    mark_used(pid);
    if (bin_free[bidx] == 0) {
      bin_fen_add(bidx, -bin_cnt[bidx]);
      active_sum -= bin_cnt[bidx];
    }
    prev_id = pid;
    ring[ring_head] = pid;
    if (++ring_head == kRingCap) ring_head = 0;
    if (ring_n < kRingCap) ++ring_n;
  }
};
}  // namespace


// ================================================================ MetaUnit

struct MetaUnit::Impl {
  StreamConfig cfg;
  enum Phase { kSkip, kHead, kA, kB, kCensus, kSlots, kPages, kDead } ph = kSkip;
  size_t skipped = 0;
  std::string line;
  std::string headbuf;
  int head_lf = 0;
  Head head;
  size_t aline = 0, bline = 0;
  // table, per stream index
  std::vector<uint64_t> pid, rev;
  std::vector<uint32_t> day;
  std::vector<uint32_t> name_id;  // per page: id in `names` + 1 (0 none)
  StrTab names;  // distinct names and addresses (the text area)
  std::vector<uint32_t> rank_to_idx;
  RevInterp ri;
  uint64_t cur_pid = 0;
  int64_t prev_t = 0;
  std::vector<uint32_t> deferred;                 // stream idx, B order
  std::vector<uint32_t> art;  // per deferred record: day << 8 | mark
  bool contrib_ready = false;
  // events
  bool ev_eom = false, ev_eoh = false, ev_tse = false, ev_b = false;
  bool ev_slot[3] = {false, false, false};
  size_t b_rank = 0;
  int64_t b_time = 0;
  // slots
  int slot = -1;
  std::string slots[3];
  bool pending0b = false;
  size_t art_line = 0;
  bool slot2_line_start = false;
  // trie of slot-2 names
  // Trie as arrays: first child, next sibling, label | end flag (bit 8).
  std::vector<uint32_t> t_child{UINT32_MAX}, t_next{UINT32_MAX}, t_lab{0};
  uint8_t cur_mark = 0;
  bool track = false;  // inside a 0x03 line, following the trie
  uint32_t tnode = 0;
  std::string cur_name;
  bool line_open = false;  // inside an article line
  bool expect_end = false;  // all article lines done: 0x0B 0x0B next
  // output
  std::string block;
  bool block_ready = false;
  bool row_valid = false;
  int8_t row[256];
  std::string err;

  // Part A binary pid model + grammar + rev.b100_3 tracker + Part B grammar & B2 binint residual model
  bool a_in_diff = true;
  int a_b100_pos = 0;
  bool a_bin_pid = false;
  size_t a_pid_idx = 0;
  enum ASub { kAPid0, kAPid1, kAPid2, kARev0, kARevB100, kARes0, kAResNeg, kAResDig, kATail0, kARestr,
              kADiff0, kADiffNeg, kADiffDig, kADiffZero };
  int r_b100 = 0;  // w339: base-100 bytes of a redirect line's revision id so far
  ASub a_sub = kAPid0;
  uint32_t a_pid_prefix = 0;
  PidModel pid_mod;
  enum BSub { kB1Ts, kB2BinHdr, kB2BinPay, kBTab1, kBName0, kBExpectLF, kBUidTab, kBUid, kBIp, kBIpEnd, kBNameOther };
  BSub b_sub = kB1Ts;
  int b_pos = 0, b_dv_hi = 0, b_sod_hi = 0;
  uint8_t b_first = 0;
  z3::B2Ring b2_ring;
  int64_t b2_fdt = 0;
  int b2_scale = 0, b2_rem = 0, b2_mpos = 0;
  uint32_t b2_bl[16][33] = {};
  uint32_t b2_bl_all[33] = {};
  uint32_t b2_bl_all_tot = 0;
  uint32_t b2_sign[2] = {};
  uint32_t b2_top[2][2] = {};

  void a_set_row() {
    if (!a_bin_pid) return;
    bool a[256] = {false};
    auto set_range = [&](int lo, int hi) { for (int v = lo; v <= hi; ++v) a[v] = true; };
    switch (a_sub) {
      case kAPid0: {
        int qmax = pid_mod.maxp >> 14;
        for (int q = 0; q <= qmax; ++q) {
          int32_t lo = q << 14, hi = lo + 16383;
          if (hi > pid_mod.maxp) hi = pid_mod.maxp;
          if (pid_mod.fen_sum(hi) - pid_mod.fen_sum(lo - 1) > 0) a[0x80 + q] = true;
        }
        make_row(a);
        return;
      }
      case kAPid1: {
        uint32_t base = a_pid_prefix >> 7;
        uint32_t lim = (uint32_t)(pid_mod.maxp >> 7);
        for (uint32_t q = 0; q < 128; ++q)
          if (base + q <= lim && pid_mod.blk7[base + q] > 0) a[0x80 + q] = true;
        make_row(a);
        return;
      }
      case kAPid2: {
        for (uint32_t q = 0; q < 128; ++q) {
          int32_t id = (int32_t)(a_pid_prefix | q);
          if (id >= 1 && id <= pid_mod.maxp && !pid_mod.is_used(id)) a[0x80 + q] = true;
        }
        make_row(a);
        return;
      }
      case kADiff0:  // w339: redirect line, page-id difference (decimal) then the revision id
        a['-'] = true;
        set_range('0', '9');
        make_row(a);
        return;
      case kADiffNeg:
        set_range('1', '9');
        make_row(a);
        return;
      case kADiffDig:
        set_range('0', '9');
        // fallthrough: or the revision id starts
      case kADiffZero:
      case kARev0:
        a['+'] = true;
        if (head.rev_lo > 0 && head.rev_hi >= head.rev_lo)
          set_range(0x80 + (int)(head.rev_lo / 1000000), 0x80 + (int)(head.rev_hi / 1000000));
        make_row(a);
        return;
      case kARevB100:
        set_range(0x80, 0x80 + 99);
        make_row(a);
        return;
      case kARes0:
        a['-'] = true;
        set_range('0', '9');
        make_row(a);
        return;
      case kAResNeg:
        set_range('1', '9');
        make_row(a);
        return;
      case kAResDig:
        set_range('0', '9');
        a['\t'] = true;
        a['\n'] = true;
        make_row(a);
        return;
      case kATail0:
        a['\t'] = true;
        a['\n'] = true;
        make_row(a);
        return;
      case kARestr:
        return;
    }
  }
  bool is_class_bound(size_t idx) const {
    const ClassBounds& b = head.bounds;
    return idx == b.normal || idx == b.calendar || idx == b.census || idx == b.image ||
           idx == b.project || idx == b.disambig || idx == b.geo || idx == b.name;
  }
  void a_begin_pid(size_t idx) {
    if (idx > 0 && is_class_bound(idx)) pid_mod.reset_block();
    a_sub = kAPid0;
    a_pid_prefix = 0;
    pid_mod.prepare_page();
    a_set_row();
  }
  void a_begin_rev() {
    a_b100_pos = 0;
    a_sub = kARev0;
    a_set_row();
    if (PAGES_W339_INJ && aline < head.n) {
      inj(page_class(aline));
      inj((int)(pid[aline] * 32 / (head.max_page_id + 1)));
    }
  }
  // w339: class block of a page (0 redirects, 1 normal, then the later class blocks).
  int page_class(size_t idx) const {
    if (idx < head.redirect_block) return 0;
    const ClassBounds& b = head.bounds;
    const size_t bs[7] = {b.calendar, b.census, b.image, b.project, b.disambig, b.geo, b.name};
    int c = 1;
    for (size_t x : bs) c += x <= idx && x < b.end;
    return c;
  }
  void inj(int v) {
    block.push_back((char)(0x80 + std::min(99, std::max(0, v))));
    block_ready = true;
  }
  void parse_a_rev(std::string_view l) {
    uint64_t r = 0;
    if (!l.empty() && l[0] == '+') {
      size_t q = 1;
      if (q < l.size() && l[q] == '-') ++q;
      while (q < l.size() && is_digit((uint8_t)l[q])) ++q;
      int64_t d;
      if (!parse_i64(l.substr(1, q - 1), d)) return fail("M1");
      int64_t v = ri.forecast(pid[aline]) + d;
      if (v < 0) return fail("M1");
      r = (uint64_t)v;
      ri.add(pid[aline], r);
    } else {
      if (l.size() < 4) return fail("M1");
      for (int k = 0; k < 4; ++k) {
        uint8_t ch = (uint8_t)l[k];
        if (!is_b100(ch)) return fail("M1");
        r = r * 100 + (ch - 0x80);
      }
    }
    rev[aline] = r;
  }
  void a_step_rev(uint8_t c) {
    switch (a_sub) {
      case kARev0:
        if (c >= 0x80) { a_sub = kARevB100; a_b100_pos = 1; }
        else if (c == '+') { a_sub = kARes0; a_b100_pos = 99; }
        else { a_sub = kARestr; }
        break;
      case kARevB100:
        if (++a_b100_pos == 4) a_sub = kATail0;
        break;
      case kARes0:
        if (c == '-') a_sub = kAResNeg;
        else if (c == '0') a_sub = kATail0;
        else a_sub = kAResDig;
        break;
      case kAResNeg:
        a_sub = kAResDig;
        break;
      case kAResDig:
        if (c == '\t') a_sub = kARestr;
        break;
      case kATail0:
        if (c == '\t') a_sub = kARestr;
        break;
      default:
        break;
    }
    a_set_row();
  }

  // w339: forced rows on the redirect lines of Part A (decimal page-id difference, then the
  // revision id as on the other lines). Only the row state: a_in_diff / a_b100_pos keep their
  // own tracking for the probability override.
  void r_begin() {
    if (!PAGES_W339_RED) return;
    a_sub = kADiff0;
    r_b100 = 0;
    a_set_row();
  }
  void r_step(uint8_t c) {
    if (!PAGES_W339_RED) return;
    switch (a_sub) {
      case kADiff0: a_sub = c == '-' ? kADiffNeg : c == '0' ? kADiffZero : kADiffDig; break;
      case kADiffNeg: a_sub = kADiffDig; break;
      case kADiffDig:
      case kADiffZero:
        if (c >= 0x80) { a_sub = kARevB100; r_b100 = 1; }
        else if (c == '+') a_sub = kARes0;
        else if (a_sub == kADiffZero) a_sub = kARestr;
        break;
      case kARevB100:
        if (++r_b100 == 4) a_sub = kATail0;
        break;
      case kARes0:
        a_sub = c == '-' ? kAResNeg : c == '0' ? kATail0 : kAResDig;
        break;
      case kAResNeg: a_sub = kAResDig; break;
      case kAResDig:
      case kATail0:
        if (c == '\t') a_sub = kARestr;
        break;
      default: break;
    }
    a_set_row();
  }

  void b_set_row() {
    bool a[256] = {false};
    auto set_range = [&](int lo, int hi) { for (int v = lo; v <= hi; ++v) a[v] = true; };
    switch (b_sub) {
      case kB1Ts:
        if (b_pos == 0 || b_pos == 5) set_range(0x80, 0x80 + 99);
        else if (b_pos == 1) set_range(0x80, 0x80 + 3);
        else if (b_pos == 2) set_range(0x80, 0x80 + (b_dv_hi == 3 ? 71 : 99));
        else if (b_pos == 3) set_range(0x80, 0x80 + 8);
        else if (b_pos == 4) set_range(0x80, 0x80 + (b_sod_hi == 8 ? 63 : 99));
        make_row(a);
        return;
      case kB2BinHdr:
        set_range(0x80, 0xD6);
        make_row(a);
        return;
      case kB2BinPay: {
        int take = b2_rem >= 7 ? 7 : b2_rem;
        set_range(0x80, 0x80 + (1 << take) - 1);
        make_row(a);
        return;
      }
      case kBTab1:
      case kBUidTab:
        row_only('\t');
        return;
      case kBExpectLF:
        row_only('\n');
        return;
      case kBUid:
        if (b_pos == 0) set_range('0', '9');
        else if (b_pos == 1 && b_first == '0') a['\n'] = true;
        else { set_range('0', '9'); a['\n'] = true; }
        make_row(a);
        return;
      case kBIp:
        set_range(0x80, 0x8F);
        make_row(a);
        return;
      case kBIpEnd:
        a['\n'] = true; a['\t'] = true;
        make_row(a);
        return;
      case kBName0:
      case kBNameOther:
        return;
    }
  }
  void b_begin_line(size_t k) {
    b_pos = 0; b_dv_hi = 0; b_sod_hi = 0; b_first = 0;
    if (k < head.edge) {
      b_sub = kB1Ts;
      b2_fdt = 0;
    } else {
      b2_fdt = b2_ring.forecast_dt(rev[rank_to_idx[k]]);
      uint64_t af = b2_fdt < 0 ? (uint64_t)0 - (uint64_t)b2_fdt : (uint64_t)b2_fdt;
      b2_scale = std::min(15, z3::u64_bitlen(af));
      b_sub = kB2BinHdr;
    }
    b_set_row();
    if (PAGES_W339_INJ) inj(page_class(rank_to_idx[k]));
  }
  void b_step(uint8_t c) {
    switch (b_sub) {
      case kB1Ts:
        if (b_pos == 1) b_dv_hi = (int)c - 0x80;
        else if (b_pos == 3) b_sod_hi = (int)c - 0x80;
        if (++b_pos == 6) b_sub = kBTab1;
        break;
      case kB2BinHdr: {
        if (c >= 0x80 && c <= 0xD6) {
          z3::HdrClass hc = z3::hdr_class(c);
          b2_bl[b2_scale][hc.cls]++;
          b2_bl_all[hc.cls]++;
          b2_bl_all_tot++;
          if (hc.sign >= 0) b2_sign[hc.sign]++;
        }
        z3::BinHdr bh = z3::decode_signed_hdr(c);
        b2_rem = bh.nbits;
        b2_mpos = 0;
        b_sub = b2_rem > 0 ? kB2BinPay : kBTab1;
        break;
      }
      case kB2BinPay: {
        int take = b2_rem >= 7 ? 7 : b2_rem;
        for (int i = take - 1; i >= 0; --i) {
          if (b2_mpos < 2) b2_top[b2_mpos][(c >> i) & 1]++;
          ++b2_mpos;
        }
        b2_rem -= take;
        if (b2_rem <= 0) b_sub = kBTab1;
        break;
      }
      case kBTab1:
        b_sub = kBName0; b_pos = 0;
        if (PAGES_W339_INJ) inj(page_class(rank_to_idx[bline]));
        break;
      case kBName0:
        if (c == 0x03) b_sub = kBExpectLF;
        else if (c == 0x05) b_sub = kBUidTab;
        else if (c == 0x04) { b_sub = kBIp; b_pos = 0; }
        else b_sub = kBNameOther;
        break;
      case kBUidTab:
        if (c == '\t') {
          b_sub = kBUid;
          b_pos = 0;
          if (PAGES_W339_INJ) {
            int64_t t = prev_t;
            int y, dv, sod;
            if (coder_b_time(line, bline < head.edge, t, b2_fdt) && seconds_to_ts(t, y, dv, sod))
              inj((y - 2001) * 12 + (dv + 31) / 31 - 1);
            else
              inj(0);
          }
        } else {
          b_sub = kBNameOther;
        }
        break;
      case kBUid:
        if (b_pos == 0) b_first = c;
        ++b_pos;
        break;
      case kBIp:
        if (++b_pos == 8) b_sub = kBIpEnd;
        break;
      case kBIpEnd:
        b_sub = (c == '\t') ? kBExpectLF : kBNameOther;
        break;
      case kBExpectLF:
      case kBNameOther:
        break;
    }
    b_set_row();
  }
  float z3_prob(int bitctx, float p_cm) const {
    if (ph == kA && a_bin_pid && aline == head.redirect_block && a_pid_idx < head.n &&
        (a_sub == kAPid0 || a_sub == kAPid1 || a_sub == kAPid2)) {
      return pid_mod.bit_prob((int)(a_sub - kAPid0), a_pid_prefix, bitctx);
    }
    if (ph == kA && a_b100_pos == 3) {
      int d = 31 - __builtin_clz((unsigned)bitctx), sh = 8 - d;
      int lo = (bitctx - (1 << d)) << sh, mid = lo + (1 << (sh - 1)), hi = lo + (1 << sh);
      int c0 = std::max(0, std::min(mid, 0xE4) - std::max(lo, 0x80));
      int c1 = std::max(0, std::min(hi, 0xE4) - std::max(mid, 0x80));
      return (c0 + c1 > 0) ? z3::blend_prob((float)c1 / (float)(c0 + c1), p_cm, 0.85f) : -1.0f;
    }
    if (ph != kB || bline < head.edge) return -1.0f;
    if (b_sub == kB2BinHdr) {
      double pc[33];
      double inv = 4.0 / ((double)b2_bl_all_tot + 17.8);
      for (int c = 0; c < 33; ++c)
        pc[c] = (double)b2_bl[b2_scale][c] + ((double)b2_bl_all[c] + (c <= 16 ? 1.0 : 0.05)) * inv;
      double sp0 = ((double)b2_sign[0] + 2.0) / ((double)b2_sign[0] + (double)b2_sign[1] + 4.0);
      double sp1 = 1.0 - sp0;
      double w[87];
      for (int i = 0; i < 87; ++i) {
        z3::HdrClass hc = z3::hdr_class((uint8_t)(0x80 + i));
        double p = pc[hc.cls];
        if (hc.sign >= 0) p *= (hc.sign == 0 ? sp0 : sp1);
        w[i] = p / (double)hc.n_in_cls;
      }
      float pf = z3::hist_bit_prob(w, 0x80, 87, bitctx);
      return pf < 0.0f ? -1.0f : z3::blend_prob(pf, p_cm, 0.50f);
    }
    if (b_sub == kB2BinPay && b2_rem > 0) {
      int depth = 31 - __builtin_clz((unsigned)bitctx);
      int take = b2_rem >= 7 ? 7 : b2_rem;
      int bitpos = 7 - depth;
      if (bitpos >= take) return -1.0f;
      int m_idx = b2_mpos + (take - 1 - bitpos);
      if (m_idx < 2) {
        float pf = (float)((double)b2_top[m_idx][1] + 1.0) /
                   (float)((double)b2_top[m_idx][0] + (double)b2_top[m_idx][1] + 2.0);
        return z3::blend_prob(pf, p_cm, 0.50f);
      }
      return 0.5f;
    }
    return -1.0f;
  }

  void fail(const char* m) {
    if (err.empty()) err = m;
    ph = kDead;
  }
  uint32_t child(uint32_t n, uint8_t c) const {
    for (uint32_t k = t_child[n]; k != UINT32_MAX; k = t_next[k])
      if ((t_lab[k] & 255) == c) return k;
    return UINT32_MAX;
  }
  void trie_insert(std::string_view s) {
    uint32_t n = 0;
    for (uint8_t c : s) {
      uint32_t k = child(n, c);
      if (k == UINT32_MAX) {
        k = (uint32_t)t_lab.size();
        t_lab.push_back(c);
        t_child.push_back(UINT32_MAX);
        t_next.push_back(t_child[n]);  // children order is irrelevant (a set)
        t_child[n] = k;
      }
      n = k;
    }
    t_lab[n] |= 256;
  }
  void make_row(const bool allowed[256]) {
    row_valid = true;
    row[0] = -1;
    for (int x = 1; x < 256; ++x) {
      int depth = 31 - __builtin_clz((unsigned)x);  // known bits
      int prefix = x - (1 << depth);
      int seen = 0;  // bit 1: a 0 seen, bit 2: a 1 seen
      for (int s = prefix << (8 - depth), e = (prefix + 1) << (8 - depth); s < e; ++s)
        if (allowed[s]) seen |= ((s >> (7 - depth)) & 1) ? 2 : 1;
      row[x] = seen == 1 ? 0 : seen == 2 ? 1 : -1;
    }
  }
  void row_for_node() {
    bool a[256] = {false};
    for (uint32_t k = t_child[tnode]; k != UINT32_MAX; k = t_next[k]) a[t_lab[k] & 255] = true;
    if (t_lab[tnode] & 256) a['\n'] = true;
    make_row(a);
  }
  void row_only(uint8_t c) {
    bool a[256] = {false};
    a[c] = true;
    make_row(a);
  }
  void store_contrib(uint32_t idx, std::string_view bytes) {
    name_id[idx] = names.intern(bytes) + 1;
  }

  void parse_a(std::string_view l) {
    uint64_t r;
    if (!coder_a(l, cur_pid, ri, r, nullptr)) return fail("M1");
    pid[aline] = cur_pid;
    rev[aline] = r;
  }
  void start_b() {
    ri.clear();
    rank_to_idx.resize(head.n);
    std::iota(rank_to_idx.begin(), rank_to_idx.end(), 0);
    if (head.flags & kFlagSortedB) {
      // Ascending revision id, ties by stream index (packing limits: ids
      // < 2^40, fewer than 2^24 pages -- always true for our forms).
      if (head.n >= (1u << 24)) return fail("M5");
      for (uint64_t r : rev) if (r >> 40) return fail("M6");
      rank_by_key(rev.data(), head.n, rank_to_idx);
    }
    b2_ring = z3::B2Ring();
    if (head.n > 0) b_begin_line(0);
  }
  void parse_b(std::string_view l) {
    size_t k = bline;
    int64_t t = prev_t;
    size_t q = coder_b_time(l, k < head.edge, t, b2_fdt);
    if (!q) return fail("M7");
    if (k >= head.edge) b2_ring.add(rev[rank_to_idx[k]], t);
    prev_t = t;
    std::string_view rest = l.substr(q + 1);
    size_t t2 = rest.find('\t');
    std::string_view name = rest.substr(0, t2);
    uint32_t idx = rank_to_idx[k];
    int y, dv, sod;
    if (!seconds_to_ts(t, y, dv, sod)) return fail("M11");
    day[idx] = (uint32_t)((y - 2001) * 372 + dv);
    if (name.size() == 1 && (name[0] == '\x03' || name[0] == '\x05')) {
      deferred.push_back(idx);
      art.push_back(day[idx] << 8 | (uint8_t)name[0]);
    } else {
      store_contrib(idx, name);
    }
    ev_b = true;
    b_rank = k;
    b_time = t;
  }
  void resolve_contributors() {
    // Each deferred record takes the next line of slot 2.
    std::string_view a = slots[1];
    size_t p = 0;
    for (uint32_t idx : deferred) {
      size_t e = a.find('\n', p);
      if (e == std::string_view::npos) { err = "M14"; break; }
      store_contrib(idx, a.substr(p, e - p));
      p = e + 1;
    }
    contrib_ready = true;
  }
  void begin_article_line() {
    // Called when an article line (or the end mark) comes next in slot 2.
    if (art_line < art.size()) {
      uint32_t d = art[art_line] >> 8;
      block.push_back((char)(0x80 + std::min<uint32_t>(99, d / 100)));
      block.push_back((char)(0x80 + d % 100));
      block.push_back((char)(art[art_line] & 255));
      block.push_back('\t');
      block_ready = true;
      cur_mark = (uint8_t)(art[art_line] & 255);
      track = cur_mark == 0x03;
      tnode = 0;
      cur_name.clear();
      line_open = true;
      if (track) row_for_node();
    } else {
      expect_end = true;
      row_only(0x0B);
    }
  }
  void start_slot(int k) {
    slot = k;
    pending0b = false;
    block += cfg.slot_head[k];
    block_ready = true;
    if (k == 1) begin_article_line();
  }

  void observe(uint8_t c) {
    ev_eom = ev_eoh = ev_tse = ev_b = false;
    ev_slot[0] = ev_slot[1] = ev_slot[2] = false;
    block.clear();
    block_ready = false;
    row_valid = false;
    switch (ph) {
      case kDead:
      case kPages:
        return;
      case kSkip:
        if (skipped < cfg.skip) { ++skipped; return; }
        if (c != '1') { ph = kDead; return; }
        ph = kHead;
        // fallthrough
      case kHead:
        headbuf.push_back((char)c);
        if (headbuf.size() > (1u << 20)) return fail("M12");
        if (c == '\n' && ++head_lf == 3) {
          if (!parse_head(headbuf, head)) return fail("M13");
          size_t n = head.n;
          pid = std::vector<uint64_t>(n);
          rev = std::vector<uint64_t>(n);
          day = std::vector<uint32_t>(n);
          name_id = std::vector<uint32_t>(n);
          headbuf.clear();
          ph = n ? kA : kB;
          if (!n) {
            end_b();
          } else {
            a_bin_pid = (head.flags & kFlagReorder) && head.redirect_block < head.n &&
                        head.max_page_id >= 1 && head.max_page_id <= kBinPidMax;
            a_pid_idx = head.redirect_block;
            a_in_diff = true;
            a_b100_pos = 0;
            if (a_bin_pid) {
              pid_mod.init(head.max_page_id);
              if (head.redirect_block == 0) a_begin_pid(0);
              else r_begin();
            }
          }
        }
        return;
      case kA:
        if (a_bin_pid && aline == head.redirect_block && a_pid_idx < head.n) {
          if (a_sub == kAPid0) {
            a_pid_prefix = (uint32_t)(c & 0x3Fu) << 14;
            a_sub = kAPid1;
            a_set_row();
          } else if (a_sub == kAPid1) {
            a_pid_prefix |= (uint32_t)(c & 0x7Fu) << 7;
            a_sub = kAPid2;
            a_set_row();
          } else {
            uint32_t cur_p = a_pid_prefix | (uint32_t)(c & 0x7Fu);
            if (cur_p < 1 || cur_p > head.max_page_id) { pid_mod.release(); return fail("M1"); }
            pid[a_pid_idx] = cur_p;
            pid_mod.observe_pid((int32_t)cur_p);
            if (++a_pid_idx < head.n) {
              a_begin_pid(a_pid_idx);
            } else {
              pid_mod.release();
              a_begin_rev();
            }
          }
          return;
        }
        if (c != '\n') {
          line.push_back((char)c);
          if (a_bin_pid && aline >= head.redirect_block) {
            a_step_rev(c);
          } else {
            if (a_in_diff) {
              if (c >= 0x80) { a_in_diff = false; a_b100_pos = 1; }
              else if (c == '+') { a_in_diff = false; a_b100_pos = 99; }
            } else if (a_b100_pos >= 1 && a_b100_pos < 4) {
              ++a_b100_pos;
            }
            if (a_bin_pid) r_step(c);
          }
          return;
        }
        if (a_bin_pid && aline >= head.redirect_block) {
          parse_a_rev(line);
        } else {
          parse_a(line);
          if (ph != kDead && a_bin_pid) pid_mod.mark_used((int32_t)pid[aline]);
        }
        line.clear();
        if (ph == kDead) { pid_mod.release(); return; }
        if (++aline == head.n) { pid_mod.release(); ph = kB; start_b(); }
        else if (a_bin_pid && aline == head.redirect_block) {
          pid_mod.reset_block();
          a_begin_pid(a_pid_idx);
        } else if (a_bin_pid && aline > head.redirect_block) {
          a_begin_rev();
        } else {
          a_in_diff = true;
          a_b100_pos = 0;
          if (a_bin_pid) r_begin();
        }
        return;
      case kB:
        if (c != '\n') { line.push_back((char)c); b_step(c); return; }
        parse_b(line);
        line.clear();
        if (ph == kDead) return;
        if (++bline == head.n) end_b();
        else b_begin_line(bline);
        return;
      case kCensus:
        if (c == '\n') { ev_eoh = true; ph = kSlots; start_slot(0); }
        return;
      case kSlots:
        slot_byte(c);
        return;
    }
  }
  void end_b() {
    ev_eom = true;
    rank_to_idx.shrink_to_fit();
    if (head.flags & kFlagCensusLine) {
      ph = kCensus;
    } else {
      ev_eoh = true;
      ph = kSlots;
      start_slot(0);
    }
  }
  void slot_byte(uint8_t c) {
    if (c == 0x0B) {
      if (pending0b) {
        // End mark complete.
        ev_slot[slot] = true;
        expect_end = false;
        if (slot == 1) resolve_contributors();
        if (slot == 2) {
          ev_tse = true;
          ph = kPages;
          return;
        }
        start_slot(slot + 1);
        return;
      }
      pending0b = true;
      // Slots 1 and 2 (dictionary, authors) never hold a 0x0B, so the end
      // mark's second byte is known; slot 3 may hold single 0x0B bytes.
      if (slot <= 1) row_only(0x0B);
      return;
    }
    if (pending0b) {  // a single 0x0B inside the slot
      slots[slot].push_back('\x0B');
      pending0b = false;
    }
    slots[slot].push_back((char)c);
    if (slot != 1) return;
    if (expect_end) { err = "M15"; return; }
    if (c == '\n') {
      if (cur_mark == 0x05) trie_insert(cur_name);
      line_open = false;
      ++art_line;
      begin_article_line();
      return;
    }
    cur_name.push_back((char)c);
    if (track) {
      uint32_t k = child(tnode, c);
      if (k == UINT32_MAX) { err = "M16"; track = false; return; }
      tnode = k;
      row_for_node();
    }
  }
};

MetaUnit::MetaUnit(const StreamConfig& cfg) : d_(new Impl) { d_->cfg = cfg; }
MetaUnit::~MetaUnit() = default;
void MetaUnit::observe(uint8_t c) { d_->observe(c); }
bool MetaUnit::active() const { return d_->ph != Impl::kDead && d_->ph != Impl::kSkip; }
bool MetaUnit::in_head() const { return d_->ph == Impl::kHead; }
bool MetaUnit::in_part_a() const { return d_->ph == Impl::kA; }
bool MetaUnit::in_part_b() const { return d_->ph == Impl::kB; }
bool MetaUnit::in_census_line() const { return d_->ph == Impl::kCensus; }
bool MetaUnit::in_text_start() const { return d_->ph == Impl::kSlots; }
int MetaUnit::slot() const { return d_->ph == Impl::kSlots ? d_->slot : -1; }
bool MetaUnit::in_pages() const { return d_->ph == Impl::kPages; }
bool MetaUnit::ev_end_of_metadata() const { return d_->ev_eom; }
bool MetaUnit::ev_end_of_head() const { return d_->ev_eoh; }
bool MetaUnit::ev_slot_end(int k) const { return k >= 0 && k < 3 && d_->ev_slot[k]; }
bool MetaUnit::ev_text_start_end() const { return d_->ev_tse; }
bool MetaUnit::ev_b_line() const { return d_->ev_b; }
size_t MetaUnit::b_rank() const { return d_->b_rank; }
int64_t MetaUnit::b_time() const { return d_->b_time; }
bool MetaUnit::block_ready() const { return d_->block_ready; }
const std::string& MetaUnit::block() const { return d_->block; }
bool MetaUnit::forced_row(int8_t row[256]) const {
  if (!d_->row_valid) return false;
  memcpy(row, d_->row, 256);
  return true;
}
float MetaUnit::z3_override_prob(int bitctx, float p_cm) const {
  return d_->z3_prob(bitctx, p_cm);
}
const Head& MetaUnit::head() const { return d_->head; }
size_t MetaUnit::pages() const { return d_->head.n; }
uint64_t MetaUnit::page_id(size_t i) const { return i < d_->pid.size() ? d_->pid[i] : 0; }
uint64_t MetaUnit::rev_id(size_t i) const { return i < d_->rev.size() ? d_->rev[i] : 0; }
uint32_t MetaUnit::day_number(size_t i) const { return i < d_->day.size() ? d_->day[i] : 0; }
std::string MetaUnit::date(size_t i) const {
  uint32_t dn = day_number(i);
  int y = 2001 + (int)(dn / 372), dv = (int)(dn % 372);
  std::string iso;
  iso_ts(iso, y, dv, 0);
  return iso.substr(0, 10);
}
std::string_view MetaUnit::contributor(size_t i) const {
  if (i >= d_->name_id.size() || !d_->name_id[i]) return {};
  return d_->names.key(d_->name_id[i] - 1);
}
bool MetaUnit::contributors_ready() const { return d_->contrib_ready; }
uint64_t MetaUnit::rev_id_by_rank(size_t r) const {
  return r < d_->rank_to_idx.size() ? d_->rev[d_->rank_to_idx[r]] : 0;
}
size_t MetaUnit::rank_count() const { return d_->rank_to_idx.size(); }
const std::string& MetaUnit::slot_content(int k) const { return d_->slots[k < 0 ? 0 : k > 2 ? 2 : k]; }
std::string MetaUnit::error() const { return d_->err; }

// ============================================================== TsProgress

void TsProgress::observe(const MetaUnit& mu) {
  ready_ = false;
  if (done_) return;
  if (mu.ev_end_of_metadata()) done_ = true;
  if (!mu.ev_b_line()) return;
  const Head& h = mu.head();
  size_t k = mu.b_rank();
  uint64_t r = mu.rev_id_by_rank(k);
  int64_t t = mu.b_time();
  // Median estimator: slopes in Q20 seconds per revision.
  if (have_last_) {
    int64_t dr = (int64_t)r - (int64_t)last_rev_;
    if (dr <= 0) dr = 1;
    int64_t sl = floordiv((t - last_t_) * (int64_t)(1 << 20), dr);
    if (slopes_n_ == 32) { memmove(slopes_, slopes_ + 1, 31 * 8); --slopes_n_; }
    slopes_[slopes_n_++] = sl;
  }
  have_last_ = true;
  last_rev_ = r;
  last_t_ = t;
  if (k >= h.edge) {
    if (ring_n_ == 64) {
      memmove(ring_r_, ring_r_ + 1, 63 * 8);
      memmove(ring_t_, ring_t_ + 1, 63 * 8);
      --ring_n_;
    }
    ring_r_[ring_n_] = r;
    ring_t_[ring_n_++] = t;
  }
  if (k + 1 >= h.n) return;
  uint64_t rn = mu.rev_id_by_rank(k + 1);
  int64_t drn = (int64_t)rn - (int64_t)r;
  int64_t f = t;
  if (slopes_n_) {
    int64_t s[32];
    memcpy(s, slopes_, 8 * (size_t)slopes_n_);
    sort_i64(s, (size_t)slopes_n_);
    __int128 v = (__int128)drn * s[slopes_n_ / 2];
    f = t + (int64_t)(v >> 20);  // floor division by 2^20
  }
  bool b2 = k + 1 >= h.edge;
  if (b2 && ring_n_ >= 2) {
    int last = ring_n_ - 1, j = 0;
    while (j + 2 < ring_n_ && ring_t_[last] - ring_t_[j] > z3::B2Ring::kTau) ++j;
    int64_t span_r = (int64_t)ring_r_[last] - (int64_t)ring_r_[j];
    int64_t span_t = ring_t_[last] - ring_t_[j];
    if (span_r > 0) {
      __int128 num = (__int128)((int64_t)rn - (int64_t)ring_r_[last]) * span_t;
      __int128 q = num / span_r;
      if ((num % span_r != 0) && ((num < 0) != (span_r < 0))) --q;
      if (q < -200000000) q = -200000000;
      if (q > 200000000) q = 200000000;
      f = ring_t_[last] + (int64_t)q;
    }
  }
  block_.clear();
  if (b2) {
    int64_t fdt = ring_n_ >= 2 ? (f - t) : 0;
    uint64_t af = fdt < 0 ? (uint64_t)0 - (uint64_t)fdt : (uint64_t)fdt;
    block_.push_back((char)(0x80 + std::min(31, z3::u64_bitlen(af))));
  } else {
    if (f < 0) f = 0;
    int64_t day = f / 86400, sod = f % 86400;
    int64_t y;
    unsigned m, d;
    civil_from_days(day + 11323, y, m, d);
    int64_t yy = std::min<int64_t>(99, std::max<int64_t>(0, y - 2001));
    int64_t dv = std::min<int64_t>(9999, (int64_t)(m * 31 + d) - 32);
    put_b100(block_, (uint64_t)yy, 1);
    put_b100(block_, (uint64_t)dv, 2);
    put_b100(block_, (uint64_t)std::min<int64_t>(999999, sod), 3);
  }
  block_.push_back('\t');
  ready_ = true;
}

// ============================================================= AuthorBlock

void AuthorBlock::observe(uint8_t c, const MetaUnit& mu) {
  ready_ = false;
  if (!pages_started_) {
    if (mu.ev_text_start_end()) { pages_started_ = true; line_start_ = true; page_ = 0; }
    return;
  }
  if (page_ >= mu.pages()) return;
  bool at_sep = sep_step(win_, c, cfg_.separator);
  if (c == 0x03 && line_start_ && mu.contributors_ready()) {
    uint32_t d = mu.day_number(page_);
    block_.clear();
    tf_block_.clear();
    bool in_rb = page_ < mu.head().redirect_block;
    block_.push_back((char)(in_rb ? 0x80 + std::min<uint32_t>(99, d / 100) : 0x80));
    block_.push_back((char)0x80);
    tf_block_.push_back((char)(0x80 + std::min<uint32_t>(99, d / 100)));
    tf_block_.push_back((char)(0x80 + d % 100));
    std::string_view cb = mu.contributor(page_);
    block_.append(cb);
    block_.push_back('\t');
    tf_block_.append(cb);
    tf_block_.push_back('\t');
    ready_ = true;
  }
  line_start_ = c == '\n';
  if (at_sep) ++page_;
}

// =========================================================== RedirectTable

void RedirectTable::finish_target() {
  if (target_done_) return;
  target_done_ = true;
  // First '[' within the first twelve bytes of the original text, up to the
  // next ']'.
  size_t a = old_.find('[');
  if (a == std::string::npos || a >= 12) return;
  size_t e = old_.find(']', a + 1);
  if (e == std::string::npos) return;
  target_ = old_.substr(a + 1, e - a - 1);
  target_ready_ = true;
}

void RedirectTable::observe(uint8_t c, const MetaUnit& mu) {
  target_ready_ = false;
  if (!started_) {
    if (mu.ev_text_start_end()) {
      started_ = true;
      page_ = 0;
      in_block_ = mu.head().redirect_block > 0;
      in_title_ = true;
      title_.clear();
    }
    return;
  }
  if (!in_block_) return;
  const std::string& sep = cfg_.separator;
  // Track the page end.
  raw_.push_back((char)c);
  if (in_title_) {
    if (c == '\n') {
      in_title_ = false;
      decided_ = false;
      kind_ = kNone;
      old_.clear();
      body_bytes_ = 0;
      target_done_ = false;
      target_.clear();
      raw_.clear();
    } else {
      title_.push_back((char)c);
    }
    return;
  }
  ++body_bytes_;
  if (!decided_) {
    // Decide the class from the first bytes of the body.
    // Codes and the original marks they stand for (kEscape and kEmpty
    // stand for nothing; '#' for itself).
    const std::string_view code[6] = {marks_.code_r, marks_.code_R, marks_.code_s, "\x01", "#", "\n"};
    const std::string_view mark[6] = {marks_.old_r, marks_.old_R, marks_.old_s, "", "#", ""};
    static const Kind kind[6] = {kLower, kUpper, kSoft, kEscape, kHash, kEmpty};
    bool prefix_of_some = false;
    for (int k = 0; k < 6; ++k) {
      if (code[k] == raw_) {
        decided_ = true;
        kind_ = kind[k];
        old_.assign(mark[k]);
        break;
      }
      if (starts_with(code[k], raw_)) prefix_of_some = true;
    }
    if (!decided_ && !prefix_of_some) {
      decided_ = true;
      kind_ = kDrop;
      old_ = marks_.old_drop + raw_;
    }
    if (!decided_) return;
    if (kind_ == kEmpty) { finish_target(); }
  } else {
    old_.push_back((char)c);
  }
  if (body_bytes_ >= 200 || c == '\n') finish_target();
  if (raw_.size() >= sep.size() &&
      raw_.compare(raw_.size() - sep.size(), sep.size(), sep) == 0) {
    finish_target();
    ++page_;
    in_title_ = true;
    title_.clear();
    raw_.clear();
    if (page_ >= mu.head().redirect_block) in_block_ = false;
  }
  if (raw_.size() > 4096) raw_.erase(0, raw_.size() - sep.size());
}

// ============================================================ AliasTable

std::string title_key_form(std::string_view t, bool strip_cap) {
  size_t h = t.find('#');
  std::string k(t.substr(0, h));
  for (char& c : k) if (c == '_') c = ' ';
  if (strip_cap && k.size() > 1 && (uint8_t)k[0] == 0x40) k.erase(0, 1);
  return k;
}

struct AliasTable::Impl {
  StreamConfig cfg;
  // Rows are POD; their bytes live in one arena (text[off .. off+len)).
  struct Row { uint64_t key; uint32_t value, next, off, len; uint8_t kind; };
  std::string arena;
  std::string_view row_bytes(const Row& r) const { return std::string_view(arena).substr(r.off, r.len); }
  // key -> chain of rows in insertion order: heads[] = {first, last}.
  U64Tab by_key;
  std::vector<uint64_t> heads;  // first << 32 | last
  std::vector<Row> rows;
  StrTab source_titles;
  mutable std::vector<uint32_t> stamp;  // candidates(): visited rows
  mutable uint32_t epoch = 0;
  uint32_t sources = 0;
  // page tracking
  bool started = false, in_title = false, closed = false, title_valid = false;
  std::string title, cur_title, win;
  size_t pos = 0, page = 0;
  std::vector<uint64_t> cands;  // pairs: '[' position, pipe position | dead bit 63
  std::string recent;  // last 2^16+ bytes of page text
  size_t recent_base = 0;
  uint8_t prev = 0;
  bool redirect_recorded = false;

  std::string norm(std::string_view s, bool strip) const {
    std::string k = title_key_form(s, false);
    if (cfg.hash != '#') { size_t h = k.find((char)cfg.hash); if (h != std::string::npos) k.resize(h); }
    if (cfg.underscore != '_') for (char& c : k) if ((uint8_t)c == cfg.underscore) c = ' ';
    if (strip && cfg.cap_flag >= 0 && k.size() > 1 && (uint8_t)k[0] == cfg.cap_flag) k.erase(0, 1);
    return k;
  }
  uint64_t key(std::string_view s, bool strip) const { return fnv1a64(norm(s, strip)); }
  uint32_t first_row(uint64_t k) const {
    const uint32_t* h = by_key.get(k);
    return h ? (uint32_t)(heads[*h] >> 32) : UINT32_MAX;
  }
  void add_row(uint64_t k, uint8_t kind, std::string_view bytes, uint32_t value) {
    uint32_t r = (uint32_t)rows.size();
    rows.push_back({k, value, UINT32_MAX, (uint32_t)arena.size(), (uint32_t)bytes.size(), kind});
    arena.append(bytes);
    stamp.push_back(0);
    bool added;
    uint32_t& h = by_key.at(k, (uint32_t)heads.size(), &added);
    if (added) heads.push_back((uint64_t)r << 32 | r);
    else { rows[(uint32_t)heads[h]].next = r; heads[h] = (heads[h] >> 32 << 32) | r; }
  }
  void link_text(std::string_view target, std::string_view text) {
    if (target.empty() || target[0] == (char)cfg.hash || target.size() > 600) return;
    std::string kf = norm(target, true);
    if (kf.empty() || kf.find((char)cfg.colon) != std::string::npos) return;
    if (text.empty() || text.size() > 600 || text == kf) return;
    uint64_t k = fnv1a64(kf);
    for (uint32_t r = first_row(k); r != UINT32_MAX; r = rows[r].next)
      if (rows[r].kind == 1 && row_bytes(rows[r]) == text) { rows[r].value++; return; }
    add_row(k, 1, text, 1);
  }
};

AliasTable::AliasTable(const StreamConfig& cfg) : d_(new Impl) { d_->cfg = cfg; }
AliasTable::~AliasTable() = default;
bool AliasTable::title_closed() const { return d_->closed; }
const std::string& AliasTable::title() const { return d_->title; }

void AliasTable::observe(uint8_t c, const MetaUnit& mu, const RedirectTable& rt) {
  Impl& d = *d_;
  d.closed = false;
  if (!d.started) {
    if (mu.ev_text_start_end()) { d.started = true; d.in_title = true; d.cur_title.clear(); }
    return;
  }
  ++d.pos;
  d.recent.push_back((char)c);
  if (d.recent.size() > (1u << 17)) {
    size_t cut = d.recent.size() - (1u << 16);
    d.recent.erase(0, cut);
    d.recent_base += cut;
  }
  bool at_sep = sep_step(d.win, c, d.cfg.separator);
  if (d.in_title) {
    if (c == '\n') {
      d.in_title = false;
      std::string t = d.cur_title;
      const ClassBounds& cb = mu.head().bounds;
      if (d.page >= cb.census && d.page < cb.image && census_suffix) t += census_suffix(census_ctx);
      d.title_valid = t.size() >= 3 && t.size() <= 65;
      if (d.title_valid) { d.title = t; d.closed = true; }
      d.redirect_recorded = false;
      d.cands.clear();
    } else if (d.cur_title.size() <= 65) {
      d.cur_title.push_back((char)c);
    }
    return;
  }
  // Redirect source rows.
  if (!d.redirect_recorded && rt.in_block() && rt.target_ready() && d.title_valid) {
    d.redirect_recorded = true;
    uint64_t tk = d.key(rt.target(), true);
    if (tk != d.key(d.title, false) && d.source_titles.find(d.title) < 0) {
      d.source_titles.intern(d.title);
      d.add_row(tk, 0, d.title, ++d.sources);
    }
  }
  // Link candidates.
  if (c == '\n') {
    d.cands.clear();
  } else if (c == '[') {
    if (d.prev == '[') {
      if (!d.cands.empty()) d.cands.back() |= 1ULL << 63;
    } else {
      d.cands.push_back(d.pos);
      d.cands.push_back(0);
    }
  } else if (c == d.cfg.pipe) {
    for (size_t i = 1; i < d.cands.size(); i += 2)
      if (!(d.cands[i] << 1)) d.cands[i] |= d.pos;
  } else if (c == ']') {
    for (size_t i = 0; i < d.cands.size(); i += 2) {
      size_t kpos = d.cands[i], kpipe = d.cands[i + 1] & ~(1ULL << 63);
      if ((d.cands[i + 1] >> 63) || !kpipe || d.pos - kpos > (1u << 16)) continue;
      if (kpos < d.recent_base + 1) continue;
      auto at = [&](size_t p) { return p - d.recent_base - 1; };  // pos is 1-based
      std::string_view all(d.recent);
      std::string_view target = all.substr(at(kpos) + 1, kpipe - kpos - 1);
      std::string_view text = all.substr(at(kpipe) + 1, d.pos - kpipe - 1);
      size_t h = target.find((char)d.cfg.hash);
      if (h == 0) continue;
      if (h != std::string_view::npos) target = target.substr(0, h);
      d.link_text(target, text);
    }
    d.cands.clear();
  }
  d.prev = c;
  if (at_sep) {
    d.in_title = true;
    d.cur_title.clear();
    d.cands.clear();
    ++d.page;
  }
}

std::vector<std::string> AliasTable::candidates(const std::string& title, int hops,
                                                size_t max_len, bool add_alias) const {
  const Impl& d = *d_;
  uint32_t ep = ++d.epoch;
  // Breadth-first over source rows: keys[] is the queue of keys to expand
  // (with the longest row on its chain in cms[]); level by level.
  std::vector<uint64_t> keys(1, d.key(title, true)), sel;
  std::vector<size_t> cms(1, 0);
  std::vector<uint32_t> rows;
  size_t begin = 0;
  for (int level = 1; level <= 12 && begin < keys.size(); ++level) {
    size_t end = keys.size();
    for (size_t f = begin; f < end; ++f) {
      for (uint32_t r = d.first_row(keys[f]); r != UINT32_MAX; r = d.rows[r].next) {
        const auto& row = d.rows[r];
        std::string_view rb = d.row_bytes(row);
        if (row.kind != 0 || rb == title || d.stamp[r] == ep) continue;
        d.stamp[r] = ep;
        size_t cm = std::max(cms[f], rb.size());
        // Kept rows ordered by source number (unique), stably: (value, position).
        if (level <= hops && (!max_len || cm <= max_len)) {
          sel.push_back((uint64_t)row.value << 24 | (rows.size() & 0xFFFFFF));
          rows.push_back(r);
        }
        keys.push_back(d.key(rb, true));
        cms.push_back(cm);
      }
    }
    begin = end;
  }
  size_t nsrc = sel.size();
  if (add_alias)  // alias rows most frequent first, stably: (~count, position)
    for (uint32_t r = d.first_row(keys[0]); r != UINT32_MAX; r = d.rows[r].next)
      if (d.rows[r].kind == 1) {
        sel.push_back(((uint64_t)0xFFFFFFFFu - d.rows[r].value) << 24 | (rows.size() & 0xFFFFFF));
        rows.push_back(r);
      }
  sort_u64(sel.data(), nsrc);
  sort_u64(sel.data() + nsrc, sel.size() - nsrc);
  // Raw duplicates (source rows always count), then the substring filter.
  std::string tk = d.norm(title, true);
  std::vector<std::string> res;
  U64Tab raw;
  for (size_t i = 0; i < sel.size(); ++i) {
    std::string_view b = d.row_bytes(d.rows[rows[sel[i] & 0xFFFFFF]]);
    bool added;
    raw.at(fnv1a64(b), 0, &added);
    if (i >= nsrc && !added) continue;
    if (tk.find(d.norm(b, true)) == std::string::npos) res.push_back(std::string(b));
  }
  return res;
}

// ============================================================ AliasContext

void AliasContext::observe(const AliasTable& t) {
  ready_ = false;
  if (!t.title_closed()) return;
  const std::string& title = t.title();
  std::vector<std::string> c = t.candidates(title, 12, 0, true);
  uint64_t tkey = fnv1a64(title_key_form(title, true));
  if (have_syn_) {
    if (syn_title_ == tkey) {
      std::vector<std::string> k;
      for (auto& s : c)
        if (std::find(syn_.begin(), syn_.end(), fnv1a64(title_key_form(s, true))) == syn_.end())
          k.push_back(s);
      c.swap(k);
    }
    have_syn_ = false;
    syn_.clear();
  }
  std::string tk = title_key_form(title, true);
  size_t best = SIZE_MAX, bl = 0;
  for (size_t i = 0; i < c.size(); ++i)
    if (title_key_form(c[i], true).find(tk) != std::string::npos && c[i].size() > bl) {
      bl = c[i].size();
      best = i;
    }
  if (best != SIZE_MAX) c.erase(c.begin() + (long)best);
  block_.clear();
  for (auto& s : c) {
    if (block_.size() + 1 + s.size() > 64) break;
    block_.push_back('\n');
    block_ += s;
  }
  ready_ = !block_.empty();
}

}  // namespace pages
