// idexclude.cpp -- the exclusion model over the identifiers (SPEC 3 "The
// exclusion model over the identifiers"): follows the part-A row format,
// keeps the used page ids (Fenwick tree) and the used full-form revision ids
// (base-100 tree of free counts with a bitmap at the leaves), and turns
// "how many still-free ids lie behind each next byte" into a per-bit
// log-odds delta and, where only one bit value has free weight, a hard
// probability.
//
// Decisions where the SPEC is silent:
//  * The 64 rows that arm the model are marked as used when it arms (the
//    SPEC only says "from then on each row marks"; leaving them free would
//    only make the first predictions worse).
//  * Page ids are bounded by 2^20 - 1 (SPEC: 326,490, a corpus constant);
//    revision ids written in full lie in 17,000,000..99,999,999 (the range
//    the coder form uses for the four-byte form).
//  * The field-end weight is split 1/101 to '+' and 100/101 to the hundred
//    base-100 first bytes in proportion to the free (resp. total) counts of
//    the first level of the revision tree.
//  * The quarter weight for ids below the previous one applies to the free
//    weight only (it is a prior on ascending ids, not a change of the
//    baseline).
#include <cmath>
#include <vector>

#include "internal.h"

namespace pages {
using namespace detail;

namespace {
constexpr int64_t kMaxP = (1 << 20) - 1;  // table size (page ids)

int64_t clamp_count(int64_t a, int64_t b, int64_t lo, int64_t hi) {
  a = std::max(a, lo);
  b = std::min(b, hi);
  return b >= a ? b - a + 1 : 0;
}
}  // namespace

struct IdExclude::Impl {
  // Valid ranges; from H1 when a MetaUnit is given (it carries the largest
  // page id and the range of four-byte revision ids), else the format limits.
  int64_t maxp = kMaxP, kRevLo = 17000000, kRevHi = 99999999;
  // row parser
  enum St { kStart, kDiff, kAfterBinPid, kRev, kRes, kTail, kBad } st = kStart;
  bool bin_pid_mode = false;
  bool bin_pid_init = false;
  bool bin_pid_armed = false;  // true once rb decimal lines have finished
  size_t bin_pid_rb = 0, bin_pid_n = 0, bin_pid_lines = 0;
  size_t bin_pid_skip = 0;
  bool neg = false;
  int nd = 0;
  int64_t val = 0;
  int rk = 0;
  int64_t rprefix = 0;
  bool row_full = false;
  int64_t row_id = 0, row_rev = 0;
  int good_run = 0;
  int ascending_run = 0;
  int64_t prev_id = 0;  // page id of the previous row (also unarmed)
  int64_t warm_id[64], warm_rev[64];  // rows before arming
  int nwarm = 0;
  bool armed = false;
  // Tables in one allocation: Fenwick tree over page ids 1..kMaxP, free
  // counts of the base-100 revision tree (levels 1..3), bitmap of used
  // revision ids (1 = used).
  std::unique_ptr<uint32_t[]> tab;
  uint32_t *fen = nullptr, *l1 = nullptr, *l2 = nullptr, *l3 = nullptr, *l4 = nullptr;
  // byte weights for the next byte
  bool have = false;
  double F[512], T[512];

  int64_t fsum(int64_t i) const {  // free among 1..i
    int64_t s = 0;
    for (i = std::min(i, kMaxP); i > 0; i -= i & -i) s += fen[i];
    return s;
  }
  int64_t free_range(int64_t a, int64_t b) const {
    a = std::max<int64_t>(a, 1);
    b = std::min(b, maxp);
    return b >= a ? fsum(b) - fsum(a - 1) : 0;
  }
  void build() {
    const size_t n0 = kMaxP + 1, n1 = 100, n2 = 10000, n3 = 1000000, n4 = 100000000 / 32 + 1;
    tab.reset(new uint32_t[n0 + n1 + n2 + n3 + n4]());
    fen = tab.get();
    l1 = fen + n0;
    l2 = l1 + n1;
    l3 = l2 + n2;
    l4 = l3 + n3;
    for (int64_t i = 1; i <= kMaxP; ++i) {
      fen[i] += 1;
      int64_t j = i + (i & -i);
      if (j <= kMaxP) fen[j] += fen[i];
    }
    for (int64_t k = 0; k < 1000000; ++k) {
      uint32_t c = (uint32_t)clamp_count(k * 100, k * 100 + 99, kRevLo, kRevHi);
      l3[k] = c;
      l2[k / 100] += c;
      l1[k / 10000] += c;
    }
  }
  void release() { tab.reset(); }
  void use_id(int64_t id) {
    if (id < 1 || id > maxp) return;
    if (free_range(id, id) == 0) return;
    for (int64_t i = id; i <= kMaxP; i += i & -i) fen[i] -= 1;
  }
  void use_rev(int64_t r) {
    if (r < kRevLo || r > kRevHi) return;
    uint32_t& w = l4[(size_t)r / 32];
    uint32_t bit = 1u << (r % 32);
    if (w & bit) return;
    w |= bit;
    l3[r / 100]--;
    l2[r / 10000]--;
    l1[r / 1000000]--;
  }
  void row_end(bool good) {
    if (!good) {
      good_run = 0;
      nwarm = 0;
      if (armed) { armed = false; release(); }
      return;
    }
    ascending_run = row_id > prev_id ? ascending_run + 1 : 0;
    prev_id = row_id;
    if (armed) {
      if (!bin_pid_armed) use_id(row_id);
      if (row_full) use_rev(row_rev);
      return;
    }
    warm_id[nwarm] = row_id;
    warm_rev[nwarm++] = row_full ? row_rev : -1;
    if (++good_run >= 64) {
      armed = true;
      build();
      for (int w = 0; w < nwarm; ++w) {
        if (!bin_pid_armed) use_id(warm_id[w]);
        if (warm_rev[w] >= 0) use_rev(warm_rev[w]);
      }
      nwarm = 0;
    }
  }
  // Weights of the ids prev+s*[a,b] (diff magnitudes a..b).
  void add_range(int sgn, int64_t a, int64_t b, double& f, double& t) const {
    int64_t lo = sgn > 0 ? prev_id + a : prev_id - b;
    int64_t hi = sgn > 0 ? prev_id + b : prev_id - a;
    double fr = (double)free_range(lo, hi);
    if (sgn < 0 && ascending_run >= 1024) fr *= 0.25;
    f += fr;
    t += (double)clamp_count(lo, hi, 1, maxp);
  }
  // Weight of all diffs that continue the digit string with value v and n
  // digits (v itself included), sign sgn.
  void add_prefix(int sgn, int64_t v, int n, double& f, double& t) const {
    int64_t p = 1;
    for (int k = n; k <= 6; ++k, p *= 10) add_range(sgn, v * p, v * p + p - 1, f, t);
  }
  void end_weights(double fe, double te) {
    // '+' gets 1/101, the hundred first pairs the rest by level-1 counts.
    F['+'] += fe / 101;
    T['+'] += te / 101;
    double sf = 0, stt = 0;
    for (int q = 0; q < 100; ++q) { sf += l1[q]; stt += (double)clamp_count(q * 1000000LL, q * 1000000LL + 999999, kRevLo, kRevHi); }
    for (int q = 0; q < 100; ++q) {
      double tq = (double)clamp_count(q * 1000000LL, q * 1000000LL + 999999, kRevLo, kRevHi);
      if (sf > 0) F[0x80 + q] += fe * 100 / 101 * l1[q] / sf;
      if (stt > 0) T[0x80 + q] += te * 100 / 101 * tq / stt;
    }
  }
  void weights() {
    have = false;
    if (!armed) return;
    if (bin_pid_armed && bin_pid_skip > 0) return;
    for (int i = 0; i < 512; ++i) F[i] = T[i] = 0;
    if (st == kAfterBinPid) {
      end_weights(1.0, 1.0);
    } else if (st == kStart || st == kDiff) {
      if (st == kStart) {
        double f = 0, t = 0;
        add_prefix(-1, 0, 0, f, t);  // all negative diffs (v=0 prefix ok)
        F['-'] = f; T['-'] = t;
        f = t = 0; add_range(1, 0, 0, f, t); F['0'] = f; T['0'] = t;
        for (int dgt = 1; dgt <= 9; ++dgt) {
          f = t = 0; add_prefix(1, dgt, 1, f, t); F['0' + dgt] = f; T['0' + dgt] = t;
        }
      } else {
        int sgn = neg ? -1 : 1;
        if (nd == 0) {  // after '-'
          for (int dgt = 1; dgt <= 9; ++dgt) {
            double f = 0, t = 0; add_prefix(-1, dgt, 1, f, t); F['0' + dgt] = f; T['0' + dgt] = t;
          }
        } else {
          if (val != 0 && nd < 6)
            for (int dgt = 0; dgt <= 9; ++dgt) {
              double f = 0, t = 0; add_prefix(sgn, val * 10 + dgt, nd + 1, f, t);
              F['0' + dgt] = f; T['0' + dgt] = t;
            }
          double f = 0, t = 0;
          add_range(sgn, val, val, f, t);
          end_weights(f, t);
        }
      }
    } else if (st == kRev) {
      for (int q = 0; q < 100; ++q) {
        int64_t node = rprefix * 100 + q;
        double fr = 0, tt = 0;
        int64_t span = 1;
        for (int k = rk + 1; k < 4; ++k) span *= 100;
        int64_t a = node * span, b = a + span - 1;
        tt = (double)clamp_count(a, b, kRevLo, kRevHi);
        if (rk == 0) fr = l1[node];
        else if (rk == 1) fr = l2[node];
        else if (rk == 2) fr = l3[node];
        else fr = (node >= kRevLo && node <= kRevHi && !(l4[(size_t)node / 32] >> (node % 32) & 1)) ? 1 : 0;
        F[0x80 + q] = fr;
        T[0x80 + q] = tt;
      }
    } else {
      return;
    }
    for (int b = 0; b < 256; ++b) { F[256 + b] = F[b]; T[256 + b] = T[b]; }
    for (int x = 255; x >= 1; --x) { F[x] = F[2 * x] + F[2 * x + 1]; T[x] = T[2 * x] + T[2 * x + 1]; }
    have = T[1] > 0;
  }
  void observe(uint8_t c) {
    St rst = bin_pid_armed ? kAfterBinPid : kStart;
    switch (st) {
      case kStart:
        neg = false; nd = 0; val = 0; rk = 0; rprefix = 0; row_full = false;
        if (c == '-') { neg = true; st = kDiff; }
        else if (is_digit(c)) { nd = 1; val = c - '0'; st = kDiff; }
        else st = c == '\n' ? rst : kBad;
        if (c == '\n') row_end(false);
        break;
      case kAfterBinPid:
        neg = false; nd = 0; val = 0; rk = 0; rprefix = 0; row_full = false;
        if (c == '+') { st = kRes; nd = 0; }
        else if (is_b100(c)) { st = kRev; rk = 1; rprefix = c - 0x80; row_full = true; }
        else {
          st = c == '\n' ? rst : kBad;
          if (c == '\n') row_end(false);
        }
        break;
      case kDiff:
        if (is_digit(c) && nd < 6 && !(nd == 0 && c == '0') && !(nd >= 1 && val == 0)) {
          val = val * 10 + (c - '0'); ++nd;
        } else if (nd >= 1 && (c == '+' || is_b100(c))) {
          row_id = prev_id + (neg ? -val : val);
          if (row_id < 1 || row_id > maxp) { st = kBad; break; }
          if (c == '+') { st = kRes; nd = 0; }
          else { st = kRev; rk = 1; rprefix = c - 0x80; row_full = true; }
        } else {
          st = c == '\n' ? rst : kBad;
          if (c == '\n') row_end(false);
        }
        break;
      case kRev:
        if (is_b100(c)) {
          rprefix = rprefix * 100 + (c - 0x80);
          if (++rk == 4) {
            row_rev = rprefix;
            st = (row_rev >= kRevLo && row_rev <= kRevHi) ? kTail : kBad;
            nd = -1;  // tail: expect tab or LF
          }
        } else {
          st = c == '\n' ? rst : kBad;
          if (c == '\n') row_end(false);
        }
        break;
      case kRes:  // [-]digits, then tab or LF
        if (c == '-' && nd == 0) { nd = -2; }
        else if (is_digit(c)) { nd = nd == -2 ? 1 : nd + 1; }
        else if ((c == '\t' || c == '\n') && nd >= 1) {
          if (c == '\n') { st = rst; row_end(true); }
          else st = kTail;
        } else {
          st = c == '\n' ? rst : kBad;
          if (c == '\n') row_end(false);
        }
        break;
      case kTail:
        if (c == '\n') { st = rst; row_end(true); }
        else if (nd == -1 && c != '\t') st = kBad;
        else nd = 0;
        break;
      case kBad:
        if (c == '\n') { st = rst; row_end(false); }
        break;
    }
    weights();
  }
};

IdExclude::IdExclude() : d_(new Impl) {}
IdExclude::~IdExclude() = default;
void IdExclude::observe(uint8_t c, const MetaUnit* mu) {
  bool just_init = false;
  if (mu && mu->in_part_a() && !d_->bin_pid_init && mu->head().valid) {
    d_->bin_pid_init = true;
    just_init = true;
    const Head& h = mu->head();
    d_->maxp = (int64_t)std::min<uint64_t>(std::max<uint64_t>(h.max_page_id, 1), kMaxP);
    if (h.rev_lo) { d_->kRevLo = (int64_t)h.rev_lo; d_->kRevHi = (int64_t)h.rev_hi; }
    if ((h.flags & kFlagReorder) && h.redirect_block < h.n &&
        h.max_page_id >= 1 && h.max_page_id <= kMaxP) {
      d_->bin_pid_mode = true;
      d_->bin_pid_rb = h.redirect_block;
      d_->bin_pid_n = h.n;
      d_->bin_pid_lines = 0;
      if (h.redirect_block == 0) {
        d_->bin_pid_armed = true;
        d_->bin_pid_skip = 3 * h.n;
        d_->st = Impl::kAfterBinPid;
        d_->have = false;
        return;
      }
    }
  }
  if (d_->bin_pid_armed && d_->bin_pid_skip > 0) {
    --d_->bin_pid_skip;
    d_->have = false;
    if (d_->bin_pid_skip == 0) {
      d_->st = Impl::kAfterBinPid;
      d_->weights();
    }
    return;
  }
  d_->observe(c);
  if (!just_init && d_->bin_pid_mode && !d_->bin_pid_armed && c == '\n' && mu && mu->in_part_a()) {
    if (++d_->bin_pid_lines == d_->bin_pid_rb) {
      d_->bin_pid_armed = true;
      d_->bin_pid_skip = 3 * (d_->bin_pid_n - d_->bin_pid_rb);
      d_->st = Impl::kAfterBinPid;
      d_->have = false;
    }
  }
  if (mu && mu->active() && !mu->in_part_a() && (d_->armed || d_->bin_pid_mode)) {
    d_->armed = false;
    d_->bin_pid_mode = false;
    d_->bin_pid_armed = false;
    d_->bin_pid_skip = 0;
    d_->good_run = 0;
    d_->have = false;
    d_->release();
  }
}
bool IdExclude::armed() const { return d_->armed; }

bool IdExclude::bit_weights(int ctx, double w[4]) const {
  const Impl& d = *d_;
  if (!d.have || ctx < 1 || ctx > 255) return false;
  w[0] = d.F[2 * ctx]; w[1] = d.F[2 * ctx + 1]; w[2] = d.T[2 * ctx]; w[3] = d.T[2 * ctx + 1];
  return w[2] + w[3] > 0;
}

void IdExclude::bit_info(int ctx, float* delta, int* forced) const {
  *delta = 0;
  *forced = -1;
  const Impl& d = *d_;
  if (!d.have || ctx < 1 || ctx > 255) return;
  double f0 = d.F[2 * ctx], f1 = d.F[2 * ctx + 1], t0 = d.T[2 * ctx], t1 = d.T[2 * ctx + 1];
  if (t0 + t1 <= 0) return;
  if (f0 + f1 > 0) {
    if (f0 == 0) { *forced = 1; return; }
    if (f1 == 0) { *forced = 0; return; }
  }
  const double e = 1e-3;
  double v = std::log((f1 + e) / (f0 + e)) - std::log((t1 + e) / (t0 + e));
  if (v > 12) v = 12;
  if (v < -12) v = -12;
  *delta = (float)v;
}

}  // namespace pages
