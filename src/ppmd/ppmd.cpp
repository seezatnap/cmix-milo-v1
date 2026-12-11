// ppmd.cpp - PPMd-variant byte model (SPEC chapter 9), HOT path: locate and
// update per byte, next-byte distribution, bit outputs.  Start-up, tables,
// warm-up material and set-up live in ppmd_cold.cpp (compile that one -Os).
//
// Lineage: Shkarin PPMd var.I / Shelwien mod_ppmd as described by the spec.
// Written from the spec and from first principles; every place where the spec
// was silent or where this code deliberately differs carries a "DECISION"
// comment.
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include <cstring>
#ifdef PPMD_CHECK
#include <cstdio>
#include <cstdlib>
#endif

#include "ppmd_core.h"

namespace ppmd {
using namespace detail;

namespace {
void see_renorm(See* s) {
  uint32_t mean = s->summ >> s->shift;
  int target = 7 - (mean > 40) - (mean > 280) - (mean > 1020);
  if (target < s->shift) {
    s->summ >>= 1;
    s->shift--;
  } else if (target > s->shift) {
    uint32_t d = (uint32_t)s->summ << 1;
    s->summ = (uint16_t)(d > 65535u ? 65535u : d);
    s->shift++;
  }
  s->count = (uint8_t)(5u << s->shift);
}

// Deterministic natural logarithm of a positive 32-bit integer (double, fixed
// operation order, no libm).  ln v = e ln2 + 2 atanh((m-1)/(m+1)).
double ln_u32(uint32_t v) {
  int e = 31 - __builtin_clz(v);
  double m = (double)v;
  double scale = 1.0;  // scale to [1,2): exact power-of-two division
  for (int i = 0; i < e; i++) scale *= 0.5;
  m *= scale;
  if (m > 1.4142135623730951) {
    m *= 0.5;
    e++;
  }
  double z = (m - 1.0) / (m + 1.0), z2 = z * z;
  double s = 1.0 / 15.0;
  s = s * z2 + 1.0 / 13.0;
  s = s * z2 + 1.0 / 11.0;
  s = s * z2 + 1.0 / 9.0;
  s = s * z2 + 1.0 / 7.0;
  s = s * z2 + 1.0 / 5.0;
  s = s * z2 + 1.0 / 3.0;
  s = s * z2 + 1.0;
  return (double)e * 0.69314718055994530942 + 2.0 * z * s;
}
}  // namespace

// =================================================================== paged access
// Out of line: only the paged backing pays for the call.
uint8_t* Mem::paged_ur(uint32_t u) const {
  uint32_t r = u - lim, pg = r / kUnitsPerPage;
  return pool->rd(text_pages + pg) + (size_t)(r - pg * kUnitsPerPage) * 12u;
}
uint8_t* Mem::paged_uw(uint32_t u) const {
  uint32_t r = u - lim, pg = r / kUnitsPerPage;
  return pool->wr(text_pages + pg) + (size_t)(r - pg * kUnitsPerPage) * 12u;
}
uint8_t Mem::paged_tr(uint32_t i) const { return pool->rd_text_byte(i); }
void Mem::paged_tw(uint32_t i, uint8_t v) const { pool->wr(i >> kPageShift)[i & (kPageBytes - 1)] = v; }
const uint8_t* Mem::paged_peek(uint32_t u) const {
  uint32_t r = u - lim, pg = r / kUnitsPerPage;
  const uint8_t* f = pool->peek(text_pages + pg);
  return f ? f + (size_t)(r - pg * kUnitsPerPage) * 12u : nullptr;
}

// =================================================================== core
bool CoreBase::update(int c) {
  prefetch_next_chain(c);
  return locate_and_update(c);
}

// ------------------------------------------------------------ distribution
// One walk down the escape chain with exclusion; masses as in the spec
// ("conversion to masses": running factor 0xFFFFFF00, symbol mass =
// factor * f / total + 1, escape -> new factor), with these equivalent but
// faster mechanics (DECISIONS):
//  - per level one division R = floor(factor * 2^32 / total) and mass =
//    (f * R) >> 32 instead of one 64-bit division per symbol (differs by at
//    most one unit in 2^32; keeps the headroom: sum <= 0xFFFFFF00 + 256);
//  - no mask array and no queue: "masked" == (scratch mass != 0); per level
//    one branch-free pass over the states stores f provisionally and lists
//    the new symbols, then the short list is scaled;
//  - the root (always 256 symbols, escape 1) is a vector loop over a
//    per-symbol mirror of its frequencies; its unmasked total is the root
//    sum minus the root frequencies of the symbols already assigned;
//  - phase 1 walks only the context records and prefetches all statistics
//    arrays, so their misses overlap.
// The tree, the vocabulary exclusion and the float copy follow in
// Model::refresh_outputs().
#ifdef PPMD_CHECK
// Debug only (never in the shipping build): structural invariants of the
// current chain (no duplicate symbol, inclusion in the suffix, order = suffix
// order + 1, root mirror exact).
void CoreBase::check_chain() {
  static long nbytes = 0, dup = 0, incl = 0, ordbad = 0;
  nbytes++;
  uint32_t ctx = max_ctx_;
  while (ctx) {
    Ctx C = ldc(ctx);
    uint8_t seen[256] = {0};
    const uint8_t* p = C.ns ? mem_.ur(C.stats) : mem_.ur(ctx) + 2;
    uint8_t syms[256];
    int n = C.ns + 1;
    for (int i = 0; i < n; i++) syms[i] = p[6 * i];
    for (int i = 0; i < n; i++) { if (seen[syms[i]]++) dup++; }
    if (C.suffix) {
      Ctx S = ldc(C.suffix);
      if (order_of(S.flags) + 1 != order_of(C.flags)) ordbad++;
      const uint8_t* q = S.ns ? mem_.ur(S.stats) : mem_.ur(C.suffix) + 2;
      uint8_t in[256] = {0};
      for (int i = 0; i <= S.ns; i++) in[q[6 * i]] = 1;
      for (int i = 0; i < n; i++) if (!in[syms[i]]) incl++;
    }
    ctx = C.suffix;
  }
  {
    const uint8_t* rp = mem_.ur(root_stats_);
    for (int i = 0; i < 256; i++)
      if (rootf_[rp[6 * i]] != rp[6 * i + 1]) { fprintf(stderr, "rootf mismatch sym %d\n", rp[6*i]); exit(4); }
  }
  if (dup || incl || ordbad || (nbytes & ((1 << 20) - 1)) == 0)
    fprintf(stderr, "check @%ld dup %ld incl %ld ordbad %ld\n", nbytes, dup, incl, ordbad);
  if (dup || incl || ordbad) exit(3);
}
#endif

void CoreBase::build(uint32_t* leaf) {
#ifdef PPMD_CHECK
  check_chain();
#endif
  // Phase 1: walk the suffix chain over the context records only (skip
  // rule, SEE escape estimates) and prefetch every statistics array, so
  // their cache misses overlap instead of serialising.
  struct Lvl {
    uint32_t ctx;
    Ctx C;
    uint32_t esc;
  };
  Lvl lv[kMaxCollect];
  int nl = 0;
  uint32_t ctx = max_ctx_;
  Ctx C = ldc(ctx);
  lv[nl++] = Lvl{ctx, C, 0};
  int nch = 0;
  chain_[nch++] = ChainRef{ctx, C.ns ? C.stats : 0, C.ns};
  if (ctx != root_) {
    int num_masked = C.ns;
    uint32_t bsuf_ns = 0;
    if (C.ns) mem_.prefetch(C.stats, (C.ns + 1u) * 6u);
    else bsuf_ns = ldc(C.suffix).ns;
    lv[0].esc = bsuf_ns;  // top binary: suffix NumStats for the BinSumm cell
    for (;;) {
      ctx = C.suffix;
      if (!ctx || nl == kMaxCollect) break;  // (not reached: root ends it)
      C = ldc(ctx);
      if (ctx != root_ && nch < kMaxCollect) chain_[nch++] = ChainRef{ctx, C.ns ? C.stats : 0, C.ns};
      if (C.ns == num_masked) continue;
      if (ctx == root_) {
        lv[nl++] = Lvl{ctx, C, 1};
        break;
      }
      uint32_t esc = 1;
      if (C.ns != 255) esc = (uint32_t)(see_mean(*see_ref(C, num_masked)) + 1);
      if (C.ns) mem_.prefetch(C.stats, (C.ns + 1u) * 6u);
      lv[nl++] = Lvl{ctx, C, esc};
      num_masked = C.ns;
    }
  }
  chain_n_ = nch;
  // Phase 2: masses.  Symbols of the levels above the root go to the
  // scratch mass_ (zero == not yet assigned == not masked) and to the list
  // asg; the root level is computed for all 256 symbols straight into
  // leaf[] (vector loop; its unmasked sum = root total - root frequencies
  // of the masked symbols); the assigned symbols are patched over it.  No
  // vector load reads freshly scattered stores; no memset.
  uint32_t* mass = mass_;
  uint8_t asg[256];
  int na = 0;
  uint32_t masked_root = 0;
  uint64_t factor = 0xFFFFFF00u;
  int li = 0;
  if (lv[0].ctx != root_) {
    const Ctx& T0 = lv[0].C;
    if (T0.ns == 0) {
      uint32_t sym = T0.sf & 0xFF, freq = T0.sf >> 8;
      uint32_t b = bin_cell_ref(freq, lv[0].esc, T0.flags);
      mass[sym] = (uint32_t)((factor * (2 * b)) >> 15) + 1;
      factor = (factor * (32768 - 2 * b)) >> 15;
      asg[na++] = (uint8_t)sym;
      masked_root += rootf_[sym];
    } else {
      const uint8_t* p = mem_.ur(T0.stats);
      const int n = T0.ns + 1;
      uint32_t sum = 0;
      for (int i = 0; i < n; i++) sum += p[6 * i + 1];
      uint32_t total = T0.sf > sum ? T0.sf : sum + 1;
      const uint64_t R = (factor << 32) / total;
      for (int i = 0; i < n; i++) {
        uint32_t sy = p[6 * i];
        mass[sy] = (uint32_t)((p[6 * i + 1] * R) >> 32) + 1;
        asg[i] = (uint8_t)sy;
        masked_root += rootf_[sy];
      }
      na = n;
      factor = ((uint64_t)(total - sum) * R) >> 32;
    }
    for (li = 1; li < nl && lv[li].ctx != root_; li++) {
      const Ctx& Cl = lv[li].C;
      const uint32_t esc = lv[li].esc;
      const uint8_t* p = Cl.ns ? mem_.ur(Cl.stats) : mem_.ur(lv[li].ctx) + 2;
      const int n = Cl.ns + 1;
      uint32_t sum = 0;
      const int na0 = na;
      for (int i = 0; i < n; i++) {  // branch-free (masked pattern is random)
        uint32_t sy = p[6 * i], m = mass[sy], f = p[6 * i + 1];
        mass[sy] = m ? m : f;  // provisional (f >= 1, so nonzero = masked from now on)
        asg[na] = (uint8_t)sy;
        na += m == 0;
        sum += m ? 0u : f;
      }
      const uint64_t R = (factor << 32) / (esc + sum);
      for (int k = na0; k < na; k++) {
        uint32_t sy = asg[k];
        masked_root += rootf_[sy];
        mass[sy] = (uint32_t)((mass[sy] * R) >> 32) + 1;
      }
      factor = ((uint64_t)esc * R) >> 32;
    }
  }
  if (li < nl && lv[li].ctx == root_ && na < 256) {
    const uint64_t total = (uint64_t)rootsum_ - masked_root + 1;  // escape 1
    const uint64_t R = (factor << 32) / total;
    // (f * R) >> 32 split into exact 32-bit halves: R < 2^56, f <= 255.
    const uint32_t rh = (uint32_t)(R >> 32), rl = (uint32_t)R;
    for (int k = 0; k < 256; k++) {
      uint32_t f = rootf_[k];
      leaf[k] = f * rh + (uint32_t)(((uint64_t)f * rl) >> 32) + 1;
    }
  } else {
    for (int k = 0; k < 256; k++) leaf[k] = 1;  // (only if all 256 assigned)
  }
  for (int i = 0; i < na; i++) {
    uint32_t sy = asg[i];
    leaf[sy] = mass[sy];
    mass[sy] = 0;
  }
}

void CoreBase::prefetch_next_chain(int c) {
  for (int i = 0; i < chain_n_; i++) {
    const ChainRef& r = chain_[i];
    uint32_t succ = 0;
    if (r.ns == 0) {
      const uint8_t* p = mem_.peek(r.ctx);
      if (p && p[2] == c) succ = rd32(p + 4);
    } else if (r.ns < 48) {
      const uint8_t* p = mem_.peek(r.stats);
      if (!p) continue;
      for (int k = 0; k <= r.ns; k++)
        if (p[6 * k] == c) {
          succ = rd32(p + 6 * k + 2);
          break;
        }
    } else {
      break;
    }
    if (succ >= lim_) mem_.prefetch(succ, 12);
  }
}

void CoreBase::insert_node(uint32_t u, int indx) {
  wr32(mem_.uw(u), free_head_[indx]);
  free_head_[indx] = u;
}

uint32_t CoreBase::remove_node(int indx) {
  uint32_t u = free_head_[indx];
  free_head_[indx] = rd32(mem_.ur(u));
  return u;
}

void CoreBase::insert_units(uint32_t u, uint32_t nu) {
  while (nu) {
    uint32_t k = nu > 128 ? 128 : nu;
    int i = detail::T.u2i[k - 1];
    if (detail::T.i2u[i] > k) i--;
    insert_node(u, i);
    u += detail::T.i2u[i];
    nu -= detail::T.i2u[i];
  }
}

uint32_t CoreBase::alloc_units_rare(int indx) {
  // DECISION: the spec stops here (E557); splitting a larger free block first
  // is a cheap, deterministic way to use the area fully.
  for (int i = indx + 1; i < kNumIndexes; i++)
    if (free_head_[i]) {
      uint32_t u = remove_node(i);
      split_block(u, i, indx);
      return u;
    }
  return 0;  // area full
}

uint32_t CoreBase::alloc_units(int indx) {
  if (free_head_[indx]) return remove_node(indx);
  uint32_t k = detail::T.i2u[indx];
  uint32_t off = lo_ % kUnitsPerPage;
  if (off + k > kUnitsPerPage) {
    uint32_t rem = kUnitsPerPage - off;
    if (lo_ + rem <= hi_) {
      insert_units(abs_unit(lo_), rem);
      lo_ += rem;
    }
  }
  if (lo_ + k <= hi_) {
    uint32_t u = abs_unit(lo_);
    lo_ += k;
    return u;
  }
  return alloc_units_rare(indx);
}

uint32_t CoreBase::alloc_context() {
  if (hi_ != lo_) return abs_unit(--hi_);
  if (free_head_[0]) return remove_node(0);
  return alloc_units_rare(0);
}

void CoreBase::copy_units(uint32_t dst, uint32_t src, uint32_t nu) {
  uint8_t buf[128 * 12];  // bounce buffer: src and dst may share a frame slot
  std::memcpy(buf, mem_.ur(src), nu * 12);
  std::memcpy(mem_.uw(dst), buf, nu * 12);
}

uint32_t CoreBase::expand_units(uint32_t u, uint32_t old_nu) {
  int i0 = detail::T.u2i[old_nu - 1], i1 = detail::T.u2i[old_nu];
  if (i0 == i1) return u;
  uint32_t nu = alloc_units(i1);
  if (!nu) return 0;
  copy_units(nu, u, old_nu);
  insert_node(u, i0);
  return nu;
}

uint32_t CoreBase::shrink_units(uint32_t u, uint32_t old_nu, uint32_t new_nu) {
  int i0 = detail::T.u2i[old_nu - 1], i1 = detail::T.u2i[new_nu - 1];
  if (i0 == i1) return u;
  if (free_head_[i1]) {
    uint32_t nu = remove_node(i1);
    copy_units(nu, u, new_nu);
    insert_node(u, i0);
    return nu;
  }
  split_block(u, i0, i1);
  return u;
}

CoreBase::Ref CoreBase::rescale(uint32_t ctx, int fsidx) {
  Ctx C = ldc(ctx);
  int n = C.ns + 1;
  uint8_t buf[256 * 6];
  std::memcpy(buf, mem_.ur(C.stats), (size_t)n * 6);
  if (fsidx) {
    uint8_t tmp[6];
    std::memcpy(tmp, buf + 6 * fsidx, 6);
    std::memmove(buf + 6, buf, (size_t)6 * fsidx);
    std::memcpy(buf, tmp, 6);
  }
  // OrderFall != 0  <=>  the context is below the current limit.
  const int of = order_of(C.flags) < L_ ? 1 : 0;
  const int old_sum = C.sf;
  const int old_front = buf[1];
  int esc = old_sum;
  uint8_t flags = (uint8_t)(C.flags & (0x14 | kOrderMask));
  int sum = 0;
  for (int i = 0; i < n; i++) {
    int f = buf[6 * i + 1];
    esc -= f;
    int nf = (f + of) >> 1;
    buf[6 * i + 1] = (uint8_t)nf;
    sum += nf;
    int j = i;
    while (j > 0 && buf[6 * (j - 1) + 1] < nf) j--;
    if (j < i) {
      uint8_t tmp[6];
      std::memcpy(tmp, buf + 6 * i, 6);
      std::memmove(buf + 6 * (j + 1), buf + 6 * j, (size_t)6 * (i - j));
      std::memcpy(buf + 6 * j, tmp, 6);
    }
  }
  for (int i = 1; i < n; i++)
    if (buf[6 * i + 1] && buf[6 * i] >= 0x40) flags |= 0x08;
  int nz = n;
  while (nz > 1 && buf[6 * (nz - 1) + 1] == 0) nz--;
  esc += n - nz;
  if (esc < 1) esc = 1;  // DECISION: guard; keeps every escape mass >= 1
  if (nz == 1) {
    int f = buf[1];
    int nf = (2 * f + esc - 1) / esc;
    nf = imin(imax(nf, 1), 41);
    free_units(C.stats, (C.ns + 2) / 2);
    Ctx B{0, (uint8_t)(flags & (0x18 | kOrderMask)), (uint16_t)(buf[0] | (nf << 8)),
          rd32(buf + 2), C.suffix};
    stc(ctx, B);
    return Ref{ctx, -1};
  }
  uint32_t st = shrink_units(C.stats, (C.ns + 2) / 2, (nz + 1) / 2);
  int sf = sum + ((esc + 1) >> 1);
  // Rescale bonus for the front state, adopted from cmix-neif-2.0 src/models/ppmd.cpp
  // (rescale, lines 678-684; Dmitry Shkarin ppmd / Eugene Shelwien mod_ppmd_v2, GPL-3):
  //   a = (sf -= EscFreq) - f0;
  //   a = CLAMP(uint((f0 * SummFreq - sf * Stats[0].Freq + a - 1) / a), 2U, MAX_FREQ/2U - 18U);
  int bonus = 2;
  if (of || !(C.flags & 0x04)) {
    const int old_sym_sum = old_sum - esc;
    const int a = old_sym_sum - old_front;
    if (a > 0) {
      const uint32_t q = uint32_t((old_front * sf - old_sym_sum * buf[1] + a - 1) / a);
      bonus = q < 2u ? 2 : (q > 44u ? 44 : int(q));
    }
  }
  buf[1] = (uint8_t)(buf[1] + bonus);
  sf += bonus;
  std::memcpy(mem_.uw(st), buf, (size_t)nz * 6);
  if (st == root_stats_)
    for (int k = 0; k < nz; k++) set_rootf(buf[6 * k], buf[6 * k + 1]);
  Ctx N{(uint8_t)(nz - 1), (uint8_t)(flags | 0x04), (uint16_t)sf, st, C.suffix};
  stc(ctx, N);
  return Ref{st, 0};
}

bool CoreBase::locate_and_update(int c) {
  new_epoch();
  const uint32_t ep = epoch_;
  uint32_t ctx = max_ctx_;
  Ctx C = ldc(ctx);
  int steps = 0, num_masked;
  if (C.ns == 0) {
    uint32_t sym = C.sf & 0xFF, freq = C.sf >> 8;
    uint16_t& bs = bin_cell_ref(freq, ldc(C.suffix).ns, C.flags);
    uint32_t v = bs;
    bsumm_ = v;
    v -= (v + 64) >> 7;
    if ((int)sym == c) {
      bs = (uint16_t)(v + 128);
      if (freq < 196) mem_.uw(ctx)[3] = (uint8_t)++freq;
      run_length_++;
      prev_success_ = 1;
      return after_find(c, ctx, Ref{ctx, -1}, freq, C.stats, 0);
    }
    bs = (uint16_t)v;
    mask_[sym] = ep;
    num_masked = 0;
    prev_success_ = 0;
  } else {
    prev_success_ = 0;
    const uint8_t* p = mem_.ur(C.stats);
    int n = C.ns + 1, i = 0;
    while (i < n && p[6 * i] != c) i++;
    if (i < n) {
      uint8_t* w = mem_.uw(C.stats);
      uint32_t f = w[6 * i + 1] + 4u;
      w[6 * i + 1] = (uint8_t)f;
      if (C.stats == root_stats_) set_rootf(c, f);
      if (i > 0 && f > w[6 * (i - 1) + 1]) {
        swap6(w + 6 * i, w + 6 * (i - 1));
        i--;
      }
      uint32_t succ = rd32(w + 6 * i + 2);
      wr16(mem_.uw(ctx) + 2, (uint16_t)(C.sf + 4));
      Ref fs{C.stats, i};
      if (f > kMaxFreq) {
        fs = rescale(ctx, i);
        f = get_freq(fs);
      }
      return after_find(c, ctx, fs, f, succ, 0);
    }
    for (i = 0; i < n; i++) mask_[p[6 * i]] = ep;
    num_masked = C.ns;
  }
  for (;;) {
    ctx = C.suffix;
    steps++;
    if (!ctx) return false;  // unreachable: the root holds all 256 symbols
    C = ldc(ctx);
    if (C.ns == num_masked) continue;
    See* see = nullptr;
    uint32_t esc = 1;
    if (C.ns != 255) {
      see = see_ref(C, num_masked);
      esc = see_mean(*see) + 1;
    }
    const uint8_t* p = C.ns ? mem_.ur(C.stats) : mem_.ur(ctx) + 2;
    int n = C.ns + 1, hit = -1;
    uint32_t sum = 0;
    for (int i = 0; i < n; i++) {
      uint32_t s = p[6 * i];
      if (mask_[s] != ep) {
        if ((int)s == c) {
          hit = i;
          break;
        }
        sum += p[6 * i + 1];
        mask_[s] = ep;
      }
    }
    if (hit >= 0) {
      if (see) {
        if (esc > 2) see->summ = (uint16_t)(see->summ - esc);
        if (--see->count == 0) see_renorm(see);
      }
      uint32_t f, succ;
      Ref fs;
      if (C.ns) {
        uint8_t* w = mem_.uw(C.stats);
        f = w[6 * hit + 1] + 4u;
        w[6 * hit + 1] = (uint8_t)f;
        if (C.stats == root_stats_) set_rootf(c, f);
        succ = rd32(w + 6 * hit + 2);
        wr16(mem_.uw(ctx) + 2, (uint16_t)(C.sf + 4));
        fs = Ref{C.stats, hit};
        if (f > kMaxFreq) {
          fs = rescale(ctx, hit);
          f = get_freq(fs);
        }
      } else {  // defensive: binary context inside the escape chain
        uint8_t* w = mem_.uw(ctx);
        f = w[3] + (w[3] < 196);
        w[3] = (uint8_t)f;
        succ = C.stats;
        fs = Ref{ctx, -1};
      }
      run_length_ = init_rl_;
      return after_find(c, ctx, fs, f, succ, steps);
    }
    num_masked = C.ns;
    if (see) see->summ = (uint16_t)(see->summ + sum > 65535u ? 65535u : see->summ + sum);
  }
}

// ------------------------------------------------------------ update
// DECISION (fix of the spec's design): the text area holds the complete
// model-byte history since the last start - every byte is appended, nothing
// is "taken back", there is no "text open" state.  The inherited take-back
// is only safe under an invariant of a FIXED maximum order (a context
// created from raw pointer t gets successor t+1, which must still hold the
// byte that followed); with a per-position limit that invariant fails and
// created contexts then carry wrong symbols (observed: inclusion violations,
// duplicate symbols).  With the full history every raw successor is an exact
// position, so created contexts are always correct.  Cost: one byte per
// model byte (5e8 B against a 1.8 GB text area in the spec geometry).
bool CoreBase::after_find(int c, uint32_t min_ctx, Ref fs, uint32_t F, uint32_t succ, int steps) {
  const int m = order_of(ldc(min_ctx).flags);
  const int Lnext = limit_of((uint8_t)c, prev1);
  prev2 = prev1;
  prev1 = (uint8_t)c;
  L_ = Lnext;
  init_rl_ = -imin(Lnext, 13);
  mem_.tw(ptext_++, (uint8_t)c);
  if (ptext_ >= text_cap_) return false;  // text area full
  // Fast path: no escape, existing successor, its order reaches the next
  // limit.  (Existing contexts above a lowered limit keep being followed:
  // the limit governs creation only.)
  if (steps == 0 && succ >= lim_ && m + 1 >= Lnext) {
    max_ctx_ = succ;
    return true;
  }
  return update_model(c, min_ctx, m, fs, F, succ, steps, Lnext);
}

bool CoreBase::update_model(int c, uint32_t min_ctx, int m, Ref fs, uint32_t F, uint32_t succ,
                            int steps, int L) {
  // 1. reinforce the symbol in the suffix of the minimal context.
  {
    Ctx Cm = ldc(min_ctx);
    if (Cm.suffix) {
      uint32_t sc = Cm.suffix;
      Ctx S = ldc(sc);
      if (S.ns) {
        const uint8_t* p = mem_.ur(S.stats);
        int n = S.ns + 1, i = 0;
        while (i < n && p[6 * i] != c) i++;
        if (i < n) {
          const bool do_swap = i > 0 && p[6 * i + 1] >= p[6 * (i - 1) + 1];
          const uint32_t f = p[6 * i + 1];
          if (do_swap || f < 121) {
            uint8_t* w = mem_.uw(S.stats);
            if (do_swap) {
              swap6(w + 6 * i, w + 6 * (i - 1));
              i--;
            }
            if (f < 121) {
              uint32_t add = F < 28 ? 3 : 2;
              w[6 * i + 1] = (uint8_t)(f + add);
              if (S.stats == root_stats_) set_rootf(c, f + add);
              wr16(mem_.uw(sc) + 2, (uint16_t)(S.sf + add));
            }
          }
        }
      } else if ((S.sf & 0xFF) == (uint32_t)c && (S.sf >> 8) < 14) {
        mem_.uw(sc)[3] = (uint8_t)((S.sf >> 8) + 1);
      }
    }
  }
  // 2. the real successor of the found state.
  const uint32_t prov = ptext_;  // position of the next byte
  uint32_t r;
  if (succ >= lim_) r = succ;
  else if (succ) r = create_successors(fs, min_ctx, succ, c, L, true);
  else r = reduce_order(fs, min_ctx, m, c, prov, L);
  if (!r) return false;
  // 3. add the symbol to the contexts escaped from.  Their successors are
  //    the raw position of the next byte (created lazily, under the limit
  //    in force then) unless already the minimal context's successor order
  //    reaches the limit (order cut).
  if (steps && !add_symbol(c, min_ctx, F, (m + 1 >= L) ? r : prov)) return false;
  max_ctx_ = r;
  return true;
}

bool CoreBase::add_symbol(int c, uint32_t min_ctx, uint32_t F, uint32_t nsucc) {
  Ctx Cm = ldc(min_ctx);
  const uint32_t ns = Cm.ns;
  int64_t s0 = (int64_t)Cm.sf - (int64_t)F;
  if (s0 < 0) s0 = 0;
  for (uint32_t pc = max_ctx_; pc != min_ctx;) {
    Ctx P = ldc(pc);
    if (P.ns) {
      if (P.ns & 1) {  // even symbol count: one more unit
        P.stats = expand_units(P.stats, (P.ns + 2u) / 2u);
        if (!P.stats) return false;
      }
      P.sf = (uint16_t)(P.sf + (detail::T.qtable[ns + 4] >> 3));
    } else {
      uint32_t s = alloc_units(0);
      if (!s) return false;
      uint32_t f = P.sf >> 8;
      uint32_t nf = f <= 41 ? 2 * f - 1 : 109;
      uint8_t* w = mem_.uw(s);
      w[0] = (uint8_t)(P.sf & 0xFF);
      w[1] = (uint8_t)nf;
      wr32(w + 2, P.stats);
      P.stats = s;
      P.sf = (uint16_t)(nf + (ns > 1) + kExpEscape[detail::T.qtable[bsumm_ >> 8]]);
    }
    const uint64_t sfc = P.sf;
    const uint64_t cf = (uint64_t)(F - 1) * (5 + sfc), sf = (uint64_t)s0 + sfc;
    uint32_t nf;
    if (cf <= 3 * sf) {
      nf = 1 + (2 * cf > sf) + (2 * cf > 3 * sf);
      P.sf = (uint16_t)(P.sf + 4);
    } else {
      nf = 5 + (cf > 5 * sf) + (cf > 6 * sf) + (cf > 8 * sf) + (cf > 10 * sf) + (cf > 12 * sf);
      P.sf = (uint16_t)(P.sf + nf);
    }
    uint8_t* w = mem_.uw(P.stats) + 6 * (P.ns + 1);
    w[0] = (uint8_t)c;
    w[1] = (uint8_t)nf;
    wr32(w + 2, nsucc);
    P.ns++;
    if (c >= 0x40) P.flags |= 0x08;
    stc(pc, P);
    pc = P.suffix;
  }
  return true;
}

bool CoreBase::find_reinforce(uint32_t ctx, const Ctx& C, int c, int multi_cap, int multi_add,
                              int bin_cap, bool bin_need_binary_suffix, Ref* ref, uint32_t* succ) {
  if (C.ns) {
    const uint8_t* p = mem_.ur(C.stats);
    int n = C.ns + 1, i = 0;
    while (i < n && p[6 * i] != c) i++;
    if (i == n) return false;
    uint32_t f = p[6 * i + 1];
    *succ = rd32(p + 6 * i + 2);
    *ref = Ref{C.stats, i};
    if ((int)f < multi_cap) {
      mem_.uw(C.stats)[6 * i + 1] = (uint8_t)(f + multi_add);
      if (C.stats == root_stats_) set_rootf(c, f + multi_add);
      wr16(mem_.uw(ctx) + 2, (uint16_t)(C.sf + multi_add));
    }
    return true;
  }
  if ((int)(C.sf & 0xFF) != c) return false;
  uint32_t f = C.sf >> 8;
  *succ = C.stats;
  *ref = Ref{ctx, -1};
  if ((int)f < bin_cap && (!bin_need_binary_suffix || ldc(C.suffix).ns == 0))
    mem_.uw(ctx)[3] = (uint8_t)(f + 1);
  return true;
}

// w246: skip_first = the first suffix state was already reinforced in update_model's step 1, so it is
// not reinforced a second time here (cmix-neif-2.0 src/models/ppmd.cpp LtCreateSuccessors / LtReduceOrder:
// `if( p ) { pc = suff(pc); goto LOOP_ENTRY; }`, as in Shkarin's PPMd var.H).
uint32_t CoreBase::create_successors(Ref fs, uint32_t fs_ctx, uint32_t t, int c, int L, bool skip_first) {
  Ref ps[kMaxCollect];
  int n = 0;
  ps[n++] = fs;
  uint32_t cx = fs_ctx, base = 0;
  Ctx C = ldc(cx);
  while (C.suffix) {
    cx = C.suffix;
    C = ldc(cx);
    Ref r;
    uint32_t s;
    const bool sk = skip_first;
    skip_first = false;
    if (!find_reinforce(cx, C, c, sk ? 0 : 123, 2, sk ? 0 : 16, true, &r, &s)) {
#ifdef PPMD_CHECK
      fprintf(stderr, "anomaly: symbol missing in suffix (create)\n");
#endif
      base = cx;
      break;
    }
    if (s != t && s >= lim_) {
      base = s;
      break;
    }
    // s == t, or (defensive, not expected) another raw pointer: same branch.
#ifdef PPMD_CHECK
    if (s != t) fprintf(stderr, "anomaly: other raw pointer %u vs %u\n", s, t);
#endif
    if (n == kMaxCollect) {
      base = cx;
      break;
    }
    ps[n++] = r;
  }
  if (!base) base = cx;
  Ctx B = ldc(base);
  int po = order_of(B.flags);
  uint32_t prev = base;
  int i = n - 1;
  if (po + 1 <= L) {
    // (Only here is the base below the limit, so it was never rescaled with
    // removal and holds the up symbol.  Above the limit nothing is created.)
    const uint8_t up_sym = mem_.tr(t);
    const uint32_t up_succ = t + 1;
    uint32_t up_f;
    if (B.ns) {
      const uint8_t* p = mem_.ur(B.stats);
      int nb = B.ns + 1, k = 0;
      while (k < nb && p[6 * k] != up_sym) k++;
      if (k < nb) {
        int64_t cf = p[6 * k + 1] - 1;
        int64_t s = (int64_t)B.sf - B.ns - cf;
        if (s < 1) s = 1;
        up_f = 1 + (uint32_t)((2 * cf < s) ? (12 * cf > s) : (2 + cf / s));
        if (up_f > 7) up_f = 7;
      } else {
        up_f = 1;  // defensive, not expected
#ifdef PPMD_CHECK
        fprintf(stderr, "anomaly: up_sym %d not in base\n", up_sym);
#endif
      }
    } else {
      up_f = B.sf >> 8;
    }
    const uint8_t fl = (uint8_t)((c >= 0x40 ? 0x10 : 0) | (up_sym >= 0x40 ? 0x08 : 0));
    for (; i >= 0 && po + 1 <= L; i--) {
      uint32_t nc = alloc_context();
      if (!nc) return 0;
      po++;
      Ctx N{0, (uint8_t)(fl | order_bits(po)), (uint16_t)(up_sym | (up_f << 8)), up_succ, prev};
      stc(nc, N);
      set_succ(ps[i], nc);
      prev = nc;
    }
  }
  for (; i >= 0; i--) set_succ(ps[i], prev);
  return prev;
}

uint32_t CoreBase::reduce_order(Ref fs, uint32_t min_ctx, int m, int c, uint32_t prov, int L) {
  set_succ(fs, prov);
  Ref rem[kMaxCollect];
  int nr = 0;
  uint32_t cx = min_ctx, r = 0;
  Ctx C = ldc(cx);
  bool first = true;  // w246: reinforced already in update_model's step 1 (see create_successors)
  while (C.suffix) {
    cx = C.suffix;
    C = ldc(cx);
    Ref st;
    uint32_t s;
    const bool sk = first;
    first = false;
    if (!find_reinforce(cx, C, c, sk ? 0 : 121, 2, sk ? 0 : 11, false, &st, &s)) {
      r = cx;
      break;
    }
    if (s == 0 && nr < kMaxCollect) {
      set_succ(st, prov);
      rem[nr++] = st;
      continue;
    }
    if (s != 0 && s < lim_) {
      s = create_successors(st, cx, s, c, L);
      if (!s) return 0;
    }
    r = s ? s : cx;
    break;
  }
  if (!r) r = cx;
  if (m + 1 >= L) {  // successor order would exceed the limit: order cut
    set_succ(fs, r);
    for (int i = 0; i < nr; i++) set_succ(rem[i], r);
  }
  return r;
}

// =================================================================== wrapper (hot)
void Model::update(uint8_t byte) {
  bytes_++;
  if ((latch_block_ && !done_block_) || (latch_line_ && !done_line_)) handle_latches();
  if (!core_->update(byte)) full_area();
  core_->tick();
  refresh_outputs();
}

void Model::warm(const uint8_t* data, size_t n) {
  // DECISION: the spec also runs the distribution build per warm-up byte; it
  // modifies no statistics, so it is skipped here (faster, identical model).
  for (size_t i = 0; i < n; i++) {
    bytes_++;
    if (!core_->update(data[i])) full_area();
    core_->tick();
  }
}

void Model::refresh_outputs() {
  uint32_t* leaf = tree_ + 256;
  core_->build(leaf);
  for (int c = 0; c < 256; c++) leaf[c] &= vmask_[c];
  uint32_t best = 0;
  for (int c = 0; c < 256; c++) best = leaf[c] > best ? leaf[c] : best;  // vector max
  int arg = 0;
  while (arg < 255 && leaf[arg] != best) arg++;
  argmax_ = arg;
  for (int j = 128; j < 256; j++) tree_[j] = tree_[2 * j] + tree_[2 * j + 1];
  for (int j = 64; j < 128; j++) tree_[j] = tree_[2 * j] + tree_[2 * j + 1];
  for (int j = 63; j >= 1; j--) tree_[j] = tree_[2 * j] + tree_[2 * j + 1];
  tree_[0] = 0;
  const uint32_t total = tree_[1];
  // Exported floats are pure functions of the integer masses with a fixed,
  // ISA-independent sequence: exact uint32 -> double conversions, one
  // correctly rounded division, one correctly rounded multiply, one rounding
  // to float.  No add (so nothing to fuse), no libm, no order-dependent sum.
  const double inv = total ? 1.0 / (double)total : 0.0;
  for (int c = 0; c < 256; c++) probs_[c] = (float)((double)leaf[c] * inv);
}

// Out of line on purpose: the arithmetic runs under this module's flags, not
// those of the consumer's translation unit.  Exact conversions, one correctly
// rounded double division, one rounding to float.
float Model::p1(unsigned node) const {
  uint32_t t = tree_[node];
  if (t == 0) return 0.5f;
  return (float)((double)tree_[2 * node + 1] / (double)t);
}

float Model::predict_bit(unsigned node) const {
  uint32_t one = tree_[2 * node + 1], zero = tree_[2 * node];
  if (one == 0 && zero == 0) return 0.0f;
  if (one == 0) return -kStretchMax;
  if (zero == 0) return kStretchMax;
  return (float)(ln_u32(one) - ln_u32(zero));
}

}  // namespace ppmd
