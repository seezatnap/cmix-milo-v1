// census_automaton.cpp - the model-side census automaton (SPEC 5 "The model-side automaton").
//
// Runs identically in compressor and decompressor over the coded stream. It parses the census
// line with the decoder's grammar while it is being coded, and in front of selected bytes it
// produces known bytes to inject (never coded): page metadata bytes behind state and type word,
// the position index in front of each flag, and in front of each value token its field byte,
// a scale byte (magnitude class of the coder's estimate) and, for free tokens, a predicted
// repeat of an earlier value of the record. A mirror of the number coder decodes every record
// at its end byte exactly as the line decoder does, so the next record's estimates match.
#include "census.h"
#include "census_detmath.h"
#include "census_numcoder.h"
#include "census_tmpl.h"
#include "coder/z3_math.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

// w339 (research/z3-complete-grammar-and-meta-ctx.md), compile-time switches (1 on, 0 = b79d191):
// CENSUS_W339_TOK forces the bytes of the census tokens (R_TOK) by the grammar of the coder that
// writes the next token (told by the number coder's preview, census_numcoder.cpp).
#ifndef CENSUS_W339_TOK
#define CENSUS_W339_TOK 1
#endif
// CENSUS_W339_INC: behind the '/' of a bracketed income token, one byte with 2 log2(N + 1) of
// the income's base (households, families, population).
#ifndef CENSUS_W339_INC
#define CENSUS_W339_INC 1
#endif

namespace census {
namespace detail {
extern int g_w339_kind, g_w339_flags;  // census_numcoder.cpp
extern double g_w339_n;
extern double g_w403_sr, g_w403_gsr;
extern long long g_w403_lo, g_w403_hi, g_w403_glo, g_w403_ghi;
extern int g_w403_zflags;
}  // namespace detail
using namespace detail;

// w403: analytic truncated-Cauchy bit-tree & N-conditioned income offset_rank P(o|N)
namespace {
CENSUS_COLD double det_atan(double x) {
  if (x != x) return 0.0;
  bool neg = x < 0.0;
  if (neg) x = -x;
  bool inv = x > 1.0;
  if (inv) x = 1.0 / x;
  double base = 0.0;
  if (x > 0.41421356237309504880) {
    x = (x - 1.0) / (x + 1.0);
    base = dm::kPi * 0.25;
  }
  double x2 = x * x, t = 0.0;
  for (int k = 25; k >= 1; k -= 2) t = 1.0 / (double)k - x2 * t;
  double r = base + x * t;
  if (inv) r = dm::kPi * 0.5 - r;
  return neg ? -r : r;
}

CENSUS_COLD float det_blend_prob(float p_field, float p_cm, float w_field) {
  auto cl = [](float x) { return x < 1e-5f ? 1e-5f : (x > 1.0f - 1e-5f ? 1.0f - 1e-5f : x); };
  p_field = cl(p_field);
  p_cm = cl(p_cm);
  double lf = dm::log((double)p_field / (1.0 - (double)p_field));
  double lc = dm::log((double)p_cm / (1.0 - (double)p_cm));
  double z = (double)w_field * lf + (1.0 - (double)w_field) * lc;
  return (float)(1.0 / (1.0 + dm::exp(-z)));
}
}  // namespace

struct CensusAutomaton::Impl {
  PageMetaFn meta = nullptr;
  void* meta_ctx = nullptr;
  enum Ph { IDLE, MAGIC, HEAD, RUNHDR, RUN, REC, LINE_END, DONE, FAILED } ph = IDLE;
  int magic_i = 0;
  // digit reader
  int need = 0, got = 0;
  long acc = 0;
  // head
  FormsDef F;
  enum HSub { K_NPOS, P_NVAR, V_NS, S_LAB, S_YEAR } hsub = K_NPOS;
  int hk = 0, hp = 0, hv = 0, hs = 0, np = 0;
  // run
  int runhdr_i = 0;
  long first = 0, len = 0, runpos = 0;
  std::string run;  // kind byte (0x80 + kind, 0x88 none) per page of the range
  int rk = 0;
  size_t ri = 0;
  // record
  enum RSub { R_STATE, R_TW, R_FLAG, R_LCNT, R_LVAR, R_GAP, R_TOK, R_END } rsub = R_STATE;
  Record cur;
  size_t flag_pos = 0;
  long list_cnt = 0, list_i = 0;
  size_t gap_digits = 0, gap_got = 0;
  std::vector<int> gapd;
  CodeRec cr;
  std::vector<std::string> toks;
  std::string tokbuf;
  int tk_kind = 0, tk_flags = 0;  // coder of the current token (w339)
  double tk_n = 0;                // its income base (CENSUS_W339_INC)
  double tk_sr = 0.0, tk_gsr = 0.0;
  long long tk_lo = 0, tk_hi = 0, tk_glo = 0, tk_ghi = 0;
  int tk_zflags = 0;
  mutable bool prob_valid = false;
  mutable double byte_w[64] = {};
  mutable float prob_w = 0.0f;
  std::vector<int> plan_slot, plan_label;
  GapPredictor gp;
  NumCoder nc;
  std::vector<Record> recs;
  // predicted repeats: per kind, prev state -> (next state, count) in first-seen order
  // repeat statistics: (kind, previous state, next state, count) in first-seen order; states
  // -3 no match, -2 empty, -1 start, labels 0..65
  struct Rep { int8_t kind, prev, next; long n; };
  std::vector<Rep> rep;
  int rep_prev = -1;
  // injection
  std::string block;
  bool ready = false;
  long n_line = 0, n_inj = 0;
  bool finished = false, failed = false;
  bool quiet = false;  // decoder use (template_restore): parse and decode only, no injections
  // results
  U64Map rec_of_page;  // page -> index into recs
  std::vector<std::string> werte;
  // slot 3 / pages
  std::vector<std::string> words;  // coded word list (121 segments)
  std::vector<std::string> var_texts;  // WRT-coded template variant texts (flat across kinds)
  size_t var_off[9] = {};              // offset of kind k in var_texts
  std::string suffix, row;
  int page = -1;
  std::string tail;
  std::string deg = "\xC2\xB0", apos = "'", quot = "\"";
  std::string deg_loc = "\xC2\xB0";  // degree mark of the computed text behind "located at"
  std::vector<float> gap_p;

  Impl(PageMetaFn m, void* ctx) : meta(m), meta_ctx(ctx) {}
  int rec_index(int pg) const { return rec_of_page.find((uint64_t)(int64_t)pg); }
  // w320 (memory, byte-identical): after the line, a record's per-slot labels and values live only
  // in werte[i] (kind letter, then label + 1, value, NUL per slot); rec(ri) rebuilds them for the
  // one record a page asks about.  ~2 M slot strings of 32 B each (+ labels/years) no longer sit
  // in the heap for the rest of the run.  Records whose werte does not round-trip stay whole.
  std::vector<uint8_t> packed;  // per record: 1 = labels/vals/years dropped (rebuild from werte)
  mutable Record full;
  mutable int full_ri = -1;
  static bool unpack(const std::string& w, Record& r) {
    r.labels.clear();
    r.vals.clear();
    for (size_t i = 1; i < w.size();) {
      const int lab = (int)(uint8_t)w[i] - 1;
      const size_t e = w.find('\0', i + 1);
      if (e == std::string::npos) return false;
      r.labels.push_back(lab);
      r.vals.emplace_back(w, i + 1, e - i - 1);
      i = e + 1;
    }
    return true;
  }
  const Record& rec(int ri) const {
    if ((size_t)ri >= packed.size() || !packed[ri]) return recs[ri];
    if (full_ri != ri) {
      const Record& s = recs[ri];
      full.page = s.page, full.kind = s.kind, full.state = s.state, full.tw = s.tw;
      full.inst = s.inst;
      full.gaps = s.gaps;
      full.extra_kreis = s.extra_kreis;
      unpack(werte[ri], full);
      full_ri = ri;
    }
    return full;
  }
  void pack_records() {
    packed.assign(recs.size(), 0);
    Record t;
    for (size_t i = 0; i < recs.size(); ++i) {
      Record& r = recs[i];
      if (!unpack(werte[i], t) || t.labels != r.labels || t.vals != r.vals) continue;
      std::vector<std::string>().swap(r.vals);
      std::vector<int>().swap(r.labels);
      std::vector<int>().swap(r.years);
      std::vector<std::string>().swap(r.tokens);
      packed[i] = 1;
    }
#if defined(__GLIBC__)
    malloc_trim(0);
#endif
  }

  void fail() {
    ph = FAILED;
    failed = true;
    block.clear();
    ready = false;
  }
  void inject(const std::string& b) {
    if (quiet) return;
    block += b;
    ready = !block.empty();
  }
  void read_digits(int n) {
    need = n;
    got = 0;
    acc = 0;
  }
  // ---------------------------------------------------------------- head
  void head_value(long v) {
    switch (hsub) {
      case K_NPOS:
        np = (int)v;
        hp = 0;
        if (v == 0) { next_kind(); return; }
        hsub = P_NVAR;
        read_digits(2);
        return;
      case P_NVAR:
        if (v == 0) { fail(); return; }
        F.kind[hk].add_position((int)v);
        hv = 0;
        hsub = V_NS;
        read_digits(1);
        return;
      case V_NS: {
        VariantDef& d = F.kind[hk].at(hp, hv);
        d.labels.assign(v, 0);
        d.years.assign(v, 0);
        hs = 0;
        if (v == 0) { next_var(); return; }
        hsub = S_LAB;
        read_digits(1);
        return;
      }
      case S_LAB: {
        if (v >= F_COUNT) { fail(); return; }
        F.kind[hk].at(hp, hv).labels[hs] = (int)v;
        if (v == F_PV) { hsub = S_YEAR; read_digits(2); return; }
        next_slot();
        return;
      }
      case S_YEAR:
        F.kind[hk].at(hp, hv).years[hs] = (int)v;
        next_slot();
        return;
    }
  }
  void next_slot() {
    VariantDef& d = F.kind[hk].at(hp, hv);
    if (++hs < (int)d.labels.size()) { hsub = S_LAB; read_digits(1); return; }
    next_var();
  }
  void next_var() {
    if (++hv < F.kind[hk].nvar(hp)) { hsub = V_NS; read_digits(1); return; }
    hv = 0;
    if (++hp < np) { hsub = P_NVAR; read_digits(2); return; }
    next_kind();
  }
  void next_kind() {
    if (++hk < 8) { hsub = K_NPOS; read_digits(2); return; }
    ph = RUNHDR;
    runhdr_i = 0;
    read_digits(3);
  }
  // ---------------------------------------------------------------- records
  void next_record() {
    // pages of kind rk in page order, kinds in index order
    while (rk < 8 && (ri >= run.size() || (uint8_t)run[ri] != 0x80 + rk)) {
      if (++ri >= run.size()) { ++rk; ri = 0; }
    }
    if (rk >= 8) { ph = LINE_END; return; }
    cur = Record();
    cur.kind = rk;
    cur.page = (int)(first + ri++);
    ph = REC;
    rsub = R_STATE;
    read_digits(1);
  }
  std::string flag_byte(size_t p) { return std::string(1, (char)(0x80 + std::min<size_t>(p, 127))); }
  void after_flag() {
    ++flag_pos;
    if (flag_pos < F.kind[cur.kind].npos()) {
      inject(flag_byte(flag_pos));
      rsub = R_FLAG;
      read_digits(1);
    } else {
      start_gaps();
    }
  }
  void start_gaps() {
    gap_digits = (cur.inst.size() + 1 + 5) / 6;
    gap_got = 0;
    gapd.clear();
    if (!quiet) gp.predict_probs(cur.kind, cur.state, (int)F.kind[cur.kind].npos(), cur.inst, gap_p);
    rsub = R_GAP;
    read_digits(1);
  }
  void start_tokens() {
    size_t ng = cur.inst.size() + 1;
    cur.gaps.assign(ng, 0);
    for (size_t b = 0; b < ng; b += 6)
      for (int j = 0; j < 6 && b + j < ng; ++j) cur.gaps[b + j] = (gapd[b / 6] >> j) & 1;
    gp.process(cur.kind, (int)F.kind[cur.kind].npos(), cur.inst, cur.gaps, false, cur.state);
    record_slots(F, cur);
    cr = CodeRec();
    cr.kind = cur.kind;
    cr.page = cur.page;
    cr.state = cur.state;
    cr.labels = cur.labels;
    cr.years = cur.years;
    token_plan(cr, plan_slot, plan_label);
    toks.clear();
    tokbuf.clear();
    rep_prev = -1;
    if (!quiet) nc.preview_begin(cr);
    if (plan_slot.empty()) { rsub = R_END; return; }
    rsub = R_TOK;
    tk_kind = 0;
    prob_valid = false;
    if (!quiet) token_injection(0);
  }
  int predict_repeat() {
    long best = -1;
    int lab = -100;
    for (const Rep& e : rep)
      if (e.kind == cur.kind && e.prev == rep_prev && e.n > best) { best = e.n; lab = e.next; }
    return lab;
  }
  // first known non-empty value of a slot with label `lab`
  const std::string* known_value(int lab, const std::vector<std::string>& vals, int except) {
    for (size_t s = 0; s < cur.labels.size() && s < vals.size(); ++s)
      if ((int)s != except && cur.labels[s] == lab && !vals[s].empty()) return &vals[s];
    return nullptr;
  }
  void token_injection(size_t i) {
    PreviewResult pr = nc.preview_at((int)i, toks);
    tk_kind = g_w339_kind;
    tk_flags = g_w339_flags;
    tk_n = g_w339_n;
    tk_sr = g_w403_sr;
    tk_lo = g_w403_lo;
    tk_hi = g_w403_hi;
    tk_gsr = g_w403_gsr;
    tk_glo = g_w403_glo;
    tk_ghi = g_w403_ghi;
    tk_zflags = g_w403_zflags;
    prob_valid = false;
    std::string b(1, (char)(0x80 + plan_label[i]));
    int f = plan_label[i];
    bool is_free = f == 0 && (cur.labels[plan_slot[i]] == F_X || true);
    // Decision: the plan marks free tokens with label 0 (as the SPEC's field byte); a coder
    // field never has label 0 (X slots are always free).
    if (f != 0) {
      if (pr.ok && f != F_MLAT && f != F_MLON && f != F_KREIS) {
        double x = pr.coarse ? std::fabs(pr.est_count)
                   : pr.income_bracket ? std::fabs(pr.est) / 2500
                   : std::fabs(pr.est) / (pr.q > 0 ? pr.q : 1);
        if (std::isfinite(x)) {
          double cl = std::floor(2 * dm::log2(x + 1)) + 1;
          int c = cl > 99 ? 99 : cl < 0 ? 0 : (int)cl;
          b += (char)(0x80 + c);
        }
      }
    } else if (is_free) {
      int lab = predict_repeat();
      if (lab >= 0) {
        const std::string* v = known_value(lab, nc.preview_values(), plan_slot[i]);
        if (v) {
          b += v->substr(0, 40);
          b += '\x0B';
        }
      }
    }
    inject(b);
  }
  void learn_repeat(size_t i) {
    // which field did free token i repeat?
    const std::vector<std::string>& vals = nc.preview_values();
    const std::string& t = toks[i];
    int curst;
    if (t.empty()) curst = -2;
    else {
      curst = -3;
      std::vector<int> seen;
      for (size_t s = 0; s < cur.labels.size(); ++s) {
        int lab = cur.labels[s];
        if (std::find(seen.begin(), seen.end(), lab) != seen.end()) continue;
        seen.push_back(lab);
        const std::string* v = known_value(lab, vals, plan_slot[i]);
        if (v && *v == t) { curst = lab; break; }
      }
    }
    bool found = false;
    for (Rep& e : rep)
      if (e.kind == cur.kind && e.prev == rep_prev && e.next == curst) { e.n++; found = true; break; }
    if (!found) rep.push_back({(int8_t)cur.kind, (int8_t)rep_prev, (int8_t)curst, 1});
    rep_prev = curst;
  }
  void end_record() {
    if (!quiet) nc.preview_end();
    cr.tokens = toks;
    if (!nc.code(cr, false)) { fail(); return; }
    cur.vals = cr.values;
    recs.push_back(std::move(cur));
    next_record();
  }
  void tw_done() {
    std::string b;
    if (meta) {
      PageMeta m = meta(meta_ctx, cur.page);
      if (m.have) {
        b += (char)(0x80 + (int)((m.revision_id / 1000000) % 100));
        b += (char)(0x80 + (int)((m.day_number / 30) % 100));
      }
    }
    b += '\x0B';
    flag_pos = 0;
    if (F.kind[cur.kind].npos()) {
      b += flag_byte(0);
      inject(b);
      rsub = R_FLAG;
      read_digits(1);
    } else {
      inject(b);
      start_gaps();
    }
  }
  void rec_value(long v) {
    switch (rsub) {
      case R_STATE:
        if (v >= 52) { fail(); return; }
        cur.state = (int)v;
        rsub = R_TW;
        read_digits(1);
        return;
      case R_TW:
        if (v > 16) { fail(); return; }
        cur.tw = (int)v;
        tw_done();
        return;
      case R_FLAG: {
        int nv = F.kind[cur.kind].nvar(flag_pos);
        if (v == 0) { after_flag(); return; }
        if (v == 99) { rsub = R_LCNT; read_digits(2); return; }
        if (v - 1 >= nv) { fail(); return; }
        cur.inst.push_back({(int)flag_pos, (int)(v - 1)});
        after_flag();
        return;
      }
      case R_LCNT:
        if (v < 2) { fail(); return; }
        list_cnt = v;
        list_i = 0;
        rsub = R_LVAR;
        read_digits(1);
        return;
      case R_LVAR:
        if (v >= F.kind[cur.kind].nvar(flag_pos)) { fail(); return; }
        cur.inst.push_back({(int)flag_pos, (int)v});
        if (++list_i < list_cnt) { read_digits(1); return; }
        after_flag();
        return;
      case R_GAP:
        if (v >= 64) { fail(); return; }
        gapd.push_back((int)v);
        if (++gap_got < gap_digits) { read_digits(1); return; }
        start_tokens();
        return;
      default:
        fail();
    }
  }
  void finish_line() {
    if (!resolve_neighbours(recs)) { fail(); return; }
    // records stay in line order (County records first); rec_of_page indexes them
    werte.clear();
    for (size_t i = 0; i < recs.size(); ++i) {
      const Record& r = recs[i];
      rec_of_page.insert((uint64_t)(int64_t)r.page, (int)i);
      std::string w(1, kKindLetters[r.kind]);
      for (size_t s = 0; s < r.labels.size(); ++s) {
        w += (char)(r.labels[s] + 1);
        w += r.vals[s];
        w += '\0';
      }
      werte.push_back(w);
    }
    finished = true;
    ph = DONE;
    nc.Release();  // w248: the number coder only serves the line (memory, byte-identical)
    gp = GapPredictor();
    gap_p.clear();
    gap_p.shrink_to_fit();
    if (!quiet) pack_records();  // w320; quiet (template_restore) hands the records on whole
  }

  // w339: the bytes the number coder can write next in the current token (tokbuf so far), by
  // the coder that writes it (census_numcoder.cpp): numtok [_d[c][p]] body, body = #escape |
  // * | g int | int [/ rank 0..2499] | empty (K_RULE), int = 0 | -?[1-9][0-9]* (std::to_string;
  // K_RULE writes 0 as the empty body); kreis #escape | empty | [1-9][0-9]*; repeat #escape |
  // empty | *0 *2 *3. Escapes and free tokens are not forced. False: no constraint.
  bool tok_mask(bool a[256]) const {
    auto digits = [&](char lo, char hi) { for (char d = lo; d <= hi; ++d) a[(uint8_t)d] = true; };
    const std::string& t = tokbuf;
    if (!t.empty() && t[0] == '#') return false;
    switch (tk_kind) {
      case 2:  // kreis: rank of the county, 0 written as the empty token
        if (t.empty()) { a['\t'] = a['#'] = true; digits('1', '9'); }
        else { a['\t'] = true; digits('0', '9'); }
        return true;
      case 3:  // repeat: the second form is the empty token
        if (t.empty()) a['\t'] = a['#'] = a['*'] = true;
        else if (t.size() == 1) a['0'] = a['2'] = a['3'] = true;
        else a['\t'] = true;
        return true;
      case 1: break;
      default: return false;
    }
    const bool rule = tk_flags & 2;
    auto body_start = [&]() {
      a['#'] = true;
      if (rule) a['\t'] = true;
      a['-'] = true;
      digits(rule ? '1' : '0', '9');
      if (tk_flags & 8) a['*'] = true;
      if (tk_flags & 16) a['g'] = true;
    };
    size_t p = 0;
    if (t.empty()) {
      a['_'] = a['#'] = true;
      if (tk_flags & 1) body_start();
      return true;
    }
    if (t[0] == '_') {  // format head
      if (t.size() == 1) { digits('0', '9'); return true; }
      p = 2;
      if (p == t.size()) { a['c'] = a['p'] = true; body_start(); return true; }
      if (t[p] == 'c' && ++p == t.size()) { a['p'] = true; body_start(); return true; }
      if (t[p] == 'p' && ++p == t.size()) { body_start(); return true; }
    }
    if (t[p] == '#') return false;
    if (t[p] == '*') { a['\t'] = true; return true; }
    bool g = t[p] == 'g';
    if (g) ++p;
    // integer (then '/' and the offset rank for a bracketed income)
    size_t sl = t.find('/', p);
    if (sl == std::string::npos) {
      size_t n = t.size() - p;
      if (n == 0) { a['-'] = true; digits(g ? '0' : rule ? '1' : '0', '9'); if (!g && rule) a['-'] = true; return true; }
      if (n == 1 && t[p] == '-') { digits('1', '9'); return true; }
      if (!(n == 1 && t[p] == '0')) digits('0', '9');
      a['\t'] = true;
      if (!g && (tk_flags & 4)) a['/'] = true;
      return true;
    }
    size_t n = t.size() - sl - 1;
    long v = 0;
    for (size_t k = sl + 1; k < t.size(); ++k) v = v * 10 + (t[k] - '0');
    if (n == 0) { digits('0', '9'); return true; }
    a['\t'] = true;
    if (v != 0)
      for (int d = 0; d <= 9; ++d)
        if (v * 10 + d <= 2499) a['0' + d] = true;
    return true;
  }

  bool next_mask(bool allowed[256]) const {
    auto set_range = [&](int lo, int hi) { for (int v = lo; v <= hi; ++v) allowed[v] = true; };
    switch (ph) {
      case MAGIC: allowed[(uint8_t)"zcb3"[magic_i]] = true; return true;
      case HEAD:
        set_range(0x80, 0x80 + (hsub == S_LAB ? F_COUNT - 1 : 99));
        return true;
      case RUNHDR: set_range(0x80, 0x80 + 99); return true;
      case RUN: set_range(0x80, 0x88); return true;
      case LINE_END: allowed['\n'] = true; return true;
      case REC:
        switch (rsub) {
          case R_STATE: set_range(0x80, 0x80 + 51); return true;
          case R_TW: set_range(0x80, 0x80 + 16); return true;
          case R_FLAG:
            set_range(0x80, 0x80 + F.kind[cur.kind].nvar(flag_pos));
            allowed[0x80 + 99] = true;
            return true;
          case R_LCNT: set_range(0x80, 0x80 + 99); return true;
          case R_LVAR: set_range(0x80, 0x80 + F.kind[cur.kind].nvar(flag_pos) - 1); return true;
          case R_GAP: {
            size_t ng = cur.inst.size() + 1;
            size_t rem = ng > gap_got * 6 ? std::min<size_t>(6, ng - gap_got * 6) : 0;
            set_range(0x80, 0x80 + (1 << rem) - 1);
            return true;
          }
          case R_END: allowed[0x0B] = true; return true;
          case R_TOK: return CENSUS_W339_TOK && tok_mask(allowed);
          default: return false;
        }
      default: return false;
    }
  }

  CENSUS_COLD void compute_tok_probs() const {
    prob_valid = true;
    prob_w = 0.0f;
    if (tk_kind != 1 || !(tk_flags & 1)) return;
    if (!tokbuf.empty() && (tokbuf[0] == '#' || tokbuf[0] == '_' || tokbuf[0] == '*')) return;
    std::memset(byte_w, 0, sizeof byte_w);
    const float warm = 400.0f / (400.0f + (float)recs.size());
    size_t sl = tokbuf.find('/');
    if (sl != std::string::npos) {
      if (!(tk_flags & 4)) return;
      double N = (std::isfinite(tk_n) && tk_n > 0.0) ? std::min(std::max(tk_n, 10.0), 1e6) : 500.0;
      double c = 15.0 * dm::exp(0.75 * dm::log(N / 500.0));
      auto F_inc = [&](double x) -> double {
        double u = x + c;
        return dm::exp(-0.35 * dm::log(u < 1e-6 ? 1e-6 : u)) / -0.35;
      };
      auto mu_inc = [&](long long a, long long b) -> double {
        if (a > b || a > 2499) return 0.0;
        if (b > 2499) b = 2499;
        double m = F_inc((double)b + 0.5) - F_inc((double)a - 0.5);
        return m > 0.0 ? m : 0.0;
      };
      size_t n = tokbuf.size() - sl - 1;
      if (n == 0) {
        byte_w['0'] = mu_inc(0, 0);
        for (int d = 1; d <= 9; ++d)
          for (long long p10 = 1; p10 <= 1000 && d * p10 <= 2499; p10 *= 10)
            byte_w['0' + d] += mu_inc(d * p10, (d + 1) * p10 - 1);
      } else {
        long long v = 0;
        for (size_t k = sl + 1; k < tokbuf.size(); ++k) v = v * 10 + (tokbuf[k] - '0');
        if (v <= 0 || v > 2499) return;
        byte_w['\t'] = mu_inc(v, v);
        for (int d = 0; d <= 9; ++d) {
          long long m = v * 10 + d;
          if (m > 2499) break;
          for (long long p10 = 1; p10 <= 100 && m * p10 <= 2499; p10 *= 10)
            byte_w['0' + d] += mu_inc(m * p10, (m + 1) * p10 - 1);
        }
      }
      prob_w = 0.35f + 0.20f * warm;
      return;
    }
    const bool is_rule = (tk_flags & 2) != 0;
    if (is_rule && tokbuf.empty()) return;
    const bool g = !tokbuf.empty() && tokbuf[0] == 'g';
    const double sr_raw = g ? tk_gsr : tk_sr;
    const long long lo = g ? tk_glo : tk_lo;
    const long long hi = g ? tk_ghi : tk_hi;
    if (!(sr_raw > 0.0) || !std::isfinite(sr_raw)) return;
    const size_t p = g ? 1 : 0;
    if (tokbuf.size() - p > 12) return;
    const double s = std::max(sr_raw * 0.80, 0.12);
    const bool zcen = (tk_zflags & 1) != 0;
    const bool is_inc_br = !g && ((tk_flags & 4) != 0);
    constexpr long long kLim = 1000000000000LL;
    auto mu_rng = [&](long long a, long long b) -> double {
      double m = 0.0;
      long long A = a > lo ? a : lo;
      long long B = b < hi ? b : hi;
      if (A <= B) {
        m = det_atan(((double)B + 0.5) / s) - det_atan(((double)A - 0.5) / s);
        if (zcen && A <= lo && lo <= B) {
          double lt = det_atan(((double)lo - 0.5) / s) + 0.5 * dm::kPi;
          if (lt > 0.0) m += 0.40 * lt;
        }
      }
      double u = det_atan(((double)b + 0.5) / s) - det_atan(((double)a - 0.5) / s);
      if (u > 0.0) m += 1e-4 * u;
      return m > 0.0 ? m : 0.0;
    };
    auto add_digits = [&](long long base_mag, int d0, bool neg) {
      for (long long p10 = 1; ; p10 *= 10) {
        if (base_mag * 10 + d0 > kLim / p10) break;
        for (int d = d0; d <= 9; ++d) {
          long long m = base_mag * 10 + d;
          if (m > kLim / p10) break;
          long long a = m * p10;
          long long b = (m + 1) * p10 - 1;
          if (b > kLim) b = kLim;
          byte_w['0' + d] += neg ? mu_rng(-b, -a) : mu_rng(a, b);
        }
        if (p10 == 1000000000LL) break;
      }
    };
    size_t n = tokbuf.size() - p;
    if (n == 0) {
      byte_w['-'] = mu_rng(-kLim, -1);
      byte_w['0'] = mu_rng(0, 0);
      add_digits(0, 1, false);
      if (!g) {
        double tot = byte_w['-'];
        for (int d = '0'; d <= '9'; ++d) tot += byte_w[d];
        byte_w['#'] = 0.005 * tot;
      }
    } else if (n == 1 && tokbuf[p] == '-') {
      add_digits(0, 1, true);
    } else if (n == 1 && tokbuf[p] == '0') {
      if (!is_inc_br) return;
      byte_w['/'] = 0.998;
      byte_w['\t'] = 0.002;
    } else {
      bool neg = tokbuf[p] == '-';
      long long mag = 0;
      for (size_t k = p + (neg ? 1 : 0); k < tokbuf.size(); ++k) {
        char ch = tokbuf[k];
        if (ch < '0' || ch > '9') return;
        mag = mag * 10 + (ch - '0');
      }
      if (mag <= 0) return;
      long long val = neg ? -mag : mag;
      double mv = mu_rng(val, val);
      if (is_inc_br) {
        byte_w['/'] = mv;
        byte_w['\t'] = 0.001 * mv;
      } else {
        byte_w['\t'] = mv;
      }
      add_digits(mag, 0, neg);
    }
    prob_w = 0.40f + 0.25f * warm;
  }

  float override_prob(int bitctx, float p_cm) const {
    if (ph != REC) return -1.0f;
    if (rsub == R_GAP) {
      if (gap_p.empty()) return -1.0f;
      int bitpos = 7 - (31 - __builtin_clz((unsigned)bitctx));
      if (bitpos > 5) return -1.0f;
      size_t idx = gap_got * 6 + (size_t)bitpos;
      return idx < gap_p.size() ? z3::blend_prob(gap_p[idx], p_cm, 0.80f) : -1.0f;
    }
    if (rsub == R_TOK && tk_kind == 1) {
      if (bitctx < 4) return -1.0f;
      if (!prob_valid) compute_tok_probs();
      if (prob_w > 0.0f) {
        if (tokbuf.empty() && (tk_flags & 8) && (bitctx == 9 || bitctx == 18 || bitctx == 37)) return -1.0f;
        float pf = z3::hist_bit_prob(byte_w, 0, 64, bitctx);
        if (pf >= 0.0f) {
          float w = prob_w;
          if (pf < 0.002f || pf > 0.998f) w = 0.85f;
          else if (bitctx == 9 && tokbuf.find('/') == std::string::npos) w = 0.25f;
          return det_blend_prob(pf, p_cm, w);
        }
      }
    }
    return -1.0f;
  }

  void observe(uint8_t b) {
    switch (ph) {
      case IDLE: case DONE: case FAILED: return;
      default: break;
    }
    ++n_line;
    if (ph == MAGIC) {
      if (b != (uint8_t)"zcb3"[magic_i]) { fail(); return; }
      if (++magic_i == 4) { ph = HEAD; hk = 0; hsub = K_NPOS; read_digits(2); }
      return;
    }
    if (ph == RUN) {
      if (b < 0x80 || b > 0x88) { fail(); return; }
      run += (char)b;
      if (++runpos == len) { rk = 0; ri = 0; next_record(); }
      return;
    }
    if (ph == LINE_END) {
      if (b != '\n') { fail(); return; }
      finish_line();
      return;
    }
    if (ph == REC && rsub == R_TOK) {
      prob_valid = false;
      if (b == '\n') { fail(); return; }
      if (b != '\t') {
        tokbuf += (char)b;
        if (CENSUS_W339_INC && b == '/' && !quiet && tk_kind == 1 && (tk_flags & 4) &&
            tokbuf.find('#') == std::string::npos) {
          double x = tk_n;
          int c = std::isfinite(x) && x >= 0 ? (int)std::floor(2 * dm::log2(x + 1)) : 0;
          inject(std::string(1, (char)(0x80 + std::min(31, std::max(0, c)))));
        }
        return;
      }
      size_t i = toks.size();
      toks.push_back(tokbuf);
      tokbuf.clear();
      bool free_tok = plan_label[i] == 0;
      tk_kind = 0;
      if (quiet) {
        if (i + 1 >= plan_slot.size()) rsub = R_END;
        return;
      }
      if (i + 1 < plan_slot.size()) {
        if (free_tok) { nc.preview_at((int)i + 1, toks); learn_repeat(i); }
        token_injection(i + 1);
      } else {
        nc.preview_at((int)i + 1, toks);
        if (free_tok) learn_repeat(i);
        rsub = R_END;
      }
      return;
    }
    if (ph == REC && rsub == R_END) {
      if (b != 0x0B) { fail(); return; }
      end_record();
      return;
    }
    // digit states
    if (b < 0x80 || b > 0xE3) { fail(); return; }
    acc = acc * 100 + (b - 0x80);
    if (++got < need) return;
    long v = acc;
    if (ph == HEAD) head_value(v);
    else if (ph == RUNHDR) {
      if (runhdr_i++ == 0) { first = v; read_digits(3); return; }
      len = v;
      runpos = 0;
      if (len == 0) ph = LINE_END;
      else ph = RUN;
    } else if (ph == REC) {
      rec_value(v);
    }
  }

  // ---------------------------------------------------------------- slot 3 and pages
  void slot3(const std::string& coded) {
    std::vector<std::string> seg;
    size_t b = 0;
    for (;;) {
      size_t e = coded.find('\x0B', b);
      if (e == std::string::npos) { seg.push_back(coded.substr(b)); break; }
      seg.push_back(coded.substr(b, e - b));
      b = e + 1;
    }
    if (!seg.empty() && seg.back().empty()) seg.pop_back();
    words.clear();
    var_texts.clear();
    if (seg.size() >= (size_t)kWordListSegments) {
      const size_t ntmpl = seg.size() - kWordListSegments;
      words.assign(seg.end() - kWordListSegments, seg.end());
      var_texts.assign(seg.begin(), seg.begin() + ntmpl);
      size_t off = 0;
      for (int k = 0; k < 8; ++k) {
        var_off[k] = off;
        off += F.kind[k].var.size();
      }
      var_off[8] = off;
    }
  }
  const std::string& w(int i) const {
    static const std::string none;
    return i >= 0 && i < (int)words.size() ? words[i] : none;
  }
  void page_start(int idx) {
    page = idx;
    tail.clear();
    suffix.clear();
    row.clear();
    int ri = rec_index(idx);
    if (ri < 0 || words.empty()) return;
    const Record& r = recs[ri];
    if (r.tw > 0) suffix += w(52 + r.tw - 1);
    suffix += w(81 + 7);  // ", "
    suffix += w(r.state);
    // context row: '#', phrase, ' ', kind word, [type word], state, '\n'
    static const int tw_kind[17] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, 68, 69, 70, 71, 72, 73, 71, 74};
    row = "#";
    row += w(75);
    row += ' ';
    if (r.kind >= 1 && r.kind <= 6) row += w(68 + r.kind - 1);
    else if (r.tw >= 1 && r.tw <= 8) {
      std::string t = w(52 + r.tw - 1);
      if (!t.empty() && t[0] == ' ') t.erase(0, 1);
      row += t;
    } else if (r.tw >= 9) row += w(tw_kind[r.tw]);
    if (r.kind != 0 && r.tw >= 1 && r.tw <= 8) row += w(52 + r.tw - 1);
    // one blank in front of the state; none more when no kind or type word was written (as
    // cmix-neif-2.0 src/census_block.h KontextZeile; was "#census  <state>" until w252)
    if (row.size() > w(75).size() + 2) row += " ";
    row += w(r.state);
    row += "\n";
  }
  const std::string* val(int pg, int field) const {
    int ri = rec_index(pg);
    if (ri < 0) return nullptr;
    const Record& r = rec(ri);
    for (size_t s = 0; s < r.labels.size(); ++s)
      if (r.labels[s] == field) return &r.vals[s];
    return nullptr;
  }
  static bool dms(const std::string& dec, long& D, long& M, long& S, bool& neg) {
    // total seconds rounded half up from the decimal string, in integers
    size_t i = 0;
    neg = !dec.empty() && dec[0] == '-';
    if (neg) i = 1;
    long ip = 0, fp = 0, scale = 1;
    bool point = false;
    for (; i < dec.size(); ++i) {
      char c = dec[i];
      if (c == '.') { if (point) return false; point = true; continue; }
      if (c < '0' || c > '9') return false;
      if (!point) ip = ip * 10 + (c - '0');
      else if (scale < 1000000000L) { fp = fp * 10 + (c - '0'); scale *= 10; }
    }
    long long num = (long long)ip * scale + fp;  // value * scale
    long long sec = (num * 3600 * 2 + scale) / (2 * (long long)scale);
    D = (long)(sec / 3600);
    M = (long)(sec % 3600 / 60);
    S = (long)(sec % 60);
    return true;
  }
  // appends "D<deg>M<apos>S<quot> <hemisphere word>"
  void dms_text(std::string& o, long D, long M, long S, int word, const std::string& dg) const {
    o += std::to_string(D);
    o += dg;
    o += std::to_string(M);
    o += apos;
    o += std::to_string(S);
    o += quot;
    o += ' ';
    o += w(word);
  }
  // the computed coordinate sentence part "D°M'S" North, D°M'S" West (lat, lon)"; the
  // hemisphere words are segments 77..80 of the word list (North, South, East, West)
  bool coord_text(int pg, std::string& o, const std::string& comma, const std::string& open,
                  const std::string& close, int hemi, const std::string& dg) const {
    const std::string* la = val(pg, F_LAT);
    const std::string* lo = val(pg, F_LON);
    if (!la || !lo) { la = val(pg, F_MLAT); lo = val(pg, F_MLON); }
    if (!la || !lo) return false;
    long D1, M1, S1, D2, M2, S2;
    bool n1, n2;
    if (!dms(*la, D1, M1, S1, n1) || !dms(*lo, D2, M2, S2, n2)) return false;
    dms_text(o, D1, M1, S1, hemi + (n1 ? 1 : 0), dg);
    o += comma;
    dms_text(o, D2, M2, S2, hemi + (n2 ? 3 : 2), dg);
    o += open;
    o += *la;
    o += comma;
    o += *lo;
    o += close;
    return true;
  }
  std::string page_byte(uint8_t b) {
    if (page < 0 || words.empty() || rec_index(page) < 0) return std::string();
    tail += (char)b;
    if (tail.size() > 256) tail.erase(0, tail.size() - 64);
    const std::string& anchor = w(76);
    size_t al = anchor.size() + 1;
    if (anchor.empty() || tail.size() < al || tail.back() != ' ' ||
        tail.compare(tail.size() - al, anchor.size(), anchor) != 0)
      return std::string();
    std::string o;
    if (!coord_text(page, o, ", ", " (", ")", 77, deg_loc)) return std::string();
    o += '$';
    o += anchor;
    o += ' ';
    tail.clear();
    n_inj += (long)o.size();
    return o;
  }
};

CensusAutomaton::CensusAutomaton(PageMetaFn m, void* ctx) : p_(new Impl(m, ctx)) {}

// Decoder of the census line for template_restore: the automaton's own parser and number-coder
// mirror, without injections (one line grammar in the program instead of two).
bool AutomatonAccess::decode_line(const std::string& line, FormsDef& F, std::vector<Record>& recs) {
  CensusAutomaton a;
  CensusAutomaton::Impl& I = *a.p_;
  I.quiet = true;
  a.metadata_end();
  for (size_t i = 0; i < line.size(); ++i) {
    if (I.ph == CensusAutomaton::Impl::DONE || I.ph == CensusAutomaton::Impl::FAILED) return false;
    I.observe((uint8_t)line[i]);
  }
  if (!I.finished || I.failed) return false;
  F = std::move(I.F);
  recs = std::move(I.recs);
  return true;
}
CensusAutomaton::~CensusAutomaton() {}
void CensusAutomaton::metadata_end() {
  if (p_->ph == Impl::IDLE) { p_->ph = Impl::MAGIC; p_->magic_i = 0; }
}
void CensusAutomaton::observe(uint8_t b) { p_->observe(b); }
bool CensusAutomaton::block_ready() const { return p_->ready; }
const std::string& CensusAutomaton::block() const { return p_->block; }
bool CensusAutomaton::block_to_transformer() const { return false; }
void CensusAutomaton::take_block() {
  p_->n_inj += (long)p_->block.size();
  p_->block.clear();
  p_->ready = false;
}
bool CensusAutomaton::active() const {
  return p_->ph != Impl::IDLE && p_->ph != Impl::DONE && p_->ph != Impl::FAILED;
}
bool CensusAutomaton::line_finished() const { return p_->finished; }
bool CensusAutomaton::line_failed() const { return p_->failed; }
bool CensusAutomaton::next_mask(bool allowed[256]) const { return p_->next_mask(allowed); }
float CensusAutomaton::override_prob(int bitctx, float p_cm) const { return p_->override_prob(bitctx, p_cm); }
bool CensusAutomaton::has_record(int page) const { return p_->rec_index(page) >= 0; }
char CensusAutomaton::kind_letter(int page) const {
  int i = p_->rec_index(page);
  return i < 0 ? 0 : kKindLetters[p_->recs[i].kind];
}
const std::string* CensusAutomaton::value(int page, int field) const { return p_->val(page, field); }
const std::string* CensusAutomaton::werte(int page) const {
  int i = p_->rec_index(page);
  return i < 0 ? nullptr : &p_->werte[i];
}
void CensusAutomaton::slot3_done(const std::string& coded) { p_->slot3(coded); }
void CensusAutomaton::page_start(int idx) { p_->page_start(idx); }
const std::string& CensusAutomaton::title_suffix() const { return p_->suffix; }
const std::string& CensusAutomaton::context_row() const { return p_->row; }
std::string CensusAutomaton::page_byte(uint8_t b) { return p_->page_byte(b); }
void CensusAutomaton::set_coded_marks(const std::string& deg, const std::string& apos,
                                      const std::string& quot) {
  p_->deg = deg;
  p_->deg_loc = deg;
  p_->apos = apos;
  p_->quot = quot;
}
void CensusAutomaton::set_located_deg(const std::string& deg) { p_->deg_loc = deg; }
int CensusAutomaton::field_id(const char* name) {
  for (int f = 0; f < F_COUNT; ++f)
    if (!strcmp(kFieldNames[f], name)) return f;
  return -1;
}

std::string CensusAutomaton::page_row(int page) const {
  const std::string* pop = p_->val(page, F_POP);
  if (!pop || pop->empty()) pop = p_->val(page, F_POP_I);
  const std::string* tot = p_->val(page, F_TOT_KM);
  std::string o;
  if (pop) o += *pop;
  if (tot) { if (!o.empty()) o += ' '; o += *tot; }
  return o;
}

// Appends value v followed by the coded unit pieces "<unit>" or " (<v2><unit2>)".
// The value block as a sentence program over the forty coded pieces (SPEC 5 "Value block"):
// 0x80+i piece i; VQ_IF f g n: skip n bytes unless field f (else g) has a value; VQ_V f g: the
// value; VQ_KIND kind word; VQ_POPH population head; VQ_LIST households/families/housing
// units joined by ", with ", ", " and " and "; VQ_PAIR v mi u1 u2: "v<u1> (mi<u2>)"; VQ_LW the
// land / water part; VQ_LOC the location sentence. Generated: field numbers as in kFieldNames.
enum { VQ_IF = 1, VQ_V, VQ_KIND, VQ_POPH, VQ_LIST, VQ_PAIR, VQ_LW, VQ_LOC };
static const uint8_t kValueProg[] = {1, 2, 1, 6, 4, 2, 2, 1, 5, 137, 1, 14, 255, 19, 138, 3, 139, 6, 14, 15, 12, 13, 7, 1, 20, 21, 5, 135, 2, 20, 21, 145, 137, 1, 22, 255, 7, 146, 6, 22, 23, 19, 20, 137, 8, 1, 55, 255, 21, 153, 2, 55, 255, 1, 56, 255, 4, 154, 2, 56, 255, 1, 54, 255, 4, 155, 2, 54, 255, 137};

std::string CensusAutomaton::value_block(int page, const std::string& name) const {
  const Impl& I = *p_;
  int ri = I.rec_index(page);
  if (ri < 0 || I.words.empty()) return std::string();
  const Record& r = I.rec(ri);
  auto P = [&](int i) -> const std::string& { return I.w(81 + i); };
  auto V = [&](int f, int g) -> const std::string* {
    const std::string* v = I.val(page, f);
    if ((!v || v->empty()) && g != 0xFF) v = I.val(page, g);
    return v && !v->empty() ? v : nullptr;
  };
  auto pair = [&](std::string& o, const std::string* v, const std::string* mi, int u1, int u2) {
    o += *v;
    o += P(u1);
    if (mi) {
      o += P(22);
      o += *mi;
      o += P(u2);
      o += P(24);
    }
  };
  const std::string& kind = P(32 + r.kind);  // county, city, ..., community (x)
  std::string o;
  const uint8_t* q = kValueProg;
  const uint8_t* end = q + sizeof kValueProg;
  while (q < end) {
    int op = *q++;
    if (op >= 0x80) { o += P(op - 0x80); continue; }
    switch (op) {
      case VQ_IF:
        if (!V(q[0], q[1])) q += q[2];
        q += 3;
        break;
      case VQ_V: o += *V(q[0], q[1]); q += 2; break;
      case VQ_KIND: o += kind; break;
      case VQ_POPH:
        if (r.kind == 0) o += P(0);
        else { o += P(1); o += kind; o += P(2); }
        break;
      case VQ_LIST: {
        const std::string* parts[3] = {V(F_HH, F_HH2), V(F_FAM, 0xFF), V(F_HU, 0xFF)};
        int np = 0, k = 0;
        for (auto* x : parts) np += x != nullptr;
        for (int i = 0; i < 3; ++i) {
          if (!parts[i]) continue;
          o += k == 0 ? P(3) : k + 1 == np ? P(8) : P(7);
          o += *parts[i];
          o += P(4 + i);
          ++k;
        }
        break;
      }
      case VQ_PAIR: pair(o, V(q[0], 0xFF), V(q[1], 0xFF), q[2], q[3]); q += 4; break;
      case VQ_LW: {
        const std::string* l = V(F_LAND_KM, 0xFF);
        const std::string* wk = V(F_WAT_KM, 0xFF);
        if (l || wk) o += P(14);
        if (l) { pair(o, l, V(F_LAND_MI, 0xFF), 12, 13); o += P(15); }
        if (wk) {
          if (l) o += P(7);
          pair(o, wk, V(F_WAT_MI, 0xFF), 12, 13);
          o += P(16);
        }
        break;
      }
      case VQ_LOC: {
        std::string loc = " ";
        loc += name;
        loc += P(21);
        if (I.coord_text(page, loc, P(7), P(22), P(23), 81 + 28, I.deg)) o += loc;
        break;
      }
    }
  }
  return o;
}

long CensusAutomaton::stat_line_bytes() const { return p_->n_line; }
long CensusAutomaton::stat_injected() const { return p_->n_inj; }

int CensusAutomaton::kind_index(int page) const {
  int i = p_->rec_index(page);
  return i < 0 ? 8 : p_->recs[i].kind;
}

int CensusAutomaton::state_index_of(int page) const {
  int i = p_->rec_index(page);
  return i < 0 ? 52 : p_->recs[i].state;
}

static int64_t parse_census_num100(const std::string* s) {
  if (!s || s->empty()) return -1;
  int64_t v = 0;
  int frac = -1;
  bool any = false;
  for (char c : *s) {
    if (c == ',') continue;
    if (c == '.') { if (frac >= 0) break; frac = 0; continue; }
    if (c < '0' || c > '9') return -1;
    any = true;
    if (frac < 0) { if (v < 1000000000LL) v = v * 10 + (c - '0'); }
    else if (frac < 2) { v = v * 10 + (c - '0'); ++frac; }
    else if (c > '0' && v == 0) v = 1;
  }
  if (!any) return -1;
  while (frac < 2) { v *= 10; frac = frac < 0 ? 1 : frac + 1; }
  return v;
}

uint64_t CensusAutomaton::extra_meta(int page) const {
  const Impl& I = *p_;
  int ri = I.rec_index(page);
  if (ri < 0) return 0;
  const Record& rec = I.rec(ri);
  auto N = [&](Field f) { return parse_census_num100(I.val(page, f)); };
  int64_t pop = N(F_POP);
  if (pop < 0) pop = N(F_POP_I);
  int64_t dens = N(F_DENS_MI);
  if (dens < 0 && pop >= 0) {
    int64_t mi = N(F_TOT_MI);
    if (mi > 0) {
      dens = pop * 100 / mi;
    } else {
      int64_t km = N(F_TOT_KM);
      if (km > 0) dens = pop * 259 / km;
    }
  }
  int64_t wat = N(F_WAT_PCT);
  if (wat < 0) wat = N(F_WAT_KM);
  int64_t inc = N(F_INC_HH);
  int64_t r0 = N(F_R0);
  int64_t hh = N(F_HH);
  if (hh <= 0) hh = N(F_HH2);
  int64_t fam = N(F_FAM);

  uint8_t pop_b = pop < 50000 ? 0 : pop < 250000 ? 1 : pop < 1500000 ? 2 : 3;
  uint8_t den_b = dens < 5000 ? 0 : dens < 50000 ? 1 : dens < 200000 ? 2 : 3;
  uint8_t prof = uint8_t(pop_b | (den_b << 2) | (wat > 0 ? 16 : 0) |
                         (inc >= 3500000 ? 32 : 0) | (r0 >= 9000 ? 64 : 0) |
                         (hh > 0 && fam >= 0 && fam * 100 >= hh * 70 ? 128 : 0));
  int kr = record_county(rec);
  uint16_t ch = kr >= 0 ? uint16_t(((uint32_t(kr) * 2654435761u) >> 16) | 1u) : 0;
  uint64_t out = uint64_t(prof) | (uint64_t(ch) << 8);
  if (rec.state >= 0 && rec.state < 52) {
    const char* pc = postal_code(rec.state);
    out |= (uint64_t(uint8_t(pc[0])) << 24) | (uint64_t(uint8_t(pc[1])) << 32);
  }
  return out;
}

std::string CensusAutomaton::rec_values_packed(int page) const {
  std::string out;
  const Impl& I = *p_;
  int ri = I.rec_index(page);
  if (ri < 0) return out;
  for (const std::string& v : I.rec(ri).vals) {
    if (v.size() < 2 || v.size() > 16) continue;
    bool ok = true;
    for (char c : v) {
      if (!((c >= '0' && c <= '9') || c == '.' || c == ',')) { ok = false; break; }
    }
    if (ok) { out += v; out += '\0'; }
  }
  return out;
}

// DECISION (w107/w124): pack the stub's 0x01/0x02 segment layout together with the last skipped
// == Heading == and last skipped expandable template unit (WRT-aware: expands 0x0C 0x06 title,
// 0x0C 0x07 0x01 -> 0x08 postal, retains unescaped 0x06/0x07 WRT case flags and 0x02/0x03 slot
// placeholders for runtime replay in PageForm, fills numeric r.vals, tail-capped at 128 B on an
// ASCII delimiter so multi-byte WRT codes are never split).
std::string CensusAutomaton::stub_plan(int page, const std::string& coded_short_title) const {
  std::string out;
  const Impl& I = *p_;
  int ri = I.rec_index(page);
  if (ri < 0) return out;
  const Record& r = I.rec(ri);
  const int k = r.kind;
  const auto& kf = I.F.kind[k];
  const bool have_vt = I.var_off[k + 1] <= I.var_texts.size();
  std::string name_coded = coded_short_title;
  if (r.tw > 0) name_coded += I.w(52 + r.tw - 1);
  const std::string& state_coded = I.w(r.state);
  std::string last_head, last_unit;
  size_t val_idx = 0;
  const size_t n = r.inst.size();
  for (size_t g = 0; g <= n; ++g) {
    if (g < r.gaps.size() && r.gaps[g]) {
      int tp = g == 0 ? 0 : (r.inst[g - 1].first + 1);
      out += char(tp > 63 ? 63 : tp);
      out += last_head;
      out += '\0';
      if (last_unit.size() > 128) {
        size_t off = last_unit.size() - 128;
        while (off < last_unit.size() && (uint8_t)last_unit[off] > 0x20) ++off;
        out.append(last_unit, off, std::string::npos);
      } else {
        out += last_unit;
      }
      out += '\0';
      last_head.clear();
      last_unit.clear();
    }
    if (g < n) {
      int pos = r.inst[g].first;
      int var = r.inst[g].second;
      int vi = kf.first[pos] + var;
      const VariantDef& vd = kf.at(pos, var);
      if (have_vt && vi >= 0 && (size_t)vi < kf.var.size()) {
        const std::string& vt = I.var_texts[I.var_off[k] + (size_t)vi];
        uint8_t ns = 0;
        bool has_ph = false;
        for (size_t j = 0; j < vt.size(); ++j) {
          uint8_t ch = (uint8_t)vt[j];
          if (ch == 0x0C && j + 1 < vt.size()) {
            uint8_t n1 = (uint8_t)vt[j + 1];
            if (n1 == 0x06) { has_ph = true; ++j; }
            else if (n1 == 0x07 && j + 2 < vt.size()) { has_ph = true; j += 2; }
            else ++j;
          } else if (ch == 0x02) {
            ++ns;
            has_ph = true;
          } else if (ch == 0x01 || ch == 0x03 || ch == 0x04 || ch == 0x05) {
            has_ph = true;
          }
        }
        // In WRT frozen stream form, '=' is 0x4D.
        const bool is_head = !has_ph && vt.size() >= 6 && vt.size() <= 40 &&
                             (uint8_t)vt[0] == 0x4D && (uint8_t)vt[1] == 0x4D;
        if (is_head) {
          last_head = vt;
          last_unit.clear();
        } else {
          std::string exp;
          bool ok = !vt.empty();
          size_t lv = 0;
          for (size_t j = 0; j < vt.size() && ok; ++j) {
            uint8_t ch = (uint8_t)vt[j];
            if (ch == 0x0C && j + 1 < vt.size()) {
              uint8_t n1 = (uint8_t)vt[j + 1];
              if (n1 == 0x06) {
                exp += name_coded;
                exp += I.w(81 + 7);
                exp += state_coded;
                ++j;
              } else if (n1 == 0x07 && j + 2 < vt.size()) {
                if ((uint8_t)vt[j + 2] == 0x01) {
                  exp += '\x08';  // expanded via dic in PageForm
                  j += 2;
                } else {
                  ok = false;
                }
              } else {
                exp += char(ch);
                exp += char(n1);
                ++j;
              }
            } else if (ch == 0x01) {
              if (lv >= vd.labels.size() || val_idx + lv >= r.vals.size() ||
                  vd.labels[lv] == F_KREIS) {
                ok = false;
                break;
              }
              const std::string& v = r.vals[val_idx + lv++];
              if (v.empty()) { ok = false; break; }
              for (char vc : v) {
                if (!((vc >= '0' && vc <= '9') || vc == '.' || vc == ',' || vc == '-')) {
                  ok = false;
                  break;
                }
              }
              if (ok) exp += v;
            } else if (ch == 0x04) {
              exp += name_coded;
            } else if (ch == 0x05) {
              exp += state_coded;
            } else if (ch == 0x00 || ch == 0x08) {
              ok = false;
            } else {
              exp += char(ch);
            }
          }
          if (ns > 0) {
            last_head.clear();
            last_unit.clear();
            const char tag = char(0x80 | (pos > 63 ? 63 : pos));
            for (uint8_t s = 0; s < ns; ++s) { out += tag; out += '\0'; out += '\0'; }
          }
          if (ok && !exp.empty()) last_unit = std::move(exp);
        }
      }
      val_idx += vd.labels.size();
    }
  }
  return out;
}

}  // namespace census
