// page_form.cpp -- the page-form automata of the driver (SPEC 11 "The gate", "Stream bytes"
// steps 4-14, "The prompt system"): gate zone 3, stream-head document breaks, redirect merging,
// page rows, synonyms, census text, heading reminders, forced title prefixes, rule view.
//
// Readers (pages::MetaUnit, RedirectTable, AliasTable) are private instances fed from the
// stream bytes this driver sees, so the driver needs no outside ordering guarantees; they cost
// a few ns per byte.
//
// Link context (z3): link_ctx.cpp; computed values: computed.cpp; census: through CensusFeed
// (tfdriver/census_feed.h adapts the census automaton); comment_tag: the day bytes of the
// contributor block (Driver::Impl::tag_bytes).
//
// Block marks (SPEC 11 page rows, line 3; w151).  The original names blocks of ITS article order
// through a stamped table of page ranges and words.  Ours: class marks from the head line's class
// bounds ("#{disambig}", "#{geodis}", "#{hndis}", "#[census]" on census-block pages without a
// record), and topic marks for normal articles derived causally from the category words of the
// pages just coded (topic_marks.h): no table, no header bytes, both sides compute the same.
// DECISION (w201): the topic marks are compiled out (-DTFDRIVER_TOPIC_MARKS brings them back).  With the
// original's article order (w175) and its page number in the index row (w180), the index already tells the
// weights the topic; on three 30 MB shards of that order (transformer on) the topic marks cost +724 / +94 /
// +402 B (late half +324 / +23 / +188 B), about +10 KB on enwik9 (work/w201/NOTES.md).  The class marks stay.
#include <cstdio>
#include <cstdlib>

#include "computed.h"
#include "impl.h"
#include "page_form.h"
#ifdef TFDRIVER_TOPIC_MARKS
#include "topic_marks.h"
#endif

namespace tfdriver {

namespace {
bool IsRedirectKind(pages::RedirectTable::Kind k) {
  using K = pages::RedirectTable;
  return k == K::kDrop || k == K::kLower || k == K::kUpper || k == K::kSoft;
}
// Decimal digits of v into p (no terminator); returns the length.
int Decimal(uint64_t v, char* p) {
  char t[24];
  int k = 0;
  do {
    t[k++] = char('0' + int(v % 10));
    v /= 10;
  } while (v);
  for (int i = 0; i < k; i++) p[i] = t[k - 1 - i];
  return k;
}
}  // namespace

// ------------------------------------------------------------------------------- RuleView
// SPEC 4 "The rule view": readers see the text as it was before the reversible rule stages.
// Before the rule region (the first `anchor_count` page anchors behind the text start) the view
// is the identity.  At the anchor that ends the region the online decoder chain is created and
// fed every later page byte; Feed returns the original bytes it releases ("Frei").
class RuleView {
 public:
  RuleView(const dict::Dictionary* d, uint64_t anchor_count, bool on)
      : d_(d), count_(anchor_count), on_(on && d) {}
  void Feed(uint8_t b, bool at_anchor, dict::Bytes* out) {
    out->clear();
    if (dec_) {
      if (!dec_->Push(&b, 1)) {  // a malformed stream: fall back to the identity view
        dec_.reset();
        broken_ = true;
        out->push_back(b);
        return;
      }
      *out = dec_->Take();
      return;
    }
    out->push_back(b);
    if (at_anchor && on_ && !broken_ && ++anchors_ == count_) {
      // Decision: the chain starts empty behind the anchor (start 0 of its own input); the
      // title stage then needs the anchor to recognise the next title line, so the anchor is
      // pushed first and its copied output discarded.
      dict::RuleOptions o;
      const dict::Bytes a = dict::PageAnchor(*d_);
      dec_.reset(new dict::RuleDecoder(*d_, a.size(), o));
      dec_->Push(a.data(), a.size());
      (void)dec_->Take();
    }
  }

 private:
  const dict::Dictionary* d_;
  uint64_t count_, anchors_ = 0;
  bool on_, broken_ = false;
  std::unique_ptr<dict::RuleDecoder> dec_;
};

// ------------------------------------------------------------------------------- PageForm
struct PageForm::Impl {
  Driver::Impl* m;
  const Features& f;
  const dict::Dictionary* dic;
  CensusFeed* census;
  uint64_t rule_anchor_count;
  // forced title prefixes (Config::forced): up to 16 ranges with prefixes of up to 15 bytes
  // (the original has 4 ranges of 3..7 bytes); further entries are ignored, which only means
  // those bytes are coded instead of forced
  struct Forced {
    uint32_t first, last;
    uint8_t n, b[15];
  } forced[16];
  int n_forced = 0;
  pages::StreamConfig sc;
  pages::MetaUnit mu;
  pages::RedirectTable rt;
  pages::AliasTable at;
  RuleView rv;
  std::unique_ptr<LinkContext> lc;  // z3
  Computed comp;
  uint8_t rd_line[16];  // "#rd" + LF, stream form
  int rd_n = 0;
  uint8_t img_pfx[16];  // "Image:" in stream form: the forced title prefix of the image block
  int img_n = 0;
  // w151 block marks (BlockMark below).  Measured on T2t (work/w151/NOTES.md): topic window 4
  // pages, word shared by >= 2 of them, df cap 1/16 of the pages (windows 2/6/8, cmin 3, cap 1/8
  // and the original's topic vocabulary as a filter were equal or worse; a constant word loses).
#ifndef TFDRIVER_NO_BLOCK_MARKS
  static constexpr bool kBlockMarks = true;
#else
  static constexpr bool kBlockMarks = false;
#endif
#ifdef TFDRIVER_TOPIC_MARKS
  static constexpr int kTopicWindow = 4, kTopicCmin = 2, kTopicDfDiv = 16;
  TopicMarks tm;
#endif
  uint8_t cls_w[4][16];  // "#{disambig}" "#{geodis}" "#{hndis}" "#[census]" + LF, stream form
  int cls_n[4] = {0, 0, 0, 0};
  uint64_t n_topic = 0, n_class = 0;

  uint64_t nbytes = 0;
  int cur_zone = 0;  // zone of the byte being processed
  int p0 = 0;        // title of page 0 in zone 3: 1 inside it, 2 the byte behind its LF
  bool pages_started = false;
  size_t page = 0;
  // running page
  bool in_title = false, title_valid = false, page_redirect = false, no_prompt = false;
  uint8_t title[64];  // stream bytes of the title line (the first 64)
  size_t title_len = 0;
  int heading_no = 0;
  uint64_t cuts_at_page = 0;
  uint8_t last1 = 0, last2 = 0;
  // synonym set for the alias context
  bool syn_ready = false;
  uint64_t syn_title_key = 0;
  uint64_t syn_keys[4];
  int syn_n = 0;
  bool at_closed_now = false;  // a title closed in `at` with this stream byte
  // census-block state (w107/w124)
  bool in_cen_fw = false;
  std::string stub_plan, rec_vals;
  size_t stub_pos = 0;
  bool stub_in_tail = false;
  uint8_t stub_rpos = 0, prev_cen_region = 0;
  struct S64 {
    uint8_t n;
    uint8_t b[64];
  };
  S64 cur_slot = {}, last_slot = {};
  char cur_num[16], conv_str[20], cen_postal[2] = {};
  uint8_t cur_num_n = 0, conv_str_n = 0, prev_nd1 = 0, prev_nd2 = 0;
  double prev_num_val = -1.0;
  int prev_num_unit = 0, since_num = 99;
  struct StateRing {
    uint8_t buf[8192];
    uint16_t head[512];
    uint16_t prev[8192];
    uint32_t wpos;
  };
  struct KindRing {
    uint8_t buf[16384];
    uint16_t head[1024];
    uint16_t prev[16384];
    uint32_t wpos;
  };
  struct CensusAux {
    StateRing sr[53];
    KindRing kr[9];
    S64 mru[53][4];
  };
  CensusAux* cen_aux = nullptr;
  // scratch blocks
  TokBuf post, link;

  ~Impl() { std::free(cen_aux); }

  void EnsureAux() {
    if (cen_aux) return;
    cen_aux = static_cast<CensusAux*>(std::malloc(sizeof(CensusAux)));
    if (!cen_aux) std::abort();
    std::memset(cen_aux, 0xFF, sizeof(CensusAux));
    for (int s = 0; s < 53; ++s) cen_aux->sr[s].wpos = 0;
    for (int k = 0; k < 9; ++k) cen_aux->kr[k].wpos = 0;
    std::memset(cen_aux->mru, 0, sizeof(cen_aux->mru));
  }

  static void RingStep(uint8_t* buf, uint16_t* head, uint16_t* prev, uint32_t& wpos,
                       bool is_kind, uint32_t p210, pred::GateCtx& gate) {
    const uint8_t old_prev2 = uint8_t(p210 >> 16), old_prev1 = uint8_t(p210 >> 8), byte = uint8_t(p210);
    const uint32_t rmask = (8192u << is_kind) - 1u;
    const uint32_t h = (uint32_t(old_prev2) * 131u + uint32_t(old_prev1) * 31u + byte) & ((512u << is_kind) - 1u);
    if ((!is_kind || gate.cen_match_kind == 0) && wpos >= (8u + 2u * is_kind) && byte != 0x01 && byte != 0x02) {
      const uint32_t min_d = 4u + 2u * is_kind;
      uint16_t idx = head[h];
      int best_l = 0;
      uint8_t best_b = 0;
      for (int step = 0; step < 8 && idx != 0xFFFF; ++step) {
        const uint32_t dist = (wpos - uint32_t(idx)) & rmask;
        if (dist >= min_d && dist <= rmask - 10u - 3u * is_kind && (wpos > rmask || uint32_t(idx) < wpos) &&
            buf[idx] == byte && buf[(idx - 1) & rmask] == old_prev1 && buf[(idx - 2) & rmask] == old_prev2) {
          int l = 3;
          while (l < 7 && buf[(idx - l) & rmask] == buf[(wpos - l) & rmask]) ++l;
          if (l > best_l) { best_l = l; best_b = buf[(idx + 1) & rmask]; }
        }
        idx = prev[idx];
      }
      if (best_l >= 4 + int(is_kind)) {
        gate.cen_match_kind = 2;
        gate.cen_match_len = uint8_t(best_l);
        gate.cen_match_byte = best_b;
      }
    }
    const uint16_t wp = uint16_t(wpos & rmask);
    buf[wp] = byte;
    prev[wp] = head[h];
    head[h] = wp;
    ++wpos;
  }

  Impl(Driver::Impl* mm, const Config& c)
      : m(mm),
        f(mm->f),
        dic(c.dict),
        census(c.census),
        rule_anchor_count(c.rule_anchor_count),
        sc(MakeStream(c)),
        mu(sc),
        rt(sc, c.marks),
        at(sc),
        rv(c.dict, c.rule_anchor_count, c.f.rule_view) {
    for (const ForcedPrefix& fp : c.forced) {
      if (n_forced == 16 || fp.prefix.size() > sizeof(forced[0].b)) continue;
      Forced& x = forced[n_forced++];
      x.first = fp.first;
      x.last = fp.last;
      x.n = uint8_t(fp.prefix.size());
      std::memcpy(x.b, fp.prefix.data(), fp.prefix.size());
    }
    if (f.link_context) lc.reset(new LinkContext(22));
    comp.Init(dic);
    RdLine();
    if (census) SetCensusHook(at, 0);
  }

  // "#rd" + LF and "Image:" in stream form (need the word list: rebuilt by DictionaryReady)
  void RdLine() {
    static const dict::Dictionary empty;
    const dict::Bytes rd = dict::WrtEncodeBody(std::string("#rd\n"), dic ? *dic : empty);
    rd_n = 0;
    if (rd.size() <= sizeof(rd_line)) {
      rd_n = int(rd.size());
      std::memcpy(rd_line, rd.data(), rd.size());
    }
    const dict::Bytes im = dict::WrtEncodeBody(std::string("Image:"), dic ? *dic : empty);
    img_n = 0;
    if (im.size() <= sizeof(img_pfx)) {
      img_n = int(im.size());
      std::memcpy(img_pfx, im.data(), im.size());
    }
    // w151: the class marks and the topic-word reader need the word list
    static const char* kCls[4] = {"#{disambig}\n", "#{geodis}\n", "#{hndis}\n", "#[census]\n"};
    for (int i = 0; i < 4; i++) {
      const dict::Bytes b = dict::WrtEncodeBody(std::string(kCls[i]), dic ? *dic : empty);
      cls_n[i] = b.size() <= sizeof(cls_w[i]) ? int(b.size()) : 0;
      if (cls_n[i]) std::memcpy(cls_w[i], b.data(), b.size());
    }
#ifdef TFDRIVER_TOPIC_MARKS
    if (kBlockMarks) tm.Init(dic, kTopicWindow, kTopicCmin, kTopicDfDiv);
#endif
  }

  // w151: the block-mark row (SPEC 11 page rows, line 3) of the running page; false if none.
  // Not in the redirect block (it has "#rd"), not on census pages with a record (they have
  // the census context row, as in the original), not in the image and project blocks.
  bool BlockMark(TokBuf* out, bool census_rec) {
    if (!kBlockMarks || !mu.head().valid || page < mu.head().redirect_block || census_rec) return false;
    const pages::ClassBounds& b = mu.head().bounds;
    int cls = -1;
    if (page >= b.name) cls = 2;
    else if (page >= b.geo) cls = 1;
    else if (page >= b.disambig) cls = 0;
    else if (page >= b.census && page < b.image) cls = 3;
    if (cls >= 0) {
      if (!cls_n[cls]) return false;
      out->bytes(cls_w[cls], size_t(cls_n[cls]));
      ++n_class;
      return true;
    }
#ifdef TFDRIVER_TOPIC_MARKS
    if (!tm.on() || page < b.normal || page >= b.census) return false;
    uint8_t w[5];
    const int n = tm.Word(w);
    if (!n) return false;
    out->push(TokenOf(sb::kHash));
    out->bytes(w, size_t(n));
    out->push(TokenOf(sb::kLf));
    ++n_topic;
    return true;
#else
    return false;
#endif
  }

  // The census suffix hook of the alias table: a plain function pointer + context (current
  // src/pages) or, in older trees, a std::function.
  static std::string CensusSuffix(void* ctx) {
    Impl* p = static_cast<Impl*>(ctx);
    return p->census->TitleSuffix(int(p->page));
  }
  template <class T>
  auto SetCensusHook(T& t, int) -> decltype(t.census_ctx = nullptr, void()) {
    t.census_suffix = &CensusSuffix;
    t.census_ctx = this;
  }
  template <class T>
  void SetCensusHook(T& t, long) {
    Impl* p = this;
    t.census_suffix = [p]() { return CensusSuffix(p); };
  }

  static pages::StreamConfig MakeStream(const Config& c) {
    pages::StreamConfig s = c.stream;
    if (s.separator == "  </page>\n") {  // default: take the WRT image of the dictionary
      static const dict::Dictionary empty;
      dict::Bytes a = dict::PageAnchor(c.dict ? *c.dict : empty);
      s.separator.assign(a.begin(), a.end());
      s.pipe = sb::kPipe;
      s.colon = sb::kColon;
      s.cap_flag = sb::kCap;
    }
    return s;
  }

  // One row of bytes (+ LF) into tmp: tokens, bytes outside the frozen set dropped.
  static void Row(TokBuf* tmp, const void* p, size_t n) {
    tmp->n = 0;
    tmp->bytes(p, n);
    tmp->push(TokenOf(sb::kLf));
  }

#ifndef TFDRIVER_NO_DISAMBIG_CUE
  // The header identifies disambiguation pages before their titles. Spell
  // the cue with the active dictionary so it uses the article's alphabet.
  bool DisambiguationRow(TokBuf* out, const char* text) const {
    if (!dic || page < mu.head().bounds.disambig || page >= mu.pages()) return false;
    const auto words = dict::WrtEncodeBody(std::string(text), *dic);
    out->bytes(words.data(), words.size());
    return true;
  }
#endif

  // SPEC 11 "Page rows in front of the title".
  void PageRows(TokBuf* out) {
    out->n = 0;
    if (!f.page_rows || page >= mu.pages()) return;  // behind the last page: no record
    if (page < mu.head().redirect_block) out->bytes(rd_line, size_t(rd_n));
    const bool census_rec = census && census->HasRecord(int(page));
    if (census_rec) {
      const std::string ctx = census->ContextRow(int(page));
      if (!ctx.empty()) {
        out->bytes(ctx.data(), ctx.size());
        out->push(TokenOf(sb::kLf));
      }
    }
    const bool marked = BlockMark(out, census_rec);
#ifndef TFDRIVER_NO_DISAMBIG_CUE
    // the class mark takes the place of the w102 cue (measured: mark alone >= mark + cue)
    if (!marked) DisambiguationRow(out, "{{disambig}}\n");
#endif
    TokBuf& tmp = link;  // free at this point
    char d[24];
    int used = 0;
    for (int r = 0; r < 4; r++) {
      if (r == 0) {
        Row(&tmp, d, size_t(Decimal(pages::meta_page_index(mu.head(), page), d)));
      } else if (r == 1) {
        if (census_rec) {
          const std::string pr = census->PageRow(int(page));
          Row(&tmp, pr.data(), pr.size());
        } else {
          Row(&tmp, d, size_t(Decimal(mu.page_id(page), d)));
        }
      } else if (r == 2) {
        const std::string_view c = mu.contributor(page);
        Row(&tmp, c.data(), c.size());
      } else {
        const std::string dt = mu.date(page);
        Row(&tmp, dt.data(), dt.size());
      }
      if (tmp.n <= 1) continue;
      if (used + tmp.n > 64) continue;  // dropped whole, never truncated
      used += tmp.n;
      for (int i = 0; i < tmp.n; i++) out->push(tmp.t[i]);
    }
    link.n = 0;
  }

  // SPEC 11 "Synonym rows behind the title" + "The census text block".
  void TitlePost(TokBuf* out, int* producer) {
    if (no_prompt) return;
#ifndef TFDRIVER_NO_DISAMBIG_CUE
    if (DisambiguationRow(out, "may refer to:\n")) *producer = 10;
#endif
    if (f.synonyms && at.title_closed()) {
      const std::string& key = at.title();
      if (key.size() + 1 <= 64) {
        const std::vector<std::string> c = at.candidates(key, 2, 63, false);
        size_t used = 0;
        uint64_t keys[4];
        int nk = 0;
        for (const std::string& s : c) {
          if (nk >= 4 || used + s.size() + 1 > 64) break;
          used += s.size() + 1;
          out->bytes(s.data(), s.size());
          out->push(TokenOf(sb::kLf));
          keys[nk++] = pages::fnv1a64(pages::title_key_form(s, true));
        }
        if (nk) {
          std::memcpy(syn_keys, keys, sizeof(uint64_t) * size_t(nk));
          syn_n = nk;
          syn_ready = true;
          syn_title_key = pages::fnv1a64(pages::title_key_form(key, true));
          *producer = 5;
        }
      }
    }
    if (f.census_text && census && census->HasRecord(int(page))) {
      const std::string coded(reinterpret_cast<const char*>(title), title_len);
      const std::string vb = census->ValueBlock(int(page), coded);
      if (!vb.empty()) {
        // LF + the block, at most 512 tokens
        const int start = out->n;
        out->push(TokenOf(sb::kLf));
        out->bytes(vb.data(), vb.size());
        if (out->n - start > 512) out->n = start + 512;
        *producer = 7;
      }
    }
  }

  pred::SlotRows Step(uint8_t byte, int tok, bool at_anchor);
};

pred::SlotRows PageForm::Impl::Step(uint8_t byte, int tok, bool at_anchor) {
  const int zone_this = cur_zone;
  const bool first = nbytes == 0;
  ++nbytes;
  const bool was_text_start = mu.in_text_start();
  mu.observe(byte);
  const bool in_pages = pages_started;  // the byte belongs to the page section
  // readers (SPEC 11 step 4); text-start bytes pause them (they start at the text-start end)
  rt.observe(byte, mu);
  if (in_pages) {
    dict::Bytes orig;
    rv.Feed(byte, at_anchor, &orig);
    at_closed_now = false;
    for (uint8_t o : orig) {
      at.observe(o, mu, rt);
      if (at.title_closed()) at_closed_now = true;
      if (lc) lc->Byte(o);  // SPEC 11 step 10: the copy of the page text
#ifdef TFDRIVER_TOPIC_MARKS
      tm.Byte(o);
#endif
    }
    if (rt.in_block() && rt.decided() && IsRedirectKind(rt.kind())) page_redirect = true;
  } else {
    at.observe(byte, mu, rt);  // only to see the text-start end event
  }
  // stream-head document breaks (step 9)
  bool head_break = false;
  if (f.head_breaks && mu.active()) {
    head_break = mu.ev_end_of_head() || mu.ev_slot_end(0) || mu.ev_slot_end(1) || mu.ev_slot_end(2);
  }
  // the gate's answer for the next byte (step 11)
  int next = 0;
  const bool dead = !mu.active() && nbytes > sc.skip;
  if (f.gate_metadata && !dead) {
    if (mu.ev_text_start_end()) {
      next = 3;
      p0 = 1;
    } else if (!mu.in_text_start() && !mu.in_pages() && !was_text_start) {
      next = 3;  // segment header, head lines, parts A and B, census line
      if (mu.ev_end_of_head()) next = 0;  // the LF that closes the block: text start follows
    } else if (p0 == 1) {
      next = 3;
      if (byte == sb::kLf) p0 = 2;
    } else if (p0 == 2) {
      p0 = 0;
    }
  }
  if (mu.ev_text_start_end()) {
    pages_started = true;
    page = 0;
    in_title = true;
    title_len = 0;
    heading_no = 0;
    cuts_at_page = m->length_cuts;
  }
  m->gate.pages = uint32_t(pages_started ? page + 1 : 0);
  const bool fed = zone_this == 0 || first;
  cur_zone = next;

  pred::SlotRows r;
  // ---- page anchor (steps 8, 12-14)
  if (in_pages && at_anchor) {
    const bool merge = f.redirect_merge && page_redirect && page < mu.head().redirect_block;
    if (lc) lc->PageEnd(page_redirect);
#ifdef TFDRIVER_TOPIC_MARKS
    tm.PageEnd();
#endif
    comp.NewPage();
    ++page;
    in_title = true;
    title_len = 0;
    title_valid = false;
    page_redirect = false;
    heading_no = 0;
    no_prompt = merge;
    cuts_at_page = m->length_cuts;
    m->gate.pages = uint32_t(page + 1);
    const bool in_cen_blk =
        mu.head().valid && page >= mu.head().bounds.census && page < mu.head().bounds.image;
    if (m->eng) {
      if (in_cen_blk && !in_cen_fw) {
        m->eng->fw_enter_census();
        in_cen_fw = true;
      } else if (!in_cen_blk && in_cen_fw) {
        m->eng->fw_leave_census();
        in_cen_fw = false;
      }
    }
    if (!in_cen_blk && cen_aux) {
      std::free(cen_aux);
      cen_aux = nullptr;
    }
    stub_plan.clear();
    rec_vals.clear();
    stub_pos = 0;
    stub_in_tail = false;
    stub_rpos = prev_cen_region = 0;
    cur_slot.n = last_slot.n = cur_num_n = conv_str_n = 0;
    cen_postal[0] = cen_postal[1] = 0;
    prev_num_val = -1.0;
    prev_num_unit = 0;
    since_num = 99;
    prev_nd1 = prev_nd2 = 0;
    m->gate.cen_rec_prof = 0;
    m->gate.cen_county = 0;
    if (in_cen_blk && census && census->HasRecord(int(page))) {
      m->gate.cen_in = 1;
      m->gate.cen_kind = uint8_t(census->KindIndex(int(page)));
      m->gate.cen_state = uint8_t(census->StateIndex(int(page)));
      const uint64_t em = census->ExtraMeta(int(page));
      m->gate.cen_rec_prof = uint8_t(em);
      m->gate.cen_county = uint16_t(em >> 8);
      cen_postal[0] = char((em >> 24) & 0xFF);
      cen_postal[1] = char((em >> 32) & 0xFF);
    } else {
      m->gate.cen_in = in_cen_blk ? 2 : 0;
      m->gate.cen_kind = 8;
      m->gate.cen_state = 52;
    }
    m->gate.cen_region = 0;
    m->gate.cen_tpos = 0;
    m->gate.cen_rpos = 0;
    m->gate.cen_prev2 = m->gate.cen_prev;
    m->gate.cen_prev = byte;
    m->gate.cen_num_pos = 0;
    m->gate.cen_num_ctx = 0;
    m->gate.cen_match_kind = 0;
    m->gate.cen_match_len = 0;
    m->gate.cen_match_byte = 0;
    TokBuf& rows = post;
    rows.n = 0;
    if (next == 0) PageRows(&rows);
    if (!merge) {
      // cross-page continuation (w185): census pages continue a run of one state and kind,
      // every other page the run of non-census pages
      m->BeginDoc(m->gate.cen_in == 1 ? int(m->gate.cen_state) * 256 + m->gate.cen_kind : 1 << 20);  // the anchor's last token is consumed, not fed
      if (!rows.n) {
        r = m->PpmdRows();
      } else {
        m->FeedBlock(rows.t, rows.n, true, m->prior_s, false, 4, 4);
        r = m->LiveRows(XmlView::kNoRemap, true);
      }
    } else if (!fed) {
      r = m->Neutral();
    } else {
      m->Feed(tok, !rows.n, !rows.n ? m->prior_s : Prior0(), true, 0);
      if (rows.n) m->FeedBlock(rows.t, rows.n, true, m->prior_s, false, 4, 4);
      r = m->LiveRows(XmlView::kNoRemap, true);
    }
    m->SetGate(next);
    return r;
  }

  // ---- title and heading tracking (prompt automaton)
  post.n = 0;
  link.n = 0;
  int producer = 0;
  bool title_just_closed = false;
  if (in_pages) {
    if (in_title) {
      if (byte == sb::kLf) {
        in_title = false;
        title_just_closed = true;
        title_valid = title_len >= 3 && title_len <= 64;
        if (title_valid) TitlePost(&post, &producer);
        // the link context: only behind a document break (no prefix behind a merged page)
        if (title_valid && lc && !no_prompt) {
          uint8_t t[192];
          size_t tn = title_len;
          std::memcpy(t, title, tn);
          if (census) {
            const std::string suf = census->TitleSuffix(int(page));
            // (Build refuses needles longer than 64 tokens: a longer suffix only marks that)
            const size_t k = suf.size() < sizeof(t) - tn ? suf.size() : sizeof(t) - tn;
            std::memcpy(t + tn, suf.data(), k);
            tn += k;
          }
          lc->Build(t, int(tn), &link);
        }
      } else {
        if (title_len < sizeof(title)) title[title_len] = byte;
        ++title_len;
      }
    } else if (f.heading_reminders && byte == sb::kLf && last1 == sb::kEq && last2 == sb::kEq &&
               title_valid && !no_prompt && m->length_cuts == cuts_at_page) {
      // SPEC 11 "Heading reminders": '#', running number, title, LF
      ++heading_no;
      char d[24];
      d[0] = '#';
      post.bytes(d, size_t(1 + Decimal(uint64_t(heading_no), d + 1)));
      post.bytes(title, title_len);
      if (m->gate.cen_in == 1 && census) {
        const std::string suf = census->TitleSuffix(int(page));
        if (!suf.empty()) post.bytes(suf.data(), suf.size());
      }
      post.push(TokenOf(sb::kLf));
      producer = 6;
    }
    // computed values (SPEC 11 "Computed-value blocks"): every page byte behind the title;
    // a block only where nothing else is due and not on a census page
    if (f.computed_values && !in_title && byte != sb::kLf) {
      const bool census_rec = census && census->HasRecord(int(page));
      const bool allow = !no_prompt && !census_rec && post.n == 0 && fed;
      Buf v;
      if (comp.Byte(byte, allow, &v) && allow) {
        post.push(kTokCopyMark);
        post.bytes(v.a, size_t(v.n));
        post.push(kTokCopyEnd);
        producer = 8;
      }
    } else if (f.computed_values && !in_title) {
      Buf v;
      comp.Byte(byte, false, &v);
    }
    // Census stub segment tracking and skipped template context injection (w107/w124).
    if (m->gate.cen_in != 0) {
      const uint8_t old_prev2 = m->gate.cen_prev2;
      const uint8_t old_prev1 = m->gate.cen_prev;
      m->gate.cen_prev2 = old_prev1;
      m->gate.cen_prev = byte;
      const int st_idx = m->gate.cen_state < 53 ? int(m->gate.cen_state) : 52;

      // Capture 0x02 slot bytes while inside cen_region == 2 (before updating region for next byte).
      if (prev_cen_region == 2) {
        if (byte == 0x02) {
          last_slot = cur_slot;
          if (cur_slot.n > 0) {
            EnsureAux();
            S64* mr = cen_aux->mru[st_idx];
            int hit = 3;
            for (int k = 0; k < 4; ++k)
              if (mr[k].n == cur_slot.n && std::memcmp(mr[k].b, cur_slot.b, cur_slot.n) == 0) {
                hit = k;
                break;
              }
            for (int k = hit; k > 0; --k) mr[k] = mr[k - 1];
            mr[0] = cur_slot;
            if (m->gate.cen_county == 0) {
              uint32_t h = 2166136261u ^ uint32_t(st_idx);
              for (uint8_t i = 0; i < cur_slot.n; ++i) h = (h ^ cur_slot.b[i]) * 16777619u;
              m->gate.cen_county = uint16_t(((h >> 16) ^ h) | 1u);
            }
          }
          cur_slot.n = 0;
        } else if (cur_slot.n < 64) {
          cur_slot.b[cur_slot.n++] = byte;
        }
      }

      if (title_just_closed && m->gate.cen_in == 1 && census) {
        const std::string coded_t(reinterpret_cast<const char*>(title), title_len);
        stub_plan = census->StubPlan(int(page), coded_t);
        stub_pos = 0;
        rec_vals = census->RecValuesPacked(int(page));
      }
      if (in_title) {
        m->gate.cen_region = 0;
        m->gate.cen_tpos = 0;
        m->gate.cen_rpos = 0;
      } else if (m->gate.cen_in == 2) {
        if (byte == 0x03 && last1 == sb::kLf) stub_in_tail = true;
        m->gate.cen_region = stub_in_tail ? 3 : 4;
        m->gate.cen_tpos = 0;
        m->gate.cen_rpos = stub_rpos < 7 ? ++stub_rpos : 7;
      } else {
        if (byte == 0x03 && last1 == sb::kLf) stub_in_tail = true;
        if (stub_in_tail) {
          m->gate.cen_region = 3;
          m->gate.cen_tpos = 63;
          m->gate.cen_rpos = 7;
        } else {
          auto parse_seg = [&](size_t pos, bool* is_slot, uint8_t* tpos,
                               size_t* h0, size_t* hl, size_t* u0, size_t* ul, size_t* nxt) {
            if (pos >= stub_plan.size()) return false;
            const uint8_t tag = uint8_t(stub_plan[pos++]);
            *is_slot = (tag & 0x80) != 0;
            *tpos = tag & 0x3F;
            size_t z1 = stub_plan.find('\0', pos);
            if (z1 == std::string::npos) return false;
            *h0 = pos;
            *hl = z1 - pos;
            size_t z2 = stub_plan.find('\0', z1 + 1);
            if (z2 == std::string::npos) return false;
            *u0 = z1 + 1;
            *ul = z2 - (z1 + 1);
            *nxt = z2 + 1;
            return true;
          };
          auto emit_gap_cue = [&](TokBuf& dst, size_t h0, size_t hl, size_t u0, size_t ul, bool add_nl) {
            bool did = false;
            if (hl && dst.n + int(hl) + 128 < TokBuf::kCap) {
              if (add_nl) dst.push(TokenOf(sb::kLf));
              dst.bytes(stub_plan.data() + h0, hl);
              if (stub_plan[h0 + hl - 1] != '\n') dst.push(TokenOf(sb::kLf));
              if (f.heading_reminders && title_valid && !no_prompt && m->length_cuts == cuts_at_page) {
                ++heading_no;
                char d[24];
                d[0] = '#';
                dst.bytes(d, size_t(1 + Decimal(uint64_t(heading_no), d + 1)));
                dst.bytes(title, title_len);
                if (census) {
                  const std::string suf = census->TitleSuffix(int(page));
                  if (!suf.empty()) dst.bytes(suf.data(), suf.size());
                }
                dst.push(TokenOf(sb::kLf));
              }
              did = true;
            }
            if (ul && dst.n + int(ul) + 4 < TokBuf::kCap) {
              char exp[320];
              size_t en = 0;
              bool ok = true;
              for (size_t j = 0; j < ul && ok; ++j) {
                uint8_t ch = uint8_t(stub_plan[u0 + j]);
                if (ch == 0x08) {
                  if (!cen_postal[0]) { ok = false; break; }
                  static const dict::Dictionary empty_d;
                  const dict::Bytes enc = dict::WrtEncodeBody(std::string(cen_postal, 2), dic ? *dic : empty_d);
                  if (en + enc.size() > sizeof(exp)) { ok = false; break; }
                  std::memcpy(exp + en, enc.data(), enc.size());
                  en += enc.size();
                } else if (ch == 0x02 || ch == 0x03) {
                  if (last_slot.n == 0 || en + last_slot.n > sizeof(exp)) { ok = false; break; }
                  std::memcpy(exp + en, last_slot.b, last_slot.n);
                  en += last_slot.n;
                } else if (en < sizeof(exp)) {
                  exp[en++] = char(ch);
                } else {
                  ok = false;
                }
              }
              if (ok && en > 0 && dst.n + int(en) + 4 < TokBuf::kCap) {
                if (!did && add_nl) dst.push(TokenOf(sb::kLf));
                dst.bytes(exp, en);
                did = true;
              }
            }
            return did;
          };
          bool is_slot = false;
          uint8_t tpos = 63;
          size_t h0 = 0, hl = 0, u0 = 0, ul = 0, nxt = stub_plan.size();
          if (byte == 0x01 || byte == 0x02) {
            if (parse_seg(stub_pos, &is_slot, &tpos, &h0, &hl, &u0, &ul, &nxt)) stub_pos = nxt;
            stub_rpos = 0;
            if (post.n == 0 && fed &&
                parse_seg(stub_pos, &is_slot, &tpos, &h0, &hl, &u0, &ul, &nxt) && !is_slot) {
              if (emit_gap_cue(post, h0, hl, u0, ul, false)) producer = 6;
            }
          } else if (title_just_closed) {
            stub_rpos = 0;
            if (fed && !no_prompt &&
                parse_seg(stub_pos, &is_slot, &tpos, &h0, &hl, &u0, &ul, &nxt) && !is_slot) {
              TokBuf& dst = link.n ? link : post;
              if (emit_gap_cue(dst, h0, hl, u0, ul, true) && !link.n && producer == 0) producer = 6;
            }
          } else {
            if (stub_rpos < 7) ++stub_rpos;
          }
          if (parse_seg(stub_pos, &is_slot, &tpos, &h0, &hl, &u0, &ul, &nxt)) {
            m->gate.cen_region = is_slot ? 2 : 1;
            m->gate.cen_tpos = tpos;
          } else {
            m->gate.cen_region = 3;
            m->gate.cen_tpos = 63;
          }
          m->gate.cen_rpos = stub_rpos;
        }
      }

      // Extended numeric context + per-state MRU / state+kind ring / unit-conversion match (w124).
      m->gate.cen_match_kind = 0;
      m->gate.cen_match_len = 0;
      m->gate.cen_match_byte = 0;
      if ((byte >= '0' && byte <= '9') ||
          (m->gate.cen_num_pos > 0 && (byte == '.' || byte == ',' || byte == '%'))) {
        if (m->gate.cen_num_pos < 7) ++m->gate.cen_num_pos;
        if (cur_num_n < 16 && byte != '%') cur_num[cur_num_n++] = char(byte);
        since_num = 0;
      } else {
        if (cur_num_n > 0) {
          double v = 0.0, frac = 0.1;
          bool dot = false, any = false;
          for (uint8_t i = 0; i < cur_num_n; ++i) {
            char ch = cur_num[i];
            if (ch == ',') continue;
            if (ch == '.') { if (dot) break; dot = true; continue; }
            if (ch >= '0' && ch <= '9') {
              any = true;
              if (!dot) v = v * 10.0 + double(ch - '0');
              else { v += double(ch - '0') * frac; frac *= 0.1; }
            }
          }
          if (any) { prev_num_val = v; prev_num_unit = 0; since_num = 0; }
          cur_num_n = 0;
        }
        m->gate.cen_num_pos = 0;
        if (byte == 0x01 || byte == 0x02 || byte == '\n') {
          m->gate.cen_num_ctx = 0;
          prev_nd1 = prev_nd2 = conv_str_n = 0;
          prev_num_unit = 0;
        } else if (byte != ' ') {
          prev_nd2 = prev_nd1;
          prev_nd1 = byte;
          m->gate.cen_num_ctx = uint8_t(prev_nd2 * 31u + prev_nd1);
        }
        if (since_num < 30) ++since_num;
        if (since_num <= 12) {
          if (old_prev1 == 'k' && byte == 'm') prev_num_unit = (old_prev2 == '/') ? 2 : 1;
          else if (old_prev1 == 'm' && byte == 'i') prev_num_unit = (old_prev2 == '/') ? 1 : 2;
          else if (old_prev1 == 'f' && byte == 't') prev_num_unit = 3;
          else if (since_num <= 8 && old_prev1 == ' ' && byte == 'm') prev_num_unit = 4;
        }
        if (byte == '(' && prev_num_unit != 0 && prev_num_val > 0.0 && since_num <= 16) {
          static constexpr double kMul[4] = {1.0 / 2.589988, 2.589988, 0.3048, 3.28084};
          double cv = prev_num_val * kMul[prev_num_unit - 1];
          int prec = prev_num_unit >= 3 ? 0 : (cv < 1.0 ? 2 : 1);
          int n = std::snprintf(conv_str, sizeof conv_str, "%.*f", prec, cv);
          conv_str_n = (n > 0 && n < 20) ? uint8_t(n) : 0;
          prev_num_unit = 0;
        } else if (byte == ')' || byte == '\n' || byte == 0x01) {
          conv_str_n = 0;
        }
      }
      if (m->gate.cen_region == 2) {
        if (prev_cen_region != 2) cur_slot.n = 0;
        if (cen_aux) {
          const S64* mr = cen_aux->mru[st_idx];
          for (int k = 0; k < 4; ++k) {
            if (mr[k].n == 0 || mr[k].n < cur_slot.n) continue;
            if (cur_slot.n == 0 || std::memcmp(mr[k].b, cur_slot.b, cur_slot.n) == 0) {
              m->gate.cen_match_kind = 1;
              m->gate.cen_match_len = uint8_t(cur_slot.n + 1 > 7 ? 7 : cur_slot.n + 1);
              m->gate.cen_match_byte = (cur_slot.n < mr[k].n) ? mr[k].b[cur_slot.n] : 0x02;
              break;
            }
          }
        }
      } else if (m->gate.cen_region == 1 && !in_title) {
        EnsureAux();
        const uint32_t p210 = (uint32_t(old_prev2) << 16) | (uint32_t(old_prev1) << 8) | byte;
        StateRing& sr = cen_aux->sr[st_idx];
        RingStep(sr.buf, sr.head, sr.prev, sr.wpos, false, p210, m->gate);
        KindRing& kr = cen_aux->kr[m->gate.cen_kind < 9 ? int(m->gate.cen_kind) : 8];
        RingStep(kr.buf, kr.head, kr.prev, kr.wpos, true, p210, m->gate);
        // Numeric match (unit conversion or exact r.vals prefix) takes priority over ring match.
        if (conv_str_n > 0 && cur_num_n < conv_str_n &&
            (cur_num_n == 0 ? (byte == '(') : (std::memcmp(conv_str, cur_num, cur_num_n) == 0))) {
          m->gate.cen_match_kind = 3;
          m->gate.cen_match_len = uint8_t(cur_num_n + 2 > 7 ? 7 : cur_num_n + 2);
          m->gate.cen_match_byte = uint8_t(conv_str[cur_num_n]);
        } else if (cur_num_n >= 2 && !rec_vals.empty()) {
          size_t p = 0;
          while (p < rec_vals.size()) {
            size_t z = rec_vals.find('\0', p);
            if (z == std::string::npos) break;
            if (z - p > cur_num_n && std::memcmp(rec_vals.data() + p, cur_num, cur_num_n) == 0) {
              m->gate.cen_match_kind = 3;
              m->gate.cen_match_len = uint8_t(cur_num_n + 1 > 7 ? 7 : cur_num_n + 1);
              m->gate.cen_match_byte = uint8_t(rec_vals[p + cur_num_n]);
              break;
            }
            p = z + 1;
          }
        }
      }
      prev_cen_region = m->gate.cen_region;
    }
    // comment_tag: a line that begins with 0x03 (the contributor line) is followed by the
    // runner's contributor block; its two lead bytes become the day bytes for the transformer
    if (byte == 0x03 && last1 == sb::kLf && mu.contributors_ready() && page < mu.pages()) {
      const uint32_t day = mu.day_number(page);
      m->tag_bytes[0] = 0x80 + int(day / 100 > 99 ? 99 : day / 100);
      m->tag_bytes[1] = 0x80 + int(day % 100);
    } else {
      m->tag_bytes[0] = m->tag_bytes[1] = -1;
    }
    last2 = last1;
    last1 = byte;
  }

  if (!fed) {
    if (head_break) m->BeginDoc();
    r = m->Neutral();
  } else if (head_break) {
    m->BeginDoc();
    r = m->PpmdRows();
  } else {
    // ---- the stream row and its post block
    // SPEC 11 "The feeding sequence": the stream row, the post block, the link-context prefix;
    // the last row executed is read with the PPMd prior.
    const bool read_stream = post.n == 0 && link.n == 0;
    m->Feed(tok, read_stream, read_stream ? m->prior_s : Prior0(), true, 0);
    if (post.n) m->FeedBlock(post.t, post.n, link.n == 0, m->prior_s, false, producer, producer);
    if (link.n) m->FeedBlock(link.t, link.n, true, m->prior_s, false, 9, 9);
    r = m->LiveRows(XmlView::kNoRemap, true);
  }
  m->SetGate(next);
  return r;
}

PageForm::PageForm(Driver::Impl* m, const Config& cfg) : p_(new Impl(m, cfg)) {}
PageForm::~PageForm() {
  const Impl& p = *p_;
  if (std::getenv("REFORGE_VERBOSE"))
    std::fprintf(stderr, "tfdriver: block marks: topic %llu, class %llu\n", (unsigned long long)p.n_topic,
                 (unsigned long long)p.n_class);
}
pred::SlotRows PageForm::StreamByte(uint8_t byte, int tok, bool at_anchor) {
  return p_->Step(byte, tok, at_anchor);
}

int PageForm::Forced() {
  Impl& p = *p_;
  if (!p.f.forced_titles || !p.pages_started || !p.in_title) return -1;
  for (int i = 0; i < p.n_forced; i++) {
    const Impl::Forced& fp = p.forced[i];
    if (p.page >= fp.first && p.page <= fp.last && p.title_len < fp.n) return fp.b[p.title_len];
  }
  // w082: the original's ranges are page indices of its own article order (Config::forced is
  // empty here).  Ours puts every page whose title begins with "Image:" (and no other page) in
  // the image block of the head line, so its titles begin with that prefix; the compressor
  // checks this on the stream and clears forced_titles (header bit) if it ever fails.
  if (p.n_forced == 0 && p.mu.head().valid) {
    const pages::ClassBounds& b = p.mu.head().bounds;
    if (p.page >= b.image && p.page < b.project && p.title_len < size_t(p.img_n)) return p.img_pfx[p.title_len];
  }
  return -1;
}

void PageForm::DictionaryReady(const pages::RedirectMarks& marks) {
  // rule view and computed values hold the word list by pointer; the marks are first read
  // behind the text-start end, the "#rd" row on the pages
  p_->RdLine();
  p_->rt.set_marks(marks);
}

const pages::AliasTable* PageForm::Table(bool* closed_now) const {
  *closed_now = p_->at_closed_now;
  return &p_->at;
}

bool PageForm::TakeSynonyms(uint64_t* title_key, std::vector<uint64_t>* keys) {
  Impl& p = *p_;
  if (!p.syn_ready) return false;
  p.syn_ready = false;
  *title_key = p.syn_title_key;
  keys->assign(p.syn_keys, p.syn_keys + p.syn_n);
  return true;
}

}  // namespace tfdriver
