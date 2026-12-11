// units.cpp - see units.h.
#include "units.h"

#include <cstring>

#include "census/census.h"
#include "dict/dict.h"

namespace pipeline {

namespace pred = neif::pred;

namespace {
std::string ToStr(const dict::Bytes& b) { return std::string(b.begin(), b.end()); }

// slot index of pages::MetaUnit (0 dictionary, 1 contributors, 2 census
// pseudo-article) -> the runner's slot ids (1, 2, 4)
int SlotId(int k) { return k == 0 ? 1 : k == 1 ? 2 : k == 2 ? 4 : 0; }

// Allowed next bytes of a forced-bit row (-1 free, 0/1 known per partial
// byte): a byte is allowed iff no row entry on its path contradicts it.
void RowToSet(const int8_t row[256], coder::Bitset256* out) {
  *out = coder::Bitset256();
  for (int b = 0; b < 256; b++) {
    int ctx = 1;
    bool ok = true;
    for (int i = 7; i >= 0 && ok; i--) {
      const int bit = (b >> i) & 1;
      if (row[ctx] >= 0 && row[ctx] != bit) ok = false;
      ctx = ctx * 2 + bit;
    }
    if (ok) out->Set(b);
  }
}
}  // namespace

pages::StreamConfig StreamConfigFor(const dict::Dictionary& d, size_t skip) {
  pages::StreamConfig c;
  c.skip = skip;
  c.form = pages::FormMode::kSpec;
  c.separator = ToStr(dict::PageAnchor(d));
  c.pipe = dict::Permute('|');
  c.colon = dict::Permute(':');
  c.hash = dict::Permute('#');
  c.underscore = dict::Permute('_');
  c.cap_flag = dict::kCapFlag;
  return c;
}

pages::RedirectMarks RedirectMarksFor(const dict::Dictionary& d) {
  pages::RedirectMarks m;
  auto w = [&](const char* s) { return ToStr(dict::WrtEncodeBody(std::string(s), d)); };
  m.code_r = w("r");
  m.code_R = w("R");
  m.code_s = w("s");
  m.old_drop = w("#REDIRECT");
  m.old_r = w("#redirect");
  m.old_R = w("#Redirect");
  m.old_s = w("{softredirect");
  return m;
}

// ------------------------------------------------------------------ units
namespace {
struct MetaAdapter final : coder::MetaBlockUnit, coder::TextStartUnit {
  pages::StreamConfig cfg;
  pages::MetaUnit mu;
  pages::TsProgress ts;
  pages::IdExclude idx;
  bool idx_on = true;
  bool ts_on = true;
  pred::GateCtx gate;

  // events of the byte just observed (for Step)
  coder::TextStartEvents ev;
  coder::Bitset256 name_set;
  std::string head_line, ctx_bytes;
  std::string minj, tsbuf;  // w339: metadata context bytes of this byte; forecast + them

  explicit MetaAdapter(const pages::StreamConfig& c) : cfg(c), mu(c) {}

  // ---- MetaBlockUnit: called first for every stream byte ----
  int Observe(int c) override {
    const int was = mu.slot();          // slot of this byte (-1: none)
    minj.clear();
    mu.observe(uint8_t(c));
    if (ts_on) ts.observe(mu);
    gate.zone = (mu.in_head() || mu.in_part_a() || mu.in_part_b() || mu.in_census_line()) ? 3 : 0;
    if (idx_on) {
      idx.observe(uint8_t(c), &mu);
      if (mu.in_pages()) idx_on = idx.armed();  // never re-arms behind the head
    }
    // text-start events of this byte
    ev = coder::TextStartEvents();
    const int now = mu.slot();
    ev.active = mu.ev_end_of_head() || was >= 0;
    ev.slot = was >= 0 ? SlotId(was) : 0;
    ev.slot_end = was >= 0 && mu.ev_slot_end(was);
    ev.next_slot = now >= 0 ? SlotId(now) : 0;
    ev.finished = mu.ev_text_start_end();
    if (ev.slot_end && was == 2) {
      ev.slot_buf = reinterpret_cast<const uint8_t*>(mu.slot_content(2).data());
      ev.slot_len = int64_t(mu.slot_content(2).size());
    }
    if (mu.block_ready() && now < 0) {
      // w339: metadata context bytes (Part A/B), injected by TsBlock behind the forecast
      minj.assign(mu.block());
    } else if (mu.block_ready()) {
      // a slot head line (the runner injects its own copy, identical to
      // StreamConfig::slot_head), possibly followed by a contributor-line prefix
      const std::string& b = mu.block();
      size_t off = 0;
      if (now >= 0) {
        const std::string& h = cfg.slot_head[now];
        if (b.compare(0, h.size(), h) == 0) {
          ev.head_slot = SlotId(now);
          off = h.size();
        }
      }
      ctx_bytes.assign(b, off, std::string::npos);
      if (!ctx_bytes.empty()) {
        ev.article_ctx.p = reinterpret_cast<const uint8_t*>(ctx_bytes.data());
        ev.article_ctx.n = int(ctx_bytes.size());
      }
    }
    int8_t row[256];
    if (mu.forced_row(row)) {
      RowToSet(row, &name_set);
      ev.name_mask = &name_set;
    }
    int r = 0;
    if (mu.ev_end_of_metadata()) r |= kMetaEnd | kBlockEnd;
    return r;
  }
  bool OwnsTsProgress() override { return true; }
  bool TsBlock(coder::ByteSpan* out) override {
    const bool t = ts_on && ts.block_ready();
    if (minj.empty()) {
      if (!t) return false;
      out->p = reinterpret_cast<const uint8_t*>(ts.block().data());
      out->n = int(ts.block().size());
      return true;
    }
    tsbuf.clear();
    if (t) tsbuf = ts.block();
    tsbuf += minj;
    minj.clear();
    out->p = reinterpret_cast<const uint8_t*>(tsbuf.data());
    out->n = int(tsbuf.size());
    return true;
  }

  // ---- TextStartUnit: the events computed in Observe ----
  void Step(int, uint64_t, coder::TextStartEvents* e) override { *e = ev; }
};

struct AuthorAdapter final : coder::AuthorUnit {
  pages::AuthorBlock ab;
  const pages::MetaUnit* mu;
  AuthorAdapter(const pages::StreamConfig& c, const pages::MetaUnit* m) : ab(c), mu(m) {}
  bool Observe(int c) override {
    ab.observe(uint8_t(c), *mu);
    return ab.block_ready();
  }
  coder::ByteSpan Block() override {
    coder::ByteSpan s;
    s.p = reinterpret_cast<const uint8_t*>(ab.block().data());
    s.n = int(ab.block().size());
    return s;
  }
};

struct AliasAdapter final : coder::AliasUnit {
  pages::RedirectTable rt;
  pages::AliasTable at;
  pages::AliasContext ctx;
  const pages::MetaUnit* mu;
  AliasSetup setup;
  AliasAdapter(const pages::StreamConfig& c, const AliasSetup& s, const pages::MetaUnit* m)
      : rt(c, s.marks), at(c), mu(m), setup(s) {}
  bool Observe(int c) override {
    // w082: the driver's table when there is one (SPEC 4: rows are original text through the
    // rule view; census titles carry their suffix).  The unit's own table saw the coder stream,
    // where the link stage has replaced most shown texts by marks (0x01 rows reached the
    // transformer) and census pages were looked up under their shortened titles.
    bool closed = false;
    const pages::AliasTable* t = setup.table ? setup.table(setup.ctx, &closed) : nullptr;
    if (!t) {
      rt.observe(uint8_t(c), *mu);
      at.observe(uint8_t(c), *mu, rt);
      t = &at;
      closed = at.title_closed();
    }
    if (setup.take_synonyms) {
      uint64_t key;
      std::vector<uint64_t> keys;
      if (setup.take_synonyms(setup.ctx, &key, &keys)) ctx.set_synonyms(key, std::move(keys));
    }
    if (!closed) return false;  // AliasContext::observe produces a block only at a closed title
    ctx.observe(*t);
    return ctx.block_ready();
  }
  coder::ByteSpan Block() override {
    coder::ByteSpan sp;
    sp.p = reinterpret_cast<const uint8_t*>(ctx.block().data());
    sp.n = int(ctx.block().size());
    return sp;
  }
};

// The census automaton (SPEC 5 "The model-side automaton") as the census unit.
struct CensusAdapter final : coder::CensusUnit {
  census::CensusAutomaton ca;
  const pages::MetaUnit* mu;
  std::string sep, win, blk;
  bool tf_sees = false, reported = false, in_pages = false;
  int copy_end = 0;
  int page = 0;
  static census::PageMeta Meta(void* ctx, int page) {
    const pages::MetaUnit* m = static_cast<const pages::MetaUnit*>(ctx);
    census::PageMeta pm;
    if (page >= 0 && size_t(page) < m->pages()) {
      pm.have = true;
      pm.revision_id = long(m->rev_id(size_t(page)));
      pm.day_number = long(m->day_number(size_t(page)));
    }
    return pm;
  }
  CensusAdapter(const pages::StreamConfig& c, const pages::MetaUnit* m)
      : ca(&CensusAdapter::Meta, const_cast<pages::MetaUnit*>(m)), mu(m), sep(c.separator) {
    // coded forms of the degree sign, apostrophe and double quote: the WRT
    // writes them without the word list (escaped UTF-8 / themselves)
    dict::Dictionary none;
    auto w = [&](const char* t) {
      dict::Bytes b = dict::WrtEncodeBody(std::string(t), none);
      return std::string(b.begin(), b.end());
    };
    ca.set_coded_marks(w("\xC2\xB0"), w("'"), w("\""));
    // Decision (w079; SPEC 5 says only "the coded degree sign"): behind "located at" the stubs
    // write the degree as the entity "&deg;" in 94 % of the parsable coordinate sentences of
    // enwik9 (2,329 of 2,478), whose stream form is "&&" + the degree sign; with that mark the
    // computed text equals the stub's next bytes 11x more often (c4: 318 / 23 full matches).
    ca.set_located_deg(w("&&\xC2\xB0"));
  }
  void TakeSlot(const uint8_t* p, int64_t n) override {
    ca.slot3_done(std::string(reinterpret_cast<const char*>(p), size_t(n)));
    // Slot 3 is the last slot of the text start, so its end is the text-start end; the runner
    // hands that byte to TakeSlot instead of Observe, and the ev_text_start_end branch of
    // Observe never saw it (w079): the page tracking, and with it the computed coordinates
    // behind "located at" (SPEC 5), never ran.  Page 0 begins with the next byte.
    if (mu->ev_text_start_end()) {
      in_pages = true;
      page = 0;
      ca.page_start(0);
    }
  }
  bool Observe(int c) override {
    const uint8_t b = uint8_t(c);
    if (mu->ev_end_of_metadata()) {  // the census line starts with the next byte
      ca.metadata_end();
      return false;
    }
    if (ca.active()) {
      ca.observe(b);
      if (ca.block_ready()) {
        blk = ca.block();
        ca.take_block();
        tf_sees = ca.block_to_transformer();
        copy_end = 0;
        return true;
      }
      return false;
    }
    if (mu->ev_text_start_end()) {  // page 0 begins with the next byte
      in_pages = true;
      page = 0;
      ca.page_start(0);
      return false;
    }
    if (!in_pages) return false;
    std::string o = ca.page_byte(b);
    // page anchor: the next page begins
    win.push_back(char(b));
    if (win.size() > sep.size()) win.erase(0, win.size() - sep.size());
    if (!sep.empty() && win == sep) {
      ca.page_start(++page);
      win.clear();
    }
    if (o.empty()) return false;
    // computed coordinate text, '$', the anchor phrase: the transformer sees
    // it as a prompt; the copy-end mark (214) goes behind the computed text
    blk = o;
    tf_sees = true;
    const size_t dollar = o.rfind('$');
    copy_end = dollar == std::string::npos ? 0 : int(o.size() - dollar + 1);
    return true;
  }
  coder::ByteSpan Block() override {
    coder::ByteSpan s;
    s.p = reinterpret_cast<const uint8_t*>(blk.data());
    s.n = int(blk.size());
    return s;
  }
  bool BlockTfSees() override { return tf_sees; }
  int BlockCopyEndLen() override { return copy_end; }
  coder::Bitset256 mask_set;
  const coder::Bitset256* NextMask() override {
    if (!ca.active()) return nullptr;
    bool allowed[256] = {false};
    if (!ca.next_mask(allowed)) return nullptr;
    mask_set = coder::Bitset256();
    for (int v = 0; v < 256; ++v)
      if (allowed[v]) mask_set.Set(v);
    return &mask_set;
  }
  bool LineFinished() override {
    if (reported || !ca.line_finished()) return false;
    reported = true;
    return true;
  }
};

struct IdxAdapter final : pred::IdExclusionSource {
  const pages::IdExclude* idx;
  const bool* on;
  const pages::MetaUnit* mu = nullptr;
  const census::CensusAutomaton* ca = nullptr;
  int ctx = -1;
  float delta = 0;
  int hard = -1;
  void Get(int c) {
    if (c == ctx) return;
    ctx = c;
    delta = 0;
    hard = -1;
    if (*on && idx->armed()) idx->bit_info(c, &delta, &hard);
  }
  float Delta(int bitctx) override {
    Get(bitctx);
    return delta;
  }
  int Hard(int bitctx) override {
    Get(bitctx);
    return hard;
  }
  float OverrideProb(int bitctx, float p_cm) override {
    if (mu && (mu->in_part_b() || mu->in_part_a())) {
      float r = mu->z3_override_prob(bitctx, p_cm);
      if (r >= 0.0f) return r;
    }
    if (ca && ca->active()) {
      float r = ca->override_prob(bitctx, p_cm);
      if (r >= 0.0f) return r;
    }
    return -1.0f;
  }
  // the byte is observed in the after-byte hook (MetaBlockUnit::Observe),
  // after the MetaUnit; only the per-bit cache is reset here
  void Perceive(int) override { ctx = -1; }
};

}  // namespace

struct StreamUnits::Impl {
  MetaAdapter meta;
  AuthorAdapter author;
  IdxAdapter idx;
  bool author_on = true;
  std::unique_ptr<AliasAdapter> alias;
  std::unique_ptr<CensusAdapter> census;
  Impl(const pages::StreamConfig& c, uint32_t off, const AliasSetup* al, bool cen)
      : meta(c), author(c, &meta.mu) {
    if (al) alias.reset(new AliasAdapter(c, *al, &meta.mu));
    if (cen) census.reset(new CensusAdapter(c, &meta.mu));
    idx.idx = &meta.idx;
    idx.on = &meta.idx_on;
    idx.mu = &meta.mu;
    idx.ca = census ? &census->ca : nullptr;
    if (off & kUnitNoIdx) meta.idx_on = false;
    if (off & kUnitNoTs) meta.ts_on = false;
    author_on = !(off & kUnitNoAuthor);
  }
};

StreamUnits::StreamUnits(const pages::StreamConfig& cfg, uint32_t off, const AliasSetup* alias,
                         bool census)
    : m_(new Impl(cfg, off, alias, census)) {}
StreamUnits::~StreamUnits() {}

coder::Units StreamUnits::units() {
  coder::Units u;
  u.meta = &m_->meta;
  u.text_start = &m_->meta;
  if (m_->author_on) u.author = &m_->author;
  u.alias = m_->alias.get();
  u.census = m_->census.get();
  return u;
}
pred::IdExclusionSource* StreamUnits::id_exclusion() { return &m_->idx; }
const pages::MetaUnit& StreamUnits::meta() const { return m_->meta.mu; }
const pred::GateCtx* StreamUnits::gate() const { return &m_->meta.gate; }
census::CensusAutomaton* StreamUnits::census_automaton() {
  return m_->census ? &m_->census->ca : nullptr;
}
void StreamUnits::SetAliasMarks(const pages::RedirectMarks& m) {
  if (m_->alias) m_->alias->rt.set_marks(m);
}

}  // namespace pipeline
