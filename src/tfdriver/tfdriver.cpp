// tfdriver.cpp -- the coder-side transformer driver (SPEC chapter 11): rows, documents,
// priors, the injected / transformer-only paths, slot rows, fast weights.  The XML view lives
// in xml_view.cpp, the page-form automata in page_form.cpp.
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>

#include "computed.h"
#include "impl.h"
#include "page_form.h"

namespace tfdriver {

// ------------------------------------------------------------------ token mapping
namespace {
struct TokTab {
  int b2i[256];
  int i2b[tf::kVocab];
  TokTab() {
    int k = 0;
    for (int b = 0; b < 256; b++) {
      if (dict::InFrozenSet(uint8_t(b))) {
        b2i[b] = k;
        i2b[k] = b;
        k++;
      } else {
        b2i[b] = -1;
      }
    }
    if (k != tf::kVocab) std::abort();
  }
};
const TokTab& Tok() {
  static const TokTab t;
  return t;
}
}  // namespace

int TokenOf(uint8_t b) { return Tok().b2i[b]; }
int ByteOf(int t) { return t >= 0 && t < tf::kVocab ? Tok().i2b[t] : -1; }

const int* TokB2I() { return Tok().b2i; }
const int* TokI2B() { return Tok().i2b; }

void TokBuf::bytes(const void* p, size_t len) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < len; i++) {
    const int t = TokenOf(b[i]);
    if (t >= 0) push(t);
  }
}

// ------------------------------------------------------------------ rows
void Driver::Impl::BeginDoc(int group) {
  if (doc_open && doc_rows == 0) return;  // nothing fed since the last start
#ifdef TFDRIVER_ROWCACHE
  if (rc) rc->BeginDoc();
  else
#endif
  eng->begin_article(0, group);
  doc_open = true;
  doc_rows = 0;
  prev1 = prev2 = tf::kNoPred;
  st.docs++;
}

void Driver::Impl::Feed(int token, bool read, const float* prior, bool match, int producer) {
  if (!doc_open) BeginDoc();
  // Length cut (SPEC 11 step 9).  Decision: checked here for every row (not only for stream
  // tokens) and the row that would exceed the limit is fed into the new document instead of
  // being dropped, so no inserted block can push a document past 131,072 rows.
  if (f.doc_length_cut && doc_rows >= doc_cut) {
    doc_open = true;
    doc_rows = 1;  // force BeginDoc to run
    BeginDoc();
    ++length_cuts;  // the page form stops heading reminders for the article
  }
  tf::SideChannel sc;
  if (f.prev_channels) {
    sc.prev1 = prev1;
    sc.prev2 = prev2;
  }
  if (match && f.match_channel) {
    sc.match_byte = latch_mb;
    sc.match_class = latch_mc;
  }
#ifdef TFDRIVER_ROWCACHE
  if (rc) rc->Step(token, prior, sc, probs, read);
  else
#endif
  if (engine_on) eng->step(token, prior, sc, probs, read);
  if (trace_fn) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < tf::kVocab; i++) {
      uint16_t v = tf::float_to_half(prior[i]);
      h = (h ^ (v & 255)) * 16777619u;
      h = (h ^ (v >> 8)) * 16777619u;
    }
    const RowTrace r = {token, read, sc.prev1, sc.prev2, sc.match_byte, sc.match_class, h, producer};
    trace_fn(trace_ctx, r);
  }
  prev2 = prev1;
  prev1 = token;
  ++doc_rows;
  if (doc_rows > st.longest_doc) st.longest_doc = doc_rows;
  ++st.rows;
  if (producer == 0) ++st.stream_rows;
  else ++st.inserted_rows;
  // per-producer counters: rows_view .. rows_link are consecutive in Stats
  static_assert(offsetof(Stats, rows_link) - offsetof(Stats, rows_view) == 8 * sizeof(uint64_t),
                "Stats layout");
  if (producer >= 1 && producer <= 9) (&st.rows_view)[producer - 1]++;
  if (read) {
    ++st.read_rows;
    fw_pending = false;  // a newer read row replaces any waiting one
#if SEMCACHE_CATKEY
    const float* second = nullptr;
#endif
#ifdef TFDRIVER_ROWCACHE
    if (rc) {
      std::memcpy(hidden.data(), rc->hidden(), sizeof(float) * size_t(width));
      std::memcpy(key.data(), rc->key(), sizeof(float) * size_t(width));
#if SEMCACHE_CATKEY
      second = rc->layer_key();
#endif
    } else
#endif
    if (engine_on) {
      std::memcpy(hidden.data(), eng->last_hidden(), sizeof(float) * size_t(width));
      std::memcpy(key.data(), eng->last_key(), sizeof(float) * size_t(width));
#if SEMCACHE_CATKEY
      second = eng->layer_key();
#endif
    }
#if SEMCACHE_CATKEY
    if (second) {
      const int count = width < 192 ? width : 192;
      double sum1 = 0.0, sum2 = 0.0;
      for (int i = 0; i < count; ++i) {
        sum1 += double(key[i]) * key[i];
        sum2 += double(second[i]) * second[i];
      }
      const float scale1 = sum1 > 0.0 ? float(1.0 / std::sqrt(sum1 / count)) : 0.0f;
      const float scale2 =
          sum2 > 0.0 ? float(SEMCACHE_CATKEY_ALPHA_MILLI * 1e-3) * float(1.0 / std::sqrt(sum2 / count)) : 0.0f;
      for (int i = 0; i < count; ++i) {
        cat_key[i] = key[i] * scale1;
        cat_key[count + i] = second[i] * scale2;
      }
    }
#endif
  }
}

void Driver::Impl::FeedBlock(const int* toks, int n, bool read_last, const float* last_prior,
                             bool stream_last, int producer, int last_producer) {
  for (int i = 0; i < n; i++) {
    const bool last = i + 1 == n;
    Feed(toks[i], last && read_last, last && read_last ? last_prior : Prior0(),
         last && stream_last, last ? last_producer : producer);
  }
}

// ------------------------------------------------------------------ priors
void Driver::Impl::MakePrior(const float* ppmd_row) {
  have_ppmd = ppmd_row != nullptr;
  if (ppmd_row) {
    F16Pos256(ppmd_row, ppmd256);
  }
  if (!ppmd_row || !f.ppmd_prior) {
    std::memcpy(prior_s, Prior0(), sizeof(prior_s));
    return;
  }
  // exponent in eighths.  Default (-1): the PPMd row as it is (SPEC 11 "The PPMd prior").
  // w052: the old default tempered the row by stream position (p^(3/8) below 4 KiB, p^(1/2)
  // below 256 KiB, p^(3/4) below 2 MiB) and blended prior0 in below 64 KiB; it was tuned while
  // the match channel was broken (w040).  On enwik9 it never applied to a live row (the first
  // transformer-live byte is at stream byte 12.9 M, behind the gated metadata block); on small
  // samples it covered the whole stream.  Spec prior on S15: -0.127%, 3/3 (work/w052/NOTES.md).
  const int e8 = f.prior_power_8 >= 0 ? f.prior_power_8
                 : f.prior_power_q >= 0 ? 2 * f.prior_power_q : 8;
  // sixteenths of prior0 blended in (default none)
  const int mix = f.prior0_mix16 >= 0 ? f.prior0_mix16 : 0;
  const int* i2b = TokI2B();
  if (e8 >= 8 && mix <= 0) {
    for (int i = 0; i < tf::kVocab; i++) prior_s[i] = ppmd256[i2b[i]];
    return;
  }
  // p^(e8/8) through correctly rounded square roots (bit-identical on every platform),
  // renormalised in token order, then optionally blended with prior0.
  float tmp[tf::kVocab];
  float sum = 0.0f;
  for (int i = 0; i < tf::kVocab; i++) {
    float p = ppmd_row[i2b[i]];
    if (!(p > 0.0f)) p = 0.0f;
    float v;
    if (e8 >= 8) {
      v = p;
    } else if (e8 <= 0) {
      v = 1.0f;
    } else {
      const float r2 = std::sqrt(p), r4 = std::sqrt(r2), r8 = std::sqrt(r4);
      v = 1.0f;
      if (e8 & 4) v *= r2;
      if (e8 & 2) v *= r4;
      if (e8 & 1) v *= r8;
    }
    tmp[i] = v;
    sum += v;
  }
  if (!(sum > 0.0f)) {
    std::memcpy(prior_s, Prior0(), sizeof(prior_s));
    return;
  }
  const float wm = float(mix) / 16.0f, wp = 1.0f - wm;
  const float* p0 = Prior0();
  for (int i = 0; i < tf::kVocab; i++) prior_s[i] = F16(wp * (tmp[i] / sum) + wm * p0[i]);
}

// ------------------------------------------------------------------ slot rows
pred::SlotRows Driver::Impl::Neutral() {
  pred::SlotRows r;
  r.tf = r.fw = pred::RowKind::kNeutral;
  fw_pending = false;
  return r;
}

pred::SlotRows Driver::Impl::PpmdRows() {
  // SPEC 11 step 13: at a document start the returned row is the PPMd row (fp16, floored),
  // copied into the fast-weight slot; no fast-weight target.
  fw_pending = false;
  if (!have_ppmd) return Neutral();
  for (int b = 0; b < 256; b++) {
    float v = 0.0f;
    if (vocab[b]) {
      v = ppmd256[b];
      if (!(v >= kRowFloor)) v = kRowFloor;
    }
    row[b] = fw_row[b] = free_row[b] = v;
  }
  pred::SlotRows r;
  r.tf = r.fw = pred::RowKind::kLive;
  r.tf_row = row;
  r.fw_row = fw_row;
  r.free_row = free_row;
  return r;
}

pred::SlotRows Driver::Impl::LiveRows(int remap, bool fw_target) {
#ifdef TFDRIVER_ROWCACHE
  const float* fw = rc ? rc->fw_probs() : eng->fw_probs();
#else
  const float* fw = eng->fw_probs();
#endif
  // w088: the prior-free static row (benchmark row cache: the tf row stands in)
#ifdef TFDRIVER_ROWCACHE
  const float* fr = rc ? probs : eng->free_probs();
#else
  const float* fr = eng->free_probs();
#endif
  const int* b2i = TokB2I();
  alignas(32) float p16[tf::kVocab], fw16[tf::kVocab], fr16[tf::kVocab];
  F16Row208(probs, p16);
  F16Row208(fw, fw16);
  F16Row208(fr, fr16);
  if (remap == XmlView::kNoRemap) {
    for (int b = 0; b < 256; b++) {
      const int i = b2i[b];
      if (i < 0 || !vocab[b]) {
        row[b] = fw_row[b] = free_row[b] = 0.0f;
      } else {
        float rv = p16[i], fv = fw16[i], ev = fr16[i];
        row[b] = rv >= kRowFloor ? rv : kRowFloor;
        fw_row[b] = fv >= kFwFloor ? fv : kFwFloor;
        free_row[b] = ev >= kFwFloor ? ev : kFwFloor;
      }
    }
  } else {
    for (int b = 0; b < 256; b++) {
      const int i = b2i[b];
      if (i < 0 || !vocab[b]) {
        row[b] = fw_row[b] = free_row[b] = 0.0f;
        continue;
      }
      row[b] = p16[i];
      fw_row[b] = fw16[i];
      free_row[b] = fr16[i];
    }
    view.RemapRow(row, remap);
    view.RemapRow(free_row, remap);
    for (int b = 0; b < 256; b++) {
      if (!vocab[b] || b2i[b] < 0) {
        row[b] = fw_row[b] = free_row[b] = 0.0f;
        continue;
      }
      if (!(row[b] >= kRowFloor)) row[b] = kRowFloor;
      if (!(fw_row[b] >= kFwFloor)) fw_row[b] = kFwFloor;
      if (!(free_row[b] >= kFwFloor)) free_row[b] = kFwFloor;
    }
  }
  fw_pending = fw_target && f.fast_weights;
  pred::SlotRows r;
  r.tf = r.fw = pred::RowKind::kLive;
  r.tf_row = row;
  r.fw_row = fw_row;
  r.free_row = free_row;
  return r;
}

void Driver::Impl::SetGate(int zone) {
  gate.zone = zone;
  gate.masked = zone != 0;
  if (zone != 0) ++st.gated_bytes;
}

bool Driver::Impl::AtAnchor(uint8_t b) {
  if (anchor_n == 0) return false;
  win[wpos] = b;
  wpos = (wpos + 1) % anchor_n;
  ++win_filled;
  if (win_filled < uint64_t(anchor_n)) return false;
  for (int i = 0; i < anchor_n; i++)
    if (win[(wpos + i) % anchor_n] != anchor[i]) return false;
  return true;
}

// ------------------------------------------------------------------ stream path
pred::SlotRows Driver::Impl::StreamByte(uint8_t byte, const float* ppmd_row, int match_byte,
                                        int match_len) {
  ++st.stream_bytes;
  const int tok = TokenOf(byte);
  // 3. fast weights: the returned row of the previous step predicted this byte
  if (fw_pending && tok >= 0 && engine_on) {
#ifdef TFDRIVER_ROWCACHE
    if (rc) rc->FwUpdate(tok);
    else
#endif
    eng->fw_update(tok);
    ++st.fw_updates;
  }
  fw_pending = false;
  if (tok < 0 || !vocab[byte]) {
    // SPEC: E209.  Decision: a byte the model has no token for is not fed and the slot gets
    // the neutral row (the integrator only enables the driver on frozen-set streams, so this
    // is a guard, not a path).
    SetGate(0);
    return Neutral();
  }
  // 6. match channel for the row that predicts the next byte
  // SPEC 11: a byte with length 0 is a channel value too (class 0); "none" only without a byte
  // (or for a byte outside the frozen set)
  if (match_byte >= 0 && match_len >= 0 && TokenOf(uint8_t(match_byte)) >= 0) {
    latch_mb = TokenOf(uint8_t(match_byte));
    const int l = match_len > 255 ? 255 : match_len;
    latch_mc = l / 8 > 15 ? 15 : l / 8;
  } else {
    latch_mb = tf::kNoMatch;
    latch_mc = 0;
  }
  const bool at_anchor = AtAnchor(byte) && f.doc_at_anchor;

  // ---- page form
  if (pf) return pf->StreamByte(byte, tok, at_anchor);

  // ---- XML view / plain
  if (form == Form::kXmlView) {
    XmlView::Step s;
    if (at_anchor) {
      const int z = view.OnAnchor();
      if (lcx) lcx->PageEnd(false);
      BeginDoc();
      if (z >= 0) {
        SetGate(z);
        return Neutral();
      }
      SetGate(0);
      return PpmdRows();
    }
    view.Byte(byte, &s);
    TokBuf& link = blk;  // link prefix or computed-value block behind the view's bytes
    link.n = 0;
    if (lcx) {
      for (int i = 0; i < s.n; i++) lcx->Byte(s.out[i]);
      if (s.page_start) lcx->PageEnd(false);
      if (s.title_end) lcx->BuildCurrent(&link);
    }
    if (comp && view.zone() == XmlView::kBody) {
      if (s.page_start) comp->NewPage();
      Buf v;
      bool due = false;
      for (int i = 0; i < s.n; i++) {
        const bool allow = !due && !s.title_end && link.n == 0;
        if (comp->Byte(s.out[i], allow, &v) && allow) due = true;
      }
      if (due) {
        link.push(kTokCopyMark);
        link.bytes(v.a, size_t(v.n));
        link.push(kTokCopyEnd);
      }
    } else if (comp && s.page_start) {
      comp->NewPage();
    }
    if (s.doc_start) {
      BeginDoc();
      SetGate(0);
      return PpmdRows();
    }
    if (s.n > 0) {
      int toks[sizeof(s.out)];
      for (int i = 0; i < s.n; i++) toks[i] = TokenOf(s.out[i]);
      const float* pr = prior_s;
      if (s.live && s.remap != XmlView::kNoRemap) {
        std::memcpy(prior_v, prior_s, sizeof(prior_v));
        view.RemapPrior(prior_v, s.remap);
        pr = prior_v;
      }
      // The view's last byte is the stream row when it equals the stream byte; everything
      // else the view adds is an inserted row.
      const bool same = s.n == 1 && s.out[0] == byte;
      FeedBlock(toks, s.n, s.live && link.n == 0, pr, true, 1, same ? 0 : 1);
      if (link.n) {
        const int p = link.t[0] == kTokCopyMark ? 8 : 9;
        FeedBlock(link.t, link.n, s.live, pr, false, p, p);
      }
    }
    if (s.live) {
      SetGate(0);
      return LiveRows(s.remap, true);
    }
    SetGate(s.zone);
    if (s.zone == 4) ++st.pending_bytes;
    return Neutral();
  }

  // plain (SPEC 11 steps 7, 13 without the page-form parts)
  if (at_anchor) {
    BeginDoc();  // the anchor's last token is consumed, not fed
    SetGate(0);
    return PpmdRows();
  }
  Feed(tok, true, prior_s, true, 0);
  SetGate(0);
  return LiveRows(XmlView::kNoRemap, true);
}

// ------------------------------------------------------------------ injected path
pred::SlotRows Driver::Impl::InjectedByte(uint8_t byte) {
  ++st.injected_bytes;
  if (inject_kind == InjectKind::kSkip) {
    ++st.skipped_bytes;
    return Neutral();
  }
  // comment_tag (SPEC 11): the contributor block of a page shows the transformer the two day
  // bytes instead of the models' lead bytes
  const int idx = inject_index++;
  if (idx < 2 && tag_bytes[idx] >= 0) byte = uint8_t(tag_bytes[idx]);
  const int tok = TokenOf(byte);
  if (tok < 0) return Neutral();  // SPEC: E208; a guard (see StreamByte)
  if (inject_left < 0) {
    // unknown block length: hold back by one byte, the last one is fed at EndInject
    if (held >= 0) Feed(held, false, Prior0(), false, 2);
    held = tok;
    return Neutral();
  }
  const bool last = inject_left == 1;
  bool read_byte = last;
  const bool end_mark = copy_end_len > 0 && inject_left == copy_end_len;
  if (end_mark) read_byte = false;
  Feed(tok, read_byte, read_byte ? prior_s : Prior0(), false, 2);
  if (end_mark) Feed(kTokCopyEnd, last, last ? prior_s : Prior0(), false, 2);
  --inject_left;
  if (last) return LiveRows(XmlView::kNoRemap, true);
  return Neutral();
}

// ------------------------------------------------------------------ Driver
Driver::Driver(const tf::Container& weights, const Config& cfg) : m_(new Impl) {
  Impl& m = *m_;
  m.form = cfg.form;
  m.dic = cfg.dict;
  m.doc_cut = cfg.doc_cut;
  m.f = cfg.f;
  m.eng.reset(new tf::Engine(weights));
#ifdef TFDRIVER_ROWCACHE
  m.rc.reset(rowcache::Cache::FromEnv(m.eng.get(), weights));
#endif
  m.width = m.eng->hidden_size();
  m.hidden.assign(size_t(m.width < 192 ? 192 : m.width), 0.0f);
  m.key.assign(m.hidden.size(), 0.0f);
#if SEMCACHE_CATKEY
  m.cat_key.assign(2 * (m.width < 192 ? m.width : 192), 0.0f);
#endif
  for (int b = 0; b < 256; b++)
    m.vocab[b] = (cfg.vocab ? cfg.vocab[b] != 0 : true) && dict::InFrozenSet(uint8_t(b));
  static const dict::Dictionary empty;
  // dict_late (w043): the word list is not known yet; the separator is the compressor's
  // PageAnchor of it (the header carries it)
  const dict::Bytes a = cfg.dict_late ? dict::Bytes(cfg.stream.separator.begin(), cfg.stream.separator.end())
                                      : dict::PageAnchor(cfg.dict ? *cfg.dict : empty);
  if (a.size() <= sizeof(m.anchor)) {
    m.anchor_n = int(a.size());
    std::memcpy(m.anchor, a.data(), a.size());
  }
  std::memset(m.win, 0xFF, sizeof(m.win));  // 0xFF is no token: no match before |anchor| bytes
  std::memcpy(m.prior_s, Prior0(), sizeof(m.prior_s));
  for (int b = 0; b < 256; b++) m.row[b] = m.fw_row[b] = 1.0f;
  m.view.Init(cfg.dict, m.f);
  // generic-mode link context: a small index (the inputs are short)
  if (cfg.form == Form::kXmlView && m.f.link_context && m.f.xml_link_context)
    m.lcx.reset(new LinkContext(16));
  if (cfg.form == Form::kXmlView && m.f.computed_values) {
    m.comp.reset(new Computed);
    m.comp->Init(cfg.dict);
  }
  if (cfg.form == Form::kPageForm) m.pf.reset(new PageForm(&m, cfg));
}

Driver::~Driver() {}

const pred::GateCtx* Driver::Gate() { return &m_->gate; }
const float* Driver::LastHidden() { return m_->hidden.data(); }
#if SEMCACHE_CATKEY
const float* Driver::CatKey() const { return m_->cat_key.data(); }
#endif
const float* Driver::LastKey() const { return m_->key.data(); }
int Driver::Width() const { return m_->width; }
const Stats& Driver::stats() const { return m_->st; }
void Driver::SetTraceFn(void (*fn)(void*, const RowTrace&), void* ctx) {
  m_->trace_fn = fn;
  m_->trace_ctx = ctx;
}
tf::Engine& Driver::engine() { return *m_->eng; }

pred::SlotRows Driver::InitialRows() {
  Impl& m = *m_;
  // SPEC 11: output row and fast-weight row start as all ones (a flat row).
  for (int b = 0; b < 256; b++) m.row[b] = m.fw_row[b] = m.free_row[b] = m.vocab[b] ? 1.0f : 0.0f;
  m.fw_pending = false;
  pred::SlotRows r;
  r.tf = r.fw = pred::RowKind::kLive;
  r.tf_row = m.row;
  r.fw_row = m.fw_row;
  r.free_row = m.free_row;
  return r;
}

pred::SlotRows Driver::StepByte(uint8_t byte, bool injected, const float* ppmd_row,
                                int match_byte, int match_len) {
  Impl& m = *m_;
  m.MakePrior(ppmd_row);
  if (injected || m.in_inject) return m.InjectedByte(byte);
  return m.StreamByte(byte, ppmd_row, match_byte, match_len);
}

void Driver::TfOnlyByte(uint8_t byte, const float* ppmd_row) {
  Impl& m = *m_;
  ++m.st.tf_only_bytes;
  const int tok = TokenOf(byte);
  if (tok < 0) return;
  m.MakePrior(ppmd_row);
  if (!m.in_inject) {  // outside a bracket: a block of one byte
    m.Feed(tok, true, m.prior_s, false, 3);
    return;
  }
  if (m.held >= 0) m.Feed(m.held, false, Prior0(), false, 3);
  m.held = tok;
}

void Driver::BeginInject(InjectKind k, int n) {
  Impl& m = *m_;
  m.in_inject = true;
  m.inject_kind = k;
  m.fw_pending = false;  // the new block supersedes the previous read row
  m.inject_left = k == InjectKind::kPrompt ? n : -1;
  m.held = -1;
  m.inject_index = 0;
  if (k != InjectKind::kPrompt) m.tag_bytes[0] = m.tag_bytes[1] = -1;
}

pred::SlotRows Driver::EndInject(InjectKind k) {
  Impl& m = *m_;
  pred::SlotRows r;
  r.tf = r.fw = pred::RowKind::kOff;
  if (m.held >= 0) {
    // the last byte of the block: read, with the PPMd prior of the next stream byte
    m.Feed(m.held, true, m.prior_s, false, k == InjectKind::kAlias ? 3 : 2);
    m.held = -1;
    if (k == InjectKind::kPrompt) r = m.LiveRows(XmlView::kNoRemap, true);
  }
  m.in_inject = false;
  m.inject_left = -1;
  m.tag_bytes[0] = m.tag_bytes[1] = -1;  // armed for exactly one block
  // The last prompt row predicts the next stream token, including when its length was known.
  return r;
}

void Driver::WarmUp(int repeats) {
#ifdef TFDRIVER_WARM_TEXT
  Impl& m = *m_;
  static const dict::Dictionary empty;
  const std::string text = WarmText();
  const dict::Bytes s = dict::WrtEncodeBody(text, m.dic ? *m.dic : empty);
  const Stats keep = m.st;
  bool pending = false;
  for (int r = 0; r < repeats; r++) {
    XmlView v;
    v.Init(m.dic, m.f);
    m.BeginDoc();
    for (uint8_t b : s) {
      XmlView::Step st;
      v.Byte(b, &st);
      if (st.doc_start) m.BeginDoc();
      for (int i = 0; i < st.n; i++) {
        const int t = TokenOf(st.out[i]);
        if (t < 0) continue;
        if (pending && m.f.fast_weights) m.eng->fw_update(t);
        m.Feed(t, true, Prior0(), false, 10);
        pending = true;
      }
    }
  }
  const uint64_t warm = m.st.rows - keep.rows;
  m.st = keep;
  m.st.warm_rows = warm;
  m.BeginDoc();
  m.doc_open = false;  // the first stream row opens the first real document
  m.prev1 = m.prev2 = tf::kNoPred;
  m.fw_pending = false;
#else
  (void)repeats;  // not compiled in (TFDRIVER_WARM_TEXT): static bytes count in the score
#endif
}

void Driver::SetEngineEnabled(bool on) { m_->engine_on = on; }

void Driver::SetCopyEndLen(int n) { m_->copy_end_len = n; }

// (dict_late is page form only: the XML view's patterns are never read there; the anchor
// came from the separator)
void Driver::DictionaryReady(const pages::RedirectMarks& marks) {
  if (m_->pf) m_->pf->DictionaryReady(marks);
}

int Driver::ForcedByte() { return m_->pf ? m_->pf->Forced() : -1; }

const pages::AliasTable* Driver::AliasTable(bool* closed_now) const {
  *closed_now = false;
  return m_->pf ? m_->pf->Table(closed_now) : nullptr;
}

bool Driver::TakeSynonyms(uint64_t* title_key, std::vector<uint64_t>* keys) {
  return m_->pf ? m_->pf->TakeSynonyms(title_key, keys) : false;
}

}  // namespace tfdriver
