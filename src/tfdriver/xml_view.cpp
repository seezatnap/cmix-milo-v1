// xml_view.cpp -- generic-mode view of raw XML page records (Form::kXmlView).
//
// Not in the spec: the original feeds the raw XML of the generic mode to the model as it is.
// The weights only ever saw the page form (SPEC 3 "The page form", "Line transforms"):
//   title line, body, comment line, separator; no XML tags; links and templates with single
//   brackets/braces (runs of 1 and 2 swapped); entities decoded (&lt; -> <, &amp; -> &&, ...).
// Raw XML differs from that exactly in those places, so this automaton translates the stream
// on the fly into that view, causally:
//   * between the page anchor and <title>, and between </title> and the opening text tag, and
//     from </text> to the next anchor, nothing is fed (gate zone 1, neutral slot rows);
//   * <title> starts a document (the first title byte is predicted by PPMd's row, as behind a
//     separator in the page form); </title> becomes the title's line feed, fed when the text
//     tag completes so its read row (with the PPMd prior of the first body byte) predicts it;
//   * a bracket/brace run of length s is shown as length 1<->2 (s >= 3 unchanged); the byte
//     behind a run of one stream bracket cannot be predicted before the run is known and gets
//     a neutral row (zone 4);
//   * an entity (stream bytes of its WRT form) is shown as its page-form bytes; the bytes after
//     the '&' get neutral rows until it resolves; '&' itself is predicted with the summed
//     probability of all page-form bytes an entity can begin with.
// Measured in tests/tfdriver_eval_bench.cpp (see the table in the report).
#include <cstring>

#include "internal.h"

namespace tfdriver {

namespace {
int KindOf(uint8_t view0) {
  switch (view0) {
    case sb::kLt: return 1;
    case sb::kGt: return 2;
    case sb::kQuot: return 3;
    default: return 0;
  }
}
bool IsBracket(uint8_t b) {
  return b == sb::kLBrk || b == sb::kRBrk || b == sb::kLBrace || b == sb::kRBrace;
}
void Enc(XmlView::Pat* out, const char* s, const dict::Dictionary* d) {
  static const dict::Dictionary empty;
  out->set(dict::WrtEncodeBody(reinterpret_cast<const uint8_t*>(s), std::strlen(s), d ? *d : empty));
}
// Raw XML -> page form (SPEC 3, line transforms steps 1, 2, 4 inside a text), as pairs of
// NUL-terminated strings (raw form, view form).
// Body (text lines but the last): the ampersand in front of '"', '<', '>' is removed (step 4);
// the view cannot know the last line in advance and always removes it there.
const char kEntText[] =
    "&lt;\0<\0&gt;\0>\0&quot;\0\"\0&amp;\0&&\0&amp;quot;\0&\"\0&amp;lt;\0&<\0&amp;gt;\0&>\0"
    "&amp;nbsp;\0&&!\0&amp;ndash;\0&&*\0&amp;mdash;\0&&^\0&amp;deg;\0&&\xC2\xB0\0"
    "&amp;sup2;\0&&\x0B\0&amp;times;\0&&\xC3\x97";
// Titles (and, in the original, the last text line) keep that ampersand.
const char kEntKeep[] =
    "&lt;\0&<\0&gt;\0&>\0&quot;\0&\"\0&amp;\0&&\0&amp;quot;\0&&\"\0&amp;lt;\0&&<\0&amp;gt;\0&&>\0"
    "&amp;nbsp;\0&&!\0&amp;ndash;\0&&*\0&amp;mdash;\0&&^\0&amp;deg;\0&&\xC2\xB0\0"
    "&amp;sup2;\0&&\x0B\0&amp;times;\0&&\xC3\x97";
int BuildTable(const char* p, const dict::Dictionary* d, XmlView::Entity* out) {
  int n = 0;
  for (int i = 0; i < 13; i++) {
    XmlView::Entity& x = out[n];
    Enc(&x.stream, p, d);
    p += std::strlen(p) + 1;
    Enc(&x.view, p, d);
    p += std::strlen(p) + 1;
    if (!x.stream.n || !x.view.n || x.stream.b[0] != sb::kAmp) continue;
    x.kind = KindOf(x.view.b[0]);  // the view byte the stream '&' stands for
    n++;
  }
  return n;
}
}  // namespace

void XmlView::Pat::set(const dict::Bytes& v) {
  n = 0;
  if (v.size() > sizeof(b)) return;
  std::memcpy(b, v.data(), v.size());
  n = uint8_t(v.size());
}

void XmlView::Init(const dict::Dictionary* d, const Features& f) {
  f_ = f;
  Enc(&p_title_, "<title>", d);
  Enc(&p_text_, "<text xml:space=\"preserve\">", d);
  Enc(&p_text_empty_, "<text xml:space=\"preserve\" />", d);
  Enc(&p_id_, "<id>", d);
  Enc(&p_user_, "<username>", d);
  Enc(&p_ip_, "<ip>", d);
  Enc(&p_ts_, "<timestamp>", d);
  n_text_ = BuildTable(kEntText, d, ents_text_);
  n_keep_ = BuildTable(kEntKeep, d, ents_keep_);
  keep_tab_ = false;
  zone_ = kSeek;
  win_n_ = 0;
  ClearPage();
}

bool XmlView::EndsWith(const Pat& p) const {
  return p.n && win_n_ >= p.n && std::memcmp(win_ + win_n_ - p.n, p.b, p.n) == 0;
}

void XmlView::Push(uint8_t b) {
  if (win_n_ >= 96) {
    std::memmove(win_, win_ + 48, 48);
    win_n_ = 48;
  }
  win_[win_n_++] = b;
}

void XmlView::Emit(uint8_t b, Step* s) {
  if (s->n < int(sizeof(s->out))) s->out[s->n++] = b;
}

void XmlView::ClearPage() {
  title_n_ = 0;
  f_id_.n = f_who_.n = f_date_.n = 0;
  capture_ = 0;
}

// The longest entity of the table in use whose stream form is a prefix of got[0..n) and at most
// `limit` long; its length (0 none) and *idx.
int XmlView::LongestFull(const uint8_t* got, int n, int limit, int* idx) const {
  const Entity* e = Ents();
  int best = 0;
  *idx = -1;
  for (int i = 0; i < NEnts(); i++) {
    const Pat& p = e[i].stream;
    if (p.n <= limit && p.n <= n && p.n > best && std::memcmp(p.b, got, p.n) == 0) {
      best = p.n;
      *idx = i;
    }
  }
  return best;
}

void XmlView::Process(uint8_t b, Step* s) {
  const Entity* E = Ents();
  if (ent_n_) {
    ent_[ent_n_++] = b;
    bool prefix = false;
    int full = -1;
    for (int i = 0; i < NEnts(); i++) {
      const Pat& p = E[i].stream;
      if (p.n < ent_n_ || std::memcmp(p.b, ent_, size_t(ent_n_)) != 0) continue;
      if (p.n == ent_n_) full = i;
      else prefix = true;
    }
    if (prefix) return;  // a longer entity is still possible
    if (full >= 0) {
      for (int k = 0; k < E[full].view.n; k++) Emit(E[full].view.b[k], s);
      ent_count_[E[full].kind]++;
      n_ent_++;
      ent_n_ = 0;
      return;
    }
    // mismatch: the longest entity that is a proper prefix, then the rest as plain bytes
    uint8_t got[32];
    const int gn = ent_n_;
    std::memcpy(got, ent_, size_t(gn));
    ent_n_ = 0;
    int idx;
    int len = LongestFull(got, gn, gn - 1, &idx);
    if (idx >= 0) {
      for (int k = 0; k < E[idx].view.n; k++) Emit(E[idx].view.b[k], s);
      ent_count_[E[idx].kind]++;
      n_ent_++;
    } else {
      Emit(got[0], s);
      len = 1;
    }
    for (int i = len; i < gn; i++) Process(got[i], s);
    return;
  }
  if (brk_c_) {
    if (b == brk_c_) {
      ++brk_s_;
      // stream run s -> view run: 1 -> 2, 2 -> 1, s >= 3 -> s.  Fed so far: s=2: 1, s=3: 3.
      if (brk_s_ == 3) Emit(b, s);
      Emit(b, s);
      return;
    }
    if (brk_s_ == 1) {
      Emit(brk_c_, s);
      Emit(brk_c_, s);
    }
    brk_c_ = 0;
    brk_s_ = 0;
  }
  if (f_.xml_brackets && IsBracket(b)) {
    brk_c_ = b;
    brk_s_ = 1;
    return;
  }
  if (f_.xml_entities && b == sb::kAmp && NEnts()) {
    ent_[ent_n_++] = b;
    return;
  }
  Emit(b, s);
}

void XmlView::Flush(Step* s) {
  if (ent_n_) {
    uint8_t got[32];
    const int gn = ent_n_;
    std::memcpy(got, ent_, size_t(gn));
    ent_n_ = 0;
    int idx;
    int len = LongestFull(got, gn, gn, &idx);
    if (idx >= 0) {
      const Entity& e = Ents()[idx];
      for (int k = 0; k < e.view.n; k++) Emit(e.view.b[k], s);
    } else {
      len = 0;
    }
    for (int i = len; i < gn; i++) Emit(got[i], s);
  }
  if (brk_c_ && brk_s_ == 1) {
    Emit(brk_c_, s);
    Emit(brk_c_, s);
  }
  brk_c_ = 0;
  brk_s_ = 0;
}

void XmlView::Byte(uint8_t b, Step* s) {
  s->n = 0;
  s->doc_start = s->live = s->page_start = s->title_end = false;
  s->zone = 0;
  s->remap = kNoRemap;
  Push(b);
  ++zone_bytes_;
  auto to = [&](Zone z) {
    zone_ = z;
    zone_bytes_ = 0;
  };
  ++pos_;
  // titles keep the ampersand in front of '"' '<' '>' (a pending entity keeps its table)
  if (!ent_n_) keep_tab_ = zone_ == kTitle;
  if (zone_ == kSeek || zone_ == kHead) feed_page_ = pos_ <= f_.xml_feed_head;  // per page
  const bool feed = feed_page_;
  auto plain = [&]() {
    Emit(b, s);
    s->live = true;
  };
  switch (zone_) {
    case kSeek:
      if (f_.xml_hide_head && EndsWith(p_title_)) {
        to(kTitle);
        s->page_start = true;
        ClearPage();
        s->doc_start = true;
        return;
      }
      Emit(b, s);
      s->live = true;
      return;
    case kHead:
      if (EndsWith(p_title_)) {
        to(kTitle);
        s->page_start = true;
        ClearPage();
        if (feed) return plain();
        s->doc_start = f_.xml_page_rows != 1;  // with held titles the rows start the document
        if (!s->doc_start) s->zone = 1;
      } else if (EndsWith(p_text_)) {  // a page without a title
        to(kBody);
        if (feed) return plain();
        s->doc_start = true;
      } else if (zone_bytes_ > 4096) {
        to(kSeek);
        s->doc_start = true;
      } else if (feed) {
        plain();
      } else {
        s->zone = 1;
      }
      return;
    case kTitle:
      if (b == sb::kLt && !ent_n_) {  // "</title>": a raw '<' cannot occur in a title
        if (f_.xml_page_rows == 1) {
          Step t;
          Flush(&t);
          for (int k = 0; k < t.n && title_n_ < int(sizeof(title_buf_)); k++) title_buf_[title_n_++] = t.out[k];
        }
        Flush(s);
        to(kHead2);
        if (feed) {  // the title line ends, then the XML goes on
          Emit(sb::kLf, s);
          s->title_end = true;
          return plain();
        }
        title_nl_due_ = true;
        s->zone = 1;
        return;
      }
      if (zone_bytes_ > 2048) {  // not a title: give up the view
        Flush(s);
        to(kSeek);
        Emit(b, s);
        s->live = true;
        return;
      }
      if (f_.xml_page_rows == 1) {  // the title is held back until the rows are known
        Step t;
        Process(b, &t);
        if (title_n_ < 512)
          for (int k = 0; k < t.n && title_n_ < int(sizeof(title_buf_)); k++) title_buf_[title_n_++] = t.out[k];
        s->zone = 1;
        return;
      }
      Process(b, s);
      if (Pending()) s->zone = 4;
      else s->live = s->n > 0, s->remap = kTitleRemap;
      return;
    case kHead2:
      if (f_.xml_page_rows) {  // capture the header fields
        if (capture_) {
          Pat& f = capture_ == 1 ? f_id_ : capture_ == 2 ? f_who_ : f_date_;
          if (b == sb::kLt || f.n >= 64) capture_ = 0;
          else if (capture_ != 3 || f.n < 10) f.push(b);
        } else if (EndsWith(p_id_) && !f_id_.n) {
          capture_ = 1;
        } else if ((EndsWith(p_user_) || EndsWith(p_ip_)) && !f_who_.n) {
          capture_ = 2;
        } else if (EndsWith(p_ts_) && !f_date_.n) {
          capture_ = 3;
        }
      }
      if (EndsWith(p_text_)) {
        to(kBody);
        if (feed) return plain();
        if (title_nl_due_) {
          if (f_.xml_page_rows == 1) {
            PageRows(s);
            for (int k = 0; k < title_n_; k++) Emit(title_buf_[k], s);
          }
          Emit(sb::kLf, s);
          s->title_end = true;
          if (f_.xml_page_rows == 2) PageRows(s);
          title_nl_due_ = false;
          s->live = true;
          s->remap = kBodyRemap;
        } else {
          s->doc_start = true;
        }
      } else if (EndsWith(p_text_empty_)) {
        to(kTail);
        title_nl_due_ = false;
        if (feed) return plain();
        s->zone = 1;
      } else if (zone_bytes_ > 16384) {
        to(kSeek);
        s->doc_start = true;
      } else if (feed) {
        plain();
      } else {
        s->zone = 1;
      }
      return;
    case kBody:
      if (b == sb::kLt && !ent_n_) {  // "</text>"
        Flush(s);
        to(kTail);
        if (feed) return plain();
        s->zone = 1;
        return;
      }
      Process(b, s);
      if (Pending()) s->zone = 4;
      else s->live = s->n > 0, s->remap = kBodyRemap;
      return;
    case kTail:
      if (zone_bytes_ > 65536) {
        to(kSeek);
        s->doc_start = true;
        return;
      }
      if (feed) return plain();
      s->zone = 1;
      return;
  }
}

// The page metadata rows (SPEC 11) from the XML header: the page index of the article order is
// unknown here and left out; the id, the contributor and the date, each with a line feed, at
// most 64 bytes in total, a row that does not fit is dropped whole.
void XmlView::PageRows(Step* s) {
  const Pat* rows[3] = {&f_id_, &f_who_, &f_date_};
  int used = 0;
  for (const Pat* r : rows) {
    if (!r->n || used + r->n + 1 > 64) continue;
    used += r->n + 1;
    for (int k = 0; k < r->n; k++) Emit(r->b[k], s);
    Emit(sb::kLf, s);
  }
}

int XmlView::OnAnchor() {
  if (zone_ == kSeek) return -1;
  ent_n_ = 0;
  brk_c_ = 0;
  brk_s_ = 0;
  title_nl_due_ = false;
  zone_ = kHead;
  zone_bytes_ = 0;
  return 1;
}

void XmlView::RemapPrior(float* p, int remap) const {
  if (!f_.xml_remap || remap == kNoRemap) return;
  const int tA = TokenOf(sb::kAmp), tL = TokenOf(sb::kLt), tG = TokenOf(sb::kGt),
            tQ = TokenOf(sb::kQuot), tN = TokenOf(sb::kLf);
  const float a = p[tA], lt = p[tL];
  const float T = float(ent_count_[0] + ent_count_[1] + ent_count_[2] + ent_count_[3]);
  if (f_.xml_entities) {
    p[tA] = F16(a * float(ent_count_[0]) / T);
    p[tL] = F16(a * float(ent_count_[1]) / T);
    p[tG] = F16(p[tG] + a * float(ent_count_[2]) / T);
    p[tQ] = F16(p[tQ] + a * float(ent_count_[3]) / T);
  } else {
    p[tL] = 0.0f;
  }
  // a stream '<' ends the title / the body: in the view that is the line feed
  p[tN] = F16(p[tN] + lt);
}

void XmlView::RemapRow(float* row, int remap) const {
  if (!f_.xml_remap || remap == kNoRemap) return;
  if (f_.xml_entities) {
    row[sb::kAmp] = row[sb::kAmp] + row[sb::kLt] + row[sb::kGt] + row[sb::kQuot];
    row[sb::kGt] = row[sb::kQuot] = 0.0f;
  }
  if (remap == kTitleRemap) {
    row[sb::kLt] = row[sb::kLf];  // the title's line feed is "</title>"
    row[sb::kLf] = 0.0f;
  } else {
    row[sb::kLt] = 0.0f;  // "</text>": left to the other models
  }
}

}  // namespace tfdriver
