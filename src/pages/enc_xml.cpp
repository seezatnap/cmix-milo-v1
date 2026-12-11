// enc_xml.cpp -- COMPRESSOR ONLY: strict parsing of page records, the
// document split, the conformance tests and the forward field transform of
// the SPEC form (SPEC 3 "Line transforms on page lines"; see specform notes
// below). Never linked into the decompressor.
#include "internal.h"

namespace pages {
using namespace detail;

// The SPEC form: the SPEC's line transforms of page lines (SPEC 3 "Line
// transforms on page lines"), byte for byte, as a field transform with an
// exact inverse. This is the default ("spec") text form: the shipped
// transformer weights were trained on these bytes.
//
// Encoder, per line of a field:
//  1. hent:  &amp; -> "&&"; &quot; &lt; &gt; -> '&' + the character. Directly
//     behind the "&&" of an &amp;, the escape 0x03 is inserted if the next
//     input character is one of  " < > ! * ^ 0x0B  or the UTF-8 characters
//     superscript two/three, registered, degree, euro, multiplication,
//     minus, element-of, rightwards arrow. ("Next character" is read in the
//     XML input; a raw " < > cannot stand there in strict XML, so the
//     reading in the converted text gives the same bytes.)
//  2. hent2: behind "&&": quot; -> '"', nbsp; -> '!', ndash; -> '*',
//     mdash; -> '^', deg; -> U+00B0, sup2; -> 0x0B, times; -> U+00D7,
//     lt; -> '<', gt; -> '>'.
//  3. hent5: behind "&&": '#' + decimal (no leading 0, ';' terminated, value
//     > 255) -> the second '&' becomes 0x05, the reference its UTF-8 bytes.
//     Invertibility hole of the SPEC: a value >= 0x110000 is dropped there
//     without a way back, and a surrogate (U+D800..DFFF) yields bytes the
//     WRT grammar automaton forbids. We do not change the common-case
//     bytes; such a page is reported non-conforming and travels verbatim as
//     junk (0 pages in enwik9).
//  4. removeamp: on text lines with the text flag set -- every line of a
//     multi-line text except its last; never on one-line texts, titles,
//     comments or marks -- the byte in front of every '"', '<', '>' (the
//     ampersand of step 1 or 2) is deleted.
//  5. hent9: runs of exactly one / two of { } [ ] are swapped.
// Census control bytes: the census stages run before the page form (SPEC 5
// "Position in the pipeline": the legacy number transform writes 0x01..0x05
// into census-like text bodies, the template split leaves stubs with 0x01 /
// 0x02 in the body). Text bodies therefore admit 0x01..0x05 and pass them
// through unchanged; titles, comments and names stay strict. Conflicts with
// the page form's own control bytes, byte by byte:
//   0x01 redirect-body escape: only on redirect-block bodies, whose first
//        byte is always coded (a body starting with 0x01 gets another 0x01);
//        census pages are never in the redirect block.
//   0x02 / 0x03 mark and comment lines: the SPEC form finds them by position
//        (flag line, mark line only if it starts with 0x02, then the always
//        present comment line), never by scanning body lines.
//   0x03 hent escape behind "&&": a raw 0x03 directly behind &amp; would be
//        read as the escape -- 0x03 is added to the escape set (raw XML has no
//        0x03, so this never fires on enwik9 without census bytes).
//   0x05 numeric-reference mark: only read directly behind a single '&',
//        which the form never writes in front of a raw byte.
//   0x04 komm escape: only at the start of a comment line.
// Exactness is still checked per page by trial inversion.
// Decoder (SPEC order): step 5, re-insert '&' in front of " < > on flagged
// lines, hent6 (& 0x05 UTF-8 -> &amp;#N;), hent1 (&& & " & < & > -> the XML
// entities), hent3 (behind &amp;: drop 0x03, or " < > ! * ^ deg 0x0B times
// -> the entity names).
namespace {

// Characters behind &amp; that get the 0x03 escape (hent, step 1).
const char* const kEsc[] = {
    "\"", "<", ">", "!", "*", "^", "\x0B",
    "\xC2\xB2", "\xC2\xB3", "\xC2\xAE", "\xC2\xB0", "\xE2\x82\xAC", "\xC3\x97",
    "\xE2\x88\x92", "\xE2\x88\x88", "\xE2\x86\x92",
    // Not in the SPEC's set: a census control byte 0x03 directly behind
    // &amp; would otherwise read as the escape itself (never in raw XML,
    // so no cost on enwik9).
    "\x03",
};
inline bool lit(std::string_view s, size_t i, std::string_view l) {
  return s.size() - i >= l.size() && memcmp(s.data() + i, l.data(), l.size()) == 0;
}
// One line (no LF) through steps 1-4.
bool enc_line(std::string_view x, bool ra, bool ctl, std::string& o) {
  size_t start = o.size();
  size_t n = x.size();
  for (size_t i = 0; i < n;) {
    uint8_t c = (uint8_t)x[i];
    if (c == '&') {
      if (lit(x, i, "&amp;")) {
        i += 5;
        bool done = false;
        for (int e = 0; e < 9; ++e) {
          if (lit(x, i, kHent2Name[e])) {
            o += "&&";
            o += kHent2Code[e];
            i += strlen(kHent2Name[e]);
            done = true;
            break;
          }
        }
        if (done) continue;
        if (i + 1 < n && x[i] == '#' && x[i + 1] >= '1' && x[i + 1] <= '9') {
          size_t j = i + 1;
          uint64_t v = 0;
          while (j < n && is_digit(x[j]) && j - i <= 12) v = v * 10 + (uint64_t)(x[j++] - '0');
          if (j < n && x[j] == ';' && j - i - 1 <= 12 && v > 255) {
            // SPEC hole: >= 0x110000 is dropped, surrogates break the WRT
            // grammar. Not representable -> the page is non-conforming.
            if (v > 0x10FFFF || (v >= 0xD800 && v < 0xE000)) return false;
            o += "&\x05";
            put_utf8(o, (uint32_t)v);
            i = j + 1;
            continue;
          }
        }
        o += "&&";
        for (const char* e : kEsc)
          if (lit(x, i, e)) { o += '\x03'; break; }
        continue;
      }
      if (lit(x, i, "&quot;")) { o += "&\""; i += 6; continue; }
      if (lit(x, i, "&lt;")) { o += "&<"; i += 4; continue; }
      if (lit(x, i, "&gt;")) { o += "&>"; i += 4; continue; }
      return false;
    }
    if (c == '"' || c == '<' || c == '>') return false;
    if (c < 0x20 && c != '\t' && !(ctl && c >= 0x01 && c <= 0x05)) return false;
    o.push_back((char)c);
    ++i;
  }
  if (ra) {
    // removeamp: drop the byte in front of every " < > (always an '&').
    std::string t;
    t.reserve(o.size() - start);
    for (size_t k = start; k < o.size(); ++k) {
      char c = o[k];
      if (c == '"' || c == '<' || c == '>') {
        if (t.empty() || t.back() != '&') return false;
        t.back() = c;
      } else {
        t.push_back(c);
      }
    }
    o.resize(start);
    o += t;
  }
  return true;
}
}  // namespace

bool spec_encode_field(FieldKind k, std::string_view x, std::string& out) {
  std::string o;
  o.reserve(x.size() + 16);
  // Lines of a multi-line text are flagged (removeamp) except the last.
  bool multi = k == FieldKind::kText && x.find('\n') != std::string_view::npos;
  size_t a = 0;
  for (;;) {
    size_t e = x.find('\n', a);
    bool last = e == std::string_view::npos;
    if (!enc_line(x.substr(a, last ? x.size() - a : e - a), multi && !last, k == FieldKind::kText, o))
      return false;
    if (last) break;
    o.push_back('\n');
    a = e + 1;
  }
  bracket_swap(o);
  out.swap(o);
  return true;
}

bool encode_field(FormMode m, FieldKind k, std::string_view x, std::string& out) {
#if PAGES_NATIVE_FORM
  if (m == FormMode::kNative) return field_to_form(x, out);
#else
  (void)m;
#endif
  return spec_encode_field(k, x, out);
}

// ---------------------------------------------------------------- pages

namespace {
struct Reader {
  std::string_view s;
  size_t pos = 0;
  bool lit(std::string_view l) {
    if (s.size() - pos >= l.size() && memcmp(s.data() + pos, l.data(), l.size()) == 0) {
      pos += l.size();
      return true;
    }
    return false;
  }
  // Content up to `close` (exclusive), which must be followed by LF.
  bool until(std::string_view close, std::string_view& v, bool allow_lf) {
    size_t e = s.find(close, pos);
    if (e == std::string_view::npos) return false;
    v = s.substr(pos, e - pos);
    if (!allow_lf && v.find('\n') != std::string_view::npos) return false;
    pos = e + close.size();
    return true;
  }
};
// Values that travel as plain bytes (names, ips, restrictions): no control
// bytes at all (tab and LF are field separators in the block), and they
// must be valid XML text (no raw '<' etc.) for write_page to be the inverse.
bool plain_ok(std::string_view v) {
  if (v.empty()) return false;
  for (uint8_t c : v)
    if (c < 0x20 || c == '<' || c == '>' || c == '"') return false;
  return true;
}
// The form of a field must not create a line that ends in the separator,
// which the page-form decoder would take as the page end.
bool form_lines_safe(std::string_view f) {
  std::string_view sep = kSep.substr(0, kSep.size() - 1);  // without LF
  size_t start = 0;
  for (;;) {
    size_t e = f.find('\n', start);
    std::string_view line = f.substr(start, e == std::string_view::npos ? f.size() - start : e - start);
    if (ends_with(line, sep)) return false;
    if (e == std::string_view::npos) return true;
    start = e + 1;
  }
}
}  // namespace

bool parse_page(std::string_view xml, Page& p, FormMode m) {
  Reader r{xml};
  std::string_view v;
  p = Page();
  if (!r.lit("  <page>\n    <title>")) return false;
  if (!r.until("</title>\n", v, false)) return false;
  p.title.assign(v);
  if (!r.lit("    <id>") || !r.until("</id>\n", v, false) || !parse_u64(v, p.id)) return false;
  if (p.id < 1 || p.id > kMaxPageId) return false;
  if (r.lit("    <restrictions>")) {
    if (!r.until("</restrictions>\n", v, false) || !plain_ok(v)) return false;
    p.has_restrictions = true;
    p.restrictions.assign(v);
  }
  if (!r.lit("    <revision>\n      <id>") || !r.until("</id>\n", v, false) ||
      !parse_u64(v, p.rev_id))
    return false;
  if (p.rev_id < 1 || p.rev_id > kMaxRevId) return false;
  if (!r.lit("      <timestamp>") || !r.until("</timestamp>\n", v, false)) return false;
  int y, dv, sod;
  if (!parse_iso_ts(v, y, dv, sod)) return false;
  p.timestamp.assign(v);
  if (!r.lit("      <contributor>\n")) return false;
  if (r.lit("        <username>")) {
    if (!r.until("</username>\n", v, false) || !plain_ok(v)) return false;
    p.contributor.assign(v);
    if (!r.lit("        <id>") || !r.until("</id>\n", v, false) || !parse_u64(v, p.user_id))
      return false;
    if (p.user_id > kMaxRevId) return false;
  } else if (r.lit("        <ip>")) {
    if (!r.until("</ip>\n", v, false) || !plain_ok(v)) return false;
    p.is_ip = true;
    p.contributor.assign(v);
  } else {
    return false;
  }
  if (!r.lit("      </contributor>\n")) return false;
  if (r.lit("      <minor />\n")) p.minor = true;
  if (r.lit("      <comment>")) {
    if (!r.until("</comment>\n", v, true)) return false;
    p.has_comment = true;
    p.comment.assign(v);
  }
  if (r.lit("      <text xml:space=\"preserve\" />\n")) {
    p.text_self_closing = true;
  } else {
    if (!r.lit("      <text xml:space=\"preserve\">")) return false;
    if (!r.until("</text>\n", v, true)) return false;
    // Empty non-self-closing text is not taken from the input; a lone 0x04 is
    // the page form's mark for an empty element (census stubs).
    if (v.empty() || v == "\x04") return false;
    p.text.assign(v);
  }
  if (!r.lit("    </revision>\n  </page>\n") || r.pos != xml.size()) return false;

  // Conformance of the fields for the page form (and, for the SPEC form,
  // whose inverse is not injective by construction, a trial inversion).
  std::string f, g;
  auto ok = [&](FieldKind k, const std::string& x) {
    if (!encode_field(m, k, x, f)) return false;
    if (m == FormMode::kSpec && (!decode_field(m, k, f, g) || g != x)) return false;
    return true;
  };
  if (!ok(FieldKind::kTitle, p.title) || f.find('\n') != std::string::npos ||
      !form_lines_safe(f))
    return false;
  if (p.has_comment) {
    if (!ok(FieldKind::kComment, p.comment)) return false;
    for (char& c : f) if (c == '\n') c = '\x02';  // as written (0x02 0x02)
    if (!form_lines_safe(f)) return false;
  }
  if (!p.text_self_closing) {
    if (!ok(FieldKind::kText, p.text) || !form_lines_safe(f)) return false;
  }
  // Final guard: the canonical writer reproduces the bytes.
  std::string w;
  w.reserve(xml.size());
  write_page(p, w);
  return w == xml;
}

Document parse_document(std::string_view in, FormMode m) {
  Document d;
  static const std::string_view kStart = "  <page>\n";
  static const std::string_view kEnd = "\n  </page>\n";
  auto add_junk = [&](size_t a, size_t b) {
    if (b <= a) return;
    if (!d.junk.empty() && d.junk.back().before == d.pages.size())
      d.junk.back().bytes.append(in.data() + a, b - a);
    else
      d.junk.push_back({d.pages.size(), std::string(in.substr(a, b - a))});
  };
  // Next page start at a line start, from position `from`.
  auto next_start = [&](size_t from) -> size_t {
    for (;;) {
      size_t s = in.find(kStart, from);
      if (s == std::string_view::npos) return s;
      if (s == 0 || in[s - 1] == '\n') return s;
      from = s + 1;
    }
  };
  size_t pos = 0;
  size_t s = next_start(0);
  while (s != std::string_view::npos) {
    add_junk(pos, s);
    size_t e = in.find(kEnd, s + kStart.size() - 1);
    size_t ns = next_start(s + 1);
    if (e == std::string_view::npos) { pos = s; break; }
    e += kEnd.size();
    Page p;
    if ((ns == std::string_view::npos || ns >= e) && parse_page(in.substr(s, e - s), p, m)) {
      d.pages.push_back(std::move(p));
      pos = e;
      s = next_start(e);
    } else {
      // Non-conforming record: verbatim up to the next page start.
      size_t stop = ns == std::string_view::npos ? in.size() : ns;
      if (ns != std::string_view::npos && ns < e) stop = ns;
      else stop = std::min(stop, e);
      add_junk(s, stop);
      pos = stop;
      s = next_start(stop);
    }
  }
  add_junk(pos, in.size());
  return d;
}

std::string write_document(const Document& d) {
  size_t tot = 0;
  for (auto& j : d.junk) tot += j.bytes.size();
  for (auto& p : d.pages) tot += p.text.size() + p.comment.size() + p.title.size() + 300;
  std::string o;
  o.reserve(tot);
  size_t ji = 0;
  for (size_t i = 0; i <= d.pages.size(); ++i) {
    while (ji < d.junk.size() && d.junk[ji].before == i) o += d.junk[ji++].bytes;
    if (i < d.pages.size()) write_page(d.pages[i], o);
  }
  return o;
}

}  // namespace pages
