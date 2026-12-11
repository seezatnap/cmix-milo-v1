// dec_form.cpp -- decoder side of the page subsystem (also used by the
// compressor's trial inversion): whole-input decode, page form and text
// form of the block back to XML, comment transforms back, coder form of
// the block back to text form, text start back, dictionary article back,
// the SPEC field transform's inverse.
#include <numeric>

#include "internal.h"
#include "coder/z3_math.h"

namespace pages {
using namespace detail;

// ------------------------------------------------------------ headings
namespace {
inline bool is_blank(char c) { return c == ' ' || c == '\t'; }
}  // namespace

// Heading names of a page text, in order (SPEC "Heading lookup").
int64_t detail::heading_find(std::string_view text, std::string_view name, int64_t idx,
                             std::string_view* got) {
  int64_t i = 0;
  size_t start = 0;
  while (start <= text.size()) {
    size_t e = text.find('\n', start);
    if (e == std::string_view::npos) e = text.size();
    std::string_view line = text.substr(start, e - start);
    if (!line.empty() && line[0] == '=') {
      // Trailing blanks/tabs belong to the line end.
      size_t len = line.size();
      while (len && is_blank(line[len - 1])) --len;
      for (int k = 6; k >= 1; --k) {
        if (len < (size_t)(2 * k + 1)) continue;
        bool ok = true;
        for (int i = 0; i < k && ok; ++i)
          ok = line[i] == '=' && line[len - 1 - i] == '=';
        if (!ok) continue;
        size_t a = k, b = len - k;
        while (a < b && is_blank(line[a])) ++a;
        while (b > a && is_blank(line[b - 1])) --b;
        if (a < b) {
          std::string_view hd = line.substr(a, b - a);
          if (idx >= 0 ? i == idx : hd == name) {
            if (got) *got = hd;
            return i;
          }
          ++i;
        }
        break;  // the longest k that frames the line decides
      }
    }
    if (e == text.size()) break;
    start = e + 1;
  }
  return -1;
}

bool cmtidx_decode(Page& p) {
  if (!p.cmt_mark) return true;
  if (!p.has_comment || p.text_self_closing) return false;
  std::string sec;
  if (p.cmt_mark == 1) {
    std::string_view hd;
    if (heading_find(p.text, {}, p.cmt_index, &hd) < 0) return false;
    sec.assign(hd);
  } else if (p.cmt_mark == 2) {
    sec = p.cmt_name;
  } else {
    return false;
  }
  std::string c = "/* " + sec + " */";
  if (!p.comment.empty()) c.push_back(' ');
  c += p.comment;
  p.comment.swap(c);
  p.cmt_mark = 0;
  p.cmt_index = 0;
  p.cmt_name.clear();
  return true;
}

bool komm_decode(std::vector<Page>& st, size_t rb) {
  // Author key -> author id; (author id, body) -> body id; per author the
  // body ids in list order.
  StrTab authors, bodies;
  U64Tab by_number;              // author << 32 | list number -> body id
  std::vector<uint32_t> count;   // list length per author
  std::string k;
  for (size_t i = rb; i < st.size(); ++i) {
    Page& p = st[i];
    if (!p.has_comment || p.comment.empty()) { if (p.komm) return false; continue; }
    k.clear();
    k.push_back(p.is_ip ? 'i' : 'u');
    k += p.contributor;
    k.push_back('\n');
    if (!p.is_ip) put_u64(k, p.user_id);
    uint32_t a = authors.intern(k);
    if (count.size() <= a) count.push_back(0);  // ids are dense
    if (p.komm == 1) {
      uint64_t n;
      if (!parse_u64(p.comment, n) || n == 0 || n > count[a]) return false;
      p.comment.assign(bodies.key(*by_number.get((uint64_t)a << 32 | n)).substr(4));
    } else {
      k.assign((const char*)&a, 4);
      k += p.comment;
      bool added;
      uint32_t id = bodies.intern(k, &added);
      if (!added) return false;
      by_number.at((uint64_t)a << 32 | ++count[a], id);
    }
    p.komm = 0;
  }
  return true;
}

// ------------------------------------------------------- redirect marks

void detail::redirect_decode(std::string_view c, std::string& o) {
  if (c.empty()) return;
  switch (c[0]) {
    case '#': o.append(c); break;
    case 'r': o += "#redirect"; o.append(c.substr(1)); break;
    case 'R': o += "#Redirect"; o.append(c.substr(1)); break;
    case 's': o += "{softredirect"; o.append(c.substr(1)); break;
    case '\x01': o.append(c.substr(1)); break;
    default: o += "#REDIRECT"; o.append(c); break;
  }
}

// ------------------------------------------------- SPEC field inverse
// hent2 table: wiki entity name (behind "&amp;") -> bytes behind "&&".
const char* const detail::kHent2Name[9] = {"quot;", "nbsp;", "ndash;", "mdash;", "deg;",
                                           "sup2;", "times;", "lt;",   "gt;"};
const char* const detail::kHent2Code[9] = {"\"", "!", "*", "^", "\xC2\xB0", "\x0B", "\xC3\x97", "<", ">"};

namespace {
inline bool lit(std::string_view s, size_t i, std::string_view l) {
  return s.size() - i >= l.size() && memcmp(s.data() + i, l.data(), l.size()) == 0;
}
bool dec_line(std::string_view f, bool ra, bool ctl, std::string& o) {
  std::string y;
  if (ra) {
    y.reserve(f.size() + 16);
    for (char c : f) {
      if (c == '"' || c == '<' || c == '>') y.push_back('&');
      y.push_back(c);
    }
  } else {
    y.assign(f);
  }
  const uint8_t* p = (const uint8_t*)y.data();
  size_t n = y.size();
  for (size_t i = 0; i < n;) {
    uint8_t c = p[i];
    if (c != '&') {
      if (c == '"' || c == '<' || c == '>') return false;
      if (c < 0x20 && c != '\t' && !(ctl && c >= 0x01 && c <= 0x05)) return false;
      o.push_back((char)c);
      ++i;
      continue;
    }
    if (i + 1 >= n) return false;
    uint8_t b = p[i + 1];
    if (b == '"') { o += "&quot;"; i += 2; continue; }
    if (b == '<') { o += "&lt;"; i += 2; continue; }
    if (b == '>') { o += "&gt;"; i += 2; continue; }
    if (b == 0x05) {
      uint32_t cp;
      size_t len;
      if (!get_utf8(p + i + 2, n - i - 2, cp, len)) return false;
      o += "&amp;#";
      put_u64(o, cp);
      o.push_back(';');
      i += 2 + len;
      continue;
    }
    if (b != '&') return false;
    o += "&amp;";
    i += 2;
    if (i < n && p[i] == 0x03) {
      // Escaped literal: the next character is copied as it is (it is
      // never '&', so the plain path handles it).
      ++i;
      if (i >= n || p[i] == '&') return false;
      continue;
    }
    std::string_view rest((const char*)p + i, n - i);
    for (int e = 0; e < 9; ++e) {
      if (lit(rest, 0, kHent2Code[e])) {
        o += kHent2Name[e];
        i += strlen(kHent2Code[e]);
        break;
      }
    }
  }
  return true;
}
}  // namespace

bool spec_decode_field(FieldKind k, std::string_view f, std::string& out) {
  std::string y(f);
  bracket_swap(y);
  std::string o;
  o.reserve(y.size() + y.size() / 8);
  std::string_view s = y;
  bool multi = k == FieldKind::kText && s.find('\n') != std::string_view::npos;
  size_t a = 0;
  for (;;) {
    size_t e = s.find('\n', a);
    bool last = e == std::string_view::npos;
    if (!dec_line(s.substr(a, last ? s.size() - a : e - a), multi && !last, k == FieldKind::kText, o))
      return false;
    if (last) break;
    o.push_back('\n');
    a = e + 1;
  }
  out.swap(o);
  return true;
}

bool decode_field(FormMode m, FieldKind k, std::string_view f, std::string& out) {
#if PAGES_NATIVE_FORM
  if (m == FormMode::kNative) return field_from_form(f, out);
#else
  (void)m;
#endif
  return spec_decode_field(k, f, out);
}

// ------------------------------------------------------------ XML out

void write_page(const Page& p, std::string& o) {
  o += "  <page>\n    <title>";
  o += p.title;
  o += "</title>\n    <id>";
  put_u64(o, p.id);
  o += "</id>\n";
  if (p.has_restrictions) {
    o += "    <restrictions>";
    o += p.restrictions;
    o += "</restrictions>\n";
  }
  o += "    <revision>\n      <id>";
  put_u64(o, p.rev_id);
  o += "</id>\n      <timestamp>";
  o += p.timestamp;
  o += "</timestamp>\n      <contributor>\n";
  if (p.is_ip) {
    o += "        <ip>";
    o += p.contributor;
    o += "</ip>\n";
  } else {
    o += "        <username>";
    o += p.contributor;
    o += "</username>\n        <id>";
    put_u64(o, p.user_id);
    o += "</id>\n";
  }
  o += "      </contributor>\n";
  if (p.minor) o += "      <minor />\n";
  if (p.has_comment) {
    o += "      <comment>";
    o += p.comment;
    o += "</comment>\n";
  }
  if (p.text_self_closing) {
    o += "      <text xml:space=\"preserve\" />\n";
  } else {
    o += "      <text xml:space=\"preserve\">";
    o += p.text;
    o += "</text>\n";
  }
  o += "    </revision>\n  </page>\n";
}


// ------------------------------------------------------------ page form

namespace {
bool get_ts10(std::string_view f, std::string& iso) {
  if (f.size() != 10) return false;
  for (char c : f) if (!is_digit(c)) return false;
  int y = (f[0] - '0') * 10 + (f[1] - '0');
  int dv = (f[2] - '0') * 100 + (f[3] - '0') * 10 + (f[4] - '0');
  int sod = 0;
  for (int i = 5; i < 10; ++i) sod = sod * 10 + (f[i] - '0');
  if (dv > 371 || sod >= 86400) return false;
  iso.clear();
  iso_ts(iso, y + 2001, dv, sod);
  int y2, dv2, s2;
  return parse_iso_ts(iso, y2, dv2, s2) && dv2 == dv && s2 == sod;
}
}  // namespace

// Decodes the form into pages in stream order plus the junk pieces.
bool decode_form(std::string_view s, Head& h, std::vector<Page>& st, size_t& junk_pos) {
  size_t pos;
  if (!parse_head(s, h, &pos)) return false;
  size_t n = h.n;
  std::vector<Page>(n).swap(st);
  std::string_view l;
  std::string_view f[3];
  int nf;
  uint64_t prev = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!get_line(s, pos, l)) return false;
    nf = split_tabs(l, f, 3);
    if (nf < 2) return false;
    int64_t d;
    if (!parse_i64(f[0], d) || !parse_u64(f[1], st[i].rev_id)) return false;
    int64_t id = (int64_t)prev + d;
    if (id < 1 || (uint64_t)id > kMaxPageId) return false;
    st[i].id = prev = (uint64_t)id;
    if (nf == 3) {
      st[i].has_restrictions = true;
      st[i].restrictions.assign(f[2]);
    }
  }
  std::vector<uint32_t> bo;
  if (h.flags & kFlagSortedB) {
    std::vector<uint64_t> rev(n);
    for (size_t i = 0; i < n; ++i) rev[i] = st[i].rev_id;
    rank_by_key(rev.data(), n, bo);
  } else {
    bo.resize(n);
    std::iota(bo.begin(), bo.end(), 0);
  }
  StrTab names;
  std::vector<uint64_t> uid;
  for (size_t k = 0; k < n; ++k) {
    if (!get_line(s, pos, l)) return false;
    nf = split_tabs(l, f, 3);
    if (nf < 2) return false;
    Page& p = st[bo[k]];
    if (!get_ts10(f[0], p.timestamp)) return false;
    p.contributor.assign(f[1]);
    if (nf == 3 && !f[2].empty()) {
      if (!parse_u64(f[2], p.user_id)) return false;
      bool added;
      names.intern(p.contributor, &added);
      if (added) uid.push_back(p.user_id);  // keeps the first
    } else if (nf == 3) {
      p.is_ip = true;
    } else {
      int64_t id = names.find(p.contributor);
      if (id >= 0) p.user_id = uid[(size_t)id];
      else p.is_ip = true;
    }
  }
  // Page forms.
#if PAGES_NATIVE_FORM
  const FormMode fm = (h.flags & kFlagSpecForm) ? FormMode::kSpec : FormMode::kNative;
#else
  if (!(h.flags & kFlagSpecForm)) return false;  // native form not compiled in
  const FormMode fm = FormMode::kSpec;
#endif
  std::string tmp;
  for (size_t i = 0; i < n; ++i) {
    size_t e = s.find(kSep, pos);
    if (e == std::string_view::npos) return false;
    std::string_view pg = s.substr(pos, e - pos);  // up to the separator
    pos = e + kSep.size();
    Page& p = st[i];
    // Last line: the flag.
    size_t ll = pg.rfind('\n');
    if (ll == std::string_view::npos) return false;
    std::string_view flag = pg.substr(ll + 1);
    if (flag == "minor") p.minor = true;
    else if (!flag.empty()) return false;
    std::string_view rest = pg.substr(0, ll + 1);  // lines, each with LF
    size_t t = rest.find('\n');
    std::string_view title = rest.substr(0, t);
    rest = rest.substr(t + 1);
    auto last_line = [&](std::string_view r, std::string_view& line) {
      // r ends with LF; returns the last line without LF.
      if (r.empty()) return false;
      size_t q = r.size() >= 2 ? r.rfind('\n', r.size() - 2) : std::string_view::npos;
      size_t a = q == std::string_view::npos ? 0 : q + 1;
      line = r.substr(a, r.size() - 1 - a);
      return true;
    };
    std::string_view line;
    // The body line(s) always exist (at least the LF), so a mark/comment
    // line is only taken if something remains in front of it.
    if (last_line(rest, line) && !line.empty() && line[0] == '\x02' &&
        rest.size() > line.size() + 1) {
      std::string_view m = line.substr(1);
      if (!m.empty() && m[0] == '\x03') {
        if (!decode_field(fm, FieldKind::kMarkName, m.substr(1), p.cmt_name)) return false;
        p.cmt_mark = 2;
      } else {
        uint64_t v;
        if (!parse_u64(m, v) || v > 0xFFFFFFFFu) return false;
        p.cmt_mark = 1;
        p.cmt_index = (uint32_t)v;
      }
      rest = rest.substr(0, rest.size() - line.size() - 1);
    }
    bool have_cl = last_line(rest, line) && rest.size() > line.size() + 1;
    if (fm == FormMode::kSpec) {
      // Positional comment line: empty = no comment element.
      if (!have_cl) return false;
      if (line.empty()) {
        rest = rest.substr(0, rest.size() - 1);
        have_cl = false;
      } else if (line[0] != '\x03') {
        return false;
      }
    } else {
      have_cl = have_cl && !line.empty() && line[0] == '\x03';
    }
    if (have_cl) {
      std::string_view c = line.substr(1);
      p.has_comment = true;
      if (c == "\x02") {
        p.comment.clear();
      } else {
        std::string un;
        for (size_t q = 0; q < c.size(); ++q) {
          if (c[q] == '\x02') {
            if (q + 1 >= c.size() || c[q + 1] != '\x02') return false;
            un.push_back('\n');
            ++q;
          } else {
            un += c[q];
          }
        }
        bool komm_on = (h.flags & kFlagKomm) && i >= h.redirect_block;
        bool digits = !un.empty() && un.size() <= 9;
        for (char ch : un) digits = digits && is_digit(ch);
        if (komm_on && digits) {
          p.komm = 1;
          p.comment = un;
        } else {
          std::string_view u = un;
          if (komm_on && !u.empty() && u[0] == '\x04') { p.komm = 2; u.remove_prefix(1); }
          if (!decode_field(fm, FieldKind::kComment, u, p.comment)) return false;
        }
      }
      rest = rest.substr(0, rest.size() - line.size() - 1);
    }
    // Body (+ its LF).
    if (rest.empty() || rest.back() != '\n') return false;
    std::string_view body = rest.substr(0, rest.size() - 1);
    if (!decode_field(fm, FieldKind::kTitle, title, p.title)) return false;
    if (body.empty()) {
      p.text_self_closing = true;
    } else {
      std::string_view b = body;
      if (i < h.redirect_block) {
        tmp.clear();
        redirect_decode(body, tmp);
        b = tmp;
      }
      if (b == "\x04") p.text.clear();  // empty element (see encode_form)
      else if (!decode_field(fm, FieldKind::kText, b, p.text)) return false;
    }
  }
  junk_pos = pos;
  for (auto& j : h.junk) {
    if (s.size() - pos < j.second) return false;
    pos += j.second;
  }
  if (pos != s.size()) return false;
  return true;
}

bool decode(std::string_view form, std::string& out, const DecodeOptions& opt) {
  if (form.empty()) return false;
  if (form[0] == '0') { out.assign(form.substr(1)); return true; }
  Head h;
  std::vector<Page> st;
  size_t jp;
  if (!decode_form(form, h, st, jp)) return false;
  if (opt.page_unhook && !opt.page_unhook(opt.hook_ctx, st, h.bounds)) return false;
  if ((h.flags & kFlagKomm) && !komm_decode(st, h.redirect_block)) return false;
  size_t n = st.size();
  std::vector<uint32_t> ord;
  if (h.flags & kFlagReorder) {
    // Back to ascending page id (ids are distinct, checked below).
    std::vector<uint64_t> ids(n);
    for (size_t i = 0; i < n; ++i) ids[i] = st[i].id;
    rank_by_key(ids.data(), n, ord);
    for (size_t i = 1; i < n; ++i) if (st[ord[i - 1]].id == st[ord[i]].id) return false;
  } else {
    ord.resize(n);
    for (size_t i = 0; i < n; ++i) ord[i] = (uint32_t)i;
  }
  size_t tot = form.size() + form.size() / 8 + 300 * n;
  for (auto& p : st) {
    if (p.cmt_mark && !(h.flags & kFlagCmtidx)) return false;
    if (!cmtidx_decode(p)) return false;
  }
  for (size_t i = 0; i < h.junk.size(); ++i)
    if (h.junk[i].first > n || (i && h.junk[i].first < h.junk[i - 1].first)) return false;
  out.clear();
  out.reserve(tot);
  size_t ji = 0;
  for (size_t i = 0; i <= n; ++i) {
    for (; ji < h.junk.size() && h.junk[ji].first == i; jp += h.junk[ji++].second)
      out.append(form.substr(jp, h.junk[ji].second));
    if (i < n) write_page(st[ord[i]], out);
  }
  return true;
}

// ------------------------------------------------------------ XML hooks

bool xml_page_transform(std::vector<Page>& st, XmlFn fn, void* ctx) {
  std::string in, out;
  for (auto& p : st) write_page(p, in);
  if (!fn(ctx, in, out)) return false;
  std::string_view s = out;
  static const std::string_view kTitle = "    <title>", kTitleEnd = "</title>\n",
                                kText = "      <text xml:space=\"preserve\">",
                                kTextEmpty = "      <text xml:space=\"preserve\" />\n",
                                kTextEnd = "</text>\n", kPageEnd = "\n  </page>\n";
  size_t pos = 0;
  for (auto& p : st) {
    size_t e = s.find(kPageEnd, pos);
    if (e == std::string_view::npos || s.compare(pos, 9, "  <page>\n") != 0) return false;
    std::string_view pg = s.substr(pos, e + kPageEnd.size() - pos);
    pos += pg.size();
    size_t a = pg.find(kTitle), b = pg.find(kTitleEnd);
    if (a == std::string_view::npos || b == std::string_view::npos || b < a) return false;
    p.title.assign(pg.substr(a + kTitle.size(), b - a - kTitle.size()));
    if (pg.find(kTextEmpty) != std::string_view::npos) {
      p.text_self_closing = true;
      p.text.clear();
      continue;
    }
    a = pg.find(kText);
    b = a == std::string_view::npos ? a : pg.find(kTextEnd, a);
    if (b == std::string_view::npos) return false;
    p.text_self_closing = false;
    p.text.assign(pg.substr(a + kText.size(), b - a - kText.size()));
  }
  return pos == s.size();
}

size_t meta_block_end(std::string_view s, size_t skip) {
  BlockLayout L = find_block(s, skip);
  return L.ok ? L.end : 0;
}

// ------------------------------------------------------------ coder form

namespace {
bool line_at(std::string_view s, size_t& pos, std::string_view& line) {
  size_t e = s.find('\n', pos);
  if (e == std::string_view::npos) return false;
  line = s.substr(pos, e - pos);
  pos = e + 1;
  return true;
}
void put_ts10_secs(std::string& o, int64_t t) {
  int y, dv, sod;
  seconds_to_ts(t, y, dv, sod);
  put_fixed(o, (uint64_t)(y - 2001), 2);
  put_fixed(o, (uint64_t)dv, 3);
  put_fixed(o, (uint64_t)sod, 5);
}
}  // namespace

bool meta_unpack(std::string& s, size_t skip, std::string* err) {
  auto fail = [&](const char* m) { if (err) *err = m; return false; };
  BlockLayout L = find_block(s, skip);
  if (!L.ok) return fail("D1");
  const size_t n = L.head.n;
  std::string o;
  o.reserve(s.size() + 16 * n);
  o.append(s, 0, L.a0);
  std::string_view sv = s;
  size_t pos = L.a0;
  std::string_view line;
  RevInterp ri;
  uint64_t pid = 0, prev_pid = 0, rev;
  size_t dl;
  std::vector<uint64_t> revs(n);
  constexpr uint64_t kBinPidMax = (1ULL << 20) - 1;
  const size_t rb = L.head.redirect_block;
  const bool bin_pid = (L.head.flags & kFlagReorder) && rb < n &&
                       L.head.max_page_id >= 1 && L.head.max_page_id <= kBinPidMax;
  const size_t n_dec = bin_pid ? rb : n;
  for (size_t i = 0; i < n_dec; ++i) {
    line_at(sv, pos, line);
    size_t q = coder_a(line, pid, ri, rev, &dl);
    if (!q) return fail("D2");
    revs[i] = rev;
    prev_pid = pid;
    o.append(line.substr(0, dl));
    o.push_back('\t');
    put_u64(o, rev);
    o.append(line.substr(q));
    o.push_back('\n');
  }
  if (bin_pid) {
    const size_t m = n - rb;
    if (sv.size() - pos < 3 * m) return fail("D2");
    const size_t pid_pos = pos;
    pos += 3 * m;
    for (size_t k = 0; k < m; ++k) {
      size_t pp = pid_pos + 3 * k;
      uint8_t b0 = (uint8_t)sv[pp], b1 = (uint8_t)sv[pp + 1], b2 = (uint8_t)sv[pp + 2];
      if (b0 < 0x80 || b0 > 0xBF || b1 < 0x80 || b2 < 0x80) return fail("D2");
      uint64_t p = ((uint64_t)(b0 & 0x3Fu) << 14) | ((uint64_t)(b1 & 0x7Fu) << 7) | (uint64_t)(b2 & 0x7Fu);
      if (p < 1 || p > L.head.max_page_id) return fail("D2");
      line_at(sv, pos, line);
      size_t q = 0;
      if (!line.empty() && line[0] == '+') {
        q = 1;
        if (q < line.size() && line[q] == '-') ++q;
        while (q < line.size() && is_digit((uint8_t)line[q])) ++q;
        int64_t r;
        if (!parse_i64(line.substr(1, q - 1), r)) return fail("D2");
        int64_t v = ri.forecast(p) + r;
        if (v < 0) return fail("D2");
        rev = (uint64_t)v;
        ri.add(p, rev);
      } else {
        if (line.size() < 4) return fail("D2");
        rev = 0;
        for (int j = 0; j < 4; ++j) {
          uint8_t c = (uint8_t)line[j];
          if (!is_b100(c)) return fail("D2");
          rev = rev * 100 + (c - 0x80);
        }
        q = 4;
      }
      revs[rb + k] = rev;
      put_i64(o, (int64_t)p - (int64_t)prev_pid);
      prev_pid = p;
      o.push_back('\t');
      put_u64(o, rev);
      o.append(line.substr(q));
      o.push_back('\n');
    }
  }
  std::vector<uint32_t> bo;
  if (L.head.flags & kFlagSortedB) rank_by_key(revs.data(), n, bo);
  else { bo.resize(n); std::iota(bo.begin(), bo.end(), 0); }
  z3::B2Ring b2_ring;
  int64_t t = 0;
  for (size_t k = 0; k < n; ++k) {
    line_at(sv, pos, line);
    int64_t f_dt = k >= L.head.edge ? b2_ring.forecast_dt(revs[bo[k]]) : 0;
    size_t q = coder_b_time(line, k < L.head.edge, t, f_dt);
    int y, dv, sod;
    if (!q || !seconds_to_ts(t, y, dv, sod)) return fail("D3");
    if (k >= L.head.edge) b2_ring.add(revs[bo[k]], t);
    put_ts10_secs(o, t);
    o.push_back('\t');
    std::string_view rest = line.substr(q + 1);
    if (rest.size() >= 9 && rest[0] == '\x04' && (rest.size() == 9 || rest[9] == '\t')) {
      for (int k2 = 0; k2 < 4; ++k2) {
        uint8_t h = (uint8_t)rest[1 + 2 * k2], l2 = (uint8_t)rest[2 + 2 * k2];
        if (h < 0x80 || h > 0x8F || l2 < 0x80 || l2 > 0x8F) return fail("D4");
        if (k2) o.push_back('.');
        put_u64(o, (uint64_t)((h - 0x80) * 16 + (l2 - 0x80)));
      }
      rest.remove_prefix(9);
    }
    o.append(rest);
    o.push_back('\n');
  }
  o.append(s, L.end, std::string::npos);
  s.swap(o);
  return true;
}

// ------------------------------------------------------------ text start

bool text_start_unpack(std::string& s, std::string& slot1, std::string& slot3, size_t skip,
                       std::string* err) {
  auto fail = [&](const char* m) { if (err) *err = m; return false; };
  BlockLayout L = find_block(s, skip);
  if (!L.ok) return fail("D15");
  std::string_view sv = s;
  size_t p = L.head_end;
  std::string_view slots[3];
  for (int k = 0; k < 3; ++k) {
    size_t e = sv.find("\x0B\x0B", p);
    if (e == std::string_view::npos) return fail("D16");
    slots[k] = sv.substr(p, e - p);
    p = e + 2;
  }
  const size_t n = L.head.n;
  std::string o;
  o.reserve(s.size());
  o.append(s, 0, L.b0);
  size_t pos = L.b0, s2 = 0;
  std::string_view a2 = slots[1];
  for (size_t k = 0; k < n; ++k) {
    size_t e = sv.find('\n', pos);
    std::string_view line = sv.substr(pos, e - pos);
    pos = e + 1;
    // Timestamp field (B1: six bytes), then the name field up to a tab.
    size_t q = k < L.head.edge ? 6 : line.find('\t');
    if (q >= line.size() || line[q] != '\t') return fail("D17");
    size_t t2 = std::min(line.find('\t', q + 1), line.size());
    std::string_view name = line.substr(q + 1, t2 - q - 1);
    o.append(line.substr(0, q + 1));
    if (name.size() == 1 && (name[0] == '\x03' || name[0] == '\x05')) {
      size_t e2 = a2.find('\n', s2);
      if (e2 == std::string_view::npos) return fail("D18");
      o.append(a2.substr(s2, e2 - s2));
      s2 = e2 + 1;
    } else {
      o.append(name);
    }
    o.append(line.substr(t2));
    o.push_back('\n');
  }
  if (s2 != a2.size()) return fail("D19");
  slot1.assign(slots[0]);
  slot3.assign(slots[2]);
  o.append(s, L.end, L.head_end - L.end);
  o.append(s, p, std::string::npos);
  s.swap(o);
  return true;
}

bool dict_article_decode(std::string_view s, std::vector<std::string>& w) {
  w.clear();
  size_t p = 0;
  while (p < s.size()) {
    size_t e = s.find('\n', p);
    if (e == std::string_view::npos) return false;
    std::string_view line = s.substr(p, e - p);
    p = e + 1;
    if (line.empty()) continue;
    std::string word;
    size_t q = 0;
    if ((uint8_t)line[0] >= 0x80) {
      size_t l = 1;
      while (l < line.size() && l < 3 && (uint8_t)line[l - 1] >= 0xD0) ++l;
      int r = code_rank(line.substr(0, l));
      if (r < 0 || (size_t)r >= w.size()) return false;
      word = w[(size_t)r];
      q = l;
    }
    for (; q < line.size(); ++q) {
      if (!is_lower((uint8_t)line[q])) return false;
      word += line[q];
    }
    if (word.empty() || word.size() > 128) return false;
    w.push_back(std::move(word));
  }
  return true;
}

}  // namespace pages
