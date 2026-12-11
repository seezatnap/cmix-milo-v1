// enc_form.cpp -- COMPRESSOR ONLY: the whole-input encode with trial
// inversion and fallback levels, the page form and the block in text form,
// cmtidx and komm forward, the coder form of the block (meta_pack), the
// text start (text_start_pack) and the dictionary article writer. Never
// linked into the decompressor.
#include <numeric>

#include "internal.h"
#include "coder/z3_math.h"

namespace pages {
using namespace detail;

// Page form: the page form and the metadata block in text form
// (SPEC 3 "The phda9-derived page and header transform", "Layout of
// .main_phda9prepr", "Header order and header sort").
//
// Layout of the form (all head numbers decimal, fields separated by tabs, so
// the WRT passes them through unchanged):
//   H1  "1" flags N R edge                       (R = redirect block size)
//   H2  class block starts: normal calendar census image project dis geo name
//   H3  junk directory: count, then (before, length) pairs
//   part A, N lines in stream order:  diff TAB revid [TAB restrictions]
//   part B, N lines in ascending revision id (flag kFlagSortedB) or in
//           stream order:            TS10 TAB contributor [TAB [userid]]
//   N page forms
//   the junk pieces, back to back
// TS10 is YY (year-2001) DDD (month*31+day-32) SSSSS (second of day), ten
// digits: fixed width needs no separator (the SPEC writes a colon, which the
// WRT then swaps to 'J'; we avoid the dependency).
// The SPEC's H1 holds byte lengths and H3 the empty language-link stream;
// both are useless here (the decoder counts lines), so the three head lines
// carry the generic-mode parameters instead.
void detail::redirect_encode(std::string_view b, std::string& o) {
  if (b.empty()) return;
  auto alnum_at = [&](size_t i) { return i < b.size() && is_alnum((uint8_t)b[i]); };
  if (starts_with(b, "#REDIRECT") && b.size() > 9) {
    uint8_t c = (uint8_t)b[9];
    if (!is_alnum(c) && c != '#' && c != 'r' && c != 'R' && c != 's' && c != 0x01 &&
        c != '\n') {
      o.append(b.substr(9));
      return;
    }
  }
  if ((starts_with(b, "#redirect") || starts_with(b, "#Redirect")) && !alnum_at(9)) {
    o.push_back(b[1] == 'r' ? 'r' : 'R');
    o.append(b.substr(9));
    return;
  }
  if (starts_with(b, "{softredirect")) {
    o.push_back('s');
    o.append(b.substr(13));
    return;
  }
  if (b[0] == '#') { o.append(b); return; }
  o.push_back('\x01');
  o.append(b);
}

namespace {

void write_head(std::string& o, const Head& h) {
  o += "1\t";
  put_u64(o, h.flags); o.push_back('\t');
  put_u64(o, h.n); o.push_back('\t');
  put_u64(o, h.redirect_block); o.push_back('\t');
  put_u64(o, h.edge); o.push_back('\t');
  put_u64(o, h.max_page_id); o.push_back('\t');
  put_u64(o, h.rev_lo); o.push_back('\t');
  put_u64(o, h.rev_hi); o.push_back('\n');
  const ClassBounds& b = h.bounds;
  size_t v[8] = {b.normal, b.calendar, b.census, b.image, b.project, b.disambig, b.geo, b.name};
  for (int i = 0; i < 8; ++i) { put_u64(o, v[i]); o += i == 7 ? '\n' : '\t'; }
  put_u64(o, h.junk.size());
  for (auto& j : h.junk) { o.push_back('\t'); put_u64(o, j.first); o.push_back('\t'); put_u64(o, j.second); }
  if (h.flags & kFlagOrigIndex) {
    o.push_back('\t'); put_u64(o, h.orig_extra); o.push_back('\t'); put_u64(o, h.orig_cal_at);
  }
  o.push_back('\n');
}
void put_ts10(std::string& o, const std::string& iso) {
  int y, dv, sod;
  parse_iso_ts(iso, y, dv, sod);  // validated by parse_page
  put_fixed(o, (uint64_t)(y - 2001), 2);
  put_fixed(o, (uint64_t)dv, 3);
  put_fixed(o, (uint64_t)sod, 5);
}
// The B1/B2 edge (SPEC: rank 87,813 fixed). From first principles: the
// rank that minimises the byte count of the timestamp fields, 6 bytes per
// B1 record against the length of the signed difference per B2 record.
// Below the edge the revision ids are imports whose timestamps are not
// monotonic in the id; above it the difference is short.
size_t choose_edge(const std::vector<int64_t>& t) {
  size_t n = t.size();
  // cost2[i]: bytes of the difference form of record i (prev = i-1, or 0).
  std::vector<int64_t> suffix(n + 1, 0);
  for (size_t i = n; i-- > 0;) {
    int64_t d = t[i] - (i ? t[i - 1] : 0);
    std::string s;
    put_i64(s, d);
    suffix[i] = suffix[i + 1] + (int64_t)s.size();
  }
  size_t best = 0;
  int64_t best_cost = INT64_MAX;
  for (size_t e = 0; e <= n; ++e) {
    // The first B2 record's difference is against the last B1 record, as in
    // suffix[] already (i-1), except for e == 0 where it is against 0.
    int64_t c = (int64_t)(6 * e) + suffix[e];
    if (c < best_cost) { best_cost = c; best = e; }
  }
  return best;
}

}  // namespace

// Encodes pages (stream order) into the form. `h` must have flags, n,
// redirect_block, bounds and junk set; edge is computed here.
std::string encode_form(const std::vector<Page>& st, Head& h,
                        const std::vector<Document::Junk>& junk) {
  size_t n = st.size();
  std::vector<uint64_t> rev(n);
  for (size_t i = 0; i < n; ++i) rev[i] = st[i].rev_id;
  std::vector<uint32_t> bo;
  if (h.flags & kFlagSortedB) rank_by_key(rev.data(), n, bo);
  else { bo.resize(n); std::iota(bo.begin(), bo.end(), 0); }
  std::vector<int64_t> tsec(n);
  for (size_t k = 0; k < n; ++k) {
    int y, dv, sod;
    parse_iso_ts(st[bo[k]].timestamp, y, dv, sod);
    tsec[k] = ts_to_seconds(y, dv, sod);
  }
  // Edge: with part B in revision-id order, the records below the first
  // revision id of 17,000,000 are the conversion-era revisions whose
  // timestamps are not monotonic in the id (35 % negative steps in enwik9,
  // against 0.1 % above); they keep the absolute form. This reproduces the
  // SPEC's fixed rank 87,813 on enwik9 and adapts to any input. Without the
  // sort, the byte-count rule decides.
  if (h.flags & kFlagSortedB) {
    h.edge = 0;
    while (h.edge < n && st[bo[h.edge]].rev_id < 17000000) ++h.edge;
  } else {
    h.edge = choose_edge(tsec);
  }
  // Experiment knob (hill-climb builds only; the edge travels in H1):
  // PAGES_EDGE=b1 (all absolute), b2 (all differences), bytes (byte rule).
#ifdef PAGES_HC_KNOBS
  if (const char* e = getenv("PAGES_EDGE")) {
    if (!strcmp(e, "b1")) h.edge = n;
    else if (!strcmp(e, "b2")) h.edge = 0;
    else if (!strcmp(e, "bytes")) h.edge = choose_edge(tsec);
  }
#endif

  h.max_page_id = 0;
  h.rev_lo = h.rev_hi = 0;
  for (auto& p : st) {
    h.max_page_id = std::max<uint64_t>(h.max_page_id, p.id);
    if (p.rev_id >= 17000000 && p.rev_id <= 99999999) {
      if (!h.rev_lo || p.rev_id < h.rev_lo) h.rev_lo = p.rev_id;
      h.rev_hi = std::max<uint64_t>(h.rev_hi, p.rev_id);
    }
  }
  size_t est = 0;
  for (auto& p : st) est += p.text.size() + p.title.size() + p.comment.size() + 64;
  std::string o;
  o.reserve(est + 64 * n);
  write_head(o, h);
  // Part A.
  uint64_t prev = 0;
  for (auto& p : st) {
    put_i64(o, (int64_t)p.id - (int64_t)prev);
    prev = p.id;
    o.push_back('\t');
    put_u64(o, p.rev_id);
    if (p.has_restrictions) { o.push_back('\t'); o += p.restrictions; }
    o.push_back('\n');
  }
  // Part B with the user-id rule.
  StrTab names;
  std::vector<uint64_t> uid;
  for (size_t k = 0; k < n; ++k) {
    const Page& p = st[bo[k]];
    put_ts10(o, p.timestamp);
    o.push_back('\t');
    o += p.contributor;
    if (p.is_ip) {
      if (names.find(p.contributor) >= 0) o.push_back('\t');  // collision mark
    } else {
      bool added;
      uint32_t id = names.intern(p.contributor, &added);
      if (added) uid.push_back(p.user_id);
      if (added || uid[id] != p.user_id) { o.push_back('\t'); put_u64(o, p.user_id); }
    }
    o.push_back('\n');
  }
  // Page forms.
  const FormMode fm = (h.flags & kFlagSpecForm) ? FormMode::kSpec : FormMode::kNative;
  std::string f;
  for (size_t i = 0; i < n; ++i) {
    const Page& p = st[i];
    encode_field(fm, FieldKind::kTitle, p.title, f);
    o += f;
    o.push_back('\n');
    if (!p.text_self_closing) {
      // An empty element <text ...></text> (census stubs whose body is all
      // template units: 7,367 on enwik9) is written as the lone byte 0x04: an
      // empty body line means self-closing, and no conforming body is exactly
      // 0x04 (raw XML has none, stubs only use 0x01/0x02, and the legacy
      // census code 0x04 stands inside a number; fields_ok and parse_page
      // refuse such a body). 0x04 rather than 0x03 because a line starting
      // with 0x03 is the comment marker the contributor feed keys on.
      if (p.text.empty()) f.assign(1, '\x04');
      else encode_field(fm, FieldKind::kText, p.text, f);
      if (i < h.redirect_block) redirect_encode(f, o);
      else o += f;
    }
    o.push_back('\n');
    if (p.has_comment) {
      o += '\x03';
      if (p.comment.empty()) {
        o += '\x02';
      } else if (p.komm == 1) {
        o += p.comment;
      } else {
        if (p.komm == 2) o += '\x04';
        encode_field(fm, FieldKind::kComment, p.comment, f);
        for (char c : f) {
          if (c == '\n') o += "\x02\x02";
          else o += c;
        }
      }
      o.push_back('\n');
    } else if (fm == FormMode::kSpec) {
      o.push_back('\n');  // SPEC: the comment line is written in every case
    }
    if (p.cmt_mark == 1) {
      o += '\x02';
      put_u64(o, p.cmt_index);
      o.push_back('\n');
    } else if (p.cmt_mark == 2) {
      o += "\x02\x03";
      encode_field(fm, FieldKind::kMarkName, p.cmt_name, f);
      o += f;
      o.push_back('\n');
    }
    if (p.minor) o += "minor";
    o += kSep;
  }
  for (auto& j : junk) o += j.bytes;
  return o;
}

// ------------------------------------------------------------ comments

namespace {
inline bool blank(char c) { return c == ' ' || c == '\t'; }
// Finds the canonical prefix "/* SEC */" (+ blank). Returns SEC length and
// the prefix length to remove, or false.
bool find_prefix(std::string_view body, size_t& sec_len, size_t& cut) {
  if (body.size() < 7 || body.compare(0, 3, "/* ") != 0) return false;
  size_t line_end = body.find('\n');
  if (line_end == std::string_view::npos) line_end = body.size();
  // The last admissible closing sequence on the first line wins.
  bool found = false;
  size_t from = 4;  // SEC is at least one byte (offset 3)
  for (;;) {
    size_t c = body.find(" */", from);
    if (c == std::string_view::npos || c + 3 > line_end) break;
    size_t sl = c - 3;
    bool ok = sl >= 1 && !blank(body[3]) && !blank(body[c - 1]);
    size_t after = c + 3;
    size_t k = 0;
    if (ok) {
      if (after == body.size()) k = after;
      else if (body[after] == ' ' && after + 1 < body.size() && body[after + 1] != '\n') k = after + 1;
      else ok = false;
    }
    if (ok) { found = true; sec_len = sl; cut = k; }
    from = c + 1;
  }
  return found;
}
}  // namespace

bool cmtidx_encode(Page& p, FormMode m) {
  if (!p.has_comment || p.text_self_closing || p.cmt_mark) return false;
  size_t sl, cut;
  if (!find_prefix(p.comment, sl, cut)) return false;
  std::string_view sec = std::string_view(p.comment).substr(3, sl);
  int64_t hi = heading_find(p.text, sec, -1, nullptr);
  if (hi >= 0) {
    p.cmt_mark = 1;
    p.cmt_index = (uint32_t)hi;
    p.comment.erase(0, cut);
    return true;
  }
  // Escape form: the name goes verbatim into the mark line; it must survive
  // the field transform and must not end a line like the separator.
  // SPEC: the page stays untouched if the name holds & < > " (in the XML
  // field only '&' can stand for them).
  if (m == FormMode::kSpec && sec.find('&') != std::string_view::npos) return false;
  std::string f;
  if (!encode_field(m, FieldKind::kMarkName, sec, f) ||
      ends_with(f, kSep.substr(0, kSep.size() - 1)))
    return false;
  p.cmt_mark = 2;
  p.cmt_name.assign(sec);
  p.comment.erase(0, cut);
  return true;
}

void komm_encode(std::vector<Page>& st, size_t rb) {
  // Author key -> author id; (author id, body) -> body id with its list
  // number (1-based, per author).
  StrTab authors, bodies;
  std::vector<uint32_t> count, number;
  std::string k;
  for (size_t i = rb; i < st.size(); ++i) {
    Page& p = st[i];
    p.komm = 0;
    if (!p.has_comment || p.comment.empty()) continue;
    k.clear();
    k.push_back(p.is_ip ? 'i' : 'u');
    k += p.contributor;
    k.push_back('\n');
    if (!p.is_ip) put_u64(k, p.user_id);
    uint32_t a = authors.intern(k);
    if (count.size() <= a) count.push_back(0);  // ids are dense
    k.assign((const char*)&a, 4);
    k += p.comment;
    bool added;
    uint32_t id = bodies.intern(k, &added);
    if (!added) {
      p.comment.clear();
      put_u64(p.comment, number[id]);
      p.komm = 1;
    } else {
      number.push_back(++count[a]);
      bool digits = true;
      for (char c : p.comment) digits = digits && is_digit(c);
      if (digits) p.komm = 2;
    }
  }
}

// ------------------------------------------------------------ coder form

static bool parse_ipv4(std::string_view s, uint8_t oct[4]) {
  size_t i = 0;
  for (int k = 0; k < 4; ++k) {
    if (k) { if (i >= s.size() || s[i] != '.') return false; ++i; }
    size_t a = i;
    unsigned v = 0;
    while (i < s.size() && is_digit(s[i]) && i - a < 3) v = v * 10 + (unsigned)(s[i++] - '0');
    size_t l = i - a;
    if (l == 0 || v > 255 || (l > 1 && s[a] == '0')) return false;
    oct[k] = (uint8_t)v;
  }
  return i == s.size();
}

namespace {
bool line_at(std::string_view s, size_t& pos, std::string_view& line) {
  size_t e = s.find('\n', pos);
  if (e == std::string_view::npos) return false;
  line = s.substr(pos, e - pos);
  pos = e + 1;
  return true;
}
bool parse_ts10(std::string_view f, int64_t& t) {
  if (f.size() != 10) return false;
  for (char c : f) if (!is_digit(c)) return false;
  int y = (f[0] - '0') * 10 + (f[1] - '0');
  int dv = (f[2] - '0') * 100 + (f[3] - '0') * 10 + (f[4] - '0');
  int sod = 0;
  for (int i = 5; i < 10; ++i) sod = sod * 10 + (f[i] - '0');
  if (dv > 371 || sod >= 86400) return false;
  t = ts_to_seconds(2001 + y, dv, sod);
  return true;
}
constexpr uint64_t kB100Lo = 17000000, kB100Hi = 99999999;
}  // namespace

bool meta_pack(std::string& s, size_t skip, std::string* err) {
  auto fail = [&](const char* m) { if (err) *err = m; return false; };
  BlockLayout L = find_block(s, skip);
  if (!L.ok) return fail("E1");
  const size_t n = L.head.n;
  std::string o;
  o.reserve(s.size());
  o.append(s, 0, L.a0);
  std::string_view sv = s;
  size_t pos = L.a0;
  std::string_view line;
  RevInterp ri;
  uint64_t pid = 0;
  std::vector<uint64_t> revs(n);
  constexpr uint64_t kBinPidMax = (1ULL << 20) - 1;
  const size_t rb = L.head.redirect_block;
  const bool bin_pid = (L.head.flags & kFlagReorder) && rb < n &&
                       L.head.max_page_id >= 1 && L.head.max_page_id <= kBinPidMax;
  std::string a2;
  if (bin_pid) a2.reserve((n - rb) * 8);
  for (size_t i = 0; i < n; ++i) {
    line_at(sv, pos, line);
    size_t t1 = line.find('\t');
    if (t1 == std::string_view::npos) return fail("E2");
    size_t t2 = line.find('\t', t1 + 1);
    std::string_view fd = line.substr(0, t1);
    std::string_view fr = line.substr(t1 + 1, (t2 == std::string_view::npos ? line.size() : t2) - t1 - 1);
    int64_t d;
    uint64_t rev;
    if (!parse_i64(fd, d) || !parse_u64(fr, rev)) return fail("E3");
    revs[i] = rev;
    pid = (uint64_t)((int64_t)pid + d);
    bool split = bin_pid && i >= rb;
    if (split) {
      if (pid < 1 || pid > L.head.max_page_id) return fail("E3");
      o.push_back((char)(0x80u | ((pid >> 14) & 0x3Fu)));
      o.push_back((char)(0x80u | ((pid >> 7) & 0x7Fu)));
      o.push_back((char)(0x80u | (pid & 0x7Fu)));
    } else {
      o.append(fd);
    }
    std::string& dst = split ? a2 : o;
    if (rev >= kB100Lo && rev <= kB100Hi) {
      put_b100(dst, rev, 4);
    } else {
      dst.push_back('+');
      put_i64(dst, (int64_t)rev - ri.forecast(pid));
      ri.add(pid, rev);
    }
    if (t2 != std::string_view::npos) dst.append(line.substr(t2));
    dst.push_back('\n');
  }
  if (bin_pid) o.append(a2);
  std::vector<uint32_t> bo;
  if (L.head.flags & kFlagSortedB) rank_by_key(revs.data(), n, bo);
  else { bo.resize(n); std::iota(bo.begin(), bo.end(), 0); }
  z3::B2Ring b2_ring;
  int64_t prev_t = 0;
  for (size_t k = 0; k < n; ++k) {
    line_at(sv, pos, line);
    size_t t1 = line.find('\t');
    if (t1 == std::string_view::npos) return fail("E4");
    int64_t t;
    if (!parse_ts10(line.substr(0, t1), t)) return fail("E5");
    if (k < L.head.edge) {
      int y, dv, sod;
      seconds_to_ts(t, y, dv, sod);
      put_b100(o, (uint64_t)(y - 2001), 1);
      put_b100(o, (uint64_t)dv, 2);
      put_b100(o, (uint64_t)sod, 3);
    } else {
      uint64_t rk = revs[bo[k]];
      int64_t res = (t - prev_t) - b2_ring.forecast_dt(rk);
      if (!z3::encode_signed(res, o)) put_i64(o, res);
      b2_ring.add(rk, t);
    }
    prev_t = t;
    o.push_back('\t');
    std::string_view rest = line.substr(t1 + 1);
    size_t t2 = rest.find('\t');
    std::string_view c = rest.substr(0, t2);
    uint8_t oct[4];
    if (parse_ipv4(c, oct)) {
      o += '\x04';
      for (int q = 0; q < 4; ++q) {
        o += char(0x80 + (oct[q] >> 4));
        o += char(0x80 + (oct[q] & 15));
      }
    } else {
      if (!c.empty() && c[0] == '\x04') return fail("E6");
      o.append(c);
    }
    if (t2 != std::string_view::npos) o.append(rest.substr(t2));
    o.push_back('\n');
  }
  o.append(s, L.end, std::string::npos);
  s.swap(o);
  return true;
}

// ------------------------------------------------------------ text start

bool detail::split_b(std::string_view line, bool b1, BLine& b) {
  size_t q;
  if (b1) {
    if (line.size() < 7) return false;
    q = 6;
  } else {
    q = line.find('\t');
    if (q == std::string_view::npos) return false;
  }
  if (line[q] != '\t') return false;
  b.ts = line.substr(0, q);
  std::string_view rest = line.substr(q + 1);
  size_t t = rest.find('\t');
  b.name = rest.substr(0, t);
  b.has_third = t != std::string_view::npos;
  b.third = b.has_third ? rest.substr(t + 1) : std::string_view();
  return true;
}

std::string code_word(uint32_t r) {
  std::string c;
  if (r < 80) {
    c += char(0x80 + r);
  } else if (r < 3920) {
    uint32_t q = r - 80;
    c += char(0xD0 + q / 80);
    c += char(0x80 + q % 80);
  } else if (r < 65360) {
    bool b3 = r < 44880;
    uint32_t q = r - (b3 ? 3920 : 44880), per = b3 ? 2560 : 1280;
    c += char(0xF0 + q / per);
    c += char((b3 ? 0xD0 : 0xF0) + (q / 80) % (b3 ? 32 : 16));
    c += char(0x80 + q % 80);
  }
  return c;
}


namespace {
bool slot_ok(const std::string& s, std::string* err) {
  for (size_t i = 0; i + 1 < s.size(); ++i)
    if (s[i] == '\x0B' && s[i + 1] == '\x0B') { if (err) *err = "slot: 0B 0B"; return false; }
  if (!s.empty() && s.back() == '\x0B') { if (err) *err = "slot: trailing 0B"; return false; }
  return true;
}
}  // namespace

bool text_start_pack(std::string& s, const std::string& slot1, const std::string& slot3,
                     size_t skip, std::string* err) {
  auto fail = [&](const char* m) { if (err) *err = m; return false; };
  BlockLayout L = find_block(s, skip);
  if (!L.ok) return fail("E7");
  if (!slot_ok(slot1, err) || !slot_ok(slot3, err)) return false;
  const size_t n = L.head.n;
  std::string o;
  o.reserve(s.size() + slot1.size() + slot3.size());
  o.append(s, 0, L.b0);
  std::string slot2;
  StrTab names;  // FNV table of the SPEC
  size_t pos = L.b0;
  std::string_view sv = s;
  for (size_t k = 0; k < n; ++k) {
    size_t e = sv.find('\n', pos);
    std::string_view line = sv.substr(pos, e - pos);
    pos = e + 1;
    BLine b;
    if (!split_b(line, k < L.head.edge, b)) return fail("E8");
    bool user;
    if (b.has_third && !b.third.empty()) {
      user = true;
      names.intern(b.name);
    } else if (b.has_third) {
      user = false;
    } else {
      user = names.find(b.name) >= 0;
    }
    o.append(b.ts);
    o.push_back('\t');
    if (user) {
      slot2.append(b.name);
      slot2.push_back('\n');
      o += b.has_third ? '\x05' : '\x03';
    } else {
      if (b.name.size() == 1 && (b.name[0] == '\x03' || b.name[0] == '\x05'))
        return fail("E9");
      o.append(b.name);
    }
    if (b.has_third) { o.push_back('\t'); o.append(b.third); }
    o.push_back('\n');
  }
  if (!slot_ok(slot2, err)) return false;
  o.append(s, L.end, L.head_end - L.end);
  o += slot1; o += "\x0B\x0B";
  o += slot2; o += "\x0B\x0B";
  o += slot3; o += "\x0B\x0B";
  o.append(s, L.head_end, std::string::npos);
  s.swap(o);
  return true;
}

std::string dict_article_encode(const std::vector<std::string>& w) {
  StrTab rank;  // id == rank (words are distinct)
  std::string o;
  for (size_t i = 0; i < w.size(); ++i) {
    if (i >= 3920 && !(w[i] > w[i - 1])) o.push_back('\n');  // run mark
    size_t best = 0;
    uint32_t br = 0;
    if (w[i].size() > 7) {
      for (size_t l = w[i].size() - 1; l >= 7; --l) {
        int64_t r = rank.find(std::string_view(w[i]).substr(0, l));
        if (r >= 0 && r < 65360) { best = l; br = (uint32_t)r; break; }
      }
    }
    if (best) { o += code_word(br); o.append(w[i], best, std::string::npos); }
    else o += w[i];
    o.push_back('\n');
    rank.intern(w[i]);
  }
  return o;
}

// ------------------------------------------------------------ pipeline

namespace {


// Every text field of the stream pages must pass the field transform (the
// hook may have changed them).
bool fields_ok(const std::vector<Page>& st, FormMode m) {
  std::string f, g;
  auto ok = [&](FieldKind k, const std::string& x) {
    return encode_field(m, k, x, f) && decode_field(m, k, f, g) && g == x;
  };
  for (auto& p : st) {
    if (!ok(FieldKind::kTitle, p.title)) return false;
    if (!p.text_self_closing && (p.text == "\x04" || !ok(FieldKind::kText, p.text))) return false;
    if (p.has_comment && p.komm != 1 && !ok(FieldKind::kComment, p.comment)) return false;
  }
  return true;
}

bool build(Document&& doc, const EncodeOptions& opt, int level, std::string& out,
           EncodeReport& rep) {
  size_t n = doc.pages.size();
  if (n >= (1u << 24)) return false;  // index packing limit (rank_by_key)
  bool ascending = true;
  for (size_t i = 1; i < n && ascending; ++i) ascending = doc.pages[i - 1].id < doc.pages[i].id;
  bool reorder = level >= 2 && opt.reorder && ascending;
  bool cmt = level >= 2 && opt.cmtidx;
  bool komm = level >= 2 && opt.komm;
  if (cmt)
    for (auto& p : doc.pages) rep.cmtidx_changed += cmtidx_encode(p, opt.form);
  OrderResult ord;
  if (reorder) {
    ord = compute_order(doc.pages, opt.order);
  } else {
    ord.order.resize(n);
    std::iota(ord.order.begin(), ord.order.end(), 0);
    ord.bounds = {0, n, n, n, n, n, n, n, n};
  }
  std::vector<Page> st;
  st.reserve(n);
  for (uint32_t i : ord.order) st.push_back(std::move(doc.pages[i]));
  doc.pages.clear();
  doc.pages.shrink_to_fit();
  if (komm) {
    komm_encode(st, ord.redirect_block);
    for (auto& p : st) rep.komm_numbers += p.komm == 1;
  }
  if (level >= 2 && opt.page_hook) {
    if (!opt.page_hook(opt.hook_ctx, st, ord.bounds)) return false;
    if (!fields_ok(st, opt.form)) return false;
  }
  std::vector<uint64_t> rv(n);
  for (size_t i = 0; i < n; ++i) rv[i] = st[i].rev_id;
  sort_u64(rv.data(), n);
  bool distinct = true;
  for (size_t i = 1; i < n; ++i) distinct = distinct && rv[i - 1] != rv[i];
  Head h;
  h.flags = (reorder ? kFlagReorder : 0) | (cmt ? kFlagCmtidx : 0) | (komm ? kFlagKomm : 0) |
            (distinct ? kFlagSortedB : 0) | (opt.census_line && level >= 2 ? kFlagCensusLine : 0) |
            (opt.form == FormMode::kSpec ? kFlagSpecForm : 0);
  h.n = n;
  h.redirect_block = ord.redirect_block;
  h.bounds = ord.bounds;
  if (ord.orig_ranked && opt.order.orig_cal_at <= ord.bounds.calendar - ord.bounds.normal) {
    h.flags |= kFlagOrigIndex;  // w180: page-index row in the original's numbering
    h.orig_extra = opt.order.orig_extra;
    h.orig_cal_at = opt.order.orig_cal_at;
  }
  for (auto& j : doc.junk) {
    h.junk.push_back({j.before, j.bytes.size()});
    rep.junk_bytes += j.bytes.size();
  }
  out = encode_form(st, h, doc.junk);
  rep.level = level;
  rep.pages = n;
  rep.junk_pieces = doc.junk.size();
  rep.redirect_block = ord.redirect_block;
  rep.clusters = ord.clusters;
  rep.orig_ranked = ord.orig_ranked;
  rep.bounds = ord.bounds;
  return true;
}

}  // namespace

std::string encode(std::string_view input, const EncodeOptions& opt_in, EncodeReport* rep_out) {
  EncodeOptions opt = opt_in;
#if !PAGES_NATIVE_FORM
  opt.form = FormMode::kSpec;  // native form not compiled in
#endif
#if PAGES_ORIG_ORDER
  // w175: the original's article order, if its residual decodes on this input (enwik9);
  // compressor only, any other input keeps our order (counter: EncodeReport::orig_ranked)
  std::vector<uint64_t> orig_ids;
  std::vector<uint32_t> orig_clusters;
  if (opt.reorder && !opt.order.orig_ids &&
      orig_order_ids(input, orig_ids, &opt.order.orig_extra, &opt.order.orig_cal_at, &orig_clusters)) {
    opt.order.orig_ids = &orig_ids;
#if PAGES_INTRA_CHAIN
    opt.order.orig_clusters = &orig_clusters;   // w221: re-chain the pages inside each cluster
#endif
  }
#endif
  EncodeReport rep;
  std::string out;
  int level = 2;
  for (; level >= 1; --level) {
    Document doc = parse_document(input, opt.form);
    rep = EncodeReport();
    if (doc.pages.empty() || !build(std::move(doc), opt, level, out, rep)) continue;
    if (!opt.verify) break;
    std::string back;
    DecodeOptions dop;
    dop.page_unhook = level >= 2 ? opt.page_unhook : nullptr;
    dop.hook_ctx = opt.hook_ctx;
    if (decode(out, back, dop) && back == input) break;
  }
  if (level < 1) {  // raw
    rep = EncodeReport();
    out.assign(1, '0');
    out.append(input);
  }
  rep.out_size = out.size();
  if (rep_out) *rep_out = rep;
  return out;
}

}  // namespace pages
