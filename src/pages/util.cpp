// util.cpp -- shared helpers of the page subsystem (decoder side; also used
// by the compressor): numbers, timestamp algebra, revision interpolation,
// UTF-8, bracket runs, head lines, block boundary, small tables, sorting.

#include "internal.h"
#include "coder/z3_math.h"

namespace pages {
using namespace detail;

// ---------------------------------------------------------------- numbers

bool detail::parse_u64(std::string_view s, uint64_t& v) {
  if (s.empty() || s.size() > 19) return false;
  if (s.size() > 1 && s[0] == '0') return false;
  v = 0;
  for (char c : s) {
    if (!is_digit(c)) return false;
    v = v * 10 + (uint64_t)(c - '0');
  }
  return true;
}

bool detail::parse_i64(std::string_view s, int64_t& v) {
  bool neg = false;
  if (!s.empty() && s[0] == '-') {
    neg = true;
    s.remove_prefix(1);
    if (s == "0") return false;
  }
  uint64_t u;
  if (!parse_u64(s, u) || u > (uint64_t)INT64_MAX) return false;
  v = neg ? -(int64_t)u : (int64_t)u;
  return true;
}

void detail::put_u64(std::string& o, uint64_t v) {
  char b[24];
  int n = 24;
  do { b[--n] = char('0' + v % 10); v /= 10; } while (v);
  o.append(b + n, (size_t)(24 - n));
}

void detail::put_i64(std::string& o, int64_t v) {
  if (v < 0) { o.push_back('-'); put_u64(o, (uint64_t)0 - (uint64_t)v); }
  else put_u64(o, (uint64_t)v);
}

void detail::put_fixed(std::string& o, uint64_t v, int w) {
  char b[24];
  for (int i = w - 1; i >= 0; --i) { b[i] = char('0' + v % 10); v /= 10; }
  o.append(b, (size_t)w);
}

void detail::put_b100(std::string& o, uint64_t v, int bytes) {
  char tmp[8];
  for (int i = bytes - 1; i >= 0; --i) { tmp[i] = char(0x80 + v % 100); v /= 100; }
  o.append(tmp, (size_t)bytes);
}

uint64_t fnv1a64(std::string_view s, uint64_t h) {
  for (uint8_t c : s) { h ^= c; h *= 0x100000001b3ULL; }
  return h;
}

// ------------------------------------------------------ timestamp algebra

int64_t days_from_civil(int64_t y, unsigned m, unsigned d) {
  y -= m <= 2;
  const int64_t era = (y >= 0 ? y : y - 399) / 400;
  const unsigned yoe = (unsigned)(y - era * 400);
  const unsigned doy = (153 * (m > 2 ? m - 3 : m + 9) + 2) / 5 + d - 1;
  const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  return era * 146097 + (int64_t)doe - 719468;
}

void civil_from_days(int64_t z, int64_t& y, unsigned& m, unsigned& d) {
  z += 719468;
  const int64_t era = (z >= 0 ? z : z - 146096) / 146097;
  const unsigned doe = (unsigned)(z - era * 146097);
  const unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  const unsigned mp = (5 * doy + 2) / 153;
  d = doy - (153 * mp + 2) / 5 + 1;
  m = mp < 10 ? mp + 3 : mp - 9;
  y = (int64_t)yoe + era * 400 + (m <= 2);
}

namespace {
constexpr int64_t kEpochDay = 11323;  // 2001-01-01 in days since 1970
struct EpochGuard {
  EpochGuard() {
    if (days_from_civil(2001, 1, 1) != kEpochDay) abort();  // SPEC guard
  }
} g_epoch_guard;
}  // namespace

int64_t ts_to_seconds(int year, int dayval, int sod) {
  int m = (dayval + 31) / 31, d = (dayval + 31) % 31 + 1;  // dayval+32 = 31m+d
  return (days_from_civil(year, (unsigned)m, (unsigned)d) - kEpochDay) * 86400 + sod;
}

bool seconds_to_ts(int64_t t, int& year, int& dayval, int& sod) {
  int64_t day = floordiv(t, 86400);
  sod = (int)(t - day * 86400);
  int64_t y;
  unsigned m, d;
  civil_from_days(day + kEpochDay, y, m, d);
  if (y < 2001 || y > 2100) return false;
  year = (int)y;
  dayval = (int)(m * 31 + d) - 32;
  return true;
}

void detail::iso_ts(std::string& o, int year, int dayval, int sod) {
  int mo = (dayval + 31) / 31, d = (dayval + 31) % 31 + 1;
  put_fixed(o, (uint64_t)year, 4); o.push_back('-');
  put_fixed(o, (uint64_t)mo, 2); o.push_back('-');
  put_fixed(o, (uint64_t)d, 2); o.push_back('T');
  put_fixed(o, (uint64_t)(sod / 3600), 2); o.push_back(':');
  put_fixed(o, (uint64_t)(sod / 60 % 60), 2); o.push_back(':');
  put_fixed(o, (uint64_t)(sod % 60), 2); o.push_back('Z');
}

bool detail::parse_iso_ts(std::string_view ts, int& year, int& dayval, int& sod) {
  // YYYY-MM-DDTHH:MM:SSZ
  if (ts.size() != 20) return false;
  static const char pat[] = "dddd-dd-ddTdd:dd:ddZ";
  for (int i = 0; i < 20; ++i) {
    if (pat[i] == 'd') { if (!is_digit(ts[i])) return false; }
    else if (ts[i] != pat[i]) return false;
  }
  auto num = [&](int a, int l) { int v = 0; for (int i = 0; i < l; ++i) v = v * 10 + (ts[a + i] - '0'); return v; };
  int y = num(0, 4), mo = num(5, 2), d = num(8, 2), h = num(11, 2), mi = num(14, 2), s = num(17, 2);
  if (y < 2001 || y > 2100 || mo < 1 || mo > 12 || d < 1 || d > 31 || h > 23 || mi > 59 || s > 59)
    return false;
  // Must be a real calendar date (the seconds form must invert).
  int64_t z = days_from_civil(y, (unsigned)mo, (unsigned)d);
  int64_t yy;
  unsigned mm, dd;
  civil_from_days(z, yy, mm, dd);
  if (yy != y || (int)mm != mo || (int)dd != d) return false;
  year = y;
  dayval = mo * 31 + d - 32;
  sod = h * 3600 + mi * 60 + s;
  return true;
}

// ----------------------------------------------------- revision interp.

// Nearest entered page id below p (lo) and at or above p (up), over the
// sorted arrays and the buffer; the same answers as an ordered map.
int64_t RevInterp::forecast(uint64_t p) const {
  int64_t lo = -1, up = -1;  // indices; buffer entries are offset by 1 << 40
  uint64_t lk = 0, uk = 0, lv = 0, uv = 0;
  size_t a = 0, b = key_.size();
  while (a < b) {  // first key >= p
    size_t m = (a + b) / 2;
    if (key_[m] < p) a = m + 1; else b = m;
  }
  if (a < key_.size()) { up = 1; uk = key_[a]; uv = val_[a]; }
  if (a > 0) { lo = 1; lk = key_[a - 1]; lv = val_[a - 1]; }
  for (size_t i = 0; i < bkey_.size(); ++i) {
    uint64_t k = bkey_[i];
    if (k >= p) { if (up < 0 || k < uk) { up = 1; uk = k; uv = bval_[i]; } }
    else if (lo < 0 || k > lk) { lo = 1; lk = k; lv = bval_[i]; }
  }
  if (lo < 0 && up < 0) return 15898943;
  if (lo >= 0 && up >= 0) {
    __int128 dp = (__int128)uk - (__int128)lk;
    __int128 dr = (__int128)uv - (__int128)lv;
    __int128 num = ((__int128)p - (__int128)lk) * dr;
    __int128 q = num / dp;
    if ((num % dp != 0) && ((num < 0) != (dp < 0))) --q;
    return (int64_t)((__int128)lv + q);
  }
  if (lo >= 0) return (int64_t)lv + (int64_t)(p - lk);
  return (int64_t)uv - (int64_t)(uk - p);
}

void RevInterp::add(uint64_t p, uint64_t r) {
  for (size_t i = 0; i < bkey_.size(); ++i)
    if (bkey_[i] == p) { bval_[i] = r; return; }
  size_t a = 0, b = key_.size();
  while (a < b) {
    size_t m = (a + b) / 2;
    if (key_[m] < p) a = m + 1; else b = m;
  }
  if (a < key_.size() && key_[a] == p) { val_[a] = r; return; }
  bkey_.push_back(p);
  bval_.push_back(r);
  if (bkey_.size() >= 256) merge();
}

void RevInterp::merge() {
  // Buffer keys are distinct and absent from the arrays; page ids < 2^40.
  std::vector<uint32_t> ord;
  rank_by_key(bkey_.data(), bkey_.size(), ord);
  size_t n = key_.size(), m = bkey_.size();
  key_.resize(n + m);
  val_.resize(n + m);
  size_t i = n, j = m, o = n + m;
  while (j > 0) {  // merge from the back
    uint64_t bk = bkey_[ord[j - 1]];
    if (i > 0 && key_[i - 1] > bk) { --o; --i; key_[o] = key_[i]; val_[o] = val_[i]; }
    else { --o; --j; key_[o] = bk; val_[o] = bval_[ord[j]]; }
  }
  bkey_.clear();
  bval_.clear();
}

void RevInterp::clear() {
  std::vector<uint64_t>().swap(key_);
  std::vector<uint64_t>().swap(val_);
  bkey_.clear();
  bval_.clear();
}

// ------------------------------------------------------------ UTF-8, runs

void detail::put_utf8(std::string& o, uint32_t cp) {
  char b[4];
  int n;
  if (cp < 0x800) { b[0] = (char)(0xC0 | (cp >> 6)); n = 2; }
  else if (cp < 0x10000) { b[0] = (char)(0xE0 | (cp >> 12)); n = 3; }
  else { b[0] = (char)(0xF0 | (cp >> 18)); n = 4; }
  for (int i = 1; i < n; ++i) b[i] = (char)(0x80 | ((cp >> (6 * (n - 1 - i))) & 63));
  o.append(b, (size_t)n);
}

bool detail::get_utf8(const uint8_t* p, size_t n, uint32_t& cp, size_t& len) {
  if (n == 0) return false;
  uint8_t c = p[0];
  if (c >= 0xC0 && c < 0xE0) { len = 2; cp = c & 31; }
  else if (c >= 0xE0 && c < 0xF0) { len = 3; cp = c & 15; }
  else if (c >= 0xF0 && c < 0xF8) { len = 4; cp = c & 7; }
  else return false;
  if (n < len) return false;
  for (size_t i = 1; i < len; ++i) {
    if ((p[i] & 0xC0) != 0x80) return false;
    cp = (cp << 6) | (p[i] & 63);
  }
  static const uint32_t lo[5] = {0, 0, 0x80, 0x800, 0x10000};
  return cp >= lo[len] && cp > 255 && cp <= 0x10FFFF && !(cp >= 0xD800 && cp < 0xE000);
}

void detail::bracket_swap(std::string& s) {
  std::string o;
  o.reserve(s.size() + 16);
  size_t n = s.size();
  for (size_t i = 0; i < n;) {
    char c = s[i];
    size_t j = i + 1;
    if (c == '[' || c == ']' || c == '{' || c == '}') {
      while (j < n && s[j] == c) ++j;
      size_t len = j - i;
      if (len == 1) len = 2;
      else if (len == 2) len = 1;
      o.append(len, c);
    } else {
      while (j < n && s[j] != '[' && s[j] != ']' && s[j] != '{' && s[j] != '}') ++j;
      o.append(s, i, j - i);
    }
    i = j;
  }
  s.swap(o);
}

// ------------------------------------------------------------ lines, head

bool detail::get_line(std::string_view s, size_t& pos, std::string_view& line) {
  size_t e = s.find('\n', pos);
  if (e == std::string_view::npos) return false;
  line = s.substr(pos, e - pos);
  pos = e + 1;
  return true;
}

int detail::split_tabs(std::string_view line, std::string_view* f, int max) {
  size_t pos = 0;
  int n = 0;
  std::string_view x;
  while (next_field(line, pos, x)) {
    if (n == max) return -1;
    f[n++] = x;
  }
  return n;
}

bool detail::next_field(std::string_view line, size_t& pos, std::string_view& f) {
  if (pos > line.size()) return false;
  size_t t = line.find('\t', pos);
  if (t == std::string_view::npos) t = line.size();
  f = line.substr(pos, t - pos);
  pos = t + 1;
  return true;
}

namespace {
// Exactly n canonical decimal fields (n < 0: as many as there are, the count
// stored in *got); false on anything else.
bool num_fields(std::string_view line, uint64_t* v, int n) {
  size_t pos = 0;
  std::string_view f;
  for (int i = 0; i < n; ++i)
    if (!next_field(line, pos, f) || !parse_u64(f, v[i])) return false;
  return pos > line.size();
}
}  // namespace

bool parse_head(std::string_view s, Head& h, size_t* consumed) {
  h = Head();
  size_t pos = 0;
  std::string_view l;
  uint64_t v[8];
  if (!get_line(s, pos, l) || l.size() < 2 || l[0] != '1' || l[1] != '\t' ||
      !num_fields(l.substr(2), v + 1, 7))
    return false;
  h.flags = (unsigned)v[1];
  h.n = v[2];
  h.redirect_block = v[3];
  h.edge = v[4];
  h.max_page_id = v[5];
  h.rev_lo = v[6];
  h.rev_hi = v[7];
  if (h.redirect_block > h.n || h.edge > h.n) return false;
  if (!get_line(s, pos, l) || !num_fields(l, v, 8)) return false;
  for (int i = 0; i < 8; ++i) if (v[i] > h.n) return false;
  h.bounds = {v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], h.n};
  if (!get_line(s, pos, l)) return false;
  size_t fp = 0;
  std::string_view f;
  uint64_t cnt, a, b;
  if (!next_field(l, fp, f) || !parse_u64(f, cnt)) return false;
  for (uint64_t i = 0; i < cnt; ++i) {
    if (!next_field(l, fp, f) || !parse_u64(f, a) || a > h.n) return false;
    if (!next_field(l, fp, f) || !parse_u64(f, b)) return false;
    h.junk.push_back({a, b});
  }
  if (h.flags & kFlagOrigIndex) {  // w180
    if (!next_field(l, fp, f) || !parse_u64(f, a) || a > h.n) return false;
    if (!next_field(l, fp, f) || !parse_u64(f, b) || b > h.n) return false;
    h.orig_extra = a;
    h.orig_cal_at = b;
  }
  if (fp <= l.size()) return false;
  h.valid = true;
  if (consumed) *consumed = pos;
  return true;
}

BlockLayout detail::find_block(std::string_view s, size_t skip) {
  BlockLayout L;
  if (s.size() < skip) return L;
  size_t used;
  if (!parse_head(s.substr(skip), L.head, &used)) return L;
  L.h1 = skip;
  L.a0 = skip + used;
  size_t pos = L.a0;
  for (size_t i = 0; i < 2 * L.head.n; ++i) {
    if (i == L.head.n) L.b0 = pos;
    size_t e = s.find('\n', pos);
    if (e == std::string_view::npos) return L;
    pos = e + 1;
  }
  if (L.head.n == 0) L.b0 = pos;
  L.end = L.head_end = pos;
  if (L.head.flags & kFlagCensusLine) {
    size_t e = s.find('\n', pos);
    if (e == std::string_view::npos) return L;
    L.head_end = e + 1;
  }
  L.ok = true;
  return L;
}


bool detail::sep_step(std::string& win, uint8_t c, const std::string& sep) {
  win.push_back((char)c);
  if (win.size() > sep.size()) win.erase(0, win.size() - sep.size());
  if (win != sep) return false;
  win.clear();
  return true;
}

// ------------------------------------------------------------ coder form

namespace {
size_t num_end(std::string_view l, size_t q) {  // [-]digits from q
  if (q < l.size() && l[q] == '-') ++q;
  while (q < l.size() && is_digit(l[q])) ++q;
  return q;
}
}  // namespace

size_t detail::coder_a(std::string_view l, uint64_t& pid, RevInterp& ri, uint64_t& rev,
                       size_t* dlen) {
  size_t q = num_end(l, 0);
  int64_t d;
  if (!parse_i64(l.substr(0, q), d)) return 0;
  pid = (uint64_t)((int64_t)pid + d);
  if (dlen) *dlen = q;
  if (q < l.size() && l[q] == '+') {
    size_t a = ++q;
    q = num_end(l, q);
    int64_t r;
    if (!parse_i64(l.substr(a, q - a), r)) return 0;
    int64_t v = ri.forecast(pid) + r;
    if (v < 0) return 0;
    rev = (uint64_t)v;
    ri.add(pid, rev);
    return q;
  }
  if (l.size() < q + 4) return 0;
  rev = 0;
  for (int k = 0; k < 4; ++k) {
    uint8_t c = (uint8_t)l[q + k];
    if (!is_b100(c)) return 0;
    rev = rev * 100 + (c - 0x80);
  }
  return q + 4;
}

size_t detail::coder_b_time(std::string_view l, bool b1, int64_t& t, int64_t f_dt) {
  size_t q;
  if (b1) {
    if (l.size() < 7) return 0;
    int64_t v[3] = {0, 0, 0};
    static const int w[3] = {1, 2, 3};
    int at = 0;
    for (int f = 0; f < 3; ++f)
      for (int b = 0; b < w[f]; ++b) {
        uint8_t c = (uint8_t)l[at++];
        if (!is_b100(c)) return 0;
        v[f] = v[f] * 100 + (c - 0x80);
      }
    if (v[1] > 371 || v[2] >= 86400) return 0;
    t = ts_to_seconds(2001 + (int)v[0], (int)v[1], (int)v[2]);
    q = 6;
  } else {
    q = l.find('\t');
    if (q == std::string_view::npos) return 0;
    std::string_view ts = l.substr(0, q);
    int64_t d = 0;
    if (!ts.empty() && (uint8_t)ts[0] >= 0x80) {
      size_t p = 0;
      if (!z3::decode_signed(ts, p, d) || p != ts.size()) return 0;
    } else if (!parse_i64(ts, d)) {
      return 0;
    }
    t += f_dt + d;
  }
  return q < l.size() && l[q] == '\t' ? q : 0;
}

// ------------------------------------------------------------ sorting

namespace {
int cmp_u64(const void* a, const void* b) {
  uint64_t x = *(const uint64_t*)a, y = *(const uint64_t*)b;
  return x < y ? -1 : x > y;
}
int cmp_i64(const void* a, const void* b) {
  int64_t x = *(const int64_t*)a, y = *(const int64_t*)b;
  return x < y ? -1 : x > y;
}
}  // namespace

void detail::sort_u64(uint64_t* a, size_t n) { if (n > 1) qsort(a, n, 8, cmp_u64); }
void detail::sort_i64(int64_t* a, size_t n) { if (n > 1) qsort(a, n, 8, cmp_i64); }

void detail::rank_by_key(const uint64_t* key, size_t n, std::vector<uint32_t>& out) {
  // key < 2^40, n < 2^24: (key, index) packed, so ties keep index order.
  std::vector<uint64_t> k(n);
  for (size_t i = 0; i < n; ++i) k[i] = key[i] << 24 | i;
  sort_u64(k.data(), n);
  out.resize(n);
  for (size_t i = 0; i < n; ++i) out[i] = (uint32_t)(k[i] & 0xFFFFFF);
}

// ------------------------------------------------------------ tables

namespace {
inline size_t hmix(uint64_t h) { return (size_t)((h ^ (h >> 29)) * 0x9E3779B97F4A7C15ULL >> 20); }
}  // namespace

void StrTab::grow() {
  size_t cap = slot_.empty() ? 1024 : slot_.size() * 2;
  slot_.clear();
  slot_.resize(cap);
  for (uint32_t id = 0; id + 1 < off_.size(); ++id) {
    size_t m = cap - 1, i = hmix(fnv1a64(key(id))) & m;
    while (slot_[i]) i = (i + 1) & m;
    slot_[i] = id + 1;
  }
}

int64_t StrTab::find(std::string_view s) const {
  if (slot_.empty()) return -1;
  size_t m = slot_.size() - 1, i = hmix(fnv1a64(s)) & m;
  for (; slot_[i]; i = (i + 1) & m)
    if (key(slot_[i] - 1) == s) return slot_[i] - 1;
  return -1;
}

uint32_t StrTab::intern(std::string_view s, bool* added) {
  if (2 * (off_.size() + 1) > slot_.size()) grow();
  size_t m = slot_.size() - 1, i = hmix(fnv1a64(s)) & m;
  for (; slot_[i]; i = (i + 1) & m)
    if (key(slot_[i] - 1) == s) {
      if (added) *added = false;
      return slot_[i] - 1;
    }
  uint32_t id = (uint32_t)(off_.size() - 1);
  arena_.append(s);
  off_.push_back((uint32_t)arena_.size());
  slot_[i] = id + 1;
  if (added) *added = true;
  return id;
}

void StrTab::clear() {
  std::string().swap(arena_);
  off_.clear();
  off_.push_back(0);
  std::vector<uint32_t>().swap(slot_);
}

int64_t U64Tab::find_slot(uint64_t k) const {
  size_t cap = v_.size(), i = hmix(k) & (cap - 1);
  for (; s_[2 * i + 1]; i = (i + 1) & (cap - 1))
    if (s_[2 * i] == k) return (int64_t)i;
  return -(int64_t)i - 1;
}

void U64Tab::grow() {
  size_t cap = v_.empty() ? 1024 : v_.size() * 2;
  std::vector<uint64_t> os;
  std::vector<uint32_t> ov;
  os.swap(s_);
  ov.swap(v_);
  s_.resize(2 * cap);
  v_.resize(cap);
  for (size_t j = 0; j < ov.size(); ++j) {
    if (!os[2 * j + 1]) continue;
    size_t i = (size_t)(-find_slot(os[2 * j]) - 1);
    s_[2 * i] = os[2 * j];
    s_[2 * i + 1] = 1;
    v_[i] = ov[j];
  }
}

const uint32_t* U64Tab::get(uint64_t k) const {
  if (v_.empty()) return nullptr;
  int64_t i = find_slot(k);
  return i >= 0 ? &v_[(size_t)i] : nullptr;
}
uint32_t* U64Tab::get(uint64_t k) { return const_cast<uint32_t*>(((const U64Tab*)this)->get(k)); }

uint32_t& U64Tab::at(uint64_t k, uint32_t init, bool* added) {
  if (2 * (n_ + 1) > v_.size()) grow();
  int64_t i = find_slot(k);
  if (added) *added = i < 0;
  if (i >= 0) return v_[(size_t)i];
  size_t f = (size_t)(-i - 1);
  s_[2 * f] = k;
  s_[2 * f + 1] = 1;
  v_[f] = init;
  ++n_;
  return v_[f];
}

void U64Tab::clear() {
  std::vector<uint64_t>().swap(s_);
  std::vector<uint32_t>().swap(v_);
  n_ = 0;
}

// ------------------------------------------------------------ code words


int code_rank(std::string_view cw) {
  if (cw.empty()) return -1;
  uint8_t a = (uint8_t)cw[0];
  if (cw.size() == 1) return a >= 0x80 && a < 0xD0 ? a - 0x80 : -1;
  uint8_t b = (uint8_t)cw[1];
  if (cw.size() == 2) {
    if (a < 0xD0 || b < 0x80 || b >= 0xD0) return -1;
    return 80 + (a - 0xD0) * 80 + (b - 0x80);
  }
  if (cw.size() != 3) return -1;
  uint8_t c = (uint8_t)cw[2];
  if (a < 0xF0 || c < 0x80 || c >= 0xD0) return -1;
  if (b >= 0xD0 && b < 0xF0) return 3920 + (a - 0xF0) * 2560 + (b - 0xD0) * 80 + (c - 0x80);
  if (b >= 0xF0) return 44880 + (a - 0xF0) * 1280 + (b - 0xF0) * 80 + (c - 0x80);
  return -1;
}

}  // namespace pages
