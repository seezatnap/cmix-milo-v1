// computed.cpp -- the computed-values automaton (SPEC 4 "Computed values", SPEC 11
// "Computed-value blocks"): reads the coded page text and, where a value further on follows
// from text already read (a unit conversion, a birth / death year, an age), returns it; the
// driver feeds 215, the value bytes, 214 behind the token.  It never changes the stream.
//
// Implemented: numbers (thousands commas, decimal comma, decimals, sign, ranges, compounds),
// unit triggers ("(", " or ", " /", " =", " ||") with the 41-unit table, exact fraction
// arithmetic with the per-pair decimal rules and half-up rounding, the formatting rules, the
// learned endings of the bracket trigger, the year lead (birth / death from the first bracket
// behind the first bold text) and the triggers "[category:", "aged ", "at age ", "the age of ",
// "date of birth=", "date of death=", and adjacent infobox field pairs (SPEC 4 "Infobox field
// pairs", adapted from cmix-neif-2.0 src/computed_values.h, GPL-3).
//
// Code size: fixed buffers instead of std::string, packed tables (one string of spellings,
// 8-byte unit rows, byte triples for the decimal rules).
#include <cstring>

#include "computed.h"

namespace tfdriver {

// ------------------------------------------------------------------ Buf
void Buf::add(const char* p, int len) {
  for (int i = 0; i < len; i++) push(p[i]);
}
bool Buf::ends(const char* s) const {
  const int k = int(std::strlen(s));
  return n >= k && std::memcmp(a + n - k, s, size_t(k)) == 0;
}
bool Buf::eq(const char* s) const {
  const int k = int(std::strlen(s));
  return n == k && std::memcmp(a, s, size_t(k)) == 0;
}
bool Buf::eq(const Buf& b) const { return n == b.n && std::memcmp(a, b.a, size_t(n)) == 0; }

namespace {

enum Dim : uint8_t { kTemp, kTorque, kArea, kLen, kVol, kSpeed, kMass, kPower, kForce, kPress };
struct Unit {
  uint32_t mant;  // factor to the dimension's base = mant * 10^exp
  int8_t exp;
  uint8_t dim, target;
};
// SPEC 4 unit table (ids 0..40)
const Unit kUnits[41] = {
    {1, 0, kTemp, 1},          {1, 0, kTemp, 0},          {1, 0, kTemp, 0},
    {1, 0, kTorque, 26},       {404685642, -5, kArea, 18}, {1, -2, kLen, 13},
    {1, -6, kVol, 14},         {3048, -4, kLen, 27},      {9290304, -8, kArea, 28},
    {109728, -5, kSpeed, 33},  {1, -3, kMass, 35},        {1, 4, kArea, 18},
    {745699872, -6, kPower, 22}, {254, -4, kLen, 31},     {16387064, -12, kVol, 23},
    {1, 3, kForce, 25},        {1, 0, kMass, 24},         {1, 3, kLen, 29},
    {1, 6, kArea, 30},         {1, 0, kSpeed, 32},        {1852, -3, kSpeed, 19},
    {1, 3, kPress, 37},        {1, 3, kPower, 12},        {1, -3, kVol, 6},
    {45359237, -8, kMass, 16}, {444822162, -8, kForce, 15}, {135581795, -8, kTorque, 3},
    {1, 0, kLen, 7},           {1, 0, kArea, 8},          {1609344, -3, kLen, 17},
    {258998811, -2, kArea, 18}, {1, -3, kLen, 13},        {1609344, -6, kSpeed, 19},
    {36, -1, kSpeed, 9},       {1852, 0, kLen, 17},       {283495231, -10, kMass, 10},
    {73549875, -5, kPower, 22}, {689475729, -5, kPress, 21}, {1, 3, kMass, 39},
    {90718474, -5, kMass, 38}, {9144, -4, kLen, 27},
};
// The 66 unit spellings, NUL separated, and their unit ids.
const char kSpellText[] =
    "degc\0c\0degf\0k\0acres\0acre\0cm\0ft\0feet\0foot\0ft.\0'\0ft2\0ft/s\0g\0ha\0hp\0"
    "horsepower\0shp\0bhp\0in\0inches\0inch\0\"\0in.\0in3\0kn\0kg\0km\0kilometers\0kilometres\0"
    "km2\0km/h\0knots\0knot\0kpa\0kw\0l\0lb\0pounds\0pound\0pounder\0lbs\0lbf\0ft\xC2\xB7lbf\0"
    "m\0meters\0metres\0metre\0meter\0m2\0miles\0mile\0mi\0square miles\0mi2\0mm\0mph\0m/s\0"
    "nautical miles\0nm\0oz\0ps\0tons\0yards\0yd";
const uint8_t kSpellId[66] = {0,  0,  1,  2,  4,  4,  5,  7,  7,  7,  7,  7,  8,  9,  10, 11, 12,
                              12, 12, 12, 13, 13, 13, 13, 13, 14, 15, 16, 17, 17, 17, 18, 19, 20,
                              20, 21, 22, 23, 24, 24, 24, 24, 24, 25, 26, 27, 27, 27, 27, 27, 28,
                              29, 29, 29, 30, 30, 31, 32, 33, 34, 34, 35, 36, 39, 40, 40};
// Spelling index of s (-1 none); the unit id is kSpellId[index].
int SpellingOf(const Buf& s) {
  const char* p = kSpellText;
  for (int i = 0; i < 66; i++) {
    const int k = int(std::strlen(p));
    if (k == s.n && std::memcmp(p, s.a, size_t(k)) == 0) return i;
    p += k + 1;
  }
  return -1;
}
int UnitOf(const Buf& s) {
  const int i = SpellingOf(s);
  return i < 0 ? -1 : kSpellId[i];
}
// decimal rules per (source, target): 0 dec, 1 d0, 2 d1, 3 sig, 4 sig2, 5 sig3
int Rule(int a, int b) {
  static const uint8_t t[][3] = {
      {27, 7, 1},  {13, 31, 1}, {13, 5, 1},  {5, 13, 1},  {20, 19, 1}, {1, 0, 1},
      {27, 13, 1}, {30, 4, 1},  {14, 23, 2}, {27, 29, 2}, {11, 18, 3}, {7, 17, 3},
      {27, 17, 3}, {7, 5, 3},   {23, 6, 3},  {27, 31, 3}, {16, 24, 4}, {32, 19, 4},
      {34, 17, 4}, {4, 28, 4},  {30, 18, 4}, {8, 28, 4},  {22, 12, 4}, {17, 34, 4},
      {39, 38, 4}, {27, 40, 4}, {28, 8, 4},  {24, 38, 4}, {18, 4, 4},  {38, 39, 4},
      {29, 27, 4}, {35, 10, 4}, {40, 17, 4}, {11, 4, 4},  {13, 27, 5}, {15, 25, 5},
      {33, 9, 5},  {17, 7, 5},
  };
  for (auto& r : t)
    if (r[0] == a && r[1] == b) return r[2];
  return 0;
}

using u128 = unsigned __int128;
constexpr uint64_t kLim = 1800000000000000000ull;  // 1.8e18
__attribute__((noinline)) bool Pow10(int k, u128* out) {
  u128 r = 1;
  for (int i = 0; i < k; i++) {
    r *= 10;
    if (r > kLim) return false;
  }
  *out = r;
  return true;
}
__attribute__((noinline)) bool Mul(u128 a, u128 b, u128* out) {
  if (a && b > kLim / a) return false;
  *out = a * b;
  return *out <= kLim;
}
int Digits(u128 v) {
  int n = 1;
  while (v >= 10) v /= 10, n++;
  return n;
}
bool IsDigit(char c) { return c >= '0' && c <= '9'; }
bool IsLower(char c) { return c >= 'a' && c <= 'z'; }
void Decimal(int v, Buf* out) {  // v >= 0
  char t[12];
  int k = 0;
  do {
    t[k++] = char('0' + v % 10);
    v /= 10;
  } while (v);
  while (k) out->push(t[--k]);
}
// first group <= 3 digits, the others exactly 3
bool GroupOk(const char* g, int n) {
  int start = 0, k = 0;
  while (start <= n) {
    int e = start;
    while (e < n && g[e] != ',') e++;
    const int len = e - start;
    if (len == 0 || (k == 0 ? len > 3 : len != 3)) return false;
    ++k;
    start = e + 1;
    if (e == n) break;
  }
  return true;
}

}  // namespace

Computed::Computed() = default;

void Computed::Init(const dict::Dictionary* d) { dict_ = d; }

void Computed::NewPage() {
  txt_.clear();
  num_.clear();
  in_num_ = false;
  have_prev_ = false;
  after_.clear();
  after_on_ = false;
  bracket_fired_ = false;
  // years
  lead_ = 0;
  lead_chars_ = 0;
  nyears_ = 0;
  span_word_ = birth_word_ = false;
  birth_ = death_ = -1;
  last_year_ = -1;
  last_year_at_ = 0;
  para_at_ = 0;
  died_at_ = -1000000;
  category_done_ = false;
  nchars_ = 0;
  field_value_.end_char = field_gap_ = field_number_ = 0;
  field_unit_ = -1;
}

// ---------------------------------------------------------------- numbers
bool Computed::ParseNumber(const Buf& s, Num* n) {
  int len = s.n;
  const char* t = s.a;
  while (len > 0 && (t[len - 1] == ',' || t[len - 1] == '.')) len--;
  if (len == 0 || len > 24) return false;
  int dots = 0, commas = 0, last_dot = -1, first_comma = -1;
  for (int i = 0; i < len; i++) {
    if (t[i] == '.') dots++, last_dot = i;
    if (t[i] == ',') {
      commas++;
      if (first_comma < 0) first_comma = i;
    }
  }
  *n = Num();
  int ib = 0, ie, fb, fe;  // integer part [ib, ie), fraction [fb, fe)
  if (dots == 1) {
    ie = last_dot;
    fb = last_dot + 1;
    fe = len;
    if (commas) {
      if (!GroupOk(t, ie)) return false;
      n->commas = true;
    }
  } else if (dots == 0 && commas == 1 && len - first_comma - 1 != 3) {
    ie = first_comma;
    fb = first_comma + 1;
    fe = len;
    n->dec_comma = true;
  } else if (dots == 0) {
    ie = len;
    fb = fe = len;
    if (commas) {
      if (!GroupOk(t, len)) return false;
      n->commas = true;
    }
  } else {
    return false;
  }
  char digits[32];
  int nd = 0;
  for (int i = ib; i < ie; i++)
    if (IsDigit(t[i])) digits[nd++] = t[i];
  n->int_digits = nd;
  for (int i = fb; i < fe; i++) {
    if (!IsDigit(t[i])) return false;
    digits[nd++] = t[i];
  }
  if (nd == 0 || nd > 15) return false;
  n->decimals = fe - fb;
  n->ndigits = nd;
  n->value = 0;
  for (int i = 0; i < nd; i++) n->value = n->value * 10 + uint64_t(digits[i] - '0');
  // significant digits: from the first non-zero digit; trailing zeros of an integer don't count
  int a = 0;
  while (a < nd && digits[a] == '0') a++;
  if (a == nd) {
    n->sig = 1;
  } else {
    int b = nd;
    if (n->decimals == 0)
      while (b > a + 1 && digits[b - 1] == '0') b--;
    n->sig = b - a;
  }
  return true;
}

// The converted value of x (in unit u) to unit `to`, written as text; false if none.
bool Computed::Convert(const Num& x, int u, int to, int extra_sig, Buf* out) {
  const Unit& su = kUnits[u];
  const Unit& tu = kUnits[to];
  if (su.dim != tu.dim) return false;
  u128 num, den;
  bool neg = x.neg;
  const uint64_t digits = x.value;
  const int sig = x.sig + extra_sig;  // compound: the large part's digits count as significant
  u128 p10;
  if (su.dim == kTemp) {
    // (aX + b)/c with X = digits / 10^dec
    int64_t a, b, c;
    if (u == 0 && to == 1) a = 9, b = 160, c = 5;
    else if (u == 1 && to == 0) a = 5, b = -160, c = 9;
    else if (u == 0 && to == 2) a = 20, b = 5463, c = 20;
    else if (u == 2 && to == 0) a = 20, b = -5463, c = 20;
    else return false;
    if (!Pow10(x.decimals, &p10)) return false;
    __int128 n = __int128(a) * __int128(digits) * (neg ? -1 : 1) + __int128(b) * __int128(p10);
    neg = n < 0;
    num = u128(neg ? -n : n);
    den = u128(c) * p10;
    if (num > kLim || den > kLim) return false;
  } else {
    if (!Mul(digits, su.mant, &num)) return false;
    den = tu.mant;
    const int e = su.exp - tu.exp - x.decimals;
    if (!Pow10(e >= 0 ? e : -e, &p10)) return false;
    if (e >= 0) {
      if (!Mul(num, p10, &num)) return false;
    } else if (!Mul(den, p10, &den)) {
      return false;
    }
  }
  // decimals of the result
  const int rule = Rule(u, to);
  int dec;
  if (rule == 0) dec = x.decimals < 4 ? x.decimals : 4;
  else if (rule == 1) dec = 0;
  else if (rule == 2) dec = 1;
  else {
    const int floor_sig = rule == 4 ? 2 : rule == 5 ? 3 : 1;
    const int want = sig > floor_sig ? sig : floor_sig;
    // decimal exponent of the result
    int e10;
    if (num >= den) {
      e10 = Digits(num / den) - 1;
    } else {
      e10 = -1;
      u128 t = num;
      while (t && t * 10 < den) t *= 10, e10--;
      if (!t) return false;
    }
    dec = want - 1 - e10;
  }
  // long division, rounded half up at `dec`
  u128 q;
  if (dec >= 0) {
    u128 s;
    if (!Pow10(dec, &p10) || !Mul(num, p10, &s)) return false;
    q = s / den;
    if ((s % den) * 2 >= den) q++;
  } else {
    u128 d2;
    if (!Pow10(-dec, &p10) || !Mul(den, p10, &d2)) return false;
    q = num / d2;
    if ((num % d2) * 2 >= d2) q++;
    q *= p10;
    dec = 0;
  }
  // write: the digits, at least dec + 1 of them
  char digs[48];
  int nd = 0;
  {
    char rev[48];
    u128 t = q;
    do {
      rev[nd++] = char('0' + int(t % 10));
      t /= 10;
    } while (t && nd < 40);
    if (nd > 20) return false;
    while (nd <= dec) rev[nd++] = '0';
    for (int i = 0; i < nd; i++) digs[i] = rev[nd - 1 - i];
  }
  const int ni = nd - dec;  // integer digits
  const bool big_result = ni >= 5;  // >= 10,000
  const bool commas = x.commas || (big_result && !(x.int_digits >= 4 && !x.commas));
  bool zero = true;
  for (int i = 0; i < nd; i++)
    if (digs[i] != '0') zero = false;
  out->clear();
  if (neg && !zero) out->push('-');
  for (int i = 0; i < ni; i++) {
    out->push(digs[i]);
    if (commas && ni > 3 && i + 1 < ni && (ni - 1 - i) % 3 == 0) out->push(',');
  }
  if (dec) {
    out->push(x.dec_comma ? ',' : '.');
    out->add(digs + ni, dec);
  }
  return true;
}

void Computed::Normalise(const char* s0, int n0, Buf* o) {
  // links keep their text; "&&" + code byte entities; UTF-8 degree / superscripts / nbsp
  Buf s;
  o->clear();
  for (int i = 0; i < n0; i++) {
    const unsigned char c = (unsigned char)s0[i];
    if (c == '[') {
      int e = i;
      while (e < n0 && s0[e] != ']') e++;
      if (e == n0) return;
      int p = i + 1;
      while (p < e && s0[p] != '|') p++;
      if (p < e) s.add(s0 + p + 1, e - p - 1);
      else s.add(s0 + i + 1, e - i - 1);
      i = e;
    } else if (c == '|') {
      return;
    } else if (c == '&' && i + 2 < n0 && s0[i + 1] == '&') {
      const char k = s0[i + 2];
      s.push(k == 0x0B ? '2' : k == '!' ? ' ' : k);
      i += 2;
    } else if (c == 0xC2 && i + 1 < n0) {
      const unsigned char k = (unsigned char)s0[i + 1];
      if (k == 0xB0 || k == 0xBA) s.add("deg", 3);
      else if (k == 0xB2) s.push('2');
      else if (k == 0xB3) s.push('3');
      else if (k == 0xA0) s.push(' ');
      else s.add(s0 + i, 2);
      i++;
    } else {
      s.push(char(c));
    }
  }
  for (int i = 0; i < s.n; i++) {
    char c = s.a[i];
    if (c == '\t') c = ' ';
    if (c == ' ' && (o->n == 0 || o->back() == ' ')) continue;
    o->push(c);
  }
  // Decision: leading blanks are dropped too (the text behind a number starts with one)
  int lead = 0;
  while (lead < o->n && o->a[lead] == ' ') lead++;
  if (lead < o->n && o->a[lead] == '-') lead++;
  if (lead) {
    std::memmove(o->a, o->a + lead, size_t(o->n - lead));
    o->n -= lead;
  }
  while (o->n && o->back() == ' ') o->n--;
  if (o->n > 4 && std::memcmp(o->a, "deg ", 4) == 0) {
    std::memmove(o->a + 3, o->a + 4, size_t(o->n - 4));
    o->n--;
  }
  if (o->n > 44) o->clear();
}

// ---------------------------------------------------------------- per character
void Computed::Char(char c, uint64_t spos, bool allow, Buf* out) {
  ++nchars_;
  tpos_[txt_.n] = spos;
  txt_.push(c);
  if (txt_.n > 128) {
    std::memmove(txt_.a, txt_.a + 64, size_t(txt_.n - 64));
    std::memmove(tpos_, tpos_ + 64, sizeof(uint64_t) * size_t(txt_.n - 64));
    txt_.n -= 64;
  }
  const int L = txt_.n;
  const char prev = L >= 2 ? txt_.a[L - 2] : '\n';
  if (c == '\n' && prev == '\n') para_at_ = nchars_;
  // ---- numbers
  if (in_num_) {
    if (IsDigit(c) || ((c == ',' || c == '.') && IsDigit(num_.back()))) {
      num_.push(c);
      if (num_.n > 24) in_num_ = false;
    } else {
      in_num_ = false;
      Num n;
      if (ParseNumber(num_, &n)) {
        n.neg = num_neg_;
        n.end_char = nchars_ - 1;
        EndNumber(n);
      }
    }
  }
  if (!in_num_ && IsDigit(c) && !IsDigit(prev) && !IsLower(prev) && prev != '.' && prev != ',') {
    in_num_ = true;
    num_.clear();
    num_.push(c);
    num_start_ = nchars_;
    num_spos_ = spos;
    // sign: '-' directly in front, the char before it neither digit nor letter; or U+2212
    const char p2 = L >= 3 ? txt_.a[L - 3] : ' ';
    num_neg_ = (prev == '-' && !IsDigit(p2) && !IsLower(p2)) ||
               (L >= 4 && std::memcmp(txt_.a + L - 4, "\xE2\x88\x92", 3) == 0) ||
               (L >= 9 && std::memcmp(txt_.a + L - 9, "&&minus;", 8) == 0);
    between_ = between_acc_;
    between_acc_.clear();
    after_on_ = false;
  } else if (!in_num_) {
    if (between_acc_.n < 48) between_acc_.push(c);
  }
  // ---- text behind the last number: unit triggers
  if (after_on_ && !in_num_) {
    if (c == '\n') {
      after_on_ = false;
    } else if (after_.n < 48) {
      after_.push(c);
      Trigger(allow, out);
    }
  }
  // learned endings: behind a fired bracket trigger
  if (bracket_fired_ && c == ')') {
    LearnEnding(spos);
    bracket_fired_ = false;
  }
  if (bracket_fired_ && (c == '\n' || nchars_ - bracket_at_ > 64)) bracket_fired_ = false;
  // ---- years
  Years(c, allow, out);
  // ---- infobox field pairs
  Field(c, allow, out);
}

void Computed::EndNumber(const Num& n) {
  // range or compound with the previous number
  range_ = false;
  compound_ = false;
  static const char* const kSep[] = {"-",    " - ", " to ", " and ", "\xE2\x80\x93",
                                     " \xE2\x80\x93 ", "&&*", "&&^"};
  if (have_prev_ && !prev_.neg && !n.neg) {
    for (const char* s : kSep)
      if (between_.eq(s)) {
        range_ = true;
        // raw stream bytes of the separator: from behind the previous number to the number
        sep_n_ = 0;
        bool too_long = false;
        if (prev_spos_end_ < num_spos_)
          for (uint64_t p = prev_spos_end_ + 1; p < num_spos_; p++) {
            if (sep_n_ == 8) {
              too_long = true;
              break;
            }
            sep_raw_[sep_n_++] = RawAt(p);
          }
        if (sep_n_ == 0 || too_long) range_ = false;
        break;
      }
  }
  if (!range_ && have_prev_ && prev_.decimals == 0 && !prev_.commas) {
    Buf b = between_;
    if (b.n > 5 && b.ends(" and ")) b.n -= 4;  // w246: as cmix-neif-2.0 computed_values.h:513 (" and" never matched: the buffer ends in a blank)
    if (b.n > 2 && b.ends(", ")) b.n -= 2;
    Buf norm;
    Normalise(b.a, b.n, &norm);
    const int u = UnitOf(norm);
    if (u >= 0) compound_ = true, compound_unit_ = u;
  }
  if (range_ && field_value_.end_char == prev_.end_char) field_value_.end_char = 0;
  if (field_number_ && field_number_ == num_start_ && !range_) field_value_ = n;
  low_ = prev_;
  prev_ = n;
  have_prev_ = true;
  // stream position of the number's last byte (the char in front of the one that ended it)
  prev_spos_end_ = txt_.n >= 2 ? tpos_[txt_.n - 2] : 0;
  last_num_ = n;
  after_.clear();
  after_on_ = true;
  // years
  if (n.decimals == 0 && !n.commas && !n.neg && !range_ && (n.ndigits == 3 || n.ndigits == 4) &&
      n.value >= 100 && n.value <= 2010) {
    const int y = int(n.value);
    last_year_ = y;
    last_year_at_ = nchars_;
    if (lead_ == 3) {
      if (nyears_ < 2) years_[nyears_++] = y;
      else years_[1] = y;
    }
  }
}

uint8_t Computed::RawAt(uint64_t p) const {
  if (p + 256 < raw_n_ || p >= raw_n_) return 0;
  return raw_[size_t(p % 256)];
}

void Computed::Trigger(bool allow, Buf* out) {
  const Buf& a = after_;
  int cut = -1;
  bool bracket = false;
  if (a.ends("(")) cut = a.n - 1, bracket = true;
  else if (a.ends(" or ")) cut = a.n - 4;
  else if (a.ends(" /")) cut = a.n - 2;
  else if (a.ends(" =")) cut = a.n - 2;
  else if (a.ends(" ||")) cut = a.n - 3;
  if (cut < 0) return;
  int spn = cut;
  if (!bracket && spn > 0 && a.a[spn - 1] == ',') spn--;
  Buf norm;
  Normalise(a.a, spn, &norm);
  const int si = SpellingOf(norm);
  after_on_ = false;
  if (si < 0) return;
  const int u = kSpellId[si];
  const int to = kUnits[u].target;
  Buf v;
  const Num& x = last_num_;
  bool ok;
  if (compound_ && ((compound_unit_ == 7 && u == 13) || (compound_unit_ == 24 && u == 35) ||
                    (compound_unit_ == 29 && u == 40) || (compound_unit_ == 27 && u == 5))) {
    const uint64_t f = u == 13 ? 12 : u == 35 ? 16 : u == 40 ? 1760 : 100;
    Num y = x;
    u128 p10;
    if (!Pow10(x.decimals, &p10)) return;
    const u128 big = u128(low_.value) * f * p10 + x.value;
    if (big > kLim) return;
    y.value = uint64_t(big);
    ok = Convert(y, u, to, low_.ndigits, &v);
  } else if (range_) {
    Buf hi;
    ok = Convert(low_, u, to, 0, &v) && Convert(x, u, to, 0, &hi);
    if (ok) {
      v.add(reinterpret_cast<const char*>(sep_raw_), sep_n_);
      v.add(hi);
    }
  } else {
    ok = Convert(x, u, to, 0, &v);
  }
  if (!ok) return;
  if (bracket) {
    bracket_fired_ = true;
    bracket_at_ = nchars_;
    bracket_spelling_ = si;
    bracket_target_ = to;
    if (ending_len_[si] && v.n + ending_len_[si] <= 40) v.add(ending_[si], ending_len_[si]);
  }
  if (!allow || v.n > 40) return;
  *out = v;
  ++blocks_;
}

void Computed::LearnEnding(uint64_t close_spos) {
  // the text between the number written behind the bracket and ')' must spell the target unit
  const int L = txt_.n;
  if (L < 3) return;
  const int i = L - 1;  // ')'
  int j = i;
  while (j > 0 && !IsDigit(txt_.a[j - 1])) j--;
  if (j == 0) return;
  Buf unit;
  Normalise(txt_.a + j, i - j, &unit);
  if (UnitOf(unit) != bracket_target_) return;
  const uint64_t from = tpos_[j - 1] + 1;  // behind the number's last byte
  if (close_spos < from || close_spos - from + 1 < 2 || close_spos - from + 1 > 16) return;
  int k = 0;
  for (uint64_t p = from; p <= close_spos; p++) ending_[bracket_spelling_][k++] = char(RawAt(p));
  ending_len_[bracket_spelling_] = uint8_t(k);
}

// Adjacent infobox field pairs (SPEC 4 "Infobox field pairs", adapted from
// cmix-neif-2.0 src/computed_values.h FeldName, GPL-3).
__attribute__((noinline)) void Computed::Field(char c, bool allow, Buf* out) {
  if (c != '=') {
    if (!field_gap_) return;
    const uint64_t gap = nchars_ - field_gap_ - 1;
    if (gap == 0 && (c == ' ' || c == '\t')) {
      field_gap_ = nchars_;
    } else if (in_num_ && num_start_ == nchars_) {
      const char* end = txt_.a + txt_.n - 1;
      if (gap == 0 || (num_neg_ && ((gap == 1 && end[-1] == '-') ||
          (gap == 3 && std::memcmp(end - 3, "\xE2\x88\x92", 3) == 0) ||
          (gap == 8 && std::memcmp(end - 8, "&&minus;", 8) == 0))))
        field_number_ = nchars_;
      field_gap_ = 0;
    } else if (gap >= 8 || c == '|' || c == '\n' || c == '{') {
      field_gap_ = 0;
    }
    return;
  }
  int end = txt_.n - 1, begin = end;
  while (begin && txt_.a[begin - 1] != '|' && txt_.a[begin - 1] != '\n' &&
         txt_.a[begin - 1] != '{') --begin;
  Buf name;
  for (int i = begin; i < end; ++i) {
    char ch = txt_.a[i];
    if (ch == '_' || ch == '\t') ch = ' ';
    if (ch != ' ' || name.n) name.push(ch);
  }
  while (name.n && name.back() == ' ') --name.n;
  if (!name.n) return;
  int unit = -1;
  uint32_t stem = 0;
  if (end - begin <= 40) {
    Buf norm;
    Normalise(name.a, name.n, &norm);
    unit = UnitOf(norm);
    if (unit < 0) {
      int split = name.n;
      while (split && name.a[split - 1] != ' ') --split;
      if (split) {
        Buf suffix;
        Normalise(name.a + split, name.n - split, &suffix);
        unit = suffix.eq("f") ? 7 : UnitOf(suffix);
        while (split && name.a[split - 1] == ' ') --split;
        for (int i = 0; i < split; ++i) stem = 31 * stem + uint8_t(name.a[i]);
      }
    }
  }
  if (allow && !out->n && field_value_.end_char && unit >= 0 && unit != field_unit_ &&
      stem == field_stem_ && kUnits[unit].dim == kUnits[field_unit_].dim) {
    Buf converted;
    if (Convert(field_value_, field_unit_, unit, 0, &converted) && converted.n <= 40) {
      *out = converted;
      ++blocks_;
    }
  }
  field_unit_ = unit;
  field_stem_ = stem;
  field_value_.end_char = field_number_ = 0;
  field_gap_ = unit >= 0 ? nchars_ : 0;
}

// ---------------------------------------------------------------- years
void Computed::Years(char c, bool allow, Buf* out) {
  const Buf& t = txt_;
  const int L = t.n;
  // lead: first ''' of the page, then '(' within 400 chars, then its ')' within 400 chars
  if (lead_ == 0 && t.ends("'''")) lead_ = 1, lead_chars_ = 0;
  else if (lead_ == 1) {
    if (c == '(') lead_ = 3, lead_chars_ = 0, depth_ = 1;
    else if (++lead_chars_ > 400 || (c == '=' && L >= 2 && t.a[L - 2] == '\n')) lead_ = 4;
  } else if (lead_ == 3) {
    if (c == '(') depth_++;
    if (c == ')' && --depth_ == 0) {
      if (nyears_ >= 2 && span_word_ && !birth_word_ && years_[1] > years_[0] &&
          years_[1] - years_[0] <= 120)
        birth_ = years_[0], death_ = years_[1];
      else if (nyears_ == 1 && birth_word_)
        birth_ = years_[0];
      lead_ = 4;
    } else if (++lead_chars_ > 400) {
      lead_ = 4;
    } else {
      static const char* const kSpan[] = {"\xE2\x80\x93", "\xE2\x80\x94", "&&*", "&&^",
                                          "died", "d.", " to "};
      bool sp = c == '-';
      for (const char* w : kSpan) sp = sp || t.ends(w);
      if (sp) span_word_ = true;
      if (t.ends("born") || t.ends("b.")) birth_word_ = true;
    }
  }
  if (t.ends("died")) died_at_ = int64_t(nchars_);
  Buf v;
  if (t.ends("[category:") && !category_done_) {
    category_done_ = true;
    if (birth_ >= 0) {
      Decimal(birth_, &v);
      if (death_ >= 0) {
        v.push(' ');
        Decimal(death_, &v);
      }
      v.push('\n');
    }
  } else if ((t.ends("aged ") && !(L > 5 && IsLower(t.a[L - 6]))) ||
             (t.ends("at age ") && !(L > 7 && IsLower(t.a[L - 8]))) ||
             (t.ends("the age of ") && !(L > 11 && IsLower(t.a[L - 12])))) {
    if (birth_ >= 0) {
      int ref = -1;
      if (last_year_ > birth_ && last_year_ - birth_ <= 120 && last_year_at_ >= para_at_ &&
          nchars_ - last_year_at_ <= 300)
        ref = last_year_;
      else if (death_ >= 0 && int64_t(nchars_) - died_at_ <= 150)
        ref = death_;
      // (a negative age cannot occur: ref > birth in both branches)
      if (ref >= 0) Decimal(ref - birth_, &v);
    }
  } else if (t.ends("date of birth=") || t.ends("date of birth =")) {
    if (birth_ >= 0) Decimal(birth_, &v);
  } else if (t.ends("date of death=") || t.ends("date of death =")) {
    if (death_ >= 0) Decimal(death_, &v);
  }
  if (v.n && allow && out->n == 0) {
    *out = v;
    ++blocks_;
  }
}

// ---------------------------------------------------------------- stream bytes
void Computed::Word(int r, uint64_t spos, bool allow, Buf* out) {
  if (r >= 0 && dict_ && size_t(r) < dict_->size()) {
    const std::string& w = dict_->word(size_t(r));
    for (size_t i = 0; i < w.size(); i++) Char(w[i], spos, allow, out);
  } else {
    Char('?', spos, allow, out);
  }
}

bool Computed::Byte(uint8_t b, bool allow, Buf* out) {
  out->clear();
  const uint64_t spos = raw_n_;
  raw_[size_t(raw_n_ % 256)] = b;
  ++raw_n_;
  // undo the WRT for this byte (SPEC 4 "Decoding"); the text is lower case
  int len;
  if (code_n_ > 0) {
    code_[code_n_++] = b;
    const int r = dict::ParseCode(code_, size_t(code_n_), &len);
    if (r == -2 && code_n_ < 3) return false;
    code_n_ = 0;
    Word(r, spos, allow, out);
    return out->n != 0;
  }
  if (esc_) {
    esc_ = false;
    Char(char(b), spos, allow, out);
    return out->n != 0;
  }
  const uint8_t r = dict::Permute(b);
  if (r == dict::kEscape) {
    esc_ = true;
    return false;
  }
  if (r == dict::kUpperFlag || r == dict::kCapFlag || r == dict::kEndUpper) return false;
  if (b >= 0x80) {
    code_[0] = b;
    code_n_ = 1;
    const int rk = dict::ParseCode(code_, 1, &len);
    if (rk == -2) return false;
    code_n_ = 0;
    Word(rk, spos, allow, out);
    return out->n != 0;
  }
  Char(char(r), spos, allow, out);
  return out->n != 0;
}

}  // namespace tfdriver
