// census_legacy.cpp - the legacy number transform (SPEC 5 "The legacy number transform").
//
// Runs over the raw input before everything else. On census-like pages that the template form
// does not take, numbers that follow from other numbers of the same page become control bytes:
//   0x01 equals the derived value, 0x02 last percentage = 100 minus the others,
//   0x03 r ';' derived value plus r units of the last decimal (densities),
//   0x04 / 0x05 derived value plus / minus one unit of the last decimal.
// Decisions (first principles, see report):
//  * every rewritten page is trial-decoded; a page whose decode differs keeps its bytes;
//  * raw pages that already contain 0x01..0x05 (impossible in valid XML, possible in generic
//    input) or start with "<page>\x07" get the escape byte 0x07 behind "<page>", which the
//    decoder removes; so the transform is lossless on any input and a no-op on inputs without
//    such pages;
//  * shares are summed exactly in integer units of the last decimal (no float summation);
//  * km/mi conversions keep the decimals of the source number instead of a fixed one decimal.
#include "census.h"
#if CENSUS_LEGACY
#include "census_internal.h"
#include "census_legacy_impl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace census {
namespace lg {

using detail::is_digit;

// a number: -?\d+(,\d{3})*(\.\d+)?  Returns end or npos.
size_t read_num(const std::string& s, size_t p) {
  size_t i = p;
  if (i < s.size() && s[i] == '-') ++i;
  size_t d0 = i;
  while (i < s.size() && is_digit((uint8_t)s[i])) ++i;
  if (i == d0) return std::string::npos;
  while (i + 3 < s.size() && s[i] == ',' && is_digit((uint8_t)s[i + 1]) &&
         is_digit((uint8_t)s[i + 2]) && is_digit((uint8_t)s[i + 3]) &&
         !(i + 4 < s.size() && is_digit((uint8_t)s[i + 4])))
    i += 4;
  if (i + 1 < s.size() && s[i] == '.' && is_digit((uint8_t)s[i + 1])) {
    ++i;
    while (i < s.size() && is_digit((uint8_t)s[i])) ++i;
  }
  return i;
}
int decimals_of(const std::string& n) {
  size_t d = n.find('.');
  return d == std::string::npos ? 0 : (int)(n.size() - d - 1);
}
double num_val(const std::string& n) {
  std::string t;
  for (char c : n)
    if (c != ',') t += c;
  return strtod(t.c_str(), nullptr);
}
std::string fmt(double x, int d) {
  if (!std::isfinite(x) || std::fabs(x) > 1e15 || d > 9) return std::string();
  char buf[64];
  snprintf(buf, sizeof buf, "%.*f", d, x);
  std::string s = buf;
  bool neg = s[0] == '-';
  if (neg) {
    bool z = true;
    for (char c : s)
      if (c >= '1' && c <= '9') z = false;
    if (z) { s.erase(0, 1); neg = false; }
  }
  size_t b = neg ? 1 : 0, e = s.find('.');
  if (e == std::string::npos) e = s.size();
  if (e - b >= 4) {
    std::string o = s.substr(0, b);
    size_t nd = e - b;
    for (size_t i = 0; i < nd; ++i) {
      o += s[b + i];
      size_t rem = nd - 1 - i;
      if (rem && rem % 3 == 0) o += ',';
    }
    s = o + s.substr(e);
  }
  return s;
}
// ladder: exact / +1 unit / -1 unit of the last decimal
std::string ladder_val(double x, int d, int code) {
  std::string b = fmt(x, d);
  if (code == 1 || b.empty()) return b;
  double r = num_val(b);
  double u = std::pow(10.0, -d);
  return fmt(code == 4 ? r + u : r - u, d);
}

// A slot: a plain number or a control sequence.
bool read_slot(const std::string& s, size_t p, Slot& o) {
  o = Slot();
  o.b = p;
  if (p >= s.size()) return false;
  uint8_t c = (uint8_t)s[p];
  if (is_ctrl(c)) {
    o.ctrl = c;
    if (c == 3) {
      size_t q = s.find(';', p + 1);
      if (q == std::string::npos || q - p > 8) return false;
      char* end;
      std::string r = s.substr(p + 1, q - p - 1);
      o.resid = strtol(r.c_str(), &end, 10);
      if (r.empty() || *end) return false;
      o.e = q + 1;
    } else {
      o.e = p + 1;
    }
    return true;
  }
  size_t e = read_num(s, p);
  if (e == std::string::npos) return false;
  if (e < s.size() && detail::is_alnum((uint8_t)s[e])) return false;
  o.e = e;
  o.num = s.substr(p, e - p);
  return true;
}
bool at(const std::string& s, size_t p, const char* x) {
  size_t l = strlen(x);
  return p + l <= s.size() && memcmp(s.data() + p, x, l) == 0;
}
// unit spellings: returns length matched or 0
size_t unit_at(const std::string& s, size_t p, bool km, bool linked) {
  const char* u = km ? "km" : "mi";
  static const char* sup[] = {"&amp;sup2;", "\xC2\xB2", "&lt;sup&gt;2&lt;/sup&gt;"};
  if (linked) {
    const char* pre = km ? "[[square kilometer|" : "[[square mile|";
    if (at(s, p, pre)) {
      size_t q = p + strlen(pre);
      size_t l = unit_at(s, q, km, false);
      if (l && at(s, q + l, "]]")) return q + l + 2 - p;
    }
  }
  if (!at(s, p, u)) return 0;
  for (const char* x : sup)
    if (at(s, p + 2, x)) return 2 + strlen(x);
  return 0;
}


// ---------------------------------------------------------------- locators
// Each locator works on text whose target slots may hold control sequences.
Area find_area(const std::string& s) {
  Area a;
  size_t t = s.find("total area of ");
  if (t == std::string::npos) return a;
  if (!read_slot(s, t + 14, a.T) || a.T.ctrl) return a;
  size_t q = s.find(" of it is land", a.T.e);
  if (q == std::string::npos || q - a.T.e > 400) return a;
  size_t k1 = s.rfind(").  ", q), k2 = s.rfind("). ", q);
  size_t k = std::string::npos;
  if (k1 != std::string::npos && k1 >= a.T.e) k = k1 + 4;
  else if (k2 != std::string::npos && k2 >= a.T.e) k = k2 + 3;
  if (k == std::string::npos) return a;
  while (k < q && s[k] == ' ') ++k;
  Slot Lm;
  if (!read_slot(s, k, a.L) || !at(s, a.L.e, " ")) return a;
  size_t u = unit_at(s, a.L.e + 1, true, false);
  if (!u || !at(s, a.L.e + 1 + u, " (")) return a;
  if (!read_slot(s, a.L.e + 3 + u, Lm) || !at(s, Lm.e, " ")) return a;
  size_t u2 = unit_at(s, Lm.e + 1, false, false);
  if (!u2 || Lm.e + 1 + u2 + 1 != q || s[Lm.e + 1 + u2] != ')') return a;
  a.ok = true;
  size_t w = q + 14;
  if (at(s, w, " and ")) {
    Slot Wm;
    if (read_slot(s, w + 5, a.W) && at(s, a.W.e, " ")) {
      size_t u3 = unit_at(s, a.W.e + 1, true, false);
      if (u3 && at(s, a.W.e + 1 + u3, " (") && read_slot(s, a.W.e + 3 + u3, Wm) && at(s, Wm.e, " ")) {
        size_t u4 = unit_at(s, Wm.e + 1, false, false);
        if (u4 && at(s, Wm.e + 1 + u4, ") of it is water")) a.water = true;
      }
    }
  }
  return a;
}

// km/mi pairs: X <unit km> " (" Y " " <unit mi>
// next km/mi pair at or behind p (p advances); false at the end
bool next_pair(const std::string& s, size_t& p, Pair& pr) {
  while ((p = s.find(" (", p)) != std::string::npos) {
    size_t i = p;
    p += 2;
    // the km unit (plain or linked) must end right at i
    static const char* kmu[] = {"km&amp;sup2;", "km\xC2\xB2", "km&lt;sup&gt;2&lt;/sup&gt;",
                                "[[square kilometer|km&amp;sup2;]]", "[[square kilometer|km\xC2\xB2]]",
                                "[[square kilometer|km&lt;sup&gt;2&lt;/sup&gt;]]"};
    size_t ub = std::string::npos;
    for (const char* u : kmu) {
      size_t l = strlen(u);
      if (l <= i && memcmp(s.data() + i - l, u, l) == 0) { ub = i - l; break; }
    }
    if (ub == std::string::npos || ub < 2 || s[ub - 1] != ' ') continue;
    size_t ne = ub - 1, nb = ne;
    while (nb > 0 && (is_digit((uint8_t)s[nb - 1]) || s[nb - 1] == ',' || s[nb - 1] == '.' || s[nb - 1] == '-')) --nb;
    if (nb == ne || read_num(s, nb) != ne) continue;
    if (nb > 0 && (detail::is_alnum((uint8_t)s[nb - 1]) || s[nb - 1] == '/')) continue;
    pr.X = s.substr(nb, ne - nb);
    if (!read_slot(s, i + 2, pr.Y) || !at(s, pr.Y.e, " ")) continue;
    if (!unit_at(s, pr.Y.e + 1, false, true)) continue;
    return true;
  }
  return false;
}

bool find_after(const std::string& s, std::initializer_list<const char*> pre, const char* post,
                Slot& out, size_t from = 0) {
  for (const char* x : pre) {
    size_t p = from;
    while ((p = s.find(x, p)) != std::string::npos) {
      p += strlen(x);
      if (read_slot(s, p, out) && at(s, out.e, post)) return true;
    }
  }
  return false;
}

std::string intro_pop(const std::string& s) {
  Slot a;
  if (find_after(s, {"total population of "}, "", a) && !a.ctrl) return a.num;
  return std::string();
}
bool people_slot(const std::string& s, Slot& o) {
  return find_after(s, {"there are ", "there were "}, " people", o);
}
std::string census_hh(const std::string& s) {
  Slot a;
  if (find_after(s, {"people, "}, " households, and", a) && !a.ctrl) return a.num;
  return std::string();
}
bool hh_slot(const std::string& s, Slot& o) {
  return find_after(s, {"There are ", "There were "}, " households out of which", o);
}
bool density_slots(const std::string& s, Slot& d, Slot& e) {
  for (const char* x : {"population density]] is ", "population density is "}) {
    size_t p = s.find(x);
    if (p == std::string::npos) continue;
    p += strlen(x);
    if (!read_slot(s, p, d) || !at(s, d.e, "/")) continue;
    size_t u = unit_at(s, d.e + 1, true, false);
    if (!u || !at(s, d.e + 1 + u, " (")) continue;
    if (!read_slot(s, d.e + 3 + u, e) || !at(s, e.e, "/") || !unit_at(s, e.e + 1, false, false)) continue;
    return true;
  }
  return false;
}
bool housing_slots(const std::string& s, std::string& hu, Slot& h, Slot& i) {
  static const char* x = " housing units at an average density of ";
  size_t p = s.find(x);
  if (p == std::string::npos) return false;
  size_t nb = p;
  while (nb > 0 && (is_digit((uint8_t)s[nb - 1]) || s[nb - 1] == ',')) --nb;
  if (nb == p || read_num(s, nb) != p) return false;
  hu = s.substr(nb, p - nb);
  p += strlen(x);
  if (!read_slot(s, p, h) || !at(s, h.e, "/")) return false;
  size_t u = unit_at(s, h.e + 1, true, false);
  if (!u || !at(s, h.e + 1 + u, " (")) return false;
  if (!read_slot(s, h.e + 3 + u, i) || !at(s, i.e, "/") || !unit_at(s, i.e + 1, false, false)) return false;
  return true;
}
bool first_pair(const std::string& s, std::string& a, std::string& b) {
  size_t p = 0;
  while ((p = s.find('(', p)) != std::string::npos) {
    ++p;
    size_t e = read_num(s, p);
    if (e == std::string::npos || !at(s, e, ", ")) continue;
    size_t e2 = read_num(s, e + 2);
    if (e2 == std::string::npos || !at(s, e2, ")")) continue;
    a = s.substr(p, e - p);
    b = s.substr(e + 2, e2 - e - 2);
    if (a.find('.') != std::string::npos && b.find('.') != std::string::npos) return true;
  }
  return false;
}
bool map_slots(const std::string& s, Slot& a, Slot& b) {
  size_t p = s.find("{{Mapit-US-cityscale|");
  if (p == std::string::npos) return false;
  p += 21;
  return read_slot(s, p, a) && at(s, a.e, "|") && read_slot(s, a.e + 1, b) && at(s, b.e, "}}");
}
bool dms_slots(const std::string& s, Dms& d) {
  size_t p = s.find("located at ");
  if (p == std::string::npos) return false;
  p += 11;
  const char* sep[3] = {"&amp;deg;", "'", "&quot; "};
  for (int h = 0; h < 2; ++h) {
    for (int k = 0; k < 3; ++k) {
      Slot& x = d.v[h * 3 + k];
      if (!read_slot(s, p, x) || (x.ctrl && x.ctrl != 1) || !at(s, x.e, sep[k])) return false;
      if (!x.ctrl && x.num.find_first_not_of("0123456789") != std::string::npos) return false;
      p = x.e + strlen(sep[k]);
    }
    const char* w1 = h == 0 ? "North" : "East";
    const char* w2 = h == 0 ? "South" : "West";
    if (at(s, p, w1)) p += strlen(w1);
    else if (at(s, p, w2)) p += strlen(w2);
    else return false;
    if (h == 0) {
      if (!at(s, p, ", ")) return false;
      p += 2;
    }
  }
  if (!at(s, p, " (")) return false;
  p += 2;
  size_t e = read_num(s, p);
  if (e == std::string::npos || !at(s, e, ", ")) return false;
  size_t e2 = read_num(s, e + 2);
  if (e2 == std::string::npos || !at(s, e2, ")")) return false;
  d.lat = s.substr(p, e - p);
  d.lon = s.substr(e + 2, e2 - e - 2);
  return true;
}
void dms_of(const std::string& dec, long out[3]) {
  double a = std::fabs(num_val(dec));
  double deg = std::floor(a), fr = a - deg;
  double mn = std::floor(fr * 60);
  double sc = std::min(std::round(fr * 3600 - mn * 60), 59.0);
  out[0] = (long)deg;
  out[1] = (long)mn;
  out[2] = (long)sc;
}
// shares sentence: returns slots of the percentages (last one may be ctrl)
bool share_slots(const std::string& s, const char* start, int dec, Shares& v) {
  v.n = 0;
  size_t p = s.find(start);
  if (p == std::string::npos) return false;
  p += strlen(start);
  size_t end = p;
  while (end < s.size()) {
    if (s[end] == '\n') break;
    if (s[end] == '.' && end + 1 < s.size() && s[end + 1] == ' ' && end + 2 < s.size() &&
        (s[end + 2] == ' ' || (s[end + 2] >= 'A' && s[end + 2] <= 'Z')))
      break;
    ++end;
  }
  for (size_t i = p; i < end; ++i) {
    if (i > p && (detail::is_alnum((uint8_t)s[i - 1]) || s[i - 1] == '.' || s[i - 1] == ',')) continue;
    Slot x;
    if (!read_slot(s, i, x) || !at(s, x.e, "%")) continue;
    if (x.ctrl && x.ctrl != 2 && x.ctrl != 4 && x.ctrl != 5) return false;
    if (!x.ctrl && decimals_of(x.num) != dec) return false;
    if (v.n == Shares::kMax) return false;
    v.v[v.n++] = {x.b, x.e, x.ctrl, x.ctrl ? 0 : units_of(x.num)};
    i = x.e;
  }
  if (v.n < 4) return false;
  for (int k = 0; k + 1 < v.n; ++k)
    if (v.v[k].ctrl) return false;
  const Share& l = v.v[v.n - 1];
  if (l.b < 6 || s.compare(l.b - 6, 6, ", and ") != 0) return false;
  return true;
}
long units_of(const std::string& n) {  // exact integer in units of the last decimal
  long r = 0;
  bool neg = false;
  for (char c : n) {
    if (c == '-') neg = true;
    else if (is_digit((uint8_t)c)) r = r * 10 + (c - '0');
  }
  return neg ? -r : r;
}
std::string units_str(long u, int dec) {
  if (u < 0) return std::string();
  std::string s = std::to_string(u);
  while ((int)s.size() <= dec) s = "0" + s;
  if (dec > 0) s.insert(s.size() - dec, ".");
  return s;
}

// ---------------------------------------------------------------- decoder (one page)
static bool sub_after(int a, int b, const void* ctx) {
  const Sub* v = (const Sub*)ctx;
  return v[a].b > v[b].b;
}
void apply(std::string& s, std::vector<Sub>& subs) {
  // from the back so earlier offsets stay valid (positions are distinct)
  std::vector<int> o = detail::sorted_order((int)subs.size(), sub_after, subs.data());
  for (int i : o) s.replace(subs[i].b, subs[i].e - subs[i].b, subs[i].rep);
  subs.clear();
}
double land_km(const std::string& s) {
  Area a = find_area(s);
  if (!a.ok) return NAN;
  if (!a.L.ctrl) return num_val(a.L.num);
  return num_val(a.T.num);
}
std::string pop_text(const std::string& s) {
  Slot p;
  if (people_slot(s, p) && !p.ctrl) return p.num;
  return std::string();
}

bool decode_page(std::string& s) {
  std::vector<Sub> subs;
  // area sentence
  {
    Area a = find_area(s);
    if (a.ok) {
      if (a.L.ctrl == 1 && !a.water) subs.push_back({a.L.b, a.L.e, a.T.num});
      if (a.water && a.W.ctrl && !a.L.ctrl) {
        if (a.W.ctrl != 1 && a.W.ctrl != 4 && a.W.ctrl != 5) return false;
        int d = decimals_of(a.T.num);
        std::string v = ladder_val(num_val(a.T.num) - num_val(a.L.num), d, a.W.ctrl);
        if (v.empty()) return false;
        subs.push_back({a.W.b, a.W.e, v});
      }
      apply(s, subs);
    }
  }
  // km/mi pairs
  Pair pr;
  for (size_t pp = 0; next_pair(s, pp, pr);) {
    if (!pr.Y.ctrl) continue;
    if (pr.Y.ctrl != 1 && pr.Y.ctrl != 4 && pr.Y.ctrl != 5) return false;
    std::string v = ladder_val(num_val(pr.X) / kK, decimals_of(pr.X), pr.Y.ctrl);
    if (v.empty()) return false;
    subs.push_back({pr.Y.b, pr.Y.e, v});
  }
  apply(s, subs);
  // population
  {
    Slot p;
    if (people_slot(s, p) && p.ctrl) {
      std::string ip = intro_pop(s);
      if (p.ctrl != 1 || ip.empty()) return false;
      subs.push_back({p.b, p.e, ip});
      apply(s, subs);
    }
  }
  // households
  {
    Slot h;
    if (hh_slot(s, h) && h.ctrl) {
      std::string ch = census_hh(s);
      if (h.ctrl != 1 || ch.empty()) return false;
      subs.push_back({h.b, h.e, ch});
      apply(s, subs);
    }
  }
  // densities
  {
    Slot d, e;
    if (density_slots(s, d, e) && (d.ctrl || e.ctrl)) {
      std::string pt = pop_text(s);
      double land = land_km(s);
      if (d.ctrl) {
        if (pt.empty() || !(land > 0)) return false;
        double pred = num_val(pt) / land;
        std::string v;
        if (d.ctrl == 3) v = fmt(num_val(fmt(pred, 1)) + d.resid * 0.1, 1);
        else v = ladder_val(pred, 1, d.ctrl);
        if (v.empty() || d.ctrl == 2) return false;
        subs.push_back({d.b, d.e, v});
        apply(s, subs);
        density_slots(s, d, e);
      }
      if (e.ctrl) {
        if (d.ctrl || (e.ctrl != 1 && e.ctrl != 4 && e.ctrl != 5)) return false;
        std::string v = ladder_val(num_val(d.num) * kK, 1, e.ctrl);
        if (v.empty()) return false;
        subs.push_back({e.b, e.e, v});
        apply(s, subs);
      }
    }
  }
  // housing densities
  {
    std::string hu;
    Slot h, i;
    if (housing_slots(s, hu, h, i) && (h.ctrl || i.ctrl)) {
      Slot d, e;
      std::string pt = pop_text(s);
      bool dens = density_slots(s, d, e) && !d.ctrl && !e.ctrl;
      double popv = pt.empty() ? NAN : num_val(pt);
      if (h.ctrl) {
        std::string v;
        if (h.ctrl == 3) {
          double land = land_km(s);
          if (!(land > 0)) return false;
          v = fmt(num_val(fmt(num_val(hu) / land, 1)) + h.resid * 0.1, 1);
        } else {
          if (!dens || !(popv > 0) || h.ctrl == 2) return false;
          v = ladder_val(num_val(d.num) * num_val(hu) / popv, 1, h.ctrl);
        }
        if (v.empty()) return false;
        subs.push_back({h.b, h.e, v});
        apply(s, subs);
        housing_slots(s, hu, h, i);
      }
      if (i.ctrl) {
        if (!dens || !(popv > 0) || (i.ctrl != 1 && i.ctrl != 4 && i.ctrl != 5)) return false;
        std::string v = ladder_val(num_val(e.num) * num_val(hu) / popv, 1, i.ctrl);
        if (v.empty()) return false;
        subs.push_back({i.b, i.e, v});
        apply(s, subs);
      }
    }
  }
  // map template
  {
    Slot a, b;
    if (map_slots(s, a, b) && (a.ctrl || b.ctrl)) {
      std::string la, lo;
      if (!first_pair(s, la, lo)) return false;
      if (a.ctrl) { if (a.ctrl != 1) return false; subs.push_back({a.b, a.e, la}); }
      if (b.ctrl) { if (b.ctrl != 1) return false; subs.push_back({b.b, b.e, lo}); }
      apply(s, subs);
    }
  }
  // degrees, minutes, seconds
  {
    Dms d;
    if (dms_slots(s, d)) {
      int nc = 0;
      for (auto& x : d.v) nc += x.ctrl ? 1 : 0;
      if (nc) {
        if (nc != 6) return false;
        long a[3], b[3];
        dms_of(d.lat, a);
        dms_of(d.lon, b);
        for (int k = 0; k < 6; ++k) subs.push_back({d.v[k].b, d.v[k].e, std::to_string(k < 3 ? a[k] : b[k - 3])});
        apply(s, subs);
      }
    }
  }
  // last percentages
  for (int w = 0; w < 2; ++w) {
    Shares v;
    int dec = w == 0 ? 2 : 1;
    if (!share_slots(s, w == 0 ? "racial makeup of the " : "population is spread out with ", dec, v)) continue;
    const Share& l = v.v[v.n - 1];
    if (!l.ctrl) continue;
    long sum = 0;
    for (int k = 0; k + 1 < v.n; ++k) sum += v.v[k].units;
    long u = (dec == 2 ? 10000 : 1000) - sum + (l.ctrl == 4 ? 1 : l.ctrl == 5 ? -1 : 0);
    std::string t = units_str(u, dec);
    if (t.empty()) return false;
    subs.push_back({l.b, l.e, t});
    apply(s, subs);
  }
  for (char c : s)
    if (is_ctrl((uint8_t)c)) return false;  // a control byte nobody restored
  return true;
}

bool has_ctrl(const char* p, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (is_ctrl((uint8_t)p[i])) return true;
  return false;
}

}  // namespace lg

using namespace lg;

bool legacy_decode(const std::string& in, std::string& out) {
  out.clear();
  out.reserve(in.size() + (1 << 16));
  auto pages = detail::find_pages(in);
  size_t prev = 0;
  for (auto& sp : pages) {
    out.append(in, prev, sp.b - prev);
    prev = sp.e;
    const char* pg = in.data() + sp.b;
    size_t n = sp.e - sp.b;
    if (n > 6 && pg[6] == '\x07') {
      out.append(pg, 6);
      out.append(pg + 7, n - 7);
      continue;
    }
    if (!has_ctrl(pg, n)) {
      out.append(pg, n);
      continue;
    }
    std::string page(pg, n);
    if (!decode_page(page)) return false;
    out += page;
  }
  out.append(in, prev, std::string::npos);
  return true;
}

bool legacy_decode_file(const std::string& a, const std::string& b) {
  std::string in, out;
  return detail::read_file(a, in) && legacy_decode(in, out) && detail::write_file(b, out);
}

}  // namespace census

#else  // !CENSUS_LEGACY: exact identity transforms, no legacy rule code linked
#include "census_internal.h"
namespace census {
bool legacy_encode(const std::string& in, std::string& out, LegacyStats* st) {
  out = in;
  if (st) *st = LegacyStats();
  return true;
}
bool legacy_decode(const std::string& in, std::string& out) {
  out = in;
  return true;
}
bool legacy_encode_file(const std::string& a, const std::string& b, LegacyStats* st) {
  std::string s;
  if (st) *st = LegacyStats();
  return detail::read_file(a, s) && detail::write_file(b, s);
}
bool legacy_decode_file(const std::string& a, const std::string& b) {
  std::string s;
  return detail::read_file(a, s) && detail::write_file(b, s);
}
}  // namespace census
#endif
