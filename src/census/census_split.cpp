// census_split.cpp - compressor side of the census template form (SPEC 5, Zerlege):
// abstraction of units, skeletons and families, form building, the passes, the chain, stubs
// and records. Compressor-only code: its decisions are transmitted in the census line and the
// pseudo-article, so the decoder never has to reproduce them.
#include "census.h"
#include "census_numcoder.h"
#include "census_tmpl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace census {
namespace detail {


namespace {

inline bool starts(const std::string& s, size_t i, const char* x) {
  size_t l = strlen(x);
  return i + l <= s.size() && memcmp(s.data() + i, x, l) == 0;
}
inline bool starts(const uint8_t* u, size_t n, size_t i, const char* x, size_t l) {
  return i + l <= n && memcmp(u + i, x, l) == 0;
}
inline bool ends_with(const std::string& s, const char* x) {
  size_t l = strlen(x);
  return s.size() >= l && memcmp(s.data() + s.size() - l, x, l) == 0;
}

// ================================================================ abstraction
struct AbsCtx {
  const Tables* T = nullptr;
  int page = -1, kind = 0, state = 0;
  const std::string* name = nullptr;
  std::string title;  // full title
  bool county_page = false;
  int county = -1;
  bool county_used = false;
  const Member* members = nullptr;
  int nmem = 0;
  const StrMap* titles = nullptr;  // County full title -> page
  int mcur = 0;
};
struct Abs {
  std::string key;
  std::vector<std::string> vals, slots;
};

bool usable(const Tables* T, int q) {
  const CountyInfo* ci = T->get(q);
  return ci && ci->usable;
}

int find_member(const AbsCtx& c, const char* s, size_t n) {
  for (int i = c.mcur; i < c.nmem; ++i) {
    const std::string& m = c.members[i].name;
    if (m.size() == n && memcmp(m.data(), s, n) == 0) return (int)i;
  }
  return -1;
}

// StaatLink at u[i] == "[[" (link depth 0). On success appends to A and sets adv.
bool staat_link(const uint8_t* u, size_t n, size_t i, bool list, AbsCtx& c, Abs& A,
                size_t& adv) {
  size_t j = i + 2;
  int bars = 0;
  size_t bar = 0;
  for (;;) {
    if (j + 1 >= n || j + 2 - i > 160) return false;
    uint8_t ch = u[j];
    if (ch == ']') {
      if (u[j + 1] == ']') break;
      return false;
    }
    if (ch == '\n' || ch == '[' || ch == '{' || ch == '}') return false;
    if (ch == '|') {
      if (++bars > 1) return false;
      bar = j;
    }
    ++j;
  }
  std::string target, label;
  bool has_label = bars == 1;
  if (has_label) {
    target.assign((const char*)u + i + 2, bar - i - 2);
    label.assign((const char*)u + bar + 1, j - bar - 1);
  } else {
    target.assign((const char*)u + i + 2, j - i - 2);
  }
  size_t k = std::string::npos;
  for (size_t q = target.size() >= 2 ? target.size() - 1 : 0; q-- > 0;)
    if (target[q] == ',' && target[q + 1] == ' ') { k = q; break; }
  if (k == std::string::npos || k == 0) return false;
  int S = state_index(target.data() + k + 2, target.size() - k - 2);
  if (S < 0) return false;
  std::string X = target.substr(0, k);
  adv = j + 2 - i;
  // neighbour
  if (c.county_page && list) {
    int tp = c.titles->find(target);
    if (tp >= 0 && tp != c.page && usable(c.T, tp) && c.T->get(tp)->state == S) {
      A.key += "[[";
      A.key += (char)PH_NEIGH;
      A.vals.push_back(std::to_string(tp));
      if (has_label) {
        A.key += '|';
        if (label == X) A.key += (char)PH_REP;
        else { A.key += (char)PH_SLOT; A.slots.push_back(label); }
      }
      A.key += "]]";
      return true;
    }
  }
  A.key += "[[";
  std::string R = X;
  if (starts(X, 0, "Category:")) {
    A.key += "Category:";
    R = X.substr(9);
  }
  bool is_name = (R == *c.name && S == c.state);
  std::string T, sfx;
  if (is_name) {
    A.key += (char)PH_NAME;
  } else {
    for (int s = 0; s < 5; ++s)
      if (R.size() > strlen(kCountySuffix[s]) && ends_with(R, kCountySuffix[s])) {
        sfx = kCountySuffix[s];
        break;
      }
    T = R.substr(0, R.size() - sfx.size());
    const CountyInfo* own = c.county >= 0 ? c.T->get(c.county) : nullptr;
    int m;
    if (!sfx.empty() && S == c.state && own && T == own->short_title) {
      A.key += (char)PH_OWN;
      A.key += sfx;
    } else if (c.county_page && list && sfx.empty() && S == c.state &&
               (m = find_member(c, T.data(), T.size())) >= 0) {
      A.key += (char)PH_MEMBER;
      A.vals.push_back("@" + std::to_string(m));
      c.mcur = m + 1;
    } else {
      bool done = false;
      if (!c.county_page && !sfx.empty() && S == c.state && !c.county_used) {
        int tp = c.titles->find(R + ", " + state_name(S));
        if (tp >= 0 && usable(c.T, tp) && c.T->get(tp)->short_title == T) {
          A.key += (char)PH_COUNTY;
          A.key += sfx;
          A.vals.push_back(std::to_string(tp));
          c.county = tp;
          c.county_used = true;
          done = true;
        }
      }
      if (!done) {
        A.key += (char)PH_SLOT;
        A.key += sfx;
        A.slots.push_back(T);
      }
    }
  }
  A.key += ", ";
  if (S == c.state) A.key += (char)PH_STATE;
  else A.key += state_name(S);
  if (has_label) {
    A.key += '|';
    if (is_name && label == *c.name) A.key += (char)PH_NAME;
    else if (!is_name && label == T) A.key += (char)PH_REP;
    else if (!is_name && !sfx.empty() && label == T + sfx) { A.key += (char)PH_REP; A.key += sfx; }
    else { A.key += (char)PH_SLOT; A.slots.push_back(label); }
  }
  A.key += "]]";
  return true;
}

size_t match_number(const uint8_t* u, size_t n, size_t i, bool in_tmpl) {
  size_t j = i;
  if (u[j] == '-') ++j;
  if (j >= n || !is_digit(u[j])) return 0;
  while (j < n && is_digit(u[j])) ++j;
  // groups ",ddd" (exactly three digits, not followed by a fourth)
  while (j + 3 < n && u[j] == ',' && is_digit(u[j + 1]) && is_digit(u[j + 2]) &&
         is_digit(u[j + 3]) && !(j + 4 < n && is_digit(u[j + 4])))
    j += 4;
  bool dec = false;
  if (j + 1 < n && u[j] == '.' && is_digit(u[j + 1])) {
    dec = true;
    ++j;
    while (j < n && is_digit(u[j])) ++j;
  }
  if (j < n && is_alnum(u[j])) return 0;
  if (in_tmpl && !dec) return 0;
  if (!dec && j - i <= 2 && i >= 4 && memcmp(u + i - 4, "&gt;", 4) == 0) return 0;
  return j - i;
}

inline bool word_end(const uint8_t* u, size_t n, size_t j) { return j >= n || !is_alnum(u[j]); }

void abstrahiere(const uint8_t* u, size_t n, AbsCtx& c, Abs& A) {
  A.key.clear();
  A.vals.clear();
  A.slots.clear();
  // list line: starts with '*' (behind the line feeds of merged blank lines)
  size_t lead = 0;
  while (lead < n && u[lead] == '\n') ++lead;
  bool list = lead < n && u[lead] == '*';
  // rule 1: bare member line
  if (list && c.county_page && c.nmem > 0) {
    size_t b = lead + 1;
    if (b < n && u[b] == ' ') ++b;
    size_t e = n;
    if (e > b && u[e - 1] == '\n') --e;
    while (e > b && u[e - 1] == ' ') --e;
    if (e > b) {
      int m = find_member(c, (const char*)u + b, e - b);
      if (m >= 0) {
        A.key.assign((const char*)u, b);
        A.key += (char)PH_MEMBER;
        A.key.append((const char*)u + e, n - e);
        A.vals.push_back("@" + std::to_string(m));
        c.mcur = m + 1;
        return;
      }
    }
  }
  const std::string& title = c.title;
  const std::string& name = *c.name;
  const char* sname = state_name(c.state);
  size_t sl = strlen(sname);
  const char* postal = postal_code(c.state);
  int ld = 0, td = 0;
  size_t i = 0;
  while (i < n) {
    uint8_t ch = u[i];
    if (ch == '[' && i + 1 < n && u[i + 1] == '[') {
      size_t adv;
      if (ld == 0 && staat_link(u, n, i, list, c, A, adv)) { i += adv; continue; }
      A.key += "[[";
      ++ld;
      i += 2;
      continue;
    }
    if (ch == ']' && i + 1 < n && u[i + 1] == ']') { A.key += "]]"; if (ld > 0) --ld; i += 2; continue; }
    if (ch == '{' && i + 1 < n && u[i + 1] == '{') { A.key += "{{"; ++td; i += 2; continue; }
    if (ch == '}' && i + 1 < n && u[i + 1] == '}') { A.key += "}}"; if (td > 0) --td; i += 2; continue; }
    bool boundary = i == 0 || !is_alnum(u[i - 1]);
    if (boundary) {
      // rule 4
      if (title.size() >= 2 && starts(u, n, i, title.data(), title.size()) && word_end(u, n, i + title.size())) {
        A.key += (char)PH_TITLE; i += title.size(); continue;
      }
      if (name.size() >= 2 && starts(u, n, i, name.data(), name.size()) && word_end(u, n, i + name.size())) {
        A.key += (char)PH_NAME; i += name.size(); continue;
      }
      if (starts(u, n, i, sname, sl) && word_end(u, n, i + sl)) {
        A.key += (char)PH_STATE; i += sl; continue;
      }
      if (starts(u, n, i, postal, 2) && (word_end(u, n, i + 2) || starts(u, n, i + 2, "Map", 3))) {
        A.key += (char)PH_POSTAL; i += 2; continue;
      }
      // rule 5
      if (list && ld == 0) {
        bool hit = false;
        for (int d = 0; d < 8 && !hit; ++d) {
          const char* w = kDirections[d];
          size_t l = strlen(w);
          if (i + l > n || !word_end(u, n, i + l)) continue;
          if (memcmp(u + i, w, l) == 0) {
            A.key += (char)PH_DIR; A.vals.push_back(w); i += l; hit = true;
          } else if (u[i] == w[0] - 32 && memcmp(u + i + 1, w + 1, l - 1) == 0) {
            A.key += (char)PH_DIRC; A.vals.push_back(w); i += l; hit = true;
          }
        }
        if (hit) continue;
      }
      // rule 6
      if (ld == 0 && (ch == '-' || is_digit(ch)) && !(i > 0 && (u[i - 1] == '.' || u[i - 1] == '#'))) {
        size_t l = match_number(u, n, i, td > 0);
        if (l) {
          A.key += (char)PH_NUM;
          A.vals.emplace_back((const char*)u + i, l);
          i += l;
          continue;
        }
      }
    }
    A.key += (char)ch;
    ++i;
  }
}

bool abstr_geprueft(const uint8_t* u, size_t n, AbsCtx& c, Abs& A) {
  int mcur0 = c.mcur;
  abstrahiere(u, n, c, A);
  bool ok = true;
  for (auto& s : A.slots)
    for (uint8_t ch : s)
      if (ch < 0x09) ok = false;
  if (ok) {
    ExpCtx e;
    e.name = c.name;
    e.state = c.state;
    e.county = c.county;
    e.T = c.T;
    e.members = c.members;
    e.nmembers = c.nmem;
    e.mcur = mcur0;
    std::string out;
    size_t vi = 0, si = 0;
    ok = expandiere(A.key, A.vals, vi, A.slots, si, e, out) && vi == A.vals.size() &&
         si == A.slots.size() && out.size() == n && memcmp(out.data(), u, n) == 0;
  }
  if (!ok) c.mcur = mcur0;
  return ok;
}

// ================================================================ skeleton
void replace_all(std::string& s, const char* a, const char* b) {
  size_t la = strlen(a), lb = strlen(b);
  size_t p = 0;
  while ((p = s.find(a, p, la)) != std::string::npos) {
    s.replace(p, la, b, lb);
    p += lb;
  }
}

std::string skelett(const std::string& k) {
  std::string a;
  a.reserve(k.size());
  size_t i = 0;
  while (i < k.size()) {
    if (starts(k, i, "{{GR|")) {
      size_t e = k.find("}}", i);
      if (e != std::string::npos) { i = e + 2; continue; }
    }
    if (starts(k, i, "[[Geographic references")) {
      size_t e = k.find("]]", i);
      if (e != std::string::npos) { i = e + 2; continue; }
    }
    if (starts(k, i, "[[")) {
      size_t e = k.find("]]", i + 2);
      if (e != std::string::npos) {
        std::string inner = k.substr(i + 2, e - i - 2);
        size_t bar = inner.find('|');
        if (inner.find("[[") == std::string::npos && bar != std::string::npos) {
          bool keep = starts(inner, 0, "Category:") || starts(inner, 0, "Image:") ||
                      inner.find((char)PH_MEMBER) != std::string::npos ||
                      inner.find((char)PH_NEIGH) != std::string::npos;
          if (!keep) {
            a += "[[";
            a.append(inner, bar + 1, std::string::npos);
            a += "]]";
            i = e + 2;
            continue;
          }
        }
      }
    }
    a += k[i++];
  }
  replace_all(a, " were ", " are ");
  replace_all(a, " was ", " is ");
  replace_all(a, " had ", " has ");
  replace_all(a, " have ", " has ");
  for (const char* u : {"km", "mi"}) {
    std::string t2 = std::string(u) + "2";
    replace_all(a, (std::string(u) + "&amp;sup2;").c_str(), t2.c_str());
    replace_all(a, (std::string(u) + "\xC2\xB2").c_str(), t2.c_str());
    replace_all(a, (std::string(u) + "&lt;sup&gt;2&lt;/sup&gt;").c_str(), t2.c_str());
  }
  std::string b;
  b.reserve(a.size());
  for (char ch : a) {
    if (ch == ' ' && !b.empty() && b.back() == ' ') continue;
    b += ch;
  }
  while (!b.empty() && (b.back() == ' ' || b.back() == '\t' || b.back() == '\n')) b.pop_back();
  // leading blank lines (merged blank units) do not change the family
  size_t lead = 0;
  while (lead < b.size() && b[lead] == '\n') ++lead;
  return b.substr(lead);
}

bool automatisch(const std::string& sk) {
  // Measured: also making placeholder-free recurring sentences automatic loses 8 KB (zstd)
  // against the SPEC rule, so they stay text.
  if (sk.size() >= 4 && sk[0] == '[' && sk[1] == '[') {
    size_t j = 2;
    while (j < sk.size() && sk[j] >= 'a' && sk[j] <= 'z') ++j;
    if (j > 2 && j <= 6 && j < sk.size() && sk[j] == ':') return false;
  }
  for (uint8_t b : sk)
    if (b == 1 || b == 2 || b == 4 || b == 5 || b == 6 || b == 8 || (b >= 14 && b <= 18)) return true;
  for (size_t i = 0; i < sk.size(); ++i)
    if (sk[i] == PH_REP)
      for (int s = 0; s < 5; ++s)
        if (starts(sk, i + 1, kCountySuffix[s])) return true;
  if (starts(sk, 0, "=="))
    for (const char* w : {"Geography", "Demographics", "External links", "Adjacent", "Cities",
                          "Towns", "Villages", "Townships", "Communities", "Boroughs"})
      if (sk.find(w) != std::string::npos) return true;
  return false;
}

// ================================================================ field labels (Etiketten)
void etiketten(const std::string& t, std::vector<int>& lab, std::vector<int>& yr) {
  std::vector<size_t> sp;
  for (size_t i = 0; i < t.size(); ++i)
    if (is_value_ph((uint8_t)t[i])) sp.push_back(i);
  lab.assign(sp.size(), F_X);
  yr.assign(sp.size(), 0);
  std::vector<int> num;
  for (size_t s = 0; s < sp.size(); ++s) {
    uint8_t b = (uint8_t)t[sp[s]];
    if (b == PH_COUNTY) lab[s] = F_KREIS;
    else if (b == PH_MEMBER) lab[s] = F_GLIED;
    else if (b == PH_NEIGH) lab[s] = F_NACHBAR;
    else if (b == PH_NUM) num.push_back((int)s);
  }
  auto bnd = [&](size_t q) {
    uint8_t b = (uint8_t)t[q];
    return b == PH_NUM || b == PH_DIR || b == PH_DIRC;
  };
  auto behind = [&](int s, size_t lim) {
    size_t b = sp[s] + 1, e = std::min(t.size(), b + lim);
    for (size_t q = b; q < e; ++q)
      if (bnd(q)) { e = q; break; }
    return t.substr(b, e - b);
  };
  auto front = [&](int s) {
    size_t e = sp[s], b = e >= 60 ? e - 60 : 0;
    for (size_t q = e; q > b; --q)
      if (bnd(q - 1)) { b = q; break; }
    return t.substr(b, e - b);
  };
  auto has = [&](const char* x) { return t.find(x) != std::string::npos; };
  auto beh = [&](int s, std::initializer_list<const char*> xs) {
    std::string b = behind(s, 40);
    for (const char* x : xs)
      if (starts(b, 0, x)) return true;
    return false;
  };
  auto fr_ends = [&](int s, std::initializer_list<const char*> xs) {
    std::string f = front(s);
    for (const char* x : xs)
      if (ends_with(f, x)) return true;
    return false;
  };
  auto pct = [&](int s) { return sp[s] + 1 < t.size() && t[sp[s] + 1] == '%'; };
  // The sentence rules in order (first rule whose literals all occur applies). Modes:
  // L_BEH / L_FRONT: per number slot the first (label, literal) entry that starts the text
  // behind the slot / ends the text in front of it; L_ORD: labels in slot order (flag 1: only
  // percent slots, 2: only slots behind "$"); the others are special.
  enum { L_BEH, L_FRONT, L_ORD, L_RACE, L_MED, L_MALES, L_LAND, L_LOC, L_MAP, L_POPI };
  struct LRule {
    const char* has1;
    const char* has2;
    const char* has3;
    uint8_t mode;
    const char* spec;  // L_BEH/L_FRONT: label byte, literal, 0, ...; L_ORD: flag (1 percent
                       // slots, 2 dollar slots, 3 all), labels
  };
  static const LRule kRules[] = {
      {" people, ", " households, and ", " families residing", L_BEH, "\x02 people\0\x18 households\0\x1a families\0"},
      {"housing units", nullptr, nullptr, L_BEH, "\x1b housing\0\x1c/km\0\x1c persons/km\0\x1d/mi\0\x1d persons/mi\0"},
      {"population density", nullptr, nullptr, L_BEH,
       "\x16/km\0\x16 persons/km\0\x16 inhabitants per km\0\x17/mi\0\x17 persons/mi\0"},
      {"racial makeup", nullptr, nullptr, L_RACE, nullptr},
      {"of any race", nullptr, nullptr, L_ORD, "\x01\x25"},
      {"households out of which", nullptr, nullptr, L_BEH,
       "\x19 households\0\x26% have children\0\x26% had children\0\x27% are [[Marr\0"
       "\x27% were [[Marr\0\x27% are married\0\x27% were married\0\x28% have a \0"
       "\x28% had a \0\x29% are non-\0\x29% were non-\0"},
      {"made up of individuals", nullptr, nullptr, L_BEH,
       "\x2a% of all households\0\x2b% have someone\0\x2b% had someone\0"},
      {"household size", nullptr, nullptr, L_FRONT,
       "\x2chousehold size is \0\x2chousehold size was \0\x2d" "family size is \0"
       "\x2d" "family size was \0"},
      {"spread out with", nullptr, nullptr, L_ORD, "\x01\x2e\x2f\x30\x31\x32"},
      {"median age", nullptr, nullptr, L_MED, nullptr},
      {"For every", "females", nullptr, L_MALES, nullptr},
      {"median income for a household", nullptr, nullptr, L_ORD, "\x02\x37\x38"},
      {"median income of $", "for females", nullptr, L_ORD, "\x02\x39\x3a"},
      {"per capita income", nullptr, nullptr, L_ORD, "\x02\x36"},
      {"of families", "poverty line", nullptr, L_ORD, "\x01\x3b\x3c"},
      {"Out of the total population", nullptr, nullptr, L_ORD, "\x01\x3d\x3e"},
      {"of it is land", nullptr, nullptr, L_LAND, nullptr},
      {"total area of", nullptr, nullptr, L_ORD, "\x03\x0e\x0f"},
      {"The total area is", "% water", nullptr, L_ORD, "\x01\x14"},
      {"is located at", nullptr, nullptr, L_LOC, nullptr},
      {nullptr, nullptr, nullptr, L_MAP, nullptr},
      {nullptr, nullptr, nullptr, L_POPI, nullptr},
  };
  static_assert(F_POP == 2 && F_HH == 0x18 && F_FAM == 0x1a && F_HU == 0x1b && F_HUD_KM == 0x1c &&
                    F_HUD_MI == 0x1d && F_DENS_KM == 0x16 && F_DENS_MI == 0x17 && F_HISP == 0x25 &&
                    F_HH2 == 0x19 && F_HH_KID == 0x26 && F_HH_MAR == 0x27 && F_HH_FEM == 0x28 &&
                    F_HH_NF == 0x29 && F_HH_IND == 0x2a && F_HH_65 == 0x2b && F_HHS == 0x2c &&
                    F_FS == 0x2d && F_A0 == 0x2e && F_A4 == 0x32 && F_INC_HH == 0x37 &&
                    F_INC_FAM == 0x38 && F_INC_M == 0x39 && F_INC_F == 0x3a && F_INC_PC == 0x36 &&
                    F_POV == 0x3b && F_POV_FAM == 0x3c && F_POV_U18 == 0x3d && F_POV_65 == 0x3e &&
                    F_TOT_KM == 0x0e && F_TOT_MI == 0x0f && F_WAT_PCT == 0x14,
                "label bytes of the rule table");
  for (const LRule& R : kRules) {
    if ((R.has1 && !has(R.has1)) || (R.has2 && !has(R.has2)) || (R.has3 && !has(R.has3))) continue;
    // conditions beyond the literals
    if (R.mode == L_POPI && !(has("total population of") || has("the population is") ||
                              has("the population was")))
      continue;
    if (R.mode == L_MAP && !((has("Mapit-US-cityscale") || has("Geolinks-US-cityscale")) && num.size() == 2))
      continue;
    if (R.mode == L_LOC && num.size() != 8) continue;
    switch (R.mode) {
      case L_BEH:
      case L_FRONT:
        for (int sl : num) {
          std::string ctx = R.mode == L_BEH ? behind(sl, 40) : front(sl);
          for (const char* e = R.spec; *e; e += strlen(e + 1) + 2) {
            const char* lit = e + 1;
            if (R.mode == L_BEH ? starts(ctx, 0, lit) : ends_with(ctx, lit)) {
              lab[sl] = (uint8_t)*e;
              break;
            }
          }
        }
        break;
      case L_ORD: {
        int flag = R.spec[0];
        const char* l = R.spec + 1;
        for (int sl : num) {
          if (!*l) break;
          if ((flag & 1) && !(flag & 2) && !pct(sl)) continue;
          if ((flag & 2) && !(flag & 1) && !fr_ends(sl, {"$"})) continue;
          lab[sl] = (uint8_t)*l++;
        }
        break;
      }
      case L_RACE: {
        // Decision: the 70-byte window also stops at the next slot (else the following
        // share's race word would be found first).
        static const std::pair<const char*, int> kw[] = {
            {"two or more", F_R6}, {"other races", F_R5}, {"Pacific Islander", F_R4},
            {"Asian", F_R3}, {"Native American", F_R2}, {"African American", F_R1},
            {"Black", F_R1}, {"White", F_R0}};
        for (int sl : num) {
          if (!pct(sl)) continue;
          std::string b = behind(sl, 70);
          for (auto& k : kw)
            if (b.find(k.first) != std::string::npos) { lab[sl] = k.second; break; }
        }
        break;
      }
      case L_MED:
        for (int sl : num)
          if (beh(sl, {" years"})) { lab[sl] = F_MED; break; }
        break;
      case L_MALES: {
        int f = (has("age 18") || has("females age")) ? F_M18 : F_M100;
        for (int sl : num)
          if (beh(sl, {" males"})) lab[sl] = f;
        break;
      }
      case L_LAND: {
        std::vector<int> rest;
        for (int sl : num) {
          if (beh(sl, {"% is water"})) lab[sl] = F_WAT_PCT2;
          else rest.push_back(sl);
        }
        static const int fs[] = {F_LAND_KM, F_LAND_MI, F_WAT_KM, F_WAT_MI};
        for (size_t q = 0; q < rest.size() && q < 4; ++q) lab[rest[q]] = fs[q];
        break;
      }
      case L_LOC: {
        static const int fs[] = {F_LAT_D, F_LAT_M, F_LAT_S, F_LON_D, F_LON_M, F_LON_S, F_LAT, F_LON};
        for (int q = 0; q < 8; ++q) lab[num[q]] = fs[q];
        break;
      }
      case L_MAP:
        lab[num[0]] = F_MLAT;
        lab[num[1]] = F_MLON;
        break;
      case L_POPI:
        if (!num.empty()) lab[num[0]] = F_POP_I;
        break;
    }
    return;
  }
  // no sentence rule: population table rows by the nearest "[[dddd]]" in front of the slot
  for (int sl : num) {
    size_t e = sp[sl];
    for (size_t q = e; q >= 8; --q) {
      if (t[q - 1] == ']' && t[q - 2] == ']' && t[q - 7] == '[' && t[q - 8] == '[') {
        bool dg = true;
        int y = 0;
        for (size_t z = q - 6; z < q - 2; ++z) {
          if (!is_digit((uint8_t)t[z])) dg = false;
          else y = y * 10 + (t[z] - '0');
        }
        if (dg && y != 0) { lab[sl] = F_PV; yr[sl] = y; }
        break;
      }
    }
  }
}

// ================================================================ compressor statistics
struct VarStat {
  std::string key;
  int pages = 0, units = 0, last_page = -1;
  std::vector<std::string> first;
  std::vector<int> same;
  int fam = -1;
  int number = -1;  // variant number within its family (assigned) or -1
  std::vector<char> folded;
  std::string text;
  std::vector<int> labels, years;
};
struct FamStat {
  std::string skel;
  int pages = 0, units = 0, last_page = -1;
  double place_sum = 0;
  bool autom = false;
  std::vector<int> vars;       // var ids in number order
  std::vector<int> positions;  // ascending position numbers
  int orig_pos = -1;           // the original (non-duplicate) position
};
struct PosDef {
  int fam;
  bool dup;
  double mean;
  int leftout = 0;
  double mid_sum = 0;
};
struct KindStat {
  StrMap var_idx;
  std::vector<VarStat> vars;
  StrMap fam_idx;
  std::vector<FamStat> fams;
  std::vector<PosDef> pos;
  int pages = 0;
};

struct PageW {
  int idx;
  size_t b, e;
  PageSplit ps;
  int kind;
  std::string title;
  std::vector<uint32_t> ends;
};

struct UnitRes {
  uint32_t b, e;
  bool verified = false;
  Abs a;
  int var = -1;
};

class Splitter {
 public:
  Splitter(const std::string& in, const TemplateOptions& opt, TemplateStats& st)
      : in_(in), opt_(opt), st_(st) {}
  bool run(std::string& stubs, std::string& line, std::string& pseudo);

 private:
  const std::string& in_;
  const TemplateOptions& opt_;
  TemplateStats& st_;
  std::vector<PageSpan> spans_;
  std::vector<PageW> cp_;  // census pages (predicate takes), page order
  Tables T_;
  KindStat ks_[8];
  FormsDef F_;
  StrMap titles_;  // County full title -> page

  void log(const char*) {}
  void setup_ctx(const PageW& pw, AbsCtx& c, const std::vector<Member>* members) {
    setup_ctx(pw, c, members ? members->data() : nullptr, members ? (int)members->size() : 0);
  }
  void setup_ctx(const PageW& pw, AbsCtx& c, const Member* members, int nmem) {
    c = AbsCtx();
    c.T = &T_;
    c.page = pw.idx;
    c.kind = pw.kind;
    c.state = pw.ps.state;
    c.name = &pw.ps.name;
    c.title = pw.title;
    c.county_page = pw.kind == 0;
    c.members = members;
    c.nmem = nmem;
    c.titles = &titles_;
  }
  void abstract_units(const PageW& pw, AbsCtx& c, std::vector<UnitRes>& us) {
    us.clear();
    const uint8_t* body = (const uint8_t*)in_.data() + pw.b + pw.ps.body_b;
    uint32_t prev = 0;
    for (uint32_t e : pw.ends) {
      UnitRes r;
      r.b = prev;
      r.e = e;
      if (e - prev >= (uint32_t)kMinLaenge) r.verified = abstr_geprueft(body + prev, e - prev, c, r.a);
      us.push_back(std::move(r));
      prev = e;
    }
  }
  bool is_candidate(const KindStat& ks, UnitRes& u) {
    if (!u.verified) return false;
    int vi = ks.var_idx.find(u.a.key);
    if (vi < 0) return false;
    const VarStat& v = ks.vars[vi];
    if (v.number < 0) return false;
    if (ks.fams[v.fam].positions.empty()) return false;
    for (size_t s = 0; s < v.folded.size(); ++s)
      if (v.folded[s] && u.a.vals[s] != v.first[s]) return false;
    u.var = vi;
    return true;
  }
  void chain(const KindStat& ks, std::vector<UnitRes>& us, std::vector<int>& cand,
             std::vector<std::pair<int, int>>& chosen);
  void pass1();
  void baue_formen();
  void pass4();
  void baue_doppel(int k);
  void sort_positions(int k);
  void build_forms_def();
  void pass3(std::vector<int>& countyl);
  bool make_page(const PageW& pw, const Member* members, int nmem, Record& rec,
                 std::string& stub, int& county_out);
};

void Splitter::chain(const KindStat& ks, std::vector<UnitRes>& us, std::vector<int>& cand,
                     std::vector<std::pair<int, int>>& chosen) {
  cand.clear();
  for (size_t i = 0; i < us.size(); ++i)
    if (is_candidate(ks, us[i])) cand.push_back((int)i);
  struct Node { int c, pos, prev; };
  std::vector<Node> nodes;
  std::vector<int> tp, tn;
  for (int ci = 0; ci < (int)cand.size(); ++ci) {
    const VarStat& v = ks.vars[us[cand[ci]].var];
    const auto& ps = ks.fams[v.fam].positions;
    for (size_t q = ps.size(); q-- > 0;) {  // descending
      int x = ps[q];
      int j = (int)(std::upper_bound(tp.begin(), tp.end(), x) - tp.begin());
      int prev = j > 0 ? tn[j - 1] : -1;
      nodes.push_back({ci, x, prev});
      if (j == (int)tp.size()) { tp.push_back(x); tn.push_back((int)nodes.size() - 1); }
      else { tp[j] = x; tn[j] = (int)nodes.size() - 1; }
    }
  }
  chosen.clear();
  if (tn.empty()) return;
  for (int k = tn.back(); k >= 0; k = nodes[k].prev) chosen.push_back({cand[nodes[k].c], nodes[k].pos});
  std::reverse(chosen.begin(), chosen.end());
}

void Splitter::pass1() {
  std::vector<UnitRes> us;
  AbsCtx c;
  // places first (noting members), then County pages with the noted member lists
  std::vector<Member> mm;
  std::vector<int> mc;
  for (int round = 0; round < 2; ++round) {
    if (round == 1) T_.set_members(mm, mc);  // the noted member lists (sorted)
    for (auto& pw : cp_) {
      if ((pw.kind == 0) != (round == 1)) continue;
      int nm = 0;
      const Member* mem = pw.kind == 0 ? T_.members_of(pw.idx, nm) : nullptr;
      setup_ctx(pw, c, mem, nm);
      abstract_units(pw, c, us);
      if (pw.kind != 0 && c.county >= 0) {
        mm.push_back({pw.ps.short_title, pw.idx});
        mc.push_back(c.county);
      }
      KindStat& ks = ks_[pw.kind];
      ks.pages++;
      double nu = (double)us.size();
      for (size_t i = 0; i < us.size(); ++i) {
        UnitRes& u = us[i];
        if (!u.verified) continue;
        int vix = ks.var_idx.insert(u.a.key, (int)ks.vars.size());
        if (vix == (int)ks.vars.size()) {
          VarStat v;
          v.key = u.a.key;
          v.first = u.a.vals;
          v.same.assign(u.a.vals.size(), 0);
          std::string sk = skelett(u.a.key);
          int fix = ks.fam_idx.insert(sk, (int)ks.fams.size());
          if (fix == (int)ks.fams.size()) {
            FamStat f;
            f.skel = sk;
            f.autom = automatisch(sk);
            ks.fams.push_back(f);
          }
          v.fam = fix;
          ks.vars.push_back(std::move(v));
        }
        VarStat& v = ks.vars[vix];
        v.units++;
        if (v.last_page != pw.idx) { v.pages++; v.last_page = pw.idx; }
        for (size_t s = 0; s < v.same.size(); ++s)
          if (u.a.vals[s] == v.first[s]) v.same[s]++;
        FamStat& f = ks.fams[v.fam];
        f.units++;
        f.place_sum += (double)i / nu;
        if (f.last_page != pw.idx) { f.pages++; f.last_page = pw.idx; }
      }
    }
  }
}

static bool pos_less(int a, int b, const void* ctx) {
  const KindStat& ks = *(const KindStat*)ctx;
  const PosDef &x = ks.pos[a], &y = ks.pos[b];
  if (x.mean != y.mean) return x.mean < y.mean;
  const std::string &sa = ks.fams[x.fam].skel, &sb = ks.fams[y.fam].skel;
  if (sa != sb) return sa < sb;
  return a < b;
}
static const KindStat* g_var_ks;  // context of var_less (single-threaded compressor)
static bool var_less(int a, int b, const void* ctx) {
  const std::vector<int>& vs = *(const std::vector<int>*)ctx;
  const VarStat &x = g_var_ks->vars[vs[a]], &y = g_var_ks->vars[vs[b]];
  if (x.pages != y.pages) return x.pages > y.pages;
  return x.key < y.key;
}

void Splitter::sort_positions(int k) {
  KindStat& ks = ks_[k];
  std::vector<int> idx(ks.pos.size());
  for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)i;
  idx = sorted_order((int)ks.pos.size(), pos_less, &ks);

  std::vector<PosDef> np;
  std::vector<int> remap(idx.size());
  for (size_t i = 0; i < idx.size(); ++i) {
    remap[idx[i]] = (int)i;
    np.push_back(ks.pos[idx[i]]);
  }
  for (auto& f : ks.fams) {
    f.positions.clear();
    if (f.orig_pos >= 0) f.orig_pos = remap[f.orig_pos];
  }
  ks.pos = np;
  for (size_t i = 0; i < ks.pos.size(); ++i) {
    ks.pos[i].leftout = 0;
    ks.pos[i].mid_sum = 0;
    ks.fams[ks.pos[i].fam].positions.push_back((int)i);
  }
}

void Splitter::baue_formen() {
  for (int k = 0; k < 8; ++k) {
    KindStat& ks = ks_[k];
    int thr = std::max(4, (ks.pages * 2 + 99) / 100);
    for (size_t f = 0; f < ks.fams.size(); ++f) {
      FamStat& fs = ks.fams[f];
      if (fs.pages >= thr && fs.autom && fs.units > 0) {
        PosDef p;
        p.fam = (int)f;
        p.dup = false;
        p.mean = fs.place_sum / fs.units;
        fs.orig_pos = (int)ks.pos.size();
        ks.pos.push_back(p);
      }
    }
    if (ks.pos.size() > 3000) ks.pos.resize(3000);  // gap-predictor key range; never reached
    sort_positions(k);
    std::vector<int> vs;
    for (size_t v = 0; v < ks.vars.size(); ++v)
      if (ks.vars[v].pages >= kMinVar && ks.vars[v].first.size() <= 99) vs.push_back((int)v);
    g_var_ks = &ks;
    {
      std::vector<int> o = sorted_order((int)vs.size(), var_less, &vs);
      std::vector<int> nv;
      for (int i : o) nv.push_back(vs[i]);
      vs.swap(nv);
    }

    for (int v : vs) {
      VarStat& vr = ks.vars[v];
      FamStat& fs = ks.fams[vr.fam];
      if (fs.positions.empty() || (int)fs.vars.size() >= kMaxVar) continue;
      vr.number = (int)fs.vars.size();
      fs.vars.push_back(v);
      // folding
      vr.folded.assign(vr.first.size(), 0);
      size_t si = 0;
      vr.text.clear();
      for (uint8_t b : vr.key) {
        if (is_value_ph(b)) {
          bool fold = b != PH_COUNTY && b != PH_MEMBER && b != PH_NEIGH &&
                      vr.same[si] >= 4 && (long)vr.same[si] * 100 >= (long)vr.units * 99;
          if (fold) {
            vr.folded[si] = 1;
            std::string c = vr.first[si];
            if (b == PH_DIRC && !c.empty()) c[0] = (char)(c[0] - 32);
            vr.text += c;
          } else {
            vr.text += (char)b;
          }
          ++si;
        } else {
          vr.text += (char)b;
        }
      }
      etiketten(vr.text, vr.labels, vr.years);
    }
    // families that got no variant cannot be positions
    std::vector<PosDef> keep;
    for (auto& p : ks.pos)
      if (!ks.fams[p.fam].vars.empty()) keep.push_back(p);
    for (auto& f : ks.fams) f.orig_pos = -1;
    ks.pos = keep;
    for (size_t i = 0; i < ks.pos.size(); ++i) ks.fams[ks.pos[i].fam].orig_pos = (int)i;
    sort_positions(k);
  }
}

void Splitter::baue_doppel(int k) {
  KindStat& ks = ks_[k];
  int thr = std::max(20, ks.pages / 100);
  size_t n0 = ks.pos.size();
  for (size_t i = 0; i < n0; ++i) {
    PosDef& p = ks.pos[i];
    if (p.dup || p.leftout < thr) continue;
    PosDef d;
    d.fam = p.fam;
    d.dup = true;
    d.mean = p.mid_sum / p.leftout;
    ks.pos.push_back(d);
  }
  sort_positions(k);
}

void Splitter::pass4() {
  std::vector<UnitRes> us;
  std::vector<int> cand;
  std::vector<std::pair<int, int>> chosen;
  AbsCtx c;
  for (int round = 0; round < 3; ++round) {
    for (auto& pw : cp_) {
      int nm = 0;
      const Member* mem = pw.kind == 0 ? T_.members_of(pw.idx, nm) : nullptr;
      setup_ctx(pw, c, mem, nm);
      KindStat& ks = ks_[pw.kind];
      abstract_units(pw, c, us);
      chain(ks, us, cand, chosen);
      size_t ci = 0;
      for (int u : cand) {
        while (ci < chosen.size() && chosen[ci].first < u) ++ci;
        if (ci < chosen.size() && chosen[ci].first == u) continue;
        double L = ci > 0 ? ks.pos[chosen[ci - 1].second].mean : 0.0;
        double R = ci < chosen.size() ? ks.pos[chosen[ci].second].mean : 1.0;
        const VarStat& v = ks.vars[us[u].var];
        int op = ks.fams[v.fam].orig_pos;
        if (op < 0) continue;
        ks.pos[op].leftout++;
        ks.pos[op].mid_sum += (L + R) / 2;
      }
    }
    for (int k = 0; k < 8; ++k) baue_doppel(k);
  }
}

void Splitter::build_forms_def() {
  for (int k = 0; k < 8; ++k) {
    KindStat& ks = ks_[k];
    F_.kind[k] = KindFormDef();
    for (auto& p : ks.pos) {
      std::vector<VariantDef> vd;
      for (int v : ks.fams[p.fam].vars) {
        VariantDef d;
        d.text = ks.vars[v].text;
        d.labels = ks.vars[v].labels;
        d.years = ks.vars[v].years;
        d.ntext = (int)std::count(d.text.begin(), d.text.end(), (char)PH_SLOT);
        vd.push_back(d);
      }
      F_.kind[k].add_position((int)vd.size());
      for (size_t q = 0; q < vd.size(); ++q) F_.kind[k].at(F_.kind[k].npos() - 1, (int)q) = vd[q];
    }
  }
}

void Splitter::pass3(std::vector<int>& countyl) {
  std::vector<UnitRes> us;
  std::vector<int> cand;
  std::vector<std::pair<int, int>> chosen;
  AbsCtx c;
  countyl.clear();
  for (auto& pw : cp_) {
    if (pw.kind != 0) continue;
    setup_ctx(pw, c, nullptr);
    abstract_units(pw, c, us);
    chain(ks_[0], us, cand, chosen);
    if (!chosen.empty()) countyl.push_back(pw.idx);
  }
}

// Builds stub and record of one page (pass 2). Returns false if the page keeps its bytes.
bool Splitter::make_page(const PageW& pw, const Member* members, int nmem, Record& rec,
                         std::string& stub, int& county_out) {
  std::vector<UnitRes> us;
  std::vector<int> cand;
  std::vector<std::pair<int, int>> chosen;
  AbsCtx c;
  setup_ctx(pw, c, members, nmem);
  int form_kind = pw.kind;
  abstract_units(pw, c, us);
  chain(ks_[form_kind], us, cand, chosen);
  county_out = c.county;
  if (chosen.empty()) {
    // A rare settlement kind may have no learned form. Its demographic
    // sentences can still use the city form present in the same stream.
    if (pw.kind == 0 || pw.kind == 1) return false;
    form_kind = 1;
    chain(ks_[form_kind], us, cand, chosen);
    if (chosen.size() < 3) return false;
  }
  const KindStat& ks = ks_[form_kind];
  const char* pg = in_.data() + pw.b;
  size_t n = pw.e - pw.b;
  const char* body = pg + pw.ps.body_b;
  rec = Record();
  rec.page = pw.idx;
  rec.kind = form_kind;
  rec.state = pw.ps.state;
  rec.tw = pw.ps.tw;
  std::string sb;
  size_t ci = 0;
  bool pending = false;
  int dec_mcur = 0;
  for (size_t i = 0; i < us.size(); ++i) {
    if (ci < chosen.size() && chosen[ci].first == (int)i) {
      rec.gaps.push_back(pending ? 1 : 0);
      if (pending) sb += '\x01';
      pending = false;
      const UnitRes& u = us[i];
      const VarStat& v = ks.vars[u.var];
      rec.inst.push_back({chosen[ci].second, v.number});
      size_t si = 0;
      for (uint8_t b : v.key) {
        if (!is_value_ph(b)) continue;
        if (!v.folded[si]) {
          std::string val = u.a.vals[si];
          if (b == PH_MEMBER) {  // '@abs' -> skip count relative to the decoder's cursor
            long abs_i = atol(val.c_str() + 1);
            long skip = abs_i - dec_mcur;
            if (skip < 0) return false;
            dec_mcur = (int)abs_i + 1;
            val = skip == 0 ? std::string() : std::to_string(skip);
          }
          rec.vals.push_back(val);
        }
        ++si;
      }
      for (auto& s : u.a.slots) {
        sb += s;
        sb += '\x02';
      }
      ++ci;
    } else {
      sb.append(body + us[i].b, us[i].e - us[i].b);
      pending = true;
    }
  }
  rec.gaps.push_back(pending ? 1 : 0);
  if (pending) sb += '\x01';
  record_slots(F_, rec);
  if (rec.extra_kreis) rec.vals.push_back(std::to_string(c.county));
  // alphabet / separator check of everything that goes into the line
  for (auto& v : rec.vals)
    for (uint8_t ch : v)
      if (ch == '\t' || ch == '\n' || ch == 0x0B || !opt_.alphabet(ch)) return false;
  stub.clear();
  stub.append(pg, pw.ps.title_b);
  stub += pw.ps.short_title;
  stub.append(pg + pw.ps.title_e, pw.ps.body_b - pw.ps.title_e);
  stub += sb;
  stub.append(pg + pw.ps.body_e, n - pw.ps.body_e);
  // per-page trial inversion with the decoder's own function
  std::string back;
  if (!seite_dek(stub.data(), stub.size(), rec, F_, T_, back) || back.size() != n ||
      memcmp(back.data(), pg, n) != 0) {
    st_.trial_failures++;
    return false;
  }
  if (form_kind != pw.kind) ++st_.borrowed_city_forms;
  return true;
}

bool Splitter::run(std::string& stubs, std::string& line, std::string& pseudo) {
  spans_ = find_pages(in_);
  st_.pages = (long)spans_.size();
  // collect census pages
  for (size_t i = 0; i < spans_.size(); ++i) {
    const char* pg = in_.data() + spans_[i].b;
    size_t n = spans_[i].e - spans_[i].b;
    PageW pw;
    if (!teile(pg, n, pw.ps)) continue;
    const char* body = pg + pw.ps.body_b;
    size_t bn = pw.ps.body_e - pw.ps.body_b;
    if (!nimmt_body(body, bn)) continue;
    st_.pages_taken++;
    // Decision: pages whose title or body contain control bytes (other than tab and line
    // feed) are never taken: the stub separators and placeholders must stay unambiguous.
    bool bad = false;
    for (size_t q = pw.ps.title_b; q < pw.ps.title_e && !bad; ++q)
      if ((uint8_t)pg[q] < 0x20) bad = true;
    for (size_t q = 0; q < bn && !bad; ++q) {
      uint8_t ch = (uint8_t)body[q];
      if (ch < 0x20 && ch != '\t' && ch != '\n') bad = true;
    }
    pw.kind = kind_of_body(body, bn);
    st_.kind[pw.kind].pages++;
    if (bad) continue;
    pw.idx = (int)i;
    pw.b = spans_[i].b;
    pw.e = spans_[i].e;
    pw.title.assign(pg + pw.ps.title_b, pw.ps.title_e - pw.ps.title_b);
    einheiten(body, bn, pw.ends);
    // A unit made of line feeds only (a blank line, < kMinLaenge bytes) stays kept text,
    // closed by 0x01 in the stub, as in the original (cmix-neif-2.0
    // src/readalike_prepr/censblock_seite.h, Einheiten and kMinLaenge: no merge). The stub
    // then has the form the transformer was trained on. (Until w252 such units were merged
    // into the previous unit, chosen on zstd -19 only: -5.6 KB.)
    cp_.push_back(std::move(pw));
  }
  // pass 0
  for (auto& pw : cp_) {
    if (pw.kind != 0) continue;
    titles_.set(pw.title, pw.idx);  // the last page of a title wins
    CountyInfo& ci = T_.add(pw.idx);
    ci.short_title = pw.ps.short_title;
    ci.name = pw.ps.name;
    ci.tw = pw.ps.tw;
    ci.state = pw.ps.state;
    ci.usable = true;
  }
  log("pass 1");
  pass1();
  log("forms");
  baue_formen();
  log("pass 4");
  pass4();
  build_forms_def();
  log("pass 3");
  std::vector<int> countyl;
  pass3(countyl);
  // pass 2 with the usability loop (see header comment of this file / report):
  // places first, then County pages with complete member lists.
  std::vector<char> U(spans_.size(), 0), got;  // by page: usable County page / got a record
  for (int q : countyl) U[q] = 1;
  std::vector<Record> recs;
  std::vector<std::string> stub_of(spans_.size());
  for (;;) {
    log("pass 2");
    st_.borrowed_city_forms = 0;
    for (auto& pw : cp_)
      if (pw.kind == 0) T_.get_mut(pw.idx)->usable = U[pw.idx] != 0;
    recs.clear();
    std::vector<Member> mm;
    std::vector<int> mc;
    Record rec;
    std::string stub;
    int county;
    for (auto& pw : cp_) {
      if (pw.kind == 0) continue;
      if (make_page(pw, nullptr, 0, rec, stub, county)) {
        int kre = -1;
        for (size_t s = 0; s < rec.labels.size(); ++s)
          if (rec.labels[s] == F_KREIS) { kre = atoi(rec.vals[s].c_str()); break; }
        if (kre >= 0 && T_.get(kre)) {
          mm.push_back({pw.ps.short_title, pw.idx});
          mc.push_back(kre);
        }
        stub_of[pw.idx] = stub;
        recs.push_back(rec);
      }
    }
    T_.set_members(mm, mc);
    got.assign(spans_.size(), 0);
    for (auto& pw : cp_) {
      if (pw.kind != 0) continue;
      int nm;
      const Member* m = T_.members_of(pw.idx, nm);
      if (make_page(pw, m, nm, rec, stub, county)) {
        stub_of[pw.idx] = stub;
        recs.push_back(rec);
        got[pw.idx] = 1;
      }
    }
    bool fail = false;
    for (size_t q = 0; q < U.size(); ++q)
      if (U[q] && !got[q]) { U[q] = 0; fail = true; }
    if (!fail) break;
    st_.trial_failures = 0;
  }
  sort_by_page(recs);
  // Records beyond the w3 range cannot be addressed by the run: drop them (stay text).
  while (!recs.empty() && (recs.back().page >= 999999 || recs.back().page - recs.front().page >= 999999)) {
    // Dropping a County record could invalidate references; only happens for > 10^6 pages.
    recs.pop_back();
  }
  log("line");
  if (!write_line(F_, recs, line)) return false;
  pseudo = build_pseudo(F_);
  // stubs
  stubs.clear();
  stubs.reserve(in_.size());
  size_t prev = 0;
  for (auto& r : recs) {
    const PageSpan& sp = spans_[r.page];
    stubs.append(in_, prev, sp.b - prev);
    const std::string& s = stub_of[r.page];
    stubs += s;
    prev = sp.e;
    st_.bytes_in_pages += (long)(sp.e - sp.b);
    st_.bytes_in_stubs += (long)s.size();
    st_.kind[r.kind].records++;
    st_.kind[r.kind].units_auto += (long)r.inst.size();
  }
  stubs.append(in_, prev, std::string::npos);
  st_.records = (long)recs.size();
  st_.untouched_census = st_.pages_taken - st_.records;
  st_.line_bytes = (long)line.size();
  st_.pseudo_bytes = (long)pseudo.size();
  for (int k = 0; k < 8; ++k) {
    st_.kind[k].positions = (long)ks_[k].pos.size();
    long nv = 0;
    for (auto& f : ks_[k].fams) nv += (long)f.vars.size();
    st_.kind[k].variants = nv;
  }
  return true;
}

}  // namespace
}  // namespace detail

using namespace detail;

bool template_takes_page(const char* page, size_t n) {
  PageSplit ps;
  if (!teile(page, n, ps)) return false;
  return nimmt_body(page + ps.body_b, ps.body_e - ps.body_b);
}

static std::string empty_line() {
  FormsDef F;
  std::string line;
  std::vector<Record> none;
  write_line(F, none, line);
  return line;
}

bool template_split(const std::string& in, std::string& stubs, std::string& line,
                    std::string& pseudo, TemplateStats* st_out, const TemplateOptions& opt_in) {
  TemplateStats st;
  TemplateOptions opt = opt_in;
  if (!opt.alphabet) opt.alphabet = in_default_alphabet;
  bool ok;
  {
    Splitter sp(in, opt, st);
    ok = sp.run(stubs, line, pseudo);
  }
  if (ok && opt.verify_full) {
    std::string back;
    ok = template_restore(stubs, line, pseudo, back) && back == in;
    st.full_verify_ok = ok;
  }
  if (!ok) {
    // identity fallback: never lose data
    TemplateStats s2;
    s2.pages = st.pages;
    s2.pages_taken = st.pages_taken;
    st = s2;
    stubs = in;
    line = empty_line();
    pseudo = build_pseudo(FormsDef());
    st.line_bytes = (long)line.size();
    st.pseudo_bytes = (long)pseudo.size();
    st.full_verify_ok = false;
  }
  if (st_out) *st_out = st;
  return true;
}

bool template_split_file(const std::string& main_path, const std::string& side_path,
                         TemplateStats* st, const TemplateOptions& opt) {
  std::string in, stubs, line, pseudo;
  if (!read_file(main_path, in)) return false;
  if (!template_split(in, stubs, line, pseudo, st, opt)) return false;
  in.clear();
  in.shrink_to_fit();
  return write_file(side_path, line) && write_file(side_path + "p", pseudo) &&
         write_file(main_path + ".tmp", stubs) &&
         rename((main_path + ".tmp").c_str(), main_path.c_str()) == 0;
}

}  // namespace census
