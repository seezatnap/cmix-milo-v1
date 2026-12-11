// census_line.cpp - DECODER-SIDE and shared code of the census template form (SPEC 5):
// expansion, gap-bit prediction, pseudo-article parsing, census line head/records reader,
// neighbour ranks, and the decoder (Setze) that turns stubs back into pages. Linked into the
// decompressor. The writers live in census_lineenc.cpp (compressor only).
#include "census.h"
#include "census_numcoder.h"
#include "census_tmpl.h"

#include <algorithm>
#include <cstdlib>

namespace census {
namespace detail {

static bool parse_long(const std::string& s, long& v) {
  if (s.empty() || s.size() > 18) return false;
  size_t i = 0;
  bool neg = false;
  if (s[0] == '-') { neg = true; i = 1; }
  if (i >= s.size()) return false;
  long x = 0;
  for (; i < s.size(); ++i) {
    if (!is_digit((uint8_t)s[i])) return false;
    x = x * 10 + (s[i] - '0');
  }
  v = neg ? -x : x;
  return true;
}

bool parse_long_str(const std::string& s, long& v) { return parse_long(s, v); }

// ---------------------------------------------------------------- expansion
bool expandiere(const std::string& text, const std::vector<std::string>& vals, size_t& vi,
                const std::vector<std::string>& slots, size_t& si, ExpCtx& c, std::string& out) {
  for (size_t k = 0; k < text.size(); ++k) {
    uint8_t b = (uint8_t)text[k];
    switch (b) {
      case PH_NUM:
      case PH_DIR:
        if (vi >= vals.size()) return false;
        out += vals[vi++];
        break;
      case PH_DIRC: {
        if (vi >= vals.size()) return false;
        const std::string& v = vals[vi++];
        if (v.empty() || v[0] < 'a' || v[0] > 'z') return false;
        out += (char)(v[0] - 32);
        out.append(v, 1, std::string::npos);
        break;
      }
      case PH_SLOT:
        if (si >= slots.size()) return false;
        c.last = slots[si++];
        out += c.last;
        break;
      case PH_REP: out += c.last; break;
      case PH_NAME: out += *c.name; break;
      case PH_STATE: out += state_name(c.state); break;
      case PH_TITLE:
        out += *c.name;
        out += ", ";
        out += state_name(c.state);
        break;
      case PH_POSTAL: out.append(postal_code(c.state), 2); break;
      case PH_COUNTY: {
        if (vi >= vals.size() || !c.T) return false;
        long q;
        if (!parse_long(vals[vi++], q)) return false;
        const CountyInfo* ci = c.T->get((int)q);
        if (!ci) return false;
        c.last = ci->short_title;
        out += c.last;
        break;
      }
      case PH_MEMBER: {
        if (vi >= vals.size()) return false;
        const std::string& v = vals[vi++];
        long idx;
        if (!v.empty() && v[0] == '@') {
          if (!parse_long(v.substr(1), idx)) return false;
        } else {
          long skip = 0;
          if (!v.empty() && !parse_long(v, skip)) return false;
          if (skip < 0) return false;
          idx = c.mcur + skip;
        }
        if (idx < 0 || idx >= c.nmembers) return false;
        c.last = c.members[idx].name;
        out += c.last;
        c.mcur = (int)idx + 1;
        break;
      }
      case PH_NEIGH: {
        if (vi >= vals.size() || !c.T) return false;
        long q;
        if (!parse_long(vals[vi++], q)) return false;
        const CountyInfo* ci = c.T->get((int)q);
        if (!ci || ci->state < 0) return false;
        c.last = ci->name;
        out += c.last;
        out += ", ";
        out += state_name(ci->state);
        break;
      }
      case PH_OWN: {
        if (!c.T) return false;
        const CountyInfo* ci = c.T->get(c.county);
        if (!ci) return false;
        c.last = ci->short_title;
        out += c.last;
        break;
      }
      default:
        if (b < 0x09 || (b >= 14 && b <= 19)) return false;
        out += (char)b;
    }
  }
  return true;
}

// ---------------------------------------------------------------- record slots
bool needs_extra_kreis(const FormsDef& F, const Record& r) {
  if (r.kind == 0) return false;
  for (auto& iv : r.inst) {
    const VariantDef& v = F.kind[r.kind].at(iv.first, iv.second);
    for (int l : v.labels)
      if (l == F_KREIS) return false;
  }
  return true;
}

void record_slots(const FormsDef& F, Record& r) {
  r.labels.clear();
  r.years.clear();
  for (auto& iv : r.inst) {
    const VariantDef& v = F.kind[r.kind].at(iv.first, iv.second);
    r.labels.insert(r.labels.end(), v.labels.begin(), v.labels.end());
    r.years.insert(r.years.end(), v.years.begin(), v.years.end());
  }
  r.extra_kreis = needs_extra_kreis(F, r);
  if (r.extra_kreis) {
    r.labels.push_back(F_KREIS);
    r.years.push_back(0);
  }
}

// ---------------------------------------------------------------- gap bits
static void gap_keys(int kind, int npos, const std::vector<std::pair<int, int>>& inst,
                     size_t i, uint64_t& fkey, uint64_t& ckey, long& skip) {
  size_t n = inst.size();
  uint64_t fp, fv, bp, bv;
  long pf, pb;
  if (i == 0) { fp = 0xFFF; fv = 0x7F; pf = -1; }
  else { fp = (uint64_t)inst[i - 1].first; fv = (uint64_t)inst[i - 1].second; pf = inst[i - 1].first; }
  if (i == n) { bp = 0xFFE; bv = 0x7F; pb = npos; }
  else { bp = (uint64_t)inst[i].first; bv = (uint64_t)inst[i].second; pb = inst[i].first; }
  skip = pb - pf - 1;
  if (skip < 0) skip = 0;
  if (skip > 4) skip = 4;
  fkey = ((uint64_t)kind << 56) | (fp << 44) | (fv << 36) | (bp << 24) | (bv << 16) |
         (uint64_t)skip;
  ckey = ((uint64_t)kind << 56) | (fp << 44) | (bp << 24) | (uint64_t)skip;
}

void GapPredictor::process(int kind, int npos, const std::vector<std::pair<int, int>>& inst,
                           std::vector<uint8_t>& bits, bool enc, int state) {
  size_t n = inst.size();
  for (size_t i = 0; i <= n; ++i) {
    uint64_t key, ckey;
    long skip;
    gap_keys(kind, npos, inst, i, key, ckey, skip);
    int ix = 2 * idx_.insert(key, (int)ctr_.size() / 2);
    if (ix == (int)ctr_.size()) { ctr_.push_back(0); ctr_.push_back(0); }
    int cix = 2 * cidx_.insert(ckey, (int)cctr_.size() / 2);
    if (cix == (int)cctr_.size()) { cctr_.push_back(0); cctr_.push_back(0); }
    int z = ctr_[ix], o = ctr_[ix + 1];
    int pred = z > o ? 0 : o > z ? 1 : skip >= 3 ? 1 : 0;
    int truth;
    if (enc) { truth = bits[i]; bits[i] = (uint8_t)(truth ^ pred); }
    else { truth = bits[i] ^ pred; bits[i] = (uint8_t)truth; }
    ++ctr_[ix + truth];
    ++cctr_[cix + truth];
    if (state >= 0) {
      uint64_t skey = key ^ ((uint64_t)(state + 1) * 0x9E3779B97F4A7C15ULL);
      int six = 2 * sidx_.insert(skey, (int)sctr_.size() / 2);
      if (six == (int)sctr_.size()) { sctr_.push_back(0); sctr_.push_back(0); }
      ++sctr_[six + truth];
    }
  }
}

void GapPredictor::predict_probs(int kind, int state, int npos,
                                 const std::vector<std::pair<int, int>>& inst,
                                 std::vector<float>& p_stored1) const {
  size_t n = inst.size();
  p_stored1.resize(n + 1);
  for (size_t i = 0; i <= n; ++i) {
    uint64_t key, ckey;
    long skip;
    gap_keys(kind, npos, inst, i, key, ckey, skip);
    int fi = idx_.find(key);
    int z = fi >= 0 ? ctr_[2 * fi] : 0;
    int o = fi >= 0 ? ctr_[2 * fi + 1] : 0;
    int ci = cidx_.find(ckey);
    int cz = ci >= 0 ? cctr_[2 * ci] : 0;
    int co = ci >= 0 ? cctr_[2 * ci + 1] : 0;
    double pc = ((double)co + 0.5) / ((double)cz + (double)co + 1.0);
    double pt = ((double)o + 2.0 * pc) / ((double)z + (double)o + 2.0);
    if (state >= 0) {
      uint64_t skey = key ^ ((uint64_t)(state + 1) * 0x9E3779B97F4A7C15ULL);
      int si = sidx_.find(skey);
      int sz = si >= 0 ? sctr_[2 * si] : 0;
      int so = si >= 0 ? sctr_[2 * si + 1] : 0;
      pt = ((double)so + 2.0 * pt) / ((double)sz + (double)so + 2.0);
    }
    int pred = z > o ? 0 : o > z ? 1 : skip >= 3 ? 1 : 0;
    p_stored1[i] = (float)(pred ? (1.0 - pt) : pt);
  }
}

// ---------------------------------------------------------------- pseudo-article
static const char* const kWords[kWordListSegments - 68] = {
    "city", "town", "village", "census-designated place", "township", "borough", "municipality",
    "census population households", "located at", "North", "South", "East", "West",
    "As of 2000, the population is ", "As of the 2000 census, the ", " had a total population of ",
    ", with ", " households", " families", " housing units", ", ", " and ", ".", " The ",
    " has a total area of ", " km", " mi", ": ", " of it is land", " of it is water", "% water",
    " The population density is ", "/km", "/mi", " is located at ", " (", ").", ")",
    " The median income for a household is $", ", for a family $",
    ", and the per capita income is $", "North", "South", "East", "West", "county", "city", "town",
    "village", "CDP", "township", "borough", "community"};
const char* word_list(int i) {
  if (i < 52) return state_name(i);
  if (i < 68) return type_word(i - 51);
  return kWords[i - 68];
}

// Pseudo-article placeholder encoding. Decision (fixes the ambiguity noted in SPEC 5): the
// byte 0x07 is used only as an escape prefix, 0x07 0x01 = postal code, 0x07 0x02 = capitalised
// direction, 0x07 0x03 = own county again; 0x07 never stands alone, so two adjacent title
// placeholders (0x06 0x06) or postal codes can no longer be misread. Direction, county, member
// and neighbour placeholders are written as 0x01 and restored from the labels.
bool pseudo_decode_text(const std::string& enc, const std::vector<int>& labels,
                        std::string& raw) {
  raw.clear();
  size_t li = 0;
  for (size_t i = 0; i < enc.size(); ++i) {
    uint8_t b = (uint8_t)enc[i];
    if (b == 0x07) {
      if (i + 1 >= enc.size()) return false;
      uint8_t x = (uint8_t)enc[++i];
      if (x == 1) raw += (char)PH_POSTAL;
      else if (x == 2) {
        if (li >= labels.size()) return false;
        ++li;
        raw += (char)PH_DIRC;
      } else if (x == 3) raw += (char)PH_OWN;
      else return false;
    } else if (b == 0x01) {
      if (li >= labels.size()) return false;
      int l = labels[li++];
      raw += (char)(l == F_KREIS ? PH_COUNTY : l == F_GLIED ? PH_MEMBER : l == F_NACHBAR ? PH_NEIGH : PH_NUM);
    } else if (b == 0x0B || b == 0x08 || b == 0 || (b >= 14 && b <= 19)) {
      return false;
    } else {
      raw += (char)b;
    }
  }
  return li == labels.size();
}

bool parse_pseudo(const std::string& p, std::vector<std::string>& texts) {
  texts.clear();
  size_t end = p.find("\x0B\x0B");
  // The pseudo-article ends at the first 0x0B 0x0B: the last real segment's terminator plus
  // the empty closing segment. An empty variant text cannot exist (units have >= 4 bytes).
  if (end == std::string::npos) return false;
  std::vector<std::string> seg;
  size_t b = 0;
  while (b <= end) {
    size_t e = p.find('\x0B', b);
    seg.push_back(p.substr(b, e - b));
    b = e + 1;
  }
  if (seg.size() < (size_t)kWordListSegments) return false;
  size_t nt = seg.size() - kWordListSegments;
  for (int i = 0; i < kWordListSegments; ++i)
    if (seg[nt + i] != word_list(i)) return false;
  seg.resize(nt);
  texts.swap(seg);
  return true;
}

// ---------------------------------------------------------------- neighbour order
// NachbarFolge: candidate order for the neighbour slots of County record `page`.
void nachbar_folge(int page, int state, const std::vector<int> county_list[52],
                   const NamedBy& named_by, const std::vector<int>& already,
                   std::vector<int>& out) {
  out.clear();
  U64Map seen;
  seen.insert((uint64_t)(int64_t)page, 0);
  for (int a : already) seen.insert((uint64_t)(int64_t)a, 0);
  auto add = [&](int q) {
    size_t n = seen.size();
    seen.insert((uint64_t)(int64_t)q, 0);
    if (seen.size() != n) out.push_back(q);
  };
  for (int k = named_by.first(page); k >= 0; k = named_by.next[k]) add(named_by.val[k]);
  for (int q : county_list[state]) add(q);
  for (int s = 0; s < 52; ++s)
    if (s != state)
      for (int q : county_list[s]) add(q);
}

bool resolve_neighbours(std::vector<Record>& recs) {
  std::vector<int> county_list[52];  // County records of each state in line order
  for (auto& r : recs)
    if (r.kind == 0) county_list[r.state].push_back(r.page);
  NamedBy named_by;
  std::vector<int> cand, already;
  for (auto& r : recs) {
    if (r.kind != 0) break;
    already.clear();
    for (size_t sl = 0; sl < r.labels.size(); ++sl) {
      if (r.labels[sl] != F_NACHBAR) continue;
      std::string& t = r.vals[sl];
      long q;
      if (!t.empty() && t[0] == '#') {
        if (!parse_long(t.substr(1), q)) return false;
      } else {
        long rank = 0;
        if (!t.empty() && !parse_long(t, rank)) return false;
        nachbar_folge(r.page, r.state, county_list, named_by, already, cand);
        if (rank < 0 || rank >= (long)cand.size()) return false;
        q = cand[rank];
      }
      t = std::to_string(q);
      already.push_back((int)q);
    }
    for (int q : already) named_by.push_front(q, r.page);
  }
  return true;
}

int record_county(const Record& r) {
  for (size_t s = 0; s < r.labels.size(); ++s)
    if (r.labels[s] == F_KREIS) {
      long q;
      if (parse_long(r.vals[s], q)) return (int)q;
      return -1;
    }
  return -1;
}

static bool member_less(int a, int b, const void* ctx) {
  const Member* m = (const Member*)ctx;
  return m[a].name != m[b].name ? m[a].name < m[b].name : m[a].page < m[b].page;
}
void sort_members(std::vector<Member>& v) {
  std::vector<int> o = sorted_order((int)v.size(), member_less, v.data());
  std::vector<Member> n;
  n.reserve(v.size());
  for (int i : o) n.push_back(std::move(v[i]));
  v.swap(n);
}

struct MemCtx {
  const std::vector<Member>* m;
  const std::vector<int>* ci;
};
static bool memc_less(int a, int b, const void* ctx) {
  const MemCtx& x = *(const MemCtx*)ctx;
  int ca = (*x.ci)[a], cb = (*x.ci)[b];
  if (ca != cb) return ca < cb;
  return member_less(a, b, x.m->data());
}
void Tables::set_members(std::vector<Member>& all, const std::vector<int>& county) {
  std::vector<int> ci(all.size());
  for (size_t k = 0; k < all.size(); ++k) ci[k] = idx.find((uint64_t)(int64_t)county[k]);
  MemCtx cx{&all, &ci};
  std::vector<int> o = sorted_order((int)all.size(), memc_less, &cx);
  mem.clear();
  mem.reserve(all.size());
  for (size_t i = 0; i < mcount.size(); ++i) mcount[i] = mfirst[i] = 0;
  for (int k : o) {
    int c = ci[k];
    if (!mcount[c]) mfirst[c] = (int)mem.size();
    ++mcount[c];
    mem.push_back(std::move(all[k]));
  }
}

// Builds the decoder's tables from records and the stub titles.
void build_tables(const std::vector<Record>& recs, const std::vector<std::string>& short_titles,
                  Tables& T) {
  T = Tables();
  std::vector<Member> all;
  std::vector<int> county;
  for (size_t i = 0; i < recs.size(); ++i) {
    const Record& r = recs[i];
    if (r.kind != 0) continue;
    CountyInfo& ci = T.add(r.page);
    ci.short_title = short_titles[i];
    ci.name = ci.short_title + type_word(r.tw);
    ci.tw = r.tw;
    ci.state = r.state;
    ci.usable = true;
  }
  for (size_t i = 0; i < recs.size(); ++i) {
    const Record& r = recs[i];
    if (r.kind == 0) continue;
    int kre = record_county(r);
    if (kre < 0 || !T.get(kre)) continue;
    all.push_back({short_titles[i], r.page});
    county.push_back(kre);
  }
  T.set_members(all, county);
}

// SeiteDek: restores one stub page `pg` (title: short title; body: stub) and appends it.
bool seite_dek(const char* pg, size_t n, const Record& r, const FormsDef& F, const Tables& T,
               std::string& out) {
  const char* t = memfind(pg, n, "<title>", 7);
  if (!t) return false;
  const char* te = memfind(t + 7, n - (t + 7 - pg), "</title>", 8);
  size_t bb, be;
  if (!te || !find_text(pg, n, te + 8 - pg, bb, be)) return false;
  std::string name(t + 7, te);  // name part of the restored title: short title + type word
  name += type_word(r.tw);
  ExpCtx c;
  c.name = &name;
  c.state = r.state;
  c.T = &T;
  c.county = r.kind == 0 ? -1 : record_county(r);
  if (r.kind == 0) c.members = T.members_of(r.page, c.nmembers);
  const char* sb = pg + bb;
  const char* se = pg + be;
  out.append(pg, te - pg);
  out += type_word(r.tw);
  out += ", ";
  out += state_name(r.state);
  out.append(te, pg + bb - te);
  size_t vi = 0;
  std::vector<std::string> slots;
  const auto& kf = F.kind[r.kind];
  size_t ni = r.inst.size();
  for (size_t i = 0; i <= ni; ++i) {
    if (r.gaps[i]) {
      const char* x = (const char*)memchr(sb, 0x01, se - sb);
      if (!x) return false;
      out.append(sb, x - sb);
      sb = x + 1;
    }
    if (i == ni) break;
    const VariantDef& v = kf.at(r.inst[i].first, r.inst[i].second);
    slots.clear();
    for (int k = 0; k < v.ntext; ++k) {
      const char* x = (const char*)memchr(sb, 0x02, se - sb);
      if (!x) return false;
      slots.emplace_back(sb, x - sb);
      sb = x + 1;
    }
    size_t si = 0;
    if (!expandiere(v.text, r.vals, vi, slots, si, c, out) || si != slots.size()) return false;
  }
  if (sb != se || vi + (r.extra_kreis ? 1 : 0) != r.vals.size()) return false;
  out.append(se, pg + n - se);
  return true;
}

// Builds variant definitions (texts from the pseudo-article, labels from the head).
bool attach_texts(FormsDef& F, const std::vector<std::string>& texts) {
  size_t ti = 0;
  for (int k = 0; k < 8; ++k)
    for (auto& v : F.kind[k].var) {
      if (ti >= texts.size()) return false;
      if (!pseudo_decode_text(texts[ti++], v.labels, v.text)) return false;
      v.ntext = 0;
      for (char ch : v.text) v.ntext += ch == (char)PH_SLOT;
    }
  return ti == texts.size();
}

}  // namespace detail

// ================================================================ public: restore (Setze)
using namespace detail;

bool template_restore(const std::string& stubs, const std::string& line,
                      const std::string& pseudo, std::string& out) {
  out.clear();
  if (line.empty()) {  // no census block at all: identity
    out = stubs;
    return true;
  }
  std::vector<std::string> texts;
  if (!parse_pseudo(pseudo, texts)) return false;
  FormsDef F;
  std::vector<Record> recs;
  if (!AutomatonAccess::decode_line(line, F, recs)) return false;
  if (!attach_texts(F, texts)) return false;
  std::vector<PageSpan> pages = find_pages(stubs);
  std::vector<std::string> st(recs.size());
  for (size_t i = 0; i < recs.size(); ++i) {
    const Record& r = recs[i];
    if (r.page >= (int)pages.size()) return false;
    const PageSpan& ps = pages[r.page];
    size_t t = stubs.find("<title>", ps.b);
    if (t == std::string::npos || t >= ps.e) return false;
    size_t te = stubs.find("</title>", t + 7);
    if (te == std::string::npos || te >= ps.e) return false;
    st[i] = stubs.substr(t + 7, te - t - 7);
  }
  Tables T;
  build_tables(recs, st, T);
  out.reserve(stubs.size() + recs.size() * 4096);
  // records come in line order: walk them in page order
  std::vector<int> at(pages.size(), -1);
  for (size_t i = 0; i < recs.size(); ++i) at[recs[i].page] = (int)i;
  size_t prev = 0;
  for (int ri : at) {
    if (ri < 0) continue;
    const PageSpan& sp = pages[recs[ri].page];
    out.append(stubs, prev, sp.b - prev);
    if (!seite_dek(stubs.data() + sp.b, sp.e - sp.b, recs[ri], F, T, out)) return false;
    prev = sp.e;
  }
  out.append(stubs, prev, std::string::npos);
  return true;
}

bool template_restore_file(const std::string& main_path, const std::string& side_path) {
  std::string stubs, side, out;
  if (!read_file(main_path, stubs) || !read_file(side_path, side)) return false;
  size_t e = side.find("\x0B\x0B");
  if (e == std::string::npos) return false;
  std::string pseudo = side.substr(0, e + 2), line = side.substr(e + 2);
  if (!template_restore(stubs, line, pseudo, out)) return false;
  if (!write_file(main_path + ".tmp", out) ||
      rename((main_path + ".tmp").c_str(), main_path.c_str()) != 0)
    return false;
  remove(side_path.c_str());
  return true;
}

bool extract_line(std::string& stream, size_t pos, std::string& line) {
  size_t e = stream.find('\n', pos);
  if (e == std::string::npos) return false;
  line = stream.substr(pos, e + 1 - pos);
  stream.erase(pos, e + 1 - pos);
  return true;
}
std::string pseudo_from_slot(const std::string& s) { return s + "\x0B\x0B"; }

}  // namespace census
