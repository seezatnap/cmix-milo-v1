// census_legacy_enc.cpp - COMPRESSOR-ONLY part of the legacy number transform: the gate,
// the candidate substitutions and legacy_encode (with per-page trial decoding).
#include "census.h"
#if CENSUS_LEGACY
#include "census_internal.h"
#include "census_legacy_impl.h"

#include <cmath>
#include <cstdlib>

namespace census {
namespace lg {

// ---------------------------------------------------------------- encoder (one page)
bool gate(const std::string& s) {
  return s.find("As of the [[census]]") != std::string::npos ||
         s.find("As of the [[2000]] census") != std::string::npos ||
         s.find("population density]] ") != std::string::npos ||
         s.find(" households, and ") != std::string::npos;
}

int ladder_code(double x, int d, const std::string& actual) {
  for (int c : {1, 4, 5})
    if (ladder_val(x, d, c) == actual) return c;
  return 0;
}

// candidate substitution groups, each verified independently
void encode_candidates(const std::string& s, std::vector<std::vector<Sub>>& groups) {
  groups.clear();
  Area a = find_area(s);
  if (a.ok && !a.L.ctrl) {
    if (!a.water && a.L.num == a.T.num) groups.push_back({{a.L.b, a.L.e, "\x01"}});
    if (a.water && !a.W.ctrl) {
      int c = ladder_code(num_val(a.T.num) - num_val(a.L.num), decimals_of(a.T.num), a.W.num);
      if (c) groups.push_back({{a.W.b, a.W.e, std::string(1, (char)c)}});
    }
  }
  Pair pr;
  for (size_t pp = 0; next_pair(s, pp, pr);) {
    if (pr.Y.ctrl) continue;
    int c = ladder_code(num_val(pr.X) / kK, decimals_of(pr.X), pr.Y.num);
    if (c) groups.push_back({{pr.Y.b, pr.Y.e, std::string(1, (char)c)}});
  }
  {
    Slot p;
    std::string ip = intro_pop(s);
    if (!ip.empty() && people_slot(s, p) && !p.ctrl && p.num == ip && p.b > s.find(ip))
      groups.push_back({{p.b, p.e, "\x01"}});
  }
  {
    Slot h;
    std::string ch = census_hh(s);
    if (!ch.empty() && hh_slot(s, h) && !h.ctrl && h.num == ch) groups.push_back({{h.b, h.e, "\x01"}});
  }
  std::string pt = pop_text(s);
  double land = land_km(s);
  Slot d, e;
  bool dens = density_slots(s, d, e) && !d.ctrl && !e.ctrl;
  if (dens && !pt.empty() && land > 0) {
    double pred = num_val(pt) / land;
    int c = ladder_code(pred, 1, d.num);
    std::string rep;
    if (c) rep = std::string(1, (char)c);
    else if (decimals_of(d.num) == 1) {
      long r = std::lround((num_val(d.num) - num_val(fmt(pred, 1))) * 10);
      std::string code = "\x03" + std::to_string(r) + ";";
      if (std::labs(r) <= 5000 && code.size() < d.num.size()) rep = code;
    }
    if (!rep.empty()) groups.push_back({{d.b, d.e, rep}});
  }
  if (dens) {
    int c = ladder_code(num_val(d.num) * kK, 1, e.num);
    if (c) groups.push_back({{e.b, e.e, std::string(1, (char)c)}});
  }
  {
    std::string hu;
    Slot h, i;
    if (housing_slots(s, hu, h, i) && !h.ctrl && !i.ctrl) {
      double popv = pt.empty() ? NAN : num_val(pt);
      std::string rep;
      if (dens && popv > 0) {
        int c = ladder_code(num_val(d.num) * num_val(hu) / popv, 1, h.num);
        if (c) rep = std::string(1, (char)c);
      }
      if (rep.empty() && land > 0 && decimals_of(h.num) == 1) {
        long r = std::lround((num_val(h.num) - num_val(fmt(num_val(hu) / land, 1))) * 10);
        std::string code = "\x03" + std::to_string(r) + ";";
        if (std::labs(r) <= 5000 && code.size() < h.num.size()) rep = code;
      }
      if (!rep.empty()) groups.push_back({{h.b, h.e, rep}});
      if (dens && popv > 0) {
        int c = ladder_code(num_val(e.num) * num_val(hu) / popv, 1, i.num);
        if (c) groups.push_back({{i.b, i.e, std::string(1, (char)c)}});
      }
    }
  }
  {
    Slot ma, mb;
    std::string la, lo;
    if (map_slots(s, ma, mb) && !ma.ctrl && !mb.ctrl && first_pair(s, la, lo) && ma.num == la &&
        mb.num == lo)
      groups.push_back({{ma.b, ma.e, "\x01"}, {mb.b, mb.e, "\x01"}});
  }
  {
    Dms dd;
    if (dms_slots(s, dd)) {
      long a3[3], b3[3];
      dms_of(dd.lat, a3);
      dms_of(dd.lon, b3);
      bool all = true;
      for (int k = 0; k < 6; ++k)
        all = all && !dd.v[k].ctrl && dd.v[k].num == std::to_string(k < 3 ? a3[k] : b3[k - 3]);
      if (all) {
        std::vector<Sub> g;
        for (int k = 0; k < 6; ++k) g.push_back({dd.v[k].b, dd.v[k].e, "\x01"});
        groups.push_back(g);
      }
    }
  }
  for (int w = 0; w < 2; ++w) {
    Shares v;
    int dec = w == 0 ? 2 : 1;
    if (!share_slots(s, w == 0 ? "racial makeup of the " : "population is spread out with ", dec, v)) continue;
    const Share& l = v.v[v.n - 1];
    if (l.ctrl) continue;
    long sum = 0;
    for (int k = 0; k + 1 < v.n; ++k) sum += v.v[k].units;
    long u = (dec == 2 ? 10000 : 1000) - sum;
    long act = l.units;
    int c = act == u ? 2 : act == u + 1 ? 4 : act == u - 1 ? 5 : 0;
    if (c) groups.push_back({{l.b, l.e, std::string(1, (char)c)}});
  }
}

}  // namespace lg

using namespace lg;

bool legacy_encode(const std::string& in, std::string& out, LegacyStats* st) {
  LegacyStats S;
  out.clear();
  out.reserve(in.size());
  auto pages = detail::find_pages(in);
  size_t prev = 0;
  for (auto& sp : pages) {
    out.append(in, prev, sp.b - prev);
    prev = sp.e;
    S.pages_seen++;
    const char* pg = in.data() + sp.b;
    size_t n = sp.e - sp.b;
    bool raw_ctrl = has_ctrl(pg, n) || (n > 6 && pg[6] == '\x07');
    if (raw_ctrl) {  // escape: the decoder must leave this page alone
      out.append(pg, 6);
      out += '\x07';
      out.append(pg + 6, n - 6);
      S.pages_escaped++;
      continue;
    }
    std::string page(pg, n);
    if (template_takes_page(pg, n) || !gate(page)) {
      out += page;
      continue;
    }
    S.pages_gated++;
    std::vector<std::vector<Sub>> groups;
    encode_candidates(page, groups);
    // accept all groups at once if that decodes exactly, else greedily group by group
    std::vector<Sub> acc;
    std::string best = page;
    long nsub = 0;
    {
      std::vector<Sub> all;
      for (auto& g : groups) all.insert(all.end(), g.begin(), g.end());
      std::vector<int> o = detail::sorted_order((int)all.size(), [](int x, int y, const void* c) {
        return ((const Sub*)c)[x].b < ((const Sub*)c)[y].b;
      }, all.data());
      bool overlap = false;
      for (size_t k = 1; k < o.size(); ++k) overlap = overlap || all[o[k]].b < all[o[k - 1]].e;
      if (!all.empty() && !overlap) {
        std::string enc = page;
        std::vector<Sub> t2 = all;
        apply(enc, t2);
        std::string dec = enc;
        if (decode_page(dec) && dec == page) {
          acc = all;
          best = enc;
          nsub = (long)all.size();
          groups.clear();
        }
      }
    }
    for (auto& g : groups) {
      std::vector<Sub> trial = acc;
      bool overlap = false;
      for (auto& x : g)
        for (auto& y : acc)
          if (x.b < y.e && y.b < x.e) overlap = true;
      if (overlap) continue;
      trial.insert(trial.end(), g.begin(), g.end());
      std::string enc = page;
      std::vector<Sub> t2 = trial;
      apply(enc, t2);
      std::string dec = enc;
      if (decode_page(dec) && dec == page) {
        acc = trial;
        best = enc;
        nsub += (long)g.size();
      }
    }
    if (!acc.empty()) {
      S.pages_changed++;
      S.substitutions += nsub;
      S.bytes_removed += (long)(page.size() - best.size());
    }
    out += best;
  }
  out.append(in, prev, std::string::npos);
  if (st) *st = S;
  return true;
}

bool legacy_encode_file(const std::string& a, const std::string& b, LegacyStats* st) {
  std::string in, out;
  return detail::read_file(a, in) && legacy_encode(in, out, st) && detail::write_file(b, out);
}
}  // namespace census
#endif  // CENSUS_LEGACY
