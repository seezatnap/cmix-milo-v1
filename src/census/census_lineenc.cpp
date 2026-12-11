// census_lineenc.cpp - COMPRESSOR-ONLY writers of the census template form: pseudo-article,
// census line head and records (the reader is in census_line.cpp).
#include "census.h"
#include "census_numcoder.h"
#include "census_numcoder_impl.h"
#include "census_tmpl.h"

#include <algorithm>

namespace census {
namespace detail {

// pages are unique: bucket by page index
void sort_by_page(std::vector<Record>& recs) {
  if (recs.empty()) return;
  int lo = recs[0].page, hi = lo;
  for (auto& r : recs) {
    lo = std::min(lo, r.page);
    hi = std::max(hi, r.page);
  }
  std::vector<int> at((size_t)(hi - lo + 1), -1);
  for (size_t i = 0; i < recs.size(); ++i) at[recs[i].page - lo] = (int)i;
  std::vector<Record> n;
  n.reserve(recs.size());
  for (int i : at)
    if (i >= 0) n.push_back(std::move(recs[i]));
  recs.swap(n);
}


std::string pseudo_encode_text(const std::string& raw) {
  std::string o;
  o.reserve(raw.size());
  for (uint8_t b : raw) {
    switch (b) {
      case PH_DIR: case PH_COUNTY: case PH_MEMBER: case PH_NEIGH: o += '\x01'; break;
      case PH_POSTAL: o += "\x07\x01"; break;
      case PH_DIRC: o += "\x07\x02"; break;
      case PH_OWN: o += "\x07\x03"; break;
      default: o += (char)b;
    }
  }
  return o;
}

std::string build_pseudo(const FormsDef& F) {
  std::string o;
  for (int k = 0; k < 8; ++k)
    for (auto& v : F.kind[k].var) {
      o += pseudo_encode_text(v.text);
      o += '\x0B';
    }
  for (int i = 0; i < kWordListSegments; ++i) {
    o += word_list(i);
    o += '\x0B';
  }
  o += '\x0B';
  return o;
}

void write_head(const FormsDef& F, std::string& o) {
  o += "zcb3";
  for (int k = 0; k < 8; ++k) {
    const auto& kf = F.kind[k];
    put_w(o, (long)kf.npos(), 2);
    for (size_t p = 0; p < kf.npos(); ++p) {
      put_w(o, kf.nvar(p), 2);
      for (int vi = 0; vi < kf.nvar(p); ++vi) {
        const VariantDef& v = kf.at(p, vi);
        put_w(o, (long)v.labels.size(), 1);
        for (size_t s = 0; s < v.labels.size(); ++s) {
          put_w(o, v.labels[s], 1);
          if (v.labels[s] == F_PV) put_w(o, v.years[s], 2);
        }
      }
    }
  }
}

// Records must be sorted by page. Values: NACHBAR slots hold page indices (converted to rank
// tokens here), GLIED slots skip counts, KREIS page indices or "-1".
bool write_line(const FormsDef& F, const std::vector<Record>& recs_in, std::string& o) {
  o.clear();
  write_head(F, o);
  long first = recs_in.empty() ? 0 : recs_in.front().page;
  long len = recs_in.empty() ? 0 : recs_in.back().page - first + 1;
  if (first >= 1000000 || len >= 1000000) return false;
  put_w(o, first, 3);
  put_w(o, len, 3);
  {
    std::string run((size_t)len, (char)0x88);
    for (auto& r : recs_in) run[r.page - first] = (char)(0x80 + r.kind);
    o += run;
  }
  std::vector<const Record*> order;
  for (int k = 0; k < 8; ++k)
    for (auto& r : recs_in)
      if (r.kind == k) order.push_back(&r);
  std::vector<int> county_list[52];
  for (auto* r : order)
    if (r->kind == 0) county_list[r->state].push_back(r->page);
  NamedBy named_by;
  GapPredictor gp;
  g_encode_body = encode_body;  // the compressor-only half of the token codec
  NumCoder nc;
  std::vector<int> cand, already;
  for (auto* rp : order) {
    Record r = *rp;
    record_slots(F, r);
    if (r.vals.size() != r.labels.size()) return false;
    if (r.kind == 0) {
      already.clear();
      for (size_t s = 0; s < r.labels.size(); ++s) {
        if (r.labels[s] != F_NACHBAR) continue;
        long q;
        if (!parse_long_str(r.vals[s], q)) return false;
        nachbar_folge(r.page, r.state, county_list, named_by, already, cand);
        size_t f = 0;
        while (f < cand.size() && cand[f] != (int)q) ++f;
        if (f == cand.size()) r.vals[s] = "#" + std::to_string(q);
        else if (f == 0) r.vals[s].clear();
        else r.vals[s] = std::to_string(f);
        already.push_back((int)q);
      }
      for (int q : already) named_by.push_front(q, r.page);
    }
    put_w(o, r.state, 1);
    put_w(o, r.tw, 1);
    const auto& kf = F.kind[r.kind];
    size_t ii = 0;
    for (size_t p = 0; p < kf.npos(); ++p) {
      size_t j = ii;
      while (j < r.inst.size() && r.inst[j].first == (int)p) ++j;
      size_t cnt = j - ii;
      if (cnt == 0) put_w(o, 0, 1);
      else if (cnt == 1) put_w(o, r.inst[ii].second + 1, 1);
      else {
        if (cnt > 9999) return false;
        put_w(o, 99, 1);
        put_w(o, (long)cnt, 2);
        for (size_t q = ii; q < j; ++q) put_w(o, r.inst[q].second, 1);
      }
      ii = j;
    }
    if (ii != r.inst.size()) return false;
    std::vector<uint8_t> g = r.gaps;
    if (g.size() != r.inst.size() + 1) return false;
    gp.process(r.kind, (int)kf.npos(), r.inst, g, true);
    for (size_t b = 0; b < g.size(); b += 6) {
      int d = 0;
      for (int j = 0; j < 6 && b + j < g.size(); ++j) d |= g[b + j] << j;
      put_w(o, d, 1);
    }
    CodeRec cr;
    cr.kind = r.kind;
    cr.page = r.page;
    cr.state = r.state;
    cr.labels = r.labels;
    cr.years = r.years;
    cr.values = r.vals;
    if (!nc.code(cr, true)) return false;
    for (auto& t : cr.tokens) {
      o += t;
      o += '\t';
    }
    o += '\x0B';
  }
  o += '\n';
  return true;
}

}  // namespace detail

void insert_line(std::string& stream, size_t pos, const std::string& line) {
  stream.insert(pos, line);
}
std::string pseudo_to_slot(const std::string& p) {
  if (p.size() >= 2 && p.compare(p.size() - 2, 2, "\x0B\x0B") == 0) return p.substr(0, p.size() - 2);
  return p;
}

}  // namespace census
