// symorder.cpp - function ordering for a smaller packed stream (SPEC ch.13
// "symorder.py").  Input: the address-transformed stripped image, and the
// linker map of the same link.  Output: a symbol ordering file for a
// second, otherwise identical link (lld --symbol-ordering-file).
//
// Method (as the spec): cut the input sections of the output section .text
// out of the image; for each, the set of distinct 4-byte substrings; keep
// profile-hot sections (".text.hot.") first in their order; chain the rest
// greedily: start with the first, then always append the unplaced section
// sharing the most distinct 4-grams with the one just placed (lower index
// wins ties; lowest unplaced index if nothing is shared).
#include <algorithm>
#include <cctype>
#include <cstring>
#include <sstream>

#include "packer/packer.h"
#include "packer/x86t.h"

namespace packer {

namespace {

std::vector<uint32_t> Grams(const Bytes& b) {
  std::vector<uint32_t> g;
  if (b.size() >= 4) {
    g.reserve(b.size() - 3);
    for (size_t i = 0; i + 4 <= b.size(); i++) g.push_back(RdLE32(&b[i]));
  }
  std::sort(g.begin(), g.end());
  g.erase(std::unique(g.begin(), g.end()), g.end());
  return g;
}

size_t Shared(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
  size_t i = 0, j = 0, n = 0;
  while (i < a.size() && j < b.size()) {
    if (a[i] < b[j]) i++;
    else if (a[i] > b[j]) j++;
    else { n++; i++; j++; }
  }
  return n;
}

}  // namespace

std::vector<int> GreedyOrder(const std::vector<Bytes>& chunks, const std::vector<bool>& hot) {
  size_t n = chunks.size();
  std::vector<std::vector<uint32_t>> g(n);
  for (size_t i = 0; i < n; i++) g[i] = Grams(chunks[i]);
  std::vector<int> order;
  std::vector<bool> placed(n, false);
  for (size_t i = 0; i < n; i++)
    if (i < hot.size() && hot[i]) {
      order.push_back(int(i));
      placed[i] = true;
    }
  int last = -1;
  for (size_t i = 0; i < n && last < 0; i++)
    if (!placed[i]) last = int(i);
  if (last < 0) return order;
  order.push_back(last);
  placed[last] = true;
  for (;;) {
    int best = -1;
    size_t bs = 0;
    int first_unplaced = -1;
    for (size_t i = 0; i < n; i++) {
      if (placed[i]) continue;
      if (first_unplaced < 0) first_unplaced = int(i);
      size_t s = Shared(g[last], g[i]);
      if (s > bs) { bs = s; best = int(i); }
    }
    if (first_unplaced < 0) break;
    if (best < 0) best = first_unplaced;
    order.push_back(best);
    placed[best] = true;
    last = best;
  }
  return order;
}

// lld map: "VMA LMA Size Align Out In Symbol" with the Out / In / Symbol
// columns told apart by indentation (0, 8, 16 spaces after the 4 numbers).
bool SymOrderFromLldMap(const Bytes& timg, const std::string& map, std::string* out, std::string* err) {
  // Address -> file offset through the image's load segments.
  struct Seg { uint64_t va, off, sz; };
  std::vector<Seg> segs;
  if (timg.size() >= 64) {
    uint64_t phoff = RdLE64(&timg[32]);
    uint32_t phnum = timg[56] | (timg[57] << 8);
    for (uint32_t i = 0; i < phnum && phoff + (i + 1) * 56 <= timg.size(); i++) {
      const uint8_t* ph = &timg[phoff + i * 56];
      if (RdLE32(ph) == 1) segs.push_back({RdLE64(ph + 16), RdLE64(ph + 8), RdLE64(ph + 32)});
    }
  }
  struct Sec { uint64_t va, size; std::string name, first_sym; };
  std::vector<Sec> secs;
  std::istringstream in(map);
  std::string line;
  bool in_text = false;
  while (std::getline(in, line)) {
    // lld writes "%16llx %16llx %8llx %5lld " (49 characters), then the
    // name indented by 0 (output section), 8 (input section) or 16 (symbol).
    if (line.size() < 50) continue;
    std::istringstream ls(line.substr(0, 48));
    std::string vma, lma, size, align;
    if (!(ls >> vma >> lma >> size >> align)) continue;
    std::string rest = line.substr(49);
    size_t ind = rest.find_first_not_of(' ');
    if (ind == std::string::npos) continue;
    std::string text = rest.substr(ind);
    uint64_t va = std::strtoull(vma.c_str(), nullptr, 16), sz = std::strtoull(size.c_str(), nullptr, 16);
    if (ind == 0) {
      in_text = text == ".text";
    } else if (in_text && ind == 8) {
      // "<file>:(<section>)"
      size_t a = text.rfind(":("), b = text.rfind(')');
      std::string sn = (a != std::string::npos && b != std::string::npos && b > a) ? text.substr(a + 2, b - a - 2) : "";
      secs.push_back({va, sz, sn, ""});
    } else if (in_text && ind == 16 && !secs.empty() && secs.back().first_sym.empty()) {
      secs.back().first_sym = text;
    }
  }
  if (secs.empty()) {
    *err = "symorder: no .text input sections in the map";
    return false;
  }
  std::vector<Bytes> chunks;
  std::vector<bool> hot;
  for (const Sec& s : secs) {
    Bytes c;
    for (const Seg& g : segs)
      if (s.va >= g.va && s.va + s.size <= g.va + g.sz) {
        uint64_t o = g.off + (s.va - g.va);
        if (o + s.size <= timg.size()) c.assign(timg.begin() + o, timg.begin() + o + s.size);
      }
    chunks.push_back(c);
    hot.push_back(s.name.rfind(".text.hot.", 0) == 0);
  }
  std::vector<int> ord = GreedyOrder(chunks, hot);
  std::vector<std::string> seen;
  out->clear();
  for (int i : ord) {
    const Sec& s = secs[i];
    std::string sym;
    static const char* kPre[] = {".text.hot.", ".text.unlikely.", ".text.startup.", ".text.exit.",
                                 ".text.split.", ".text."};
    for (const char* p : kPre)
      if (s.name.rfind(p, 0) == 0) {
        sym = s.name.substr(std::strlen(p));
        break;
      }
    if (sym.empty()) {
      // no usable suffix: the first symbol inside, if it looks like one
      const std::string& f = s.first_sym;
      bool ident = !f.empty() && (std::isalpha((unsigned char)f[0]) || f[0] == '_');
      for (char ch : f) ident = ident && (std::isalnum((unsigned char)ch) || ch == '_' || ch == '.' || ch == '$');
      if (ident) sym = f;
    }
    if (sym.empty() || std::find(seen.begin(), seen.end(), sym) != seen.end()) continue;
    seen.push_back(sym);
    *out += sym + "\n";
  }
  return true;
}

}  // namespace packer
