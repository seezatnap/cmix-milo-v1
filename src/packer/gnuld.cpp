// gnuld.cpp - GNU ld (bfd) support for the packed build (SPEC ch.13
// "Building the packed program", "symorder.py", "The decompressor-only cut
// and its guard"), adapted to the toolchain of the test host: gcc + GNU ld
// 2.42, no lld.
//
//  * ParseGnuMap: the -Map output of GNU ld ("Linker script and memory map").
//  * Function ordering: GNU ld 2.42 has no --symbol-ordering-file, so the
//    order is applied as explicit input-section patterns at the head of the
//    .text output section of a copy of the default linker script.  Units
//    are input section NAMES (.text.<mangled> with -ffunction-sections).
//  * Encoder split: an output section .encoder_only placed after .bss at a
//    page boundary.  bfd starts a new segment for a section with contents
//    behind one without (.bss), so it becomes the last file-backed PT_LOAD,
//    R+X, ending at the end of the stripped file - what FindSplit wants.
//    Decision: the marked input sections are named ".encx.text*",
//    ".encx.rodata*" (not the spec's ".text.enc_only"), because the default
//    .text rule "*(.text .text.*)" comes first in the script and would
//    capture any ".text.*" name (first match wins in GNU ld scripts).
//  * Guard: a conservative closure check instead of the spec's reachability
//    analysis: no reference from outside the block into it (direct calls/
//    jumps, RIP-relative operands, absolute imm32/disp32 in code, aligned
//    8-byte words in data), except from allow-listed functions (the mode
//    dispatch, e.g. main) and to allow-listed symbols (the no-args vector).
//    Stricter than reachability (it also flags references from functions
//    the decompressor never runs), never weaker except where the linear
//    disassembly misparses data embedded in code.
#include <algorithm>
#include <cctype>
#include <cstring>
#include <map>
#include <sstream>

#include "packer/packer.h"
#include "packer/x86t.h"

namespace packer {

namespace {

bool IsHex(const std::string& t) {
  return t.size() > 2 && t[0] == '0' && t[1] == 'x' &&
         std::all_of(t.begin() + 2, t.end(), [](char c) { return std::isxdigit((unsigned char)c); });
}
uint64_t Hex(const std::string& t) { return std::strtoull(t.c_str() + 2, nullptr, 16); }

std::vector<std::string> Tok(const std::string& l) {
  std::istringstream is(l);
  std::vector<std::string> v;
  std::string t;
  while (is >> t) v.push_back(t);
  return v;
}

struct Seg {
  uint64_t va, off, sz;
  uint32_t flags;
};
std::vector<Seg> Segs(const Bytes& img) {
  std::vector<Seg> s;
  if (img.size() < 64) return s;
  uint64_t phoff = RdLE64(&img[32]);
  uint32_t phnum = img[56] | (img[57] << 8);
  for (uint32_t i = 0; i < phnum && phoff + (i + 1) * 56ull <= img.size(); i++) {
    const uint8_t* ph = &img[phoff + i * 56];
    if (RdLE32(ph) == 1) s.push_back({RdLE64(ph + 16), RdLE64(ph + 8), RdLE64(ph + 32), RdLE32(ph + 4)});
  }
  return s;
}
bool VaToOff(const std::vector<Seg>& s, uint64_t va, uint64_t n, uint64_t* off) {
  for (const Seg& g : s)
    if (va >= g.va && va + n <= g.va + g.sz) {
      *off = g.off + (va - g.va);
      return true;
    }
  return false;
}

}  // namespace

bool ParseGnuMap(const std::string& map, std::vector<MapSec>* out, std::string* err) {
  out->clear();
  std::istringstream in(map);
  std::string line, outsec, pending;
  bool started = false;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (!started) {
      started = line.rfind("Linker script and memory map", 0) == 0;
      continue;
    }
    if (line.empty()) continue;
    std::vector<std::string> t = Tok(line);
    if (t.empty()) continue;
    if (line[0] != ' ') {
      // output section ".name [0xaddr 0xsize]" or other directives
      pending.clear();
      outsec = line[0] == '.' ? t[0] : "";
      continue;
    }
    if (line.size() > 1 && line[1] != ' ') {
      if (line[1] == '*') continue;  // "*(pattern)" and "*fill*"
      // input section: " .name 0xaddr 0xsize file" or " .name" + next line
      if (t.size() >= 4 && IsHex(t[1]) && IsHex(t[2])) {
        std::string file = line.substr(line.find(t[2]) + t[2].size());
        file.erase(0, file.find_first_not_of(' '));
        out->push_back({outsec, t[0], Hex(t[1]), Hex(t[2]), file, ""});
        pending.clear();
      } else if (t.size() == 1) {
        pending = t[0];
      }
      continue;
    }
    // indented line: continuation of a long input-section name, or symbol
    if (!pending.empty() && t.size() >= 3 && IsHex(t[0]) && IsHex(t[1])) {
      std::string file = line.substr(line.find(t[1]) + t[1].size());
      file.erase(0, file.find_first_not_of(' '));
      out->push_back({outsec, pending, Hex(t[0]), Hex(t[1]), file, ""});
      pending.clear();
      continue;
    }
    pending.clear();
    // symbol: "<16 spaces>0xaddr<spaces>name" (the name may be demangled and
    // contain spaces); assignments ("x = .", PROVIDE (...)) are skipped.
    if (t.size() >= 2 && IsHex(t[0]) && !IsHex(t[1]) && line.find(" = ") == std::string::npos &&
        t[1].rfind("PROVIDE", 0) != 0 && !out->empty()) {
      MapSec& s = out->back();
      uint64_t a = Hex(t[0]);
      std::string name = line.substr(line.find(t[0]) + t[0].size());
      name.erase(0, name.find_first_not_of(' '));
      if (s.first_sym.empty() && a >= s.va && a <= s.va + s.size) s.first_sym = name;
    }
  }
  if (!started) {
    *err = "map: no \"Linker script and memory map\" part (not a GNU ld map?)";
    return false;
  }
  return true;
}

bool SectionOrderFromGnuMap(const Bytes& timg, const std::string& map, std::vector<std::string>* order,
                            std::string* err) {
  std::vector<MapSec> ms;
  if (!ParseGnuMap(map, &ms, err)) return false;
  std::vector<Seg> segs = Segs(timg);
  order->clear();
  // Two chains: .text, and (split link, w070) the .encoder_only block, whose
  // ".encx.text.*" names MakeLdScript puts at the head of that section.
  static const char* const kOut[2][2] = {{".text", ".text."}, {".encoder_only", ".encx.text."}};
  for (int pass = 0; pass < 2; pass++) {
    const std::string outsec = kOut[pass][0], prefix = kOut[pass][1];
    std::map<std::string, int> count;
    for (const MapSec& s : ms)
      if (s.outsec == outsec) count[s.name]++;
    std::vector<const MapSec*> units;
    std::vector<Bytes> chunks;
    std::vector<bool> hot;
    for (const MapSec& s : ms) {
      // Only names that select exactly one input section can be ordered.
      if (s.outsec != outsec || s.size == 0 || s.name.rfind(prefix, 0) != 0 || count[s.name] != 1) continue;
      uint64_t off;
      Bytes c;
      if (VaToOff(segs, s.va, s.size, &off) && off + s.size <= timg.size())
        c.assign(timg.begin() + off, timg.begin() + off + s.size);
      units.push_back(&s);
      chunks.push_back(c);
      hot.push_back(s.name.rfind(".text.hot.", 0) == 0);
    }
    if (units.empty() && pass == 0) {
      *err = "symorder: no orderable .text.* input sections (compile with -ffunction-sections)";
      return false;
    }
    if (!units.empty())
      for (int i : GreedyOrder(chunks, hot)) order->push_back(units[i]->name);
  }
  return true;
}

bool MakeLdScript(const std::string& def, const std::vector<std::string>& order, bool split,
                  std::string* out, std::string* err) {
  // `ld --verbose` wraps the script in lines of '='.
  std::string s = def;
  size_t a = s.find("\n=====");
  if (a != std::string::npos) {
    size_t b = s.find('\n', a + 1);
    size_t e = s.find("\n=====", b);
    if (b != std::string::npos && e != std::string::npos) s = s.substr(b + 1, e - b);
  }
  // .text output section: "  .text           :" followed by "  {".
  size_t t = std::string::npos;
  for (size_t p = s.find(".text"); p != std::string::npos; p = s.find(".text", p + 1)) {
    size_t ls = s.rfind('\n', p);
    ls = ls == std::string::npos ? 0 : ls + 1;
    if (s.find_first_not_of(" \t", ls) != p) continue;
    size_t q = p + 5;
    while (q < s.size() && (s[q] == ' ' || s[q] == '\t')) q++;
    if (q < s.size() && s[q] == ':') {
      t = s.find('{', q);
      break;
    }
  }
  if (t == std::string::npos) {
    *err = "ldscript: no .text output section in the default script";
    return false;
  }
  std::string ins = "\n    /* function order (pack symorder) */\n", eins;
  for (const std::string& n : order) (n.rfind(".encx.", 0) == 0 ? eins : ins) += "    *(" + n + ")\n";
  if (!eins.empty() && !split) {
    *err = "ldscript: the order names .encx.* sections but the script has no --split";
    return false;
  }
  s.insert(t + 1, ins);
  if (split) {
    size_t e = s.find("_end = .;");
    if (e == std::string::npos) {
      *err = "ldscript: no \"_end = .;\" in the default script";
      return false;
    }
    size_t le = s.find('\n', e);
    s.insert(le + 1,
             "  /* encoder-only block: last file-backed PT_LOAD (R+X), cut by the packer */\n"
             "  . = ALIGN(CONSTANT (MAXPAGESIZE));\n"
             "  .encoder_only :\n"
             "  {\n" + eins +
             "    *(.encx.text .encx.text.*)\n"
             "    *(.encx.rodata .encx.rodata.*)\n"
             "  }\n");
  }
  *out = s;
  return true;
}

bool CutGuard(const Bytes& img, const std::string& map, const std::vector<std::string>& allow_from,
              const std::vector<std::string>& allow_to, std::string* report, std::string* err) {
  std::vector<MapSec> ms;
  if (!ParseGnuMap(map, &ms, err)) return false;
  uint64_t blo = 0, bhi = 0;
  {
    std::istringstream in(map);
    std::string line;
    bool started = false;
    std::string pend;
    while (std::getline(in, line)) {
      if (!started) {
        started = line.rfind("Linker script and memory map", 0) == 0;
        continue;
      }
      std::vector<std::string> t = Tok(line);
      if (!line.empty() && line[0] == '.' && !t.empty() && t[0] == ".encoder_only") {
        if (t.size() >= 3 && IsHex(t[1]) && IsHex(t[2])) {
          blo = Hex(t[1]);
          bhi = blo + Hex(t[2]);
        } else {
          pend = ".encoder_only";
        }
      } else if (!pend.empty() && t.size() >= 2 && IsHex(t[0]) && IsHex(t[1])) {
        blo = Hex(t[0]);
        bhi = blo + Hex(t[1]);
        pend.clear();
      }
    }
  }
  if (bhi <= blo) {
    *err = "guard: no non-empty .encoder_only output section in the map";
    return false;
  }
  // Owner of an address: the input section containing it.
  std::vector<const MapSec*> by_va;
  for (const MapSec& s : ms)
    if (s.size) by_va.push_back(&s);
  std::sort(by_va.begin(), by_va.end(), [](const MapSec* a, const MapSec* b) { return a->va < b->va; });
  auto owner = [&](uint64_t va) -> const MapSec* {
    auto it = std::upper_bound(by_va.begin(), by_va.end(), va,
                               [](uint64_t v, const MapSec* s) { return v < s->va; });
    if (it == by_va.begin()) return nullptr;
    --it;
    return va < (*it)->va + (*it)->size ? *it : nullptr;
  };
  // Output sections (for addresses no input section covers: linker-made
  // contents such as .dynamic, .got, .plt).
  std::vector<std::pair<std::pair<uint64_t, uint64_t>, std::string>> outs;
  {
    std::istringstream in(map);
    std::string line, pend;
    bool started = false;
    while (std::getline(in, line)) {
      if (!started) {
        started = line.rfind("Linker script and memory map", 0) == 0;
        continue;
      }
      std::vector<std::string> t = Tok(line);
      if (!line.empty() && line[0] == '.' && !t.empty()) {
        if (t.size() >= 3 && IsHex(t[1]) && IsHex(t[2])) outs.push_back({{Hex(t[1]), Hex(t[1]) + Hex(t[2])}, t[0]});
        else pend = t[0];
      } else if (!pend.empty() && t.size() >= 2 && IsHex(t[0]) && IsHex(t[1]) && line[0] == ' ') {
        outs.push_back({{Hex(t[0]), Hex(t[0]) + Hex(t[1])}, pend});
        pend.clear();
      } else {
        pend.clear();
      }
    }
  }
  auto label_va = [&](uint64_t va) {
    const MapSec* s = owner(va);
    if (s) return s->name + (s->first_sym.empty() ? "" : " (" + s->first_sym + ")");
    for (auto& o : outs)
      if (va >= o.first.first && va < o.first.second) return o.second + " (linker-made)";
    char b[64];
    std::snprintf(b, sizeof b, "0x%llx (no section)", (unsigned long long)va);
    return std::string(b);
  };
  // Allowed targets: symbols named in allow_to resolve through the map.
  std::vector<std::pair<uint64_t, uint64_t>> ok_to;
  for (const MapSec& s : ms)
    for (const std::string& a : allow_to)
      if (s.first_sym == a || s.name == a) ok_to.push_back({s.va, s.va + s.size});
  auto allowed = [&](const MapSec* src, uint64_t tgt) {
    for (auto& r : ok_to)
      if (tgt >= r.first && tgt < r.second) return true;
    if (!src) return false;
    for (const std::string& a : allow_from)
      if (src->first_sym == a || src->name == a || src->name == ".text." + a) return true;
    return false;
  };
  std::vector<Seg> segs = Segs(img);
  // The ELF and program headers are loaded too (first segment), and the
  // block's own program header holds its address: not a reference.
  const uint64_t hdr_end = PhdrEnd(img.data(), img.size());
  std::map<std::string, std::string> viol;  // "src -> tgt" -> kind
  size_t allowed_refs = 0;
  auto add = [&](uint64_t src_va, uint64_t tgt, const char* kind) {
    if (tgt < blo || tgt >= bhi || (src_va >= blo && src_va < bhi)) return;
    const MapSec* src = owner(src_va);
    if (allowed(src, tgt)) {
      allowed_refs++;
      return;
    }
    viol[label_va(src_va) + " -> " + label_va(tgt)] = kind;
  };
  for (const Seg& g : segs) {
    uint64_t end = std::min<uint64_t>(g.off + g.sz, img.size());
    if (g.flags & 1) {
      X86Parser p;
      p.Reset();
      for (uint64_t i = g.off; i < end; i++) {
        p.Step(img[i]);
        if (i + 5 > end || p.idx != 0 || p.fsize != 4) continue;
        uint64_t f = i + 1;
        if (f < hdr_end) continue;
        uint32_t v = RdLE32(&img[f]);
        uint64_t fva = g.va + (f - g.off);
        uint32_t tail;
        if (p.RelField(&tail)) {
          uint64_t tgt = fva + 4 + tail + uint64_t(int64_t(int32_t(v)));
          add(fva, tgt, "rel32 call/jump/RIP");
        } else if (p.role == kRoleImm || p.role == kRoleDisp) {
          add(fva, v, "absolute imm32/disp32");
        }
      }
    } else {
      for (uint64_t o = (g.off + 7) & ~7ull; o + 8 <= end; o += 8)
        if (o >= hdr_end) add(g.va + (o - g.off), RdLE64(&img[o]), "data pointer");
    }
  }
  std::ostringstream r;
  char buf[96];
  std::snprintf(buf, sizeof buf, "guard: block [0x%llx, 0x%llx), %zu allowed references\n",
                (unsigned long long)blo, (unsigned long long)bhi, allowed_refs);
  r << buf;
  for (auto& v : viol) r << "VIOLATION " << v.first << "  [" << v.second << "]\n";
  r << (viol.empty() ? "guard: clean\n" : "guard: FAILED\n");
  *report = r.str();
  return viol.empty();
}

}  // namespace packer
