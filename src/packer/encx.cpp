// encx.cpp - which input sections of the program are compressor-only (w070).
//
// The decompressor-only cut (SPEC ch.13) needs the compressor-only code and
// read-only data in their own last segment.  With LTO the program is one
// LTRANS object (-flto-partition=one, kept with -save-temps), compiled with
// -ffunction-sections -fdata-sections: one input section per function and
// per data object, and every reference between them is a relocation.  So
// the reference graph is exact, and the split is computed, not hand-listed:
//  * roots: allocated sections that hold no code or data proper
//    (.init_array, .fini_array, ...) and every section that defines a
//    global or weak symbol (main; anything the startup files could call);
//  * entries: the sections defining the named entry functions (the
//    compressor's top-level functions, e.g. CompressE; a symbol matches its
//    name exactly or with a clone suffix ".xxx");
//  * D: everything reachable from the roots without entering an entry;
//  * E: everything reachable from the entries, minus D.
// The sections of E that are code or read-only data (.text*, .rodata*; not
// writable, name unique in the object) are renamed .encx.<name> by objcopy,
// which the --split linker script collects into .encoder_only.  Writable
// data of E stays where it is (a few hundred bytes).  By construction no
// section of D references a section of E except through an entry, and the
// only references to an entry come from D's dispatch (main, the generic
// mode): `pack guard ... --allow-to <entry sections>` checks the linked
// image independently.
//
// Decision (not in the spec): the spec hand-lists ~150 functions in its
// linker script; under LTO the function set changes with every inlining
// decision, so a hand list would rot.  The graph gives the largest correct
// cut for the chosen entries.
#include <algorithm>
#include <cstring>
#include <map>
#include <set>

#include "packer/packer.h"

namespace packer {

namespace {

uint16_t R16(const Bytes& b, size_t o) { return uint16_t(b[o] | (b[o + 1] << 8)); }
uint32_t R32(const Bytes& b, size_t o) { return uint32_t(R16(b, o)) | (uint32_t(R16(b, o + 2)) << 16); }
uint64_t R64(const Bytes& b, size_t o) { return uint64_t(R32(b, o)) | (uint64_t(R32(b, o + 4)) << 32); }

struct Sec {
  std::string name;
  uint32_t type = 0, link = 0, info = 0;
  uint64_t flags = 0, off = 0, size = 0;
};

bool StartsWith(const std::string& s, const char* p) { return s.compare(0, std::strlen(p), p) == 0; }

}  // namespace

bool EncoderSections(const Bytes& obj, const std::vector<std::string>& entries, const std::vector<std::string>& keep,
                     std::vector<std::string>* moved, std::vector<std::string>* entry_secs, std::string* report,
                     std::string* err) {
  moved->clear();
  entry_secs->clear();
  if (obj.size() < 64 || std::memcmp(obj.data(), "\x7f" "ELF", 4) != 0 || obj[4] != 2 || obj[5] != 1 ||
      R16(obj, 16) != 1) {
    *err = "encx: not an ELF64 little-endian relocatable object";
    return false;
  }
  const uint64_t shoff = R64(obj, 0x28);
  const uint32_t shentsize = R16(obj, 0x3a), shnum = R16(obj, 0x3c), shstrndx = R16(obj, 0x3e);
  if (shentsize != 64 || shnum == 0 || shstrndx >= shnum || shoff + uint64_t(shnum) * 64 > obj.size()) {
    *err = "encx: bad section header table";
    return false;
  }
  std::vector<Sec> secs(shnum);
  for (uint32_t i = 0; i < shnum; i++) {
    const size_t h = shoff + size_t(i) * 64;
    Sec& s = secs[i];
    s.type = R32(obj, h + 4);
    s.flags = R64(obj, h + 8);
    s.off = R64(obj, h + 24);
    s.size = R64(obj, h + 32);
    s.link = R32(obj, h + 40);
    s.info = R32(obj, h + 44);
    if (s.type != 8 && s.off + s.size > obj.size()) {
      *err = "encx: section outside the file";
      return false;
    }
  }
  auto cstr = [&](uint64_t tab, uint64_t tab_size, uint32_t o) -> std::string {
    if (o >= tab_size) return std::string();
    const char* p = reinterpret_cast<const char*>(obj.data() + tab + o);
    return std::string(p, strnlen(p, size_t(tab_size - o)));
  };
  for (uint32_t i = 0; i < shnum; i++)
    secs[i].name = cstr(secs[shstrndx].off, secs[shstrndx].size, R32(obj, shoff + size_t(i) * 64));
  uint32_t symtab = 0;
  for (uint32_t i = 0; i < shnum; i++)
    if (secs[i].type == 2) symtab = i;  // SHT_SYMTAB
  if (!symtab || secs[symtab].link >= shnum) {
    *err = "encx: no symbol table";
    return false;
  }
  struct Sym {
    std::string name;
    uint8_t bind;
    uint16_t shndx;
  };
  std::vector<Sym> syms;
  {
    const Sec& st = secs[symtab];
    const Sec& str = secs[st.link];
    for (uint64_t k = 0; k + 24 <= st.size; k += 24) {
      const size_t o = st.off + k;
      syms.push_back({cstr(str.off, str.size, R32(obj, o)), uint8_t(obj[o + 4] >> 4), R16(obj, o + 6)});
    }
  }
  auto defined = [&](uint16_t shn) { return shn > 0 && shn < 0xff00 && shn < shnum; };
  const uint64_t kWrite = 1, kAlloc = 2;
  // Reference graph between sections.
  std::vector<std::vector<uint32_t>> edges(shnum);
  for (uint32_t i = 0; i < shnum; i++) {
    const Sec& s = secs[i];
    if (s.type == 4 && s.info < shnum) {  // SHT_RELA: edges from the section it applies to
      for (uint64_t k = 0; k + 24 <= s.size; k += 24) {
        const uint64_t info = R64(obj, s.off + k + 8);
        const uint64_t si = info >> 32;
        if (si < syms.size() && defined(syms[si].shndx)) edges[s.info].push_back(syms[si].shndx);
      }
    } else if (s.type == 9) {  // SHT_REL (not produced for x86-64; refuse rather than guess)
      *err = "encx: SHT_REL section (only RELA is supported)";
      return false;
    } else if (s.type == 17) {  // SHT_GROUP: the members of a group stay together
      std::vector<uint32_t> mem;
      for (uint64_t k = 4; k + 4 <= s.size; k += 4) mem.push_back(R32(obj, s.off + k));
      for (uint32_t a : mem)
        for (uint32_t b : mem)
          if (a != b && a < shnum && b < shnum) edges[a].push_back(b);
    }
  }
  auto proper = [](const std::string& n) {
    static const char* const kP[] = {".text", ".rodata", ".data", ".bss", ".tdata", ".tbss",
                                     ".ldata", ".lrodata", ".lbss"};
    for (const char* p : kP) {
      const size_t l = std::strlen(p);
      if (n.compare(0, l, p) == 0 && (n.size() == l || n[l] == '.')) return true;
    }
    return false;
  };
  std::vector<char> root(shnum, 0), entry(shnum, 0);
  for (uint32_t i = 0; i < shnum; i++)
    if ((secs[i].flags & kAlloc) && !proper(secs[i].name)) root[i] = 1;
  for (const Sym& y : syms)
    if (defined(y.shndx) && (y.bind == 1 || y.bind == 2) && !y.name.empty()) root[y.shndx] = 1;
  std::string rep;
  auto matches = [](const std::string& y, const std::string& e) {
    return y == e || (y.size() > e.size() && y.compare(0, e.size(), e) == 0 && y[e.size()] == '.');
  };
  for (const std::string& e : entries) {
    int found = 0;
    for (const Sym& y : syms) {
      if (!defined(y.shndx)) continue;
      if (matches(y.name, e)) {
        if (root[y.shndx]) {
          *err = "encx: entry " + e + " is defined in a root section (" + secs[y.shndx].name + ")";
          return false;
        }
        if (!(secs[y.shndx].flags & 4)) {
          *err = "encx: entry " + y.name + " is not code";
          return false;
        }
        entry[y.shndx] = 1;
        found++;
      }
    }
    if (!found) {
      *err = "encx: entry " + e + " not found (inlined? mark it noinline)";
      return false;
    }
  }
  auto reach = [&](const std::vector<char>& start, const std::vector<char>& block) {
    std::vector<char> seen(shnum, 0);
    std::vector<uint32_t> todo;
    for (uint32_t i = 0; i < shnum; i++)
      if (start[i] && !block[i]) seen[i] = 1, todo.push_back(i);
    while (!todo.empty()) {
      const uint32_t a = todo.back();
      todo.pop_back();
      for (uint32_t b : edges[a])
        if (!seen[b] && !block[b]) seen[b] = 1, todo.push_back(b);
    }
    return seen;
  };
  const std::vector<char> none(shnum, 0);
  const std::vector<char> d = reach(root, entry);
  const std::vector<char> e = reach(entry, none);
  // keep: compressor-only functions that stay in .text with everything only they reach (the
  // compressor's per-byte loop: its code placement is part of the compression speed)
  std::vector<char> keep_root(shnum, 0);
  for (const std::string& k : keep) {
    int found = 0;
    for (const Sym& y : syms)
      if (defined(y.shndx) && matches(y.name, k)) keep_root[y.shndx] = 1, found++;
    if (!found) {
      *err = "encx: kept function " + k + " not found";
      return false;
    }
  }
  const std::vector<char> kept = reach(keep_root, d);
  uint64_t kept_hot = 0;
  std::map<std::string, int> count;
  for (const Sec& s : secs) count[s.name]++;
  uint64_t mv_text = 0, mv_ro = 0, kept_w = 0, kept_dup = 0, d_text = 0, d_ro = 0;
  size_t n_mv = 0;
  for (uint32_t i = 0; i < shnum; i++) {
    const Sec& s = secs[i];
    if (!(s.flags & kAlloc)) continue;
    if (d[i]) {
      if (StartsWith(s.name, ".text")) d_text += s.size;
      else if (StartsWith(s.name, ".rodata")) d_ro += s.size;
      continue;
    }
    if (!e[i]) continue;
    if (kept[i] && !entry[i]) {
      kept_hot += s.size;
      continue;
    }
    const bool text = s.name == ".text" || StartsWith(s.name, ".text.");
    const bool ro = s.name == ".rodata" || StartsWith(s.name, ".rodata.");
    if ((s.flags & kWrite) || !(text || ro)) {
      kept_w += s.size;
      continue;
    }
    if (count[s.name] != 1 || s.name == ".text" || s.name == ".rodata") {
      kept_dup += s.size;
      continue;
    }
    moved->push_back(s.name);
    if (entry[i]) entry_secs->push_back(s.name);
    n_mv++;
    (text ? mv_text : mv_ro) += s.size;
  }
  std::sort(moved->begin(), moved->end());
  std::sort(entry_secs->begin(), entry_secs->end());
  if (entry_secs->empty()) {
    *err = "encx: no entry section can be moved";
    return false;
  }
  char line[256];
  std::snprintf(line, sizeof line,
                "encx: %zu sections compressor-only: code %llu B, read-only data %llu B; kept: writable or other "
                "%llu B, shared name %llu B, kept in place %llu B; decompressor code %llu B, read-only data %llu B\n",
                n_mv, (unsigned long long)mv_text, (unsigned long long)mv_ro, (unsigned long long)kept_w,
                (unsigned long long)kept_dup, (unsigned long long)kept_hot, (unsigned long long)d_text, (unsigned long long)d_ro);
  rep += line;
  if (report) *report = rep;
  return true;
}

}  // namespace packer
