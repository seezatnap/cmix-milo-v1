// stub_link.cpp - building the two stub stages from their objects (SPEC
// ch.13 "build_packer.sh": stage-2 link and flat image, stage-1 assembly).
//
// Decision: the spec links stage 2 with gcc/ld and stage 1 with clang/lld
// and a linker script.  The dev machine has no ELF linker, and both stages
// are tiny, so the pack tool links them itself:
//  * stage 2: one freestanding translation unit, compiled with -fno-pic
//    -mcmodel=small to an ELF64 relocatable object; we lay out its alloc
//    sections at kS2Base (descriptor, entry section, other code, rodata,
//    data, bss) and apply R_X86_64_{64,32,32S,PC32,PLT32} relocations.
//  * stage 1: hand-written position-independent assembly (stub1.S); we take
//    its .text bytes and patch two immediates located by symbols.  The ELF
//    header and program header are generated here.
#include <cstring>
#include <map>

#include "packer/packer.h"
#include "packer/x86t.h"

namespace packer {

namespace {

struct Shdr {
  uint32_t name, type;
  uint64_t flags, addr, off, size;
  uint32_t link, info;
  uint64_t align, entsize;
};
struct Sym {
  std::string name;
  uint8_t info;
  uint16_t shndx;
  uint64_t value;
};

struct Obj {
  const Bytes* b;
  std::vector<Shdr> sh;
  std::vector<std::string> shname;
  std::vector<Sym> syms;
  int symtab = -1;
};

uint16_t Rd16(const uint8_t* p) { return uint16_t(p[0] | (p[1] << 8)); }

bool ParseObj(const Bytes& b, Obj* o, std::string* err) {
  o->b = &b;
  if (b.size() < 64 || std::memcmp(b.data(), "\x7f" "ELF", 4) != 0 || b[4] != 2 || b[5] != 1 ||
      Rd16(&b[16]) != 1 || Rd16(&b[18]) != 62) {
    *err = "object: not an ELF64 x86-64 relocatable file";
    return false;
  }
  uint64_t shoff = RdLE64(&b[40]);
  uint32_t shnum = Rd16(&b[60]), shstr = Rd16(&b[62]);
  if (shoff + uint64_t(shnum) * 64 > b.size() || shstr >= shnum) {
    *err = "object: bad section table";
    return false;
  }
  for (uint32_t i = 0; i < shnum; i++) {
    const uint8_t* p = &b[shoff + i * 64];
    Shdr s{RdLE32(p),          RdLE32(p + 4),      RdLE64(p + 8),      RdLE64(p + 16),
           RdLE64(p + 24),     RdLE64(p + 32),     RdLE32(p + 40),     RdLE32(p + 44),
           RdLE64(p + 48),     RdLE64(p + 56)};
    if (s.type != 8 && s.off + s.size > b.size()) {
      *err = "object: section outside file";
      return false;
    }
    o->sh.push_back(s);
  }
  const Shdr& ss = o->sh[shstr];
  for (auto& s : o->sh) o->shname.push_back(std::string((const char*)&b[ss.off + s.name]));
  for (uint32_t i = 0; i < shnum; i++)
    if (o->sh[i].type == 2) o->symtab = int(i);
  if (o->symtab >= 0) {
    const Shdr& st = o->sh[o->symtab];
    const Shdr& str = o->sh[st.link];
    for (uint64_t k = 0; k < st.size / 24; k++) {
      const uint8_t* p = &b[st.off + k * 24];
      Sym y;
      y.name = std::string((const char*)&b[str.off + RdLE32(p)]);
      y.info = p[4];
      y.shndx = Rd16(p + 6);
      y.value = RdLE64(p + 8);
      o->syms.push_back(y);
    }
  }
  return true;
}

bool IsDroppable(const std::string& n) {
  return n == ".eh_frame" || n.rfind(".note", 0) == 0 || n == ".comment";
}

}  // namespace

bool LinkStage2(const Bytes& obj, Stage2* out, std::string* err) {
  Obj o;
  if (!ParseObj(obj, &o, err)) return false;
  if (o.symtab < 0) {
    *err = "stage 2: no symbol table";
    return false;
  }
  int entry_sec = -1;
  uint64_t entry_val = 0;
  for (auto& y : o.syms)
    if (y.name == "s2_entry" && y.shndx != 0 && y.shndx < 0xff00) {
      entry_sec = y.shndx;
      entry_val = y.value;
    }
  if (entry_sec < 0) {
    *err = "stage 2: no s2_entry";
    return false;
  }
  if (entry_val != 0) {
    *err = "stage 2: s2_entry must start its section (use a section attribute)";
    return false;
  }
  // Classify alloc sections.
  std::vector<int> text, ro, data, bss;
  for (size_t i = 0; i < o.sh.size(); i++) {
    const Shdr& s = o.sh[i];
    if (!(s.flags & 2) || s.size == 0) continue;
    if (IsDroppable(o.shname[i])) continue;
    if (s.type == 14 || s.type == 15 || s.type == 16) {
      *err = "stage 2: init/fini arrays are not supported (" + o.shname[i] + ")";
      return false;
    }
    if (s.type == 8) bss.push_back(int(i));
    else if (s.type != 1) {
      *err = "stage 2: unsupported alloc section " + o.shname[i];
      return false;
    } else if (s.flags & 4) {
      if (int(i) != entry_sec) text.push_back(int(i));
    } else if (s.flags & 1) data.push_back(int(i));
    else ro.push_back(int(i));
  }
  text.insert(text.begin(), entry_sec);
  std::vector<uint64_t> addr(o.sh.size(), 0);
  std::vector<bool> placed(o.sh.size(), false);
  uint64_t cur = kS2DescLen;
  auto place = [&](const std::vector<int>& v) {
    for (int i : v) {
      uint64_t al = o.sh[i].align ? o.sh[i].align : 1;
      cur = (cur + al - 1) / al * al;
      addr[i] = kS2Base + cur;
      placed[i] = true;
      cur += o.sh[i].size;
    }
  };
  if (o.sh[entry_sec].align > 16) {
    *err = "stage 2: entry section alignment > 16";
    return false;
  }
  place(text);
  if (addr[entry_sec] != kS2Base + kS2DescLen) {
    *err = "stage 2: entry not at offset 16";
    return false;
  }
  uint64_t code_len = cur;
  place(ro);
  place(data);
  uint64_t file_len = cur;
  place(bss);
  uint64_t mem_len = (cur + 4095) & ~uint64_t(4095);
  if (file_len > (1u << 22)) {
    *err = "stage 2: too large";
    return false;
  }
  Bytes img(file_len, 0);
  for (size_t i = 0; i < o.sh.size(); i++)
    if (placed[i] && o.sh[i].type == 1)
      std::memcpy(&img[addr[i] - kS2Base], &obj[o.sh[i].off], o.sh[i].size);
  // Relocations.
  for (size_t r = 0; r < o.sh.size(); r++) {
    const Shdr& rs = o.sh[r];
    if (rs.type == 9) {
      *err = "stage 2: REL relocations not supported";
      return false;
    }
    if (rs.type != 4) continue;
    int tgt = int(rs.info);
    if (!placed[tgt]) {
      if (IsDroppable(o.shname[tgt]) || !(o.sh[tgt].flags & 2)) continue;
      *err = "stage 2: relocation against an unplaced section";
      return false;
    }
    for (uint64_t k = 0; k < rs.size / 24; k++) {
      const uint8_t* p = &obj[rs.off + k * 24];
      uint64_t off = RdLE64(p), info = RdLE64(p + 8);
      int64_t add = int64_t(RdLE64(p + 16));
      uint32_t type = uint32_t(info), si = uint32_t(info >> 32);
      if (si >= o.syms.size()) {
        *err = "stage 2: bad symbol index";
        return false;
      }
      const Sym& y = o.syms[si];
      uint64_t S;
      if (y.shndx == 0xfff1) S = y.value;
      else if (y.shndx == 0 || y.shndx >= o.sh.size() || !placed[y.shndx]) {
        *err = "stage 2: undefined or unplaced symbol '" + y.name + "'";
        return false;
      } else S = addr[y.shndx] + y.value;
      uint64_t P = addr[tgt] + off;
      uint8_t* w = &img[addr[tgt] - kS2Base + off];
      if (o.sh[tgt].type == 8) {
        *err = "stage 2: relocation in bss";
        return false;
      }
      int64_t v;
      switch (type) {
        case 1:  // R_X86_64_64
          WrLE32(w, uint32_t(S + add));
          WrLE32(w + 4, uint32_t((S + add) >> 32));
          break;
        case 2:  // PC32
        case 4:  // PLT32 (direct call: no PLT in a static image)
          v = int64_t(S) + add - int64_t(P);
          if (v != int32_t(v)) {
            *err = "stage 2: PC32 overflow";
            return false;
          }
          WrLE32(w, uint32_t(v));
          break;
        case 10:  // R_X86_64_32
          v = int64_t(S) + add;
          if (v < 0 || v > 0xFFFFFFFFll) {
            *err = "stage 2: R_X86_64_32 overflow";
            return false;
          }
          WrLE32(w, uint32_t(v));
          break;
        case 11:  // R_X86_64_32S
          v = int64_t(S) + add;
          if (v != int32_t(v)) {
            *err = "stage 2: R_X86_64_32S overflow";
            return false;
          }
          WrLE32(w, uint32_t(v));
          break;
        default:
          *err = "stage 2: unsupported relocation type " + std::to_string(type) +
                 " (compile with -fno-pic -mcmodel=small)";
          return false;
      }
    }
  }
  WrLE32(&img[0], uint32_t(file_len));
  WrLE32(&img[4], uint32_t(code_len));
  WrLE32(&img[8], uint32_t(mem_len));
  WrLE32(&img[12], 0);
  out->flat = img;
  out->code_len = uint32_t(code_len);
  out->mem_len = uint32_t(mem_len);
  return true;
}

bool LoadStage1(const Bytes& obj, Stage1Code* out, std::string* err) {
  Obj o;
  if (!ParseObj(obj, &o, err)) return false;
  int text = -1;
  for (size_t i = 0; i < o.sh.size(); i++)
    if (o.shname[i] == ".text") text = int(i);
  if (text < 0) {
    *err = "stage 1: no .text";
    return false;
  }
  for (size_t i = 0; i < o.sh.size(); i++) {
    if ((o.sh[i].type == 4 || o.sh[i].type == 9) && int(o.sh[i].info) == text && o.sh[i].size) {
      *err = "stage 1: .text has relocations (code must be self-contained)";
      return false;
    }
    if ((o.sh[i].flags & 2) && o.sh[i].size && int(i) != text && !IsDroppable(o.shname[i])) {
      *err = "stage 1: unexpected alloc section " + o.shname[i];
      return false;
    }
  }
  const Shdr& t = o.sh[text];
  out->code.assign(obj.begin() + t.off, obj.begin() + t.off + t.size);
  bool a = false, b = false;
  for (auto& y : o.syms) {
    if (y.shndx != text) continue;
    // Labels sit right behind the imm32 they name.
    if (y.name == "patch_maplen_end" && y.value >= 4) { out->patch_maplen = uint32_t(y.value - 4); a = true; }
    if (y.name == "patch_s2end_end" && y.value >= 4) { out->patch_s2end = uint32_t(y.value - 4); b = true; }
  }
  if (!a || !b || out->patch_maplen + 4 > t.size || out->patch_s2end + 4 > t.size ||
      RdLE32(&out->code[out->patch_maplen]) != 0x11111111u ||
      RdLE32(&out->code[out->patch_s2end]) != 0x22222222u) {
    *err = "stage 1: patch symbols missing";
    return false;
  }
  return true;
}

bool BuildStage1(const Stage1Code* code, const Stage2* s2, const boot::Models& m, Bytes* out,
                 std::string* err) {
  Bytes blob, c;
  Stage2 s2p;
  if (s2) {
    s2p = *s2;
    if (s2p.flat.size() < kS2DescLen || s2p.profile > 3) {
      *err = "stage 1: bad stage 2 or profile";
      return false;
    }
    WrLE32(&s2p.flat[12], s2p.profile);
    s2 = &s2p;
  }
  if (code && s2) {
    blob = BootCompress(s2->flat, m);
    // Verify the boot round trip before writing anything (SPEC `boot`).
    Bytes back;
    if (!BootDecompress(blob.data(), blob.size(), s2->flat.size(), m, &back) || back != s2->flat) {
      *err = "stage 1: boot coder round trip failed";
      return false;
    }
    c = code->code;
    WrLE32(&c[code->patch_maplen], s2->mem_len + (8u << 20));
    WrLE32(&c[code->patch_s2end], kS2Base + uint32_t(s2->flat.size()));
  } else if (code || s2) {
    *err = "stage 1: need both code and stage 2 (or neither for a bare container)";
    return false;
  }
  Bytes f(kBlobOff, 0);
  f.insert(f.end(), blob.begin(), blob.end());
  f.insert(f.end(), c.begin(), c.end());
  uint64_t total = f.size();
  uint8_t* e = f.data();
  static const uint8_t ident[16] = {0x7f, 'E', 'L', 'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  std::memcpy(e, ident, 16);
  e[16] = 2;      // ET_EXEC
  e[18] = 62;     // EM_X86_64
  e[20] = 1;      // EV_CURRENT
  uint64_t entry = kS1Base + kBlobOff + blob.size();
  WrLE32(e + 24, uint32_t(entry));
  e[32] = 64;     // e_phoff
  e[52] = 64;     // e_ehsize
  e[54] = 56;     // e_phentsize
  e[56] = 1;      // e_phnum
  uint8_t* p = e + 64;
  p[0] = 1;       // PT_LOAD
  p[4] = 7;       // RWX
  WrLE32(p + 16, kS1Base);  // p_vaddr
  WrLE32(p + 24, kS1Base);  // p_paddr
  WrLE32(p + 32, uint32_t(total));
  WrLE32(p + 40, uint32_t(total));
  WrLE32(p + 48, 0x1000);
  for (int i = 0; i < boot::kModels; i++) {
    e[kModelsOff + i] = m.mask[i];
    e[kModelsOff + 9 + i] = m.weight[i];
  }
  *out = f;
  return true;
}

bool ExtractStage2(const Bytes& pkg, Stage2* out, bool* bare, std::string* err) {
  if (pkg.size() < kBlobOff) {
    *err = "stage 1: too short";
    return false;
  }
  uint64_t entry = RdLE64(&pkg[24]);
  if (entry < kS1Base + kBlobOff || entry - kS1Base > pkg.size()) {
    *err = "stage 1: bad entry point";
    return false;
  }
  uint64_t blob_end = entry - kS1Base;
  *bare = blob_end == kBlobOff;
  out->flat.clear();
  out->code_len = out->mem_len = 0;
  if (*bare) return true;
  boot::Models m;
  for (int i = 0; i < boot::kModels; i++) {
    m.mask[i] = pkg[kModelsOff + i];
    m.weight[i] = pkg[kModelsOff + 9 + i];
  }
  const uint8_t* src = &pkg[kBlobOff];
  size_t slen = blob_end - kBlobOff;
  Bytes d;
  if (!BootDecompress(src, slen, kS2DescLen, m, &d)) {
    *err = "stage 2: descriptor decode failed";
    return false;
  }
  uint32_t flen = RdLE32(&d[0]), clen = RdLE32(&d[4]), mlen = RdLE32(&d[8]);
  if (flen < kS2DescLen || flen > (1u << 22) || clen > flen || mlen < flen) {
    *err = "stage 2: bad descriptor";
    return false;
  }
  if (!BootDecompress(src, slen, flen, m, &out->flat)) {
    *err = "stage 2: decode failed";
    return false;
  }
  out->code_len = clen;
  out->mem_len = mlen;
  out->profile = RdLE32(&out->flat[12]);
  if (out->profile > 3) {
    *err = "stage 2: unknown model profile";
    return false;
  }
  return true;
}

}  // namespace packer
