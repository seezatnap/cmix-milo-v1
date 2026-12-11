// macho.cpp - test material: wrap an x86-64 Mach-O executable into a
// synthetic ELF64 image (see packer.h MachoToElf).  The dev machine has no
// x86-64 Linux linker, but `clang -arch x86_64` produces real x86-64 SysV
// machine code; keeping every segment's virtual address makes the address
// transform and the jump-target model see realistic absolute addresses.
//
// Output layout (file offsets congruent to vaddr mod 4 KiB, like a loader
// would require):  ELF header + program headers | __text head (R+X) |
// rest of __TEXT (R) | other segments except __LINKEDIT | __text tail (R+X,
// the stand-in for the encoder-only block, last in the file).
#include <cstring>

#include "packer/packer.h"
#include "packer/x86t.h"

namespace packer {

namespace {
struct Seg {
  uint64_t vaddr, foff, fsize;  // source (Mach-O) file range
  uint32_t flags;               // ELF p_flags
};
}  // namespace

bool MachoToElf(const Bytes& m, double tail_frac, Bytes* elf, std::string* err) {
  if (m.size() < 32 || RdLE32(&m[0]) != 0xFEEDFACFu || RdLE32(&m[4]) != 0x01000007u) {
    *err = "macho: not an x86-64 Mach-O 64 file";
    return false;
  }
  uint32_t ncmds = RdLE32(&m[16]);
  size_t off = 32;
  uint64_t text_addr = 0, text_size = 0, text_off = 0;
  uint64_t tseg_vaddr = 0, tseg_foff = 0, tseg_fsize = 0;
  std::vector<Seg> others;
  for (uint32_t c = 0; c < ncmds; c++) {
    if (off + 8 > m.size()) break;
    uint32_t cmd = RdLE32(&m[off]), sz = RdLE32(&m[off + 4]);
    if (sz < 8 || off + sz > m.size()) {
      *err = "macho: bad load command";
      return false;
    }
    if (cmd == 0x19) {
      char name[17] = {0};
      std::memcpy(name, &m[off + 8], 16);
      uint64_t va = RdLE64(&m[off + 24]), fo = RdLE64(&m[off + 40]), fs = RdLE64(&m[off + 48]);
      uint32_t initprot = RdLE32(&m[off + 60]), nsect = RdLE32(&m[off + 64]);
      if (!std::strcmp(name, "__TEXT")) {
        tseg_vaddr = va;
        tseg_foff = fo;
        tseg_fsize = fs;
        for (uint32_t s = 0; s < nsect; s++) {
          size_t so = off + 72 + s * 80;
          char sn[17] = {0};
          std::memcpy(sn, &m[so], 16);
          if (!std::strcmp(sn, "__text")) {
            text_addr = RdLE64(&m[so + 32]);
            text_size = RdLE64(&m[so + 40]);
            text_off = RdLE32(&m[so + 48]);
          }
        }
      } else if (std::strcmp(name, "__LINKEDIT") != 0 && fs > 0) {
        uint32_t fl = 0;
        if (initprot & 1) fl |= 4;
        if (initprot & 2) fl |= 2;
        if (initprot & 4) fl |= 1;
        others.push_back({va, fo, fs, fl});
      }
    }
    off += sz;
  }
  if (!text_size || text_off + text_size > m.size() || tseg_foff + tseg_fsize > m.size()) {
    *err = "macho: no __text";
    return false;
  }
  uint64_t head = uint64_t(double(text_size) * (1.0 - tail_frac)) & ~uint64_t(15);
  if (head > text_size) head = text_size;
  std::vector<Seg> segs;
  segs.push_back({text_addr, text_off, head, 5});
  uint64_t rest_off = text_off + text_size;
  uint64_t tseg_end = tseg_foff + tseg_fsize;
  if (rest_off < tseg_end)
    segs.push_back({tseg_vaddr + (rest_off - tseg_foff), rest_off, tseg_end - rest_off, 4});
  for (auto& s : others) segs.push_back(s);
  if (head < text_size) segs.push_back({text_addr + head, text_off + head, text_size - head, 5});
  uint32_t nph = uint32_t(segs.size());
  uint64_t pos = 64 + 56 * uint64_t(nph);
  std::vector<uint64_t> eoff;
  for (auto& s : segs) {
    // smallest offset >= pos congruent to vaddr mod 4096
    uint64_t want = s.vaddr & 4095;
    uint64_t o = (pos & ~uint64_t(4095)) | want;
    if (o < pos) o += 4096;
    eoff.push_back(o);
    pos = o + s.fsize;
  }
  elf->assign(pos, 0);
  uint8_t* e = elf->data();
  static const uint8_t ident[16] = {0x7f, 'E', 'L', 'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  std::memcpy(e, ident, 16);
  e[16] = 2;
  e[18] = 62;
  e[20] = 1;
  WrLE32(e + 24, uint32_t(text_addr));
  WrLE32(e + 28, uint32_t(text_addr >> 32));
  e[32] = 64;
  e[52] = 64;
  e[54] = 56;
  e[56] = uint8_t(nph);
  for (uint32_t i = 0; i < nph; i++) {
    uint8_t* p = e + 64 + 56 * i;
    const Seg& s = segs[i];
    p[0] = 1;
    p[4] = uint8_t(s.flags);
    WrLE32(p + 8, uint32_t(eoff[i]));
    WrLE32(p + 16, uint32_t(s.vaddr));
    WrLE32(p + 20, uint32_t(s.vaddr >> 32));
    WrLE32(p + 24, uint32_t(s.vaddr));
    WrLE32(p + 28, uint32_t(s.vaddr >> 32));
    WrLE32(p + 32, uint32_t(s.fsize));
    WrLE32(p + 40, uint32_t(s.fsize));
    WrLE32(p + 48, 0x1000);
    std::memcpy(e + eoff[i], &m[s.foff], s.fsize);
  }
  return true;
}

}  // namespace packer
