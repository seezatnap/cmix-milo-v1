// x86t.h - ELF code ranges and the exact x86-64 address transform
// (SPEC ch.13 "The address transform", "Code ranges").  Freestanding.
//
// Forward: every rel32 of a RIP-relative operand, of E8/E9 and of 0F 8x is
// replaced by (rel32 + end + (vaddr - offset)) mod 2^32, i.e. the absolute
// virtual address it refers to; inverse subtracts the same quantity.  The
// parser never depends on field values, so walking transformed bytes finds
// the same fields and the inverse is the same walk with the other sign.
#pragma once
#include <stdint.h>
#include <stddef.h>

#include "packer/x86p.h"

namespace packer {

struct CodeRange {
  uint32_t lo, hi;   // file offsets [lo, hi)
  uint32_t delta;    // vaddr - offset (mod 2^32)
};

enum { kMaxRanges = 8 };

static inline uint32_t RdLE32(const uint8_t* p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
static inline uint64_t RdLE64(const uint8_t* p) {
  return uint64_t(RdLE32(p)) | (uint64_t(RdLE32(p + 4)) << 32);
}
static inline void WrLE32(uint8_t* p, uint32_t v) {
  p[0] = uint8_t(v); p[1] = uint8_t(v >> 8); p[2] = uint8_t(v >> 16); p[3] = uint8_t(v >> 24);
}
static inline uint32_t RdBE32(const uint8_t* p) {
  return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}
static inline void WrBE32(uint8_t* p, uint32_t v) {
  p[0] = uint8_t(v >> 24); p[1] = uint8_t(v >> 16); p[2] = uint8_t(v >> 8); p[3] = uint8_t(v);
}

// Try to read the executable load ranges from the first n bytes of an ELF64
// image.  Returns 1 = done (*count set, possibly 0), 0 = need more bytes,
// -1 = gave up (no ranges, permanently).  SPEC: wait for 64 bytes; e_phoff
// at 32, e_phnum at 56; give up if phoff > 2^20 or phnum > 64; wait for all
// headers; record at most eight PT_LOAD with PF_X and p_filesz != 0.
//
// Decision: the spec does not check the ELF magic here; a non-ELF image
// simply yields garbage-but-deterministic ranges.  We additionally require
// the magic (and give up otherwise) so that arbitrary data never gets
// "code" ranges - same on both sides, so it is safe.
static inline int ReadCodeRanges(const uint8_t* img, size_t n, CodeRange* out, int* count) {
  if (n < 64) return 0;
  if (img[0] != 0x7F || img[1] != 'E' || img[2] != 'L' || img[3] != 'F') return -1;
  uint64_t phoff = RdLE64(img + 32);
  uint32_t phnum = uint32_t(img[56]) | (uint32_t(img[57]) << 8);
  if (phoff > (1u << 20) || phnum > 64) return -1;
  if (n < phoff + uint64_t(phnum) * 56) return 0;
  int k = 0;
  for (uint32_t i = 0; i < phnum && k < kMaxRanges; i++) {
    const uint8_t* ph = img + phoff + uint64_t(i) * 56;
    uint32_t type = RdLE32(ph), flags = RdLE32(ph + 4);
    uint64_t off = RdLE64(ph + 8), va = RdLE64(ph + 16), fsz = RdLE64(ph + 32);
    if (type != 1 || !(flags & 1) || fsz == 0) continue;
    if (off > 0xFFFFFFFFull || off + fsz > 0xFFFFFFFFull) continue;
    out[k].lo = uint32_t(off);
    out[k].hi = uint32_t(off + fsz);
    out[k].delta = uint32_t(va - off);
    k++;
  }
  *count = k;
  return 1;
}

// Walk one range [lo, hi) of buf, sign +1 (forward) / -1 (inverse).
// Fields whose instruction end lies beyond hi are left alone (SPEC).
//
// Decision (not in the spec): fields starting below `protect` (the end of
// the ELF program header table) are never rewritten.  A code segment that
// starts at file offset 0 (classic GNU ld layout) would otherwise let the
// walk rewrite "fields" inside the ELF/program headers, and the inverse,
// which must first read the ranges from those very headers, would see
// different ranges.  Skipping is symmetric, so the transform stays exact.
static inline void TransformRange(uint8_t* buf, uint32_t lo, uint32_t hi, uint32_t delta,
                                  uint32_t protect, int sign) {
  X86Parser p;
  p.Reset();
  for (uint32_t i = lo; i < hi; i++) {
    p.Step(buf[i]);
    // Every 4-byte displacement / immediate is also stored most significant
    // byte first (w045): the model then codes an address from its high
    // bytes down, so the section and the neighbourhood are known before the
    // low byte (low byte first measured 2.2% larger on the x86-64 image).
    if (p.idx == 0 && p.fsize == 4 && (p.role == kRoleDisp || p.role == kRoleImm)) {
      uint32_t f = i + 1;
      uint64_t end = uint64_t(f) + 4 + (p.role == kRoleDisp ? p.ilen : 0);
      if (end <= hi && f >= protect) {
        uint32_t tail;
        uint32_t a = p.RelField(&tail) ? uint32_t(end) + delta : 0;
        if (sign > 0) WrBE32(buf + f, RdLE32(buf + f) + a);
        else WrLE32(buf + f, RdBE32(buf + f) - a);
      }
    }
  }
}

// End of the program header table (0 if unreadable).
static inline uint32_t PhdrEnd(const uint8_t* img, size_t n) {
  if (n < 64) return 0;
  uint64_t e = RdLE64(img + 32) + uint64_t(uint32_t(img[56]) | (uint32_t(img[57]) << 8)) * 56;
  if (e < 64) e = 64;
  return e > n ? uint32_t(n) : uint32_t(e);
}

// Transform all code ranges of a complete image.  `limit` clips range ends
// (the stub passes decode_len for the cut form; ranges starting at/after it
// are skipped).  Returns the number of ranges walked, -1 if no ranges can be
// read.  The host tool rejects images in which a code range straddles the
// cut point, so clipping never changes which fields are rewritten.
static inline int TransformImage(uint8_t* buf, size_t n, size_t limit, int sign) {
  CodeRange r[kMaxRanges];
  int cnt = 0;
  if (ReadCodeRanges(buf, n, r, &cnt) != 1) return -1;
  uint32_t protect = PhdrEnd(buf, n);
  int walked = 0;
  for (int i = 0; i < cnt; i++) {
    uint32_t lo = r[i].lo, hi = r[i].hi;
    if (hi > n) hi = uint32_t(n);
    if (lo >= limit) continue;
    if (hi > limit) hi = uint32_t(limit);
    if (lo >= hi) continue;
    TransformRange(buf, lo, hi, r[i].delta, protect, sign);
    walked++;
  }
  return walked;
}

}  // namespace packer
