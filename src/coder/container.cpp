// container.cpp - see container.h.
#include "container.h"

#include <cstdio>
#include <cstring>

namespace coder {

bool ParseCompTrailer(const uint8_t* file, uint64_t n, CompTrailer* t, uint64_t* program_size) {
  if (n < uint64_t(kCompTrailerSize)) return false;
  const uint8_t* p = file + n - kCompTrailerSize;
  t->hints = GetLE32(p);
  t->order = GetLE32(p + 4);
  t->weights = GetLE32(p + 8);
  if (t->hints < 0 || t->order < 0 || t->weights < 0) return false;
  uint64_t blocks = uint64_t(t->hints) + uint64_t(t->order) + uint64_t(t->weights) + kCompTrailerSize;
  if (blocks > n) return false;
  *program_size = n - blocks;
  return true;
}

bool ParseArchiveTrailer(const uint8_t* tail8, uint64_t n, ArchiveTrailer* t, uint64_t* decomp_size) {
  t->payload = GetLE32(tail8);
  t->weights = GetLE32(tail8 + 4);
  if (t->payload < 0 || t->weights < 0) return false;
  uint64_t blocks = uint64_t(t->payload) + uint64_t(t->weights) + kArchiveTrailerSize;
  if (blocks > n) return false;
  *decomp_size = n - blocks;
  return true;
}

void WriteCompTrailer(const CompTrailer& t, uint8_t out[12]) {
  PutLE32(out, t.hints);
  PutLE32(out + 4, t.order);
  PutLE32(out + 8, t.weights);
}

void WriteArchiveTrailer(const ArchiveTrailer& t, uint8_t out[8]) {
  PutLE32(out, t.payload);
  PutLE32(out + 4, t.weights);
}

uint64_t DeriveDecompressor(uint8_t* prog, uint64_t prog_size) {
  if (prog_size < 144) return prog_size;
  if (prog[0] != 0x7F || prog[1] != 'E' || prog[2] != 'L' || prog[3] != 'F') return prog_size;
  if (prog[56] != 1 || prog[57] != 0) return prog_size;
  uint32_t f[6];
  for (int i = 0; i < 6; ++i) f[i] = uint32_t(GetLE32(prog + 120 + 4 * i));
  const uint32_t off = f[0], clen = f[1], img = f[3], split = f[4], k = f[5];
  if (off == 0 || k == 0) return prog_size;
  if (uint64_t(off) + clen != prog_size) return prog_size;
  if (k > clen) return prog_size;
  if (split == 0 || split >= img) return prog_size;
  PutLE32(prog + 120 + 4, int32_t(k));
  PutLE32(prog + 120 + 8, int32_t(split));
  return uint64_t(off) + k;
}

std::string OwnPath(const char* fallback) {
  static char cache[4096];
  static bool done = false;
  if (done) return cache[0] ? std::string(cache) : std::string(fallback);
  done = true;
  cache[0] = 0;
  FILE* f = fopen("/proc/self/exe", "rb");
  if (!f) {
#if defined(__linux__)
    fprintf(stderr, "E163\n");
#endif
    return fallback;
  }
  static const char kMark[16] = {'B', '5', 'C', '2', 'S', 'E', 'L', 'F', 'P', 'A', 'T', 'H', '_', 'V', '1', 0};
  uint8_t tail[20];
  bool ok = fseek(f, -20, SEEK_END) == 0 && fread(tail, 1, 20, f) == 20 && memcmp(tail + 4, kMark, 16) == 0;
  if (ok) {
    int32_t len = GetLE32(tail);
    ok = len > 0 && len < 4096 && fseek(f, -20 - long(len), SEEK_END) == 0 &&
         fread(cache, 1, size_t(len), f) == size_t(len);
    if (ok) cache[len] = 0;
  }
  fclose(f);
  if (!ok) { cache[0] = 0; return fallback; }
  return cache;
}

}  // namespace coder
