// container.h - the two shipped containers' trailers, the derivation of the
// decompressor part from the packed program, and the own-path lookup
// (SPEC ch.2 "The two shipped files", "How the program finds its own file",
// compression phase 1 step 5).  All structure fields are 32-bit signed
// little-endian integers.  For the integrator's -e / no-argument flows.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace coder {

// comp9: packed program | hints | order | weights | trailer(12)
struct CompTrailer { int32_t hints = 0, order = 0, weights = 0; };
// archive9: decompressor | weights | payload | trailer(8)
struct ArchiveTrailer { int32_t payload = 0, weights = 0; };

constexpr int kCompTrailerSize = 12;
constexpr int kArchiveTrailerSize = 8;

inline void PutLE32(uint8_t* p, int32_t v) {
  for (int i = 0; i < 4; ++i) p[i] = uint8_t(uint32_t(v) >> (8 * i));
}
inline int32_t GetLE32(const uint8_t* p) {
  return int32_t(uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24);
}

// Parse the trailer at the end of a file image of `n` bytes.  False if the
// sizes do not fit the file.
bool ParseCompTrailer(const uint8_t* file, uint64_t n, CompTrailer* t, uint64_t* program_size);
bool ParseArchiveTrailer(const uint8_t* tail8, uint64_t n, ArchiveTrailer* t, uint64_t* decomp_size);
void WriteCompTrailer(const CompTrailer& t, uint8_t out[12]);
void WriteArchiveTrailer(const ArchiveTrailer& t, uint8_t out[8]);

// Phase 1 step 5: checks the packed program's ELF/stub header (6 u32 fields
// at offset 120: payload offset, compressed length, decode length, image
// length, split Nd, decoder stream length K) and, if consistent, rewrites
// field 1 to K and field 2 to Nd in `prog` and returns payload offset + K;
// otherwise returns prog_size (the whole program part is used unchanged).
uint64_t DeriveDecompressor(uint8_t* prog, uint64_t prog_size);

// The program's own file: the path appended by the stub behind the memory
// image (mark "B5C2SELFPATH_V1\0"), else `fallback`.  Cached after the first
// call.  Prints E163 once if /proc/self/exe cannot be opened.
std::string OwnPath(const char* fallback);

}  // namespace coder
