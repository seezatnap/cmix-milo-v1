// stream_header.h - the 5-byte stream header of a payload (SPEC ch.2 "The
// stream header"): 40 bits big-endian; bit 39 "dictionary used", bit 38
// "full 256-value alphabet", bits 0..37 the coder-stream length.
#pragma once
#include <cstdint>

namespace coder {

constexpr int kStreamHeaderSize = 5;
constexpr uint64_t kMaxStreamLength = (1ull << 38) - 1;

inline bool PutStreamHeader(uint8_t out[5], uint64_t len, bool dict, bool full) {
  if (len > kMaxStreamLength) return false;
  uint64_t v = len | (uint64_t(dict) << 39) | (uint64_t(full) << 38);
  for (int i = 0; i < 5; ++i) out[i] = uint8_t(v >> (8 * (4 - i)));
  return true;
}

inline void GetStreamHeader(const uint8_t in[5], uint64_t* len, bool* dict, bool* full) {
  uint64_t v = 0;
  for (int i = 0; i < 5; ++i) v = (v << 8) | in[i];
  *dict = (v >> 39) & 1;
  *full = (v >> 38) & 1;
  *len = v & kMaxStreamLength;
}

}  // namespace coder
