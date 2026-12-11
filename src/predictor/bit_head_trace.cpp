// bit_head_trace.cpp - the BITLSTM training trace (SPEC ch. 14): trace and
// channel files.  Compiled only with -DPRED_BITHEAD_TRACE (the trace build);
// otherwise OpenTrace reports failure and the per-bit hooks are compiled out.
#include "bit_head.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "detmath.h"
#include "gate.h"
#include "simd.h"

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace neif {
namespace pred {

using namespace simd;

#if defined(PRED_BITHEAD_TRACE)

void BitHead::TraceAdjust(uint16_t p16, const float* st, float z, bool override, int zone) {
    std::memset(rec_, 0, sizeof(rec_));
    rec_[0] = (uint8_t)(p16 & 0xff);
    rec_[1] = (uint8_t)(p16 >> 8);
    rec_[2] = override ? 1 : 0;
    std::memcpy(rec_ + 4, &z, 4);
    std::memcpy(rec_ + 8, st, 4 * kStage1);
    rec_pending_ = true;
    if (chan_ && (records_ % 8) == 0) {
      float row[37];
      for (int i = 0; i < 4; i++) row[i] = staging_ ? staging_[i] : 0.0f;
      for (int i = 0; i < kProj; i++) row[4 + i] = proj_[i];
      row[36] = (float)zone;
      std::fwrite(row, sizeof(float), 37, chan_);
    }
}

void BitHead::TraceObserve(int bit) {
  if (bit) rec_[2] |= 2;
  std::fwrite(rec_, 1, sizeof(rec_), trace_);
  rec_pending_ = false;
  records_++;
}

bool BitHead::OpenTrace(const char* trace_path, const char* channel_path) {
  CloseTrace();
  trace_ = std::fopen(trace_path, "wb");
  if (!trace_) return false;
  uint32_t h[5] = {0x4c544942u, 2u, (uint32_t)kStage1, 164u, 0u};
  std::fwrite(h, 4, 5, trace_);
  if (channel_path && *channel_path) {
    chan_ = std::fopen(channel_path, "wb");
    if (chan_) {
      uint32_t c[7] = {0x315a4142u, 4u, (uint32_t)kProj, 1u, 0u, 0u, 1u};
      std::fwrite(c, 4, 7, chan_);
    }
  }
  records_ = 0;
  return true;
}

bool BitHead::OpenTraceFromEnv() {
  const char* t = std::getenv("NEIF_BITLSTM_TRACE");
  if (!t || !*t) return false;
  return OpenTrace(t, std::getenv("NEIF_BITLSTM_CHANNEL"));
}

void BitHead::CloseTrace() {
  if (trace_) std::fclose(trace_);
  if (chan_) std::fclose(chan_);
  trace_ = chan_ = nullptr;
}


#else

bool BitHead::OpenTrace(const char*, const char*) { return false; }
bool BitHead::OpenTraceFromEnv() { return false; }
void BitHead::CloseTrace() {}

#endif

}  // namespace pred
}  // namespace neif
