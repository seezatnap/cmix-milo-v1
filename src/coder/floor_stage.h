// floor_stage.h - widening of the 16-bit probability to 32 bits (SPEC ch.2
// "From probability to interval" step 2, ch.6 "The floor stage").
//
// Default: p32 = p16 << 16 (identical split to a 16-bit coder).
// For bits the adaptive-depth pre-stage skipped (and no override): an
// adaptive error estimate per cell (meta 2 x bitpos 8 x logit-bin 96 x side 2)
//   err = (k * 2^32 + 4096 * f * 2^16) / (n + 4096),  clamped [1, 2^31]
// with f = min(p16, 65536 - p16); result err (side 0) or 2^32 - err (side 1).
// Integer-only, so identical on every machine.
//
// The mixer-path part of the original table (2 x 64 x 16 cells per quarter)
// is switched off in the spec'd release build (class limit 0) and omitted.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

namespace coder {

class FloorStage {
 public:
  FloorStage() { memset(cells_, 0, sizeof(cells_)); }

  // p16: 1..65535 after BITLSTM; returns the 32-bit probability of a 1.
  inline uint32_t P(uint32_t p16, bool override_flag, bool skipped, float pre_logit,
                    int bitpos, int meta = 0) {
    cur_ = nullptr;
    if (!skipped || override_flag) return p16 << 16;
    side_ = p16 >= 32768;
    uint32_t f = side_ ? 65536 - p16 : p16;
    float a = (std::fabs(pre_logit) - 7.0f) * 4.0f;
    // truncation toward zero, clamped to 0..95; NaN goes to bin 0.
    int bin = (a >= 0.0f) ? (a < 95.0f ? int(a) : 95) : 0;
    cur_ = &cells_[meta & 1][bitpos & 7][bin][side_];
    uint64_t num = (uint64_t(cur_->k) << 32) + (uint64_t(4096) * f << 16);
    uint64_t err = num / (uint64_t(cur_->n) + 4096);
    if (err < 1) err = 1;
    if (err > (1ull << 31)) err = 1ull << 31;
    return side_ ? uint32_t((1ull << 32) - err) : uint32_t(err);
  }

  inline void Update(int bit) {
    if (!cur_) return;
    ++cur_->n;
    if (bit != side_) ++cur_->k;
    if (cur_->n >= (1u << 22)) { cur_->n >>= 1; cur_->k >>= 1; }
    cur_ = nullptr;
  }

 private:
  struct Cell { uint32_t n, k; };
  Cell cells_[2][8][96][2];
  Cell* cur_ = nullptr;
  int side_ = 0;
};

}  // namespace coder
