// bit_head_init.cpp - BITLSTM construction (fixed projection) and the loader
// of the compiled-in two-plane weight form.  Cold: start-up only (-Os).
#include "bit_head.h"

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

namespace {
inline uint64_t SplitMix64(uint64_t* s) {
  uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
inline float Bf16(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
}  // namespace


PRED_COLD BitHead::BitHead() {
  for (int s = 0; s < kSlots; s++) {
    void* p = nullptr;
    if (posix_memalign(&p, 64, sizeof(Set)) != 0) Fatal(613);
    std::memset(p, 0, sizeof(Set));
    set_[s] = (Set*)p;
    loaded_[s] = false;
  }
  std::memset(h_, 0, sizeof(h_));
  std::memset(c_, 0, sizeof(c_));
  std::memset(in_, 0, sizeof(in_));
  std::memset(proj_, 0, sizeof(proj_));
  std::memset(zeros_, 0, sizeof(zeros_));
  // Fixed projection: 32 rows of 192 signs +-1/sqrt(192), splitmix64 seeded
  // with 0x4849445052, row by row; sign positive when 2u-1 >= 0 with u the top
  // 24 bits of the draw as a fraction.
  pm_ = (float*)std::malloc(sizeof(float) * kProj * kHidden);
  const float mag = (float)(1.0 / std::sqrt(192.0));
  uint64_t st = 0x4849445052ull;
  for (int r = 0; r < kProj; r++)
    for (int c = 0; c < kHidden; c++) {
      uint64_t d = SplitMix64(&st);
      double u = (double)(d >> 40) / 16777216.0;
      pm_[r * kHidden + c] = (2.0 * u - 1.0 >= 0.0) ? mag : -mag;
    }
  pmt_ = (float*)std::malloc(sizeof(float) * kProj * kHidden);
  for (int r = 0; r < kProj; r++)
    for (int c = 0; c < kHidden; c++) pmt_[c * kProj + r] = pm_[r * kHidden + c];
}

PRED_COLD BitHead::~BitHead() {
  CloseTrace();
  for (int s = 0; s < kSlots; s++) std::free(set_[s]);
  std::free(pm_);
  std::free(pmt_);
}

PRED_COLD void BitHead::Register(const float* hidden, const float* staging, const GateCtx* gate) {
  hidden_ = hidden;
  staging_ = staging;
  gate_ = gate;
}

// Live extent of a loaded set: the highest cell with any non-zero parameter
// (its projection row and bias, its gate rows and biases, its column in the
// two gate matrices, its read-out weight), rounded up to 8; the input blocks
// with any non-zero projection weight.
PRED_COLD void BitHead::Finish(int slot) {
  Set* s = set_[slot];
  int live = 0;
  for (int c = 0; c < kCells; c++) {
    bool nz = s->bp[c] != 0.0f || s->wo[c] != 0.0f;
    for (int k = 0; k < kIn && !nz; k++) nz = s->wp[c][k] != 0.0f;
    for (int q = 0; q < 4 && !nz; q++) {
      const int g = q * kCells + c;
      nz = s->bg[g] != 0.0f;
      for (int k = 0; k < kCells && !nz; k++) nz = s->wx[g][k] != 0.0f || s->wh[g][k] != 0.0f;
    }
    for (int g = 0; g < 4 * kCells && !nz; g++) nz = s->wx[g][c] != 0.0f || s->wh[g][c] != 0.0f;
    if (nz) live = c + 1;
  }
  s->h8 = (live + 7) & ~7;
  s->nib = 0;
  for (int b = 0; b < kIn / 8; b++) {
    bool nz = false;
    for (int c = 0; c < kCells && !nz; c++)
      for (int k = 0; k < 8 && !nz; k++) nz = s->wp[c][b * 8 + k] != 0.0f;
    if (nz) s->ib[s->nib++] = (uint8_t)b;
  }
}

PRED_COLD bool BitHead::LoadPlanes(const uint8_t* planes, size_t nvalues, const uint32_t offset[kSlots],
                         const int cells[kSlots], const uint64_t mask_lo[kSlots],
                         const uint32_t mask_hi[kSlots], bool compact_mantissas) {
  auto val = [&](size_t i) -> float {
    uint8_t e = planes[i];
    uint8_t sm;
    if (compact_mantissas) {
      uint8_t pair = planes[nvalues + i / 2];
      sm = uint8_t((pair >> (4 * (i % 2))) << 4);
    } else {
      sm = planes[nvalues + i];
    }
    uint16_t b = (uint16_t)(((sm & 0x80) << 8) | (e << 7) | (sm & 0x7f));
    return Bf16(b);
  };
  for (int sl = 0; sl < kSlots; sl++) {
    int H = cells[sl];
    if (H < 0 || H > kCells) return false;
    if (H == 0) continue;
    Set* s = set_[sl];
    std::memset(s, 0, sizeof(Set));
    size_t o = offset[sl];
    auto take = [&]() -> float {
      if (o >= nvalues) return 0.0f;
      return val(o++);
    };
    for (int k = 0; k < kIn; k++) {
      bool live = k < 64 ? ((mask_lo[sl] >> k) & 1) : ((mask_hi[sl] >> (k - 64)) & 1);
      if (!live) continue;
      for (int c = 0; c < H; c++) s->wp[c][k] = take();
    }
    for (int c = 0; c < H; c++) s->bp[c] = take();
    for (int g = 0; g < 4 * kCells; g++) {
      if ((g % kCells) >= H) continue;
      for (int k = 0; k < H; k++) s->wx[g][k] = take();
    }
    for (int g = 0; g < 4 * kCells; g++) {
      if ((g % kCells) >= H) continue;
      for (int k = 0; k < H; k++) s->wh[g][k] = take();
    }
    for (int g = 0; g < 4 * kCells; g++)
      if ((g % kCells) < H) s->bg[g] = take();
    for (int c = 0; c < H; c++) s->wo[c] = take();
    s->bo = take();
    if (o > nvalues) return false;
    Finish(sl);
    loaded_[sl] = true;
  }
  return true;
}

}  // namespace pred
}  // namespace neif
