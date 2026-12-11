// slot.cpp - per-byte work of the transformer slots and the path state.
//
// w286: the three loops below run 3-4 times per stream byte.  Each has an 8-lane form (AVX2 / NEON)
// that computes exactly what the plain loop computes (kept as the scalar back end):
//  * Copy: the masked copy is lane-wise; the first largest entry is the first index whose value equals
//    the maximum (the plain loop keeps the first strict improvement over 0), NaN entries count as 0
//    for the maximum as they never pass `v > best`;
//  * BuildTree: every node is still one IEEE add of its two children (pairwise adds per level;
//    addition is commutative bit for bit), so the order in which nodes are formed does not matter;
//  * PathState::ByteStart: the minimum positive entry is a minimum (order-free); the top-16 list is
//    built by the same insertion code in the same byte order, but a block of 8 bytes is skipped when
//    none of its entries exceeds the entry bound at the block start (0 while the list has fewer than
//    16 entries, else its 16th value).  The bound never decreases, so a skipped entry would have
//    failed the insertion test at its own turn too.
#include "slot.h"

#include "simd.h"

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace neif {
namespace pred {

#if defined(PRED_SIMD_AVX2)

void Tf1Slot::Copy(const float* row, const uint8_t* allowed) {
  float* t = tree_ + 256;
  const __m256 zero = _mm256_setzero_ps(), neutral = _mm256_set1_ps(kNeutralEntry);
  __m256 mx = zero;
  for (int b = 0; b < 256; b += 8) {
    uint64_t a8;
    std::memcpy(&a8, allowed + b, 8);
    const __m256i ai = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)a8));
    const __m256 on = _mm256_castsi256_ps(_mm256_cmpgt_epi32(ai, _mm256_setzero_si256()));
    const __m256 src = row ? _mm256_loadu_ps(row + b) : neutral;
    const __m256 v = _mm256_and_ps(src, on);
    _mm256_store_ps(t + b, v);
    // NaN -> 0 for the maximum (the plain loop never takes a NaN)
    mx = _mm256_max_ps(mx, _mm256_and_ps(v, _mm256_cmp_ps(v, v, _CMP_ORD_Q)));
  }
  __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
  m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
  m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
  const float best = _mm_cvtss_f32(m4);
  int fav = 0;
  if (best > 0.0f) {
    const __m256 bv = _mm256_set1_ps(best);
    for (int b = 0;; b += 8) {
      const int m = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(t + b), bv, _CMP_EQ_OQ));
      if (m) {
        fav = b + __builtin_ctz((unsigned)m);
        break;
      }
    }
    best_ = best;
  } else {
    best_ = 0.0f;
  }
  fav_ = fav;
  BuildTree();
}

void Tf1Slot::BuildTree() {
  // levels with >= 8 nodes: nodes [L, 2L) from children [2L, 4L), 8 nodes per step
  for (int L = 128; L >= 8; L >>= 1) {
    for (int n = L; n < 2 * L; n += 8) {
      const __m256 a = _mm256_load_ps(tree_ + 2 * n), b = _mm256_load_ps(tree_ + 2 * n + 8);
      // hadd: (a0+a1, a2+a3, b0+b1, b2+b3, a4+a5, a6+a7, b4+b5, b6+b7); restore node order
      const __m256 h = _mm256_hadd_ps(a, b);
      _mm256_store_ps(tree_ + n, _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(h), 0xD8)));
    }
  }
  for (int n = 7; n >= 1; n--) tree_[n] = tree_[2 * n] + tree_[2 * n + 1];
  tree_[0] = 0.0f;
  node_ = 1;
}

#elif defined(PRED_SIMD_NEON)

void Tf1Slot::Copy(const float* row, const uint8_t* allowed) {
  float* t = tree_ + 256;
  const float32x4_t neutral = vdupq_n_f32(kNeutralEntry);
  float32x4_t mx = vdupq_n_f32(0.0f);
  for (int b = 0; b < 256; b += 8) {
    const uint8x8_t a8 = vld1_u8(allowed + b);
    const uint16x8_t a16 = vmovl_u8(vcgt_u8(a8, vdup_n_u8(0)));
    const uint32x4_t on0 = vmovl_u16(vget_low_u16(a16)), on1 = vmovl_u16(vget_high_u16(a16));
    // the widened byte mask is 0x000000ff per lane: make it a full lane mask
    const uint32x4_t m0 = vcgtq_u32(on0, vdupq_n_u32(0)), m1 = vcgtq_u32(on1, vdupq_n_u32(0));
    const float32x4_t s0 = row ? vld1q_f32(row + b) : neutral, s1 = row ? vld1q_f32(row + b + 4) : neutral;
    const float32x4_t v0 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(s0), m0));
    const float32x4_t v1 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(s1), m1));
    vst1q_f32(t + b, v0);
    vst1q_f32(t + b + 4, v1);
    // NaN -> 0 for the maximum
    const float32x4_t c0 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(v0), vceqq_f32(v0, v0)));
    const float32x4_t c1 = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(v1), vceqq_f32(v1, v1)));
    mx = vmaxq_f32(mx, vmaxq_f32(c0, c1));
  }
  const float best = vmaxvq_f32(mx);
  int fav = 0;
  if (best > 0.0f) {
    for (int b = 0;; b++)
      if (t[b] == best) {
        fav = b;
        break;
      }
    best_ = best;
  } else {
    best_ = 0.0f;
  }
  fav_ = fav;
  BuildTree();
}

void Tf1Slot::BuildTree() {
  for (int L = 128; L >= 4; L >>= 1) {
    for (int n = L; n < 2 * L; n += 4) {
      // vpaddq: (a0+a1, a2+a3, b0+b1, b2+b3) = nodes n..n+3
      vst1q_f32(tree_ + n, vpaddq_f32(vld1q_f32(tree_ + 2 * n), vld1q_f32(tree_ + 2 * n + 4)));
    }
  }
  for (int n = 3; n >= 1; n--) tree_[n] = tree_[2 * n] + tree_[2 * n + 1];
  tree_[0] = 0.0f;
  node_ = 1;
}

#else

void Tf1Slot::Copy(const float* row, const uint8_t* allowed) {
  float best = 0.0f;
  int fav = 0;
  for (int b = 0; b < 256; b++) {
    float v = allowed[b] ? (row ? row[b] : kNeutralEntry) : 0.0f;
    tree_[256 + b] = v;
    if (v > best) {
      best = v;
      fav = b;
    }
  }
  fav_ = fav;
  best_ = best;
  BuildTree();
}

void Tf1Slot::BuildTree() {
  for (int n = 255; n >= 1; n--) tree_[n] = tree_[2 * n] + tree_[2 * n + 1];
  tree_[0] = 0.0f;
  node_ = 1;
}

#endif

void PathState::ByteStart(const Tf1Slot& slot) {
  const float* row = slot.Row();
  const float sum = slot.Sum(), best = slot.Best();
  float minpos = 0.0f;
  bool anypos = false;
  n_ = 0;
  // the plain insertion step of one positive entry (descending, earlier bytes first on ties)
  auto insert = [&](float v, int b) {
    if (n_ < 16 || v > top_v_[15]) {
      int p = n_ < 16 ? n_ : 15;
      while (p > 0 && top_v_[p - 1] < v) {
        top_v_[p] = top_v_[p - 1];
        top_b_[p] = top_b_[p - 1];
        p--;
      }
      top_v_[p] = v;
      top_b_[p] = b;
      if (n_ < 16) n_++;
    }
  };
#if defined(PRED_SIMD_AVX2)
  {
    const __m256 zero = _mm256_setzero_ps(), inf = _mm256_set1_ps(__builtin_inff());
    __m256 mn = inf;
    int any = 0;
    for (int b0 = 0; b0 < 256; b0 += 8) {
      const __m256 v = _mm256_load_ps(row + b0);
      const __m256 pos = _mm256_cmp_ps(v, zero, _CMP_GT_OQ);
      any |= _mm256_movemask_ps(pos);
      mn = _mm256_min_ps(mn, _mm256_blendv_ps(inf, v, pos));
      const float bound = n_ < 16 ? 0.0f : top_v_[15];
      int m = _mm256_movemask_ps(_mm256_cmp_ps(v, _mm256_set1_ps(bound), _CMP_GT_OQ));
      while (m) {
        const int k = __builtin_ctz((unsigned)m);
        m &= m - 1;
        insert(row[b0 + k], b0 + k);
      }
    }
    if (any) {
      __m128 m4 = _mm_min_ps(_mm256_castps256_ps128(mn), _mm256_extractf128_ps(mn, 1));
      m4 = _mm_min_ps(m4, _mm_movehl_ps(m4, m4));
      m4 = _mm_min_ss(m4, _mm_movehdup_ps(m4));
      minpos = _mm_cvtss_f32(m4);
      anypos = true;
    }
  }
#elif defined(PRED_SIMD_NEON)
  {
    const float32x4_t zero = vdupq_n_f32(0.0f), inf = vdupq_n_f32(__builtin_inff());
    float32x4_t mn = inf;
    uint32x4_t any = vdupq_n_u32(0);
    for (int b0 = 0; b0 < 256; b0 += 8) {
      const float32x4_t v0 = vld1q_f32(row + b0), v1 = vld1q_f32(row + b0 + 4);
      const uint32x4_t p0 = vcgtq_f32(v0, zero), p1 = vcgtq_f32(v1, zero);
      any = vorrq_u32(any, vorrq_u32(p0, p1));
      mn = vminq_f32(mn, vminq_f32(vbslq_f32(p0, v0, inf), vbslq_f32(p1, v1, inf)));
      const float32x4_t bv = vdupq_n_f32(n_ < 16 ? 0.0f : top_v_[15]);
      if (vmaxvq_u32(vorrq_u32(vcgtq_f32(v0, bv), vcgtq_f32(v1, bv))) == 0) continue;
      for (int k = 0; k < 8; k++) {
        const float v = row[b0 + k];
        if (v > 0.0f) insert(v, b0 + k);
      }
    }
    if (vmaxvq_u32(any)) {
      minpos = vminvq_f32(mn);
      anypos = true;
    }
  }
#else
  for (int b = 0; b < 256; b++) {
    float v = row[b];
    if (!(v > 0.0f)) continue;
    if (!anypos || v < minpos) minpos = v;
    anypos = true;
    insert(v, b);
  }
#endif
  // Decision: "sum" is the slot's tree sum (fixed association), see Tf1Slot.
  live_ = sum > 0.0f && anypos && best > minpos;
  fav_ = slot.Fav();
  conf_ = 0;
  if (live_) {
    float share = best / sum;
    conf_ = share < 0.5f ? 0 : (share < 0.9f ? 1 : (share < 0.99f ? 2 : 3));
  }
  row_ = row;
  cls_ = 0;
  orient_ = 0;
}

}  // namespace pred
}  // namespace neif
