// word_label.cpp — the word-label model of SPEC 7: an online log-bilinear language model
// over dictionary code words. Predicts the seven low bits of every code-word byte from the
// identities of the preceding sixteen words.
//
// Determinism: single precision; every reduction has a fixed order written out in the
// source (8 interleaved partial sums, fixed combination tree). The order differs from the
// spec's "index order" summation, which only matters for bit-compatibility with archives
// of the original program, which this clean-room build does not have. The exponential is
// the module's own (fastExp, double precision, rounded to float as the spec says), so the
// result does not depend on the C library.
#include <algorithm>
#include <cmath>

#include "internal.h"
#include "models.h"

namespace models {
namespace detail {

namespace {
constexpr float kNodeRate = 0.060f;
constexpr float kEmbRate = 0.030f;
constexpr float kDecay = 0.85f;
constexpr float kTopicRate = 0.004f;
constexpr float kTopicWeight = 0.25f;
constexpr float kStepClamp = 0.5f;
constexpr float kLogitClamp = 20.0f;

constexpr size_t kEmbFloats = size_t(WordLabel::kRanks) * WordLabel::D;
constexpr size_t kNodeFloats = size_t(WordLabel::kNodes) * WordLabel::D;
constexpr size_t kBlockFloats = kEmbFloats + kNodeFloats + WordLabel::kNodes;
constexpr size_t kBlockBytes = kBlockFloats * sizeof(float);

inline float dot96(const float* a, const float* b) {
  float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
  for (int k = 0; k < WordLabel::D; k += 8) {
    s0 += a[k + 0] * b[k + 0];
    s1 += a[k + 1] * b[k + 1];
    s2 += a[k + 2] * b[k + 2];
    s3 += a[k + 3] * b[k + 3];
    s4 += a[k + 4] * b[k + 4];
    s5 += a[k + 5] * b[k + 5];
    s6 += a[k + 6] * b[k + 6];
    s7 += a[k + 7] * b[k + 7];
  }
  return ((s0 + s4) + (s1 + s5)) + ((s2 + s6) + (s3 + s7));
}
}  // namespace

__attribute__((cold)) WordLabel::WordLabel() { reset(); }

__attribute__((cold)) WordLabel::~WordLabel() {
  if (block_) bigFree(block_, kBlockBytes);
}

__attribute__((cold)) void WordLabel::reset() {
  // Fresh zero pages instead of a 70 MB memset.
  if (block_) bigFree(block_, kBlockBytes);
  block_ = static_cast<float*>(bigAlloc(kBlockBytes));
  emb_ = block_;
  node_ = emb_ + kEmbFloats;
  bias_ = node_ + kNodeFloats;
  uint64_t x = 0x243F6A8885A308D3ull;
  for (size_t i = 0; i < kEmbFloats; i++) {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    double u = double(x >> 11) / 9007199254740992.0;  // 2^53
    emb_[i] = float((u - 0.5) * 0.1);
  }
  float d = 1.0f;
  for (int s = 0; s < kCtx; s++) {
    decay_[s] = d;
    d *= kDecay;
  }
  for (int k = 0; k < D; k++) topic_[k] = cvec_[k] = acc_[k] = 0.0f;
  for (int s = 0; s < kCtx; s++) ring_[s] = 0;
  stale_ = true;
  tok_ = 0;
  p1_ = p2_ = 0;
  nbits_ = partial_ = 0;
  active_ = false;
  bytepos_ = 0;
  idx_ = 1;
  cur_node_ = -1;
  cur_p_ = 0.5f;
}

void WordLabel::rebuildContext() {
  for (int k = 0; k < D; k++) cvec_[k] = kTopicWeight * topic_[k];
  for (int s = 0; s < kCtx; s++) {
    const float w = decay_[s];
    const float* e = emb_ + size_t(ring_[s]) * D;
    for (int k = 0; k < D; k++) cvec_[k] += w * e[k];
  }
  stale_ = false;
}

int WordLabel::nodeIndex() const {
  if (bytepos_ == 0) return idx_;
  if (bytepos_ == 1) return 128 + (p1_ - 128) * 128 + idx_;
  uint64_t v = (uint64_t(p1_) << 20) ^ (uint64_t(p2_) << 8) ^ uint64_t(idx_);
  v *= 0x9E3779B97F4A7C15ull;
  v ^= v >> 29;
  v *= 0xBF58476D1CE4E5B9ull;
  v ^= v >> 32;
  // Spec: low 32 bits AND 114,431, kept "from the origin" although 114,431 is not a mask,
  // so only 2^popcount(114431) = 32,768 of the 114,432 third-byte nodes are ever used.
  // Decision: reduce by multiply-shift into [0, 114432) so all third-byte nodes are used.
  return 16640 + int((uint64_t(uint32_t(v)) * 114432ull) >> 32);
}

float WordLabel::predict() {
  if (!active_) {
    cur_node_ = -1;
    return 0.0f;
  }
  if (stale_) rebuildContext();
  const int n = nodeIndex();
  float logit = bias_[n] + dot96(cvec_, node_ + size_t(n) * D);
  logit = std::min(kLogitClamp, std::max(-kLogitClamp, logit));
  cur_p_ = float(1.0 / (1.0 + fastExp(-double(logit))));  // own exp: libm-independent
  cur_node_ = n;
  return std::min(kStretchMax, std::max(kStretchMin, logit));
}

void WordLabel::completeWord(int rank) {
  if (rank >= kRanks) rank = kRanks - 1;
  for (int s = 0; s < kCtx; s++) {  // sequential even if a word occurs twice in the ring
    float* e = emb_ + size_t(ring_[s]) * D;
    const float w = kEmbRate * decay_[s];
    for (int k = 0; k < D; k++) {
      float step = w * acc_[k];
      step = std::min(kStepClamp, std::max(-kStepClamp, step));
      e[k] -= step;
    }
  }
  const float* er = emb_ + size_t(rank) * D;
  for (int k = 0; k < D; k++) topic_[k] += kTopicRate * (er[k] - topic_[k]);
  for (int s = kCtx - 1; s > 0; s--) ring_[s] = ring_[s - 1];
  ring_[0] = rank;
  for (int k = 0; k < D; k++) acc_[k] = 0.0f;
  stale_ = true;
  words_++;
  // the next context vector needs these rows
  for (int s = 0; s < kCtx; s++) prefetch(emb_ + size_t(ring_[s]) * D);
}

void WordLabel::abortToken() {
  for (int k = 0; k < D; k++) acc_[k] = 0.0f;
  tok_ = 0;
}

void WordLabel::parseByte(int b) {
  switch (tok_) {
    case 3:  // escaped literal consumed
      tok_ = 0;
      return;
    case 1:
      if (b >= 0x80 && b < 0xD0) {
        tok_ = 0;
        completeWord(80 + (p1_ - 0xD0) * 80 + (b - 0x80));
        return;
      }
      if (b >= 0xD0) {
        p2_ = b;
        tok_ = 2;
        return;
      }
      abortToken();
      break;  // re-interpret b at the token boundary (decision: spec silent)
    case 2:
      if (b >= 0x80 && b < 0xD0 && p1_ >= 0xF0) {
        int r = p2_ <= 0xEF ? 3920 + 80 * (32 * (p1_ - 0xF0) + (p2_ - 0xD0)) + (b - 0x80)
                            : 44880 + (p1_ - 0xF0) * 1280 + (p2_ - 0xF0) * 80 + (b - 0x80);
        tok_ = 0;
        completeWord(r);
        return;
      }
      abortToken();
      break;  // re-interpret at the boundary
    default:
      break;
  }
  // token boundary
  if (b == 12) {
    tok_ = 3;
  } else if (b < 0x80) {
    // literal: no effect
  } else if (b < 0xD0) {
    completeWord(b - 0x80);
  } else {
    p1_ = b;
    tok_ = 1;
  }
}

void WordLabel::update(int bit) {
  if (active_) {
    if (cur_node_ < 0) predict();  // defensive: contract says predict() precedes update()
    const float g = cur_p_ - float(bit);
    float* w = node_ + size_t(cur_node_) * D;
    const float gl = kNodeRate * g;
    for (int k = 0; k < D; k++) {
      acc_[k] += g * w[k];
      w[k] -= gl * cvec_[k];
    }
    bias_[cur_node_] -= gl;
    idx_ = idx_ * 2 + bit;
  }
  cur_node_ = -1;
  partial_ = partial_ * 2 + bit;
  nbits_++;
  if (nbits_ == 1) {
    // Silent on the first bit of every byte and on every bit of an escaped literal or of a
    // literal byte. Decision (spec silent): a byte with a 0 first bit inside a token is not
    // a code-word byte either (it aborts the token), so it is silent too.
    active_ = tok_ != 3 && bit == 1;
    bytepos_ = tok_ < 3 ? tok_ : 0;
    idx_ = 1;
  } else if (nbits_ == 8) {
    active_ = false;
    parseByte(partial_);
    partial_ = 0;
    nbits_ = 0;
  }
  if (active_) {
    const char* r = reinterpret_cast<const char*>(node_ + size_t(nodeIndex()) * D);
    for (int o = 0; o < D * 4; o += 64) prefetch(r + o);
  }
}

}  // namespace detail
}  // namespace models
