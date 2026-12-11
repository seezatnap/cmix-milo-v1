// slot.h - Tf1Slot (byte row -> bit probabilities along the byte's binary
// expansion), and the row-derived signals: confidence selector (Lx1TfConf) and
// path state (MlPath).
#ifndef NEIF_PREDICTOR_SLOT_H
#define NEIF_PREDICTOR_SLOT_H

#include <cstdint>
#include <cstring>

namespace neif {
namespace pred {

constexpr float kNeutralEntry = 1.0f / 208.0f;

class Tf1Slot {
 public:
  Tf1Slot() { SetOff(); }
  void SetOff() {
    for (int b = 0; b < 256; b++) tree_[256 + b] = 0.0f;
    fav_ = 0;
    best_ = 0.0f;
    BuildTree();
    live_ = false;
  }
  // uniform 1/208 over the allowed bytes; not live
  void SetNeutral(const uint8_t* allowed) {
    Copy(nullptr, allowed);
    live_ = false;
  }
  // a model row (256 entries by byte value); bytes not allowed get zero; live
  void SetRow(const float* row, const uint8_t* allowed) {
    Copy(row, allowed);
    live_ = true;
  }
  // Bit probability for the node j (partial byte 1..255).
  //
  // Decision: masses are summed in a fixed binary tree built once per row
  // (node = left + right), instead of re-summing the interval in ascending
  // order at every bit as the original does.  The quantity is the same
  // (upper-half mass over interval mass, 0.5 when the mass is zero); only the
  // association of the float additions differs, and it is fixed, so both
  // coder sides agree.  Cost drops from O(256) to O(1) per bit.
  float BitProb() const {
    float m = tree_[node_];
    if (!(m > 0.0f)) return 0.5f;
    return tree_[2 * node_ + 1] / m;
  }
  void Narrow(int bit) {
    node_ = 2 * node_ + bit;
    if (node_ >= 256) node_ = 1;  // byte complete
  }
  void ResetInterval() { node_ = 1; }
  int Node() const { return node_; }
  bool Live() const { return live_; }
  const float* Row() const { return tree_ + 256; }
  float Mass(int node) const { return tree_[node]; }
  float Sum() const { return tree_[1]; }   // tree sum of the row
  int Fav() const { return fav_; }         // first largest entry
  float Best() const { return best_; }

 private:
  // per byte (out of line: one copy for the six call sites; slot.cpp)
  void Copy(const float* row, const uint8_t* allowed);
  void BuildTree();
  alignas(64) float tree_[512];  // [256..511] the row, [1..255] node masses
  int node_ = 1;
  int fav_ = 0;
  float best_ = 0.0f;
  bool live_ = false;
};

// is byte b inside the interval of partial byte j (k bits known)?
static inline bool InNode(int b, int j, int k) { return ((b | 256) >> (8 - k)) == j; }
static inline int BitPosOf(int j) {  // number of bits already known (j >= 1)
  return 31 - __builtin_clz((unsigned)j);
}

// MlPath: favourite, confidence class, top-16 list, per-bit path class and
// orientation.
class PathState {
 public:
  void ByteStart(const Tf1Slot& slot);  // per byte (slot.cpp)
  // compute class and orientation for partial byte j
  void Bit(int j) {
    cls_ = 0;
    orient_ = 0;
    if (!live_) return;
    int k = BitPosOf(j);
    if (k >= 8) return;
    int best = -1;
    if (InNode(fav_, j, k)) {
      cls_ = 0;
      best = fav_;
    } else {
      int r = 0;
      for (int i = 0; i < n_; i++)
        if (InNode(top_b_[i], j, k)) {
          r = i + 1;
          best = top_b_[i];
          break;
        }
      cls_ = r == 0 ? 5 : (r <= 2 ? 1 : (r == 3 ? 2 : (r <= 5 ? 3 : (r <= 10 ? 4 : 5))));
      if (best < 0) {
        // most probable byte of the interval (first on ties)
        int lo = (j << (8 - k)) & 255, hi = lo + (1 << (8 - k));
        float bv = -1.0f;
        for (int b = lo; b < hi; b++)
          if (row_[b] > bv) {
            bv = row_[b];
            best = b;
          }
      }
    }
    orient_ = ((best >> (7 - k)) & 1) ? 1 : -1;
  }
  bool Live() const { return live_; }
  int Fav() const { return fav_; }
  int Conf() const { return conf_; }
  int Class() const { return cls_; }
  int Orient() const { return orient_; }

 private:
  const float* row_ = nullptr;
  float top_v_[16];
  int top_b_[16];
  int n_ = 0;
  bool live_ = false;
  int fav_ = -1, conf_ = 0, cls_ = 0, orient_ = 0;
};

// Lx1TfConf: favourite at the first bit of the byte, class 1..8 by its
// probability, 0 once ruled out; 9+zone in a gated zone.
class ConfSelector {
 public:
  void ByteStart(const Tf1Slot& slot) {
    static const float th[7] = {0.3f, 0.5f, 0.7f, 0.8f, 0.9f, 0.95f, 0.98f};
    float b = slot.Best();
    int c = 1;
    for (int i = 0; i < 7; i++)
      if (b >= th[i]) c++;
    fav_ = b > kNeutralEntry ? slot.Fav() : -1;
    cls_ = c;
  }
  int Class(int j, int zone) const {
    if (zone != 0) return 9 + zone;
    if (fav_ < 0) return 0;
    return InNode(fav_, j, BitPosOf(j)) ? cls_ : 0;
  }

 private:
  int fav_ = -1, cls_ = 0;
};

}  // namespace pred
}  // namespace neif

#endif
