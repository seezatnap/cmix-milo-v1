// stub_predictor.h - a small built-in context-mixing bit predictor behind
// the PredictorIface, so that the coder, the loop and the generic mode can be
// tested end to end before the real predictor (ch.6-12) is integrated.
//
// Integer-only (portable, deterministic): orders 0-4 and 6 plus a word
// context, adaptive probabilities with count-based rates (lpaq-style
// state maps over direct context slots, nibble-bucketed hashing), a gated
// linear mixer in the stretch domain selected by the partial byte, and two
// APMs.  Honours the vocabulary through ChrForced().  Roughly lpaq-without-
// bit-histories: ~2.2-2.5 bits/byte on English wiki text.
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>

#include "predictor_iface.h"

namespace coder {

namespace stubdetail {
int Squash(int d);           // -2047..2047 -> 0..4095
extern short g_stretch[4096];
extern int g_dt[1024];
void InitTables();
}  // namespace stubdetail

class StubPredictor final : public PredictorHooksNoop {
 public:
  explicit StubPredictor(const Bitset256& vocab, int hash_bits = 22);

  int ChrForced() override { return vf_.f[c0_]; }
  float Predict() override {
    Compute();
    return (float(pr_) + 0.5f) * (1.0f / 4096.0f);
  }
  void Perceive(int bit) override { Update(bit); }
  void ObserveKnownBit(int bit) override {
    Compute();
    Update(bit);
  }

 private:
  static constexpr int kInputs = 8;  // 7 contexts + bias
  static constexpr int kOrders = 5;  // hashed orders: 2, 3, 4, 6, word

  void Compute();
  void Update(int y);
  void ByteUpdate();
  inline void SmUpdate(uint32_t* e, int y, int limit) {
    uint32_t n = *e & 1023, p = *e >> 10;
    if (n < uint32_t(limit)) ++*e;
    else *e = (*e & 0xfffffc00u) | uint32_t(limit);
    int64_t d = int64_t(((y << 22) - int(p)) >> 3) * stubdetail::g_dt[n];
    *e = uint32_t(int64_t(*e) + (d & ~int64_t(1023)));
  }

  VocabForced vf_;
  // contexts
  int c0_ = 1;          // partial byte with leading 1
  int bitpos_ = 0;
  uint32_t c4_ = 0;     // last 4 bytes
  uint32_t c8_ = 0;     // bytes 5..8
  uint32_t word_ = 0;   // hash of the current letter run
  // tables
  std::vector<uint32_t> t0_;   // 256
  std::vector<uint32_t> t1_;   // 65536
  std::vector<uint32_t> th_;   // kOrders << hash_bits
  uint32_t hmask_;
  uint32_t hbase_[kOrders];    // byte-level hashes per order
  uint32_t slot_[kOrders];     // current nibble bucket base per order
  uint32_t* cur_[kInputs - 1];
  int st_[kInputs];
  std::vector<int> w_;         // 256 x kInputs mixer weights (16.16)
  int* wsel_ = nullptr;
  int mix_dot_ = 0, pmix_ = 2048;
  // APMs: 33 bins, order 0 (256 ctx) and order 1 (65536 ctx)
  std::vector<uint16_t> a0_, a1_;
  int a0i_ = 0, a1i_ = 0, aw_ = 0;
  int pr_ = 2048;
};

}  // namespace coder
