// bit_head.h - BITLSTM, the frozen bit-level LSTM correction head (inference
// only), its weight loaders and the training trace hook (SPEC ch. 6 "BITLSTM",
// ch. 14 "BITLSTM: the trace").
#ifndef NEIF_PREDICTOR_BIT_HEAD_H
#define NEIF_PREDICTOR_BIT_HEAD_H

#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace neif {
namespace pred {

struct GateCtx;

class BitHead {
 public:
  static constexpr int kCells = 32;     // arrays always dimensioned for 32
  static constexpr int kIn = 88;        // input slots (82 used + 6 padding)
  static constexpr int kStage1 = 39;    // stage-one row width
  static constexpr int kProj = 32;      // projection of the transformer state
  static constexpr int kHidden = 192;   // transformer state width
  static constexpr int kSlots = 3;      // weight sets: metadata, text 1, text 2
  static constexpr int kWindow = 1024;
  static constexpr uint32_t kSwitchPage = 143227;
  // values of one 32-cell weight set in canonical (NBLB) order
  static constexpr int kSetValues = kCells * kIn + kCells + 8 * kCells * kCells + 4 * kCells +
                                    kCells + 1;  // 11,201

  BitHead();
  ~BitHead();

  // ---- weights.  A slot without weights makes Adjust a no-op (input returned
  // unchanged) while counters, windows and switches still advance, so the
  // head stays synchronous whatever is loaded.
  //
  // Canonical order (the NBLB order of ch. 14), for `cells` C <= 32 and 88
  // inputs: input weights by cell [C][88], input biases [C], input-to-hidden
  // [4C][C] (gate-major: input, forget, candidate, output), hidden-to-hidden
  // [4C][C], gate biases [4C], output weights [C], output bias.
  bool LoadCanonical(int slot, const float* v, size_t n, int cells);
  // NBLB file image: 24-byte header (magic "NBLB", version, cells, inputs,
  // padded width, stage-one width; little-endian u32), version 1 = float32
  // values, version 2 = bfloat16 patterns.
  bool LoadNblb(int slot, const void* data, size_t bytes);
  bool LoadNblbFile(int slot, const char* path);
  // Compiled-in form: two byte planes (all exponent bytes, then all
  // sign+mantissa bytes) of `nvalues` bfloat16 values; per slot the offset of
  // its first value, its live cell count H and an 88-bit live-input mask
  // (mask_lo bits 0..63, mask_hi bits 64..87).  Only live positions are stored,
  // in loader order: input projection column by column (per live input, cells
  // 0..H-1), projection biases (H), gate matrix on the activations (rows with
  // cell < H, first H columns), gate matrix on the hidden state likewise, gate
  // biases (4H), read-out weights (H), read-out bias. With compact_mantissas,
  // the second plane stores just the sign and three high mantissa bits.
  bool LoadPlanes(const uint8_t* planes, size_t nvalues, const uint32_t offset[kSlots],
                  const int cells[kSlots], const uint64_t mask_lo[kSlots],
                  const uint32_t mask_hi[kSlots], bool compact_mantissas = false);
  bool HasWeights(int slot) const { return loaded_[slot]; }
  bool AnyWeights() const { return loaded_[0] || loaded_[1] || loaded_[2]; }
  // FNV-1a 64 over the decoded float patterns of all three sets (32-cell
  // canonical layout), to check a load against the trainer's report.
  uint64_t WeightHash() const;

  // ---- channels (registered once before the first bit, identically on both
  // coder sides).  hidden: 192 floats read live (nullptr = zeros); staging: 4
  // floats (only written to the trace); gate: zone + page counter.
  void Register(const float* hidden, const float* staging, const GateCtx* gate);

  // ---- per bit.  Called by the coder only on coded, mixer-path bits.
  // p16: 16-bit probability of a 1 (1..65535); stage1: kStage1 columns; z: raw
  // final-mixer logit; override: return p16 unchanged after the forward pass.
  uint16_t Adjust(uint16_t p16, const float* stage1, int width, float z, bool override);
  void Observe(int bit);
  void SetExtra(float v) { extra_[0] = v; }
  void SetExtras(const float v[6]) {
    for (int i = 0; i < 6; i++) extra_[i] = v[i];
  }

  int Slot() const { return slot_; }
  uint64_t BitsSeen() const { return bits_; }
  float LastDelta() const { return delta_; }
  // Page count of the slot 1 -> 2 switch (spec: kSwitchPage).  A scaled
  // benchmark run (1/2^s of enwik9's pages) sets kSwitchPage * 2^-s so the
  // switch falls where it would in enwik9 (w039).  Set before the first bit.
  void SetSwitchPage(uint32_t pages) { switch_page_ = pages; }
  // Counters (w039): seen bits per weight set, the seen-bit index at which a
  // set took over (0 for slot 0; ~0 = never), bits the head changed (weights
  // loaded and no override).  Zone boundaries of a trace come from SwitchBit.
  uint64_t SlotBits(int s) const { return slot_bits_[s]; }
  uint64_t SwitchBit(int s) const { return switch_bit_[s]; }
  uint64_t Applied() const { return applied_; }

  // ---- training trace (ch. 14).  trace: header {0x4c544942, 2, 39, 164, 0}
  // then 164-byte records {u16 base p16, u8 flags (bit0 override, bit1 coded
  // bit), u8 0, f32 z, f32 stage1[39]}; channel: header {0x315a4142, 4, 32, 1,
  // 0, 0, 1} then one row of 37 f32 per 8 records {staging[4], sketch[32],
  // zone}.  OpenTrace from env: NEIF_BITLSTM_TRACE / NEIF_BITLSTM_CHANNEL.
  bool OpenTrace(const char* trace_path, const char* channel_path);
  bool OpenTraceFromEnv();
  void CloseTrace();
  bool Tracing() const { return trace_ != nullptr; }
#if defined(PRED_BITHEAD_TRACE)
  static constexpr bool kTraceBuilt = true;
#else
  static constexpr bool kTraceBuilt = false;  // build with -DPRED_BITHEAD_TRACE
#endif

 private:
  struct Set {
    alignas(64) float wp[kCells][kIn];          // input projection
    alignas(64) float bp[kCells];
    alignas(64) float wx[4 * kCells][kCells];   // gates on activations
    alignas(64) float wh[4 * kCells][kCells];   // gates on hidden state
    alignas(64) float bg[4 * kCells];
    alignas(64) float wo[kCells];
    float bo;
    // Live extent, found at load (Finish): cells [0, h8) (live cells rounded up
    // to 8) and the 8-wide input blocks with any non-zero projection weight.
    // Dead cells and blocks are exactly zero, so skipping them is
    // bit-identical (an FMA accumulator lane is never -0, w*0 never changes it).
    int h8;
    int nib;
    uint8_t ib[kIn / 8];
  };
  void Finish(int slot);
  void Project();
  void TraceAdjust(uint16_t p16, const float* st, float z, bool override, int zone);
  void TraceObserve(int bit);
  float Forward(const float* in);

  Set* set_[kSlots];
  bool loaded_[kSlots];
  int slot_ = 0;
  uint32_t switch_page_ = kSwitchPage;
  uint64_t slot_bits_[kSlots] = {0, 0, 0};
  uint64_t switch_bit_[kSlots] = {0, ~0ull, ~0ull};
  uint64_t applied_ = 0;
  bool armed_ = false;
  bool seen_zone3_ = false;
  uint64_t bits_ = 0;
  int64_t proj_block_ = -1;
  float prev_bit_ = 0.5f;
  float delta_ = 0.0f;
  float extra_[6] = {};
  alignas(64) float h_[kCells];
  alignas(64) float c_[kCells];
  alignas(64) float in_[kIn];
  alignas(64) float proj_[kProj];
  float* pm_;   // projection matrix [32][192]
  float* pmt_;  // its transpose [192][32]
  const float* hidden_ = nullptr;
  const float* staging_ = nullptr;
  const GateCtx* gate_ = nullptr;
  alignas(64) float zeros_[kHidden];
  // trace
  std::FILE* trace_ = nullptr;
  std::FILE* chan_ = nullptr;
  uint8_t rec_[164];
  bool rec_pending_ = false;
  uint64_t records_ = 0;
};

}  // namespace pred
}  // namespace neif

#endif
