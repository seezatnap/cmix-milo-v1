// predictor.h - public header of the per-bit prediction pipeline (SPEC ch. 6).
//
//   563-column stretched row  ->  adaptive-depth gate  ->  20 chained layer-0
//   mixers  ->  final mixer (zone row + path/confidence add row + Bayesian
//   four-expert term)  ->  two-stage SSE + 0.4/0.6 blend  ->  ISBN/unit rule,
//   census sign rule, clamp, identifier exclusion  ->  [coder: quantise,
//   BITLSTM, floor stage]  ->  SemCorrect end stages  ->  [coder: split]
//
// The models are plugged in through the narrow interfaces of sources.h.  The
// floor stage and the arithmetic coder are not here (src/coder).
//
// Coder contract, per stream byte (both sides, identical order):
//   p.SemByteStart(prev_byte);                       // 0 before the first
//   int fb = p.Tf1ZwangByte();                       // >= 0: 8 known bits
//   for each bit (MSB first):
//     if known (grammar / forced row / injected):  p.ObserveKnownBit(bit);
//     else if (int f = p.ChrForced()) { p.Predict(); p.Perceive(f > 0); }
//     else {
//       float pr = p.Predict();
//       uint16_t p16 = 1 + (uint16_t)(65534.0f * pr);
//       bool bh = p.BitHeadApplies();
//       if (bh) p16 = p.BitHeadAdjust(p16);
//       uint32_t p32 = floor_stage(p16, p.Override(), p.Skipped(), bh,
//                                  p.PreLogit(), p.FinalLogit(), meta=0, p.BitPos());
//       p32 = p.SemCorrect(p32);
//       ... split / code with p32 ...
//       floor_update(bit); p.SemLearn(bit); if (bh) p.BitHeadObserve(bit);
//       p.Perceive(bit);
//     }
//   after-byte hook ...  (injected blocks: p.SetInjected(true); ObserveKnownBit
//   x8 per byte; p.SetInjected(false))
#ifndef NEIF_PREDICTOR_PREDICTOR_H
#define NEIF_PREDICTOR_PREDICTOR_H

#include <cstdint>
#include <memory>
#include <vector>

#include "bit_head.h"
#include "census_vz.h"
#include "end_stage.h"
#include "gate.h"
#include "mixer.h"
#include "sigmoid.h"
#include "slot.h"
#include "sources.h"
#include "stages.h"

// NOT the spec.  w200: online gate of the BITLSTM head.  The head has fixed (offline-trained) weights, fitted to
// the statistics of the predictor it was trained on; when its inputs leave that distribution (any change of the
// final mixer, e.g. a seeded zone-3 row: cell state saturates, +12 KB at the head stage on T2t) nothing limits its
// damage except the slow end stages, whose weights then mis-correct the first pages for MBs.  The coded logit is
// st(in) + g * (st(head) - st(in)), g learned online by SGD on the coding loss (rate below), one g for zone 0 and
// one for the other zones, init 1, clamped to [0, 2].  Rate in units of 1e-6; 0 = off (the head's output as is).
#ifndef PRED_HEAD_GATE_LR_PPM
#define PRED_HEAD_GATE_LR_PPM 2000
#endif

namespace neif {
namespace pred {

struct PredictorSources {
  ContextModelSource* models = nullptr;  // cols 0, 532..557, 560 + selectors
  TextModelSource* text = nullptr;       // cols 1..531
  ByteModelSource* ppmd = nullptr;       // col 558 + byte row
  TransformerSource* tf = nullptr;       // slot rows (cols 559, 561), gate
  SemCacheSource* sem = nullptr;         // col 562, end stage
  IdExclusionSource* idx = nullptr;      // col 530 delta, hard exclusion
};

struct PredictorOptions {
  // false: the program runs without a transformer (aux-stream / blob form):
  // slots off, final main row keyed by a constant 0.
  bool has_transformer = true;
  // full-alphabet (auxiliary) stream: BITLSTM never applies.
  bool aux_stream = false;
  // BITLSTM enabled at all / its metadata switch (run inside zone 3).
  bool bithead = true;
  bool bithead_metadata = true;
  // testing only: never skip by adaptive depth (the pre-stage still learns).
  bool adaptive_depth_skip = true;
  // open the BITLSTM training trace from NEIF_BITLSTM_TRACE /
  // NEIF_BITLSTM_CHANNEL if set (trace mode runs the head on every coded
  // mixer-path bit, including the metadata blocks).
  bool trace_from_env = true;
  // Early prefetch of the next bit's mixer rows through
  // ContextModelSource::PeekSelectors: number of 64-byte lines per row (0 =
  // off; at most 37).  Measured with the real models/fxcm/PPMd on M4: off is
  // fastest (full rows 6% slower in total predictor time: the prefetches
  // stall issue more than they save in BankDots).  Env PRED_PF_LINES (builds with -DPRED_EXPERIMENT_ENV)
  // overrides (experiments).
  int early_prefetch_lines = 0;
  // Selective learning (NOT the spec's maths; 0 = off = spec): skip the
  // layer-0 row updates of a bit whose final error |logistic(z) - bit| is
  // below this.  Measured on the hutter-tester ladder (1k..256k, real models
  // + fxcm + PPMd): 0.002 skips 15.6% of the updates at -6 bytes (101,746 vs
  // 101,752), 0.005 skips 22.4% at +6 bytes, 0.02 skips 34% at +0.3%.
  // (Builds with -DPRED_EXPERIMENT_ENV read env PRED_LEARN_SKIP.)
  float learn_skip_err = 0.0f;
  // Use ByteModelSource::PredictBitStretched when the PPMd source offers it,
  // clamped to +-ppmd_stretch_limit.  Measured on the ladder with the real
  // PPMd: neutral (101,753 / 101,753 / 101,751 / 101,752 bytes at limits
  // 12.2 / 13.8 / 18 / 24 against 101,752 on the probability path), so off by
  // default (spec: a probability column).
  bool ppmd_stretched = false;
  float ppmd_stretch_limit = 13.815509f;
  // SEMCACHE upstream columns (NOT the spec: spec = true): the layer-0 /
  // final-mixer column 562 and the BITLSTM columns 35-38.  Measured
  // (src/semcache investigation): with them the probability entering the end
  // stage is 72 B better at 1 MB, but the end stage then has little left to
  // add, and the sum is worse than without them at every size measured
  // (1 MB: -109 B vs -155 B against SEMCACHE off; 64 KB: -2.6 vs -6.4).  So
  // SEMCACHE reaches the code through its end stage only.  Builds with
  // -DPRED_EXPERIMENT_ENV read env REFORGE_SEM_COLUMNS=0/1.
  // w083: the spec's columns (layer-0 562, final 23, BITLSTM stage-1 35..38) are on again.  The
  // measurement above predates most of the stack; on S15 x3 (transformer on, plain prior) the
  // columns gain -151 / -165 / -153 B (-0.022 %), the mixer-only form -124 B.
  bool sem_columns = true;
};

struct PredictorStats {
  uint64_t bits = 0, forced = 0, skipped = 0, mixed = 0;
  // over mixer-path bits: sum of exactly-zero layer-0 inputs, and of active
  // 8-column blocks (of 70) the bank actually processed
  uint64_t zero_cols = 0, active_blocks = 0;
};

class SemLab;  // sem_lab.h (diagnostics)

class Predictor {
 public:
  // vocab: 256 flags, the byte values that occur in the stream.
  Predictor(const uint8_t vocab[256], const PredictorSources& src,
            const PredictorOptions& opt = PredictorOptions());
  ~Predictor();
  Predictor(const Predictor&) = delete;
  Predictor& operator=(const Predictor&) = delete;

  // ---------------------------------------------------------------- per bit
  // P(next bit = 1).  Entry points are non-inline so that the encoder and the
  // decoder execute the same machine code.
  float Predict();
  void Perceive(int bit);
  // Predict + Perceive for a bit both sides know (grammar-forced, injected,
  // driver-forced).  Everything learns as for a coded bit; the coder-side
  // stages (BITLSTM, floor, end stages) are not called.
  void ObserveKnownBit(int bit);
  // Alphabet-forced bit ("rate-forced"): +1 forced 1, -1 forced 0, 0 free.
  // The coder then calls Predict and Perceive(forced value) and codes nothing.
  int ChrForced() const { return forced_tab_[bitctx_]; }

  // --------------------------------------------------------------- per byte
  int Tf1ZwangByte();                  // driver-forced byte, -1 none
  void ObserveTfOnlyByte(uint8_t c);   // feed the transformer only
  void SemByteStart(uint8_t prev);     // before the first bit of every stream byte

  // ----------------------------------------------------- coder-side stages
  // BITLSTM applies to the last predicted bit (mixer path, head enabled, not
  // aux stream, metadata switch).
  bool BitHeadApplies() const;
  uint16_t BitHeadAdjust(uint16_t p16);
  void BitHeadObserve(int bit);
  // End stages on the 32-bit probability (SEMCACHE end stage, top-1 stage);
  // coded bits only.
  uint32_t SemCorrect(uint32_t p32);
  void SemLearn(int bit);

  // Floor-stage inputs: state of the last Predict.
  bool Skipped() const { return skipped_; }
  bool Override() const { return override_; }
  bool Forced() const { return forced_ != 0; }
  float PreLogit() const { return ad_.Logit(); }
  float FinalLogit() const { return z_; }
  int BitPos() const { return bitpos_; }
  int BitCtx() const { return bitctx_; }

  // ------------------------------------------------------------ runner hooks
  void MetalrBlockEnde();             // restart the learning-rate staircase
  void ForgetMixerRecords() { bank_.ForgetRecords(); }  // w083: at the end of the text start
  void RenewWordLabel();              // forwarded to the context models
  void SetInjected(bool on) { injected_ = on; }
  bool Injected() const { return injected_; }
  void CensusFeedChar(int c);         // text model's decoded characters
  void Pretrain(int bit);             // models only, no mixers

  // ----------------------------------------------------------- introspection
  BitHead& Head() { return head_; }
  const float* Row() const { return row_; }         // 563 (+pad) layer-0 inputs
  const float* Layer1() const { return l1_; }       // 24 layer-1 inputs
  const float* Stage1() const { return stage1_; }   // 39 BITLSTM stage-one row
  const PredictorStats& Stats() const { return stats_; }
  size_t MixerBytes() const;
  const Tf1Slot& TfSlot() const { return tf_slot_; }
  const Tf1Slot& FwSlot() const { return fw_slot_; }
  int Zone() const { return zone_; }

 private:
  void InstallRows(const SlotRows& r);
  void FillRow();
  void FillFxCols();
  float MixerPath();
  float PredictImpl();
  void PerceiveImpl(int bit);

  PredictorSources src_;
  PredictorOptions opt_;
  uint8_t vocab_[256];
  int8_t forced_tab_[256];  // per partial byte: +1/-1 forced, 0 free

#ifndef SEMCACHE_CATKEY
#define SEMCACHE_CATKEY 1
#endif
  // tables of the text-model columns
#if SEMCACHE_CATKEY
  float fx_neutral_ = 0.0f;  // reclaims 16 KiB redundant table (w324/w349)
#else
  float fx_raw_tab_[4096];   // raw -2047..2047 -> stretched; [4095] neutral
#endif
  std::vector<float> fx_full_;  // the same over the whole int16 range (clamped)
  float fx_final_tab_[4096];

  // the rows
  alignas(64) float row_[kL0Pad];
  alignas(64) float xs_[kL0Pad];
  alignas(64) float l1_[kL1In];  // w341: kL1Cols + 1 with W341_L1_FREE (mixer.h)
  alignas(64) float stage1_[BitHead::kStage1 + 1];
  alignas(64) float gamma_[kNumL0];
  MixerSelectors sel_;

  // stages
  MixerBank bank_;
  Precond precond_;
  // (w002's third final row, keyed by the word-code position, was removed by w035: with the
  // transformer on, the main and add rows have their own contexts and the row cost 78 B on T1t.)
  FinalRow fin_main_, fin_add_;
  int code_pos_ = 0;  // bytes >= 0x80 (dictionary code bytes) since the last other byte, capped at 3
#if PRED_SEL16_CODE
  // HILL-CLIMB (w016): layer-0 selector 16 (spec: mx16 = second last byte x partial byte,
  // 65k keys against the 10,000-record cap) := inside a dictionary word code (code position,
  // first code byte) x bit position, outside codes the partial byte.  Word-code bytes carry
  // most of the article bits and no other selector sees which word the code belongs to.
  // T1 -0.045% (3 replicas agree), T2 -0.048%.  Selector-ablation ranking: work/w016/NOTES.md.
  int cb1_ = 0;  // first code byte of the current word code
  uint32_t Sel16(int j) const {
    return code_pos_ ? (1u << 20 | (uint32_t)code_pos_ << 11 | (uint32_t)cb1_ << 3 | (uint32_t)bitpos_)
                     : (uint32_t)j;
  }
#endif
  BayesTerm bayes_;
  AdaptiveDepth ad_;
  Sse sse_;
  EndMix end_;
  CensusVz cvz_;
  BitHead head_;
  SemEndStage sem_end_;
  FinalBlend fblend_;  // w050
  float ps_ = 0.5f;
  float sem_c_ = 0.0f;
  bool head_applied_ = false;
  Tf1Slot tf_slot_, fw_slot_;
  Tf1Slot free_slot_;  // w088/w094: the static head without its prior term (BITLSTM input 82)
  float free_in_ = 0.0f;
  // w115: BITLSTM input slots 82..87 (free_in_, ppmd, sse logit, adaptive-depth logit,
  // signed match vote * log2(1 + match_len)/4, EndMix current-byte cost class / 3).
  float bh_ext_[6] = {};
  float match_len_f_ = 0.0f;
  PathState path_;
  ConfSelector conf_;
  const GateCtx* gate_ = nullptr;
  GateCtx no_gate_;
  const float* hidden_ = nullptr;
  alignas(64) float zero_hidden_[BitHead::kHidden];

  // per-bit state
  int bitctx_ = 1, bitpos_ = 0;
  int zone_ = 0;
  int forced_ = 0;          // +1/-1/0 for the last Predict
  bool skipped_ = false, mixed_ = false, override_ = false;
  bool injected_ = false;
  bool pred_skip_byte_ = false, pred_fast_bit_ = false;
  float z_ = 0.0f;          // final-mixer logit
  float p_ = 0.5f;
  uint16_t p16_ = 32768;
  float aux_ = 0.0f;
  bool cvz_applied_ = false;
  // SEMCACHE
  const SemByteInfo* sem_info_ = nullptr;
  bool sem_pending_ = false, sem_active_ = false;
  EndBitInputs end_in_;
  int match_byte_ = -1, match_len_ = 0;
  // SEMCACHE investigation (src/semcache owner): REFORGE_SEMLAB=1 runs the
  // diagnostic lab, REFORGE_SEMTRACE=<file> records the end-stage inputs
  // (both observe only, nothing coded changes).
  SemLab* lab_ = nullptr;  // diagnostics (-DPRED_SEMLAB builds only)
  bool sem_nocol_ = false;  // !opt_.sem_columns

  PredictorStats stats_;
  bool ppmd_stretched_ = false;
  // Online census template-slot bit model (w107/w124): allocated on demand on first
  // census bit (~1.18 MB), freed on destruction.
  struct CensusSlotModel {
    static constexpr uint32_t kSize = 1u << 16;
    static constexpr int kMaxTab = 6;
    static constexpr int kMaxCtx = 28;
    uint16_t* q = nullptr;  // [kMaxTab * kSize]
    uint8_t* n = nullptr;   // [kMaxTab * kSize], shares single allocation behind q
    uint16_t mq[3][8][8][2];
    uint8_t mn[3][8][8][2];
    float w[kMaxCtx][8];
    uint32_t idx[kMaxTab] = {};
    float lq[7] = {};
    int cctx = 0;
    uint8_t active_mask = 0;  // bits 0..5 = T0..T5, bit 6 = match
    uint8_t m_k = 0, m_l = 0, m_bp = 0, m_b = 0;
    float lx = 0.0f, lp = 0.5f;
    bool armed = false;
    ~CensusSlotModel();
    void Ensure();
    float Blend(float p_in, const GateCtx& g, uint32_t bitctx, int bitpos);
    void Update(int bit);
  } cen_slot_;
  double tm_total_ = 0, tm_src_ = 0;
  double ehist_[5] = {0, 0, 0, 0, 0};
  double tm_fill_ = 0, tm_fwd_ = 0, tm_learn_ = 0, tm_bank_learn_ = 0, tm_bank_fwd_ = 0;
#if PRED_HEAD_GATE_LR_PPM > 0
  // w200: online gate of the BITLSTM head (see BitHeadAdjust); [0] zone 0, [1] other zones
  double hg_g_[2] = {1.0, 1.0};
  double hg_d_ = 0.0, hg_q_ = 0.5;
  int hg_z_ = 0;
  bool hg_act_ = false;
#endif
};

}  // namespace pred
}  // namespace neif

#endif
