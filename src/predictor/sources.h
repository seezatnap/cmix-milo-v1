// sources.h - the narrow interfaces through which the models fill the
// 563-column layer-0 row and feed the predictor's side channels.
//
// One virtual call per source per bit (never per column): every source writes
// its columns through the inline RowWriter setters.  All sources are optional;
// a missing source leaves its columns at the neutral value (0) and its side
// channels at "absent".
//
// Calling discipline (per bit, from Predictor::Predict / Perceive):
//   Predict:  text->PredictBit(); ...; models->Predict(row, sel);
//             text->Outputs(); ppmd->PredictBit(); idx->Delta/Hard; sem readout
//   Perceive: models->Perceive(bit, p16); ppmd->Perceive(bit); [slots]; [mixers];
//             idx->Perceive(bit); at byte end: tf->StepByte(...); text->Perceive(bit)
#ifndef NEIF_PREDICTOR_SOURCES_H
#define NEIF_PREDICTOR_SOURCES_H

#include <cstdint>

#include "gate.h"
#include "sigmoid.h"

namespace neif {
namespace pred {

// ------------------------------------------------------------ column layout
namespace col {
enum : int {
  kBracket = 0,         // bracket model                       (models, prob)
  kFxFirst = 1,         // fxcm outputs 1..531                  (text model)
  kFxCount = 531,
  kFxIdExcl = 530,      // neutral + identifier-exclusion delta
  kFxFinal = 531,       // text model final prediction ("auxiliary input")
  kDirect = 532,        // direct model on the bracket context  (models, prob)
  kMatchFirst = 533,    // 10 match models 533..542             (models, prob)
  kGrammarMatch = 543,  // grammar match (prob, or exactly 0)   (models)
  kIndirectFirst = 544, // 13 indirect models 544..556          (models, prob)
  kRunMap = 557,        // indirect run-map                     (models, prob)
  kPpmd = 558,          // PPMd bit probability                 (ppmd)
  kTfSlot = 559,        // transformer slot                     (predictor)
  kWordLabel = 560,     // word-label model, a logit            (models)
  kFwSlot = 561,        // fast-weight slot                     (predictor)
  kSem = 562,           // SEMCACHE log-odds                    (predictor)
  kCount = 563
};
}  // namespace col

// Selectors of the twenty layer-0 mixers (low 32 bits used as the key).
// The context-model source fills all except [6] (auxiliary context) and [19]
// (lx1_agree), which the predictor computes, and [5], which the predictor
// takes from TextModelSource::WordCodeCtx() when a text model is attached.
//   0 mx9, 1 mx10, 2 recent_bytes_[2], 3 line_break_, 4 longest_match_,
//   5 mx19cxt (text model word code), 6 auxiliary_context_, 7 mx18, 8 mx7,
//   9 wordscxt, 10 b2streamcxt, 11 mx5, 12 mx6, 13 b3streamcxt, 14 mx8,
//   15 mx17, 16 mx16, 17 mx14, 18 mx15, 19 lx1_agree
struct MixerSelectors {
  uint32_t sel[20];
};

// The partial byte state the predictor exposes to sources.
struct BitInfo {
  int bitctx;    // 1..255, leading 1 + known bits
  int bitpos;    // bits of the byte already known (0..7)
  bool injected; // a known (injected) byte is being observed
};

// --------------------------------------------- cmix-derived models (ch. 7)
// Columns 0, 532..557, 560 (28 columns), the context manager and the mixer
// selectors.
class ContextModelSource {
 public:
  virtual ~ContextModelSource() {}
  // Fill the 28 columns and the selectors (all but [6], [19]) for this bit.
  virtual void Predict(const BitInfo& bi, RowWriter& row, MixerSelectors& sel) = 0;
  // Learn the bit.  p16 is the predictor's own 16-bit probability of this bit
  // (feeds the page-surprise accumulator).  Includes the byte updates and the
  // context-manager advance at a byte boundary.
  virtual void Perceive(int bit, uint16_t p16) = 0;
  // The longest of the five hashed-context match models: its predicted byte
  // (-1 none) and match length.  Valid after a byte boundary (for the
  // transformer step and the end stages).
  virtual void LongestHashedMatch(int* byte, int* len) = 0;
  // The transformer's match channel (SPEC 7 "match model", SPEC 11): byte (-1 none) and length
  // in bits; length 0 with a byte is a valid value (class 0).  Valid after a byte boundary.
  virtual void TfMatchChannel(int* byte, int* len) { LongestHashedMatch(byte, len); }
  // Pretrain path (bracket, direct, match, indirect, grammar match, context
  // manager), no mixers.
  virtual void Pretrain(int bit) { (void)bit; }
  // Word-label state renewal (runner hook).
  virtual void RenewWordLabel() {}
  // Optional speed hook: the selectors the next bit will use (partial byte
  // next_bitctx), called at the end of Perceive.  Return false if not
  // available.  Used only to prefetch mixer rows early; a wrong guess costs
  // nothing but the prefetch.
  virtual bool PeekSelectors(int next_bitctx, MixerSelectors* sel) {
    (void)next_bitctx;
    (void)sel;
    return false;
  }
};

// ------------------------------------------------------- fxcm text model (ch. 8)
class TextModelSource {
 public:
  virtual ~TextModelSource() {}
  // Init-time only: the model's own squash of a raw output (-2047..2047) to a
  // probability; used to build the 4,095-entry stretch table.
  virtual double SquashRaw(int raw) = 0;
  // PredictHalf: compute this bit's outputs.
  virtual void PredictBit() = 0;
  // Models-only bit prediction (keeps ContextMap learning, skips mixers/APMs).
  virtual void PredictBitSkipMixer() { PredictBit(); }
  // Dense raw outputs from index 0; returns the active count (<= 529).
  virtual int Outputs(const int16_t** raw) = 0;
  // Final 12-bit prediction (0..4095).
  virtual int FinalP12() = 0;
  // mx19cxt (wrtcxt / deccode).
  virtual uint32_t WordCodeCtx() = 0;
  // ISBN / unit rule for this bit: 0 none, 1 expects 0, 2 expects 1.
  virtual int RuleValue() = 0;
  virtual void Perceive(int bit) = 0;
  virtual void Pretrain(int bit) { (void)bit; }
};

// ----------------------------------------------------------- PPMd (ch. 9)
class ByteModelSource {
 public:
  virtual ~ByteModelSource() {}
  virtual float PredictBit() = 0;  // P(1) of this bit
  // Optional stretched path: a source that can give ln(P1/(1-P1)) directly
  // (more exact than squashing to a float probability and re-stretching
  // through the logit table) returns true from HasStretched(); the predictor
  // then calls PredictBitStretched() instead of PredictBit().  Asked once, at
  // construction.
  virtual bool HasStretched() const { return false; }
  virtual float PredictBitStretched() { return 0.0f; }
  virtual void Perceive(int bit) = 0;
  // 256-entry distribution of the next byte (valid after a byte boundary and
  // before the first bit of a byte).
  virtual const float* ByteRow() = 0;
};

// -------------------------------------------- transformer driver (ch. 10/11)
enum class RowKind { kOff, kNeutral, kLive };
struct SlotRows {
  RowKind tf = RowKind::kOff;
  const float* tf_row = nullptr;  // 256 entries by byte value (kLive)
  RowKind fw = RowKind::kOff;
  const float* fw_row = nullptr;  // fast-weight row (kLive)
  const float* free_row = nullptr;  // w088: static head without its prior term (kind = tf)
};
class TransformerSource {
 public:
  virtual ~TransformerSource() {}
  virtual const GateCtx* Gate() = 0;          // stable pointer
  virtual const float* LastHidden() = 0;      // 192 floats, stable pointer
  virtual const float* Staging() { return nullptr; }  // 4 floats (trace only)
  // Rows for the very first byte.
  virtual SlotRows InitialRows() = 0;
  // Step with a completed byte (stream or injected).  ppmd_row: PPMd's
  // distribution of the next byte; match: longest hashed match (byte, len).
  // Returns the slot rows for the next byte.  Must update Gate().
  virtual SlotRows StepByte(uint8_t byte, bool injected, const float* ppmd_row, int match_byte,
                            int match_len) = 0;
  // ObserveTfOnlyByte: step the transformer only.
  virtual void TfOnlyByte(uint8_t byte, const float* ppmd_row) = 0;
  // Tf1ZwangByte: a byte the driver forces (-1 none).
  virtual int ForcedByte() { return -1; }
};

// ---------------------------------------------------------- SEMCACHE (ch. 12)
// Per-byte neighbour groups.  Masses per kind: 0 main, 1 sharp (temperature
// 0.005), 2 equal (plain count), 3 fresh, 4 followed, 5 near (age < 65,536),
// 6 far.
struct SemGroup {
  uint8_t byte;
  float m[7];
};
// Preclassified features for the strongest semantic neighbours, in stable weight order.
struct SemCandidate { uint8_t byte, order, transformer, agreement, position; };
struct SemByteInfo {
  SemCandidate evidence[8]{};
  int evidence_count = 0;
  bool has_neighbours = false;
  int n_groups = 0;
  const SemGroup* groups = nullptr;  // ascending byte order
  float total[7] = {0, 0, 0, 0, 0, 0, 0};
  int top_byte = -1;     // cache's most probable byte
  int nn_byte = -1;      // nearest neighbour's byte
  uint32_t nn_age = 0;   // age of the nearest neighbour (stream bytes)
  int sim_class = 0;     // 1..3
  float sim_col = 0.0f;  // (best cosine - 0.9)*10 clamped to +-1
};
struct SemTrigger {
  int zone;                  // mixer's copy of the gate zone
  bool tf_live;              // transformer slot holds a live row
  const float* tf_row;       // its 256-entry row
};
class SemCacheSource {
 public:
  virtual ~SemCacheSource() {}
  // SemByteStart: insertion, lookup; returns the neighbour summary of the
  // byte about to be coded (pointer valid until the next call).
  virtual const SemByteInfo* ByteStart(uint8_t prev, const SemTrigger& t) = 0;
};

// ------------------------------------------------- identifier exclusion (ch. 3)
class IdExclusionSource {
 public:
  virtual ~IdExclusionSource() {}
  // log-odds delta for column 530 (clamped to +-12; 0 when not armed)
  virtual float Delta(int bitctx) = 0;
  // hard form: -1 none, else the only possible value of this bit
  virtual int Hard(int bitctx) = 0;
  // direct/blended zone-3 bit probability override (< 0: unused)
  virtual float OverrideProb(int /*bitctx*/, float /*p_cm*/) { return -1.0f; }
  virtual void Perceive(int bit) = 0;  // byte notification at byte boundary
};

}  // namespace pred
}  // namespace neif

#endif
