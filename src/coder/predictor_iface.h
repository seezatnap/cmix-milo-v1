// predictor_iface.h - what the coder needs from the predictor (SPEC ch.2
// "The arithmetic coder", "The coding loop", "The after-byte hook"; ch.6
// "The coder interface", "Bits and bytes that are not coded").
//
// HOW TO PLUG IN THE REAL PREDICTOR
//   The coding loop (runner.h) is a template on the predictor type P and calls
//   the methods below *by name*.  Two ways to plug in:
//     (a) fast: derive the real predictor from PredictorIface and mark the
//         class `final`; Runner<RealPredictor> then calls every method
//         directly (the compiler devirtualises calls through a final class),
//         so there is no virtual call per bit.
//     (b) or write any class with the same member names (duck typing); it
//         need not derive from PredictorIface at all.
//   Runner<PredictorIface> also works (virtual dispatch) for tests/tools.
//
// PER-BIT SEQUENCE (both sides, identical order; runner.h CodeBit):
//   f = ChrForced();                     // alphabet-forced? (+1 / -1 / 0)
//   if (f) { Predict(); Perceive(f > 0); return; }          // nothing coded
//   p    = Predict();                    // float P(bit = 1)
//   p16  = 1 + trunc(65534 * p)          // 1..65535
//   head = HeadAdjust(p16, override)     // BITLSTM (may rewrite p16)
//   p32  = floor(p16, override, AdSkipped(), PreLogit(), bitpos)
//   p32  = SemCorrect(p32)               // end stages
//   code bit with p32
//   floor.update; SemLearn(bit); if (head) HeadObserve(bit); Perceive(bit)
// Known bits (grammar / text-start rows / forced and injected bytes):
//   ObserveKnownBit(bit)   (== Predict + Perceive with full learning; no
//   BITLSTM, floor or end stage, no coding).
#pragma once
#include <cstdint>

#include "codeplan.h"
#include "vocab.h"

namespace coder {

// Brackets around injected material (the runner tells the predictor / the
// transformer driver what kind of span the following known bytes are).
enum class Inject : uint8_t {
  kAuthorPrompt = 1,    // author/head-line/context prompt: transformer sees it as prompt
  kTsSkip = 2,          // timestamp-skip span: transformer does not see it
  kAliasPrompt = 3,     // alias block (ObserveTfOnlyByte), alias-prompt + title-subst marks
};

class PredictorIface {
 public:
  virtual ~PredictorIface() {}

  // ---- per bit ------------------------------------------------------------
  // 0: bit free; +1 / -1: the frozen alphabet forces a 1 / a 0 for the next bit.
  virtual int ChrForced() = 0;
  // Probability that the next bit is 1.
  virtual float Predict() = 0;
  // The bit after a Predict().
  virtual void Perceive(int bit) = 0;
  // A bit both sides know: Predict()+Perceive(bit) with full learning.
  virtual void ObserveKnownBit(int bit) = 0;

  // BITLSTM correction head. Returns true if the head applies to this bit
  // (head enabled, not full-alphabet, metadata switch on, pre-stage did not
  // skip) and then may rewrite p16 and set *override_flag.  HeadObserve is
  // called after the bit only when HeadAdjust returned true.
  virtual bool HeadAdjust(uint32_t* p16, bool* override_flag) = 0;
  virtual void HeadObserve(int bit) = 0;
  // Adaptive-depth pre-stage: did it skip this bit, and its logit.
  virtual bool AdSkipped() = 0;
  virtual float PreLogit() = 0;
  // End stages on the 32-bit probability; learning after the bit.
  virtual uint32_t SemCorrect(uint32_t p32) = 0;
  virtual void SemLearn(int bit) = 0;

  // ---- per byte -----------------------------------------------------------
  // Before the first bit of every stream byte, with the previous stream byte.
  virtual void SemByteStart(int prev_byte) = 0;
  // Byte forced by the transformer driver (>= 0) or -1.
  virtual int Tf1ZwangByte() = 0;
  // Feed a byte to the transformer only.
  virtual void ObserveTfOnlyByte(int c) = 0;

  // ---- after-byte hook notifications (per byte or rarer) ------------------
  virtual void SetInjected(bool on) = 0;            // global injected-byte flag
  // INTEGRATOR edit: the runner announces the length of the next injected
  // block (bytes) just before BeginInject; the transformer driver feeds the
  // last row of a block as a read row and needs to know which byte is last.
  // Default no-op, so existing predictors are unaffected.
  virtual void InjectLength(int n) { (void)n; }
  virtual void BeginInject(Inject kind) = 0;
  virtual void EndInject(Inject kind) = 0;
  virtual void SetCopyEndLen(int n) = 0;            // census injection (tf copy-end length)
  virtual void RenewWordLabel() = 0;                // word-label state renewal
  virtual void MetaLrBlockEnd() = 0;                // metadata learning-rate block end
  virtual void OnMetaEnd() = 0;                     // PPMd-side flag: end of metadata
  virtual void OnCensusLine() = 0;                  // PPMd-side line flag
  // w083: the text start has ended, page 0 begins with the next byte.
  virtual void OnPagesStart() {}
  // Slot 1 finished: the dictionary is now known to both sides. The real
  // predictor reloads the text model's dictionary, marks the dictionary as
  // present for computed values, and warms up PPMd here.
  virtual void OnDictionary(const WordList& dict) = 0;
};

// A do-nothing base for the hook notifications, so a predictor (e.g. the
// stub) only has to implement the per-bit/per-byte essentials.
class PredictorHooksNoop : public PredictorIface {
 public:
  bool HeadAdjust(uint32_t*, bool*) override { return false; }
  void HeadObserve(int) override {}
  bool AdSkipped() override { return false; }
  float PreLogit() override { return 0.0f; }
  uint32_t SemCorrect(uint32_t p32) override { return p32; }
  void SemLearn(int) override {}
  void SemByteStart(int) override {}
  int Tf1ZwangByte() override { return -1; }
  void ObserveTfOnlyByte(int) override {}
  void SetInjected(bool) override {}
  void BeginInject(Inject) override {}
  void EndInject(Inject) override {}
  void SetCopyEndLen(int) override {}
  void RenewWordLabel() override {}
  void MetaLrBlockEnd() override {}
  void OnMetaEnd() override {}
  void OnCensusLine() override {}
  void OnDictionary(const WordList&) override {}
};

// Alphabet-forced table for ChrForced(): built once from the vocabulary.
// Entry for partial-byte context ctx: +1 forced 1, -1 forced 0, 0 free.
struct VocabForced {
  int8_t f[256];
  explicit VocabForced(const Bitset256& vocab) {
    ForcedRow r;
    MakeForcedRow(vocab, &r);
    for (int i = 0; i < 256; ++i) f[i] = r.v[i] < 0 ? 0 : (r.v[i] ? 1 : -1);
  }
};

}  // namespace coder
