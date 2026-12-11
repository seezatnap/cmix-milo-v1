// fxcm.h - public interface of the fxcm text model (SPEC chapter 8).
//
// fxcm is a self-contained paq8-style context-mixing bit predictor specialised for the
// dictionary-transformed Wikipedia stream (208-value alphabet, see SPEC ch. 4).  It keeps its
// own history, parser, ~140 hashed contexts, mixer network and SSE chain.
//
// Call protocol (one instance per process is the intended use, but instances are
// independent):  for every bit of the stream, coded or not,
//      int p = fx.predict(out);   // out: 531 floats, stretched (natural logit) domain
//      fx.update(bit);
// The very first predict() of a run yields p = 2048 and no active outputs.
//
// Output columns (fxcm numbering 0..530, spec order):
//   0..499   first-layer model inputs (the order of SPEC "Layer 1": maps1, maps2, the three
//            small stationary maps, match model, hashed maps in mixing order, number-rule
//            maps, run map, five direct-state-map outputs)
//   500..515 outputs of mxA[0..15], 516 mxA[16], 517..521 mxA1[0..4]
//   522..528 stretch of: mixer p, apmA3, apmA1, apmA4, apmA2, apmA5, combined APM p
//   529      neutral (0); the integrator adds id_exclude::MixDelta here
//   530      logit of the final probability
// Inactive columns are 0 (the logit of one half).
#pragma once
#include <cstddef>
#include <cstdint>

namespace fxcm {

// Build: fxcm.cpp is the per-bit code (-O3); fxcm_parse.cpp the per-byte parser (-O2);
// fxcm_init.cpp, fxcm_tables.cpp, fxcm_stem.cpp are cold (-Os); see module.mk.  The module
// needs no exceptions or RTTI.  debug/fxcm_debug.cpp (memoryReport) is not part of the
// shipping link.  Fields marked [experiments] are honoured only when the module is built
// with -DFXCM_EXPERIMENTS=1; the shipping build hard-wires their defaults.
struct FxcmConfig {
  // 0 = table sizes of the spec (~5 GiB address space, touched lazily).  Each +1 halves the
  // hashed context maps, the direct state maps, the match table and the run map.
  int memShift = 0;
  // byte-count thresholds tuned to the transformed enwik9 (SPEC "Resets and position-
  // dependent behaviour")
  uint64_t rateStep1 = 3670016;
  uint64_t rateStep2 = 14680064;
  uint64_t deccodeFollowLimit = 448131719;
  uint64_t auxVerbLimit = 451531986;
  // first-layer dead-zone rule: 0 = spec text max(1024, elim+1) after a clean byte,
  // 1 = min(1024, elim+1).  Measured equal compression (1.6215 vs 1.6212 bpc on 1 MB);
  // the spec rule trains less, so it is the default.
  int elimRule = 0;
  // lower bound of the adaptive first-layer dead zone after a byte with misses (spec: 0)
  int elimFloor = 0;
  // adaptation shift of the ContextMap3 state->probability tables (spec: 18; used only
  // when slotMaps == 0)
  int tsRate = 18;  // [experiments]
  // Modelling fix: per-slot counting state maps (paq8-style 1/n rate, count limit
  // slotLimit) instead of the spec's one slow (2^-18) table per map: -0.07% size on 1 MB.
  // 0 = spec behaviour.
  int slotMaps = 1;  // [experiments]
  int slotLimit = 127;
  // Upper bound of the weight sets of each mixer; the selector is hashed into the cap.
  // 0 = automatic: 1024 at memShift >= 5 (streams <= 256 KB under the integrator's rule),
  // none below.  Measured on the 256 KB ladder sample: +0.01% size, -75 MiB; on 4 MB at
  // memShift 4 it would cost 0.06%.  0xFFFFFFFF = never.
  uint32_t mixerSetCap = 0;
  // Extra shrink of the direct state maps; -1 = automatic: 2 at memShift >= 5, else 0
  // (free on the ladder samples, -23 MiB at 256 KB; 0.05% on 4 MB at memShift 4).
  int dsmExtraShift = -1;
  // ContextMap3 bucket: 1 = lean 16-bit-check bucket (default, see fxcm_cm.h), 0 = spec
  int leanBuckets = 1;  // [experiments]
  // Column conversion of predict(out531): false = the outer predictor's table of the spec
  // (squash/4095, clamp [1e-4, 1-1e-4], LogitBase; one table load per column), true = raw/256
  // vectorised (the same logit without the 12-bit squash quantisation and the +-9.21 clamp;
  // |raw| <= 2047 gives |out| <= 8.0).  Does not affect fxcm's own probability.
  bool linearLogit = false;
  // Deferred expansion of once-seen contexts: 0 = eagerly at bit 0 as in the spec
  // (default); 1 = lazily at the mid-byte lookup the current byte makes anyway (measured:
  // -2% cycles but +0.13% size, so not used).
  int lazyExpand = 0;  // [experiments]
  int cm3ExtraShift = 0;  // experiment only: costs 0.18% per step at 256 KB
  // INTEGRATOR (round 5, hill-climbing proxies, REFORGE_SCALE): an extra shrink of every
  // table by exactly spec >> scaleShift on top of memShift (no 16 MiB floor, no small-input
  // policies), plus the history buffer (2^(24 - scaleShift) bytes).  0 = spec.
  int scaleShift = 0;
  // INTEGRATOR (round 5): 0 = the small-input policies (mixer set cap, extra direct-map
  // shrink, small-table shrink) stay off whatever memShift is (REFORGE_FXCM_SMALL=0).
  int smallPolicies = 1;
};

// Signals the integrator may feed (SPEC ch. 7 "Page contexts").  When useExternalSurprise is
// false fxcm runs its own surprise tracker on its own final probability.
struct FxcmExternal {
  bool useExternalSurprise = false;
  uint8_t surprise3 = 0;  // 3-bit value of the surprise tracker (s1*2 + (s16>=1))
};

class FxcmModel;  // implementation

class Fxcm {
 public:
  static constexpr int kOutputs = 531;
  static constexpr int kExported = 529;

  explicit Fxcm(const FxcmConfig& cfg = FxcmConfig());
  ~Fxcm();
  Fxcm(const Fxcm&) = delete;
  Fxcm& operator=(const Fxcm&) = delete;

  // Prediction for the next bit.  out531 may be null.  Returns the final 12-bit probability
  // that the bit is 1 (1..4095, scale 4096).
  int predict(float* out531);
  // Models-only bit prediction (keeps ContextMap/DSM/Match learning intact, skips mixers/APMs).
  int predictSkipMixer();
  // Learn the bit (0/1) that followed the last predict().
  void update(int bit);

  // Raw exported values (clamped 16-bit stretch values, spec order) of the last predict().
  const int16_t* rawPredictions() const;
  int activePredictions() const;  // 0 before the first byte, else 529
  int finalPrediction() const;    // same value predict() returned

  // Dictionary (DictNachladen).  Text: one word per line (any non a..z byte separates);
  // line number = rank.  Before a dictionary is installed, code words decode to ranks
  // with empty text (DictVorab state).
  void setDictionary(const char* data, size_t len);
  bool loadDictionaryFile(const char* path);

  FxcmExternal& external();

  // Exports for other modules
  uint32_t wrtcxt() const;     // deccode (selector of an outer mixer)
  bool tail() const;           // article tail flag (invariants::tail)
  int linkState() const;       // link-target state 0..3 (pagectx::link)
  int wordRecency() const;     // word-recency bucket 0..7 (wordrec)
  int surprise3() const;       // value used in apmA0
  static const uint8_t* wrt2b();
  static const uint8_t* wrt3b();
  // Called with every byte written to the decoded text (feeds invariants::umr / cvz).
  void setDecodedTextSink(void (*fn)(void* ctx, uint8_t ch), void* ctx);

  // Release the big tables (FreeMemory + FreeRest); the object is unusable afterwards.
  void freeMemory();
  size_t memoryBytes() const;  // address space of all tables
  void memoryReport() const;   // breakdown to stderr (debug/fxcm_debug.cpp, not shipped)

  // Diagnostics: number of nonzero slots of the hashed maps etc.
  FxcmModel* impl() { return m_; }

 private:
  FxcmModel* m_;
};

// Convert a raw fxcm stretch value (-2047..2047) the way the outer predictor does.
float rawToLogit(int raw);
// RawPredictionProbability: squash of a raw value as a float (entry 4095 is 1.0).
float rawToProbability(int raw);

}  // namespace fxcm
