// integ.h - public header of the integration layer (src/integ/).
//
// Glues the separately written modules into one compressor:
//
//   input --(src/dict WRT, optional dictionary)--> coder stream
//         --(coder::Runner<integ::Pred> + grammar automaton)--> arithmetic code
//
// integ::Pred is the predictor type the coding loop is instantiated with.  It
// is a `final`, non-virtual class whose per-bit methods are inline forwarders
// to neif::pred::Predictor (itself a non-virtual class), so there is no
// virtual call per bit between the coder and the predictor.  Inside the
// predictor each model is reached through one virtual call per source per bit
// (src/predictor/sources.h); those sources are the adapters of this module:
//
//   models::ModelLayer    -> ContextModelSource   (sources_models.cpp)
//   fxcm::Fxcm            -> TextModelSource      (sources_fxcm.cpp)
//   ppmd::Model           -> ByteModelSource      (sources_ppmd.cpp)
//   tf::Engine + driver   -> TransformerSource    (tf_driver.cpp)
//   semcache::SemCache    -> SemCacheSource       (semcache.h's SemCacheAdapter)
//   (identifier exclusion, ch.3: absent, the predictor's null source)
//
// Every source can be switched off at run time (Options::sources); an absent
// source is simply a null pointer in pred::PredictorSources, which the
// predictor treats as silent columns / neutral rows / has_transformer=false.
// Which sources ran is written into the container, so the decompressor builds
// exactly the same predictor.  Modules can also be left out at link time
// (INTEG_HAVE_<MODULE>, set by the Makefile from INTEG_WITH).
#pragma once
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "coder/coder.h"
#include "dict/dict.h"
#include "pages/pages.h"
#include "predictor/predictor.h"

namespace integ {

namespace pred = neif::pred;

// Source bits (container byte 2).
enum : uint32_t {
  kSrcModels = 1u << 0,
  kSrcFxcm = 1u << 1,
  kSrcPpmd = 1u << 2,
  kSrcTf = 1u << 3,
  kSrcSem = 1u << 4,
  kSrcAll = 0x1f,
};
// Sources linked into this binary.
uint32_t CompiledSources();
// "models,fxcm,ppmd,tf,sem" <-> mask; Parse accepts "all", "none", "-x" to
// remove from all.  Returns false on an unknown name.
bool ParseSources(const std::string& s, uint32_t* mask);
std::string SourcesName(uint32_t mask);

// Transformer-driver settings that change the model (recorded in the
// container when the transformer runs; see EncodeTf/DecodeTf in generic.cpp).
// Defaults = the driver's defaults (tfdriver::Features).
struct TfSetup {
  bool xml_view = true;     // tfdriver::Form::kXmlView (else kPlain)
  int prior_q = -1;         // Features::prior_power_q, -1..4
  int page_rows = 2;        // Features::xml_page_rows, 0..2
  // feature switches (true = on)
  bool match = true, prev = true, fw = true, hide = true, entities = true, brackets = true,
       remap = true, ppmd_prior = true;
};

// Table-scale knobs for the hill-climbing proxies (scripts/hillclimb): a mini
// corpus run with its tables sized as enwik9's would be, then shrunk by s, so
// it sees enwik9's table load factors.  Compressor-only switches, recorded in
// the container (one 16-bit field) so -x/-u reproduce them.
//   REFORGE_SCALE=s          s = log2(enwik9 stream / this stream), fractional,
//                            0 < s < 16 (kept in 1/256 steps)
//   REFORGE_SCALE_RECORDS=1  with s: also the mixer record cap 10000 >> s (min 64)
//   REFORGE_FXCM_SMALL=0     fxcm's small-input policies off at any memShift
struct ScaleKnobs {
  int scale_q = 0;         // s * 256 (0 = off)
  bool records = false;
  bool fxcm_small = true;
  bool Any() const { return scale_q != 0 || records || !fxcm_small; }
  double Scale() const { return double(scale_q) / 256.0; }
  uint16_t Pack() const {
    return uint16_t((scale_q & 0x1FFF) | (records ? 0x4000 : 0) | (fxcm_small ? 0 : 0x8000));
  }
  static ScaleKnobs Unpack(uint16_t v) {
    ScaleKnobs k;
    k.scale_q = v & 0x1FFF;
    k.records = (v & 0x4000) != 0;
    k.fxcm_small = (v & 0x8000) == 0;
    return k;
  }
};
// Reads the three environment switches (false: a malformed REFORGE_SCALE).
bool ScaleKnobsFromEnv(ScaleKnobs* k);

struct Options {
  // Wanted sources (intersected with what is compiled/possible).  Default:
  // all.  SEMCACHE was off in round 2 (+0.4%); its owner's end-stage fix
  // (SemEndParams, sem_columns off) makes it a gain (ladder 66,206 vs 66,223
  // B, 1 MB -0.13%, 4 MB -0.22%), so it is on again.
  uint32_t sources = kSrcAll;
  // The transformer runs by default only on streams coded with the dictionary
  // its weights were trained against (token meanings); main.cpp decides by
  // comparing the word list with the pairing dictionary (REFORGE_TF_DICT).
  // tf_force (REFORGE_SOURCES given): run it with any dictionary.
  bool tf_dict_ok = false;
  bool tf_force = false;
  std::string weights_path;       // transformer container ("" = no transformer)
  TfSetup tf;
  bool tf_trial = true;           // small inputs: also try the other driver form
  int fxcm_shift = -1;            // -e: fxcm memShift override (REFORGE_FXCM_SHIFT), -1 auto
  uint32_t e_off = 0;             // -e: pieces to switch off (kEOff*, REFORGE_E_OFF), recorded
  ScaleKnobs knobs;               // REFORGE_SCALE & co. (see above), recorded
  bool verbose = false;           // statistics on stderr
  bool timers = false;            // per-phase timing on stderr
  // w248 (memory, byte-identical): -e writes the header and the payload of a pipeline archive
  // straight to out_file as they are produced (the output vector stays empty; ~90 MB less at
  // the end of an enwik9 run, no doubling copy); -x reads the payload from in_file, whose
  // first in.size() bytes the caller passed in `in` (at least the header).
  FILE* out_file = nullptr;
  FILE* in_file = nullptr;
};

// Everything the predictor needs that is fixed for one stream (identical on
// both sides; derived only from the container header).
struct StreamSetup {
  coder::Bitset256 vocab;          // stream alphabet
  bool full_alphabet = false;      // vocabulary kind 0 (aux stream)
  uint64_t length = 0;             // coder-stream length (table sizes derive from it)
  uint32_t sources = 0;            // the sources that run
  const dict::Dictionary* dict = nullptr;  // the word list (null/empty: none)
  std::string weights_path;
  TfSetup tf;
  uint8_t weights_check = 0;       // filled by the predictor: fold of the weights hash
  bool verbose = false;
  // ---- enwik9 pipeline (-e/-x, src/pipeline) ----
  // The dictionary reaches the models at the end of slot 1 (OnDictionary);
  // dict above stays null.  No census line: the metadata end also ends the
  // PPMd metadata mode (both restart latches).
  bool pipeline = false;
  int sem_ring_cap = -1;  // log2 of ring capacity (-1: natural size)
  bool full_semcache = false;  // 24 slots per bucket and the larger -e memory budget (w223)
  pred::IdExclusionSource* idx = nullptr;  // identifier exclusion (pages::IdExclude)
  // Without a transformer: a gate-only source publishes this zone (the
  // metadata block as zone 3) so the final mixer rows, the lx1_agree
  // selector and the end stages see the zones as chapter 6 intends.
  const pred::GateCtx* zone_gate = nullptr;
  // census line in the stream: the metadata end and the census line end are
  // the two PPMd restart latches; the driver reads the census automaton
  bool census_line = false;
  void* census_ca = nullptr;  // census::CensusAutomaton* (units-owned)
  // transformer driver in page form: the compressor gives it the word list from the
  // start (the weights' pairing dictionary); the decompressor learns it from slot 1
  // (tf_dict_fill below)
  bool tf_page_form = false;
  bool tf_forced_titles = true;  // tfdriver::Features::forced_titles (header bit kEOffForce)
  const dict::Dictionary* tf_dict = nullptr;
  pages::StreamConfig tf_stream;
  pages::RedirectMarks tf_marks;
  uint64_t rule_anchor_count = 0;
  // Decompressor (w043): the pairing dictionary is the word list of slot 1.  *tf_dict starts
  // empty (the driver runs with tfdriver::Config::dict_late, its page anchor taken from
  // tf_stream.separator); at the end of slot 1 OnDictionary calls tf_dict_fill, which fills
  // *tf_dict from the decoded word list and returns its redirect marks (false: unusable),
  // and then hands the marks to the driver.
  bool (*tf_dict_fill)(void* ctx, const coder::WordList& wl, pages::RedirectMarks* marks) = nullptr;
  void* tf_dict_ctx = nullptr;
  // symmetry log (REFORGE_SYNC_LOG): rolling hash of the coded probabilities
  bool sync_hash = false;
  int fxcm_shift = -1;  // fxcm memShift override (-1: SizingFor); recorded in the 'e' container
  ScaleKnobs knobs;     // table-scale knobs (recorded in both containers)
};

// Loads (decodes) a transformer container; the decoded form is reused in
// memory for the rest of the process.  *fnv: FNV-1a 64 of the container file.
struct WeightsInfo {
  uint64_t fnv = 0, size = 0;
  bool from_cache = false;
  double seconds = 0;
};
uint8_t WeightsCheck(uint64_t fnv);  // 8-bit fold (container byte)
bool LoadWeights(const std::string& path, void* container /* tf::Container* */, WeightsInfo* wi,
                 std::string* err);

struct Session;  // owns the models and adapters (pred.cpp)

// The predictor type of the coding loop (duck-typed to coder::PredictorIface,
// see src/coder/predictor_iface.h).  Per-bit calls are inline forwards.
class Pred final {
 public:
  explicit Pred(const StreamSetup& s);
  ~Pred();
  Pred(const Pred&) = delete;
  Pred& operator=(const Pred&) = delete;

  // ---- per bit (hot) ----
  inline int ChrForced() { return p_->ChrForced(); }
  inline float Predict() { return p_->Predict(); }
  inline void Perceive(int bit) { p_->Perceive(bit); }
  inline void ObserveKnownBit(int bit) { p_->ObserveKnownBit(bit); }
  inline bool HeadAdjust(uint32_t* p16, bool* ov) {
    if (!p_->BitHeadApplies()) return false;
    *p16 = p_->BitHeadAdjust(uint16_t(*p16));
    *ov = p_->Override();
    return true;
  }
  inline void HeadObserve(int bit) { p_->BitHeadObserve(bit); }
  inline bool AdSkipped() { return p_->Skipped(); }
  inline float PreLogit() { return p_->PreLogit(); }
  inline uint32_t SemCorrect(uint32_t p32) {
    p32 = p_->SemCorrect(p32);
    if (sync_) sync_h_ = (sync_h_ ^ p32) * 0x100000001b3ull;  // REFORGE_SYNC_LOG
    return p32;
  }
  inline void SemLearn(int bit) { p_->SemLearn(bit); }

  // ---- per byte ----
  inline void SemByteStart(int prev) { p_->SemByteStart(uint8_t(prev)); }
  inline int Tf1ZwangByte() { return p_->Tf1ZwangByte(); }
  inline void ObserveTfOnlyByte(int c) { p_->ObserveTfOnlyByte(uint8_t(c)); }

  // ---- runner hooks (rare) ----
  void SetInjected(bool on);  // per injected block (rare)
  void InjectLength(int n) { inject_n_ = n; }
  void BeginInject(coder::Inject kind);
  void EndInject(coder::Inject kind);
  void SetCopyEndLen(int n);
  inline void RenewWordLabel() { p_->RenewWordLabel(); }
  inline void MetaLrBlockEnd() { p_->MetalrBlockEnde(); }
  inline void OnPagesStart() { p_->ForgetMixerRecords(); }
  void OnMetaEnd();
  void OnCensusLine();
  void OnDictionary(const coder::WordList& dict);

  pred::Predictor& predictor() { return *p_; }
  Session& session() { return *s_; }
  void PrintStats(FILE* f) const;
  uint8_t WeightsCheckByte() const;  // WeightsCheck of the loaded weights (0 without tf)
  // The driver's synonym set of the title that just closed (page form), for
  // the alias context; false if none (or no transformer).
  bool TakeSynonyms(uint64_t* title_key, std::vector<uint64_t>* keys);
  // The transformer driver's alias table (a pages::AliasTable; null without a page-form driver).
  const void* DriverAliasTable(bool* closed_now) const;

 private:
  std::unique_ptr<Session> s_;
  pred::Predictor* p_ = nullptr;
  int inject_n_ = -1;
  bool sync_ = false;
  uint64_t sync_h_ = 0xcbf29ce484222325ull;

 public:
  uint64_t SyncHash() const { return sync_h_; }
};

// ------------------------------------------------------- coding loop
// The coding loop Runner<Pred> is instantiated only in run_hot.cpp (-O3);
// everything else calls these (grammar_wl: InitGrammar over [lo, hi)).
struct RunArgs {
  const coder::RunnerConfig* cfg = nullptr;
  coder::Units units;
  const coder::WordList* grammar_wl = nullptr;
  uint64_t lo = 0, hi = 0;
};
bool RunEncode(Pred& p, const RunArgs& a, coder::ByteSource& src, coder::ByteSink& sink,
               coder::RunnerStats* st = nullptr);
bool RunDecode(Pred& p, const RunArgs& a, coder::ByteSource& src, coder::ByteSink& sink,
               coder::RunnerStats* st = nullptr);

// ------------------------------------------------------- enwik9 pipeline
// reforge -e / -x: the full chain of src/pipeline around the coding loop
// with the stream units; falls back to the generic container ('s') when the
// input is not enwik-like.  Container 'e':
//   0 'e', 1 flags (bit 0 grammar in the text start, bit 1 strict UTF-8,
//   bit 2 the transformer's pairing-dictionary check byte follows),
//   2 source mask in bits 0-4 and full SEMCACHE layout in bit 5,
//   [tf settings, weights check, pairing check] when tf runs,
//   LEB128 skip, LEB128 rule anchor count, LEB128 separator length +
//   separator bytes, LEB128 stream length, payload.
// REFORGE_E_OFF names -> bits (A/B of the pipeline pieces; recorded in the archive)
enum : uint32_t {
  kEOffReorder = 1, kEOffCmtidx = 2, kEOffKomm = 4, kEOffAan = 8, kEOffTitle = 16, kEOffLink = 32,
  kEOffIsbn = 64, kEOffIdx = 128, kEOffTs = 256, kEOffAuthor = 512,
  // bit 1024 is the opposite: the gate-only zone source ON (measured at 10 MB
  // without tf: +167 B, so off by default; REFORGE_E_OFF name "zone" sets it)
  kEZoneOn = 1024,
  kEOffAlias = 2048, kEOffCensus = 4096,
  // no forced "Image:" title prefix in the image block (set by the compressor itself when a
  // title of that block does not begin with it)
  kEOffForce = 8192,
};
bool ParseEOff(const std::string& s, uint32_t* off);  // "reorder,cmtidx,komm,aan,title,link,isbn,idx,ts,author,zone,alias,census,force"

struct EnwikReport {
  bool pipeline = false;          // false: generic fallback
  std::string note;
  size_t input = 0, stream = 0, output = 0;
  size_t meta_end = 0, text_start_end = 0;
  // output bytes (coder position) when the stream passed these points
  uint64_t out_at_meta = 0, out_at_text_start = 0, out_at_redirects = 0;
  // the same at the exact byte, finer: [0] the archive header, then the output
  // behind the metadata block, census line, slot 1, slot 2, slot 3, redirect block
  uint64_t out_at[7] = {};
  size_t rule_start = 0;
  double t_transform = 0, t_code = 0, t_total = 0;
  uint32_t sources = 0;
};
// `in` is released (emptied) once the transforms succeeded, so that the
// coding loop does not hold the input next to the stream.
bool CompressEnwik(std::vector<uint8_t>& in, const dict::Dictionary* d, const Options& o,
                   std::vector<uint8_t>* out, EnwikReport* rep = nullptr);
// The word list of the input itself (dict::DeriveDictionary; compressor only).
bool DeriveWordList(const std::vector<uint8_t>& in, dict::Dictionary* d);
// words (optional): the word list of slot 1 (left as it is for a generic-container archive,
// rep->pipeline false); comp9's packed dictionary block is decoded this way (src/coder/bundle.h)
bool DecompressEnwik(const std::vector<uint8_t>& in, const Options& o, std::vector<uint8_t>* out,
                     EnwikReport* rep = nullptr, dict::Dictionary* words = nullptr);

// ---------------------------------------------------------------- container
// The generic-mode container written by `reforge -g` (not the spec's
// archive9; the test/benchmark vehicle):
//   0      's'  (magic + layout version)
//   1      flags: bits 0-1 vocabulary kind (0 all 256, 1 frozen 208, 2 bitmap
//          follows), bit 2 WRT applied, bit 3 grammar automaton on, bit 4
//          grammar strict UTF-8, bit 5 zone-start byte follows, bit 6
//          dictionary used (checksum byte follows), bit 7 the WRT segment
//          header is not coded (rebuilt from the input length N)
//   2      bits 0-4 source mask (kSrc*), bit 5 the WRT flag byte 0x07 is not
//          coded either, bit 6 ISBN check characters were dropped (IsbnPack)
//   [1]    dictionary checksum (bit 6)
//   [1-2]  transformer driver settings (TfSetup; when tf runs)
//   [1]    weights check (8-bit fold of the container's FNV-1a; when tf runs)
//   [32]   vocabulary bitmap (kind 2)
//   [1]    grammar zone start (bit 5; default 0 with the header cut, else 7)
//   LEB128 coder-stream length n
//   [LEB128 input length N] (byte 1 bit 7)
//   ...    arithmetic-coded payload
struct Report {
  uint64_t input = 0, stream = 0, output = 0;
  bool wrt = false, grammar = false;
  int vocab_kind = 0;
  uint32_t sources = 0;
  coder::RunnerStats runner;
  double t_setup = 0, t_code = 0, t_total = 0;
};

// dict may be null or empty (no word list; the WRT then only folds case and
// escapes).  On failure returns false and prints a reason.
bool Compress(const std::vector<uint8_t>& in, const dict::Dictionary* dict, const Options& o,
              std::vector<uint8_t>* out, Report* rep = nullptr);
bool Decompress(const std::vector<uint8_t>& in, const dict::Dictionary* dict, const Options& o,
                std::vector<uint8_t>* out, Report* rep = nullptr);

// Model table sizes as a function of the stream length (exposed for tests).
struct Sizing {
  int models_history_bits, models_match_bits, models_indirect_bits;
  int fxcm_mem_shift;
  uint64_t ppmd_area;                  // bytes (0: PPMd's own rule)
  double est_mib = 0, budget_mib = 0;  // estimated coding-phase memory and the budget
  // ---- table scale (ScaleKnobs; all neutral without REFORGE_SCALE) ----
  double scale = 0;                    // s
  uint64_t n = 0;                      // the stream length
  uint64_t n_eq = 0;                   // the stream length the sizes are chosen for (n * 2^s)
  int scale_shift = 0;                 // round(s): the integer shrink of the hashed tables
  int fxcm_scale_shift = 0;            // fxcm's extra exact shrink (FxcmConfig::scaleShift)
  double pos_factor = 1;               // fxcm position thresholds x this (2^-s)
  double stair_div = 1;                // mixer staircase thresholds / this (2^s)
  int max_records = 10000;             // mixer record cap
  int sem_bucket_slots = 16;
  int sem_ring_log2 = 0, sem_table_bits = 0, sem_history_log2 = 0;  // SEMCACHE (0: not run)
};
// The full-capacity -e profile (24-slot SEMCACHE buckets paired with the
// 1,024 MiB paged PPMd pool, w223) keeps projected peak RSS under 9.7 GiB.
// Older archives used 9,000 MiB in the fxcm decision.
constexpr double kMemBudgetMiB = 10420.0;
// sem_ring_cap: the SEMCACHE ring cap of the stream kind (-1: none); sem:
// SEMCACHE runs (both are known to both sides before the first bit).
Sizing SizingFor(uint64_t stream_len, int sem_ring_cap = -1, bool sem = true,
                 const ScaleKnobs& knobs = ScaleKnobs(), bool full_semcache = false);
// one line of effective sizes (REFORGE_VERBOSE "sizing:")
std::string SizingLine(const Sizing& z, int fxcm_shift_override);

double Now();  // monotonic seconds

}  // namespace integ
