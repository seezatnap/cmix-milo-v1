// tfdriver.h -- the coder-side transformer driver (SPEC chapter 11), clean-room.
//
// Sits between the bit-level predictor and the transformer engine (src/tf): turns completed
// coder-stream bytes into engine rows (stream rows and inserted rows), decides when the model
// is switched off (gate), builds the inserted "prompt" rows, and turns the engine's 208-way
// output into the 256-entry slot rows the predictor installs (pred::TransformerSource).
//
// Three stream forms (Config::form):
//   kPlain     every stream byte is fed; documents begin behind the page anchor (WRT form of
//              "  </page>\n") and by length.  Spec behaviour minus everything page-form specific.
//   kXmlView   GENERIC MODE (the benchmark: WRT of raw <page> records, no metadata block).  The
//              weights were trained on the page form (title line, body with single-bracket links,
//              decoded entities; no XML tags), so the driver shows the model a VIEW of the raw
//              XML that looks like the page form: the XML scaffolding between the page anchor and
//              the body is hidden (gated), the title is fed as a title line, and in title and
//              body the entity forms (&lt; &gt; &quot; &amp; and the &amp;-named ones) and the
//              bracket/brace runs (1 <-> 2) are translated on the fly; the output row is mapped
//              back to stream bytes.  Falls back to kPlain behaviour on input without the
//              <title>/<text> structure.  Not in the spec (the original feeds raw XML here).
//   kPageForm  the full enwik9 pipeline stream (metadata block, text start, pages in page
//              form): gate zone 3, stream-head document breaks, redirect merging, page rows,
//              synonyms, heading reminders, census text, forced title prefixes, rule view.
// Every feature is a switch in Features, so the integrator can turn pieces on as the pipeline
// grows; external producers are optional pointers (null = that feed is absent).
//
// Calling discipline (predictor / runner, identical on both coder sides):
//   InitialRows()                       once, before the first byte
//   StepByte(byte, injected, ppmd, mb, ml)   at every byte boundary (stream or injected byte),
//                                       after the context models and PPMd learned the byte
//   BeginInject(kind, n) / EndInject()  around runner injection blocks (n = block length if
//                                       known; see the note at BeginInject)
//   TfOnlyByte(byte, ppmd)              alias rows (inside an kAlias bracket)
//   ForcedByte()                        before each stream byte
// Every automaton advances on completed bytes only; nothing looks ahead.
//
// Determinism: integer automata; float work is a fixed sequence of IEEE operations (sqrt,
// add, multiply, divide, float16 rounding) with no library transcendental functions.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "dict/dict.h"
#include "pages/pages.h"
#include "predictor/sources.h"
#include "tf/tf.h"

namespace tfdriver {

namespace pred = neif::pred;

enum class Form { kPlain, kXmlView, kPageForm };

// Mirrors coder::Inject (same values); kept local so this module does not depend on src/coder.
enum class InjectKind : uint8_t { kPrompt = 1, kSkip = 2, kAlias = 3 };

struct Features {
  // ---- row inputs
  bool ppmd_prior = true;    // PPMd row as the prior of read rows (else prior0 everywhere)
  // Prior exponent in quarters: the PPMd row is raised to q/4 and renormalised before it is
  // given to the engine.  4 = as PPMd gives it (spec), 2 = square root, 0 = uniform,
  // -1 = default = 4 (w052; was a schedule by stream position, see MakePrior).
  // MEASURED decision (tests/tfdriver_eval_bench.cpp, page-form text, real PPMd, match channel on):
  // the weights were trained against a long-warmed PPMd; a cold PPMd is trusted by the model as
  // if it were that prior.  Bits/token of the slot row on ~125 KB with W bytes of PPMd warm-up:
  //   W = 0:      q2 1.950  q3 1.98  q4 2.06
  //   W = 130 K:  q2 1.927  q3 1.909 q4 1.934
  //   W = 900 K:  q2 1.995  q3 1.962 q4 1.965
  //   W = 1.9 M:  q2 1.954  q3 1.915 q4 1.912
  // Without the match channel the effect is ten times larger (q4 3.29, q2 2.14).
  // (That table predates the spec match channel of w040; with it, q4 wins: w040, w052.)
  int prior_power_q = -1;
  int prior_power_8 = -1;  // finer override of prior_power_q in eighths (-1 = unused)
  int prior0_mix16 = -1;   // sixteenths of prior0 blended into the tempered prior (-1 = none)
  bool match_channel = true;  // match byte/class of the longest hashed match model
  bool prev_channels = true;  // the two predecessor channels
  bool fast_weights = true;   // fw_update after every read row whose target is known
  // ---- documents
  bool doc_at_anchor = true;   // a document ends with the page anchor (consumed, not fed)
  bool doc_length_cut = true;  // and at 131,004 rows
  // ---- kXmlView parts
  bool xml_hide_head = true;  // gate the XML scaffolding, feed title as a title line
  bool xml_entities = true;   // entity forms -> page-form bytes
  bool xml_brackets = true;   // bracket / brace run swap
  bool xml_remap = true;      // output-row mapping back to stream bytes
  // Page rows from the XML header (page id, contributor, date; SPEC 11 "page metadata rows"):
  // 0 off, 1 in front of the title as in the page form (the title, which comes first in the
  // XML, is then held back and fed unpredicted with the rows), 2 behind the title line.
  // Measured (combined bits/byte): s0-128k 1.8869 / 1.8695 / 1.8688, s0-256k 1.8497 /
  // 1.8375 / 1.8365, s1-128k 1.1359 / - / 1.1239 for 0 / 1 / 2.
  int xml_page_rows = 2;
  // Pages that begin within the first xml_feed_head stream bytes get their XML scaffolding
  // (anchor to title, title to body, behind the body) fed as plain rows instead of gated: on a
  // cold start the model and its fast weights predict the repetitive XML better than the cold
  // context models, later the gate is better and saves the rows.  Measured with a per-zone
  // mixture of tf, fw and PPMd (bytes, sum of seeds 0-2), gate / feed:
  //   cold PPMd:   1k 798/627  4k 2280/2149  16k 7121/7044  64k 25680/25685
  //   warmed PPMd: 1k 518/473  4k 1890/1860  16k 6705/6732  64k 25184/25284
  uint64_t xml_feed_head = 12288;
  // The link context (z3) inside the XML view.  Off by default: the benchmark samples up to
  // 1 MB hold no link between their pages (0 mentions in 12 samples of 8 KB..256 KB, 0..3 at
  // 1 MB); on 2 MB of contiguous enwik9 it gains 0.22% for 0.0057 rows/byte (~0.3 bits/row).
  bool xml_link_context = false;
  // ---- kPageForm parts
  bool gate_metadata = true;      // zone 3 on the metadata blocks and the title of page 0
  bool head_breaks = true;        // documents begin behind the metadata block and each slot
  bool redirect_merge = true;     // a redirect page does not end the document
  bool page_rows = true;          // "#rd" and the metadata rows in front of each title
  bool synonyms = true;           // redirect titles behind the title line
  bool heading_reminders = true;  // "#<n><title>" behind every heading line
  bool census_text = true;        // census value block behind the title (needs a CensusFeed)
  bool computed_values = true;    // computed-value blocks (215 value 214)
  bool link_context = true;       // pieces of earlier pages that link to this title (z3)
  bool forced_titles = true;      // forced title prefixes (Config::forced)
  bool rule_view = true;          // readers see the text before the reversible rule stages
};

// A forced title prefix: on pages [first, last] (stream page index) the title begins with
// `prefix` (stream bytes).  Only valid with an article order that guarantees it.
struct ForcedPrefix {
  uint32_t first = 0, last = 0;
  dict::Bytes prefix;
};

// Census producer, optional.  All strings are stream bytes.  tfdriver/census_feed.h has the
// adapter over census::CensusAutomaton (CensusAutomatonFeed).
class CensusFeed {
 public:
  virtual ~CensusFeed() {}
  virtual bool HasRecord(int page) = 0;
  virtual std::string TitleSuffix(int page) = 0;   // stripped title suffix ("" if none)
  virtual std::string ContextRow(int page) = 0;    // page row in front of the title ("" none)
  virtual std::string PageRow(int page) = 0;       // "population area" ("" none)
  virtual std::string ValueBlock(int page, const std::string& coded_title) = 0;
  virtual int KindIndex(int) { return 8; }
  virtual int StateIndex(int) { return 52; }
  virtual uint64_t ExtraMeta(int) { return 0; }
  virtual std::string RecValuesPacked(int) { return std::string(); }
  virtual std::string StubPlan(int, const std::string&) { return std::string(); }
};

struct Config {
  Form form = Form::kXmlView;
  Features f;
  const dict::Dictionary* dict = nullptr;  // word list of the stream (null = empty list)
  // Stream alphabet (1 = allowed).  Bytes outside it get 0 in the slot rows.  Null = the
  // frozen 208-value set.  Must be a subset of the frozen set (the model has no other tokens).
  const uint8_t* vocab = nullptr;
  int64_t doc_cut = 131004;  // 2^17 - 68
  // kPageForm
  pages::StreamConfig stream;   // separator etc. filled from dict if left at the defaults
  pages::RedirectMarks marks;
  std::vector<ForcedPrefix> forced;
  uint64_t rule_anchor_count = 71361;  // rule region starts behind this page anchor
  CensusFeed* census = nullptr;
  // kPageForm, decompressor (w043): `dict` points at a word list that is still empty and is
  // filled at the end of slot 1, when the word list has been decoded from the stream; the
  // caller then calls DictionaryReady.  Until then the page anchor is stream.separator (the
  // compressor's anchor of the same word list) and nothing else reads the word list: the
  // rule view, the computed values, the "#rd" row and the redirect marks are first used on
  // the pages, behind the text start.
  bool dict_late = false;
};

struct Stats {
  uint64_t stream_bytes = 0, injected_bytes = 0, tf_only_bytes = 0, skipped_bytes = 0;
  uint64_t rows = 0, read_rows = 0, stream_rows = 0, inserted_rows = 0;
  uint64_t gated_bytes = 0, pending_bytes = 0, docs = 0, fw_updates = 0, warm_rows = 0;
  // inserted rows by producer
  uint64_t rows_view = 0, rows_inject = 0, rows_alias = 0, rows_page = 0, rows_synonym = 0,
           rows_heading = 0, rows_census = 0, rows_computed = 0, rows_link = 0;
  uint64_t link_prefixes = 0;
  int64_t longest_doc = 0;
};

// Optional per-row trace (tests).
struct RowTrace {
  int token;
  bool read;
  int prev1, prev2, match_byte, match_class;
  uint32_t prior_hash;  // FNV-1a over the 208 fp16 prior values
  int producer;         // 0 stream, 1 view, 2 inject, 3 alias, 4 page, 5 synonym, 6 heading,
                        // 7 census, 8 computed, 9 link
};

class Driver final : public pred::TransformerSource {
 public:
  Driver(const tf::Container& weights, const Config& cfg);
  ~Driver() override;
  Driver(const Driver&) = delete;
  Driver& operator=(const Driver&) = delete;

  // ---- pred::TransformerSource
  const pred::GateCtx* Gate() override;
  const float* LastHidden() override;
  pred::SlotRows InitialRows() override;
  pred::SlotRows StepByte(uint8_t byte, bool injected, const float* ppmd_row, int match_byte,
                          int match_len) override;
  void TfOnlyByte(uint8_t byte, const float* ppmd_row) override;
  int ForcedByte() override;

  // ---- runner hooks
  // n: number of bytes of the block if the caller knows it (the spec feeds the last row of a
  // block read with the PPMd prior and all others unread with prior0).  With n < 0 the driver
  // cannot know which byte is last before EndInject: it then holds each byte back by one and
  // feeds the last one at EndInject, whose returned rows the predictor should install (needs a
  // predictor hook; without it the next byte keeps the neutral row of the injected byte).
  void BeginInject(InjectKind k, int n = -1);
  pred::SlotRows EndInject(InjectKind k);
  // Census copy-end mark: with n > 0 the byte of the running prompt block at which the
  // remaining count (that byte included) equals n is followed by the end mark 214.
  void SetCopyEndLen(int n);
  // Config::dict_late: the word list *cfg.dict has been filled (end of slot 1); marks are the
  // redirect marks of that word list.  Rebuilds what the driver derived from the word list.
  void DictionaryReady(const pages::RedirectMarks& marks);

  // The synonym set of the title that closed with the last byte (kPageForm): the alias
  // context (pages::AliasContext::set_synonyms) must leave these rows out of its block.
  // Returns false if no set is pending; consumes it.
  bool TakeSynonyms(uint64_t* title_key, std::vector<uint64_t>* keys);
  // kPageForm: the alias table of SPEC 4, fed the original page text through the rule view, with
  // the census title suffix on census pages; *closed_now: a title closed in it with the last
  // stream byte.  The alias rows (pipeline::AliasSetup::table) read it.  Null in other forms.
  const pages::AliasTable* AliasTable(bool* closed_now) const;

  // Optional start-up warm-up of the fast-weight head: runs the engine over the built-in page
  // WarmText() (in its XML view form, prior0 as the prior, every row read and followed by a
  // fast-weight update) `repeats` times, then starts a new document.  The fast weights keep
  // what they learned; everything else starts as if nothing had been fed.  Call once, before
  // InitialRows(), identically on both sides.  Cost: about 1,800 rows per repeat.
  void WarmUp(int repeats = 1);

#if SEMCACHE_CATKEY
  // SEMCACHE source: two consecutively stored, independently RMS-normalized reads (384 floats).
  const float* CatKey() const;
#endif
  const float* LastKey() const;  // SEMCACHE key source (192 floats, stable pointer)
  int Width() const;
  const Stats& stats() const;
  // Row trace for the tests: every fed row is passed to fn(ctx, row) (null = off).
  void SetTraceFn(void (*fn)(void* ctx, const RowTrace& r), void* ctx);
  void SetTrace(std::vector<RowTrace>* t) {  // convenience: collect into a vector
    SetTraceFn(t ? &PushTrace : nullptr, t);
  }
  // Test hook: with the engine off every automaton runs but no row is computed (rows are
  // counted; returned live rows are stale).  Never use on a coding path.
  void SetEngineEnabled(bool on);
  tf::Engine& engine();

  struct Impl;

 private:
  static void PushTrace(void* ctx, const RowTrace& r) {
    static_cast<std::vector<RowTrace>*>(ctx)->push_back(r);
  }
  std::unique_ptr<Impl> m_;
};

// ---- helpers shared with the tests
// Token index of a stream byte (rank in the frozen set), -1 outside it.
int TokenOf(uint8_t b);
int ByteOf(int token);  // inverse for 0..207
// The derived replacement prior of inserted rows (208 fp16-representable floats, token order).
const float* Prior0();
// The built-in page of WarmUp (raw XML page record, ~3.3 KB); "" unless compiled with
// -DTFDRIVER_WARM_TEXT (static bytes count toward the prize score).
const char* WarmText();

}  // namespace tfdriver
