// census.h - public interface of the census module (SPEC chapter 5).
//
// Two independent reversible transforms over MediaWiki XML text, plus the model-side pieces:
//
//  1. Legacy number transform (SPEC 5 "The legacy number transform"): runs first, over the
//     raw input. Rewrites numbers on census-like pages that follow from other numbers of the
//     same page into control bytes 0x01..0x05. Leaves pages the template form takes untouched.
//       legacy_encode / legacy_decode (buffers), legacy_encode_file / legacy_decode_file.
//
//  2. Template transform (SPEC 5 "census_block"): runs on the reordered page stream. Pages
//     that follow the machine-written templates are cut into a stub (left in the page stream),
//     a record (in the census line) and the template texts (pseudo-article).
//       template_split  (Zerlege)  : pages -> stubs + census line + raw pseudo-article
//       template_restore (Setze)   : stubs + census line + raw pseudo-article -> pages
//     plus file wrappers with the original side-file conventions.
//
//  3. CensusAutomaton (SPEC 5 "The model-side automaton"): byte-driven state machine run on
//     every coded stream byte in both programs; parses the census line while it is coded,
//     produces known bytes to inject, and afterwards serves per-page values and title suffixes.
//
//  4. CensusSignRule (SPEC 5 "The sign rule of the census region", invariants::CensusVz):
//     final-probability corrector for the legacy transform's 0x02/0x04/0x05 control byte.
//
// All functions are deterministic and single-threaded. Every page that does not conform
// exactly is left untouched (verified by trial inversion per page and of the whole output).
//
// Integration (what the pipeline owner must wire):
//  * compressor: legacy_encode on the raw input first; template_split on .main_reordered
//    (pages still XML); the stubs replace the page stream; the line goes behind the metadata
//    block (insert_line at the byte after the last metadata line feed); the raw pseudo-article
//    is coded by the word transform and handed to text-start slot 3 via pseudo_to_slot.
//  * decompressor: extract_line at the same boundary; word-decode slot 3 and pseudo_from_slot;
//    template_restore after the phda9 inverse; legacy_decode as the very last step.
//  * the word transform must pass bytes 0x01/0x02 of the stubs and 0x01..0x07 of the
//    pseudo-article through unchanged (they are in the 208-value alphabet).
//  * the census line uses only alphabet bytes and exactly one line feed (its last byte).
//  * compile src/census with -ffp-contract=off (the shared Makefile already does); the number
//    coder uses own exp/log/cos, so results do not depend on the C maths library.
//  * code size: every file is cold (runs once per page/record/value, never per bit) and is
//    meant for -Os; the module builds with -fno-exceptions -fno-rtti -fvisibility=hidden.
//    COMPRESSOR-ONLY translation units (for the cut-off block): census_split.cpp,
//    census_lineenc.cpp, census_legacy_enc.cpp, census_common_enc.cpp,
//    census_numcoder_enc.cpp (reached from shared code only through a pointer that write_line
//    installs). Decoder/shared:
//    census_common.cpp, census_line.cpp, census_numcoder.cpp, census_legacy.cpp,
//    census_automaton.cpp, census_signrule.cpp. Tools (never linked): src/census/tools/.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// Compile-time switch of the legacy number transform (and its sign rule). Default OFF: then
// legacy_encode/legacy_decode are exact identity functions and no legacy rule code is linked.
#ifndef CENSUS_LEGACY
#define CENSUS_LEGACY 0
#endif

namespace census {

constexpr bool kLegacyEnabled = CENSUS_LEGACY != 0;

// ============================================================ legacy number transform
struct LegacyStats {
  long pages_seen = 0;        // pages in the input
  long pages_gated = 0;       // pages passing the legacy gate (and not taken by the template)
  long pages_changed = 0;     // pages rewritten
  long pages_escaped = 0;     // pages that needed the escape marker (raw control bytes)
  long substitutions = 0;     // numbers replaced
  long bytes_removed = 0;
};
// Encodes `in` into `out`. Returns false only on internal inconsistency (never for odd input).
bool legacy_encode(const std::string& in, std::string& out, LegacyStats* st = nullptr);
bool legacy_decode(const std::string& in, std::string& out);
bool legacy_encode_file(const std::string& in_path, const std::string& out_path,
                        LegacyStats* st = nullptr);
bool legacy_decode_file(const std::string& in_path, const std::string& out_path);

// The template form's page predicate (Nimmt) on one complete page "<page>...</page>".
bool template_takes_page(const char* page, size_t n);

// ============================================================ template transform
struct KindStats {
  long pages = 0;          // pages of this kind the predicate takes
  long records = 0;        // pages that got a record
  long positions = 0;      // form positions (including duplicates)
  long variants = 0;       // variants over all positions (duplicates counted once)
  long units_auto = 0;     // automatic units over all records
  long units_text = 0;     // deviating units on pages with a record
};
struct TemplateStats {
  long pages = 0;              // all pages of the input
  long pages_taken = 0;        // pages the predicate takes
  long records = 0;            // pages with a record
  long borrowed_city_forms = 0; // non-city records encoded with the city's template
  long untouched_census = 0;   // predicate pages left as text (no automatic unit / failed)
  long trial_failures = 0;     // pages rejected by per-page trial inversion
  long bytes_in_pages = 0;     // bytes of the pages that got a record (original)
  long bytes_in_stubs = 0;     // bytes of their stubs
  long line_bytes = 0;         // census line incl. final line feed
  long pseudo_bytes = 0;       // raw pseudo-article
  long free_tokens = 0, coder_tokens = 0, escapes = 0;
  bool full_verify_ok = false; // whole-output trial inversion
  KindStats kind[8];
};
struct TemplateOptions {
  // Bytes allowed in the census line (default: the frozen 208-value coder alphabet).
  // A record whose bytes fall outside is not made (the page stays text).
  bool (*alphabet)(uint8_t) = nullptr;
  bool verify_full = true;   // run template_restore on the result and compare
};
// Zerlege. `in` is the page stream (XML pages; anything outside <page>...</page> is copied).
// Outputs: `stubs` (same layout, pages with a record replaced by stubs), `line` (the census
// line, always well-formed, ends with '\n'), `pseudo` (raw pseudo-article: segments closed by
// 0x0B, final extra 0x0B). Never fails on odd input: on any internal inconsistency it returns
// the identity (stubs = in, a line without records).
bool template_split(const std::string& in, std::string& stubs, std::string& line,
                    std::string& pseudo, TemplateStats* st = nullptr,
                    const TemplateOptions& opt = TemplateOptions());
// Setze. Returns false on malformed input (decompression must abort).
bool template_restore(const std::string& stubs, const std::string& line,
                      const std::string& pseudo, std::string& out);

// File wrappers with the original conventions (SPEC 5 "Position in the pipeline"):
//  split:   rewrites `main_path` in place; writes the census line to `side_path` and the raw
//           pseudo-article to side_path + "p".
//  restore: `side_path` holds the raw pseudo-article (ending 0x0B 0x0B) followed by the line;
//           rewrites `main_path` in place and removes the side file.
bool template_split_file(const std::string& main_path, const std::string& side_path,
                         TemplateStats* st = nullptr,
                         const TemplateOptions& opt = TemplateOptions());
bool template_restore_file(const std::string& main_path, const std::string& side_path);

// Stream helpers (Einfuegen / Entnehmen without the dictionary coding of the pseudo-article,
// which belongs to the word transform): insert the line at byte offset `pos` (directly behind
// the line feed of the last metadata line), and cut it out again (everything from `pos` up to
// and including the next line feed).
void insert_line(std::string& stream, size_t pos, const std::string& line);
bool extract_line(std::string& stream, size_t pos, std::string& line);
// Slot-3 hand-over: the coded pseudo-article without its final 0x0B 0x0B, and back.
std::string pseudo_to_slot(const std::string& coded_pseudo);   // strips the final pair
std::string pseudo_from_slot(const std::string& slot);         // appends 0x0B 0x0B

// ============================================================ model-side automaton
// Runs identically in compressor and decompressor on every coded stream byte (hook
// `CensusBlockByte` in AfterStreamByte). See SPEC 5 "The model-side automaton".
//
// Wiring:
//   * call metadata_end() when the metadata block reader reports the line feed of the last
//     metadata line (the census line starts with the next stream byte);
//   * call observe(b) for every coded (non-injected) stream byte from then on;
//   * after observe(): if block_ready(), the bytes of block() are to be injected as known
//     bytes (observed by all models, never coded); block_to_transformer() says whether the
//     transformer sees them (else they are a timestamp-skip span). Call take_block() after
//     injecting. Injected bytes must NOT be passed to observe();
//   * line_finished() turns true on the line feed that ends the census line (once);
//   * slot3_done(coded_pseudo) when slot 3 of the text start closes (coded pseudo-article);
//   * page_start(page_index) at each page start behind the text start, then title_suffix()
//     gives the coded stripped-title suffix of that page (empty for non-records);
//   * values(page) / kind(page): the decoded record table (census_werte / CensWert / CensTyp).
struct PageMeta {
  bool have = false;
  long revision_id = 0;
  long day_number = 0;   // day number of the page's revision timestamp
};
class CensusAutomaton {
 public:
  // page_meta: metadata block tables by page index (revision id, day number).
  typedef PageMeta (*PageMetaFn)(void* ctx, int page);
  explicit CensusAutomaton(PageMetaFn page_meta = nullptr, void* ctx = nullptr);
  ~CensusAutomaton();
  void metadata_end();
  void observe(uint8_t b);
  bool block_ready() const;
  const std::string& block() const;
  bool block_to_transformer() const;
  void take_block();
  bool active() const;          // inside the census line
  bool line_finished() const;   // census line complete (sticky)
  bool line_failed() const;     // the line did not parse (model side goes silent)
  // Forced-byte mask and direct bit probability override inside the census line.
  bool next_mask(bool allowed[256]) const;
  float override_prob(int bitctx, float p_cm) const;
  // After the line: per-page table
  bool has_record(int page) const;
  char kind_letter(int page) const;  // 'k','c',... or 0
  // value of the first slot with label `field` (field labels per SPEC 5 numbering), or null
  const std::string* value(int page, int field) const;
  // census_werte entry: kind letter, then (label+1, value, 0) per slot
  const std::string* werte(int page) const;
  // Field label number by name ("POP", "LAT", "INC_HH", ... as in SPEC 5 "Field labels").
  static int field_id(const char* name);
  // The transformer's value block of a page with a record, in coded wording built from the
  // forty coded pieces of slot 3 (SPEC 5 "Value block"); `coded_name` is the page name as the
  // stream codes it. The caller prepends the paragraph token, drops bytes outside the
  // transformer vocabulary and caps at 512 tokens. Empty if no record or slot 3 not seen.
  std::string value_block(int page, const std::string& coded_name) const;
  // Transformer page row: population (POP, else POP_I) and total area km2, space separated.
  std::string page_row(int page) const;
  // Packed stub segment plan for census-page modelling (w107): each segment is
  //   tag = (is_slot ? 0x80 : 0) | (tpos & 0x3F), heading, '\0', last_unit, '\0'.
  int kind_index(int page) const;
  int state_index_of(int page) const;
  uint64_t extra_meta(int page) const;  // profile | (county_h<<8) | (p0<<24) | (p1<<32)
  std::string rec_values_packed(int page) const;
  std::string stub_plan(int page, const std::string& coded_short_title) const;
  // slot 3 and page tracking
  void slot3_done(const std::string& coded_pseudo);
  void page_start(int page_index);
  const std::string& title_suffix() const;      // coded " County, Colorado" etc.
  const std::string& context_row() const;       // transformer row in front of the title
  // "located at " handling on census pages: feed coded page bytes (after slot 3); returns the
  // computed coordinate block (all models observe it; transformer as prompt) or empty.
  std::string page_byte(uint8_t b);
  // Coded forms of the degree sign, apostrophe and double quote as they appear in the coded
  // page text (defaults: UTF-8 degree sign, ' and "). Set by the integrator.
  void set_coded_marks(const std::string& deg, const std::string& apos, const std::string& quot);
  // The degree mark of the computed text behind "located at" only (default: the coded degree
  // sign of set_coded_marks; the value block keeps that one).
  void set_located_deg(const std::string& deg);
  // Number of bytes observed inside the line, injected bytes produced (statistics).
  long stat_line_bytes() const;
  long stat_injected() const;
 private:
  friend struct AutomatonAccess;
  struct Impl;
  std::unique_ptr<Impl> p_;
};

// ============================================================ census sign rule
// Only with CENSUS_LEGACY (it serves the legacy transform's 0x02/0x04/0x05 byte).
// invariants::CensusVz. Feed the decoded characters of the main context model (printable,
// tab and line feed; injected bytes excluded) through observe_char(). Before coding each bit
// of a stream byte call refine(p, partial) where p is the 12-bit probability that the bit is 1
// and partial the bits of the byte coded so far with a leading 1 (1..255); it returns the
// corrected probability (or p unchanged when silent). After the bit, update(bit).
// After the byte call byte_done(byte) (also for injected bytes, which only clear state).
class CensusSignRule {
 public:
  CensusSignRule();
  void observe_char(uint8_t c);
  bool armed() const { return armed_; }    // the next stream byte is "the field"
  int refine(int p12, int partial);
  void update(int bit);
  void byte_done();
  int context() const { return ctx_; }
 private:
  // page state
  long intro_pop_ = -1, people_ = -1;
  // sentence state
  int sent_ = 0;       // 0 none, 1 race (2 decimals), 2 age (1 decimal)
  bool bad_ = false;
  std::vector<long> shares_;
  std::string tail_;   // recent characters
  std::string num_;    // number being read
  bool armed_ = false;
  int ctx_ = 0;
  int partial_ = 1;
  // learner
  uint16_t q_[32][256];
  uint8_t n_[32][256];
  int32_t w_[32][2];
  int last_p_ = 2048, last_st_[2] = {0, 0}, last_q_ = 2048;
  void parse_num_end();
  int predict_class() const;
};

}  // namespace census
