// pages.h -- public interface of the page subsystem (SPEC chapter 3).
//
// Clean-room implementation of: the split of an enwik-style XML dump into
// pages and surrounding bytes, the comment-index transform (cmtidx), the
// article order (redirect block, classes, calendar block, similarity
// clusters, optional order residual), the repeated-comment transform (komm),
// the page/header transform ("phda9": entity and bracket recoding, compact
// page form, metadata block in text form), the metadata block in coder form
// (revision-id interpolation, timestamp forms, packed IPv4, contributor
// marks), the text start (three pseudo-article slots, contributor article,
// dictionary article) and the coding-loop automata of the chapter.
//
// Pipeline position (compressor):
//   input --pages::encode--> "ready" text  --(ISBN, WRT: other modules)-->
//   --pages::meta_pack--> --(census line insert, rule stages: others)-->
//   --pages::text_start_pack--> coder stream.
// Decompressor: the exact reverse (text_start_unpack, rule stages back,
// meta_unpack, census extract, WRT decode, pages::decode).
// meta_pack/unpack and text_start_pack/unpack only rely on the WRT leaving
// digits, '-', '+', '.', tab and line feed unchanged (SPEC 4: it does).
//
// All functions are deterministic and single-threaded.
#pragma once

// Native text form (FormMode::kNative): compiled in only with
// -DPAGES_NATIVE_FORM=1. Off by default: the shipped transformer weights
// were trained on the SPEC form; without it kNative requests use kSpec.
#ifndef PAGES_NATIVE_FORM
#define PAGES_NATIVE_FORM 0
#endif
// Files of the module (for the build):
//   shared / decoder / coding loop: util.cpp dec_form.cpp automata.cpp idexclude.cpp
//   compressor only (cut from the decompressor): enc_xml.cpp enc_form.cpp enc_order.cpp
//   optional: native.cpp (empty unless PAGES_NATIVE_FORM)
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace pages {

// ===================================================================
// 0. Text form
// ===================================================================
// kSpec (default): every byte inside title, text, comment and mark lines is
// the SPEC's (hent/hent2/hent5/removeamp/hent9, "&&" forms, always a comment
// line) -- what the shipped transformer weights were trained on.
// kNative: our cleaner form (one '&' per wiki ampersand, own entity codes,
// removeamp everywhere, comment line only when there is a comment), for
// retrained weights. The decoder learns the form from H1 (kFlagSpecForm).
enum class FormMode : int { kSpec = 0, kNative = 1 };
enum class FieldKind : int { kTitle = 0, kText = 1, kComment = 2, kMarkName = 3 };

// ===================================================================
// 1. Page records
// ===================================================================

// One <page> element in the strict shape of the 2006 dump. All text fields
// are kept exactly as in the XML file (entity-escaped).
struct Page {
  std::string title;
  uint64_t id = 0;
  bool has_restrictions = false;
  std::string restrictions;
  uint64_t rev_id = 0;
  std::string timestamp;  // "YYYY-MM-DDTHH:MM:SSZ"
  bool is_ip = false;
  std::string contributor;  // username or ip text
  uint64_t user_id = 0;     // only for usernames
  bool minor = false;
  bool has_comment = false;
  std::string comment;
  bool text_self_closing = false;  // <text xml:space="preserve" />
  std::string text;

  // ---- transform state, not part of the XML ----
  // cmtidx: 0 none, 1 heading index, 2 escaped section name
  int cmt_mark = 0;
  uint32_t cmt_index = 0;
  std::string cmt_name;
  // komm: 0 plain comment, 1 list number (comment holds the decimal number),
  // 2 new body that needs the 0x04 escape
  int komm = 0;
};

// Strict parser: true iff `xml` (from "  <page>\n" to "  </page>\n"
// inclusive) has the canonical shape and every field passes the
// conformance tests that make all page transforms invertible.
bool parse_page(std::string_view xml, Page& p, FormMode m = FormMode::kSpec);
// Canonical XML writer (exact inverse of parse_page on conforming pages).
void write_page(const Page& p, std::string& out);

// The input as conforming pages plus "junk" (everything else: the intro,
// the coda, malformed or non-conforming page records, bytes between pages).
struct Document {
  struct Junk {
    size_t before;  // stands in front of pages[before] (== pages.size(): at end)
    std::string bytes;
  };
  std::vector<Page> pages;  // original order
  std::vector<Junk> junk;   // ascending `before`, adjacent pieces merged
};
Document parse_document(std::string_view input, FormMode m = FormMode::kSpec);
std::string write_document(const Document& d);

// ===================================================================
// 2. Field transform (entity + bracket recoding)
// ===================================================================
// to_form: XML-escaped field -> page-form bytes. Returns false if the field
// is not strict (raw '"', '<', '>', an '&' that is not one of the four XML
// entities, or a control byte other than tab/LF; text bodies of the SPEC
// form also admit the census control bytes 0x01..0x05).
#if PAGES_NATIVE_FORM
bool field_to_form(std::string_view xml, std::string& out);
bool field_from_form(std::string_view form, std::string& out);
#endif
// Either form, by field kind (only kText differs in kSpec: removeamp on all
// lines of a multi-line text but the last).
bool encode_field(FormMode m, FieldKind k, std::string_view xml, std::string& out);
bool decode_field(FormMode m, FieldKind k, std::string_view form, std::string& out);
bool spec_encode_field(FieldKind k, std::string_view xml, std::string& out);
bool spec_decode_field(FieldKind k, std::string_view form, std::string& out);

// ===================================================================
// 3. Comment index (cmtidx) and repeated comments (komm)
// ===================================================================
// Moves a leading "/* SEC */ " of the comment into the mark (heading index
// or escaped name). Returns true if the page changed.
// kSpec: like the SPEC, an escaped name that contains an entity ('&') leaves
// the page untouched.
bool cmtidx_encode(Page& p, FormMode m = FormMode::kSpec);
// Inverse; false on a malformed mark.
bool cmtidx_decode(Page& p);
// Over pages in stream order; pages [0, redirect_block) are skipped.
void komm_encode(std::vector<Page>& stream, size_t redirect_block);
bool komm_decode(std::vector<Page>& stream, size_t redirect_block);

// ===================================================================
// 4. Article order
// ===================================================================
enum PageClass : int {
  kNormal = 0, kCensus = 1, kImage = 2, kDisambig = 3, kGeoDisambig = 4,
  kNameDisambig = 5, kExcluded = 6, kCalendar = 7, kProject = 8,
};

// Stream page index at which each block starts (redirect block starts at 0).
struct ClassBounds {
  size_t normal = 0, calendar = 0, census = 0, image = 0, project = 0,
         disambig = 0, geo = 0, name = 0, end = 0;
};

struct OrderResult;
struct OrderOptions {
  // Decoded order residual in the SPEC format (head of LEB128 varints, then
  // the arithmetic-coded symbols). Used instead of our search if set and
  // residual_decoder is set (to decode_order_residual, which lives in
  // enc_residual.cpp so that the shipping compressor need not link it).
  const std::string* residual = nullptr;
  bool (*residual_decoder)(const std::vector<Page>&, const std::string&, OrderResult&) = nullptr;
  // Our clustering parameters (see order.cpp for the rationale).
  int join_threshold = -1;  // -1: default
  bool verbose = false;
  // Page ids of the normal articles in the original's order (orig_order_ids): our normal
  // block is re-sorted by it (w175); pages it does not list keep our order behind them.
  const std::vector<uint64_t>* orig_ids = nullptr;
  // w180: where the original's stream puts those pages (orig_order_ids): its front block holds
  // orig_extra pages more than our redirect block, and its calendar block sits after its
  // orig_cal_at-th normal article.  Written to the head (kFlagOrigIndex) for meta_page_index.
  size_t orig_extra = 0, orig_cal_at = 0;
  // w221: sizes of the original's clusters along its axis (orig_order_ids; they partition
  // orig_ids).  With it the pages of each cluster are re-chained by similarity (enc_order.cpp).
  const std::vector<uint32_t>* orig_clusters = nullptr;
};

struct OrderResult {
  std::vector<uint32_t> order;  // stream order as indices into the pages
  size_t redirect_block = 0;    // pages [0, redirect_block) of `order`
  ClassBounds bounds;
  size_t clusters = 0;
  size_t orig_ranked = 0;  // normal pages placed by OrderOptions::orig_ids
  int64_t threshold = 0;  // join threshold the search used
  std::string error;  // non-empty if the residual could not be used
};

// Redirect test of the order (text starts with a redirect mark).
bool is_redirect_text(std::string_view xml_text);
int page_class(const Page& p);  // census/image/disambig.../calendar/project
// The article order of cmix-neif-2.0 on enwik9 (orig_order.cpp, compressor only): the page
// ids of its normal articles in its stream order, decoded from its shipped residual on the
// raw input.  False (ids empty) when the residual does not decode on this input.
#ifndef PAGES_ORIG_ORDER
#define PAGES_ORIG_ORDER 1
#endif
// w221: inside each of the original's clusters, the pages in a similarity chain instead of
// descending page id (enc_order.cpp chain_clusters; compressor only, the decoder reads the order)
#ifndef PAGES_INTRA_CHAIN
#define PAGES_INTRA_CHAIN 1
#endif
bool orig_order_ids(std::string_view input, std::vector<uint64_t>& ids, size_t* extra = nullptr,
                    size_t* cal_at = nullptr, std::vector<uint32_t>* clusters = nullptr);
OrderResult compute_order(const std::vector<Page>& pages,
                          const OrderOptions& opt);
// enc_residual.cpp (tools/tests only): the residual codec. The writer
// replays our choices through the vote; the decoder rebuilds an order.
std::string write_order_residual(const std::vector<Page>& pages,
                                 const OrderResult& r);
bool decode_order_residual(const std::vector<Page>& pages, const std::string& res,
                           OrderResult& out);

// ===================================================================
// 5. Whole-input transform (page form + metadata block in text form)
// ===================================================================
using PageHook = bool (*)(void* ctx, std::vector<Page>& stream, const ClassBounds& bounds);

struct EncodeOptions {
  FormMode form = FormMode::kSpec;
  bool reorder = true;
  bool cmtidx = true;
  bool komm = true;
  bool census_line = false;  // a census metadata line will follow the block
  OrderOptions order;
  // Hook between komm and the page form (census block stage), on the pages
  // in stream order; must be undone by DecodeOptions::page_unhook. Plain
  // function pointers with a context pointer (no std::function).
  PageHook page_hook = nullptr;
  PageHook page_unhook = nullptr;
  void* hook_ctx = nullptr;
  bool verify = true;  // trial inversion; fall back on mismatch
  bool verbose = false;
};

struct EncodeReport {
  int level = 0;  // 2 full, 1 page form without reorder/cmtidx/komm, 0 raw
  size_t pages = 0, junk_pieces = 0, junk_bytes = 0;
  size_t redirect_block = 0, clusters = 0;
  ClassBounds bounds;
  size_t orig_ranked = 0;  // normal pages placed by the original's order (w175; 0 = our order)
  size_t cmtidx_changed = 0, komm_numbers = 0;
  size_t out_size = 0;
  std::string note;
};

// Forward transform of a whole input. The result begins with the marker
// byte: '0' + the input unchanged (raw), or '1' (first byte of the head
// line H1) + the page form. Never fails: falls back to raw.
std::string encode(std::string_view input, const EncodeOptions& opt,
                   EncodeReport* rep = nullptr);
// Hook helper for XML-level page transforms (the census template split and
// restore of SPEC 5, census::template_split / template_restore): writes the
// pages (stream order) as one XML page stream, runs fn on it, and takes the
// title and text of every page back from fn's output, which must hold the
// same number of pages in the same canonical layout (only titles and text
// bodies may change; text bodies may then carry the census control bytes
// 0x01..0x05). False if fn fails or its output does not fit.
using XmlFn = bool (*)(void* ctx, const std::string& in, std::string& out);
bool xml_page_transform(std::vector<Page>& st, XmlFn fn, void* ctx);
// Offset behind the last part-B line feed of the metadata block in s (where
// the census line is inserted / extracted), 0 if s holds no block.
size_t meta_block_end(std::string_view s, size_t skip = 0);

struct DecodeOptions {
  PageHook page_unhook = nullptr;
  void* hook_ctx = nullptr;
};
bool decode(std::string_view form, std::string& out,
            const DecodeOptions& opt = DecodeOptions());

// Head line values, readable from the first three lines of the form (also
// after the WRT, which leaves digits/tabs/LF alone).
struct Head {
  bool valid = false;
  unsigned flags = 0;  // kFlag*
  size_t n = 0;        // pages in page form
  size_t redirect_block = 0;
  size_t edge = 0;     // part-B rank where the difference form starts
  // Id ranges for the exclusion model: the largest page id, and the range
  // of the revision ids written in the four-byte form (0 0 if none).
  uint64_t max_page_id = 0, rev_lo = 0, rev_hi = 0;
  ClassBounds bounds;
  std::vector<std::pair<size_t, size_t>> junk;  // (before, length)
  size_t orig_extra = 0, orig_cal_at = 0;       // kFlagOrigIndex: OrderOptions::orig_extra/_cal_at
};
enum : unsigned {
  kFlagReorder = 1, kFlagCmtidx = 2, kFlagKomm = 4, kFlagSortedB = 8,
  kFlagCensusLine = 16, kFlagSpecForm = 32,
  kFlagOrigIndex = 64,  // w180: H3 ends in orig_extra orig_cal_at (normal block in the original's order)
};
// w180: the page number the transformer's page-index META row shows for stream page `page`.
// Without kFlagOrigIndex our stream position.  With it (normal block in cmix-neif-2.0's order,
// w175) the page's position in the original's stream, whose page counter the frozen weights
// learned as a topic coordinate (its tf1/tf1_prompt.cpp BuildMeta): the normal block is shifted
// by the front-block difference, plus the calendar block for the normal pages behind the
// original's calendar block; our calendar block maps to where the original puts it.
// Measured on 30 MB shards, transformer on: work/w180/NOTES.md.
inline uint64_t meta_page_index(const Head& h, size_t page) {
  if (!(h.flags & kFlagOrigIndex)) return page;
  const ClassBounds& b = h.bounds;
  if (page >= b.normal && page < b.calendar)
    return page + h.orig_extra + (page - b.normal >= h.orig_cal_at ? b.census - b.calendar : 0);
#if !PAGES_ORIG_INDEX_NO_CALENDAR
  if (page >= b.calendar && page < b.census) return b.normal + h.orig_extra + h.orig_cal_at + (page - b.calendar);
#endif
  return page;
}
// Parses H1..H3 from the start of `s`; `*consumed` = bytes of the 3 lines.
bool parse_head(std::string_view s, Head& h, size_t* consumed = nullptr);

// ===================================================================
// 6. Metadata block in coder form (after the WRT)
// ===================================================================
// `skip`: bytes in front of H1 (the WRT segment header). Text form -> coder
// form in place of the block; everything behind the block is untouched.
bool meta_pack(std::string& s, size_t skip = 0, std::string* err = nullptr);
bool meta_unpack(std::string& s, size_t skip = 0, std::string* err = nullptr);

// Timestamp algebra: seconds since 2001-01-01T00:00:00Z.
// Day value = month*31 + day - 32 (0..371). Days use H. Hinnant's
// proleptic Gregorian algorithms; all divisions floor.
int64_t days_from_civil(int64_t y, unsigned m, unsigned d);
void civil_from_days(int64_t z, int64_t& y, unsigned& m, unsigned& d);
int64_t ts_to_seconds(int year, int dayval, int sod);  // year e.g. 2005
bool seconds_to_ts(int64_t t, int& year, int& dayval, int& sod);
// Revision-id forecast over page ids (shared by coder, decoder and models).
class RevInterp {
 public:
  int64_t forecast(uint64_t page_id) const;
  void add(uint64_t page_id, uint64_t rev_id);
  void clear();
 private:
  // Sorted (page id, revision id) arrays plus an unsorted buffer of at
  // most 256 recent entries, merged when full (no node-based map).
  void merge();
  std::vector<uint64_t> key_, val_, bkey_, bval_;
};

// ===================================================================
// 7. Text start
// ===================================================================
// Inserts slot1, the contributor article (built from part B) and slot3
// behind the block (and behind the census line if H1 says so); each slot
// ends with 0x0B 0x0B. Returns false if a slot violates the slot rules.
bool text_start_pack(std::string& s, const std::string& slot1,
                     const std::string& slot3, size_t skip = 0,
                     std::string* err = nullptr);
bool text_start_unpack(std::string& s, std::string& slot1, std::string& slot3,
                       size_t skip = 0, std::string* err = nullptr);

// Dictionary article (slot 1): the word list in code form and back.
// Code words as SPEC 4 "Code words" (bands of 80/3840/40960/20480).
std::string dict_article_encode(const std::vector<std::string>& words);
bool dict_article_decode(std::string_view slot,
                         std::vector<std::string>& words);
// Code word of rank r (1..3 bytes), and its rank (-1 if not a code).
std::string code_word(uint32_t r);
int code_rank(std::string_view cw);

// ===================================================================
// 8. Coding-loop automata (fed every stream byte from the after-byte hook)
// ===================================================================
// All automata see the coder stream as it is coded (WRT form, after
// meta_pack and text_start_pack). They never look ahead.

struct StreamConfig {
  size_t skip = 0;  // bytes before H1 (WRT segment header)
  // Text form the readers expect. Informational for consumers: the pages
  // readers behave the same in both forms (the decoder side learns the form
  // from MetaUnit::head().flags & kFlagSpecForm).
  FormMode form = FormMode::kSpec;
  // Image of the page separator "  </page>\n" in the coder stream. The
  // default is the identity (no WRT); with the SPEC's dictionary the
  // post-WRT image is 20 20 4C 2F DF 98 4E 0A -- the integrator sets it
  // from the actual WRT.
  std::string separator = "  </page>\n";
  // Stream images of single characters the link/alias readers look for
  // (identity by default; the SPEC's WRT maps '|' to 0x51 'Q', ':' to 0x4A
  // 'J' and writes a capitalised word with the flag byte 0x40).
  uint8_t pipe = '|', colon = ':', hash = '#', underscore = '_';
  int cap_flag = -1;  // byte that marks a capital (0x40 with the WRT); -1 none
  // Head lines fed in front of the slots (known bytes).
  std::string slot_head[3] = {"neif\tpre dictionary\n", "neif\tpre authors\n",
                              "neif\tpre census\n"};
};

// metablock::Grenze + metablock::Einheit + the text-start tracker.
class MetaUnit {
 public:
  explicit MetaUnit(const StreamConfig& cfg = StreamConfig());
  ~MetaUnit();
  void observe(uint8_t c);

  // Zone of the byte just observed / of the next byte.
  bool active() const;          // the stream carries a page-form block
  bool in_head() const;         // head lines H1..H3
  bool in_part_a() const;
  bool in_part_b() const;
  bool in_census_line() const;
  bool in_text_start() const;   // inside the three slots
  int slot() const;             // 0..2 while in the text start, else -1
  bool in_pages() const;        // behind the text start

  // Events caused by the byte just observed.
  bool ev_end_of_metadata() const;  // last LF of part B
  bool ev_end_of_head() const;      // block (+census line) complete
  bool ev_slot_end(int k) const;    // slot k ended with this byte
  bool ev_text_start_end() const;   // slot 3 ended: pages follow
  bool ev_b_line() const;           // a part-B line finished
  size_t b_rank() const;            // its rank (0-based)
  int64_t b_time() const;           // its time in seconds

  // Known bytes to inject now (slot head line or contributor-line prefix).
  bool block_ready() const;
  const std::string& block() const;

  // Forced-bit row for the next byte (slot 2 name trie or Part B grammar).
  // Entry for the partial-byte context x (1..255): -1 coded, 0/1 known bit.
  bool forced_row(int8_t row[256]) const;
  // Direct bit probability override for Part A/B zone-3 fields (returns < 0 if inactive).
  float z3_override_prob(int bitctx, float p_cm) const;

  // The table (valid once part B has ended; contributors after slot 2).
  const struct Head& head() const;
  size_t pages() const;
  uint64_t page_id(size_t stream_index) const;
  uint64_t rev_id(size_t stream_index) const;
  uint32_t day_number(size_t stream_index) const;  // year*372 + dayval
  std::string date(size_t stream_index) const;      // YYYY-MM-DD
  std::string_view contributor(size_t stream_index) const;
  bool contributors_ready() const;
  uint64_t rev_id_by_rank(size_t rank) const;
  size_t rank_count() const;
  const std::string& slot_content(int k) const;  // slot bytes (no end mark)
  std::string error() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> d_;
};

// Timestamp forecast (ts_progress): after each part-B line, a block with the
// forecast of the next record in the form of its timestamp field + tab.
class TsProgress {
 public:
  void observe(const MetaUnit& mu);  // call after MetaUnit::observe
  bool block_ready() const { return ready_; }
  const std::string& block() const { return block_; }
 private:
  // Windows as shifted arrays (oldest first): last 9 B2 records (revision
  // id, time) and the last 32 median slopes.
  uint64_t ring_r_[64] = {};
  int64_t ring_t_[64] = {}, slopes_[32] = {};
  int ring_n_ = 0, slopes_n_ = 0;
  bool have_last_ = false, ready_ = false, done_ = false;
  uint64_t last_rev_ = 0;
  int64_t last_t_ = 0;
  std::string block_;
};

// author_block: at a comment line of page i, feeds day bytes + contributor +
// tab. block() is the model form, tf_block() the transformer form.
class AuthorBlock {
 public:
  explicit AuthorBlock(const StreamConfig& cfg = StreamConfig()) : cfg_(cfg) {}
  void observe(uint8_t c, const MetaUnit& mu);
  bool block_ready() const { return ready_; }
  const std::string& block() const { return block_; }
  const std::string& tf_block() const { return tf_block_; }
  size_t page_index() const { return page_; }
 private:
  StreamConfig cfg_;
  size_t page_ = 0;
  bool line_start_ = true, ready_ = false, pages_started_ = false;
  std::string block_, tf_block_, win_;
};

// redirect_table::Tab: follows the redirect block; decides the redirect
// class of each page and extracts the link target.
struct RedirectMarks {
  // Coder-stream images of the redirect codes and of the original marks.
  // Defaults are the identity (no WRT); the integrator fills in the WRT
  // images (e.g. old_drop = "#" + 0x07 + code("redirect")).
  std::string code_r = "r", code_R = "R", code_s = "s";
  std::string old_drop = "#REDIRECT", old_r = "#redirect",
              old_R = "#Redirect", old_s = "{softredirect";
};
class RedirectTable {
 public:
  explicit RedirectTable(const StreamConfig& cfg = StreamConfig(),
                         const RedirectMarks& m = RedirectMarks())
      : cfg_(cfg), marks_(m) {}
  // The marks are first read behind the text-start end: a decompressor that
  // learns the word list from slot 1 sets them there (w043).
  void set_marks(const RedirectMarks& m) { marks_ = m; }
  void observe(uint8_t c, const MetaUnit& mu);
  enum Kind { kNone, kDrop, kLower, kUpper, kSoft, kEscape, kHash, kEmpty };
  bool in_block() const { return in_block_; }
  size_t page_index() const { return page_; }
  // Valid after the page's class is known.
  bool decided() const { return decided_; }
  Kind kind() const { return kind_; }
  const std::string& title() const { return title_; }
  // Target extracted at the end of the 200-byte window or of the page.
  bool target_ready() const { return target_ready_; }
  const std::string& target() const { return target_; }
  // Original-form bytes of the page text so far (mark restored).
  const std::string& old_form() const { return old_; }
 private:
  void finish_target();
  StreamConfig cfg_;
  RedirectMarks marks_;
  size_t page_ = 0, body_bytes_ = 0;
  bool in_block_ = false, in_title_ = false, decided_ = false,
       target_ready_ = false, target_done_ = false, started_ = false;
  Kind kind_ = kNone;
  std::string title_, raw_, old_, target_;
};

// alias_table + alias_context: titles that redirect to a page and texts of
// piped links to it; when a title line closes, a block of at most 64 bytes
// of alias rows (each preceded by LF) for the transformer.
class AliasTable {
 public:
  explicit AliasTable(const StreamConfig& cfg = StreamConfig());
  ~AliasTable();
  // Feed the original page-text byte (identity view by default).
  void observe(uint8_t c, const MetaUnit& mu, const RedirectTable& rt);
  bool title_closed() const;           // the byte closed a title
  const std::string& title() const;    // that title
  // Candidates as SPEC 4 "Candidates for a page".
  std::vector<std::string> candidates(const std::string& title, int hops,
                                      size_t max_len, bool add_alias) const;
  // Census title suffix supplier (census automaton), optional.
  // Returns the census suffix for the current page (ctx = census_ctx).
  std::string (*census_suffix)(void* ctx) = nullptr;
  void* census_ctx = nullptr;
 private:
  struct Impl;
  std::unique_ptr<Impl> d_;
};

class AliasContext {
 public:
  void observe(const AliasTable& t);  // call after AliasTable::observe
  bool block_ready() const { return ready_; }
  const std::string& block() const { return block_; }
  // Synonym set remembered by the page prompt (keys of rows taken).
  void set_synonyms(uint64_t title_key, std::vector<uint64_t> keys) {
    syn_title_ = title_key; syn_ = std::move(keys); have_syn_ = true;
  }
 private:
  bool ready_ = false, have_syn_ = false;
  uint64_t syn_title_ = 0;
  std::vector<uint64_t> syn_;
  std::string block_;
};

// Key form helpers (shared with the transformer driver).
std::string title_key_form(std::string_view t, bool strip_cap);
uint64_t fnv1a64(std::string_view s, uint64_t h = 0xcbf29ce484222325ULL);

// The id exclusion model: per bit, a log-odds delta for the mixer and a
// hard probability where only one bit value has free weight.
class IdExclude {
 public:
  IdExclude();
  ~IdExclude();
  // Every stream byte. With `mu` (observed first) the model disarms as soon
  // as the stream leaves part A, so the first part-B line is never read as
  // a row (the SPEC finds out only when that line turns out malformed).
  void observe(uint8_t c, const MetaUnit* mu = nullptr);
  bool armed() const;
  // For the next bit given the partial byte ctx (1..255): delta in
  // log-odds (clamped +-12) and a forced flag (0/1 known, -1 free).
  void bit_info(int ctx, float* delta, int* forced) const;
  // Raw free/total weights behind the two bit values (tests, tuning).
  bool bit_weights(int ctx, double w[4]) const;  // f0 f1 t0 t1
 private:
  struct Impl;
  std::unique_ptr<Impl> d_;
};

}  // namespace pages
