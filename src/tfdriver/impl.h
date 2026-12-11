// impl.h -- the driver's state (private; shared by tfdriver.cpp and page_form.cpp).
//
// Code size: the methods are defined once, out of line, in tfdriver.cpp (they run at most a
// few times per byte next to a ~200 us engine row); token blocks are fixed arrays (TokBuf).
#pragma once
#include <cstring>
#include <memory>
#include <vector>

#include "internal.h"
#ifdef TFDRIVER_ROWCACHE
#include "rowcache.h"
#endif

namespace tfdriver {

class PageForm;
class Computed;
constexpr float kRowFloor = 3e-8f;  // SPEC 11: entries below (or NaN) raised to 3e-8
constexpr float kFwFloor = 1e-6f;   // fast-weight row floor
const int* TokB2I();
const int* TokI2B();

// A block of tokens to feed.  The longest block is a link-context prefix: at most 255 piece
// tokens + 8 titles of at most 64 + 2 tokens + the end row.
struct TokBuf {
  static constexpr int kCap = 1280;
  int n = 0;
  int t[kCap];
  void push(int tok) {
    if (n < kCap) t[n++] = tok;
  }
  void bytes(const void* p, size_t len);  // stream bytes; bytes outside the frozen set dropped
};

// ------------------------------------------------------------------ Impl
struct Driver::Impl {
  // the parts of Config the driver core keeps (code size: no copy of the whole Config, whose
  // strings and vectors only the page form needs at construction)
  Form form = Form::kXmlView;
  const dict::Dictionary* dic = nullptr;
  int64_t doc_cut = 131004;
  Features f;
  std::unique_ptr<tf::Engine> eng;
  int width = 192;
  pred::GateCtx gate;
  uint8_t vocab[256];

  // priors (token order, fp16-representable)
  float prior_s[tf::kVocab];  // stream prior: tempered PPMd row of the next stream byte
  float prior_v[tf::kVocab];  // scratch: view-remapped stream prior
  bool have_ppmd = false;
  alignas(64) float ppmd256[256];  // PPMd row of the next byte, fp16, by byte value
  float probs[tf::kVocab];
  alignas(64) float row[256];
  alignas(64) float fw_row[256];
  alignas(64) float free_row[256];  // w088: static head without the prior term
#if SEMCACHE_CATKEY
  std::vector<float> hidden, key, cat_key;
#else
  std::vector<float> hidden, key;
#endif

  // rows of the running document
  int prev1 = tf::kNoPred, prev2 = tf::kNoPred;
  int latch_mb = tf::kNoMatch, latch_mc = 0;  // match channel for the next read stream row
  bool doc_open = false;
  int64_t doc_rows = 0;
  bool fw_pending = false;  // the slot's fw row came from the last read row; target = next token

  // page anchor window (the anchor is at most 16 bytes; longer = no anchor)
  uint8_t anchor[16];
  int anchor_n = 0;
  uint8_t win[16];
  int wpos = 0;
  uint64_t win_filled = 0;

  // injection
  bool in_inject = false;
  InjectKind inject_kind = InjectKind::kPrompt;
  int inject_left = -1;   // bytes of the block still to come (-1 unknown)
  int held = -1;          // held-back injected / tf-only token (unknown length)
  int copy_end_len = 0;
  int inject_index = 0;      // bytes of the running block so far
  int tag_bytes[2] = {-1, -1};  // comment_tag: transformer form of the next block's two lead bytes

  uint64_t length_cuts = 0;
  bool engine_on = true;  // test hook: automata only
  XmlView view;
  std::unique_ptr<LinkContext> lcx;  // kXmlView link context
  std::unique_ptr<Computed> comp;    // kXmlView computed values
  std::unique_ptr<PageForm> pf;
#ifdef TFDRIVER_ROWCACHE
  std::unique_ptr<rowcache::Cache> rc;  // benchmark tooling only (REFORGE_TF_CACHE / _SPOOL)
#endif
  TokBuf blk;  // scratch block of the XML-view path

  Stats st;
  void (*trace_fn)(void* ctx, const RowTrace& r) = nullptr;
  void* trace_ctx = nullptr;

  // rows
  void BeginDoc(int group = -1);
  void Feed(int token, bool read, const float* prior, bool match, int producer);
  // Feeds a block of tokens: all unread with prior0 except the last, which is read with
  // `last_prior` when `read_last`.  `stream_last`: the last row is the stream row (match).
  void FeedBlock(const int* toks, int n, bool read_last, const float* last_prior,
                 bool stream_last, int producer, int last_producer);
  void MakePrior(const float* ppmd_row);
  // slot rows
  pred::SlotRows Neutral();
  pred::SlotRows PpmdRows();
  pred::SlotRows LiveRows(int remap, bool fw_target);  // remap: XmlView remap of the tf row
  void SetGate(int zone);
  bool AtAnchor(uint8_t b);
  pred::SlotRows StreamByte(uint8_t byte, const float* ppmd_row, int match_byte, int match_len);
  pred::SlotRows InjectedByte(uint8_t byte);
};

}  // namespace tfdriver
