// internal.h -- private parts of src/tfdriver (not a public header).
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "tfdriver.h"

#if defined(__F16C__) && !defined(TF_FORCE_SCALAR)
#include <immintrin.h>
#endif

namespace tfdriver {

#if defined(__F16C__) && !defined(TF_FORCE_SCALAR)
inline float F16(float x) {
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtps_ph(_mm_set_ss(x), _MM_FROUND_TO_NEAREST_INT)));
}
inline void F16Pos256(const float* src, float* dst) {
#if defined(__AVX2__)
  const __m256 z = _mm256_setzero_ps();
  for (int i = 0; i < 256; i += 8) {
    __m256 v = _mm256_loadu_ps(src + i);
    v = _mm256_and_ps(v, _mm256_cmp_ps(v, z, _CMP_GT_OQ));
    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT)));
  }
#else
  for (int i = 0; i < 256; i++) dst[i] = F16(src[i] > 0.0f ? src[i] : 0.0f);
#endif
}
inline void F16Row208(const float* src, float* dst) {
#if defined(__AVX2__)
  for (int i = 0; i < 208; i += 8) {
    __m256 v = _mm256_loadu_ps(src + i);
    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT)));
  }
#else
  for (int i = 0; i < 208; i++) dst[i] = F16(src[i]);
#endif
}
#elif defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE) && !defined(TF_FORCE_SCALAR)
inline float F16(float x) { return (float)(__fp16)x; }
inline void F16Pos256(const float* src, float* dst) {
  for (int i = 0; i < 256; i++) dst[i] = F16(src[i] > 0.0f ? src[i] : 0.0f);
}
inline void F16Row208(const float* src, float* dst) {
  for (int i = 0; i < 208; i++) dst[i] = F16(src[i]);
}
#else
inline float F16(float x) { return tf::half_to_float(tf::float_to_half(x)); }
inline void F16Pos256(const float* src, float* dst) {
  for (int i = 0; i < 256; i++) dst[i] = F16(src[i] > 0.0f ? src[i] : 0.0f);
}
inline void F16Row208(const float* src, float* dst) {
  for (int i = 0; i < 208; i++) dst[i] = F16(src[i]);
}
#endif

// Stream-form byte values the automata name (WRT permutation applied).
namespace sb {
constexpr uint8_t kLf = 0x0A, kBlank = 0x20, kHash = 0x23, kAmp = 0x26, kQuot = 0x22,
                  kLt = 0x4C, kGt = 0x4E, kEq = 0x4D, kColon = 0x4A, kPipe = 0x51,
                  kLBrk = 0x5B, kRBrk = 0x5D, kLBrace = 0x50, kRBrace = 0x52, kCap = 0x40;
}  // namespace sb

// Sentinel tokens (SPEC 11 "Vocabulary").
constexpr int kTokLinkEnd = 213, kTokCopyEnd = 214, kTokCopyMark = 215;

// ----------------------------------------------------------------------------------- XmlView
// The generic-mode view of raw XML page records (see tfdriver.h, Form::kXmlView).  Pure byte
// automaton: no engine, no floats except the prior/row remaps.
class XmlView {
 public:
  enum Zone { kSeek, kHead, kTitle, kHead2, kBody, kTail };
  enum Remap { kNoRemap = 0, kBodyRemap = 1, kTitleRemap = 2 };
  struct Step {
    uint8_t out[1024];  // view bytes (stream form) to feed this step, in order
    int n = 0;
    bool doc_start = false;  // begin a new document; the next row is PPMd's
    bool page_start = false; // the title of a page begins behind this step's bytes
    bool title_end = false;  // this step's bytes contain the title's line feed
    bool live = false;       // the last fed byte is read; its output is the next row
    int zone = 0;            // gate zone of the next byte when not live (0 = neutral row only)
    int remap = kNoRemap;
  };
  void Init(const dict::Dictionary* d, const Features& f);
  // One stream byte.  Fills *s.
  void Byte(uint8_t b, Step* s);
  // The driver saw a page anchor (document break).  Returns the zone of the next byte
  // (1 = hidden XML head follows), or -1 if not in XML mode (plain behaviour).
  int OnAnchor();
  Zone zone() const { return zone_; }
  bool xml_mode() const { return zone_ != kSeek; }
  // Stream prior (token order, sum ~1) -> view prior, in place.
  void RemapPrior(float* p, int remap) const;
  // View output row (byte order, 256) -> stream row, in place.
  void RemapRow(float* row, int remap) const;
  uint64_t entities() const { return n_ent_; }

  // A short byte string (patterns, entity forms, header fields; code size: no std::vector).
  struct Pat {  // no initialisers: Init/ClearPage set every Pat before use (code size)
    uint8_t n;
    uint8_t b[64];
    void set(const dict::Bytes& v);  // longer than 64 bytes: empty (never matches)
    void push(uint8_t c) {
      if (n < sizeof(b)) b[n++] = c;
    }
  };
  struct Entity {
    Pat stream, view;
    int kind;  // first view byte class: 0 '&', 1 '<', 2 '>', 3 '"'
  };

 private:
  void Process(uint8_t b, Step* s);  // title/body translation
  void Emit(uint8_t b, Step* s);
  bool Pending() const { return (brk_c_ && brk_s_ == 1) || ent_n_ != 0; }
  void Flush(Step* s);  // resolve pending runs as if a neutral byte followed
  bool EndsWith(const Pat& p) const;
  void Push(uint8_t b);
  int LongestFull(const uint8_t* got, int n, int limit, int* idx) const;

  Features f_;
  Zone zone_ = kSeek;
  Pat p_title_, p_text_, p_text_empty_;
  Pat p_id_, p_user_, p_ip_, p_ts_;
  // XML header fields of the running page (for Features::xml_page_rows)
  uint8_t title_buf_[600];
  int title_n_ = 0;
  Pat f_id_, f_who_, f_date_;
  int capture_ = 0;  // 0 none, 1 id, 2 contributor, 3 timestamp
  uint64_t pos_ = 0;         // stream bytes seen
  bool feed_page_ = false;   // this page's scaffolding is fed (Features::xml_feed_head)
  void PageRows(Step* s);
  void ClearPage();
  Entity ents_text_[13], ents_keep_[13];
  int n_text_ = 0, n_keep_ = 0;
  bool keep_tab_ = false;  // the table in use: titles keep the ampersand
  const Entity* Ents() const { return keep_tab_ ? ents_keep_ : ents_text_; }
  int NEnts() const { return keep_tab_ ? n_keep_ : n_text_; }
  uint8_t win_[96];  // last bytes (pattern detection)
  int win_n_ = 0;
  size_t zone_bytes_ = 0;
  bool title_nl_due_ = false;
  // translation state
  uint8_t brk_c_ = 0;
  int brk_s_ = 0;
  uint8_t ent_[32];  // collected bytes of a pending entity (starts with '&')
  int ent_n_ = 0;
  uint32_t ent_count_[4] = {1, 1, 1, 1};
  uint64_t n_ent_ = 0;
};

// ------------------------------------------------------------------------------- LinkContext
// SPEC 11 "The link context (z3)": a copy of the page text, an index of link anchors and a page
// table; at an article start, pieces of earlier pages that link to its title.  Fed with page
// text bytes in the form the readers see (stream form, before the rule stages).
struct TokBuf;
class LinkContext {
 public:
  explicit LinkContext(int bucket_bits = 22);
  ~LinkContext();
  LinkContext(const LinkContext&) = delete;
  LinkContext& operator=(const LinkContext&) = delete;
  void Byte(uint8_t b);
  // The page that began at the last PageEnd (or the copy start) ended with the byte just fed.
  void PageEnd(bool redirect);
  uint64_t pos() const { return n_; }
  uint64_t page_start() const { return cur_start_; }
  // Appends the prefix for the running page (title = its title line without LF, census suffix
  // appended by the caller): pieces, titles, the end row 213; nothing if no piece qualifies.
  void Build(const uint8_t* title, int len, TokBuf* out);
  // Build with the running page's own title line, once its LF has been fed.
  void BuildCurrent(TokBuf* out);
  uint64_t lookups() const { return lookups_; }

 private:
  struct Page {
    uint64_t start;
    int tlen;
    bool redirect;
  };
  struct Ent {  // w320: 8 B (was 12): next (1-based, < 2^30) | tag << 30; fifth in fifth_
    uint32_t pos, next_tag;
  };
  uint8_t At(uint64_t p);
  void Read(uint64_t p, size_t n, uint8_t* out);
  void Lookup(const uint8_t key[4], int fifth);   // appends to cand_
  void Mentions(const uint8_t* nd, int len, uint64_t limit);  // appends to ms_
  int PageOf(uint64_t p) const;

  // the copy: a temporary file behind a write buffer (SPEC: tmpfile)
  std::FILE* file_ = nullptr;
  uint8_t* wbuf_ = nullptr;  // 64 KiB
  size_t wn_ = 0;
  uint64_t flushed_ = 0, n_ = 0;
  uint8_t* mem_ = nullptr;  // fallback when no temporary file can be created
  size_t mem_cap_ = 0;
  // index (plain arrays grown with realloc: POD elements)
  int bits_;
  uint32_t* head_ = nullptr;
  Ent* ents_ = nullptr;
  size_t ents_n_ = 0, ents_cap_ = 0;
  uint8_t* fifth_ = nullptr; size_t fifth_cap_ = 0;  // the fifth byte of each anchor (w320)
  uint8_t last_[6] = {0, 0, 0, 0, 0, 0};
  // pages
  Page* pages_ = nullptr;
  size_t pages_n_ = 0, pages_cap_ = 0;
  uint64_t cur_start_ = 0;
  int cur_tlen_ = -1;  // -1 while the title line is open
  uint64_t lookups_ = 0;
  // scratch of Build
  uint32_t* cand_ = nullptr;
  size_t cand_n_ = 0, cand_cap_ = 0;
  uint64_t* ms_ = nullptr;  // mentions: position << 8 | needle length
  size_t ms_n_ = 0, ms_cap_ = 0;
};

}  // namespace tfdriver
