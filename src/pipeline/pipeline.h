// pipeline.h - the enwik9 corpus/stream transform chain (SPEC ch.2 "The
// compression run, end to end" phases 3-4 / "The decompression run" phases
// 2-3), built from the modules' own transforms:
//
//   compressor:  census::legacy_encode -> pages::encode (spec page form,
//     reorder, cmtidx, komm, census template split through page_hook,
//     census_line) -> dict::IsbnPack -> dict::WrtEncode -> pages::meta_pack
//     -> census::insert_line (behind the last metadata line) ->
//     dict::RulesEncode (from the rule region start) -> pages::text_start_pack
//     (slot 1 = dictionary article, slot 3 = WRT-coded census pseudo-article)
//     -> coder stream
//   decompressor: the exact reverse; legacy_decode last.
//
// Every stage is self-checked by the compressor (Forward runs Inverse on its
// result and compares), so a transform bug costs a fallback, never data.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "dict/dict.h"

namespace pipeline {

struct Layout {
  // Positions in the final coder stream.
  size_t skip = 0;         // WRT segment header length (bytes before H1)
  size_t meta_end = 0;     // behind the last metadata (part-B) line feed
  size_t census_end = 0;   // behind the census line (== meta_end without one)
  size_t slot1_end = 0, slot2_end = 0;  // behind the end mark of slot 1 / slot 2 (zone report)
  size_t text_start_end = 0;  // behind slot 3 (first page byte)
  size_t rule_start = 0;   // rule region start
  uint64_t anchor_count = 0;  // page anchors in front of the rule region
  size_t pages = 0, redirect_block = 0;
  size_t image_first = 0, image_end = 0;  // the image block [first, end) (head line bounds)
  bool census_line = false;  // the stream carries a census line and a slot-3 pseudo-article
};

struct Report {
  size_t input = 0, legacy = 0, pages_form = 0, isbn = 0, wrt = 0, meta = 0, census_line = 0,
         rules = 0, stream = 0;
  int pages_level = 0;       // pages::EncodeReport::level (2 full, 1 form, 0 raw)
  size_t orig_ranked = 0;    // pages::EncodeReport::orig_ranked (w175: original's article order)
  long census_records = 0, legacy_changed = 0;
  size_t census_pseudo = 0;
  size_t slot1 = 0, slot3 = 0;
  double seconds = 0;
  std::string note;
};

struct Options {
  bool verbose = false;
  bool verify = true;  // run Inverse on the result and compare
  dict::RuleOptions rules;  // default: a/an, title, link
  // false: slot 1 stays empty (the decoder has the word list as a static
  // file, e.g. the transformer's pairing dictionary); Inverse then needs it.
  bool slot1 = true;
  // A/B switches (REFORGE_E_OFF, recorded in the archive): page-form
  // features (the decoder reads them from the head line) and the ISBN stage
  bool reorder = true, cmtidx = true, komm = true, isbn = true;
  bool census = true;  // legacy number transform + template split (census line, slot 3)
};

// Forward chain.  Returns false (with rep->note) when the input is not
// enwik-like enough for the page form (pages level < 2) or a stage failed;
// the caller then uses the generic mode.
bool Forward(const std::string& input, const dict::Dictionary& d, const Options& o,
             std::string* stream, Layout* lay, Report* rep);

// Inverse chain.  The dictionary is taken from slot 1 of the stream.
// anchor_count: Layout::anchor_count of the compressor.
// With an empty slot 1 the word list is `slot1_default`.
// `o` (rules, isbn): the compressor's options (default: Options()).
bool Inverse(const std::string& stream, uint64_t anchor_count, std::string* out,
             std::string* err, dict::Dictionary* dict_out = nullptr,
             const dict::Dictionary* slot1_default = nullptr, const Options* o = nullptr);

// Positions of the metadata end / census line end / text start end of a
// finished stream (MetaUnit scan; used by both sides).
bool ScanLayout(const std::string& stream, size_t skip, Layout* lay);

}  // namespace pipeline
