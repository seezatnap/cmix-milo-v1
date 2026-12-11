// units.h - the coding-loop units of the enwik9 stream (SPEC ch.2 "The
// after-byte hook"), as adapters from the pages automata (ch.3) to the
// coder's narrow interfaces (src/coder/units_iface.h), plus the identifier
// exclusion model as the predictor's IdExclusionSource.
//
//   pages::MetaUnit  -> coder::MetaBlockUnit (metadata end, block end,
//                       timestamp forecast via pages::TsProgress) and
//                       coder::TextStartUnit (slot events, head lines,
//                       contributor-line prefixes, slot-2 name rows)
//   pages::AuthorBlock -> coder::AuthorUnit
//   pages::IdExclude -> pred::IdExclusionSource
// One MetaUnit is observed once per stream byte (in MetaBlockUnit::Observe,
// the first unit the runner calls); the other units read its state.
//   pages::RedirectTable + AliasTable + AliasContext -> coder::AliasUnit
//                       (transformer only; identity view of the page text)
//   census::CensusAutomaton -> coder::CensusUnit (census line: parse while
//                       coded, known-byte blocks as timestamp-skip spans;
//                       slot 3; per-page "located at" coordinate blocks)
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "coder/units_iface.h"
#include "dict/dict.h"
#include "pages/pages.h"
#include "predictor/sources.h"

namespace census {
class CensusAutomaton;
}

namespace pipeline {

// Unit switches (A/B; both sides must agree: recorded in the archive).
enum : uint32_t { kUnitNoIdx = 1, kUnitNoTs = 2, kUnitNoAuthor = 4 };

// Alias rows for the transformer (ch.11 "Alias rows"): alias context over an
// alias table.  `table` (optional) supplies the transformer driver's table,
// which reads the original page text through the rule view and keys census
// pages with their title suffix (SPEC 4); without it the unit runs its own
// redirect and alias tables over the coder stream (identity view).
// `take_synonyms` (optional) is the driver's TakeSynonyms: the synonym rows
// already fed are left out.
struct AliasSetup {
  pages::RedirectMarks marks;
  bool (*take_synonyms)(void* ctx, uint64_t* title_key, std::vector<uint64_t>* keys) = nullptr;
  const pages::AliasTable* (*table)(void* ctx, bool* closed_now) = nullptr;
  void* ctx = nullptr;
};

class StreamUnits {
 public:
  // census: the stream carries a census line and a slot-3 pseudo-article
  // (census::CensusAutomaton runs as the census unit)
  explicit StreamUnits(const pages::StreamConfig& cfg, uint32_t off = 0,
                       const AliasSetup* alias = nullptr, bool census = false);
  ~StreamUnits();
  coder::Units units();
  neif::pred::IdExclusionSource* id_exclusion();
  const pages::MetaUnit& meta() const;
  // Gate zone of the next byte from the metadata-block tracker (3 inside the
  // head and parts A/B, 0 elsewhere), for the predictor when no transformer
  // driver publishes one (ch.11 "The gate": zone 3 = metadata block).
  const neif::pred::GateCtx* gate() const;
  census::CensusAutomaton* census_automaton();  // null without a census line
  // The alias rows' redirect marks, when the word list is known only at the
  // end of slot 1 (decompressor, w043): the marks are first read behind the
  // text-start end, so setting them there changes nothing.
  void SetAliasMarks(const pages::RedirectMarks& m);
  struct Impl;

 private:
  std::unique_ptr<Impl> m_;
};

// The stream images the pages readers and the transformer driver need, for
// dictionary d (separator "  </page>\n", '|', ':', '#', '_', capital flag)
// and the redirect marks.
pages::StreamConfig StreamConfigFor(const dict::Dictionary& d, size_t skip);
pages::RedirectMarks RedirectMarksFor(const dict::Dictionary& d);

}  // namespace pipeline
