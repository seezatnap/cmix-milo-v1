// pipeline_enc.cpp - the forward chain (compressor only: see ENCX_FILES in
// the Makefile).  See pipeline.h.

#include <chrono>
#include <cstdio>
#include <cstring>

#include "census/census.h"
#include "coder/dict_run.h"
#include "pages/pages.h"
#include "pipeline_census.h"

#include "pipeline.h"

namespace pipeline {

namespace {

double Now() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}
std::string ToStr(const dict::Bytes& b) { return std::string(b.begin(), b.end()); }
dict::Bytes ToBytes(const std::string& s) { return dict::Bytes(s.begin(), s.end()); }

// The slot-1 article: the word list exactly as the coding loop's
// dictionary-run rule (coder::DictRunRule) parses it, without the end mark.
std::string DictArticle(const dict::Dictionary& d) {
  coder::WordList wl;
  wl.words = d.words();
  return coder::DictRunRule::Encode(wl);
}

}  // namespace

bool Forward(const std::string& input, const dict::Dictionary& d, const Options& o,
             std::string* stream, Layout* lay, Report* rep) {
  const double t0 = Now();
  *rep = Report();
  *lay = Layout();
  rep->input = input.size();
  auto fail = [&](const std::string& m) {
    rep->note += m;
    rep->seconds = Now() - t0;
    return false;
  };

  // 1. census legacy number transform (on the raw input)
  std::string legacy_buf;
  if (o.census) {
    census::LegacyStats ls;
    if (!census::legacy_encode(input, legacy_buf, &ls)) return fail("legacy_encode; ");
    rep->legacy_changed = ls.pages_changed;
  }
  const std::string& legacy = o.census ? legacy_buf : input;
  rep->legacy = legacy.size();

  // 2. page form (spec form, reorder, cmtidx, komm) with the census
  // template split as the page hook (on XML page records, census line on)
  CensusCtx cctx;
  pages::EncodeOptions eo;
  eo.form = pages::FormMode::kSpec;
  eo.verify = true;
  eo.verbose = o.verbose;
  eo.reorder = o.reorder;
  eo.cmtidx = o.cmtidx;
  eo.komm = o.komm;
  if (o.census) {
    eo.census_line = true;
    eo.page_hook = CensusHook;
    eo.page_unhook = CensusUnhook;
    eo.hook_ctx = &cctx;
  }
  pages::EncodeReport er;
  std::string form = pages::encode(legacy, eo, &er);
  if (o.census && cctx.ts.records == 0) {
    // no census record: the census line and the pseudo-article (the template
    // texts, ~1.3 KB raw) would cost bytes for nothing -- page form without
    // the template stage (the legacy transform stays: its flag is the
    // archive's, Inverse undoes it either way)
    eo.census_line = false;
    eo.page_hook = eo.page_unhook = nullptr;
    eo.hook_ctx = nullptr;
    er = pages::EncodeReport();
    form = pages::encode(legacy, eo, &er);
  }
  { std::string().swap(legacy_buf); }
  rep->pages_form = form.size();
  rep->pages_level = er.level;
  rep->orig_ranked = er.orig_ranked;
  lay->pages = er.pages;
  lay->redirect_block = er.redirect_block;
  if (er.level < 2) return fail("pages level " + std::to_string(er.level) + "; ");
  {
    pages::Head h;
    // (if level 2 fell back, the census stage was not applied: no flag)
    lay->census_line = o.census && pages::parse_head(form, h) && (h.flags & pages::kFlagCensusLine);
  }
  rep->census_records = lay->census_line ? cctx.ts.records : 0;

  // 3. ISBN-10 check characters
  dict::Bytes isbn = o.isbn ? dict::IsbnPack(reinterpret_cast<const uint8_t*>(form.data()), form.size())
                            : dict::Bytes(form.begin(), form.end());
  rep->isbn = isbn.size();
  { std::string().swap(form); }

  // 4. WRT
  dict::Bytes w = dict::WrtEncode(isbn, d);
  rep->wrt = w.size();
  { dict::Bytes().swap(isbn); }
  const size_t skip = dict::WrtHeaderLength(w.data(), w.size());
  std::string s = ToStr(w);
  { dict::Bytes().swap(w); }

  // 5. census line behind the last metadata line (text form), then the
  // metadata block in coder form
  std::string err;
  if (lay->census_line) {
    const size_t pos = pages::meta_block_end(s, skip);
    if (!pos) return fail("meta_block_end; ");
    census::insert_line(s, pos, cctx.line);
  }
  if (!pages::meta_pack(s, skip, &err)) return fail("meta_pack: " + err + "; ");
  rep->meta = s.size();

  // 6. rule stages, from behind the redirect block's page anchors.
  // Decision: the rule region starts behind the anchor of the last page of
  // the front redirect block (the spec's fixed 71,361 belongs to its order).
  lay->anchor_count = er.redirect_block;
  {
    dict::Bytes in = ToBytes(s), out;
    lay->rule_start = dict::RuleRegionStart(in.data(), in.size(), d, lay->anchor_count);
    if (!dict::RulesEncode(in.data(), in.size(), d, lay->rule_start, o.rules, &out))
      return fail("rules; ");
    s = ToStr(out);
  }
  rep->rules = s.size();

  // 7. text start: slot 1 the dictionary article, slot 3 the word-coded
  // census pseudo-article
  std::string slot1 = o.slot1 ? DictArticle(d) : std::string(), slot3;
  if (lay->census_line) slot3 = census::pseudo_to_slot(ToStr(dict::WrtEncodeBody(cctx.pseudo, d)));
  rep->census_pseudo = slot3.size();
  rep->slot1 = slot1.size();
  rep->slot3 = slot3.size();
  if (!pages::text_start_pack(s, slot1, slot3, skip, &err)) return fail("text_start_pack: " + err + "; ");
  rep->stream = s.size();
  if (!ScanLayout(s, skip, lay)) return fail("layout scan; ");

  if (o.verify) {
    std::string back, e2;
    if (!Inverse(s, lay->anchor_count, &back, &e2, nullptr, o.slot1 ? nullptr : &d, &o) ||
        back != input)
      return fail("self-check failed (" + e2 + "); ");
  }
  stream->swap(s);
  rep->seconds = Now() - t0;
  return true;
}

}  // namespace pipeline
