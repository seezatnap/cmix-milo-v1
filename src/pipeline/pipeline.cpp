// pipeline.cpp - the inverse chain and the layout scan (both sides); the
// forward chain is pipeline_enc.cpp.  See pipeline.h.
#include "pipeline.h"

#include <chrono>
#include <cstdio>
#include <cstring>

#include "census/census.h"
#include "coder/dict_run.h"
#include "pages/pages.h"
#include "pipeline_census.h"

namespace pipeline {

namespace {

std::string ToStr(const dict::Bytes& b) { return std::string(b.begin(), b.end()); }
dict::Bytes ToBytes(const std::string& s) { return dict::Bytes(s.begin(), s.end()); }

}  // namespace

bool ScanLayout(const std::string& s, size_t skip, Layout* lay) {
  pages::StreamConfig cfg;
  cfg.skip = skip;
  pages::MetaUnit mu(cfg);
  lay->skip = skip;
  lay->meta_end = lay->census_end = lay->slot1_end = lay->slot2_end = lay->text_start_end = 0;
  for (size_t i = 0; i < s.size(); i++) {
    mu.observe(uint8_t(s[i]));
    if (mu.ev_end_of_metadata()) lay->meta_end = i + 1;
    if (mu.ev_end_of_head()) lay->census_end = i + 1;
    if (mu.ev_slot_end(0)) lay->slot1_end = i + 1;
    if (mu.ev_slot_end(1)) lay->slot2_end = i + 1;
    if (mu.ev_text_start_end()) {
      lay->text_start_end = i + 1;
      lay->image_first = mu.head().bounds.image;
      lay->image_end = mu.head().bounds.project;
      return lay->meta_end > 0;
    }
    if (!mu.active() && i > skip + 64) return false;
  }
  return false;
}

bool Inverse(const std::string& stream, uint64_t anchor_count, std::string* out, std::string* err,
             dict::Dictionary* dict_out, const dict::Dictionary* slot1_default,
             const Options* opt) {
  const Options defaults;
  if (!opt) opt = &defaults;
  auto fail = [&](const char* m) {
    if (err) *err = m;
    return false;
  };
  std::string s = stream;
  const size_t skip = dict::WrtHeaderLength(reinterpret_cast<const uint8_t*>(s.data()), s.size());
  // 7. text start
  std::string slot1, slot3, e;
  if (!pages::text_start_unpack(s, slot1, slot3, skip, &e)) return fail("E340");
  // the dictionary from slot 1 (dictionary-run form)
  coder::DictRunRule rr;
  for (unsigned char c : slot1)
    if (!rr.Push(c)) return fail("E341");
  if (!rr.Push(coder::kSlotEnd) || !rr.Push(coder::kSlotEnd)) return fail("E342");
  dict::Dictionary d;
  if (rr.Words().empty() && slot1_default) d = *slot1_default;
  else if (!d.SetWords(rr.Words(), &e)) return fail("E343");
  // 6. rule stages
  {
    dict::Bytes in = ToBytes(s), o2;
    const size_t start = dict::RuleRegionStart(in.data(), in.size(), d, anchor_count);
    if (!dict::RulesDecode(in.data(), in.size(), d, start, opt->rules, &o2))
      return fail("E344");
    s = ToStr(o2);
  }
  // 5. metadata block, then the census line behind it (H1 says whether
  // there is one) and the pseudo-article of slot 3
  if (!pages::meta_unpack(s, skip, &e)) return fail("E345");
  CensusCtx cctx;
  bool census_line = false;
  {
    pages::Head h;
    census_line = s.size() > skip && pages::parse_head(std::string_view(s).substr(skip), h) &&
                  (h.flags & pages::kFlagCensusLine);
  }
  if (census_line) {
    const size_t pos = pages::meta_block_end(s, skip);
    if (!pos || !census::extract_line(s, pos, cctx.line)) return fail("E346");
    dict::Bytes raw;
    const std::string coded = census::pseudo_from_slot(slot3);
    if (!dict::WrtDecodeBody(reinterpret_cast<const uint8_t*>(coded.data()), coded.size(), d, &raw))
      return fail("E347");
    cctx.pseudo = ToStr(raw);
  }
  // 4. WRT, 3. ISBN
  dict::Bytes plain;
  if (!dict::WrtDecode(reinterpret_cast<const uint8_t*>(s.data()), s.size(), d, &plain, &e))
    return fail("E348");
  { std::string().swap(s); }
  dict::Bytes form = opt->isbn ? dict::IsbnUnpack(plain) : plain;
  { dict::Bytes().swap(plain); }
  // 2. page form
  std::string text;
  pages::DecodeOptions dop;
  if (census_line) {
    dop.page_unhook = CensusUnhook;
    dop.hook_ctx = &cctx;
  }
  if (!pages::decode(std::string_view(reinterpret_cast<const char*>(form.data()), form.size()), text, dop))
    return fail("E349");
  { dict::Bytes().swap(form); }
  // 1. census legacy number transform (last)
  if (opt->census) {
    std::string back;
    if (!census::legacy_decode(text, back)) return fail("E350");
    text.swap(back);
  }
  out->swap(text);
  if (dict_out) *dict_out = d;
  return true;
}

}  // namespace pipeline
