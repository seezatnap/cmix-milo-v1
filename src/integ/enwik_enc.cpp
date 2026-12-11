// enwik_enc.cpp - reforge -e, compressor side (compressor-only code: see
// ENCX_FILES in the Makefile).
#include "enwik_format.h"
#include "tmpfile.h"
#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace integ {
using namespace efmt;

bool ParseEOff(const std::string& s, uint32_t* off) {
  static const char* const kN[] = {"reorder", "cmtidx", "komm", "aan", "title", "link",
                                   "isbn", "idx", "ts", "author", "zone", "alias", "census", "force"};
  uint32_t m = 0;
  size_t i = 0;
  while (i < s.size()) {
    size_t j = s.find(',', i);
    if (j == std::string::npos) j = s.size();
    std::string t = s.substr(i, j - i);
    i = j + 1;
    if (t.empty()) continue;
    bool found = false;
    for (int k = 0; k < 14; k++)
      if (t == kN[k]) m |= 1u << k, found = true;
    if (!found) return false;
  }
  *off = m;
  return true;
}

bool DeriveWordList(const std::vector<uint8_t>& in, dict::Dictionary* d) {
  dict::DeriveOptions dop;
  std::vector<std::string> words;
  return dict::DeriveDictionary(in.data(), in.size(), dop, &words) && d->SetWords(words);
}

bool CompressEnwik(std::vector<uint8_t>& in, const dict::Dictionary* dp, const Options& o,
                   std::vector<uint8_t>* out, EnwikReport* rep) {
  const double t0 = Now();
  EnwikReport r;
  r.input = in.size();
  dict::Dictionary empty;
  const dict::Dictionary& d = dp ? *dp : empty;

  // 1. transforms
  // sources: the transformer runs with its pairing dictionary only
  uint32_t sources = o.sources & CompiledSources();
  dict::Dictionary pairing;
  const bool have_pair = !o.weights_path.empty() && LoadPairing(o.weights_path, &pairing);
  bool tf = (sources & kSrcTf) && have_pair && (o.tf_force || pairing.words() == d.words());
  if (!tf) sources &= ~(kSrcTf | kSrcSem);
  // REFORGE_SLOT1=0 (only when the word list IS the pairing dictionary, a
  // static file of the receiver for the transformer anyway): slot 1 stays
  // empty and both sides take the word list from that file.  Default: the
  // spec's design, the word list travels in slot 1.
  const char* s1e = std::getenv("REFORGE_SLOT1");
  const bool slot1_pair = have_pair && pairing.words() == d.words() && s1e && *s1e == '0';
  coder::WordList pair_wl;
  if (slot1_pair) pair_wl.words = pairing.words();

  // one copy of the input only: the vector is released for the transforms
  // and rebuilt from the string if the generic fallback needs it
  std::string input(in.begin(), in.end()), stream;
  { std::vector<uint8_t>().swap(in); }
  pipeline::Options po;
  po.verbose = o.verbose;
  {
    pipeline::Options ab = PipelineOptionsFor(o.e_off);
    po.reorder = ab.reorder, po.cmtidx = ab.cmtidx, po.komm = ab.komm, po.isbn = ab.isbn;
    po.rules = ab.rules;
    po.census = ab.census;
  }
  po.slot1 = !slot1_pair;
  pipeline::Layout lay;
  pipeline::Report pr;
  // The dictionary article of slot 1 costs ~0.26 B per article byte
  // (english.dic: 490 KB -> ~126 KB of output), which a small input cannot
  // earn back: below REFORGE_E_MIN bytes (default 8 x the article, ~4 MB)
  // the generic container is used.
  size_t min_in = 0;
  if (!d.empty()) {
    coder::WordList wl0;
    wl0.words = d.words();
    min_in = 8 * coder::DictRunRule::Encode(wl0).size();
  }
  if (const char* e = std::getenv("REFORGE_E_MIN")) min_in = size_t(std::strtoull(e, nullptr, 10));
  bool ok = !d.empty() && input.size() >= min_in;
  if (!ok && !d.empty()) pr.note += "input below REFORGE_E_MIN; ";
  ok = ok && pipeline::Forward(input, d, po, &stream, &lay, &pr);
  r.t_transform = Now() - t0;
  if (ok) {
    coder::Bitset256 used;
    for (unsigned char c : stream) used.Set(c);
    if (!(used & ~coder::kFrozenSet).Empty()) ok = false, pr.note += "stream outside the alphabet; ";
  }
#ifndef REFORGE_ENWIK_ONLY
  if (!ok) in.assign(input.begin(), input.end());
#endif
  { std::string().swap(input); }
  if (!ok) {
#ifdef REFORGE_ENWIK_ONLY
    if (o.verbose) std::fprintf(stderr, "unsupported enwik page form: %s\n", pr.note.c_str());
    return false;
#else
    // generic fallback, without a dictionary (the decompressor of -x has none)
    r.note = d.empty() ? "no dictionary; " : pr.note;
    if (o.verbose) std::fprintf(stderr, "reforge -e: generic fallback (%s)\n", r.note.c_str());
    Report gr;
    Options g = o;
    g.tf_dict_ok = false;
    bool gok = Compress(in, nullptr, g, out, &gr);
    r.output = out->size();
    r.sources = gr.sources;
    r.t_total = Now() - t0;
    if (rep) *rep = r;
    return gok;
#endif
  }
  r.pipeline = true;
  r.stream = stream.size();
  r.rule_start = lay.rule_start;
  r.meta_end = lay.meta_end;
  r.text_start_end = lay.text_start_end;
  if (o.verbose)
    std::fprintf(stderr,
                 "reforge -e: transforms %.1f s: input %zu -> page form %zu -> WRT %zu -> stream %zu "
                 "(metadata block %zu B, text start %zu B, %zu pages, %zu redirects; census %s: %ld records, "
                 "legacy pages %ld, slot 3 %zu B)\n",
                 r.t_transform, pr.input, pr.pages_form, pr.wrt, pr.stream, lay.meta_end,
                 lay.text_start_end - lay.census_end, lay.pages, lay.redirect_block,
                 lay.census_line ? "on" : "off", pr.census_records, pr.legacy_changed, pr.census_pseudo);
  if (o.verbose)
    std::fprintf(stderr, "reforge -e: article order: %zu normal pages in the original's order%s\n",
                 pr.orig_ranked, pr.orig_ranked ? "" : " (residual does not decode: our order)");

  // 2. grammar over the pages (checked before coding)
  coder::WordList wl;
  wl.words = d.words();
  bool grammar = false, strict = true;
  {
    coder::Grammar g;
    for (int pass = 0; pass < 2 && !grammar; pass++) {
      strict = pass == 0;
      if (!g.Init(wl, coder::kFrozenSet, strict)) break;
      g.SetZone(lay.text_start_end, stream.size());
      bool acc = true;
      for (size_t i = lay.text_start_end; i < stream.size() && acc; i++) {
        if (!g.Allowed(uint8_t(stream[i]))) {
          acc = false;
          if (o.verbose) std::fprintf(stderr, "E323\n");
        } else {
          g.Advance(uint8_t(stream[i]));
        }
      }
      grammar = acc;
    }
  }


  // 3. forced title prefix (SPEC 11 "Forced title prefixes", re-derived for our article order):
  // every page of the image block begins with "Image:" by its class, so the driver forces those
  // bytes on both sides.  Checked here on the final stream: if any title of the block does not
  // begin with the prefix, the header switches the forcing off (kEOffForce).
  uint32_t eoff = o.e_off;
  const std::string sepw = pipeline::StreamConfigFor(d, lay.skip).separator;
  if (tf && lay.image_end > lay.image_first && !sepw.empty()) {
    const dict::Bytes im = dict::WrtEncodeBody(std::string("Image:"), pairing);
    const std::string pre(im.begin(), im.end());
    size_t k = 0, at = lay.text_start_end;
    bool ok_all = true;
    while (k < lay.image_end && at < stream.size()) {
      if (k >= lay.image_first && stream.compare(at, pre.size(), pre) != 0) {
        ok_all = false;
        break;
      }
      const size_t q = stream.find(sepw, at);
      if (q == std::string::npos) break;
      at = q + sepw.size();
      ++k;
    }
    if (!ok_all || k < lay.image_end) eoff |= kEOffForce;
  }

  // 4. units + predictor
  pages::StreamConfig sc = pipeline::StreamConfigFor(d, lay.skip);
  // alias rows: transformer only (ObserveTfOnlyByte)
  Pred* pred_ptr = nullptr;
  pipeline::AliasSetup alias;
  const bool use_alias = tf && !(o.e_off & kEOffAlias);
  if (use_alias) {
    alias.marks = pipeline::RedirectMarksFor(pairing);
    alias.take_synonyms = TakeSynHook;
    alias.table = AliasTableHook;
    alias.ctx = &pred_ptr;
  }
  pipeline::StreamUnits units(sc, UnitOffFor(eoff), use_alias ? &alias : nullptr, lay.census_line);
  StreamSetup st;
  st.vocab = coder::kFrozenSet;
  st.length = stream.size();
  st.sources = sources;
  st.weights_path = o.weights_path;
  st.tf = o.tf;
  st.verbose = o.verbose;
  st.pipeline = true;
  SetSemCapacity(st, (sources & kSrcSem) != 0);
  st.fxcm_shift = o.fxcm_shift;
  st.knobs = o.knobs;
  st.idx = units.id_exclusion();
  if (o.e_off & kEZoneOn) st.zone_gate = units.gate();
  st.census_line = lay.census_line;
  st.census_ca = units.census_automaton();
  if (tf) {
    st.tf_page_form = true;
    st.tf_dict = &pairing;
    st.tf_stream = sc;
    st.tf_marks = pipeline::RedirectMarksFor(pairing);
    st.rule_anchor_count = lay.anchor_count;
    st.tf_forced_titles = !(eoff & kEOffForce);
  }
  // Flush the coder stream to a temporary file and release its buffer (+ trim glibc arenas)
  // BEFORE allocating the ~8 GiB coding models, reclaiming ~0.55 GiB peak compressor RSS.
  const uint64_t stream_len = stream.size();
  // The 'redirect block' zone mark: behind the page anchor that ends the last page of the
  // front redirect block, counted in the final stream (w079).  lay.rule_start is the same page
  // boundary in the stream before text_start_pack, which also moved the contributor names out
  // of the metadata block into slot 2, so rule_start + (text_start_end - census_end) landed up
  // to 1.27 MB (176 pages at enwik9) behind the block.  The rule stages themselves start at the
  // right page (anchor_count = the redirect block in both directions); only this mark was off.
  size_t red_end = lay.text_start_end;
  if (lay.anchor_count && !sc.separator.empty()) {
    const std::string sep(sc.separator.begin(), sc.separator.end());
    uint64_t k = 0;
    for (size_t q = stream.find(sep, lay.text_start_end); q != std::string::npos; q = stream.find(sep, q + 1))
      if (++k == lay.anchor_count) { red_end = q + sep.size(); break; }
  }
  FILE* tmp = reforge::OpenTempFile();
  if (!tmp || std::fwrite(stream.data(), 1, stream.size(), tmp) != stream.size() ||
      std::fseek(tmp, 0, SEEK_SET) != 0) {
    std::fprintf(stderr, "E322\n");
    if (tmp) std::fclose(tmp);
    return false;
  }
  { std::string().swap(stream); }
#if defined(__GLIBC__)
  malloc_trim(0);
#endif

  Tick tk;
  tk.sync = OpenSync("enc", &tk.sync_every);
  st.sync_hash = tk.sync != nullptr;
  Pred pred(st);
  pred_ptr = &pred;

  // 5. header
  out->clear();
  out->push_back(kMagicE);
  out->push_back(uint8_t((grammar ? kEGrammar : 0) | (strict ? kEStrict : 0) | ((tf || slot1_pair) ? kEPairCheck : 0) |
                         (slot1_pair ? kESlot1Pair : 0) | (o.fxcm_shift >= 0 ? kEFxcmShift : 0) | (eoff ? kEOff : 0) | (lay.census_line ? kECensus : 0) |
                         (o.knobs.Any() ? kEKnobs : 0)));
  out->push_back(uint8_t(sources) | (st.full_semcache ? kEFullSemcache : 0));
  if (tf) {
    EncodeTfE(o.tf, out);
    out->push_back(pred.WeightsCheckByte());
  }
  if (tf || slot1_pair) out->push_back(DictCheck8(pairing));
  if (o.fxcm_shift >= 0) out->push_back(uint8_t(o.fxcm_shift));
  if (o.knobs.Any()) {
    out->push_back(uint8_t(o.knobs.Pack() & 255));
    out->push_back(uint8_t(o.knobs.Pack() >> 8));
  }
  if (eoff) PutVarint(out, eoff);
  PutVarint(out, lay.skip);
  PutVarint(out, lay.anchor_count);
  PutVarint(out, sc.separator.size());
  out->insert(out->end(), sc.separator.begin(), sc.separator.end());
  PutVarint(out, stream_len);
  const size_t hdr = out->size();
  // w248: the archive goes straight to the file (header now, payload as it is coded)
  FILE* const of = o.out_file;
  if (of) {
    if (std::fwrite(out->data(), 1, hdr, of) != hdr) return false;
    std::vector<uint8_t>().swap(*out);
  }

  // 6. code
  coder::RunnerConfig cfg;
  cfg.length = stream_len;
  cfg.vocab = coder::kFrozenSet;
  cfg.grammar_strict_utf8 = strict;
  cfg.grammar_in_text_start = grammar;
  if (slot1_pair) cfg.slot1_default = &pair_wl;
  coder::ByteSource src(tmp);
  std::unique_ptr<coder::ByteSink> sinkp(of ? new coder::ByteSink(of) : new coder::ByteSink(out));
  coder::ByteSink& sink = *sinkp;
  tk.n = stream_len;
  tk.t0 = Now();
  tk.sink = &sink;
  tk.progress = Progress(o);
  tk.pred = &pred;
  tk.meta_end = lay.meta_end;
  tk.ts_end = lay.text_start_end;
  tk.red_end = red_end;
  cfg.on_tick = OnTick;
  cfg.tick_user = &tk;
  {
    // exact zone boundaries for the second zones line (ascending: a zone that
    // does not exist is empty, e.g. no redirect block with REFORGE_E_OFF=reorder)
    const size_t b[Tick::kMarks] = {lay.meta_end, lay.census_end, lay.slot1_end, lay.slot2_end,
                                    lay.text_start_end, tk.red_end};
    for (int i = 0; i < Tick::kMarks; i++) tk.mark[i] = i && b[i] < tk.mark[i - 1] ? tk.mark[i - 1] : b[i];
    cfg.marks = tk.mark;
    cfg.n_marks = Tick::kMarks;
    cfg.on_mark = OnMark;
  }
  RunArgs ra;
  ra.cfg = &cfg;
  ra.units = units.units();
  coder::RunnerStats rs;
  const double t2 = Now();
  ok = RunEncode(pred, ra, src, sink, &rs);
  r.t_code = Now() - t2;
  std::fclose(tmp);
  if (tk.sync) std::fclose(tk.sync);
  if (o.verbose) {
    pred.PrintStats(stderr);
    std::fprintf(stderr,
                 "reforge -e: coded bits %llu, known %llu, alphabet-forced %llu, injected bytes %llu\n",
                 (unsigned long long)rs.coded_bits, (unsigned long long)rs.known_bits,
                 (unsigned long long)rs.alpha_forced, (unsigned long long)rs.injected_bytes);
  }
  r.output = of ? hdr + sink.Total() : out->size();
  r.out_at_meta = tk.out_meta + hdr;
  r.out_at_text_start = tk.out_ts + hdr;
  r.out_at_redirects = tk.out_red + hdr;
  // no redirect block (e.g. REFORGE_E_OFF=reorder): its end mark falls before the text start
  // end, so the zone is empty
  if (r.out_at_redirects < r.out_at_text_start) r.out_at_redirects = r.out_at_text_start;
  r.out_at[0] = hdr;
  for (int i = 0; i < Tick::kMarks; i++)  // a mark behind the stream end was never reached
    r.out_at[i + 1] = i < tk.marks_seen ? tk.out_mark[i] + hdr : r.output;
  r.sources = sources;
  r.t_total = Now() - t0;
  if (rep) *rep = r;
  return ok;
}

}  // namespace integ
