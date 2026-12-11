// generic_enc.cpp - the generic mode, compressor side (compressor-only code:
// see ENCX_FILES in the Makefile).  Container layout: integ.h.
#include <cstdio>
#include <cstring>

#include "code_size.h"
#include "generic_format.h"

namespace integ {
using namespace gfmt;

ENC_ONLY_NOINLINE bool Compress(const std::vector<uint8_t>& in, const dict::Dictionary* dp, const Options& o,
                                std::vector<uint8_t>* out, Report* rep) {
  const double t0 = Now();
  dict::Dictionary empty;
  const dict::Dictionary& d = dp ? *dp : empty;
  Report r;
  r.input = in.size();

  // 1. dictionary transform.  Total for any input; kept unless it expands
  // the data (binary input: most bytes >= 0x80 become 6-byte escapes).
  // 0. ISBN-10 check characters (ch.4): dropped where they are correct, so
  // the ISBN rule of the text-model column (which predicts "no check digit")
  // is right; only with a word list (the rule is keyed on the code of
  // "isbn") and only if it changes something.  Self-checked.
  std::vector<uint8_t> isbn_buf;
  const std::vector<uint8_t>* t = &in;
  bool isbn = false;
  if (!d.empty() && !in.empty()) {
    isbn_buf = dict::IsbnPack(in.data(), in.size());
    if (isbn_buf != in && dict::IsbnUnpack(isbn_buf) == in) {
      isbn = true;
      t = &isbn_buf;
    }
  }
  std::vector<uint8_t> wrt_buf;
  const std::vector<uint8_t>* s = &in;
  bool wrt = false;
  if (!in.empty()) {
    wrt_buf = dict::WrtEncode(t->data(), t->size(), d);
    if (wrt_buf.size() <= in.size() + in.size() / 4 + 64) {
      dict::Bytes back;
      if (dict::WrtDecode(wrt_buf, d, &back) && back == *t) {
        wrt = true;
        s = &wrt_buf;
      } else {
        std::fprintf(stderr, "E320\n");
      }
    }
  }
  // 1b. A single segment's 6-byte header (type + the input length) and the
  // plain flag byte duplicate container fields: they are not coded.
  bool hdr_cut = false, flag_cut = false;
  if (!wrt) isbn = false;  // raw bytes are coded as they are
  const uint64_t seg_len = wrt ? t->size() : in.size();  // input length of the WRT segment
  if (wrt && seg_len <= kMaxSegment && wrt_buf.size() >= 7) {
    uint8_t h[6];
    WrtSegHeader(seg_len, h);
    if (std::memcmp(wrt_buf.data(), h, 6) == 0) {
      hdr_cut = true;
      flag_cut = wrt_buf[6] == kWrtFlagOn;
      wrt_buf.erase(wrt_buf.begin(), wrt_buf.begin() + (flag_cut ? 7 : 6));
    }
  }
  const uint64_t n = s->size();

  // 2. vocabulary
  coder::Bitset256 used;
  for (uint8_t c : *s) used.Set(c);
  int kind;
  coder::Bitset256 vocab;
  if ((used & ~coder::kFrozenSet).Empty()) kind = 1, vocab = coder::kFrozenSet;
  else if (used.Count() < 256 && n >= (16u << 10)) kind = 2, vocab = used;
  else kind = 0, vocab = coder::FullSet();
  const bool full = kind == 0;

  // 3. grammar automaton (only on a WRT stream with a word list) over the
  // body: from behind the (possibly cut) segment header.  Checked on the
  // whole stream first, so a disagreement costs compression, never
  // correctness.
  bool grammar = false, strict = true;
  size_t lo = 0, lo_default = hdr_cut ? 0 : 7;
  coder::WordList wl;
  if (wrt && !d.empty()) {
    wl = ToWordList(d);
    if (hdr_cut && flag_cut) lo = 0;
    else if (hdr_cut)  // flag 0x02 + swap table (0x80+k, k pairs): WrtHeaderLength - 6
      lo = (wrt_buf.size() >= 2 && wrt_buf[0] == 0x02) ? 2 + 2 * size_t(wrt_buf[1] - 0x80u) : 1;
    else lo = dict::WrtHeaderLength(s->data(), s->size());
    if (lo <= 255 && lo <= n) {
      if (GrammarAccepts(wl, vocab, true, *s, lo)) grammar = true;
      else if (GrammarAccepts(wl, vocab, false, *s, lo)) grammar = true, strict = false;
      else if (o.verbose) std::fprintf(stderr, "E321\n");
    }
  }

  // 4. sources.  Streams under 16 bytes skip the transformer: it costs two
  // header bytes and ~0.1 s of start-up and cannot earn them back.
  uint32_t sources = Usable(o.sources, vocab, o, o.verbose);
  if (n < 16) sources &= ~(kSrcTf | kSrcSem);

  // 5.-7. predictor, header, code.  One pass per transformer setting tried.
  auto encode = [&](const TfSetup& tfs, std::vector<uint8_t>* out) -> bool {
  StreamSetup st;
  st.vocab = vocab;
  st.full_alphabet = full;
  st.length = n;
  st.sources = sources;
  st.dict = (wrt && !d.empty()) ? &d : nullptr;
  st.weights_path = o.weights_path;
  st.tf = tfs;
  st.verbose = o.verbose;
  st.fxcm_shift = o.fxcm_shift;
  st.knobs = o.knobs;
  const double t1 = Now();
  bool ok;
  {
    Pred pred(st);
    r.t_setup += Now() - t1;

    // header
    out->clear();
    out->push_back(kMagic);
    uint8_t flags = uint8_t(kind);
    if (wrt) flags |= kFlagWrt;
    if (grammar) flags |= kFlagGrammar;
    if (grammar && strict) flags |= kFlagStrict;
    if (grammar && lo != lo_default) flags |= kFlagZone;
    if (wrt && !d.empty()) flags |= kFlagDict;
    if (hdr_cut) flags |= kFlagHdr;
    out->push_back(flags);
    out->push_back(uint8_t(sources | (flag_cut ? kSrcFlagWrtOn : 0) | (isbn ? kSrcFlagIsbn : 0) |
                           ((o.fxcm_shift >= 0 || o.knobs.Any()) ? kSrcFlagShift : 0)));
    // shift byte: bits 0-3 memShift (15 = the rule), bit 7: a 16-bit ScaleKnobs field follows
    if (o.fxcm_shift >= 0 || o.knobs.Any())
      out->push_back(uint8_t((o.fxcm_shift >= 0 ? o.fxcm_shift : 15) | (o.knobs.Any() ? 0x80 : 0)));
    if (o.knobs.Any()) {
      out->push_back(uint8_t(o.knobs.Pack() & 255));
      out->push_back(uint8_t(o.knobs.Pack() >> 8));
    }
    if (flags & kFlagDict) out->push_back(DictCheck(d));
    if (sources & kSrcTf) {
      EncodeTf(tfs, out);
      out->push_back(pred.WeightsCheckByte());
    }
    if (kind == 2) {
      uint8_t bm[32];
      vocab.ToBytes(bm);
      out->insert(out->end(), bm, bm + 32);
    }
    if (flags & kFlagZone) out->push_back(uint8_t(lo));
    PutVarint(out, n);
    if (hdr_cut) PutVarint(out, seg_len);

    // code
    coder::RunnerConfig cfg;
    cfg.length = n;
    cfg.full_alphabet = full;
    cfg.vocab = vocab;
    cfg.grammar_strict_utf8 = strict;
    RunArgs ra;
    ra.cfg = &cfg;
    if (grammar) ra.grammar_wl = &wl, ra.lo = lo, ra.hi = n;
    coder::ByteSource src(s->data(), s->size());
    coder::ByteSink sink(out);
    const double t2 = Now();
    ok = RunEncode(pred, ra, src, sink, &r.runner);
    r.t_code += Now() - t2;
    if (o.verbose) pred.PrintStats(stderr);
  }
  return ok;
  };
  bool ok = encode(o.tf, out);
  // Decision (measured, default ladder): on the smallest inputs the plain
  // driver form beats the XML view (1k: 162 vs 204 bytes, 2k: 391 vs 411;
  // from 4k on the view wins by 4-6%).  Inputs up to kTfTrialLimit are coded
  // both ways and the smaller output is kept (2x the time on <= 4 KB).
  if (ok && (sources & kSrcTf) && o.tf_trial && in.size() <= kTfTrialLimit) {
    TfSetup alt = o.tf;
    alt.xml_view = !alt.xml_view;
    std::vector<uint8_t> other;
    coder::RunnerStats keep = r.runner;
    if (encode(alt, &other) && other.size() < out->size()) out->swap(other);
    else r.runner = keep;
  }
  r.stream = n;
  r.output = out->size();
  r.wrt = wrt;
  r.grammar = grammar;
  r.vocab_kind = kind;
  r.sources = sources;
  r.t_total = Now() - t0;
  if (rep) *rep = r;
  return ok;
}

}  // namespace integ
