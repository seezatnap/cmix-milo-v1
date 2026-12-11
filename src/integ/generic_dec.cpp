// generic_dec.cpp - the generic mode, decompressor side.  Container layout:
// integ.h.
#include <cstdio>
#include <cstring>

#include "generic_format.h"

namespace integ {
using namespace gfmt;

bool Decompress(const std::vector<uint8_t>& in, const dict::Dictionary* dp, const Options& o,
                std::vector<uint8_t>* out, Report* rep) {
  const double t0 = Now();
  Report r;
  r.input = in.size();
  if (in.size() < 4 || in[0] != kMagic) {
    std::fprintf(stderr, "E310\n");
    return false;
  }
  const uint8_t flags = in[1];
  const int kind = flags & 3;
  const uint32_t sources = in[2] & 0x1f;
  const bool flag_cut = in[2] & kSrcFlagWrtOn;
  const bool isbn = in[2] & kSrcFlagIsbn;
  int fshift = -1;
  const bool hdr_cut = flags & kFlagHdr;
  size_t off = 3;
  ScaleKnobs knobs;
  if (in[2] & kSrcFlagShift) {
    if (off >= in.size()) return false;
    const uint8_t b = in[off++];
    fshift = (b & 15) == 15 ? -1 : (b & 15);
    if (b & 0x80) {
      if (off + 2 > in.size()) return false;
      knobs = ScaleKnobs::Unpack(uint16_t(in[off] | (in[off + 1] << 8)));
      off += 2;
    }
  }
  dict::Dictionary empty;
  const dict::Dictionary& d = dp ? *dp : empty;
  if (flags & kFlagDict) {
    if (d.empty()) {
      std::fprintf(stderr, "E311\n");
      return false;
    }
    if (off >= in.size() || in[off++] != DictCheck(d)) {
      std::fprintf(stderr, "E312\n");
      return false;
    }
  }
  if ((sources & ~CompiledSources()) != 0) {
    std::fprintf(stderr, "E313\n");
    return false;
  }
  TfSetup tfs;
  int wcheck = -1;
  if (sources & kSrcTf) {
    if (!DecodeTf(in, &off, &tfs) || off >= in.size()) return false;
    wcheck = in[off++];
    if (o.weights_path.empty()) {
      std::fprintf(stderr, "E314\n");
      return false;
    }
  }
  coder::Bitset256 vocab;
  if (kind == 0) vocab = coder::FullSet();
  else if (kind == 1) vocab = coder::kFrozenSet;
  else if (kind == 2) {
    if (off + 32 > in.size()) return false;
    vocab = coder::Bitset256::FromBytes(&in[off]);
    off += 32;
  } else {
    return false;
  }
  size_t lo = hdr_cut ? 0 : 7;
  if (flags & kFlagZone) {
    if (off >= in.size()) return false;
    lo = in[off++];
  }
  uint64_t n, orig = 0;
  if (!GetVarint(in, &off, &n)) return false;
  if (hdr_cut && !GetVarint(in, &off, &orig)) return false;
  const bool wrt = flags & kFlagWrt, grammar = flags & kFlagGrammar, strict = flags & kFlagStrict;

  StreamSetup st;
  st.vocab = vocab;
  st.full_alphabet = kind == 0;
  st.length = n;
  st.sources = sources;
  st.dict = (flags & kFlagDict) ? &d : nullptr;
  st.weights_path = o.weights_path;
  st.tf = tfs;
  st.verbose = o.verbose;
  st.fxcm_shift = fshift;
  st.knobs = knobs;
  std::vector<uint8_t> s;
  if (hdr_cut) {
    // rebuild the segment header (and the flag byte) in front of the decoded body
    uint8_t h[6];
    WrtSegHeader(orig, h);
    s.assign(h, h + 6);
    if (flag_cut) s.push_back(kWrtFlagOn);
  }
  const size_t body = s.size();
  s.reserve(body + n);
  bool ok;
  {
    const double t1 = Now();
    Pred pred(st);
    r.t_setup = Now() - t1;
    if (wcheck >= 0 && pred.WeightsCheckByte() != wcheck) {
      std::fprintf(stderr, "E315\n");
      return false;
    }
    coder::RunnerConfig cfg;
    cfg.length = n;
    cfg.full_alphabet = kind == 0;
    cfg.vocab = vocab;
    cfg.grammar_strict_utf8 = strict;
    RunArgs ra;
    ra.cfg = &cfg;
    coder::WordList wl;
    if (grammar) {
      wl = ToWordList(d);
      ra.grammar_wl = &wl, ra.lo = lo, ra.hi = n;
    }
    coder::ByteSource src(in.data() + off, in.size() - off);
    coder::ByteSink sink(&s);
    const double t2 = Now();
    ok = RunDecode(pred, ra, src, sink, &r.runner);
    sink.Flush();
    r.t_code = Now() - t2;
    if (o.verbose) pred.PrintStats(stderr);
  }
  if (!ok) return false;
  if (wrt) {
    std::string err;
    // a stream coded without a word list is decoded with the empty one
    if (!dict::WrtDecode(s, (flags & kFlagDict) ? d : empty, out, &err)) {
      std::fprintf(stderr, "E316 %s\n", err.c_str());
      return false;
    }
    if (isbn) *out = dict::IsbnUnpack(*out);
  } else {
    out->swap(s);
  }
  r.stream = n;
  r.output = out->size();
  r.wrt = wrt;
  r.grammar = grammar;
  r.vocab_kind = kind;
  r.sources = sources;
  r.t_total = Now() - t0;
  if (rep) *rep = r;
  return true;
}

}  // namespace integ
