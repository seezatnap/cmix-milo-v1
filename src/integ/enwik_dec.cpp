// enwik_dec.cpp - reforge -x, decompressor side.
#include "enwik_format.h"
#include "tmpfile.h"

namespace integ {
using namespace efmt;

namespace {
// w043: the transformer's pairing dictionary from the word list of slot 1.  The compressor
// runs the transformer only when its pairing dictionary IS the word list (unless forced with
// REFORGE_SOURCES), so the decompressor needs no dictionary file: the driver and the alias
// rows get the word list at the end of slot 1, before anything of theirs reads it.
struct LatePairing {
  dict::Dictionary* pairing = nullptr;
  pipeline::StreamUnits* units = nullptr;  // alias rows (null: none)
  const std::string* sep = nullptr;        // page anchor of the header
  int pcheck = -1;
  bool filled = false, bad = false;
};
bool FillPairing(void* ctx, const coder::WordList& wl, pages::RedirectMarks* marks) {
  LatePairing& lp = *static_cast<LatePairing*>(ctx);
  lp.filled = true;
  const dict::Bytes a = lp.pairing->SetWords(wl.words) ? dict::PageAnchor(*lp.pairing) : dict::Bytes();
  if (a.empty() || DictCheck8(*lp.pairing) != lp.pcheck || std::string(a.begin(), a.end()) != *lp.sep) {
    lp.bad = true;
    return false;
  }
  *marks = pipeline::RedirectMarksFor(*lp.pairing);
  if (lp.units) lp.units->SetAliasMarks(*marks);
  return true;
}
}  // namespace

bool DecompressEnwik(const std::vector<uint8_t>& in, const Options& o, std::vector<uint8_t>* out,
                     EnwikReport* rep, dict::Dictionary* words) {
  const double t0 = Now();
  EnwikReport r;
  if (!in.empty() && in[0] != kMagicE) {
#ifdef REFORGE_ENWIK_ONLY
    return false;
#else
    // generic container (fallback of -e)
    Report gr;
    bool ok = Decompress(in, nullptr, o, out, &gr);
    r.output = out->size();
    if (rep) *rep = r;
    return ok;
#endif
  }
  if (in.size() < 4) return false;
  const uint8_t flags = in[1];
  const uint32_t sources = in[2] & 0x1f;
  size_t off = 3;
  if (sources & ~CompiledSources()) {
    std::fprintf(stderr, "E301\n");
    return false;
  }
  TfSetup tfs;
  int wcheck = -1, pcheck = -1;
  if (sources & kSrcTf) {
    if (!DecodeTfE(in, &off, &tfs) || off + 1 > in.size()) return false;
    wcheck = in[off++];
  }
  if (flags & kEPairCheck) {
    if (off >= in.size()) return false;
    pcheck = in[off++];
  }
  int fshift = -1;
  if (flags & kEFxcmShift) {
    if (off >= in.size()) return false;
    fshift = in[off++];
  }
  ScaleKnobs knobs;
  if (flags & kEKnobs) {
    if (off + 2 > in.size()) return false;
    knobs = ScaleKnobs::Unpack(uint16_t(in[off] | (in[off + 1] << 8)));
    off += 2;
  }
  uint64_t eoff = 0;
  if ((flags & kEOff) && !GetVarint(in, &off, &eoff)) return false;
  uint64_t skip, anchors, seplen, n;
  if (!GetVarint(in, &off, &skip) || !GetVarint(in, &off, &anchors) || !GetVarint(in, &off, &seplen) ||
      off + seplen > in.size())
    return false;
  std::string sep(in.begin() + off, in.begin() + off + seplen);
  off += seplen;
  if (!GetVarint(in, &off, &n)) return false;

  dict::Dictionary pairing;
  // The pairing dictionary comes from slot 1 (late) unless slot 1 is empty (REFORGE_SLOT1=0:
  // both sides take the word list from the file) or REFORGE_TF_DICT_FILE=1 asks for the file
  // (an archive made with REFORGE_SOURCES and a word list other than the pairing dictionary).
  const char* dfe = std::getenv("REFORGE_TF_DICT_FILE");
  const bool from_file = (flags & kESlot1Pair) || (dfe && *dfe && *dfe != '0');
  const bool late = (flags & kEPairCheck) && !from_file;
  if ((flags & kEPairCheck) && from_file) {
    if (o.weights_path.empty() || !LoadPairing(o.weights_path, &pairing) || DictCheck8(pairing) != pcheck) {
      std::fprintf(stderr, "E302\n");
      return false;
    }
  }
  LatePairing lp;
  lp.pairing = &pairing;
  lp.sep = &sep;
  lp.pcheck = pcheck;
  dict::Dictionary empty;
  pages::StreamConfig sc = pipeline::StreamConfigFor(empty, skip);
  sc.separator = sep;
  // models, units and the decoded stream file live only for the coding loop
  // (the inverse transforms then have the memory)
  FILE* tmp = reforge::OpenTempFile();
  if (!tmp) return false;
  bool ok;
  {
  Pred* pred_ptr = nullptr;
  pipeline::AliasSetup alias;
  const bool use_alias = (sources & kSrcTf) && !(eoff & kEOffAlias);
  if (use_alias) {
    alias.marks = pipeline::RedirectMarksFor(pairing);  // late: set again at the end of slot 1
    alias.take_synonyms = TakeSynHook;
    alias.table = AliasTableHook;
    alias.ctx = &pred_ptr;
  }
  pipeline::StreamUnits units(sc, UnitOffFor(uint32_t(eoff)), use_alias ? &alias : nullptr,
                              (flags & kECensus) != 0);
  if (use_alias) lp.units = &units;
  StreamSetup st;
  st.vocab = coder::kFrozenSet;
  st.length = n;
  st.sources = sources;
  st.weights_path = o.weights_path;
  st.tf = tfs;
  st.verbose = o.verbose;
  st.pipeline = true;
  SetSemCapacity(st, (in[2] & kEFullSemcache) != 0);
  st.fxcm_shift = fshift;
  st.knobs = knobs;
  st.idx = units.id_exclusion();
  if (eoff & kEZoneOn) st.zone_gate = units.gate();
  st.census_line = (flags & kECensus) != 0;
  st.census_ca = units.census_automaton();
  if (sources & kSrcTf) {
    st.tf_page_form = true;
    st.tf_dict = &pairing;
    // late: the compressor's StreamConfigFor(word list) is sc (its separator is in the header)
    st.tf_stream = late ? sc : pipeline::StreamConfigFor(pairing, skip);
    st.tf_marks = pipeline::RedirectMarksFor(pairing);
    st.rule_anchor_count = anchors;
    st.tf_forced_titles = !(eoff & kEOffForce);
    if (late) {
      st.tf_dict_fill = FillPairing;
      st.tf_dict_ctx = &lp;
    }
  }
  Tick tk;
  tk.sync = OpenSync("dec", &tk.sync_every);
  st.sync_hash = tk.sync != nullptr;
  Pred pred(st);
  pred_ptr = &pred;
  if (wcheck >= 0 && pred.WeightsCheckByte() != wcheck) {
    std::fprintf(stderr, "E303\n");
    return false;
  }
  coder::RunnerConfig cfg;
  cfg.length = n;
  cfg.vocab = coder::kFrozenSet;
  cfg.grammar_strict_utf8 = flags & kEStrict;
  cfg.grammar_in_text_start = flags & kEGrammar;
  coder::WordList pair_wl;
  if (flags & kESlot1Pair) {
    if (!(flags & kEPairCheck)) return false;
    pair_wl.words = pairing.words();
    cfg.slot1_default = &pair_wl;
  }
  tk.n = n;
  tk.t0 = Now();
  tk.progress = Progress(o);
  tk.pred = &pred;
  cfg.on_tick = OnTick;
  cfg.tick_user = &tk;
  {
    RunArgs ra;
    ra.cfg = &cfg;
    ra.units = units.units();
    // w248: the payload from the file (no copy of the archive next to the models)
    if (o.in_file && std::fseek(o.in_file, long(off), SEEK_SET) != 0) return false;
    std::unique_ptr<coder::ByteSource> srcp(o.in_file ? new coder::ByteSource(o.in_file)
                                                      : new coder::ByteSource(in.data() + off, in.size() - off));
    coder::ByteSource& src = *srcp;
    coder::ByteSink sink(tmp);
    const double t2 = Now();
    ok = RunDecode(pred, ra, src, sink);
    sink.Flush();
    ok = ok && !sink.Error();
    r.t_code = Now() - t2;
  }
  if (tk.sync) std::fclose(tk.sync);
  }  // models freed
  if (lp.bad) {
    // (an archive made with REFORGE_SOURCES and another dictionary: REFORGE_TF_DICT_FILE=1)
    std::fprintf(stderr, "E304\n");
    std::fclose(tmp);
    return false;
  }
  std::string stream, text, err;
  if (ok) {
    stream.resize(n);
    ok = std::fseek(tmp, 0, SEEK_SET) == 0 && std::fread(&stream[0], 1, n, tmp) == n;
  }
  std::fclose(tmp);
  if (!ok) return false;
  const double t3 = Now();
  const pipeline::Options iop = PipelineOptionsFor(uint32_t(eoff));
  if (!pipeline::Inverse(stream, anchors, &text, &err, words,
                         (flags & kESlot1Pair) ? &pairing : nullptr, &iop)) {
    std::fprintf(stderr, "E305 %s\n", err.c_str());
    return false;
  }
  r.t_transform = Now() - t3;
  out->assign(text.begin(), text.end());
  r.pipeline = true;
  r.stream = n;
  r.output = out->size();
  r.t_total = Now() - t0;
  if (rep) *rep = r;
  return true;
}

}  // namespace integ
