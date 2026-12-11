// main.cpp - the reforge program (SPEC ch.2 "Command-line modes", "Start-up
// common to all modes").
//
//   reforge -g <dictionary|-> <input> <output>   generic compress (any file)
//   reforge -u <dictionary|-> <input> <output>   generic decompress
//   reforge -c [dict] <input> <output>           encode a raw full-alphabet stream (build helper)
//   reforge -C [dict] <input> <output>           as -c, blob form
//   reforge -d [dict] <input> <output>           decode a raw stream (5-byte header + coded)
//   reforge -D [dict] <input> <output>           as -d, blob form (embedded blocks)
//   reforge -e [dict] <input> <output>           full enwik9 compression   (INTEGRATOR: not wired)
//   reforge                                      bundled (comp9 / archive9, src/coder/bundle.h): runs
//                                                from the data in its own file; else = -e enwik9 archive9
//
// Everything marked INTEGRATOR is a hook point for the units of the other
// chapters.  The predictor is the built-in stub until the real one exists:
// replace `using Pred = coder::StubPredictor` and MakePred().
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "code_size.h"
#include "coder/bundle.h"
#include "coder/coder.h"
#include "dict/dict.h"
#include "integ/integ.h"

namespace {

#ifdef REFORGE_HELPER_MODES
// The raw coder-stream helpers (-c/-C/-d/-D) use the built-in stub predictor
// (their factory, coder::CoreEncodeFile, does not pass the stream length the
// real predictor sizes its tables from).  Not part of the shipping binary
// (~18 KB): build with -DREFORGE_HELPER_MODES (make HELPER_MODES=1).  The
// spec's -D self-call for the hint/order blocks would need the real
// predictor; the packer integration decides whether it is kept.
using Pred = coder::StubPredictor;
std::unique_ptr<Pred> MakePred(const coder::Bitset256& vocab) {
  return std::make_unique<Pred>(vocab);
}
#endif

#if defined(__linux__) && defined(__GLIBCXX__)
// This executable is built without exceptions. Match the usual allocation-failure
// behavior with a terminating handler, including the mandatory zero-size case.
void* ShipAllocate(std::size_t n) {
  for (;;) {
    if (void* p = std::malloc(n ? n : 1)) return p;
    std::new_handler h = std::get_new_handler();
    if (!h) std::abort();
    h();
  }
}
#endif

double g_t0 = 0;
double Now() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return double(ts.tv_sec) + 1e-9 * double(ts.tv_nsec);
}

bool ReadFile(const char* path, std::vector<uint8_t>* out) {
  FILE* f = fopen(path, "rb");
  if (!f) return false;
  out->clear();
  uint8_t buf[1 << 16];
  size_t n;
  while ((n = fread(buf, 1, sizeof(buf), f)) > 0) out->insert(out->end(), buf, buf + n);
  bool ok = !ferror(f);
  fclose(f);
  return ok;
}

bool WriteFile(const char* path, const std::vector<uint8_t>& d) {
  FILE* f = fopen(path, "wb");
  if (!f) return false;
  bool ok = d.empty() || fwrite(d.data(), 1, d.size(), f) == d.size();
  if (fclose(f) != 0) ok = false;
  return ok;
}

int Fail(int code) {
  if (code) fprintf(stderr, "E%d\n", code);
  fprintf(stderr, "E256\n");
  return -1;
}

void Usage() {
  fprintf(stderr, "E1\n");
}

// Generic mode -----------------------------------------------------------
// The real pipeline (src/integ): WRT of src/dict -> Runner<integ::Pred> with
// the grammar automaton -> integ container.  Run-time switches (environment;
// the compressor records the sources it used in the container, so the
// decompressor needs no switches):
//   REFORGE_SOURCES  sources to run, e.g. "models,fxcm,ppmd" or "-tf,-sem"
//                    (default: all compiled in; giving it also allows the
//                    transformer with a dictionary it was not trained with)
//   REFORGE_WEIGHTS  transformer container (default: the shipped name beside
//                    the dictionary, then frozen/ beside the build directory,
//                    then frozen/ in the current directory)
//   REFORGE_TF_DICT  the dictionary the weights belong to (default:
//                    english.dic beside the weights).  The transformer runs by
//                    default only when the -g dictionary has the same words.
//   REFORGE_TF_FORM=plain|xml, REFORGE_TF_PRIOR_Q=-1..4, REFORGE_TF_PAGE_ROWS=0..2,
//   REFORGE_TF_OFF=match,prev,fw,hide,entities,brackets,remap,prior
//                    A/B switches of the transformer driver (compressor only;
//                    recorded in the container)
//   REFORGE_VERBOSE  statistics and timings on stderr
std::string g_exe_dir;

bool Exists(const std::string& p) {
  if (FILE* f = fopen(p.c_str(), "rb")) {
    fclose(f);
    return true;
  }
  return false;
}
std::string DirOf(const std::string& p) {
  size_t sl = p.rfind('/');
  return sl == std::string::npos ? std::string(".") : p.substr(0, sl);
}

std::string DefaultWeights(const char* dict_path) {
  if (const char* e = getenv("REFORGE_WEIGHTS")) return e;
  static const char* kName = "weights-poc8m_w2048_tf2t3_pruned_v5k_w6.c5";
  std::vector<std::string> cand;
  if (strcmp(dict_path, "-") != 0) cand.push_back(DirOf(dict_path) + "/" + kName);
  if (!g_exe_dir.empty()) cand.push_back(g_exe_dir + "/../frozen/" + kName);
  cand.push_back(std::string("frozen/") + kName);
  for (auto& c : cand)
    if (Exists(c)) return c;
  return "";
}

#ifndef REFORGE_ENWIK_ONLY
// Does the -g dictionary have the words of the transformer's dictionary?
bool TfDictionaryMatches(const dict::Dictionary& d, const std::string& weights) {
  if (d.empty() || weights.empty()) return false;
  std::string p = getenv("REFORGE_TF_DICT") ? getenv("REFORGE_TF_DICT") : DirOf(weights) + "/english.dic";
  dict::Dictionary t;
  if (!t.LoadFile(p)) return false;
  return t.words() == d.words();
}

#endif
bool TfSwitches(integ::TfSetup* t) {
  if (const char* e = getenv("REFORGE_TF_FORM")) {
    if (!strcmp(e, "plain")) t->xml_view = false;
    else if (!strcmp(e, "xml")) t->xml_view = true;
    else return false;
  }
  if (const char* e = getenv("REFORGE_TF_PRIOR_Q")) {
    t->prior_q = atoi(e);
    if (t->prior_q < -1 || t->prior_q > 4) return false;
  }
  if (const char* e = getenv("REFORGE_TF_PAGE_ROWS")) {
    t->page_rows = atoi(e);
    if (t->page_rows < 0 || t->page_rows > 2) return false;
  }
  if (const char* e = getenv("REFORGE_TF_OFF")) {
    std::string s = e;
    size_t i = 0;
    while (i < s.size()) {
      size_t j = s.find(',', i);
      if (j == std::string::npos) j = s.size();
      std::string k = s.substr(i, j - i);
      i = j + 1;
      if (k == "match") t->match = false;
      else if (k == "prev") t->prev = false;
      else if (k == "fw") t->fw = false;
      else if (k == "hide") t->hide = false;
      else if (k == "entities") t->entities = false;
      else if (k == "brackets") t->brackets = false;
      else if (k == "remap") t->remap = false;
      else if (k == "prior") t->ppmd_prior = false;
      else if (!k.empty()) return false;
    }
  }
  return true;
}

#ifndef REFORGE_ENWIK_ONLY
int Generic(bool compress, const char* dict_path, const char* in, const char* out) {
  dict::Dictionary dict;
  bool have_dict = false;
  if (strcmp(dict_path, "-") != 0) {
    if (!dict.LoadFile(dict_path)) return Fail(171);
    have_dict = !dict.empty();
  }
  std::vector<uint8_t> src, dst;
  if (!ReadFile(in, &src)) return Fail(167);
  integ::Options o;
  o.verbose = getenv("REFORGE_VERBOSE") != nullptr;
  if (const char* e = getenv("REFORGE_SOURCES")) {
    if (!integ::ParseSources(e, &o.sources)) return Fail(172);
  }
  o.tf_force = getenv("REFORGE_SOURCES") != nullptr;
  o.weights_path = DefaultWeights(dict_path);
  if (const char* e = getenv("REFORGE_FXCM_SHIFT")) o.fxcm_shift = atoi(e) < 0 ? -1 : atoi(e) > 12 ? 12 : atoi(e);
  if (compress) {
    // table-scale knobs (REFORGE_SCALE, REFORGE_SCALE_RECORDS, REFORGE_FXCM_SMALL), recorded
    if (!integ::ScaleKnobsFromEnv(&o.knobs)) return Fail(173);
    o.tf_dict_ok = have_dict && TfDictionaryMatches(dict, o.weights_path);
    if (!TfSwitches(&o.tf)) return Fail(174);
  }
  integ::Report rep;
  bool ok = compress ? integ::Compress(src, have_dict ? &dict : nullptr, o, &dst, &rep)
                     : integ::Decompress(src, have_dict ? &dict : nullptr, o, &dst, &rep);
  if (!ok) return Fail(0);
  if (!WriteFile(out, dst)) return Fail(168);
  if (o.verbose)
    fprintf(stderr,
            "%s: %llu -> %llu bytes (stream %llu, wrt %d, grammar %d, vocab kind %d, sources %s); "
            "coded bits %llu, alphabet-forced %llu, grammar-known %llu; setup %.3f s, coding %.3f s, "
            "total %.3f s, process %.3f s\n",
            compress ? "compress" : "decompress", (unsigned long long)rep.input,
            (unsigned long long)rep.output, (unsigned long long)rep.stream, rep.wrt, rep.grammar,
            rep.vocab_kind, integ::SourcesName(rep.sources).c_str(),
            (unsigned long long)rep.runner.coded_bits, (unsigned long long)rep.runner.alpha_forced,
            (unsigned long long)rep.runner.known_bits, rep.t_setup, rep.t_code, rep.t_total,
            Now() - g_t0);
  return 0;
}

#endif
#ifdef REFORGE_HELPER_MODES
// Raw coder streams (-c/-C/-d/-D) -----------------------------------------
int RawEncode(bool blob, const char* in, const char* out) {
  coder::CoreOptions o;
  o.full_alphabet = true;  // the build helper forces the full alphabet
  o.blob_form = blob;
  int64_t n = coder::CoreEncodeFile<Pred>(in, out, o, MakePred);
  if (n < 0) return Fail(0);
  printf("encoding: -> %lld bytes in %.2f s\n", (long long)n, Now() - g_t0);
  return 0;
}

int RawDecode(bool blob, const char* in, const char* out) {
  coder::CoreOptions o;
  o.blob_form = blob;
  bool dict = false;
  // INTEGRATOR: with a dictionary-coded stream the decoded coder stream must
  // go through the inverse stream transforms (text-start unpack, rule stages,
  // IP unpack, metadata-block unpack, census block, inverse WRT) - decompress
  // phase 2 steps 5-9.  Until then the raw coder stream is written.
  int64_t n = coder::CoreDecodeFile<Pred>(in, out, o, MakePred, &dict);
  if (n < 0) return Fail(0);
  if (blob) printf("decoding: %lld bytes in %.2f s\n", (long long)n, Now() - g_t0);
  return 0;
}

#endif  // REFORGE_HELPER_MODES

// Full enwik9 compression (-e) / decompression (-x) --------------------
// The chain of src/pipeline around the coding loop with the stream units
// (src/integ/enwik.cpp).  With arguments the archive is the bare payload;
// weights and the transformer's pairing dictionary are static files found as
// in the generic mode.  The self-extracting comp9 / archive9 (ch.2 phases 1/5)
// wrap these two functions: src/coder/bundle.h.
//   reforge -e [dictionary|-] <input> <archive>   "-" or no dictionary:
//                    derive the word list from the input (dict::DeriveDictionary);
//                    the word list travels in slot 1 of the stream
//   reforge -x <archive> <output>                 needs no dictionary file: the
//                    transformer's pairing dictionary is the word list of slot 1
//                    (only the weights; REFORGE_TF_DICT_FILE=1 + REFORGE_TF_DICT for
//                    an archive whose transformer ran with another dictionary)
// The environment switches of the generic mode apply; REFORGE_PROGRESS=1
// prints progress lines with ETA; REFORGE_SYNC_LOG=<file>[,N] writes a
// rolling hash of the coded probabilities every N stream bytes to
// <file>.enc / <file>.dec (compare them to bisect an encoder/decoder desync).
ENC_ONLY_NOINLINE int CompressE(const char* dict_path, const char* in, const char* out) {
  std::vector<uint8_t> src, dst;
  if (!ReadFile(in, &src)) return Fail(167);
  dict::Dictionary dict;
  if (dict_path && strcmp(dict_path, "-") != 0) {
    if (!dict.LoadFile(dict_path)) return Fail(178);
  } else {
    // phase 2: dictionary derivation from the input itself (no hint package;
    // compressor-only code, src/integ/enwik_enc.cpp)
    const double t = Now();
    if (!integ::DeriveWordList(src, &dict)) return Fail(178);
    if (getenv("REFORGE_VERBOSE"))
      fprintf(stderr, "reforge -e: derived %zu words in %.1f s\n", dict.size(), Now() - t);
  }
  integ::Options o;
  o.verbose = getenv("REFORGE_VERBOSE") != nullptr;
  if (const char* e = getenv("REFORGE_SOURCES")) {
    if (!integ::ParseSources(e, &o.sources)) return Fail(172);
  }
  o.tf_force = getenv("REFORGE_SOURCES") != nullptr;
  o.weights_path = DefaultWeights(dict_path ? dict_path : "-");
  // fxcm table size override (0 = the spec's 5.1 GiB; each step halves it),
  // recorded in the archive: for mid-size runs on a machine with less memory
  if (const char* e = getenv("REFORGE_FXCM_SHIFT")) o.fxcm_shift = atoi(e) < 0 ? -1 : atoi(e) > 12 ? 12 : atoi(e);
  if (!TfSwitches(&o.tf)) return Fail(174);
  // table-scale knobs for the hill-climbing proxies (recorded in the archive)
  if (!integ::ScaleKnobsFromEnv(&o.knobs)) return Fail(173);
  // A/B of the pipeline pieces (recorded in the archive)
  if (const char* e = getenv("REFORGE_E_OFF")) {
    if (!integ::ParseEOff(e, &o.e_off)) return Fail(175);
  }
  integ::EnwikReport rep;
  // w248: the archive is written while it is coded (a generic-fallback archive still comes in dst)
  FILE* of = fopen(out, "wb");
  if (!of) return Fail(168);
  o.out_file = of;
  if (!integ::CompressEnwik(src, dict.empty() ? nullptr : &dict, o, &dst, &rep)) return Fail(0);
  const bool wok = dst.empty() || fwrite(dst.data(), 1, dst.size(), of) == dst.size();
  if (fclose(of) != 0 || !wok) return Fail(168);
  printf("encoding preprocessed enwik9: %zu -> %zu in %.2f s (%s; stream %zu, sources %s)\n",
         rep.input, rep.output, Now() - g_t0, rep.pipeline ? "pipeline" : "generic fallback",
         rep.stream, integ::SourcesName(rep.sources).c_str());
  if (rep.pipeline)
    printf("zones (output bytes): header+metadata block %lld, text start %lld, redirect block %lld, "
           "articles %lld\n",
           (long long)rep.out_at_meta,  // signed: an empty zone never wraps
           (long long)rep.out_at_text_start - (long long)rep.out_at_meta,
           (long long)rep.out_at_redirects - (long long)rep.out_at_text_start,
           (long long)rep.output - (long long)rep.out_at_redirects);
  // the same at the exact byte and finer (scripts/hillclimb: only the header and
  // slot 1 are costs that do not grow with the corpus); the eight sum to the output
  if (rep.pipeline) {
    static const char* const kZ[] = {"header", "metadata block", "census line", "slot 1", "slot 2",
                                     "slot 3", "redirect block", "articles"};
    printf("zones2 (output bytes):");
    for (int i = 0; i < 8; i++)
      printf("%s %s %llu", i ? "," : "", kZ[i],
             (unsigned long long)((i < 7 ? rep.out_at[i] : rep.output) - (i ? rep.out_at[i - 1] : 0)));
    printf("\n");
  }
  return 0;
}

// words: write the dictionary of the archive instead (comp9's packed dictionary block,
// src/coder/bundle.h): the word list of slot 1, or the output of a generic-container archive
int DecodeE(const char* in, const char* out, bool words) {
  std::vector<uint8_t> src, dst;
  integ::Options o;
  // w248: a pipeline archive's payload is read from the file during decoding: only its first
  // 64 KiB (the header) are held in memory; anything else is read whole
  FILE* inf = fopen(in, "rb");
  if (!inf) return Fail(167);
  src.resize(1 << 16);
  src.resize(fread(src.data(), 1, src.size(), inf));
  if (!src.empty() && src[0] == 'e' && src.size() == (1u << 16)) {
    o.in_file = inf;
  } else {
    fclose(inf);
    inf = nullptr;
    if (!ReadFile(in, &src)) return Fail(167);
  }
  o.verbose = getenv("REFORGE_VERBOSE") != nullptr;
  o.weights_path = DefaultWeights("-");
  integ::EnwikReport rep;
  dict::Dictionary d;
  const bool dok = integ::DecompressEnwik(src, o, &dst, &rep, words ? &d : nullptr);
  if (inf) fclose(inf);
  if (!dok) return Fail(0);
  if (words && rep.pipeline) dst = d.ToText();
  if (!WriteFile(out, dst)) return Fail(168);
  if (!words) printf("decoding preprocessed enwik9: %zu -> %zu in %.2f s\n", src.size(), dst.size(), Now() - g_t0);
  return 0;
}
int DecompressE(const char* in, const char* out) { return DecodeE(in, out, false); }
ENC_ONLY_NOINLINE int UnpackDict(const char* in, const char* out) {
  FILE* f = fopen(in, "rb");
  if (!f) return -1;
  int tag = fgetc(f);
  fclose(f);
  if (tag == 'h') return dict::RestoreHints("enwik9", in, out) ? 0 : -1;
  return DecodeE(in, out, true);
}

}  // namespace

#if defined(__linux__) && defined(__GLIBCXX__)
void* operator new(std::size_t n) { return ShipAllocate(n); }
void* operator new[](std::size_t n) { return ShipAllocate(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
#endif

int main(int argc, char** argv) {
  g_t0 = Now();  // 1. start time
  {
    std::string a0 = argv[0];
    size_t sl = a0.rfind('/');
    if (sl != std::string::npos) g_exe_dir = a0.substr(0, sl);
  }
  // 2. no-argument substitution.  INTEGRATOR: with the packer and the split
  // linker script the .rodata.no_args byte decides compressor/decompressor;
  // without them a binary started without arguments is a compressor.  (A
  // bundle decides by its trailer tag instead: RunSelf below.)
  static const char* kNoArgs[] = {"", "-e", "enwik9", "archive9", nullptr};
  const bool no_args = argc == 1;
  if (no_args) {
    argc = 4;
    argv = const_cast<char**>(kNoArgs);
  }
  // 3-5. PPMd helper flag, mallopt, layout tag: INTEGRATOR (predictor/PPMd).
  // 6. argument check: mode argument of exactly two characters, then 3 or 4 arguments.
  if ((argc != 4 && argc != 5) || strlen(argv[1]) != 2 || argv[1][0] != '-') {
    Usage();
    return Fail(0);
  }
  const char mode = argv[1][1];
  const char* in = argv[argc - 2];
  const char* out = argv[argc - 1];
  // 8. seed (SEED = 923): the predictor's constructors draw from it.
  srand(923);
  // comp9 / archive9: the data comes from the own file (src/coder/bundle.h)
  int rc;
  if (no_args && coder::bundle::RunSelf(CompressE, DecompressE, UnpackDict, &rc)) return rc;
  switch (mode) {
#ifndef REFORGE_ENWIK_ONLY
    case 'g':
    case 'u':
      if (argc != 5) { Usage(); return Fail(0); }
      return Generic(mode == 'g', argv[2], in, out);
#endif
#ifdef REFORGE_HELPER_MODES
    case 'c':
    case 'C':
      return RawEncode(mode == 'C', in, out);
    case 'd':
    case 'D':
      return RawDecode(mode == 'D', in, out);
#endif
    case 'e':
      return CompressE(argc == 5 ? argv[2] : nullptr, in, out);
    case 'x':
      if (argc != 4) { Usage(); return Fail(0); }
      return DecompressE(in, out);
    default:
      Usage();
      return Fail(0);
  }
}
