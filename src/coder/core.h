// core.h - the core compression / decompression functions on a finished
// coder stream (SPEC ch.2 phase 4 steps 9-15, decompression phase 2 steps
// 1-4): stream header, vocabulary, predictor construction, byte loop.
//
// The transforms around them (WRT, census block, metadata codec, IP pack,
// rule stages, text start ...) are the integrator's: see main.cpp, which
// marks every hook point with "INTEGRATOR".
#pragma once
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>

#include "runner.h"
#include "stream_header.h"

namespace coder {

struct CoreOptions {
  bool dict_used = false;      // stream header bit 7
  bool full_alphabet = false;  // stream header bit 6 (build-helper streams)
  bool blob_form = false;      // -C / -D
  bool progress = false;
  std::string dict_out_path;   // where the slot-1 rebuild writes the word list
  Units units;
};

inline int64_t FileSize(FILE* f) {
  if (fseek(f, 0, SEEK_END) != 0) return -1;
  long n = ftell(f);
  if (fseek(f, 0, SEEK_SET) != 0) return -1;
  return n;
}

// Encodes the coder stream in `stream_path` into `out_path` (5-byte header +
// coded bytes).  make(vocab) returns std::unique_ptr<P>.  Returns the number
// of payload bytes, or -1.
template <class P, class Make>
int64_t CoreEncodeFile(const char* stream_path, const char* out_path, const CoreOptions& o,
                       Make make) {
  FILE* in = fopen(stream_path, "rb");
  if (!in) return -1;
  int64_t len = FileSize(in);
  FILE* out = len >= 0 ? fopen(out_path, "wb") : nullptr;
  if (!out) { fclose(in); return -1; }
  uint8_t h[5];
  bool ok = PutStreamHeader(h, uint64_t(len), o.dict_used, o.full_alphabet) && fwrite(h, 1, 5, out) == 5;
  int64_t total = -1;
  if (ok) {
    RunnerConfig cfg;
    cfg.length = uint64_t(len);
    cfg.full_alphabet = o.full_alphabet;
    cfg.blob_form = o.blob_form;
    cfg.vocab = o.full_alphabet ? FullSet() : kFrozenSet;
    cfg.progress = o.progress;
    cfg.dict_out_path = o.dict_out_path;
    std::unique_ptr<P> pred = make(cfg.vocab);
    auto run = std::make_unique<Runner<P>>(*pred, cfg, o.units);
    ByteSource src(in);
    auto sink = std::make_unique<ByteSink>(out);
    ok = run->Encode(src, *sink);
    total = ok ? int64_t(sink->Total()) + 5 : -1;
  }
  fclose(in);
  if (fclose(out) != 0) total = -1;
  return total;
}

// Decodes a payload file into the coder stream `out_path`.  Returns the
// stream length or -1.  *dict_used receives the header's dictionary flag.
template <class P, class Make>
int64_t CoreDecodeFile(const char* in_path, const char* out_path, CoreOptions o, Make make,
                       bool* dict_used = nullptr) {
  FILE* in = fopen(in_path, "rb");
  if (!in) return -1;
  uint8_t h[5];
  if (fread(h, 1, 5, in) != 5) { fclose(in); return -1; }
  uint64_t len;
  bool dict, full;
  GetStreamHeader(h, &len, &dict, &full);
  if (dict_used) *dict_used = dict;
  FILE* out = fopen(out_path, "wb");
  if (!out) { fclose(in); return -1; }
  RunnerConfig cfg;
  cfg.length = len;
  cfg.full_alphabet = full;
  cfg.blob_form = o.blob_form;
  cfg.vocab = full ? FullSet() : kFrozenSet;
  cfg.progress = o.progress;
  cfg.dict_out_path = o.dict_out_path;
  std::unique_ptr<P> pred = make(cfg.vocab);
  auto run = std::make_unique<Runner<P>>(*pred, cfg, o.units);
  ByteSource src(in);
  auto sink = std::make_unique<ByteSink>(out);
  bool ok = run->Decode(src, *sink);
  sink.reset();
  fclose(in);
  if (fclose(out) != 0) ok = false;
  return ok ? int64_t(len) : -1;
}

}  // namespace coder
