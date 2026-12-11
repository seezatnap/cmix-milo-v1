// enwik_format.h - the 'e' container's constants and helpers, shared by
// enwik_enc.cpp (compressor only) and enwik_dec.cpp (not a public header).
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "coder/dict_run.h"
#include "integ_internal.h"
#include "pipeline/pipeline.h"
#include "pipeline/units.h"

namespace integ {
namespace efmt {

constexpr uint8_t kMagicE = 'e';
// Source-byte bit 5 identifies the full SEMCACHE profile. Existing -e
// archives have a zero here and require the old tables and fxcm budget.
constexpr uint8_t kEFullSemcache = 1u << 5;
inline void SetSemCapacity(StreamSetup& st, bool full) {
  st.sem_ring_cap = full ? 24 : 23;
  st.full_semcache = full;
}
enum : uint8_t { kEGrammar = 1, kEStrict = 2, kEPairCheck = 4, kESlot1Pair = 8, kEFxcmShift = 16,
                 kEOff = 32, kECensus = 64, kEKnobs = 128 /* a 16-bit ScaleKnobs field follows the shift */ };
// The pipeline/unit A/B switches of an archive (Options::e_off, LEB128 after
// the fxcm shift byte): what to turn OFF.
inline pipeline::Options PipelineOptionsFor(uint32_t off) {
  pipeline::Options po;
  po.reorder = !(off & kEOffReorder);
  po.cmtidx = !(off & kEOffCmtidx);
  po.komm = !(off & kEOffKomm);
  po.rules.a_an = !(off & kEOffAan);
  po.rules.title = !(off & kEOffTitle);
  po.rules.link = !(off & kEOffLink);
  po.isbn = !(off & kEOffIsbn);
  po.census = !(off & kEOffCensus);
  return po;
}
// the alias context's synonym hook: ctx points at the Pred* (set once the
// predictor exists)
inline bool TakeSynHook(void* ctx, uint64_t* key, std::vector<uint64_t>* keys) {
  Pred* p = *static_cast<Pred**>(ctx);
  return p && p->TakeSynonyms(key, keys);
}
// the alias rows' table: the transformer driver's (rule view, census suffix); ctx as above
inline const pages::AliasTable* AliasTableHook(void* ctx, bool* closed_now) {
  Pred* p = *static_cast<Pred**>(ctx);
  *closed_now = false;
  return p ? static_cast<const pages::AliasTable*>(p->DriverAliasTable(closed_now)) : nullptr;
}
inline uint32_t UnitOffFor(uint32_t off) {
  return ((off & kEOffIdx) ? pipeline::kUnitNoIdx : 0) | ((off & kEOffTs) ? pipeline::kUnitNoTs : 0) |
         ((off & kEOffAuthor) ? pipeline::kUnitNoAuthor : 0);
}

inline void PutVarint(std::vector<uint8_t>* o, uint64_t v) {
  while (v >= 0x80) {
    o->push_back(uint8_t(v | 0x80));
    v >>= 7;
  }
  o->push_back(uint8_t(v));
}
inline bool GetVarint(const std::vector<uint8_t>& in, size_t* off, uint64_t* v) {
  uint64_t r = 0;
  for (int sh = 0; sh < 64; sh += 7) {
    if (*off >= in.size()) return false;
    uint8_t c = in[(*off)++];
    r |= uint64_t(c & 0x7f) << sh;
    if (!(c & 0x80)) {
      *v = r;
      return true;
    }
  }
  return false;
}
inline uint8_t DictCheck8(const dict::Dictionary& d) {
  dict::Bytes t = d.ToText();
  uint64_t h = 14695981039346656037ull;
  for (uint8_t c : t) h = (h ^ c) * 1099511628211ull;
  h ^= h >> 32;
  h ^= h >> 16;
  h ^= h >> 8;
  return uint8_t(h);
}
// Same TfSetup byte coding as the generic container (generic.cpp).
inline void EncodeTfE(const TfSetup& t, std::vector<uint8_t>* o) {
  uint8_t b = uint8_t((!t.match) | (!t.prev) << 1 | (!t.fw) << 2 | (!t.hide) << 3 |
                      (!t.entities) << 4 | (!t.brackets) << 5 | (!t.remap) << 6 |
                      (!t.ppmd_prior) << 7);
  o->push_back(uint8_t(((t.prior_q + 1) & 7) << 1));
  o->push_back(b);
}
inline bool DecodeTfE(const std::vector<uint8_t>& in, size_t* off, TfSetup* t) {
  if (*off + 2 > in.size()) return false;
  uint8_t a = in[(*off)++], b = in[(*off)++];
  t->prior_q = int((a >> 1) & 7) - 1;
  t->match = !(b & 1);
  t->prev = !(b & 2);
  t->fw = !(b & 4);
  t->hide = !(b & 8);
  t->entities = !(b & 16);
  t->brackets = !(b & 32);
  t->remap = !(b & 64);
  t->ppmd_prior = !(b & 128);
  return t->prior_q <= 4;
}

// Progress line every ~1% (REFORGE_PROGRESS or verbose): position, rate,
// ETA, output so far; and the symmetry log (REFORGE_SYNC_LOG=<file>[,N]).
struct Tick {
  uint64_t n = 0;
  double t0 = 0, last_print = 0;
  const coder::ByteSink* sink = nullptr;   // encoder output (null when decoding)
  const coder::ByteSource* src = nullptr;
  bool progress = false;
  FILE* sync = nullptr;
  uint64_t sync_every = 1 << 20, next_sync = 0;
  const Pred* pred = nullptr;
  size_t meta_end = 0, ts_end = 0, red_end = 0;
  uint64_t out_meta = 0, out_ts = 0, out_red = 0;
  bool seen_meta = false, seen_ts = false, seen_red = false;
  // exact zone boundaries (RunnerConfig::marks): stream positions behind the
  // metadata block, census line, slot 1, slot 2, slot 3, redirect block, and
  // the output bytes when each was reached
  static constexpr int kMarks = 6;
  uint64_t mark[kMarks] = {}, out_mark[kMarks] = {};
  int marks_seen = 0;
};
inline void OnMark(int i, void* user) {
  Tick& k = *static_cast<Tick*>(user);
  k.out_mark[i] = k.sink->Total();
  k.marks_seen = i + 1;
}
inline void OnTick(uint64_t pos, void* user) {
  Tick& k = *static_cast<Tick*>(user);
  const uint64_t out = k.sink ? k.sink->Total() : 0;
  if (!k.seen_meta && pos + 1 >= k.meta_end) k.seen_meta = true, k.out_meta = out;
  if (!k.seen_ts && pos + 1 >= k.ts_end) k.seen_ts = true, k.out_ts = out;
  if (!k.seen_red && pos + 1 >= k.red_end) k.seen_red = true, k.out_red = out;
  if (k.sync && pos >= k.next_sync) {
    std::fprintf(k.sync, "%llu %016llx\n", (unsigned long long)pos,
                 (unsigned long long)k.pred->SyncHash());
    std::fflush(k.sync);
    k.next_sync = pos + k.sync_every;
  }
  if (!k.progress) return;
  const double t = Now() - k.t0;
  if (t - k.last_print < 30.0 && pos + 1 < k.n) return;
  k.last_print = t;
  const double done = k.n ? double(pos + 1) / double(k.n) : 1.0;
  const double rate = t > 0 ? double(pos + 1) / t : 0;
  const double eta = rate > 0 ? double(k.n - pos - 1) / rate : 0;
  std::fprintf(stderr, "progress %6.2f%%  %llu/%llu bytes  %.1f KB/s  elapsed %.0f s  ETA %.0f s (%.1f h)",
               100.0 * done, (unsigned long long)(pos + 1), (unsigned long long)k.n, rate / 1024.0, t,
               eta, eta / 3600.0);
  if (k.sink)
    std::fprintf(stderr, "  output %llu bytes (%.4f of the stream so far)", (unsigned long long)out,
                 double(out) / double(pos + 1));
  std::fprintf(stderr, "\n");
}

inline FILE* OpenSync(const char* side, uint64_t* every) {
  const char* e = std::getenv("REFORGE_SYNC_LOG");
  if (!e || !*e) return nullptr;
  std::string v = e, path = v;
  size_t c = v.rfind(',');
  if (c != std::string::npos) {
    path = v.substr(0, c);
    *every = std::strtoull(v.c_str() + c + 1, nullptr, 10);
    if (!*every) *every = 1;
  }
  path += std::string(".") + side;
  return std::fopen(path.c_str(), "w");
}

inline bool Progress(const Options& o) {
  const char* e = std::getenv("REFORGE_PROGRESS");
  return o.verbose || (e && *e && *e != '0');
}

// The transformer's pairing dictionary (REFORGE_TF_DICT, else english.dic
// beside the weights).
inline bool LoadPairing(const std::string& weights, dict::Dictionary* d) {
  std::string p;
  if (const char* e = std::getenv("REFORGE_TF_DICT")) p = e;
  else {
    size_t sl = weights.rfind('/');
    p = (sl == std::string::npos ? std::string(".") : weights.substr(0, sl)) + "/english.dic";
  }
  return d->LoadFile(p);
}

}  // namespace efmt
}  // namespace integ
