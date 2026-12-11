// generic.h - the generic mode: any input -> [dictionary transform hook] ->
// coding loop -> small container, and back.  Not part of the spec; it is the
// test/benchmark vehicle (hutter-tester) until the enwik9 pipeline is wired.
//
// Container ("RG" container), all fields byte-aligned:
//   0..1  'R' 'G'
//   2     flags: bits 0-1 vocabulary kind (0 all 256 values, 1 the frozen
//         208-value set, 2 explicit 32-byte bitmap follows), bit 2 the
//         dictionary transform was applied, bit 3 the grammar automaton runs
//         over [7, len), bit 4 the grammar uses strict UTF-8
//   [32]  vocabulary bitmap (kind 2)
//   5     the spec's stream header (length, dictionary flag, full-alphabet flag)
//   ...   the arithmetic-coded payload
// The vocabulary is the exact set of stream bytes (cheapest of the kinds that
// fit is chosen, for small inputs by trying them), so alphabet-forced bits
// are exercised on arbitrary data.
#pragma once
#include <cstdint>
#include <vector>

#include "codeplan.h"
#include "runner.h"
#include "stream_header.h"
#include "stub_predictor.h"

namespace coder {

// Dictionary-transform hooks.  encode returns true if it applied the
// transform (out = transformed stream); false = identity.  decode inverts an
// applied transform.  Identity when null.  INTEGRATOR: plug the WRT of
// src/dict in here (and set grammar = true once its output follows the
// grammar of ch.2).
struct WrtHooks {
  bool (*encode)(const std::vector<uint8_t>& in, const WordList* dict, std::vector<uint8_t>* out,
                 void* user) = nullptr;
  bool (*decode)(const std::vector<uint8_t>& in, const WordList* dict, std::vector<uint8_t>* out,
                 void* user) = nullptr;
  void* user = nullptr;
  bool grammar = true;       // run the grammar automaton on transformed streams
  bool strict_utf8 = true;   // grammar rule 1 (only if the input is valid UTF-8)
  size_t trial_limit = 0;    // inputs up to this size try every vocabulary kind
};

struct GenericStats {
  RunnerStats runner;
  uint64_t stream_len = 0;
  int vocab_kind = 0;
  bool wrt_applied = false;
};

// Predictor factory: P must be constructible as P(const Bitset256& vocab).
template <class P>
bool GenericCompressWith(const std::vector<uint8_t>& in, const WordList* dict,
                         std::vector<uint8_t>* out, const WrtHooks* hooks, GenericStats* gs);
template <class P>
bool GenericDecompressWith(const std::vector<uint8_t>& in, const WordList* dict,
                           std::vector<uint8_t>* out, const WrtHooks* hooks);

// The stub-predictor instances.
bool GenericCompress(const std::vector<uint8_t>& in, const WordList* dict, std::vector<uint8_t>* out,
                     const WrtHooks* hooks = nullptr, GenericStats* gs = nullptr);
bool GenericDecompress(const std::vector<uint8_t>& in, const WordList* dict,
                       std::vector<uint8_t>* out, const WrtHooks* hooks = nullptr);

bool IsValidUtf8(const uint8_t* p, size_t n);

// ---------------------------------------------------------------------------
namespace genericdetail {

template <class P>
bool EncodeOnce(const std::vector<uint8_t>& s, const Bitset256& vocab, int kind, bool full,
                bool wrt, const WordList* dict, bool grammar, bool strict,
                std::vector<uint8_t>* out, RunnerStats* rs) {
  out->clear();
  out->push_back('R');
  out->push_back('G');
  out->push_back(uint8_t(kind | (wrt ? 4 : 0) | (grammar ? 8 : 0) | (strict ? 16 : 0)));
  if (kind == 2) {
    uint8_t bm[32] = {0};
    vocab.ToBytes(bm);
    out->insert(out->end(), bm, bm + 32);
  }
  uint8_t h[5];
  if (!PutStreamHeader(h, s.size(), wrt, full)) return false;
  out->insert(out->end(), h, h + 5);
  RunnerConfig cfg;
  cfg.length = s.size();
  cfg.full_alphabet = full;
  cfg.vocab = vocab;
  cfg.grammar_strict_utf8 = strict;
  P pred(vocab);
  Runner<P> run(pred, cfg);
  if (grammar && dict && !run.InitGrammar(*dict, 7, s.size())) return false;
  ByteSource src(s.data(), s.size());
  ByteSink sink(out);
  bool ok = run.Encode(src, sink);
  if (rs) *rs = run.stats();
  return ok;
}

}  // namespace genericdetail

template <class P>
bool GenericCompressWith(const std::vector<uint8_t>& in, const WordList* dict,
                         std::vector<uint8_t>* out, const WrtHooks* hooks, GenericStats* gs) {
  std::vector<uint8_t> tmp;
  const std::vector<uint8_t>* s = &in;
  bool wrt = false;
  if (hooks && hooks->encode && dict) {
    wrt = hooks->encode(in, dict, &tmp, hooks->user);
    if (wrt) s = &tmp;
  }
  const bool grammar = wrt && hooks->grammar && dict && !dict->words.empty();
  const bool strict = grammar && hooks->strict_utf8;

  Bitset256 used;
  for (uint8_t c : *s) used.Set(c);
  // Vocabulary kind.  Without trials (default): the frozen set if it covers
  // the input (no header cost), else the exact bitmap for inputs of 16 KiB
  // and more (32 bytes of header buy alphabet-forced bits), else all 256.
  // With hooks->trial_limit >= size every fitting kind is tried and the
  // smallest output kept (cheap with the stub, not with the real predictor).
  struct Cand { int kind; Bitset256 v; bool full; };
  Cand cands[3];
  int nc = 0;
  const bool frozen_ok = (used & ~kFrozenSet).Empty();
  const size_t trial_limit = hooks ? hooks->trial_limit : 0;
  if (s->size() <= trial_limit) {
    cands[nc++] = {0, FullSet(), true};
    if (frozen_ok) cands[nc++] = {1, kFrozenSet, false};
    if (used.Count() < 256) cands[nc++] = {2, used, false};
  } else if (frozen_ok) {
    cands[nc++] = {1, kFrozenSet, false};
  } else if (used.Count() < 256 && s->size() >= (16u << 10)) {
    cands[nc++] = {2, used, false};
  } else {
    cands[nc++] = {0, FullSet(), true};
  }
  std::vector<uint8_t> best, cur;
  RunnerStats brs, rs;
  int bkind = -1;
  for (int i = 0; i < nc; ++i) {
    if (!genericdetail::EncodeOnce<P>(*s, cands[i].v, cands[i].kind, cands[i].full, wrt, dict,
                                      grammar, strict, &cur, &rs))
      return false;
    if (bkind < 0 || cur.size() < best.size()) { best.swap(cur); brs = rs; bkind = cands[i].kind; }
  }
  out->swap(best);
  if (gs) { gs->runner = brs; gs->stream_len = s->size(); gs->vocab_kind = bkind; gs->wrt_applied = wrt; }
  return true;
}

template <class P>
bool GenericDecompressWith(const std::vector<uint8_t>& in, const WordList* dict,
                           std::vector<uint8_t>* out, const WrtHooks* hooks) {
  if (in.size() < 3 + 5 || in[0] != 'R' || in[1] != 'G') return false;
  const int flags = in[2];
  const int kind = flags & 3;
  const bool wrt = flags & 4, grammar = flags & 8, strict = flags & 16;
  size_t off = 3;
  Bitset256 vocab;
  if (kind == 0) vocab = FullSet();
  else if (kind == 1) vocab = kFrozenSet;
  else if (kind == 2) {
    if (in.size() < off + 32 + 5) return false;
    vocab = Bitset256::FromBytes(&in[off]);
    off += 32;
  } else return false;
  uint64_t len;
  bool hdict, full;
  GetStreamHeader(&in[off], &len, &hdict, &full);
  off += 5;
  if ((grammar || wrt) && (!dict || dict->words.empty())) {
    fprintf(stderr, "stream needs a dictionary\n");
    return false;
  }
  RunnerConfig cfg;
  cfg.length = len;
  cfg.full_alphabet = full;
  cfg.vocab = vocab;
  cfg.grammar_strict_utf8 = strict;
  P pred(vocab);
  Runner<P> run(pred, cfg);
  if (grammar && !run.InitGrammar(*dict, 7, len)) return false;
  std::vector<uint8_t> s;
  s.reserve(len);
  ByteSource src(in.data() + off, in.size() - off);
  ByteSink sink(&s);
  if (!run.Decode(src, sink)) return false;
  if (wrt) {
    if (!hooks || !hooks->decode) { fprintf(stderr, "no dictionary-transform decoder\n"); return false; }
    return hooks->decode(s, dict, out, hooks->user);
  }
  out->swap(s);
  return true;
}

}  // namespace coder
