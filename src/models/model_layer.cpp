// model_layer.cpp — the per-bit (hot) part of the layer of SPEC chapter 7: predict, update,
// the deferred bucket/candidate lookups. Per-byte code is in model_byte.cpp, set-up in
// model_init.cpp (built for size).
//
// The layer: context manager and the cmix-derived models of SPEC chapter 7:
// bracket byte model, direct model, 10 match models, grammar match, 13 nonstationary
// indirect models, the run-map indirect model and (via word_label.cpp) the word-label model.
//
// Cache design (the layer sees every bit of ~5e8 bytes):
//  * Indirect models: the spec addresses one 128 MB byte map with overlapping 256-byte rows
//    (row = 257*ctx + random offset, no check). Here each model looks up a 16-byte nibble
//    slot (1 check byte + 15 bit-history states) in a 64-byte, 4-way LRU bucket of a shared
//    2^27-byte table: one cache line per model per nibble, 8x the capacity per context, and
//    a check byte that keeps unrelated contexts apart. The bucket for the first nibble is
//    prefetched at the byte boundary, the second-nibble bucket after the 4th bit; the
//    lookup itself is done lazily in the next predict() so the prefetches have the whole
//    rest of the predictor's work to land. Measured effect: see tests/models_layer.cpp report
//    (Config::flags kSpecIndirect restores the spec layout for comparison).
//  * Match models: 64-bit table entries {position+1, the byte at that position, 24-bit
//    context check}. The predicted byte of a fresh candidate comes from the entry itself,
//    so the dependent random read of the history buffer disappears; the history line of the
//    following byte is prefetched one byte ahead. All ten table entries are prefetched
//    together at the byte boundary and read lazily at the first predict()/matchChannel()
//    call of the next byte (memory-level parallelism, latency hidden by the integrator's
//    work in between).
//  * Direct model: rows in nibble layout (272 cells), two prefetched lines per byte.
//  * Powers of two everywhere (history ring 2^26, tables 2^k), no divisions in the hot path
//    except the single one of the bracket byte model and the vectorised stretch.
#include "layer.h"

namespace models {
namespace detail {

void GrammarMatch::learn(int bit) {
  if (has) {
    const int e = (expected >> bitpos) & 1;
    if (cnt[sidx] < 200) cnt[sidx]++;
    const float r = rate[cnt[sidx]];
    const bool hit = bit == e;
    conf[sidx] += ((hit ? 1.0f : 0.0f) - conf[sidx]) * r;
    if (!hit) has = false;  // silent for the rest of the byte
  }
  bitpos--;
}


}  // namespace detail

void ModelLayer::Impl::resolveSlots() {
  if (flags & kSpecIndirect) {
    for (int i = 0; i < kNumIndirect; i++) im[i].slot = im[i].bucket;
  } else {
    for (int i = 0; i < kNumIndirect; i++)
      im[i].slot = lruLookup(im[i].bucket, uint8_t(im[i].h));
  }
  pending = false;
}

void ModelLayer::Impl::predict(float* out) {
  if (mpending) resolveMatches();
  if (pending) resolveSlots();
  predicted = true;
  alignas(64) float p[32];
  p[0] = bracket.bitProb(bitctx);
  p[1] = dirRowP[dbase + nib];
  const int sh = 7 - bits;
  for (int m = 0; m < kNumMatch; m++) {
    const MatchModel& M = mm[m];
    const float cf = M.conf[M.len];
    p[2 + m] = ((M.pred >> sh) & 1) ? cf : 1.0f - cf;
  }
  p[12] = gm.has ? gm.p() : 0.5f;
  const uint32_t cell = (flags & kSpecIndirect) ? bitctx : nib;
  const uint32_t prow = kStateMapPerBit ? uint32_t(bits) * 256 : 0;
  for (int i = 0; i < kNumIndirect; i++) {
    IndirectModel& I = im[i];
    I.cellp = I.slot + cell;
    I.st = *I.cellp;
    I.pp = I.prob + prow + I.st;
    p[13 + i] = *I.pp;
  }
  p[27] = 0.5f;  // pad to 28 (overwritten below by the word-label logit)
  stretchBatch(p, out, 28);
  for (int m = 0; m < kNumMatch; m++)
    if (!mm[m].active) out[2 + m] = 0.0f;
  if (!gm.has) out[12] = 0.0f;
  out[27] = wl.predict();
}

void ModelLayer::Impl::update(int bit) {
  if (!predicted) {  // contract: predict() precedes update(); stay correct if it did not
    alignas(64) float tmp[kNumColumns];
    predict(tmp);
  }
  predicted = false;
  done = false;
  // 1. word-label model learns first (it assembles bytes itself)
  wl.update(bit);
  const bool last = bits == 7;
  const int c = int(((bitctx << 1) | uint32_t(bit)) - 256);  // valid when last
  // 2. models learn: bracket (interval only, derived from bitctx), direct, match,
  //    nonstationary indirect, run map, grammar match
  {
    const uint32_t i = dbase + nib;
    uint8_t n = dirRowN[i];
    n = uint8_t(n + (n < 30));
    dirRowN[i] = n;
    dirRowP[i] += (float(bit) - dirRowP[i]) * dirRate[n];
  }
  const int sh = 7 - bits;
  const bool specMatch = (flags & kSpecMatch) != 0;
  for (int m = 0; m < kNumMatch; m++) {
    // Branch-free: an inactive model rewrites its unchanged values.
    MatchModel& M = mm[m];
    const bool a = M.active != 0;
    const bool hit = ((M.pred >> sh) & 1) == bit;
    const int L = M.len;
    const int n0 = M.cnt[L];
    const int n = n0 + ((n0 < kMatchLimit) & a);
    M.cnt[L] = uint16_t(n);
    const float cf = M.conf[L];
    const float nc = cf + ((hit ? 1.0f : 0.0f) - cf) * mrate[n];
    M.conf[L] = a ? nc : cf;
    const int nl = hit ? (L < 255 ? L + 1 : 255) : 0;
    M.len = a ? nl : L;
    // Decision: the remaining bits of a mispredicted byte carry no information about the
    // candidate, so the model is silent for the rest of the byte (the spec keeps predicting
    // them from length 0, which mixes them into conf[0]).
    M.active = uint32_t(a & (hit | specMatch));
    if (last) M.table[M.slot] = (pos + 1) | (uint64_t(c) << 32) | (uint64_t(M.chk) << 40);
  }
  for (int k = 0; k < 5; k++) {  // spec channel shadow (see layer.h)
    SpecChannel& S = spc[k];
    const bool hit = ((S.pred >> sh) & 1) == bit;
    S.len = hit ? (S.len < 255 ? S.len + 1 : 255) : 0;
  }
  for (int i = 0; i < kNumIndirect; i++) {
    IndirectModel& I = im[i];
    // Re-read the state: two models may share a slot (see lruLookup), and the spec order
    // (each model reads the current state, then writes its successor) must hold.
    const uint8_t s = *I.cellp;
    *I.pp += (float(bit) - *I.pp) * I.rate;
    *I.cellp = I.runmap ? runMapNext(s, bit) : kNsNext[s][bit];
  }
  gm.learn(bit);
  // 3. context update
  bitctx = (bitctx << 1) | uint32_t(bit);
  nib = (nib << 1) | uint32_t(bit);
  bits++;
  if (last) {
    bitctx = 1;
    nib = 1;
    bits = 0;
    dbase = 0;
    byteStep(c);
    done = true;
    lastc = c;
  } else if (bits == 4) {
    nib = 1;
    dbase = 16 + 16 * (bitctx & 15);
    prefetchW(dirRowP + dbase);
    prefetchW(dirRowN + dbase);
    if (!(flags & kSpecIndirect)) nibbleStep();
  }
  selectorsPerBit();
}

void ModelLayer::Impl::selectorsPerBit() {
  const uint32_t B = bitctx;  // long_bit_context_: 1 at the byte boundary
  sel.long_bit_context = B;
  sel.wordscxt = (wflags & 0x7F) * 256 + B;
  sel.mx6 = uint32_t(s2R & 0xFF) * 256 + B;
  sel.mx9 = mx9cxt * 256 + B;
  sel.mx10 = uint32_t(recent[0]) * 256 + B;
  sel.mx16 = uint32_t(recent[1]) * 256 + B;
  sel.mx17 = uint32_t(b3 & 63) * 256 + B;
  sel.mx19cxt = wrtcxt;
  sel.recent2 = recent[2];
  sel.line_break = lineBreak;
  sel.longest_match = longest;
}

void ModelLayer::Impl::resolveMatches() {
  const bool specMatch = (flags & kSpecMatch) != 0;
  for (int m = 0; m < kNumMatch; m++) {
    MatchModel& M = mm[m];
    if (M.len < 8) {
      const uint64_t e = M.table[M.slot];
      const uint32_t p1 = uint32_t(e);
      if (specMatch) {
        // spec: trust the lookup, keep the length, an unwritten entry points at byte 0
        M.cand = p1 ? p1 - 1 : 0;
        M.pred = p1 ? int((e >> 32) & 0xFF) : hist[0];
        M.active = true;
      } else if (p1 != 0 && uint32_t(e >> 40) == M.chk && pos - (p1 - 1) < hsize - 64) {
        M.cand = p1 - 1;
        M.pred = int((e >> 32) & 0xFF);
        M.active = true;
        M.len = 0;  // decision: a fresh verified candidate starts at length 0
      } else {
        M.active = false;
        M.len = 0;
      }
    } else {
      M.cand++;
      M.pred = hist[M.cand & hmask];
      M.active = true;
    }
    prefetch(hist + ((M.cand + 1) & hmask));
  }
  for (int k = 0; k < 5; k++) {  // spec channel shadow: re-lookup after a miss, else run on
    SpecChannel& S = spc[k];
    if (S.len < 8) {
      const uint64_t e = mm[5 + k].table[mm[5 + k].slot];
      const uint32_t p1 = uint32_t(e);
      S.cand = p1 ? p1 - 1 : 0;  // an unwritten entry points at the first byte of the history
      S.pred = p1 ? int((e >> 32) & 0xFF) : hist[0];
    } else {
      S.cand++;
      S.pred = hist[S.cand & hmask];
    }
  }
  mpending = false;
}

// ------------------------------------------------------------------ public wrappers
void ModelLayer::predict(float* out28) { impl_->predict(out28); }
void ModelLayer::update(int bit) { impl_->update(bit); }
bool ModelLayer::byteDone() const { return impl_->done; }
int ModelLayer::lastByte() const { return impl_->lastc; }
int ModelLayer::bitContext() const { return int(impl_->bitctx); }
uint64_t ModelLayer::bytePosition() const { return impl_->pos; }
const Selectors& ModelLayer::selectors() const { return impl_->sel; }
const uint8_t* ModelLayer::history() const { return impl_->hist; }
uint64_t ModelLayer::historyMask() const { return impl_->hmask; }
void ModelLayer::setWrtCxt(uint32_t v) { impl_->wrtcxt = v; }

MatchChannel ModelLayer::tfMatchChannel() const {
  if (impl_->mpending) impl_->resolveMatches();
  // SPEC 7/11: the first of the five context-hash models with the greatest length; always a byte
  MatchChannel r{impl_->spc[0].pred, impl_->spc[0].len};
  for (int k = 1; k < 5; k++)
    if (impl_->spc[k].len > r.length) r = MatchChannel{impl_->spc[k].pred, impl_->spc[k].len};
  return r;
}

MatchChannel ModelLayer::matchChannel() const {
  if (impl_->mpending) impl_->resolveMatches();
  MatchChannel r{0, 0};
  int best = -1;
  for (int m = 5; m < kNumMatch; m++) {
    const auto& M = impl_->mm[m];
    if (!M.active) continue;
    if (M.len > best) {
      best = M.len;
      r.byte = M.pred;
      r.length = M.len;
    }
  }
  return r;
}

}  // namespace models
