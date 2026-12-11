// fxcm.cpp - the fxcm text model (SPEC chapter 8): per-bit update and prediction, mixer
// network and SSE chain.  HOT translation unit (build at -O3).  Construction and other
// cold code: fxcm_init.cpp; per-byte parser and contexts: fxcm_parse.cpp.
// Layer-1 mixer selectors MX1/MX2/MX5/MX6 (F5) follow cmix-neif-2.0/src/models/fxcmv1.cpp (lines 5819-5895; GPL-3.0).
#include "fxcm_model.h"

namespace fxcm {

namespace {
// all maps of one class / input count in one out-of-line loop (one instance per group)
template <int K>
FXCM_NOINLINE void stepGroup(ContextMap* const* g, int n, int y, bool adv, int bpos, int c0, int c1) {
  for (int i = 0; i < n; i++) g[i]->step<K>(y, adv, bpos, c0, c1);
}
}  // namespace

// ---------------------------------------------------------------------------
// per-bit update
// ---------------------------------------------------------------------------
void FxcmModel::update(int bit) {
  y = bit;
  const int bposOld = bpos;
  // Order (bit-identical to training first): model updates that must see the old byte
  // state, then the byte-level parse and context hashing (which issue the prefetches of
  // the bit-0 buckets) or the prefetch of the one bucket the next lookup needs, then the
  // mixer / APM training, which hides that memory latency, then the byte-level
  // adaptation of dead zones and rates (it followed the training before as well).
  if (havePred) {
#ifndef FXCM_EXP_NODSM
    FXCM_NOUNROLL for (int i = 0; i < 5; i++) dsms[i]->update(y);
#endif
    maps1.update(y); maps2.update(y);
    for (auto& s : scmA) s.update(y, K.scmR + sscmrate);
    mm.updateBit(y, bposOld);
    smNumB.update(y, K.sm1Lim); smNumC.update(y, K.sm1Lim);
    cmAdv = true;
    // failure history
    if (mixerRan) {
      if (fails & 0x80) failcount--;
      fails = (fails * 2) & 0xffffffffu;
      failz = (failz * 2) & 0xffffffffu;
      int pw = y ? 4095 - prFinal : prFinal;  // probability given to the wrong value
      static const int e_l[8] = {1830, 1997, 1973, 1851, 1897, 1690, 1998, 1842};
      if (pw >= e_l[(bposOld + 1) & 7]) { fails++; failcount++; }
      if (pw >= 848) failz++;
      if (!ext.useExternalSurprise) surprise.observe(prFinal * 16, y, bposOld == 7);
    }
  }
#if !FXCM_NOFINAL
  mstate = STAS[STA2].next(mstate, y);
#endif

  c0 = 2 * c0 + y;
  bpos = (bpos + 1) & 7;
  const bool byteDone = c0 >= 256;
  if (byteDone) {
    c4 = (c4 << 8) | (c0 & 255);
    c0 = 1;
    blpos++;
    buf[pos & BUFMASK] = (uint8_t)(c4 & 255);
    pos++;
    parseByte();
    setContexts();
  } else if (bpos == 2 || bpos == 5) {
    for (int i = 0; i < nmaps; i++) maps[i]->prefetchLookup(c0);
  }

  if (havePred && mixerRan) {
    // train the mixer network and the SSE chain
    {
      // layer 1: fused training of the mixers outside their dead zone, over nonzero blocks
      int16_t* ws[4];
      int er[4];
      int nr = 0;
      for (auto& m : mxA) {
        if (!m.armed) continue;
        m.armed = false;
        const int err = m.error(y);
        if (err <= m.elim && err >= -m.elim) continue;
        ws[nr] = m.wsel;
        er[nr++] = err;
        if (nr == 4) { train16x4b(mxIn, ws, er, 4, blk1, nblk1); nr = 0; }
      }
      if (nr) train16x4b(mxIn, ws, er, nr, blk1, nblk1);
    }
    for (auto& m : mxA1) m.update(y);
#if !FXCM_NOFINAL
    {
      int16_t* ws[4];
      int er[4];
      int nr = 0;
      for (auto& m : mxA2) {
        if (!m.armed) continue;
        m.armed = false;
        const int err = m.error(y);
        if (err <= m.elim && err >= -m.elim) continue;
        ws[nr] = m.wsel;
        er[nr++] = err;
      }
      if (nr) train16x4b(exp_, ws, er, nr, blk2, nblk2);
    }
    for (auto& m : mmmO) m.update(y);
#endif
    apmA0.update(y, K.apm0Rate);
    apmA3.update(y, apmRate);
    apmA1.update(y, apmRate + K.apm1d);
    apmA4.update(y, apmRate);
    apmA2.update(y, apmRate);
    apmA5.update(y, apmRate);
  }

  if (byteDone) {
    if (mixerRan) {
      // dead-zone adaptation of the first layer
      for (int i = 0; i < 17; i++) {
        Mixer1& m = mxA[i];
        if ((fails & 0xff) == 0) {
          // elimRule 0 = spec text max(1024, elim+1); 1 = min(1024, elim+1)
          m.elim = cfg.elimRule == 0 ? (m.elim + 1 > 1024 ? m.elim + 1 : 1024) : (m.elim + 1 < 1024 ? m.elim + 1 : 1024);
        } else {
          int e = m.elim - 1;
          if (e > 16) e = 16;
          if (e < cfg.elimFloor) e = cfg.elimFloor;
          m.elim = e;
        }
      }
    }
    sscmrate = blpos > cfg.rateStep1 ? 1 : 0;
    apmRate = K.apmBase + (blpos > cfg.rateStep1 ? 1 : 0) + (blpos > cfg.rateStep2 ? 1 : 0);
  }
}

// ---------------------------------------------------------------------------
// per-bit prediction
// ---------------------------------------------------------------------------
int FxcmModel::predict(bool skipMixer) {
  if (first) {
    first = false;
    havePred = false;
    mixerRan = false;
    active = 0;
    prFinal = 2048;
    return prFinal;
  }
  havePred = true;
  const int c1 = c4 & 255, c2 = (c4 >> 8) & 255;
  // ---- models
#ifndef FXCM_EXP_NODSM
  FXCM_NOUNROLL for (int i = 0; i < 5; i++) dsms[i]->predict(c0);
#endif
  maps1.predict(c0); maps2.predict(c0);
  for (auto& s : scmA) s.predict(c0);
  mm.predict(bpos, c0, c1);
  if (skipMixer) {
    // Models-only path (w402): keep all ContextMap / num / RunMap learning 100% intact,
    // skip mxA/mxA1/APM on bits where Predictor fast-skips and never reads fxcm outputs.
    {
      const bool adv = cmAdv;
      cmAdv = false;
      stepGroup<3>(g3x, n3x, y, adv, bpos, c0, c1);
      stepGroup<3>(g3, n3, y, adv, bpos, c0, c1);
      stepGroup<4>(g4x, n4x, y, adv, bpos, c0, c1);
      stepGroup<4>(g4, n4, y, adv, bpos, c0, c1);
      if (bpos == 0)
        for (int i = 0; i < nmaps; i++) maps[i]->flushExpand();
    }
    {
      int16_t* o = hashedOut + 476;
      if (num.kind) {
        int p = smNumB.p((uint32_t)((((num.kind - 1) & 3) * 256 + (num.expCh & 255)) * 256 + c0));
        o[0] = (int16_t)(stretch(p) >> 2); o[1] = (int16_t)((p - 2048) >> 3);
      } else { o[0] = o[1] = 0; smNumB.armed = false; }
      if (num.cls) {
        int p = smNumC.p((uint32_t)(((num.cls - 1) & 7) * 256 + c0));
        o[2] = (int16_t)(stretch(p) >> 2); o[3] = (int16_t)((p - 2048) >> 3);
      } else { o[2] = o[3] = 0; smNumC.armed = false; }
    }
    rcm.predict(bpos, c0);
    mixerRan = false;
    active = 0;
    prFinal = 2048;
    return prFinal;
  }
  mixerRan = true;
  // ---- layer-1 selectors that do not depend on this bit's map counts; prefetch the rows
  // (and the byte-level rows of the last stage) before the hashed maps run
  const auto& CL = classTabs();
  const int c0b = (c0 << (8 - bpos)) & 255;
  const int cls2 = CL.a2[c0b], cls3 = CL.a3[c0b];
  const int matchF = mm.isMatch > 0 ? 1 : 0;
  const int para = isParagraph ? 1 : 0;
  const int grp = bpos == 0 ? 0 : (bpos < 4 ? 1 : 2);
  uint32_t sel[17];
  if (bpos == 0) sel[0] = (uint32_t)(((s2R & 0xfff) << 3) | (s3 & 7));
  else if (bpos < 4) sel[0] = (uint32_t)(((s2 & 0xfff) << 3) | BF) + 32768;
  else sel[0] = (uint32_t)(((((s2 & 0x3ff) << 2) | cls2) << 3) | BF) + 65536;
  if (bpos == 0) sel[1] = (uint32_t)((((words >> 2) & 3) << 6) | ((s3R & 7) << 3) | BF);
  else {
    int b2 = (bpos == 1) ? ((c0b >> 7) | (CL.a2[c2] == 1 ? 2 : 0)) : (bpos < 4 ? (c0b >> 6) & 3 : cls2);
    sel[1] = (uint32_t)((bpos < 5 ? bpos : 5) * 256 + (((s3R & 7) << 5) | (FC << 2) | b2));
  }
  {
    int wn = (words | numbers) & 255;
    int keep = 0xff >> bpos;
    sel[3] = (uint32_t)(bpos * 256 + ((wn & keep) | (c0b & ~keep & 255)));
  }
  {
    uint32_t r = (uint32_t)((s3R >> 3) & 0x1ff), f;
    if (bpos == 0) f = (uint32_t)((FC << 2) | (s2 & 3));
    else if (bpos < 4) f = (uint32_t)((((words >> 1) & 7) << 2) | (s2 & 3));
    else f = (uint32_t)(((s2 & 3) << 2) | cls2);
    sel[6] = ((r << 5) | f) + 16384u * grp;
  }
  if (bpos < 3)
    sel[7] = (uint32_t)((((((s3 & 0x3f) << 3 | BF) << 3 | (words & 7)) << 1 | para) << 1) | matchF);
  else
    sel[7] = (uint32_t)(((((((s3 & 7) << 3 | cls3) << 3 | BF) << 3 | (words & 7)) << 1 | para) << 1 | matchF)) + 16384;
  sel[8] = deccode & 0x1ffff;
  sel[9] = (uint32_t)((((s3R & 0x1ff) << 3 | FC) << 1 | para) << 4 | (lastWT & 15));
  sel[10] = c4 & 0xffff;
  sel[11] = (uint32_t)(((s3 & 0x3f) << 8) | c0);
  sel[12] = (uint32_t)((getWT3(lastTypedType) << 8) | (s2R & 0xff));
// SPEC 8 shares these mixer weights across bit positions.
#ifdef FXCM_SELECTOR_BY_BIT
  sel[13] = (uint32_t)(((s3R & 0x1ff) << 3) | bpos);
  sel[14] = (uint32_t)((((BF << 3 | FC) << 3 | cls3) << 3) | bpos);
#else
  sel[13] = (uint32_t)(s3R & 0x1ff);
  sel[14] = (uint32_t)((BF << 3 | FC) << 3 | cls3);
#endif
  sel[15] = (uint32_t)((((words | numbers) & 0xff) << 4) | (s2R & 15));
#ifdef FXCM_SELECTOR_BY_BIT
  sel[16] = (uint32_t)(((PState & 15) << 7 | (s2 & 15) << 3) | bpos);
#else
  sel[16] = (uint32_t)((PState & 15) << 4 | (s2 & 15));
#endif
  // w337: select these rows now (their selectors do not depend on this bit's map counts) and
  // prefetch a row only when it changed since the last bit: most change only at a byte start,
  // and an unchanged row is still in cache (was: a prefetch of all fourteen rows every bit,
  // and a second fold + rowIdx lookup in select() after the hashed maps)
  for (int i = 0; i < 17; i++)
    if (i != 2 && i != 4 && i != 5) {
      const int16_t* prev = mxA[i].wsel;
      mxA[i].select(sel[i]);
      if (mxA[i].wsel != prev) mxA[i].prefetchWsel();
    }
#if !FXCM_NOFINAL
  const uint32_t l3b = K.l3bpos ? 8u : 1u, l3o = K.l3bpos ? (uint32_t)bpos : 0u;
  const uint32_t sel2[4] = {(uint32_t)c1 * l3b + l3o, (uint32_t)c2 * l3b + l3o, (uint32_t)(s5 & 0x7fff), (uint32_t)(s2 & 0xffff)};
  if (bpos == 0 || K.l3bpos) for (int i = 0; i < 4; i++) mxA2[i].prefetchSel(sel2[i]);
#endif

  // ---- SSE contexts (independent of the probabilities): prefetch their rows now
  const int ext9 = ((ext.useExternalSurprise ? ext.surprise3 : surprise.value3) & 7) << 6 |
                   (link.state & 3) << 4 | (wrBucket & 7) << 1 | (tailFlag ? 1 : 0);
  const bool missed = (fails & 0xff) != 0;
  int pzv;
  {
    static const int tb[8] = {0, 2, 1, 3, 1, 3, 2, 4};
    int z = failcount + tb[fails & 7] + ((fails >> 3) & 1);
    z >>= 1;
    pzv = z < 9 ? z : 9;
  }
  const uint32_t x5b = (x5 & 0xffffff) | ((x5 >> 31) << 24);
  const uint32_t cxA0 = (uint32_t)(c0 | ext9 << 8);
  const uint32_t cxA3 = (uint32_t)(2 * c0) ^ hash3(x5b, 0);
  const uint32_t cxA1 = (uint32_t)(8 * c0) ^ hash3(29, failz & 0x7ff);
  const uint32_t cxA4 = hash3((uint32_t)c0, missed ? (uint32_t)(s2 & 0x3fff) : (uint32_t)(s2R & 0x3fff) | 0x10000u,
                              (uint32_t)(s3R & 0x1ff));
  const uint32_t cxA2 = (uint32_t)(32 * c0) ^ hash3(19, x5b);
  const uint32_t cxA5 = (uint32_t)(4 * c0) ^ hash3((uint32_t)pzv, x5 & 0xffff);
  apmA0.prefetch(cxA0); apmA3.prefetch(cxA3); apmA1.prefetch(cxA1);
  apmA4.prefetch(cxA4); apmA2.prefetch(cxA2); apmA5.prefetch(cxA5);

  // ---- hashed maps (grouped by class and input count; outputs go to fixed places)
  {
    const bool adv = cmAdv;
    cmAdv = false;
    stepGroup<3>(g3x, n3x, y, adv, bpos, c0, c1);
    stepGroup<3>(g3, n3, y, adv, bpos, c0, c1);
    stepGroup<4>(g4x, n4x, y, adv, bpos, c0, c1);
    stepGroup<4>(g4, n4, y, adv, bpos, c0, c1);
    if (bpos == 0)
      for (int i = 0; i < nmaps; i++) maps[i]->flushExpand();
  }
  // ordX / ordW
  {
    int a = cmC2[0].slot[0].skip ? 2 : (cmC2[0].lastCount == 3 ? 2 : cmC2[0].lastCount);
    ordX = a + cmC2[1].lastCount + cmC2[2].lastCount + cmC2[3].lastCount;
    if (ordX > 5) ordX = 5;
    int w = cmC2[4].lastCount + cmC2[5].lastCount;
    if (w > 3) w = 3;
    ordW = w + cmC2[13].lastCount + cmC2[14].lastCount;
    if (ordW > 6) ordW = 6;
  }
  // number-rule maps
  {
    int16_t* o = hashedOut + 476;
    if (num.kind) {
      int p = smNumB.p((uint32_t)((((num.kind - 1) & 3) * 256 + (num.expCh & 255)) * 256 + c0));
      o[0] = (int16_t)(stretch(p) >> 2); o[1] = (int16_t)((p - 2048) >> 3);
    } else { o[0] = o[1] = 0; smNumB.armed = false; }
    if (num.cls) {
      int p = smNumC.p((uint32_t)(((num.cls - 1) & 7) * 256 + c0));
      o[2] = (int16_t)(stretch(p) >> 2); o[3] = (int16_t)((p - 2048) >> 3);
    } else { o[2] = o[3] = 0; smNumC.armed = false; }
  }
  rcm.predict(bpos, c0);

  // ---- selectors depending on the order counters
  sel[2] = (uint32_t)((((words >> 2) & 15) * 6 + ordX) * 16 + (s2 & 15));
  {
    int adj = ordX - 1; if (adj < 0) adj = 0; adj += matchF; if (adj > 5) adj = 5;
    int f;
    switch (bpos) {
      case 0: f = (int)(s2 & 15); break;
      case 1: f = (int)(s3 & 7) | ((c0b >> 4) & 8); break;
      case 2: f = (int)(s2 & 3) | ((c0b >> 4) & 12); break;
      case 3: f = (words & 1) | ((c0b >> 4) & 14); break;
      default: f = c0b >> 4; break;
    }
    sel[4] = (uint32_t)(bpos * 192 + para * 96 + adj * 16 + f);
  }
  sel[5] = (uint32_t)(((ordW * 16 + ((s2 >> 4) & 15)) * 8 + ((s3 >> 3) & 7)) * 8 + FC);
  mxA[2].select(sel[2]);  // (w337: the other fourteen were selected before the hashed maps)
  mxA[4].select(sel[4]);
  mxA[5].select(sel[5]);

  // ---- layer 1
  int32_t dps16;
  {
    nblk1 = nonzeroBlocks(mxIn, NIN1, blk1);
    int32_t dps[20];
    const int16_t* ws[20];
    for (int i = 0; i < 17; i++) ws[i] = mxA[i].wsel;
    for (int i = 17; i < 20; i++) ws[i] = mxA[16].wsel;
    for (int g = 0; g < 20; g += 4) dot16x4b(mxIn, ws + g, blk1, nblk1, dps + g);
    for (int i = 0; i < 16; i++) mxIn2[i] = (int16_t)mxA[i].finish(dps[i]);
    dps16 = dps[16];
  }
  const int out16 = mxA[16].finish(dps16);
  // ---- layer 2
  mxA1[0].select((uint32_t)(ordX * 32 + (BF ? 16 : 0) + (int)(s2 & 3) * 4 + (words & 1)));
  mxA1[1].select(0);
#ifdef FXCM_SELECTOR_BY_BIT
  mxA1[2].select((uint32_t)((s2 & 0x3f) * 8 + bpos));
  mxA1[3].select((uint32_t)((((s2 & 3) << 2) | cls2) * 8 + bpos));
  mxA1[4].select((uint32_t)((ordX * 4 + cls2) * 8 + bpos));
#else
  mxA1[2].select((uint32_t)(s2 & 0x3f));
  mxA1[3].select((uint32_t)(((s2 & 3) << 2) | cls2));
  mxA1[4].select((uint32_t)(ordX * 4 + cls2));
#endif
  mxIn4[0] = (int16_t)out16;
  for (int i = 0; i < 5; i++) mxIn4[1 + i] = (int16_t)mxA1[i].p1();
  // ---- layer 3
#ifdef FXCM_SELECTOR_BY_BIT
  mxA1[5].select((uint32_t)(wrBucket * 8 + bpos));
#else
  mxA1[5].select((uint32_t)wrBucket);
#endif
  mxA1[5].p1();
  prMix = mxA1[5].prSq;
  pr = prMix;

  // ---- SSE chain
  int pu = apmA0.pp(pr, cxA0);
  pu = (pu * K.puW + (8 - K.puW) * pr) >> 3;
  pu = apmA3.pp(pu, cxA3);
  const int apm3o = pu;
  int pv = apmA1.pp(pr, cxA1);
  const int apm1o = pv;
  pv = apmA4.pp(pv, cxA4);
  const int apm4o = pv;
  const int pt = apmA2.pp(pr, cxA2);
  const int pz = apmA5.pp(pu, cxA5);
  int papm = missed ? (6 * pt + pu + 11 * pv + 14 * pz + 31) >> 5 : (4 * pt + 7 * pu + 12 * pv + 9 * pz + 31) >> 5;
  papm = papm < 1 ? 1 : (papm > 4095 ? 4095 : papm);

  // ---- exports
  std::memcpy(exp_, mxIn, 500 * sizeof(int16_t));
  for (int i = 0; i < 16; i++) exp_[500 + i] = mxIn2[i];
  exp_[516] = (int16_t)out16;
  for (int i = 0; i < 5; i++) exp_[517 + i] = mxIn4[1 + i];
  exp_[522] = (int16_t)stretch(prMix);
  exp_[523] = (int16_t)stretch(apm3o);
  exp_[524] = (int16_t)stretch(apm1o);
  exp_[525] = (int16_t)stretch(apm4o);
  exp_[526] = (int16_t)stretch(pt);
  exp_[527] = (int16_t)stretch(pz);
  exp_[528] = (int16_t)stretch(papm);
  active = 529;

  // ---- last stage over the exported array
#if FXCM_NOFINAL
  prFinal = papm;
  return prFinal;
#else
  for (int i = 0; i < 4; i++) mxA2[i].select(sel2[i]);
  int chain = 0;
  {
    int32_t dps[4];
    const int16_t* ws[4] = {mxA2[0].wsel, mxA2[1].wsel, mxA2[2].wsel, mxA2[3].wsel};
#ifdef FXCM_EXP_NOFINAL
    nblk2 = 0; dps[0] = dps[1] = dps[2] = dps[3] = 0; (void)ws;
#else
    nblk2 = nonzeroBlocks(exp_, NEXP, blk2);
    dot16x4b(exp_, ws, blk2, nblk2, dps);
#endif
    for (int i = 0; i < 4; i++) {
      int v = mxA2[i].finish(dps[i]);
      chain = clp(mmmO[i].p(chain, v, mstate));
    }
  }
  int fin = (squash(chain) * K.finW + (8 - K.finW) * papm) >> 3;
  prFinal = fin < 1 ? 1 : (fin > 4095 ? 4095 : fin);
  return prFinal;
#endif
}

// ---------------------------------------------------------------------------
// public wrapper (per bit)
// ---------------------------------------------------------------------------
int Fxcm::predictSkipMixer() { return m_->predict(true); }
int Fxcm::predict(float* out) {
  int p = m_->predict();
  if (out) {
    const int n = m_->active;
    const int16_t* r = m_->exp_;
    int i = 0;
    if (m_->cfg.linearLogit) {
      // raw / 256 is the natural logit of fxcm's own squash, vectorised (see FxcmConfig)
#if FXCM_NEON
      const float32x4_t k = vdupq_n_f32(1.0f / 256.0f);
      for (; i + 8 <= n; i += 8) {
        int16x8_t v = vld1q_s16(r + i);
        vst1q_f32(out + i, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))), k));
        vst1q_f32(out + i + 4, vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(v)), k));
      }
#elif FXCM_AVX2
      const __m256 k = _mm256_set1_ps(1.0f / 256.0f);
      for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i*)(r + i)))), k));
#endif
      for (; i < n; i++) out[i] = r[i] * (1.0f / 256.0f);
    } else {
      for (; i < n; i++) out[i] = T.rawLogit[r[i] + 2047];
    }
    for (i = n; i < kOutputs; i++) out[i] = 0.0f;
    out[529] = 0.0f;
    out[530] = T.prLogit[p];
  }
  return p;
}
void Fxcm::update(int bit) { m_->update(bit); }

}  // namespace fxcm

// Source portions adapted from cmix-neif-2.0/src/models/fxcmv1.cpp.
// Original fxcm/fxcm_v26 portions Copyright (C) 2024-2025 Kaido Orav.
// cmix-lex integration changes Copyright (C) 2026 Ibrahim Marcouch.

/*
    Copyright (C) 2024-2025 Kaido Orav

    LICENSE

    This program is free software; you can redistribute it and/or
    modify it under the terms of the GNU General Public License as
    published by the Free Software Foundation; either version 2 of
    the License, or (at your option) any later version.

    This program is distributed in the hope that it will be useful, but
    WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
    General Public License for more details at
    Visit <http://www.gnu.org/copyleft/gpl.html>.
*/

