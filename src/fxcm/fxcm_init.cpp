// fxcm_init.cpp - COLD code of the fxcm text model: allocation, construction, map and
// mixer initialisation, dictionary loading, the public wrapper's non-per-bit methods.
// Runs once per stream (or per article for zero()); build at -Os.
#include "fxcm_model.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#endif

namespace fxcm {

// fatal errors: the code only (E-code style), no message text
[[noreturn]] FXCM_NOINLINE void fatal(int code) {
  static const char msg[] = {'f', 'x', 'c', 'm', ' ', 'E', 0, 0, '\n'};
  char m[sizeof msg];
  std::memcpy(m, msg, sizeof msg);
  m[6] = (char)('0' + code % 10);
  std::fwrite(m, 1, sizeof m, stderr);
  std::abort();
}


// ---------------------------------------------------------------------------
// memory helpers: zeroed, lazily touched
// ---------------------------------------------------------------------------
void* bigAlloc(size_t bytes) {
#if defined(__unix__) || defined(__APPLE__)
  if (bytes >= (1u << 16)) {
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) fatal(1);
#ifdef MADV_HUGEPAGE
    madvise(p, bytes, MADV_HUGEPAGE);
#endif
    return p;
  }
#endif
  void* p = std::calloc(1, bytes);
  if (!p) fatal(1);
  return p;
}
void bigFree(void* p, size_t bytes) {
  if (!p) return;
#if defined(__unix__) || defined(__APPLE__)
  if (bytes >= (1u << 16)) { munmap(p, bytes); return; }
#endif
  std::free(p);
}
void bigZero(void* p, size_t bytes) { std::memset(p, 0, bytes); }

// ---------------------------------------------------------------------------
// construction
// ---------------------------------------------------------------------------
namespace {
constexpr size_t KiB = 1024, MiB = 1024 * 1024, Mn = 16 * MiB;
}
int gScaleShift = 0;  // INTEGRATOR (round 5), see fxcm_prim.h


void FxcmModel::initMaps() {
  const int ms = cfg.memShift;
  auto cm = [&](ContextMap& m, int kind, size_t nominal, int slots, int sta, int c3, int c4, bool ex) {
    // large maps follow memShift; the small ones (<= 2 MiB nominal) only small inputs
    int s = (nominal > 2 * MiB ? ms : smallShift()) + (kind == 3 ? cfg.cm3ExtraShift : 0);
    // table budget split between the map groups (knobs CM2X / CMOX)
    const int gs0 = gScaleShift;
    gScaleShift = gs0 + ((&m >= &cmC2[0] && &m <= &cmC2[20]) ? K.cm2x : K.cmox);
    if (&m == &cmC2[0] || &m == &cmC2[4] || &m == &cmC2[6] || &m == &cmC2[8] || &m == &cmC2[10] ||
        &m == &cmC2[11] || &m == &cmC2[18])
      gScaleShift += smallInput() ? 0 : K.strongX;  // not for small inputs (their memory targets)
    m.init(kind, nominal, slots, sta, c3, c4, ex, s);
    gScaleShift = gs0;
  };
  // ContextMap3 instances
  cm(cmC2[0], 3, 8 * Mn, 3, STA6, 47, 9, true);
  cm(cmC2[1], 3, 2 * Mn, 1, STA6, 36, 8, false);
  cm(cmC2[2], 3, 2 * Mn, 1, STA6, 36, 12, false);
  cm(cmC2[3], 3, 2 * Mn, 1, STA6, 36, 12, false);
  cm(cmC2[4], 3, 4 * Mn, 2, STA6, 38, 8, true);
  cm(cmC2[5], 3, 2 * Mn, 6, STA6, 33, 12, true);
  cm(cmC2[6], 3, 512 * KiB, 1, STA1, 36, 15, true);
  cm(cmC2[7], 3, 2 * Mn, 1, STA5, 37, 8, true);
  cm(cmC2[8], 3, 8 * Mn, 4, STA4, 41, 8, true);
  cm(cmC2[9], 3, 8 * Mn, 4, STA6, 38, 14, true);
  cm(cmC2[10], 3, 8 * Mn, 6, STA5, 36, 8, true);
  cm(cmC2[11], 3, 8 * Mn, 5, STA5, 36, 8, true);
  cm(cmC2[12], 3, 8 * Mn, 2, STA6, 36, 12, true);
  cm(cmC2[13], 3, 4 * Mn, 2, STA6, 36, 12, true);
  cm(cmC2[14], 3, 2 * Mn, 1, STA6, 36, 12, true);
  cm(cmC2[15], 3, 2 * MiB, 1, STA1, 36, 12, false);
  cm(cmC2[16], 3, 1 * Mn, 1, STA6, 38, 14, true);
  cm(cmC2[17], 3, 2 * Mn, 2, STA6, 38, 14, true);
  cm(cmC2[18], 3, 4 * Mn, 5, STA6, 33, 12, true);
  cm(cmC2[19], 3, 2 * Mn, 1, STA6, 38, 14, true);
  cm(cmC2[20], 3, 8 * Mn, 3, STA6, 33, 12, true);
  cm(cmC[0], 3, 128 * KiB, 7, STA2, 39, 8, true);
  cm(cmC[2], 3, 16 * KiB, 2, STA2, 34, 13, false);
  cm(cmC[3], 3, 256 * KiB, 2, STA2, 36, 12, true);
  cm(cmC[4], 3, 2 * MiB, 1, STA1, 36, 12, true);
  cm(cmC[5], 3, 2 * MiB, 1, STA1, 36, 12, true);
  cm(cmcr[0], 3, 1 * Mn, 2, STA2, 39, 8, true);
  for (int i = 1; i <= 8; i++) cm(cmcr[i], 3, 1 * Mn, 3, STA6, 39, 8, false);
  for (int i = 0; i < 4; i++) cm(cmcr2[i], 3, 1 * Mn, 3, STA6, 39, 8, false);
  cm(cmNum, 3, 1 * Mn, 3, STA6, 39, 8, false);
  cm(cmLink, 3, 256 * KiB, 2, STA6, 39, 8, false);
  cm(cmNumDate, 3, 1 * Mn, 4, STA6, 39, 8, false);
  // ContextMap4 instances
  cm(cmC4[0], 4, 256 * KiB, 2, STA6, 39, 12, false);
  cm(cmC4[1], 4, 1 * MiB, 3, STA7, 37, 10, true);
  cm(cmC4[2], 4, 1 * MiB, 4, STA2, 32, 7, true);
  cm(cmC4[3], 4, 1 * MiB, 2, STA1, 37, 13, false);
  cm(cmC4[4], 4, 128 * KiB, 6, STA7, 35, 7, true);
  cm(cmC4[6], 4, 128 * KiB, 1, STA6, 33, 12, false);
  cm(cmC4[7], 4, 64 * KiB, 4, STA2, 35, 7, true);
  cm(cmC4[8], 4, 64 * KiB, 2, STA2, 35, 7, true);
  cm(cmCR[0], 4, 2 * MiB, 1, STA7, 37, 10, true);
  cm(cmCR[1], 4, 128 * KiB, 1, STA2, 37, 10, true);
  cm(cmCR[2], 4, 4 * MiB, 1, STA6, 37, 10, false);

  // mixing order (SPEC "Layer 1")
  nmaps = 0;
  for (int i = 0; i <= 8; i++) addMap(&cmC2[i]);
  addMap(&cmC4[0]); addMap(&cmC4[1]); addMap(&cmC4[2]); addMap(&cmC4[4]);
  addMap(&cmC[0]); addMap(&cmC[2]); addMap(&cmC4[3]);
  for (int i = 9; i <= 12; i++) addMap(&cmC2[i]);
  addMap(&cmC2[13]); addMap(&cmC[3]); addMap(&cmC2[14]); addMap(&cmC2[15]);
  addMap(&cmC[4]); addMap(&cmC[5]);
  addMap(&cmC2[16]); addMap(&cmC2[17]); addMap(&cmC2[19]);
  addMap(&cmC4[6]); addMap(&cmC4[7]); addMap(&cmC4[8]);
  addMap(&cmC2[18]); addMap(&cmC2[20]);
  for (int i = 0; i < 3; i++) addMap(&cmCR[i]);
  for (int i = 0; i < 9; i++) addMap(&cmcr[i]);
  for (int i = 0; i < 4; i++) addMap(&cmcr2[i]);
  addMap(&cmNum); addMap(&cmLink); addMap(&cmNumDate);
  n3x = n3 = n4x = n4 = 0;
  for (int i = 0; i < nmaps; i++) {
    ContextMap* m = maps[i];
    m->slotLimit = (uint32_t)cfg.slotLimit;
#if FXCM_EXPERIMENTS
    m->tsRate = cfg.tsRate;
    m->slotMaps = cfg.slotMaps != 0;
    m->lean = cfg.leanBuckets != 0;
    m->lazyExpand = cfg.lazyExpand != 0;
#endif
    // maps that are always skipped (SKIPMAP) never enter the per-bit loops: their inputs keep
    // the zero they are initialised to, exactly what a skipped slot would write
    if ((K.skipMaps >> i) & 1) {  // and their tables are not kept
      m->release();  // 64 buckets (the floor): the map is set but never stepped
      m->tbl = (uint8_t*)bigAlloc(m->tblBytes = 64 * (m->kind == 3 ? 128 : 32));
      m->mask = 63;
      continue;
    }
    if (m->kind == 3) { if (m->extra) g3x[n3x++] = m; else g3[n3++] = m; }
    else { if (m->extra) g4x[n4x++] = m; else g4[n4++] = m; }
  }
}

#ifdef FXCM_KNOBS
Knobs K;
void initKnobs() {
  struct E { const char* n; int* v; };
  const E es[] = {{"SLOTLIM", &K.slotLim}, {"APMR", &K.apmBase}, {"APM0R", &K.apm0Rate}, {"PUW", &K.puW},
                  {"FINW", &K.finW}, {"L1SH", &K.l1Sh}, {"L1G", &K.l1G}, {"L2SH", &K.l2Sh}, {"L2G", &K.l2G},
                  {"L3SH", &K.l3Sh}, {"L3G", &K.l3G}, {"MXINIT", &K.mxInit}, {"SM1LIM", &K.sm1Lim},
                  {"DSMR", &K.dsmR}, {"SCMR", &K.scmR}, {"RUNK", &K.runK}, {"RUNEVEN", &K.runEven},
                  {"MATCHK", &K.matchK}, {"ST1", &K.st1}, {"ST2", &K.st2}, {"ST32", &K.st32},
                  {"CM2X", &K.cm2x}, {"CMOX", &K.cmox}, {"DSMX", &K.dsmx}, {"STATR", &K.statR},
                  {"ELIMR", &K.elimRule}, {"ELIMF", &K.elimFloor}, {"L3BPOS", &K.l3bpos}, {"APM1D", &K.apm1d},
                  {"COLSC", &K.colSc}, {"CTXALT", &K.ctxAlt},
                  {"STRONGX", &K.strongX}};
  if (const char* v = std::getenv("REFORGE_FX_SKIPMAP")) K.skipMaps = std::strtoull(v, nullptr, 0);
  char name[40];
  for (const E& e : es) {
    std::snprintf(name, sizeof name, "REFORGE_FX_%s", e.n);
    if (const char* v = std::getenv(name)) *e.v = std::atoi(v);
  }
}
#endif

FxcmModel::FxcmModel(const FxcmConfig& c) : cfg(c) {
  initKnobs();
  if (K.ctxAlt >= 3) {
    nxt1 = (uint32_t*)std::calloc(65536, sizeof(uint32_t));
    nxt2 = (uint32_t*)std::calloc(65536, sizeof(uint32_t));
  }
  initTables();
  // knob-dependent input tables
  for (int i = 0; i < 4096; i++) {
    T.st1[i] = (int16_t)clp(sc(K.st1 * (int)T.st075[i]));
    T.st2[i] = (int16_t)clp(sc(K.st2 * (i - 2048)));
  }
  if (K.slotLim != 127) cfg.slotLimit = K.slotLim;
  // knob COLSC is applied in rawToProbability (the outer predictor's column table)
  if (K.elimRule >= 0) cfg.elimRule = K.elimRule;
  if (K.elimFloor >= 0) cfg.elimFloor = K.elimFloor;
  initClassTabs();
  std::memset(mxIn, 0, sizeof(mxIn));
  std::memset(exp_, 0, sizeof(exp_));
  std::memset(mxIn2, 0, sizeof(mxIn2));
  std::memset(mxIn4, 0, sizeof(mxIn4));
  // INTEGRATOR (round 5): the scale shift applies to every table built below (scaledBytes)
  // and to the history buffer; it is reset at the end of the constructor.
  const int scaleSh = cfg.scaleShift < 0 ? 0 : (cfg.scaleShift > 8 ? 8 : cfg.scaleShift);
  gScaleShift = scaleSh;
  BUFMASK = (1u << (BUFBITS - scaleSh)) - 1;
  buf = (uint8_t*)bigAlloc(BUFMASK + 1);
  initMaps();

  // ---- input layout (export order first, internal inputs after)
  int o = 0;
  maps1.init(scaledBits(25, cfg.memShift) - 10); maps1.in = mxIn + o; o += 2;
  maps2.init(scaledBits(25, cfg.memShift) - 10); maps2.in = mxIn + o; o += 2;
  scmA[0].init(8); scmA[1].init(9); scmA[2].init(8);
  for (int i = 0; i < 3; i++) scmA[i].inExp = mxIn + o++;
  mm.init(buf, BUFMASK, cfg.memShift, smallShift());
  mm.in = mxIn + o; o += 7;
  hashedOut = mxIn + o;
  for (int i = 0; i < nmaps; i++) { maps[i]->out = mxIn + o; o += maps[i]->ninputs(); }
  smNumB.init(scaledBits(20, smallShift()) - 2); smNumC.init(11);
  const int numOff = o; o += 4;
  (void)numOff;
  rcm.init(16 * MiB, cfg.memShift); rcm.in = mxIn + o; o += 1;
  const int dsmX = cfg.dsmExtraShift >= 0 ? cfg.dsmExtraShift : (smallInput() ? 2 : 0);
  const int gsD = gScaleShift;
  gScaleShift = gsD + K.dsmx;  // knob DSMX
  dcsm.init(26, 5, cfg.memShift + dsmX); dcsm.inOut = mxIn + o++;
  dcsm2.init(25, 3, cfg.memShift + dsmX); dcsm2.inOut = mxIn + o++;
  dcsm1.init(24, 2, cfg.memShift + dsmX); dcsm1.inOut = mxIn + o++;
  // w264/w292/w320: dcsm0 2^29 -> 2^26, dcsm/dcsm2/dcsmN quartered (-784 MiB at enwik9; work/w264, w292, w320)
  dcsm0.init(26, 6, cfg.memShift + dsmX); dcsm0.inOut = mxIn + o++;
  dcsmN.init(24, 3, cfg.memShift + dsmX); dcsmN.inOut = mxIn + o++;
  gScaleShift = gsD;
  if (o != 500) fatal(2);
  // internal inputs
  dcsm.inPre = mxIn + o; o += 5;
  dcsm2.inPre = mxIn + o; o += 3;
  dcsm1.inPre = mxIn + o; o += 2;
  dcsm0.inPre = mxIn + o; o += 6;
  dcsmN.inPre = mxIn + o; o += 3;
  for (int i = 0; i < 3; i++) scmA[i].inInt = mxIn + o++;
  if (o > NIN1) fatal(2);

  // ---- mixers.  Set counts follow the spec; where a selector of the spec combines bit
  // groups that would collide in the same set space the count is multiplied by the number
  // of groups (decision; memory is touched lazily).
  struct MD { uint32_t sets; int shift, gain; };
  static const MD md[17] = {
      {32768 * 3, 75, 14}, {1536, 75, 14}, {1536, 30, 38}, {2048, 31, 34}, {1536, 53, 23},
      {8192, 79, 24},      {16384 * 3, 75, 20}, {16384 * 2, 55, 24}, {131072, 55, 24},
      {131072, 55, 24},    {65536, 55, 24}, {16384, 55, 24}, {8192, 6, 4}, {8192, 6, 4},
      {8192, 55, 24},      {4096, 55, 24}, {2048, 6, 4},
  };
  uint32_t setCap = cfg.mixerSetCap;
  if (!setCap) setCap = smallInput() ? 1024u : 16384u;  // w292/w320: Mixer1 set cap 16,384 (was 32,768)
  if (setCap == 0xFFFFFFFFu) setCap = 0;
  for (int i = 0; i < 17; i++) {
    mxA[i].init(NIN1, md[i].sets, (md[i].shift * K.l1Sh + 50) / 100, i < 2 ? 8 : 1, (md[i].gain * K.l1G + 50) / 100, mxIn);
    mxA[i].setCap(setCap);
  }
  mxA1[0].init(16, 224, K.l2Sh, 0, K.l2G, mxIn2);
  mxA1[1].init(16, 1, K.l2Sh, 0, K.l2G, mxIn2);
  mxA1[2].init(16, 2048, K.l2Sh, 1, K.l2G, mxIn2);
  mxA1[3].init(16, 128, K.l2Sh, 1, K.l2G, mxIn2);
  mxA1[4].init(16, 256, K.l2Sh, 1, K.l2G, mxIn2);
  mxA1[5].init(16, 2048, K.l2Sh, 1, K.l2G, mxIn4);
#if !FXCM_NOFINAL
  const uint32_t s2sets[4] = {K.l3bpos ? 2048u : 256u, K.l3bpos ? 2048u : 256u, 32768, 65536};
  for (int i = 0; i < 4; i++) { mxA2[i].init(NEXP, s2sets[i], K.l3Sh, 1, K.l3G, exp_); mxA2[i].setCap(setCap); }
  for (int i = 0; i < 4; i++) mmmO[i].init();
#endif
  {
    const int ms = smallShift();  // 66-byte rows ~ 2^6
    apmA0.init(scaledBits(23, ms) - 6); apmA3.init(scaledBits(24, ms) - 6); apmA1.init(scaledBits(22, ms) - 6);
    apmA4.init(scaledBits(23, ms) - 6); apmA2.init(scaledBits(22, ms) - 6); apmA5.init(scaledBits(23, ms) - 6);
  }

  // ---- parser tables
  t2 = (uint32_t*)bigAlloc(65536 * 4);
  indirect3 = (uint8_t*)bigAlloc(65536);
  wp = (uint32_t*)bigAlloc(65536 * 4);
  np = (uint32_t*)bigAlloc(65536 * 4);
  ind3Bits = scaledBits(26, cfg.memShift) - 1;
  ind3 = (uint16_t*)bigAlloc(((size_t)1 << ind3Bits) * 2);
  std::memset(t1, 0, sizeof(t1)); std::memset(t1b, 0, sizeof(t1b));
  std::memset(indirect2, 0, sizeof(indirect2));
  std::memset(last3, 0, sizeof(last3)); std::memset(wtab, 0, sizeof(wtab));
  std::memset(t, 0, sizeof(t));
  std::memset(cwbuf, 0, sizeof(cwbuf));
  brcxt.limit = 256; qocxt.limit = 256; qocxt.popMode = true; fccxt.limit = 65535; htcxt.limit = 4095;
  sencxt.init(); sencxtL.init(); sencxtT.init(); sencxtCL.init();
  wordrec.init(scaledBits(20, smallShift()) - 2); link.init(); surprise.init();
  std::memset(&num, 0, sizeof(num));
  gScaleShift = 0;
}

FxcmModel::~FxcmModel() { freeAll(); }

void FxcmModel::freeAll() {
  if (released) return;
  released = true;
  for (int i = 0; i < nmaps; i++) maps[i]->release();
  dcsm.release(); dcsm2.release(); dcsm1.release(); dcsm0.release(); dcsmN.release();
  maps1.release(); maps2.release();
  for (auto& s : scmA) s.release();
  rcm.release(); mm.release(); smNumB.release(); smNumC.release();
  std::free(nxt1); std::free(nxt2); nxt1 = nxt2 = nullptr;
  for (auto& m : mxA) m.release();
  for (auto& m : mxA1) m.release();
#if !FXCM_NOFINAL
  for (auto& m : mxA2) m.release();
#endif
  apmA0.release(); apmA1.release(); apmA2.release(); apmA3.release(); apmA4.release(); apmA5.release();
  bigFree(t2, 65536 * 4); bigFree(indirect3, 65536); bigFree(wp, 65536 * 4); bigFree(np, 65536 * 4);
  bigFree(ind3, ((size_t)1 << ind3Bits) * 2);
  bigFree(buf, BUFMASK + 1);
  sencxt.release(); sencxtL.release(); sencxtT.release(); sencxtCL.release();
  wordrec.release(); link.release();
  std::free(dictText); std::free(dictOff); std::free(dictLen);
  dictText = nullptr; dictOff = nullptr; dictLen = nullptr; dictN = 0;
}

size_t FxcmModel::memBytes() const {
  size_t s = 0;
  for (int i = 0; i < nmaps; i++) s += maps[i]->tblBytes;
  s += dcsm.bytes + dcsm2.bytes + dcsm1.bytes + dcsm0.bytes + dcsmN.bytes;
  s += maps1.bytes + maps2.bytes + rcm.bytes + mm.htBytes;
  for (auto& m : mxA) s += m.usedBytes();
  for (auto& m : mxA1) s += m.usedBytes();
#if !FXCM_NOFINAL
  for (auto& m : mxA2) s += m.usedBytes();
#endif
  s += apmA0.bytes + apmA1.bytes + apmA2.bytes + apmA3.bytes + apmA4.bytes + apmA5.bytes;
  s += ((size_t)1 << ind3Bits) * 2 + (BUFMASK + 1);
  s += (size_t)4 * 64 * sizeof(WordEntry) * 256;
  return s;
}

// ---------------------------------------------------------------------------
// dictionary (DictNachladen)
// ---------------------------------------------------------------------------
void FxcmModel::setDictionary(const char* data, size_t len) {
  std::free(dictText); std::free(dictOff); std::free(dictLen);
  dictText = (char*)std::malloc(len + 1);
  std::memcpy(dictText, data, len);
  dictOff = (uint32_t*)std::malloc(sizeof(uint32_t) * 65536);
  dictLen = (uint8_t*)std::malloc(65536);
  dictN = 0;
  size_t i = 0;
  while (i < len && dictN < 65536) {
    while (i < len && !(data[i] >= 'a' && data[i] <= 'z')) i++;
    if (i >= len) break;
    size_t s = i;
    while (i < len && data[i] >= 'a' && data[i] <= 'z') i++;
    dictOff[dictN] = (uint32_t)s;
    dictLen[dictN++] = (uint8_t)(i - s > 255 ? 255 : i - s);
  }
  auto rk = [&](const char* w) -> uint32_t {
    size_t l = std::strlen(w);
    for (uint32_t r = 0; r < dictN; r++)
      if (dictLen[r] == l && !std::memcmp(dictText + dictOff[r], w, l)) return r;
    return 0;
  };
  rk_nowiki = rk("nowiki"); rk_math = rk("math"); rk_pre = rk("pre"); rk_page = rk("page");
  rk_image = rk("image"); rk_category = rk("category"); rk_user = rk("user"); rk_wikipedia = rk("wikipedia");
  rk_external = rk("external"); rk_links = rk("links"); rk_see = rk("see"); rk_also = rk("also");
  rk_references = rk("references"); rk_bibliography = rk("bibliography"); rk_isbn = rk("isbn");
}

// ---------------------------------------------------------------------------
// public wrapper
// ---------------------------------------------------------------------------
Fxcm::Fxcm(const FxcmConfig& cfg) : m_(new FxcmModel(cfg)) {}
Fxcm::~Fxcm() { delete m_; }


const int16_t* Fxcm::rawPredictions() const { return m_->exp_; }
int Fxcm::activePredictions() const { return m_->active; }
int Fxcm::finalPrediction() const { return m_->prFinal; }
void Fxcm::setDictionary(const char* d, size_t n) { m_->setDictionary(d, n); }
bool Fxcm::loadDictionaryFile(const char* path) {
  FILE* f = std::fopen(path, "rb");
  if (!f) return false;
  size_t cap = 1 << 20, len = 0, n;
  char* s = (char*)std::malloc(cap);
  while ((n = std::fread(s + len, 1, cap - len, f)) > 0) {
    len += n;
    if (len == cap) s = (char*)std::realloc(s, cap *= 2);
  }
  std::fclose(f);
  m_->setDictionary(s, len);
  std::free(s);
  return true;
}
FxcmExternal& Fxcm::external() { return m_->ext; }
uint32_t Fxcm::wrtcxt() const { return m_->deccode; }
bool Fxcm::tail() const { return m_->tailFlag; }
int Fxcm::linkState() const { return m_->link.state; }
int Fxcm::wordRecency() const { return m_->wrBucket; }
int Fxcm::surprise3() const { return m_->ext.useExternalSurprise ? m_->ext.surprise3 : m_->surprise.value3; }
const uint8_t* Fxcm::wrt2b() { initClassTabs(); return classTabs().a2; }
const uint8_t* Fxcm::wrt3b() { initClassTabs(); return classTabs().a3; }
void Fxcm::setDecodedTextSink(void (*fn)(void*, uint8_t), void* ctx) { m_->sink = fn; m_->sinkCtx = ctx; }
void Fxcm::freeMemory() { m_->freeAll(); }
size_t Fxcm::memoryBytes() const { return m_->memBytes(); }
float rawToLogit(int raw) { initTables(); return T.rawLogit[clp(raw) + 2047]; }
float rawToProbability(int raw) {
  initTables();
  if (K.colSc != 100) raw = clp((raw * K.colSc + (raw >= 0 ? 50 : -50)) / 100);  // knob COLSC
  return squash(raw) / 4095.0f;
}


// ---------------------------------------------------------------------------
// cold methods of the building blocks
// ---------------------------------------------------------------------------
void DirectStateMap::init(int bits, int slots, int memShift) {
    bits = scaledBits(bits, memShift);
    bytes = (size_t)1 << bits;
    mask = (uint32_t)(bytes - 1);
    t = (uint8_t*)bigAlloc(bytes);
    n = slots;
    for (int i = 0; i < 8; i++) { base[i] = prev[i] = 0; raw[i] = false; sm[i].init(STAS[STA7]); mx[i].init(); }
  }

void StationaryMap::init(int bits) {
    rowMask = (1u << bits) - 1;
    bytes = (size_t)(rowMask + 1) * 255 * 4;
    t = (uint32_t*)bigAlloc(bytes);
    row = t;
  }

void SmallStationaryMap::init(int ctxBits) {
    // cells stored XOR 0x7FFF (zeroed memory = initial value)
    ctxMask = (1u << ctxBits) - 1;
    t = (uint16_t*)bigAlloc(sizeof(uint16_t) * 256 * (ctxMask + 1));
  }

void RunMap::init(size_t nbytes, int memShift) {
    nbytes = scaledBytes(nbytes, memShift);
    if (nbytes < 1024) nbytes = 1024;
    bytes = nbytes;
    gmask = (uint32_t)(bytes / 16 - 1);
    t = (uint8_t*)bigAlloc(bytes);
    cur = nullptr;
  }

void StateMap1::init(int bits) {
  mask = (1u << bits) - 1;
  bytes = sizeof(uint32_t) * (mask + 1);
  t = (uint32_t*)bigAlloc(bytes);
}
void StateMap1::release() { bigFree(t, bytes); t = nullptr; }

void Mixer1::init(int ninputs, uint32_t sets, int sh, int el, int gain, const int16_t* inputs) {
  n = (ninputs + 15) & ~15;
  nsets = sets;
  shift1 = sh; elim = el; uperr = gain; x = inputs;
  rowIdxBytes = sizeof(uint32_t) * sets;
  rowIdx = (uint32_t*)bigAlloc(rowIdxBytes);
}
void Mixer1::release() {
  for (uint32_t i = 0; i < nchunks; i++) std::free(chunks[i]);
  std::free(chunks);
  chunks = nullptr; nchunks = capChunks = rows = 0;
  bigFree(rowIdx, rowIdxBytes); rowIdx = nullptr;
}
void Mixer1::setCap(uint32_t cap) {
  if (!cap || cap >= nsets) return;
  int b = 0;
  while ((2u << b) <= cap) b++;
  foldBits = b;
}

// nominalBytes as in the spec table; real memory = 2x (CM3) or 1/2 (CM4)
void ContextMap::init(int kind_, size_t nominalBytes, int nslots_, int staIdx, int cms3, int cms4, bool extra_,
                      int memShift) {
  kind = kind_;
  nslots = nslots_;
  extra = extra_;
  sta = &STAS[staIdx];
  buildSt32(*sta, (cms3 * K.st32 + 50) / 100, (cms4 * K.st32 + 50) / 100, st32);
#if FXCM_EXPERIMENTS
  for (int i = 0; i < 256; i++) ts[i] = (uint32_t)sta->pre[i] << 20;
#endif
  for (int k = 0; k < 8; k++)
    for (int i = 0; i < 256; i++) sts[k][i] = (uint32_t)sta->pre[i] << 20;
  const size_t bucketBytes = kind == 3 ? 128 : 32;
  // real size (2x nominal for ContextMap3, 1/2 for ContextMap4) under the size rule
  size_t nb = scaledBytes(nominalBytes / 64 * bucketBytes, memShift) / bucketBytes;
  if (nb < 64) nb = 64;
  size_t p2 = 1;  // power of two
  while (p2 * 2 <= nb) p2 *= 2;
  nb = p2;
  mask = (uint32_t)(nb - 1);
  tblBytes = nb * bucketBytes;
  tbl = (uint8_t*)bigAlloc(tblBytes);
  std::memset(slot, 0, sizeof(slot));
  for (auto& s : slot) {  // no context before the first byte
    s.skip = s.nskip = 1;
    s.s0 = kZeroRec;
    s.base = s.cp = s.dummy;
    s.runp = s.dummy + 4;
  }
  nin = kind == 3 ? (extra ? 4 : 3) : (extra ? 3 : 2);
}
void ContextMap::release() { if (tbl) bigFree(tbl, tblBytes); tbl = nullptr; }
void ContextMap::zero() {
  bigZero(tbl, tblBytes);
  for (int i = 0; i < nslots; i++) {
    CMSlot& q = slot[i];
    std::memset(q.dummy, 0, 8);
    q.base = q.cp = q.dummy;
    q.s0 = kZeroRec;
    q.runp = q.dummy + 4;
    q.runB = 0;
    q.runV = 0;
    q.sUsed = 0;
  }
  nact = 0;
}

void MatchModel::init(const uint8_t* buffer, uint32_t bmask, int memShift, int smallShift) {
    buf = buffer;
    bufMask = bmask;
    int bits = scaledBits(26, memShift) - 4;  // 16-byte buckets
    hmask = (1u << bits) - 1;
    htBytes = (size_t)(hmask + 1) * 16;
    ht = (uint32_t*)bigAlloc(htBytes);
    sm[0].init(9);
    sm[1].init(scaledBits(21, smallShift) - 2);
    sm[2].init(scaledBits(18, smallShift) - 2);
    nc = 0;
  }
void MatchModel::release() {
    if (ht) bigFree(ht, htBytes);
    ht = nullptr;
    for (auto& s : sm) s.release();
  }

ClassTabs gClassTabs;
void initClassTabs() {
  static bool done = false;
  if (done) return;
  done = true;
  ClassTabs& t = gClassTabs;
  uint8_t* a2 = t.a2;
  uint8_t* a3 = t.a3;
  uint8_t* a4 = t.a4;

    static const uint8_t b2_0[16] = {2, 3, 1, 3, 3, 0, 1, 2, 3, 3, 0, 0, 1, 3, 3, 3};
    static const uint8_t b3_0[16] = {0, 0, 2, 0, 5, 6, 0, 6, 0, 2, 0, 4, 3, 0, 0, 0};
    static const uint8_t b4_0[16] = {6, 0, 12, 15, 12, 15, 14, 14, 5, 3, 14, 0, 15, 13, 8, 13};
    static const uint8_t b2_32[16] = {3, 2, 0, 2, 1, 3, 2, 1, 3, 3, 3, 3, 2, 3, 0, 2};
    static const uint8_t b3_32[16] = {2, 4, 1, 4, 4, 7, 4, 7, 3, 7, 2, 2, 3, 5, 3, 1};
    static const uint8_t b4_32[16] = {13, 5, 15, 11, 10, 12, 6, 12, 0, 11, 14, 1, 1, 10, 9, 8};
    static const uint8_t b2_58[6] = {3, 2, 2, 3, 2, 2};
    static const uint8_t b3_58[6] = {0, 5, 3, 3, 5, 5};
    static const uint8_t b4_58[6] = {9, 11, 6, 1, 0, 4};
    static const uint8_t b2_64[32] = {2, 2, 0, 0, 2, 3, 1, 2, 1, 2, 2, 2, 2, 2, 0, 0,
                                      2, 2, 2, 2, 2, 2, 2, 2, 3, 0, 2, 3, 2, 0, 2, 3};
    static const uint8_t b3_64[32] = {0, 5, 5, 7, 5, 0, 1, 5, 4, 5, 0, 0, 6, 0, 7, 1,
                                      3, 3, 7, 4, 5, 5, 7, 0, 2, 2, 5, 4, 4, 7, 4, 6};
    static const uint8_t b4_64[32] = {9, 10, 10, 4, 5, 1, 4, 2, 11, 8, 4, 1, 0, 10, 10, 5,
                                      4, 7, 15, 4, 5, 13, 0, 1, 4, 12, 0, 1, 3, 3, 3, 11};
    static const uint8_t b4_123[5] = {3, 8, 0, 11, 7};
    for (int i = 0; i < 256; i++) {
      int v2, v3, v4;
      if (i < 16) { v2 = b2_0[i]; v3 = b3_0[i]; v4 = b4_0[i]; }
      else if (i < 32) { v2 = i == 27 ? 0 : 3; v3 = 0; v4 = 0; }
      else if (i < 48) { v2 = b2_32[i - 32]; v3 = b3_32[i - 32]; v4 = b4_32[i - 32]; }
      else if (i < 58) { v2 = 1; v3 = 1; v4 = 7; }
      else if (i < 64) { v2 = b2_58[i - 58]; v3 = b3_58[i - 58]; v4 = b4_58[i - 58]; }
      else if (i < 96) { v2 = b2_64[i - 64]; v3 = b3_64[i - 64]; v4 = b4_64[i - 64]; }
      else if (i < 123) { v2 = 1; v3 = 5; v4 = 2; }
      else if (i < 128) { v2 = 1; v3 = 5; v4 = b4_123[i - 123]; }
      else if (i < 208) { v2 = 1; v3 = 6; v4 = 2; }
      else { v2 = 0; v3 = 7; v4 = 2; }
      a2[i] = (uint8_t)v2; a3[i] = (uint8_t)v3; a4[i] = (uint8_t)v4;
    }
}

void WordRecency::init(int b) { bits = b; t = (uint32_t*)bigAlloc((size_t)4 << bits); }
void WordRecency::release() { bigFree(t, (size_t)4 << bits); t = nullptr; }
void LinkTracker::init() {
  epochT = (uint16_t*)std::calloc(65536, 2);
  flag = (uint8_t*)std::calloc(65536, 1);
}
void LinkTracker::release() { std::free(epochT); std::free(flag); epochT = nullptr; flag = nullptr; }
void Surprise::init() {
    std::memset(ring, 0, sizeof(ring));
    for (int i = 0; i < 32; i++) {
      double v = 16.0 * std::log2(1.0 + i / 32.0);
      lg[i] = (uint8_t)(v + 0.5);
    }
}

}  // namespace fxcm
