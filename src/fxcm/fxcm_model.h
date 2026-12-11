// fxcm_model.h - internal model state of the fxcm text model (SPEC ch. 8).
#pragma once
#include "fxcm.h"
#include "fxcm_prim.h"
#include "fxcm_cm.h"
#include "fxcm_text.h"
#include "fxcm_match.h"

namespace fxcm {

// stream byte values of the permuted alphabet (SPEC ch. 4 "The byte permutation")
enum : uint8_t {
  kColon = 0x4A, kSemi = 0x4B, kLt = 0x4C, kEq = 0x4D, kGt = 0x4E, kQm = 0x4F,
  kLBrace = 0x50, kBar = 0x51, kRBrace = 0x52, kTilde = 0x53, kBacktick = 0x58,
  kEscape = 12, kCapital = 64, kUpper = 7, kEndUpper = 6,
  kFcHttp = 31, kFcHtml = 30, kFcText = 96,
};

// character class tables wrt_2b, wrt_3b, wrt_4b (SPEC "Character class tables")
struct ClassTabs {
  uint8_t a2[256], a3[256], a4[256];
};
extern ClassTabs gClassTabs;
void initClassTabs();  // cold, idempotent (fxcm_init.cpp)
inline const ClassTabs& classTabs() { return gClassTabs; }
[[noreturn]] void fatal(int code);  // E-code style abort (fxcm_init.cpp)

// Word-recency module (SPEC ch. 7 "Word recency")
struct WordRecency {
  uint32_t* t = nullptr;
  int bucket = 0;
  int bits = 18;
  void init(int b);  // cold
  void release();
  void prefixSeen(uint32_t h, uint32_t pos) {
    if (!h) { bucket = 0; return; }
    uint32_t slot = (h * 2654435761u) >> (32 - bits);
    uint32_t v = t[slot];
    if (!v) bucket = 1;
    else {
      uint32_t d = pos + 1 - v;
      bucket = d <= 256 ? 2 : d <= 1024 ? 3 : d <= 4096 ? 4 : d <= 16384 ? 5 : d <= 262144 ? 6 : 7;
    }
    t[slot] = pos + 1;
  }
};

// Link tracker (SPEC ch. 7 "Links seen in the current article")
struct LinkTracker {
  uint16_t* epochT = nullptr;
  uint8_t* flag = nullptr;
  uint16_t epoch = 1;
  bool inLink = false, committed = false;
  uint32_t hsh = 0;
  uint32_t pref[48];
  int npref = 0;
  int state = 0;
  void init();  // cold
  void release();
  uint32_t slot(uint32_t h) const { return (h * 2654435761u) >> 16; }
  int get(uint32_t h) const { uint32_t s = slot(h); return epochT[s] == epoch ? flag[s] : 0; }
  void mark(uint32_t h, int f) {
    uint32_t s = slot(h);
    if (epochT[s] != epoch) { epochT[s] = epoch; flag[s] = 0; }
    flag[s] |= (uint8_t)f;
  }
  void enter() { inLink = true; committed = false; hsh = 0; npref = 0; state = 1; }
  void feed(int c) {
    if (!inLink || committed) return;
    hsh = hsh * 2104 + (uint32_t)c;
    if (npref < 48) pref[npref++] = hsh;
    int f = get(hsh);
    state = (f & 2) ? 3 : (f & 1) ? 2 : 1;
  }
  void commit() {
    if (!inLink || committed || !npref) { committed = true; return; }
    for (int i = 2; i < npref - 1; i++) mark(pref[i], 1);
    mark(pref[npref - 1], 3);
    committed = true;
  }
  void leave() { inLink = false; committed = false; state = 0; npref = 0; }
  void newArticle() {
    if (inLink && !committed) commit();
    epoch++;
    if (epoch == 0) { std::memset(epochT, 0, 65536 * 2); epoch = 1; }
    inLink = false; committed = false; state = 0; npref = 0;
  }
};

// Surprise tracker (SPEC ch. 7 "Surprise"), used when no external value is supplied
struct Surprise {
  int byteCost = 0;
  int ring[17];
  int rp = 0, n = 0;
  int sinceExp = 99;
  int value3 = 0;
  uint8_t lg[32];
  void init();  // cold
  // p16: 16-bit probability of a 1
  void observe(int p16, int bit, bool lastBitOfByte) {
    int n16 = bit ? p16 : 65536 - p16;
    if (n16 < 1) n16 = 1;
    if (n16 > 65535) n16 = 65535;
    int hb = 31 - __builtin_clz((unsigned)n16);
    int frac = hb >= 5 ? (n16 >> (hb - 5)) & 31 : (n16 << (5 - hb)) & 31;
    byteCost += 256 - 16 * hb - lg[frac];
    if (!lastBitOfByte) return;
    if (byteCost > 65000) byteCost = 65000;
    ring[rp] = byteCost;
    rp = (rp + 1) % 17;
    if (n < 17) n++;
    int last = byteCost;
    byteCost = 0;
    int s1 = last < 32 ? 0 : last < 96 ? 1 : last < 160 ? 2 : 3;
    int s16 = 0;
    for (int k = 2; k <= 17 && k <= n; k++) if (ring[(rp - k + 34) % 17] > 96) s16++;
    if (s16 > 2) s16 = 2;
    value3 = s1 * 2 + (s16 >= 1 ? 1 : 0);
  }
};

struct NumberTracker {
  int dp = 0;               // digits of the running number
  uint64_t val = 0;
  uint32_t lab = 0, runlab = 0;
  int gap = 0;
  int month = 0;
  int year = 0;
  uint64_t recent[8];
  int nrecent = 0;
  int rankClass = 0;
  uint64_t lineNum = 0;
  bool thousands = false;
  int isbnDigits = 0;
  int isbnSum10 = 0, isbnSum13 = 0;
  bool isbnOn = false;
  // expectations for the next byte
  int kind = 0, expCh = 0, cls = 0;
  int ordState = 0;  // ordinal suffix state
  void resetArticle() { year = 0; nrecent = 0; rankClass = 0; lineNum = 0; }
};

#ifndef FXCM_NOFINAL
#define FXCM_NOFINAL 1
#endif

class FxcmModel {
 public:
  explicit FxcmModel(const FxcmConfig& cfg);
  ~FxcmModel();
  int predict(bool skipMixer = false);
  void update(int y);
  void setDictionary(const char* data, size_t len);
  void freeAll();
  size_t memBytes() const;
  void memReport() const;

  // ---- configuration
  FxcmConfig cfg;
  FxcmExternal ext;
  void (*sink)(void*, uint8_t) = nullptr;
  void* sinkCtx = nullptr;

  // ---- exported arrays
  static constexpr int NIN1 = 528;   // first-layer inputs (522 used)
  static constexpr int NEXP = 544;   // exported array (529 used)
  alignas(64) int16_t mxIn[NIN1];
  alignas(64) int16_t exp_[NEXP];
  alignas(64) int16_t mxIn2[16];
  alignas(64) int16_t mxIn4[16];
  int active = 0;
  uint8_t blk1[NIN1 / 16];  // nonzero 16-input blocks of mxIn
  int nblk1 = 0;
#if !FXCM_NOFINAL
  uint8_t blk2[NEXP / 16];
  int nblk2 = 0;
#endif
  int prFinal = 2048;
  bool first = true, havePred = false, mixerRan = false;
  bool released = false;

  // ---- per-bit bookkeeping
  int y = 0, c0 = 1, bpos = 0;
  uint32_t c4 = 0;
  uint64_t blpos = 0;
  uint32_t fails = 0, failz = 0;
  int failcount = 0;
  int sscmrate = 0, apmRate = 6;
  int pr = 2048, prMix = 2048;  // mixer probability (pr of the spec)

  // ---- history
  uint8_t* buf = nullptr;
  static constexpr uint32_t BUFBITS = 24;
  // INTEGRATOR (round 5): a member, 2^(BUFBITS - cfg.scaleShift) - 1 (set in the constructor)
  uint32_t BUFMASK = (1u << BUFBITS) - 1;
  uint32_t pos = 0;
  FXCM_INLINE uint8_t B(uint32_t back) const { return back <= pos ? buf[(pos - back) & BUFMASK] : 0; }

  // ---- models
  ContextMap* maps[64];  // mixing order (53 maps)
  int nmaps = 0;
  ContextMap *g3x[64], *g3[64], *g4x[64], *g4[64];  // grouped by class / extra flag
  int n3x = 0, n3 = 0, n4x = 0, n4 = 0;
  void addMap(ContextMap* m) { maps[nmaps++] = m; }
  bool cmAdv = false;
  ContextMap cmC2[21], cmC[6], cmC4[9], cmCR[3], cmcr[9], cmcr2[4], cmNum, cmLink, cmNumDate;
  DirectStateMap dcsm, dcsm2, dcsm1, dcsm0, dcsmN;
  DirectStateMap* dsms[5] = {&dcsm, &dcsm2, &dcsm1, &dcsm0, &dcsmN};  // update/predict order
  StationaryMap maps1, maps2;
  SmallStationaryMap scmA[3];
  RunMap rcm;
  MatchModel mm;
  StateMap1 smNumB, smNumC;
  bool numBActive = false, numCActive = false;
  Mixer1 mxA[17];
  Mixer1 mxA1[6];
#if !FXCM_NOFINAL
  Mixer1 mxA2[4];
  Mix2 mmmO[4];
  int mstate = 0;
#endif
  APM33 apmA0, apmA1, apmA2, apmA3, apmA4, apmA5;
  int16_t* hashedOut = nullptr;
  int ordX = 0, ordW = 0;

  // ---- indirect tables
  uint32_t t1[256];
  uint32_t t1b[256];
  uint32_t* t2 = nullptr;  // 65536
  uint8_t indirect2[256];
  uint8_t* indirect3 = nullptr;  // 65536
  uint32_t* wp = nullptr;        // 65536 word-prefix positions
  uint32_t* np = nullptr;        // 65536 digit-run positions
  uint16_t* ind3 = nullptr;      // 2^25
  uint32_t ind3idx = 0;
  int ind3Bits = 25;
  uint32_t last3[8];
  uint32_t wtab[128];
  // hill climb round 2 contexts (CTXALT 3): word-level indirect, template fields, section
  uint32_t* nxt1 = nullptr;      // 65536: word that followed a word last time
  uint32_t* nxt2 = nullptr;      // 65536: word that followed a word pair last time
  uint8_t tplSt = 0;             // 0 none, 1 template name, 2 field name, 3 field value
  uint32_t tplName = 0, tplAcc = 0, tplKey = 0, tplPrevKey = 0, tplVal = 0, tplPosArg = 0;
  uint32_t secH = 0;             // hash of the current section heading
  uint32_t secTop = 0, secSub = 0;  // level-2 heading, deeper heading under it
  uint32_t lineW[2][32] = {};       // words of the current / previous line by index (CTXALT 5)
  int lineWCur = 0;
  uint8_t titleSt = 0;              // first bold phrase of the article: 0 look, 1 in, 2 done
  uint32_t titleAcc = 0, titleH = 0;
  uint32_t titleWL = 0, titleWF = 0;  // last / first word (stem hash) of the title
  int titleN0 = 0;
  uint32_t artTpl = 0;              // name of the article's first template (infobox: the kind)
  uint32_t indirectByte = 0, indirectWord = 0, indirectBrByte = 0, indirectWord0Pos = 0;
  uint32_t cxtind3 = 0;

  // ---- parser state
  uint32_t t[14];
  uint32_t x4 = 0, x5 = 0;
  uint64_t s2 = 0, s3 = 0, s4 = 0, s2R = 0, s3R = 0, s5 = 0;
  int o2b = 0, o3b = 0;  // previous byte's 2/3-bit classes (fxcmv1.cpp o2bState/o3bState)
  uint64_t mask2 = 0, mask3 = 0;
  uint8_t words = 0, spaces = 0, numbers = 0;
  uint32_t word0 = 0, word00 = 0, h = 0, linkword = 0, senword = 0, numberA = 0;
  uint64_t number0 = 0, number1 = 0;
  int numlen0 = 0, numlen1 = 0;
  bool maybeDec = false;
  uint32_t deccode = 0, lastRank = 0, lastDecodedRank = 0;
  bool wordOpen = false;
  int codeN = 0;
  uint8_t code[3];
  bool curHasCode = false;
  uint32_t curRank = 0;
  uint8_t pendBefore = 0, pendCap = 0;
  uint32_t lastWord0 = 0;
  int bytesSinceWord = 99;
  uint32_t fword = 0;
  bool firstWord = false;
  int lineWords = 0;
  uint32_t wt3cxt = 0, wt4cxtW = 0, wt3cxtW = 0, wt4prev = 0;
  uint32_t lastWT = 0, sVerb = 0, lastStem = 0, lastVerbSent = 0;
  uint32_t lastType = 0, lastTypedType = 0;
  bool lastArt = false;
  int BF = 0, FC = 0;
  int fc = 0, lfc = 0;
  int col = 0, above = 0, above1 = 0;
  uint32_t lineStart = 0, prevLineStart = 0, prevLineLen = 0;
  uint32_t lineLens[4] = {0, 0, 0, 0};
  int nlChar = 10;
  bool tableMode = false, headerMode = false, isTemp = false;
  uint32_t rowCells[64], prevRowCells[64];
  int nRow = 0, nPrevRow = 0;
  uint32_t aboveCellPos = 0, aboveCellEnd = 0;
  int aboveCell = 0;
  bool isNowiki = false, isMath = false, isPre = false;
  bool isParagraph = false, isCategory = false, tailFlag = false;
  int PState = 0;
  uint32_t PStateH = 0;
  bool skipM1 = false;
  uint32_t linkStartPos = 0, linkPipePos = 0;
  bool inLinkTrack = false;
  int utf8left = 0;
  uint32_t u8w = 0;
  int asc1 = 0, asc2 = 0;  // nearest earlier non-escape bytes
  bool esc = false;
  uint32_t u1 = 0, u2 = 0, u3 = 0;
  bool wshift = false;
  int listParagraph = 0;
  int colonRank = 0;
  uint32_t nearEmpty = 0;
  int prevLfc = 0;
  uint32_t lineFirstWord = 0;
  bool simDirty = true;
  uint32_t simNoun = 0, simVerb = 0, simX1 = 0, simCL = 0;
  uint32_t mmLastW = 0;

  BracketCtx brcxt, qocxt, fccxt, htcxt;
  WordsList worcxt, worcxt0, worcxt1, worcxt2, worcxt3;
  SentenceStore sencxt, sencxtL, sencxtT, sencxtCL;
  uint32_t simWord = 0;
  int simN = -1;
  // stemmer feed
  char stemBuf[64];
  int stemLen = 0;
  bool inBR = false, inHtmlTag = false, htmlTagSeen = false;
  int prevStreamByte = 0;
  // decoded text ring
  uint8_t cwbuf[4096];
  uint32_t cwpos = 0;
  NumberTracker num;
  WordRecency wordrec;
  LinkTracker link;
  Surprise surprise;
  int wrBucket = 0;

  // ---- dictionary
  bool dictLoaded = true;  // DictVorab: ranks decoded, empty words
  uint32_t* dictOff = nullptr;  // word offsets in dictText (rank order)
  uint8_t* dictLen = nullptr;
  char* dictText = nullptr;
  uint32_t dictN = 0;
  uint32_t rk_nowiki = 0, rk_math = 0, rk_pre = 0, rk_page = 0, rk_image = 0, rk_category = 0, rk_user = 0,
           rk_wikipedia = 0, rk_external = 0, rk_links = 0, rk_see = 0, rk_also = 0, rk_references = 0,
           rk_bibliography = 0, rk_isbn = 0;

  // ---- internals
  // Memory rules for small inputs (APMs, small tables, mixer set caps, extra direct-map
  // shrink) start at memShift 5 (streams of <= 256 KB under the integrator's rule): they
  // are free or better there, but cost 0.1-0.2% on multi-MB inputs (measured).
  static constexpr int kSmallFrom = 5;
  bool smallInput() const { return cfg.smallPolicies && cfg.memShift >= kSmallFrom; }  // INTEGRATOR (round 5)
  int smallShift() const { return smallInput() ? cfg.memShift : 0; }
  void initMaps();
  void parseByte();
  void setContexts();
  void numUpdate();
  uint32_t xw1 = 0;                 // exact hash of the last word
  void tplUpdate(int c1, int c2);
  void wordEndStream();
  void writeDecoded(int ch);
  void stemFeed(int ch);
  void stemWordEnd(int ch);
  void finishCode();
  void decodedTagChecks(int ch);
  void articleEnd();
  void fileSentence(bool clearParagraph);
  uint32_t rankOf(const uint8_t* cb, int n) const;
  void emitWord(uint32_t rank);
  bool cwEnds(const char* s) const;
  int cwAt(int back) const { return cwbuf[(cwpos - back) & 4095]; }
};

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

