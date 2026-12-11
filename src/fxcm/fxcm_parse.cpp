// fxcm_parse.cpp - per-byte parser, decoded text / stemmer feed, number tracker and the
// contexts of all hashed maps of the fxcm text model (SPEC ch. 8 "The per-byte parser",
// "Number tracker", "Contexts of the hashed maps").
//
// Many heuristics of the original are described only in outline by the spec; where the
// text is silent the code below decides from first principles and says so.
// Non-letter h/numberA resets, linkword/senword resets, boundary marks (F1), word-end
// markers (F6), and context shifts/conditions (F4) follow cmix-neif-2.0/src/models/fxcmv1.cpp
// (lines 4529-4569, 4668-4671, 4703-4746, 4807-4940, 5257-5613; GPL-3.0).
#include "fxcm_model.h"
#include <cstdio>
#include <initializer_list>

namespace fxcm {

namespace {
const uint32_t primes[14] = {0, 257, 251, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191};

// stream byte -> character of the decoded text (inverse of the WRT permutation)
inline int charSwap(int c) {
  if (c >= 0x4A && c <= 0x4F) return c ^ 0x70;
  if (c >= 0x50 && c <= 0x53) return c + 0x2B;
  if (c == 0x58) return 0x60;
  return c;
}
inline bool isDigit(int c) { return c >= '0' && c <= '9'; }
inline bool isAlpha(int c) { return c >= 'a' && c <= 'z'; }

const char* const kMonths[12] = {"january", "february", "march", "april", "may", "june", "july",
                                 "august", "september", "october", "november", "december"};
}  // namespace

// ---------------------------------------------------------------------------
// code words and dictionary
// ---------------------------------------------------------------------------
uint32_t FxcmModel::rankOf(const uint8_t* cb, int n) const {
  uint32_t r = 0;
  int b0 = cb[0];
  if (n == 1) {
    if (b0 > 0xCF) return 0;
    r = (uint32_t)(b0 - 128);
  } else {
    int b1 = cb[1];
    if (b0 < 0xD0) return 0;
    if (b1 <= 0xCF) r = 80 + 80u * (uint32_t)(b0 - 208) + (uint32_t)(b1 - 128);
    else if (b0 >= 0xF0 && b1 < 0xF0) {
      r = 3920 + (uint32_t)(b0 - 240) * 2560 + (uint32_t)(b1 - 208) * 80;
      if (n == 3) r += (uint32_t)(cb[2] >= 128 && cb[2] <= 0xCF ? cb[2] - 128 : 0);
    } else if (b0 >= 0xF0) {
      r = 44880 + (uint32_t)(b0 - 240) * 1280 + (uint32_t)(b1 - 240) * 80;
      if (n == 3) r += (uint32_t)(cb[2] >= 128 && cb[2] <= 0xCF ? cb[2] - 128 : 0);
    } else return 0;
  }
  if (r >= 54857) r = 0;
  return r;
}

void FxcmModel::emitWord(uint32_t rank) {
  lastDecodedRank = rank;
  if (rank < dictN) {
    const char* w = dictText + dictOff[rank];
    for (int i = 0; i < dictLen[rank]; i++) writeDecoded((uint8_t)w[i]);
  }
}

void FxcmModel::finishCode() {
  if (!codeN) return;
  uint32_t r = rankOf(code, codeN);
  codeN = 0;
  curHasCode = true;
  curRank = r;
  emitWord(r);
}

// ---------------------------------------------------------------------------
// decoded text, stemmer feed
// ---------------------------------------------------------------------------
bool FxcmModel::cwEnds(const char* s) const {
  int l = (int)std::strlen(s);
  for (int i = 0; i < l; i++)
    if (cwbuf[(cwpos - l + i) & 4095] != (uint8_t)s[i]) return false;
  return true;
}

void FxcmModel::writeDecoded(int ch) {
  cwbuf[cwpos & 4095] = (uint8_t)ch;
  cwpos++;
  if (sink) sink(sinkCtx, (uint8_t)ch);
  stemFeed(ch);
  if (ch == '>' || ch == ' ' || ch == '/') decodedTagChecks(ch);
}

void FxcmModel::stemFeed(int ch) {
  if (isAlpha(ch) || (ch == '\'' && prevStreamByte != '\'') || (ch == '-' && stemLen > 0)) {
    if (stemLen < 63) stemBuf[stemLen++] = (char)ch;
  } else if (ch == ']' && stemLen > 0 && isParagraph && fccxt.cxt() != kFcHttp) {
    inBR = true;  // "[dog]s" stays one word
  } else if (stemLen > 0) {
    stemWordEnd(ch);
  }
  if ((ch == '\n' && htmlTagSeen) || ch == '>') { inHtmlTag = false; htmlTagSeen = false; }
}

void FxcmModel::stemWordEnd(int ch) {
  int len = stemLen;
  uint32_t type = 0;
  uint32_t sh = stemWord(stemBuf, len, type, blpos < cfg.auxVerbLimit);
  stemLen = 0;
  inBR = false;
  if (!len) return;
  if (isMath) sh = word0 ? word0 : sh;
  // article -> next word is a noun
  if (type & WT_Article) lastArt = true;
  else if (lastArt) { type |= WT_Noun; lastArt = false; }
  if ((type & WT_Verb) == WT_Verb) { sVerb = sh; lastVerbSent = sh; }
  lastWT = (lastWT << 4) | (uint32_t)getWT(type);
  lastType = type;
  if (type) lastTypedType = type;
  lastStem = sh;
  uint16_t code16 = curHasCode ? (uint16_t)curRank : (uint16_t)(54857 + (word0 % 10679));
  // Delimiters in the word lists use WRT stream codes, as in cmix-neif-2.0's
  // src/models/fxcmv1.cpp. c4 holds the current byte, even during dictionary expansion.
  const uint8_t after = static_cast<uint8_t>(c4);
  worcxt.add(sh, type, code16, pendBefore, after, pendCap);
  simDirty = true;
  if (nxt1) {  // word-level indirect: what followed W(2), and the pair W(3) W(2)
    const uint32_t w2 = worcxt.Word(2), w3 = worcxt.Word(3);
    nxt1[(w2 * 0x9E3779B1u) >> 16] = sh;
    nxt2[hash3(w3, w2, 0x7123u) >> 16] = sh;
  }
  const uint32_t excl1 = WT_Conjunction | WT_Article | WT_Male | WT_Female | WT_Number | WT_ConjunctiveAdverb;
  if (!(type & excl1) && !inHtmlTag) worcxt1.add(sh, type, code16, pendBefore, after, pendCap);
  if (type && !(type & (excl1 | WT_Adposition | WT_AdverbOfManner))) worcxt2.add(sh, type, code16, pendBefore, after, pendCap);
  if (inHtmlTag) worcxt3.add(sh, type, code16, pendBefore, after, pendCap);
}

// tags in the decoded text: <nowiki>, <math>, <pre> and the page separator </page>
void FxcmModel::decodedTagChecks(int ch) {
  if (ch == '>') {
    if (cwEnds("</page>") || (rk_page && lastDecodedRank == rk_page && dictN == 0 && cwEnds("</>"))) {
      articleEnd();
      return;
    }
    if (cwEnds("<nowiki>")) isNowiki = true;
    else if (cwEnds("</nowiki>")) isNowiki = false;
    else if (cwEnds("<math>")) isMath = true;
    else if (cwEnds("</math>")) isMath = false;
    else if (cwEnds("<pre>")) isPre = true;
    else if (cwEnds("</pre>")) isPre = false;
    else if (isMath && cwEnds("/>")) isMath = false;
  } else if (ch == ' ') {
    if (cwEnds("<math ")) isMath = true;
    if (cwEnds("<pre ")) isPre = true;
  }
}

void FxcmModel::articleEnd() {
  link.newArticle();
  tplSt = 0; secH = secTop = secSub = 0;
  titleSt = 0; titleAcc = titleH = titleWL = titleWF = 0;
  artTpl = 0;
  isNowiki = isMath = isPre = false;
  tableMode = headerMode = isTemp = false;
  nRow = nPrevRow = 0;
  aboveCellPos = 0;
  brcxt.reset(); qocxt.reset(); fccxt.reset(); htcxt.reset();
  worcxt.clear(); worcxt0.clear(); worcxt1.clear(); worcxt2.clear();
  simDirty = true;
  tailFlag = false;
  isCategory = false;
  num.resetArticle();
  PState = 0;
  PStateH = 0;
  linkword = 0;
  senword = 0;
  cmC4[1].zero(); cmC4[2].zero(); cmC4[4].zero(); cmC4[6].zero(); cmC4[7].zero(); cmC4[8].zero();
  cmC[0].zero();
}

void FxcmModel::fileSentence(bool clearParagraph) {
  if (worcxt.n) {
    if (prevLfc == '[' && B(2) == ']') { sencxt.add(worcxt); sencxtCL.add(worcxt); }  // w246: c2 as cmix-neif-2.0 fxcmv1.cpp:4342 (c1 is never ']' here)
    else if (tableMode) sencxtT.add(worcxt);
    else if (prevLfc == '*') sencxtL.add(worcxt);
    else sencxt.add(worcxt);
  }
  worcxt.clear();
  wt3cxt = 0;
  wt4prev = wt4cxtW;
  wt4cxtW = 0;
  wt3cxtW = 0;
  lastVerbSent = 0;
  if (clearParagraph && !isTemp) worcxt1.clear();
  simDirty = true;
}

// ---------------------------------------------------------------------------
// stream-level word end (step 9 "At a word end")
// ---------------------------------------------------------------------------
void FxcmModel::wordEndStream() {
  const uint32_t type = lastType;
  const int c1 = c4 & 255;
  wt3cxt = hash3(wt3cxt, (uint32_t)getWT3(type), (uint32_t)worcxt.count());
  uint32_t rid = curHasCode ? curRank : (word0 & 0xffff) | 0x10000;
  if (type) wt4cxtW = hash3(wt4cxtW, rid, (uint32_t)getWT(type));
  if (type && !(type & WT_Noun)) wt3cxtW = hash3(wt3cxtW, rid, (uint32_t)getWT3(type));
  if (!(type & (WT_Conjunction | WT_ConjunctiveAdverb)))
    worcxt0.add(word0, type, (uint16_t)(curHasCode ? curRank : 0), pendBefore, (uint8_t)c1, pendCap);
  if (!firstWord) { firstWord = true; lineFirstWord = word0; }
  lineW[lineWCur][lineWords & 31] = word0;
  xw1 = word0;
  lineWords++;
  // F6 word-end markers in 2-bit/3-bit streams (fxcmv1.cpp:4703-4736, GPL-3.0)
  if (worcxt.Type(1) == WT_Number) {
    s3R = (s3R << 7) | 1;
    s3 = (s3 << 7) | 1;
  }
  if (type & WT_Conjunction) {
    s3R <<= 7;
    s3 <<= 7;
  }
  if (type & WT_Article) {
    s3R = (s3R << 7) | 2;
    s3 = (s3 << 7) | 2;
  }
  if ((type & WT_Adposition) || (isParagraph && (type & WT_PresentParticiple))) {
    s2R = (s2R << 2) | (s2R & 3);
    s2 = (s2 << 2) | (s2 & 3);
  }
  if ((type & WT_Noun) && (worcxt.Type(2) & WT_Article)) {
    s3R = (s3R << 6) | 1;
    s3 = (s3 << 6) | 1;
  }
  if ((type & WT_Conjunction) && isParagraph) senword = 0;
  if (isParagraph && (type & WT_AdverbOfManner) && worcxt.n && worcxt.Type(1) == type) { worcxt.removeLast(); simDirty = true; }
  if ((type & WT_Noun) && worcxt.n >= 2 && (worcxt.Type(2) & WT_Article)) { worcxt.removeAt(2); simDirty = true; }
  mask2 = 0;
  mask3 = 0;
  wp[word0 & 0xffff] = pos;
  lastWord0 = word0;
  bytesSinceWord = 0;
  wrBucket = 0;
  wordrec.bucket = 0;
  word0 = 0;
  h = 0;
  wordOpen = false;
}

// ---------------------------------------------------------------------------
// number tracker
// ---------------------------------------------------------------------------
void FxcmModel::numUpdate() {
  const int c1 = c4 & 255, c2 = (c4 >> 8) & 255;
  NumberTracker& n = num;
  if (isDigit(c1)) {
    if (n.dp == 0) {
      n.runlab = bytesSinceWord <= 3 ? lastWord0 : n.lab;
      n.gap = bytesSinceWord;
      n.val = 0;
      // month name directly before the number (one or two separators)
      n.month = 0;
      int k = 2;  // cwbuf[-1] is this digit
      int seps = 0;
      while (seps < 2) {
        int ch = cwAt(k);
        if (ch == ' ' || ch == '[' || ch == '-' || ch == '.') { k++; seps++; }
        else break;
      }
      if (seps) {
        char w[12];
        int l = 0;
        while (l < 11 && isAlpha(cwAt(k + l))) l++;
        for (int i = 0; i < l; i++) w[i] = (char)cwAt(k + l - 1 - i);
        w[l] = 0;
        for (int m = 0; m < 12; m++) if (!std::strcmp(w, kMonths[m])) n.month = m + 1;
      }
    }
    n.dp++;
    n.val = n.val * 10 + (uint64_t)(c1 - '0');
  } else {
    if (n.dp > 0) {
      uint64_t v = n.val;
      if (n.dp == 4 && v >= 1000 && v <= 2099) n.year = (int)v;
      int rc = 0, at = -1;
      for (int i = 0; i < n.nrecent; i++) if (n.recent[i] == v) { at = i; break; }
      rc = at < 0 ? 0 : at == 0 ? 1 : at == 1 ? 2 : 3;
      n.rankClass = rc;
      if (at < 0) at = n.nrecent < 8 ? n.nrecent++ : 7;
      for (int i = at; i > 0; i--) n.recent[i] = n.recent[i - 1];
      n.recent[0] = v;
      n.lineNum = v;
      n.thousands = n.dp <= 3 && c1 == ',';
      n.dp = 0;
    } else if (c1 != ',') {
      n.thousands = false;
    }
    if (isAlpha(c1) || c1 >= 128) n.lab = word0;
  }
  if (c1 == 10) n.lineNum = 0;
  // ISBN collection
  if (!n.isbnOn) {
    if (cwEnds("isbn") || cwEnds("isbn ")) {
      n.isbnOn = true; n.isbnDigits = 0; n.isbnSum10 = 0; n.isbnSum13 = 0;
    }
  } else {
    if (isDigit(c1) || (c1 == 'x' && n.isbnDigits == 9)) {
      int d = c1 == 'x' ? 10 : c1 - '0';
      if (n.isbnDigits < 9) n.isbnSum10 += (10 - n.isbnDigits) * d;
      if (n.isbnDigits < 12) n.isbnSum13 += ((n.isbnDigits & 1) ? 3 : 1) * d;
      n.isbnDigits++;
      if (n.isbnDigits > 13) n.isbnOn = false;
    } else if (!(c1 == '-' || c1 == ' ' || c1 == kColon)) {
      n.isbnOn = false;
    }
  }
  // expectations for the next byte
  n.kind = 0; n.expCh = 0; n.cls = 0;
  if (n.isbnOn && n.isbnDigits == 9 && isDigit(c1)) {
    int ck = (11 - n.isbnSum10 % 11) % 11;
    n.kind = 3; n.expCh = ck == 10 ? 'x' : '0' + ck;
  } else if (n.isbnOn && n.isbnDigits == 12 && isDigit(c1)) {
    int ck = (10 - n.isbnSum13 % 10) % 10;
    n.kind = 4; n.expCh = '0' + ck;
  } else if (isDigit(c1)) {
    int d = c1 - '0';
    bool teen = isDigit(c2) && c2 == '1';
    n.expCh = teen ? 't' : d == 1 ? 's' : d == 2 ? 'n' : d == 3 ? 'r' : 't';
    n.kind = 1;
    n.ordState = n.expCh;
  } else if (n.ordState && c1 == n.ordState) {
    n.expCh = c1 == 't' ? 'h' : c1 == 's' ? 't' : 'd';
    n.kind = 2;
    n.ordState = 0;
  } else {
    n.ordState = 0;
  }
  if (n.thousands && isDigit(c1) && n.dp > 0) {
    // inside a thousands group ("1,23"): another digit expected after one or two digits,
    // a non-digit after three
    n.cls = n.dp < 3 ? 1 : 2;
  }
}

// ---------------------------------------------------------------------------
// the per-byte parser
// ---------------------------------------------------------------------------
void FxcmModel::parseByte() {
  const ClassTabs& CL = classTabs();
  int c1 = c4 & 255;
  int c2 = (c4 >> 8) & 255;
  const int c3 = (c4 >> 16) & 255;
  const uint32_t lineLen = pos - lineStart;  // bytes of the current line incl. c1

  // 1. match-length gate
  {
    int bound = 61;
    if (isTemp || tableMode || lfc == '[' || lfc == '*' || lfc == '#' || worcxt.count() > 1) bound = 15;
    if (lfc == kEq) bound = 5;
    if (isParagraph && worcxt.count() > 3) bound = 13;
    skipM1 = mm.isMatch > bound;
  }
  // 2. histories (fxcmv1.cpp:4529-4534)
  const int n2b = CL.a2[c1], n3b = CL.a3[c1];
  s2 = (s2 << 2) | (uint64_t)n2b;
  s4 = (s4 << 4) | CL.a4[c1];
  // 3. table end, short template
  if (tableMode && c2 == kBar && c1 == kRBrace) fileSentence(true);
  if (c1 == kRBrace && isTemp) { worcxt.removeWordsL(8, kLBrace, kRBrace); simDirty = true; }

  // 4. column context, bracket, quote and HTML stacks
  {
    // table / header / template modes
    if (c3 == kLBrace && c2 == kLBrace && c1 == kBar) { tableMode = true; nRow = nPrevRow = 0; nlChar = '-'; }
    if (c3 == kBar && c2 == kRBrace && c1 == kRBrace) { tableMode = false; nRow = nPrevRow = 0; aboveCellPos = 0; nlChar = 10; }
    if (c2 == kLBrace && c1 != kLBrace && c3 != kLBrace) isTemp = true;
    if (c1 == kRBrace && c2 != kRBrace) isTemp = false;
    if (tableMode) {
      bool newRow = c2 == kBar && c1 == '-';
      bool newCell = (c2 == kBar && c1 == kBar) || (c1 == kBar && c2 == 10);
      if (newRow) {
        std::memcpy(prevRowCells, rowCells, sizeof(rowCells));
        nPrevRow = nRow;
        nRow = 0;
        aboveCellPos = 0;
      } else if (newCell && nRow < 63) {
        rowCells[nRow] = pos;
        if (nRow < nPrevRow) {
          aboveCellPos = prevRowCells[nRow];
          aboveCellEnd = nRow + 1 < nPrevRow ? prevRowCells[nRow + 1] : prevRowCells[nRow] + 256;
        } else aboveCellPos = 0;
        nRow++;
      } else if (aboveCellPos) {
        aboveCellPos++;
        if (aboveCellPos >= aboveCellEnd || aboveCellPos >= pos) aboveCellPos = 0;
      }
      aboveCell = aboveCellPos ? buf[aboveCellPos & BUFMASK] : 0;
    } else {
      aboveCell = 0;
    }
  }
  if (c1 < 'a') {
    brcxt.update(c1,
                 [](int o, int b) { return (o == '(' && b == ')') || (o == kLBrace && b == kRBrace) ||
                                           (o == '[' && b == ']') || (o == kLt && b == kGt); },
                 [](int b) { return b == '(' || b == kLBrace || b == '[' || b == kLt; });
    if (c1 == ' ' && c2 == kLt && brcxt.cxt() == kLt) brcxt.pop();
  } else if (brcxt.top) {
    if (brcxt.dist[brcxt.top - 1] >= brcxt.limit) brcxt.pop(); else brcxt.dist[brcxt.top - 1]++;
  }
  qocxt.update(c1, [](int o, int b) { return o == b; }, [](int b) { return b == '\'' || b == '"'; });
  if (qocxt.cxt() == '\'' && qocxt.distance() == 0 && (isDigit(c2) || c2 == ']')) qocxt.pop();
  if (isAlpha(c1) && c2 == '\'' && (isAlpha(c3) || c3 >= 128) && qocxt.cxt() == '\'' && qocxt.distance() == 1) qocxt.pop();
  htcxt.update((c2 << 8) | c1, [](int o, int b) { return o == ('&' << 8 | kLt) && b == ('&' << 8 | kGt); },
               [](int b) { return b == ('&' << 8 | kLt); });
  if (htcxt.cxt() == ('&' << 8 | kLt) && htcxt.distance() == 1 && c1 < 128) htcxt.pop();
  if (c1 == kLt && !inHtmlTag && qocxt.cxt() != '"') { inHtmlTag = true; htmlTagSeen = true; }

  // 5. order hashes
  if (c1 == '$' || c1 == ']' || c1 == kBar || c1 == ')' || c1 == '[') {
    if (c1 != c2)
      for (int i = 13; i >= 1; i--) t[i] = t[i - 1] * primes[i] + 256u * (uint32_t)i;
    x4 = (x4 << 8) | (uint32_t)c2;
    s2 = (s2 << 2) | (uint64_t)n2b;
    s2R = (s2R << 2) | (uint64_t)n2b;
    s3R = (s3R << 3) | (uint64_t)n3b;
  }
  for (int i = 13; i >= 1; i--) t[i] = t[i - 1] * primes[i] + (uint32_t)c1 + 256u * (uint32_t)i;
  x4 = (x4 << 8) | (uint32_t)c1;

  // 6. one-bit histories
  words = (uint8_t)(words << 1);
  spaces = (uint8_t)((spaces << 1) | (c1 == ' ' ? 1 : 0));
  numbers = (uint8_t)(numbers << 1);
  bool wordEnded = false;

  const bool letter = isAlpha(c1) || (c1 >= 128 && c2 != kEscape);
  if (letter) {
    // 7. letters
    if (!wordOpen) {
      wordOpen = true;
      int k = 2, b = c2;
      uint8_t cap = 0;
      while (k < 8 && (b == kCapital || b == kUpper || b == '\'')) {
        if (b == kCapital) cap = 1;
        if (b == kUpper) cap = 2;
        b = B((uint32_t)++k);
      }
      pendBefore = (uint8_t)b;
      pendCap = cap;
      curHasCode = false;
      curRank = 0;
      codeN = 0;
    }
    words |= 1;
    word0 = word0 * 2104u + (uint32_t)c1;
    word00 = word0;
    h = word0 * 271u;
    wordrec.prefixSeen(word0, pos);
    wrBucket = wordrec.bucket;
    if (fccxt.cxt() == '[') linkword = linkword * 2104u + (uint32_t)c1;
    if (isParagraph && !isTemp && fccxt.cxt() != kFcHttp) senword = senword * 2104u + (uint32_t)c1;
    if (c1 >= 128) {
      if (codeN == 3) finishCode();
      code[codeN++] = (uint8_t)c1;
      if (c1 <= 0xCF || codeN == 3) {
        uint32_t r = rankOf(code, codeN);
        bool multi = codeN >= 2;
        codeN = 0;
        curHasCode = true;
        curRank = r;
        emitWord(r);
        if (multi && r) deccode = r;
      } else if (codeN == 2) {
        uint32_t r = rankOf(code, 2);
        if (r) deccode = r;
      }
    } else {
      if (codeN) finishCode();
      writeDecoded(c1);
    }
  } else if (c1 == kEscape && wordOpen) {
    // 8. escape inside a word: nothing
  } else if (c1 >= 128 && c2 == kEscape && wordOpen) {
    word0 = word0 * 2104u + (uint32_t)c1;
    h = word0 * 271u;
    words |= 3;
  } else {
    // 9. everything else
    const bool wasWord = wordOpen;
    if (wasWord) {
      if (codeN) finishCode();
      if (blpos < cfg.deccodeFollowLimit)
        deccode = curHasCode ? curRank : 54857u + (word0 % 10679u);  // non-dictionary words: hashed rank
    } else {
      deccode = 0x10000u | (uint32_t)(s2 & 0xffff);
      lastRank = 0;
    }
    // the decoded character (written before the word-end processing so the stemmer ends
    // its word first and the type of the finished word is known below)
    const int ch = charSwap(c1);
    if (((ch >= 32 && ch < 127) && c1 != kCapital) || ch == 9 || ch == 10) writeDecoded(ch);
    else if (stemLen > 0 && c1 != kEscape && c1 != kCapital && c1 != kUpper) stemWordEnd(' ');
    // digits
    if (isDigit(c1)) {
      numbers |= 1;
      numberA = numberA * 2104u + (uint32_t)c1;
      number0 = number0 * 10 + (uint64_t)(c1 - '0');
      if (numlen0 < 19) numlen0++;
    } else {
      if (numberA) {
        worcxt0.add(numberA, WT_Number, 0, pendBefore, (uint8_t)c1, 0);
        worcxt.add(numberA, WT_Number, 0, pendBefore, (uint8_t)c1, 0);
        simDirty = true;
        numberA = 0;
      }
      if (numlen0 > 0) {
        if (c1 == '.' && numlen0 <= 2 && !maybeDec) {
          maybeDec = true;
        } else {
          number1 = number0;
          numlen1 = numlen0;
          number0 = 0;
          numlen0 = 0;
          maybeDec = false;
        }
      }
    }
    if (fccxt.cxt() != '[') word00 = 0;
    if (wasWord) {
      wordEndStream();
      wordEnded = true;
    }
    word0 = h = 0;
    if (c1 == '.' || c1 == ')' || c1 == ',' || c1 == '(' || c1 == kColon) senword = 0;
    if (c1 == ']' || c1 == kColon) linkword = 0;
    // F1 per-byte boundary marks (fxcmv1.cpp:4817-4916, GPL-3.0)
    wshift = false;
    if (c1 == 10) {
      lineLens[3] = lineLens[2]; lineLens[2] = lineLens[1]; lineLens[1] = lineLens[0];
      lineLens[0] = lineLen;
      prevLineStart = lineStart;
      prevLineLen = lineLen;
      lineStart = pos;
      s3R <<= 7;
      s2 |= 0x3fc;
      words = 0xfc;
      prevLfc = lfc;
      fileSentence(true);
      s2R <<= 2;
      s4 |= 0xfff0;
      fc = 0;
      isParagraph = false;
      firstWord = false;
      lineFirstWord = 0;
      if (lineWords) { lineWCur ^= 1; std::memset(lineW[lineWCur], 0, sizeof lineW[0]); }
      lineWords = 0;
      lastWT = 0;
      senword = 0;
      if (!isTemp && !tableMode) { brcxt.reset(); qocxt.reset(); }
      if (link.inLink) link.leave();
    } else if (c1 == '.' || c1 == ')' || c1 == kQm) {
      lastWT <<= 4;
      s3R <<= 7;
      s3 <<= 7;
      words |= 0xfe;
      x5 = (x5 << 8) | (uint32_t)c1;
      s2 |= 204;
      s4 = ((s4 & 0xffff0ULL) << 8) | (s4 & 0xfULL);
      s2R &= ~0x3fULL;
      if (c1 == '.' && fccxt.cxt() != '[' && !tableMode && lfc != '*' && !isDigit(c2)) {
        prevLfc = lfc;
        fileSentence(false);
        wshift = true;
      }
    } else if (c1 == ',') {
      if (wt4cxtW) { wt4prev = wt4cxtW; wt4cxtW = 0; }
      words |= 0xfc;
    } else if (c1 == kSemi && !tableMode) {
      prevLfc = lfc;
      fileSentence(false);
    } else if (c1 == kColon) {
      s3 = (s3 & ~7ULL) | 4;
      s2 |= 12;
      x5 = (x5 << 8) | (uint32_t)c1;
    } else if (c1 == kLBrace || c1 == kRBrace) {
      words |= 0xfc;
      s3R &= ~0x3fULL;
      x5 = (x5 << 8) | (uint32_t)c1;
      s3 = (s3 & ~7ULL) | 3;
    } else if (c1 == ']') {
      s3 = (s3 & ~7ULL) | 3;
    } else if (c1 == kLt || c2 == '&') {
      words |= 0xfc;
    } else if (c1 == kEq) {
      s3 = (s3 & ~7ULL) | 4;
      c2 = '.';
      words = (uint8_t)(words << 1);
    }
    if (c2 == '&' && c1 == '!') {
      c1 = ' ';  // non-breaking space is a space from here on
      s2 = (s2 & ~3ULL) | CL.a2[' '];
      s3 = (s3 & ~7ULL) | CL.a3[' '];
    }
    if (lfc == '*' && ((c2 == '-' && c1 == ' ') || (c2 == ']' && (c1 == ' ' || c1 == ',')))) isParagraph = true;
  }
  if (!wordOpen && !wordEnded) bytesSinceWord++;

  // 10. x5
  x5 = (x5 << 8) | (uint32_t)c1;
  // 11. class streams (fxcmv1.cpp:4926-4940)
  {
    if (o2b != n2b) { s2R = (s2R << 2) | (uint64_t)n2b; o2b = n2b; }
    if (o3b != n3b) { s3R = (s3R << 3) | (uint64_t)n3b; o3b = n3b; }
    s3 = (s3 << 3) | (uint64_t)n3b;
    s5 = (s5 << 3) | (uint64_t)(c1 > 127 ? 5 : CL.a3[c1]);
    mask2 = (mask2 << 2) | 3;
    mask3 = (mask3 << 3) | 7;
  }
  // 12. BF, column, above
  {
    int top = brcxt.cxt() ? brcxt.cxt() : qocxt.cxt() ? qocxt.cxt() : fccxt.cxt();
    BF = top == '(' ? 1 : top == kLBrace ? 2 : top == '[' ? 3 : top == kLt ? 4 : top == '"' ? 5 : top == '\'' ? 6 : 0;
    uint32_t cl = pos - lineStart;  // column of the next byte
    col = (int)(cl + 1 > 31 ? 31 : cl + 1);
    if (cl < prevLineLen) {
      above = buf[(prevLineStart + cl) & BUFMASK];
      above1 = cl ? buf[(prevLineStart + cl - 1) & BUFMASK] : 0;
    } else {
      above = 0;
      above1 = 0;
    }
  }
  // 13. first byte of a line
  if (c2 == 10 || pos == 1) {
    if (lineLens[0] < 2 && lineLens[1] < 2) { fccxt.reset(); htcxt.reset(); worcxt0.clear(); }
    lfc = c1;
    fc = c1 > 96 ? 96 : c1;
    isParagraph = c1 == kCapital;
    if (c1 == kGt && !isPre) headerMode = true;
    if (c1 == '[') headerMode = false;
    if (fc == kCapital || fc == kFcText || fc == kColon || fc == kEq || fc == '*' || fc == kBar || fc == '[' ||
        fc == kLBrace || fc == kLt)
      fccxt.push(fc);
    if (lfc != '[') isCategory = false;
    PState = lfc == kEq ? 4 : isParagraph ? 2 : isTemp ? 1 : isCategory ? 8 : 0;
    PStateH = PStateH * 11u + (uint32_t)PState;
  }
  // 14. first-char stack maintenance
  if (lineLen >= 3 && c1 > 64 && !isMath) {
    auto topIs = [&](std::initializer_list<int> l) { int t0 = fccxt.cxt(); for (int v : l) if (t0 == v) return true; return false; };
    if (c1 == kRBrace) while (fccxt.top && topIs({kEq, kBar, kColon, kCapital})) fccxt.pop();
    if (c1 == ']' || c1 == kRBrace) while (fccxt.top && topIs({kBar})) fccxt.pop();
    if (c1 == ']') while (fccxt.top && topIs({kColon, kFcHttp})) fccxt.pop();
    int t0 = fccxt.cxt();
    if ((t0 == kLt && c1 == kGt) || (t0 == '[' && c1 == ']') || (t0 == kLBrace && c1 == kRBrace)) fccxt.pop();
    else if (c1 == kColon || c1 == kEq || c1 == kBar || c1 == kLt || c1 == '[' || c1 == kLBrace) fccxt.push(c1);
  }
  if (c1 == 10) {
    while (fccxt.top) {
      int t0 = fccxt.cxt();
      if (t0 == kCapital || t0 == kFcText || t0 == kColon || t0 == kEq || t0 == '*' || t0 == kBar || t0 == kFcHttp) fccxt.pop();
      else break;
    }
  }
  if (c1 == kColon) {
    if (wordEnded || c2 >= 128 || isAlpha(c2)) colonRank = (int)lastDecodedRank;
    if (fccxt.cxt() == kColon && fccxt.below() == '[' && colonRank &&
        (colonRank == (int)rk_category || colonRank == (int)rk_user || colonRank == (int)rk_wikipedia)) {
      if (colonRank == (int)rk_category) { isCategory = true; PState = 8; }
      worcxt.removeLast(); worcxt0.removeLast(); worcxt1.removeLast();
      simDirty = true;
      fccxt.pop();
    } else if (fccxt.below() == '[' && cwEnds("category:")) {
      isCategory = true; PState = 8;
      worcxt.removeLast(); worcxt0.removeLast(); worcxt1.removeLast();
      simDirty = true;
      fccxt.pop();
    }
  }
  if (c1 == ' ' && c2 == kColon && fccxt.cxt() == kColon && !(rk_image && colonRank == (int)rk_image)) fccxt.pop();
  if (c3 == kColon && c2 == '/' && c1 == '/') {
    if (fccxt.cxt() == kColon) fccxt.st[fccxt.top - 1] = kFcHttp;
    fc = kFcHttp;
  }
  if ((lfc == '[' || lfc == '\'') && c1 == ' ' && (c2 == ']' || c2 == '\'')) isParagraph = true;
  if (lfc == ' ' && fc == ' ' && c1 != ' ') fc = c1 > 96 ? 96 : c1;
  // 15. FC and fc refinement
  {
    int t0 = fccxt.cxt();
    FC = t0 == kCapital ? 1 : (t0 == kLBrace || t0 == '[' || t0 == kFcText) ? 2 : t0 == kColon ? 3 : t0 == kLt ? 4 :
         t0 == kEq ? 5 : t0 == '*' ? 6 : t0 == kBar ? 7 : 0;
    if (lfc == '*' && lineLen == 2) fc = c1 > 96 ? 96 : c1;
    if (lineLen == 2 && c2 == '&' && c1 == kLt) fc = kFcHtml;
  }
  // 16. bracketed groups out of the word lists
  if (c1 == ')') { worcxt.removeWordsL(16, '(', ')'); simDirty = true; }
  if (c1 == kBar && fccxt.below() == '[') { worcxt.removeWordsL(16, '[', kBar); simDirty = true; }
  if (c1 == kColon) {
    const int before = worcxt.n;
    worcxt.removeWordsL(8, kLt, kColon);
    if (worcxt.n != before) simDirty = true;
  }
  if (c1 == kGt) {
    const int before = worcxt.n;
    worcxt.removeWordsL(8, kLt, kGt);
    if (worcxt.n != before) simDirty = true;
  }
  if (c1 == kBar && isTemp) {
    const int before = worcxt.n;
    worcxt.removeWordsR(8, kEq, kBar);
    if (worcxt.n != before) simDirty = true;
  }
  // 17. link tracking (wiki links are single brackets in the stream)
  if (c1 == '[' && c2 != '[') { linkStartPos = pos; linkPipePos = 0; inLinkTrack = true; }
  else if (inLinkTrack) {
    if (c1 == kBar && !linkPipePos) linkPipePos = pos;
    if (c1 == ']' || c1 == 10 || pos - linkStartPos > 400) inLinkTrack = false;
  }
  // 18. indirect histories
  t1[c2] = (t1[c2] << 8) | (uint32_t)c1;
  {
    uint32_t& tt = t2[(c3 << 8) | c2];
    tt = (tt << 8) | (uint32_t)c1;
  }
  indirectByte = (uint32_t)c1 | ((t1[c1] & 0xffffff) << 8);
  indirectWord = (uint32_t)((c2 << 8) | c1) | ((t2[(c2 << 8) | c1] & 0xffff) << 16);
  {
    // separate table for the bracket class history (spec quirk of sharing t1 not kept)
    uint32_t& tb = t1b[brcxt.cxt() & 255];
    tb = (tb << 2) | CL.a2[c1];
    indirectBrByte = (uint32_t)CL.a3[c1] | ((tb & 0xfffff) << 3);
  }
  if (wordOpen && word0) {
    uint32_t& slot = wp[word0 & 0xffff];
    uint32_t prev = slot;
    uint32_t d = prev ? pos - prev : 0;
    int nb = prev ? buf[prev & BUFMASK] : 0;
    int ld = d ? 32 - __builtin_clz(d) : 0;
    indirectWord0Pos = ((uint32_t)(d <= 255 ? d : 256 + ld) << 16) | ((uint32_t)nb << 8) | (uint32_t)c1;
    slot = pos;
  } else if (numlen0 > 0) {
    uint32_t& slot = np[numberA & 0xffff];
    uint32_t prev = slot;
    uint32_t d = prev ? pos - prev : 0;
    int nb = prev ? buf[prev & BUFMASK] : 0;
    indirectWord0Pos = ((uint32_t)(d && d <= 1024 ? d : 0) << 16) | ((uint32_t)nb << 8) | (uint32_t)c1 | 0x80000000u;
    slot = pos;
  } else {
    indirectWord0Pos = 0;
  }
  indirect2[c2] = (uint8_t)c1;
  indirect3[(c3 << 8) | c2] = (uint8_t)c1;
  {
    uint16_t& cell = ind3[ind3idx];
    cell = (uint16_t)((cell << 5) + c1);
    const int c4b = (c4 >> 24) & 255, c5 = B(5);
    ind3idx = ((uint32_t)((c1 & 31) | (c2 & 31) << 5 | (c3 & 31) << 10 | (c4b & 31) << 15 | (c5 & 31) << 20) * 2654435761u) >> (32 - ind3Bits);
    cxtind3 = ind3[ind3idx];
  }
  // 19. UTF-8 state
  if (c2 == kEscape && c1 >= 0xC0) {
    utf8left = c1 >= 0xF0 ? 3 : c1 >= 0xE0 ? 2 : 1;
    u8w = u8w * 773u + (uint32_t)c1;
  } else if (c2 == kEscape && c1 >= 0x80 && utf8left > 0) {
    utf8left--;
    u8w = u8w * 773u + (uint32_t)c1;
  } else if (c1 != kEscape && c1 < 128) {
    if (utf8left) utf8left = 0;
    if (!isAlpha(c1)) u8w = 0;
  }
  if (c1 != kEscape && c1 < 128) { asc2 = asc1; asc1 = c1; }
  esc = c1 == kEscape || utf8left > 0;
  if (esc) {
    u1 = hash3((uint32_t)asc1, (uint32_t)c1, (uint32_t)utf8left);
    u2 = hash3((uint32_t)(asc2 << 8 | asc1), (uint32_t)c1, (uint32_t)(utf8left + 16));
    u3 = hash3(u8w, (uint32_t)(utf8left * 2 + (c1 == kEscape ? 1 : 0)), 0x5533u);
  }
  // 20. h, tail and category flags, link-target module, numbers
  h += numberA + (uint32_t)c1;
  if (lfc == kEq && c1 == kEq && lineLen > 3) {
    // heading "== external links ==" etc.: compare the decoded heading text
    char tb[40];
    int l = 0, k = 2;
    while (k < 40 && cwAt(k) == '=') k++;
    const int lev = k;  // heading level (2 for "== x ==")
    while (k < 40 && cwAt(k) != '=' && cwAt(k) != '\n') k++;
    int e = k;
    for (int i = e - 1; i >= 2 && l < 39; i--) {
      int ch = cwAt(i);
      if (ch == '=') continue;
      tb[l++] = (char)ch;
    }
    tb[l] = 0;
    // trim
    char* s = tb;
    while (*s == ' ') s++;
    int sl = (int)std::strlen(s);
    while (sl > 0 && s[sl - 1] == ' ') s[--sl] = 0;
    {
      uint32_t hs = 0x5EC7u;
      for (const char* q = s; *q; q++) hs = (hs + (uint8_t)*q) * 0x2F0B4F27u;
      secH = hs;
      if (lev <= 2) { secTop = hs; secSub = 0; } else secSub = hs;
    }
    if (!std::strcmp(s, "external links") || !std::strcmp(s, "see also") || !std::strcmp(s, "references") ||
        !std::strcmp(s, "bibliography"))
      tailFlag = true;
  }
  {
    const bool cond = brcxt.cxt() == '[' && fccxt.cxt() != kFcHttp && htcxt.top == 0;
    if (cond) {
      if (!link.inLink) link.enter();
      else if (c1 == kBar || c1 == ']') link.commit();
      else link.feed(c1);
    } else if (link.inLink) {
      if (c1 == ']') link.commit();
      link.leave();
    }
  }
  numUpdate();
  if (nxt1) {
    tplUpdate(c1, c2);
    const bool q3 = c1 == 0x27 && c2 == 0x27 && ((c4 >> 16) & 255) == 0x27;  // three apostrophes
    if (titleSt == 0 && q3) { titleSt = 1; titleAcc = 0x71u; titleN0 = worcxt.count(); }
    else if (titleSt == 1) {
      if (q3) {
        titleH = titleAcc; titleSt = 2;
        const int k = worcxt.count() - titleN0;
        titleWL = k >= 1 ? worcxt.Word(1) : 0;
        titleWF = k >= 1 && k <= worcxt.count() ? worcxt.Word(k) : 0;
      }
      else if (c1 == 10) titleSt = 2;
      else titleAcc = (titleAcc + (uint32_t)c1 + 1u) * 0x2F0B4F27u;
    }
  }
  prevStreamByte = c1;
}

// Template field state ({{name | key = value | ...}}), for the field contexts: the key is
// the template name with the field name (or the positional index).  Nested templates simply
// restart the state; table syntax {| ... |} is not a template.
void FxcmModel::tplUpdate(int c1, int c2) {
  if (c1 == kLBrace && c2 == kLBrace) { tplSt = 1; tplAcc = 0; tplName = 0; tplPosArg = 0; tplPrevKey = 0; return; }
  if (!tplSt) return;
  if (c1 == kRBrace) { tplSt = 0; return; }
  if (tplSt == 1) {
    if (c1 == kBar) { tplName = tplAcc; tplSt = 2; tplAcc = 0; if (!artTpl) artTpl = tplName; }
    else if (c1 == 10) { tplName = tplAcc; }
    else if (c1 != ' ') tplAcc = (tplAcc + (uint32_t)c1 + 1u) * 0x2F0B4F27u;
  } else if (tplSt == 2) {
    if (c1 == kEq) { tplPrevKey = tplKey; tplKey = hash3(tplName, tplAcc, 0x7201u); tplSt = 3; tplVal = 0; }
    else if (c1 == kBar) { tplPrevKey = tplKey; tplKey = hash3(tplName, ++tplPosArg, 0x7202u); tplAcc = 0; }
    else if (c1 != ' ' && c1 != 10) tplAcc = (tplAcc + (uint32_t)c1 + 1u) * 0x2F0B4F27u;
  } else {
    if (c1 == kBar) { tplSt = 2; tplAcc = 0; }
    else tplVal = (tplVal + (uint32_t)c1 + 1u) * 0x6F4F2A35u;
  }
}

// ---------------------------------------------------------------------------
// contexts of all maps (called at every byte boundary after parseByte)
// ---------------------------------------------------------------------------
void FxcmModel::setContexts() {
  const ClassTabs& CL = classTabs();
  const int c1 = c4 & 255, c2 = (c4 >> 8) & 255, c3 = (c4 >> 16) & 255;
  const int br = brcxt.cxt() & 255;
  const int fcx = fccxt.cxt() & 255;
  const bool spaceLine = lfc == ' ';
  const bool inLt = br == kLt;
  const bool http = fcx == kFcHttp;
  const bool html = fc == kFcHtml || htcxt.top > 0;
  const bool firstCol = c1 == 10;
  const bool braceLine = lfc == kLBrace;
  const bool ampLine = lfc == '&';
  const bool inLinkFc = fcx == '[';
  const uint32_t W1 = worcxt.Word(1), W2 = worcxt.Word(2), W3 = worcxt.Word(3), W4 = worcxt.Word(4);
  const uint32_t T1 = worcxt.Type(1);
  const uint32_t numLabel = bytesSinceWord <= 3 ? lastWord0 : num.runlab;
  const uint32_t s3w = (uint32_t)(s3 & mask3);
  for (int i = 0; i < nmaps; i++) maps[i]->beginByte();

  // ---- direct state maps
  {
    uint32_t a = word0 * 191u;
    dcsm.set(0, a);
    for (int k = 1; k <= 4; k++) { a = hash3(a, worcxt.Word(k), (uint32_t)k); dcsm.set(k, a); }
    uint32_t b = word00 * 191u + indirectBrByte;
    dcsm2.set(0, b);
    b = hash3(b, worcxt0.Word(1)); dcsm2.set(1, b);
    b = hash3(b, worcxt0.Word(2)); dcsm2.set(2, b);
    dcsm1.set(0, indirectBrByte);
    dcsm1.setRaw(1, cxtind3 * 191u);
    uint32_t d = h;
    for (int k = 1; k <= 6; k++) { d = hash3(d, worcxt1.Word(k), (uint32_t)(k + 8)); dcsm0.set(k - 1, d); }
    uint32_t e = h + (uint32_t)fcx;
    for (int k = 1; k <= 3; k++) { e = hash3(e, worcxt.Code(k), (uint32_t)(k + 16)); dcsmN.set(k - 1, e); }
  }
  maps1.set(word0 * 191u);
  maps2.set((deccode >> 2) + 0x12345u);
  scmA[0].set((uint32_t)c1);
  scmA[1].set((uint32_t)(s3 & 0x1ff));
  scmA[2].set((uint32_t)br);
  rcm.set(worcxt0.Word0(3) + (uint32_t)c1 + 193u * (uint32_t)(s3 & 0xfff), c1);

  // ---- match model byte update
  {
    const bool wc = W1 != mmLastW;
    mmLastW = W1;
    mm.updateByte(pos, c1, t[9], t[7], t[5], W1, wc);
  }

  // ---- order-N and byte contexts
#ifdef FXCM_EXP_NOSETCTX
  return;
#endif
  {
    ContextMap& m = cmC2[0];
    if (skipM1 || (c1 == ' ' && spaceLine)) { m.sets(); m.sets(); m.sets(); }
    else { m.set(t[3]); m.set(t[4]); m.set(t[5]); }
  }
  if (K.ctxAlt >= 3) {  // order 6; stem skip-gram; word bigram + punctuation history
    cmC2[1].set(t[6]);
    cmC2[2].set(hash3(word0, W2, 0x6101u));
    cmC2[3].set(hash5(word0, xw1, x5 & 0xffff, 0x6507u));
  } else if (K.ctxAlt == 1) {  // knob CTXALT: word skip-gram, order 2 + word, punctuation history
    cmC2[1].set(hash3(word0, W2, 0x6101u));
    cmC2[2].set(hash3(t[2], W1, 0x6102u));
    cmC2[3].set(hash3(x5 & 0xffffff, (uint32_t)fcx, 0x6103u));
  } else if (K.ctxAlt == 2) {  // column context and stemmed bigram with bracket type
    cmC2[1].set(hash5((uint32_t)above, (uint32_t)col, word0, 0x6201u));
    cmC2[2].set(hash5(W1, W2, (uint32_t)BF, word00 + 0x6202u));
    cmC2[3].set(hash3(t[3], (uint32_t)(s3R & 0x1ff), 0x6203u));
  } else {
    cmC2[1].set(t[6]);
    cmC2[2].set(t[8]);
    cmC2[3].set(t[13]);
  }
  {  // cmC2[4]
    ContextMap& m = cmC2[4];
    if (firstCol || spaceLine) { m.sets(); m.sets(); }
    else {
      uint32_t base = word00 ? word00 : numLabel;
      m.set(base + (uint32_t)number0 * 191u + (uint32_t)numlen0 + u8w);
      if (ampLine) m.sets();
      else if (utf8left) m.set(u1);
      else m.set(h + worcxt0.Word0(1));
    }
  }
  {  // cmC2[5]
    ContextMap& m = cmC2[5];
    if (firstCol || spaceLine) m.sets();
    else if (esc) m.set(u2);
    else if (mm.isMatch > 61) m.sets();
    else m.set(h + 71u * worcxt0.Word0(2));
    if (spaceLine || inLt) { for (int i = 0; i < 5; i++) m.sets(); }
    else {
      m.set(hash3(W4, worcxt1.Word(1) + h, (uint32_t)(s3 & 0x1ff)));
      // nearest word at depth 4+ whose type differs from W(4)'s in the verb bit
      uint32_t tv = worcxt.Type(4) & WT_Verb, wv = 0;
      for (int k = 4; k <= worcxt.n; k++) if ((worcxt.Type(k) & WT_Verb) != tv) { wv = worcxt.Word(k); break; }
      m.set(hash3(wv, sVerb + h, (uint32_t)(s3R & 0x3f)));
      m.set(hash3(worcxt.fword, worcxt1.Word(1) + h, (uint32_t)(s3 & 0x3f)));
      m.set(hash3(worcxt2.Word(1), worcxt2.Word(2), word00 + (uint32_t)c1));
      uint32_t lv = worcxt2.LastIf(1, T1 & WT_Verb ? WT_Verb : WT_Noun);
      if (lv) m.set(hash3(lv, word00, (uint32_t)c1)); else m.set(0);
    }
  }
  {  // cmC2[6]
    ContextMap& m = cmC2[6];
    if (mm.isMatch > 61) m.sets();
    else m.set((uint32_t)((s2 & 15) << 16) | (t[2] & 0xffff));
  }
  {  // cmC2[7]
    ContextMap& m = cmC2[7];
    if (esc) m.set(u1);
    else if (fcx == kLBrace) m.set(0);
    else m.set(indirectBrByte);
  }
  {  // cmC2[8]
    ContextMap& m = cmC2[8];
    if (skipM1) { m.sets(); m.sets(); m.sets(); }
    else {
      m.set(hash3(indirectBrByte & 0x7ff, (uint32_t)((s4 >> 4) & 0xfff), (uint32_t)BF));
      m.set(hash3((uint32_t)(s3R & 0x3fffffff), (uint32_t)(s2 & 3), 0x88u));
      m.set(hash3((uint32_t)fcx, (uint32_t)(s3R & 0x3ffff), (uint32_t)BF + 0x100u));
    }
    if (http) m.sets(); else m.set(hash3(c4 & 0xffffff, (uint32_t)((s2 >> 6) & 0xff), 0x8484u));
  }
  // ---- line, column, list and table contexts (cmC[0], article-local)
  {
    ContextMap& m = cmC[0];
    if (esc) { for (int i = 0; i < 6; i++) m.sets(); }
    else {
      const bool skip13 = fcx == '[';
      if (isParagraph) {
        if (skip13) m.sets(); else m.set(worcxt.fword * 3191u + (uint32_t)(s2 & 3));
        m.set(h + lineFirstWord * 89u);
        if (skip13) m.sets(); else m.set(word0 * 53u + (uint32_t)c1 + (uint32_t)BF + PStateH * 0x9E37u);
      } else {
        if (skip13) m.sets(); else m.set(hash3((uint32_t)above, (uint32_t)(s3 & 0x3f), (uint32_t)(col << 2 | (s2 & 3))));
        m.set(h + lineFirstWord * 89u);
        if (skip13) m.sets();
        else m.set(hash5((uint32_t)above, (uint32_t)c1, (uint32_t)(col + numlen0 + BF), (uint32_t)above1));
      }
      if (lfc == '*') {
        m.set(hash3(word0, (uint32_t)fcx, (uint32_t)BF));
        m.set((uint32_t)c1 + 0x7777u);
        m.set(word0 + PStateH * 0x3779u);
      } else {
        m.set(hash3((uint32_t)CL.a2[aboveCell], (uint32_t)fcx, (uint32_t)BF + 0x200u));
        m.set(hash3((uint32_t)aboveCell, (uint32_t)c1, 0x201u));
        m.set(word0 + (uint32_t)CL.a2[aboveCell] * 0x1001u + 0x202u);
      }
    }
    if (isMath) m.sets();
    else m.set(((indirectByte >> 8) & 255) + 13621u * W1 + (uint32_t)c1);
  }
  {  // cmC[2]
    ContextMap& m = cmC[2];
    m.set(hash3((uint32_t)c1, indirectByte >> 2, (uint32_t)fc));
    m.set(hash3(c4 & 0xffff, (uint32_t)(c2 == c3), 0x22u));
  }
  {  // cmC4[0]
    ContextMap& m = cmC4[0];
    if (skipM1) { m.sets(); m.sets(); }
    else {
      m.set(hash5((uint32_t)lfc, (uint32_t)fcx, (uint32_t)(s3 & 0x3f), (uint32_t)br));
      m.set(hash3((uint32_t)lfc, c4 & 0xffffff, 0x40u));
    }
  }
  {  // cmC4[1]
    ContextMap& m = cmC4[1];
    m.set(hash3((uint32_t)(s2 & 3), word00 * 11u, 0x41u));
    m.set(c4 & 0xffff);
    m.set(hash3((uint32_t)fc, (uint32_t)c1, (uint32_t)(s2 & 3) + 0x42u));
  }
  {  // cmC4[2]
    ContextMap& m = cmC4[2];
    m.set(hash3((uint32_t)(s2 & 15), (uint32_t)(s3 & 7), 0x43u));
    m.set(hash3((uint32_t)c1, c1 == ' ' ? (uint32_t)col : 0u, (uint32_t)(s2 & 15) + 0x44u));
    if (isCategory) m.sets(); else m.set(wt4prev * 191u + word0);
    if (spaceLine) m.sets();
    else if (esc) m.set(u2);
    else m.set(7553u * W1 + 89u * word0);
  }
  {  // cmC4[4]
    ContextMap& m = cmC4[4];
    if (spaceLine) m.sets();
    else m.set(hash5((uint32_t)c1, (uint32_t)((s3 >> 3) & 7), (uint32_t)((s3 >> 9) & 7), (uint32_t)((s3 >> 15) & 7), 0x45u));
    m.set(worcxt.fword * 11u + (uint32_t)BF);
    m.set((uint32_t)c1 + word0 + (uint32_t)number0 * 191u);
    m.set(hash5(c4 & 0xffff, (uint32_t)fcx, (uint32_t)fc, 0x46u));
    m.set(hash3((uint32_t)(s3R & 0xfff), (uint32_t)((s2 >> 2) & 0x3f), 0x47u));
    m.set(h + PStateH * 0x5bd1e995u);
  }
  {  // cmC4[3]
    ContextMap& m = cmC4[3];
    m.set(hash3(s3w, (uint32_t)(s2 & mask2), 0x48u));
    if (tailFlag) m.sets(); else m.set(x4);
  }
  {  // cmC2[9]
    ContextMap& m = cmC2[9];
    m.set(257u * lastStem + (uint32_t)fcx + 193u * s3w);
    m.set(hash5((uint32_t)fc, (uint32_t)(s2R & 0xfff), (uint32_t)c1, 0x49u));
    m.set(hash5((x4 >> 8) & 0xffff, (uint32_t)br, (uint32_t)fcx, 0x4au));
    if (inLinkFc && linkword) m.set(linkword);
    else if (isMath) m.sets();
    else if (senword) m.set(senword * 1471u + (uint32_t)c1);
    else if (html) m.sets();
    else m.set(0);
  }
  {  // cmC2[10]
    ContextMap& m = cmC2[10];
    m.set(indirectByte);
    m.set(hash5((indirectByte >> 8) & 0xffff, (uint32_t)(s2 & mask2 & 0xf), (uint32_t)(s3 & 0xfff), 0x4bu));
    m.set(hash3((x4 >> 16) & 0xffff, (uint32_t)(s2 & 0xff), 0x4cu));
    m.set(hash5((uint32_t)c1, c1 > 127 ? (uint32_t)((s2 >> 2) & 3) + 8u : (uint32_t)BF, (indirectWord >> 16) & 0xff, 0x4du));
    if (isMath) m.sets(); else m.set(hash5((uint32_t)fcx, (uint32_t)BF, c4 & 0xffff, (uint32_t)(s2 & 0xff)));
    m.set(hash5(indirectWord >> 16, (uint32_t)((s2 >> 2) & 0xf), (uint32_t)(s3 & 0x1ff), 0x4eu));
  }
  {  // cmC2[11]
    ContextMap& m = cmC2[11];
    m.set(hash5((uint32_t)(words << 8 | spaces), (uint32_t)(s2 & 0xf), (uint32_t)((s3R >> 3) & 0x1ff), isParagraph ? 1u : 0u));
    m.set(hash3((uint32_t)c1, (uint32_t)((s3 >> 3) & 0x1fffff), 0x4fu));
    m.set(hash3((uint32_t)(s2R & 0x0fffffffu), (uint32_t)BF, 0x50u));
    if (inLt) m.sets(); else m.set(hash5((indirectByte >> 8) & 255, (uint32_t)((s2R >> 2) & 0x3ffff), (uint32_t)br, 0x51u));
    if (inLt || (inLinkFc && lfc == kCapital)) m.sets();
    else m.set(hash3(indirectWord0Pos, (indirectByte >> 16) & 255, 0x52u));
  }
  {  // cmC2[12]
    ContextMap& m = cmC2[12];
    if (inLt || isCategory) m.sets(); else m.set(x4 & 0x80F0F0FFu);
    if (inLt) m.set(h + worcxt3.Word(1) * 4187u + worcxt3.Word(2) * 176861u);
    else if (isParagraph) {
      if (esc || http || braceLine || isMath || isPre) m.sets();
      else m.set(h + W1 * 4187u + W3 * 176861u);
    } else {
      if (http || html || isCategory) m.sets();
      else if (col >= 31) m.set(hash3(c4 & 0xffff, 0x53u));
      else m.set(hash5((uint32_t)above, (uint32_t)above1, c4 & 0xffff, 0x54u));
    }
  }
  const bool skip13 = braceLine || http || html || isCategory || spaceLine || isPre || c1 == '&' || inLt || isMath || firstCol;
  {  // cmC2[13]
    ContextMap& m = cmC2[13];
    if (skip13) { m.sets(); m.sets(); }
    else if (esc) { m.set(u2); m.set(u3); }
    else {
      m.set(W1 * 122093u - word0 * 53u + W2);
      m.set(h + W2 * 4187u + W3 * 176861u);
    }
  }
  {  // cmC[3]
    ContextMap& m = cmC[3];
    m.set(hash5((uint32_t)(s3R & 7), (uint32_t)(s2 & 3), (uint32_t)fc, (uint32_t)BF));
    uint32_t b = linkword ? linkword : word0 ? word0 : numLabel;
    m.set(b * 3301u + (uint32_t)number0 * 3191u);
  }
  {  // cmC2[14]
    ContextMap& m = cmC2[14];
    if (skip13 || skipM1) m.sets();
    else {
      // classes up to two words back: the s3R fields since the second-last word
      uint64_t mk = mask3 ? 0x1ff : 0x3f;
      m.set((uint32_t)BF + W2 * (uint32_t)((s3R & mk) + 1) + (T1 & 0x1ff));
    }
  }
  cmC2[15].set(hash5((uint32_t)BF, (uint32_t)fc, (uint32_t)(s3R & 0xfff), 0x55u));
  {  // cmC[4]
    ContextMap& m = cmC[4];
    uint32_t q = qocxt.top ? qocxt.combined() : brcxt.combined() | 0x10000u;
    m.set(hash3(q, (uint32_t)c1, 0x56u));
  }
  cmC[5].set(hash5((uint32_t)fcx, (uint32_t)c1, (uint32_t)((s2 >> 2) & 3), (uint32_t)(br | brcxt.below() << 8)));
  cmC2[16].set(worcxt.fword * 83u + 11u * (uint32_t)(s2 & 0xf) + (uint32_t)br);
  {  // cmC2[17]
    ContextMap& m = cmC2[17];
    if (firstCol || spaceLine || inLt || tailFlag || tableMode) m.sets();
    else m.set(worcxt1.Word(1) * 53u + worcxt1.Word(2) * 11u + h + (lastWT & 15));
    if (skipM1 || tailFlag) m.sets();
    else m.set(lastVerbSent + W1 * 83u + h);
  }
  {  // cmC2[19]
    ContextMap& m = cmC2[19];
    if ((lfc == kCapital || lfc == '*' || lfc == '\'') && !inLt) m.set(h + worcxt0.Word0(3) + worcxt0.Word0(4));
    else m.sets();
  }
  cmC4[6].set(h + (T1 & 0x1ff) + worcxt1.Word(1));
  {  // cmC4[7]
    ContextMap& m = cmC4[7];
    if (spaceLine || tailFlag) { for (int i = 0; i < 4; i++) m.sets(); }
    else if (esc) { m.set(u1); m.set(u2); m.set(u3); m.sets(); }
    else {
      m.set(worcxt1.Word(1) + word00);
      m.set(W2 + word0 * 191u + (uint32_t)(s3R & 0x3f));
      m.set(word0 * 191u + (uint32_t)(s3R & 0x3f));
      m.set((indirectWord0Pos & 0xffff) * 191u + word0 + (uint32_t)(s3R & 0x3f));
    }
  }
  {  // cmC4[8]
    ContextMap& m = cmC4[8];
    if (spaceLine || inLt) { m.sets(); m.sets(); }
    else {
      m.set(hash3(h, worcxt0.Word0(1), 0x57u));
      m.set(hash3(worcxt1.Word(1), worcxt1.Word(2), h));
    }
  }
  // ---- sentence prediction (cmC2[18])
  {
    ContextMap& m = cmC2[18];
    const int n = worcxt.count();
    const WordsList *r1, *r2, *r3;
    if (lfc == '*') { r1 = &sencxt.Sentence(1); r2 = &sencxtL.Sentence(2); r3 = &sencxt.Sentence(1); }
    else if (tableMode) { r1 = &sencxtT.Sentence(2); r2 = &sencxtT.Sentence(4); r3 = &sencxtT.Sentence(6); }
    else { r1 = &sencxt.Sentence(1); r2 = &sencxt.Sentence(2); r3 = &sencxt.Sentence(3); }
    auto nearest = [](const WordsList& l, int at, uint32_t mask) -> uint32_t {
      for (int k = at < l.n ? at : l.n - 1; k >= 0; k--) if (l.TypeR(k) & mask) return l.WordR(k);
      return 0;
    };
    if (simDirty) {
      simDirty = false;
      const WordsList& so = sencxt.Similar(worcxt, n);
      simNoun = nearest(so, n, WT_Noun);
      simVerb = nearest(so, n, WT_Verb);
      const SentenceStore& st = lfc == '*' ? sencxtL : tableMode ? sencxtT : lfc == '[' ? sencxtCL : sencxt;
      const WordsList& sx = (&st == &sencxt) ? so : st.Similar(worcxt, n);
      simX1 = n == 0 ? r3->WordR(0) : sx.WordR(n);
      simCL = lfc == '[' ? sencxtCL.Similar(worcxt, n).WordR(n) : 0;
    }
    const uint32_t lastWordMT = nearest(*r1, n, WT_Verb);
    uint32_t xword;
    if (!isParagraph) {
      if (lfc == '*') xword = sencxtL.Sentence(1).WordR(n);
      else if (lfc == '[') xword = simCL;
      else xword = r2->WordR(n);
    } else {
      xword = nearest(*r1, n, WT_Noun);
    }
    const uint32_t xword1 = simX1;
    m.set(word00 * 1471u + r1->WordR(n) + lastWordMT + 191u * (uint32_t)(s3 & 0x1ff) + (uint32_t)BF);
    m.set(word00 * 1471u + xword + 191u * (uint32_t)(s3R & 0x1ff) + (uint32_t)BF + 0x777u);
    m.set(word0 * 83u + worcxt1.Word(1) + xword1 * 191u);
    m.set(h + W2 * 83u + xword1 * 53u + (uint32_t)(s3 & 0x1ff) + (uint32_t)FC + 191u * (indirectBrByte & 0x7ff));
    m.set(h + simVerb + simNoun * 3u + linkword + (uint32_t)fcx);
  }
  {  // cmC2[20]
    ContextMap& m = cmC2[20];
    if (spaceLine || inLt) { m.sets(); m.sets(); m.sets(); }
    else {
      m.set(hash5(wt3cxt, word0, (uint32_t)(s3 & 0x3f), 0x58u));
      m.set(hash5(wt3cxt, worcxt2.Word(1), (uint32_t)(s3 & 0x1ff), 0x59u));
      m.set(hash5(wt3cxtW, word0, (uint32_t)(s3 & 0x3f), 0x5au));
    }
  }
  {  // cmCR[0..2]
    if (br == '[') cmCR[0].set(W1 + word0);
    else if (http) cmCR[0].sets();
    else cmCR[0].set(0);
    cmCR[1].set(hash5((uint32_t)fcx, (uint32_t)(s3 & 7), (uint32_t)br, 0x5bu));
    cmCR[2].set(hash5(W1, (uint32_t)((s2 >> 2) & 0x3f), (uint32_t)c1, 0x5cu));
  }
  // ---- sparse / indirect skip contexts (cmcr)
  if (K.ctxAlt >= 3 && dictN) {  // round-2 candidates in cmcr[0..2]
    const uint32_t pn1 = nxt1[(W1 * 0x9E3779B1u) >> 16], pn2 = nxt2[hash3(W2, W1, 0x7123u) >> 16];
    cmcr[0].set(hash3(pn1, word0, 0x7301u));
    cmcr[0].set(hash3(pn2, word0, 0x7302u));
    ContextMap& q = cmcr[1];
    if (K.ctxAlt >= 4) {  // more section contexts instead of the template fields
      q.set(hash5(secTop, secSub, (uint32_t)lfc, c4 & 0xffffff, 0x7331u));
      q.set(hash5(secTop, W1, word0, (uint32_t)(s3R & 0x1ff), 0x7332u));
      q.set(hash5(secH, W2, W1, word0, 0x7333u));
    } else if (tplSt == 3) {
      q.set(hash3(tplKey, tplVal, 0x7311u));
      q.set(hash5(tplKey, word0, W1, (uint32_t)c1, 0x7312u));
    } else if (tplSt == 2) {
      q.set(hash3(tplName, tplAcc, 0x7313u));
      q.set(hash5(tplName, tplPrevKey, tplAcc, 0x7314u));
    } else if (tplSt == 1) {
      q.set(hash3(tplAcc, 0x7315u));
      q.sets();
    } else { q.sets(); q.sets(); }
    if (K.ctxAlt < 4) {
      if (tplSt >= 2) q.set(hash3(tplName, (uint32_t)(c4 & 0xffffff), 0x7316u));
      else q.sets();
    }
    ContextMap& r = cmcr[2];
    r.set(hash5(secH, (uint32_t)lfc, (uint32_t)(c4 & 0xffff), 0x7321u));
    r.set(hash5(secH, word0, W1, 0x7322u));
    r.set(hash5(secH, (uint32_t)lfc, (uint32_t)col, lineFirstWord, (uint32_t)c1));
    if (K.ctxAlt >= 5) {
      const int lw = lineWords & 31;
      const uint32_t pw = lineW[lineWCur ^ 1][lw], pw1 = lineW[lineWCur ^ 1][(lw + 1) & 31];
      cmcr[3].set(hash5((uint32_t)lw, (uint32_t)lfc, word0, 0x7341u));
      cmcr[3].set(hash5((uint32_t)lw, (uint32_t)lfc, W1, word0, 0x7342u));
      cmcr[3].set(hash5((uint32_t)lw, (uint32_t)lfc, c4 & 0xffff, (uint32_t)col, 0x7343u));
      cmcr[4].set(hash5(pw, word0, (uint32_t)lfc, 0x7351u));
      cmcr[4].set(hash5(pw, pw1, word0, 0x7352u));
      cmcr[4].set(hash5(pw, W1, word0, 0x7353u));
      cmcr[5].set(hash3(titleH, word0, 0x7361u));
      cmcr[5].set(hash5(titleH, W1, word0, 0x7362u));
      cmcr[5].set(hash5(titleH, secTop, word0, (uint32_t)lfc, 0x7363u));
      if (K.ctxAlt >= 7) {  // the article's kind (first template's name)
        cmcr[6].set(hash3(artTpl, word0, 0x7374u));
        cmcr[6].set(hash5(artTpl, W1, word0, 0x7375u));
        cmcr[6].set(hash5(artTpl, secTop, (uint32_t)lfc, word0, 0x7376u));
      } else {
        const uint32_t pp = nxt1[(pn1 * 0x9E3779B1u) >> 16];
        cmcr[6].set(hash3(pp, word0, 0x7371u));
        cmcr[6].set(hash5(pn1, W1, word0, 0x7372u));
        cmcr[6].set(hash5(pn1, pn2, word0, 0x7373u));
      }
    }
    if (K.ctxAlt >= 6) {  // more title contexts in cmcr[7], cmcr[8]
      cmcr[7].set(hash3(titleH, c4 & 0xffffff, 0x7381u));
      cmcr[7].set(hash5(titleH, W2, W1, word0, 0x7382u));
      cmcr[7].set(hash5(titleH, (uint32_t)lfc, lineFirstWord, word0, 0x7383u));
      cmcr[8].set(hash3(titleWL, word0, 0x7391u));
      cmcr[8].set(hash5(titleWL, W1, word0, 0x7392u));
      cmcr[8].set(hash3(titleWF, word0, 0x7393u));
    }
    for (int i = 0; i < 8; i++) {  // cmcr[3..8] as before (cmcr[1..2]'s keys are dropped)
      if (i < 2 || (K.ctxAlt == 5 && i < 6) || K.ctxAlt >= 6) continue;
      ContextMap& m = cmcr[i + 1];
      const uint32_t k = last3[i];
      const bool nested = lfc == '*' && pos > lineStart + 1 && buf[(lineStart + 1) & BUFMASK] == '*';
      m.set(hash5((uint32_t)BF + (nested ? 0u : word0 * 191u), k, deccode >> 2, (uint32_t)i));
      m.set(hash5((uint32_t)BF, (uint32_t)(s5 & 0x7fff), k & 0xffff, (uint32_t)i + 0x10u));
      m.set(hash5((uint32_t)BF, (uint32_t)(s3 & 7) << 16 | (k & 0xff) | ((k >> 16) & 0xff) << 8, (uint32_t)lfc, (uint32_t)i + 0x20u));
    }
    last3[CL.a3[c2]] = c4 & 0xffffff;
  } else
  {
    ContextMap& m = cmcr[0];
    m.set(hash5(indirectBrByte, (uint32_t)c3 << 24, (uint32_t)indirect2[c1], 0x5du));
    m.set(hash5(indirectBrByte, (uint32_t)c3, (uint32_t)indirect3[(c2 << 8) | c1], (uint32_t)lfc));
    const bool nested = lfc == '*' && pos > lineStart + 1 && buf[(lineStart + 1) & BUFMASK] == '*';
    for (int i = 0; i < 8; i++) {
      ContextMap& q = cmcr[i + 1];
      const uint32_t k = last3[i];
      q.set(hash5((uint32_t)BF + (nested ? 0u : word0 * 191u), k, deccode >> 2, (uint32_t)i));
      q.set(hash5((uint32_t)BF, (uint32_t)(s5 & 0x7fff), k & 0xffff, (uint32_t)i + 0x10u));
      q.set(hash5((uint32_t)BF, (uint32_t)(s3 & 7) << 16 | (k & 0xff) | ((k >> 16) & 0xff) << 8, (uint32_t)lfc, (uint32_t)i + 0x20u));
    }
    last3[CL.a3[c2]] = c4 & 0xffffff;
  }
  for (int i = 0; i < 4; i++) {
    ContextMap& m = cmcr2[i];
    const uint32_t k = wtab[(BF << 4) | (int)((s2 >> (2 * i)) & 15)];
    m.set(k + (uint32_t)i * 0x9E3779B1u);
    m.set(k + h + (uint32_t)i);
    m.set(k + W1 * 0x2545u + (uint32_t)i);
  }
  if (word0) wtab[(BF << 4) | (int)((s2 >> 2) & 15)] = word0;
  // ---- numbers, dates, links
  {
    ContextMap& m = cmNum;
    const bool active = numlen0 > 0 || (numbers & 2);
    if (!active) { m.sets(); m.sets(); m.sets(); }
    else {
      const uint32_t wl = W1 + 31u * W2;
      m.set(hash5(wl, (uint32_t)(numlen0 << 5 | numlen1), (uint32_t)(numbers & 0xf), 0x60u));
      m.set(hash5((uint32_t)number1, (uint32_t)(numlen0 << 5 | numlen1), (uint32_t)number0, 0x61u));
      int dig = 16;
      if (numlen0 < numlen1) {
        uint64_t v = number1;
        for (int k = 0; k < numlen1 - numlen0 - 1; k++) v /= 10;
        dig = (int)(v % 10);
      }
      m.set(hash5(wl, (uint32_t)(dig << 5 | numlen0), (uint32_t)numlen1, 0x62u));
    }
  }
  {
    ContextMap& m = cmNumDate;
    const bool active = num.dp > 0 || (bytesSinceWord <= 3 && !wordOpen);
    if (!active) { for (int i = 0; i < 4; i++) m.sets(); }
    else {
      const uint32_t dp = (uint32_t)num.dp;
      m.set(hash3(0xD161u, (uint32_t)num.month * 32u + dp, (inLinkFc ? 256u : 0u) + (uint32_t)c1));
      m.set(hash3(0xD162u, (uint32_t)num.year, dp * 256u + (uint32_t)c1));
      m.set(hash3(0xD164u, (uint32_t)num.rankClass * 32u + dp, (uint32_t)c1));
      m.set(hash3(hash3(0xD165u, (uint32_t)num.lineNum, dp), (uint32_t)c1));
    }
  }
  {
    ContextMap& m = cmLink;
    bool active = false;
    if (inLinkTrack && linkPipePos) {
      uint32_t tl = linkPipePos - 1 - linkStartPos;  // target length
      uint32_t off = pos - linkPipePos;              // bytes into the display text
      if (tl >= 2 && tl <= 200 && off <= 63) {
        active = true;
        int tb = off < tl ? buf[(linkStartPos + off) & BUFMASK] : 0;
        int tn = off + 1 < tl ? buf[(linkStartPos + off + 1) & BUFMASK] : 0;
        m.set(hash3(0x4C31u, (uint32_t)tb, off > 31 ? 31u : off));
        m.set(hash3(0x4C32u, (uint32_t)tb, (uint32_t)tn));
      }
    }
    if (!active) { m.sets(); m.sets(); }
  }

  // after the contexts: newest worcxt0 entry re-entered with a line feed as following byte
  if (wshift || c1 == 10) worcxt0.setLastAfter(10);
  for (int i = 0; i < nmaps; i++)
    if (maps[i]->nset != maps[i]->nslots) fatal(3);  // slot count of a map's contexts
  if (K.skipMaps)  // ablation knob SKIPMAP
    for (int i = 0; i < nmaps; i++)
      if ((K.skipMaps >> i) & 1)
        for (int k = 0; k < maps[i]->nslots; k++) maps[i]->slot[k].nskip = 1;
}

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

