// fxcm_stem.cpp - modified Porter2 stemmer (SPEC ch. 8).
//
// The spec describes the paq8px-derived stemmer of fxcm in great detail, including many
// letter-specific "repair" heuristics.  This is a clean implementation of Porter2 with the
// spec's additions that matter for context quality: prefix removal, superlatives, n't,
// "hood", "less", the two exception lists, the type tagging of every step and the closed
// word lists.  The finer e-restoration heuristics of step 1b are replaced by the standard
// Porter2 rules (decision: the stem hash is only a context; exact equality with the
// original is neither possible nor required).
#include "fxcm_stem.h"
#include <cstring>

namespace fxcm {

namespace {

struct W {
  char* s;
  int n;       // current end
  int r1, r2;
  uint32_t type;
};

inline bool isVowel(char c) { return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y'; }
inline bool isV(const W& w, int i) { return isVowel(w.s[i]); }  // 'Y' (marked) is a consonant

bool endsWith(const W& w, const char* suf) {
  int l = (int)std::strlen(suf);
  if (w.n <= l) return false;  // strictly longer
  return std::memcmp(w.s + w.n - l, suf, l) == 0;
}
bool endsWithEq(const W& w, const char* suf) {
  int l = (int)std::strlen(suf);
  if (w.n < l) return false;
  return std::memcmp(w.s + w.n - l, suf, l) == 0;
}
bool inR(int r, const W& w, const char* suf) {
  int l = (int)std::strlen(suf);
  return w.n > 1 && r <= w.n - l;
}
bool eq(const W& w, const char* t) {
  int l = (int)std::strlen(t);
  return w.n == l && std::memcmp(w.s, t, l) == 0;
}
void replaceEnd(W& w, const char* suf, const char* rep) {
  int l = (int)std::strlen(suf), m = (int)std::strlen(rep);
  w.n -= l;
  std::memcpy(w.s + w.n, rep, m);
  w.n += m;
}
bool hasVowelBefore(const W& w, int end) {
  for (int i = 0; i < end; i++) if (isV(w, i)) return true;
  return false;
}
int regionStart(const W& w, int from) {
  for (int i = from + 1; i < w.n; i++)
    if (!isV(w, i) && isV(w, i - 1)) return i + 1;
  return w.n;
}
bool shortSyllableAt(const W& w, int end) {  // syllable ending at index end-1
  if (end == 2) return isV(w, 0) && !isV(w, 1);
  if (end < 3) return false;
  char c = w.s[end - 1];
  return !isV(w, end - 3) && isV(w, end - 2) && !isV(w, end - 1) && c != 'w' && c != 'x' && c != 'Y';
}
bool shortWord(const W& w) { return w.r1 >= w.n && shortSyllableAt(w, w.n); }
bool isDouble(const W& w) {
  if (w.n < 2) return false;
  char c = w.s[w.n - 1];
  if (c != w.s[w.n - 2]) return false;
  return c == 'b' || c == 'd' || c == 'f' || c == 'g' || c == 'm' || c == 'n' || c == 'p' || c == 'r' || c == 't';
}
bool validLi(char c) {
  return c == 'c' || c == 'd' || c == 'e' || c == 'g' || c == 'h' || c == 'k' || c == 'm' || c == 'n' || c == 'r' || c == 't';
}

// Packed string blobs (zero 64-bit pointer tables in .data).
// Entry format for rule blobs: key '\0' rep '\0', parallel uint32_t type array.
const char kExc1P[] =
    "skis\0ski\0skies\0sky\0dying\0die\0lying\0lie\0tying\0tie\0idly\0idle\0"
    "gently\0gentle\0ugly\0ugli\0early\0earli\0only\0onli\0singly\0singl\0"
    "sky\0sky\0news\0news\0howe\0howe\0atlas\0atlas\0cosmos\0cosmos\0"
    "bias\0bias\0andes\0andes\0texas\0texas\0";
const uint32_t kExc1T[] = {
    WT_Noun | WT_Plural, WT_Noun | WT_Plural, WT_PresentParticiple, WT_PresentParticiple,
    WT_PresentParticiple, WT_AdverbOfManner, WT_AdverbOfManner, WT_Adjective,
    WT_Adjective | WT_AdverbOfManner, 0, WT_AdverbOfManner, WT_Noun, WT_Noun,
    0, WT_Noun, WT_Noun, WT_Noun, WT_Noun | WT_Plural, WT_Noun};
const char kExc2P[] = "inning\0outing\0canning\0herring\0earring\0proceed\0exceed\0succeed\0";
const uint32_t kExc2T[] = {WT_Noun, WT_Noun, WT_Noun, WT_Noun, WT_Noun, WT_Verb, WT_Verb, WT_Verb};

const char kStep2P[] =
    "ization\0ize\0ational\0ate\0ousness\0ous\0iveness\0ive\0fulness\0ful\0"
    "tional\0tion\0lessli\0less\0biliti\0ble\0entli\0ent\0ation\0ate\0"
    "alism\0al\0aliti\0al\0fulli\0ful\0ousli\0ous\0iviti\0ive\0"
    "enci\0ence\0anci\0ance\0abli\0able\0izer\0ize\0ator\0ate\0"
    "alli\0al\0bli\0ble\0";
const uint32_t kStep2T[] = {
    WT_Suffix, WT_Suffix | WT_Adjective, WT_Suffix, WT_Suffix, WT_Suffix,
    WT_Suffix | WT_Adjective, WT_AdverbOfManner, WT_AdverbOfManner | WT_Noun | WT_Suffix,
    WT_AdverbOfManner, WT_Suffix, 0, WT_Noun | WT_Suffix, WT_AdverbOfManner,
    WT_AdverbOfManner, WT_Noun | WT_Suffix, 0, 0, WT_AdverbOfManner, 0, 0,
    WT_AdverbOfManner, WT_AdverbOfManner};

const char kStep3P[] =
    "ational\0ate\0tional\0tion\0alize\0al\0icate\0ic\0iciti\0ic\0"
    "ical\0ic\0ful\0\0ness\0\0";
const uint32_t kStep3T[] = {
    WT_Suffix | WT_Adjective, WT_Suffix | WT_Adjective, 0, 0, WT_Noun | WT_Suffix,
    WT_Suffix | WT_Adjective, WT_AdjectiveFull, WT_Suffix};

const char kStep4P[] =
    "al\0\0ance\0\0ence\0\0er\0\0ic\0\0able\0\0ible\0\0ant\0\0"
    "ement\0\0ment\0\0ent\0\0ou\0\0ism\0\0ate\0\0iti\0\0ous\0\0"
    "ive\0\0ize\0\0sion\0s\0tion\0t\0";
const uint32_t kStep4T[] = {
    WT_Suffix | WT_Adjective, WT_Suffix, WT_Suffix, 0, WT_Suffix | WT_Adjective,
    WT_Suffix, WT_Suffix, WT_Suffix, 0, 0, WT_Suffix, 0, 0, 0,
    WT_Suffix | WT_Noun, WT_Suffix | WT_Adjective, WT_Suffix, 0, WT_Suffix, WT_Suffix};

const char LMale[] = "he\0him\0his\0himself\0man\0men\0boy\0husband\0actor\0";
const char LFemale[] = "she\0her\0herself\0woman\0women\0girl\0wife\0actress\0";
const char LArticle[] = "a\0an\0the\0";
const char LConj[] = "for\0and\0nor\0but\0or\0yet\0so\0than\0as\0that\0if\0when\0"
                     "because\0while\0where\0after\0though\0whether\0before\0"
                     "although\0like\0once\0unless\0now\0except\0";
const char LAdpos[] = "in\0during\0at\0on\0since\0until\0above\0across\0against\0"
                      "along\0among\0around\0behind\0below\0beneath\0beside\0"
                      "between\0by\0down\0from\0into\0near\0of\0off\0to\0"
                      "toward\0under\0upon\0with\0within\0";
const char LConjAdv[] = "also\0thus\0";
const char LVerb[] = "has\0had\0have\0was\0were\0may\0might\0must\0shall\0should\0"
                     "can\0could\0will\0would\0is\0am\0are\0be\0being\0been\0"
                     "do\0does\0did\0";
const char LNumber[] = "one\0two\0three\0four\0five\0six\0seven\0eight\0nine\0ten\0"
                       "twenty\0thirty\0forty\0fifty\0sixty\0seventy\0eighty\0"
                       "ninety\0hundred\0thousand\0million\0";
const char LPronoun[] = "me\0myself\0mine\0my\0we\0us\0ourselves\0ours\0our\0you\0"
                        "yourself\0yours\0your\0thou\0thee\0thyself\0thine\0thy\0"
                        "yourselves\0he\0him\0himself\0his\0she\0her\0herself\0"
                        "hers\0it\0itself\0its\0they\0them\0themself\0themselves\0"
                        "theirs\0their\0one\0oneself\0one's\0who\0whom\0whose\0"
                        "what\0which\0";

bool inList(const W& w, const char* p) {
  for (; *p; p += std::strlen(p) + 1) if (eq(w, p)) return true;
  return false;
}

uint32_t hashStem(const W& w) {
  uint32_t h = 0xb0a710adu;
  for (int i = 0; i < w.n; i++) {
    char c = w.s[i] == 'Y' ? 'y' : w.s[i];
    h = h * 8416u + (uint8_t)c;
  }
  return h;
}

void step1b(W& w) {
  static const char* const suf[] = {"eedly", "eed", "ed", "edly", "ing", "ingly"};
  // longest match first among the six
  static const int order[] = {0, 5, 3, 4, 1, 2};  // eedly, ingly, edly, ing, eed, ed
  for (int oi = 0; oi < 6; oi++) {
    int k = order[oi];
    if (!endsWithEq(w, suf[k])) continue;
    int l = (int)std::strlen(suf[k]);
    if (k <= 1) {
      if (inR(w.r1, w, suf[k])) {
        w.n -= (k == 0) ? 3 : 1;  // eedly -> ee, eed -> ee
        w.type |= (k == 0) ? WT_AdverbOfManner : WT_PastTense;
      }
      return;
    }
    if (!hasVowelBefore(w, w.n - l)) return;
    w.n -= l;
    if (k == 2) w.type |= WT_PastTense;
    else if (k == 3) w.type |= WT_PastTense | WT_AdverbOfManner;
    else if (k == 4) w.type |= WT_PresentParticiple;
    else w.type |= WT_PresentParticiple | WT_AdverbOfManner;
    if (endsWithEq(w, "at") || endsWithEq(w, "bl") || endsWithEq(w, "iz")) w.s[w.n++] = 'e';
    else if (isDouble(w)) w.n--;
    else if (shortWord(w)) w.s[w.n++] = 'e';
    return;
  }
}

}  // namespace

int getWT(uint32_t t) {
  if (!t) return 15;
  if (t & WT_Verb) return 1;
  if (t & WT_Noun) return 2;
  if (t & WT_Adjective) return 3;
  if (t & WT_Male) return 4;
  if (t & WT_Female) return 5;
  if (t & WT_Article) return 6;
  if (t & WT_Conjunction) return 7;
  if (t & WT_Adposition) return 8;
  if (t & WT_ConjunctiveAdverb) return 9;
  if (t & WT_AdverbOfManner) return 11;
  if (t & WT_Suffix) return 12;
  if (t & WT_Prefix) return 13;
  if (t & WT_Plural) return 10;
  if (t & WT_Pronoun) return 2;
  return 14;
}

// Spec: first match with "any shared bit" in the order Verb, Noun, ... which makes the
// composite classes (PastTense etc.) unreachable.  Decision: test the composites first with
// a full-flag match so that all 21 classes are reachable.
int getWT3(uint32_t t) {
  struct E { uint32_t f; int v; };
  static const E tab[] = {
      {WT_PastTense, 5}, {WT_PresentParticiple, 6}, {WT_AdjectiveSuperlative, 7},
      {WT_AdjectiveWithout, 8}, {WT_AdjectiveFull, 9}, {WT_Verb, 1}, {WT_Noun, 2},
      {WT_Adjective, 3}, {WT_Plural, 4}, {WT_AdverbOfManner, 10}, {WT_Suffix, 11},
      {WT_Prefix, 12}, {WT_Male, 13}, {WT_Female, 14}, {WT_Article, 15}, {WT_Conjunction, 16},
      {WT_Adposition, 17}, {WT_Number, 18}, {WT_Preposition, 19}, {WT_ConjunctiveAdverb, 20},
      {WT_Pronoun, 21},
  };
  for (const E& e : tab) if ((t & e.f) == e.f) return e.v;
  return 0;
}

uint32_t stemWord(char* letters, int& len, uint32_t& type, bool allowAux) {
  W w{letters, len, 0, 0, 0};
  // 1. apostrophes and trailing hyphen
  int lead = 0;
  while (lead < w.n && w.s[lead] == '\'') lead++;
  if (lead) {
    std::memmove(w.s, w.s + lead, w.n - lead);
    w.n -= lead;
    for (int k = 0; k < lead && w.n > 0 && w.s[w.n - 1] == '\''; k++) w.n--;
  }
  if (w.n > 0 && w.s[w.n - 1] == '-') w.n--;
  if (w.n <= 0) { len = 0; type = 0; return 0; }
  char orig[64];
  int olen = w.n < 63 ? w.n : 63;
  std::memcpy(orig, w.s, olen);

  auto drop = [&](int k) { std::memmove(w.s, w.s + k, w.n - k); w.n -= k; w.type |= WT_Prefix; };
  // 2. prefixes
  bool hy = std::memchr(w.s, '-', w.n) != nullptr;
  if (w.n > 5 && !std::memcmp(w.s, "irr", 3) && (w.s[3] == 'a' || w.s[3] == 'e')) drop(2);
  else if (w.n > 5 && !std::memcmp(w.s, "over", 4)) drop(4);
  else if (w.n > 6 && !std::memcmp(w.s, "under", 5)) drop(5);
  else if (w.n > 5 && !std::memcmp(w.s, "unn", 3)) drop(2);
  else if (!std::memcmp(w.s, "non", 3) && w.n > 3) {
    if (w.s[3] == '-' && w.n > 6) drop(4);
    else if (w.s[3] != '-' && w.n > 5) drop(3);
  } else if (w.n > 6 && !std::memcmp(w.s, "anti-", 5)) drop(5);
  else if (w.n > 5 && !std::memcmp(w.s, "dis-", 4)) drop(4);
  (void)hy;

  // 3. superlatives
  if (w.n > 4 && endsWithEq(w, "est") && !eq(w, "forest") && !eq(w, "interest")) {
    int save = w.n;
    w.n -= 3;
    char c = w.s[w.n - 1];
    bool keep = false;
    if (w.n >= 2 && c == w.s[w.n - 2] && c != 'r' && c != 'f' && c != 'l' && c != 's') { w.n--; keep = true; }
    else if (c == 'd' || c == 'k' || c == 'm' || c == 'y' || c == 'g' || c == 'h' || c == 'w') keep = true;
    else if (c == 'i') { w.s[w.n - 1] = 'y'; keep = true; }
    else if (c == 's' || c == 'l' || c == 'n' || c == 'r') keep = w.n > 3 && !isV(w, w.n - 2);
    if (keep && w.n >= 3) w.type |= WT_AdjectiveSuperlative;
    else w.n = save;
  }

  // 4. exception list 1
  {
    int idx = 0;
    for (const char* p = kExc1P; *p; ++idx) {
      const char* r = p + std::strlen(p) + 1;
      if (eq(w, p)) {
        int l = (int)std::strlen(r);
        std::memcpy(w.s, r, l);
        w.n = l;
        w.type |= kExc1T[idx];
        len = w.n;
        type = w.type;
        return hashStem(w);
      }
      p = r + std::strlen(r) + 1;
    }
  }

  // 5. y marking, regions
  if (w.s[0] == 'y') w.s[0] = 'Y';
  for (int i = 1; i < w.n; i++) if (w.s[i] == 'y' && isVowel(w.s[i - 1])) w.s[i] = 'Y';
  if (w.n >= 5 && (!std::memcmp(w.s, "gener", 5) || !std::memcmp(w.s, "arsen", 5))) w.r1 = 5;
  else if (w.n >= 6 && !std::memcmp(w.s, "commun", 6)) w.r1 = 6;
  else w.r1 = regionStart(w, 0);
  w.r2 = regionStart(w, w.r1);

  // 6. step 0
  if (endsWithEq(w, "'s'")) { w.n -= 3; w.type |= WT_Plural; }
  else if (endsWithEq(w, "'s")) { w.n -= 2; w.type |= WT_Plural; }
  else if (endsWithEq(w, "'")) { w.n -= 1; w.type |= WT_Plural; }

  // 7. step 1a
  if (endsWithEq(w, "sses")) { w.n -= 2; w.type |= WT_Plural; }
  else if (endsWithEq(w, "ied") || endsWithEq(w, "ies")) {
    bool d = w.s[w.n - 1] == 'd';
    w.n -= (w.n > 4) ? 2 : 1;
    w.type |= d ? WT_PastTense : WT_Plural;
  } else if (endsWithEq(w, "us") || endsWithEq(w, "ss")) {
  } else if (endsWith(w, "s") && hasVowelBefore(w, w.n - 2)) {
    w.n--;
    w.type |= WT_Plural;
  } else if (w.n > 4 && endsWithEq(w, "n't")) {
    if (eq(w, "can't")) w.n = 3;
    else if (eq(w, "ain't")) { std::memcpy(w.s, "am", 2); w.n = 2; }
    else if (eq(w, "won't")) { std::memcpy(w.s, "will", 4); w.n = 4; }
    else w.n -= 3;
    w.type |= WT_Prefix;
  } else if (w.n > 7 && endsWithEq(w, "hood")) {
    w.n -= 4;
  }

  // 8. exception list 2
  {
    int idx = 0;
    for (const char* p = kExc2P; *p; p += std::strlen(p) + 1, ++idx)
      if (eq(w, p)) {
        w.type |= kExc2T[idx];
        goto finish;
      }
  }

  // 9. step 1b
  step1b(w);
  // 10. step 1c
  if (w.n > 2 && (w.s[w.n - 1] == 'y' || w.s[w.n - 1] == 'Y') && !isV(w, w.n - 2)) w.s[w.n - 1] = 'i';

  // 11. step 2
  {
    bool done = false;
    int idx = 0;
    for (const char* p = kStep2P; *p; ++idx) {
      const char* r = p + std::strlen(p) + 1;
      if (endsWithEq(w, p)) {
        if (inR(w.r1, w, p)) { replaceEnd(w, p, r); w.type |= kStep2T[idx]; }
        done = true;
        break;
      }
      p = r + std::strlen(r) + 1;
    }
    if (!done) {
      if (endsWithEq(w, "logi") && inR(w.r1, w, "ogi")) { w.n--; }
      else if (endsWithEq(w, "li") && w.n > 2 && inR(w.r1, w, "li") && validLi(w.s[w.n - 3])) {
        w.n -= 2;
        w.type |= WT_AdverbOfManner;
      }
    }
  }
  // 12. step 3
  {
    bool done = false;
    int idx = 0;
    for (const char* p = kStep3P; *p; ++idx) {
      const char* r = p + std::strlen(p) + 1;
      if (endsWithEq(w, p)) {
        if (inR(w.r1, w, p)) { replaceEnd(w, p, r); w.type |= kStep3T[idx]; }
        done = true;
        break;
      }
      p = r + std::strlen(r) + 1;
    }
    if (!done) {
      if (endsWithEq(w, "ative") && inR(w.r2, w, "ative")) { w.n -= 5; w.type |= WT_Suffix; }
      else if (w.n > 5 && endsWithEq(w, "less")) { w.n -= 4; w.type |= WT_AdjectiveWithout; }
    }
  }
  // 13. step 4
  {
    int idx = 0;
    for (const char* p = kStep4P; *p; ++idx) {
      const char* r = p + std::strlen(p) + 1;
      if (endsWithEq(w, p)) {
        if (inR(w.r2, w, p)) {
          if (!std::strcmp(p, "ent") && w.n >= 4 && w.s[w.n - 4] == 'm') { w.n -= 3; break; }
          replaceEnd(w, p, r);
          w.type |= kStep4T[idx];
        }
        break;
      }
      p = r + std::strlen(r) + 1;
    }
  }
  // 14. step 5
  if (w.n > 0 && w.s[w.n - 1] == 'e' && !eq(w, "here")) {
    if (inR(w.r2, w, "e")) w.n--;
    else if (inR(w.r1, w, "e") && !shortSyllableAt(w, w.n - 1)) w.n--;
  } else if (w.n > 1 && w.s[w.n - 1] == 'l' && w.s[w.n - 2] == 'l' && inR(w.r2, w, "l")) {
    w.n--;
  }

finish:
  for (int i = 0; i < w.n; i++) if (w.s[i] == 'Y') w.s[i] = 'y';
  if (w.type == 0 || w.type == WT_Plural) {
    // closed-class lists are matched on the unstemmed word (decision: stems like "doe" for
    // "does" would otherwise miss the lists)
    W o{orig, olen, 0, 0, 0};
    if (inList(o, LMale)) w.type |= WT_Male;
    else if (inList(o, LFemale)) w.type |= WT_Female;
    else if (inList(o, LArticle)) w.type |= WT_Article;
    else if (inList(o, LConj)) w.type |= WT_Conjunction;
    else if (inList(o, LAdpos)) w.type |= WT_Adposition;
    else if (inList(o, LConjAdv)) w.type |= WT_ConjunctiveAdverb;
    else if (allowAux && inList(o, LVerb)) w.type |= WT_Verb;
    else if (inList(o, LNumber)) w.type |= WT_Number;
    else if (inList(o, LPronoun)) w.type |= WT_Pronoun;
  }
  len = w.n;
  type = w.type;
  return hashStem(w);
}

}  // namespace fxcm
