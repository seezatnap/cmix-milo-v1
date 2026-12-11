// rules_dec.cpp - the three reversible rule stages (SPEC 4 "The reversible rule stages"):
// the stages in both directions, the online inverse chain RuleDecoder, RulesDecode,
// RuleRegionStart, PageAnchor.  Decompressor side; the batch encoder RulesEncode (compressor
// only) is in rules_enc.cpp.  The encoding direction of each stage shares its code with the
// decoding direction (the `enc_` branches), so it stays here.  Cold.
//
// Structure.  Each stage is one class that runs in both directions over an input window
// (absolute positions, growing at the back, compacted at the front) with a reader that knows
// whether the stream is complete.  A predicate that needs a byte beyond the present end of an
// incomplete stream sets `need`; the stage then stops before committing anything and resumes at
// the same place when more bytes have arrived.  With the stream complete, encoder and decoder
// evaluate the same predicates, which is what makes the batch encoder and the online decoder
// agree.  The batch decoder is the online chain fed with the whole stream.
//
// Correctness argument (why every inverse is exact), per stage:
//  * a/an keeps lengths and only swaps 0xC4/0xC6-type bytes (the one-byte codes of "a" and
//    "an" in the given dictionary).  Site detection classifies neighbouring bytes only by
//    classes in which both codes fall together, and the follow word reads every a/an code as
//    "a" (the spec does this only for a run consisting of a single a/an code; we extend it to
//    a code inside a longer run, which the cut at 59 letters can produce), so the decoder
//    evaluates the rule on its input exactly as the encoder did on the original.
//  * title and link replace only a span X that is bounded by bytes they copy, and X never
//    contains a structural byte.  If a rule applies to the original, its encoded form
//    (marks or X itself) satisfies the same structural predicates; if it does not apply, the
//    bytes are unchanged and a failed test never reads past the next structural byte, beyond
//    which a later replaced span could start.  Candidate lists are built from bytes both sides
//    have (the title on the original side, the target which is copied).
//  * title-stage page tracking (anchor, title line, body start, 3,000-byte window, "bold
//    seen") runs on the original side in both directions: the encoder's input, the decoder's
//    output.
// The encoder self-checks by running the decoder chain and comparing.
//
// Choices where the spec is silent: "behind the region start" = strictly after the start;
// the 3,000-byte window is inclusive; after a failed rule the scan continues with the next
// token; quote/tag skipping and other scans are capped at 4,096 bytes; the "word at that
// place" of the a/an follow word is read after the second quote run.
#include <algorithm>
#include <cstring>

#include "code_size.h"
#include "internal.h"

namespace dict {


namespace {

constexpr uint8_t LF = 0x0A, LB = 0x5B, RB = 0x5D, PIPE = 0x51, COLON = 0x4A, LT = 0x4C,
                  GT = 0x4E, APOS = 0x27, QUOT = 0x22, LPAR = 0x28, RPAR = 0x29, COMMA = 0x2C,
                  HASH = 0x23, BLANK = 0x20, HYPHEN = 0x2D, ESC = 0x0C, CAP = 0x40, UP = 0x07,
                  ENDUP = 0x06, MARK = 0x01;
constexpr int64_t kScanCap = 4096;
constexpr size_t kMaxCand = 8, kMaxCandLen = 700, kToggleMax = 690, kTitleMax = 600;

inline bool Structural(int c) { return c == LF || c == LB || c == PIPE || c == RB; }
inline bool Lower(int c) { return c >= 'a' && c <= 'z'; }
inline bool Digit(int c) { return c >= '0' && c <= '9'; }

struct Win {
  Bytes buf;
  int64_t base = 0;
  bool complete = false;
  int64_t end() const { return base + int64_t(buf.size()); }
  void Append(const uint8_t* p, size_t n) { in::PutN(&buf, p, n); }
  // Drops bytes before keep_from (the caller keeps a margin for look-behind).
  void Compact(int64_t keep_from) {
    if (keep_from - base < (int64_t(1) << 20)) return;
    if (int64_t(buf.size()) - (keep_from - base) > (int64_t(1) << 22)) return;  // move is costly
    buf.erase(buf.begin(), buf.begin() + (keep_from - base));
    base = keep_from;
  }
};

// Not inside a DICT_COLD region: under clang `cold` costs the stages ~25% speed, and the
// online inverse (the rule view in src/tfdriver) runs per stream byte.  Only the rule
// evaluators (called at a '[', an apostrophe or an a/an code, not per byte) are DICT_COLD.
// The reader is used at ~100 call sites: only its fast path is inline (a fully inlined reader
// doubled the stage code; a fully out-of-line one cost 25% of the stages' speed).
struct Rd {
  const Win* w;
  bool need = false;
  explicit Rd(const Win* win) : w(win) {}
  // Inline fast path (a present byte: one unsigned compare), out-of-line rest.
  inline int At(int64_t pos) {
    uint64_t k = uint64_t(pos - w->base);
    if (k < w->buf.size()) return w->buf[size_t(k)];
    return Miss(pos);
  }
  DICT_COLD int Miss(int64_t pos) {
    if (pos >= w->end() && !w->complete) need = true;
    return -1;
  }
  // Token length at pos: 2 for escape + byte, 1 for a byte up to 0xCF, 2 or 3 for a code.
  // Returns 0 at the end of a complete stream, -1 if more bytes are needed.  At the end of a
  // complete stream a truncated token is clipped.
  DICT_COLD int TokLen(int64_t pos) {
    int c = At(pos);
    if (c < 0) return need ? -1 : 0;
    int L = c == ESC ? 2 : c <= 0xCF ? 1 : 0;
    if (L == 0) {
      int c1 = At(pos + 1);
      if (c1 < 0) return need ? -1 : 1;
      L = c1 <= 0xCF ? 2 : 3;
    }
    for (int k = 1; k < L; k++)
      if (At(pos + k) < 0) return need ? -1 : k;
    return L;
  }
  void Copy(int64_t a, int64_t b, Bytes* out) {
    // callers copy only present bytes, which are contiguous in the window
    if (b > a) in::PutN(out, &w->buf[size_t(a - w->base)], size_t(b - a));
  }
};

struct Ctx {
  const Dictionary* d;
  int64_t start;
  RuleOptions o;
  int ca = -1, can = -1;  // one-byte codes of "a" and "an"
};

// Text of a code token at pos (len bytes); false if malformed.
// Fixed-size text of a token run (the predicates need at most ~180 bytes): replaces
// std::string, whose inlined growth and compare paths cost several KB here.
struct Txt {
  char b[256];
  size_t n = 0;
  size_t size() const { return n; }
  bool empty() const { return n == 0; }
  void clear() { n = 0; }
  char operator[](size_t i) const { return b[i]; }
  void push_back(char c) {
    if (n < sizeof b) b[n++] = c;
  }
  void resize(size_t k) { n = k < n ? k : n; }
  DICT_COLD void Add(const std::string& w) {
    for (char c : w) push_back(c);
  }
  // starts with / equals a literal
  DICT_COLD bool Pre(const char* l) const {
    size_t k = strlen(l);
    return n >= k && memcmp(b, l, k) == 0;
  }
  DICT_COLD bool Eq(const char* l) const { return strlen(l) == n && memcmp(b, l, n) == 0; }
};

DICT_COLD bool CodeText(Rd& r, const Ctx& c, int64_t pos, int len, Txt* s) {
  uint8_t b[3];
  for (int k = 0; k < len; k++) {
    int v = r.At(pos + k);
    if (v < 0) return false;
    b[k] = uint8_t(v);
  }
  int L = 0;
  int rank = ParseCode(b, size_t(len), &L);
  if (rank < 0 || L != len || size_t(rank) >= c.d->size()) return false;
  s->Add(c.d->word(size_t(rank)));
  return true;
}

// "Lower-case text of a token run" over [a, b): flags 0x40 0x07 0x06 skipped and reported as
// bits 1, 2, 4; codes replaced by their words; letters, digits, hyphen kept; anything else (or
// more than cap bytes) means "no text".
DICT_COLD bool SpanText(Rd& r, const Ctx& c, int64_t a, int64_t b, Txt* s, int* flags, size_t cap) {
  s->clear();
  *flags = 0;
  for (int64_t p = a; p < b;) {
    int ch = r.At(p);
    if (ch < 0) return false;
    if (ch == CAP) *flags |= 1, p++;
    else if (ch == UP) *flags |= 2, p++;
    else if (ch == ENDUP) *flags |= 4, p++;
    else if (ch >= 0x80) {
      int L = r.TokLen(p);
      if (L <= 0 || !CodeText(r, c, p, L, s)) return false;
      p += L;
    } else if (Lower(ch) || Digit(ch) || ch == HYPHEN) {
      s->push_back(char(ch));
      p++;
    } else {
      return false;
    }
    if (s->size() > cap) return false;
  }
  return true;
}

bool AllMarks(const Bytes& x) {
  for (uint8_t b : x)
    if (b != MARK) return false;
  return true;
}

DICT_COLD void AddCand(std::vector<Bytes>* C, const Bytes& x, size_t maxc = kMaxCand) {
  if (C->size() >= maxc || x.empty() || x.size() > kMaxCandLen || AllMarks(x)) return;
  for (auto& y : *C)
    if (y == x) return;
  C->push_back(x);
}

// Copy rule.
DICT_COLD Bytes CopyEnc(const Bytes& x, const std::vector<Bytes>& C) {
  for (size_t i = 0; i < C.size(); i++)
    if (x == C[i]) return Bytes(i, MARK);
  if (AllMarks(x)) return Bytes(x.size() + C.size(), MARK);
  return x;
}
DICT_COLD Bytes CopyDec(const Bytes& y, const std::vector<Bytes>& C) {
  if (!AllMarks(y)) return y;
  if (y.size() < C.size()) return C[y.size()];
  return Bytes(y.size() - C.size(), MARK);
}

// "Without a trailing bracket part".
DICT_COLD bool StripBracket(const Bytes& t, Bytes* out) {
  if (t.size() < 4 || t.back() != RPAR) return false;
  size_t i = t.size() - 1;
  size_t lp = SIZE_MAX;
  while (i-- > 0) {
    if (t[i] == RPAR) return false;
    if (t[i] == LPAR) {
      lp = i;
      break;
    }
  }
  if (lp == SIZE_MAX || lp == 0 || t[lp - 1] != BLANK) return false;
  if (lp - 1 == 0) return false;
  out->assign(t.begin(), t.begin() + long(lp - 1));
  return true;
}

DICT_COLD bool Toggle(const Bytes& t, Bytes* out) {
  if (t.size() >= 2 && t[0] == CAP && (Lower(t[1]) || t[1] >= 0x80)) {
    out->assign(t.begin() + 1, t.end());
    return true;
  }
  if (!t.empty() && (Lower(t[0]) || t[0] >= 0x80) && t.size() + 1 <= kToggleMax) {
    out->clear();
    in::Put1(out, CAP);
    in::PutB(out, t);
    return true;
  }
  return false;
}

// =========================================================================== stage 1: a/an
class AanStage {
 public:
  AanStage(const Ctx& c, bool enc) : c_(c), enc_(enc) {}
  RuleStats st;
  int64_t cur = 0;

  void Run(Win& in, Bytes* out) {
    Rd r(&in);
    for (;;) {
      if (cur < c_.start) {
        int64_t e = std::min<int64_t>(c_.start, in.end());
        if (cur >= e) break;
        r.Copy(cur, e, out);
        cur = e;
        continue;
      }
      r.need = false;
      int L = r.TokLen(cur);
      if (L <= 0) break;
      int ch = r.At(cur);
      if (L == 1 && c_.ca >= 0 && (ch == c_.ca || ch == c_.can)) {
        int s = IsSite(r, cur);
        if (s < 0) break;
        if (s) {
          bool an = RuleAn(r, cur + 2);
          if (r.need) break;
          st.aan_sites++;
          uint8_t o;
          if (enc_) {
            bool actual_an = ch == c_.can;
            o = uint8_t(actual_an == an ? c_.ca : c_.can);
            if (o == c_.can) st.aan_marked++;
          } else {
            bool agrees = ch == c_.ca;
            o = uint8_t((agrees == an) ? c_.can : c_.ca);
          }
          in::Put1(out, o);
          cur++;
          continue;
        }
      }
      r.Copy(cur, cur + L, out);
      cur += L;
    }
    in.Compact(cur - 16);
  }

 private:
  // -1 need, 0 no, 1 yes
  DICT_COLD int IsSite(Rd& r, int64_t i) {
    int n1 = r.At(i + 1);
    if (n1 < 0) return r.need ? -1 : 0;
    if (n1 != BLANK) return 0;
    int n2 = r.At(i + 2);
    if (n2 < 0) return r.need ? -1 : 0;
    if (n2 == BLANK) return 0;
    int64_t q = i;
    if (i >= 1 && r.At(i - 1) == CAP) q = i - 1;
    if (!(q > c_.start && q >= 2)) return 0;
    int b = r.At(q - 1);
    if (b == UP || b == ENDUP || b == CAP || Lower(b) || b >= 0x80 || Digit(b) || b == '_' ||
        b == APOS || b == HYPHEN || b == '.' || b == '&')
      return 0;
    if (r.At(q - 2) == ESC) return 0;
    return 1;
  }

  bool IsQuote(int c) { return c == QUOT || c == LPAR || c == APOS; }
  DICT_COLD int64_t SkipQuotes(Rd& r, int64_t p) {
    int64_t lim = p + kScanCap;
    while (p < lim && IsQuote(r.At(p))) p++;
    return p;
  }

  struct Word {
    bool has = false, digits = false;
    Txt text;
    int cls = 0;
    int next = -1;
  };

  // Reads a word at p, not beyond `bound` (-1 = unbounded).
  DICT_COLD Word ReadWord(Rd& r, int64_t p, int64_t bound) {
    Word w;
    auto in = [&](int64_t x) { return bound < 0 || x < bound; };
    if (!in(p)) return w;
    int c = r.At(p);
    if (c == CAP) w.cls = 1, p++;
    else if (c == UP) w.cls = 2, p++;
    if (!in(p)) return w;
    c = r.At(p);
    if (Digit(c)) {
      int n = 0;
      while (in(p) && n < 60 && Digit(r.At(p))) w.text.push_back(char(r.At(p))), p++, n++;
      w.has = w.digits = true;
      w.next = in(p) ? r.At(p) : -1;
      return w;
    }
    while (in(p)) {
      c = r.At(p);
      if (Lower(c)) {
        w.text.push_back(char(c));
        p++;
      } else if (c >= 0x80) {
        int L = r.TokLen(p);
        if (L <= 0) break;
        if (L == 1 && (c == c_.ca || c == c_.can)) w.text.push_back('a');
        else if (!CodeText(r, c_, p, L, &w.text)) break;
        p += L;
      } else {
        break;
      }
      if (w.text.size() >= 120) break;
    }
    if (w.text.size() > 120) w.text.resize(120);
    w.has = !w.text.empty();
    w.next = in(p) ? r.At(p) : -1;
    return w;
  }

  DICT_COLD Word Follow(Rd& r, int64_t f) {
    int64_t p = f;
    for (int round = 0; round < 8; round++) {
      int64_t p0 = p;
      p = SkipQuotes(r, p);
      if (r.At(p) == LT) {
        int64_t q = p + 1;
        int nt = 0;
        while (q < p + kScanCap) {
          int c = r.At(q);
          if (Lower(c)) q++, nt++;
          else if (c >= 0x80) {
            int L = r.TokLen(q);
            if (L <= 0) break;
            q += L;
            nt++;
          } else break;
        }
        if (nt > 0 && r.At(q) == GT) p = q + 1;
      }
      if (p == p0) break;
    }
    if (r.At(p) == LB && r.At(p + 1) == LB) {
      for (int64_t q = p + 2; q < p + kScanCap;) {
        int c = r.At(q);
        if (c < 0 || Structural(c)) break;
        if (c == BLANK) {
          int64_t e = q + 1;
          while (e < q + kScanCap) {
            int x = r.At(e);
            if (x < 0 || Structural(x)) break;
            e++;
          }
          return ReadWord(r, q + 1, e);
        }
        int L = r.TokLen(q);
        if (L <= 0) break;
        q += L;
      }
    }
    int64_t p2 = SkipQuotes(r, p);
    if (r.At(p2) == LB && r.At(p2 + 1) != LB) {
      int64_t q = p2 + 1, colon = -1, bar = -1;
      while (q < p2 + kScanCap) {
        int c = r.At(q);
        if (c < 0 || Structural(c) || c == ESC) {
          if (c == PIPE) bar = q;
          break;
        }
        if (c == COLON && colon < 0) colon = q;
        int L = r.TokLen(q);
        if (L <= 0) break;
        q += L;
      }
      if (bar >= 0) {
        int64_t s = SkipQuotes(r, bar + 1);
        int64_t e = s;
        bool marks = true;
        while (e < s + kScanCap) {
          int x = r.At(e);
          if (x < 0 || Structural(x)) break;
          if (x != MARK) marks = false;
          e++;
        }
        if (e > s && !marks) return ReadWord(r, s, e);
        return ReadWord(r, colon >= 0 ? colon + 1 : p2 + 1, bar);
      }
      return ReadWord(r, p2 + 1, q);
    }
    return ReadWord(r, p2, -1);
  }

  static bool In(char c, const char* set) { return c && strchr(set, c) != nullptr; }

  DICT_COLD bool RuleAn(Rd& r, int64_t f) {
    Word w = Follow(r, f);
    bool an = RuleCore(w);
    if (w.has && !w.digits && Exception(w.text, w.cls)) an = !an;
    return an;
  }

  DICT_COLD static bool Exception(const Txt& t, int cls) {
    static const char* lower[] = {"and", "is", "der", "unanimous", "honest", "or", "countries",
                                  "homage", "of", "unary", "l", "nations", "are", "powers",
                                  "waters", "settlers", nullptr};
    static const char* capd[] = {"ukrainian", "taoiseach", "espa", "wang", "euler",
                                 "lushan", "empezar", "xbox", "eulerian", "garda",
                                 "vodun", "nafud", "shih", "gof", nullptr};
    static const char* upper[] = {"raf", "scsi", "led", "mit", "suv", "hiv", "mep",
                                  "nyu", "faa", "hk", "hov", "maoi", "mk", "nes", nullptr};
    const char** L = cls == 0 ? lower : cls == 1 ? capd : upper;
    for (; *L; L++)
      if (t.Eq(*L)) return true;
    return false;
  }

  DICT_COLD static bool RuleCore(const Word& w) {
    if (!w.has) return false;
    const Txt& t = w.text;
    if (w.digits) {
      if (t[0] == '8') return true;
      size_t n = t.size();
      bool len_ok = n == 2 || n == 4 || n == 5 || n == 7;
      return len_ok && (t.Pre("11") || t.Pre("18"));
    }
    if (w.cls == 2) {
      if (In(t[0], "fhlmnrsx") && t.size() >= 3) {
        size_t k = 0;
        while (k < t.size() && k < 6) {
          char c = t[k];
          if (In(c, "aeiou") || (c == 'y' && k > 0)) break;
          k++;
        }
        if (k < t.size() && k <= 5 && (In(t[k], "aeiou") || (t[k] == 'y' && k > 0))) {
          static const char* cl[] = {"f", "fl", "fr", "h", "l", "m", "n", "r", "s",
                                     "sc", "sch", "sh", "sl", "sp", "st", "str", "sw", nullptr};
          for (const char** p = cl; *p; p++)
            if (strlen(*p) == k && memcmp(t.b, *p, k) == 0) return false;
        }
      }
      return In(t[0], "aefhilmnorsx");
    }
    if (t.size() == 1 && w.next != ESC) return In(t[0], "aefhilmnorsx");
    if (t.Pre("eu") || t.Pre("one") || t.Pre("once"))
      return false;
    if (t.Pre("uni") && !(t.size() > 3 && In(t[3], "nmd"))) return false;
    if (t.size() >= 3 && t[0] == 'u' && In(t[1], "bgkrstv") && In(t[2], "aeiou")) return false;
    if (t.Pre("hour") || t.Pre("hono") || t.Pre("heir"))
      return true;
    return In(t[0], "aeiou");
  }

  const Ctx& c_;
  bool enc_;
};

using CopyFn = Bytes (*)(const Bytes&, const std::vector<Bytes>&);

// =========================================================================== stage 2: title
class TitleStage {
 public:
  TitleStage(const Ctx& c, const Bytes& anchor, CopyFn copy, bool enc)
      : c_(c), anchor_(anchor), copy_(copy), enc_(enc) {}
  RuleStats st;
  int64_t cur = 0;

  void Run(Win& in, Bytes* out) {
    Rd r(&in);
    for (;;) {
      if (cur < c_.start) {
        int64_t e = std::min<int64_t>(c_.start, in.end());
        if (cur >= e) break;
        for (int64_t p = cur; p < e; p++) Emit(uint8_t(r.At(p)), out);
        cur = e;
        continue;
      }
      r.need = false;
      int ch = r.At(cur);
      if (ch < 0) break;
      if (!in_title_ && rule_page_ && !cands_.empty()) {
        Span sp;
        int res = 0;
        if (ch == LB && prev_ == LF) {
          res = Rule1(r, &sp);
          if (res < 0) break;
        }
        if (!res && ch == APOS && !bold_seen_ && tpos_ - body_start_ <= 3000) {
          res = Rule2(r, &sp);
          if (res < 0) break;
        }
        if (!res && ch == LB) {
          res = Rule3(r, &sp);
          if (res < 0) break;
        }
        if (res > 0) {
          Apply(r, sp, out);
          continue;
        }
      }
      int L = r.TokLen(cur);
      if (L <= 0) break;
      for (int k = 0; k < L; k++) Emit(uint8_t(r.At(cur + k)), out);
      cur += L;
    }
    in.Compact(cur - 16);
  }

 private:
  // Tracks one original-side byte and writes `o` bytes to out separately (see Apply).
  void Track(uint8_t b) {
    tpos_++;
    memmove(hist_, hist_ + 1, sizeof hist_ - 1);
    hist_[sizeof hist_ - 1] = b;
    if (nhist_ < int(sizeof hist_)) nhist_++;
    prev_ = b;
    if (in_title_) {
      if (b == LF) {
        in_title_ = false;
        body_start_ = tpos_;
        bold_seen_ = false;
        CloseTitle();
      } else if (title_.size() <= kTitleMax) {
        title_.push_back(b);
      }
    }
    if (b == LF && nhist_ >= int(anchor_.size()) && !anchor_.empty() &&
        memcmp(hist_ + sizeof hist_ - anchor_.size(), anchor_.data(), anchor_.size()) == 0) {
      in_title_ = true;
      title_.clear();
      cands_.clear();
      rule_page_ = tpos_ >= c_.start;
    }
  }
  void Emit(uint8_t b, Bytes* out) {
    in::Put1(out, b);
    Track(b);
  }
  DICT_COLD void CloseTitle() {
    cands_.clear();
    const Bytes& t = title_;
    if (t.empty() || t.size() > kTitleMax) return;
    for (size_t i = 0; i < t.size(); i++) {
      if (Structural(t[i])) return;
      if (i + 2 < t.size() && t[i] == APOS && t[i + 1] == APOS && t[i + 2] == APOS) return;
    }
    AddCand(&cands_, t);
    Bytes s;
    if (StripBracket(t, &s)) AddCand(&cands_, s);
  }

  struct Span {
    int64_t a, b, e;
    bool first_only;
  };

  // Applies the copy rule to the span [sp.a, sp.b) of the input; bytes [cur, sp.a) and
  // [sp.b, sp.e) are copied.  Advances cur to sp.e.  CopyEnc is passed only by EncodeStage,
  // so pack encx cuts CopyEnc out of the decompressor without duplicating the stage loops.
  DICT_COLD void Apply(Rd& r, const Span& sp, Bytes* out) {
    std::vector<Bytes> one;
    const std::vector<Bytes>* C = &cands_;
    if (sp.first_only) {
      AddCand(&one, cands_[0]);
      C = &one;
    }
    for (int64_t p = cur; p < sp.a; p++) Emit(uint8_t(r.At(p)), out);
    Bytes x;
    r.Copy(sp.a, sp.b, &x);
    Bytes y = copy_(x, *C);
    if (enc_) {
      st.title_spans++;
      if (y != x) st.title_hits++, st.title_saved += int64_t(x.size()) - int64_t(y.size());
      in::PutB(out, y);
      for (uint8_t v : x) Track(v);
    } else {
      for (uint8_t v : y) Emit(v, out);
    }
    for (int64_t p = sp.b; p < sp.e; p++) Emit(uint8_t(r.At(p)), out);
    cur = sp.e;
  }

  // Rule 1: interlanguage link "[code:X]" + LF at the start of a line.
  DICT_COLD int Rule1(Rd& r, Span* sp) {
    int64_t p = cur + 1, colon = -1;
    while (p - cur <= 25) {
      int c = r.At(p);
      if (c < 0) return r.need ? -1 : 0;
      if (c == COLON) {
        colon = p;
        break;
      }
      if (Structural(c) || c == ESC || c == CAP || c == UP || c == ENDUP) return 0;
      int L = r.TokLen(p);
      if (L <= 0) return r.need ? -1 : 0;
      p += L;
    }
    if (colon < 0) return 0;
    int64_t clen = colon - (cur + 1);
    if (clen < 2 || clen > 24) return 0;
    Txt txt;
    int fl = 0;
    if (!SpanText(r, c_, cur + 1, colon, &txt, &fl, 24)) return r.need ? -1 : 0;
    if (!LangCode(txt)) return 0;
    int64_t q = colon + 1;
    for (;;) {
      int c = r.At(q);
      if (c < 0) return r.need ? -1 : 0;
      if (Structural(c)) break;
      if (q - colon > kScanCap) return 0;
      q++;
    }
    if (r.At(q) != RB || r.At(q - 1) == ESC || q - cur < 4) return 0;
    int n = r.At(q + 1);
    if (n < 0) return r.need ? -1 : 0;
    if (n != LF) return 0;
    *sp = {colon + 1, q, q + 1, true};
    return 1;
  }
  DICT_COLD static bool LangCode(const Txt& t) {
    if (t.Eq("simple")) return true;
    size_t i = 0;
    while (i < t.size() && Lower(t[i])) i++;
    if (i < 2 || i > 3) return false;
    while (i < t.size()) {
      if (t[i] != '-') return false;
      i++;
      size_t k = i;
      while (i < t.size() && Lower(t[i])) i++;
      if (i == k) return false;
    }
    return true;
  }

  // Rule 2: first bold.
  DICT_COLD int Rule2(Rd& r, Span* sp) {
    int a1 = r.At(cur + 1), a2 = r.At(cur + 2);
    if (a1 < 0 || a2 < 0) return r.need ? -1 : 0;
    if (a1 != APOS || a2 != APOS) return 0;
    // find the closing triple apostrophe before any structural byte
    int64_t q = cur + 3, close = -1;
    for (;; q++) {
      int c = r.At(q);
      if (c < 0) {
        if (r.need) return -1;
        break;
      }
      if (Structural(c)) break;
      if (c == APOS) {
        int c1 = r.At(q + 1), c2 = r.At(q + 2);
        if (r.need) return -1;
        if (c1 == APOS && c2 == APOS) {
          close = q;
          break;
        }
      }
      if (q - cur > kScanCap) break;
    }
    bold_seen_ = true;  // set whether or not the rule applies
    if (close < 0 || r.At(close - 1) == ESC) return 0;
    *sp = {cur + 3, close, close + 3, false};
    return 1;
  }

  // Rule 3: category sort key "[category:target|K]".
  DICT_COLD int Rule3(Rd& r, Span* sp) {
    int64_t p = cur + 1, colon = -1;
    while (p - cur <= 64) {
      int c = r.At(p);
      if (c < 0) return r.need ? -1 : 0;
      if (c == COLON) {
        colon = p;
        break;
      }
      if (Structural(c) || c == ESC) return 0;
      int L = r.TokLen(p);
      if (L <= 0) return r.need ? -1 : 0;
      p += L;
    }
    if (colon < 0) return 0;
    Txt txt;
    int fl = 0;
    if (!SpanText(r, c_, cur + 1, colon, &txt, &fl, 64)) return r.need ? -1 : 0;
    if (!txt.Eq("category") || (fl & 4)) return 0;
    int64_t q = colon + 1;
    for (;;) {
      int c = r.At(q);
      if (c < 0) return r.need ? -1 : 0;
      if (Structural(c)) break;
      if (q - colon > kScanCap) return 0;
      q++;
    }
    if (r.At(q) != PIPE || q == colon + 1 || r.At(q - 1) == ESC) return 0;
    int64_t k = q + 1;
    for (;;) {
      int c = r.At(k);
      if (c < 0) return r.need ? -1 : 0;
      if (Structural(c)) break;
      if (k - q > kScanCap) return 0;
      k++;
    }
    if (r.At(k) != RB || r.At(k - 1) == ESC) return 0;
    *sp = {q + 1, k, k + 1, false};
    return 1;
  }

  const Ctx& c_;
  const Bytes& anchor_;
  CopyFn copy_;
  bool enc_;
  int64_t tpos_ = 0;
  uint8_t hist_[16] = {0};
  int nhist_ = 0;
  int prev_ = -1;
  bool in_title_ = false, rule_page_ = false, bold_seen_ = false;
  int64_t body_start_ = 0;
  Bytes title_;
  std::vector<Bytes> cands_;
};

// =========================================================================== stage 3: link
class LinkStage {
 public:
  LinkStage(const Ctx& c, CopyFn copy, bool enc) : c_(c), copy_(copy), enc_(enc) {}
  RuleStats st;
  int64_t cur = 0;

  void Run(Win& in, Bytes* out) {
    Rd r(&in);
    for (;;) {
      if (cur < c_.start) {
        int64_t e = std::min<int64_t>(c_.start, in.end());
        if (cur >= e) break;
        r.Copy(cur, e, out);
        cur = e;
        continue;
      }
      r.need = false;
      int ch = r.At(cur);
      if (ch < 0) break;
      if (ch == LB) {
        int64_t bar = 0, e = 0;
        std::vector<Bytes> C;
        int res = LinkScan(r, &bar, &e, &C);
        if (res < 0) break;
        if (res > 0) {
          Bytes x;
          r.Copy(bar + 1, e, &x);
          r.Copy(cur, bar + 1, out);
          Bytes y = copy_(x, C);
          if (enc_) {
            st.link_spans++;
            if (y != x) st.link_hits++, st.link_saved += int64_t(x.size()) - int64_t(y.size());
          }
          in::PutB(out, y);
          in::Put1(out, RB);
          cur = e + 1;
          continue;
        }
      }
      int L = r.TokLen(cur);
      if (L <= 0) break;
      r.Copy(cur, cur + L, out);
      cur += L;
    }
    in.Compact(cur - 16);
  }

 private:
  DICT_COLD int LinkScan(Rd& r, int64_t* bar_out, int64_t* e_out, std::vector<Bytes>* C_out) {
    if (r.At(cur - 1) == LB) return 0;
    int n1 = r.At(cur + 1);
    if (n1 < 0) return r.need ? -1 : 0;
    if (n1 == LB) return 0;
    int64_t t = cur + 1, bar = t, colon = -1, hash = -1;
    for (;;) {
      int c = r.At(bar);
      if (c < 0) return r.need ? -1 : 0;
      if (Structural(c)) break;
      if (c == COLON && colon < 0) colon = bar;
      if (c == HASH && hash < 0) hash = bar;
      if (bar - t > int64_t(kTitleMax)) return 0;
      bar++;
    }
    int64_t tl = bar - t;
    if (r.At(bar) != PIPE || tl < 1 || tl > int64_t(kTitleMax) || r.At(bar - 1) == ESC) return 0;
    int64_t e = bar + 1;
    for (;;) {
      int c = r.At(e);
      if (c < 0) return r.need ? -1 : 0;
      if (Structural(c)) break;
      if (e - bar > kScanCap) return 0;
      e++;
    }
    if (r.At(e) != RB || r.At(e - 1) == ESC) return 0;
    if (colon >= 0) {
      Txt txt;
      int fl = 0;
      if (SpanText(r, c_, t, colon, &txt, &fl, 16) &&
          (txt.Eq("category") || txt.Eq("image") || txt.Eq("kategorie") || txt.Eq("file") ||
           txt.Eq("media")))
        return 0;
    }
    Bytes T;
    r.Copy(t, bar, &T);
    std::vector<Bytes> C;
    Bytes base;
    if (colon >= 0) in::Assign(&base, T.data() + (colon + 1 - t), T.size() - size_t(colon + 1 - t));
    else base = T;
    Bytes tg, p;
    if (hash < 0) {
      if (!StripBracket(base, &p)) {
        p = base;
        for (size_t i = 1; i + 1 < base.size(); i++)
          if (base[i] == COMMA && base[i + 1] == BLANK) {
            in::Assign(&p, base.data(), i);
            break;
          }
      }
      AddCand(&C, p);
      if (Toggle(p, &tg)) AddCand(&C, tg);
      AddCand(&C, base);
      if (Toggle(base, &tg)) AddCand(&C, tg);
    }
    AddCand(&C, T);
    if (Toggle(T, &tg)) AddCand(&C, tg);
    if (hash >= 0) {
      Bytes sec(T.begin() + (hash + 1 - t), T.end());
      AddCand(&C, sec);
    }
    if (c_.o.link_extra && hash < 0) {
      // Extension (RuleOptions::link_extra), appended behind the spec's candidates so that a
      // shown text equal to a spec candidate is coded exactly as before: the first word of p
      // ("[English language|English]") and its last word ("[William Shakespeare|Shakespeare]").
      // Words are cut at blanks, which are never part of a code or an escape, so the cut bytes
      // are the WRT form of the cut text.  (A third candidate, p + "s", was dropped: building
      // it needs the WRT encoder in the decompressor, for 3% of the extension's hits.)
      const size_t mx = kMaxCand + 2;
      size_t b0 = SIZE_MAX, b1 = SIZE_MAX;
      for (size_t i = 0; i < p.size(); i++)
        if (p[i] == BLANK) {
          if (b0 == SIZE_MAX) b0 = i;
          b1 = i;
        }
      Bytes q;
      if (b0 != SIZE_MAX && b0 > 0) in::Assign(&q, p.data(), b0), AddCand(&C, q, mx);
      if (b1 != SIZE_MAX && b1 + 1 < p.size()) in::Assign(&q, p.data() + b1 + 1, p.size() - b1 - 1), AddCand(&C, q, mx);
    }
    *bar_out = bar;
    *e_out = e;
    *C_out = std::move(C);
    return 1;
  }

  const Ctx& c_;
  CopyFn copy_;
  bool enc_;
};

Ctx MakeCtx(const Dictionary& d, size_t start, const RuleOptions& o) {
  Ctx c;
  c.d = &d;
  c.start = int64_t(start);
  c.o = o;
  int ra = d.Find("a"), ran = d.Find("an");
  if (o.a_an && ra >= 0 && ra < kBand1End && ran >= 0 && ran < kBand1End) {
    c.ca = 0x80 + ra;
    c.can = 0x80 + ran;
  }
  return c;
}

}  // namespace

// The WRT form of "  </page>" + LF, built directly (the encoder is compressor-only): two
// blanks, '<' (permuted 0x4C), '/', "page" as its code or as letters, '>' (0x4E), LF.
Bytes PageAnchor(const Dictionary& d) {
  Bytes a = {BLANK, BLANK, LT, '/'};
  uint8_t c[3];
  int r = d.Find("page", 4);
  if (r >= 0) in::PutN(&a, c, size_t(CodeWord(r, c)));
  else in::PutN(&a, reinterpret_cast<const uint8_t*>("page"), 4);
  in::Put1(&a, GT);
  in::Put1(&a, LF);
  return a;
}

size_t RuleRegionStart(const uint8_t* s, size_t n, const Dictionary& d, uint64_t anchor_count) {
  if (anchor_count == 0) return 0;
  Bytes a = PageAnchor(d);
  uint64_t k = 0;
  for (size_t i = 0; i < n;) {
    const void* f = memchr(s + i, LF, n - i);
    if (!f) break;
    size_t j = size_t(static_cast<const uint8_t*>(f) - s);  // position of an LF
    if (j + 1 >= a.size() && memcmp(s + j + 1 - a.size(), a.data(), a.size()) == 0) {
      if (++k == anchor_count) return j + 1;
    }
    i = j + 1;
  }
  return n;
}

struct RuleDecoder::Impl {
  Ctx ctx;
  Bytes anchor;
  Win wl, wt, wa;
  LinkStage L;
  TitleStage T;
  AanStage A;
  Bytes rel;
  uint64_t released = 0;
  Impl(const Dictionary& d, size_t start, const RuleOptions& o)
      : ctx(MakeCtx(d, start, o)),
        anchor(PageAnchor(d)),
        L(ctx, CopyDec, false),
        T(ctx, anchor, CopyDec, false),
        A(ctx, false) {}
  void Pump() {
    Bytes tmp;
    if (ctx.o.link) {
      L.Run(wl, &tmp);
    } else {
      in::Assign(&tmp, wl.buf.data() + (L.cur - wl.base), size_t(wl.end() - L.cur));
      L.cur = wl.end();
      wl.Compact(L.cur);
    }
    wt.Append(tmp.data(), tmp.size());
    wt.complete = wl.complete && L.cur >= wl.end();
    tmp.clear();
    if (ctx.o.title) {
      T.Run(wt, &tmp);
    } else {
      in::Assign(&tmp, wt.buf.data() + (T.cur - wt.base), size_t(wt.end() - T.cur));
      T.cur = wt.end();
      wt.Compact(T.cur);
    }
    wa.Append(tmp.data(), tmp.size());
    wa.complete = wt.complete && T.cur >= wt.end();
    size_t before = rel.size();
    A.Run(wa, &rel);
    released += rel.size() - before;
  }
};

RuleDecoder::RuleDecoder(const Dictionary& d, size_t start, const RuleOptions& o)
    : impl_(new Impl(d, start, o)) {}
RuleDecoder::~RuleDecoder() { delete impl_; }
bool RuleDecoder::Push(const uint8_t* p, size_t n) {
  impl_->wl.Append(p, n);
  impl_->Pump();
  return true;
}
bool RuleDecoder::Finish() {
  impl_->wl.complete = true;
  impl_->Pump();
  return impl_->A.cur >= impl_->wa.end();
}
Bytes RuleDecoder::Take() {
  Bytes b;
  b.swap(impl_->rel);
  return b;
}
uint64_t RuleDecoder::released() const { return impl_->released; }


bool RulesDecode(const uint8_t* s, size_t n, const Dictionary& d, size_t start,
                 const RuleOptions& o, Bytes* out) {
  out->clear();
  out->reserve(n + n / 64);
  RuleDecoder dec(d, start, o);
  const size_t chunk = size_t(1) << 20;
  for (size_t i = 0; i < n; i += chunk) {
    dec.Push(s + i, std::min(chunk, n - i));
    in::PutB(out, dec.Take());
  }
  bool ok = dec.Finish();
  in::PutB(out, dec.Take());
  return ok;
}

namespace in {
// One stage in the encoding direction over a complete input (used by RulesEncode).
// ENC_ONLY_NOINLINE keeps the encoder-only instantiations cleanly separable by pack encx.
ENC_ONLY_NOINLINE void EncodeStage(int which, const Dictionary& d, size_t start, const RuleOptions& o,
                                   Bytes* input, Bytes* out, RuleStats* st) {
  Ctx ctx = MakeCtx(d, start, o);
  Win w;
  w.buf.swap(*input);
  w.complete = true;
  out->reserve(w.buf.size());
  if (which == 0) {
    AanStage A(ctx, true);
    A.Run(w, out);
    st->aan_sites += A.st.aan_sites;
    st->aan_marked += A.st.aan_marked;
  } else if (which == 1) {
    Bytes anchor = PageAnchor(d);
    TitleStage T(ctx, anchor, CopyEnc, true);
    T.Run(w, out);
    st->title_spans += T.st.title_spans;
    st->title_hits += T.st.title_hits;
    st->title_saved += T.st.title_saved;
  } else {
    LinkStage L(ctx, CopyEnc, true);
    L.Run(w, out);
    st->link_spans += L.st.link_spans;
    st->link_hits += L.st.link_hits;
    st->link_saved += L.st.link_saved;
  }
}
}  // namespace in

}  // namespace dict
