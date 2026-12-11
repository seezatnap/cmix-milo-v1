// fxcm_text.h - structure trackers of the fxcm text model: word lists, sentence stores,
// bracket/quote/first-char/HTML stacks (SPEC ch. 8 "Structure trackers").
#pragma once
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include "fxcm_stem.h"

namespace fxcm {

struct WordEntry {
  uint32_t word;   // stem hash
  uint32_t type;
  uint16_t code;   // dictionary rank (or hashed identity of a non-dictionary word)
  uint8_t before, after;
  uint8_t cap;
  uint8_t pad[3];
};

// A word list (WordsContext): up to 256 entries; when full the last entry is overwritten.
struct WordsList {
  WordEntry e[256];
  int n = 0;
  uint32_t fword = 0;  // hash of the first word
  void clear() { n = 0; fword = 0; }
  void add(uint32_t w, uint32_t type, uint16_t code, uint8_t before, uint8_t after, uint8_t cap) {
    if (n == 0) fword = w;
    int i = n < 256 ? n++ : 255;
    e[i] = WordEntry{w, type, code, before, after, cap, {0, 0, 0}};
  }
  int count() const { return n; }
  uint32_t Word(int k) const { return (k >= 1 && k <= n) ? e[n - k].word : 0; }
  uint32_t Type(int k) const { return (k >= 1 && k <= n) ? e[n - k].type : 0; }
  uint32_t Code(int k) const { return (k >= 1 && k <= n) ? e[n - k].code : 0; }
  uint32_t sBytes(int k) const { return (k >= 1 && k <= n) ? (uint32_t)(e[n - k].before << 8 | e[n - k].after) : 0; }
  uint32_t WordR(int pos) const { return (pos >= 0 && pos < n) ? e[pos].word : 0; }
  uint32_t TypeR(int pos) const { return (pos >= 0 && pos < n) ? e[pos].type : 0; }
  uint32_t Last(int j, uint32_t t) const {
    for (int k = j; k <= n; k++) if (e[n - k].type & t) return e[n - k].word;
    return Word(j);
  }
  uint32_t LastIf(int j, uint32_t t) const {
    for (int k = j; k <= n; k++) if (e[n - k].type & t) return e[n - k].word;
    return 0;
  }
  // Last() with the depth offset by the stored sentence's surplus over cur
  uint32_t LastR(int j, int cur, uint32_t t) const {
    int d = j + (n - cur);
    if (d < 1) d = 1;
    return Last(d, t);
  }
  uint32_t Word0(int k) const {
    static const uint32_t mul[5] = {0, 83u, 53u * 83u, 47u * 53u * 83u, 37u * 47u * 53u * 83u};
    static const uint32_t inner[5] = {0, 83u, 53u, 47u, 37u};
    if (k < 1 || k > 4 || k > n) return 0;
    const WordEntry& x = e[n - k];
    uint32_t v = x.word * mul[k];
    if (x.after == 10) v *= inner[k];
    return v;
  }
  void setLastAfter(uint8_t a) { if (n) e[n - 1].after = a; }
  void removeLast() { if (n) n--; }
  void removeAt(int k) {  // k-th last
    if (k < 1 || k > n) return;
    int i = n - k;
    std::memmove(&e[i], &e[i + 1], sizeof(WordEntry) * (n - i - 1));
    n--;
  }
  // remove a bracketed group ending at the newest entry
  void removeWordsL(int len, uint8_t open, uint8_t close) {
    if (!n || e[n - 1].after != close) return;
    for (int k = 1; k < len && k <= n; k++)
      if (e[n - k].before == open) { n -= k; return; }
  }
  void removeWordsR(int len, uint8_t open, uint8_t close) {
    if (!n || e[n - 1].after != close) return;
    for (int k = 1; k < len && k <= n; k++)
      if (e[n - k].after == open) { n -= k - 1; return; }
  }
};

// Sentence store: ring of 64 finished sentence lists.
struct SentenceStore {
  WordsList* s = nullptr;
  int head = 0, cnt = 0;
  // zeroed storage is a valid empty list (no eager construction)
  void init() { s = (WordsList*)std::calloc(64, sizeof(WordsList)); }
  void release() { std::free(s); s = nullptr; }
  void clear() { head = cnt = 0; }
  void add(const WordsList& w) {
    if (!w.n) return;
    WordsList& d = s[head];
    d.n = w.n;
    d.fword = w.fword;
    std::memcpy(d.e, w.e, sizeof(WordEntry) * w.n);
    head = (head + 1) & 63;
    if (cnt < 64) cnt++;
  }
  // i-th most recent (1 = newest); empty list if absent
  const WordsList& Sentence(int i) const {
    static WordsList empty;
    if (i < 1 || i > cnt) return empty;
    return s[(head - i) & 63];
  }
  // stored sentence most similar to cur (word count n): see SPEC SimilarSentence
  const WordsList& Similar(const WordsList& cur, int n) const {
    static WordsList empty;
    if (n < 2) return empty;
    uint16_t ranks[256];
    int nr = 0;
    for (int i = 0; i < cur.n; i++) if (cur.e[i].code) ranks[nr++] = cur.e[i].code;
    if (!nr) return empty;
    int best = -1, bestc = 0;
    for (int i = 1; i <= cnt; i++) {
      const WordsList& w = s[(head - i) & 63];
      if (w.n > n || w.n * 2 <= n) continue;
      int c = 0;
      for (int a = 0; a < nr; a++)
        for (int b = 0; b < w.n; b++)
          if (w.e[b].code == ranks[a]) { c++; break; }
      if (c > bestc) { bestc = c; best = i; }
    }
    if (best < 0 || bestc * 100 < 53 * n) return empty;
    return s[(head - best) & 63];
  }
};

// Bracket context: stack (512 deep) of openers with distance counters.
struct BracketCtx {
  uint16_t st[512];
  uint16_t dist[512];
  int top = 0;
  int limit = 256;
  bool popMode = false;
  void reset() { top = 0; }
  int cxt() const { return top ? st[top - 1] : 0; }
  int below() const { return top > 1 ? st[top - 2] : 0; }
  int distance() const { return top ? dist[top - 1] : 0; }
  uint32_t combined() const { return top ? ((uint32_t)st[top - 1] << 8) | (dist[top - 1] > 255 ? 255 : dist[top - 1]) : 0; }
  void push(int v) {
    if (top >= 512) { std::memmove(st, st + 1, 511 * 2); std::memmove(dist, dist + 1, 511 * 2); top = 511; }
    st[top] = (uint16_t)v; dist[top] = 0; top++;
  }
  void pop() { if (top) top--; }
  // closes(open, b) and isOpener(b) supplied by the caller
  template <class Closes, class Opener>
  void update(int b, Closes closes, Opener opener) {
    bool popped = false;
    if (top) {
      if (closes(st[top - 1], b) || dist[top - 1] >= limit) { top--; popped = true; }
      else dist[top - 1]++;
    }
    if (!(popped && popMode) && opener(b)) push(b);
  }
};

}  // namespace fxcm
