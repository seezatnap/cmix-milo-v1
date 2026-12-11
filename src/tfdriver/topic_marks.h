// topic_marks.h -- w151: the block-mark page row "#<word>\n" (SPEC 11 page rows, line 3),
// re-derived for our article order without a table.
//
// The original names blocks of its own article order through a stamped table of page ranges
// and one dictionary word each (a topic noun: the weights saw "#albums", "#football", ... in
// front of 36 % of the training titles).  Our order is computed by the compressor and its
// clusters are not known to the decoder, so the word is derived causally on both sides from
// the pages already coded: the category names ("[[Category:...]]") of the last `window` pages
// of the order, which are pages of the same cluster most of the time.  The word is the
// dictionary word shared by at least `cmin` of those pages with the highest count x idf (idf
// over the category words of all pages seen so far), so that "Living people" or "births" lose
// against "albums".  No mark when no word is shared (cluster boundary or no categories), which
// leaves the row away on incoherent stretches, as the original leaves pages outside its
// topic regions unmarked.
//
// Fed with the pre-rule stream bytes of the pages (the rule view, page_form.cpp); words are
// dictionary code words, so the mark is a 1-3 byte code with an optional cap flag, the form
// of the original's words.  Deterministic: integer counts, one double log2 per candidate
// (the same binary on both sides).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "dict/dict.h"

namespace tfdriver {

class TopicMarks {
 public:
  static constexpr int kMaxWindow = 16, kSet = 24, kName = 96;

  void Init(const dict::Dictionary* d, int window, int cmin, int dfdiv = 16) {
    dfdiv_ = dfdiv < 1 ? 1 : dfdiv;
    window_ = window < 1 ? 1 : window > kMaxWindow ? kMaxWindow : window;
    cmin_ = cmin < 1 ? 1 : cmin;
    npat_ = 0;
    if (!d || d->empty()) return;
    df_.assign(dict::kMaxCoded, 0);
    static const char* kPat[2] = {"[Category:", "[category:"};  // page form: "[[" is "["
    for (const char* s : kPat) {
      const dict::Bytes b = dict::WrtEncodeBody(std::string(s), *d);
      if (b.empty() || b.size() > sizeof(pat_[0]) || b.back() != 0x4A) continue;
      pat_len_[npat_] = int(b.size());
      std::memcpy(pat_[npat_], b.data(), b.size());
      ++npat_;
    }
  }
  bool on() const { return npat_ > 0; }

  // Optional fixed vocabulary (w151 arm "vocab"): only these words may be marks, written in the
  // given form.  Table: per entry the length, then the stream bytes ending in one code word;
  // entries sorted by that word's rank.
  void SetVocab(const uint8_t* t, size_t n) {
    vocab_.clear();
    for (size_t i = 0; i < n;) {
      const int len = t[i];
      if (len < 1 || len > 5 || i + 1 + size_t(len) > n) break;
      int j = 0;
      while (j < len && t[i + 1 + size_t(j)] < 0x80) j++;
      int cl = 0;
      const int r = j < len ? dict::ParseCode(t + i + 1 + j, size_t(len - j), &cl) : -1;
      if (r >= 0) vocab_.push_back({r, uint32_t(i + 1), uint8_t(len)});
      i += 1 + size_t(len);
    }
    vocab_t_ = t;
  }

  // One pre-rule stream byte of the running page.
  void Byte(uint8_t b) {
    if (!npat_) return;
    last_[nlast_++ & 7] = b;
    if (in_name_) {
      if (b == 0x5D || b == 0x51 || b == 0x0A || name_n_ == kName) {  // ']' '|' LF
        CloseName();
      } else {
        name_[name_n_++] = b;
      }
      return;
    }
    if (b != 0x4A) return;  // ':' ends both patterns
    for (int k = 0; k < npat_; k++) {
      const int n = pat_len_[k];
      if (nlast_ < uint64_t(n)) continue;
      bool eq = true;
      for (int i = 0; i < n && eq; i++) eq = last_[(nlast_ - uint64_t(n) + uint64_t(i)) & 7] == pat_[k][i];
      if (eq) {
        in_name_ = true;
        name_n_ = 0;
        return;
      }
    }
  }

  // The running page is complete: its category words enter the counts and the window.
  void PageEnd() {
    if (!npat_) return;
    if (in_name_) CloseName();
    if (cur_n_) {
      ++npages_;
      for (int i = 0; i < cur_n_; i++) ++df_[size_t(cur_[i].rank)];
    }
    Set& s = ring_[head_ % uint64_t(window_)];
    s.n = cur_n_;
    std::memcpy(s.w, cur_, sizeof(Entry) * size_t(cur_n_));
    ++head_;
    cur_n_ = 0;
  }

  // The word of the next page: code bytes (cap flag first if most occurrences were
  // capitalised; with a vocabulary: its form, up to 5 bytes) into w; returns the length, 0 for no mark.
  int Word(uint8_t w[5]) const {
    if (!npat_ || !npages_) return 0;
    struct C { int32_t rank; int c, cap; } c[kMaxWindow * kSet];
    int nc = 0;
    const uint64_t have = head_ < uint64_t(window_) ? head_ : uint64_t(window_);
    for (uint64_t j = 0; j < have; j++) {
      const Set& s = ring_[(head_ - 1 - j) % uint64_t(window_)];
      for (int i = 0; i < s.n; i++) {
        int k = 0;
        while (k < nc && c[k].rank != s.w[i].rank) k++;
        if (k == nc) c[nc++] = {s.w[i].rank, 0, 0};
        c[k].c++;
        c[k].cap += s.w[i].cap;
      }
    }
    int best = -1;
    double bs = 0;
    const double ln = std::log2(double(npages_) + 1.0);
    for (int k = 0; k < nc; k++) {
      if (c[k].c < cmin_) continue;
      // no function words (the 80 one-byte codes) and no words on more than 1/dfdiv of the
      // pages seen ("births", "deaths", "people": present everywhere, they name no topic)
      if (c[k].rank < dict::kBand1End) continue;
      if (vocab_t_ && !FindVocab(c[k].rank)) continue;
      if (npages_ >= 32 && uint64_t(df_[size_t(c[k].rank)]) * uint64_t(dfdiv_) > npages_) continue;
      const double sc = double(c[k].c) * (ln - std::log2(double(df_[size_t(c[k].rank)]) + 1.0));
      if (sc > bs) {  // ties: the first found (the most recent page)
        bs = sc;
        best = k;
      }
    }
    if (best < 0) return 0;
    if (vocab_t_) {
      const Voc* v = FindVocab(c[best].rank);
      std::memcpy(w, vocab_t_ + v->off, v->len);
      return v->len;
    }
    int n = 0;
    if (2 * c[best].cap > c[best].c) w[n++] = 0x40;
    uint8_t code[3];
    const int len = dict::CodeWord(c[best].rank, code);
    for (int i = 0; i < len; i++) w[n++] = code[i];
    return len ? n : 0;
  }

  // the category words of the running page (tools)
  int current(int32_t* ranks) const {
    for (int i = 0; i < cur_n_; i++) ranks[i] = cur_[i].rank;
    return cur_n_;
  }

 private:
  struct Entry { int32_t rank; int cap; };
  struct Set { int n = 0; Entry w[kSet]; };
  struct Voc { int32_t rank; uint32_t off; uint8_t len; };
  const Voc* FindVocab(int32_t r) const {
    size_t lo = 0, hi = vocab_.size();
    while (lo < hi) {
      const size_t m = (lo + hi) / 2;
      if (vocab_[m].rank < r) lo = m + 1;
      else hi = m;
    }
    return lo < vocab_.size() && vocab_[lo].rank == r ? &vocab_[lo] : nullptr;
  }

  void CloseName() {
    in_name_ = false;
    bool cap = false;
    for (int i = 0; i < name_n_;) {
      const uint8_t b = name_[i];
      if (b == 0x40) {
        cap = true;
        i++;
        continue;
      }
      if (b >= 0x80) {
        int len = 1;
        const int r = dict::ParseCode(name_ + i, size_t(name_n_ - i), &len);
        if (r >= 0) {
          Add(r, cap);
          i += len;
        } else {
          i++;
        }
      } else {
        i++;
      }
      cap = false;
    }
    name_n_ = 0;
  }
  void Add(int r, bool cap) {
    for (int i = 0; i < cur_n_; i++)
      if (cur_[i].rank == r) return;
    if (cur_n_ < kSet) cur_[cur_n_++] = {r, cap ? 1 : 0};
  }

  int window_ = 4, cmin_ = 2, dfdiv_ = 16;
  int npat_ = 0;
  uint8_t pat_[2][8];
  int pat_len_[2] = {0, 0};
  uint8_t last_[8];
  uint64_t nlast_ = 0;
  bool in_name_ = false;
  uint8_t name_[kName];
  int name_n_ = 0;
  Entry cur_[kSet];
  int cur_n_ = 0;
  Set ring_[kMaxWindow];
  uint64_t head_ = 0;
  uint32_t npages_ = 0;
  std::vector<uint32_t> df_;
  std::vector<Voc> vocab_;
  const uint8_t* vocab_t_ = nullptr;
};

}  // namespace tfdriver
