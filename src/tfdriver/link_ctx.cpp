// link_ctx.cpp -- the link context "z3" (SPEC 11 "The link context"): for each article,
// pieces of earlier text that link to its title, fed as a prefix behind the title.
//
// Decisions where the spec is silent or names data we do not have:
//   * the interlanguage exclusion lists 143 two-letter codes we do not have: every anchor whose
//     first two tokens are lower-case letters followed by a colon is left out;
//   * the redirect-piece test ("nothing but the redirect mark, blanks, the mention, ']'"):
//     a piece of a redirect page is skipped when, without the mention, it holds at most 12
//     bytes that are not blanks or ']' (the mark in any spelling, optionally behind 0x03);
//   * a needle of two tokens is fanned out over all 208 x 208 pairs as the spec says; this
//     only happens for a capitalised title of three tokens (cap flag + two).
//
// Code size: POD arrays grown with realloc instead of std::vector, one heap sort on packed
// 64-bit keys instead of std::sort instantiations.
#include <cstdlib>
#include <cstring>

#include "impl.h"
#include "tmpfile.h"

namespace tfdriver {

namespace {
constexpr uint8_t kStar = 0x2A, kSemi = 0x4B, kSlash = 0x2F, kUnder = 0x5F;
// kBudget: bytes of pieces (+2 per separator; source-title lines not counted).  w308: 255 (the original's
// 256) cut the prefix of ~45 % of prefixed articles on the ordered T2o shards; 511 gains on both shards
// (81f3740, per shard mean: 383 -370 B, 511 -530 B; on 22b9f0b 191 lost +534 B) for ~+1.0 / +1.7 % more rows.
// w335: TFDRIVER_Z3_SHAPE picks (budget, piece length, piece count); 0 = w308's 511 / 64 / 8 (the program
// before w335, byte for byte); 2 (default) = 768 / 96 / 12: longer pieces, on b79d191 T2o -516 / -240 B,
// T2t -111 B for +0.64 % (AMD) / +0.52 % (Intel) time.  Shapes 1, 3, 9 are the measured alternatives.
// Larger shapes also stop before a piece whose rows (source title included) would not fit the TokBuf.
#ifndef TFDRIVER_Z3_SHAPE
#define TFDRIVER_Z3_SHAPE 2
#endif
#if TFDRIVER_Z3_SHAPE == 0
constexpr int kPieceMax = 64, kSearch = 512, kMaxExamined = 64, kMaxPieces = 8, kBudget = 511;
#elif TFDRIVER_Z3_SHAPE == 1
constexpr int kPieceMax = 64, kSearch = 512, kMaxExamined = 64, kMaxPieces = 12, kBudget = 768;
#elif TFDRIVER_Z3_SHAPE == 2
constexpr int kPieceMax = 96, kSearch = 512, kMaxExamined = 64, kMaxPieces = 12, kBudget = 768;
#elif TFDRIVER_Z3_SHAPE == 3
constexpr int kPieceMax = 96, kSearch = 512, kMaxExamined = 64, kMaxPieces = 16, kBudget = 1024;
#elif TFDRIVER_Z3_SHAPE == 9
constexpr int kPieceMax = 64, kSearch = 512, kMaxExamined = 64, kMaxPieces = 64, kBudget = 1 << 20;
#else
#error "TFDRIVER_Z3_SHAPE: 0, 1, 2, 3 or 9"
#endif

uint64_t Fnv(const uint8_t* p, size_t n) {
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}
bool Lower(uint8_t c) { return c >= 'a' && c <= 'z'; }
bool NoTitleStart(uint8_t c) {
  switch (c) {
    case sb::kLf: case sb::kBlank: case sb::kHash: case sb::kColon: case sb::kLt: case sb::kGt:
    case sb::kLBrace: case sb::kPipe: case sb::kRBrace: case sb::kLBrk: case sb::kRBrk: case kUnder:
      return true;
    default:
      return false;
  }
}
// Room for one more element of `size` bytes in a realloc-grown array (aborts if out of memory,
// as the vectors it replaces would).
void* Room(void* p, size_t n, size_t* cap, size_t size) {
  if (n < *cap) return p;
  *cap = *cap ? *cap * 2 : 1024;
  p = std::realloc(p, *cap * size);
  if (!p) std::abort();
  return p;
}
// Ascending heap sort of 64-bit keys.
void SortKeys(uint64_t* a, size_t n) {
  auto sift = [a](size_t i, size_t m) {
    for (;;) {
      size_t c = 2 * i + 1;
      if (c >= m) return;
      if (c + 1 < m && a[c + 1] > a[c]) c++;
      if (a[i] >= a[c]) return;
      const uint64_t t = a[i];
      a[i] = a[c];
      a[c] = t;
      i = c;
    }
  };
  for (size_t i = n / 2; i-- > 0;) sift(i, n);
  for (size_t m = n; m-- > 1;) {
    const uint64_t t = a[0];
    a[0] = a[m];
    a[m] = t;
    sift(0, m);
  }
}
}  // namespace

LinkContext::LinkContext(int bucket_bits) : bits_(bucket_bits) {
  head_ = static_cast<uint32_t*>(std::calloc(size_t(1) << bits_, sizeof(uint32_t)));
  wbuf_ = static_cast<uint8_t*>(std::malloc(1 << 16));
  if (!head_ || !wbuf_) std::abort();
  file_ = reforge::OpenTempFile();
}

LinkContext::~LinkContext() {
  if (file_) std::fclose(file_);
  std::free(wbuf_);
  std::free(mem_);
  std::free(head_);
  std::free(ents_);
  std::free(fifth_);
  std::free(pages_);
  std::free(cand_);
  std::free(ms_);
}

void LinkContext::Byte(uint8_t b) {
  // copy
  if (!file_) {
    mem_ = static_cast<uint8_t*>(Room(mem_, size_t(n_), &mem_cap_, 1));
    mem_[n_] = b;
  } else {
    wbuf_[wn_++] = b;
    if (wn_ >= (1u << 16)) {
      std::fseek(file_, long(flushed_), SEEK_SET);
      std::fwrite(wbuf_, 1, wn_, file_);
      flushed_ += wn_;
      wn_ = 0;
    }
  }
  const uint64_t p = n_++;
  // page title length
  if (cur_tlen_ < 0 && b == sb::kLf) cur_tlen_ = int(p - cur_start_);
  // anchor index: the opener six places back, five tokens behind it
  std::memmove(last_, last_ + 1, 5);
  last_[5] = b;
  if (p < 5 || last_[0] != sb::kLBrk) return;
  const uint8_t* t = last_ + 1;
  if (NoTitleStart(t[0])) return;
  if (t[1] == sb::kColon && t[2] == kSlash && t[3] == kSlash) return;
  if (Lower(t[0]) && Lower(t[1]) && t[2] == sb::kColon) return;
  const uint64_t h = Fnv(t, 4);
  const uint32_t fold = uint32_t(h >> 32) ^ uint32_t(h);
  const uint32_t bucket = fold & ((1u << bits_) - 1);
  ents_ = static_cast<Ent*>(Room(ents_, ents_n_, &ents_cap_, sizeof(Ent)));
  fifth_ = static_cast<uint8_t*>(Room(fifth_, ents_n_, &fifth_cap_, 1));
  fifth_[ents_n_] = t[4];
  Ent& e = ents_[ents_n_++];
  e.pos = uint32_t(p - 5);
  // an anchor takes >= 6 bytes of a copy addressed by 32 bits, so next < 2^30
  e.next_tag = head_[bucket] | ((fold >> bits_) & 3) << 30;
  head_[bucket] = uint32_t(ents_n_);
}

void LinkContext::PageEnd(bool redirect) {
  if (n_ == cur_start_ && pages_n_) return;  // nothing since the last page start
  pages_ = static_cast<Page*>(Room(pages_, pages_n_, &pages_cap_, sizeof(Page)));
  Page& pg = pages_[pages_n_++];
  pg.start = cur_start_;
  pg.tlen = cur_tlen_ > 0 && cur_tlen_ <= 64 ? cur_tlen_ : 0;
  pg.redirect = redirect;
  cur_start_ = n_;
  cur_tlen_ = -1;
}

void LinkContext::BuildCurrent(TokBuf* out) {
  if (cur_tlen_ < 0) return;
  uint8_t t[64];
  if (cur_tlen_ > 64) {  // Build refuses titles longer than 64
    return;
  }
  Read(cur_start_, size_t(cur_tlen_), t);
  Build(t, cur_tlen_, out);
}

void LinkContext::Read(uint64_t p, size_t n, uint8_t* out) {
  if (!file_) {
    std::memcpy(out, mem_ + p, n);
    return;
  }
  while (n > 0 && p < flushed_) {
    const size_t k = size_t(flushed_ - p < n ? flushed_ - p : n);
    std::fseek(file_, long(p), SEEK_SET);
    if (std::fread(out, 1, k, file_) != k) std::memset(out, 0, k);
    out += k;
    p += k;
    n -= k;
  }
  if (n > 0) std::memcpy(out, wbuf_ + (p - flushed_), n);
}

uint8_t LinkContext::At(uint64_t p) {
  uint8_t b;
  Read(p, 1, &b);
  return b;
}

void LinkContext::Lookup(const uint8_t key[4], int fifth) {
  ++lookups_;
  const uint64_t h = Fnv(key, 4);
  const uint32_t fold = uint32_t(h >> 32) ^ uint32_t(h);
  const uint32_t bucket = fold & ((1u << bits_) - 1);
  const uint8_t tag = uint8_t((fold >> bits_) & 3);
  const size_t first = cand_n_;
  for (uint32_t i = head_[bucket]; i; i = ents_[i - 1].next_tag & 0x3FFFFFFFu) {
    const Ent& e = ents_[i - 1];
    if ((e.next_tag >> 30) != tag || (fifth >= 0 && fifth_[i - 1] != fifth)) continue;
    cand_ = static_cast<uint32_t*>(Room(cand_, cand_n_, &cand_cap_, sizeof(uint32_t)));
    cand_[cand_n_++] = e.pos;
  }
  for (size_t i = first, j = cand_n_; i + 1 < j; i++, j--) {  // ascending
    const uint32_t t = cand_[i];
    cand_[i] = cand_[j - 1];
    cand_[j - 1] = t;
  }
}

void LinkContext::Mentions(const uint8_t* nd, int len, uint64_t limit) {
  if (len < 2) return;
  cand_n_ = 0;
  uint8_t key[4];
  if (len >= 4) {
    std::memcpy(key, nd, 4);
    Lookup(key, len >= 5 ? nd[4] : -1);
  } else {
    for (int a = 0; a < tf::kVocab; a++) {
      if (len == 3) {
        key[0] = nd[0], key[1] = nd[1], key[2] = nd[2], key[3] = uint8_t(ByteOf(a));
        Lookup(key, -1);
      } else {
        for (int c = 0; c < tf::kVocab; c++) {
          key[0] = nd[0], key[1] = nd[1], key[2] = uint8_t(ByteOf(a)), key[3] = uint8_t(ByteOf(c));
          Lookup(key, -1);
        }
      }
    }
  }
  uint8_t buf[72];
  for (size_t i = 0; i < cand_n_; i++) {
    const uint32_t p = cand_[i];
    const uint64_t end = uint64_t(p) + 1 + uint64_t(len);  // m1
    if (end > limit) continue;
    Read(p + 1, size_t(len), buf);
    if (std::memcmp(buf, nd, size_t(len)) != 0) continue;
    ms_ = static_cast<uint64_t*>(Room(ms_, ms_n_, &ms_cap_, sizeof(uint64_t)));
    ms_[ms_n_++] = uint64_t(p) << 8 | uint64_t(len);
  }
}

int LinkContext::PageOf(uint64_t p) const {
  // last page whose start <= p; pages_ ascending by start
  size_t lo = 0, hi = pages_n_;
  while (lo < hi) {
    const size_t mid = (lo + hi) / 2;
    if (pages_[mid].start <= p) lo = mid + 1;
    else hi = mid;
  }
  return int(lo) - 1;
}

void LinkContext::Build(const uint8_t* title, int tn, TokBuf* out) {
  const uint64_t limit = cur_start_;  // the article start
  if (tn < 3 || tn > 64 || pages_n_ < 2) return;
  ms_n_ = 0;
  Mentions(title, tn, limit);
  if (title[0] == sb::kCap) Mentions(title + 1, tn - 1, limit);
  if (!ms_n_) return;
  // by position (and needle length), one mention per position
  SortKeys(ms_, ms_n_);
  size_t nm = 0;
  for (size_t i = 0; i < ms_n_; i++)
    if (!nm || (ms_[i] >> 8) != (ms_[nm - 1] >> 8)) ms_[nm++] = ms_[i];
  struct Piece {
    uint64_t a, b;
    int page, len;
    uint8_t bytes[kPieceMax];
  };
  Piece taken[kMaxPieces];
  int ntaken = 0;
  int examined = 0, cost = 0;
#if TFDRIVER_Z3_SHAPE != 0
  int rows = 1;  // the end row
#endif
  uint8_t bytes[kPieceMax];
  for (size_t k = nm; k-- > 0 && examined < kMaxExamined && ntaken < kMaxPieces;) {
    ++examined;
    const uint64_t m0 = ms_[k] >> 8, m1 = m0 + 1 + (ms_[k] & 255);
    const int pg = PageOf(m0);
    if (pg <= 0) continue;  // the first entry: stream head and page 0
    const uint64_t pstart = pages_[pg].start;
    const uint64_t pend = size_t(pg) + 1 < pages_n_ ? pages_[pg + 1].start : limit;
    // the line around the mention
    const uint64_t lo_lim = m0 > uint64_t(kSearch) ? m0 - kSearch : 0;
    uint64_t ls = m0;
    while (ls > lo_lim && At(ls - 1) != sb::kLf) --ls;
    const uint64_t hi_lim = limit < m1 + kSearch ? limit : m1 + kSearch;
    uint64_t le = m1;
    while (le < hi_lim && At(le) != sb::kLf) ++le;
    uint64_t a, b;
    const int mlen = int(m1 - m0);
    if (mlen >= kPieceMax) {
      a = m0;
      b = m0 + kPieceMax;
    } else {
      const uint64_t budget = uint64_t(kPieceMax - mlen), half = budget / 2;
      const uint64_t before = m0 - ls, after = le - m1;
      if (before >= half && after >= budget - half) {
        a = m0 - half;
        b = m1 + (budget - half);
      } else if (before < half) {
        a = ls;
        b = m1 + (after < budget - before ? after : budget - before);
      } else {
        b = le;
        a = m0 - (before < budget - after ? before : budget - after);
      }
    }
    int blen = int(b - a);  // <= kPieceMax by construction
    Read(a, size_t(blen), bytes);
    // neighbouring rows when the piece has nothing of its own
    bool own = false;
    for (uint64_t i = a; i < m0 && !own; i++) {
      const uint8_t c = bytes[i - a];
      own = !(c == kStar || c == sb::kHash || c == sb::kColon || c == kSemi || c == sb::kBlank);
    }
    for (uint64_t i = m1; i < b && !own; i++) {
      const uint8_t c = bytes[i - a];
      own = !(c == sb::kBlank || (i == m1 && c == sb::kRBrk));
    }
    if (!own) {
      const uint64_t body = pstart + uint64_t(pages_[pg].tlen) + 1;
      uint64_t na = ls, nb = le;  // whole line
      int up = 0, down = 0;
      for (int turn = 0; turn < 4; turn++) {
        if ((turn & 1) == 0 && up < 2 && na > body + 1) {  // one line before
          uint64_t s = na - 1;  // the LF in front of the line
          uint64_t t = s;
          while (t > body && At(t - 1) != sb::kLf) --t;
          if (s > t && (nb - t) <= uint64_t(kPieceMax)) na = t, ++up;
        } else if ((turn & 1) == 1 && down < 2 && nb + 1 < pend) {  // one line after
          uint64_t t = nb + 1;
          uint64_t e = t;
          while (e < pend && e < limit && At(e) != sb::kLf) ++e;
          if (e > t && (e - na) <= uint64_t(kPieceMax)) nb = e, ++down;
        }
      }
      if (nb - na <= uint64_t(kPieceMax) && (up || down)) {
        a = na;
        b = nb;
        blen = int(b - a);
        Read(a, size_t(blen), bytes);
      }
    }
    if (b > limit) continue;  // causality: impossible by construction
    bool skip = false;
    for (int t = 0; t < ntaken; t++) {
      const Piece& x = taken[t];
      if (a < x.b && x.a < b) skip = true;
      if (x.page == pg && x.len == blen && std::memcmp(x.bytes, bytes, size_t(blen)) == 0) skip = true;
    }
    if (skip) continue;
    if (pages_[pg].redirect) {
      int rest = 0;
      for (uint64_t i = a; i < b; i++) {
        if (i >= m0 && i < m1) continue;
        const uint8_t c = bytes[i - a];
        if (c != sb::kBlank && c != sb::kRBrk && c != sb::kLf) ++rest;
      }
      if (rest <= 12) continue;
    }
    const int c = blen + (ntaken ? 2 : 0);
    if (cost + c > kBudget) break;
#if TFDRIVER_Z3_SHAPE != 0
#define W335_CLAMP ((void)0)
    {  // w335: rows this set would emit with the new piece (worst case: its page new on both sides, + 2 separator)
      const int add = blen + 2 + (pages_[pg].redirect || pages_[pg].tlen <= 0 ? 0 : pages_[pg].tlen + 2);
      if (rows + add + 1 > TokBuf::kCap) { W335_CLAMP; break; }
      rows += add;
    }
#endif
    cost += c;
    Piece& np = taken[ntaken++];
    np.a = a;
    np.b = b;
    np.page = pg;
    np.len = blen;
    std::memcpy(np.bytes, bytes, size_t(blen));
  }
  if (!ntaken) return;
  // oldest first (insertion sort; at most 8 pieces, distinct starts)
  int order[kMaxPieces];
  for (int i = 0; i < ntaken; i++) {
    int j = i;
    while (j > 0 && taken[order[j - 1]].a > taken[i].a) {
      order[j] = order[j - 1];
      j--;
    }
    order[j] = i;
  }
  const int lf = TokenOf(sb::kLf);
  int prev_page = -1;
  for (int i = 0; i < ntaken; i++) {
    if (i) {
      out->push(lf);
      out->push(lf);
    }
    const Piece& p = taken[order[i]];
    if (p.page != prev_page) {
      const Page& pg = pages_[p.page];
      if (!pg.redirect && pg.tlen > 0) {
        uint8_t t[64];
        Read(pg.start, size_t(pg.tlen), t);
        out->bytes(t, size_t(pg.tlen));
        out->push(TokenOf(sb::kColon));
        out->push(TokenOf(sb::kBlank));
      }
      prev_page = p.page;
    }
    out->bytes(p.bytes, size_t(p.len));
  }
  out->push(kTokLinkEnd);
}

}  // namespace tfdriver
