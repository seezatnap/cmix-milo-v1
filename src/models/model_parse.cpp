// model_parse.cpp — per-byte parsers of the layer of SPEC chapter 7: the bracket byte
// model's stack and statistics, and the grammar match parser (title echo, piped links).
// Branchy byte-at-a-time code, built for size (src/models/module.mk).
#include <cstring>

#include "layer.h"

namespace models {
namespace detail {

// ------------------------------------------------------------------ bracket byte model
void BracketByteModel::setFrom(int oi, uint8_t opener, int d) {
  float p = float(closings[oi][d]) / float(opportunities[oi][d]);
  special = closerOf(opener);
  ps = p;
  q = (1.0f - p) / 255.0f;
}

void BracketByteModel::byteUpdate(uint8_t c) {
  special = -1;
  ps = 0;
  q = 1;
  const int oi = opIndex(c);
  const bool quote = c == '\'' || c == '"';
  if (depth == 0 || (oi >= 0 && !(quote && sop[depth - 1] == c))) {
    if (oi >= 0) {
      sop[depth] = c;
      sdist[depth] = 0;
      depth++;
      if (depth > kStackLimit) {  // drop the bottom entry
        std::memmove(sop, sop + 1, size_t(depth - 1));
        std::memmove(sdist, sdist + 1, size_t(depth - 1) * sizeof(sdist[0]));
        depth--;
      }
      setFrom(oi, c, 0);
    }
    return;
  }
  const int t = depth - 1;
  const int toi = opIndex(sop[t]);
  const int d = sdist[t];
  const bool closes = c == closerOf(sop[t]);
  opportunities[toi][d]++;
  if (closes) closings[toi][d]++;
  if (opportunities[toi][d] > kStatLimit) {
    opportunities[toi][d] >>= 1;
    closings[toi][d] >>= 1;
  }
  if (closes || d >= kDistLimit - 1) {
    depth--;
    if (depth) setFrom(opIndex(sop[depth - 1]), sop[depth - 1], sdist[depth - 1]);
  } else {
    sdist[t] = uint16_t(d + 1);
    setFrom(toi, sop[t], d + 1);
  }
}


// ------------------------------------------------------------------ grammar match
static const uint64_t kPageEnd = 0x20204C2FDF984E0Aull;  // "  L/" DF 98 "N\n"

void GrammarMatch::byteUpdate(uint8_t c) {
  last8 = (last8 << 8) | c;
  // ---- title tracker (echo family)
  if (capturing) {
    if (c == 10) {
      capturing = false;
      tlen = caplen;
      echo = 0;
      if (tlen > 0) {
        std::memcpy(title, cap, size_t(tlen));
        fail[0] = 0;
        int k = 0;
        for (int i = 1; i < tlen; i++) {
          while (k > 0 && title[i] != title[k]) k = fail[k - 1];
          if (title[i] == title[k]) k++;
          fail[i] = k;
        }
      }
    } else if (caplen == 256) {  // 257th byte: abandon, this page has no title
      capturing = false;
      tlen = 0;
    } else {
      cap[caplen++] = c;
    }
  } else if (tlen > 0) {
    int m = echo;
    while (m > 0 && title[m] != c) m = fail[m - 1];
    if (title[m] == c) m++;
    if (m == tlen) m = fail[tlen - 1];
    echo = m;
  }
  if (last8 == kPageEnd) {
    tlen = 0;
    echo = 0;
    capturing = true;
    caplen = 0;
  }
  // ---- bracket tracker (piped-link family)
  if (c == '[') {
    bs = TARGET;
    targlen = 0;
  } else {
    switch (bs) {
      case TARGET:
        if (c == 'Q') {
          if (targlen >= 1) {
            bs = LABEL;
            copypos = (target[0] == 64 && targlen > 1) ? 1 : 0;
            labelcount = 0;
          } else {
            bs = IDLE;
          }
        } else if (c == ']' || isAbort(c) || targlen == 512) {
          bs = IDLE;
        } else {
          target[targlen++] = c;
        }
        break;
      case LABEL:
        labelcount++;
        if (c == ']' || isAbort(c)) {
          bs = IDLE;
        } else if (c == 'Q') {
          bs = SCAN;
        } else if (c == target[copypos]) {
          if (++copypos == targlen) bs = POST;
        } else if (c == 64 && labelcount == 1 && copypos == 1) {
          // capital mark on the first label byte of a capitalised target: tolerated
        } else {
          bs = SCAN;
        }
        break;
      case POST:
        labelcount++;
        bs = (c == ']' || isAbort(c)) ? IDLE : SCAN;
        break;
      case SCAN:
        labelcount++;
        if (c == ']' || isAbort(c) || labelcount > 512) bs = IDLE;
        break;
      default:
        break;
    }
  }
  // ---- export
  has = false;
  if (bs == LABEL && copypos < targlen) {
    expected = target[copypos];
    sidx = copypos < 31 ? copypos : 31;
    has = true;
  } else if (bs == POST) {
    expected = ']';
    sidx = 32;
    has = true;
  } else if (!capturing && tlen > 0 && echo >= 2 && echo < tlen) {
    expected = title[echo];
    sidx = 64 + (echo < 31 ? echo : 31);
    has = true;
  }
  bitpos = 7;
}



}  // namespace detail

// Experiment path only (Config::flags kSpecIndirect): the spec's overlapping-row layout.
void ModelLayer::Impl::specIndirectRows() {
  for (int i = 0; i < kNumIndirect; i++) {
    IndirectModel& I = im[i];
    const uint64_t row = (257ull * *I.ctx + I.offset) % (itabBytes - 257);
    I.bucket = itab + row;
    for (int o = 0; o < 256; o += 64) prefetchW(I.bucket + o);
  }
}

}  // namespace models
