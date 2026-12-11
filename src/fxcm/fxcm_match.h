// fxcm_match.h - match model of the fxcm text model (SPEC ch. 8 "The match model" and
// ch. 7 "Match recovery in the text model's match model").
#pragma once
#include "fxcm_prim.h"

namespace fxcm {

void* bigAlloc(size_t bytes);
void bigFree(void* p, size_t bytes);

struct MatchModel {
  static constexpr int MAXC = 4;
  static constexpr int MAXLEN = 62;
  struct Cand {
    uint32_t ptr;      // position of the expected byte
    int len;           // rebased length (0 = no live match)
    int delta;         // mismatched during this byte
    uint32_t bakPtr;   // backup (aligned to the current position)
    int bakLen;        // 0 = no backup
    int miss;          // recovery attempts
    int recov;         // bytes run since a recovery (0 = not recovered)
    int expByte;       // expected byte of this byte (valid while len>0 or delta)
  };
  // 2^22 buckets of 4 positions (24 bits each) + 8-bit check per position
  uint32_t* ht = nullptr;
  size_t htBytes = 0;
  uint32_t hmask = 0;
  Cand c[MAXC];
  int nc = 0;
  int best = -1;
  const uint8_t* buf = nullptr;
  uint32_t bufMask = 0;
  StateMap1 sm[3];
  int16_t* in = nullptr;  // 7 inputs
  int isMatch = 0;        // best live length
  int expBit = 0;

  void init(const uint8_t* buffer, uint32_t bmask, int memShift, int smallShift);  // cold
  void release();
  FXCM_INLINE uint8_t at(uint32_t p) const { return buf[p & bufMask]; }
  bool isCand(uint32_t p) const {
    for (int i = 0; i < nc; i++) if ((c[i].len > 0 || c[i].delta) && c[i].ptr == p) return true;
    return false;
  }
  // per bit: y is the bit just coded at position bpos (0..7, before increment)
  FXCM_INLINE void updateBit(int y, int bposOld) {
    for (int i = 0; i < 3; i++) sm[i].update(y, K.sm1Lim);
    for (int i = 0; i < nc; i++) {
      Cand& k = c[i];
      if (k.len > 0) {
        int eb = (k.expByte >> (7 - bposOld)) & 1;
        if (eb != y) {
          if (k.recov == 0) { k.bakLen = k.len; k.bakPtr = k.ptr; k.miss = 0; }
          else { k.bakLen = 0; k.recov = 0; }  // a mismatch during recovery drops the backup
          k.len = 0;
          k.delta = 1;
        }
      }
    }
  }
  // at a byte boundary: pos = number of bytes in the history (c1 = buf[pos-1])
  FXCM_NOINLINE void updateByte(uint32_t pos, int c1, uint32_t h9, uint32_t h7, uint32_t h5, uint32_t hw, bool wordChanged) {
    for (int i = 0; i < nc; i++) {
      Cand& k = c[i];
      if (k.len > 0) {
        k.ptr++;
        if (k.len < MAXLEN) k.len++;
        if (k.recov > 0 && ++k.recov > 3) { k.recov = 0; k.bakLen = 0; k.miss = 0; }
      } else if (k.bakLen > 0) {
        if (k.delta) {
          // the mismatched byte: align the backup to the next position
          k.bakPtr++;
        } else {
          // one full byte without a match: test substitution, deletion, insertion, +2, -2
          static const int offs[5] = {0, 1, -1, 2, -2};
          bool hit = false;
          for (int o : offs) {
            uint32_t p = k.bakPtr + (uint32_t)o;
            if (o < 0 && k.bakPtr < (uint32_t)(-o)) continue;
            if (p >= pos - 1) continue;
            if (at(p) == (uint8_t)c1) {
              k.ptr = p + 1;
              k.len = k.bakLen;
              k.recov = 1;
              hit = true;
              break;
            }
          }
          if (!hit) {
            if (++k.miss >= 3) k.bakLen = 0;
            else k.bakPtr++;
          }
        }
      }
      k.delta = 0;
    }
    // drop dead candidates
    int j = 0;
    for (int i = 0; i < nc; i++)
      if (c[i].len > 0 || c[i].bakLen > 0) c[j++] = c[i];
    nc = j;
    // new candidates
    const uint32_t hs[4] = {h9, h7, h5, hw};
    static const int minLen[4] = {9, 7, 5, 5};
    for (int q = 0; q < 4; q++) {
      if (q == 3 && !wordChanged) continue;
      uint32_t hh = finalize32(hs[q] + (uint32_t)q * 0x9E3779B9u);
      uint32_t* b = ht + (size_t)(hh & hmask) * 4;
      uint32_t chk = hh >> 24;
      for (int e = 0; e < 4 && nc < MAXC; e++) {
        uint32_t v = b[e];
        if (!v || (v >> 24) != chk) continue;
        // positions are stored modulo 2^24; reconstruct relative to pos
        uint32_t d = (pos - (v & 0xFFFFFF)) & 0xFFFFFF;
        if (d == 0 || d + 80 >= bufMask || d > pos) continue;
        uint32_t pp = pos - d;
        if (isCand(pp)) continue;
        int L = 0;
        while (L < MAXLEN + 4 && L < (int)pp && at(pp - 1 - L) == at(pos - 1 - L)) L++;
        if (L < minLen[q]) continue;
        Cand& k = c[nc++];
        std::memset(&k, 0, sizeof(k));
        k.ptr = pp;
        k.len = L - 4;
        if (k.len > MAXLEN) k.len = MAXLEN;
        if (k.len < 1) k.len = 1;
      }
      // insert current position at the front
      b[3] = b[2]; b[2] = b[1]; b[1] = b[0];
      b[0] = (chk << 24) | (pos & 0xFFFFFF);
    }
    for (int i = 0; i < nc; i++) if (c[i].len > 0) c[i].expByte = at(c[i].ptr);
  }
  void prefetch(uint32_t h) const {
    uint32_t hh = finalize32(h);
    FXCM_PREFETCH(ht + (size_t)(hh & hmask) * 4);
  }
  // per bit prediction; returns best live length
  FXCM_INLINE void predict(int bpos, int c0, int c1) {
    best = -1;
    int bpr = -1;
    for (int i = 0; i < nc; i++) {
      const Cand& k = c[i];
      int pri;
      if (k.len > 0) pri = (1 << 20) | ((k.len >> 1) << 12);
      else if (k.delta) pri = 0;
      else continue;
      // more recent position wins ties
      if (pri > bpr || (pri == bpr && best >= 0 && k.ptr > c[best].ptr)) { bpr = pri; best = i; }
    }
    int16_t* o = in;
    isMatch = 0;
    if (best >= 0 && c[best].len > 0) {
      const Cand& k = c[best];
      int eb = (k.expByte >> (7 - bpos)) & 1;
      expBit = eb;
      isMatch = k.len;
      int v = K.matchK * k.len;
      if (v > 2047) v = 2047;
      o[0] = (int16_t)(eb ? v : -v);
      int ql = k.len <= 16 ? k.len - 1 : 12 + k.len / 4;
      if (ql > 31) ql = 31;
      // +1: the spec's "context 0 = no context" quirk is avoided
      int p0 = sm[0].p((uint32_t)(((ql * 2 + eb) * 8 + bpos) + 1));
      o[1] = (int16_t)(stretch(p0) >> 2);
      o[2] = (int16_t)((p0 - 2048) >> 3);
      int p1 = sm[1].p((uint32_t)((k.expByte * 8 + bpos) * 256 + c1));
      o[3] = (int16_t)(stretch(p1) >> 2);
      o[4] = (int16_t)((p1 - 2048) >> 3);
      o[5] = o[6] = 0;
    } else {
      expBit = 0;
      o[0] = o[1] = o[2] = o[3] = o[4] = 0;
      if (best >= 0 && c[best].delta) {
        int p2 = sm[2].p((uint32_t)((c[best].expByte & 255) * 256 + c0));
        o[5] = (int16_t)(stretch(p2) >> 2);
        o[6] = (int16_t)((p2 - 2048) >> 3);
      } else {
        o[5] = o[6] = 0;
      }
    }
  }
};

}  // namespace fxcm
