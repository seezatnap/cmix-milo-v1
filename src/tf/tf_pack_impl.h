// tf_pack_impl.h -- internal to tf_pack.cpp (reader) and tf_pack_write.cpp (writer): the
// NP2 range coder, its models, the tensor directory/payload codec (templated on direction),
// and the permutation digits.  Everything has internal linkage.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "tf_internal.h"

namespace tf {
namespace {

// ----------------------------------------------------------------------------- range coder
constexpr size_t kPad = 4096;  // zero bytes behind every decoded stream

struct RDec {
  const uint8_t* p = nullptr;
  size_t n = 0, pos = 0;
  uint32_t range = 0xFFFFFFFFu, code = 0;
  void init(const uint8_t* b, size_t len) {
    p = b;
    n = len;
    pos = 0;
    range = 0xFFFFFFFFu;
    code = 0;
    for (int i = 0; i < 4; i++) code = (code << 8) | byte();
  }
  uint8_t byte() { return pos < n ? p[pos++] : (pos++, 0); }  // past the end: zeros
  int bit(uint32_t p0) {  // p0: 11-bit probability of a zero
    uint32_t bound = (range >> 11) * p0;
    int b = code >= bound;  // branch-free select (the bit is unpredictable)
    uint32_t m = 0u - (uint32_t)b;
    code -= bound & m;
    range = (bound & ~m) | ((range - bound) & m);
    while (range < (1u << 24)) {
      range <<= 8;
      code = (code << 8) | byte();
    }
    return b;
  }
};

struct REnc {
  std::vector<uint8_t> out;
  uint64_t low = 0;
  uint32_t range = 0xFFFFFFFFu;
  uint8_t cache = 0;
  uint64_t cache_size = 1;
  void shift_low() {
    if ((uint32_t)low < 0xFF000000u || (low >> 32) != 0) {
      uint8_t carry = (uint8_t)(low >> 32);
      uint8_t t = cache;
      do {
        out.push_back((uint8_t)(t + carry));
        t = 0xFF;
      } while (--cache_size != 0);
      cache = (uint8_t)(low >> 24);
    }
    cache_size++;
    low = (low & 0x00FFFFFFu) << 8;
  }
  void bit(uint32_t p0, int b) {
    uint32_t bound = (range >> 11) * p0;
    if (b == 0) {
      range = bound;
    } else {
      low += bound;
      range -= bound;
    }
    while (range < (1u << 24)) {
      range <<= 8;
      shift_low();
    }
  }
  void flush() {
    for (int i = 0; i < 5; i++) shift_low();
  }
};

// ----------------------------------------------------------------------------- models
struct Shift {
  uint16_t p = 1024;
  uint32_t prob() const { return p; }
  void upd(int b) {
    if (b == 0)
      p = (uint16_t)(p + ((2048 - p) >> 5));
    else
      p = (uint16_t)(p - (p >> 5));
  }
};
// floor(a / s) for a < 2^23 and 1 <= s <= 8192 without a division: m = floor(2^40/s) + 1 gives
// floor(a*m / 2^40) = floor(a/s) exactly (the error a*(m - 2^40/s)/2^40 < 2^-17 < 1/s).
struct Recip {
  uint64_t m[8193];
  Recip() {
    m[0] = 0;
    for (uint64_t v = 1; v <= 8192; v++) m[v] = ((uint64_t)1 << 40) / v + 1;
  }
};
static const Recip g_recip;

struct Count {
  // The probability is kept with the counts and recomputed at each update, i.e. off the
  // decoder's critical path (the node's next use is later).
  uint16_t n0 = 1, n1 = 1;
  uint16_t p = 1024;  // = clamp(floor(2048*n0 / (n0+n1)), 1, 2047)
  uint32_t prob() const { return p; }
  void upd(int b, uint32_t limit) {
    n1 = (uint16_t)(n1 + b);
    n0 = (uint16_t)(n0 + (b ^ 1));
    if ((uint32_t)n0 + n1 > limit) {
      n0 = n0 >> 1 ? n0 >> 1 : 1;
      n1 = n1 >> 1 ? n1 >> 1 : 1;
    }
    uint32_t q = (uint32_t)(((uint64_t)2048 * n0 * g_recip.m[n0 + n1]) >> 40);
    p = (uint16_t)(q < 1 ? 1 : q > 2047 ? 2047 : q);
  }
};

// The coder is used symmetrically: Coder<false> decodes, Coder<true> encodes.  Templated so
// that the decoder (shipped) carries no encoder code.
template <bool ENC>
struct Coder {
  RDec* d = nullptr;
  REnc* e = nullptr;
  int shift(Shift& s, int b = 0) {
    if (ENC) e->bit(s.prob(), b);
    else b = d->bit(s.prob());
    s.upd(b);
    return b;
  }
  int count(Count& c, uint32_t limit, int b = 0) {
    if (ENC) e->bit(c.prob(), b);
    else b = d->bit(c.prob());
    c.upd(b, limit);
    return b;
  }
};

template <int BITS>
struct ShiftTree {
  Shift n[1 << BITS];
  template <class C>
  __attribute__((noinline)) TF_COLD int code(C& c, int v = 0) {  // shared, not inlined: code size
    int idx = 1;
    for (int i = BITS - 1; i >= 0; i--) idx = 2 * idx + c.shift(n[idx], (v >> i) & 1);
    return idx - (1 << BITS);
  }
};
template <int BITS>
struct CountTree {
  Count n[1 << BITS];
  template <class C>
  __attribute__((noinline)) TF_COLD int code(C& c, uint32_t limit, int v = 0) {
    int idx = 1;
    for (int i = BITS - 1; i >= 0; i--) idx = 2 * idx + c.count(n[idx], limit, (v >> i) & 1);
    return idx - (1 << BITS);
  }
};

// Canonical names seen so far, numbered in order of appearance (models per name are vectors
// indexed by this number).
struct NameTab {
  std::vector<std::string> names;
  int id(const std::string& s) {
    for (size_t i = 0; i < names.size(); i++)
      if (names[i] == s) return (int)i;
    names.push_back(s);
    return (int)names.size() - 1;
  }
};
struct ScaleTrees {
  ShiftTree<8> hi;
  ShiftTree<8> lo[256];
};
// Models that the permutation can disturb (reset at the start of stream B).
struct PermModels {
  CountTree<4> ints[24];
  Count zero_row;
  // per name id (fixed capacity, see DirModels::kMaxNames): row-scale trees, float high bytes
  std::unique_ptr<std::unique_ptr<ScaleTrees>[]> scale{new std::unique_ptr<ScaleTrees>[1024]};
  std::unique_ptr<std::unique_ptr<CountTree<8>[]>[]> fhi{new std::unique_ptr<CountTree<8>[]>[1024]};
  std::unique_ptr<ShiftTree<8>[]> flo{new ShiftTree<8>[256]};
};
// Models that continue across the two streams.
struct DirModels {
  Count name_flag, layer_flag, meta_flag;
  std::vector<std::unique_ptr<CountTree<8>>> chars = std::vector<std::unique_ptr<CountTree<8>>>(65536);  // (c1<<8)|c2
  std::unique_ptr<CountTree<8>[]> meta{new CountTree<8>[256]};
  ShiftTree<8> bf_hi;
  std::unique_ptr<ShiftTree<8>[]> bf_lo{new ShiftTree<8>[256]};
  CountTree<8> plane01[2];
  ShiftTree<8> plane23[2];
  NameTab tab;
  // per name id (fixed capacity: no vector growth code; 76 canonical names in the shipped file)
  static constexpr int kMaxNames = 1024;
  int next_name[kMaxNames];  // id of the name that followed it last (-1: none)
  struct Meta {
    bool set = false;
    uint8_t dtype = 0, enc = 0;
    std::vector<uint32_t> shape;
  };
  std::unique_ptr<Meta[]> last_meta{new Meta[kMaxNames]};
  DirModels() {
    for (int& x : next_name) x = -1;
  }
  int prev_canon = -1;
  int prev_layer = -1;
};

bool is_layer_name(const std::string& canon) { return canon.compare(0, 9, "blocks.#.") == 0; }
TF_COLD std::string canonicalise(const std::string& name, int* layer) {
  *layer = -1;
  if (name.compare(0, 7, "blocks.") != 0) return name;
  size_t i = 7, j = i;
  while (j < name.size() && name[j] >= '0' && name[j] <= '9') j++;
  if (j == i || j >= name.size() || name[j] != '.' || (name[i] == '0' && j - i > 1)) return name;
  *layer = std::atoi(name.substr(i, j - i).c_str());
  return "blocks.#" + name.substr(j);
}
TF_COLD std::string layer_name(const std::string& canon, int layer) {
  char buf[24];
  std::snprintf(buf, sizeof buf, "blocks.%d", layer);
  return buf + canon.substr(8);
}

template <bool ENC>
struct Codec {
  Coder<ENC> c;
  DirModels dir;
  std::unique_ptr<PermModels> pm{new PermModels};
  int meta_prev = 0;
  bool bad = false;  // set on an impossible directory code (corrupt input)

  __attribute__((noinline)) TF_COLD int meta_byte(int v = 0) {
    int r = dir.meta[meta_prev].code(c, 255, v);
    meta_prev = r;
    return r;
  }

  // name + metadata of one tensor; on encode `t` is input, on decode it is filled.
  // returns the canonical name id of the tensor
  __attribute__((noinline)) TF_COLD int directory(Tensor& t, uint8_t& enc) {
    int layer = -1;
    std::string canon;
    if (ENC) canon = canonicalise(t.name, &layer);
    // VERIFIED (spec error): the context of the metadata trees (previous metadata byte) is NOT
    // reset per tensor; it starts at zero once and runs on across tensors (and streams).
    int pred = dir.prev_canon >= 0 ? dir.next_name[dir.prev_canon] : -1;
    bool have_pred = pred >= 0;
    int pflag = 0;
    if (ENC)
      pflag = have_pred && dir.tab.names[pred] == canon &&
              (!is_layer_name(canon) || layer == dir.prev_layer || layer == dir.prev_layer + 1);
    pflag = c.count(dir.name_flag, 255, pflag);
    if (pflag && !have_pred) pflag = 0, bad = true;
    if (pflag) {
      canon = dir.tab.names[pred];
      if (is_layer_name(canon)) {
        int same = ENC ? (layer == dir.prev_layer) : 0;
        same = c.count(dir.layer_flag, 255, same);
        layer = same ? dir.prev_layer : dir.prev_layer + 1;
      }
    } else {
      std::string full = ENC ? t.name : std::string();
      int len = meta_byte((int)full.size());
      if (!ENC) full.resize(len);
      int c1 = 0, c2 = 0;
      for (int i = 0; i < len; i++) {
        int ctx = (c1 << 8) | c2;
        auto& tr = dir.chars[ctx & 0xFFFF];
        if (!tr) tr.reset(new CountTree<8>);
        int ch = tr->code(c, 255, (uint8_t)full[i]);
        full[i] = (char)ch;
        c1 = c2;
        c2 = ch;
      }
      canon = canonicalise(full, &layer);
    }
    int cid = dir.tab.id(canon);
    if (cid >= DirModels::kMaxNames) {
      bad = true;
      cid = 0;
    }
    if (dir.prev_canon >= 0) dir.next_name[dir.prev_canon] = cid;
    dir.prev_canon = cid;
    if (layer >= 0) dir.prev_layer = layer;
    t.name = layer >= 0 ? layer_name(canon, layer) : canon;
    // metadata
    DirModels::Meta& lm = dir.last_meta[cid];
    int mflag = 0;
    uint8_t dt = (uint8_t)t.dtype;
    if (ENC) mflag = lm.set && lm.dtype == dt && lm.enc == enc && lm.shape == t.shape;
    mflag = c.count(dir.meta_flag, 255, mflag);
    if (mflag && !lm.set) mflag = 0, bad = true;
    if (mflag) {
      dt = lm.dtype;
      enc = lm.enc;
      t.shape = lm.shape;
    } else {
      dt = (uint8_t)meta_byte(dt);
      int nd = meta_byte((int)t.shape.size());
      if (!ENC) t.shape.assign(nd, 0);
      for (int i = 0; i < nd; i++) {
        uint32_t v = ENC ? t.shape[i] : 0, r = 0;
        for (int b = 0; b < 4; b++) r |= (uint32_t)meta_byte((v >> (8 * b)) & 255) << (8 * b);
        t.shape[i] = r;
      }
      enc = (uint8_t)meta_byte(enc);
    }
    t.dtype = (DType)dt;
    lm.set = true;
    lm.dtype = dt;
    lm.enc = enc;
    lm.shape = t.shape;
    return cid;
  }

  // floor(X / Y) for 0 <= X < 2^53, 1 <= Y < 2^53: double quotient, corrected exactly
  // Exact floor(X / d) by multiplication: m = floor(2^64 / d) + 1 gives floor(X*m / 2^64) =
  // floor(X / d) whenever X * d < 2^64 (the excess X*(m - 2^64/d)/2^64 < X/2^64 < 1/d).
  static inline uint64_t rmag(uint64_t d) { return (uint64_t)((((unsigned __int128)1) << 64) / d) + 1; }
  static inline uint64_t mdiv(uint64_t X, uint64_t m) { return (uint64_t)(((unsigned __int128)X * m) >> 64); }

  // Decoder for encoding 6 (the bulk of the container), equivalent to the generic code path:
  //  * no division on the serial chain: the tensor-mean M is updated incrementally with its
  //    remainder, the row and column estimates use exact reciprocal multiplications (divisors
  //    k+64 and rows+64 are known in advance), and floor(8*rr*cc / (M*2^16)) =
  //    floor((8*rr*cc >> 16) / M) uses a reciprocal of M renewed only when M changes;
  //  * coder state in registers, branch-free bit decisions and renormalisation, and both
  //    children's probabilities fetched before the bit is known.
  // hot: gcc would otherwise treat it as cold (its only caller is cold) and optimise for size
  __attribute__((noinline, hot)) bool decode_ints(int8_t* q, size_t rows, size_t cols, int64_t* colsum) {
    if (ENC) return false;
    RDec& d = *c.d;
    uint32_t range = d.range, code = d.code;
    size_t pos = d.pos;
    // the stream buffer is padded with kPad zero bytes (bytes past the end read as zero), so
    // refills need no bounds check; a corrupt stream running further is caught once per row
    const uint8_t* P = d.p;
    const size_t limit = d.n + 16;
    auto dec = [&](uint32_t p0) -> uint32_t {
      uint32_t bound = (range >> 11) * p0;
      uint32_t b = code >= bound;
      uint32_t m = 0u - b;
      code -= bound & m;
      range = (bound & ~m) | ((range - bound) & m);
      while (range < (1u << 24)) {  // (a branch-free variant measured slower)
        range <<= 8;
        code = (code << 8) | P[pos++];
      }
      return b;
    };
    std::vector<uint64_t> mk(cols);
    for (size_t k = 0; k < cols; k++) mk[k] = rmag(k + 64);
    // M = floor((T*2^16 + 64*190054) / (N + 64)), updated incrementally
    uint64_t X = 64 * 190054, Y = 64;
    uint64_t M = X / Y;
    int64_t nrows = 0;
    for (size_t r = 0; r < rows; r++) {
      {
        Count& z = pm->zero_row;
        uint32_t b = dec(z.prob());
        z.upd((int)b, 1023);
        if (b) {
          std::memset(q + r * cols, 0, cols);
          continue;
        }
      }
      if (pos > limit) return false;
      uint64_t rs = 0;
      const uint64_t mc = rmag((uint64_t)nrows + 64);
      for (size_t k = 0; k < cols; k++) {
        uint64_t M1 = M < 1 ? 1 : M;
        uint64_t rr = mdiv(rs * 65536 + 64 * M1, mk[k]);
        uint64_t cc = mdiv((uint64_t)colsum[k] * 65536 + 64 * M1, mc);
        // idx = clamp(floor(Z / M) - 8, 0, 23), Z = floor(8*rr*cc / 2^16)
        uint64_t Z = (8 * rr * cc) >> 16;
        uint64_t bq = Z / M1;  // (a reciprocal form measured slower on both machines)
        int idx = bq < 8 ? 0 : bq > 31 ? 23 : (int)(bq - 8);
        Count* tr = pm->ints[idx].n;
        uint32_t x = 1;
        uint32_t p = tr[1].p;
        for (int l = 0; l < 4; l++) {
          Count& nd = tr[x];
          uint32_t pl = tr[2 * x].p, ph = tr[2 * x + 1].p;  // both children, before the bit
          uint32_t b = dec(p);
          nd.upd((int)b, 4095);
          p = b ? ph : pl;
          x = 2 * x + b;
        }
        int v = (int)x - 16 - 7;
        q[r * cols + k] = (int8_t)v;
        uint64_t a = (uint64_t)(v < 0 ? -v : v);
        rs += a;
        colsum[k] += (int64_t)a;
        X += a * 65536;
        Y += 1;
        int64_t sr = (int64_t)(X - M * Y);
        int64_t Yi = (int64_t)Y;
        if (sr >= 2 * Yi || sr < -Yi) {
          M = X / Y;  // large steps: only while N is small
        } else {
          M += (uint64_t)(sr >= Yi);
          M -= (uint64_t)(sr < 0);
        }
      }
      nrows++;
    }
    d.range = range;
    d.code = code;
    d.pos = pos;
    return true;
  }

  TF_COLD bool payload(Tensor& t, int enc, int cid, std::string* err) {
    size_t n = t.numel();
    if (enc == 4 || enc == 5) {  // rotary tables: no payload, kept without data
      t.data.clear();
      return true;
    }
    if (!ENC) t.data.assign(n * dtype_size(t.dtype), 0);
    size_t rows = t.shape.size() >= 2 ? t.shape[0] : 1;
    size_t cols = rows ? n / rows : 0;
    switch (enc) {
      case 6: {  // width-context integers
        if (t.dtype != DType::I8) break;
        int8_t* q = t.i8();
        std::vector<int64_t> colsum(cols, 0);
        int64_t T = 0, N = 0, nrows = 0;
        if (!ENC) return decode_ints(q, rows, cols, colsum.data());
        for (size_t r = 0; r < rows; r++) {
          int zr = 0;
          if (ENC) {
            zr = 1;
            for (size_t k = 0; k < cols; k++) zr &= q[r * cols + k] == 0;
          }
          zr = c.count(pm->zero_row, 1023, zr);
          if (zr) continue;
          int64_t rs = 0;
          for (size_t k = 0; k < cols; k++) {
            int64_t M = (T * 65536 + 64 * 190054) / (N + 64);
            if (M < 1) M = 1;
            int64_t rr = (rs * 65536 + 64 * M) / ((int64_t)k + 64);
            int64_t cc = (colsum[k] * 65536 + 64 * M) / (nrows + 64);
            int64_t b = 8 * rr * cc / (M * 65536) - 8;
            int idx = b < 0 ? 0 : b > 23 ? 23 : (int)b;
            int v = pm->ints[idx].code(c, 4095, ENC ? q[r * cols + k] + 7 : 0) - 7;
            q[r * cols + k] = (int8_t)v;
            int a = v < 0 ? -v : v;
            T += a;
            N++;
            rs += a;
            colsum[k] += a;
          }
          nrows++;
        }
        return true;
      }
      case 8:
      case 2: {  // bf16: high byte, then low byte selected by the high byte
        if (t.dtype != DType::BF16) break;
        ShiftTree<8>* hi;
        ShiftTree<8>* lo;
        if (enc == 8) {
          auto& s = pm->scale[cid];
          if (!s) s.reset(new ScaleTrees);
          hi = &s->hi;
          lo = s->lo;
        } else {
          hi = &dir.bf_hi;
          lo = dir.bf_lo.get();
        }
        uint16_t* v = t.bf16();
        for (size_t i = 0; i < n; i++) {
          int h = hi->code(c, v[i] >> 8);
          int l = lo[h].code(c, v[i] & 255);
          v[i] = (uint16_t)((h << 8) | l);
        }
        return true;
      }
      case 10: {  // float32 with zero low halves: upper 16 bits
        if (t.dtype != DType::F32) break;
        auto& f = pm->fhi[cid];
        if (!f) f.reset(new CountTree<8>[5]);
        uint32_t* v = (uint32_t*)t.data.data();
        for (size_t i = 0; i < n; i++) {
          if (ENC && (v[i] & 0xFFFF)) {
            if (err) *err = "E206";
            return false;
          }
          size_t col = cols ? i % cols : 0;
          int h = f[col < 4 ? col : 4].code(c, 255, v[i] >> 24);
          int l = pm->flo[h].code(c, (v[i] >> 16) & 255);
          v[i] = ((uint32_t)h << 24) | ((uint32_t)l << 16);
        }
        return true;
      }
      case 3: {  // byte planes
        if (dtype_size(t.dtype) != 4) break;
        uint8_t* b = t.data.data();
        for (size_t i = 0; i < n; i++) {
          b[4 * i + 0] = (uint8_t)dir.plane01[0].code(c, 1023, b[4 * i + 0]);
          b[4 * i + 1] = (uint8_t)dir.plane01[1].code(c, 1023, b[4 * i + 1]);
          b[4 * i + 2] = (uint8_t)dir.plane23[0].code(c, b[4 * i + 2]);
          b[4 * i + 3] = (uint8_t)dir.plane23[1].code(c, b[4 * i + 3]);
        }
        return true;
      }
      case 4:
      case 5:  // rotary tables: no payload; the engine computes rotations itself
        return true;
      default:
        break;
    }
    if (err) *err = "E206";
    return false;
  }
};

// ----------------------------------------------------------------------------- permutations
// Lehmer digits of the stored order of the groups of a key tensor, folded into x (low words).
struct BigLow {
  std::vector<uint32_t> w;
  size_t used = 0;  // words above this are zero
  explicit BigLow(size_t words) : w(words, 0) {}
  void muladd(uint32_t m, uint32_t a) {  // x = x*m + a (mod 2^(32*words))
    uint64_t carry = a;
    size_t i = 0;
    for (; i < used; i++) {
      uint64_t t = (uint64_t)w[i] * m + carry;
      w[i] = (uint32_t)t;
      carry = t >> 32;
    }
    if (carry && i < w.size()) {
      w[i] = (uint32_t)carry;
      used = i + 1;
    }
  }
  // divide by m, return remainder (writer side)
  uint32_t divmod(uint32_t m) {
    uint64_t r = 0;
    for (size_t i = w.size(); i-- > 0;) {
      uint64_t cur = (r << 32) | w[i];
      w[i] = (uint32_t)(cur / m);
      r = cur % m;
    }
    return (uint32_t)r;
  }
};


TF_COLD void groups_of(const Tensor& t, int keybits, std::vector<std::pair<size_t, size_t>>* g) {
  size_t R = t.shape.empty() ? 1 : t.shape[0];
  g->clear();
  if (keybits == 0x40) g->push_back({0, R});
  else if (keybits == 0x20)
    for (size_t r = 0; r + 64 <= R; r += 64) g->push_back({r, 64});
  else if (keybits == 0x60) g->push_back({0, R < 64 ? R : 64});
}

// Lehmer digits: digit k = number of rows stored after row k (in its group) that compare
// smaller.  O(g log g): rank the rows by a sort, then count with a Fenwick tree from the end.
// (Rows of a group are distinct; equal rows would make the order unreadable anyway.)
// Digits are folded into x several at a time (x = x*r1*r2*.. + ..) while the multiplier fits
// 32 bits, and only the non-zero low words of x are touched: the same number, far fewer
// multi-word passes.
const uint8_t* g_qs_base;
size_t g_qs_rb;
TF_COLD void fold_digits(const Tensor& t, int keybits, BigLow& x) {
  std::vector<std::pair<size_t, size_t>> gs;
  groups_of(t, keybits, &gs);
  size_t rb = t.shape.empty() ? t.data.size() : t.data.size() / t.shape[0];
  const uint8_t* base = t.data.data();
  for (auto& gr : gs) {
    size_t s = gr.first, g = gr.second;
    std::vector<uint32_t> order(g), rank(g), digit(g), fen(g + 1, 0);
    for (size_t i = 0; i < g; i++) order[i] = (uint32_t)i;
    // libc qsort instead of std::sort (no sort template instantiation); rows of a group are
    // distinct, so the sorted order is unique and does not depend on the algorithm
    g_qs_base = base + s * rb;
    g_qs_rb = rb;
    std::qsort(order.data(), g, sizeof(uint32_t), [](const void* a, const void* b) {
      return std::memcmp(g_qs_base + *(const uint32_t*)a * g_qs_rb, g_qs_base + *(const uint32_t*)b * g_qs_rb, g_qs_rb);
    });
    for (size_t i = 0; i < g; i++) rank[order[i]] = (uint32_t)i;
    for (size_t k = g; k-- > 0;) {  // digit k = #{j > k : rank[j] < rank[k]}
      uint32_t c = 0;
      for (size_t i = rank[k]; i > 0; i -= i & (0 - i)) c += fen[i];
      digit[k] = c;
      for (size_t i = rank[k] + 1; i <= g; i += i & (0 - i)) fen[i]++;
    }
    uint64_t mul = 1, add = 0;
    for (size_t k = 0; k < g; k++) {
      uint64_t r = g - k;
      if (mul * r > 0xFFFFFFFFull) {
        x.muladd((uint32_t)mul, (uint32_t)add);
        mul = 1;
        add = 0;
      }
      mul *= r;
      add = add * r + digit[k];
    }
    x.muladd((uint32_t)mul, (uint32_t)add);
  }
}

inline void put32(std::vector<uint8_t>& o, uint32_t v) {
  for (int i = 0; i < 4; i++) o.push_back((uint8_t)(v >> (8 * i)));
}
inline uint32_t get32(const uint8_t* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24); }

}  // namespace
}  // namespace tf
