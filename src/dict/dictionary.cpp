// dictionary.cpp - code plan, frozen alphabet, word list, article reading, byte sink, files.
// Decompressor side (see internal.h for the split).  Cold.
#include <cstdio>
#include <cstring>

#include "internal.h"

namespace dict {

// ------------------------------------------------------------------------------- code plan
int CodeWord(int r, uint8_t out[3]) {
  if (r < 0 || r >= kMaxCoded) return 0;
  if (r < kBand1End) {
    out[0] = uint8_t(0x80 + r);
    return 1;
  }
  if (r < kBand2End) {
    int q = r - kBand1End;
    out[0] = uint8_t(0xD0 + q / 80);
    out[1] = uint8_t(0x80 + q % 80);
    return 2;
  }
  // bands 3 and 4: first byte groups of 2,560 (band 3) or 1,280 (band 4) ranks, second byte
  // from 0xD0 (32 groups of 80) or 0xF0 (16 groups of 80)
  bool b3 = r < kBand3End;
  int q = r - (b3 ? kBand2End : kBand3End);
  int g = b3 ? 2560 : 1280;
  out[0] = uint8_t(0xF0 + q / g);
  out[1] = uint8_t((b3 ? 0xD0 : 0xF0) + (q % g) / 80);
  out[2] = uint8_t(0x80 + q % 80);
  return 3;
}

int ParseCode(const uint8_t* p, size_t avail, int* len) {
  if (avail < 1) return -2;
  int b0 = p[0];
  if (b0 < 0x80) return -1;
  if (b0 <= 0xCF) {
    *len = 1;
    return b0 - 0x80;
  }
  if (avail < 2) return -2;
  int b1 = p[1];
  if (b1 < 0x80) return -1;
  if (b1 <= 0xCF) {  // two-byte code (lead 0xD0..0xFF)
    *len = 2;
    return kBand1End + (b0 - 0xD0) * 80 + (b1 - 0x80);
  }
  // three-byte code; a lead below 0xF0 with a second byte >= 0xD0 is never produced
  if (b0 < 0xF0) return -1;
  if (avail < 3) return -2;
  int b2 = p[2];
  if (b2 < 0x80 || b2 > 0xCF) return -1;
  *len = 3;
  if (b1 < 0xF0) return kBand2End + (b0 - 0xF0) * 2560 + (b1 - 0xD0) * 80 + (b2 - 0x80);
  return kBand3End + (b0 - 0xF0) * 1280 + (b1 - 0xF0) * 80 + (b2 - 0x80);
}

// ------------------------------------------------------------------------------- alphabet
namespace {
// The frozen set as ranges (stream values), expanded at first use: 9 ranges instead of a
// 32-byte bitmap plus a 256-entry index table in the image (generation takes ~1 us).
const uint8_t kRanges[][2] = {{0x01, 0x07}, {0x09, 0x0C}, {0x20, 0x39}, {0x40, 0x40}, {0x4A, 0x53},
                              {0x58, 0x58}, {0x5B, 0x5F}, {0x61, 0x7A}, {0x80, 0xFF}};
struct Frozen {
  uint8_t bits[32];
  int16_t index[256];
  in::Tables t;
  Frozen() {
    memset(bits, 0, sizeof bits);
    for (auto& r : kRanges)
      for (int v = r[0]; v <= r[1]; v++) bits[v >> 3] |= uint8_t(1 << (v & 7));
    int k = 0;
    for (int v = 0; v < 256; v++) {
      bool m = (bits[v >> 3] >> (v & 7)) & 1;
      index[v] = m ? int16_t(k++) : int16_t(-1);
    }
    for (int c = 0; c < 256; c++) {
      uint8_t pc = Permute(uint8_t(c));
      t.perm[c] = pc;
      uint8_t cl;
      if (c >= 'a' && c <= 'z') cl = 1;
      else if (c >= 'A' && c <= 'Z') cl = 2;
      else if (c == kEndUpper || c == kUpperFlag || c == kEscape || c == kCapFlag) cl = 3;
      else if (c >= 0x80) cl = 5;
      else if (index[pc] < 0) cl = 4;
      else cl = 0;
      t.cls[c] = cl;
    }
  }
};
const Frozen& F() {
  static const Frozen f;
  return f;
}
}  // namespace

bool InFrozenSet(uint8_t c) { return F().index[c] >= 0; }
int FrozenIndex(uint8_t c) { return F().index[c]; }

DICT_COLD_BEGIN
const uint8_t* FrozenBitmap() { return F().bits; }

namespace in {
const Tables& Tab() { return F().t; }

// ------------------------------------------------------------------------------- byte sink
void Sink::Grow(size_t k) {
  size_t c = cap * 2 + k + 4096;
  v->resize(c);
  p = v->data();
  cap = c;
}
void Sink::Put(const uint8_t* s, size_t k) {
  if (cap - n < k) Grow(k);
  if (k) memcpy(p + n, s, k);
  n += k;
}
void Sink::Done() { v->resize(n); }

void Put1(Bytes* v, uint8_t c) { v->push_back(c); }
void PutN(Bytes* v, const uint8_t* s, size_t k) {
  size_t n = v->size();
  v->resize(n + k);
  if (k) memcpy(v->data() + n, s, k);
}
void Assign(Bytes* v, const uint8_t* s, size_t k) {
  v->resize(k);
  if (k) memcpy(v->data(), s, k);
}
}  // namespace in

// ------------------------------------------------------------------------------- Dictionary
namespace {
inline uint32_t Fnv1a(const char* p, size_t n) {
  uint32_t h = 2166136261u;
  for (size_t i = 0; i < n; i++) h = (h ^ uint8_t(p[i])) * 16777619u;
  return h;
}
bool Err(std::string* err, const char* m) {
  if (err) *err = m;
  return false;
}
}  // namespace

Dictionary::Dictionary() = default;
Dictionary::~Dictionary() = default;
Dictionary::Dictionary(const Dictionary&) = default;
Dictionary& Dictionary::operator=(const Dictionary&) = default;

bool Dictionary::SetWords(const std::vector<std::string>& words, std::string* err) {
  if (words.size() > size_t(kMaxCoded)) return Err(err, "E171");
  for (auto& w : words) {
    if (w.empty() || w.size() > size_t(kMaxWordLen)) return Err(err, "E172");
    for (char c : w)
      if (c < 'a' || c > 'z') return Err(err, "E173");
  }
  words_ = words;
  if (!BuildIndex()) {
    words_.clear();
    BuildIndex();
    return Err(err, "E174");
  }
  return true;
}

// Returns false on a duplicate word.
bool Dictionary::BuildIndex() {
  size_t cap = 16;
  while (cap < words_.size() * 4) cap <<= 1;
  table_ = std::vector<uint32_t>(cap);  // (vector::assign instantiates ~1 KB more)
  mask_ = uint32_t(cap - 1);
  max_len_ = 0;
  for (size_t i = 0; i < words_.size(); i++) {
    const std::string& w = words_[i];
    if (int(w.size()) > max_len_) max_len_ = int(w.size());
    uint32_t h = Fnv1a(w.data(), w.size()) & mask_;
    while (table_[h]) {
      if (words_[table_[h] - 1] == w) return false;
      h = (h + 1) & mask_;
    }
    table_[h] = uint32_t(i + 1);
  }
  return true;
}

int Dictionary::Find(const char* w, size_t n) const {
  if (words_.empty() || n == 0 || n > size_t(kMaxWordLen)) return -1;
  uint32_t h = Fnv1a(w, n) & mask_;
  while (uint32_t v = table_[h]) {
    const std::string& o = words_[v - 1];
    if (o.size() == n && memcmp(o.data(), w, n) == 0) return int(v - 1);
    h = (h + 1) & mask_;
  }
  return -1;
}

bool Dictionary::LoadText(const uint8_t* p, size_t n, std::string* err) {
  std::vector<std::string> w;
  for (size_t i = 0; i < n;) {
    if (p[i] < 'a' || p[i] > 'z') {
      i++;
      continue;
    }
    size_t j = i;
    while (j < n && p[j] >= 'a' && p[j] <= 'z') j++;
    w.emplace_back(reinterpret_cast<const char*>(p + i), j - i);
    i = j;
  }
  return SetWords(w, err);
}

bool Dictionary::LoadFile(const std::string& path, std::string* err) {
  Bytes b;
  if (!ReadFile(path, &b)) return Err(err, "E175");
  return LoadText(b.data(), b.size(), err);
}

Bytes Dictionary::ToText() const {
  Bytes out;
  for (auto& w : words_) {
    in::PutN(&out, reinterpret_cast<const uint8_t*>(w.data()), w.size());
    in::Put1(&out, '\n');
  }
  return out;
}

bool Dictionary::SaveFile(const std::string& path) const { return WriteFile(path, ToText()); }

// ------------------------------------------------------------------------------- article
// Entmarken + Dekodieren: empty lines (run marks) are dropped, a line feed closes a word,
// a code is replaced by the letters of an earlier word.
bool DictFromArticle(const uint8_t* p, size_t n, Dictionary* d, std::string* err) {
  std::vector<std::string> W;
  std::string cur;
  bool prev_lf = false;
  for (size_t i = 0; i < n;) {
    uint8_t c = p[i];
    if (c == '\n') {
      i++;
      if (prev_lf) continue;  // run mark
      if (cur.empty()) return Err(err, "E176");
      W.push_back(cur);
      cur.clear();
      prev_lf = true;
      continue;
    }
    prev_lf = false;
    if (c >= 'a' && c <= 'z') {
      cur.push_back(char(c));
      i++;
    } else if (c >= 0x80) {
      int len = 0;
      int r = ParseCode(p + i, n - i, &len);
      if (r < 0 || size_t(r) >= W.size()) return Err(err, "E177");
      cur += W[size_t(r)];
      i += size_t(len);
    } else {
      return Err(err, "E178");
    }
  }
  if (!cur.empty()) return Err(err, "E179");
  return d->SetWords(W, err);
}

// ------------------------------------------------------------------------------- files
bool ReadFile(const std::string& path, Bytes* out) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) return false;
  fseeko(f, 0, SEEK_END);
  long long sz = ftello(f);
  fseeko(f, 0, SEEK_SET);
  bool ok = sz >= 0;
  if (ok) {
    out->resize(size_t(sz));
    ok = (sz ? fread(out->data(), 1, size_t(sz), f) : 0) == size_t(sz);
  }
  fclose(f);
  return ok;
}

bool WriteFile(const std::string& path, const Bytes& b) {
  FILE* f = fopen(path.c_str(), "wb");
  if (!f) return false;
  bool ok = (b.empty() ? 0 : fwrite(b.data(), 1, b.size(), f)) == b.size();
  ok = (fclose(f) == 0) && ok;
  return ok;
}

DICT_COLD_END

}  // namespace dict
