// census_common_enc.cpp - COMPRESSOR-ONLY page helpers: the template predicate's body test,
// kind detection, unit cutting, the frozen alphabet and the encoder's word tables.
#include "census_internal.h"

namespace census {
namespace detail {

const char* const kKindWords[8] = {"county", "city", "town", "village", "CDP", "township", "borough", ""};
const char* const kCountySuffix[5] = {" County", " Parish", " Borough", " Census Area", " Township"};
const char* const kDirections[8] = {"northeast", "northwest", "southeast", "southwest", "north", "south", "east", "west"};

bool nimmt_body(const char* body, size_t n) {
  if (memfind(body, n, " people, ", 9) && memfind(body, n, " households, and ", 17) &&
      memfind(body, n, " families residing in the ", 26)) return true;
  // A rewritten opening can leave the other demographic sentences intact.
  constexpr char race[] = "racial makeup of the ";
  constexpr char household[] = "average household size";
  return memfind(body, n, race, sizeof(race) - 1) &&
         memfind(body, n, household, sizeof(household) - 1);
}

int kind_of_body(const char* body, size_t n) {
  static const char lit[] = " families residing in the ";
  const char* f = memfind(body, n, lit, 26);
  if (!f) return 7;
  const char* w = f + 26;
  const char* e = body + n;
  const char* q = w;
  while (q < e && is_alnum((uint8_t)*q)) ++q;
  if (q >= e || *q != '.') return 7;
  size_t l = q - w;
  for (int k = 0; k < 7; ++k)
    if (strlen(kKindWords[k]) == l && memcmp(w, kKindWords[k], l) == 0) return k;
  return 7;
}

void einheiten(const char* body, size_t n, std::vector<uint32_t>& ends) {
  ends.clear();
  int depth = 0;
  size_t i = 0;
  while (i < n) {
    uint8_t c = (uint8_t)body[i];
    if (c == '\n') {
      depth = 0;
      ends.push_back((uint32_t)(i + 1));
      ++i;
      continue;
    }
    if (c == '[' && i + 1 < n && body[i + 1] == '[') { ++depth; i += 2; continue; }
    if (c == ']' && i + 1 < n && body[i + 1] == ']') { if (depth > 0) --depth; i += 2; continue; }
    if (c == '.' && depth == 0 && i + 1 < n && body[i + 1] == ' ') {
      size_t j = i + 1;
      while (j < n && body[j] == ' ') ++j;
      // SPEC: the byte behind the spaces is neither a lower-case letter nor a line feed.
      // Decision: spaces running to the end of the body end the unit at the body end anyway.
      if (j >= n) { i = j; continue; }
      uint8_t d = (uint8_t)body[j];
      if (!(d >= 'a' && d <= 'z') && d != '\n') {
        ends.push_back((uint32_t)j);
        i = j;
        continue;
      }
      i = j;
      continue;
    }
    ++i;
  }
  if (ends.empty() || ends.back() != n) ends.push_back((uint32_t)n);
  if (n == 0) ends.clear();
}

bool in_default_alphabet(uint8_t c) {
  return (c >= 1 && c <= 7) || (c >= 9 && c <= 12) || (c >= 32 && c <= 57) || c == 64 ||
         (c >= 74 && c <= 83) || c == 88 || (c >= 91 && c <= 95) || (c >= 97 && c <= 122) ||
         c >= 128;
}

static uint64_t fnv64(const std::string& s) {
  uint64_t h = 1469598103934665603ULL;
  for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
  return h;
}
int StrMap::find(const std::string& k) const {
  for (int i = h_.find(fnv64(k)); i >= 0; i = next_[i])
    if (keys_[i] == k) return vals_[i];
  return -1;
}
void StrMap::set(const std::string& k, int v) {
  for (int i = h_.find(fnv64(k)); i >= 0; i = next_[i])
    if (keys_[i] == k) { vals_[i] = v; return; }
  insert(k, v);
}
int StrMap::insert(const std::string& k, int v) {
  uint64_t h = fnv64(k);
  int head = h_.find(h);
  for (int i = head; i >= 0; i = next_[i])
    if (keys_[i] == k) return vals_[i];
  int n = (int)keys_.size();
  keys_.push_back(k);
  vals_.push_back(v);
  next_.push_back(head);
  if (head < 0) h_.insert(h, n);
  else {
    // new entry becomes the chain head: swap it into the head's slot is not possible with
    // U64Map's insert-once semantics, so link it behind the head instead
    next_[n] = next_[head];
    next_[head] = n;
  }
  return v;
}

}  // namespace detail
}  // namespace census
