// page_contexts.cpp — the small trackers of SPEC 7 whose outputs are contexts of the text
// model (surprise, links seen in the current article, word recency), plus bigAlloc.
#include <sys/mman.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "internal.h"
#include "models.h"

namespace models {

namespace detail {

// Error path (the module builds without exceptions): print the spec-style code and exit.
// E40 is the spec's code for a failed model-table mapping (SPEC 2, memory).
[[noreturn]] __attribute__((cold, noinline)) void fail(const char* code) {
  std::fputs(code, stderr);
  std::fputs("\n", stderr);
  std::exit(1);
}

__attribute__((cold)) void* bigAlloc(size_t bytes) {
  if (bytes == 0) bytes = 1;
  void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
  if (p == MAP_FAILED) fail("E40");
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  if (bytes >= (2u << 20)) {
    uintptr_t a = (reinterpret_cast<uintptr_t>(p) + (2u << 20) - 1) & ~uintptr_t((2u << 20) - 1);
    uintptr_t e = (reinterpret_cast<uintptr_t>(p) + bytes) & ~uintptr_t((2u << 20) - 1);
    if (e > a) madvise(reinterpret_cast<void*>(a), e - a, MADV_HUGEPAGE);
  }
#endif
  return p;
}

__attribute__((cold)) void bigFree(void* p, size_t bytes) {
  if (p) munmap(p, bytes ? bytes : 1);
}

}  // namespace detail

// ------------------------------------------------------------------ surprise tracker
namespace {
// 16 * log2(1 + f/32), rounded, f = 0..31
const uint8_t kLogFrac[32] = {0,  1,  1,  2,  3,  3,  4,  5,  5,  6,  6,  7,  7,  8,  8,  9,
                              9,  10, 10, 11, 11, 12, 12, 13, 13, 13, 14, 14, 15, 15, 15, 16};
}  // namespace

__attribute__((cold)) SurpriseTracker::SurpriseTracker() {
  for (auto& r : ring_) r = 0;
}

void SurpriseTracker::update(uint32_t p16, int bit, bool last) {
  uint32_t n = bit ? p16 : 65536u - p16;  // probability of the bit that occurred, of 65536
  if (n == 0) n = 1;
  if (n > 65535) n = 65535;
  int hb = 31 - __builtin_clz(n);
  uint32_t f = hb >= 5 ? (n >> (hb - 5)) & 31 : (n << (5 - hb)) & 31;
  int cost = 256 - 16 * hb - kLogFrac[f];
  if (cost < 0) cost = 0;
  byte_cost_ += uint32_t(cost);
  if (!last) return;
  uint32_t c = byte_cost_ > 65000 ? 65000 : byte_cost_;
  byte_cost_ = 0;
  head_ = head_ == 16 ? 0 : head_ + 1;
  ring_[head_] = c;  // ring_[head_] is the last byte, older ones behind it
  auto at = [&](int back) { int i = head_ - back; return ring_[i < 0 ? i + 17 : i]; };
  // costs are in sixteenths of a bit
  int s1 = c < 32 ? 0 : c < 96 ? 1 : c < 160 ? 2 : 3;
  uint32_t sum4 = at(0) + at(1) + at(2) + at(3);
  int s4 = sum4 < 128 ? 0 : sum4 < 320 ? 1 : 2;
  int s16 = 0;
  for (int b = 1; b <= 16; b++) s16 += at(b) > 96;
  if (s16 > 2) s16 = 2;
  since_big_ = c > 96 ? 0 : since_big_ + 1;
  int dcls = since_big_ <= 3 ? 0 : since_big_ <= 15 ? 1 : 2;
  v3_ = s1 * 2 + (s16 >= 1);
  mx_ = (s1 * 3 + s4) * 2 + (dcls == 0);
}

// ------------------------------------------------------------------ link tracker
__attribute__((cold)) LinkTracker::LinkTracker() {
  tab_ = static_cast<Slot*>(std::calloc(65536, sizeof(Slot)));
  if (!tab_) detail::fail("E40");
}
__attribute__((cold)) LinkTracker::~LinkTracker() { std::free(tab_); }

static inline uint32_t linkSlot(uint32_t h) { return (h * 2654435761u) >> 16; }

void LinkTracker::mark(uint32_t h, uint8_t f) {
  Slot& s = tab_[linkSlot(h)];
  if (s.epoch != epoch_) {
    s.epoch = epoch_;
    s.flags = 0;
  }
  s.flags |= f;
}

uint8_t LinkTracker::flags(uint32_t h) const {
  const Slot& s = tab_[linkSlot(h)];
  return s.epoch == epoch_ ? s.flags : 0;
}

void LinkTracker::begin() {
  in_link_ = true;
  committed_ = false;
  hash_ = 0;
  npref_ = 0;
  state_ = 0;
}

void LinkTracker::feed(uint8_t byte) {
  if (!in_link_ || committed_) return;
  hash_ = hash_ * 2104u + byte;
  if (npref_ < 48) pref_[npref_++] = hash_;
  uint8_t f = flags(hash_);
  state_ = (f & 2) ? 3 : (f & 1) ? 2 : 1;
}

void LinkTracker::commit() {
  if (!in_link_ || committed_ || npref_ == 0) {
    committed_ = in_link_;
    return;
  }
  // prefix hashes from the third up to the one before the last are prefixes; the last
  // recorded one is both prefix and complete target
  for (int i = 2; i < npref_ - 1; i++) mark(pref_[i], 1);
  mark(pref_[npref_ - 1], 3);
  committed_ = true;
}

void LinkTracker::leave() {
  in_link_ = false;
  committed_ = false;
  npref_ = 0;
  hash_ = 0;
  state_ = 0;
}

void LinkTracker::newArticle() {
  epoch_++;
  if (epoch_ == 0) {
    std::memset(tab_, 0, 65536 * sizeof(Slot));
    epoch_ = 1;  // decision: keep 0 as "never written" so cleared slots stay empty
  }
  if (in_link_ && !committed_ && npref_ > 0) commit();  // pending target into the new epoch
  in_link_ = false;
  committed_ = false;
  npref_ = 0;
  hash_ = 0;
  state_ = 0;
}

// ------------------------------------------------------------------ word recency
__attribute__((cold)) WordRecency::WordRecency() {
  tab_ = static_cast<uint32_t*>(std::calloc(262144, sizeof(uint32_t)));
  if (!tab_) detail::fail("E40");
}
__attribute__((cold)) WordRecency::~WordRecency() { std::free(tab_); }

int WordRecency::lookup(uint32_t hash, uint32_t pos) {
  if (hash == 0) return 0;
  uint32_t& s = tab_[(hash * 2654435761u) >> 14];
  int bucket;
  if (s == 0) {
    bucket = 1;
  } else {
    uint32_t d = pos + 1 - s;  // distance since the stored position
    bucket = d <= 256 ? 2 : d <= 1024 ? 3 : d <= 4096 ? 4 : d <= 16384 ? 5 : d <= 262144 ? 6 : 7;
  }
  s = pos + 1;
  return bucket;
}

}  // namespace models
