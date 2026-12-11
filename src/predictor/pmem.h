// pmem.h - lazily committed, zero-filled memory for the predictor's tables.
//
// An anonymous private mapping costs address space only; a page becomes
// resident (and is zero) on its first touch.  Tables that are mostly never
// touched on small inputs therefore cost nothing, while the values every
// entry holds when it is read are those of a zero-initialised table.
#ifndef NEIF_PREDICTOR_PMEM_H
#define NEIF_PREDICTOR_PMEM_H

#include <sys/mman.h>

#include <cstddef>
#include <cstdint>

#include "simd.h"

namespace neif {
namespace pred {

class ZeroRegion {
 public:
  ZeroRegion() = default;
  explicit ZeroRegion(size_t bytes) { Reserve(bytes); }
  ~ZeroRegion() { Release(); }
  ZeroRegion(const ZeroRegion&) = delete;
  ZeroRegion& operator=(const ZeroRegion&) = delete;

  // The region is aligned to 2 MiB so that it can later be backed by huge
  // pages (AdviseHuge, Linux transparent huge pages).
  void Reserve(size_t bytes) {
    Release();
    if (bytes == 0) return;
    const size_t kAlign = (size_t)2 << 20;
    size_t len = (bytes + kAlign - 1) & ~(kAlign - 1);
    void* p = mmap(nullptr, len + kAlign, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) Fatal(613);
    uintptr_t a = ((uintptr_t)p + kAlign - 1) & ~(uintptr_t)(kAlign - 1);
    size_t head = a - (uintptr_t)p, tail = kAlign - head;
    if (head) munmap(p, head);
    if (tail) munmap((void*)(a + len), tail);
    p_ = (void*)a;
    n_ = len;
  }
  // Ask for huge pages for the rest of the region's life (no-op where not
  // supported).  Called by the tables once they are large enough that a 2 MiB
  // page is not mostly wasted, so small inputs keep a small footprint.
  void AdviseHuge() {
#if defined(MADV_HUGEPAGE)
    if (p_ && !huge_) madvise(p_, n_, MADV_HUGEPAGE);
#endif
    huge_ = true;
  }
  void Release() {
    if (p_) munmap(p_, n_);
    p_ = nullptr;
    n_ = 0;
    huge_ = false;
  }
  template <class T>
  T* As() const {
    return static_cast<T*>(p_);
  }
  size_t Bytes() const { return n_; }

 private:
  void* p_ = nullptr;
  size_t n_ = 0;
  bool huge_ = false;
};

}  // namespace pred
}  // namespace neif

#endif
