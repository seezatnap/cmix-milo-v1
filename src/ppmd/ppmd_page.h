// ppmd_page.h - internal: backing stores of the PPMd working area.
//
// The model addresses its heap through 32-bit canonical indices (spec "indices
// instead of pointers"): text index i in [0, lim) is byte i of the text area;
// unit index u in [lim, lim + units) is 12-byte unit (u - lim) of the units
// area.  Backings of the same index space:
//
//  * FlatArena - one lazily committed anonymous mapping (default), or, for
//    measurement only, a MAP_SHARED mapping of a sparse file whose residency
//    the kernel manages (its page-cache pages count as memory use, so it is
//    not a way to stay under the RAM limit).
//  * PagePool  - the paged mode: the index space is cut into 4 KiB pages and
//    lives in a sparse file; a pool of frames caches pages.
//
// Design decisions (differ from the spec's mechanism, same contract):
//  - The spec keeps 4 KiB pages and lets 12-byte units and 1.5 KiB statistics
//    arrays straddle page boundaries, which forces a mirrored ring (memfd +
//    double mapping, Linux only), band-boundary aborts and a bounce copy.  Here
//    a units page holds exactly 341 whole units (4,092 bytes) and the
//    allocator (in the model, used identically in every backing) never lets a
//    block cross a 341-unit boundary.  Every heap object therefore lies in one
//    page, one translation covers a whole statistics array, frames need no
//    contiguity, and the mapping page -> frame can be any function.  Portable
//    POSIX (macOS + Linux), no memfd, no mirror, no E35 case.
//  - DECISION (part B): the pool is W-way set associative with LRU
//    replacement inside a set (the spec's pool is direct mapped).  Pages map
//    to sets with the spec's zone idea: text pages get 1/16 of the sets; in
//    the units ring the statistics front (growing up from the units start)
//    and the context front (growing down from the end) are mapped in opposite
//    ring directions.  Modulo by the runtime set count uses an exact 64-bit
//    reciprocal (Lemire fastmod), verified exhaustively at layout time.
//  - Pure cache: a page's content is the same whether resident, re-read from
//    the file, or synthesised as zeros (hole map).  At a model start all pages
//    are discarded (they read as zeros), exactly like the flat arena, which
//    is re-zeroed at a start.  So no model value depends on pool size, ways,
//    layout, resizes or residency.
#pragma once
#include <cstdint>
#include <string>

namespace ppmd {

#ifndef PPMD_PAGE_SHIFT
#define PPMD_PAGE_SHIFT 11
#endif
constexpr uint32_t kPageShift = PPMD_PAGE_SHIFT;
constexpr uint32_t kPageBytes = 1u << kPageShift;
constexpr uint32_t kUnitsPerPage = kPageBytes / 12;  // 341 units = 4092 B at 4 KiB

class FlatArena {
 public:
  ~FlatArena();
  // file != nullptr: MAP_SHARED mapping of a sparse file (measurement only).
  bool open(uint64_t bytes, const char* file = nullptr);
  // Replace the whole range by fresh zero pages (fast, returns memory).
  void reset();
  uint8_t* base() const { return base_; }

 private:
  uint8_t* base_ = nullptr;
  uint64_t size_ = 0;
  int fd_ = -1;
  std::string path_;
};

class PagePool {
 public:
  static constexpr uint32_t kEmpty = 0xFFFFFFFFu;

  struct Options {
    std::string path;
    uint64_t pool_bytes = 1ull << 30;
    uint32_t ways = 1;
    bool adaptive = false;
    uint64_t ceiling_bytes = 10223616ull * 1024;
    bool helper = false;
  };

  ~PagePool();
  // text_pages pages of text, then unit_pages pages of units.  Returns 0 or
  // the spec-style error number.
  int open(uint32_t text_pages, uint32_t unit_pages, const Options& opt);
  void close();

  // Translate a page for reading / writing; the returned frame pointer is
  // valid until the next translation that misses.
  inline uint8_t* rd(uint32_t page) {
#ifdef PPMD_PAGE_STATS
    accesses++;
#endif
    if (page == rpage_) return rframe_;
    return slow(page, false);
  }
  inline uint8_t* wr(uint32_t page) {
#ifdef PPMD_PAGE_STATS
    accesses++;
#endif
    if (page == wpage_) return wframe_;
    return slow(page, true);
  }
  // Frame of a page if resident, else nullptr (no page-in, no LRU update).
  const uint8_t* peek(uint32_t page) const;
  // Read one text byte without evicting unit frames on a cold text miss.
  uint8_t rd_text_byte(uint32_t pos);

  // Model start: all old content is dead; every page reads as zeros afterwards.
  void discard_all();
  // Resize to `bytes` (rounded down to whole sets, at least one set).
  bool resize_bytes(uint64_t bytes);
  // One model byte; polls the resident set every 256 ticks when adaptive.
  inline void tick() {
    if (--tick_count_ == 0) poll();
  }
  int make_room(uint64_t bytes);

  uint32_t frames() const { return nframes_; }
  uint64_t misses = 0, writebacks = 0, hole_fills = 0, file_reads = 0, resizes = 0;
  uint64_t translations = 0;  // calls past the last-page shortcut (set scans)
  uint64_t accesses = 0;      // all page translations (only with PPMD_PAGE_STATS)

 private:
  uint8_t* slow(uint32_t page, bool write);
  void page_in(uint32_t frame, uint32_t page);
  void write_back(uint32_t frame);
  void flush_and_empty();
  bool alloc_frames(uint64_t frames);
  void free_frames();
  bool set_layout();
  uint32_t set_of(uint32_t page) const;
  void poll();

  void unlink_frame(uint32_t f);
  uint32_t hash_bucket(uint32_t page) const { return (page * 2654435761u) >> hshift_; }

  // geometry
  uint32_t text_pages_ = 0, unit_pages_ = 0, npages_ = 0;
  uint32_t nframes_ = 0, ways_ = 1, hmask_ = 0, hshift_ = 0;
  // pool (global fully-associative hash table + frequency-weighted CLOCK: <= 13 B/frame metadata)
  uint8_t* pool_ = nullptr;
  uint64_t pool_map_bytes_ = 0;
  uint32_t* tag_ = nullptr;
  uint8_t* state_ = nullptr;   // bit 0: dirty; bits 1..7: frequency/recency counter (0..127)
  uint32_t* head_ = nullptr;   // hash bucket head frame (kEmpty = empty)
  uint32_t* next_ = nullptr;   // hash chain next frame (kEmpty = end)
  uint64_t* hole_ = nullptr;   // 1 bit per page: has content in the file
  uint32_t hand_ = 0;          // CLOCK eviction hand
  // Front TLB: direct-mapped cache of recent page -> frame translations in
  // front of the hash lookup.  Entries are invalidated whenever a frame changes owner.
  static constexpr uint32_t kTlb = 2048;
  uint32_t tlb_page_[kTlb];
  uint32_t tlb_frame_[kTlb];
  // translation caches
  uint32_t rpage_ = kEmpty, wpage_ = kEmpty;
  uint8_t* rframe_ = nullptr;
  uint8_t* wframe_ = nullptr;
  // 1-page non-evicting read cache for cold text-area lookups (mem_.tr)
  uint32_t tr_page_ = kEmpty;
  uint8_t tr_buf_[kPageBytes];
  // file
  int fd_ = -1;
  std::string path_;
  uint64_t file_bytes_ = 0;
  // size control
  Options opt_;
  bool control_ = false;
  uint32_t tick_count_ = 256;
  uint64_t announced_ = 0;
  uint64_t hold_ = 0;
  uint32_t hold_candidate_ = 0;
};

}  // namespace ppmd
