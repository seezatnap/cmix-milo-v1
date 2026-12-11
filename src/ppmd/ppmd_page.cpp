// ppmd_page.cpp - flat arena and paged pool for the PPMd working area (cold:
// only the miss path runs per access, and it is dominated by file I/O).
#include "ppmd_page.h"
#include "tmpfile.h"

#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__APPLE__)
#include <mach/mach.h>
#endif

namespace ppmd {

namespace {
[[noreturn]] void die(const char* code) {
  std::fputs(code, stderr);
  std::fputs("\n", stderr);
  std::exit(1);
}

uint8_t* map_anon(uint64_t bytes, void* at) {
  int flags = MAP_PRIVATE | MAP_ANON;
  if (at) flags |= MAP_FIXED;
  void* p = mmap(at, bytes, PROT_READ | PROT_WRITE, flags, -1, 0);
  return p == MAP_FAILED ? nullptr : (uint8_t*)p;
}

int open_sparse(const char* path, uint64_t bytes) {
  // Create a unique file and unlink it immediately so two concurrent processes
  // never share an inode, and an abrupt exit never leaks a sparse backing file.
  // Empty path uses OpenTempFd ($TMPDIR -> "." -> "/tmp") for Landlock safety.
  int fd;
  if (path && *path) {
    std::string tmpl(path);
    tmpl += ".XXXXXX";
    fd = ::mkstemp(&tmpl[0]);
    if (fd >= 0) ::unlink(tmpl.c_str());
  } else {
    fd = reforge::OpenTempFd(".reforge-ppm.");
  }
  if (fd < 0) return -1;
#ifdef O_NOATIME
  int fl = ::fcntl(fd, F_GETFL);
  if (fl >= 0) (void)::fcntl(fd, F_SETFL, fl | O_NOATIME);
#endif
  if (ftruncate(fd, (off_t)bytes) != 0) {
    ::close(fd);
    return -2;
  }
  return fd;
}

void io_full(int fd, uint8_t* buf, uint64_t off, bool write) {
  size_t done = 0;
  while (done < kPageBytes) {
    ssize_t r = write ? pwrite(fd, buf + done, kPageBytes - done, (off_t)(off + done))
                      : pread(fd, buf + done, kPageBytes - done, (off_t)(off + done));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) die(write ? "E27" : "E28");
    done += (size_t)r;
  }
}
}  // namespace

// ---------------------------------------------------------------- FlatArena
FlatArena::~FlatArena() {
  if (base_) munmap(base_, size_);
  if (fd_ >= 0) ::close(fd_);
}

bool FlatArena::open(uint64_t bytes, const char* file) {
  uint64_t pg = (uint64_t)sysconf(_SC_PAGESIZE);
  size_ = (bytes + pg - 1) / pg * pg;
  if (file) {
    fd_ = open_sparse(file, size_);
    if (fd_ < 0) return false;
    void* p = mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (p == MAP_FAILED) {
      ::close(fd_);
      fd_ = -1;
      return false;
    }
    base_ = (uint8_t*)p;
    madvise(base_, size_, MADV_RANDOM);
    return true;
  }
  base_ = map_anon(size_, nullptr);
  return base_ != nullptr;
}

void FlatArena::reset() {
  if (fd_ >= 0) {
    // File mapping: truncating to zero and re-extending makes every page a
    // hole again (reads as zeros; dirty page-cache pages are dropped).
    if (ftruncate(fd_, 0) != 0 || ftruncate(fd_, (off_t)size_) != 0) die("E9");
    return;
  }
  // MAP_FIXED over the same range drops every committed page; the range reads
  // as zeros again (same state as a fresh paged heap after discard_all()).
  if (!map_anon(size_, base_)) die("E9");
}

// ---------------------------------------------------------------- PagePool
PagePool::~PagePool() { close(); }

void PagePool::close() {
  free_frames();
  std::free(hole_);
  hole_ = nullptr;
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
  control_ = false;
}

bool PagePool::alloc_frames(uint64_t frames) {
  uint32_t w = ways_;
  if (frames < w) frames = w;
  if (frames > (uint64_t)npages_ + w) frames = (uint64_t)npages_ + w;
  frames = frames / w * w;
  uint32_t hb = 2;
  uint32_t bits = 1;
  while ((uint64_t)(hb << 1) <= frames && bits < 30) {
    hb <<= 1;
    bits++;
  }
  pool_map_bytes_ = frames * kPageBytes;
  pool_ = map_anon(pool_map_bytes_, nullptr);
  tag_ = (uint32_t*)std::malloc(frames * sizeof(uint32_t));
  state_ = (uint8_t*)std::calloc(frames, 1);
  head_ = (uint32_t*)std::malloc((size_t)hb * sizeof(uint32_t));
  next_ = (uint32_t*)std::malloc(frames * sizeof(uint32_t));
  if (!pool_ || !tag_ || !state_ || !head_ || !next_) return false;
  // Spec: write zeros over the whole pool so that it is resident from the start.
  for (uint64_t i = 0; i < pool_map_bytes_; i += 4096) pool_[i] = 0;
  for (uint64_t i = 0; i < frames; i++) {
    tag_[i] = kEmpty;
    next_[i] = kEmpty;
  }
  for (uint32_t i = 0; i < hb; i++) head_[i] = kEmpty;
  nframes_ = (uint32_t)frames;
  hmask_ = hb - 1;
  hshift_ = bits ? 32u - bits : 31u;
  hand_ = 0;
  for (uint32_t i = 0; i < kTlb; i++) tlb_page_[i] = kEmpty;
  rpage_ = wpage_ = tr_page_ = kEmpty;
  rframe_ = wframe_ = nullptr;
  return true;
}

void PagePool::free_frames() {
  if (pool_) munmap(pool_, pool_map_bytes_);
  std::free(tag_);
  std::free(state_);
  std::free(head_);
  std::free(next_);
  pool_ = nullptr;
  tag_ = nullptr;
  state_ = nullptr;
  head_ = nullptr;
  next_ = nullptr;
  pool_map_bytes_ = 0;
  nframes_ = 0;
  hmask_ = 0;
  hshift_ = 0;
  hand_ = 0;
  rpage_ = wpage_ = kEmpty;
}

bool PagePool::set_layout() { return true; }

uint32_t PagePool::set_of(uint32_t page) const { return hash_bucket(page); }

void PagePool::unlink_frame(uint32_t f) {
  const uint32_t old = tag_[f];
  if (old == kEmpty) return;
  for (uint32_t* p = &head_[hash_bucket(old)]; *p != kEmpty; p = &next_[*p]) {
    if (*p == f) {
      *p = next_[f];
      next_[f] = kEmpty;
      return;
    }
  }
}

int PagePool::open(uint32_t text_pages, uint32_t unit_pages, const Options& opt) {
  opt_ = opt;
  ways_ = opt.ways < 1 ? 1 : opt.ways > 64 ? 64 : opt.ways;
  text_pages_ = text_pages;
  unit_pages_ = unit_pages;
  npages_ = text_pages + unit_pages;
  file_bytes_ = (uint64_t)npages_ * kPageBytes;
  fd_ = open_sparse(opt.path.c_str(), file_bytes_);
  if (fd_ == -2) return 9;
  if (fd_ < 0) return 8;
  hole_ = (uint64_t*)std::calloc((npages_ + 63) / 64, sizeof(uint64_t));
  if (!hole_) return 17;
  if (!alloc_frames(opt.pool_bytes / (kPageBytes + (kPageShift < 12 ? 16u : 0u)))) return 12;
  if (!set_layout()) return 31;
  control_ = opt.adaptive;
  tick_count_ = 256;
  return 0;
}

void PagePool::write_back(uint32_t f) {
  uint32_t old = tag_[f];
  io_full(fd_, pool_ + (uint64_t)f * kPageBytes, (uint64_t)old * kPageBytes, true);
  hole_[old >> 6] |= 1ull << (old & 63);
  writebacks++;
}

void PagePool::page_in(uint32_t f, uint32_t page) {
  uint8_t* frame = pool_ + (uint64_t)f * kPageBytes;
  const uint32_t old = tag_[f];
  if (old != kEmpty) {
    if (state_[f] & 1u) write_back(f);
    unlink_frame(f);
    if (tlb_page_[old & (kTlb - 1)] == old) tlb_page_[old & (kTlb - 1)] = kEmpty;
  }
  if (hole_[page >> 6] >> (page & 63) & 1) {
    io_full(fd_, frame, (uint64_t)page * kPageBytes, false);
    file_reads++;
  } else {
    std::memset(frame, 0, kPageBytes);
    hole_fills++;
  }
  state_[f] = 0;  // clean, ref=0 (scan-resistant admission)
  if (rframe_ == frame) rpage_ = kEmpty;
  if (wframe_ == frame) wpage_ = kEmpty;
  tag_[f] = page;
  const uint32_t b = hash_bucket(page);
  next_[f] = head_[b];
  head_[b] = f;
  misses++;
}

uint8_t* PagePool::slow(uint32_t page, bool write) {
  translations++;
  const uint32_t ti = page & (kTlb - 1);
  uint32_t f;
  bool hit = true;
  if (tlb_page_[ti] == page) {
    f = tlb_frame_[ti];
  } else {
    f = head_[hash_bucket(page)];
    while (f != kEmpty && tag_[f] != page) f = next_[f];
    if (f == kEmpty) {
      hit = false;
      // Frequency-weighted CLOCK eviction: evicts unreferenced/one-shot pages first.
      uint32_t h = hand_;
      const uint32_t nf = nframes_;
      for (;;) {
        uint8_t st = state_[h];
        if (tag_[h] == kEmpty || (st >> 1) == 0) {
          f = h;
          hand_ = (h + 1 == nf) ? 0 : h + 1;
          break;
        }
        uint8_t ref = st >> 1;
        ref = ref >= 8 ? (uint8_t)(ref - (ref >> 3)) : (uint8_t)(ref - 1);
        state_[h] = (uint8_t)((ref << 1) | (st & 1u));
        h = (h + 1 == nf) ? 0 : h + 1;
      }
      page_in(f, page);
    }
    tlb_page_[ti] = page;
    tlb_frame_[ti] = f;
  }
  uint8_t st = state_[f];
  if (hit && st < 254u) st += 2u;  // bump frequency/recency counter (capped at 127)
  if (write) st |= 1u;
  state_[f] = st;
  uint8_t* frame = pool_ + (uint64_t)f * kPageBytes;
  if (write) {
    wpage_ = page;
    wframe_ = frame;
    if (page == tr_page_) tr_page_ = kEmpty;
  } else {
    rpage_ = page;
    rframe_ = frame;
  }
  return frame;
}

uint8_t PagePool::rd_text_byte(uint32_t pos) {
  const uint32_t page = pos >> kPageShift;
  const uint32_t off = pos & (kPageBytes - 1);
  if (const uint8_t* p = peek(page)) return p[off];
  if (page != tr_page_) {
    if (hole_[page >> 6] >> (page & 63) & 1) {
      io_full(fd_, tr_buf_, (uint64_t)page * kPageBytes, false);
      file_reads++;
    } else {
      std::memset(tr_buf_, 0, kPageBytes);
      hole_fills++;
    }
    tr_page_ = page;
    misses++;
  }
  return tr_buf_[off];
}

const uint8_t* PagePool::peek(uint32_t page) const {
  if (page == rpage_) return rframe_;
  const uint32_t ti = page & (kTlb - 1);
  if (tlb_page_[ti] == page) return pool_ + (uint64_t)tlb_frame_[ti] * kPageBytes;
  for (uint32_t f = head_[hash_bucket(page)]; f != kEmpty; f = next_[f])
    if (tag_[f] == page) return pool_ + (uint64_t)f * kPageBytes;
  return nullptr;
}

void PagePool::flush_and_empty() {
  for (uint32_t f = 0; f < nframes_; f++) {
    if (tag_[f] != kEmpty && (state_[f] & 1u)) write_back(f);
    tag_[f] = kEmpty;
    state_[f] = 0;
    next_[f] = kEmpty;
  }
  for (uint32_t i = 0; i <= hmask_; i++) head_[i] = kEmpty;
  for (uint32_t i = 0; i < kTlb; i++) tlb_page_[i] = kEmpty;
  hand_ = 0;
  rpage_ = wpage_ = tr_page_ = kEmpty;
}

void PagePool::discard_all() {
  // Spec "restart of the paging layer": no write-back; truncate and re-extend
  // the file so all its pages become holes; clear the hole map.
  for (uint32_t f = 0; f < nframes_; f++) tag_[f] = kEmpty, state_[f] = 0, next_[f] = kEmpty;
  for (uint32_t i = 0; i <= hmask_; i++) head_[i] = kEmpty;
  for (uint32_t i = 0; i < kTlb; i++) tlb_page_[i] = kEmpty;
  hand_ = 0;
  rpage_ = wpage_ = tr_page_ = kEmpty;
  std::memset(hole_, 0, (npages_ + 63) / 64 * sizeof(uint64_t));
  if (ftruncate(fd_, 0) != 0 || ftruncate(fd_, (off_t)file_bytes_) != 0) die("E9");
}

bool PagePool::resize_bytes(uint64_t bytes) {
  uint64_t frames = bytes / (kPageBytes + (kPageShift < 12 ? 16u : 0u)) / ways_ * ways_;
  if (frames < ways_) frames = ways_;
  if (frames == nframes_) return true;
  flush_and_empty();
  free_frames();
  if (!alloc_frames(frames) || !set_layout()) {
    std::fputs("E21\n", stderr);
    control_ = false;
    // Fall back to a single set so the model can continue (pure cache).
    free_frames();
    if (!alloc_frames(ways_) || !set_layout()) die("E22");
    return false;
  }
  resizes++;
  return true;
}

namespace {
uint64_t resident_bytes(bool* ok) {
  *ok = false;
#if defined(__APPLE__)
  mach_task_basic_info_data_t info;
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) !=
      KERN_SUCCESS)
    return 0;
  *ok = true;
  return info.resident_size;
#else
  static int fd = -2;
  if (fd == -2) fd = ::open("/proc/self/statm", O_RDONLY);
  if (fd < 0) return 0;
  char buf[128];
  ssize_t r = pread(fd, buf, sizeof buf - 1, 0);
  if (r <= 0) return 0;
  buf[r] = 0;
  // second decimal number = resident pages
  const char* p = buf;
  while (*p && *p != ' ') p++;
  uint64_t v = 0;
  bool any = false;
  for (p++; *p >= '0' && *p <= '9'; p++) v = v * 10 + (uint64_t)(*p - '0'), any = true;
  if (!any) return 0;
  *ok = true;
  return v * 4096ull;
#endif
}
}  // namespace

// Spec "size control" (constants in bytes, as in the spec).
void PagePool::poll() {
  tick_count_ = 256;
  if (!control_ || !pool_) return;
  const uint64_t step = 64ull << 20, minb = 64ull << 20, maxb = 4ull << 30,
                 reserve = 32ull << 20, hold_time = 8ull << 20;
  bool ok;
  uint64_t rss = resident_bytes(&ok);
  if (!ok) {
    std::fputs("E15\n", stderr);
    control_ = false;
    return;
  }
  uint64_t own = pool_map_bytes_;
  uint64_t foreign = (rss > own ? rss - own : 0) + announced_;
  uint64_t room = opt_.ceiling_bytes > foreign ? opt_.ceiling_bytes - foreign : 0;
  if (opt_.helper) {
    uint64_t cap = misses * kPageBytes;
    if (room > cap) room = cap;
  }
  uint64_t fit_now = room / step * step;
  if (fit_now < minb) fit_now = minb;
  if (fit_now > maxb) fit_now = maxb;
  uint64_t fit_res = room > reserve ? (room - reserve) / step * step : 0;
  if (fit_res > maxb) fit_res = maxb;
  if (own > room || own > maxb) {
    if (fit_now != own) resize_bytes(fit_now);
    hold_ = 0;
    hold_candidate_ = 0;
  } else if (fit_res >= own + step) {
    hold_ += 256;
    uint32_t cand = (uint32_t)(fit_res / kPageBytes);
    if (hold_candidate_ == 0 || cand < hold_candidate_) hold_candidate_ = cand;
    if (hold_ >= hold_time) {
      resize_bytes((uint64_t)hold_candidate_ * kPageBytes);
      hold_ = 0;
      hold_candidate_ = 0;
    }
  } else {
    hold_ = 0;
    hold_candidate_ = 0;
  }
}

int PagePool::make_room(uint64_t bytes) {
  if (!control_ || opt_.helper || !pool_) return 0;
  announced_ = bytes;
  tick_count_ = 1;
  tick();
  announced_ = 0;
  return 1;
}

}  // namespace ppmd
