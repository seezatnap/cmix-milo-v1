// ppmd_cold.cpp - PPMd COLD code: static tables, model start, wrapper set-up,
// latches/restarts, statistics, warm-up material.  Nothing here runs per bit
// or per byte (except the once-only latch check), so this file can be built
// with -Os.
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "ppmd_core.h"

namespace ppmd {
using namespace detail;

namespace detail {
Tables T;

void init_tables() {
  if (T.ready) return;
  int i = 0;
  for (; i < 5; i++) T.qtable[i] = (uint8_t)i;
  for (int v = 5, run = 1, cnt = 0; i < 260; i++) {
    T.qtable[i] = (uint8_t)v;
    if (++cnt == run) v++, run++, cnt = 0;
  }
  for (i = 0; i < 256; i++) T.ns2bs[i] = i == 0 ? 0 : i <= 2 ? 2 : i <= 28 ? 4 : 6;
  int k = 0;
  for (i = 0; i < 4; i++) T.i2u[k++] = (uint8_t)(1 + i);
  for (i = 0; i < 4; i++) T.i2u[k++] = (uint8_t)(6 + 2 * i);
  for (i = 0; i < 4; i++) T.i2u[k++] = (uint8_t)(15 + 3 * i);
  for (i = 0; i < 26; i++) T.i2u[k++] = (uint8_t)(28 + 4 * i);
  for (i = 0, k = 0; i < 128; i++) {
    while (T.i2u[k] < i + 1) k++;
    T.u2i[i] = (uint8_t)k;
  }
  for (i = 0; i < 256; i++) {
    int c = 9;
    if (i == 0x0A) c = 0;
    else if (i == 0x20) c = 1;
    else if (i >= '0' && i <= '9') c = 2;
    else if (i >= 'a' && i <= 'z') c = 3;
    else if (i >= 'A' && i <= 'Z') c = 4;
    else if (i == '@') c = 5;
    else if (i >= 0x80) c = 8;
    else if (i && std::strchr("[]{|}", i)) c = 6;
    else if (i && std::strchr("!\"'(),-.:;?", i)) c = 7;
    T.cls[i] = (uint8_t)c;
  }
  // BinSumm[i][k] = 2^14 - s/d(i); s = 128 * clamp(sum of six coefficients
  // selected by the bits of k, 32, 224); d(i) = 1 + first QTable index whose
  // value exceeds i.
  static const signed char esc_coef[12] = {16, -10, 1, 51, 14, 89, 23, 35, 64, 26, -42, 43};
  for (int kk = 0; kk < 64; kk++) {
    int s = 0;
    for (int b = 0; b < 6; b++) s += esc_coef[2 * b + ((kk >> b) & 1)];
    s = 128 * imin(imax(s, 32), 224);
    for (int r = 0; r < 25; r++) {
      int j = 0;
      while (T.qtable[j] <= r) j++;
      T.bin_init[r][kk] = (uint16_t)(16384 - s / (j + 1));
    }
  }
  T.ready = true;
}
}  // namespace detail

// =================================================================== core start
CoreBase::CoreBase(const Mem& m, uint32_t lim, uint32_t units) : mem_(m), lim_(lim), nu_(units) {
  text_cap_ = lim_ - 2;  // keep successor t+1 strictly inside the text area
}

CoreBase::~CoreBase() { delete mem_.arena; }

void CoreBase::start() {
  if (mem_.pool) mem_.pool->discard_all();
  else mem_.arena->reset();
  std::memset(free_head_, 0, sizeof free_head_);
  lo_ = 0;
  hi_ = nu_;
  ptext_ = 0;
  L_ = limit_of(prev1, prev2);
  init_rl_ = run_length_ = -imin(L_, 13);
  uint32_t root = alloc_context();
  uint32_t st = alloc_units(T.u2i[127]);
  uint8_t buf[256 * 6];
  for (int i = 0; i < 256; i++) {
    buf[6 * i] = (uint8_t)i;
    buf[6 * i + 1] = 1;
    wr32(buf + 6 * i + 2, 0);
  }
  std::memcpy(mem_.uw(st), buf, sizeof buf);
  root_ = root;
  root_stats_ = st;
  for (int i = 0; i < 256; i++) rootf_[i] = 1;
  rootsum_ = 256;
  Ctx r{255, 0, 257, st, 0};
  stc(root, r);
  max_ctx_ = root;
  prev_success_ = 0;
  bsumm_ = 0;
  std::memcpy(bin_summ_, T.bin_init, sizeof bin_summ_);
  for (int i = 0; i < 23; i++)
    for (int k = 0; k < 32; k++) see_[i][k] = See{(uint16_t)((8 * i + 5) << 3), 3, 7};
  std::memset(mask_, 0, sizeof mask_);
  std::memset(mass_, 0, sizeof mass_);
  epoch_ = 0;
  chain_n_ = 0;
}

void CoreBase::stats(Stats* s) const {
  s->units_total = (uint64_t)nu_ * 12;
  s->units_used = ((uint64_t)lo_ + (nu_ - hi_)) * 12;
  s->text_total = lim_;
  s->text_used = ptext_;
}

// =================================================================== wrapper
uint64_t area_for_input(uint64_t n) {
  // Measured on enwik9 cuts (table limits): units area 15.8 B per model byte
  // at 1 MB, 13.8 at 10 MB, 11.9 at 30 MB, 9.7 at 100 MB (falling with n);
  // text area exactly 1 B per model byte.  Text is 1/8 of the area, units
  // 7/8: 24 B/B gives >= 21 B/B of units and 3 B/B of text; the 64 MiB slack
  // covers the warm-up material and tiny inputs.  Untouched area costs no
  // memory in flat mode (lazily committed) and no disk in paged mode (sparse).
  uint64_t a = n * 24 + (64ull << 20);
  const uint64_t cap = 20000ull << 20;  // 32-bit index space limit (~21.7 GB)
  return a > cap ? cap : a;
}

namespace {
[[noreturn]] void fail(const char* code) {
  std::fputs(code, stderr);
  std::fputs("\n", stderr);
  std::exit(1);
}
}  // namespace

Model::Model(const Config& cfg) : cfg_(cfg) {
  init_tables();
  if (cfg_.max_order > 25) cfg_.max_order = 25;
  if (cfg_.max_order < 2) cfg_.max_order = 2;
  uint64_t area = cfg_.area_bytes ? cfg_.area_bytes : area_for_input(cfg_.input_size_hint);
  if (area < (4ull << 20)) area = 4ull << 20;
  const uint64_t cap = 20000ull << 20;
  if (area > cap) area = cap;
  // Geometry: text area = 1/8 (whole pages), units = the rest (whole pages).
  uint64_t tp = area / 8 / kPageBytes;
  uint32_t text_pages = (uint32_t)(tp ? tp : 1);
  uint64_t unit_bytes = area - (uint64_t)text_pages * kPageBytes;
  uint64_t up = unit_bytes / (kUnitsPerPage * 12ull);
  uint32_t unit_pages = (uint32_t)(up > 2 ? up : 2);
  uint32_t lim = text_pages * kPageBytes;
  uint32_t units = unit_pages * kUnitsPerPage;
  bool paged = cfg_.backing == Backing::kPaged ||
               (cfg_.backing == Backing::kAuto && area > cfg_.resident_budget);
  Mem m;
  m.lim = lim;
  m.text_pages = text_pages;
  if (paged) {
    pool_.reset(new PagePool);
    PagePool::Options o;
    o.path = cfg_.page_file;
    o.pool_bytes = cfg_.pool_bytes;
    o.ways = cfg_.pool_ways;
    o.adaptive = cfg_.adaptive_pool;
    o.ceiling_bytes = cfg_.rss_ceiling_bytes;
    o.helper = cfg_.helper_process;
    int e = pool_->open(text_pages, unit_pages, o);
    if (e) {
      std::fprintf(stderr, "E%d\n", e);
      fail("E36");
    }
    m.pool = pool_.get();
  } else {
    m.arena = new FlatArena;
    const char* file = cfg_.backing == Backing::kMmap ? cfg_.page_file.c_str() : nullptr;
    if (!m.arena->open((uint64_t)lim + (uint64_t)units * 12, file)) fail("E7");
    m.text = m.arena->base();
    m.ubase = (uintptr_t)(m.arena->base() + lim) - (uintptr_t)lim * 12u;
  }
  core_.reset(new CoreBase(m, lim, units));  // owns the arena
  core_->meta = cfg_.metadata_mode;
  core_->max_order = cfg_.max_order;
  for (int i = 0; i < 256; i++) vocab_[i] = true, vmask_[i] = ~0u;
  core_->start();
  refresh_outputs();
}

Model::~Model() {
  core_.reset();
  pool_.reset();  // closes and removes the page file
}

void Model::set_vocabulary(const bool allowed[256]) {
  for (int i = 0; i < 256; i++) vocab_[i] = allowed[i], vmask_[i] = allowed[i] ? ~0u : 0u;
  refresh_outputs();
}

void Model::set_metadata_mode(bool on) { core_->meta = on; }

void Model::restart_internal(bool warmup) {
  core_->start();
  restarts_++;
  if (warmup && cfg_.dict_words) warm(dictionary_code_material(cfg_.dict_words));
}

void Model::restart(bool with_dictionary_warmup) { restart_internal(with_dictionary_warmup); }

void Model::handle_latches() {
  if (latch_block_ && !done_block_) {  // first restart: stays in metadata mode
    done_block_ = true;
    restart_internal(true);
  }
  if (latch_line_ && !done_line_) {  // second restart: table governs from here
    done_line_ = true;
    core_->meta = false;
    restart_internal(true);
  }
}

void Model::full_area() {
  if (cfg_.on_full == FullPolicy::kAbort) fail("E557");
  core_->start();  // deterministic full-area restart
  restarts_++;
  full_restarts_++;
}

int Model::make_room(uint64_t bytes) { return pool_ ? pool_->make_room(bytes) : 0; }

bool Model::resize_pool(uint64_t bytes) { return pool_ ? pool_->resize_bytes(bytes) : false; }

Stats Model::stats() const {
  Stats s;
  core_->stats(&s);
  s.bytes = bytes_;
  s.restarts = restarts_;
  s.full_restarts = full_restarts_;
  s.paged = pool_ != nullptr;
  if (pool_) {
    s.pool_bytes = (uint64_t)pool_->frames() * kPageBytes;
    s.misses = pool_->misses;
    s.writebacks = pool_->writebacks;
    s.hole_fills = pool_->hole_fills;
    s.file_reads = pool_->file_reads;
    s.resizes = pool_->resizes;
    s.translations = pool_->translations;
    s.accesses = pool_->accesses;
  }
  return s;
}

// =================================================================== warm-up material
int Model::code_word(uint32_t r, uint8_t out[3]) {
  if (r < 80) {
    out[0] = (uint8_t)(0x80 + r);
    return 1;
  }
  if (r < 3920) {
    r -= 80;
    out[0] = (uint8_t)(0xD0 + r / 80);
    out[1] = (uint8_t)(0x80 + r % 80);
    return 2;
  }
  if (r < 65360) {  // bands 3 and 4 differ in the first two bytes only
    bool b3 = r < 44880;
    r -= b3 ? 3920 : 44880;
    out[0] = (uint8_t)(0xF0 + r / (b3 ? 2560 : 1280));
    out[1] = (uint8_t)(b3 ? 0xD0 + (r / 80) % 32 : 0xF0 + (r / 80) % 16);
    out[2] = (uint8_t)(0x80 + r % 80);
    return 3;
  }
  return 0;
}

namespace {
// Growable byte buffer (malloc); one vector construction at the end.
struct Buf {
  uint8_t* p = nullptr;
  size_t n = 0, cap = 0;
  ~Buf() { std::free(p); }
  void put(const uint8_t* s, size_t k) {
    if (n + k > cap) {
      cap = (n + k) * 2 + 4096;
      p = (uint8_t*)std::realloc(p, cap);
      if (!p) std::exit(1);
    }
    std::memcpy(p + n, s, k);
    n += k;
  }
  std::vector<uint8_t> vec() const { return std::vector<uint8_t>(p, p + n); }
};
}  // namespace

std::vector<uint8_t> Model::dictionary_code_material(uint32_t words) {
  Buf b;
  for (uint32_t r = 0; r < words; r++) {
    uint8_t cw[4] = {' '};
    int k = code_word(r, cw + 1);
    if (!k) break;
    b.put(cw, (size_t)k + 1);
  }
  return b.vec();
}

namespace {
// Open-addressing set of byte strings (pointer + length into stable memory),
// FNV-1a 32 bit, linear probing; value = an index.  Grows at load 1/2.
struct StrSet {
  struct E {
    const uint8_t* p;
    uint32_t n, v;
  };
  E* t = nullptr;
  uint32_t mask = 0, used = 0;
  ~StrSet() { std::free(t); }
  static uint32_t h(const uint8_t* p, uint32_t n) {
    uint32_t x = 2166136261u;
    for (uint32_t i = 0; i < n; i++) x = (x ^ p[i]) * 16777619u;
    return x;
  }
  void init(uint32_t want) {
    uint32_t s = 16;
    while (s < want) s <<= 1;
    t = (E*)std::calloc(s, sizeof(E));
    if (!t) std::exit(1);
    mask = s - 1;
  }
  // index of the string, or -1
  int64_t find(const uint8_t* p, uint32_t n) const {
    for (uint32_t i = h(p, n) & mask;; i = (i + 1) & mask) {
      if (!t[i].p) return -1;
      if (t[i].n == n && std::memcmp(t[i].p, p, n) == 0) return t[i].v;
    }
  }
  // insert unless present (keeps the first value)
  void add(const uint8_t* p, uint32_t n, uint32_t v) {
    if (2 * (used + 1) > mask + 1) {
      E* old = t;
      uint32_t os = mask + 1;
      init(2 * os);
      used = 0;
      for (uint32_t i = 0; i < os; i++)
        if (old[i].p) add(old[i].p, old[i].n, old[i].v);
      std::free(old);
    }
    uint32_t i = h(p, n) & mask;
    for (; t[i].p; i = (i + 1) & mask)
      if (t[i].n == n && std::memcmp(t[i].p, p, n) == 0) return;
    t[i] = E{p, n, v};
    used++;
  }
};
}  // namespace

std::vector<uint8_t> Model::stem_material(const uint8_t* d, size_t n) {
  // 1. words: maximal runs of lower-case ASCII letters, each ended by a
  //    non-letter (DECISION: a run ended by an upper-case letter is not a word;
  //    a run at the very end of the file counts), at most 65,360, file order.
  //    Rank = position in this list (first occurrence for duplicates).
  const uint32_t kMaxWords = 65360;
  uint32_t* wo = (uint32_t*)std::malloc(sizeof(uint32_t) * 2 * kMaxWords);  // offset, length
  if (!wo) std::exit(1);
  uint32_t nw = 0;
  for (size_t i = 0; i < n && nw < kMaxWords;) {
    if (d[i] >= 'a' && d[i] <= 'z') {
      size_t j = i;
      while (j < n && d[j] >= 'a' && d[j] <= 'z') j++;
      bool start_ok = i == 0 || !((d[i - 1] | 0x20) >= 'a' && (d[i - 1] | 0x20) <= 'z');
      bool end_ok = j == n || !(d[j] >= 'A' && d[j] <= 'Z');
      if (start_ok && end_ok) wo[2 * nw] = (uint32_t)i, wo[2 * nw + 1] = (uint32_t)(j - i), nw++;
      i = j;
    } else {
      i++;
    }
  }
  StrSet rank;
  rank.init(8 * nw + 16);
  for (uint32_t w = 0; w < nw; w++) rank.add(d + wo[2 * w], wo[2 * w + 1], w);
  // 2. endings of length k = 1..4 whose removal leaves a dictionary word;
  //    key = ending as a left-aligned 4-digit base-27 number (a..z = 1..26).
  const uint32_t kKeys = 27 * 27 * 27 * 27;
  uint32_t* count = (uint32_t*)std::calloc(kKeys, sizeof(uint32_t));
  if (!count) std::exit(1);
  for (uint32_t w = 0; w < nw; w++) {
    const uint8_t* p = d + wo[2 * w];
    uint32_t len = wo[2 * w + 1];
    for (uint32_t k = 1; k <= 4; k++) {
      if (len < k + 3 || rank.find(p, len - k) < 0) continue;
      uint32_t key = 0;
      for (uint32_t q = 0; q < 4; q++) key = key * 27 + (q < k ? (uint32_t)(p[len - k + q] - 'a' + 1) : 0);
      count[key]++;
    }
  }
  // top 16 by count (descending), ties to the smaller key: keys are scanned in
  // ascending order and an entry only displaces a strictly smaller count.
  uint32_t sel_key[16], sel_cnt[16];
  int ns = 0;
  for (uint32_t key = 0; key < kKeys; key++) {
    uint32_t c = count[key];
    if (!c || (ns == 16 && c <= sel_cnt[15])) continue;
    int pos = ns < 16 ? ns++ : 15;
    while (pos > 0 && sel_cnt[pos - 1] < c) {
      sel_cnt[pos] = sel_cnt[pos - 1], sel_key[pos] = sel_key[pos - 1];
      pos--;
    }
    sel_cnt[pos] = c, sel_key[pos] = key;
  }
  std::free(count);
  uint8_t ends[16][4];
  uint32_t elen[16];
  for (int e = 0; e < ns; e++) {
    uint32_t k = sel_key[e], dig[4];
    for (int q = 3; q >= 0; q--) dig[q] = k % 27, k /= 27;
    elen[e] = 0;
    for (int q = 0; q < 4; q++)
      if (dig[q]) ends[e][elen[e]++] = (uint8_t)('a' + dig[q] - 1);
  }
  // 3. stems.
  Buf out;
  StrSet emitted;
  emitted.init(1024);
  for (uint32_t w = 0; w < nw; w++) {
    const uint8_t* p = d + wo[2 * w];
    uint32_t len = wo[2 * w + 1];
    for (int e = 0; e < ns; e++) {
      uint32_t el = elen[e];
      if (len < el + 3 || std::memcmp(p + len - el, ends[e], el) != 0) continue;
      uint32_t sl = len - el;
      if (rank.find(p, sl) >= 0 || emitted.find(p, sl) >= 0) continue;
      emitted.add(p, sl, 0);
      out.put((const uint8_t*)" ", 1);
      uint32_t used = 0;
      for (uint32_t L = sl - 1; sl > 7 && L >= 7; L--) {
        int64_t r = rank.find(p, L);
        uint8_t cw[3];
        int cn = r >= 0 ? code_word((uint32_t)r, cw) : 0;
        if (cn) {
          out.put(cw, (size_t)cn);
          used = L;
          break;
        }
      }
      out.put(p + used, sl - used);
    }
  }
  std::free(wo);
  return out.vec();
}

}  // namespace ppmd
