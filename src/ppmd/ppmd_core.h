// ppmd_core.h - internal: the PPMd model core shared by ppmd.cpp (hot path)
// and ppmd_cold.cpp (start-up, tables, warm-up material, wrapper set-up).
//
// DECISION (code size): ONE core for both backings.  The heap accessors take
// the flat path inline behind a perfectly predicted branch (pool == nullptr)
// and call an out-of-line translation in paged mode.  Previously the core was
// a template over the backing and existed twice (~30 KB of x86 code).
// No exceptions: a full area is reported by return values (the module builds
// with -fno-exceptions -fno-rtti).
#pragma once
#include <cstdint>
#include <cstring>

#include "ppmd.h"
#include "ppmd_page.h"

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "ppmd: little-endian target required (packed heap records)"
#endif

#if defined(__clang__)
#define PPMD_LIKELY(x) __builtin_expect(!!(x), 1)
#define PPMD_COLD __attribute__((cold, noinline, minsize))
#define PPMD_NOINLINE __attribute__((noinline))
#elif defined(__GNUC__)
#define PPMD_LIKELY(x) __builtin_expect(!!(x), 1)
#define PPMD_COLD __attribute__((cold, noinline))
#define PPMD_NOINLINE __attribute__((noinline))
#else
#define PPMD_LIKELY(x) (x)
#define PPMD_COLD
#define PPMD_NOINLINE
#endif

namespace ppmd {
namespace detail {

constexpr int kNumIndexes = 38;
constexpr uint32_t kMaxFreq = 124;
constexpr int kMaxCollect = 64;

// Static tables, generated at start-up (a few microseconds) from the rules of
// SPEC ch.9 "Static tables" -- smaller than storing them.
struct Tables {
  uint8_t qtable[260];
  uint8_t ns2bs[256];
  uint8_t i2u[kNumIndexes];
  uint8_t u2i[128];  // [units-1] -> smallest class holding them
  uint8_t cls[256];  // byte class of the order-limit table
  uint16_t bin_init[25][64];
  bool ready;
};
extern Tables T;
void init_tables();  // idempotent; called by Model::Model

inline constexpr uint8_t kExpEscape[16] = {51, 43, 18, 12, 11, 9, 8, 7, 6, 5, 4, 3, 3, 2, 2, 2};

// kGrenze2: rows = class of the last byte, columns = class of the byte before.
inline constexpr uint8_t kLimitTable[10][10] = {
    {8, 9, 12, 9, 9, 8, 16, 9, 16, 16},     {10, 20, 16, 16, 20, 16, 20, 12, 12, 9},
    {12, 16, 12, 8, 8, 10, 8, 12, 10, 10},  {8, 9, 8, 12, 9, 16, 8, 8, 14, 10},
    {14, 16, 16, 14, 20, 8, 20, 20, 16, 14}, {8, 16, 8, 12, 25, 8, 9, 20, 10, 10},
    {9, 8, 9, 25, 12, 9, 9, 8, 20, 9},      {16, 14, 20, 9, 20, 10, 8, 16, 9, 16},
    {8, 12, 8, 8, 10, 16, 10, 10, 16, 14},  {9, 20, 10, 9, 14, 8, 8, 25, 20, 8},
};

inline int imin(int a, int b) { return a < b ? a : b; }
inline int imax(int a, int b) { return a > b ? a : b; }
inline uint32_t rd32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}
inline void wr32(uint8_t* p, uint32_t v) { std::memcpy(p, &v, 4); }
inline void wr16(uint8_t* p, uint16_t v) { std::memcpy(p, &v, 2); }
inline void swap6(uint8_t* a, uint8_t* b) {
  uint8_t t[6];
  std::memcpy(t, a, 6);
  std::memcpy(a, b, 6);
  std::memcpy(b, t, 6);
}

// DECISION: the context record has no order field (12 bytes, as specified).
// The exact order (suffix-chain depth, <= 31) is kept in the five flag bits
// the spec leaves unused (0x01, 0x02 = low two bits, 0xE0 = high three bits).
// Every use of the flags as a table index masks them with 0x1C / 0x18.  This
// replaces the spec's derived bookkeeping "order = old limit - OrderFall" and
// makes the creation cap and the order cut exact even where limits change.
constexpr uint8_t kOrderMask = 0xE3;
inline int order_of(uint8_t flags) { return (flags & 3) | ((flags >> 5) << 2); }
inline uint8_t order_bits(int o) { return (uint8_t)((o & 3) | ((o >> 2) << 5)); }

struct Ctx {  // packed heap layout, 12 bytes
  uint8_t ns;     // NumStats = symbols - 1 (0: binary)
  uint8_t flags;  // 0x10 lead >= 0x40, 0x08 own >= 0x40, 0x04 rescaled, order bits
  uint16_t sf;    // SummFreq; binary: low byte symbol, high byte freq
  uint32_t stats; // stats array unit; binary: successor of the single state
  uint32_t suffix;
};
static_assert(sizeof(Ctx) == 12, "context record must be 12 bytes");

struct See {
  uint16_t summ;
  uint8_t shift;
  uint8_t count;
};

// Reference to a state: in a stats block (idx >= 0) or inside a binary
// context record (idx < 0, blk = context unit; state at byte offset 2).
struct Ref {
  uint32_t blk;
  int32_t idx;
};

// Heap access.  Flat: plain address arithmetic (inline).  Paged (pool set):
// out-of-line translation through the page pool; the returned pointer is valid
// until the next translation that misses (the core never keeps one across
// another heap access).
struct Mem {
  uintptr_t ubase = 0;  // flat: address of unit index 0 (virtual)
  uint8_t* text = nullptr;
  FlatArena* arena = nullptr;
  PagePool* pool = nullptr;
  uint32_t lim = 0, text_pages = 0;

  inline uint8_t* ur(uint32_t u) const {
    if (PPMD_LIKELY(!pool)) return (uint8_t*)(ubase + (uintptr_t)u * 12u);
    return paged_ur(u);
  }
  inline uint8_t* uw(uint32_t u) const {
    if (PPMD_LIKELY(!pool)) return (uint8_t*)(ubase + (uintptr_t)u * 12u);
    return paged_uw(u);
  }
  inline uint8_t tr(uint32_t i) const {
    if (PPMD_LIKELY(!pool)) return text[i];
    return paged_tr(i);
  }
  inline void tw(uint32_t i, uint8_t v) const {
    if (PPMD_LIKELY(!pool)) text[i] = v;
    else paged_tw(i, v);
  }
  // Resident-only access (nullptr if not resident): never pages anything in.
  inline const uint8_t* peek(uint32_t u) const {
    if (PPMD_LIKELY(!pool)) return (const uint8_t*)(ubase + (uintptr_t)u * 12u);
    return paged_peek(u);
  }
  inline void prefetch(uint32_t u, uint32_t bytes) const {
    const uint8_t* p = peek(u);
    if (!p) return;
    for (uint32_t o = 0; o < bytes; o += 64) __builtin_prefetch(p + o);
  }
  PPMD_NOINLINE uint8_t* paged_ur(uint32_t u) const;
  PPMD_NOINLINE uint8_t* paged_uw(uint32_t u) const;
  PPMD_NOINLINE uint8_t paged_tr(uint32_t i) const;
  PPMD_NOINLINE void paged_tw(uint32_t i, uint8_t v) const;
  PPMD_NOINLINE const uint8_t* paged_peek(uint32_t u) const;
};

}  // namespace detail

// The core (named CoreBase for the forward declaration in ppmd.h).
class CoreBase {
 public:
  using Ctx = detail::Ctx;
  using Ref = detail::Ref;
  using See = detail::See;
  CoreBase(const detail::Mem& m, uint32_t lim, uint32_t units);
  ~CoreBase();
  void start();                 // cold (ppmd_cold.cpp)
  bool update(int c);           // false: area full (model state undefined)
  void build(uint32_t* leaf);   // leaf[c] = mass of byte c (>= 1)
  void tick() {
    if (mem_.pool) mem_.pool->tick();
  }
  void stats(Stats* s) const;   // cold

  bool meta = true;
  int max_order = 25;
  uint8_t prev1 = 0, prev2 = 0;  // the two remembered bytes

 private:
  // hot (ppmd.cpp)
  void prefetch_next_chain(int c);
  bool locate_and_update(int c);
  bool after_find(int c, uint32_t min_ctx, Ref fs, uint32_t F, uint32_t succ, int steps);
  bool update_model(int c, uint32_t min_ctx, int m, Ref fs, uint32_t F, uint32_t succ,
                    int steps, int L);
  bool add_symbol(int c, uint32_t min_ctx, uint32_t F, uint32_t nsucc);
  bool find_reinforce(uint32_t ctx, const Ctx& C, int c, int multi_cap, int multi_add,
                      int bin_cap, bool bin_need_binary_suffix, Ref* ref, uint32_t* succ);
  uint32_t create_successors(Ref fs, uint32_t fs_ctx, uint32_t t, int c, int L, bool skip_first = false);
  uint32_t reduce_order(Ref fs, uint32_t min_ctx, int m, int c, uint32_t prov, int L);
  Ref rescale(uint32_t ctx, int fsidx);
  // allocator (returns 0 when the area is full)
  void insert_node(uint32_t u, int indx);
  uint32_t remove_node(int indx);
  void insert_units(uint32_t u, uint32_t nu);
  uint32_t alloc_units_rare(int indx);
  uint32_t alloc_units(int indx);
  uint32_t alloc_context();
  void copy_units(uint32_t dst, uint32_t src, uint32_t nu);
  uint32_t expand_units(uint32_t u, uint32_t old_nu);
  uint32_t shrink_units(uint32_t u, uint32_t old_nu, uint32_t new_nu);
#ifdef PPMD_CHECK
  void check_chain();
#endif

  // ------------------------------------------------------------ small inline
  inline Ctx ldc(uint32_t u) const {
    Ctx c;
    std::memcpy(&c, mem_.ur(u), 12);
    return c;
  }
  inline void stc(uint32_t u, const Ctx& c) { std::memcpy(mem_.uw(u), &c, 12); }
  inline uint32_t abs_unit(uint32_t rel) const { return lim_ + rel; }
  inline uint32_t get_freq(Ref r) const {
    return r.idx < 0 ? mem_.ur(r.blk)[3] : mem_.ur(r.blk)[6 * r.idx + 1];
  }
  inline void set_succ(Ref r, uint32_t v) {
    if (r.idx < 0) detail::wr32(mem_.uw(r.blk) + 4, v);
    else detail::wr32(mem_.uw(r.blk) + 6 * r.idx + 2, v);
  }
  inline void split_block(uint32_t u, int old_i, int new_i) {
    insert_units(u + detail::T.i2u[new_i], detail::T.i2u[old_i] - detail::T.i2u[new_i]);
  }
  inline void free_units(uint32_t u, uint32_t nu) { insert_node(u, detail::T.u2i[nu - 1]); }
  inline void new_epoch() {
    if (++epoch_ == 0) {
      std::memset(mask_, 0, sizeof mask_);
      epoch_ = 1;
    }
  }
  inline int limit_of(uint8_t last, uint8_t before) const {
    int l = meta ? 14 : detail::kLimitTable[detail::T.cls[last]][detail::T.cls[before]];
    return detail::imin(detail::imax(l, 2), max_order);
  }
  inline uint16_t& bin_cell_ref(uint32_t freq, uint32_t suffix_ns, uint8_t flags) {
    return bin_summ_[detail::T.qtable[freq - 1]]
                    [detail::T.ns2bs[suffix_ns] + prev_success_ + (flags & 0x18) +
                     (run_length_ < 0 ? 0x20 : 0)];
  }
  // SEE record of a non-binary (normally), non-256 context.
  inline See* see_ref(const Ctx& C, int num_masked) {
    int row = (int)detail::T.qtable[C.ns + 3] - 4;
    if (row < 0) row = 0;  // only reachable for a binary context in the chain
    uint32_t sns = C.suffix ? ldc(C.suffix).ns : 255;
    int col = (C.sf > 10u * (C.ns + 1u)) + 2 * (2u * C.ns < sns + (uint32_t)num_masked) +
              (C.flags & 0x1C);
    return &see_[row][col];
  }
  static inline uint32_t see_mean(const See& s) { return s.summ >> s.shift; }
  inline void set_rootf(int sym, uint32_t f) {
    rootsum_ += f - rootf_[sym];
    rootf_[sym] = f;
  }

  struct ChainRef {
    uint32_t ctx, stats;
    uint8_t ns;
  };

  detail::Mem mem_;
  const uint32_t lim_, nu_;
  uint32_t text_cap_;
  uint32_t lo_ = 0, hi_ = 0, ptext_ = 0;
  uint32_t free_head_[detail::kNumIndexes];
  uint32_t max_ctx_ = 0;
  int L_ = 14, init_rl_ = -13, run_length_ = -13;
  uint32_t prev_success_ = 0, bsumm_ = 0;
  uint32_t epoch_ = 0;
  uint32_t mask_[256];
  uint32_t root_ = 0, root_stats_ = 0;
  alignas(64) uint32_t rootf_[256];  // root frequency per symbol (mirror)
  uint32_t rootsum_ = 0;              // sum of rootf_
  alignas(64) uint32_t mass_[256];    // scratch of build(); all zero between calls
  uint16_t bin_summ_[25][64];
  See see_[23][32];
  ChainRef chain_[detail::kMaxCollect];
  int chain_n_ = 0;
};

}  // namespace ppmd
