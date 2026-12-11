// ppmd.h - PPMd-variant byte model with a paged working area (SPEC chapter 9).
//
// Public interface of src/ppmd/.  One Model object = the predictor's single PPMd
// instance ("byte_model_").  Per model byte (coded or known/injected byte that
// passes the predictor's byte boundary) call update(byte); afterwards
//   distribution()   -> 256 floats, sum 1, zero outside the vocabulary, the
//                       distribution of the NEXT byte (constant for 8 bits),
//   p1(node)         -> P(next bit = 1) at bit-tree node `node`
//                       (node = 1, then node = 2*node + bit, i.e. the usual
//                       "1-prefixed partial byte" in 1..255),
//   predict_bit(node)-> the same as a stretched value ln(p1/(1-p1)),
//                       computed with a private deterministic logarithm.
// All values are pure functions of the byte history (and of the calls to the
// zone/mode setters and warm()), never of the memory backing, page-pool size,
// pool resizes or timing: the page pool is a pure cache (see ppmd_page.h).
//
// Determinism: integer model; the only floating point is the final conversion
// of integer masses (exact int->double, one correctly rounded double divide or
// multiply, rounding to float) and the double-precision series of the private
// logarithm; all computed in ppmd.cpp, nothing inline in the header.  Build
// this module with -ffp-contract=off (pragmas are set in the .cpp as well).  Observed: identical outputs on arm64 and x86-64 (AVX2/FMA).
//
// Wiring (spec ch. 9): set_vocabulary(208-value alphabet) once; update() for
// every model byte (NOT for transformer-only bytes); p1/predict_bit = the one
// layer-0 input, also expert 3 of the Bayesian final mix, SEMCACHE and top-1
// features (predict_bit is exact from the integer masses; float p1 loses
// precision within ~1e-6 of 0/1); distribution() = transformer prior (gather
// the 208 entries) and top-1 stage; argmax() = PPMd's most probable byte.
// notify_metadata_block_end() / notify_census_line_end() at the two latch
// sites; warm(stem_material(.dict)) at the end of text-start slot 1;
// make_room(bytes) before SEMCACHE zero-fills its tables.  Size the area with
// area_for_input(stream bytes + ~0.5 MB warm-up) or the spec's 14,000 MiB.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ppmd {

enum class Backing {
  kAuto,   // flat if area_bytes <= resident_budget, else paged
  kFlat,   // plain anonymous memory (lazily committed mmap)
  kPaged,  // canonical index space backed by a sparse file + page pool
  // MAP_SHARED mapping of a sparse file (page_file), residency left to the
  // kernel.  Measurement only: its page-cache pages count as memory use.
  kMmap,
};

enum class FullPolicy {
  // Spec behaviour: print "E557" to stderr and exit(1) when the area is full.
  kAbort,
  // Decision (first principles): restart the model empty, deterministically, at
  // the byte where the area ran out.  Both coder sides hit the same byte, so the
  // archive stays decodable; compression degrades instead of the run dying.
  kRestart,
};

struct Config {
  // Size of the model working area in bytes (spec: 14,000 MiB).  0 = derive
  // from input_size_hint via area_for_input().  The model output does not
  // depend on this value as long as the area does not run full.
  uint64_t area_bytes = 0;
  uint64_t input_size_hint = 0;
  Backing backing = Backing::kAuto;
  // Auto mode uses flat memory when area_bytes <= resident_budget.
  uint64_t resident_budget = 3ull << 30;
  // Paged mode: initial pool size (spec: 1 GiB).  Any value >= 4 KiB works;
  // the pool is a pure cache.
  uint64_t pool_bytes = 1ull << 30;
  // Paged mode: associativity of the pool (1 = direct mapped as in the spec).
  // Default 1 until W > 1 is shown to be faster end to end (see report).
  uint32_t pool_ways = 1;
  // Paged mode: steer the pool size from the process resident set (spec
  // "size control").  Off by default.
  bool adaptive_pool = false;
  uint64_t rss_ceiling_bytes = 10223616ull * 1024;  // spec: 10 GiB - 256 MiB
  bool helper_process = false;  // spec "hilfs": cap pool by misses so far
  std::string page_file = "ppm.page";
  // Nominal maximum order (spec: 25).  Must be <= 25.
  int max_order = 25;
  FullPolicy on_full = FullPolicy::kRestart;
  // Dictionary size for the code-word warm-up run after each of the two
  // restarts (spec: 54,857 words, 215,428 bytes).  0 disables that warm-up.
  uint32_t dict_words = 54857;
  // Start in metadata mode (flat order limit 14).  Spec: true.
  bool metadata_mode = true;
};

// Area that comfortably holds the model for an input of n model bytes.
// (24 B per byte + 64 MiB; measured usage: units 9.7-15.8 B/B, text 1 B/B.)
uint64_t area_for_input(uint64_t n);

struct Stats {
  uint64_t bytes = 0;          // model bytes (update + warm)
  uint64_t restarts = 0;       // model starts after construction (latches + full)
  uint64_t full_restarts = 0;  // restarts caused by a full area
  uint64_t units_used = 0;     // units area bytes in use (both fronts)
  uint64_t units_total = 0;
  uint64_t text_used = 0, text_total = 0;
  bool paged = false;
  // paging layer
  uint64_t pool_bytes = 0, misses = 0, writebacks = 0, hole_fills = 0, file_reads = 0,
           resizes = 0, translations = 0, accesses = 0;
};

class CoreBase;   // internal
class PagePool;   // internal

class Model {
 public:
  explicit Model(const Config& cfg);
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  // ---- per byte ---------------------------------------------------------
  // Spec ByteUpdate: pending restarts (+ dictionary warm-up), model update with
  // the byte, distribution build for the next byte, tree + float copy.
  void update(uint8_t byte);

  // ---- outputs (for the next byte) -------------------------------------
  const float* distribution() const { return probs_; }
  // Integer masses after vocabulary exclusion (leaf c of the bit tree).
  const uint32_t* masses() const { return tree_ + 256; }
  // Bit-tree node sums: total(node) = mass of all bytes below node.
  uint32_t node_total(unsigned node) const { return tree_[node]; }
  uint32_t node_one(unsigned node) const { return tree_[2 * node + 1]; }
  // P(bit = 1) at node (1..255), 0.5 if the node is empty.  Computed out of
  // line in ppmd.cpp (fixed operation sequence, independent of the caller's
  // compiler flags).
  float p1(unsigned node) const;
  // ln(p1/(1-p1)) from the integer masses; +-kStretchMax when one side is
  // empty (all bytes there excluded).  |value| < 22.2 otherwise.
  float predict_bit(unsigned node) const;
  static constexpr float kStretchMax = 24.0f;
  // Most probable next byte (ties -> smallest value).
  int argmax() const { return argmax_; }

  // ---- zone / mode setters ---------------------------------------------
  // Allowed byte values (spec: the 208-value frozen alphabet).  Default: all.
  void set_vocabulary(const bool allowed[256]);
  // Restart latches (spec ppmd_meta): the metadata block ended
  // ("block_fertig") / the census metadata line ended ("zeile_fertig").  Each
  // takes effect once, at the beginning of the next update().
  void notify_metadata_block_end() { latch_block_ = true; }
  void notify_census_line_end() { latch_line_ = true; }
  // Direct control of the order-limit mode (true: flat 14).  Takes effect for
  // the limit computed at the next byte.
  void set_metadata_mode(bool on);
  // Change the dictionary size used by the code-word warm-up.
  void set_dictionary_words(uint32_t n) { cfg_.dict_words = n; }
  // Restart the model empty now (with or without the code warm-up).  Like
  // warm(), does not refresh distribution() until the next update().
  void restart(bool with_dictionary_warmup);

  // ---- warm-up -----------------------------------------------------------
  // Feed bytes to PPMd alone (spec warm-up semantics: model updates only;
  // distribution()/p1 are NOT refreshed until the next update()).  Warm bytes
  // update the two remembered bytes of the order limit.
  void warm(const uint8_t* data, size_t n);
  void warm(const std::vector<uint8_t>& v) { warm(v.data(), v.size()); }

  // Spec "Waermen": stems derived from the .dict content (the lowercase-word
  // runs), already in stream code form.  Feed with warm().
  static std::vector<uint8_t> stem_material(const uint8_t* dict, size_t n);
  // " " + CodeWord(r) for r = 0..words-1 (215,428 bytes for 54,857 words).
  static std::vector<uint8_t> dictionary_code_material(uint32_t words);
  // Code word of a dictionary rank (1..3 bytes), returns length (0 if rank
  // is outside the 65,360 capacity).
  static int code_word(uint32_t rank, uint8_t out[3]);

  // ---- paging -----------------------------------------------------------
  // Spec "room function": announce `bytes` about to become resident elsewhere;
  // shrinks the pool at once if needed.  Returns 1 if size control is active.
  int make_room(uint64_t bytes);
  // Explicit pool resize (paged mode only; no effect on any model value).
  bool resize_pool(uint64_t bytes);

  Stats stats() const;
  const Config& config() const { return cfg_; }

 private:
  void refresh_outputs();
  void handle_latches();
  void restart_internal(bool warmup);
  void full_area();

  Config cfg_;
  std::unique_ptr<PagePool> pool_;
  std::unique_ptr<CoreBase> core_;
  bool latch_block_ = false, latch_line_ = false;
  bool done_block_ = false, done_line_ = false;
  bool vocab_[256];
  int argmax_ = 0;
  uint64_t bytes_ = 0, restarts_ = 0, full_restarts_ = 0;
  alignas(64) uint32_t tree_[512];  // [256+c] = leaf mass, [j] = tree_[2j]+tree_[2j+1]
  alignas(64) uint32_t vmask_[256];
  alignas(64) float probs_[256];
};

}  // namespace ppmd
