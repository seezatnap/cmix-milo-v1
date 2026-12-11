// tf.h -- public interface of the transformer inference engine (SPEC chapter 10) and of its
// weight container.  Clean-room implementation.
//
// Model: byte-level next-token model over the 208-value coder alphabet with KDA linear
// attention layers and windowed softmax attention layers (one shared key/value head),
// ReLU^2 MLPs, attention residuals ("replace" mode, block size 2), weights int -7..7 with one
// bfloat16 scale per row, int8 activations with one static scale per matrix site, the PPMd
// prior on the input and on the output logits, and a fast-weight head that learns online.
// The geometry (width, layers and their kinds, MLP width, heads, window) is read from the
// container (config.ints / config.kimi); the shipped model is 192 wide, 16 layers
// (KDA,KDA,KDA,window) x 4, MLP 1024, 3 heads of 64, window 2048.
//
// Determinism: all integer arithmetic is exact; all float arithmetic follows a fixed, written
// order of correctly rounded operations (see tf_simd.h), so results are bit-identical between
// compressor and decompressor and, by construction, across AVX2 / NEON / scalar builds.
// Build requirement: compile src/tf/*.cpp with -ffp-contract=off and without -ffast-math
// (the engine aborts with E196 at construction if it detects contraction).
#pragma once

// w349 (switch SEMCACHE_CATKEY, default 1): concatenate the final MLP read (last_key)
// with an intermediate KDA attention read (layer_key, layer SEMCACHE_CATKEY_LAYER, scaled by
// SEMCACHE_CATKEY_ALPHA_MILLI / 1000) into a 384-wide SEMCACHE key projected by exact
// Paley-Walsh H_384 (OrthoProj).  0 = off (byte-identical to main e15b0d3e).
#ifndef SEMCACHE_CATKEY
#define SEMCACHE_CATKEY 1
#endif
#ifndef SEMCACHE_CATKEY_LAYER
#define SEMCACHE_CATKEY_LAYER 10
#endif
#ifndef SEMCACHE_CATKEY_ALPHA_MILLI
#define SEMCACHE_CATKEY_ALPHA_MILLI 1250
#endif
#ifndef SEMCACHE_CATKEY_MLP
#define SEMCACHE_CATKEY_MLP 1
#endif
#ifndef SEMCACHE_CATKEY_BLEND_PREV
#define SEMCACHE_CATKEY_BLEND_PREV 1
#endif
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tf {

// ------------------------------------------------------------------ driver interface (fixed)
constexpr int kVocab = 208;       // output alphabet (token = rank of the byte in the frozen set)
constexpr int kEmbRows = 216;     // 208 + 8 special rows
constexpr int kNoPred = 216;      // "no predecessor" index in each predecessor slot
constexpr int kNoMatch = 208;     // "no match" match byte
constexpr int kMatchClasses = 16;
// w245/w261 (after ex-girlfriend 2.0's 12-block head, idea only): the head reads the MLP codes of the last
// 8 layers, at most 16 codes each (main had 4 x 32); see work/w261/NOTES.md.
constexpr int kFwBlocks = 8;      // fast-weight head reads the MLP codes of the last 8 layers
constexpr int kFwTopK = 16;       // codes per block (the largest; ties to lower indices)
constexpr int kMaxQueue = 16;     // unread rows deferred and computed as one block

// ------------------------------------------------------------------ geometry
struct Geometry {
  int vocab = 208, width = 192, layers = 16, head_dim = 64, heads = 3, mlp = 1024, window = 2048,
      kda_head_dim = 64, kda_heads = 3, conv = 4, rope_base = 10000;
  std::vector<int> kda;  // per layer: 1 = KDA layer, 0 = windowed attention layer
  static Geometry shipped();  // the geometry of the shipped container
  int windows() const;        // number of windowed layers
};

// ------------------------------------------------------------------ container
enum class DType : uint8_t { I8 = 0, BF16 = 1, F32 = 2, I32 = 3 };
size_t dtype_size(DType t);

struct Tensor {
  std::string name;
  DType dtype = DType::F32;
  std::vector<uint32_t> shape;
  std::vector<uint8_t> data;  // little-endian payload; empty for tensors without payload
  uint8_t enc = 0;            // NP2 encoding byte as read (0 = let the writer choose)
  size_t numel() const;
  const int8_t* i8() const { return reinterpret_cast<const int8_t*>(data.data()); }
  const uint16_t* bf16() const { return reinterpret_cast<const uint16_t*>(data.data()); }
  const float* f32() const { return reinterpret_cast<const float*>(data.data()); }
  const int32_t* i32() const { return reinterpret_cast<const int32_t*>(data.data()); }
  int8_t* i8() { return reinterpret_cast<int8_t*>(data.data()); }
  uint16_t* bf16() { return reinterpret_cast<uint16_t*>(data.data()); }
  float* f32() { return reinterpret_cast<float*>(data.data()); }
  int32_t* i32() { return reinterpret_cast<int32_t*>(data.data()); }
};

struct Container {
  std::vector<Tensor> tensors;  // file order
  uint32_t split = 0;           // NP2: number of tensors in stream A as read (0 = unknown)
  const Tensor* find(const std::string& name) const;
  Tensor* find(const std::string& name);
  const Tensor* find(const char* name) const;
  Tensor* find(const char* name) { return const_cast<Tensor*>(static_cast<const Container*>(this)->find(name)); }
  Tensor& add(const std::string& name, DType t, std::vector<uint32_t> shape);  // zero-filled
  bool geometry(Geometry* g, std::string* err) const;  // from config.ints / config.kimi
};

// One entry of the canonical inventory: names, dtypes and shapes the engine requires, in the
// file order of the shipped container (names as in the shipped container, e.g.
// "blocks.0.attention.query_projection.weight.q", "...quantize_activation.scale").
struct TensorSpec {
  std::string name;
  DType dtype;
  std::vector<uint32_t> shape;
};
std::vector<TensorSpec> canonical_inventory(const Geometry& g);

// Formats (auto-detected by magic on load):
//   "FX2TFWP5"  NP2 (SPEC ch.10): range-coded, two streams, permutation-carried stream B.
//               The shipped container.  Writer: encode_packed (see tf_pack.cpp for what it
//               reproduces).
//   "RFTFW001"  raw: u32 count, per tensor u32 name length, name, u8 dtype, u32 ndim,
//               u32 dims[ndim], raw little-endian data.  Same layout as the spec's FX2TFW01
//               reference file; the trainer's export format; read by train/tf_reference.py.
bool decode_container(const uint8_t* p, size_t n, Container* out, std::string* err);
std::vector<uint8_t> encode_raw(const Container& c);
// NP2 writer.  Tensors keep their `enc` byte if set (permutation key bits included); stream A
// holds the first `split` tensors (all if 0).  If the stored unit orders already carry stream B
// (a re-encode of a decoded container) the output reproduces the input byte for byte; otherwise
// the writer stores stream B in full (K = 0).
std::vector<uint8_t> encode_packed(const Container& c);
// Bits-back NP2 writer (w193; tools only): chooses the order of the hidden units of the groups
// so that their Lehmer number carries stream B's first K bytes (SPEC ch.10).  Stored key bits of
// the input are ignored: the groups come from the recipe below.  The tensors as stored (the
// permuted ones, with their key bits and split) go to *stored; the container reads back to them.
//   default  exact groups only: MLP units of the layers without fast weights, the KDA gate
//            bottleneck units, the value dims of each window layer's K/V head; the engine output
//            of the stored model is bit-identical to that of the input model
//   kda      + key dims of each KDA head and value dims of each KDA layer (engine results change
//            at the rounding level: summed in index order)
//   fw       + MLP units of the last kFwBlocks layers (the fast-weight head reads the unit index)
// The shipped container was written with kda + fw: its decoded tensors re-pack byte for byte.
// Falls back to one stream with K = 0 (report.note says why) when no group is usable.
struct PackOptions {
  bool kda = false;
  bool fw = false;
};
struct PackReport {
  uint32_t K = 0, capacity = 0, split = 0;
  size_t groups = 0, dropped = 0, bytes = 0;
  bool moved = false;  // the stored order differs from the input order
  std::string note;    // dropped groups, fallback reason
};
std::vector<uint8_t> encode_packed_bb(const Container& c, const PackOptions& o, Container* stored = nullptr,
                                      PackReport* report = nullptr);
// The recipe of a container that carries key bits (a decoded NP2 file); false if it has none.
bool pack_options_from_keys(const Container& c, PackOptions* o);
bool load_container(const std::string& path, Container* out, std::string* err);
bool save_file(const std::string& path, const std::vector<uint8_t>& bytes, std::string* err);

// Checks names, dtypes, shapes, config tensors, value ranges (q in -7..7, act scales > 0).
bool validate_container(const Container& c, std::string* err);
// Deterministic random model of the given geometry (an "alive" network: sane activation
// statistics, sparse MLP codes, some 2-bit and collapsed rows).
Container make_random_container(uint64_t seed, const Geometry& g = Geometry::shipped());

uint64_t fnv1a64(const uint8_t* p, size_t n);
float bf16_to_float(uint16_t b);
uint16_t float_to_bf16(float f);  // round to nearest even
float half_to_float(uint16_t h);  // exact widening of IEEE binary16
uint16_t float_to_half(float f);  // round to nearest even

// ------------------------------------------------------------------ engine
struct SideChannel {
  int prev1 = kNoPred;        // previous fed token (0..216)
  int prev2 = kNoPred;        // the one before it (0..216)
  int match_byte = kNoMatch;  // 0..208
  int match_class = 0;        // 0..15
};

// Optional per-read-row trace for tests (null in production; costs nothing then).
struct Trace {
  std::vector<float> x0;          // width
  std::vector<float> sub;         // 2*layers x width: output of every sublayer (mixer, mlp)
  std::vector<uint8_t> mlp_code;  // layers x mlp
  std::vector<float> final_read;  // width
};

class Engine {
 public:
  explicit Engine(const Container& c);  // validates; terminates with E184/E185/E186/E195
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // One row.  token: 0..215.  prior: 208 non-negative floats, the PPMd distribution of the
  // next token (stored as fp16 in the training package: pass fp16-representable values, e.g.
  // half_to_float(float_to_half(p))).  read=true: fills probs[208] (softmax, unfloored) and the
  // exported states below.  read=false: the row only advances the recurrent state; it is
  // queued and computed later in a block (bit-identical to stepping it alone); probs unused.
  void step(int token, const float* prior, const SideChannel& sc, float* probs, bool read = true);
  // Runs queued unread rows now (called implicitly by read steps and begin_article).
  void flush();
  // New article: flush, zero KDA states and conv histories, position := 0, rope offset.
  // Fast weights and their statistics persist.
  // group >= 0: the page continues a run of related pages of that group (cross-page continuation)
  void begin_article(int rope_offset = 0, int group = -1);
  // One online learning step of the fast-weight head on the last read row (target 0..207).
  void fw_update(int target);
  // Census-class fast-weight specialisation (w107): snapshot global fast weights on entry,
  // halve scale, reset step count and boost lr/leak inside the census block; restore on leave.
  void fw_enter_census();
  void fw_leave_census();

  // Exported after a read row (until the next step):
  const float* last_logits() const;  // 208 logits after soft cap and prior term
  const float* last_hidden() const;  // width: normalised final read (unembedding input)
#if SEMCACHE_CATKEY
  // Attention read at SEMCACHE_CATKEY_LAYER (or the last layer in a shallower model).
  // First min(width, 192) values.
  const float* layer_key() const;
#endif
  const float* last_key() const;     // width: the MLP read of the last layer (before its norm)
  const float* fw_probs() const;     // 208 fast-weight head probabilities
  const float* free_probs() const;   // 208: the static head without its prior term (w088)
  int64_t position() const;          // rows of the current article computed or queued

  const Geometry& geometry() const;
  int hidden_size() const;
  static constexpr int embedding_rows() { return kEmbRows; }
  static constexpr bool has_side_channels() { return true; }
  static const char* backend();

  // Test hooks
  void set_trace(Trace* t);  // filled at every read row
  void token_row(int token, const SideChannel& sc, float* out) const;  // x0 with a zero prior
  struct Impl;

 private:
  std::unique_ptr<Impl> m_;
};

[[noreturn]] void fatal(int code, const char* what);

}  // namespace tf
