// rowcache.cpp -- benchmark tooling: the transformer row cache (see rowcache.h).  The whole
// translation unit is empty unless compiled with -DTFDRIVER_ROWCACHE, so the shipping binary
// does not contain a byte of it.
//
// FwHead mirrors, operation for operation, tf::Engine::Impl::head() (the fast-weight part)
// and tf::Engine::fw_update() of src/tf/tf_engine.cpp with the same SIMD wrappers
// (tf_simd.h, tf_math.h), so it computes the same bits.  This is checked, not assumed: while
// the engine runs every row (no cache hit yet in the process) its own fast-weight row is
// compared with FwHead's bit for bit after every read row, and the run stops on a difference.
// If src/tf changes its fast-weight arithmetic, this file must follow (the check says so).
#ifdef TFDRIVER_ROWCACHE
#include "rowcache.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>

#include "tf/tf_internal.h"
#include "tf/tf_math.h"

namespace tfdriver {
namespace rowcache {

using namespace tf::simd;

namespace {
inline double Clock() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
constexpr float kEps = FLT_EPSILON;
constexpr float kLogitCap = 15.0f;
constexpr float kPriorBias = 0.5413248546129181f;
constexpr double kFwLr = 0.6;     // = tf_engine.cpp (w201)
constexpr double kFwLeak = 1e-6;  // = tf_engine.cpp (w201)
constexpr uint64_t kFwHeadVersion = 3;

inline uint64_t Mix(uint64_t h, uint64_t w) {
  h ^= w;
  h *= 0x9E3779B97F4A7C15ull;
  return h ^ (h >> 31);
}
uint64_t HashBytes(uint64_t h, const void* p, size_t n) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, b + i, 8);
    h = Mix(h, w);
  }
  uint64_t w = 0;
  std::memcpy(&w, b + i, n - i);
  return Mix(h, w ^ (uint64_t(n - i) << 56));
}
float Bf(const tf::Tensor* t, size_t i) { return tf::bf16_to_float(t->bf16()[i]); }
const tf::Tensor* Find(const tf::Container& c, const std::string& n) {
  const tf::Tensor* t = c.find(n);
  if (!t) {
    std::fprintf(stderr, "rowcache: tensor %s missing\n", n.c_str());
    std::exit(3);
  }
  return t;
}

// --- copies of the engine's helpers (src/tf/tf_engine.cpp), same operations
void rmsnorm(const float* x, int n, float eps, float* y) {
  float ss = vdot(x, x, n);
  float r = std::sqrt(ss / (float)n + eps);
  F8 rv = splat(r);
  for (int i = 0; i < n; i += 8) store(y + i, load(x + i) / rv);
}
inline I8 q8div(F8 v, F8 sv, F8 lo, F8 hi) { return to_int_rne(vmin(vmax(v / sv, lo), hi)); }
#if defined(TF_AVX2)
inline bool fast_scale(float s) { return s > 1e-20f && s < 1e20f; }
#else
inline bool fast_scale(float) { return false; }
#endif
inline I8 q8(F8 v, F8 sv, F8 inv, F8 lo, F8 hi, bool fast) {
  if (!fast) return q8div(v, sv, lo, hi);
  F8 c = vmin(vmax(v * inv, lo), hi);
  I8 k = to_int_rne(c);
  F8 dist = vabs(c - to_float(k));
  F8 margin = splat(0.5f) - (vabs(c) * splat(4e-7f) + splat(1e-6f));
  if (any(gt(dist, margin))) return q8div(v, sv, lo, hi);
  return k;
}
void quantize(const float* x, int n, float s, int8_t* q) {
  F8 sv = splat(s), inv = splat(1.0f / s), lo = splat(-128.0f), hi = splat(127.0f);
  bool f = fast_scale(s);
  for (int i = 0; i < n; i += 32)
    store_i8x32(q + i, q8(load(x + i), sv, inv, lo, hi, f), q8(load(x + i + 8), sv, inv, lo, hi, f),
                q8(load(x + i + 16), sv, inv, lo, hi, f), q8(load(x + i + 24), sv, inv, lo, hi, f));
}
void softmax208(const float* lg, float* p) {
  float m = vmaxall(lg, tf::kVocab);
  alignas(32) float e[tf::kVocab];
  for (int i = 0; i < tf::kVocab; i += 8) store(e + i, tf::fm::exp8(load(lg + i) - splat(m)));
  float z = vsum(e, tf::kVocab);
  F8 zv = splat(z);
  for (int i = 0; i < tf::kVocab; i += 8) store(p + i, load(e + i) / zv);
}
}  // namespace

// ------------------------------------------------------------------ hashing, layout
uint64_t Salt(const tf::Container& c) {
#if SEMCACHE_CATKEY
  uint64_t h = Mix(Mix(0x7466726f77636163ull, kRecMagic), 2u + uint64_t(SEMCACHE_CATKEY_LAYER) * 16u);
#else
  uint64_t h = Mix(0x7466726f77636163ull, kRecMagic);
#endif
  for (const tf::Tensor& t : c.tensors) {
    h = HashBytes(h, t.name.data(), t.name.size());
    h = Mix(h, uint64_t(t.dtype));
    for (uint32_t d : t.shape) h = Mix(h, d);
    h = HashBytes(h, t.data.data(), t.data.size());
  }
  return h;
}

void MakeRowIn(int token, const float* prior, const tf::SideChannel& sc, bool read, RowIn* r) {
  r->token = uint16_t(token);
  r->read = read ? 1 : 0;
  r->match_class = uint8_t(sc.match_class);
  r->prev1 = uint16_t(sc.prev1);
  r->prev2 = uint16_t(sc.prev2);
  r->match_byte = uint16_t(sc.match_byte);
  for (int i = 0; i < tf::kVocab; i++) r->prior[i] = tf::float_to_half(prior[i]);
}

uint64_t Chain(uint64_t h, const RowIn& r) {
  h = Mix(h, uint64_t(r.token) | uint64_t(r.read) << 16 | uint64_t(r.match_class) << 24 |
                 uint64_t(r.prev1) << 32 | uint64_t(r.prev2) << 48);
  h = Mix(h, r.match_byte);
  return HashBytes(h, r.prior, sizeof(r.prior));
}

Layout::Layout(int d) : D(d) {
  probs = 0;
  key = probs + 2 * tf::kVocab;
#if SEMCACHE_CATKEY
  layer = key + 4 * size_t(d);
  lean_bytes = layer + 4 * size_t(d < 192 ? d : 192);
#else
  lean_bytes = key + 4 * size_t(d);
#endif
  fin = lean_bytes;
  nsel = fin + 4 * size_t(d);
  sel = nsel + 4;
  code = sel + 2 * 4 * 32;
  bytes = code + 4 * 32;
}

void CaptureRow(const tf::Engine& e, const tf::Trace& t, const float* probs, const Layout& L,
                int fwl0, int M, uint8_t* out) {
  uint16_t* p16 = reinterpret_cast<uint16_t*>(out + L.probs);
  for (int i = 0; i < tf::kVocab; i++) p16[i] = tf::float_to_half(probs[i]);
  std::memcpy(out + L.fin, t.final_read.data(), 4 * size_t(L.D));
  std::memcpy(out + L.key, e.last_key(), 4 * size_t(L.D));
#if SEMCACHE_CATKEY
  std::memcpy(out + L.layer, e.layer_key(), L.lean_bytes - L.layer);
#endif
  uint8_t* nsel = out + L.nsel;
  uint16_t* sel = reinterpret_cast<uint16_t*>(out + L.sel);
  uint8_t* cd = out + L.code;
  std::memset(out + L.nsel, 0, L.bytes - L.nsel);
  const int NL = int(t.mlp_code.size() / size_t(M));
  for (int b = 0; b < 4; b++) {
    const int l = fwl0 + b;
    if (l >= NL) continue;
    // Engine::Impl::fw_capture on the layer's codes: the non-zero codes, at most 32, the
    // largest, ties at the threshold to lower indices, in ascending index order
    const uint8_t* code = &t.mlp_code[size_t(l) * size_t(M)];
    int nnz = 0, hist[128] = {0};
    for (int i = 0; i < M; i++)
      if (code[i]) nnz++, hist[code[i]]++;
    int n = 0;
    if (nnz <= 32) {
      for (int i = 0; i < M; i++)
        if (code[i]) sel[b * 32 + n++] = uint16_t(i);
    } else {
      int thr = 127, above = 0;
      while (above + hist[thr] < 32) above += hist[thr--];
      int take_eq = 32 - above;
      for (int i = 0; i < M; i++) {
        const int c = code[i];
        if (!c) continue;
        if (c > thr || (c == thr && take_eq-- > 0)) sel[b * 32 + n++] = uint16_t(i);
      }
    }
    nsel[b] = uint8_t(n);
    for (int i = 0; i < n; i++) cd[b * 32 + i] = code[sel[b * 32 + i]];
  }
}

// ------------------------------------------------------------------ segments
bool SegmentWriter::Open(const std::string& dir, const char* prefix) {
  // the file is created at the first record (no empty segments from all-hit runs); the
  // directory must be writable now
  dir_ = dir;
  prefix_ = prefix;
  return access(dir.c_str(), W_OK) == 0;
}

void SegmentWriter::Create() {
  if (f_) return;
  static int counter = 0;
  char name[96];
  std::snprintf(name, sizeof name, "/%s-%d-%d-%ld.dat", prefix_.c_str(), int(getpid()), counter++,
                long(time(nullptr)));
  f_ = std::fopen((dir_ + name).c_str(), "wb");
  if (!f_) {
    std::fprintf(stderr, "rowcache: cannot create a segment in %s\n", dir_.c_str());
    std::exit(3);
  }
}

void SegmentWriter::Write(uint64_t salt, int D, size_t row_bytes, const std::vector<uint64_t>& h,
                          const std::vector<uint8_t>& rows) {
  Create();
  const uint32_t head[4] = {kRecMagic, uint32_t(h.size()), uint32_t(D), uint32_t(row_bytes)};
  std::fwrite(head, sizeof head, 1, f_);
  std::fwrite(&salt, 8, 1, f_);
  std::fwrite(h.data(), 8, h.size(), f_);
  std::fwrite(rows.data(), 1, rows.size(), f_);
  bytes_ += sizeof head + 8 + 8 * h.size() + rows.size();
}

void SegmentWriter::WriteRaw(const void* p, size_t n) {
  Create();
  std::fwrite(p, 1, n, f_);
  bytes_ += n;
}

void SegmentWriter::Close() {
  if (f_) std::fclose(f_);
  f_ = nullptr;
}

// ------------------------------------------------------------------ FwHead
bool FwHead::Init(const tf::Container& c) {
  tf::Geometry g;
  std::string err;
  if (!c.geometry(&g, &err)) return false;
  D_ = g.width;
  M_ = g.mlp;
  fwl0_ = g.layers >= tf::kFwBlocks ? g.layers - tf::kFwBlocks : 0;
  for (int b = 0; b < 4; b++) {
    const int l = fwl0_ + b;
    if (l < g.layers)
      act_down_[b] = Bf(Find(c, "blocks." + std::to_string(l) + ".mlp.down.quantize_activation.scale"), 0);
  }
  const tf::Tensor* q = Find(c, "unembedding.weight.q");
  const tf::Tensor* sc = Find(c, "unembedding.weight.scale");
  const tf::Tensor* a = Find(c, "unembedding.quantize_activation.scale");
  unemb_rows_ = int(q->shape[0]);
  unemb_cols_ = int(q->shape[1]);
  unemb_w_.assign(tf::kern::dense_bytes(unemb_rows_, unemb_cols_), 0);
  tf::kern::dense_pack(q->i8(), unemb_rows_, unemb_cols_, unemb_w_.data());
  unemb_act_ = Bf(a, 0);
  unemb_fold_.resize(size_t(unemb_rows_));
  for (int r = 0; r < unemb_rows_; r++) unemb_fold_[size_t(r)] = unemb_act_ * Bf(sc, size_t(r));
  unemb_f_.resize(size_t(tf::kVocab) * size_t(D_));
  for (int r = 0; r < tf::kVocab; r++)
    for (int k = 0; k < D_; k++)
      unemb_f_[size_t(r) * size_t(D_) + size_t(k)] = (float)q->i8()[size_t(r) * size_t(D_) + size_t(k)] * Bf(sc, size_t(r));
  lmh_.assign(Find(c, "logit_mixing_head.weight")->f32(), Find(c, "logit_mixing_head.weight")->f32() + D_);
  fw_.assign(size_t(4) * size_t(M_) * size_t(D_), 0.0f);
  mom_.assign(size_t(4) * size_t(M_), 0.0f);
  cap2_.assign(tf::kVocab, 0.0f);
  fwp_.assign(tf::kVocab, 0.0f);
  xn2_.assign(size_t(D_), 0.0f);
  return true;
}

void FwHead::RunHead(const float* xn, const float* lpc, float* cap, float* p) {
  alignas(32) int8_t q[1024];
  alignas(32) int32_t d[tf::kVocab + 8];
  quantize(xn, D_, unemb_act_, q);
  tf::kern::Dense m;
  m.w = unemb_w_.data();
  m.rows = unemb_rows_;
  m.cols = unemb_cols_;
  tf::kern::dense_dots(m, q, d);
  for (int i = 0; i < tf::kVocab; i += 8) {
    F8 raw = to_float(load_int(d + i)) * load(unemb_fold_.data() + i);
    store(cap + i, tf::fm::tanh8(raw / splat(kLogitCap)) * splat(kLogitCap));
  }
  float wdot = vdot(lmh_.data(), xn, D_) + kPriorBias;
  F8 pwv = splat(tf::fm::softplus1(wdot));
  alignas(32) float lg[tf::kVocab];
  for (int i = 0; i < tf::kVocab; i += 8) store(lg + i, fma(pwv, load(lpc + i), load(cap + i)));
  softmax208(lg, p);
}

void FwHead::Read(const float* fin, const float* prior, const uint8_t* nsel, const uint16_t* sel,
                  const uint8_t* code) {
  const int D = D_, M = M_;
  alignas(32) float lpc[tf::kVocab];
  for (int i = 0; i < tf::kVocab; i += 8)
    store(lpc + i, vmax(tf::fm::log8(vmax(load(prior + i), splat(FLT_MIN))), splat(-12.0f)));
  float mean = vsum(lpc, tf::kVocab) / 208.0f;
  for (int i = 0; i < tf::kVocab; i += 8) store(lpc + i, load(lpc + i) - splat(mean));
  for (int b = 0; b < 4; b++) {
    nsel_[b] = nsel[b];
    for (int s = 0; s < nsel_[b]; s++) {
      sel_[b][s] = sel[b * 32 + s];
      selh_[b][s] = (float)code[b * 32 + s] * act_down_[b];
    }
  }
  alignas(32) float corr[1024], x2[1024];
  for (int i = 0; i < D; i++) corr[i] = 0.0f;
  for (int b = 0; b < 4; b++)
    for (int s = 0; s < nsel_[b]; s++) {
      const float* col = fw_.data() + ((size_t)b * M + sel_[b][s]) * D;
      F8 hv = splat(selh_[b][s]);
      for (int i = 0; i < D; i += 8) store(corr + i, load(corr + i) + load(col + i) * hv);
    }
  if (fw_scale_ != 1.0) {
    F8 ws = splat(float(fw_scale_));
    for (int i = 0; i < D; i += 8) store(corr + i, load(corr + i) * ws);
  }
  for (int i = 0; i < D; i += 8) store(x2 + i, load(fin + i) + load(corr + i));
  float r2 = std::sqrt(vdot(x2, x2, D) / (float)D + kEps);
  F8 rv = splat(r2);
  for (int i = 0; i < D; i += 8) store(xn2_.data() + i, load(x2 + i) / rv);
  invr2_ = 1.0f / r2;
  RunHead(xn2_.data(), lpc, cap2_.data(), fwp_.data());
  have_read_ = true;
}

void FwHead::Update(int y) {
  if (!have_read_) return;
  if (y < 0 || y >= tf::kVocab) return;
  const int D = D_, M = M_;
  alignas(32) float gl[tf::kVocab];
  for (int i = 0; i < tf::kVocab; i += 8) {
    F8 t = load(cap2_.data() + i) / splat(kLogitCap);
    F8 dd = splat(1.0f) - t * t;
    store(gl + i, load(fwp_.data() + i) * dd);
  }
  {
    float t = cap2_[size_t(y)] / kLogitCap;
    float dd = 1.0f - t * t;
    gl[y] = (fwp_[size_t(y)] - 1.0f) * dd;
  }
  alignas(32) float g[1024], gx[1024];
  for (int i = 0; i < D; i++) g[i] = 0.0f;
  for (int k = 0; k < tf::kVocab; k++) {
    F8 gk = splat(gl[k]);
    const float* u = unemb_f_.data() + (size_t)k * D;
    for (int i = 0; i < D; i += 8) store(g + i, fma(load(u + i), gk, load(g + i)));
  }
  float m = vdot(g, xn2_.data(), D) / (float)D;
  F8 mv = splat(m), iv = splat(invr2_);
  for (int i = 0; i < D; i += 8) store(gx + i, (load(g + i) - load(xn2_.data() + i) * mv) * iv);
  const float c1 = 1.0f - 0.999f;
  for (int b = 0; b < 4; b++) {
    float* mo = mom_.data() + (size_t)b * M;
    for (int j = 0; j < M; j += 8) store(mo + j, load(mo + j) * splat(0.999f));
    for (int s = 0; s < nsel_[b]; s++) {
      float h = selh_[b][s];
      mo[sel_[b][s]] = mo[sel_[b][s]] + (c1 * h) * h;
    }
  }
  if (fw_count_ % 16 == 0) {
    std::vector<float> sq(static_cast<size_t>(M));
    for (int b = 0; b < 4; b++) {
      const float* mo = mom_.data() + (size_t)b * M;
      for (int j = 0; j < M; j += 8) store(sq.data() + j, vsqrt(load(mo + j)));
      mrms_[b] = vsum(sq.data(), M) / (float)M;
    }
  }
  float sh[4][32];
  float acc = 0.0f;
  for (int b = 0; b < 4; b++) {
    float mr = mrms_[b];
    for (int s = 0; s < nsel_[b]; s++) {
      float h = selh_[b][s];
      float den = (std::sqrt(mom_[(size_t)b * M + sel_[b][s]]) + 0.001f * mr) + 1e-12f;
      sh[b][s] = (h * mr) / den;
      acc = acc + h * sh[b][s];
    }
  }
  double kappa = kFwLr * (0.0015 + 0.0045 / (1.0 + (double)fw_count_ / 8000.0));
  float step = (float)(kappa / (1.0 + (double)acc));
  fw_scale_ *= (1.0 - kFwLeak);
  if (fw_scale_ < 1e-3) {
    for (float& w : fw_) w = float(w * fw_scale_);
    fw_scale_ = 1.0;
  }
  const float inv = fw_scale_ != 1.0 ? float(1.0 / fw_scale_) : 1.0f;
  for (int b = 0; b < 4; b++)
    for (int s = 0; s < nsel_[b]; s++) {
      float* col = fw_.data() + ((size_t)b * M + sel_[b][s]) * D;
      F8 cf = splat(step * sh[b][s] * inv);
      for (int i = 0; i < D; i += 8) store(col + i, fnma(cf, load(gx + i), load(col + i)));
    }
  fw_count_++;
}

size_t FwHead::StateBytes() const {
  return sizeof(float) * (fw_.size() + mom_.size()) + sizeof(mrms_) + sizeof(fw_count_) + sizeof(fw_scale_);
}
void FwHead::SaveState(uint8_t* o) const {
  std::memcpy(o, fw_.data(), sizeof(float) * fw_.size());
  o += sizeof(float) * fw_.size();
  std::memcpy(o, mom_.data(), sizeof(float) * mom_.size());
  o += sizeof(float) * mom_.size();
  std::memcpy(o, mrms_, sizeof(mrms_));
  o += sizeof(mrms_);
  std::memcpy(o, &fw_count_, sizeof(fw_count_));
  o += sizeof(fw_count_);
  std::memcpy(o, &fw_scale_, sizeof(fw_scale_));
}
void FwHead::LoadState(const uint8_t* in) {
  std::memcpy(fw_.data(), in, sizeof(float) * fw_.size());
  in += sizeof(float) * fw_.size();
  std::memcpy(mom_.data(), in, sizeof(float) * mom_.size());
  in += sizeof(float) * mom_.size();
  std::memcpy(mrms_, in, sizeof(mrms_));
  in += sizeof(mrms_);
  std::memcpy(&fw_count_, in, sizeof(fw_count_));
  in += sizeof(fw_count_);
  std::memcpy(&fw_scale_, in, sizeof(fw_scale_));
  have_read_ = false;  // a checkpoint is taken at a document start
}

// ------------------------------------------------------------------ self-test
// A cache hit never runs the engine, so a change of the engine's fast-weight arithmetic would go
// unnoticed on a warm cache.  At start-up a separate engine and a fresh FwHead run a fixed
// synthetic document of 96 rows (read rows with fast-weight updates, unread rows, a document
// break); any difference in the fast-weight row stops the run.
static bool SelfTest(const tf::Container& c) {
  tf::Engine e(c);
  tf::Trace t;
  e.set_trace(&t);
  FwHead fw;
  if (!fw.Init(c)) return false;
  const Layout L(e.hidden_size());
  tf::Geometry g;
  std::string err;
  c.geometry(&g, &err);
  std::vector<uint8_t> row(L.bytes);
  float prior[tf::kVocab], probs[tf::kVocab];
  uint32_t x = 12345;
  for (int i = 0; i < 96; i++) {
    if (i == 48) {
      e.begin_article(0);
      fw.Unread();
    }
    float sum = 0;
    for (int k = 0; k < tf::kVocab; k++) {
      x = x * 1664525u + 1013904223u;
      prior[k] = float((x >> 8) & 1023) + 1.0f;
      sum += prior[k];
    }
    for (int k = 0; k < tf::kVocab; k++) prior[k] = tf::half_to_float(tf::float_to_half(prior[k] / sum));
    const int token = int((x >> 3) % tf::kVocab);
    const bool read = (i % 5) != 3;
    tf::SideChannel sc;
    e.step(token, prior, sc, probs, read);
    if (!read) {
      fw.Unread();
      continue;
    }
    CaptureRow(e, t, probs, L, fw.fwl0(), fw.M(), row.data());
    fw.Read(reinterpret_cast<const float*>(row.data() + L.fin), prior, row.data() + L.nsel,
            reinterpret_cast<const uint16_t*>(row.data() + L.sel), row.data() + L.code);
    if (std::memcmp(fw.probs(), e.fw_probs(), sizeof(float) * tf::kVocab) != 0) return false;
    const int y = int((x >> 11) % tf::kVocab);
    e.fw_update(y);
    fw.Update(y);
  }
  return true;
}

// ------------------------------------------------------------------ Cache
namespace {
constexpr float kFwFloor = 1e-6f;  // = the driver's fast-weight row floor (impl.h)
constexpr uint64_t kCkptEvery = 131072;  // read rows between tier-B checkpoints
constexpr uint64_t kEvUpdate = 0xF00000000ull, kEvUnread = 0xE00000001ull, kEvDoc = 0xE00000002ull;
// Sparse exact form of the fast-weight row as the driver uses it (fp16, floored at 1e-6):
// a 208-bit map of the entries at or above the floor, then their fp16 bits.  Entries below the
// floor all become the floor in the driver, so storing them as 0 changes nothing.
size_t EncodeFw(const float* p, uint8_t* out) {
  uint8_t* map = out;
  std::memset(map, 0, 26);
  uint16_t* v = reinterpret_cast<uint16_t*>(out + 27);
  int n = 0;
  for (int i = 0; i < tf::kVocab; i++) {
    const uint16_t h = tf::float_to_half(p[i]);
    if (tf::half_to_float(h) >= kFwFloor) {
      map[i >> 3] |= uint8_t(1u << (i & 7));
      std::memcpy(v + n, &h, 2);
      n++;
    }
  }
  out[26] = uint8_t(n);
  return 27 + 2 * size_t(n);
}
void DecodeFw(const uint8_t* in, float* p) {
  const uint8_t* map = in;
  const uint8_t* v = in + 27;
  int n = 0;
  for (int i = 0; i < tf::kVocab; i++) {
    if (map[i >> 3] & (1u << (i & 7))) {
      uint16_t h;
      std::memcpy(&h, v + 2 * n, 2);
      p[i] = tf::half_to_float(h);
      n++;
    } else {
      p[i] = 0.0f;
    }
  }
}
}  // namespace

Cache* Cache::FromEnv(tf::Engine* eng, const tf::Container& c) {
  const char* spool = std::getenv("REFORGE_TF_SPOOL");
  const char* dir = std::getenv("REFORGE_TF_CACHE");
  if (!(spool && *spool) && !(dir && *dir)) return nullptr;
  if (tf::kFwBlocks != 4 || tf::kFwTopK != 32) {  // w261: the replica and the record layout are 4 x 32
    std::fprintf(stderr, "rowcache: the fast-weight head replica supports 4 blocks x 32 codes only\n");
    std::exit(3);
  }
  Cache* k = new Cache;
  k->eng_ = eng;
  k->D_ = eng->hidden_size();
  k->L_ = Layout(k->D_);
  k->salt_ = Salt(c);
  k->chain_ = k->salt_;
  // tier B depends on the fast-weight head's arithmetic: its version is part of the global chain
  // (2 = w049's step factor and leak), so rows cached by an older head never hit
  k->gchain_ = Mix(Mix(k->salt_, 0x676c6f62616cull), kFwHeadVersion);
  k->hidden_.assign(size_t(k->D_ < 192 ? 192 : k->D_), 0.0f);
  k->key_.assign(k->hidden_.size(), 0.0f);
#if SEMCACHE_CATKEY
  k->layer_key_.assign(k->D_ < 192 ? k->D_ : 192, 0.0f);
#endif
  if (!k->fw_.Init(c)) {
    std::fprintf(stderr, "rowcache: no geometry\n");
    std::exit(3);
  }
  k->fw_out_ = k->fw_.probs();
  if (!(spool && *spool) && !SelfTest(c)) {
    std::fprintf(stderr, "rowcache: the fast-weight head replica differs from the engine (src/tf changed?):"
                         " update src/tfdriver/rowcache.cpp before using the cache\n");
    std::exit(3);
  }
  if (spool && *spool) {
    k->mode_ = 2;
    // append: one run may build several drivers (integ codes inputs <= 4 KB twice, in both
    // driver forms); remove the spool before a new spool pass
    k->spool_ = std::fopen(spool, "ab");
    if (!k->spool_) {
      std::fprintf(stderr, "rowcache: cannot write spool %s\n", spool);
      std::exit(3);
    }
    return k;
  }
  k->mode_ = 1;
  k->dir_ = dir;
  mkdir(dir, 0755);
  const char* v = std::getenv("REFORGE_TF_CACHE_VERIFY");
  k->verify_ = v && *v == '1';
  const char* fwc = std::getenv("REFORGE_TF_CACHE_FW");
  k->use_fw_cache_ = !(fwc && *fwc == '0');
  k->LoadIndex(k->dir_);
  if (!k->writer_.Open(k->dir_, "seg") || !k->fw_writer_.Open(k->dir_, "fw")) {
    std::fprintf(stderr, "rowcache: cannot write into %s\n", dir);
    std::exit(3);
  }
  eng->set_trace(&k->trace_);
  eng->begin_article(0);
  k->eng_rows_ = 0;
  return k;
}

bool Cache::LoadIndex(const std::string& dir) {
  DIR* d = opendir(dir.c_str());
  if (!d) return false;
  size_t files = 0, recs = 0, lean = 0;
  while (struct dirent* e = readdir(d)) {
    const std::string n = e->d_name;
    const bool seg = n.compare(0, 4, "seg-") == 0, fw = n.compare(0, 3, "fw-") == 0;
    if (n.size() < 8 || (!seg && !fw) || n.compare(n.size() - 4, 4, ".dat") != 0) continue;
    const std::string path = dir + "/" + n;
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) continue;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size == 0) {
      close(fd);
      continue;
    }
    void* p = mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) continue;
    maps_.push_back({p, size_t(st.st_size)});
    ++files;
    const uint8_t* b = static_cast<const uint8_t*>(p);
    size_t off = 0;
    const size_t end = size_t(st.st_size);
    while (off + 24 <= end) {
      uint32_t head[4];
      uint64_t salt;
      std::memcpy(head, b + off, 16);
      std::memcpy(&salt, b + off + 16, 8);
      if (head[0] == kRecMagic) {
        const size_t nread = head[1], rb = head[3];
        const size_t need = 24 + 8 * nread + rb * nread;
        if (off + need > end) break;  // a truncated record (an interrupted writer)
        const bool is_lean = rb == L_.lean_bytes;
        if (salt == salt_ && int(head[2]) == D_ && (rb == L_.bytes || is_lean)) {
          const uint8_t* hs = b + off + 24;
          const uint8_t* rows = hs + 8 * nread;
          for (size_t i = 0; i < nread; i++) {
            uint64_t h;
            std::memcpy(&h, hs + 8 * i, 8);
            index_.emplace(h, reinterpret_cast<uintptr_t>(rows + rb * i) | (is_lean ? 1u : 0u));
          }
          ++recs;
          lean += is_lean;
        }
        off += need;
      } else if (head[0] == kFwMagic) {
        // u32 magic, u32 n, u64 salt, u64 payload bytes, entries {u64 G, map[26], count, fp16[]}
        uint64_t pay;
        if (off + 32 > end) break;
        std::memcpy(&pay, b + off + 24, 8);
        if (off + 32 + pay > end) break;
        if (salt == salt_) {
          const uint8_t* q = b + off + 32;
          for (uint32_t i = 0; i < head[1]; i++) {
            uint64_t g;
            std::memcpy(&g, q, 8);
            fw_index_.emplace(g, q + 8);
            q += 8 + 27 + 2 * size_t(q[8 + 26]);
          }
        }
        off += 32 + pay;
      } else if (head[0] == kCkptMagic) {
        // u32 magic, u32 state bytes, u64 salt, u64 G, state
        const size_t sb = head[1];
        if (off + 32 + sb > end) break;
        uint64_t g;
        std::memcpy(&g, b + off + 24, 8);
        if (salt == salt_ && sb == fw_.StateBytes()) ckpt_index_.emplace(g, b + off + 32);
        off += 32 + sb;
      } else {
        break;
      }
    }
  }
  closedir(d);
  std::fprintf(stderr,
               "rowcache: %zu files, %zu documents (%zu lean), %zu rows, %zu fast-weight rows, %zu "
               "checkpoints indexed\n",
               files, recs, lean, index_.size(), fw_index_.size(), ckpt_index_.size());
  return true;
}

void Cache::CatchUp() {
  if (eng_rows_ < 0) {
    eng_->begin_article(0);
    eng_rows_ = 0;
  }
  // every logged row but the last (the one about to be computed) as unread rows
  const int64_t n = int64_t(log_.size()) - 1;
  float pr[tf::kVocab];
  for (int64_t i = eng_rows_; i < n; i++) {
    const RowIn& r = log_[size_t(i)];
    for (int k = 0; k < tf::kVocab; k++) pr[k] = tf::half_to_float(r.prior[k]);
    tf::SideChannel sc;
    sc.prev1 = r.prev1;
    sc.prev2 = r.prev2;
    sc.match_byte = r.match_byte;
    sc.match_class = r.match_class;
    float dummy[tf::kVocab];
    eng_->step(r.token, pr, sc, dummy, false);
    if (r.read) ++catchup_rows_;
  }
  eng_rows_ = n;
}

// A fast-weight event while fw_ is frozen: remembered for a later replay.
void Cache::Event(const Ev& e, const uint16_t* prior16) {
  Ev x = e;
  if (x.y == -2) {
    x.prior = uint32_t(ring_prior_.size() / tf::kVocab);
    ring_prior_.insert(ring_prior_.end(), prior16, prior16 + tf::kVocab);
  }
  ring_.push_back(x);
}

void Cache::Resync() {
  if (fw_sync_) return;
  ++resyncs_;
  if (fw_base_) fw_.LoadState(fw_base_);
  float pr[tf::kVocab];
  for (const Ev& e : ring_) {
    if (e.y == -2) {
      if (!e.row) {
        std::fprintf(stderr,
                     "rowcache: a lean cache (fin and selection compacted away) cannot rebuild the "
                     "fast-weight state: this run's engine inputs differ from the cached run's; use a full "
                     "cache (tfcache_fill without -compact)\n");
        std::exit(3);
      }
      const uint16_t* p16 = &ring_prior_[size_t(e.prior) * tf::kVocab];
      for (int k = 0; k < tf::kVocab; k++) pr[k] = tf::half_to_float(p16[k]);
      fw_.Read(reinterpret_cast<const float*>(e.row + L_.fin), pr, e.row + L_.nsel,
               reinterpret_cast<const uint16_t*>(e.row + L_.sel), e.row + L_.code);
      ++replayed_;
    } else if (e.y >= 0) {
      fw_.Update(e.y);
    } else {
      fw_.Unread();
    }
  }
  ring_.clear();
  ring_prior_.clear();
  fw_base_ = nullptr;
  fw_sync_ = true;
}

void Cache::Step(int token, const float* prior, const tf::SideChannel& sc, float* probs, bool read) {
  const double t0 = Clock();
  struct Acc {
    double* a;
    double t;
    ~Acc() { *a += Clock() - t; }
  } acc{&t_step_, t0};
  RowIn r;
  MakeRowIn(token, prior, sc, read, &r);
  chain_ = Chain(chain_, r);
  log_.push_back(r);
  if (mode_ == 2) return;  // spool: inputs only
  if (!read) {
    ++unread_;
    gchain_ = Mix(gchain_, kEvUnread);
    if (fw_sync_) fw_.Unread();
    else Event({nullptr, -1, 0}, nullptr);
    if (lockstep_) {  // keep the engine exactly in step (its fast-weight flags included)
      float dummy[tf::kVocab];
      eng_->step(token, prior, sc, dummy, false);
      eng_rows_ = int64_t(log_.size());
    }
    return;
  }
  const uint64_t g = Mix(gchain_, chain_);
  gchain_ = g;
  ++reads_since_ckpt_;
  auto fit = use_fw_cache_ && !verify_ ? fw_index_.find(g) : fw_index_.end();
  const uint8_t* fwhit = fit == fw_index_.end() ? nullptr : fit->second;
  // tier A
  auto it = index_.find(chain_);
  uintptr_t hv = it == index_.end() ? 0 : it->second;
  const bool lean = hv & 1;
  const uint8_t* hit = reinterpret_cast<const uint8_t*>(hv & ~uintptr_t(1));
  // a lean row has no fast-weight inputs: usable only with a fast-weight hit
  if (lean && !fwhit) hit = nullptr;
  const uint8_t* row;  // probs and key (and, unless lean, fin and the selection)
  const uint8_t* full = nullptr;
  if (hit && !verify_) {
    ++hits_;
    lockstep_ = false;
    row = hit;
    full = lean ? nullptr : hit;
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(row + L_.probs);
    for (int i = 0; i < tf::kVocab; i++) probs[i] = tf::half_to_float(p16[i]);
    if (full) rmsnorm(reinterpret_cast<const float*>(row + L_.fin), D_, kEps, hidden_.data());
    // (lean: LastHidden is not available; valid only with BITLSTM off, see the usage note)
    std::memcpy(key_.data(), row + L_.key, 4 * size_t(D_));
#if SEMCACHE_CATKEY
    std::memcpy(layer_key_.data(), row + L_.layer, L_.lean_bytes - L_.layer);
#endif
    hashes_.push_back(chain_);
    if (full) rows_.insert(rows_.end(), row, row + L_.bytes);
  } else {
    ++misses_;
    CatchUp();
    eng_->step(token, prior, sc, probs, true);
    eng_rows_ = int64_t(log_.size());
    tmp_.assign(L_.bytes, 0);
    CaptureRow(*eng_, trace_, probs, L_, fw_.fwl0(), fw_.M(), tmp_.data());
    std::memcpy(hidden_.data(), eng_->last_hidden(), 4 * size_t(D_));
    std::memcpy(key_.data(), eng_->last_key(), 4 * size_t(D_));
#if SEMCACHE_CATKEY
    std::memcpy(layer_key_.data(), eng_->layer_key(), L_.lean_bytes - L_.layer);
#endif
    if (hit && !lean && std::memcmp(hit, tmp_.data(), L_.bytes) != 0) {
      std::fprintf(stderr, "rowcache: VERIFY FAILED: the cached row differs from the engine's\n");
      std::exit(3);
    }
    if (!hit) any_miss_ = true;
    hashes_.push_back(chain_);
    rows_.insert(rows_.end(), tmp_.begin(), tmp_.end());
    row = tmp_.data();
    full = nullptr;  // tmp_ is not persistent: compute the fast weights now
    fwhit = nullptr;
  }
  // tier B
  if (fwhit && full) {
    // the cached fast-weight row; fw_ stays frozen until a replay is needed
    ++fw_hits_;
    DecodeFw(fwhit, fw_dec_);
    fw_out_ = fw_dec_;
    if (fw_sync_) {
      fw_sync_ = false;
      fw_base_ = nullptr;
    }
    Event({full, -2, 0}, r.prior);
    return;
  }
  if (fwhit && !full) {  // lean hit: no replay possible later
    ++fw_hits_;
    DecodeFw(fwhit, fw_dec_);
    fw_out_ = fw_dec_;
    if (fw_sync_) {
      fw_sync_ = false;
      fw_base_ = nullptr;
    }
    Event({nullptr, -2, 0}, r.prior);
    return;
  }
  ++fw_misses_;
  Resync();
  const double t1 = Clock();
  const uint8_t* fr = full ? full : tmp_.data();
  fw_.Read(reinterpret_cast<const float*>(fr + L_.fin), prior, fr + L_.nsel,
           reinterpret_cast<const uint16_t*>(fr + L_.sel), fr + L_.code);
  t_fw_ += Clock() - t1;
  fw_out_ = fw_.probs();
  if (lockstep_ && std::memcmp(fw_.probs(), eng_->fw_probs(), sizeof(float) * tf::kVocab) != 0) {
    std::fprintf(stderr, "rowcache: the fast-weight head replica differs from the engine (src/tf changed?)\n");
    std::exit(3);
  }
  // remember the row for tier B (verify: compare with the stored one)
  uint8_t enc[27 + 2 * tf::kVocab];
  const size_t en = EncodeFw(fw_.probs(), enc);
  auto vit = fw_index_.find(g);
  if (vit != fw_index_.end()) {
    if (verify_ && std::memcmp(vit->second, enc, en) != 0) {
      std::fprintf(stderr, "rowcache: VERIFY FAILED: the cached fast-weight row differs\n");
      std::exit(3);
    }
    return;  // already stored
  }
  fwbuf_.insert(fwbuf_.end(), reinterpret_cast<const uint8_t*>(&g), reinterpret_cast<const uint8_t*>(&g) + 8);
  fwbuf_.insert(fwbuf_.end(), enc, enc + en);
  ++fwbuf_n_;
}

void Cache::FwUpdate(int y) {
  if (mode_ == 2) return;
  const double t0 = Clock();
  gchain_ = Mix(gchain_, kEvUpdate | uint64_t(uint32_t(y)));
  if (fw_sync_) {
    fw_.Update(y);
    t_fw_ += Clock() - t0;
    if (lockstep_) eng_->fw_update(y);
  } else {
    Event({nullptr, y, 0}, nullptr);
  }
  t_step_ += Clock() - t0;
}

void Cache::MaybeCheckpoint() {
  auto it = ckpt_index_.find(gchain_);
  if (it != ckpt_index_.end()) {
    // the fast-weight state here is known: a replay can start from it
    if (!fw_sync_) {
      fw_base_ = it->second;
      ring_.clear();
      ring_prior_.clear();
    }
    reads_since_ckpt_ = 0;
    return;
  }
  if (fw_sync_ && reads_since_ckpt_ >= kCkptEvery) {
    // u32 magic, u32 state bytes, u64 0, u64 salt, u64 G, state (the 24-byte prefix of every
    // record: magic, count, 8 bytes, salt)
    std::vector<uint8_t> st(32 + fw_.StateBytes(), 0);
    const uint32_t head[2] = {kCkptMagic, uint32_t(fw_.StateBytes())};
    std::memcpy(st.data(), head, 8);
    std::memcpy(st.data() + 16, &salt_, 8);
    std::memcpy(st.data() + 24, &gchain_, 8);
    fw_.SaveState(st.data() + 32);
    fw_writer_.WriteRaw(st.data(), st.size());
    ++ckpts_written_;
    reads_since_ckpt_ = 0;
  }
  // bound the replay ring when no checkpoint comes along
  if (!fw_sync_ && ring_prior_.size() / tf::kVocab > 2 * kCkptEvery) Resync();
}

void Cache::FinishDoc() {
  if (mode_ == 2) {
    if (!log_.empty()) {
      const uint32_t head[2] = {kSpoolMagic, uint32_t(log_.size())};
      std::fwrite(head, sizeof head, 1, spool_);
      std::fwrite(log_.data(), sizeof(RowIn), log_.size(), spool_);
    }
  } else {
    if (any_miss_ && !hashes_.empty() && rows_.size() == hashes_.size() * L_.bytes) {
      writer_.Write(salt_, D_, L_.bytes, hashes_, rows_);
      ++stored_docs_;
    }
    if (fwbuf_n_) {
      uint8_t head[32];
      const uint32_t h2[2] = {kFwMagic, fwbuf_n_};
      const uint64_t pay = fwbuf_.size();
      std::memset(head, 0, sizeof head);
      std::memcpy(head, h2, 8);
      std::memcpy(head + 16, &salt_, 8);
      std::memcpy(head + 24, &pay, 8);
      fw_writer_.WriteRaw(head, 32);
      fw_writer_.WriteRaw(fwbuf_.data(), fwbuf_.size());
      fwbuf_.clear();
      fwbuf_n_ = 0;
    }
  }
  if (!log_.empty()) ++docs_;
}

void Cache::BeginDoc() {
  FinishDoc();
  chain_ = salt_;
  log_.clear();
  hashes_.clear();
  rows_.clear();
  any_miss_ = false;
  if (mode_ == 1) {
    gchain_ = Mix(gchain_, kEvDoc);
    if (fw_sync_) fw_.Unread();
    else Event({nullptr, -1, 0}, nullptr);
    MaybeCheckpoint();
    // the engine always starts the document now (cheap), so its fast-weight flags match ours
    eng_->begin_article(0);
    eng_rows_ = 0;
  }
}

Cache::~Cache() {
  FinishDoc();
  if (spool_) std::fclose(spool_);
  writer_.Close();
  fw_writer_.Close();
  if (mode_ == 1) {
    std::fprintf(stderr,
                 "rowcache: %llu docs, read rows %llu hits %llu misses, %llu unread rows, %llu catch-up "
                 "read rows, %llu docs stored (%llu bytes)\n",
                 (unsigned long long)docs_, (unsigned long long)hits_, (unsigned long long)misses_,
                 (unsigned long long)unread_, (unsigned long long)catchup_rows_,
                 (unsigned long long)stored_docs_, (unsigned long long)writer_.bytes());
    std::fprintf(stderr,
                 "rowcache: fast weights %llu cached %llu computed, %llu replays (%llu rows), %llu checkpoints "
                 "written, tier B %llu bytes; time in the cache %.2f s, fast-weight head %.2f s\n",
                 (unsigned long long)fw_hits_, (unsigned long long)fw_misses_, (unsigned long long)resyncs_,
                 (unsigned long long)replayed_, (unsigned long long)ckpts_written_,
                 (unsigned long long)fw_writer_.bytes(), t_step_, t_fw_);
  } else {
    std::fprintf(stderr, "rowcache: spooled %llu docs\n", (unsigned long long)docs_);
  }
  for (auto& m : maps_) munmap(m.first, m.second);
}

}  // namespace rowcache
}  // namespace tfdriver
#endif  // TFDRIVER_ROWCACHE
