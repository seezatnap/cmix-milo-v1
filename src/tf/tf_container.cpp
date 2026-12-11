// tf_container.cpp -- tensor container: canonical inventory, raw format, validation,
// deterministic random model, number-format helpers.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "tf.h"
#include "tf_internal.h"

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

namespace tf {

[[noreturn]] TF_COLD void fatal(int code, const char* what) {
  std::fprintf(stderr, "E%d tf: %s\n", code, what);
  std::fflush(stderr);
  std::exit(1);
}

TF_COLD size_t dtype_size(DType t) {
  switch (t) {
    case DType::I8: return 1;
    case DType::BF16: return 2;
    case DType::F32: return 4;
    case DType::I32: return 4;
  }
  return 0;
}

TF_COLD size_t Tensor::numel() const {
  size_t n = 1;
  for (uint32_t d : shape) n *= d;
  return n;
}

TF_COLD const Tensor* Container::find(const char* name) const {
  for (const Tensor& t : tensors)
    if (std::strcmp(t.name.c_str(), name) == 0) return &t;
  return nullptr;
}
TF_COLD const Tensor* Container::find(const std::string& name) const {
  for (const Tensor& t : tensors)
    if (t.name == name) return &t;
  return nullptr;
}
TF_COLD Tensor* Container::find(const std::string& name) {
  for (Tensor& t : tensors)
    if (t.name == name) return &t;
  return nullptr;
}
TF_COLD Tensor& Container::add(const std::string& name, DType t, std::vector<uint32_t> shape) {
  tensors.emplace_back();
  Tensor& x = tensors.back();
  x.name = name;
  x.dtype = t;
  x.shape = std::move(shape);
  x.data.assign(x.numel() * dtype_size(t), 0);
  return x;
}

TF_COLD uint64_t fnv1a64(const uint8_t* p, size_t n) {
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < n; i++) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

float bf16_to_float(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
uint16_t float_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x40);  // NaN
  uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(r >> 16);
}
float half_to_float(uint16_t h) {
  uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
  uint32_t u;
  if (e == 0) {
    if (m == 0) {
      u = s;
    } else {  // subnormal: normalise
      int k = 0;
      while (!(m & 1024)) { m <<= 1; k++; }
      m &= 1023;
      u = s | ((uint32_t)(113 - k) << 23) | (m << 13);
    }
  } else if (e == 31) {
    u = s | 0x7F800000u | (m << 13);
  } else {
    u = s | ((e + 112) << 23) | (m << 13);
  }
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
uint16_t float_to_half(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  uint32_t s = (u >> 16) & 0x8000u;
  uint32_t a = u & 0x7FFFFFFFu;
  if (a >= 0x7F800000u) return (uint16_t)(s | 0x7C00u | (a > 0x7F800000u ? 0x200u : 0));
  if (a >= 0x477FF000u) return (uint16_t)(s | 0x7C00u);  // rounds to >= 65520 -> inf
  if (a < 0x38800000u) {  // below 2^-14: subnormal half
    if (a < 0x33000000u) return (uint16_t)s;  // < 2^-25 -> 0 (2^-25 exactly ties to even 0)
    uint32_t m = (a & 0x7FFFFFu) | 0x800000u;
    int shift = 126 - (int)(a >> 23);  // 14..24
    uint32_t q = m >> shift, rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (q & 1))) q++;
    return (uint16_t)(s | q);
  }
  uint32_t r = a + 0xFFFu + ((a >> 13) & 1u);
  return (uint16_t)(s | ((r - 0x38000000u) >> 13));
}

// ------------------------------------------------------------------ geometry / inventory
TF_COLD Geometry Geometry::shipped() {
  Geometry g;
  g.kda.assign(16, 1);
  for (int l = 3; l < 16; l += 4) g.kda[l] = 0;
  return g;
}
TF_COLD int Geometry::windows() const {
  int n = 0;
  for (int k : kda) n += k == 0;
  return n;
}

TF_COLD bool Container::geometry(Geometry* g, std::string* err) const {
  const Tensor* ci = find("config.ints");
  const Tensor* ck = find("config.kimi");
  if (!ci || ci->dtype != DType::I32 || ci->numel() != 11 || ci->data.size() != 44) {
    if (err) *err = "E184";
    return false;
  }
  const int32_t* v = ci->i32();
  g->vocab = v[0], g->width = v[1], g->layers = v[2], g->head_dim = v[3], g->heads = v[4], g->mlp = v[5],
  g->window = v[6], g->kda_head_dim = v[7], g->kda_heads = v[8], g->conv = v[9], g->rope_base = v[10];
  if (!ck || ck->dtype != DType::I32 || (int)ck->numel() != g->layers || ck->data.size() != 4 * ck->numel()) {
    if (err) *err = "E185";
    return false;
  }
  g->kda.assign(ck->i32(), ck->i32() + g->layers);
  for (int& k : g->kda) k = k != 0;
  return true;
}

namespace {
// Table-driven inventory (compact code).  Dimension codes resolved by dim():
enum : uint8_t { X_ = 0, D_, KH_, QH_, M_, NK_, NQ_, HD_, HD2_, C4_, C1_, C2_, C16_, C32_, C64_, V_, E_, LT_, MT_, R_, C11_ };
// kinds: 's' quantised site without act scale, 'S' with, 'f' f32, 'b' bf16, 'i' int32
struct Op {
  char kind;
  const char* name;
  uint8_t d0, d1;
};
const Op kHead[] = {{'s', "embedding", E_, D_},           {'s', "embedding.last_table", LT_, C16_},
                    {'S', "embedding.last_projection", D_, C32_}, {'s', "embedding.match_table", MT_, C16_},
                    {'S', "embedding.match_projection", D_, C32_}};
const Op kKda[] = {{'f', "attention.log_baseline_decay_rate", NK_, X_},
                   {'f', "attention.dt_bias", KH_, X_},
                   {'S', "attention.query_projection", KH_, D_},
                   {'f', "attention.query_convolution.weight", KH_, C4_},
                   {'S', "attention.key_projection", KH_, D_},
                   {'f', "attention.key_convolution.weight", KH_, C4_},
                   {'S', "attention.value_projection", KH_, D_},
                   {'f', "attention.value_convolution.weight", KH_, C4_},
                   {'S', "attention.forget_gate_projection.up", C64_, D_},
                   {'S', "attention.forget_gate_projection.down", KH_, C64_},
                   {'f', "attention.beta_projection.weight", NK_, D_},
                   {'S', "attention.output_gate_projection.up", C64_, D_},
                   {'S', "attention.output_gate_projection.down", KH_, C64_},
                   {'f', "attention.output_fused_norm_gate.weight", HD_, X_},
                   {'S', "attention.output_projection", D_, KH_}};
const Op kWin[] = {{'S', "attention.query_projection", QH_, D_},
                   {'S', "attention.key_projection", HD_, D_},
                   {'S', "attention.value_projection", HD_, D_},
                   {'b', "attention.quantize_queries.scale", NQ_, X_},
                   {'b', "attention.quantize_keys.scale", C1_, X_},
                   {'b', "attention.quantize_values.scale", C1_, X_},
                   {'S', "attention.output_projection", D_, QH_},
                   {'f', "attention.value_embedding_coefficients.value", C2_, X_}};
const Op kMlp[] = {{'S', "mlp.up", M_, D_}, {'S', "mlp.down", D_, M_}, {'f', "q_mix.w", D_, X_}, {'f', "q_mlp.w", D_, X_}};
const Op kTail[] = {{'S', "unembedding", V_, D_},     {'f', "logit_mixing_head.weight", C1_, D_},
                    {'f', "rope.inv_freq", HD2_, X_}, {'f', "rope.sin", R_, HD2_},
                    {'f', "rope.cos", R_, HD2_},      {'i', "config.ints", C11_, X_}};

struct Inv {
  const Geometry& g;
  std::vector<TensorSpec>& v;
  TF_COLD uint32_t dim(uint8_t c) const {
    switch (c) {
      case D_: return g.width;
      case KH_: return g.kda_heads * g.kda_head_dim;
      case QH_: return g.heads * g.head_dim;
      case M_: return g.mlp;
      case NK_: return g.kda_heads;
      case NQ_: return g.heads;
      case HD_: return g.head_dim;
      case HD2_: return g.head_dim / 2;
      case C4_: return (uint32_t)g.conv;
      case C1_: return 1;
      case C2_: return 2;
      case C16_: return 16;
      case C32_: return 32;
      case C64_: return 64;
      case V_: return kVocab;
      case E_: return kEmbRows;
      case LT_: return 2 * (kNoPred + 1);
      case MT_: return kNoMatch + 1 + kMatchClasses;
      case R_: return 131072;
      case C11_: return 11;
      default: return 0;
    }
  }
  size_t k = 0;  // next slot (the vector is sized in advance: no growth code)
  TF_COLD void add(std::string n, DType t, uint32_t a, uint32_t b) {
    if (k >= v.size()) return;
    TensorSpec& s = v[k++];
    s.name = std::move(n);
    s.dtype = t;
    s.shape.assign(b ? 2 : 1, a);
    if (b) s.shape[1] = b;
  }
  TF_COLD void op(const std::string& prefix, const Op& o) {
    std::string n = prefix + o.name;
    uint32_t a = dim(o.d0), b = o.d1 ? dim(o.d1) : 0;
    if (o.kind == 's' || o.kind == 'S') {
      add(n + ".weight.q", DType::I8, a, b);
      add(n + ".weight.scale", DType::BF16, a, 0);
      if (o.kind == 'S') add(n + ".quantize_activation.scale", DType::BF16, 1, 0);
    } else {
      add(n, o.kind == 'f' ? DType::F32 : o.kind == 'b' ? DType::BF16 : DType::I32, a, b);
    }
  }
  template <size_t N>
  void ops(const std::string& prefix, const Op (&t)[N]) {
    for (const Op& o : t) op(prefix, o);
  }
};
}  // namespace

// File order and names of the shipped container (VERIFIED against it).
TF_COLD std::vector<TensorSpec> canonical_inventory(const Geometry& g) {
  // upper bound on the count (3 names per quantised site), trimmed at the end
  size_t n = 64 + 8 * (size_t)g.windows();
  n += (size_t)g.layers * 3 * (sizeof kKda / sizeof kKda[0] + sizeof kMlp / sizeof kMlp[0]);
  std::vector<TensorSpec> v(n);
  Inv iv{g, v};
  iv.ops("", kHead);
  for (int i = 0; i < g.windows(); i++) iv.op("", {'s', ("value_embeddings." + std::to_string(i) + ".inner").c_str(), V_, HD_});
  iv.op("", {'S', "prior_embedding", D_, V_});
  for (int l = 0; l < g.layers; l++) {
    std::string b = "blocks." + std::to_string(l) + ".";
    if (g.kda[l]) iv.ops(b, kKda);
    else iv.ops(b, kWin);
    iv.ops(b, kMlp);
    if (l == g.layers - 1) iv.op(b, {'f', "q_final.w", D_, X_});
  }
  iv.ops("", kTail);
  iv.add("config.kimi", DType::I32, (uint32_t)g.layers, 0);
  v.erase(v.begin() + (long)iv.k, v.end());
  return v;
}

TF_COLD static bool is_tableless(const std::string& n) { return n == "rope.sin" || n == "rope.cos"; }

TF_COLD bool validate_container(const Container& c, std::string* err) {
  auto fail = [&](const char* m) {
    if (err) *err = m;
    return false;
  };
  Geometry g;
  if (!c.geometry(&g, err)) return false;
  // Supported envelope of this engine (DECISION): vocabulary 208 (the driver alphabet), head
  // widths 64, convolution 4, widths multiples of 64, <= 4 query heads, window a power of two
  // <= 2048 (the 13-bit attention value sums are exact in int32 only up to 2048 rows).
  if (g.vocab != kVocab || g.head_dim != 64 || g.kda_head_dim != 64 || g.conv != 4 || g.width % 64 ||
      g.width < 64 || g.width > 1024 || g.mlp % 64 || g.mlp < 64 || g.mlp > 8192 || g.heads < 1 || g.heads > 4 ||
      g.kda_heads < 1 || g.kda_heads > 16 || g.layers < 1 || g.layers > 64 || g.window < 16 || g.window > 2048 ||
      (g.window & (g.window - 1)))
    return fail("E184");
  std::vector<TensorSpec> inv = canonical_inventory(g);
  for (const TensorSpec& s : inv) {
    const Tensor* t = c.find(s.name);
    if (!t || t->dtype != s.dtype || t->shape != s.shape) return fail("E186");
    if (is_tableless(s.name)) continue;
    if (t->data.size() != t->numel() * dtype_size(t->dtype)) return fail("E186");
    if (s.dtype == DType::I8) {
      if (s.name.compare(0, 7, "blocks.") == 0) {
        if (!kern::all_in_pm7(t->i8(), t->numel())) return fail("E186");
      } else {
        const int8_t* q = t->i8();
        for (size_t i = 0; i < t->numel(); i++)
          if (q[i] < -31 || q[i] > 31) return fail("E186");
      }
    }
    if (s.dtype == DType::BF16) {
      bool act = s.name.find("quantize_") != std::string::npos;
      const uint16_t* b = t->bf16();
      for (size_t i = 0; i < t->numel(); i++) {
        float f = bf16_to_float(b[i]);
        if (!(f == f) || f > 3.0e38f || f < -3.0e38f) return fail("E186");
        if (act && !(f > 0.0f)) return fail("E186");
      }
    }
    if (s.dtype == DType::F32) {
      if (!kern::all_finite(t->f32(), t->numel())) return fail("E186");
    }
  }
  if (c.tensors.size() != inv.size()) return fail("E186");
  return true;
}

// ------------------------------------------------------------------ raw format
namespace {
uint32_t get32(const uint8_t* p) { return p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24); }
}  // namespace

TF_COLD static bool decode_raw(const uint8_t* p, size_t n, Container* out, std::string* err) {
  auto fail = [&](const char* m) {
    if (err) *err = m;
    return false;
  };
  size_t pos = 8;
  if (n < 12) return fail("E207");
  uint32_t cnt = get32(p + pos);
  pos += 4;
  out->tensors.clear();
  for (uint32_t k = 0; k < cnt; k++) {
    if (pos + 4 > n) return fail("E207");
    uint32_t nl = get32(p + pos);
    pos += 4;
    if (nl > 4096 || pos + nl + 5 > n) return fail("E207");
    Tensor t;
    t.name.assign((const char*)p + pos, nl);
    pos += nl;
    uint8_t dt = p[pos++];
    if (dt > 3) return fail("E207");
    t.dtype = (DType)dt;
    uint32_t nd = get32(p + pos);
    pos += 4;
    if (nd > 8 || pos + 4 * nd > n) return fail("E207");
    for (uint32_t i = 0; i < nd; i++) {
      t.shape.push_back(get32(p + pos));
      pos += 4;
    }
    size_t bytes = (t.name == "rope.sin" || t.name == "rope.cos") ? 0 : t.numel() * dtype_size(t.dtype);
    if (bytes > n || pos + bytes > n) return fail("E207");
    t.data.assign(p + pos, p + pos + bytes);
    pos += bytes;
    out->tensors.push_back(std::move(t));
  }
  if (pos != n) return fail("E207");
  return true;
}

// tf_w6.cpp (w242): the learned recompression of an NP2 container, magic "RFTFWV6A"
bool decode_w6(const uint8_t* p, size_t n, Container* out, std::string* err);

TF_COLD bool decode_container(const uint8_t* p, size_t n, Container* out, std::string* err) {
  if (n >= 8 && std::memcmp(p, "RFTFW001", 8) == 0) return decode_raw(p, n, out, err);
  if (n >= 8 && (std::memcmp(p, "RFTFWV6A", 8) == 0 || std::memcmp(p, "RFTFWV6Z", 8) == 0))
    return decode_w6(p, n, out, err);
  // (w242, design b: the program reads the w6 container straight into tensors and carries no NP2
  // reader; tools and tests read NP2 through load_container or decode_packed)
  if (err) *err = "E206";
  return false;
}

TF_COLD bool load_container(const std::string& path, Container* out, std::string* err) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    if (err) *err = "E206";
    return false;
  }
  std::vector<uint8_t> buf;
  uint8_t tmp[1 << 16];
  size_t r;
  while ((r = std::fread(tmp, 1, sizeof tmp, f)) > 0) buf.insert(buf.end(), tmp, tmp + r);
  std::fclose(f);
  if (buf.size() >= 8 && std::memcmp(buf.data(), "FX2TFWP5", 8) == 0) return decode_packed(buf.data(), buf.size(), out, err);
  return decode_container(buf.data(), buf.size(), out, err);
}

}  // namespace tf
