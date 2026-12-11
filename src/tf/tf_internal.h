// tf_internal.h -- internal declarations shared by the src/tf translation units.
#pragma once
#include <cstddef>
#include <cstdint>

#include "tf.h"
#include "tf_simd.h"

// w356: high-precision activations on prior_emb (exact f32) and mlp.down (per-row dynamic u8 0..255).
// Set -DW356_HP_ACT=0 for byte-identical stock behavior.
#ifndef W356_HP_ACT
#define W356_HP_ACT 1
#endif

// Setup-only code (container decoding, validation, engine construction) is optimised for size:
// gcc compiles cold functions like -Os and moves them out of the hot text; clang also applies
// minsize (-Oz) inside -O3 translation units.
#if defined(__clang__)
#define TF_COLD __attribute__((cold, minsize))
#elif defined(__GNUC__)
#define TF_COLD __attribute__((cold))
#else
#define TF_COLD
#endif

namespace tf {

bool decode_packed(const uint8_t* p, size_t n, Container* out, std::string* err);

namespace kern {

// ---- Dense quantised matrix (row-major, 4-bit).  rows % 4 == 0, cols % 64 == 0.
// Arena: groups of 4 output rows; per group and per 64-column block, 4 rows x 32 bytes; byte j
// of a row holds (w[c0+j]+8) in its low nibble and (w[c0+32+j]+8) in its high nibble.
// The kernels return the exact signed integer dot of each weight row with an int8 vector.
struct Dense {
  const uint8_t* w = nullptr;
  int rows = 0, cols = 0;
};
size_t dense_bytes(int rows, int cols);
void dense_pack(const int8_t* q, int rows, int cols, uint8_t* dst);
// out[r] = sum_c q[r][c] * a[c]   (exact)
void dense_dots(const Dense& m, const int8_t* a, int32_t* out);
// The same for B activation vectors, one pass over the weights (groups outer, rows inner).
void dense_dots_multi(const Dense& m, const int8_t* const* a, int B, int32_t* const* out);

// ---- Column-major 4-bit matrix for sparse non-negative inputs (0..127); rows % 32 == 0.
// Column c: rows/2 bytes; chunk j (rows 32j..32j+31) at bytes 16j.., (w[32j+b]+8) low nibble,
// (w[32j+16+b]+8) high nibble.
struct Cols {
  const uint8_t* w = nullptr;
  int rows = 0, cols = 0;
};
size_t cols_bytes(int rows, int cols);  // arch layout (AVX2: int8 columns; else 4-bit as above)
void cols_pack(const int8_t* q, int rows, int cols, uint8_t* dst);  // q row-major [rows][cols]
// out[r] = sum over listed columns c of q[r][c] * a[c]   (exact)
void cols_dots(const Cols& m, const uint8_t* a, const uint16_t* list, int n, int32_t* out);

// Validation helpers: every byte in -7..7; every float finite.
bool all_in_pm7(const int8_t* q, size_t n);
bool all_finite(const float* f, size_t n);

// Ascending list of the indices of the non-zero bytes of v (n % 32 == 0); returns the count.
int nonzero_list(const uint8_t* v, int n, uint16_t* out);

// ---- Key/value ring of one window layer (W slots x 64 dims, int8, arch layout; W % 16 == 0).
inline size_t ring_bytes(int W) { return (size_t)W * 64; }
void ring_store(int8_t* K, int8_t* V, int W, int slot, const int8_t* k64, const int8_t* v64);
// scores[h*npad + s] = dot(q[h*64..], key[s]) for s < npad (npad % 16 == 0), h < nh (1..4).
// If max_out != nullptr, max_out[h] = max_{0 <= s < n_valid} scores[h*npad + s].
void ring_scores(const int8_t* K, int npad, const int8_t* q, int nh, int32_t* scores,
                 int n_valid = -1, int32_t* max_out = nullptr);
// out[h*64+d] = sum_s w[h*npad+s] * v[s][d]  (w 13-bit, zero beyond the valid slots; exact
// for npad <= 2048)
void ring_values(const int8_t* V, int W, int npad, const uint16_t* w, int nh, int32_t* out, void* scratch);
inline size_t ring_scratch_bytes(int W) { return (size_t)W * 4 * 4 + 4096; }

}  // namespace kern
}  // namespace tf
