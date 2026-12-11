// census_numcoder_impl.h - internal: the numeric token codec pieces shared by the number coder
// (census_numcoder.cpp, both sides) and its compressor-only encoder (census_numcoder_enc.cpp).
#pragma once
#include <cmath>
#include <limits>
#include <string>

#include "census_detmath.h"

namespace census {
namespace detail {

const double kNeg10[10] = {1, 0.1, 0.01, 0.001, 0.0001, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9};
const double kPos10[10] = {1, 10, 100, 1000, 10000, 1e5, 1e6, 1e7, 1e8, 1e9};
inline bool fin(double x) { return std::isfinite(x); }
const double NaN = std::numeric_limits<double>::quiet_NaN();

// number format of a value string
struct Fmt {
  int dec = -1;
  bool comma = false, pad = false;
  bool operator==(const Fmt& o) const { return dec == o.dec && comma == o.comma && pad == o.pad; }
  bool operator!=(const Fmt& o) const { return !(*this == o); }
};
inline double step_of(const Fmt& f) { return f.pad ? 0.1 : kNeg10[f.dec]; }
inline int qdec_of(const Fmt& f) { return f.pad ? 1 : f.dec; }
inline double round_dec(double x, int d) { return std::floor(x * kPos10[d] + 0.5 + 1e-9) / kPos10[d]; }
inline double rint_even(double x) { return std::nearbyint(x); }
inline std::string i2s(long long v) { return std::to_string(v); }

enum Grid { G_NONE, G_P, G_R, G_M };
// What both sides know before the body of a numeric token is read.
enum NumKind { K_CONT, K_RULE, K_INC };
struct NumEst {
  NumKind kind;
  double est;           // CONT/INC: back-transformed estimate; RULE: the prediction
  double fixed = 0;     // RULE: fixed step (0: the format's step)
  bool rounded = false; // RULE: prediction rounded to the field's decimals
  Grid g = G_NONE;      // CONT: count grid on N
  double N = NaN;
  double special = NaN; // CONT: special value ('*')
  bool bracket = false; // INC: 2,500-dollar bracket form allowed
};
// Rank of an in-bracket income offset (0..2499) in the order of the smallest denominator, and
// its inverse; -1 outside the range.
int offset_rank(int v, bool inverse);
bool est_coarse(const NumEst& e, double q);
double est_count(const NumEst& e);
double grid_value(const NumEst& e, double cnt);
double rule_pred(const NumEst& e, const Fmt& fm);
// The only reconstruction path: body (behind the head) -> value string.
bool decode_body(const NumEst& e, const std::string& body, const Fmt& fm, std::string& out);

// Encoder of a token body; compressor only, installed by write_line (census_lineenc.cpp)
// so that the shared coder holds no reference to compressor-only code.
typedef std::string (*EncodeBodyFn)(const NumEst& e, const std::string& str, double v,
                                    const Fmt& fm);
extern EncodeBodyFn g_encode_body;
std::string encode_body(const NumEst& e, const std::string& str, double v, const Fmt& fm);

}  // namespace detail
}  // namespace census
