// census_numcoder_enc.cpp - COMPRESSOR-ONLY part of the number coder: the token-body
// encoder (candidates in order of preference, each verified by the shared decoder).
#include "census_internal.h"
#include "census_numcoder_impl.h"

namespace census {
namespace detail {

std::string encode_body(const NumEst& e, const std::string& str, double v,
                                           const Fmt& fm) {
  std::string cand[5], t;
  int n = 0;
  double q = e.kind == K_RULE && e.fixed > 0 ? e.fixed : step_of(fm);
  if (e.kind == K_RULE) {
    double p = rule_pred(e, fm);
    if (fin(p)) {
      double rr = rint_even((v - rint_even(p / q) * q) / q);
      if (fin(rr) && std::fabs(rr) < 1e12) cand[n++] = rr != 0 ? i2s((long long)rr) : std::string();
    }
  } else if (e.kind == K_INC) {
    if (fm.dec == 0 && v >= 0 && v <= 1e12 && fin(e.est)) {
      if (!e.bracket || v >= 200000) cand[n++] = i2s((long long)(v - rint_even(e.est)));
      else {
        double b = std::floor(v / 2500), off = v - 2500 * b;
        double eb = std::floor(std::max(e.est, 0.0) / 2500);
        cand[n] = i2s((long long)(b - eb));
        cand[n] += '/';
        cand[n++] += i2s((long long)offset_rank((int)off, false));
      }
    }
  } else {
    if (fin(e.special)) cand[n++] = "*";
    if (est_coarse(e, q) && fin(e.est)) {
      double ec = est_count(e);
      double base_c = e.g == G_P ? rint_even(v * e.N / 100) : e.g == G_R ? rint_even(v * e.N)
                                                                         : rint_even(e.N * v / (100 + v));
      if (fin(ec) && fin(base_c))
        for (double d : {0.0, -1.0, 1.0}) {
          double cc = base_c + d, gv = grid_value(e, cc);
          if (!fin(gv) || std::fabs(gv - v) > q / 2 + 1e-9) continue;
          cand[n++] = "g" + i2s((long long)(cc - rint_even(ec)));
        }
    }
    if (fin(e.est)) {
      double rr = rint_even((v - rint_even(e.est / q) * q) / q);
      if (fin(rr) && std::fabs(rr) < 1e12) cand[n++] = i2s((long long)rr);
    }
  }
  for (int i = 0; i < n; ++i)
    if (decode_body(e, cand[i], fm, t) && t == str) return cand[i];
  return "#" + str;
}

}  // namespace detail
}  // namespace census
