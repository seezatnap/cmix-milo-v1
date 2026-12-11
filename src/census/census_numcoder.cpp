// census_numcoder.cpp - number coder of census records (SPEC 5 "The number coder").
//
// One function body (NumCoderImpl::run) serves the compressor (values -> tokens), the decoder
// (tokens -> values) and the automaton's preview (decode a prefix without learning). Exactness
// never depends on the predictions: the compressor re-formats every value it would decode and
// writes the escape `#raw` unless that equals the original string. Predictions only make tokens
// short. All arithmetic is IEEE double with contraction off and own exp/log/cos (detmath), so
// compressor, decoder and the model-side mirror compute the same bits.
#include "census_numcoder.h"
#include "census_detmath.h"
#include "census_internal.h"
#include "census_numcoder_impl.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace census {
namespace detail {

EncodeBodyFn g_encode_body = nullptr;

// w339 (research/z3-complete-grammar-and-meta-ctx.md): which coder writes the token a preview
// stopped in front of, for the census automaton's token grammar (census_automaton.cpp; kept out
// of the headers so that the PGO digest stays). Kind 0 none, 1 numtok, 2 kreis, 3 repeat,
// 4 free; numtok flags: 1 format known, 2 K_RULE, 4 K_INC with bracket ('/'), 8 '*' allowed,
// 16 'g' allowed. W339_N: the income's population base (log2 byte after '/').
int g_w339_kind = 0, g_w339_flags = 0;
double g_w339_n = 0;
// w403: exact residual Cauchy scale & integer domain bounds for census_automaton.cpp
// (kept out of headers so PGO_SOURCE_SHA is unchanged).
double g_w403_sr = 0.0, g_w403_gsr = 0.0;
long long g_w403_lo = 0, g_w403_hi = 0, g_w403_glo = 0, g_w403_ghi = 0;
int g_w403_zflags = 0;

namespace {

constexpr double kK = 2.589988110336;  // km^2 per mi^2


// ------------------------------------------------------------ number formats

CENSUS_COLD bool parse_value(const std::string& s, double& v, Fmt& f) {
  size_t i = 0, n = s.size();
  if (n == 0 || n > 40) return false;
  bool neg = s[0] == '-';
  if (neg) i = 1;
  int intd = 0, first = 0;
  bool commas = false;
  while (i < n && is_digit((uint8_t)s[i])) { ++i; ++intd; }
  if (intd == 0) return false;
  first = intd;
  while (i < n && s[i] == ',') {
    if (i + 3 >= n + 0 && !(i + 3 < n)) return false;
    if (!(i + 3 < n && is_digit((uint8_t)s[i + 1]) && is_digit((uint8_t)s[i + 2]) && is_digit((uint8_t)s[i + 3])))
      return false;
    i += 4;
    intd += 3;
    commas = true;
  }
  int dec = 0;
  if (i < n && s[i] == '.') {
    ++i;
    while (i < n && is_digit((uint8_t)s[i])) { ++i; ++dec; }
    if (dec == 0) return false;
  }
  if (i != n || dec > 9) return false;
  if (commas && first > 3) return false;
  f.dec = dec;
  f.comma = (intd >= 4) != commas;
  f.pad = false;
  std::string t;
  t.reserve(n);
  for (char c : s)
    if (c != ',') t += c;
  v = strtod(t.c_str(), nullptr);
  return fin(v);
}

// loose parse for later use of a value (also for escaped strings)
CENSUS_COLD double value_of(const std::string& s) {
  double v;
  Fmt f;
  if (parse_value(s, v, f)) return v;
  return NaN;
}

CENSUS_COLD std::string format_value(double x, const Fmt& f) {
  if (!fin(x) || std::fabs(x) > 1e15 || f.dec < 0) return std::string();
  char buf[64];
  snprintf(buf, sizeof buf, "%.*f", f.dec, x);
  std::string s = buf;
  if (s[0] == '-') {
    bool zero = true;
    for (size_t i = 1; i < s.size(); ++i)
      if (s[i] >= '1' && s[i] <= '9') zero = false;
    if (zero) s.erase(0, 1);
  }
  size_t b = s[0] == '-' ? 1 : 0;
  size_t e = s.find('.');
  if (e == std::string::npos) e = s.size();
  if (e - b >= 4 && !f.comma) {
    std::string o = s.substr(0, b);
    size_t nd = e - b;
    for (size_t i = 0; i < nd; ++i) {
      o += s[b + i];
      size_t rem = nd - 1 - i;
      if (rem > 0 && rem % 3 == 0) o += ',';
    }
    o += s.substr(e);
    s = o;
  }
  return s;
}

std::string head_str(const Fmt& f) {
  std::string h = "_";
  h += (char)('0' + f.dec);
  if (f.comma) h += 'c';
  if (f.pad) h += 'p';
  return h;
}


bool parse_int(const std::string& s, long long& r) {
  if (s.empty() || s.size() > 17) return false;
  size_t i = s[0] == '-' ? 1 : 0;
  if (i >= s.size()) return false;
  long long v = 0;
  for (; i < s.size(); ++i) {
    if (!is_digit((uint8_t)s[i])) return false;
    v = v * 10 + (s[i] - '0');
  }
  r = s[0] == '-' ? -v : v;
  return true;
}

// ------------------------------------------------------------ transforms
enum Tr { T_LOG1P, T_LOG, T_LOGIT, T_ID, T_HU, T_STICK };
CENSUS_COLD double tr_fwd(Tr t, double x, double aux) {
  switch (t) {
    case T_LOG1P: return dm::log(1 + std::max(x, -0.999999));
    case T_LOG: return dm::log(std::max(x, 1e-9));
    case T_LOGIT: {
      double p = std::min(std::max(x, -0.4999), 100.4999);
      return dm::log((p + 0.5) / (100.5 - p));
    }
    case T_ID: return x;
    case T_HU: return dm::log(std::max(x - aux + 1, 0.5));
    case T_STICK: {
      double r = std::max(aux, 0.05);
      double p = std::min(std::max(100.0 * x / r, -0.4999), 100.4999);
      return dm::log((p + 0.5) / (100.5 - p));
    }
  }
  return NaN;
}
CENSUS_COLD double tr_inv(Tr t, double y, double aux) {
  switch (t) {
    case T_LOG1P: return dm::exp(y) - 1;
    case T_LOG: return dm::exp(y);
    case T_LOGIT: {
      double e = dm::exp(std::min(y, 50.0));
      return (100.5 * e - 0.5) / (1 + e);
    }
    case T_ID: return y;
    case T_HU: return dm::exp(std::min(y, 50.0)) + aux - 1;
    case T_STICK: {
      if (aux <= 0.0) return 0.0;
      double e = dm::exp(std::min(y, 50.0));
      double p = (100.5 * e - 0.5) / (1 + e);
      return std::max(0.0, aux * p / 100.0);
    }
  }
  return NaN;
}
CENSUS_COLD double tr_jac(Tr t, double est, double aux) {
  switch (t) {
    case T_LOG1P: return std::max(est + 1.0, 1.0);
    case T_LOG: return std::max(est, 1e-6);
    case T_LOGIT: {
      double p = std::min(std::max(est, 0.0), 100.0);
      return (p + 0.5) * (100.5 - p) / 101.0;
    }
    case T_ID: return 1.0;
    case T_HU: return std::max(est - aux + 1.0, 0.5);
    case T_STICK: {
      if (aux <= 0.0) return 0.0;
      double p = std::min(std::max(100.0 * est / aux, 0.0), 100.0);
      return (aux / 100.0) * (p + 0.5) * (100.5 - p) / 101.0;
    }
  }
  return 1.0;
}
CENSUS_COLD double L(double x) { return fin(x) ? dm::log(1 + std::max(x, 0.0)) : NaN; }
CENSUS_COLD double Lg(double p) {
  if (!fin(p)) return NaN;
  p = std::min(std::max(p, -0.49), 100.49);
  return dm::log((p + 0.5) / (100.5 - p));
}

// ------------------------------------------------------------ ridge model
constexpr int kD = 24;  // max dimension: 22 features + neighbour mean + constant
struct Ridge {
  int d = 0;
  double A[kD * kD], b[kD], w[kD], fsum[kD];
  long fcnt[kD];
  long n = 0;
  double ysum = 0;
  double mad = 0;
  double soff[52];
  long scnt[52];
  // kind models only: running mean squared errors of the kind's estimate and of the pooled
  // estimate (see NumCoderImpl::estimate), and their count
  double ek, ep;
  long ne;
  void init(int dim) {
    memset(this, 0, sizeof *this);
    d = dim;
    for (int i = 0; i < d; ++i) A[i * d + i] = (i == d - 1) ? 1e-4 : 0.05;
  }
  // x: d-1 inputs (NaN = missing) followed by the constant; fills missing in place
  void fill(double* x, char* present) const {
    for (int i = 0; i < d; ++i) present[i] = 1;
    for (int i = 0; i < d - 1; ++i)
      if (!fin(x[i])) {
        present[i] = 0;
        x[i] = fcnt[i] ? fsum[i] / fcnt[i] : 0.0;
      }
    x[d - 1] = 1.0;
  }
  double base(const double* x) const {
    if (n < 4) return n ? ysum / n : 0.0;
    double s = 0;
    for (int i = 0; i < d; ++i) s += w[i] * x[i];
    return s;
  }
  double offset(int st) const {
    if (st < 0 || st >= 52 || !scnt[st]) return 0;
    return soff[st] * ((double)scnt[st] / (scnt[st] + 8));
  }
  CENSUS_COLD void solve() {
    double M[kD * kD], r[kD], x[kD];
    memcpy(M, A, sizeof(double) * d * d);
    memcpy(r, b, sizeof(double) * d);
    for (int c = 0; c < d; ++c) {
      int p = c;
      for (int i = c + 1; i < d; ++i)
        if (std::fabs(M[i * d + c]) > std::fabs(M[p * d + c])) p = i;
      if (M[p * d + c] == 0) return;
      if (p != c) {
        for (int j = 0; j < d; ++j) std::swap(M[p * d + j], M[c * d + j]);
        std::swap(r[p], r[c]);
      }
      double piv = M[c * d + c];
      for (int i = c + 1; i < d; ++i) {
        double f = M[i * d + c] / piv;
        if (f == 0) continue;
        for (int j = c; j < d; ++j) M[i * d + j] -= f * M[c * d + j];
        r[i] -= f * r[c];
      }
    }
    for (int i = d - 1; i >= 0; --i) {
      double s = r[i];
      for (int j = i + 1; j < d; ++j) s -= M[i * d + j] * x[j];
      x[i] = s / M[i * d + i];
      if (!fin(x[i])) return;
    }
    memcpy(w, x, sizeof(double) * d);
  }
  CENSUS_COLD void learn(const double* x, const char* present, double y, int st, double base_est) {
    if (!fin(y)) return;
    for (int i = 0; i < d; ++i)
      if (!fin(x[i])) return;
    double wt = 1.0, ae = std::fabs(y - base_est);
    if (n >= 2) {
      double c = std::max(mad * 1.5, 0.02);
      double r = ae / c;
      wt = 1.0 / (1.0 + r * r);
    }
    if (n > 0) {
      double ma = 1.0 / (double)(n < 32 ? n : 32);
      mad = n == 1 ? ae : mad + ma * (std::min(ae, 5.0) - mad);
    }
    for (int i = 0; i < d; ++i) {
      double wx = wt * x[i];
      for (int j = 0; j < d; ++j) A[i * d + j] += wx * x[j];
      b[i] += y * wx;
    }
    ++n;
    ysum += y;
    for (int i = 0; i < d - 1; ++i)
      if (present[i]) { fsum[i] += x[i]; ++fcnt[i]; }
    if (n == 4 || n == 6 || n == 8 || n == 10 || n == 12 || n == 16 || n == 20 || n == 24 || (n < 256 && n % 16 == 0) || n % 64 == 0) solve();
    if (st >= 0 && st < 52 && n > 1) {
      double res = y - base_est;
      double cl = std::max(mad * 1.5, 0.1);
      if (res > cl) res = cl;
      else if (res < -cl) res = -cl;
      if (!scnt[st]) soff[st] = res;
      else {
        double a = 1.0 / (double)(scnt[st] < 64 ? scnt[st] + 1 : 64);
        soff[st] += a * (res - soff[st]);
      }
      ++scnt[st];
    }
  }
};

// Feature list of one coding call (at most 22 features): a stack array instead of a
// heap vector per call site.
struct Fv {
  double v[24];
  int n = 0;
  Fv() {}
  CENSUS_COLD Fv(std::initializer_list<double> l) {
    for (double x : l) v[n++] = x;
  }
  void push_back(double x) { v[n++] = x; }
};

enum ModelId {
  M_POP, M_PV, M_LAT, M_LON, M_TOTKM_C, M_WAT, M_DENSMI, M_DENSKM_FB, M_TOTKM_FB, M_HH, M_FAM,
  M_HU, M_HU_FB, M_R0, M_R1, M_R2, M_R3, M_R4, M_R5, M_HISP, M_HH_KID, M_HH_MAR, M_HH_FEM,
  M_HH_NF, M_HH_IND, M_HH_65, M_HHS, M_FS1, M_FS2, M_A0, M_A1, M_A2, M_A3, M_MED1, M_MED2,
  M_M100, M_M18, M_INC_PC, M_INC_HH, M_INC_FAM, M_INC_M, M_INC_F, M_POV, M_POV_FAM, M_POV_U18,
  M_POV_65, M_COUNT
};

// ------------------------------------------------------------ type model (one per kind)
struct TypeModel {
  Ridge m[M_COUNT];
  Fmt fmt[F_COUNT];
  bool has_fmt[F_COUNT] = {false};
  std::vector<double> growth[52];
  U64Map csum_idx;          // county -> index i into csum (3 i: lat sum, lon sum, count)
  std::vector<double> csum;
  std::vector<int> mru[52];
};

// ------------------------------------------------------------ token plan
void make_plan(const std::vector<int>& labels, const std::vector<int>& years, int kind,
               std::vector<int>& pslot, std::vector<int>& pfield) {
  pslot.clear();
  pfield.clear();
  int first[F_COUNT];
  for (int& x : first) x = -1;
  std::vector<int> pv;
  for (size_t s = 0; s < labels.size(); ++s) {
    int l = labels[s];
    if (l == F_X || l == F_GLIED || l == F_NACHBAR) continue;
    if (l == F_PV) { pv.push_back((int)s); continue; }
    if (first[l] < 0) first[l] = (int)s;
  }
  if (first[F_WAT_PCT] >= 0 && first[F_WAT_PCT2] >= 0) first[F_WAT_PCT2] = -1;
  std::vector<char> used(labels.size(), 0);
  auto add = [&](int f) {
    if (first[f] >= 0) {
      pslot.push_back(first[f]);
      pfield.push_back(f);
      used[first[f]] = 1;
    }
  };
  add(F_POP_I);
  add(F_POP);
  {
    struct Ctx { const std::vector<int>* pv; const std::vector<int>* years; } cx{&pv, &years};
    std::vector<int> o = sorted_order((int)pv.size(), [](int a, int b, const void* c) {
      const Ctx& x = *(const Ctx*)c;
      int pa = (*x.pv)[a], pb = (*x.pv)[b];
      int ya = (*x.years)[pa], yb = (*x.years)[pb];
      return ya != yb ? ya < yb : pa < pb;
    }, &cx);
    std::vector<int> n;
    for (int i : o) n.push_back(pv[i]);
    pv.swap(n);
  }

  for (size_t i = pv.size(); i-- > 0;) {
    pslot.push_back(pv[i]);
    pfield.push_back(F_PV);
    used[pv[i]] = 1;
  }
  // fixed field order behind the population rows (SPEC 5 "Field order and methods")
  static const uint8_t kCoord[] = {F_LAT_D, F_LAT_M, F_LAT_S, F_LON_D, F_LON_M, F_LON_S, 0xFF};
  static const uint8_t kGeoK[] = {F_TOT_KM, F_WAT_PCT, F_WAT_PCT2, F_WAT_KM, F_LAND_KM, F_TOT_MI,
                                  F_LAND_MI, F_WAT_MI, F_DENS_KM, F_DENS_MI, 0xFF};
  static const uint8_t kGeoP[] = {F_DENS_MI, F_DENS_KM, F_LAND_MI, F_LAND_KM, F_WAT_PCT, F_WAT_PCT2,
                                  F_TOT_MI, F_TOT_KM, F_WAT_MI, F_WAT_KM, 0xFF};
  static const uint8_t kRest[] = {
      F_HH, F_HH2, F_FAM, F_HU, F_HUD_MI, F_HUD_KM, F_R0, F_R1, F_R2, F_R3, F_R4, F_R5, F_R6,
      F_HISP, F_HH_KID, F_HH_MAR, F_HH_FEM, F_HH_NF, F_HH_IND, F_HH_65, F_HHS, F_FS, F_A0, F_A1,
      F_A2, F_A3, F_A4, F_MED, F_M100, F_M18, F_INC_PC, F_INC_HH, F_INC_FAM, F_INC_M, F_INC_F,
      F_POV, F_POV_FAM, F_POV_U18, F_POV_65, 0xFF};
  auto addl = [&](const uint8_t* l) {
    for (; *l != 0xFF; ++l) add(*l);
  };
  bool dec = first[F_LAT] >= 0 || first[F_LON] >= 0;
  add(dec ? F_LAT : F_MLAT);
  add(dec ? F_LON : F_MLON);
  addl(kCoord);
  if (dec) { add(F_MLAT); add(F_MLON); }
  add(F_KREIS);
  addl(kind == 0 ? kGeoK : kGeoP);
  addl(kRest);
  for (size_t s = 0; s < labels.size(); ++s)
    if (!used[s]) {
      pslot.push_back((int)s);
      pfield.push_back(-1);
    }
}

enum Mode { ENC, DEC, PRE };

// ------------------------------------------------------------ feature tables
// Feature lists of the continuous fields as byte code (SPEC 5 "Field order and methods"):
// one interpreter instead of code per field. Opcodes; an argument byte follows X_L/X_G/X_GR/X_LR.
enum : uint8_t {
  X_POP = 0x80,  // L(population)
  X_DMI,         // L(density per mi2)
  X_HH,          // L(hh), hh = HH else HH2
  X_FR,          // logit of 100 * FAM / hh
  X_PH,          // L(population / hh)
  X_HUHH,        // L(HU / hh)
  X_WF,          // 1 if a water share is known
  X_WLG,         // logit of the water share
  X_L,           // L(value of field)
  X_G,           // logit of field
  X_GR,          // logits of fields arg .. current-1
  X_LR,          // L of fields arg .. current-1
  X_END = 0xFF
};
const uint8_t kFsHH[] = {X_POP, X_DMI, X_WF, X_WLG, X_END};
const uint8_t kFsFAM[] = {X_POP, X_L, F_HH, X_DMI, X_END};
const uint8_t kFsHU[] = {X_POP, X_HH, X_L, F_FAM, X_DMI, X_WF, X_WLG, X_END};
const uint8_t kFsR[] = {X_POP, X_GR, F_R0, X_DMI, X_PH, X_FR, X_HUHH, X_END};
const uint8_t kFsHISP[] = {X_POP, X_G, F_R0, X_G, F_R5, X_G, F_R1, X_G, F_R2, X_DMI, X_END};
const uint8_t kFsKID[] = {X_HH, X_FR, X_PH, X_G, F_R0, X_G, F_HISP, X_END};
const uint8_t kFsMAR[] = {X_HH, X_FR, X_G, F_HH_KID, X_PH, X_G, F_R1, X_G, F_R0, X_END};
const uint8_t kFsFEM[] = {X_HH, X_FR, X_G, F_HH_MAR, X_G, F_HH_KID, X_G, F_R1, X_PH, X_END};
const uint8_t kFsHHNF[] = {X_HH, X_G, F_HH_MAR, X_G, F_HH_FEM, X_END};
const uint8_t kFsIND[] = {X_HH, X_G, F_HH_NF, X_G, F_HH_MAR, X_PH, X_G, F_HH_KID, X_END};
const uint8_t kFs65[] = {X_HH, X_G, F_HH_IND, X_G, F_HH_KID, X_G, F_HH_MAR, X_PH, X_END};
const uint8_t kFsHHS[] = {X_POP, X_G, F_HH_KID, X_G, F_HH_IND, X_G, F_HH_MAR, X_HUHH, X_END};
const uint8_t kFsA[] = {X_POP, X_G, F_HH_KID, X_L, F_HHS, X_L, F_FS, X_G, F_HH_65,
                        X_G, F_HH_IND, X_G, F_HH_MAR, X_PH, X_FR, X_HUHH, X_GR, F_A0, X_END};
const uint8_t kFsM100[] = {X_POP, X_G, F_A4, X_G, F_A0, X_G, F_A1, X_G, F_A2, X_L, F_HHS,
                           X_G, F_HH_MAR, X_END};
const uint8_t kFsM18[] = {X_POP, X_G, F_A4, X_G, F_A1, X_G, F_A0, X_END};
const uint8_t kFsINC[] = {X_POP, X_G, F_HH_MAR, X_G, F_HH_FEM, X_G, F_HH_KID, X_G, F_HH_65,
                          X_G, F_A4, X_G, F_A1, X_G, F_A2, X_L, F_HHS, X_L, F_MED, X_G, F_R0,
                          X_G, F_R1, X_G, F_HISP, X_DMI, X_HUHH, X_L, F_M100, X_LR, F_INC_PC,
                          X_END};
const uint8_t kFsPOV[] = {X_POP, X_L, F_INC_HH, X_L, F_INC_PC, X_L, F_INC_FAM, X_G, F_HH_FEM,
                          X_G, F_HH_MAR, X_G, F_R1, X_G, F_HISP, X_G, F_A4, X_G, F_A1,
                          X_G, F_HH_KID, X_L, F_HHS, X_G, F_A0, X_GR, F_POV, X_END};

// Rule predictions as stack byte code (SPEC 5 "Geography" and "The rest"). NaN propagates
// through every operation, so "inputs known" conditions need no code: E_NZ turns a zero
// divisor into NaN, E_OR takes the left value if finite else the right one.
enum : uint8_t {
  E_END = 0, E_V,   // E_V f: value of field f
  E_POP, E_LM, E_L2, E_T, E_K, E_100,
  E_ADD, E_SUB, E_MUL, E_DIV, E_R2, E_NZ, E_OR
};
#define EW E_V, F_WAT_PCT, E_V, F_WAT_PCT2, E_OR  // the water share
const uint8_t kRuWatKmC[] = {EW, E_100, E_DIV, E_V, F_TOT_KM, E_MUL, E_END};
const uint8_t kRuWatKmP[] = {E_T, E_LM, E_SUB, E_R2, E_K, E_MUL, E_END};
const uint8_t kRuLandKmC[] = {E_V, F_TOT_KM, E_V, F_WAT_KM, EW, E_100, E_DIV, E_V, F_TOT_KM,
                              E_MUL, E_OR, E_SUB, E_V, F_TOT_KM, E_OR, E_END};
const uint8_t kRuLandKmP[] = {E_L2, E_K, E_MUL, E_END};
const uint8_t kRuTotMiC[] = {E_V, F_TOT_KM, E_K, E_DIV, E_END};
const uint8_t kRuTotMiP[] = {E_T, E_LM, E_OR, E_END};
const uint8_t kRuLandMiC[] = {E_V, F_LAND_KM, E_V, F_TOT_KM, E_OR, E_K, E_DIV, E_END};
const uint8_t kRuLandMiP[] = {E_LM, E_END};
const uint8_t kRuWatMiC[] = {EW, E_100, E_DIV, E_V, F_TOT_KM, E_MUL, E_K, E_DIV, E_END};
const uint8_t kRuWatMiP[] = {E_T, E_LM, E_SUB, E_END};
const uint8_t kRuDensKmC[] = {E_POP, E_V, F_LAND_KM, E_V, F_TOT_KM, E_OR, E_NZ, E_DIV, E_END};
const uint8_t kRuDensKmP[] = {E_POP, E_L2, E_NZ, E_K, E_MUL, E_DIV, E_END};
const uint8_t kRuDensMiC[] = {E_POP, E_V, F_LAND_MI, E_V, F_LAND_KM, E_K, E_DIV, E_OR, E_V, F_TOT_KM,
                              E_K, E_DIV, E_OR, E_NZ, E_DIV, E_END};
const uint8_t kRuTotKmP[] = {E_T, E_LM, E_OR, E_R2, E_K, E_MUL, E_END};
const uint8_t kRuHH2[] = {E_V, F_HH, E_END};
const uint8_t kRuPop[] = {E_V, F_POP_I, E_END};
const uint8_t kRuHudMiC[] = {E_V, F_HU, E_V, F_LAND_MI, E_V, F_LAND_KM, E_K, E_DIV, E_OR, E_V, F_TOT_MI,
                             E_OR, E_NZ, E_DIV, E_END};
const uint8_t kRuHudMiP[] = {E_V, F_HU, E_V, F_DENS_MI, E_MUL, E_POP, E_NZ, E_DIV, E_END};
#define EHK E_V, F_HU, E_V, F_LAND_KM, E_V, F_TOT_KM, E_OR, E_NZ, E_DIV  // HU / land km2
const uint8_t kRuHudKmC[] = {EHK, E_END};
// Decision: on place pages HU * density/km2 / population (the density carries more digits
// than the rounded land area), else as the SPEC: HU / land km2.
const uint8_t kRuHudKmP[] = {E_V, F_HU, E_V, F_DENS_KM, E_MUL, E_POP, E_NZ, E_DIV, EHK, E_OR, E_END};
#undef EW
#undef EHK
// kinds: 1 County records, 2 others, 3 both; step1: fixed step 1 (counts); rounded: prediction
// rounded to the field's decimals; fb: a NaN prediction falls back to the field's own branch.
struct RDesc {
  uint8_t field, kinds, step1, rounded, fb;
  const uint8_t* code;
};
const RDesc kRDesc[] = {
    {F_POP, 3, 1, 0, 1, kRuPop},          {F_WAT_KM, 1, 0, 1, 0, kRuWatKmC},
    {F_WAT_KM, 2, 0, 0, 0, kRuWatKmP},    {F_LAND_KM, 1, 0, 0, 0, kRuLandKmC},
    {F_LAND_KM, 2, 0, 0, 0, kRuLandKmP},  {F_TOT_MI, 1, 0, 0, 0, kRuTotMiC},
    {F_TOT_MI, 2, 0, 0, 0, kRuTotMiP},    {F_LAND_MI, 1, 0, 0, 0, kRuLandMiC},
    {F_LAND_MI, 2, 0, 0, 0, kRuLandMiP},  {F_WAT_MI, 1, 0, 0, 0, kRuWatMiC},
    {F_WAT_MI, 2, 0, 0, 0, kRuWatMiP},    {F_DENS_KM, 1, 0, 0, 0, kRuDensKmC},
    {F_DENS_KM, 2, 0, 0, 1, kRuDensKmP},  {F_DENS_MI, 1, 0, 0, 0, kRuDensMiC},
    {F_TOT_KM, 2, 0, 0, 1, kRuTotKmP},    {F_HH2, 3, 1, 0, 0, kRuHH2},
    {F_HUD_MI, 1, 0, 0, 0, kRuHudMiC},    {F_HUD_MI, 2, 0, 0, 0, kRuHudMiP},
    {F_HUD_KM, 1, 0, 0, 0, kRuHudKmC},    {F_HUD_KM, 2, 0, 0, 0, kRuHudKmP},
};

// The regular continuous fields: model, transform, grid, grid total (1 population, 2 hh,
// 3 floor(population)), zero flag, features.
struct CDesc {
  uint8_t field, model, tr, grid, nsrc, zero;
  const uint8_t* fs;
};
const CDesc kCDesc[] = {
    {F_HH, M_HH, T_LOG1P, G_NONE, 0, 0, kFsHH},     {F_FAM, M_FAM, T_LOG1P, G_NONE, 0, 0, kFsFAM},
    {F_R0, M_R0, T_LOGIT, G_P, 1, 1, kFsR},         {F_R1, M_R1, T_STICK, G_P, 1, 1, kFsR},
    {F_R2, M_R2, T_STICK, G_P, 1, 1, kFsR},         {F_R3, M_R3, T_STICK, G_P, 1, 1, kFsR},
    {F_R4, M_R4, T_STICK, G_P, 1, 1, kFsR},         {F_R5, M_R5, T_STICK, G_P, 1, 1, kFsR},
    {F_HISP, M_HISP, T_LOGIT, G_P, 1, 1, kFsHISP},  {F_HH_KID, M_HH_KID, T_LOGIT, G_P, 2, 1, kFsKID},
    {F_HH_MAR, M_HH_MAR, T_STICK, G_P, 2, 1, kFsMAR}, {F_HH_FEM, M_HH_FEM, T_STICK, G_P, 2, 1, kFsFEM},
    {F_HH_IND, M_HH_IND, T_STICK, G_P, 2, 1, kFsIND}, {F_HH_65, M_HH_65, T_STICK, G_P, 2, 1, kFs65},
    {F_A0, M_A0, T_LOGIT, G_P, 1, 1, kFsA},         {F_A1, M_A1, T_STICK, G_P, 1, 1, kFsA},
    {F_A2, M_A2, T_STICK, G_P, 1, 1, kFsA},         {F_A3, M_A3, T_STICK, G_P, 1, 1, kFsA},
    {F_M100, M_M100, T_LOG, G_M, 3, 0, kFsM100},
    {F_POV, M_POV, T_LOGIT, G_NONE, 0, 1, kFsPOV},  {F_POV_FAM, M_POV_FAM, T_LOGIT, G_NONE, 0, 1, kFsPOV},
    {F_POV_U18, M_POV_U18, T_LOGIT, G_NONE, 0, 1, kFsPOV}, {F_POV_65, M_POV_65, T_LOGIT, G_NONE, 0, 1, kFsPOV},
};
const CDesc* cdesc(int f) {
  for (const CDesc& d : kCDesc)
    if (d.field == f) return &d;
  return nullptr;
}


}  // namespace

// ------------------------------------------------------------ the coder
class NumCoderImpl {
 public:
  TypeModel tm[8];
  // Decision (not in the SPEC): a second set of ridge models pooled over all kinds. A kind's
  // own model sees few records for a long time (and never many for the rare kinds); the pooled
  // model learns the same relation from every record. The two estimates are blended per model
  // by their tracked errors, so a kind whose own model is better keeps it.
  Ridge pool[M_COUNT];
  NumCoderImpl() {
    memset((void*)pool, 0, sizeof pool);
    memset(st_lat_sum, 0, sizeof st_lat_sum);
    memset(st_lon_sum, 0, sizeof st_lon_sum);
    memset(st_cnt, 0, sizeof st_cnt);
  }
  std::vector<int> county_list[52];
  U64Map county_rec;
  // per state, the coded records as triples (page, county, kind); "earlier kinds" are the
  // entries with a smaller kind (records arrive in kind order)
  std::vector<int> coded[52];
  // Shared all-kinds nearest-places store (replaces per-kind store: same RAM, denser 8-NN)
  // and per-state coordinate history for page-order nearest-neighbour coordinate prediction.
  struct StPt { int page; double lat, lon; };
  std::vector<StPt> st_pts[52];
  double st_lat_sum[52], st_lon_sum[52];
  int st_cnt[52];
  std::vector<double> all_lat, all_lon, all_val;
  std::vector<std::pair<double, int>> all_nb;
  size_t all_nb_size = (size_t)-1;
  uint64_t all_nb_lat = 0, all_nb_lon = 0;

  bool run(CodeRec& r, Mode mode);
  // incremental preview session for one record (automaton)
  void pre_begin(const CodeRec& r);
  PreviewResult pre_at(int i, const std::vector<std::string>& tokens);
  const std::vector<std::string>& pre_values() const;
  void pre_end();

 private:
  struct RC {
    Mode mode;
    CodeRec* r;
    TypeModel* tm;
    std::vector<int> pslot, pfield;
    size_t ti = 0;
    int stop = -1;
    bool stopped = false;
    bool fail = false;
    PreviewResult* pr = nullptr;
    double v[F_COUNT];
    const std::string* sv[F_COUNT];
    Fmt fmt[F_COUNT];
    bool has_fmt[F_COUNT];
    double learned[F_COUNT];
    double pop = NaN;
    bool nb_done = false;
    double lat = NaN, lon = NaN;
    int county = -1;
    // remainder accumulators
    double race_sum = 0, race_cnt = 0;
    bool race_allc = true;
    double age_sum = 0, age_cnt = 0;
    bool age_allc = true;
    size_t i = 0;  // next plan entry
    double Lm = NaN, L2 = NaN, T = NaN;
    double cur_sv = 0.0, cur_vlo = -1e15, cur_vhi = 1e15;
    int cur_zflags = 0;
    std::vector<double> pv_rows;  // population rows in coding order
    CodeRec own;                  // record copy of a preview session
  };

  // estimate of model mid in transformed space, and what learning needs afterwards
  struct Est {
    double x[kD], xp[kD];
    char present[kD], presentp[kD];
    double bk, bp;  // bases (without state offset) of the kind model and the pooled model
    double ek, ep;  // their estimates
    double mad_y;   // blended transformed-space MAD for w403 Cauchy bit-tree
    bool pooled;
  };
  CENSUS_COLD double estimate(RC& c, int f, ModelId mid, const Fv& feats, Est& E);
  CENSUS_COLD void learn2(RC& c, ModelId mid, Est& E, double y);
  bool learning(const RC& c) const { return c.mode != PRE; }
  int slot_of(RC& c) { return c.pslot[c.ti]; }
  bool at_stop(RC& c) { return c.mode == PRE && (int)c.ti == c.stop; }
  double nb_mean(RC&, int f) const {
    if (f == F_PV) return NaN;
    double sw = 0, sy = 0;
    for (const auto& kv : all_nb) {
      double x = all_val[(size_t)kv.second * F_COUNT + f];
      if (fin(x)) {
        double w = 1.0 / (kv.first + 0.01);
        sw += w;
        sy += w * x;
      }
    }
    return sw > 0 ? sy / sw : NaN;
  }
  CENSUS_COLD void compute_nb(RC& c);
  bool value_fmt(RC& c, int f, const std::string& s, double& v, Fmt& fm);
  void emit_head(RC& c, int f, const Fmt& fm, std::string& tok);
  bool read_head(RC& c, int f, const std::string& tok, size_t& p, Fmt& fm);
  // primitives; each consumes one token and returns the value (NaN unknown)
  CENSUS_COLD double cont(RC& c, int f, ModelId mid, const Fv& feats, Tr tr, double toff,
              double aux, Grid g, double N, bool zero, double special);
  CENSUS_COLD double rule(RC& c, int f, double pred, double fixed_step, bool pred_rounded_dec);
  CENSUS_COLD double income(RC& c, int f, ModelId mid, const Fv& feats);
  CENSUS_COLD double cont_like_income(RC& c, int f, ModelId mid, const Fv& feats);
  CENSUS_COLD double numtok(RC& c, int f, const struct NumEst& e);
  CENSUS_COLD void feats(RC& c, const uint8_t* sp, int cur, Fv& fe);
  CENSUS_COLD double eval(RC& c, const uint8_t* p);
  CENSUS_COLD double kreis(RC& c);
  CENSUS_COLD double repeat(RC& c, int f, int src);
  CENSUS_COLD double free_tok(RC& c);
  CENSUS_COLD void finish(RC& c);
  std::vector<double> pv_vals;
  bool begin(RC& c, CodeRec& r, Mode mode);
  void loop(RC& c);
  std::unique_ptr<RC> pre_;
  Ridge pv_save_;
  std::vector<std::pair<double, int>> nb_save_;
  size_t nb_size_save_ = 0;
  uint64_t nbl_ = 0, nbo_ = 0;
  PreviewResult pr_;
};

double NumCoderImpl::eval(RC& c, const uint8_t* p) {
  double st[8];
  int n = 0;
  for (; *p != E_END; ++p) {
    double x;
    switch (*p) {
      case E_V: st[n++] = c.v[*++p]; continue;
      case E_POP: st[n++] = c.pop; continue;
      case E_LM: st[n++] = c.Lm; continue;
      case E_L2: st[n++] = c.L2; continue;
      case E_T: st[n++] = c.T; continue;
      case E_K: st[n++] = kK; continue;
      case E_100: st[n++] = 100; continue;
      case E_R2: st[n - 1] = round_dec(st[n - 1], 2); continue;
      case E_NZ: if (st[n - 1] == 0) st[n - 1] = NaN; continue;
    }
    x = st[--n];
    double& a = st[n - 1];
    switch (*p) {
      case E_ADD: a = a + x; break;
      case E_SUB: a = a - x; break;
      case E_MUL: a = a * x; break;
      case E_DIV: a = a / x; break;
      case E_OR: if (!fin(a)) a = x; break;
    }
  }
  return st[0];
}

void NumCoderImpl::feats(RC& c, const uint8_t* sp, int cur, Fv& fe) {
  const double* v = c.v;
  double hh = fin(v[F_HH]) ? v[F_HH] : v[F_HH2];
  bool hok = fin(hh) && hh > 0;
  double w = fin(v[F_WAT_PCT]) ? v[F_WAT_PCT] : v[F_WAT_PCT2];
  for (; *sp != X_END; ++sp) {
    switch (*sp) {
      case X_POP: fe.push_back(L(c.pop)); break;
      case X_DMI: fe.push_back(L(v[F_DENS_MI])); break;
      case X_HH: fe.push_back(L(hh)); break;
      case X_FR: fe.push_back(hok && fin(v[F_FAM]) ? Lg(100 * v[F_FAM] / hh) : NaN); break;
      case X_PH: fe.push_back(hok && fin(c.pop) ? L(c.pop / hh) : NaN); break;
      case X_HUHH: fe.push_back(hok ? L(v[F_HU] / hh) : NaN); break;
      case X_WF: fe.push_back(fin(w) ? 1.0 : 0.0); break;
      case X_WLG: fe.push_back(Lg(w)); break;
      case X_L: fe.push_back(L(v[*++sp])); break;
      case X_G: fe.push_back(Lg(v[*++sp])); break;
      case X_GR: for (int g = *++sp; g < cur; ++g) fe.push_back(Lg(v[g])); break;
      case X_LR: for (int g = *++sp; g < cur; ++g) fe.push_back(L(v[g])); break;
    }
  }
}

void NumCoderImpl::compute_nb(RC& c) {
  c.nb_done = true;
  double lat = c.lat, lon = c.lon;
  if (all_lat.empty() || !fin(lat) || !fin(lon)) {
    all_nb.clear();
    all_nb_size = (size_t)-1;
    return;
  }
  uint64_t bl, bo;
  memcpy(&bl, &lat, 8);
  memcpy(&bo, &lon, 8);
  if (all_nb_size == all_lat.size() && bl == all_nb_lat && bo == all_nb_lon) return;
  double cs = dm::cos(lat * dm::kPi / 180);
  std::array<std::pair<double, int>, 8> best;
  int nb = 0;
  for (size_t i = 0; i < all_lat.size(); ++i) {
    double a = all_lat[i], o = all_lon[i];
    if (!fin(a) || !fin(o)) continue;
    double dl = a - lat, dn = (o - lon) * cs;
    double d = dl * dl + dn * dn;
    if (nb == 8 && d >= best[7].first) continue;
    int j = nb < 8 ? nb++ : 7;
    while (j > 0 && best[j - 1].first > d) { best[j] = best[j - 1]; --j; }
    best[j] = {d, (int)i};
  }
  all_nb.clear();
  for (int i = 0; i < nb; ++i) all_nb.push_back(best[i]);
  all_nb_size = all_lat.size();
  all_nb_lat = bl;
  all_nb_lon = bo;
}

// Parses a value string and derives its format (with the County padding flag).
bool NumCoderImpl::value_fmt(RC& c, int f, const std::string& s, double& v, Fmt& fm) {
  if (!parse_value(s, v, fm)) return false;
  bool share = (f >= F_R0 && f <= F_HISP) || f == F_WAT_PCT || f == F_WAT_PCT2;
  if (c.r->kind == 0 && fm.dec == 2 && s.back() == '0' && !share) fm.pad = true;
  return true;
}

void NumCoderImpl::emit_head(RC& c, int f, const Fmt& fm, std::string& tok) {
  if (!c.has_fmt[f] || c.fmt[f] != fm) tok += head_str(fm);
  c.fmt[f] = fm;
  c.has_fmt[f] = true;
}

bool NumCoderImpl::read_head(RC& c, int f, const std::string& tok, size_t& p, Fmt& fm) {
  if (p < tok.size() && tok[p] == '_') {
    if (p + 1 >= tok.size() || !is_digit((uint8_t)tok[p + 1])) return false;
    fm = Fmt();
    fm.dec = tok[p + 1] - '0';
    p += 2;
    if (p < tok.size() && tok[p] == 'c') { fm.comma = true; ++p; }
    if (p < tok.size() && tok[p] == 'p') { fm.pad = true; ++p; }
    c.fmt[f] = fm;
    c.has_fmt[f] = true;
    return true;
  }
  if (!c.has_fmt[f]) {
    fm = Fmt();
    return true;  // only an escape may follow
  }
  fm = c.fmt[f];
  return true;
}

static void preview_fill(PreviewResult* pr, int f, double est, double q, bool coarse, double ec) {
  pr->ok = fin(est);
  pr->est = est;
  pr->q = q;
  pr->coarse = coarse;
  pr->est_count = ec;
  pr->field = f;
}


// Decision (not in the SPEC): the offset of a median income inside its 2,500-dollar bracket is
// written as a rank, not as the number. The medians were interpolated inside a 5,000-dollar
// class of f households, so the offset is a fraction k/f of 5,000 and small places have small
// f (1,250 is 6% of all offsets, 0 is 5%, 1,875 and 625 3% each). The rank order is: offsets
// by the smallest f that produces them (k ascending within f), which makes the frequent
// offsets short tokens. Integer arithmetic only; the table is built on first use.
int offset_rank(int v, bool inverse) {
  static short fwd[2500], inv[2500];
  static bool done = false;
  if (!done) {
    for (short& x : fwd) x = -1;
    int n = 0;
    for (long f = 1; n < 2500 && f <= 5000; ++f)
      for (long m = 1; m <= 2 * f; ++m) {
        int o = (int)((2500 * m + f) / (2 * f) % 2500);
        if (fwd[o] < 0) { fwd[o] = (short)n; inv[n++] = (short)o; }
      }
    done = true;
  }
  if (v < 0 || v >= 2500) return -1;
  return inverse ? inv[v] : fwd[v];
}

bool est_coarse(const NumEst& e, double q) {
  if (e.g == G_NONE || !(fin(e.N) && e.N > 0)) return false;
  double cs = e.g == G_P ? 100 / e.N : e.g == G_R ? 1 / e.N : 400 / e.N;
  return cs > q;
}
double est_count(const NumEst& e) {
  switch (e.g) {
    case G_P: return e.est * e.N / 100;
    case G_R: return e.est * e.N;
    case G_M: return e.N * e.est / (100 + e.est);
    default: return NaN;
  }
}
double grid_value(const NumEst& e, double cnt) {
  switch (e.g) {
    case G_P: return 100 * cnt / e.N;
    case G_R: return cnt / e.N;
    case G_M: return (e.N - cnt) > 0 ? 100 * cnt / (e.N - cnt) : NaN;
    default: return NaN;
  }
}
double rule_pred(const NumEst& e, const Fmt& fm) {
  return e.rounded && fin(e.est) ? round_dec(e.est, qdec_of(fm)) : e.est;
}

// The only reconstruction path: body (behind the head) -> value string.
CENSUS_COLD bool decode_body(const NumEst& e, const std::string& body, const Fmt& fm,
                                    std::string& out) {
  if (!body.empty() && body[0] == '#') {
    out = body.substr(1);
    return true;
  }
  if (fm.dec < 0) return false;
  double q = e.kind == K_RULE && e.fixed > 0 ? e.fixed : step_of(fm);
  long long r = 0, o = 0;
  double rec;
  if (e.kind == K_RULE) {
    double p = rule_pred(e, fm);
    if ((!body.empty() && !parse_int(body, r)) || !fin(p)) return false;
    rec = rint_even(p / q) * q + (double)r * q;
  } else if (e.kind == K_INC) {
    if (!fin(e.est)) return false;
    size_t sl = body.find('/');
    if (sl == std::string::npos) {
      if (!parse_int(body, r)) return false;
      rec = rint_even(e.est) + (double)r;
    } else {
      if (!parse_int(body.substr(0, sl), r) || !parse_int(body.substr(sl + 1), o)) return false;
      o = offset_rank((int)std::min<long long>(std::max<long long>(o, -1), 2500), true);
      if (o < 0) return false;
      rec = (std::floor(std::max(e.est, 0.0) / 2500) + (double)r) * 2500 + (double)o;
    }
  } else if (body == "*") {
    if (!fin(e.special)) return false;
    rec = e.special;
  } else if (!body.empty() && body[0] == 'g') {
    double ec = est_count(e);
    if (!parse_int(body.substr(1), r) || !fin(ec)) return false;
    rec = round_dec(grid_value(e, rint_even(ec) + (double)r), qdec_of(fm));
  } else {
    if (!parse_int(body, r) || !fin(e.est)) return false;
    rec = rint_even(e.est / q) * q + (double)r * q;
  }
  out = format_value(rec, fm);
  return !out.empty();
}

// Encoder: the candidate bodies in order of preference, each accepted only if it decodes to
// the original string; else the escape.

// One numeric token (preview stop, head, body) for field f; returns the decoded value.
double NumCoderImpl::numtok(RC& c, int f, const NumEst& e) {
  if (at_stop(c)) {
    c.stopped = true;
    g_w339_kind = 1;
    g_w339_flags = (c.has_fmt[f] ? 1 : 0) | (e.kind == K_RULE ? 2 : 0) |
                   (e.kind == K_INC && e.bracket ? 4 : 0) |
                   (e.kind == K_CONT && fin(e.special) ? 8 : 0) | (e.kind == K_CONT ? 16 : 0);
    if (e.kind == K_INC)
      g_w339_n = f == F_INC_HH ? (fin(c.v[F_HH]) ? c.v[F_HH] : c.v[F_HH2])
                 : f == F_INC_FAM ? c.v[F_FAM] : c.pop;
    if (c.has_fmt[f]) {
      const Fmt& fm = c.fmt[f];
      constexpr long long kInf = 1000000000000LL;
      if (e.kind == K_CONT) {
        double q = step_of(fm);
        bool co = est_coarse(e, q);
        preview_fill(c.pr, f, e.est, q, co, co ? est_count(e) : NaN);
        if (fin(e.est) && c.cur_sv >= 0.0 && q > 0.0) {
          long long base = (long long)rint_even(e.est / q);
          g_w403_sr = std::max(c.cur_sv / q, 1e-6);
          g_w403_lo = c.cur_vlo > -1e14 ? ((long long)std::floor(c.cur_vlo / q + 1e-9) - base) : -kInf;
          g_w403_hi = c.cur_vhi < 1e14 ? ((long long)std::ceil(c.cur_vhi / q - 1e-9) - base) : kInf;
          if (g_w403_hi < g_w403_lo) g_w403_hi = g_w403_lo;
          g_w403_zflags = c.cur_zflags;
          if (co && fin(e.N) && e.N > 0.0) {
            double ec = est_count(e);
            if (fin(ec)) {
              long long bg = (long long)rint_even(ec);
              double jac_g = e.g == G_P ? (e.N / 100.0)
                             : e.g == G_R ? e.N
                             : (100.0 * e.N / ((100.0 + std::max(e.est, 0.0)) * (100.0 + std::max(e.est, 0.0))));
              g_w403_gsr = std::max(c.cur_sv * jac_g, 1e-6);
              g_w403_glo = -bg;
              double chi = -1.0;
              if (f >= F_R1 && f <= F_R5 && c.race_allc) chi = std::max(0.0, e.N - c.race_cnt);
              else if (f >= F_A1 && f <= F_A3 && c.age_allc) chi = std::max(0.0, e.N - c.age_cnt);
              else if (e.g == G_P && c.cur_vhi < 1e14) chi = c.cur_vhi * e.N / 100.0;
              else if (e.g == G_M) chi = std::max(0.0, e.N - 1.0);
              g_w403_ghi = chi >= 0.0 ? ((long long)std::ceil(chi - 1e-9) - bg) : kInf;
              if (g_w403_ghi < g_w403_glo) g_w403_ghi = g_w403_glo;
            }
          }
        }
      } else if (e.kind == K_RULE) {
        double p = rule_pred(e, fm);
        double q = e.fixed > 0 ? e.fixed : step_of(fm);
        preview_fill(c.pr, f, p, q, false, NaN);
        if (fin(p) && q > 0.0) {
          long long base = (long long)rint_even(p / q);
          g_w403_sr = 1.2;
          g_w403_lo = -base;
          g_w403_hi = kInf;
          g_w403_zflags = 0;
        }
      } else {
        preview_fill(c.pr, f, e.est, 1, false, NaN);
        c.pr->income_bracket = e.bracket;
        if (fin(e.est) && c.cur_sv > 0.0) {
          if (e.bracket) {
            long long eb = (long long)std::floor(std::max(e.est, 0.0) / 2500.0);
            g_w403_sr = c.cur_sv / 2500.0;
            g_w403_lo = -eb;
            g_w403_hi = 79 - eb;
            if (g_w403_hi < g_w403_lo) g_w403_hi = g_w403_lo;
          } else {
            long long base = (long long)rint_even(e.est);
            g_w403_sr = c.cur_sv;
            g_w403_lo = -base;
            g_w403_hi = kInf;
          }
          g_w403_zflags = 0;
        }
      }
    }
    return NaN;
  }
  int s = slot_of(c);
  Fmt fm;
  double v;
  if (c.mode == ENC) {
    const std::string& str = c.r->values[s];
    std::string tok;
    if (!value_fmt(c, f, str, v, fm)) tok = "#" + str;
    else {
      emit_head(c, f, fm, tok);
      tok += g_encode_body ? g_encode_body(e, str, v, fm) : "#" + str;
    }
    c.r->tokens[c.ti] = tok;
  } else {
    const std::string& tok = c.r->tokens[c.ti];
    size_t p = 0;
    std::string str;
    if (!read_head(c, f, tok, p, fm) || !decode_body(e, tok.substr(p), fm, str)) {
      c.fail = true;
      return NaN;
    }
    c.r->values[s] = str;
  }
  c.ti++;
  return value_of(c.r->values[s]);
}

// Estimate in transformed space: the kind's own model blended with the model pooled over all
// kinds. The weight of the pooled estimate is ek^2 / (ek^2 + ep^2) with ek, ep the running mean
// squared errors of the two estimates for this kind (mean of all so far, from the tenth on an
// exponential mean with rate 0.1); before the first observation the model with more records
// is used. The population-table model is left alone (the preview learns and restores it).
double NumCoderImpl::estimate(RC& c, int f, ModelId mid, const Fv& feats, Est& E) {
  Ridge& M = c.tm->m[mid];
  int ex = (mid != M_PV && feats.n + 3 <= kD) ? 1 : 0;
  if (M.d == 0) M.init(feats.n + 2 + ex);
  memcpy(E.x, feats.v, sizeof(double) * feats.n);
  E.x[feats.n] = nb_mean(c, f);
  if (ex) {
    double cx = NaN;
    if (c.county >= 0) {
      int ci = county_rec.find((uint64_t)(int64_t)c.county);
      if (ci >= 0) cx = all_val[(size_t)ci * F_COUNT + f];
    }
    E.x[feats.n + 1] = cx;
  }
  memcpy(E.xp, E.x, sizeof(double) * (feats.n + 1 + ex));
  M.fill(E.x, E.present);
  int st = c.r->state;
  E.bk = M.base(E.x);
  E.ek = E.bk + M.offset(st);
  E.pooled = false;
  E.mad_y = M.n >= 2 ? std::max(M.mad, 1e-4) : 0.35;
  if (mid == M_PV) return E.ek;
  Ridge& P = pool[mid];
  if (P.d == 0) P.init(feats.n + 2 + ex);
  if (P.d != M.d) return E.ek;
  E.pooled = true;
  P.fill(E.xp, E.presentp);
  E.bp = P.base(E.xp);
  E.ep = E.bp + P.offset(st);
  double wp;
  if (M.ne == 0) wp = P.n > M.n ? 1 : 0;
  else {
    double a = M.ek + 1e-12, b = M.ep + 1e-12;
    a *= a;
    b *= b;
    wp = a / (a + b);
  }
  double mk = M.n >= 2 ? M.mad : (P.n >= 2 ? P.mad : 0.35);
  double mp = P.n >= 2 ? P.mad : mk;
  E.mad_y = std::max(mk + wp * (mp - mk), 1e-4);
  return E.ek + wp * (E.ep - E.ek);
}
void NumCoderImpl::learn2(RC& c, ModelId mid, Est& E, double y) {
  Ridge& M = c.tm->m[mid];
  int st = c.r->state;
  if (E.pooled && fin(y) && M.n >= 4) {
    double rate = std::max(0.1, 1.0 / (double)(M.ne + 1));
    double dk = y - E.ek, dp = y - E.ep;
    if (fin(dk) && fin(dp)) {
      M.ek += rate * (dk * dk - M.ek);
      M.ep += rate * (dp * dp - M.ep);
      ++M.ne;
    }
    pool[mid].learn(E.xp, E.presentp, y, st, E.bp);
  }
  M.learn(E.x, E.present, y, st, E.bk);
}

// Continuous value against a ridge estimate.

double NumCoderImpl::cont(RC& c, int f, ModelId mid, const Fv& feats, Tr tr,
                          double toff, double aux, Grid g, double N, bool zero, double special) {
  Est E;
  double est = estimate(c, f, mid, feats, E);
  NumEst e;
  e.kind = K_CONT;
  e.est = tr_inv(tr, est + (fin(toff) ? toff : 0), aux);
  e.g = g;
  e.N = N;
  e.special = special;
  c.cur_sv = E.mad_y * tr_jac(tr, e.est, aux);
  c.cur_vlo = (tr == T_HU && aux > 0.0) ? aux : (f == F_FS ? 2.0 : (f == F_HHS ? 1.0 : 0.0));
  if (tr == T_STICK) c.cur_vhi = aux;
  else if (f >= F_R1 && f <= F_R5) c.cur_vhi = std::max(0.0, 100.0 - c.race_sum);
  else if (f >= F_A1 && f <= F_A3) c.cur_vhi = std::max(0.0, 100.0 - c.age_sum);
  else if (f == F_HH_IND && fin(c.v[F_HH_NF])) c.cur_vhi = std::max(0.0, c.v[F_HH_NF]);
  else if (f == F_HH_65 && fin(c.v[F_HH_IND])) c.cur_vhi = std::max(0.0, c.v[F_HH_IND]);
  else if (f == F_HH && fin(c.pop)) c.cur_vhi = c.pop;
  else if (f == F_FAM && fin(c.v[F_HH])) c.cur_vhi = c.v[F_HH];
  else if (tr == T_LOGIT) c.cur_vhi = 100.0;
  else c.cur_vhi = 1e15;
  c.cur_zflags = zero ? 1 : 0;
  double v = numtok(c, f, e);
  if (c.stopped || c.fail) return NaN;
  if ((learning(c) || mid == M_PV) && fin(v)) {
    if (!(tr == T_STICK && aux < 0.05)) {
      double y = tr_fwd(tr, v, aux);
      if (zero && v == 0 && c.has_fmt[f]) {
        double z = step_of(c.fmt[f]) / 4;
        if (tr == T_STICK) z = std::min(z, aux * 0.005);
        y = tr_fwd(tr, z, aux);
      }
      double yt = y - (fin(toff) ? toff : 0);
      learn2(c, mid, E, yt);
      c.learned[f] = yt;
    }
  }
  return v;
}

// Rule-fixed value: prediction from earlier values of the record.
double NumCoderImpl::rule(RC& c, int f, double pred, double fixed_step, bool rounded) {
  NumEst e;
  e.kind = K_RULE;
  e.est = pred;
  e.fixed = fixed_step;
  e.rounded = rounded;
  return numtok(c, f, e);
}

double NumCoderImpl::income(RC& c, int f, ModelId mid, const Fv& feats) {
  return cont_like_income(c, f, mid, feats);
}

double NumCoderImpl::cont_like_income(RC& c, int f, ModelId mid, const Fv& feats) {
  Est E;
  double est = estimate(c, f, mid, feats, E);
  NumEst e;
  e.kind = K_INC;
  e.est = tr_inv(T_LOG1P, est, 0);
  e.bracket = f != F_INC_PC;
  c.cur_sv = E.mad_y * tr_jac(T_LOG1P, e.est, 0);
  c.cur_vlo = 0.0;
  c.cur_vhi = 1e15;
  c.cur_zflags = 0;
  double v = numtok(c, f, e);
  if (c.stopped || c.fail) return NaN;
  if (learning(c) && fin(v)) {
    double y = tr_fwd(T_LOG1P, v, 0);
    learn2(c, mid, E, y);
    c.learned[f] = y;
  }
  return v;
}

// County of a place: rank among the County records of its state. No format head (decision:
// the value is a page index, not page text).
// Moves q to the front of v (inserting it when `insert` and absent). Returns false if absent.
static bool to_front(std::vector<int>& v, int q, bool insert) {
  size_t i = 0;
  while (i < v.size() && v[i] != q) ++i;
  if (i == v.size()) {
    if (!insert) return false;
    v.push_back(q);
  }
  for (; i > 0; --i) v[i] = v[i - 1];
  v[0] = q;
  return true;
}

double NumCoderImpl::kreis(RC& c) {
  if (at_stop(c)) { c.stopped = true; g_w339_kind = 2; return NaN; }
  int st = c.r->state;
  TypeModel& t = *c.tm;
  const std::vector<int>& cl = county_list[st];
  const std::vector<int>& mru = t.mru[st];
  size_t n = cl.size();
  // order by distance to the county's mean place coordinate, then MRU rank (ranks are unique,
  // so insertion sorting by (distance, rank) gives the one possible order)
  std::vector<double> dist(n);
  std::vector<int> rank(n), cand;
  double cs = fin(c.lat) ? dm::cos(c.lat * dm::kPi / 180) : 0;
  for (size_t i = 0; i < n; ++i) {
    int q = cl[i];
    double d = 1e300;
    int ci = t.csum_idx.find((uint64_t)(int64_t)q);
    if (fin(c.lat) && fin(c.lon) && ci >= 0 && t.csum[3 * ci + 2] > 0) {
      double cnt = t.csum[3 * ci + 2];
      double dl = t.csum[3 * ci] / cnt - c.lat, dn = (t.csum[3 * ci + 1] / cnt - c.lon) * cs;
      d = dl * dl + dn * dn;
    }
    int rk = (int)mru.size() + (int)i;  // unused: behind all used, in county-list order
    for (size_t j = 0; j < mru.size(); ++j)
      if (mru[j] == q) { rk = (int)j; break; }
    size_t k = cand.size();
    cand.push_back(q);
    dist[k] = d;
    rank[k] = rk;
    for (; k > 0 && (dist[k - 1] > d || (dist[k - 1] == d && rank[k - 1] > rk)); --k) {
      cand[k] = cand[k - 1];
      dist[k] = dist[k - 1];
      rank[k] = rank[k - 1];
    }
    cand[k] = q;
    dist[k] = d;
    rank[k] = rk;
  }
  // counties of the neighbouring records of earlier kinds (in page order) to the front:
  // the first with a larger page index, then the last with a smaller one
  {
    const std::vector<int>& E = coded[st];
    int pg = c.r->page, hp = -1, hc = -1, lp = -1, lc = -1;
    for (size_t k = 0; k < E.size(); k += 3) {
      if (E[k + 2] >= c.r->kind) continue;
      int q = E[k];
      if (q > pg && (hp < 0 || q < hp)) { hp = q; hc = E[k + 1]; }
      if (q < pg && q > lp) { lp = q; lc = E[k + 1]; }
    }
    if (hp >= 0 && hc >= 0) to_front(cand, hc, false);
    if (lp >= 0 && lc >= 0) to_front(cand, lc, false);
  }
  int s = slot_of(c);
  long long q = -1;
  std::string& val = c.r->values[s];
  if (c.mode == ENC) {
    std::string tok = "#" + val;
    if (parse_int(val, q) && i2s(q) == val) {
      size_t f = 0;
      while (f < cand.size() && cand[f] != (int)q) ++f;
      if (f < cand.size()) tok = f ? i2s((long long)f) : std::string();
    } else q = -1;
    c.r->tokens[c.ti] = tok;
  } else {
    const std::string& tok = c.r->tokens[c.ti];
    if (!tok.empty() && tok[0] == '#') val = tok.substr(1);
    else {
      long long rk = 0;
      if ((!tok.empty() && !parse_int(tok, rk)) || rk < 0 || rk >= (long long)cand.size()) {
        c.fail = true;
        return NaN;
      }
      val = i2s(cand[rk]);
    }
    if (!parse_int(val, q)) q = -1;
  }
  c.ti++;
  c.county = (int)q;
  if (learning(c) && q >= 0) {
    if (fin(c.lat) && fin(c.lon)) {
      int ci = t.csum_idx.insert((uint64_t)q, (int)(t.csum.size() / 3));
      if (3 * ci == (int)t.csum.size())
        for (int k = 0; k < 3; ++k) t.csum.push_back(0.0);
      t.csum[3 * ci] += c.lat;
      t.csum[3 * ci + 1] += c.lon;
      t.csum[3 * ci + 2] += 1;
    }
    to_front(t.mru[st], (int)q, true);
  }
  return (double)q;
}

// Map-template coordinate repeating a decimal coordinate (Wiederholung).
double NumCoderImpl::repeat(RC& c, int f, int src) {
  if (at_stop(c)) { c.stopped = true; g_w339_kind = 3; return NaN; }
  int s = slot_of(c);
  std::string forms[4];
  const std::string* base = c.sv[src];
  if (base) {
    forms[0] = *base;
    std::string t = *base;
    if (t.find('.') != std::string::npos) {
      while (!t.empty() && t.back() == '0') t.pop_back();
      if (!t.empty() && t.back() == '.') t.pop_back();
    }
    forms[1] = t;
    double v = value_of(*base);
    if (fin(v)) {
      char buf[64];
      snprintf(buf, sizeof buf, "%.4f", v);
      forms[2] = buf;
      t = buf;
      while (!t.empty() && t.back() == '0') t.pop_back();
      if (!t.empty() && t.back() == '.') t.pop_back();
      forms[3] = t;
    }
  }
  if (c.mode == ENC) {
    const std::string& str = c.r->values[s];
    std::string tok = "#" + str;
    if (base) {
      if (str == forms[1]) tok.clear();
      else
        for (int k : {0, 2, 3})
          if (!forms[k].empty() && str == forms[k]) { tok = "*" + i2s(k); break; }
    }
    c.r->tokens[c.ti] = tok;
  } else {
    const std::string& tok = c.r->tokens[c.ti];
    std::string str;
    if (!tok.empty() && tok[0] == '#') str = tok.substr(1);
    else if (!base) { c.fail = true; return NaN; }
    else if (tok.empty()) str = forms[1];
    else if (tok.size() == 2 && tok[0] == '*' && tok[1] >= '0' && tok[1] <= '3') str = forms[tok[1] - '0'];
    else { c.fail = true; return NaN; }
    c.r->values[s] = str;
  }
  c.ti++;
  return value_of(c.r->values[s]);
}

double NumCoderImpl::free_tok(RC& c) {
  if (at_stop(c)) { c.stopped = true; g_w339_kind = 4; return NaN; }
  int s = slot_of(c);
  if (c.mode == ENC) c.r->tokens[c.ti] = c.r->values[s];
  else c.r->values[s] = c.r->tokens[c.ti];
  c.ti++;
  return NaN;
}

void NumCoderImpl::finish(RC& c) {
  TypeModel& t = *c.tm;
  if (!c.nb_done) compute_nb(c);
  for (int f = 0; f < F_COUNT; ++f) {
    t.fmt[f] = c.fmt[f];
    t.has_fmt[f] = c.has_fmt[f];
  }
  if (fin(c.lat) && fin(c.lon)) {
    st_lat_sum[c.r->state] += c.lat;
    st_lon_sum[c.r->state] += c.lon;
    st_cnt[c.r->state]++;
    st_pts[c.r->state].push_back({c.r->page, c.lat, c.lon});
  }
  all_lat.push_back(c.lat);
  all_lon.push_back(c.lon);
  for (int f = 0; f < F_COUNT; ++f) all_val.push_back(c.learned[f]);
  if (pv_vals.size() >= 2) {
    std::vector<double>& g = t.growth[c.r->state];
    g.clear();
    // growth at distance d from the end: L(row[end-d]) - L(row[end-d-1]), rows in year order
    for (size_t i = pv_vals.size() - 1; i > 0; --i) g.push_back(L(pv_vals[i]) - L(pv_vals[i - 1]));
  }
  int k = c.r->kind;
  std::vector<int>& E = coded[c.r->state];
  E.push_back(c.r->page);
  E.push_back(k == 0 ? c.r->page : c.county);
  E.push_back(k);
  if (k == 0) { county_list[c.r->state].push_back(c.r->page); county_rec.insert((uint64_t)(int64_t)c.r->page, (int)all_lat.size() - 1); }
}

bool NumCoderImpl::begin(RC& c, CodeRec& r, Mode mode) {
  if (r.kind < 0 || r.kind > 7 || r.state < 0 || r.state > 51) return false;
  c.mode = mode;
  c.r = &r;
  c.tm = &tm[r.kind];
  make_plan(r.labels, r.years, r.kind, c.pslot, c.pfield);
  size_t nt = c.pslot.size();
  if (mode == ENC) {
    if (r.values.size() != r.labels.size()) return false;
    r.tokens.assign(nt, std::string());
  } else {
    if (mode == DEC && r.tokens.size() != nt) return false;
    r.values.assign(r.labels.size(), std::string());
  }
  for (int f = 0; f < F_COUNT; ++f) {
    c.v[f] = NaN;
    c.sv[f] = nullptr;
    c.fmt[f] = c.tm->fmt[f];
    c.has_fmt[f] = c.tm->has_fmt[f];
    c.learned[f] = NaN;
  }
  return true;
}

bool NumCoderImpl::run(CodeRec& r, Mode mode) {
  RC c;
  if (!begin(c, r, mode)) return false;
  pv_vals.clear();
  loop(c);
  if (c.fail || c.i != c.pslot.size()) return false;
  // population rows in year order for the growth list: the plan codes them sorted by
  // (year, slot) from the last backwards, so year order is the reverse of the coding order
  pv_vals.assign(c.pv_rows.rbegin(), c.pv_rows.rend());
  finish(c);
  return true;
}

void NumCoderImpl::pre_begin(const CodeRec& r) {
  pre_.reset(new RC);
  pre_->own = r;
  if (!begin(*pre_, pre_->own, PRE)) { pre_->fail = true; return; }
  pv_save_ = pre_->tm->m[M_PV];
  nb_save_ = all_nb;
  nb_size_save_ = all_nb_size;
  nbl_ = all_nb_lat;
  nbo_ = all_nb_lon;
}

PreviewResult NumCoderImpl::pre_at(int i, const std::vector<std::string>& tokens) {
  pr_ = PreviewResult();
  g_w339_kind = g_w339_flags = 0;
  g_w403_sr = g_w403_gsr = 0.0;
  g_w403_zflags = 0;
  if (!pre_ || pre_->fail) return pr_;
  RC& c = *pre_;
  for (size_t k = c.own.tokens.size(); k < tokens.size(); ++k) c.own.tokens.push_back(tokens[k]);
  c.stop = i;
  c.stopped = false;
  c.pr = &pr_;
  loop(c);
  return pr_;
}

const std::vector<std::string>& NumCoderImpl::pre_values() const {
  static const std::vector<std::string> none;
  return pre_ ? pre_->own.values : none;
}

void NumCoderImpl::pre_end() {
  if (!pre_) return;
  if (pre_->tm) {
    pre_->tm->m[M_PV] = pv_save_;
    all_nb = nb_save_;
    all_nb_size = nb_size_save_;
    all_nb_lat = nbl_;
    all_nb_lon = nbo_;
  }
  pre_.reset();
}

void NumCoderImpl::loop(RC& c) {
  CodeRec& r = *c.r;
  Mode mode = c.mode;
  size_t nt = c.pslot.size();
  TypeModel& t = *c.tm;
  std::vector<double>& pv_rows = c.pv_rows;
  int st = r.state;
  auto V = [&](int f) { return c.v[f]; };
  auto lpop = [&]() { return L(c.pop); };
  double& Lm = c.Lm;
  double& L2 = c.L2;
  double& T = c.T;
  (void)mode;
  for (; c.i < nt && !c.stopped && !c.fail; ++c.i) {
    size_t i = c.i;
    if (c.mode == PRE && (int)c.ti > c.stop) break;
    int f = c.pfield[i];
    // the neighbour set follows the coordinates
    bool after_coords = f == -1 || f == F_KREIS || f >= F_TOT_KM;
    if (f == F_LAT_D || f == F_LAT_M || f == F_LAT_S || f == F_LON_D || f == F_LON_M || f == F_LON_S || f == F_MLAT || f == F_MLON || f == F_LAT || f == F_LON) after_coords = false;
    if (f == F_POP_I || f == F_POP || f == F_PV) after_coords = false;
    if (after_coords && !c.nb_done) compute_nb(c);
    double v = NaN;
    // table-driven rules (with the field's own branch as fallback where fb is set)
    {
      const RDesc* d = nullptr;
      for (const RDesc& x : kRDesc)
        if (x.field == f && (x.kinds & (r.kind == 0 ? 1 : 2))) { d = &x; break; }
      if (d) {
        double pr = eval(c, d->code);
        if (fin(pr) || !d->fb) {
          v = rule(c, f, pr, d->step1 ? 1 : 0, d->rounded);
          goto have_value;
        }
      }
    }
    switch (f) {
      case -1: v = free_tok(c); break;
      case F_POP_I:
        v = cont(c, f, M_POP, {}, T_LOG1P, 0, 0, G_NONE, NaN, false, NaN);
        break;
      case F_POP:  // POP_I unknown
        v = cont(c, f, M_POP, {}, T_LOG1P, 0, 0, G_NONE, NaN, false, NaN);
        break;
      case F_PV: {
        int s = c.pslot[c.ti];
        int year = r.years[s];
        double popk = fin(c.v[F_POP]) ? c.v[F_POP] : c.v[F_POP_I];
        if (year == 2000 && fin(popk)) v = rule(c, f, popk, 1, false);
        else {
          size_t dist = pv_rows.size();
          double later = pv_rows.empty() ? NaN : pv_rows.back();
          const std::vector<double>& g = t.growth[st];
          double gr = dist >= 1 && dist - 1 < g.size() ? g[dist - 1] : NaN;
          bool hasg = fin(gr);
          v = cont(c, f, M_PV, {L(later), hasg ? gr : 0.0, hasg ? 1.0 : 0.0, (double)dist / 10},
                   T_LOG1P, 0, 0, G_NONE, NaN, false, NaN);
        }
        if (c.stopped || c.fail) break;
        pv_rows.push_back(v);
        break;
      }
      case F_LAT:
      case F_LON:
      case F_MLAT:
      case F_MLON: {
        bool is_lat = f == F_LAT || f == F_MLAT;
        bool rep = (f == F_MLAT && c.sv[F_LAT]) || (f == F_MLON && c.sv[F_LON]);
        if (rep) { v = repeat(c, f, f == F_MLAT ? F_LAT : F_LON); break; }
        // Decision (w112): replace M_LAT/M_LON ridge+EMA with nearest-page-index coordinate in
        // the same state across all already-coded kinds (fallback to state mean); avoids EMA
        // offset decay during same-state runs and exploits similarity-clustered page order.
        double est = st_cnt[st] ? (is_lat ? st_lat_sum[st] : st_lon_sum[st]) / st_cnt[st]
                                : (is_lat ? 39.0 : -95.0);
        int best_d = 1000000000;
        for (const auto& pt : st_pts[st]) {
          int d = std::abs(pt.page - r.page);
          if (d < best_d) { best_d = d; est = is_lat ? pt.lat : pt.lon; }
        }
        NumEst e;
        e.kind = K_CONT;
        e.est = est;
        e.g = G_NONE;
        e.N = NaN;
        e.special = NaN;
        c.cur_sv = best_d <= 3 ? 0.06 : best_d <= 20 ? 0.12 : best_d <= 200 ? 0.25 : 0.60;
        c.cur_vlo = -1e15;
        c.cur_vhi = 1e15;
        c.cur_zflags = 0;
        v = numtok(c, f, e);
        if (c.stopped || c.fail) break;
        if (is_lat) c.lat = v; else c.lon = v;
        break;
      }
      case F_LAT_D: case F_LAT_M: case F_LAT_S: case F_LON_D: case F_LON_M: case F_LON_S: {
        bool la = f <= F_LAT_S;
        double a = la ? (fin(c.v[F_LAT]) ? c.v[F_LAT] : c.v[F_MLAT])
                      : (fin(c.v[F_LON]) ? c.v[F_LON] : c.v[F_MLON]);
        a = std::fabs(a);
        double deg = std::floor(a), fr = a - deg;
        double mn = std::floor(fr * 60);
        double sc = std::min(std::round(fr * 3600 - mn * 60), 59.0);
        int k = (f - F_LAT_D) % 3;
        v = rule(c, f, k == 0 ? deg : k == 1 ? mn : sc, 1, false);
        break;
      }
      case F_KREIS: v = kreis(c); break;
      // ---------------- geography
      case F_TOT_KM:  // County records, or places without land area
        v = cont(c, f, r.kind == 0 ? M_TOTKM_C : M_TOTKM_FB, {lpop()}, T_LOG1P, 0, 0, G_NONE, NaN,
                 false, NaN);
        break;
      case F_WAT_PCT:
      case F_WAT_PCT2: {
        double feat = r.kind == 0 ? L(c.v[F_TOT_KM]) : L(Lm);
        v = cont(c, f, M_WAT, {feat}, T_LOGIT, 0, 0, G_NONE, NaN, true, NaN);
        if (c.stopped || c.fail) break;
        if (r.kind != 0) {
          double p = fin(v) ? v : 0;
          if (fin(Lm) && p < 100) T = Lm / (1 - p / 100);
        }
        break;
      }
      case F_DENS_KM:  // places without a usable land area: fallback model
      case F_DENS_MI: {  // places
        bool km = f == F_DENS_KM;
        v = cont(c, f, km ? M_DENSKM_FB : M_DENSMI, {lpop()}, T_LOG1P, 0, 0, G_NONE, NaN, false, NaN);
        if (c.stopped || c.fail) break;
        if (fin(v) && v > 0 && fin(c.pop)) {
          Lm = km ? c.pop / v / kK : c.pop / v;
          L2 = round_dec(Lm, 2);
          T = Lm;
        }
        break;
      }
      // ---------------- the rest
      case F_HU: {
        double hh = fin(V(F_HH)) ? V(F_HH) : V(F_HH2);
        Fv fe;
        feats(c, kFsHU, f, fe);
        if (fin(hh) && hh != 0) v = cont(c, f, M_HU, fe, T_HU, 0, hh, G_NONE, NaN, false, NaN);
        else v = cont(c, f, M_HU_FB, fe, T_LOG1P, 0, 0, G_NONE, NaN, false, NaN);
        break;
      }
      case F_R6:
      case F_A4: {
        bool race = f == F_R6;
        double sum = race ? c.race_sum : c.age_sum, cnt = race ? c.race_cnt : c.age_cnt;
        bool allc = race ? c.race_allc : c.age_allc;
        double q = c.has_fmt[f] ? step_of(c.fmt[f]) : 0.01;
        double p;
        if (fin(c.pop) && c.pop > 0 && allc && 100 / c.pop > q) p = 100 * (c.pop - cnt) / c.pop;
        else p = 100 - sum;
        v = rule(c, f, p, 0, true);
        break;
      }
      case F_HH_NF: {
        double hh = fin(V(F_HH)) ? V(F_HH) : V(F_HH2);
        Fv fe;
        feats(c, kFsHHNF, f, fe);
        double special = NaN, toff = 0;
        if (fin(hh) && hh > 0 && fin(V(F_FAM))) {
          double sp = 100 * (1 - V(F_FAM) / hh);
          double q = c.has_fmt[f] ? step_of(c.fmt[f]) : 0.1;
          if (!(100 / hh > q)) sp = rint_even(sp / q) * q;
          special = sp;
          toff = tr_fwd(T_LOGIT, sp, 0);
        }
        v = cont(c, f, M_HH_NF, fe, T_LOGIT, toff, 0, G_P, hh, false, special);
        break;
      }
      case F_HHS: {
        double hh = fin(V(F_HH)) ? V(F_HH) : V(F_HH2);
        double special = NaN, toff = 0;
        if (fin(hh) && hh > 0 && fin(c.pop)) {
          special = round_dec(c.pop / hh, 2);
          toff = dm::log(std::max(c.pop / hh, 1e-9));
        }
        Fv fe;
        feats(c, kFsHHS, f, fe);
        v = cont(c, f, M_HHS, fe, T_LOG, toff, 0, G_R, hh, false, special);
        break;
      }
      case F_FS: {
        double hh = fin(V(F_HH)) ? V(F_HH) : V(F_HH2);
        double fam = V(F_FAM);
        double pih = NaN;
        if (fin(V(F_HHS)) && fin(hh)) {
          double sp = fin(c.pop) && hh > 0 ? round_dec(c.pop / hh, 2) : NaN;
          pih = (fin(sp) && V(F_HHS) == sp) ? c.pop : V(F_HHS) * hh;
        }
        double bound = NaN, nonfam_o = NaN;
        if (fin(pih) && fin(fam) && fam > 0 && fin(hh) && fin(V(F_HH_IND))) {
          double one = rint_even(V(F_HH_IND) * hh / 100);
          nonfam_o = hh - fam - one;
          bound = (pih - one - 2 * nonfam_o) / fam;
        }
        if (fin(bound) && bound > 0.5) {
          v = cont(c, f, M_FS2,
                   {nonfam_o / fam, 1 / fam, V(F_HH_KID), V(F_HH_FEM), V(F_HH_65), V(F_HH_MAR),
                    V(F_HH_IND), V(F_HHS), lpop()},
                   T_ID, bound, 0, G_R, fam, false, NaN);
        } else {
          double toff = fin(V(F_HHS)) ? dm::log(std::max(V(F_HHS), 1e-9)) + 0.2 : 0;
          v = cont(c, f, M_FS1,
                   {fin(hh) && fin(fam) && fam > 0 ? L(hh / fam) : NaN, Lg(V(F_HH_KID)), lpop(),
                    Lg(V(F_HH_FEM)), NaN, 0.0},
                   T_LOG, toff, 0, G_R, fam, false, NaN);
        }
        break;
      }
      case F_MED: {
        double a[5] = {V(F_A0), V(F_A1), V(F_A2), V(F_A3), V(F_A4)};
        bool all = true;
        for (double x : a) all = all && fin(x);
        double mi = NaN, mq = NaN, u = NaN;
        int br = -1;
        if (all) {
          static const double bnd[6] = {0, 18, 25, 45, 65, 90};
          double cum[6] = {0};
          for (int k = 0; k < 5; ++k) cum[k + 1] = cum[k] + a[k];
          for (int k = 0; k < 5; ++k)
            if (cum[k + 1] >= 50 && a[k] > 0) {
              u = (50 - cum[k]) / a[k];
              mi = bnd[k] + u * (bnd[k + 1] - bnd[k]);
              br = k;
              // quadratic through three neighbouring cumulative points
              int j = std::min(std::max(k - 1, 0), 3);
              double x0 = cum[j], x1 = cum[j + 1], x2 = cum[j + 2];
              double y0 = bnd[j], y1 = bnd[j + 1], y2 = bnd[j + 2];
              if (x0 != x1 && x1 != x2 && x0 != x2)
                mq = y0 * (50 - x1) * (50 - x2) / ((x0 - x1) * (x0 - x2)) +
                     y1 * (50 - x0) * (50 - x2) / ((x1 - x0) * (x1 - x2)) +
                     y2 * (50 - x0) * (50 - x1) / ((x2 - x0) * (x2 - x1));
              break;
            }
        }
        Fv fe;
        bool two = fin(mi);
        if (two) fe = {fin(mq) ? mq - mi : NaN, u, u * u, mi, br == 1 ? 1.0 : 0.0, br == 3 ? 1.0 : 0.0};
        else fe = {mi, mq};
        for (double x : a) fe.push_back(Lg(x));
        fe.push_back(L(V(F_HHS)));
        fe.push_back(Lg(V(F_HH_65)));
        v = cont(c, f, two ? M_MED2 : M_MED1, fe, T_ID, two ? mi : 0, 0, G_NONE, NaN, false, NaN);
        break;
      }
      case F_M18: {
        double adults = fin(c.pop) && fin(V(F_A0)) ? rint_even(c.pop - c.pop * V(F_A0) / 100) : NaN;
        double toff = fin(V(F_M100)) ? dm::log(std::max(V(F_M100), 1e-9)) : 0;
        Fv fe;
        feats(c, kFsM18, f, fe);
        v = cont(c, f, M_M18, fe, T_LOG, toff, 0, G_M, adults, false, NaN);
        break;
      }
      case F_INC_PC: case F_INC_HH: case F_INC_FAM: case F_INC_M: case F_INC_F: {
        Fv fe;
        feats(c, kFsINC, f, fe);
        v = income(c, f, (ModelId)(M_INC_PC + (f - F_INC_PC)), fe);
        break;
      }
      default: {
        if (f < 0) { v = free_tok(c); break; }
        const CDesc* d = cdesc(f);
        if (!d) { v = free_tok(c); break; }
        Fv fe;
        feats(c, d->fs, f, fe);
        double hh = fin(V(F_HH)) ? V(F_HH) : V(F_HH2);
        double N = d->nsrc == 1 ? c.pop : d->nsrc == 2 ? hh
                   : d->nsrc == 3 ? (fin(c.pop) ? std::floor(c.pop) : NaN) : NaN;
        double toff = f == F_HH ? L(c.pop) : f == F_FAM ? L(hh) : 0;
        double aux = 0;
        if (d->tr == T_STICK) {
          if (f >= F_R1 && f <= F_R5) aux = std::max(0.0, 100.0 - c.race_sum);
          else if (f >= F_A1 && f <= F_A3) aux = std::max(0.0, 100.0 - c.age_sum);
          else if (f == F_HH_MAR) aux = (fin(hh) && hh > 0 && fin(V(F_FAM))) ? std::min(100.0, 100.0 * V(F_FAM) / hh) : 100.0;
          else if (f == F_HH_FEM) {
            double fp = (fin(hh) && hh > 0 && fin(V(F_FAM))) ? std::min(100.0, 100.0 * V(F_FAM) / hh) : 100.0;
            aux = fin(V(F_HH_MAR)) ? std::max(0.0, fp - V(F_HH_MAR)) : fp;
          } else if (f == F_HH_IND) aux = fin(V(F_HH_NF)) ? std::max(0.0, V(F_HH_NF)) : 100.0;
          else if (f == F_HH_65) aux = fin(V(F_HH_IND)) ? std::max(0.0, V(F_HH_IND)) : 100.0;
          fe.push_back(L(aux));
        }
        v = cont(c, f, (ModelId)d->model, fe, (Tr)d->tr, toff, aux, (Grid)d->grid, N, d->zero, NaN);
        if (c.stopped || c.fail) break;
        // remainder accumulators for R6 / A4
        bool race = f >= F_R0 && f <= F_R5, age = f >= F_A0 && f <= F_A3;
        if (race || age) {
          double q = c.has_fmt[f] ? step_of(c.fmt[f]) : race ? 0.01 : 0.1;
          double& sum = race ? c.race_sum : c.age_sum;
          double& cnt = race ? c.race_cnt : c.age_cnt;
          bool& allc = race ? c.race_allc : c.age_allc;
          if (fin(v)) {
            sum += v;
            if (fin(c.pop) && c.pop > 0 && 100 / c.pop > q) cnt += rint_even(v * c.pop / 100);
            else allc = false;
          } else allc = false;
        }
        break;
      }
    }
  have_value:
    if (c.stopped || c.fail) break;
    if (f >= 0) {
      c.v[f] = v;
      c.sv[f] = &r.values[c.pslot[i]];
      if (f == F_POP_I || f == F_POP) c.pop = fin(c.v[F_POP]) ? c.v[F_POP] : c.v[F_POP_I];
    }
  }
}

// ------------------------------------------------------------ public wrappers
void token_plan(const CodeRec& r, std::vector<int>& slot_of_token, std::vector<int>& label_of_token) {
  std::vector<int> pf;
  make_plan(r.labels, r.years, r.kind, slot_of_token, pf);
  label_of_token.resize(pf.size());
  for (size_t i = 0; i < pf.size(); ++i) label_of_token[i] = pf[i] < 0 ? 0 : pf[i];
}

NumCoder::NumCoder() : p_(new NumCoderImpl) {}
void NumCoder::Release() { p_.reset(); }
#ifdef CENSUS_STATS
// Debug statistics (build with -DCENSUS_STATS, run with CENSUS_NC_STATS=1): per field token
// count, bytes, escapes (encoder only). Not in the shipping build.
static long g_tok[F_COUNT + 1], g_bytes[F_COUNT + 1], g_esc[F_COUNT + 1];
static bool g_stats = getenv("CENSUS_NC_STATS") != nullptr;
NumCoder::~NumCoder() {
  if (!g_stats) return;
  bool any = false;
  for (int f = 0; f <= F_COUNT; ++f) any = any || g_tok[f];
  if (!any) return;
  for (int f = 0; f <= F_COUNT; ++f)
    if (g_tok[f])
      fprintf(stderr, "  field %-8s tokens %7ld bytes %8ld (%.2f/tok) escapes %6ld\n",
              f == F_COUNT ? "free" : kFieldNames[f], g_tok[f], g_bytes[f],
              (double)g_bytes[f] / g_tok[f], g_esc[f]);
  memset(g_tok, 0, sizeof g_tok);
  memset(g_bytes, 0, sizeof g_bytes);
  memset(g_esc, 0, sizeof g_esc);
}
#else
NumCoder::~NumCoder() {}
#endif
bool NumCoder::code(CodeRec& r, bool enc) {
  bool ok = p_->run(r, enc ? ENC : DEC);
#ifdef CENSUS_STATS
  if (ok && enc && g_stats) {
    std::vector<int> so, lo;
    std::vector<int> sl, pf;
    make_plan(r.labels, r.years, r.kind, sl, pf);
    for (size_t i = 0; i < pf.size(); ++i) {
      int f = pf[i] < 0 ? F_COUNT : pf[i];
      g_tok[f]++;
      g_bytes[f] += (long)r.tokens[i].size() + 1;
      if (pf[i] >= 0 && r.tokens[i].find('#') != std::string::npos) g_esc[f]++;
    }
  }
#endif
  return ok;
}
void NumCoder::preview_begin(const CodeRec& r) { p_->pre_begin(r); }
PreviewResult NumCoder::preview_at(int i, const std::vector<std::string>& tokens) {
  return p_->pre_at(i, tokens);
}
const std::vector<std::string>& NumCoder::preview_values() const { return p_->pre_values(); }
void NumCoder::preview_end() { p_->pre_end(); }

}  // namespace detail
}  // namespace census
