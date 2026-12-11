// stages.cpp - adaptive depth, Bayesian term, SSE, blend.  Island unit
// (precise FP, no contraction).
#include "stages.h"

#include <cstdlib>
#include <cstring>

#include "detmath.h"
#include "mixer.h"
#include "sigmoid.h"

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace neif {
namespace pred {

using namespace simd;

// ------------------------------------------------------------ adaptive depth

PRED_COLD AdaptiveDepth::AdaptiveDepth() {
  std::memset(w_, 0, sizeof(w_));
  std::memset(g2_, 0, sizeof(g2_));
  std::memset(f_, 0, sizeof(f_));
}

float AdaptiveDepth::Predict(const float* f) {
  std::memcpy(f_, f, kFeatures * sizeof(float));
  // one 8-lane accumulator, multiply then add (no fusion), fixed tree
  V8 acc = Zero();
  for (int j = 0; j < kFeatures; j += 8) acc = Add(acc, Mul(Load(w_ + j), Load(f_ + j)));
  float z = HSum(acc);
  z = z > 30.0f ? 30.0f : (z < -30.0f ? -30.0f : z);
  z_ = z;
  p_ = 1.0f / (1.0f + dm::ExpF(-z));
  return z;
}

void AdaptiveDepth::Update(int bit) {
  float err = p_ - (float)bit;
  const V8 ev = Set1(err), lr = Set1(0.01f), eps = Set1(1e-8f);
  for (int j = 0; j < kFeatures; j += 8) {
    V8 g = Mul(ev, Load(f_ + j));
    V8 a = Add(Load(g2_ + j), Mul(g, g));
    Store(g2_ + j, a);
    V8 step = Div(Mul(lr, g), Add(Sqrt(a), eps));
    Store(w_ + j, Sub(Load(w_ + j), step));
  }
}

// ------------------------------------------------------------- Bayesian term

PRED_COLD BayesTerm::BayesTerm() {
  for (int k = 0; k < 4; k++) {
    wk_[k] = 0.25;  // softmax of four zero log-weights
    pk_[k] = 0.5;
  }
}

float BayesTerm::Predict(const float st[4]) {
  alignas(32) float v[8] = {st[0], st[1], st[2], st[3], 0, 0, 0, 0};
  alignas(32) float p[8];
  Store(p, Logistic8(Load(v)));
  double pm = 0.0;
  for (int k = 0; k < 4; k++) {
    double q = (double)p[k];
    q = q < 1e-6 ? 1e-6 : (q > 1.0 - 1e-6 ? 1.0 - 1e-6 : q);
    pk_[k] = q;
    pm += wk_[k] * q;
  }
  pm = pm < 1e-6 ? 1e-6 : (pm > 1.0 - 1e-6 ? 1.0 - 1e-6 : pm);
  s_ = (float)dm::Log(pm / (1.0 - pm));
  return w_ * s_;
}

void BayesTerm::Update(float e, int bit, uint64_t main_steps) {
  float lr0 = (0.0003f * StairDecayUnscaled(main_steps)) * 5.0f;
  w_ = w_ - ((lr0 * 8.0f) * e) * s_;
  double sum = 0.0;
  for (int k = 0; k < 4; k++) {
    wk_[k] *= bit ? pk_[k] : 1.0 - pk_[k];
    sum += wk_[k];
  }
  for (int k = 0; k < 4; k++) wk_[k] = 0.99 * (wk_[k] / sum) + 0.01 / 4.0;
}

// ------------------------------------------------------------------ the SSE

int16_t Sse::stretch_[32768];
int16_t Sse::squash_[32768];
bool Sse::tables_ = false;

namespace {
constexpr int kM1 = 4 * 256 * 8 * 79;
constexpr int kM2 = 3 * 2 * 256 * 256;
constexpr int kW1 = 16384 + 7649, kW2 = 16384 + 2561;  // initial mixer weights

// 79-class reduction of the partial byte (spec does not give it).  Decision:
// the first five bit positions (j < 32, 31 values) exact; for bit positions
// 5, 6, 7 the top four known bits (16 classes each): 31 + 48 = 79.
inline int Red79(int j) {
  if (j < 32) return j - 1;
  int k = j < 64 ? 5 : (j < 128 ? 6 : 7);
  return 31 + (k - 5) * 16 + ((j >> (k - 4)) & 15);
}
inline int Clamp15(int v) { return v < 1 ? 1 : (v > 32767 ? 32767 : v); }
// symmetric rounding division by 2^s
inline int64_t RShiftSym(int64_t v, int s) {
  int64_t h = (int64_t)1 << (s - 1);
  return v >= 0 ? (v + h) >> s : -((-v + h) >> s);
}
inline int Class3(int q) { return q == 0 ? 0 : (q == 15 ? 2 : 1); }
inline int Class4(int q) { return q == 0 ? 0 : (q == 15 ? 3 : (q < 8 ? 1 : 2)); }
}  // namespace

PRED_COLD void Sse::InitTables() {
  if (tables_) return;
  // Decision (spec: "32,768-entry tables in a base-2 log-odds scale mapped
  // onto 15 bits"): s = 16384 + 1024*log2(p/(32768-p)), i.e. 1024 steps per
  // bit of log-odds, so the probabilities 1..32767 map to about 1024..31744.
  for (int s = 0; s < 32768; s++) {
    double x = (double)(s - 16384) / 1024.0;
    double p = 32768.0 / (1.0 + dm::Exp2(-x));
    int v = (int)(p + 0.5);
    squash_[s] = (int16_t)Clamp15(v);
  }
  stretch_[0] = 1;
  for (int p = 1; p < 32768; p++) {
    double x = dm::Log2((double)p / (32768.0 - (double)p));
    double s = 16384.0 + 1024.0 * x;
    int v = (int)(s < 0 ? s - 0.5 : s + 0.5);
    stretch_[p] = (int16_t)Clamp15(v);
  }
  tables_ = true;
}

PRED_COLD Sse::Sse() {
  InitTables();
  t1_.Init(3 * 4 * 256);
  t2_.Init(3 * 4 * 256);
  m1_.Reserve((size_t)kM1 * sizeof(int32_t));
  m2_.Reserve((size_t)kM2 * sizeof(int32_t));
}

PRED_COLD Sse::~Sse() {}

// First use of a row: its initial knots (base + step*k for k < 7); slot 7 = 1
// marks the row as initialised.
static inline uint16_t* SseRow(uint16_t* row, int base, int step) {
  if (__builtin_expect(row[7] == 0, 0)) {
    for (int k = 0; k < 7; k++) row[k] = (uint16_t)(base + step * k);
    row[7] = 1;
  }
  return row;
}

int Sse::Extrap(int s, int c) {
  int64_t d = (int64_t)(s - 16384) * c;
  int v = 16384 + (int)RShiftSym(d, 13);
  return Clamp15(v);
}

static inline int Interp(const uint16_t* row, int in, int* k, int* fr) {
  int pos = in * 6;
  *k = pos >> 15;
  *fr = pos & 32767;
  int v = (int)(((int64_t)row[*k] * (32768 - *fr) + (int64_t)row[*k + 1] * *fr) >> 15) - 8192;
  return Clamp15(v);
}

float Sse::Predict(float p1) {
  int in = 1 + (int)((1.0f - p1) * 32766.0f);
  in = Clamp15(in);
  int q = in >> 11;
  int c3 = Class3(q), c4 = Class4(q);
  int st = stretch_[in];

  // NOT the spec (spec: the low 4 bits of the flag history).  Hill-climb w003:
  // with EndMix behind the SSE, 2 flag bits cost 0.004% (3 bits: 0.000%) and
  // quarter the two tables (100.7 MB -> 25.2 MB of address space); that pays
  // for EndMix's tables.
  const int bctx = (c3 * 4 + (int)(ffl_ & 3)) * 256 + pc_;
  r1_ = t1_.Row(bctx, j_);
  r2_ = t2_.Row(bctx, j_ - 1);
  im1_ = (uint32_t)(((c4 * 256 + (int)(ffl_ & 255)) * 8 + (pc_ >> 5)) * 79 + Red79(j_));
  im2_ = (uint32_t)(((c3 * 2 + (int)(ffl_ & 1)) * 256 + pc_) * 256 + j_);

  // stage one
  int a1 = squash_[Extrap(st, 10240)];
  v1_ = Interp(SseRow(r1_, 8192, 5461), a1, &k1_, &f1_);
  x1_ = Extrap(st, 7935);
  y1_ = Extrap(stretch_[v1_], 9592);
  mo1_ = Clamp15(x1_ + (int)RShiftSym((int64_t)(kW1 + m1_.As<int32_t>()[im1_] - 16384) * (y1_ - x1_), 15));
  int s1 = Extrap(mo1_, 8092);
  // stage two
  int a2 = squash_[Extrap(st, 8200)];
  v2_ = Interp(SseRow(r2_, 12288, 4096), a2, &k2_, &f2_);
  x2_ = s1;
  y2_ = Extrap(stretch_[v2_], 7677);
  mo2_ = Clamp15(x2_ + (int)RShiftSym((int64_t)(kW2 + m2_.As<int32_t>()[im2_] - 16384) * (y2_ - x2_), 15));
  int est = squash_[Extrap(mo2_, 8202)];
  return 1.0f - (float)(est - 1) / 32766.0f;
}

static inline void TableUpdate(uint16_t* row, int k, int v, int rate, int bit) {
  // p' = p*(1-rate) + rate*[bit==0]  (15-bit units, rounded)
  int nv = v - (int)(((int64_t)v * rate + 16384) >> 15) + (bit ? 0 : rate);
  int d = nv - v;
  int a = row[k] + d, b = row[k + 1] + d;
  row[k] = (uint16_t)(a < 0 ? 0 : (a > 65535 ? 65535 : a));
  row[k + 1] = (uint16_t)(b < 0 ? 0 : (b > 65535 ? 65535 : b));
}

// *d is the weight's offset from its initial value w0.
static inline void MixUpdate(int32_t* d, int w0, int mo, int x, int y, int k, int bit) {
  int target = bit ? 0 : 32768;
  int err = target - Sse::Squash(mo);
  int64_t t = RShiftSym((int64_t)err * (y - x), 15);
  int nw = w0 + *d + (int)RShiftSym(t * k, 15);
  // Decision: keep the mixing fraction in [-0.5, 1.0].
  nw = nw < 0 ? 0 : (nw > 49152 ? 49152 : nw);
  *d = nw - w0;
}

void Sse::Update(int bit) {
  TableUpdate(r1_, k1_, v1_, 106, bit);
  TableUpdate(r2_, k2_, v2_, 127, bit);
  MixUpdate(&m1_.As<int32_t>()[im1_], kW1, mo1_, x1_, y1_, 6202, bit);
  MixUpdate(&m2_.As<int32_t>()[im2_], kW2, mo2_, x2_, y2_, 8320, bit);
  Advance(bit);
}

void Sse::ContextOnly(int bit) { Advance(bit); }

void Sse::Advance(int bit) {
  j_ = j_ * 2 + bit;
  if (j_ >= 256) {
    int c = j_ - 256;
    // Decision: the flag shifted in is that of the byte just completed.
    ffl_ = (ffl_ << 1) | (c >= 0x40 ? 1u : 0u);
    pc_ = c;
    j_ = 1;
  }
}

// ------------------------------------------------------------------- blend

float SseBlend(float p_sse, float z) {
  double p = (double)p_sse;
  p = p < 1e-6 ? 1e-6 : (p > 1.0 - 1e-6 ? 1.0 - 1e-6 : p);
  double l = dm::Log(p / (1.0 - p));
  double t = 0.4 * l + 0.6 * (double)z;
  return (float)dm::Logistic(t);
}

// ------------------------------------------------------------------ EndMix

namespace {
constexpr double kEmRange = 9.0;
constexpr double kEmRate = 0.004;
constexpr double kEmLr = 0.0001;
constexpr double kP22 = 4194304.0;
inline double ClampD(double v, double a) { return v > a ? a : (v < -a ? -a : v); }
}  // namespace

PRED_COLD EndMix::EndMix() {
  apm_[0].Reserve((size_t)(8u << 16));
  apm_[1].Reserve((size_t)(4u << 15));
  apm_[2].Reserve((size_t)(256u << 8));
  apm_[3].Reserve((size_t)(8u * 20 * 256));
  for (int k = 0; k < kKnots; k++) {
    double p = dm::Logistic((double)(k - kNB / 2) * (2.0 * kEmRange / kNB));
    init_[k] = (uint32_t)(p * kP22) << 10;
  }
  for (int n = 0; n < 256; n++) {
    double r = 1.0 / ((double)n + 1.5);
    recip_[n] = r > kEmRate ? r : kEmRate;
  }
  static const double w0[kIn] = {0.0, 0.7, 0.0, 0.0, 0.0, 0.07, 0.07, 0.07, 0.07};
  for (int i = 0; i < kIn; i++) {
    for (int r = 0; r < 8; r++) w_bp_[r][i] = w0[i];
    for (int r = 0; r < 128; r++) w_ec_[r][i] = w0[i];
  }
}

double EndMix::ApmPredict(Apm& a, uint32_t ctx, double pos) {
  int32_t& e = a.idx.As<int32_t>()[ctx];
  if (__builtin_expect(e == 0, 0)) {
    e = ++a.n;
    uint32_t* r = a.mem.As<uint32_t>() + (size_t)(e - 1) * kKnots;
    for (int k = 0; k < kKnots; k++) r[k] = init_[k];
    if (a.n == 20972) a.mem.AdviseHuge();  // 2 MB of rows in use
  }
  uint32_t* row = a.mem.As<uint32_t>() + (size_t)(e - 1) * kKnots;
  int lo = (int)pos;
  double w = pos - (double)lo;
  a.row = row + lo;
  a.lo = lo;
  a.w = w;
  double p = ((double)(row[lo] >> 10) * (1.0 - w) + (double)(row[lo + 1] >> 10) * w) * (1.0 / kP22);
  p = p < 1e-6 ? 1e-6 : (p > 1.0 - 1e-6 ? 1.0 - 1e-6 : p);
  return dm::LogOdds(p);
}

void EndMix::ApmUpdate(Apm& a, int bit) {
  for (int k = 0; k < 2; k++) {
    double ww = k ? a.w : 1.0 - a.w;
    uint32_t e = a.row[k];
    uint32_t n = e & 1023;
    int32_t p = (int32_t)(e >> 10);
    double f = ww > 0.5 ? 1.0 : ww * 2.0;
    double d = ((double)bit - (double)p * (1.0 / kP22)) * recip_[n] * f;
    p += (int32_t)(d * kP22);
    p = p < 1 ? 1 : (p > 4194303 ? 4194303 : p);
    if (n < 255) n++;
    a.row[k] = ((uint32_t)p << 10) | n;
  }
}

float EndMix::Predict(float z, float p_sse, float adz, float aux, float ppmd, uint32_t wf) {
  double ps = (double)p_sse;
  ps = ps < 1e-6 ? 1e-6 : (ps > 1.0 - 1e-6 ? 1.0 - 1e-6 : ps);
  double zd = (double)z;
  if (!(zd == zd)) zd = 0.0;
  // cost classes: cur < 0.1 / 1 / 3 bits so far in this byte
  const int cur = Cur();
  const uint32_t ec = prev_ * 4 + (uint32_t)cur;
  double pos = (ClampD(zd, kEmRange - 1e-6) + kEmRange) * ((double)kNB / (2.0 * kEmRange));
  double pq = (double)ppmd + 10.0;
  int pb = pq > 0.0 ? (pq < 20.0 ? (int)pq : 19) : 0;  // NaN -> 0
  x_[0] = ClampD(zd, 16.0);
  x_[1] = dm::LogOdds(ps);
  x_[2] = ClampD((double)adz, 16.0);
  x_[3] = ClampD((double)aux, 16.0);
  x_[4] = ClampD((double)ppmd, 16.0);
  if (!(x_[4] == x_[4])) x_[4] = 0.0;
  // ec8: the previous byte's cost reduced to "cheap (< 2 bits) or not" for
  // the two large tables (the full 16-state context is worth 0.01% more and
  // doubles them).
  const uint32_t ec8 = (prev_ >= 2 ? 4u : 0u) + (uint32_t)cur;
  x_[5] = ApmPredict(apm_[0], (ec8 << 16) | ((uint32_t)c1_ << 8) | (uint32_t)j_, pos);
  x_[6] = ApmPredict(apm_[1], ((uint32_t)cur << 15) | (wf & 32767u), pos);
  x_[7] = ApmPredict(apm_[2], ((miss_ & 255u) << 8) | (uint32_t)j_, pos);
  x_[8] = ApmPredict(apm_[3], ((ec8 * 20 + (uint32_t)pb) << 8) | (uint32_t)j_, pos);
  r1_ = w_bp_[bitpos_];
  r2_ = w_ec_[ec * 8 + (uint32_t)bitpos_];
  double a = 0.0, b = 0.0;
  for (int i = 0; i < kIn; i++) {
    a = a + r1_[i] * x_[i];
    b = b + r2_[i] * x_[i];
  }
  o1_ = ClampD(a, 30.0);
  o2_ = ClampD(b, 30.0);
  pf_ = dm::Logistic(0.5 * o1_ + 0.5 * o2_);
  return (float)pf_;
}

void EndMix::Update(int bit) {
  for (int i = 0; i < kApms; i++) ApmUpdate(apm_[i], bit);
  double e1 = ((double)bit - dm::Logistic(o1_)) * kEmLr;
  double e2 = ((double)bit - dm::Logistic(o2_)) * kEmLr;
  for (int i = 0; i < kIn; i++) {
    r1_[i] = r1_[i] + e1 * x_[i];
    r2_[i] = r2_[i] + e2 * x_[i];
  }
  double pa = bit ? pf_ : 1.0 - pf_;
  miss_ = (miss_ << 1) | (pa < 0.5 ? 1u : 0u);
  prod_ = prod_ * pa;
  Advance(bit);
}

void EndMix::ContextOnly(int bit) { Advance(bit); }

void EndMix::Advance(int bit) {
  j_ = j_ * 2 + bit;
  bitpos_++;
  if (j_ >= 256) {
    c1_ = j_ - 256;
    j_ = 1;
    bitpos_ = 0;
    // byte cost classes: < 0.5 / 2 / 6 bits
    prev_ = prod_ > 0.7071067811865476 ? 0u : (prod_ > 0.25 ? 1u : (prod_ > 0.015625 ? 2u : 3u));
    prod_ = 1.0;
  }
}

}  // namespace pred
}  // namespace neif
