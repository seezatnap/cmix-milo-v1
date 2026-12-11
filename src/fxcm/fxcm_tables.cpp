// fxcm_tables.cpp - start-up tables of the fxcm text model (SPEC ch. 8, primitive tables,
// bit-history state machines).
#include "fxcm_prim.h"
#include <cmath>

namespace fxcm {

Tables T;
StateTable STAS[NSTA];

namespace {

// --- paq8-style parametrised state table generator -------------------------------------
// SPEC: states for a pair (x,y), x>=y: 0 if y>=5, x>=b[y] or out of 0..63; else 1, plus one
// more if y>0 and x+y<b[5].  States are numbered by increasing x+y, inside one total by
// increasing y.
// Spec issue: with the published bounds STA2 would need 261 states and STA7 257, which does
// not fit a byte.  Decision: numbering stops at 256; pairs that do not fit get no state and
// the successor function's shrinking loop maps onto the nearest smaller pair (this only
// removes a few extreme high-count pairs of those two tables).
struct Gen {
  int b[6];
  int mdc;
  uint8_t first[64][64];
  uint8_t cnt[64][64];
  int nstates(int x, int y) const {
    if (x < y) { int t = x; x = y; y = t; }
    if (x < 0 || y < 0 || x >= 64 || y >= 64) return 0;
    if (y >= 5 || x >= b[y]) return 0;
    return 1 + ((y > 0 && x + y < b[5]) ? 1 : 0);
  }
  void discount(int& x) const {
    if (x > 2 && x > mdc - 1) x = mdc - 1;
  }
  void next(int& x, int& y, int bit) const {
    if (x < y) { next(y, x, 1 - bit); return; }
    if (bit) { ++y; discount(x); }
    else { ++x; discount(y); }
    if (x > 63) x = 63;
    if (y > 63) y = 63;
    while (!cnt[x][y]) {
      if (x < y) {  // keep the shrink rule in the x>=y frame
        if (x < 2) --y;
        else { y = (y * (x - 1) + (x / 2)) / x; --x; }
      } else {
        if (y < 2) --x;
        else { x = (x * (y - 1) + (y / 2)) / y; --y; }
      }
    }
  }
  void build(StateTable& st) {
    std::memset(first, 0, sizeof(first));
    std::memset(cnt, 0, sizeof(cnt));
    // pass 1: decide which pairs get states; a pair and its mirror are admitted together
    // so the table stays symmetric when the 256 states run out
    static uint8_t allow[64][64];
    std::memset(allow, 0, sizeof(allow));
    {
      int used = 0;
      bool full = false;
      for (int i = 0; i < 127 && !full; i++)
        for (int y = 0; y <= i && !full; y++) {
          int x = i - y;
          if (x > 63 || y > 63) continue;
          int n = nstates(x, y);
          if (!n || allow[x][y]) continue;
          int need = x == y ? n : 2 * n;
          if (used + need > 256) { full = true; break; }
          used += need;
          allow[x][y] = allow[y][x] = 1;
        }
    }
    int state = 0;
    for (int i = 0; i < 127; i++) {
      for (int y = 0; y <= i; y++) {
        int x = i - y;
        if (x > 63 || y > 63 || !allow[x][y]) continue;
        int n = nstates(x, y);
        first[x][y] = (uint8_t)state;
        cnt[x][y] = (uint8_t)n;
        state += n;
      }
    }
    st.numStates = state;
    std::memset(st.ns, 0, sizeof(st.ns));
    for (int x = 0; x < 64; x++)
      for (int y = 0; y < 64; y++)
        for (int k = 0; k < cnt[x][y]; k++) {
          int s = first[x][y] + k;
          int x0 = x, y0 = y, x1 = x, y1 = y;
          next(x0, y0, 0);
          next(x1, y1, 1);
          st.ns[s][0] = first[x0][y0];
          st.ns[s][1] = (uint8_t)(first[x1][y1] + (cnt[x1][y1] > 1 ? 1 : 0));
          st.ns[s][2] = (uint8_t)x;
          st.ns[s][3] = (uint8_t)y;
        }
    for (int s = 0; s < 256; s++) {
      int n0 = st.ns[s][2], n1 = st.ns[s][3];
      if (s >= state) n0 = n1 = 0;
      st.pre[s] = (int16_t)(((3 * n1 + 1) << 12) / (3 * n0 + 3 * n1 + 2));
      st.pre1[s] = (int16_t)(stretch(st.pre[s]) >> 2);
      st.st9[s] = (int16_t)clp(sc(22 * (st.pre[s] - 2048)));
    }
  }
};

double logitBase(double p) {
  long bin = (long)(p * 100001.0);
  if (bin < 0) bin = 0;
  if (bin > 100000) bin = 100000;
  double c = (bin + 0.5) / 100001.0;
  return std::log(c / (1.0 - c));
}

bool g_inited = false;
}  // namespace

void buildSt32(const StateTable& st, int cms3, int cms4, int16_t* out) {
  for (int s = 0; s < 256; s++) {
    int n0 = st.ns[s][2], n1 = st.ns[s][3];
    if (s == 0 || s >= st.numStates || (n0 == 0) == (n1 == 0)) { out[s] = 0; continue; }
    int pre = st.pre[s];
    int sp0 = (n0 == 0) ? 0 : 4095;
    int a = clp(sc(cms4 * (pre - sp0)));
    int b = clp(sc(cms3 * stretch(pre)));
    out[s] = (int16_t)((n0 + n1 <= 24) ? a : clp((a + b) >> 1));
  }
}

uint16_t APM33::init0[34];
void APM33::init(int bits) {
  n = 1u << bits;
  bytes = sizeof(uint16_t) * (33 * (size_t)n + 1);
  t = (uint16_t*)bigAlloc(bytes);
  for (int j = 0; j < 33; j++) init0[j] = (uint16_t)(squash((j - 16) * 128) * 16);
  init0[33] = init0[32];
}

void initTables() {
  if (g_inited) return;
  g_inited = true;
  for (int d = -2047; d <= 2047; d++) {
    int v = (int)std::lround(4096.0 / (1.0 + std::exp(-d / 256.0)));
    if (v < 1) v = 1;
    if (v > 4095) v = 4095;
    T.sqt[d + 2047] = (int16_t)v;
  }
  for (int p = 0; p < 4096; p++) {
    float f = (p == 0 ? 1 : p) / 4096.0f;
    int v = (int)std::lround(256.0 * std::log((double)(f / (1.0f - f))));
    T.strt[p] = (int16_t)clp(v);
  }
  {
    const double k = 0.75;
    const double z = -std::log2(1.0 - std::pow(2.0, -k));
    for (int i = 0; i < 4096; i++) {
      int ii = i < 1 ? 1 : (i > 4095 ? 4095 : i);
      double p = ii / 4096.0;
      auto raw = [&](double q) { return k * std::log(q) - std::log(1.0 - std::pow(q, z)); };
      double v = p >= 0.5 ? raw(p) : -raw(1.0 - p);
      double s = 256.0 * v;
      long r = (long)(s >= 0 ? std::floor(s + 0.5) : -std::floor(-s + 0.5));
      if (r > 2047) r = 2047;
      if (r < -2047) r = -2047;
      T.st075[i] = (int16_t)r;
      T.st1[i] = (int16_t)clp(sc(36 * (int)r));
      T.st2[i] = (int16_t)clp(sc(13 * (i - 2048)));
    }
  }
  {
    uint32_t x = 14155776;
    T.ilog[0] = 0;
    for (int i = 2; i <= 256; i++) {
      x += 774541002u / (2 * i - 1);
      T.ilog[i - 1] = (uint8_t)(x >> 24);
    }
  }
  for (int i = 0; i < 1024; i++) T.dt[i] = (uint16_t)(4096 / (i + 2));
  T.dt[1023] = 1;
  for (int c = 0; c < 256; c++) T.rcpr[c] = (int16_t)((c & 1) ? (T.ilog[c] << 2) : (T.ilog[c] << 3));
  for (int i = 0; i < 4096; i++) T.sqf[i] = i / 4095.0f;
  for (int v = -2047; v <= 2047; v++) {
    double p = squash(v) / 4095.0;
    if (p < 1e-4) p = 1e-4;
    if (p > 1 - 1e-4) p = 1 - 1e-4;
    T.rawLogit[v + 2047] = (float)logitBase(p);
  }
  for (int q = 0; q < 4096; q++) {
    double p = q / 4095.0;
    if (p < 1e-4) p = 1e-4;
    if (p > 1 - 1e-4) p = 1 - 1e-4;
    T.prLogit[q] = (float)logitBase(p);
  }
  static const int B[NSTA][7] = {
      {28, 28, 31, 29, 23, 4, 17},  // STA1
      {32, 28, 31, 28, 21, 5, 6},   // STA2
      {31, 27, 30, 27, 24, 4, 27},  // STA4
      {33, 31, 31, 24, 20, 4, 33},  // STA5
      {28, 29, 30, 30, 23, 3, 22},  // STA6
      {28, 29, 33, 23, 23, 6, 14},  // STA7
  };
  for (int t = 0; t < NSTA; t++) {
    Gen g;
    for (int i = 0; i < 6; i++) g.b[i] = B[t][i];
    g.mdc = B[t][6];
    g.build(STAS[t]);
  }
}

}  // namespace fxcm
