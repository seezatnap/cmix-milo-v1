// ts_progress.cpp - see ts_progress.h.
#include "ts_progress.h"

#include <algorithm>
#include <cstdio>

namespace coder {

namespace {
inline int64_t FloorDiv(int64_t a, int64_t b) {
  int64_t q = a / b, r = a % b;
  return (r != 0 && ((r < 0) != (b < 0))) ? q - 1 : q;
}
inline __int128 FloorDiv128(__int128 a, __int128 b) {
  __int128 q = a / b, r = a % b;
  return (r != 0 && ((r < 0) != (b < 0))) ? q - 1 : q;
}
inline int64_t Clamp128(__int128 v) {
  const __int128 lo = -(__int128(1) << 62), hi = (__int128(1) << 62);
  return int64_t(v < lo ? lo : v > hi ? hi : v);
}
}  // namespace

namespace tsalg {

// Howard Hinnant, days_from_civil / civil_from_days (floor divisions).
int64_t DaysFromCivil(int64_t y, unsigned m, unsigned d) {
  y -= m <= 2;
  const int64_t era = FloorDiv(y, 400);
  const unsigned yoe = unsigned(y - era * 400);
  const unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
  const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
  return era * 146097 + int64_t(doe) - 719468;
}

void CivilFromDays(int64_t z, int64_t* y, unsigned* m, unsigned* d) {
  z += 719468;
  const int64_t era = FloorDiv(z, 146097);
  const unsigned doe = unsigned(z - era * 146097);
  const unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  const int64_t yy = int64_t(yoe) + era * 400;
  const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  const unsigned mp = (5 * doy + 2) / 153;
  *d = doy - (153 * mp + 2) / 5 + 1;
  *m = mp < 10 ? mp + 3 : mp - 9;
  *y = yy + (*m <= 2);
}

void Fields(int64_t t, int64_t* year_off, int64_t* dayval, int64_t* sec) {
  int64_t days = FloorDiv(t, 86400);
  *sec = t - days * 86400;
  int64_t y;
  unsigned m, d;
  CivilFromDays(days + kEpochDays, &y, &m, &d);
  *year_off = y - 2001;
  *dayval = int64_t(m) * 31 + d - 32;
}

int64_t FromFields(int64_t year_off, int64_t dayval, int64_t sec) {
  int64_t m = FloorDiv(dayval + 32, 31), d = dayval + 32 - m * 31;
  return (DaysFromCivil(year_off + 2001, unsigned(m), unsigned(d)) - kEpochDays) * 86400 + sec;
}

bool SelfCheck() { return DaysFromCivil(2001, 1, 1) == kEpochDays; }

}  // namespace tsalg

void TsProgress::Reset() {
  nslopes_ = slope_pos_ = 0;
  have_last_ = false;
  last_rev_ = last_t_ = 0;
  nring_ = ring_pos_ = 0;
  finished_ = false;
  block_.clear();
}

int64_t TsProgress::MedianForecast(int64_t next_revid) const {
  if (!have_last_) return 0;
  if (nslopes_ == 0) return last_t_;
  int64_t w[32];
  std::copy(slopes_, slopes_ + nslopes_, w);
  std::sort(w, w + nslopes_);
  int64_t med = w[nslopes_ / 2];  // upper median
  __int128 prod = __int128(next_revid - last_rev_) * med;
  return Clamp128(__int128(last_t_) + FloorDiv128(prod, __int128(1) << 20));
}

bool TsProgress::SlopeForecast(int64_t next_revid, int64_t* out) const {
  if (nring_ < 2) return false;
  int newest = (ring_pos_ + 8) % 9;
  int oldest = nring_ < 9 ? 0 : ring_pos_;
  int64_t span = ring_rev_[newest] - ring_rev_[oldest];
  if (span <= 0) return false;
  __int128 prod = __int128(next_revid - ring_rev_[newest]) * (ring_t_[newest] - ring_t_[oldest]);
  *out = Clamp128(__int128(ring_t_[newest]) + FloorDiv128(prod, span));
  return true;
}

bool TsProgress::OnBLine(int64_t rank, int64_t revid, int64_t t, bool has_next,
                         int64_t next_revid) {
  block_.clear();
  if (finished_) return false;
  // median estimator
  if (have_last_) {
    int64_t drev = revid - last_rev_;
    if (drev <= 0) drev = 1;
    __int128 s = FloorDiv128(__int128(t - last_t_) * (int64_t(1) << 20), drev);
    slopes_[slope_pos_] = Clamp128(s);
    slope_pos_ = (slope_pos_ + 1) & 31;
    if (nslopes_ < 32) ++nslopes_;
  }
  have_last_ = true;
  last_rev_ = revid;
  last_t_ = t;
  // slope estimator: B2 records only
  if (rank >= kEdge) {
    ring_rev_[ring_pos_] = revid;
    ring_t_[ring_pos_] = t;
    ring_pos_ = (ring_pos_ + 1) % 9;
    if (nring_ < 9) ++nring_;
  }
  if (!has_next) return false;

  const int64_t next_rank = rank + 1;
  if (next_rank >= kEdge) {
    int64_t f;
    if (!SlopeForecast(next_revid, &f)) f = MedianForecast(next_revid);
    char buf[32];
    int n = snprintf(buf, sizeof(buf), "%lld", (long long)(f - t));
    block_.assign(buf, buf + n);
  } else {
    int64_t f = MedianForecast(next_revid);
    if (f < 0) f = 0;
    int64_t yo, dv, sec;
    tsalg::Fields(f, &yo, &dv, &sec);
    yo = std::min<int64_t>(std::max<int64_t>(yo, 0), 99);
    dv = std::min<int64_t>(std::max<int64_t>(dv, 0), 9999);
    sec = std::min<int64_t>(std::max<int64_t>(sec, 0), 999999);
    block_.push_back(uint8_t(0x80 + yo));
    block_.push_back(uint8_t(0x80 + dv / 100));
    block_.push_back(uint8_t(0x80 + dv % 100));
    block_.push_back(uint8_t(0x80 + sec / 10000));
    block_.push_back(uint8_t(0x80 + (sec / 100) % 100));
    block_.push_back(uint8_t(0x80 + sec % 100));
  }
  block_.push_back(0x09);
  return true;
}

}  // namespace coder
