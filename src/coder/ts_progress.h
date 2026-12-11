// ts_progress.h - the timestamp-progress automaton (SPEC ch.2 "The
// timestamp-progress automaton", ch.3 "The timestamp forecast").
//
// Driven from the after-byte hook during part B of the metadata block: for
// every finished B line (rank k, revision id, time t) it updates two
// estimators and, if a next record exists, prepares a block of known bytes
// holding the forecast of the next record's timestamp field in the exact form
// of that field, followed by a tab:
//   next rank <  kEdge (B1): six base-100 bytes 0x80+pair: year-2001 (1),
//                            day value (2), second of day (3); clamped, t<0 -> 0
//   next rank >= kEdge (B2): signed decimal (forecast - last time)
// Integer-only.  Estimators:
//   median: last 32 slopes ((dt << 20) floor/ max(drev,1)); forecast
//           t + floor(drev_next * upper_median / 2^20); none yet -> t
//   slope (B2 records only): ring of 9 (rev, t); forecast
//           t + floor((rev_next - rev_newest) * (t_newest - t_oldest) / (rev_newest - rev_oldest))
//           with >= 2 records and a positive id span; else the median forecast.
// Decision: products are formed in 128-bit integers so no input can overflow.
#pragma once
#include <cstdint>
#include <vector>

namespace coder {

// Seconds since 2001-01-01 <-> (year - 2001, day value, second of day), with
// day value = month * 31 + day - 32 (Hinnant's proleptic Gregorian algorithms,
// floor divisions).  The canonical "timestamp algebra" belongs to chapter 3's
// metadata codec; this copy must agree with it.
namespace tsalg {
constexpr int64_t kEpochDays = 11323;  // 2001-01-01 in days since 1970-01-01
int64_t DaysFromCivil(int64_t y, unsigned m, unsigned d);
void CivilFromDays(int64_t z, int64_t* y, unsigned* m, unsigned* d);
// Fields of a time t (t >= 0 assumed by the caller).
void Fields(int64_t t, int64_t* year_off, int64_t* dayval, int64_t* sec);
int64_t FromFields(int64_t year_off, int64_t dayval, int64_t sec);
bool SelfCheck();  // the start-up guard: day number of 2001-01-01 == kEpochDays
}  // namespace tsalg

class TsProgress {
 public:
  static constexpr int64_t kEdge = 87813;

  void Reset();
  // A part-B line of rank k finished.  Returns true if a block for the next
  // record was prepared (Block()).
  bool OnBLine(int64_t rank, int64_t revid, int64_t t, bool has_next, int64_t next_revid);
  void Finish() { finished_ = true; }
  bool Finished() const { return finished_; }
  const std::vector<uint8_t>& Block() const { return block_; }

  int64_t MedianForecast(int64_t next_revid) const;
  bool SlopeForecast(int64_t next_revid, int64_t* out) const;

 private:
  // median estimator
  int64_t slopes_[32];
  int nslopes_ = 0, slope_pos_ = 0;
  bool have_last_ = false;
  int64_t last_rev_ = 0, last_t_ = 0;
  // slope estimator (B2 only)
  int64_t ring_rev_[9], ring_t_[9];
  int nring_ = 0, ring_pos_ = 0;
  bool finished_ = false;
  std::vector<uint8_t> block_;
};

}  // namespace coder
