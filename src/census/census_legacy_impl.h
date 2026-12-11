// census_legacy_impl.h - internal: pattern locators of the legacy number transform, shared by
// the decoder (census_legacy.cpp) and the compressor-only encoder (census_legacy_enc.cpp).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace census {
namespace lg {

constexpr double kK = 2.589988110336;
inline bool is_ctrl(uint8_t c) { return c >= 1 && c <= 5; }

// A slot: a plain number or a control sequence.
struct Slot {
  size_t b = 0, e = 0;
  int ctrl = 0;      // 0 number, 1..5
  long resid = 0;    // for 0x03
  std::string num;
};
struct Sub {
  size_t b, e;
  std::string rep;
};
struct Area {
  bool ok = false;
  Slot T, L, W;
  bool water = false;
};
struct Pair {
  std::string X;
  Slot Y;
};
struct Dms {
  Slot v[6];
  std::string lat, lon;
};

size_t read_num(const std::string& s, size_t p);
int decimals_of(const std::string& n);
double num_val(const std::string& n);
std::string fmt(double x, int d);
std::string ladder_val(double x, int d, int code);
bool read_slot(const std::string& s, size_t p, Slot& o);
Area find_area(const std::string& s);
bool next_pair(const std::string& s, size_t& p, Pair& pr);
std::string intro_pop(const std::string& s);
bool people_slot(const std::string& s, Slot& o);
std::string census_hh(const std::string& s);
bool hh_slot(const std::string& s, Slot& o);
bool density_slots(const std::string& s, Slot& d, Slot& e);
bool housing_slots(const std::string& s, std::string& hu, Slot& h, Slot& i);
bool first_pair(const std::string& s, std::string& a, std::string& b);
bool map_slots(const std::string& s, Slot& a, Slot& b);
bool dms_slots(const std::string& s, Dms& d);
void dms_of(const std::string& dec, long out[3]);
// the percentages of a race / age sentence (exact integers in units of the last decimal)
struct Share {
  size_t b, e;
  int ctrl;
  long units;
};
struct Shares {
  static constexpr int kMax = 64;
  Share v[kMax];
  int n = 0;
};
bool share_slots(const std::string& s, const char* start, int dec, Shares& v);
long units_of(const std::string& n);
void apply(std::string& s, std::vector<Sub>& subs);
double land_km(const std::string& s);
std::string pop_text(const std::string& s);
bool decode_page(std::string& s);
bool has_ctrl(const char* p, size_t n);

}  // namespace lg
}  // namespace census
