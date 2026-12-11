// census_tmpl.h - internal structures of the census template form (SPEC 5), shared by the
// compressor (Zerlege), the decoder (Setze), the census line codec and the automaton.
#pragma once
#include "census_internal.h"
#include <memory>

namespace census {
namespace detail {

constexpr int kMinLaenge = 4;
constexpr int kMinVar = 4;
constexpr int kMaxVar = 89;   // variant numbers 0..88 -> flags 1..89
constexpr int kWordListSegments = 52 + 16 + 7 + 1 + 5 + 40;  // 121

// Linked lists of ints in one array (lists keyed by a page, newest first).
struct IntLists {
  U64Map idx;
  std::vector<int> head, val, next;
  void push_front(int key, int v) {
    int i = idx.insert((uint64_t)(int64_t)key, (int)head.size());
    if (i == (int)head.size()) head.push_back(-1);
    val.push_back(v);
    next.push_back(head[i]);
    head[i] = (int)val.size() - 1;
  }
  int first(int key) const {
    int i = idx.find((uint64_t)(int64_t)key);
    return i < 0 ? -1 : head[i];
  }
};

// ---------------------------------------------------------------- county tables
struct Member {
  std::string name;  // short title of the place
  int page;
};
struct CountyInfo {
  std::string short_title;
  std::string name;  // short title + type word
  int tw = 0;
  int state = -1;
  bool usable = false;
};
struct Tables {
  U64Map idx;                                // County page -> dense index
  std::vector<CountyInfo> info;
  // member lists: one array sorted by (county, name, page), [mfirst[i], mfirst[i]+mcount[i])
  std::vector<Member> mem;
  std::vector<int> mfirst, mcount;
  const CountyInfo* get(int page) const {
    int i = idx.find((uint64_t)(int64_t)page);
    return i < 0 ? nullptr : &info[i];
  }
  CountyInfo* get_mut(int page) {
    int i = idx.find((uint64_t)(int64_t)page);
    return i < 0 ? nullptr : &info[i];
  }
  CountyInfo& add(int page) {
    int i = idx.insert((uint64_t)(int64_t)page, (int)info.size());
    if (i == (int)info.size()) {
      info.emplace_back();
      mfirst.push_back(0);
      mcount.push_back(0);
    }
    return info[i];
  }
  // members of a County page (count in n), null if none
  const Member* members_of(int page, int& n) const {
    int i = idx.find((uint64_t)(int64_t)page);
    n = i < 0 ? 0 : mcount[i];
    return n ? &mem[mfirst[i]] : nullptr;
  }
  // replaces all member lists; county[k] is the County page of all[k] (must be in the table)
  void set_members(std::vector<Member>& all, const std::vector<int>& county);
};

// Pages that named a County page as neighbour, most recent first (NachbarFolge).
typedef IntLists NamedBy;

// ---------------------------------------------------------------- expansion (both sides)
struct ExpCtx {
  const std::string* name = nullptr;  // name part of the (restored) title
  int state = -1;
  int county = -1;                    // page index of the page's county, -1 none
  const Tables* T = nullptr;
  const Member* members = nullptr;
  int nmembers = 0;
  int mcur = 0;                       // member cursor
  std::string last;                   // remembered string for PH_REP
};
// Expands variant text `text` (raw placeholder form, bytes 1..19) appending to out.
// Consumes values vals[vi..] and slots[si..]. Returns false on any shortage/inconsistency.
bool expandiere(const std::string& text, const std::vector<std::string>& vals, size_t& vi,
                const std::vector<std::string>& slots, size_t& si, ExpCtx& c, std::string& out);

// ---------------------------------------------------------------- forms (decoded view)
struct VariantDef {
  std::string text;          // raw placeholder form (bytes 1..19)
  std::vector<int> labels;   // per value slot
  std::vector<int> years;    // per value slot (PV only, else 0)
  int ntext = 0;             // number of PH_SLOT bytes
};
// The variants of one kind, position-major in one array (one vector type instead of a
// vector of vectors); first[p] is the index of position p's variant 0, first.size() = npos + 1.
struct KindFormDef {
  std::vector<VariantDef> var;
  std::vector<int> first;  // empty when there are no positions
  size_t npos() const { return first.empty() ? 0 : first.size() - 1; }
  int nvar(size_t p) const { return first[p + 1] - first[p]; }
  VariantDef& at(size_t p, int v) { return var[first[p] + v]; }
  const VariantDef& at(size_t p, int v) const { return var[first[p] + v]; }
  void add_position(int nv) {
    if (first.empty()) first.push_back(0);
    first.push_back(first.back() + nv);
    var.resize(first.back());
  }
};
struct FormsDef {
  KindFormDef kind[8];
};

// ---------------------------------------------------------------- records
struct Record {
  int page = -1, kind = 0, state = 0, tw = 0;
  std::vector<std::pair<int, int>> inst;  // (position, variant) in page order
  std::vector<uint8_t> gaps;              // inst.size()+1 bits
  std::vector<std::string> vals;          // value strings per slot (units in order, + extra)
  bool extra_kreis = false;               // last slot is the extra KREIS slot
  // decoder/automaton side helpers
  std::vector<int> labels, years;         // per slot
  std::vector<std::string> tokens;        // per slot, in slot order? no: in line order
};

// Slot list of a record from the forms (labels/years per slot incl. the extra KREIS).
void record_slots(const FormsDef& F, Record& r);
// Whether a place record needs the extra county slot.
bool needs_extra_kreis(const FormsDef& F, const Record& r);

// Gap-bit predictor (LueckeXor), shared by both sides.
class GapPredictor {
 public:
  // in-place: bits -> stored (enc) or stored -> bits (dec)
  void process(int kind, int npos, const std::vector<std::pair<int, int>>& inst,
               std::vector<uint8_t>& bits, bool enc, int state = -1);
  // 3-level hierarchical P(stored_xor_bit == 1) for gap indices 0..inst.size().
  void predict_probs(int kind, int state, int npos, const std::vector<std::pair<int, int>>& inst,
                     std::vector<float>& p_stored1) const;
 private:
  U64Map idx_, cidx_, sidx_;
  std::vector<int> ctr_, cctr_, sctr_;  // 2 per context: zeros, ones
};

// ---------------------------------------------------------------- pseudo-article
// Builds the raw pseudo-article from the forms (variant texts in head order + word list).
std::string build_pseudo(const FormsDef& F);
// Parses the raw pseudo-article into the list of variant texts (placeholder forms still in
// the pseudo-article encoding) and checks the word list. Returns false if malformed.
bool parse_pseudo(const std::string& p, std::vector<std::string>& texts);
// The 121 word-list segments (raw), i in [0, kWordListSegments).
const char* word_list(int i);
void sort_members(std::vector<Member>& v);
// Compressor only (census_lineenc.cpp): writes the census line; records sorted by page.
bool write_line(const FormsDef& F, const std::vector<Record>& recs, std::string& o);
// Pseudo-article encoding of a raw variant text and its inverse given the labels.
std::string pseudo_encode_text(const std::string& raw);
bool pseudo_decode_text(const std::string& enc, const std::vector<int>& labels,
                        std::string& raw);

// ---------------------------------------------------------------- census line
// Writes the head ("zcb3" + forms) into out (compressor only).
void write_head(const FormsDef& F, std::string& out);
// Neighbour candidate order (NachbarFolge) for the County record `page`.
void nachbar_folge(int page, int state, const std::vector<int> county_list[52],
                   const NamedBy& named_by, const std::vector<int>& already,
                   std::vector<int>& out);
// Resolves the NACHBAR rank tokens of the County records (records in line order, County
// records first) into page indices. Returns false on a malformed token.
bool resolve_neighbours(std::vector<Record>& recs);
// Builds the decoder's county tables from the records (any order) and the stub titles
// (one per record, same order).
void build_tables(const std::vector<Record>& recs, const std::vector<std::string>& short_titles,
                  Tables& T);
bool seite_dek(const char* pg, size_t n, const Record& r, const FormsDef& F, const Tables& T,
               std::string& out);
int record_county(const Record& r);
// Sorts records by page (compressor only, census_lineenc.cpp).
void sort_by_page(std::vector<Record>& recs);
bool parse_long_str(const std::string& s, long& v);
// Decoder helpers: variant texts from the pseudo-article attached to the head's labels;
// all records of the line (after the head), NACHBAR resolved, in line order.
bool attach_texts(FormsDef& F, const std::vector<std::string>& texts);
}  // namespace detail
// The census line decoder (head, run, records in line order, NACHBAR resolved), shared with
// the model-side automaton (census_automaton.cpp).
struct AutomatonAccess {
  static bool decode_line(const std::string& line, detail::FormsDef& F,
                          std::vector<detail::Record>& recs);
};
namespace detail {

}  // namespace detail
}  // namespace census
