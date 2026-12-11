// census_feed.h -- CensusFeed adapter over the census automaton (src/census).  Header-only so
// that the driver core does not depend on src/census.
//
// Ownership and timing: the runner owns and advances the CensusAutomaton (observe, slot 3,
// metadata end).  The driver asks for the page's suffix and context row first at the page
// anchor (page rows) and later at the title's line feed; the adapter moves the automaton to a
// new page with page_start() exactly once, at the first question about that page.  If the
// runner calls page_start itself, it must do so for the same page index before the driver's
// StepByte of the anchor byte (a second call for the same page is skipped here).
#pragma once
#include <string>

#include "census/census.h"
#include "tfdriver/tfdriver.h"

namespace tfdriver {

class CensusAutomatonFeed final : public CensusFeed {
 public:
  explicit CensusAutomatonFeed(census::CensusAutomaton* ca) : ca_(ca) {}
  bool HasRecord(int page) override { return ca_ && ca_->has_record(page); }
  std::string TitleSuffix(int page) override {
    if (!Sync(page)) return std::string();
    return ca_->title_suffix();
  }
  std::string ContextRow(int page) override {
    if (!Sync(page)) return std::string();
    std::string r = ca_->context_row();
    if (!r.empty() && r.back() == '\n') r.pop_back();  // the driver adds the line feed
    return r;
  }
  std::string PageRow(int page) override { return ca_ ? ca_->page_row(page) : std::string(); }
  std::string ValueBlock(int page, const std::string& coded_title) override {
    return ca_ ? ca_->value_block(page, coded_title) : std::string();
  }
  int KindIndex(int page) override { return ca_ ? ca_->kind_index(page) : 8; }
  int StateIndex(int page) override { return ca_ ? ca_->state_index_of(page) : 52; }
  uint64_t ExtraMeta(int page) override { return ca_ ? ca_->extra_meta(page) : 0; }
  std::string RecValuesPacked(int page) override {
    return ca_ ? ca_->rec_values_packed(page) : std::string();
  }
  std::string StubPlan(int page, const std::string& coded_title) override {
    return ca_ ? ca_->stub_plan(page, coded_title) : std::string();
  }

 private:
  bool Sync(int page) {
    if (!ca_) return false;
    if (page != cur_) {
      ca_->page_start(page);
      cur_ = page;
    }
    return true;
  }
  census::CensusAutomaton* ca_;
  int cur_ = -1;
};

}  // namespace tfdriver
