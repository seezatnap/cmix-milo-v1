// page_form.h -- page-form automata of the driver (Form::kPageForm), private.
#pragma once
#include "internal.h"

namespace tfdriver {

class PageForm {
 public:
  PageForm(Driver::Impl* m, const Config& cfg);
  ~PageForm();
  // A stream byte (token tok, in the frozen set); at_anchor: it completed a page anchor.
  pred::SlotRows StreamByte(uint8_t byte, int tok, bool at_anchor);
  int Forced();
  bool TakeSynonyms(uint64_t* title_key, std::vector<uint64_t>* keys);
  void DictionaryReady(const pages::RedirectMarks& marks);  // Config::dict_late
  // The alias table (fed the page text through the rule view) and whether a title closed in it
  // with the last stream byte (the table only sees the bytes the view releases, so its own flag
  // can stay set over several stream bytes).
  const pages::AliasTable* Table(bool* closed_now) const;
  struct Impl;

 private:
  std::unique_ptr<Impl> p_;
};

}  // namespace tfdriver
