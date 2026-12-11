// rules_enc.cpp - RulesEncode: the batch encoder of the three rule stages with its self-check
// (compressor only).  The stages themselves are in rules_dec.cpp.  Cold.
#include <cstring>

#include "internal.h"

namespace dict {

DICT_COLD_BEGIN

bool RulesEncode(const uint8_t* s, size_t n, const Dictionary& d, size_t start,
                 const RuleOptions& o, Bytes* out, RuleStats* st) {
  RuleStats S;
  Bytes cur(s, s + n), next;
  // compressor order a/an, title, link (the a/an stage copies when disabled)
  for (int which = 0; which < 3; which++) {
    if ((which == 1 && !o.title) || (which == 2 && !o.link)) continue;
    next.clear();
    in::EncodeStage(which, d, start, o, &cur, &next, &S);
    cur.swap(next);
  }
  // self-check: the online inverse chain must give the input back
  Bytes back;
  if (!RulesDecode(cur.data(), cur.size(), d, start, o, &back) || back.size() != n ||
      (n && memcmp(back.data(), s, n) != 0)) {
    out->clear();
    return false;
  }
  out->swap(cur);
  if (st) *st = S;
  return true;
}

DICT_COLD_END

}  // namespace dict
