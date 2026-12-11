// isbn_enc.cpp - IsbnPack (compressor only; the recogniser and the design notes are in
// isbn_dec.cpp).  Cold.
#include "internal.h"

namespace dict {

DICT_COLD_BEGIN

Bytes IsbnPack(const uint8_t* p, size_t n, IsbnStats* st) {
  Bytes out;
  in::Sink o(&out);
  in::IsbnRec r;
  IsbnStats s;
  for (size_t i = 0; i < n;) {
    uint8_t c = p[i++];
    o.Put(c);
    if (!r.Feed(c)) continue;
    s.sites++;
    if (i >= n) {  // a site at the very end gets a mark
      o.Put(kIsbnMark);
      s.marked++;
      break;
    }
    if (p[i] == r.Expected() && in::IsbnEnds(p, n, i + 1) && !(i + 1 < n && p[i + 1] == kIsbnMark)) {
      i++;  // dropped, not shown to the recogniser
      s.dropped++;
    } else if (in::IsbnEnds(p, n, i)) {
      o.Put(kIsbnMark);
      s.marked++;
    } else {
      s.kept++;
    }
  }
  o.Done();
  if (st) *st = s;
  return out;
}

DICT_COLD_END

}  // namespace dict
