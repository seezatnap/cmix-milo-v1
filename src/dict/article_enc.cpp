// article_enc.cpp - DictToArticle (compressor only; the reader is in dictionary.cpp).  Cold.
#include "internal.h"

namespace dict {

DICT_COLD_BEGIN

// Kodieren: words in dictionary order, each closed by a line feed; a word of more than 7
// letters whose longest proper prefix of >= 7 letters is an EARLIER word is written as that
// word's code plus the remaining letters.  From index 3921 on an extra empty line precedes
// every word that is not greater than its predecessor (bytewise, a prefix counts as smaller).
Bytes DictToArticle(const Dictionary& d) {
  Bytes out;
  in::Sink o(&out);
  const auto& W = d.words();
  for (size_t i = 0; i < W.size(); i++) {
    const std::string& w = W[i];
    if (i >= size_t(kBand2End + 1) && !(W[i - 1] < w)) o.Put('\n');
    size_t start = 0;
    for (size_t k = w.size() - 1; w.size() > size_t(kSubMin) && k >= size_t(kSubMin); k--) {
      int r = d.Find(w.data(), k);
      if (r >= 0 && size_t(r) < i) {
        uint8_t c[3];
        o.Put(c, size_t(CodeWord(r, c)));
        start = k;
        break;
      }
    }
    o.Put(reinterpret_cast<const uint8_t*>(w.data()) + start, w.size() - start);
    o.Put('\n');
  }
  o.Done();
  return out;
}

DICT_COLD_END

}  // namespace dict
