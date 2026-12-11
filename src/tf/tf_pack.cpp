// tf_pack.cpp -- the compressed weight container (SPEC ch.10 "The weight container, format
// NP2"): LZMA-style binary range coder, template-coded tensor directory, per-encoding payload
// models, and permutation ("bits-back") coding of stream B into the order of hidden units.
//
// Reader: decodes FX2TFWP5 (NP2), and the same layout with K = 0 (no permutation payload).
// Writer (tf_pack_write.cpp, tools only): encode_packed keeps the stored orders (K > 0 only for a
//         re-encode of a decoded NP2 container); encode_packed_bb (w193) chooses the unit orders
//         so that they carry stream B's first K bytes (bits-back, after the original's
//         tf1_np_codec.cpp).  A container written here decodes with any NP2 reader.
//
// Facts established against the shipped container (3,744,629 B) where the spec is ambiguous
// are marked "VERIFIED".
#include "tf_pack_impl.h"

namespace tf {

TF_COLD bool decode_packed(const uint8_t* p, size_t n, Container* out, std::string* err) {
  auto fail = [&](const char* m) {
    if (err) *err = m;
    return false;
  };
  if (n < 24) return fail("E206");
  uint32_t count = get32(p + 8), nA = get32(p + 12), lenA = get32(p + 16), K = get32(p + 20);
  if (nA > count || 24ull + lenA > n || count > 100000 || K > (1u << 24)) return fail("E206");
  // both streams are decoded from padded copies (see decode_ints)
  std::vector<uint8_t> streamA(p + 24, p + 24 + lenA);
  streamA.resize(lenA + kPad, 0);
  RDec rd;
  rd.init(streamA.data(), lenA);
  Codec<false> cd;
  cd.c.d = &rd;
  BigLow x(K / 4 + 1);
  std::vector<uint8_t> streamB;
  // (the tensor list is built in place: no push_back growth code)
  std::vector<Tensor> ts(count);
  out->split = nA;
#if defined(TF_DEBUG)
  bool trace = getenv("TF_PACK_TRACE") != nullptr;
#endif
  for (uint32_t i = 0; i < count; i++) {
    if (i == nA) {
      // VERIFIED: stream A is consumed exactly to its stored length; stream B is the K low
      // bytes of x (little endian) followed by the rest of the file.
      if (rd.pos > (size_t)lenA + 4) return fail("E206");
      for (uint32_t k = 0; k < K; k++) streamB.push_back((uint8_t)(x.w[k / 4] >> (8 * (k % 4))));
      streamB.insert(streamB.end(), p + 24 + lenA, p + n);
      size_t lenB = streamB.size();
      streamB.resize(lenB + kPad, 0);
      rd.init(streamB.data(), lenB);
      cd.pm.reset(new PermModels);
    }
    Tensor& t = ts[i];
    uint8_t enc = 0;
    int cid = cd.directory(t, enc);
    if (cd.bad) return fail("E206");
    if (t.shape.size() > 8) return fail("E206");
    size_t numel = 1;
    for (uint32_t d : t.shape) {
      numel *= d;
      if (numel > (64u << 20)) return fail("E206");
    }
    if ((uint8_t)t.dtype > 3) return fail("E206");
    t.enc = enc;
#if defined(TF_DEBUG)
    if (trace) fprintf(stderr, "%3u %-66s dt%d enc%02x n=%zu pos %zu\n", i, t.name.c_str(), (int)t.dtype, enc, numel, rd.pos);
#endif
    if (!cd.payload(t, enc & 0x1F, cid, err)) return false;
    if (enc & 0x60) fold_digits(t, enc & 0x60, x);

  }
#if defined(TF_DEBUG)
  if (trace) fprintf(stderr, "stream A %u B, stream B consumed %zu of %zu\n", lenA, rd.pos, rd.n);
#endif
  if (rd.pos > rd.n + 4) return fail("E206");
  out->tensors = std::move(ts);
  return true;
}

}  // namespace tf
