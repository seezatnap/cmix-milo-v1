// packer.cpp - host side of the self-extracting packer (SPEC ch.13 "The pack
// tool"): ELF handling, codec glue, container, cut, reference unpacker and
// the boot-model search.
#include "packer/packer.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "packer/cm_core.h"
#include "packer/x86t.h"

namespace packer {

bool ReadFile(const std::string& path, Bytes* out) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  out->clear();
  uint8_t buf[1 << 16];
  size_t r;
  while ((r = std::fread(buf, 1, sizeof buf, f)) > 0) out->insert(out->end(), buf, buf + r);
  bool ok = !std::ferror(f);
  std::fclose(f);
  return ok;
}

bool WriteFile(const std::string& path, const Bytes& data, bool exec) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return false;
  bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size();
  ok = (std::fclose(f) == 0) && ok;
  if (ok && exec) {
    std::string cmd = "chmod 755 '" + path + "'";
    ok = std::system(cmd.c_str()) == 0;
  }
  return ok;
}

// ------------------------------------------------------------------ ELF
bool SStrip(const Bytes& in, Bytes* out, std::string* err) {
  if (in.size() < 64 || std::memcmp(in.data(), "\x7f" "ELF", 4) != 0 || in[4] != 2 || in[5] != 1) {
    *err = "sstrip: not a little-endian ELF64 file";
    return false;
  }
  uint64_t phoff = RdLE64(&in[32]);
  uint32_t phentsize = in[54] | (in[55] << 8), phnum = in[56] | (in[57] << 8);
  if (phentsize != 56 || phoff + uint64_t(phnum) * 56 > in.size()) {
    *err = "sstrip: bad program header table";
    return false;
  }
  uint64_t end = phoff + uint64_t(phnum) * 56;
  if (end < 64) end = 64;
  for (uint32_t i = 0; i < phnum; i++) {
    const uint8_t* ph = &in[phoff + i * 56];
    uint64_t e = RdLE64(ph + 8) + RdLE64(ph + 32);
    if (e > end) end = e;
  }
  if (end > in.size()) {
    *err = "sstrip: segment beyond end of file";
    return false;
  }
  out->assign(in.begin(), in.begin() + end);
  std::memset(&(*out)[40], 0, 8);  // e_shoff
  (*out)[58] = (*out)[59] = 0;     // e_shentsize
  (*out)[60] = (*out)[61] = 0;     // e_shnum
  (*out)[62] = (*out)[63] = 0;     // e_shstrndx
  return true;
}

bool FindSplit(const Bytes& img, uint32_t* nd, std::string* err, uint32_t min_len) {
  if (img.size() < 64 || std::memcmp(img.data(), "\x7f" "ELF", 4) != 0) {
    *err = "split: not an ELF file";
    return false;
  }
  uint64_t phoff = RdLE64(&img[32]);
  uint32_t phnum = img[56] | (img[57] << 8);
  if (phoff + uint64_t(phnum) * 56 > img.size()) {
    *err = "split: bad program headers";
    return false;
  }
  uint64_t best_off = 0, best_end = 0;
  bool found = false;
  for (uint32_t i = 0; i < phnum; i++) {
    const uint8_t* ph = &img[phoff + i * 56];
    if (RdLE32(ph) != 1) continue;
    uint64_t off = RdLE64(ph + 8), fsz = RdLE64(ph + 32);
    if (fsz == 0) continue;
    if (!found || off >= best_off) {
      best_off = off;
      best_end = off + fsz;
      found = true;
    }
  }
  if (!found) {
    *err = "split: no load segment";
    return false;
  }
  uint64_t n = img.size();
  if (best_end != n) {
    *err = "split: last load segment does not end at the end of the file";
    return false;
  }
  if (n - best_off < min_len) {
    *err = "split: last load segment shorter than the minimum";
    return false;
  }
  if (best_off < n / 4) {
    *err = "split: last load segment starts before a quarter of the file";
    return false;
  }
  CodeRange r[kMaxRanges];
  int cnt = 0;
  if (ReadCodeRanges(img.data(), img.size(), r, &cnt) == 1)
    for (int i = 0; i < cnt; i++)
      if (r[i].lo < best_off && r[i].hi > best_off) {
        *err = "split: an executable range straddles the split point";
        return false;
      }
  *nd = uint32_t(best_off);
  return true;
}

bool Transform(Bytes* img, bool forward, std::string* err) {
  if (img->size() > cm::kMaxN) {
    *err = "transform: image too large";
    return false;
  }
  if (TransformImage(img->data(), img->size(), img->size(), forward ? 1 : -1) < 0) {
    *err = "transform: no ELF program headers";
    return false;
  }
  return true;
}

// ---------------------------------------------------------------- codec
namespace {

struct HostMem {
  std::vector<void*> blocks;
  ~HostMem() {
    for (void* p : blocks) std::free(p);
  }
  static void* Alloc(size_t n, void* ctx) {
    void* p = std::calloc(1, n);
    if (p) static_cast<HostMem*>(ctx)->blocks.push_back(p);
    return p;
  }
};

struct VecSink {
  Bytes* v;
  void Put(uint8_t c) { v->push_back(c); }
};

// Model with its memory; Prepare() runs the warm-up and BeginImage().
bool g_cfg_set = false;
cm::Cfg g_cfg;
bool g_prof_set = false;
cm::Profile g_prof;

struct HostModel {
  HostMem mem;
  std::unique_ptr<cm::Model> m{new cm::Model};
  bool Prepare(const Warm& w, uint32_t image_len) {
    cm::Mem mm{&HostMem::Alloc, &mem};
    cm::Profile pr = cm::ProfileById(w.s2 ? w.s2->profile : 0);
    if (g_prof_set) pr = g_prof;
    if (!m->Init(mm, g_cfg_set ? g_cfg : cm::CfgFor(image_len), pr)) return false;
    if (w.s2 && !w.s2->flat.empty()) {
      Bytes t = w.s2->flat;
      uint32_t cl = w.s2->code_len;
      if (cl > t.size()) cl = uint32_t(t.size());
      TransformRange(t.data(), 0, cl, kS2Base, 0, 1);
      m->Warmup(t.data(), uint32_t(t.size()), cl, kS2Base);
    }
    m->BeginImage();
    return true;
  }
};

}  // namespace

Bytes Compress(const Bytes& timg, const Warm& w) {
  Bytes out;
  if (timg.size() > cm::kMaxN) return out;
  HostModel hm;
  if (!hm.Prepare(w, uint32_t(timg.size()))) return out;
  out.reserve(timg.size() / 2 + 64);
  VecSink sink{&out};
  cm::Encoder<VecSink> enc(&sink);
  for (uint8_t c : timg)
    for (int b = 7; b >= 0; b--) {
      int y = (c >> b) & 1;
      enc.Code(y, hm.m->P());
      hm.m->Update(y);
    }
  enc.Flush();
  return out;
}

bool SetProfileOverride(const std::vector<int>& ctx, int mix, int in, int jt) {
  g_prof_set = !ctx.empty();
  if (!g_prof_set) return true;
  if (ctx.size() > cm::kNCtx) return false;
  g_prof.nctx = uint8_t(ctx.size());
  for (size_t i = 0; i < ctx.size(); i++) {
    if (ctx[i] < 0 || ctx[i] >= cm::kNCtx) return false;
    g_prof.ctx[i] = uint8_t(ctx[i]);
  }
  g_prof.mix = uint16_t(mix);
  g_prof.in = uint8_t(in);
  g_prof.jt = uint8_t(jt);
  g_prof.quick = 0;
  if (const char* q = std::getenv("PACK_QUICK")) g_prof.quick = uint8_t(std::atoi(q));
  return true;
}

void SetCfgOverride(int sh, int mmb, int smb, int m8b) {
  g_cfg_set = sh > 0;
  g_cfg = cm::Cfg{uint8_t(sh), uint8_t(mmb), uint8_t(smb), uint8_t(m8b)};
}

bool Decompress(const uint8_t* stream, size_t slen, uint32_t n, const Warm& w, Bytes* out,
                uint32_t mark, uint32_t* consumed_at_mark, uint32_t image_len) {
  if (n > cm::kMaxN) return false;
  HostModel hm;
  if (!hm.Prepare(w, image_len ? image_len : n)) return false;
  out->assign(n, 0);
  cm::Decoder dec;
  dec.Init(stream, uint32_t(slen));
  for (uint32_t i = 0; i < n; i++) {
    int c = 0;
    uint32_t used = 0;
    for (int b = 0; b < 8; b++) {
      // Bytes read before this decision are all the decision depends on.
      used = dec.pos;
      int y = dec.Code(hm.m->P());
      hm.m->Update(y);
      c = (c << 1) | y;
    }
    (*out)[i] = uint8_t(c);
    if (mark && i + 1 == mark && consumed_at_mark) *consumed_at_mark = used;
  }
  return true;
}

// ----------------------------------------------------------- boot coder
Bytes BootCompress(const Bytes& data, const boot::Models& m) {
  Bytes out(data.size() * 2 + 16);
  std::unique_ptr<uint8_t[]> table(new uint8_t[2u << boot::kTableBits]());
  out.resize(boot::Encode(data.data(), data.size(), out.data(), table.get(), m));
  return out;
}

bool BootDecompress(const uint8_t* src, size_t slen, size_t n, const boot::Models& m, Bytes* out) {
  std::unique_ptr<uint8_t[]> table(new uint8_t[2u << boot::kTableBits]());
  boot::Dec d;
  d.Init(src, slen, table.get(), m);
  out->resize(n);
  for (size_t i = 0; i < n; i++) (*out)[i] = uint8_t(d.Byte());
  return d.pos <= slen + 4;
}

boot::Models BootSearch(const Bytes& data, int passes, std::string* log) {
  boot::Models best = boot::kDefaultModels;
  std::vector<uint8_t> table(2u << boot::kTableBits);
  Bytes out(data.size() * 2 + 16);
  auto eval = [&](const boot::Models& m) {
    std::fill(table.begin(), table.end(), 0);
    return boot::Encode(data.data(), data.size(), out.data(), table.data(), m);
  };
  size_t bsz = eval(best);
  char line[160];
  if (log) {
    std::snprintf(line, sizeof line, "boot search: start %zu B\n", bsz);
    *log += line;
  }
  // Candidate masks: up to three of the last eight bytes (93 masks); the
  // weights 0..4.  Coordinate descent over the nine slots.
  std::vector<int> masks;
  for (int mk = 0; mk < 256; mk++)
    if (__builtin_popcount(mk) <= 3) masks.push_back(mk);
  for (int pass = 0; pass < passes; pass++) {
    bool improved = false;
    for (int i = 0; i < boot::kModels; i++) {
      for (int mk : masks)
        for (int w = 0; w <= 4; w++) {
          boot::Models t = best;
          if (t.mask[i] == mk && t.weight[i] == w) continue;
          t.mask[i] = uint8_t(mk);
          t.weight[i] = uint8_t(w);
          size_t s = eval(t);
          if (s < bsz) {
            bsz = s;
            best = t;
            improved = true;
          }
        }
      if (log) {
        std::snprintf(line, sizeof line, "  pass %d slot %d: mask %02x weight %d -> %zu B\n", pass, i,
                      best.mask[i], best.weight[i], bsz);
        *log += line;
      }
    }
    if (!improved) break;
  }
  return best;
}

// ------------------------------------------------------------ container
bool ParseHeader(const Bytes& pkg, Header* h, std::string* err) {
  if (pkg.size() < kBlobOff || std::memcmp(pkg.data(), "\x7f" "ELF", 4) != 0 || pkg[56] != 1 ||
      pkg[57] != 0) {
    *err = "not a packed program (need ELF with exactly one program header)";
    return false;
  }
  const uint8_t* p = &pkg[kHdrOff];
  h->payload_off = RdLE32(p);
  h->comp_len = RdLE32(p + 4);
  h->decode_len = RdLE32(p + 8);
  h->image_len = RdLE32(p + 12);
  h->split = RdLE32(p + 16);
  h->dec_clen = RdLE32(p + 20);
  if (uint64_t(h->payload_off) + h->comp_len > pkg.size() || h->payload_off < kBlobOff) {
    *err = "header: stream outside the file";
    return false;
  }
  if (h->decode_len > h->image_len || h->image_len > cm::kMaxN) {
    *err = "header: lengths out of range";
    return false;
  }
  return true;
}

static void PutHeader(Bytes* pkg, const Header& h) {
  uint8_t* p = &(*pkg)[kHdrOff];
  WrLE32(p, h.payload_off);
  WrLE32(p + 4, h.comp_len);
  WrLE32(p + 8, h.decode_len);
  WrLE32(p + 12, h.image_len);
  WrLE32(p + 16, h.split);
  WrLE32(p + 20, h.dec_clen);
}

bool Pack(const Bytes& stage1, const Bytes& image, Bytes* pkg, PackInfo* info, std::string* err,
          uint32_t min_split) {
  if (stage1.size() < kBlobOff) {
    *err = "pack: stage 1 too short";
    return false;
  }
  if (image.size() > cm::kMaxN) {
    *err = "pack: image larger than the stub's limit";
    return false;
  }
  uint32_t nf = uint32_t(image.size()), nd = nf;
  if (min_split && !FindSplit(image, &nd, err, min_split)) return false;
  Bytes timg = image;
  if (!Transform(&timg, true, err)) return false;
  {
    Bytes back = timg;
    if (!Transform(&back, false, err)) return false;
    if (back != image) {
      *err = "pack: address transform is not invertible on this image";
      return false;
    }
  }
  Stage2 s2;
  bool bare = false;
  if (!ExtractStage2(stage1, &s2, &bare, err)) return false;
  Warm w;
  if (!bare) w.s2 = &s2;
  Bytes stream = Compress(timg, w);
  if (stream.empty()) {
    *err = "pack: compression failed (memory?)";
    return false;
  }
  // Measure K by decoding the first Nd bytes (also a partial self-check).
  Bytes dec;
  uint32_t k = 0;
  if (!Decompress(stream.data(), stream.size(), nd, w, &dec, nd, &k, nf)) {
    *err = "pack: decode for K failed";
    return false;
  }
  if (!std::equal(dec.begin(), dec.end(), timg.begin())) {
    *err = "pack: stream does not decode to the image prefix";
    return false;
  }
  if (k == 0 || k > stream.size()) {
    *err = "pack: K out of range";
    return false;
  }
  *pkg = stage1;
  Header h{uint32_t(stage1.size()), uint32_t(stream.size()), nf, nf, nd, k};
  PutHeader(pkg, h);
  pkg->insert(pkg->end(), stream.begin(), stream.end());
  if (info) {
    info->nf = nf;
    info->nd = nd;
    info->k = k;
    info->stream_len = uint32_t(stream.size());
    info->stage1_len = uint32_t(stage1.size());
  }
  return true;
}

bool Cut(const Bytes& pkg, Bytes* cut, std::string* err) {
  Header h;
  if (!ParseHeader(pkg, &h, err)) return false;
  // Same acceptance rule as the running compressor (SPEC "Container header").
  if (!h.payload_off || !h.dec_clen || uint64_t(h.payload_off) + h.comp_len != pkg.size() ||
      h.dec_clen > h.comp_len || !h.split || h.split >= h.image_len) {
    *err = "cut: header not acceptable";
    return false;
  }
  cut->assign(pkg.begin(), pkg.begin() + h.payload_off + h.dec_clen);
  h.comp_len = h.dec_clen;
  h.decode_len = h.split;
  PutHeader(cut, h);
  return true;
}

bool Resplit(const Bytes& pkg, Bytes* out, PackInfo* info, std::string* err, uint32_t min_split) {
  Header h;
  if (!ParseHeader(pkg, &h, err)) return false;
  if (!h.payload_off || uint64_t(h.payload_off) + h.comp_len != pkg.size() || h.decode_len != h.image_len) {
    *err = "resplit: not a whole (uncut) package";
    return false;
  }
  Bytes image;
  if (!Unpack(pkg, &image, err)) return false;
  uint32_t nd = 0;
  if (!FindSplit(image, &nd, err, min_split)) return false;
  // K exactly as Pack measures it: the stream does not depend on the split.
  Stage2 s2;
  bool bare = false;
  if (!ExtractStage2(pkg, &s2, &bare, err)) return false;
  Warm w;
  if (!bare) w.s2 = &s2;
  Bytes timg = image, dec;
  if (!Transform(&timg, true, err)) return false;
  uint32_t k = 0;
  if (!Decompress(pkg.data() + h.payload_off, h.comp_len, nd, w, &dec, nd, &k, h.image_len) ||
      !std::equal(dec.begin(), dec.end(), timg.begin())) {
    *err = "resplit: decode for K failed";
    return false;
  }
  if (k == 0 || k > h.comp_len) {
    *err = "resplit: K out of range";
    return false;
  }
  *out = pkg;
  h.split = nd;
  h.dec_clen = k;
  PutHeader(out, h);
  if (info) {
    info->nf = h.image_len;
    info->nd = nd;
    info->k = k;
    info->stream_len = h.comp_len;
    info->stage1_len = h.payload_off;
  }
  return true;
}

bool Unpack(const Bytes& pkg, Bytes* image, std::string* err) {
  Header h;
  if (!ParseHeader(pkg, &h, err)) return false;
  Stage2 s2;
  bool bare = false;
  if (!ExtractStage2(pkg, &s2, &bare, err)) return false;
  Warm w;
  if (!bare) w.s2 = &s2;
  Bytes dec;
  if (!Decompress(pkg.data() + h.payload_off, h.comp_len, h.decode_len, w, &dec, 0, nullptr,
                  h.image_len)) {
    *err = "unpack: decode failed (memory?)";
    return false;
  }
  image->assign(h.image_len, 0);
  std::copy(dec.begin(), dec.end(), image->begin());
  // Inverse transform of the ranges below decode_len (ranges read from the
  // decoded image's own headers), then the tail stays zero.
  TransformImage(image->data(), h.image_len, h.decode_len, -1);
  return true;
}

}  // namespace packer
