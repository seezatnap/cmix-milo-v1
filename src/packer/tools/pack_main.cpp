// pack_main.cpp - build/pack: the host pack tool (SPEC ch.13 "The pack tool").
//
//   pack stub <stub1.o> <stub2.o> <stage1-out> [--search N] [--flat f] [--models f]
//                       link stage 2, (re-)search the boot models (N passes,
//                       0 = use the spec list), boot-code it, build stage 1
//   pack bare <stage1-out>              stage-1 prefix of a bare container
//   pack pack <stage1> <image> <out> [--min-split N | --nosplit]
//   pack cut <package> <out>            decompressor-only form
//   pack resplit <package> <out>        a --nosplit package with its image's split (Nd, K) in
//                                       the header (= pack pack without --nosplit); exit 3: no split
//   pack unpack <package> <image-out>   reference unpacker
//   pack info <package>                 print the header
//   pack xform <image> <out>            forward address transform (verified)
//   pack sstrip <in> <out>              drop the section header table
//   pack boot <flat> <out>              boot-code a file and verify
//   pack eval <image> [stage1]          stream size, K, round trip (no file)
//   pack macho2elf <macho> <out> [tail] test material (see packer.h)
//   pack symorder <stripped> <lld.map> <order-out>
//                                       function order for the second link
//   pack size <image> [stage1]          stream size only (parameter work)
//   pack gnuorder <stripped> <gnu.map> <order-out>
//                                       GNU ld: greedy input-section order
//   pack ldscript <ld--verbose> <order|-> <out.ld> [--split]
//                                       default script + order (+ encoder split)
//   pack guard <linked> <gnu.map> [--allow-from f,..] [--allow-to s,..]
//                                       cut guard: exit 0 clean, 1 violation, 2 error
//   pack encx <obj.o> <args-out> <entry,...> [keep,...]
//                                       compressor-only sections of the one relocatable
//                                       object: objcopy rename arguments (@args-out) and
//                                       the entries' renamed sections (args-out.entries)
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "packer/packer.h"
#include "packer/x86t.h"

using namespace packer;

namespace {

int Fail(const std::string& m) {
  std::fprintf(stderr, "pack: %s\n", m.c_str());
  return 1;
}

bool Load(const char* p, Bytes* b) {
  if (ReadFile(p, b)) return true;
  std::fprintf(stderr, "pack: cannot read %s\n", p);
  return false;
}

double Now() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

void PrintHeader(const Bytes& pkg) {
  Header h;
  std::string err;
  if (!ParseHeader(pkg, &h, &err)) {
    std::printf("invalid: %s\n", err.c_str());
    return;
  }
  std::printf("payload_off %u\ncomp_len    %u\ndecode_len  %u\nimage_len   %u\nsplit (Nd)  %u\ndec_clen(K) %u\n",
              h.payload_off, h.comp_len, h.decode_len, h.image_len, h.split, h.dec_clen);
  Stage2 s2;
  bool bare;
  if (ExtractStage2(pkg, &s2, &bare, &err))
    std::printf("stage 2     %s\n",
                bare ? "none (bare container)"
                     : (std::to_string(s2.flat.size()) + " B flat, code " + std::to_string(s2.code_len) +
                        ", mem " + std::to_string(s2.mem_len) + ", boot-coded " +
                        std::to_string(RdLE64(&pkg[24]) - kS1Base - kBlobOff) + " B")
                           .c_str());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: pack <stub|bare|pack|cut|unpack|info|xform|sstrip|boot|eval|macho2elf> ...\n");
    return 2;
  }
  std::string cmd = argv[1];
  std::string err;
  if (cmd == "stub" && argc >= 5) {
    Bytes o1, o2;
    if (!Load(argv[2], &o1) || !Load(argv[3], &o2)) return 1;
    int passes = 0;
    const char* flat_out = nullptr;
    const char* models_out = nullptr;
    uint32_t profile = 3;
    for (int i = 5; i + 1 < argc; i += 2) {
      if (!std::strcmp(argv[i], "--search")) passes = std::atoi(argv[i + 1]);
      else if (!std::strcmp(argv[i], "--flat")) flat_out = argv[i + 1];
      else if (!std::strcmp(argv[i], "--models")) models_out = argv[i + 1];
      else if (!std::strcmp(argv[i], "--profile")) {
        if (!std::strcmp(argv[i + 1], "fast")) profile = 1;
        else if (!std::strcmp(argv[i + 1], "legacy")) profile = 0;
        else if (!std::strcmp(argv[i + 1], "max")) profile = 3;
        else if (!std::strcmp(argv[i + 1], "quick")) profile = 2;
        else return Fail("--profile quick|fast|max|legacy");
      }
      else return Fail(std::string("unknown option ") + argv[i]);
    }
    Stage1Code c;
    Stage2 s2;
    if (!LoadStage1(o1, &c, &err) || !LinkStage2(o2, &s2, &err)) return Fail(err);
    s2.profile = profile;
    WrLE32(&s2.flat[12], profile);  // the search and the boot coder see the final bytes
    boot::Models m = boot::kDefaultModels;
    if (passes > 0) {
      std::string log;
      m = BootSearch(s2.flat, passes, &log);
      std::fputs(log.c_str(), stderr);
    }
    Bytes s1;
    if (!BuildStage1(&c, &s2, m, &s1, &err)) return Fail(err);
    if (!WriteFile(argv[4], s1)) return Fail("cannot write output");
    if (flat_out && !WriteFile(flat_out, s2.flat)) return Fail("cannot write flat");
    if (models_out) {
      Bytes mb(m.mask, m.mask + 9);
      mb.insert(mb.end(), m.weight, m.weight + 9);
      if (!WriteFile(models_out, mb)) return Fail("cannot write models");
    }
    std::printf("stage 2: %zu B flat (code %u, mem %u) -> %zu B boot-coded; stage-1 code %zu B; stage 1 file %zu B\n",
                s2.flat.size(), s2.code_len, s2.mem_len, s1.size() - kBlobOff - c.code.size(),
                c.code.size(), s1.size());
    std::printf("profile: %s\n", profile == 2 ? "quick" : profile == 1 ? "fast" : profile == 3 ? "max" : "legacy");
    std::printf("models:");
    for (int i = 0; i < 9; i++) std::printf(" %02x/%d", m.mask[i], m.weight[i]);
    std::printf("\n");
    return 0;
  }
  if (cmd == "bare" && argc == 3) {
    Bytes s1;
    if (!BuildStage1(nullptr, nullptr, boot::kDefaultModels, &s1, &err)) return Fail(err);
    return WriteFile(argv[2], s1) ? 0 : Fail("cannot write output");
  }
  if (cmd == "pack" && argc >= 5) {
    Bytes s1, img, pkg;
    if (!Load(argv[2], &s1) || !Load(argv[3], &img)) return 1;
    uint32_t min_split = 32768;
    for (int i = 5; i < argc; i++) {
      if (!std::strcmp(argv[i], "--nosplit")) min_split = 0;
      else if (!std::strcmp(argv[i], "--min-split") && i + 1 < argc) min_split = uint32_t(std::atoi(argv[++i]));
      else return Fail(std::string("unknown option ") + argv[i]);
    }
    PackInfo pi;
    double t0 = Now();
    if (!Pack(s1, img, &pkg, &pi, &err, min_split)) return Fail(err);
    if (!WriteFile(argv[4], pkg, true)) return Fail("cannot write output");
    std::printf("image %u B (Nd %u) -> stream %u B, K %u; stage 1 %u B; package %zu B, cut %u B (%.1f s)\n",
                pi.nf, pi.nd, pi.stream_len, pi.k, pi.stage1_len, pkg.size(), pi.stage1_len + pi.k,
                Now() - t0);
    return 0;
  }
  if (cmd == "resplit" && argc == 4) {
    Bytes pkg, out;
    if (!Load(argv[2], &pkg)) return 1;
    PackInfo pi;
    if (!Resplit(pkg, &out, &pi, &err)) {
      std::fprintf(stderr, "pack: %s\n", err.c_str());
      return 3;
    }
    if (!WriteFile(argv[3], out, true)) return Fail("cannot write output");
    std::printf("resplit: image %u B (Nd %u), stream %u B, K %u; package %zu B, cut %u B\n", pi.nf, pi.nd,
                pi.stream_len, pi.k, out.size(), pi.stage1_len + pi.k);
    return 0;
  }
  if (cmd == "cut" && argc == 4) {
    Bytes pkg, cut;
    if (!Load(argv[2], &pkg)) return 1;
    if (!Cut(pkg, &cut, &err)) return Fail(err);
    return WriteFile(argv[3], cut, true) ? 0 : Fail("cannot write output");
  }
  if (cmd == "unpack" && argc == 4) {
    Bytes pkg, img;
    if (!Load(argv[2], &pkg)) return 1;
    if (!Unpack(pkg, &img, &err)) return Fail(err);
    return WriteFile(argv[3], img) ? 0 : Fail("cannot write output");
  }
  if (cmd == "info" && argc == 3) {
    Bytes pkg;
    if (!Load(argv[2], &pkg)) return 1;
    PrintHeader(pkg);
    return 0;
  }
  if (cmd == "xform" && argc == 4) {
    Bytes img;
    if (!Load(argv[2], &img)) return 1;
    Bytes t = img;
    if (!Transform(&t, true, &err)) return Fail(err);
    Bytes b = t;
    if (!Transform(&b, false, &err) || b != img) return Fail("transform not invertible");
    return WriteFile(argv[3], t) ? 0 : Fail("cannot write output");
  }
  if (cmd == "sstrip" && argc == 4) {
    Bytes in, out;
    if (!Load(argv[2], &in)) return 1;
    if (!SStrip(in, &out, &err)) {
      std::fprintf(stderr, "pack: %s\n", err.c_str());
      return 2;
    }
    return WriteFile(argv[3], out, true) ? 0 : Fail("cannot write output");
  }
  if (cmd == "boot" && argc == 4) {
    Bytes in, back;
    if (!Load(argv[2], &in)) return 1;
    Bytes o = BootCompress(in, boot::kDefaultModels);
    if (!BootDecompress(o.data(), o.size(), in.size(), boot::kDefaultModels, &back) || back != in)
      return Fail("boot round trip failed");
    std::printf("%zu -> %zu B\n", in.size(), o.size());
    return WriteFile(argv[3], o) ? 0 : Fail("cannot write output");
  }
  if (cmd == "eval" && argc >= 3) {
    Bytes img, s1;
    if (!Load(argv[2], &img)) return 1;
    if (argc >= 4) {
      if (!Load(argv[3], &s1)) return 1;
    } else if (!BuildStage1(nullptr, nullptr, boot::kDefaultModels, &s1, &err)) {
      return Fail(err);
    }
    Bytes pkg, back;
    PackInfo pi;
    double t0 = Now();
    uint32_t nd = 0;
    uint32_t ms = FindSplit(img, &nd, &err) ? 32768 : 0;
    if (!Pack(s1, img, &pkg, &pi, &err, ms)) return Fail(err);
    double t1 = Now();
    if (!Unpack(pkg, &back, &err)) return Fail(err);
    double t2 = Now();
    std::printf("image %u B, Nd %u: stream %u B (%.3f bpc), K %u; round trip %s; pack %.1f s, unpack %.1f s\n",
                pi.nf, pi.nd, pi.stream_len, 8.0 * pi.stream_len / pi.nf, pi.k,
                back == img ? "OK" : "MISMATCH", t1 - t0, t2 - t1);
    return back == img ? 0 : 1;
  }
  if (cmd == "symorder" && argc == 5) {  // <stripped image> <lld map> <order-out>
    Bytes img, map;
    if (!Load(argv[2], &img) || !Load(argv[3], &map)) return 1;
    if (!Transform(&img, true, &err)) return Fail(err);
    std::string order;
    if (!SymOrderFromLldMap(img, std::string(map.begin(), map.end()), &order, &err)) return Fail(err);
    Bytes ob(order.begin(), order.end());
    return WriteFile(argv[4], ob) ? 0 : Fail("cannot write output");
  }
  if (cmd == "gnuorder" && argc == 5) {  // <stripped image> <GNU ld map> <order-out>
    Bytes img, map;
    if (!Load(argv[2], &img) || !Load(argv[3], &map)) return 1;
    if (!Transform(&img, true, &err)) return Fail(err);
    std::vector<std::string> ord;
    if (!SectionOrderFromGnuMap(img, std::string(map.begin(), map.end()), &ord, &err)) return Fail(err);
    std::string o;
    for (auto& n : ord) o += n + "\n";
    std::printf("gnuorder: %zu input sections ordered\n", ord.size());
    return WriteFile(argv[4], Bytes(o.begin(), o.end())) ? 0 : Fail("cannot write output");
  }
  if (cmd == "ldscript" && argc >= 5) {  // <ld --verbose output> <order-file|-> <out.ld> [--split]
    Bytes def, ordb;
    if (!Load(argv[2], &def)) return 1;
    std::vector<std::string> ord;
    if (std::strcmp(argv[3], "-") != 0) {
      if (!Load(argv[3], &ordb)) return 1;
      std::string l;
      for (uint8_t c : ordb) {
        if (c == '\n') {
          if (!l.empty()) ord.push_back(l);
          l.clear();
        } else if (c != '\r') {
          l += char(c);
        }
      }
      if (!l.empty()) ord.push_back(l);
    }
    bool split = argc >= 6 && !std::strcmp(argv[5], "--split");
    std::string out;
    if (!MakeLdScript(std::string(def.begin(), def.end()), ord, split, &out, &err)) return Fail(err);
    return WriteFile(argv[4], Bytes(out.begin(), out.end())) ? 0 : Fail("cannot write output");
  }
  if (cmd == "encx" && (argc == 5 || argc == 6)) {  // <object> <objcopy args out> <entry,...> [keep,...]
    Bytes obj;
    if (!Load(argv[2], &obj)) return 1;
    std::vector<std::string> ents, keep, mv, es;
    auto list = [](const char* s, std::vector<std::string>* v) {
      std::string cur;
      for (const char* p = s;; p++) {
        if (*p == ',' || !*p) {
          if (!cur.empty()) v->push_back(cur);
          cur.clear();
          if (!*p) break;
        } else {
          cur += *p;
        }
      }
    };
    list(argv[4], &ents);
    if (argc == 6) list(argv[5], &keep);
    std::string rep;
    if (!EncoderSections(obj, ents, keep, &mv, &es, &rep, &err)) return Fail(err);
    std::string a, b;
    for (const std::string& n : mv) a += "--rename-section " + n + "=.encx" + n + "\n";
    for (const std::string& n : es) b += (b.empty() ? "" : ",") + (".encx" + n);
    b += "\n";
    std::fputs(rep.c_str(), stdout);
    if (!WriteFile(argv[3], Bytes(a.begin(), a.end()))) return Fail("cannot write output");
    return WriteFile(std::string(argv[3]) + ".entries", Bytes(b.begin(), b.end())) ? 0 : Fail("cannot write output");
  }
  if (cmd == "guard" && argc >= 4) {  // <linked image> <GNU ld map> [--allow-from a,b] [--allow-to x,y]
    Bytes img, map;
    if (!Load(argv[2], &img) || !Load(argv[3], &map)) return 2;
    std::vector<std::string> af, at;
    auto split_list = [](const char* s, std::vector<std::string>* v) {
      std::string cur;
      for (const char* p = s;; p++) {
        if (*p == ',' || !*p) {
          if (!cur.empty()) v->push_back(cur);
          cur.clear();
          if (!*p) break;
        } else {
          cur += *p;
        }
      }
    };
    for (int i = 4; i + 1 < argc; i += 2) {
      if (!std::strcmp(argv[i], "--allow-from")) split_list(argv[i + 1], &af);
      else if (!std::strcmp(argv[i], "--allow-to")) split_list(argv[i + 1], &at);
    }
    std::string rep;
    bool ok = CutGuard(img, std::string(map.begin(), map.end()), af, at, &rep, &err);
    if (!err.empty()) {
      std::fprintf(stderr, "pack: %s\n", err.c_str());
      return 2;
    }
    std::fputs(rep.c_str(), stdout);
    return ok ? 0 : 1;
  }
  if (cmd == "size" && argc >= 3) {  // compress only; for parameter work
    Bytes s1;
    Stage2 s2;
    bool bare = true;
    if (argc >= 4 && (!Load(argv[3], &s1) || !ExtractStage2(s1, &s2, &bare, &err))) return Fail(err);
    Warm w;
    if (!bare) w.s2 = &s2;
    if (const char* c = std::getenv("PACK_CFG")) {  // "sh,mmb,smb,m8b"
      int a = 0, b = 0, cc = 0, d = 0;
      if (std::sscanf(c, "%d,%d,%d,%d", &a, &b, &cc, &d) == 4) SetCfgOverride(a, b, cc, d);
    }
    // PACK_CTX="0,1,5,..." (context slots) PACK_MIX=0x1ff PACK_IN=15 PACK_JT=1
    if (const char* c = std::getenv("PACK_CTX")) {
      std::vector<int> v;
      for (const char* q = c; *q;) {
        v.push_back(std::atoi(q));
        while (*q && *q != ',') q++;
        if (*q) q++;
      }
      const char* mx = std::getenv("PACK_MIX");
      const char* in = std::getenv("PACK_IN");
      const char* jt = std::getenv("PACK_JT");
      if (!SetProfileOverride(v, mx ? int(std::strtol(mx, nullptr, 0)) : 0x1FF, in ? std::atoi(in) : 15,
                              jt ? std::atoi(jt) : 1))
        return Fail("bad PACK_CTX");
    }
    double t0 = Now();
    for (int i = 2; i < 3; i++) {
      Bytes img;
      if (!Load(argv[i], &img)) return 1;
      if (!Transform(&img, true, &err)) return Fail(err);
      Bytes st = Compress(img, w);
      std::printf("%s: %zu -> %zu (%.1f s)\n", argv[i], img.size(), st.size(), Now() - t0);
    }
    return 0;
  }
  if (cmd == "macho2elf" && argc >= 4) {
    Bytes in, out;
    if (!Load(argv[2], &in)) return 1;
    double tail = argc >= 5 ? std::atof(argv[4]) : 0.2;
    if (!MachoToElf(in, tail, &out, &err)) return Fail(err);
    return WriteFile(argv[3], out) ? 0 : Fail("cannot write output");
  }
  std::fprintf(stderr, "pack: bad command or arguments\n");
  return 2;
}
