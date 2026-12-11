// bundle.cpp - see bundle.h.
#include "coder/bundle.h"

#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>

#include "coder/container.h"

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace coder {
namespace bundle {
namespace {

constexpr long kHead = 144;  // ELF header + one program header + the stub's six fields
uint8_t g_buf[1 << 20];      // copy buffer (bss); also holds the program part (< 1 MiB) in WriteArchive

bool ReadAt(FILE* f, long off, uint8_t* dst, size_t n) {
  return fseek(f, off, SEEK_SET) == 0 && fread(dst, 1, n, f) == n;
}

// Copy `len` bytes (to the end of `in`: len = -1) from the position of `in`
// to `out`; returns the number of bytes copied, -1 on a write error.
long Copy(FILE* in, long len, FILE* out) {
  long done = 0;
  while (done != len) {
    size_t want = len < 0 || len - done > long(sizeof(g_buf)) ? sizeof(g_buf) : size_t(len - done);
    size_t n = fread(g_buf, 1, want, in);
    if (n == 0) break;
    if (fwrite(g_buf, 1, n, out) != n) return -1;
    done += long(n);
  }
  return done;
}

}  // namespace

std::string SelfFile() {
  std::string p = OwnPath("");
  if (!p.empty()) return p;
#if defined(__APPLE__)
  char buf[4096];
  uint32_t n = sizeof(buf);
  return _NSGetExecutablePath(buf, &n) == 0 ? std::string(buf) : std::string();
#else
  return "/proc/self/exe";
#endif
}

bool Open(const std::string& path, File* f) {
  FILE* fp = fopen(path.c_str(), "rb");
  if (!fp) return false;
  uint8_t head[kHead], tail[13];
  const long size = fseek(fp, 0, SEEK_END) == 0 ? ftell(fp) : -1;
  bool ok = size >= kHead + long(sizeof(tail)) && ReadAt(fp, 0, head, kHead) &&
            ReadAt(fp, size - long(sizeof(tail)), tail, sizeof(tail));
  fclose(fp);
  if (!ok) return false;
  const char tag = char(tail[12]);
  const bool comp = tag == kComp || tag == kCompArcDict || tag == kCompPacked;
  const int k = tag == kArchiveDict ? 3 : (comp || tag == kArchive) ? 2 : 0;
  if (!k) return false;
  uint64_t len[3], sum = 0;
  for (int i = 0; i < k; i++) sum += len[i] = uint32_t(GetLE32(tail + 12 - 4 * k + 4 * i));
  if (sum + 4 * k + 1 + kHead > uint64_t(size)) return false;
  const uint64_t prog = uint64_t(size) - 1 - 4 * k - sum;
  const bool elf = head[0] == 0x7F && head[1] == 'E' && head[2] == 'L' && head[3] == 'F';
  const bool macho = head[0] == 0xCF && head[1] == 0xFA && head[2] == 0xED && head[3] == 0xFE;
  if (!elf && !macho) return false;
  // a packed program (one program header): its stream ends where the blocks begin
  if (elf && head[56] == 1 && head[57] == 0 &&
      uint64_t(uint32_t(GetLE32(head + 120))) + uint32_t(GetLE32(head + 124)) != prog)
    return false;
  f->path = path;
  f->tag = tag;
  f->program = {0, prog};
  Part* order[3];
  if (comp) order[0] = &f->dict, order[1] = &f->weights;
  else if (tag == kArchive) order[0] = &f->weights, order[1] = &f->payload;
  else order[0] = &f->weights, order[1] = &f->dict, order[2] = &f->payload;
  uint64_t off = prog;
  for (int i = 0; i < k; i++) {
    *order[i] = {off, len[i]};
    off += len[i];
  }
  return true;
}

bool Extract(const File& f, const Part& p, const char* out) {
  FILE* in = fopen(f.path.c_str(), "rb");
  if (!in) return false;
  FILE* o = fopen(out, "wb");
  bool ok = o && fseek(in, long(p.off), SEEK_SET) == 0 && Copy(in, long(p.len), o) == long(p.len);
  if (o && fclose(o) != 0) ok = false;
  fclose(in);
  return ok;
}

bool WriteArchive(const File& comp, const char* payload, const char* out) {
  FILE* in = fopen(comp.path.c_str(), "rb");
  FILE* pl = fopen(payload, "rb");
  // written in place: the payload is never the file named `out` (RunSelf uses .reforge.payload)
  FILE* o = in && pl ? fopen(out, "wb") : nullptr;
  bool ok = o && comp.program.len <= sizeof(g_buf) && ReadAt(in, 0, g_buf, comp.program.len);
  const uint64_t dlen = ok ? DeriveDecompressor(g_buf, comp.program.len) : 0;
  ok = ok && fwrite(g_buf, 1, dlen, o) == dlen;
  ok = ok && fseek(in, long(comp.weights.off), SEEK_SET) == 0 && Copy(in, long(comp.weights.len), o) == long(comp.weights.len);
  const bool with_dict = comp.tag == kCompArcDict;
  ok = ok && (!with_dict || (fseek(in, long(comp.dict.off), SEEK_SET) == 0 &&
                             Copy(in, long(comp.dict.len), o) == long(comp.dict.len)));
  const long plen = ok ? Copy(pl, -1, o) : -1;
  ok = ok && plen >= 0 && plen < (long(1) << 32);
  uint8_t t[13];
  int n = 0;
  PutLE32(t + n, int32_t(uint32_t(comp.weights.len))), n += 4;
  if (with_dict) PutLE32(t + n, int32_t(uint32_t(comp.dict.len))), n += 4;
  PutLE32(t + n, int32_t(uint32_t(plen))), n += 4;
  t[n++] = uint8_t(with_dict ? kArchiveDict : kArchive);
  ok = ok && fwrite(t, 1, size_t(n), o) == size_t(n);
  if (o && fclose(o) != 0) ok = false;
  if (pl) fclose(pl);
  if (in) fclose(in);
  return ok && chmod(out, 0755) == 0;
}

bool RunSelf(CompressFn compress, DecompressFn decompress, DecompressFn unpack, int* rc) {
  File f;
  if (!Open(SelfFile(), &f)) return false;
  static const char kDict[] = ".reforge.dic", kWeights[] = ".reforge.c5", kPayload[] = ".reforge.payload";
  const bool packed = f.tag == kCompPacked;
  const bool comp = f.tag == kComp || f.tag == kCompArcDict || packed;
  *rc = -1;
  // a packed dictionary block goes to kPayload first (free until the compression writes it)
  if ((f.dict.len && !Extract(f, f.dict, packed ? kPayload : kDict)) ||
      (f.weights.len && !Extract(f, f.weights, kWeights)) || (!comp && !Extract(f, f.payload, kPayload))) {
    fprintf(stderr, "E168\nE256\n");
    return true;
  }
  // the bundled files, whatever the environment says ("": no transformer)
  setenv("REFORGE_WEIGHTS", f.weights.len ? kWeights : "", 1);
  setenv("REFORGE_TF_DICT", f.dict.len ? kDict : "", 1);
  if (packed) {
    // decoded in a child process, the parent waits (see bundle.h)
    fflush(nullptr);
    const pid_t pid = fork();
    if (pid == 0) _exit(unpack(kPayload, kDict) == 0 ? 0 : 1);
    int st = 0;
    if (pid < 0 || waitpid(pid, &st, 0) != pid || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
      fprintf(stderr, "E169\nE256\n");
      return true;
    }
    remove(kPayload);
  }
  if (comp) {
    *rc = compress(f.dict.len ? kDict : "-", "enwik9", kPayload);
    if (*rc == 0 && !WriteArchive(f, kPayload, "archive9")) {
      fprintf(stderr, "E170\nE256\n");
      *rc = -1;
    }
  } else {
    *rc = decompress(kPayload, "enwik9");
  }
  if (*rc == 0) {
    remove(kDict);
    remove(kWeights);
    remove(kPayload);
  }
  return true;
}

}  // namespace bundle
}  // namespace coder
