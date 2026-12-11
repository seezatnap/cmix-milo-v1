// stub2.cpp - stage 2 of the self-extracting stub (SPEC ch.13 "Stage 2: the
// unpacker").  Freestanding x86-64 Linux code: no C library, raw system
// calls, linked at 0x10000000 by the pack tool's own linker (stub_link.cpp),
// entry `s2_entry` at offset 16 behind the 16-byte descriptor
// {file_len, code_len, mem_len, 0}.  Stage 1 calls it with the original
// stack pointer and the address of the 24-byte header (0x400078).
//
// Build (see src/packer/module.mk):
//   clang++ --target=x86_64-unknown-linux-gnu -std=c++17 -Os -ffreestanding
//     -fno-exceptions -fno-rtti -fno-asynchronous-unwind-tables
//     -fno-stack-protector -fcf-protection=none -fno-pic -mcmodel=small
//     -fno-jump-tables -fno-threadsafe-statics -c stub2.cpp
// (on a linux/x86-64 host plain g++ with the same flags works too).
//
// -DSTUB2_PROBE: write the image to stdout and exit 0 (120 on a write
//   error) instead of executing it (SPEC "probe variant").
// -DSTUB2_HOSTED: compile the unpack core for the host (tests): no entry,
//   no system calls; see Stub2HostedUnpack().
//
// Exit statuses: 101 header fields out of range; 102/103/104 open/seek/read
// of /proc/self/exe; 111 memory for the model; 107 memfd/write/exec; the
// stub prints nothing.
#include <stddef.h>
#include <stdint.h>

#include "packer/cm_core.h"

namespace {

using namespace packer;

constexpr uint32_t kBase = 0x10000000u;

// --------------------------------------------------------- unpack core
// IO policy: Alloc returns zeroed memory or null; Read fills the stream.
template <class Io>
int UnpackCore(Io& io, const uint8_t* flat, const uint32_t* hdr, cm::Model* model,
               uint8_t** img_out, uint32_t* img_len) {
  uint32_t payload_off = hdr[0], comp_len = hdr[1], decode_len = hdr[2], image_len = hdr[3];
  if (comp_len > cm::kMaxN || image_len > cm::kMaxN || decode_len > image_len) return 101;
  uint32_t file_len = RdLE32(flat), code_len = RdLE32(flat + 4);
  uint8_t* in = (uint8_t*)io.Alloc(comp_len + 16);
  uint32_t olen = image_len > file_len ? image_len : file_len;
  uint8_t* out = (uint8_t*)io.Alloc(olen + 16);
  if (!in || !out) return 111;
  int st = io.Read(payload_off, comp_len, in);
  if (st) return st;
  // Warm-up preparation: own flat image, code part forward-transformed as
  // if loaded at kBase (it is), one code range [0, code_len).
  for (uint32_t i = 0; i < file_len; i++) out[i] = flat[i];
  TransformRange(out, 0, code_len, kBase, 0, 1);
  cm::Mem mem{&Io::AllocCb, &io};
#if defined(PACKER_STUB_PROFILE)
  if (RdLE32(flat + 12) != PACKER_STUB_PROFILE) return 111;  // built for another profile
#endif
  if (!model->Init(mem, cm::CfgFor(image_len), cm::ProfileById(RdLE32(flat + 12)))) return 111;
  model->Warmup(out, file_len, code_len, kBase);
  model->BeginImage();
  cm::Decoder dec;
  dec.Init(in, comp_len);
  for (uint32_t i = 0; i < decode_len; i++) {
    int c = 0;
    for (int b = 0; b < 8; b++) {
      int y = dec.Code(model->P());
      model->Update(y);
      c = (c << 1) | y;
    }
    out[i] = uint8_t(c);
  }
  // Inverse transform of the executable ranges below decode_len (ranges
  // from the decoded image's own ELF header), then the zero-filled tail.
  TransformImage(out, decode_len, decode_len, -1);
  for (uint32_t i = decode_len; i < image_len; i++) out[i] = 0;
  *img_out = out;
  *img_len = image_len;
  return 0;
}

}  // namespace

#ifdef STUB2_HOSTED
// ------------------------------------------------------------ host test
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
struct HostIo {
  const uint8_t* file;
  size_t file_len;
  std::vector<void*> blocks;
  ~HostIo() {
    for (void* p : blocks) std::free(p);
  }
  void* Alloc(size_t n) {
    void* p = std::calloc(1, n);
    if (p) blocks.push_back(p);
    return p;
  }
  static void* AllocCb(size_t n, void* ctx) { return static_cast<HostIo*>(ctx)->Alloc(n); }
  int Read(uint32_t off, uint32_t len, uint8_t* dst) {
    if (off > file_len) return 103;
    if (len > file_len - off) return 104;
    std::memcpy(dst, file + off, len);
    return 0;
  }
};
}  // namespace

// Runs the stub's unpack core on a package held in memory, with `flat` as
// the stage-2 image the stub would find at its load address.  Returns the
// stub's exit status (0 = success) and the image.
int Stub2HostedUnpack(const uint8_t* flat, const uint8_t* file, size_t file_len,
                      std::vector<uint8_t>* image) {
  if (file_len < 144) return 101;
  uint32_t hdr[6];
  for (int i = 0; i < 6; i++) hdr[i] = RdLE32(file + 120 + 4 * i);
  HostIo io{file, file_len, {}};
  cm::Model* model = new cm::Model;
  uint8_t* img = nullptr;
  uint32_t n = 0;
  int st = UnpackCore(io, flat, hdr, model, &img, &n);
  if (!st) image->assign(img, img + n);
  delete model;
  return st;
}

#else
// ------------------------------------------------------- freestanding
extern "C" {
// The compiler may emit calls to these.
void* memset(void* d, int c, size_t n) {
  void* r = d;
  __asm__ volatile("rep stosb" : "+D"(d), "+c"(n) : "a"(c) : "memory");
  return r;
}
void* memcpy(void* d, const void* s, size_t n) {
  void* r = d;
  __asm__ volatile("rep movsb" : "+D"(d), "+S"(s), "+c"(n) : : "memory");
  return r;
}
void* memmove(void* d, const void* s, size_t n) {  // gcc may emit it
  uint8_t* dp = (uint8_t*)d;
  const uint8_t* sp = (const uint8_t*)s;
  if (dp <= sp || dp >= sp + n) return memcpy(d, s, n);
  dp += n - 1;
  sp += n - 1;
  // backward copy in asm: a C loop could be turned back into a memmove call
  __asm__ volatile("std\n\trep movsb\n\tcld" : "+D"(dp), "+S"(sp), "+c"(n) : : "memory");
  return d;
}
}

namespace {

inline long Sys(long n, long a = 0, long b = 0, long c = 0, long d = 0, long e = 0, long f = 0) {
  long r;
  register long r10 __asm__("r10") = d;
  register long r8 __asm__("r8") = e;
  register long r9 __asm__("r9") = f;
  __asm__ volatile("syscall"
                   : "=a"(r)
                   : "a"(n), "D"(a), "S"(b), "d"(c), "r"(r10), "r"(r8), "r"(r9)
                   : "rcx", "r11", "memory");
  return r;
}
enum { kRead = 0, kWrite = 1, kOpen = 2, kClose = 3, kLseek = 8, kMmap = 9, kReadlink = 89,
       kExit = 60, kMemfd = 319, kExecveat = 322 };

[[noreturn]] inline void Exit(int st) {
  for (;;) Sys(kExit, st);
}

const char kSelf[] = "/proc/self/exe";

struct StubIo {
  void* Alloc(size_t n) {
    n = (n + 4095) & ~size_t(4095);
    long r = Sys(kMmap, 0, long(n), 3, 0x22, -1, 0);
    return (unsigned long)r > (unsigned long)-4096L ? nullptr : (void*)r;
  }
  static void* AllocCb(size_t n, void* ctx) { return static_cast<StubIo*>(ctx)->Alloc(n); }
  int Read(uint32_t off, uint32_t len, uint8_t* dst) {
    long fd = Sys(kOpen, (long)kSelf, 0);
    if (fd < 0) return 102;
    if (Sys(kLseek, fd, off, 0) != long(off)) return 103;
    uint32_t got = 0;
    while (got < len) {
      long r = Sys(kRead, fd, (long)(dst + got), len - got);
      if (r <= 0) return 104;
      got += uint32_t(r);
    }
    Sys(kClose, fd);
    return 0;
  }
};

bool WriteAll(long fd, const uint8_t* p, uint32_t n) {
  while (n) {
    long r = Sys(kWrite, fd, (long)p, n);
    if (r <= 0) return false;
    p += r;
    n -= uint32_t(r);
  }
  return true;
}

cm::Model g_model;  // bss, no constructor
[[maybe_unused]] uint8_t g_trail[4096 + 20];

}  // namespace

extern "C" __attribute__((section(".text.s2entry"), noreturn, used)) void s2_entry(long* sp,
                                                                                const uint32_t* hdr) {
  long argc = sp[0];
  char** argv = (char**)(sp + 1);
  char** envp = argv + argc + 1;
  StubIo io;
  uint8_t* img;
  uint32_t n;
  int st = UnpackCore(io, (const uint8_t*)(uintptr_t)kBase, hdr, &g_model, &img, &n);
  if (st) Exit(st);
#ifdef STUB2_PROBE
  (void)argv;
  (void)envp;
  Exit(WriteAll(1, img, n) ? 0 : 120);
#else
  // Self-path trailer: path, u32 length, "B5C2SELFPATH_V1\0".
  long pl = Sys(kReadlink, (long)kSelf, (long)g_trail, 4096);
  uint32_t tl = 0;
  if (pl > 0 && pl < 4096) {
    static const char kMark[16] = "B5C2SELFPATH_V1";
    tl = uint32_t(pl);
    WrLE32(g_trail + tl, uint32_t(pl));
    for (int i = 0; i < 16; i++) g_trail[tl + 4 + i] = uint8_t(kMark[i]);
    tl += 20;
  }
  static const char kName[] = "cmix";
  long fd = Sys(kMemfd, (long)kName, 0);
  if (fd >= 0) {
    if (WriteAll(fd, img, n) && WriteAll(fd, g_trail, tl))
      Sys(kExecveat, fd, (long)"", (long)argv, (long)envp, 0x1000);
    Sys(kClose, fd);
  }
  Exit(107);
#endif
}
#endif
