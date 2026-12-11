// packer.h - the self-extracting packer (SPEC ch.13), host side.
//
// The packed file:  [stage 1: ELF hdr | 1 phdr | 24-byte header | 18-byte
// model list | boot-coded stage 2 | stage-1 code] [stream].  Stage 1 maps
// memory, decodes stage 2 (a freestanding CM decoder, stub2.cpp) and calls
// it; stage 2 decodes the stream (cm_core.h), undoes the address transform,
// zero-fills the cut tail and execs the image from a memfd.
//
// Layout decisions (spec deviations, all inside the packer):
//  * The boot-coded stage 2 sits directly behind the model list (offset 162)
//    and the stage-1 code follows it; e_entry points at the code.  The host
//    can therefore find and decode stage 2 from any package without side
//    files, and the stage-1 code needs no relocation.
//  * The flat stage-2 image starts with a 16-byte descriptor
//    {file_len, code_len, mem_len, profile} (u32 LE) written by our linker; the
//    entry is at offset 16.  So the reference unpacker can run the warm-up
//    from the package alone, and stage 2 needs no linker symbols.
//  * A "bare" package (no real stub: blob and code empty, e_entry = 162) is
//    a valid container for the reference tools; it is coded without warm-up.
//
// All functions are deterministic; none of them use threads.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "packer/boot_cm.h"

namespace packer {

using Bytes = std::vector<uint8_t>;

constexpr uint32_t kS2Base = 0x10000000u;   // stage-2 load address
constexpr uint32_t kS1Base = 0x400000u;     // stage-1 load address
constexpr uint32_t kHdrOff = 120;           // six u32 fields
constexpr uint32_t kModelsOff = 144;        // 9 masks + 9 weights
constexpr uint32_t kBlobOff = 162;          // boot-coded stage 2
constexpr uint32_t kS2DescLen = 16;         // stage-2 descriptor

struct Header {
  uint32_t payload_off, comp_len, decode_len, image_len, split, dec_clen;
};

// Stage-2 flat image plus its derived lengths.
struct Stage2 {
  Bytes flat;          // includes the 16-byte descriptor
  uint32_t code_len = 0;
  uint32_t mem_len = 0;  // page-rounded, includes bss
  uint32_t profile = 0;  // model profile (descriptor word 3): 0 legacy max, 1 fast, 2 quick, 3 max
};

// ---------------------------------------------------------------- ELF
// The bundled section stripper (SPEC ch.2 "The section stripper").
bool SStrip(const Bytes& in, Bytes* out, std::string* err);
// Nd: file offset of the last PT_LOAD with p_filesz > 0; it must end at the
// end of the file, be >= min_len bytes long and start no earlier than a
// quarter of the file; no executable range may straddle it.
bool FindSplit(const Bytes& img, uint32_t* nd, std::string* err, uint32_t min_len = 32768);
// Forward / inverse address transform of all executable ranges.
bool Transform(Bytes* img, bool forward, std::string* err);

// -------------------------------------------------------------- codec
// Warm-up material: the flat stage-2 image (nullptr / empty = no warm-up).
struct Warm {
  const Stage2* s2 = nullptr;
};
// Code a transformed image into a raw stream.
Bytes Compress(const Bytes& timg, const Warm& w);
// Decode n bytes.  If mark > 0, *consumed_at_mark receives the number of
// stream bytes the decoder had consumed when byte mark-1 was complete (K).
// image_len (0 = n) selects the table sizes (cm::CfgFor); it must be the
// length the stream was compressed with (the header's image_len).
bool Decompress(const uint8_t* stream, size_t slen, uint32_t n, const Warm& w, Bytes* out,
                uint32_t mark = 0, uint32_t* consumed_at_mark = nullptr, uint32_t image_len = 0);
// Experiments only (pack size --cfg): force table sizes; sh <= 0 clears.
void SetCfgOverride(int sh, int mmb, int smb, int m8b);
// Experiments only: force a model profile (context slots, mixer mask,
// per-context input mask, jump input); empty ctx clears.
bool SetProfileOverride(const std::vector<int>& ctx, int mix, int in, int jt);

// -------------------------------------------------------------- boot coder
Bytes BootCompress(const Bytes& data, const boot::Models& m);
bool BootDecompress(const uint8_t* src, size_t slen, size_t n, const boot::Models& m, Bytes* out);
// Greedy search of the 9-model list on `data` (SPEC: "has to be searched
// again whenever stage 2 changes").  Deterministic.  `log` may be null.
boot::Models BootSearch(const Bytes& data, int passes, std::string* log);

// -------------------------------------------------------------- stub
// Link the freestanding stage-2 object (ELF64 x86-64 relocatable, one
// translation unit) at kS2Base: our own small linker (no lld on the dev
// machine).  The entry symbol `s2_entry` is placed at offset 16.
bool LinkStage2(const Bytes& obj, Stage2* out, std::string* err);
// Stage-1 code template from the assembled stub1.S object: position-
// independent code bytes and the offsets of the two patched immediates.
struct Stage1Code {
  Bytes code;
  uint32_t patch_maplen = 0;   // imm32: mem_len + 8 MiB
  uint32_t patch_s2end = 0;    // imm32: kS2Base + flat length
};
bool LoadStage1(const Bytes& obj, Stage1Code* out, std::string* err);
// Build the stage-1 file (header fields zero).  With code empty and stage 2
// null this yields the bare container prefix.
// The stage-2 descriptor's profile word is set from s2->profile.
bool BuildStage1(const Stage1Code* code, const Stage2* s2, const boot::Models& m, Bytes* out,
                 std::string* err);
// Read stage 2 back out of a package's stage 1 (empty for a bare package).
bool ExtractStage2(const Bytes& pkg, Stage2* out, bool* bare, std::string* err);

// ------------------------------------------------------------ container
bool ParseHeader(const Bytes& pkg, Header* h, std::string* err);
struct PackInfo {
  uint32_t nf = 0, nd = 0, k = 0, stream_len = 0, stage1_len = 0;
};
// image: the stripped program image.  stage1: from BuildStage1 (its stage 2
// is extracted again for the warm-up, so the package is self-consistent).
// min_split: see FindSplit; 0 disables the cut (Nd = Nf).
bool Pack(const Bytes& stage1, const Bytes& image, Bytes* pkg, PackInfo* info, std::string* err,
          uint32_t min_split = 32768);
// A whole package packed without a split (--nosplit): the same package with
// the split Nd of its image and K (header fields 4 and 5), i.e. what Pack
// with min_split writes; false if the image has no split (FindSplit).
bool Resplit(const Bytes& pkg, Bytes* out, PackInfo* info, std::string* err, uint32_t min_split = 32768);
// The decompressor-only form: comp_len := K, decode_len := Nd, truncated.
bool Cut(const Bytes& pkg, Bytes* cut, std::string* err);
// Reference unpacker: decode decode_len bytes, inverse transform, zero fill.
bool Unpack(const Bytes& pkg, Bytes* image, std::string* err);

// ------------------------------------------------------------ symorder
// Function ordering (SPEC "symorder.py"): greedy chain of chunks by shared
// distinct 4-grams, hot chunks first.  Returns the chunk order.
std::vector<int> GreedyOrder(const std::vector<Bytes>& chunks, const std::vector<bool>& hot);
// From the address-transformed stripped image and the lld map of the same
// link, the symbol ordering file (one symbol per line) for the second link.
bool SymOrderFromLldMap(const Bytes& timg, const std::string& map, std::string* out, std::string* err);

// ------------------------------------------------------------ GNU ld
// (gnuld.cpp; the test host has gcc + GNU ld 2.42 and no lld.)
struct MapSec {
  std::string outsec, name;  // output section, input section name
  uint64_t va, size;
  std::string file, first_sym;
};
bool ParseGnuMap(const std::string& map, std::vector<MapSec>* out, std::string* err);
// Greedy order of the uniquely named .text.* input sections.
bool SectionOrderFromGnuMap(const Bytes& timg, const std::string& map, std::vector<std::string>* order,
                            std::string* err);
// From the default script (`ld --verbose` output or the bare script): the
// order as input-section patterns heading .text, and with `split` the
// .encoder_only output section (input sections .encx.text*, .encx.rodata*)
// behind .bss.
bool MakeLdScript(const std::string& def, const std::vector<std::string>& order, bool split,
                  std::string* out, std::string* err);
// Encoder split (encx.cpp): the input sections of the program's single
// relocatable object (the LTRANS object) that only the entry functions
// reach: code and read-only data to rename .encx.<name> (sorted), and the
// entries' own sections among them (for the guard's --allow-to).
// `keep`: compressor-only functions left in place, with all that only they reach.
bool EncoderSections(const Bytes& obj, const std::vector<std::string>& entries, const std::vector<std::string>& keep,
                     std::vector<std::string>* moved, std::vector<std::string>* entry_secs, std::string* report,
                     std::string* err);
// Cut guard: false with *err empty = violations (listed in *report).
bool CutGuard(const Bytes& img, const std::string& map, const std::vector<std::string>& allow_from,
              const std::vector<std::string>& allow_to, std::string* report, std::string* err);

// ------------------------------------------------------------ test help
// Wrap an x86-64 Mach-O executable into a synthetic ELF64 image with the
// same virtual layout (used as test material on macOS, where no x86-64
// Linux linker exists).  The last `tail_frac` (0..1) of __text becomes a
// separate executable segment at the end of the file (a stand-in for the
// encoder-only block).  __LINKEDIT is dropped (like stripping).
bool MachoToElf(const Bytes& macho, double tail_frac, Bytes* elf, std::string* err);

bool ReadFile(const std::string& path, Bytes* out);
bool WriteFile(const std::string& path, const Bytes& data, bool exec = false);

}  // namespace packer
