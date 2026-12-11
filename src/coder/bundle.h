// bundle.h - the two shipped files, comp9 and archive9: the program finds the
// data it needs inside its own file (SPEC ch.2 "The two shipped files",
// compression phases 1 and 5, decompression phase 1; layout decided here, the
// spec's hint and order blocks do not exist in this program).
//
//   comp9:    program | dictionary | weights           | u32 dict, u32 weights, tag 'C', 'E' or 'P'
//   archive9: program | weights | payload              | u32 weights, u32 payload, tag 'A'
//             program | weights | dictionary | payload | u32 weights, u32 dict, u32 payload, tag 'D'
//
// The trailer is the last bytes of the file: the sizes of the blocks in file
// order (u32 little endian), then one tag byte; the program part is what is
// left in front.  'E' is a comp9 whose archive9 carries the dictionary (a
// decompressor that needs the transformer's pairing dictionary as a file);
// 'C' writes an archive9 without it.  'P' is a 'C' whose dictionary block is
// packed (w055): an -x payload made by `scripts/bundle.py packdict` with the
// program's own coder.  Either the enwik9 pipeline run over a one-page
// document with that dictionary, so that the dictionary is the word list of
// its slot 1 (the file is its ToText(), one word per line: what packdict
// requires of the file), or the generic container of the file itself (any
// other file). An 'h' block instead reconstructs that word list from the
// input corpus and the bit-coded corrections and checks its fingerprint.
// comp9 decodes the block at its start in a child process (the
// parent waits for it: one core at a time) to .reforge.dic, so nothing of
// that run (rand(), statics, heap) can reach the compression: a 'P' comp9
// writes the archive9 of the 'C' comp9 with the raw dictionary, bit for bit.
// The program part of archive9 is comp9's
// program in its decompressor form (DeriveDecompressor: the cut form of a
// split build, else unchanged).  A block of size 0 is absent (no weights: the
// transformer is off).
//
// Started without arguments, a bundled program runs from its own data:
// comp9 compresses ./enwik9 into ./archive9, archive9 restores ./enwik9.  The
// blocks are copied to files in the working directory for the run
// (.reforge.dic, .reforge.c5, .reforge.payload; removed after a successful
// run) and handed to the unchanged -e / -x code through REFORGE_WEIGHTS and
// REFORGE_TF_DICT, so the bundled run codes exactly what
//   reforge -e <dictionary> enwik9 <payload>   (REFORGE_WEIGHTS=<weights>, REFORGE_TF_DICT=<dictionary>)
// codes.  Other switches in the environment apply as in the unbundled program.
// Host tool: scripts/bundle.py (builds comp9, wraps an existing payload into
// archive9, prints and extracts the parts).
#pragma once
#include <cstdint>
#include <string>

namespace coder {
namespace bundle {

constexpr char kComp = 'C', kCompArcDict = 'E', kCompPacked = 'P', kArchive = 'A', kArchiveDict = 'D';

struct Part {
  uint64_t off = 0, len = 0;
};
struct File {
  std::string path;
  char tag = 0;
  Part program, dict, weights, payload;  // len 0: absent
};

// The program's own file: the stub's path mark (packed program), else
// /proc/self/exe (Linux), else the executable path (macOS).
std::string SelfFile();
// Parse the trailer of `path`.  False if the file is no bundle (an unbundled
// program, sizes that do not fit, a program part that is not an executable).
bool Open(const std::string& path, File* f);
// Copy one part of the bundle to the file `out`.
bool Extract(const File& f, const Part& p, const char* out);
// archive9 from comp9 `comp` and the payload file: decompressor part,
// weights, the dictionary if comp's tag is 'E', the payload, the trailer.
bool WriteArchive(const File& comp, const char* payload, const char* out);

// No-argument start.  If the own file is a bundle, run it (comp9: compress
// ./enwik9 to ./archive9 through `compress`(dictionary, input, payload);
// archive9: `decompress`(payload, output) to ./enwik9), set *rc and return
// true; false for an unbundled program.  `unpack`(block, dictionary file):
// the packed dictionary block of a 'P' comp9 (see above).
using CompressFn = int (*)(const char* dict, const char* in, const char* out);
using DecompressFn = int (*)(const char* in, const char* out);
bool RunSelf(CompressFn compress, DecompressFn decompress, DecompressFn unpack, int* rc);

}  // namespace bundle
}  // namespace coder
