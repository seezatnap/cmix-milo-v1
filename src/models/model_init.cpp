// model_init.cpp — set-up of the layer of SPEC chapter 7 (construction, tables, column
// metadata). Cold: built with -Os (src/models/module.mk).
#include "layer.h"

namespace models {
namespace detail {

// Nonstationary state machine of SPEC 7, verbatim (512 B; no generator is smaller).
const uint8_t kNsNext[256][2] = {
    {2,12}, {144,5}, {7,5}, {25,14}, {54,5}, {16,29}, {26,140}, {169,5},  // 0
    {16,24}, {84,4}, {16,37}, {10,98}, {10,212}, {45,37}, {201,0}, {28,202},  // 8
    {32,23}, {183,136}, {6,217}, {188,38}, {8,37}, {21,69}, {8,61}, {56,13},  // 16
    {22,37}, {27,66}, {85,140}, {35,41}, {107,199}, {8,91}, {102,217}, {100,17},  // 24
    {104,23}, {94,5}, {96,47}, {43,176}, {46,48}, {22,39}, {107,51}, {24,51},  // 32
    {251,248}, {25,1}, {54,34}, {53,148}, {70,58}, {86,23}, {22,61}, {70,23},  // 40
    {36,63}, {61,63}, {7,5}, {62,65}, {90,216}, {67,105}, {68,34}, {150,5},  // 48
    {96,73}, {70,47}, {72,74}, {73,75}, {46,63}, {74,49}, {20,89}, {36,79},  // 56
    {20,138}, {62,81}, {170,14}, {82,69}, {84,34}, {21,233}, {96,72}, {10,212},  // 64
    {44,59}, {44,59}, {58,76}, {58,76}, {75,61}, {60,49}, {22,39}, {77,89},  // 72
    {19,65}, {62,91}, {90,217}, {150,185}, {94,34}, {92,127}, {96,23}, {167,207},  // 80
    {146,147}, {77,99}, {93,102}, {11,101}, {97,105}, {103,249}, {104,34}, {19,65},  // 88
    {106,57}, {122,123}, {22,39}, {48,109}, {0,203}, {11,111}, {3,83}, {108,112},  // 96
    {114,34}, {25,245}, {116,34}, {19,39}, {113,230}, {48,119}, {166,188}, {62,121},  // 104
    {140,96}, {117,27}, {124,4}, {194,231}, {42,34}, {141,127}, {164,179}, {63,129},  // 112
    {235,204}, {107,131}, {125,127}, {110,217}, {134,4}, {132,133}, {18,245}, {201,14},  // 120
    {62,175}, {48,139}, {128,183}, {11,151}, {137,30}, {35,204}, {135,4}, {144,4},  // 128
    {175,149}, {142,217}, {62,183}, {48,51}, {201,1}, {189,171}, {145,133}, {95,178},  // 136
    {150,33}, {152,153}, {95,195}, {167,179}, {35,66}, {64,172}, {154,9}, {107,155},  // 144
    {156,157}, {27,239}, {158,9}, {38,159}, {160,161}, {67,194}, {162,33}, {80,143},  // 152
    {163,185}, {201,249}, {166,9}, {165,52}, {0,231}, {168,140}, {110,188}, {100,207},  // 160
    {173,176}, {177,33}, {174,188}, {21,0}, {151,192}, {181,69}, {27,154}, {252,138},  // 168
    {66,33}, {189,9}, {228,143}, {31,40}, {190,90}, {184,185}, {188,121}, {63,187},  // 176
    {186,148}, {141,52}, {193,83}, {128,191}, {114,182}, {205,220}, {197,52}, {128,195},  // 184
    {146,212}, {196,52}, {100,215}, {130,199}, {198,133}, {236,239}, {206,233}, {252,203},  // 192
    {100,203}, {3,66}, {146,254}, {91,207}, {185,194}, {229,1}, {209,230}, {95,211},  // 200
    {100,17}, {214,216}, {100,17}, {130,215}, {64,225}, {201,204}, {218,239}, {146,219},  // 208
    {166,230}, {249,1}, {222,204}, {200,223}, {134,1}, {167,215}, {226,174}, {131,227},  // 216
    {221,247}, {64,237}, {232,69}, {87,231}, {19,65}, {238,220}, {35,12}, {200,17},  // 224
    {180,173}, {67,217}, {28,101}, {197,213}, {240,241}, {252,253}, {242,220}, {108,164},  // 232
    {243,244}, {201,164}, {246,41}, {120,213}, {201,52}, {154,1}, {126,55}, {115,118},  // 240
    {115,118}, {25,216}, {38,195}, {167,215}, {20,138}, {64,15}, {28,88}, {14,17},  // 248
};

// Byte class tables of SPEC 7, packed: wrt_2b | wrt_3b << 2 for bytes 0x00..0x5F, wrt_4b
// as nibbles for 0x00..0x7F; the remaining ranges and wrt_5b follow simple rules.
// (1,024 B of tables -> 160 B; unpacking takes well under a microsecond.)
namespace {
const uint8_t kCls23[96] = {
    0x02, 0x03, 0x09, 0x03, 0x17, 0x18, 0x01, 0x1A, 0x03, 0x0B, 0x00, 0x10, 0x0D, 0x03, 0x03, 0x03,
    0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x00, 0x03, 0x03, 0x03, 0x03,
    0x0B, 0x12, 0x04, 0x12, 0x11, 0x1F, 0x12, 0x1D, 0x0F, 0x1F, 0x0B, 0x0B, 0x0E, 0x17, 0x0C, 0x06,
    0x05, 0x05, 0x05, 0x05, 0x05, 0x05, 0x05, 0x05, 0x05, 0x05, 0x03, 0x16, 0x0E, 0x0F, 0x16, 0x16,
    0x02, 0x16, 0x14, 0x1C, 0x16, 0x03, 0x05, 0x16, 0x11, 0x16, 0x02, 0x02, 0x1A, 0x02, 0x1C, 0x04,
    0x0E, 0x0E, 0x1E, 0x12, 0x16, 0x16, 0x1E, 0x02, 0x0B, 0x08, 0x16, 0x13, 0x12, 0x1C, 0x12, 0x1B,
};
const uint8_t kCls4[64] = {
    0x06, 0xFC, 0xFC, 0xEE, 0x35, 0x0E, 0xDF, 0xD8, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x5D, 0xBF, 0xCA, 0xC6, 0xB0, 0x1E, 0xA1, 0x89, 0x77, 0x77, 0x77, 0x77, 0x77, 0xB9, 0x16, 0x40,
    0xA9, 0x4A, 0x15, 0x24, 0x8B, 0x14, 0xA0, 0x5A, 0x74, 0x4F, 0xD5, 0x10, 0xC4, 0x10, 0x33, 0xB3,
    0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x32, 0x08, 0x7B,
};
}  // namespace

void buildClassTable(uint16_t cls[256]) {
  for (int c = 0; c < 256; c++) {
    uint32_t w2, w3, w4, w5;
    if (c < 0x60) {
      w2 = kCls23[c] & 3;
      w3 = kCls23[c] >> 2;
    } else {
      w2 = c < 0xD0 ? 1 : 0;
      w3 = c < 0x80 ? 5 : c < 0xD0 ? 6 : 7;
    }
    w4 = c < 0x80 ? (kCls4[c >> 1] >> ((c & 1) * 4)) & 15 : 2;
    w5 = c == 0 ? 10 : c < 32 ? 9 : c < 64 ? 8 : c < 97 ? 7 : c < 128 ? 6 : c < 137 ? 5 : c == 137 ? 4
       : c < 140 ? 3 : c < 142 ? 2 : c < 255 ? 1 : 0;
    cls[c] = uint16_t(w2 | w3 << 2 | w4 << 5 | w5 << 9);
  }
}

void BracketByteModel::init(const uint8_t* v) {
  for (int o = 0; o < 6; o++)
    for (int d = 0; d < kDistLimit; d++) {
      closings[o][d] = 1;
      opportunities[o][d] = 256;
    }
  vcount[0] = 0;
  for (int i = 0; i < 256; i++) {
    vocab[i] = v[i] ? 1 : 0;
    vcount[i + 1] = uint16_t(vcount[i] + vocab[i]);
  }
  depth = 0;
  special = -1;
  ps = 0;
  q = 1;
}


GrammarMatch::GrammarMatch() {
  for (int i = 0; i < 256; i++) {
    conf[i] = 0.5f;
    cnt[i] = 0;
  }
  for (int i = 0; i < 202; i++) rate[i] = 1.0f / (float(i) + 0.5f);
}


}  // namespace detail

const int kLayer0Column[kNumColumns] = {0,   532, 533, 534, 535, 536, 537, 538, 539, 540,
                                        541, 542, 543, 544, 545, 546, 547, 548, 549, 550,
                                        551, 552, 553, 554, 555, 556, 557, 560};
const char* const kColumnName[kNumColumns] = {
    "bracket",     "direct",       "match w0",     "match w1",     "match w13",
    "match w123",  "match w72",    "match o0",     "match o1",     "match o7",
    "match o11",   "match o13",    "grammar",      "ind bracket",  "ind w0",
    "ind w01",     "ind w1",       "ind w12",      "ind w13",      "ind w23",
    "ind w34",     "ind w124",     "ind w234",     "ind w2",       "ind ind1",
    "ind ind5",    "runmap w1",    "word-label"};

Config::Config() {
  for (int i = 0; i < 256; i++) vocab[i] = 1;
}

void frozenAlphabet(uint8_t v[256]) {
  for (int i = 0; i < 256; i++) {
    v[i] = (i >= 1 && i <= 7) || (i >= 9 && i <= 12) || (i >= 32 && i <= 57) || i == 64 ||
           (i >= 74 && i <= 83) || i == 88 || (i >= 91 && i <= 95) || (i >= 97 && i <= 122) ||
           i >= 128;
  }
}

ModelLayer::Impl::Impl(const Config& c) : cfg(c), flags(c.flags) {
  hsize = 1ull << cfg.history_bits;
  hmask = hsize - 1;
  hist = static_cast<uint8_t*>(bigAlloc(hsize));
  mem += hsize;
  ind1tab = static_cast<uint8_t*>(bigAlloc(1u << 24));
  mem += 1u << 24;
  bracket.init(cfg.vocab);
  buildClassTable(cls);
  // direct model: 5 bracket classes x 256 distances = 1280 rows of 272 cells in nibble
  // layout (cells 1..15 first nibble, then 16 groups of 16 for the second nibble), so a
  // byte touches two 64-byte lines of probabilities, both prefetched.
  const size_t dcells = kDirCells;
  dirP = static_cast<float*>(bigAlloc(dcells * sizeof(float)));
  dirN = static_cast<uint8_t*>(bigAlloc(dcells));
  mem += dcells * 5;
  for (size_t i = 0; i < dcells; i++) dirP[i] = 0.5f;
  // Limit 30, rate 1/(n + delta) with n incremented first. Spec: delta 0, which makes a cell
  // jump to probability exactly 0 or 1 after its first observation (an input at the stretch
  // bound). Decision: delta 0.5 (Krichevsky-Trofimov-like). Measured on 8 MB of the pseudo
  // stream: column cross-entropy 0.689 -> 0.669 bits/bit, mixed result -0.04%.
  dirRate[0] = 1.0f;
  for (int n = 1; n < 32; n++) dirRate[n] = 1.0f / (float(n) + 0.5f);
  // match models
  const int mbits = cfg.match_bits;
  const uint64_t msize = 1ull << mbits;
  mtabBytes = (8 * msize + 1 + 256) * sizeof(uint64_t);
  mtab = static_cast<uint64_t*>(bigAlloc(mtabBytes));
  mem += mtabBytes;
  {
    uint64_t* t = mtab;
    const uint64_t* wctx[5] = {&sp[0], &sp[2], &sp[4], &sp[10], &sp[11]};
    for (int m = 0; m < kNumMatch; m++) {
      MatchModel& M = mm[m];
      M.salt = mix64(0x6D61746368ull + uint64_t(m) * 0x9E3779B97F4A7C15ull);
      if (m < 5) {
        M.ctx = wctx[m];
      } else {
        M.ctx = &ch[m - 5];
      }
      if (m == 5) {  // order 0: one entry
        M.table = t;
        M.imask = 0;
        t += 1;
      } else if (m == 6) {  // order 1: 256 entries, direct
        M.table = t;
        M.imask = 255;
        t += 256;
      } else {
        M.table = t;
        M.shift = 64 - mbits;
        t += msize;
      }
      for (int i = 0; i < 256; i++) {
        M.conf[i] = 0.5f + (float(i) + 0.5f) / 512.0f;
        M.cnt[i] = 0;
      }
    }
  }
  for (int i = 0; i < kMatchLimit + 2; i++) mrate[i] = 1.0f / (float(i) + 0.5f);
  // indirect models
  itabBytes = size_t(1) << cfg.indirect_bits;
  itab = static_cast<uint8_t*>(bigAlloc(itabBytes + 64));
  mem += itabBytes;
  ibits = cfg.indirect_bits - 6;
  {
    const uint64_t* ictx[kNumIndirect];
    ictx[0] = &bctx.value;
    for (int i = 0; i < 10; i++) ictx[1 + i] = &sp[i];
    ictx[11] = &ind1v;
    ictx[12] = &ind5v;
    ictx[13] = &sp[2];
    uint64_t lcg = 923;  // spec layout only: per-model row offsets (own generator, not rand())
    for (int i = 0; i < kNumIndirect; i++) {
      IndirectModel& I = im[i];
      I.ctx = ictx[i];
      I.salt = mix64(0x696E646972ull + uint64_t(i) * 0xD1B54A32D192ED03ull);
      I.runmap = i == 13;
      I.rate = i == 0 ? 1.0f / 300.0f : i <= 10 ? 1.0f / 200.0f : i <= 12 ? 1.0f / 400.0f : 1.0f / 200.0f;
      for (int s = 0; s < 8 * 256; s++) I.prob[s] = I.runmap ? runMapInit(s & 255) : 0.5f;
      lcg = lcg * 6364136223846793005ull + 1442695040888963407ull;
      I.offset = (lcg >> 33) % (itabBytes - 257);
      I.bucket = I.slot = itab;
    }
  }
  pending = true;
  mem += sizeof(WordLabel) + size_t(WordLabel::kRanks + WordLabel::kNodes) * WordLabel::D * 4 +
         WordLabel::kNodes * 4;
  // initial byte-level state: as if before the first byte
  for (int m = 0; m < kNumMatch; m++) {
    MatchModel& M = mm[m];
    M.slot = M.shift ? (mix64(*M.ctx ^ M.salt) >> M.shift) : (*M.ctx & M.imask);
    M.chk = M.shift ? uint32_t(mix64(*M.ctx ^ M.salt) >> 8) & 0xFFFFFF : 0;
    M.active = (flags & kSpecMatch) != 0;
  }
  for (int i = 0; i < kNumIndirect; i++) {
    IndirectModel& I = im[i];
    I.h = mix64(*I.ctx ^ I.salt);
    I.bucket = itab + ((I.h >> (64 - ibits)) << 6);
  }
  dirRowP = dirP;
  dirRowN = dirN;
  gm.bitpos = 7;
  selectorsPerBit();
}

ModelLayer::Impl::~Impl() {
  bigFree(hist, hsize);
  bigFree(ind1tab, 1u << 24);
  const size_t dcells = kDirCells;
  bigFree(dirP, dcells * sizeof(float));
  bigFree(dirN, dcells);
  bigFree(mtab, mtabBytes);
  bigFree(itab, itabBytes + 64);
}

ModelLayer::ModelLayer(const Config& cfg) : impl_(new Impl(cfg)) {}
ModelLayer::~ModelLayer() = default;
void ModelLayer::resetWordLabel() { impl_->wl.reset(); }
size_t ModelLayer::memoryBytes() const { return impl_->mem; }

}  // namespace models
