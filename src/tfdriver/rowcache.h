// rowcache.h -- benchmark tooling: an on-disk cache of transformer rows (private; only with
// -DTFDRIVER_ROWCACHE, never in the shipping binary).
//
// ================================ USAGE (hill-climb harness) ================================
// Build once:   sh src/tfdriver/tools/build_tools.sh        -> build-tfd/reforge, build-tfd/tfcache_fill
//   (build-tfd/reforge without the variables below is the normal compressor, same output.)
// For a fixed mini-corpus IN (inputs below ~4 MB need REFORGE_E_MIN=0 for the -e pipeline):
//   1. rm -f IN.spool; REFORGE_TF_SPOOL=IN.spool build-tfd/reforge -e DICT IN /dev/null
//        records every document's engine inputs; runs at the speed of the models without the
//        transformer.  The spool is opened for APPEND: always delete it first.
//   2. build-tfd/tfcache_fill -w WEIGHTS -s IN.spool -c CACHE -j N     (N worker processes)
//   3. REFORGE_TF_CACHE=CACHE build-tfd/reforge -e DICT IN OUT
//        first run: rows from the cache, fast weights computed and stored (tier B);
//        later runs: rows and fast weights from the cache (about the speed of step 1).
//   4. optional: build-tfd/tfcache_fill -c CACHE -compact      halves the cache (lean rows);
//        a lean cache serves only runs with unchanged engine inputs and BITLSTM off, and STOPS
//        the run (exit 3, message) otherwise -- rebuild a full cache then.
// The archive is byte-identical to a run without the cache (acceptance-tested); every
// mismatch the cache can detect stops the run with "rowcache:" on stderr and exit code 3.
// Other variables: REFORGE_TF_CACHE_VERIFY=1 (run the engine on every row and compare with the
// cache: a self-check, full engine cost); REFORGE_TF_CACHE_FW=0 (ignore tier B).
// Runs may share a cache directory concurrently (readers mmap; every writer makes new files).
// Statistics on stderr at the end of a run: rows hit / missed, fast-weight rows cached /
// computed, replays.  Delete the directory to drop the cache; nothing else refers to it.
//
// What still hits after a change (the key is everything the engine saw):
//   100%  anything that does not feed the engine: mixers, SSE, APM, end stages, BITLSTM,
//         SEMCACHE, fxcm, the context models' prediction columns (not their match channel),
//         the coder, the predictor; also the driver's slot handling after the engine.
//   part  driver feature / prompt changes (page rows, XML view, synonyms, headings, link
//         context, computed values ...): every document hits up to its first changed row;
//         the fast-weight rows after the first change are recomputed (one replay).
//   0%    PPMd (any change of its distribution), the match models (match channel), the prior
//         schedule / power, the token stream (dictionary, WRT, page form, article order),
//         the weights, the engine.  (A changed fast-weight head in src/tf is detected by the
//         start-up self-test, which then refuses to run.)
// Disk per read row (~1 read row per stream byte): tier A 2,348 B full / 1,192 B lean,
// tier B ~260 B; 1 MB of enwik9 in page form = 1.07M read rows = 2.5 GB full, 1.3 GB lean.
// ===========================================================================================
//
// Why it is exact.  Within a document (between two begin_article calls) every engine output of
// a row -- the probability row, the final read, the SEMCACHE key, the fast-weight feature
// selection -- is a function of the rows fed since the document start (token, read flag, prior,
// side channels) and the weights; only the fast-weight head carries state across documents.
// Tier A caches those outputs under the 64-bit chain hash of everything fed in the document up
// to and including the row (salted with a hash of the weights and the format).  The fast-weight
// row depends on the whole run: tier B caches it under a global chain over every fast-weight
// event of the run (read rows by their tier-A key, unread rows, document starts, update
// targets).  On a tier-B miss after tier-B hits the head's state is rebuilt by replaying the
// events since the last state checkpoint (tier B holds one every 131,072 read rows) through
// FwHead, the engine's arithmetic (same SIMD wrappers; verified against the engine on every
// row while the engine runs every row, and by a start-up self-test).
//
// Tier A row (full: 416 + 8*D + 388 B = 2,340 B for D = 192; lean: the first 416 + 4*D):
//   probs   208 x fp16      the engine's softmax row (the driver only ever uses its fp16 form)
//   key     D x float32     the last layer's MLP read (LastKey, the SEMCACHE key source)
//   fin     D x float32     the final read (fast-weight head input; LastHidden = rmsnorm(fin))
//   nsel    4 x uint8       the fast-weight feature selection of the 4 last blocks ...
//   sel     4 x 32 x uint16 ... (indices)
//   code    4 x 32 x uint8  ... and their MLP codes
// SEMCACHE needs the float key itself: it centres the key by a running mean of earlier float
// keys before reducing it to 128 values, so the reduced key is not a function of the row alone.
// The float vectors carry 23 random mantissa bits each (measured byte entropies 7.9 / 7.9 / 7.9
// / 2.7 bits, LSB first; only ~5% of the fp16 probabilities are 0): gzip -6 saves 11%, xz -1
// 14%, so the rows are stored raw, which keeps the hit path a pointer lookup.
// Tier B fast-weight row: the driver floors it at 1e-6 after an fp16 round trip, so only the
// entries at or above the floor are stored (map of 26 bytes, count, fp16 values: ~250 B).
//
// Files in the cache directory (all records start: u32 magic, u32 count, 8 bytes, u64 salt):
//   seg-*.dat  tier A:  'TFR2', nread, D | row bytes, salt, u64 hash[nread], rows[nread]
//   fw-*.dat   tier B:  'TFW2', n, 0, salt, u64 bytes, n x {u64 G, map[26], count, fp16[count]}
//                       'TFK2', state bytes, 0, salt, u64 G, fast-weight state
// Spool (input of the fill tool): u32 'TFS1', u32 nrows, then per row u16 token, u8 read,
// u8 match_class, u16 prev1, u16 prev2, u16 match_byte, u16 prior[208].
#pragma once
#ifdef TFDRIVER_ROWCACHE
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

#include "tf/tf.h"

namespace tfdriver {
namespace rowcache {

constexpr uint32_t kRecMagic = 0x32524654u;    // "TFR2": a tier-A document record
constexpr uint32_t kFwMagic = 0x32574654u;     // "TFW2": a tier-B record of fast-weight rows
constexpr uint32_t kCkptMagic = 0x324b4654u;   // "TFK2": a tier-B fast-weight state checkpoint
constexpr uint32_t kSpoolMagic = 0x31534654u;  // "TFS1"

// One fed row as the engine saw it.
struct RowIn {
  uint16_t token;
  uint8_t read, match_class;
  uint16_t prev1, prev2, match_byte;
  uint16_t prior[tf::kVocab];  // fp16 bits (the driver only feeds fp16-representable priors)
};

// Salt: a hash of the weights (every tensor's name and data) and the format.
uint64_t Salt(const tf::Container& c);
// Chain step: the hash after feeding row r in a document whose hash was h (h = salt at start).
uint64_t Chain(uint64_t h, const RowIn& r);
void MakeRowIn(int token, const float* prior, const tf::SideChannel& sc, bool read, RowIn* r);

// Row layout in a tier-A record.  Full rows: probs, key, fin, nsel, sel, code; lean rows
// (tfcache_fill -compact): probs and key only.
struct Layout {
  int D = 192;
#if SEMCACHE_CATKEY
  size_t probs = 0, key = 0, layer = 0, fin = 0, nsel = 0, sel = 0, code = 0, bytes = 0, lean_bytes = 0;
#else
  size_t probs = 0, key = 0, fin = 0, nsel = 0, sel = 0, code = 0, bytes = 0, lean_bytes = 0;
#endif
  explicit Layout(int d);
};

// Computes the stored outputs of a read row from the engine (with its trace attached).
void CaptureRow(const tf::Engine& e, const tf::Trace& t, const float* probs, const Layout& L,
                int fwl0, int M, uint8_t* out);

// A segment file being written (created at its first record).
class SegmentWriter {
 public:
  bool Open(const std::string& dir, const char* prefix = "seg");
  // One tier-A document record: nread hashes and rows.
  void Write(uint64_t salt, int D, size_t row_bytes, const std::vector<uint64_t>& hashes,
             const std::vector<uint8_t>& rows);
  void WriteRaw(const void* p, size_t n);  // any record (tier B)
  void Close();
  ~SegmentWriter() { Close(); }
  uint64_t bytes() const { return bytes_; }

 private:
  void Create();
  std::FILE* f_ = nullptr;
  std::string dir_, prefix_;
  uint64_t bytes_ = 0;
};

// The exact fast-weight head (tf::Engine's head() fast-weight part and fw_update()).
class FwHead {
 public:
  bool Init(const tf::Container& c);
  // A read row: x2 = fin + corr, the second head -> probs(), as the engine does.
  void Read(const float* fin, const float* prior, const uint8_t* nsel, const uint16_t* sel,
            const uint8_t* code);
  void Unread() { have_read_ = false; }  // an unread row or a document start
  void Update(int y);
  const float* probs() const { return fwp_.data(); }
  int fwl0() const { return fwl0_; }
  int M() const { return M_; }
  int D() const { return D_; }
  // The state that persists across documents (at a document start nothing else matters).
  size_t StateBytes() const;
  void SaveState(uint8_t* out) const;
  void LoadState(const uint8_t* in);

 private:
  void RunHead(const float* xn, const float* lpc, float* cap, float* p);
  int D_ = 192, M_ = 1024, fwl0_ = 12;
  // unembedding (dense 4-bit kernel layout), folds, activation scale; float copy; mixing head
  std::vector<uint8_t> unemb_w_;
  int unemb_rows_ = 0, unemb_cols_ = 0;
  std::vector<float> unemb_fold_, unemb_f_, lmh_;
  float unemb_act_ = 1.0f;
  float act_down_[4] = {1, 1, 1, 1};
  // state
  std::vector<float> fw_, mom_;
  float mrms_[4] = {0, 0, 0, 0};
  int64_t fw_count_ = 0;
  double fw_scale_ = 1.0;  // = the engine's fw_scale (leak, w049)
  bool have_read_ = false;
  int nsel_[4] = {0, 0, 0, 0};
  uint16_t sel_[4][32];
  float selh_[4][32];
  std::vector<float> cap2_, fwp_, xn2_;
  float invr2_ = 0.0f;
};

// The driver-side cache: replaces Engine::step / begin_article / fw_update / the exported
// vectors.  Modes: cache (look up, compute misses, store new documents), spool (no engine at
// all: record every document's rows for the fill tool), verify (always compute and compare).
class Cache {
 public:
  // From the environment (see the usage note at the top).  Null if neither is set.
  static Cache* FromEnv(tf::Engine* eng, const tf::Container& c);
  ~Cache();
  void BeginDoc();
  void Step(int token, const float* prior, const tf::SideChannel& sc, float* probs, bool read);
  void FwUpdate(int y);
  const float* hidden() const { return hidden_.data(); }
  const float* key() const { return key_.data(); }
#if SEMCACHE_CATKEY
  const float* layer_key() const { return layer_key_.data(); }
#endif
  const float* fw_probs() const { return fw_out_; }

 private:
  Cache() = default;
  bool LoadIndex(const std::string& dir);
  void FinishDoc();
  void CatchUp();  // bring the engine to the end of the current document's logged rows
  // tier B
  struct Ev {
    const uint8_t* row;  // read: the full tier-A row (fin, selection); null: update / unread
    int y;               // update: the target; -1 unread / document start; -2 read
    uint32_t prior;      // read: index into ring_prior_
  };
  void Resync();               // bring fw_ to the current event (replay the ring)
  void Event(const Ev& e, const uint16_t* prior16);
  void MaybeCheckpoint();

  tf::Engine* eng_ = nullptr;
  int mode_ = 0;  // 1 cache, 2 spool
  bool verify_ = false, use_fw_cache_ = true;
  uint64_t salt_ = 0;
  Layout L_{192};
  FwHead fw_;
  int D_ = 192;
  // tier A index: chain hash -> row data | 1 for a lean row (mmapped segments)
  std::unordered_map<uint64_t, uintptr_t> index_;
  // tier B index: global chain -> sparse fast-weight row / checkpoint state
  std::unordered_map<uint64_t, const uint8_t*> fw_index_, ckpt_index_;
  std::vector<std::pair<void*, size_t>> maps_;
  SegmentWriter writer_, fw_writer_;
  std::FILE* spool_ = nullptr;
  std::string dir_;
  // the running document
  uint64_t chain_ = 0;
  std::vector<RowIn> log_;
  int64_t eng_rows_ = -1;  // rows of this document the engine has consumed (-1: not begun)
  bool any_miss_ = false;
  std::vector<uint64_t> hashes_;
  std::vector<uint8_t> rows_;
  bool lockstep_ = true;   // the engine's own fast weights still equal ours (no hit yet)
  tf::Trace trace_;
#if SEMCACHE_CATKEY
  std::vector<float> hidden_, key_, layer_key_;
#else
  std::vector<float> hidden_, key_;
#endif
  std::vector<uint8_t> tmp_;
  // tier B: the global chain over every fast-weight event; fw_ is "in sync" when it has
  // applied every event so far, else it is frozen at the ring's start
  uint64_t gchain_ = 0;
  bool fw_sync_ = true;
  const uint8_t* fw_base_ = nullptr;  // checkpoint the ring starts from (null: fw_ as frozen)
  std::vector<Ev> ring_;
  std::vector<uint16_t> ring_prior_;
  uint64_t reads_since_ckpt_ = 0;
  std::vector<uint8_t> fwbuf_;  // tier-B rows of the running document (written at its end)
  uint32_t fwbuf_n_ = 0;
  float fw_dec_[tf::kVocab];
  const float* fw_out_ = nullptr;
  // statistics (stderr at exit)
  double t_step_ = 0, t_fw_ = 0;
  uint64_t hits_ = 0, misses_ = 0, unread_ = 0, catchup_rows_ = 0, docs_ = 0, stored_docs_ = 0;
  uint64_t fw_hits_ = 0, fw_misses_ = 0, resyncs_ = 0, replayed_ = 0, ckpts_written_ = 0;
};

}  // namespace rowcache
}  // namespace tfdriver
#endif  // TFDRIVER_ROWCACHE
