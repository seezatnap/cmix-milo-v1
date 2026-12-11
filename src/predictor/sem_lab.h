// sem_lab.h - SEMCACHE laboratory (diagnostics only; REFORGE_SEMLAB=1).
//
// The two end stages are the last thing before the coder and feed nothing
// upstream, so alternative end stages can be run side by side in the same
// run, each followed by its own copy of the top-1 stage, and their exact
// code lengths compared ("counterfactuals").  The coded value is never
// touched: the lab only observes.  Report on stderr at destruction:
// cumulative code length per variant at power-of-two byte checkpoints, and
// per byte class of the transformer's confidence p1 (tf row / cache / final
// costs).  Owner: src/semcache (SEMCACHE investigation); remove freely.
#ifndef NEIF_PREDICTOR_SEM_LAB_H
#define NEIF_PREDICTOR_SEM_LAB_H

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "end_stage.h"

namespace neif {
namespace pred {

class SemLab {
 public:
  static SemLab* FromEnv();  // null unless REFORGE_SEMLAB is set
  SemLab();
  ~SemLab();
  void ByteStart(uint8_t prev, const SemByteInfo* info, int match_byte, int match_len,
                 int fw_top, int ppmd_top, int tf_top, const RowStat& ppmd, const RowStat& fw,
                 const float* tf_row, bool tf_live, int zone);
  // p_in: probability entering the SEMCACHE end stage; p_out: what the
  // predictor actually returned (after both stages).
  void Correct(uint32_t p_in, uint32_t p_out, const EndBitInputs& b);
  void Learn(int bit);

  struct Variant;

 private:
  void CloseByte(int actual);
  void Checkpoint();
  std::vector<std::unique_ptr<Variant>> v_;
  // REFORGE_SEMTRACE=<file>: binary trace of every end-stage input (byte
  // records 'B', bit records 'b'; layout in sem_lab.cpp) for offline replay.
  FILE* tr_ = nullptr;
  uint64_t bytes_ = 0;
  uint64_t next_cp_ = 1024;
  bool started_ = false;
  // current byte
  int bin_ = -1;            // p1 class, -1 gated / no live row
  bool has_nb_ = false;
  float tfp_[256];
  float cachep_[256];
  double cost_in_byte_ = 0.0, cost_out_byte_ = 0.0;
  uint32_t p_in_ = 0, p_out_ = 0;
  EndBitInputs bin_in_;
  bool pending_ = false;
  // per bin accumulators: bytes, with neighbours, tf cost, cache cost,
  // cost of in, cost of out, per-variant cost (on bytes with neighbours too)
  struct Bin {
    double bytes = 0, nb = 0, tf = 0, tf_nb = 0, cache_nb = 0, mix10_nb = 0, mix25_nb = 0,
           in = 0, in_nb = 0, out = 0, out_nb = 0, top_hit_nb = 0, tf_hit_nb = 0;
    std::vector<double> var, var_nb;
  };
  std::vector<Bin> bins_;
  int cache_top_ = -1, tf_top_ = -1;
  struct Cp {
    uint64_t bytes;
    double in, out;
    std::vector<double> var;
  };
  std::vector<Cp> cps_;
  double tot_in_ = 0, tot_out_ = 0;
};

}  // namespace pred
}  // namespace neif

#endif
