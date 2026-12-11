// gate.h - the transformer gate record the predictor reads once per bit.
#ifndef NEIF_PREDICTOR_GATE_H
#define NEIF_PREDICTOR_GATE_H

#include <cstdint>

namespace neif {
namespace pred {

// Written by the transformer's gate automaton once per byte, from coded bytes
// only (tf_gate::ctx).  zone: 0 = not gated, 1..5 gated (3 = metadata blocks);
// masked: the byte about to be coded is masked; pages: pages seen behind the
// stream head.
struct GateCtx {
  int zone = 0;
  bool masked = false;
  uint32_t pages = 0;
  // Census-page state updated by PageForm (w107): cen_in 0=not census, 1=record, 2=no-record;
  // cen_region 0=title, 1=gap(0x01), 2=slot(0x02), 3=tail, 4=no-record body.
  uint8_t cen_in = 0;
  uint8_t cen_kind = 8;
  uint8_t cen_state = 52;
  uint8_t cen_region = 0;
  uint8_t cen_tpos = 0;
  uint8_t cen_rpos = 0;
  uint8_t cen_prev = 0;
  uint8_t cen_prev2 = 0;
  // Extended census context (w124)
  uint8_t cen_num_pos = 0;     // 0=not in number, 1..7=pos inside number run
  uint8_t cen_num_ctx = 0;     // hash of preceding two non-digit/non-space bytes
  uint8_t cen_rec_prof = 0;    // page numeric profile + ratios from census record
  uint16_t cen_county = 0;     // unified county ID (F_KREIS or state+slot0 hash)
  uint8_t cen_match_kind = 0;  // 0=none, 1=0x02 MRU slot, 2=ring LZ, 3=numeric match
  uint8_t cen_match_len = 0;   // 0..7 match length
  uint8_t cen_match_byte = 0;  // predicted next byte from match
};

}  // namespace pred
}  // namespace neif

#endif
