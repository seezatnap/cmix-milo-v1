// run_hot.cpp - the only translation unit that instantiates the coding loop
// coder::Runner<integ::Pred> (hot, -O3).  The setup code around it (container
// formats, transforms, predictor construction) lives in size-optimised files
// that call these two functions, so no -Os copy of the loop can exist.
#include "code_size.h"
#include "integ.h"

namespace integ {

ENC_ONLY_NOINLINE bool RunEncode(Pred& p, const RunArgs& a, coder::ByteSource& src, coder::ByteSink& sink,
                                 coder::RunnerStats* st) {
  coder::Runner<Pred> run(p, *a.cfg, a.units);
  if (a.grammar_wl && !run.InitGrammar(*a.grammar_wl, a.lo, a.hi)) return false;
  bool ok = run.Encode(src, sink);
  if (st) *st = run.stats();
  return ok;
}

bool RunDecode(Pred& p, const RunArgs& a, coder::ByteSource& src, coder::ByteSink& sink,
               coder::RunnerStats* st) {
  coder::Runner<Pred> run(p, *a.cfg, a.units);
  if (a.grammar_wl && !run.InitGrammar(*a.grammar_wl, a.lo, a.hi)) return false;
  bool ok = run.Decode(src, sink);
  if (st) *st = run.stats();
  return ok;
}

}  // namespace integ
