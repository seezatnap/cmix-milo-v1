// predictor_init.cpp - cold part of the Predictor: construction (tables),
// destruction (diagnostics), runner hooks.  Nothing here runs per bit; it can
// be compiled for size (-Os).
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "detmath.h"
#include "predictor.h"
#if defined(PRED_SEMLAB)
#include "sem_lab.h"
#endif

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace neif {
namespace pred {

void Fatal(int code) {
  std::fprintf(stderr, "E%d\n", code);
  std::abort();
}

PRED_COLD Predictor::Predictor(const uint8_t vocab[256], const PredictorSources& src,
                     const PredictorOptions& opt)
    : src_(src), opt_(opt) {
  Sigmoid::Init();
  for (int b = 0; b < 256; b++) vocab_[b] = vocab[b] ? 1 : 0;
  if (!opt_.has_transformer) src_.tf = nullptr;

  // forced-bit table (char_rate::Init): for each partial byte, does every
  // vocabulary byte consistent with the prefix have the same next bit?
  for (int j = 1; j < 256; j++) {
    int k = BitPosOf(j);
    int n0 = 0, n1 = 0;
    for (int b = 0; b < 256; b++) {
      if (!vocab_[b] || !InNode(b, j, k)) continue;
      if ((b >> (7 - k)) & 1) n1++;
      else n0++;
    }
    forced_tab_[j] = (n0 + n1 == 0) ? 0 : (n0 == 0 ? 1 : (n1 == 0 ? -1 : 0));
  }
  forced_tab_[0] = 0;

#if SEMCACHE_CATKEY
  // Fill the used middle of the direct int16 lookup once, then extend saturated tails.
  fx_full_.resize(65536);
  for (int r = -2047; r <= 2047; r++) {
    double p = src_.text ? src_.text->SquashRaw(r) : 0.5;
    p = p < 1e-4 ? 1e-4 : (p > 1.0 - 1e-4 ? 1.0 - 1e-4 : p);
    fx_full_[(size_t)(r + 32768)] = Sigmoid::LogitBase(p);
  }
  fx_neutral_ = Sigmoid::LogitBase(0.5);  // neutral (0)
  for (int r = -32768; r < -2047; ++r) fx_full_[(size_t)(r + 32768)] = fx_full_[32768 - 2047];
  for (int r = 2048; r < 32768; ++r) fx_full_[(size_t)(r + 32768)] = fx_full_[32768 + 2047];
  {
    uint32_t nb;
    std::memcpy(&nb, &fx_neutral_, 4);
#else
  // text-model stretch tables
  for (int r = -2047; r <= 2047; r++) {
    double p = src_.text ? src_.text->SquashRaw(r) : 0.5;
    p = p < 1e-4 ? 1e-4 : (p > 1.0 - 1e-4 ? 1.0 - 1e-4 : p);
    fx_raw_tab_[r + 2047] = Sigmoid::LogitBase(p);
  }
  fx_raw_tab_[4095] = Sigmoid::LogitBase(0.5);  // neutral (0)
  fx_full_.resize(65536);
  for (int r = -32768; r < 32768; r++) {
    int c = r < -2047 ? -2047 : (r > 2047 ? 2047 : r);
    fx_full_[(size_t)(r + 32768)] = fx_raw_tab_[c + 2047];
  }
  {
    uint32_t nb;
    std::memcpy(&nb, &fx_raw_tab_[4095], 4);
#endif
    if (nb != 0) Fatal(611);  // the zero-tail skip of the mixer bank relies on +0
  }
  for (int q = 0; q < 4096; q++) {
    double p = (double)q / 4095.0;
    p = p < 1e-4 ? 1e-4 : (p > 1.0 - 1e-4 ? 1.0 - 1e-4 : p);
    fx_final_tab_[q] = Sigmoid::LogitBase(p);
  }

  std::memset(row_, 0, sizeof(row_));
  std::memset(xs_, 0, sizeof(xs_));
  std::memset(l1_, 0, sizeof(l1_));
  std::memset(stage1_, 0, sizeof(stage1_));
  std::memset(gamma_, 0, sizeof(gamma_));
  std::memset(&sel_, 0, sizeof(sel_));
  std::memset(zero_hidden_, 0, sizeof(zero_hidden_));

  // final main row seed: zone-0 row and overflow row get 1/20 on the cascade
  // columns (an all-zero final row would make every gamma zero).
  {
    float* r0 = fin_main_.Store().Resolve(0);
    float* ov = fin_main_.Store().Overflow();
    for (int i = 0; i < kNumL0; i++) r0[i] = ov[i] = 1.0f / 20.0f;
  }

  gate_ = src_.tf ? src_.tf->Gate() : &no_gate_;
  if (!gate_) gate_ = &no_gate_;
  hidden_ = src_.tf ? src_.tf->LastHidden() : nullptr;
  if (!hidden_) hidden_ = zero_hidden_;
  head_.Register(hidden_, src_.tf ? src_.tf->Staging() : nullptr, gate_);
  if (opt_.trace_from_env) head_.OpenTraceFromEnv();
#if defined(PRED_SEMLAB)
  lab_ = SemLab::FromEnv();
#endif
  sem_nocol_ = !opt_.sem_columns;
#if defined(PRED_EXPERIMENT_ENV)
  if (const char* e = std::getenv("REFORGE_SEM_COLUMNS")) sem_nocol_ = e[0] == '0';
#endif
#if defined(PRED_EXPERIMENT_ENV)
  if (const char* e = std::getenv("PRED_PF_LINES")) opt_.early_prefetch_lines = std::atoi(e);
#endif
#if defined(PRED_EXPERIMENT_ENV)
  // experiment builds only: an environment knob that changes the coded
  // probabilities must never exist in a production binary (encoder and
  // decoder could see different environments)
  if (const char* e = std::getenv("PRED_LEARN_SKIP")) opt_.learn_skip_err = (float)std::atof(e);
#endif
  bank_.SetLearnSkip(opt_.learn_skip_err);
  ppmd_stretched_ = src_.ppmd && opt_.ppmd_stretched && src_.ppmd->HasStretched();
#if defined(PRED_EXPERIMENT_ENV)
  if (const char* e = std::getenv("PRED_PPMD_LIM")) {
    opt_.ppmd_stretch_limit = (float)std::atof(e);
    ppmd_stretched_ = src_.ppmd && opt_.ppmd_stretch_limit > 0 && src_.ppmd->HasStretched();
  }
#endif

  if (src_.tf) {
    InstallRows(src_.tf->InitialRows());
  } else {
    tf_slot_.SetOff();
    fw_slot_.SetOff();
    free_slot_.SetOff();
    path_.ByteStart(tf_slot_);
    conf_.ByteStart(tf_slot_);
  }
  path_.Bit(1);
}

PRED_COLD size_t Predictor::MixerBytes() const { return bank_.BytesAllocated(); }


PRED_COLD Predictor::~Predictor() {
#if defined(PRED_SEMLAB)
  delete lab_;
#endif
#if defined(PRED_STATS)
  {
    const PredictorStats& s = stats_;
    double mb = s.mixed ? (double)s.mixed : 1.0;
    std::fprintf(stderr,
                 "pred-stats: bits %llu mixed %llu skipped %llu forced %llu; zero inputs/bit %.1f of %d; "
                 "active blocks/bit %.1f of %d; mixer bytes %.1f MB\n",
                 (unsigned long long)s.bits, (unsigned long long)s.mixed, (unsigned long long)s.skipped,
                 (unsigned long long)s.forced, s.zero_cols / mb, kL0Cols, s.active_blocks / mb,
                 kL0Vec / 8, MixerBytes() / 1048576.0);
    std::fprintf(stderr,
                 "pred-stats: ns per mixer-path bit: fill(fx cols) %.0f  forward(bank+final+bayes) %.0f  "
                 "learn(grad+precond+bank+final+sse) %.0f of which bank update %.0f; bank forward %.0f\n",
                 tm_fill_ / mb, tm_fwd_ / mb, tm_learn_ / mb, tm_bank_learn_ / mb, tm_bank_fwd_ / mb);
    std::fprintf(stderr,
                 "pred-stats: Predict+Perceive %.0f ns/bit, of which sources %.0f, predictor own %.0f "
                 "(incl. timer overhead)\n",
                 tm_total_ / (double)s.bits, tm_src_ / (double)s.bits, (tm_total_ - tm_src_) / (double)s.bits);
    std::fprintf(stderr, "pred-stats: mixer-path |e| below 0.002/0.005/0.01/0.02/0.05: %.1f%% %.1f%% %.1f%% %.1f%% %.1f%%\n",
                 100 * ehist_[0] / mb, 100 * ehist_[1] / mb, 100 * ehist_[2] / mb, 100 * ehist_[3] / mb,
                 100 * ehist_[4] / mb);
    std::fprintf(stderr, "pred-stats: records per mixer:");
    for (int i = 0; i < kNumL0; i++) std::fprintf(stderr, " %d", bank_.Records(i));
    std::fprintf(stderr, "\n");
  }
#endif
}

PRED_COLD void Predictor::MetalrBlockEnde() {
  bank_.ResetSteps();
  fin_main_.ResetSteps();
  fin_add_.ResetSteps();
}

PRED_COLD void Predictor::RenewWordLabel() {
  if (src_.models) src_.models->RenewWordLabel();
}

PRED_COLD void Predictor::Pretrain(int bit) {
  if (src_.models) src_.models->Pretrain(bit);
  if (src_.text) src_.text->Pretrain(bit);
}

// ------------------------------------------------------- census slot model (w107/w124, -Oz)
// Placed in this -Oz translation unit: census mixed bits are <0.5% of enwik9, so size beats -O3 unrolling.

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static uint32_t CensusMix(uint64_t v) {
  uint64_t h = (14695981039346656037ull ^ v) * 1099511628211ull;
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdull;
  h ^= h >> 33;
  return uint32_t(h) & 0xFFFFu;
}

static void CensusStepCell(uint16_t& cq, uint8_t& cn, int target) {
  int nq = int(cq) + (target - int(cq)) / int(cn + 4);
  if (nq < 1) nq = 1;
  else if (nq > 4094) nq = 4094;
  cq = uint16_t(nq);
  if (cn < 64) ++cn;
}

Predictor::CensusSlotModel::~CensusSlotModel() { std::free(q); }

void Predictor::CensusSlotModel::Ensure() {
  if (q) return;
  const size_t nq = size_t(kMaxTab) * kSize;
  uint8_t* raw = static_cast<uint8_t*>(std::malloc(nq * (sizeof(uint16_t) + sizeof(uint8_t))));
  if (!raw) std::abort();
  q = reinterpret_cast<uint16_t*>(raw);
  n = raw + nq * sizeof(uint16_t);
  for (size_t i = 0; i < nq; ++i) q[i] = 2048;
  std::memset(n, 0, nq);
  uint16_t* mp = &mq[0][0][0][0];
  std::memset(mn, 2, sizeof(mn));
  for (int i = 0; i < 3 * 8 * 8 * 2; ++i) {
    int l = (i >> 4) & 7;
    int mag = 2560 + l * 180;
    if (mag > 3750) mag = 3750;
    mp[i] = uint16_t((i & 1) ? mag : (4096 - mag));
  }
  std::memset(w, 0, sizeof(w));
  for (int i = 0; i < kMaxCtx; ++i) w[i][0] = 1.0f;
}

// DECISION (w107/w124): 6-table online census bit model + match-length bit predictor blended via
// a 28x8 online logistic combiner, gated to high-leverage census slots, active MRU/ring/numeric
// matches, numeric runs, and control-byte/marker prefixes (staying off prose interior).
float Predictor::CensusSlotModel::Blend(float p_in, const GateCtx& g, uint32_t bitctx, int bitpos) {
  if (!q) Ensure();
  const uint32_t rb = g.cen_rpos > 3 ? 3 : g.cen_rpos;
  bool match_alive = false;
  if (g.cen_match_kind != 0 && g.cen_match_len > 0) {
    const uint32_t pfx = (1u << bitpos) | (uint32_t(g.cen_match_byte) >> (8 - bitpos));
    if (bitctx == pfx) {
      match_alive = true;
      m_k = uint8_t(g.cen_match_kind >= 3 ? 2 : (g.cen_match_kind == 2 ? 1 : 0));
      m_l = uint8_t(g.cen_match_len > 7 ? 7 : g.cen_match_len);
      m_bp = uint8_t(bitpos & 7);
      m_b = uint8_t((g.cen_match_byte >> (7 - bitpos)) & 1);
    }
  }
  const bool in_num = g.cen_region == 1 && g.cen_num_pos > 0;
  const bool in_mark = g.cen_region == 1 && rb == 3 &&
                       bitctx >= 8u && (bitctx & (bitctx - 1u)) == 0u;
  const bool high_lev = (g.cen_region == 2) || (g.cen_region == 1 && rb < 3) ||
                        (g.cen_region == 3 && rb < 2) || (g.cen_region == 4);
  if (!high_lev && !match_alive && !in_num && !in_mark) {
    armed = false;
    return p_in;
  }

  uint8_t am = 0;
  const uint64_t pb = ((uint64_t)g.cen_prev << 24) | (uint64_t)bitctx;
  const uint64_t rp = ((uint64_t)g.cen_region << 32) | pb;
  if (high_lev) {
    am = 0x3F;
    const uint64_t r40 = ((uint64_t)g.cen_region << 40) | ((uint64_t)g.cen_prev2 << 32) | pb;
    idx[0] = CensusMix(((uint64_t)g.cen_kind << 48) | ((uint64_t)g.cen_region << 44) |
                       ((uint64_t)g.cen_tpos << 36) | ((uint64_t)rb << 32) | pb);
    idx[1] = CensusMix(r40);
    idx[2] = CensusMix(((uint64_t)g.cen_state << 40) | rp);
    idx[3] = CensusMix(((uint64_t)g.cen_state << 44) | r40);
    idx[4] = CensusMix(((uint64_t)g.cen_state << 48) | ((uint64_t)g.cen_rec_prof << 40) | rp);
    idx[5] = CensusMix(((uint64_t)g.cen_county << 40) | rp);
  } else if (in_mark && !match_alive) {
    am = 0x03;
    const uint64_t tp = ((uint64_t)g.cen_tpos << 40) | pb;
    idx[0] = CensusMix(0xC000000000000000ull | ((uint64_t)g.cen_kind << 48) |
                       ((uint64_t)g.cen_prev2 << 32) | tp);
    idx[1] = CensusMix(0xD000000000000000ull | ((uint64_t)g.cen_state << 48) | tp);
  } else if (in_num) {
    am = 0x38;
    const uint64_t np = ((uint64_t)g.cen_num_ctx << 40) | ((uint64_t)g.cen_num_pos << 32) | pb;
    idx[3] = CensusMix(0x9000000000000000ull | ((uint64_t)g.cen_state << 48) | np);
    idx[4] = CensusMix(0xA000000000000000ull | ((uint64_t)g.cen_rec_prof << 48) | np);
    idx[5] = CensusMix(0xB000000000000000ull | ((uint64_t)g.cen_county << 40) |
                       ((uint64_t)g.cen_num_ctx << 32) | ((uint64_t)g.cen_num_pos << 24) |
                       (uint64_t)bitctx);
  }
  if (match_alive) am |= 0x40;

  if (match_alive && m_k == 2) cctx = 24;
  else if (g.cen_region == 2 && match_alive) cctx = (m_l >= 2) ? 25 : 22;
  else if (g.cen_region == 1 && rb < 3 && match_alive) cctx = 23;
  else if (g.cen_region == 1 && rb == 3 && match_alive) cctx = (m_l >= 5) ? 26 : 21;
  else if (in_mark) cctx = 27;
  else if (g.cen_region == 1 && rb == 3 && in_num) cctx = 20;
  else cctx = int((g.cen_region < 5 ? g.cen_region : 4) * 4 + rb);

  active_mask = am;
  lx = Sigmoid::Logit(p_in);
  float z = w[cctx][0] * lx;
  for (int t = 0; t < kMaxTab; ++t) {
    if (am & (1u << t)) {
      const uint32_t off = uint32_t(t) * kSize + idx[t];
      lq[t] = Sigmoid::Logit((float(q[off]) + 0.5f) / 4096.0f);
      z += w[cctx][1 + t] * lq[t];
    } else {
      lq[t] = 0.0f;
    }
  }
  if (am & 0x40) {
    lq[6] = Sigmoid::Logit((float(mq[m_k][m_l][m_bp][m_b]) + 0.5f) / 4096.0f);
    z += w[cctx][7] * lq[6];
  } else {
    lq[6] = 0.0f;
  }
  lp = Sigmoid::Logistic(z);
  armed = true;
  return lp;
}

void Predictor::CensusSlotModel::Update(int bit) {
  armed = false;
  const int target = bit ? 4095 : 0;
  for (int t = 0; t < kMaxTab; ++t) {
    if (!(active_mask & (1u << t))) continue;
    const uint32_t off = uint32_t(t) * kSize + idx[t];
    CensusStepCell(q[off], n[off], target);
  }
  if (active_mask & 0x40) CensusStepCell(mq[m_k][m_l][m_bp][m_b], mn[m_k][m_l][m_bp][m_b], target);
  const float err = lp - float(bit);
  const float lr = (cctx == 20) ? 0.006f : (cctx >= 21 ? 0.022f : 0.020f);
  float* cw = w[cctx];
  cw[0] -= lr * err * lx;
  if (cw[0] < 0.3f) cw[0] = 0.3f;
  else if (cw[0] > 1.3f) cw[0] = 1.3f;
  for (int t = 0; t < 7; ++t) {
    if (!(active_mask & (1u << t))) continue;
    cw[1 + t] -= lr * err * lq[t];
    if (cw[1 + t] < 0.0f) cw[1 + t] = 0.0f;
    else if (cw[1 + t] > 0.8f) cw[1 + t] = 0.8f;
  }
}

}  // namespace pred
}  // namespace neif
