// predictor.cpp - the orchestrator (SPEC ch. 6 "Order of operations in
// Predict" / "in Perceive").
#include "predictor.h"

#include <cmath>
#include <cstring>

#include "detmath.h"
#if defined(PRED_SEMLAB)
#include "sem_lab.h"
#endif

#if defined(PRED_STATS)
#include <ctime>
#endif

#if defined(__clang__)
#pragma clang fp contract(off)
#endif

namespace neif {
namespace pred {

#if defined(PRED_STATS)
// Diagnostics build only (-DPRED_STATS): section timers and counters printed
// at exit.  The shipping build contains none of this code.
namespace {
// arm64: the virtual counter (cheap; 41.7 ns ticks on Apple, unbiased on
// average); elsewhere clock_gettime (vDSO).
inline double NowNs() {
#if defined(__aarch64__)
  uint64_t v, f;
  asm volatile("mrs %0, cntvct_el0" : "=r"(v));
  asm volatile("mrs %0, cntfrq_el0" : "=r"(f));
  return (double)v * (1e9 / (double)f);
#else
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return 1e9 * (double)t.tv_sec + (double)t.tv_nsec;
#endif
}
constexpr float kEh[5] = {0.002f, 0.005f, 0.01f, 0.02f, 0.05f};
}  // namespace
#define PRED_T(acc, stmt)  \
  do {                     \
    double t_ = NowNs();   \
    stmt;                  \
    acc += NowNs() - t_;   \
  } while (0)
#define PRED_TIC(v) const double v = NowNs()
#define PRED_TOC(acc, v) acc += NowNs() - v
#else
#define PRED_T(acc, stmt) stmt
#define PRED_TIC(v)
#define PRED_TOC(acc, v)
#endif

void Predictor::InstallRows(const SlotRows& r) {
  int zone = gate_->zone;
  if (!src_.tf) {
    tf_slot_.SetOff();
    fw_slot_.SetOff();
    free_slot_.SetOff();
  } else if (zone != 0) {
    tf_slot_.SetNeutral(vocab_);
    fw_slot_.SetNeutral(vocab_);
    free_slot_.SetNeutral(vocab_);
  } else {
    if (r.tf == RowKind::kLive && r.tf_row) tf_slot_.SetRow(r.tf_row, vocab_);
    else if (r.tf == RowKind::kNeutral) tf_slot_.SetNeutral(vocab_);
    else tf_slot_.SetOff();
    if (r.fw == RowKind::kLive && r.fw_row) fw_slot_.SetRow(r.fw_row, vocab_);
    else if (r.fw == RowKind::kNeutral) fw_slot_.SetNeutral(vocab_);
    else fw_slot_.SetOff();
    if (r.tf == RowKind::kLive && r.free_row) free_slot_.SetRow(r.free_row, vocab_);
    else if (r.tf == RowKind::kLive || r.tf == RowKind::kNeutral) free_slot_.SetNeutral(vocab_);
    else free_slot_.SetOff();
  }
  path_.ByteStart(tf_slot_);
  conf_.ByteStart(tf_slot_);
}

// ------------------------------------------------------------------ Predict

void Predictor::FillRow() {
  const int j = bitctx_;
  RowWriter w(row_);
  BitInfo bi{j, bitpos_, injected_};
  // bracket, direct, match, grammar match, indirect, run-map, word label
  if (src_.models) PRED_T(tm_src_, src_.models->Predict(bi, w, sel_));
  // text model final prediction only (needed by adaptive depth & end stages);
  // the 529-float fx_full_ copy is deferred into FillFxCols() on mixed_ bits (w402).
  if (src_.text) {
    int q = src_.text->FinalP12();
    q = q < 0 ? 0 : (q > 4095 ? 4095 : q);
    aux_ = fx_final_tab_[q];
  } else {
    aux_ = 0.0f;
  }
  row_[col::kFxFinal] = aux_;
  if (ppmd_stretched_) {
    float x = src_.ppmd->PredictBitStretched();
    const float lim = opt_.ppmd_stretch_limit;
    if (!(x == x)) x = 0.0f;
    w.SetStretchUnchecked(col::kPpmd, x < -lim ? -lim : (x > lim ? lim : x));
  } else if (src_.ppmd) w.SetProb(col::kPpmd, src_.ppmd->PredictBit());
  else w.SetZero(col::kPpmd);
  w.SetProb(col::kTfSlot, tf_slot_.BitProb());
}

void Predictor::FillFxCols() {
  const int j = bitctx_;
  PRED_TIC(t0);
  // text model columns 1..530 (deferred to mixed_ bits only: 100% bit-identical, w402)
  if (src_.text) {
    sel_.sel[5] = src_.text->WordCodeCtx();
    const int16_t* raw = nullptr;
    int n = src_.text->Outputs(&raw);
    if (n > col::kFxCount - 2) Fatal(612);
    float* dst = row_ + col::kFxFirst;
    const float* tab = fx_full_.data() + 32768;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
      float a = tab[raw[i]], b = tab[raw[i + 1]], c = tab[raw[i + 2]], d = tab[raw[i + 3]];
      dst[i] = a;
      dst[i + 1] = b;
      dst[i + 2] = c;
      dst[i + 3] = d;
    }
    for (; i < n; i++) dst[i] = tab[raw[i]];
#if SEMCACHE_CATKEY
    const float neutral = fx_neutral_;
#else
    const float neutral = fx_raw_tab_[4095];
#endif
    for (int k = n; k < col::kFxIdExcl - col::kFxFirst; k++) dst[k] = neutral;
    // the inactive tail [1+n, 530) is exactly zero (neutral = LogitBase(0.5) = +0)
    bank_.SetZeroRange(col::kFxFirst + n, col::kFxIdExcl);
    float d = src_.idx ? src_.idx->Delta(j) : 0.0f;
    d = d > 12.0f ? 12.0f : (d < -12.0f ? -12.0f : d);
    row_[col::kFxIdExcl] = neutral + d;
  } else {
    for (int i = col::kFxFirst; i < col::kFxIdExcl; i++) row_[i] = 0.0f;
    bank_.SetZeroRange(col::kFxFirst, col::kFxIdExcl);
    float d = src_.idx ? src_.idx->Delta(j) : 0.0f;
    d = d > 12.0f ? 12.0f : (d < -12.0f ? -12.0f : d);
    row_[col::kFxIdExcl] = d;
  }
  PRED_TOC(tm_fill_, t0);
}

#if defined(PRED_STATS)
float Predictor::Predict() {
  double t = NowNs();
  float r = PredictImpl();
  tm_total_ += NowNs() - t;
  return r;
}
float Predictor::PredictImpl() {
#else
float Predictor::Predict() {
#endif
  const int j = bitctx_;
  // 2. zone of the byte about to be coded
  zone_ = gate_->zone;
  if (j == 1) {
    sem_active_ = sem_pending_;
    sem_pending_ = false;
    const bool gate_ok = (zone_ == 0 && tf_slot_.Live() && gate_->cen_in == 0 && !injected_);
    pred_skip_byte_ = gate_ok && tf_slot_.Best() >= 0.99f * tf_slot_.Sum() &&
                      (!fw_slot_.Live() || (fw_slot_.Fav() == tf_slot_.Fav() &&
                                            fw_slot_.Best() >= 0.99f * fw_slot_.Sum()));
  }
  forced_ = forced_tab_[j];
  // High-confidence fast-skip (w402): on fav path of >=0.98 TF+FW agreed bytes, run FXCM
  // models-only (keeping all 53 ContextMaps/DSMs/MatchModel 100% synced, skipping mxA/mxA1/APM)
  // and bypass Predictor mixer/SSE/BITLSTM/SemCorrect while Perceive still updates PPMd & models.
  if (pred_skip_byte_ && InNode(tf_slot_.Fav(), j, bitpos_)) {
    if (src_.text) PRED_T(tm_src_, src_.text->PredictBitSkipMixer());
    pred_fast_bit_ = true;
    mixed_ = false;
    skipped_ = (forced_ == 0);
    cvz_applied_ = false;
    z_ = 0.0f;
    ps_ = 0.5f;
    head_applied_ = false;
    stats_.bits++;
    float p;
    if (forced_ != 0) {
      p = forced_ > 0 ? 1.0f : 0.0f;
      stats_.forced++;
    } else {
      float tp = fw_slot_.Live() ? 0.5f * (tf_slot_.BitProb() + fw_slot_.BitProb()) : tf_slot_.BitProb();
      const float lo = 1.0f / 65535.0f, hi = 65534.0f / 65535.0f;
      p = tp < lo ? lo : (tp > hi ? hi : tp);
      if (src_.idx) {
        int h = src_.idx->Hard(j);
        if (h == 1) p = hi;
        else if (h == 0) p = lo;
        else {
          float ov = src_.idx->OverrideProb(j, p);
          if (ov >= 0.0f) p = ov < lo ? lo : (ov > hi ? hi : ov);
        }
      }
      stats_.skipped++;
    }
    override_ = forced_ != 0;
    end_in_.skipped = skipped_;
    p_ = p;
    p16_ = (uint16_t)(1 + (int)(65534.0f * p));
    return p;
  }
  pred_fast_bit_ = false;
  // 1. text model
  if (src_.text) PRED_T(tm_src_, src_.text->PredictBit());
  // 5. SEMCACHE readout of this bit
  end_in_.bitctx = j;
  end_in_.bitpos = bitpos_;
  SemSplitMasses(sem_info_, &end_in_);
  double sem_x = 0.0, sem_c = 0.0;
  SemKindReadout(sem_info_, end_in_, 0, &sem_x, &sem_c);
  end_in_.main_logit = sem_x;
  end_in_.main_mass = sem_c;
  // 6. models, text final, ppmd, tf slot (529-float fx copy deferred to mixed_)
  FillRow();
  // 9. adaptive depth
  alignas(64) float f[AdaptiveDepth::kFeatures];
  f[0] = 1.0f;
  f[1] = row_[col::kBracket];
  f[2] = aux_;
  for (int c = col::kDirect; c <= col::kWordLabel; c++) f[3 + c - col::kDirect] = row_[c];
  ad_.Predict(f);

  // inputs of the end stages
  const float tf_p = tf_slot_.BitProb();
  const float fw_p = fw_slot_.BitProb();
  end_in_.tf_p = tf_p;
  end_in_.fw_p = fw_p;
  end_in_.ppmd_x = row_[col::kPpmd];
  end_in_.aux_x = aux_;
  sem_c_ = (float)sem_c;
  ps_ = 0.5f;
  head_applied_ = false;

  stats_.bits++;
  // 11. the probability
  float p;
  mixed_ = false;
  skipped_ = false;
  cvz_applied_ = false;
  z_ = 0.0f;
  if (forced_ != 0) {
    p = 0.5f;
    stats_.forced++;
  } else if (opt_.adaptive_depth_skip && ad_.Skip()) {
    skipped_ = true;
    p = ad_.Prob();
    bank_.Clear();
    stats_.skipped++;
  } else {
    // mixer path (deferred fx columns, selectors, fw/sem columns)
    FillFxCols();
    sel_.sel[19] = (uint32_t)(conf_.Class(j, zone_) * 256 + j);
    sel_.sel[6] = (uint32_t)(int)(Sigmoid::Logistic(aux_) * 15.0f);
#if PRED_SEL16_CODE
    sel_.sel[16] = Sel16(j);
#endif
    const uint32_t main_key = src_.tf ? (uint32_t)zone_ : 0u;
    uint32_t add_key = (uint32_t)zone_;
    if (zone_ == 0 && tf_slot_.Live()) add_key = 16u + (uint32_t)(path_.Class() * 4 + path_.Conf());
    add_key += 64u * (uint32_t)(1 + end_.CostCtx());
    RowWriter w(row_);
    w.SetProb(col::kFwSlot, fw_p);
    bool sem_cons = sem_c > 0.0 && !sem_nocol_;
    if (sem_active_ && sem_cons) w.SetStretch(col::kSem, (float)sem_x);
    else w.SetZero(col::kSem);
    PRED_TIC(t1);
    bank_.Prime(sel_.sel);
    PRED_TIC(t1b);
    fin_main_.Prime(main_key);
    fin_add_.Prime(add_key);
    bank_.Forward(row_, l1_);
    PRED_TOC(tm_bank_fwd_, t1b);
#if defined(PRED_STATS)
    stats_.active_blocks += (uint64_t)bank_.ActiveBlocks();
    {
      int z = 0;
      for (int c = 0; c < kL0Cols; c++) z += row_[c] == 0.0f;
      stats_.zero_cols += (uint64_t)z;
    }
#endif
    l1_[20] = Sigmoid::ClampStretch(aux_);
    l1_[21] = Sigmoid::ClampStretch(row_[col::kTfSlot]);
    l1_[22] = Sigmoid::ClampStretch(row_[col::kFwSlot]);
    l1_[23] = Sigmoid::ClampStretch(row_[col::kSem]);
#if W341_L1_FREE
    // w341: free_in_ (below, unchanged) is computed here, before the final rows, as their 25th input
    {
      float fx[1];
      RowWriter(fx).SetProb(0, free_slot_.BitProb());
      free_in_ = Sigmoid::ClampStretch(fx[0]);
    }
    l1_[24] = free_in_;
#endif
    float dm_ = fin_main_.Dot(l1_);
    float da = fin_add_.Dot(l1_);
    const float st[4] = {row_[col::kTfSlot], row_[col::kFwSlot], row_[col::kPpmd], aux_};
    float ws = bayes_.Predict(st);
    float z = dm_ + da;
    z = z + ws;
    z_ = z;
    // BITLSTM stage-one row
    for (int i = 0; i < 22; i++) stage1_[i] = l1_[i];
    // DECISION (w094): keep stage1_[21] = l1_[21] (static head with PPMd prior) AND pass the
    // prior-free static head (w088) into BITLSTM input slot 82 (the first of the 6 zero-padded
    // slots in kIn = 88).  Both signals stay available to the retrained head with zero extra
    // SIMD blocks.
#if !W341_L1_FREE
    {
      float fx[1];
      RowWriter(fx).SetProb(0, free_slot_.BitProb());
      free_in_ = Sigmoid::ClampStretch(fx[0]);
    }
#endif
    stage1_[22] = l1_[22];
    stage1_[23] = (float)bitpos_;
    for (int i = 24; i < 39; i++) stage1_[i] = 0.0f;
    if (path_.Live()) {
      stage1_[24 + path_.Class()] = 1.0f;
      stage1_[30 + path_.Conf()] = 1.0f;
      stage1_[34] = (float)path_.Orient();
    }
    if (sem_cons) {
      stage1_[35] = (float)sem_x;
      stage1_[36] = (float)sem_c;
      stage1_[37] = sem_info_->sim_col;
      int tf_top = path_.Fav();
      stage1_[38] = (sem_info_->top_byte >= 0 && sem_info_->top_byte == tf_top) ? 1.0f : -1.0f;
    }
    // SSE and blend
    PRED_TOC(tm_fwd_, t1);
    float pz = Sigmoid::Logistic(z);
    float ps = sse_.Predict(pz);
    ps_ = ps;
    p = end_.Predict(z, ps, ad_.Logit(), aux_, row_[col::kPpmd], sel_.sel[9]);
    // DECISION (w115): fill the 5 spare zero-padded BITLSTM slots in_[83..87] (zero extra SIMD
    // blocks in kIn = 88, zero extra transcendental calls per bit, all 5 live in both zone 0 and
    // zone 3) with PPMd bit logit, SSE output logit (already computed in EndMix::x_[1]), adaptive-
    // depth logit, signed longest-hashed-match vote weighted by log2(1 + match_len)/4, and
    // EndMix current-byte surprise class / 3.
    bh_ext_[0] = free_in_;
    bh_ext_[1] = Sigmoid::ClampStretch(row_[col::kPpmd]);
    bh_ext_[2] = Sigmoid::ClampStretch(end_.SseLogit());
    bh_ext_[3] = Sigmoid::ClampStretch(ad_.Logit());
    bh_ext_[4] = (match_byte_ >= 0 && InNode(match_byte_, j, bitpos_))
                     ? ((((match_byte_ >> (7 - bitpos_)) & 1) ? 1.0f : -1.0f) * match_len_f_)
                     : 0.0f;
    bh_ext_[5] = (float)end_.Cur() * (1.0f / 3.0f);
    // rule stages
    int rule = src_.text ? src_.text->RuleValue() : 0;
    if (rule == 1 || rule == 2) {
      float ind = rule == 2 ? 1.0f : 0.0f;
      p = (31.0f / 32.0f) * ind + p / 32.0f;
    }
#if defined(PRED_CENSUS_VZ)
    if (cvz_.Armed()) {
      p = cvz_.Apply(p, j);
      cvz_applied_ = true;
    }
#endif
    if (zone_ == 0 && gate_->cen_in != 0 && !injected_) {
      p = cen_slot_.Blend(p, *gate_, (uint32_t)j, bitpos_);
    }
    const float lo = 1.0f / 65535.0f, hi = 65534.0f / 65535.0f;
    p = p < lo ? lo : (p > hi ? hi : p);
    if (src_.idx) {
      int h = src_.idx->Hard(j);
      if (h == 1) p = hi;
      else if (h == 0) p = lo;
    }
    mixed_ = true;
    stats_.mixed++;
  }
  if (forced_ == 0 && src_.idx && src_.idx->Hard(j) < 0) {
    const float lo = 1.0f / 65535.0f, hi = 65534.0f / 65535.0f;
    float ov = src_.idx->OverrideProb(j, p);
    if (ov >= 0.0f) p = ov < lo ? lo : (ov > hi ? hi : ov);
  }
  // 12. forced bit override
  override_ = forced_ != 0;
  if (forced_ > 0) p = 1.0f;
  else if (forced_ < 0) p = 0.0f;
  end_in_.skipped = skipped_;
  p_ = p;
  p16_ = (uint16_t)(1 + (int)(65534.0f * p));
  return p;
}

// ------------------------------------------------------------------ Perceive

#if defined(PRED_STATS)
void Predictor::Perceive(int bit) {
  double t = NowNs();
  PerceiveImpl(bit);
  tm_total_ += NowNs() - t;
}
void Predictor::PerceiveImpl(int bit) {
#else
void Predictor::Perceive(int bit) {
#endif
  bit &= 1;
  // Step 3 (mixers, SSE) runs first, while the twenty weight rows of this
  // bit are still in cache from Predict; the spec runs the model updates
  // (steps 1-2) first.  Mixer, SSE and model states are disjoint (the models
  // see only p16_, fixed in Predict), so the order is not observable: the
  // results are bit-identical.
  PRED_TIC(t2);
  // 3. mixers / SSE
  if (!mixed_) {
    sse_.ContextOnly(bit);
    end_.ContextOnly(bit);
    bank_.Clear();
  } else {
    float e = (float)(dm::Logistic((double)z_) - (double)bit);
#if defined(PRED_STATS)
    for (int q = 0; q < 5; q++) ehist_[q] += std::fabs(e) < kEh[q];
#endif
    bank_.Gradient(fin_main_.Weights(), fin_add_.Weights(), gamma_);
    precond_.Step(row_, xs_, e);
    PRED_TIC(t3);
    bank_.Learn(e, gamma_, xs_);
    PRED_TOC(tm_bank_learn_, t3);
    bayes_.Update(e, bit, fin_main_.Steps());
#if PRED_FIN_TF_STEP_PCT != 100
    {
      // w046: the final rows step their transformer-slot weight (input l1[21]) at
      // PRED_FIN_TF_STEP_PCT percent of the common step (see mixer.h); the forward pass and the
      // BITLSTM row still see the unscaled l1_.
      alignas(64) float lx[kL1In];
      std::memcpy(lx, l1_, sizeof(lx));
      lx[21] = lx[21] * (float)(PRED_FIN_TF_STEP_PCT / 100.0);
#if W341_L1_FREE && W341_L1_FREE_STEP_PCT != 100
      lx[24] = lx[24] * (float)(W341_L1_FREE_STEP_PCT / 100.0);  // w341
#endif
      fin_main_.Learn(e, lx);
      fin_add_.Learn(e, lx);
    }
#else
    fin_main_.Learn(e, l1_);
    fin_add_.Learn(e, l1_);
#endif
    sse_.Update(bit);
    end_.Update(bit);
  }
  PRED_TOC(tm_learn_, t2);
  // 1./2. models, PPMd, slots
  if (src_.models) PRED_T(tm_src_, src_.models->Perceive(bit, p16_));
  if (src_.ppmd) PRED_T(tm_src_, src_.ppmd->Perceive(bit));
  tf_slot_.Narrow(bit);
  fw_slot_.Narrow(bit);
  free_slot_.Narrow(bit);
  // 4. adaptive depth
  if (forced_ == 0 && !pred_fast_bit_) ad_.Update(bit);
  // 5. identifier exclusion, census sign rule
  if (src_.idx) src_.idx->Perceive(bit);
#if defined(PRED_CENSUS_VZ)
  if (cvz_applied_) cvz_.Learn(bit);
  cvz_applied_ = false;
#endif
  if (cen_slot_.armed) cen_slot_.Update(bit);
  const int nctx = bitctx_ * 2 + bit;
  const bool byte_end = nctx >= 256;
#if defined(PRED_CENSUS_VZ)
  if (byte_end) cvz_.ByteEnd();
#endif
  // 6. byte boundary: transformer step, new slot rows
  if (byte_end) {
    uint8_t c = (uint8_t)(nctx - 256);
#if PRED_SEL16_CODE
    if (c >= 0x80 && code_pos_ == 0) cb1_ = c;
#endif
    code_pos_ = c >= 0x80 ? (code_pos_ < 3 ? code_pos_ + 1 : 3) : 0;
    if (src_.models) src_.models->LongestHashedMatch(&match_byte_, &match_len_);
    match_len_f_ = match_byte_ >= 0 ? (float)(dm::Log2(1.0 + (double)match_len_) / 4.0) : 0.0f;
    if (src_.tf) {
      const float* prow = src_.ppmd ? src_.ppmd->ByteRow() : nullptr;
      int tmb = match_byte_, tml = match_len_;
      if (src_.models) src_.models->TfMatchChannel(&tmb, &tml);
      SlotRows r = src_.tf->StepByte(c, injected_, prow, tmb, tml);
      InstallRows(r);
    } else {
      InstallRows(SlotRows());
    }
  }
  // 7. path state for the next bit
  path_.Bit(byte_end ? 1 : nctx);
  // 8. text model
  if (src_.text) PRED_T(tm_src_, src_.text->Perceive(bit));
  // 9. bit context
  if (byte_end) {
    bitctx_ = 1;
    bitpos_ = 0;
  } else {
    bitctx_ = nctx;
    bitpos_++;
  }
  // Early prefetch of the next bit's mixer rows (hint only, no state change):
  // the fxcm prediction that starts the next Predict hides the latency.
  if (src_.models && opt_.early_prefetch_lines > 0) {
    MixerSelectors ps = sel_;
    if (src_.models->PeekSelectors(bitctx_, &ps)) {
      ps.sel[19] = (uint32_t)(conf_.Class(bitctx_, gate_->zone) * 256 + bitctx_);
#if PRED_SEL16_CODE
      ps.sel[16] = Sel16(bitctx_);
#endif
      bank_.PrefetchRows(ps.sel, opt_.early_prefetch_lines);
    }
  }
}

void Predictor::ObserveKnownBit(int bit) {
  Predict();
  Perceive(bit);
}

// ------------------------------------------------------------------ per byte

int Predictor::Tf1ZwangByte() { return src_.tf ? src_.tf->ForcedByte() : -1; }

void Predictor::ObserveTfOnlyByte(uint8_t c) {
  if (src_.tf) src_.tf->TfOnlyByte(c, src_.ppmd ? src_.ppmd->ByteRow() : nullptr);
}

void Predictor::SemByteStart(uint8_t prev) {
  // per-row statistics, computed once per byte and shared by both end stages
  const float* prow = src_.ppmd ? src_.ppmd->ByteRow() : nullptr;
  RowStat ppmd_st, fw_st;
  if (prow) {
    float s = 0.0f, best = 0.0f;
    int top = -1;
    for (int i = 0; i < 256; i++) {
      float v = prow[i];
      s = s + v;
      if (v > best) {
        best = v;
        top = i;
      }
    }
    ppmd_st = RowStat{prow, top, s};
  }
  if (fw_slot_.Live())
    fw_st = RowStat{fw_slot_.Row(), fw_slot_.Best() > 0.0f ? fw_slot_.Fav() : -1, fw_slot_.Sum()};
  const int tf_top = (tf_slot_.Live() && tf_slot_.Best() > 0.0f) ? tf_slot_.Fav() : -1;
  SemTrigger t{zone_, tf_slot_.Live(), tf_slot_.Row()};
  sem_info_ = src_.sem ? src_.sem->ByteStart(prev, t) : nullptr;
  sem_pending_ = true;
  sem_end_.ByteStart(prev, sem_info_, match_byte_, fw_st.top, ppmd_st.top, tf_top);
#if defined(PRED_SEMLAB)
  if (lab_)
    lab_->ByteStart(prev, sem_info_, match_byte_, match_len_, fw_st.top, ppmd_st.top, tf_top,
                    ppmd_st, fw_st, tf_slot_.Row(), tf_slot_.Live(), zone_);
#endif
}

// ------------------------------------------------------- coder-side stages

bool Predictor::BitHeadApplies() const {
  if (!opt_.bithead || opt_.aux_stream || !mixed_) return false;
  if (head_.Tracing()) return true;
  if (!opt_.bithead_metadata && zone_ == 3) return false;
  return true;
}

uint16_t Predictor::BitHeadAdjust(uint16_t p16) {
  head_applied_ = true;
  head_.SetExtras(bh_ext_);
#if PRED_HEAD_GATE_LR_PPM > 0
  const uint16_t ph = head_.Adjust(p16, stage1_, BitHead::kStage1, z_, override_);
  hg_act_ = false;
  if (ph == p16) return ph;
  // w200 gate (predictor.h): double, fixed order, deterministic math (detmath)
  const double xi = dm::LogOdds((double)p16 / 65536.0), xh = dm::LogOdds((double)ph / 65536.0);
  hg_z_ = zone_ == 0 ? 0 : 1;
  hg_d_ = xh - xi;
  hg_q_ = dm::Logistic(xi + hg_g_[hg_z_] * hg_d_);
  hg_act_ = true;
  double q = 1.0 + 65534.0 * hg_q_;
  q = q < 1.0 ? 1.0 : (q > 65535.0 ? 65535.0 : q);
  return (uint16_t)q;
#else
  return head_.Adjust(p16, stage1_, BitHead::kStage1, z_, override_);
#endif
}

void Predictor::BitHeadObserve(int bit) {
  head_.Observe(bit);
#if PRED_HEAD_GATE_LR_PPM > 0
  if (hg_act_) {
    const double g = hg_g_[hg_z_] - ((double)PRED_HEAD_GATE_LR_PPM * 1e-6) * (hg_q_ - (double)bit) * hg_d_;
    hg_g_[hg_z_] = g < 0.0 ? 0.0 : (g > 2.0 ? 2.0 : g);
    hg_act_ = false;
  }
#endif
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("Os")))
#endif
uint32_t Predictor::SemCorrect(uint32_t p32) {
  if (pred_fast_bit_) return p32;
  const uint32_t p_in = p32;
  const uint32_t p_sem = sem_end_.Correct(p_in, end_in_, end_in_.main_logit, end_in_.main_mass);
  const uint32_t p_top1 = p_sem;  // w291: the top-1 stage (w030) removed
  // w291: EndGate (w139/w189) removed: an offline-trained MLP fitted on the cold-head traces of w189, it
  // paid early in a cold shard and cost on the warm halves of both T2o shards after w256's head set, at
  // ~0.9 % of run time (w286 section timers) and its weight table in A and B (work/w291/NOTES.md).
  // w312: FinalBlend's rows: zone-0 pages mixed / zone-0 pages adaptive-depth skipped / other zones
  const int fb_row = (zone_ == 0 && gate_ && gate_->pages > 0) ? (skipped_ ? 1 : 0) : 2;
  p32 = fblend_.Correct(p_top1, tf_slot_.Live(), end_in_.tf_p, p_, z_, p_in, fw_slot_.Live(), end_in_.fw_p,
                        end_in_.ppmd_x, end_in_.aux_x, fb_row, mixed_ ? free_in_ : 0.0f);
#if defined(PRED_SEMLAB)
  if (lab_) lab_->Correct(p_in, p32, end_in_);
#endif
  return p32;
}

void Predictor::SemLearn(int bit) {
  if (pred_fast_bit_) return;
  sem_end_.Learn(bit);
  fblend_.Learn(bit);
#if defined(PRED_SEMLAB)
  if (lab_) lab_->Learn(bit);
#endif
}

// -------------------------------------------------------------- runner hooks

void Predictor::CensusFeedChar(int c) {
#if defined(PRED_CENSUS_VZ)
  if (!injected_) cvz_.FeedChar(c);
#else
  (void)c;
#endif
}

}  // namespace pred
}  // namespace neif
