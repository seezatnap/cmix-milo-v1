// Online IRLS and the causal candidate tables used by the semantic end stage.
#ifndef NEIF_PREDICTOR_SEM_IRLS_H
#define NEIF_PREDICTOR_SEM_IRLS_H
#include <algorithm>
#include <cmath>
#include <cstdint>
#include "detmath.h"
#include "slot.h"
#include "sources.h"

namespace neif {
namespace pred {
class SemIrls {
 public:
  SemIrls() {
    for (Row& row : rows_) Reset(row);
  }
  double Predict(const double features[20], int cell) {
    constexpr int selected[kDim] = {0,1,2,3,4,5,6,7,8,9,10,17,18,19};
    row_ = &rows_[cell];
    double z = 0;
    for (int i = 0; i < kDim; ++i) {
      x_[i] = features[selected[i]];
      z += row_->w[i] * x_[i];
    }
    z = std::clamp(z, -30.0, 30.0);
    q_ = dm::Logistic(z);
    return z;
  }
  void Learn(int bit) {
    Row& row = *row_;
    double v[kDim]{}, trace = 0, dot = 0;
    for (int i = 0; i < kDim; ++i) {
      for (int j = 0; j < kDim; ++j) v[i] += row.p[i][j] * x_[j];
      dot += v[i] * x_[i];
      trace += row.p[i][i];
    }
    const double h = std::max(1e-4, q_ * (1 - q_));
    const double denominator = kLambda + h * dot;
    // Limit covariance growth when repeated inputs leave some directions unconstrained.
    const double decay = trace < kDim * .01 ? 1.0 / kLambda : 1.0;
    const double contraction = h / denominator;
    for (int i = 0; i < kDim; ++i) {
      row.w[i] += (v[i] / denominator) * (bit - q_);
      const double vi = contraction * v[i];
      for (int j = i; j < kDim; ++j) {
        row.p[i][j] = row.p[j][i] = (row.p[i][j] - vi * v[j]) * decay;
      }
    }
    for (int i = 0; i < kDim; ++i) {
      if (!(std::fabs(row.w[i]) < 1e6 && row.p[i][i] > 0.0)) {
        Reset(row);
        ++resets_;
        break;
      }
    }
  }
  uint64_t Resets() const { return resets_; }

 private:
  static constexpr int kDim = 14;
  static constexpr double kLambda = 1.0 - 1e-6;
  struct Row {
    double w[kDim]{}, p[kDim][kDim]{};
  };
  static void Reset(Row& row) {
    row = Row{};
    row.w[0] = 1.0;
    for (int i = 0; i < kDim; ++i) row.p[i][i] = .01;
  }
  Row rows_[64]{};
  Row* row_ = nullptr;
  double x_[kDim]{}, q_ = .5;
  uint64_t resets_ = 0;
};

class SemCandidateModel {
 public:
  SemCandidateModel() { std::fill(grad_, grad_ + 340, 1.0); }
  double Predict(double z, const SemByteInfo& info, int ctx, int bp) {
    double sum = z;
    count_ = 0;
    const double magnitude = std::fabs(z);
    const int level = magnitude < 1 ? 0 : magnitude < 3 ? 1 : magnitude < 6 ? 2 : 3;
    for (int i = 0; i < info.evidence_count; ++i) {
      const SemCandidate& c = info.evidence[i];
      if (!InNode(c.byte, ctx, bp)) continue;
      const int sign = ((c.byte >> (7 - bp)) & 1) ? 1 : -1;
      const int agreement = level + (((sign > 0) == (z > 0)) ? 0 : 4);
      auto& vote = votes_[count_++];
      vote.sign = sign;
      vote.index[0] = c.order;
      vote.index[1] = c.transformer;
      vote.index[2] = 180 + agreement * 12 + c.agreement;
      vote.index[3] = 276 + bp * 8 + c.position;
      for (int index : vote.index) sum += sign * weights_[index];
    }
    q_ = dm::Logistic(std::clamp(sum, -30.0, 30.0));
    return q_;
  }
  void Learn(int bit) {
    for (int i = 0; i < count_; ++i) {
      const auto& vote = votes_[i];
      const double gradient = (bit - q_) * vote.sign;
      for (int index : vote.index) {
        grad_[index] += gradient * gradient;
        weights_[index] += .005 * gradient / std::sqrt(grad_[index]);
      }
    }
  }
 private:
  struct Vote { int index[4], sign; };
  Vote votes_[8]{};
  int count_ = 0;
  double q_ = .5, weights_[340]{}, grad_[340]{};
};
} // namespace pred
} // namespace neif
#endif
