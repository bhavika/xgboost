/**
 * Copyright 2023-2026, XGBoost Contributors
 */
#include "../test_sampler.h"  // CheckSamplingMask, CheckValueReweight

#include <gtest/gtest.h>

#include <algorithm>  // std::sort
#include <cmath>      // std::exp
#include <cstddef>    // std::size_t
#include <numeric>    // std::partial_sum
#include <string>     // std::to_string
#include <vector>     // std::vector

#include "../../../../src/tree/fit_stump.h"     // SumGradients
#include "../../../../src/tree/hist/sampler.h"  // Sampler
#include "../../../../src/tree/param.h"         // TrainParam
#include "../../helpers.h"                      // GenerateRandomGradients
#include "xgboost/base.h"                       // GradientPair,bst_target_t
#include "xgboost/context.h"                    // Context
#include "xgboost/data.h"                       // MetaInfo
#include "xgboost/linalg.h"                     // Matrix,Constants

namespace xgboost::tree::cpu_impl {
void VerifySampling(float subsample, int sampling_method, bst_target_t n_targets = 1,
                    bool check_sum = true) {
  Context ctx;

  constexpr std::size_t kRows = 4096;
  // Generate random gradients
  auto gpair_container = GenerateRandomGradients(&ctx, kRows, n_targets);
  auto h_gpair = gpair_container.gpair.HostView();

  auto sum_gradients = [&]() {
    auto sum = linalg::Empty<GradientPairPrecise>(&ctx, n_targets);
    cpu_impl::SumGradients(&ctx, h_gpair, sum.HostView());
    return sum.Data()->HostVector();
  };

  auto sum_gpair = sum_gradients();

  TrainParam param;
  param.UpdateAllowUnknown(Args{
      {"subsample", std::to_string(subsample)},
      {"sampling_method", sampling_method == TrainParam::kUniform ? "uniform" : "gradient_based"}});
  Sampler sampler{&ctx, param, h_gpair};
  sampler.Sample(&ctx, h_gpair);

  auto sum_sampled_gpair = sum_gradients();
  CheckSampling(subsample, n_targets, check_sum, sum_sampled_gpair, sum_gpair, h_gpair);
}

TEST(CpuSampler, NoSampling) {
  constexpr float kSubsample = 1.0f;
  constexpr int kSamplingMethod = TrainParam::kUniform;
  VerifySampling(kSubsample, kSamplingMethod);
}

TEST(CpuSampler, UniformSampling) {
  constexpr float kSubsample = 0.5;
  constexpr int kSamplingMethod = TrainParam::kUniform;
  // Uniform sampling preserves the mean, not the sum (check_sum = false)
  constexpr bool kCheckSum = false;
  // Single target
  VerifySampling(kSubsample, kSamplingMethod, 1, kCheckSum);
  // Multi-target
  VerifySampling(kSubsample, kSamplingMethod, 3, kCheckSum);
}

TEST(CpuSampler, GradientBasedSampling) {
  constexpr float kSubsample = 0.8;
  constexpr int kSamplingMethod = TrainParam::kGradientBased;
  VerifySampling(kSubsample, kSamplingMethod, 1);
  VerifySampling(kSubsample, kSamplingMethod, 3);
}

TEST(CpuSampler, ZeroSampleRows) {
  Context ctx;
  constexpr std::size_t kRows = 2;
  std::size_t shape[2] = {kRows, 1};
  linalg::Matrix<GradientPair> split_gpair{shape, ctx.Device()};
  auto h_split = split_gpair.HostView();
  std::fill(linalg::begin(h_split), linalg::end(h_split), GradientPair{1.0e20f, 1.0f});

  linalg::Matrix<GradientPair> value_gpair{shape, ctx.Device()};
  auto h_value = value_gpair.HostView();
  std::fill(linalg::begin(h_value), linalg::end(h_value), GradientPair{1.0f, 1.0f});

  TrainParam param;
  param.UpdateAllowUnknown(Args{{"subsample", "0"}, {"sampling_method", "gradient_based"}});
  Sampler sampler{&ctx, param, h_split};
  sampler.Sample(&ctx, h_split);
  sampler.ApplySampling(&ctx, h_value);

  for (std::size_t i = 0; i < kRows; ++i) {
    EXPECT_EQ(h_split(i, 0), GradientPair{});
    EXPECT_EQ(h_value(i, 0), GradientPair{});
  }
}

TEST(CpuSampler, ApplySampling) {
  Context ctx;

  std::size_t n_samples = 1024;
  std::size_t n_split_targets = 2, n_value_targets = 4;
  constexpr float kSubsample = 0.5f;

  TrainParam param;
  param.UpdateAllowUnknown(
      Args{{"subsample", std::to_string(kSubsample)}, {"sampling_method", "gradient_based"}});

  // Generate and sample the split gradient
  std::size_t split_shape[2] = {n_samples, n_split_targets};
  linalg::Matrix<GradientPair> split_gpair{split_shape, ctx.Device()};
  *split_gpair.Data() = GenerateRandomGradients(n_samples * n_split_targets, 0.0f, 1.0f);
  linalg::Matrix<GradientPair> split_gpair_before{split_shape, ctx.Device()};
  auto h_split_before = split_gpair_before.HostView();
  auto h_split_init = split_gpair.HostView();
  std::copy(linalg::cbegin(h_split_init), linalg::cend(h_split_init),
            linalg::begin(h_split_before));
  Sampler sampler{&ctx, param, h_split_init};
  sampler.Sample(&ctx, h_split_init);

  // Generate value gradient (more targets than split)
  std::size_t value_shape[2] = {n_samples, n_value_targets};
  linalg::Matrix<GradientPair> value_gpair{value_shape, ctx.Device()};
  *value_gpair.Data() = GenerateRandomGradients(n_samples * n_value_targets, 0.0f, 1.0f);
  linalg::Matrix<GradientPair> value_gpair_before{value_shape, ctx.Device()};
  value_gpair_before.Data()->Copy(*value_gpair.Data());

  sampler.ApplySampling(&ctx, value_gpair.HostView());
  CheckSamplingMask(split_gpair.HostView(), value_gpair.HostView(), kSubsample);
  auto h_value_before = value_gpair_before.HostView();

  auto h_value_after = value_gpair.HostView();
  std::vector<float> thresholds;
  auto reg_abs_grad = cpu_impl::CalcRegAbsGrad(&ctx, h_split_before, &thresholds);

  std::vector<float> grad_csum(n_samples);
  std::partial_sum(thresholds.begin(), thresholds.end() - 1, grad_csum.begin());
  float threshold =
      cpu_impl::CalculateThreshold(common::Span<float const>{thresholds.data(), thresholds.size()},
                                   common::Span<float const>{grad_csum.data(), grad_csum.size()},
                                   n_samples, static_cast<bst_idx_t>(n_samples * kSubsample));

  CheckValueReweight(split_gpair.HostView(), h_value_before, h_value_after, reg_abs_grad,
                     threshold);
}

TEST(CpuSampler, ParallelTreeReplay) {
  Context ctx;
  Context reference;
  ctx.Rng().seed(2026);
  reference.Rng().seed(2026);
  TrainParam param;
  param.UpdateAllowUnknown(Args{{"subsample", "0.5"}, {"sampling_method", "gradient_based"}});

  constexpr std::size_t kRows = 1024;
  auto original = linalg::Empty<GradientPair>(&ctx, kRows, 1);
  auto split = linalg::Empty<GradientPair>(&ctx, kRows, 1);
  auto expected = linalg::Empty<GradientPair>(&ctx, kRows, 1);
  auto value = linalg::Empty<GradientPair>(&ctx, kRows, 2);
  auto input = original.HostView();
  auto replay = value.HostView();
  for (std::size_t i = 0; i < kRows; ++i) {
    input(i, 0) = GradientPair{static_cast<float>(i % 7 + 1), 1.0f};
  }

  Sampler shared{&ctx, param, input};
  std::vector<bool> previous(kRows);
  for (int tree = 0; tree < 4; ++tree) {
    split.Data()->Copy(*original.Data());
    expected.Data()->Copy(*original.Data());
    auto sampled = split.HostView();
    auto ref = expected.HostView();
    for (std::size_t i = 0; i < kRows; ++i) {
      replay(i, 0) = input(i, 0);
      replay(i, 1) = input(i, 0) * 2.0f;
    }
    Sampler fresh{&reference, param, ref};
    fresh.Sample(&reference, ref);
    shared.Sample(&ctx, sampled);
    shared.ApplySampling(&ctx, replay);

    bool changed = false;
    for (std::size_t i = 0; i < kRows; ++i) {
      EXPECT_EQ(sampled(i, 0), ref(i, 0));
      EXPECT_EQ(replay(i, 0), ref(i, 0));
      EXPECT_EQ(replay(i, 1), ref(i, 0) * 2.0f);
      bool selected = sampled(i, 0).GetHess() != 0.0f;
      changed |= previous[i] != selected;
      previous[i] = selected;
    }
    if (tree != 0) {
      EXPECT_TRUE(changed);
    }
  }
}
}  // namespace xgboost::tree::cpu_impl
