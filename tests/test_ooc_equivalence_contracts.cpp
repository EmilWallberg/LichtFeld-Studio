// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "core/camera.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/splat_data.hpp"
#include "lfs/training/joint_adam_codec.hpp"
#include "lfs/training/sh_value_codec.hpp"
#include "lfs/training/sh_value_storage.hpp"
#include "training/dataset.hpp"
#include "training/kernels/mrnf_kernels.hpp"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/out_of_core/external_store_checkpoint.hpp"
#include "training/out_of_core/global_gaussian_store.hpp"
#include "training/out_of_core/ooc_coordinator.hpp"
#include "training/out_of_core/ooc_lazy_catchup.cuh"
#include "training/out_of_core/windowed_camera_sampler.hpp"
#include "training/rasterization/fast_rasterizer.hpp"
#include "training/strategies/mrnf.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cuda_runtime.h>
#include <filesystem>
#include <functional>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace lfs::training::ooc;

namespace {
    constexpr size_t kGaussianCount = 4096;
    constexpr size_t kBlockCapacity = 512;
    constexpr int kSeed = 42;

    struct SyntheticScene {
        HostGaussianSoA gaussians;
        std::array<CameraFrustumParams, 12> cameras;
    };

    std::vector<size_t> compute_morton_permutation(const std::vector<float>& means);

    SyntheticScene make_scene() {
        SyntheticScene scene;
        auto& g = scene.gaussians;
        g.means.resize(kGaussianCount * 3);
        g.sh0.resize(kGaussianCount * 3);
        g.scaling.resize(kGaussianCount * 3);
        g.rotation.resize(kGaussianCount * 4);
        g.opacity.resize(kGaussianCount);
        g.shN.resize(kGaussianCount * 9);
        std::mt19937 rng(kSeed);
        std::uniform_real_distribution<float> jitter(-0.125f, 0.125f);
        std::uniform_real_distribution<float> position_jitter(-0.02f, 0.02f);
        // Morton-prefix cells keep each 8^3 grid in one block; z's sign separates hemispheres.
        for (size_t cluster = 0; cluster < 8; ++cluster) {
            const bool cluster_a = cluster < 4;
            const size_t lateral = cluster % 4;
            const float center_x = cluster_a ? -65.f : 65.f;
            const float center_y = (lateral & 1) ? 7.5f : -7.5f;
            const float center_z = cluster_a ? ((lateral & 2) ? -3.5f : -10.5f)
                                             : ((lateral & 2) ? 10.5f : 3.5f);
            for (size_t row = 0; row < kBlockCapacity; ++row) {
                const size_t i = cluster * kBlockCapacity + row;
                const float grid_x = (static_cast<float>(row % 8) - 3.5f) * 0.9f;
                const float grid_y = (static_cast<float>((row / 8) % 8) - 3.5f) * 0.9f;
                const float grid_z = (static_cast<float>(row / 64) - 3.5f) * 0.9f;
                g.means[i * 3] = center_x + grid_x + position_jitter(rng);
                g.means[i * 3 + 1] = center_y + grid_y + position_jitter(rng);
                g.means[i * 3 + 2] = center_z + grid_z + position_jitter(rng);
                for (size_t c = 0; c < 3; ++c)
                    g.sh0[i * 3 + c] = jitter(rng);
                g.scaling[i * 3] = -1.5f;
                g.scaling[i * 3 + 1] = -2.f;
                g.scaling[i * 3 + 2] = -2.5f;
                g.rotation[i * 4] = 1.f;
                g.opacity[i] = -1.5f + jitter(rng);
                for (size_t c = 0; c < 9; ++c)
                    g.shN[i * 9 + c] = jitter(rng);
            }
        }
        const auto order = compute_morton_permutation(g.means);
        auto reorder_rows = [&](std::vector<float>& values, size_t width) {
            std::vector<float> sorted(values.size());
            for (size_t row = 0; row < order.size(); ++row)
                std::copy_n(values.begin() + order[row] * width, width, sorted.begin() + row * width);
            values = std::move(sorted);
        };
        reorder_rows(g.means, 3);
        reorder_rows(g.sh0, 3);
        reorder_rows(g.scaling, 3);
        reorder_rows(g.rotation, 4);
        reorder_rows(g.opacity, 1);
        reorder_rows(g.shN, 9);
        // The third w2c row is positive camera depth: A views down world -X, B down +X.
        // Bridge views 10/11 point into opposite hemispheres; their window covers both.
        for (size_t i = 0; i < scene.cameras.size(); ++i) {
            auto& camera = scene.cameras[i];
            const bool looks_toward_cluster_a = i < 5 || i == 10;
            camera.w2c[0] = 0.f;
            camera.w2c[1] = 0.f;
            camera.w2c[2] = looks_toward_cluster_a ? 1.f : -1.f;
            camera.w2c[3] = 0.f;
            camera.w2c[4] = 0.f;
            camera.w2c[5] = 1.f;
            camera.w2c[6] = 0.f;
            camera.w2c[7] = 0.f;
            camera.w2c[8] = looks_toward_cluster_a ? -1.f : 1.f;
            camera.w2c[9] = 0.f;
            camera.w2c[10] = 0.f;
            camera.w2c[11] = 0.f;
            camera.fx = camera.fy = 100.f;
            camera.cx = camera.cy = 32.f;
            camera.width = camera.height = 64;
            camera.near_plane = 0.1f;
            camera.far_plane = 100.f;
        }
        return scene;
    }

    std::filesystem::path checkpoint_path() {
        return std::filesystem::temp_directory_path() /
               ("lfs-ooc-equivalence-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    }

    lfs::training::AdamConfig make_test_adam_config() {
        lfs::training::AdamConfig config;
        config.initial_capacity = kGaussianCount;
        config.sh_warmup = false;
        config.eps = 1e-8f;
        config.param_lrs = {{"means", 1.6e-5}, {"sh0", 2.5e-3}, {"shN", 1.25e-4}, {"scaling", 5e-3}, {"rotation", 1e-3}, {"opacity", 2.5e-2}};
        return config;
    }

    LrHistoryEntry test_lr_history(int64_t step, const lfs::training::AdamConfig& config) {
        const auto lr = [&](const char* name) { return static_cast<float>(config.param_lrs.at(name)); };
        return LrHistoryEntry{.step = step,
                              .lr_means = lr("means"),
                              .lr_sh0 = lr("sh0"),
                              .lr_shN = lr("shN"),
                              .lr_scaling = lr("scaling"),
                              .lr_rotation = lr("rotation"),
                              .lr_opacity = lr("opacity"),
                              .beta1 = config.beta1,
                              .beta2 = config.beta2,
                              .eps = static_cast<float>(config.eps)};
    }

    lfs::core::SplatData make_gpu_model(const HostGaussianSoA& g) {
        const size_t n = g.means.size() / 3;
        return lfs::core::SplatData(
            1, lfs::core::Tensor::from_vector(g.means, {n, size_t{3}}, lfs::core::Device::CUDA),
            lfs::core::Tensor::from_vector(g.sh0, {n, size_t{1}, size_t{3}}, lfs::core::Device::CUDA),
            lfs::core::Tensor::from_vector(g.shN, {n, size_t{3}, size_t{3}}, lfs::core::Device::CUDA),
            lfs::core::Tensor::from_vector(g.scaling, {n, size_t{3}}, lfs::core::Device::CUDA),
            lfs::core::Tensor::from_vector(g.rotation, {n, size_t{4}}, lfs::core::Device::CUDA),
            lfs::core::Tensor::from_vector(g.opacity, {n, size_t{1}}, lfs::core::Device::CUDA), 1.f);
    }

    double image_loss(const std::vector<float>& image) {
        double loss = 0.0;
        for (const float value : image)
            loss += 0.5 * static_cast<double>(value) * value;
        return image.empty() ? 0.0 : loss / static_cast<double>(image.size());
    }

    void expect_equal_store_blocks(const GlobalGaussianStore& expected,
                                   const GlobalGaussianStore& actual) {
        const auto expect_float_bits = [](const std::vector<float>& lhs, const std::vector<float>& rhs) {
            ASSERT_EQ(lhs.size(), rhs.size());
            for (size_t i = 0; i < lhs.size(); ++i)
                EXPECT_EQ(std::bit_cast<uint32_t>(lhs[i]), std::bit_cast<uint32_t>(rhs[i])) << "float index=" << i;
        };
        const auto expect_float_bits_scalar = [](float lhs, float rhs) {
            EXPECT_EQ(std::bit_cast<uint32_t>(lhs), std::bit_cast<uint32_t>(rhs));
        };

        EXPECT_EQ(expected.global_step_, actual.global_step_);
        EXPECT_EQ(expected.param_step_count, actual.param_step_count);
        EXPECT_EQ(expected.next_gaussian_id_, actual.next_gaussian_id_);
        EXPECT_EQ(expected.block_capacity, actual.block_capacity);
        EXPECT_EQ(expected.sh_degree, actual.sh_degree);
        EXPECT_EQ(expected.shn_mode, actual.shn_mode);
        EXPECT_EQ(expected.moment_mode, actual.moment_mode);
        EXPECT_EQ(expected.moment_modes, actual.moment_modes);
        EXPECT_EQ(expected.fp16_parameters, actual.fp16_parameters);
        EXPECT_EQ(expected.fp16_shn, actual.fp16_shn);
        expect_float_bits_scalar(expected.median_size, actual.median_size);
        expect_float_bits_scalar(expected.covered_log_size_floor, actual.covered_log_size_floor);
        EXPECT_EQ(expected.id_to_slot_, actual.id_to_slot_);
        ASSERT_EQ(expected.lr_history_.size(), actual.lr_history_.size());
        for (size_t i = 0; i < expected.lr_history_.size(); ++i) {
            const auto& lhs = expected.lr_history_[i];
            const auto& rhs = actual.lr_history_[i];
            EXPECT_EQ(lhs.step, rhs.step);
            expect_float_bits_scalar(lhs.lr_means, rhs.lr_means);
            expect_float_bits_scalar(lhs.lr_sh0, rhs.lr_sh0);
            expect_float_bits_scalar(lhs.lr_shN, rhs.lr_shN);
            expect_float_bits_scalar(lhs.lr_scaling, rhs.lr_scaling);
            expect_float_bits_scalar(lhs.lr_rotation, rhs.lr_rotation);
            expect_float_bits_scalar(lhs.lr_opacity, rhs.lr_opacity);
            expect_float_bits_scalar(lhs.beta1, rhs.beta1);
            expect_float_bits_scalar(lhs.beta2, rhs.beta2);
            expect_float_bits_scalar(lhs.eps, rhs.eps);
        }
        ASSERT_EQ(expected.decay_history_.size(), actual.decay_history_.size());
        for (size_t i = 0; i < expected.decay_history_.size(); ++i) {
            const auto& lhs = expected.decay_history_[i];
            const auto& rhs = actual.decay_history_[i];
            EXPECT_EQ(lhs.iter, rhs.iter);
            expect_float_bits_scalar(lhs.train_t, rhs.train_t);
            expect_float_bits_scalar(lhs.opacity_decay, rhs.opacity_decay);
            expect_float_bits_scalar(lhs.scale_decay, rhs.scale_decay);
            expect_float_bits_scalar(lhs.covered_log_size_floor, rhs.covered_log_size_floor);
            EXPECT_EQ(lhs.opaque_preserving_decay, rhs.opaque_preserving_decay);
            EXPECT_EQ(lhs.opacity_decay_rendered_only, rhs.opacity_decay_rendered_only);
            EXPECT_EQ(lhs.scale_decay_rendered_only, rhs.scale_decay_rendered_only);
        }

        ASSERT_EQ(expected.blocks.size(), actual.blocks.size());
        for (size_t block_index = 0; block_index < expected.blocks.size(); ++block_index) {
            const auto& lhs = expected.blocks[block_index];
            const auto& rhs = actual.blocks[block_index];
            SCOPED_TRACE("checkpoint block=" + std::to_string(block_index));
            EXPECT_EQ(lhs.id, rhs.id);
            EXPECT_EQ(lhs.capacity, rhs.capacity);
            EXPECT_EQ(lhs.live_count, rhs.live_count);
            EXPECT_EQ(lhs.last_step, rhs.last_step);
            EXPECT_EQ(lhs.dirty, rhs.dirty);
            EXPECT_EQ(lhs.sh_degree, rhs.sh_degree);
            EXPECT_EQ(lhs.shn_mode, rhs.shn_mode);
            EXPECT_EQ(lhs.moment_mode, rhs.moment_mode);
            EXPECT_EQ(lhs.moment_modes, rhs.moment_modes);
            EXPECT_EQ(lhs.fp16_parameters, rhs.fp16_parameters);
            EXPECT_EQ(lhs.fp16_shn, rhs.fp16_shn);
            EXPECT_EQ(lhs.peak_rows_enabled, rhs.peak_rows_enabled);
            EXPECT_EQ(lhs.has_frozen_rows, rhs.has_frozen_rows);
            EXPECT_EQ(lhs.refine_weight_enabled, rhs.refine_weight_enabled);
            EXPECT_EQ(lhs.densification_info_enabled, rhs.densification_info_enabled);
            EXPECT_EQ(lhs.densification_channels, rhs.densification_channels);
            for (size_t axis = 0; axis < 3; ++axis) {
                expect_float_bits_scalar(lhs.aabb.min[axis], rhs.aabb.min[axis]);
                expect_float_bits_scalar(lhs.aabb.max[axis], rhs.aabb.max[axis]);
            }
            expect_float_bits_scalar(lhs.max_log_scale, rhs.max_log_scale);
            expect_float_bits_scalar(lhs.max_opacity, rhs.max_opacity);
            expect_float_bits_scalar(lhs.momentum_bounds.max_step_ratio_means, rhs.momentum_bounds.max_step_ratio_means);
            expect_float_bits_scalar(lhs.momentum_bounds.max_step_ratio_scale, rhs.momentum_bounds.max_step_ratio_scale);
            expect_float_bits_scalar(lhs.momentum_bounds.max_step_ratio_opacity, rhs.momentum_bounds.max_step_ratio_opacity);
            EXPECT_EQ(lhs.ids, rhs.ids);
            EXPECT_EQ(lhs.free_mask, rhs.free_mask);
            expect_float_bits(lhs.means, rhs.means);
            expect_float_bits(lhs.sh0, rhs.sh0);
            expect_float_bits(lhs.shN, rhs.shN);
            EXPECT_EQ(lhs.shN_q16, rhs.shN_q16);
            expect_float_bits(lhs.shN_bounds, rhs.shN_bounds);
            expect_float_bits(lhs.scaling, rhs.scaling);
            expect_float_bits(lhs.rotation, rhs.rotation);
            expect_float_bits(lhs.opacity, rhs.opacity);
            for (size_t group = 0; group < lhs.param_step_count.size(); ++group)
                EXPECT_EQ(lhs.param_step_count[group], rhs.param_step_count[group]);
            expect_float_bits(lhs.refine_weight_max, rhs.refine_weight_max);
            expect_float_bits(lhs.blend_peak, rhs.blend_peak);
            expect_float_bits(lhs.renders, rhs.renders);
            EXPECT_EQ(lhs.frozen_mask, rhs.frozen_mask);
            expect_float_bits(lhs.densification_info, rhs.densification_info);
            expect_float_bits(lhs.rendered_count, rhs.rendered_count);
            expect_float_bits(lhs.precomputed_edge_scores, rhs.precomputed_edge_scores);
            expect_float_bits(lhs.edge_score_sum, rhs.edge_score_sum);
            expect_float_bits(lhs.edge_view_scores, rhs.edge_view_scores);
            expect_float_bits(lhs.step_blend_peak, rhs.step_blend_peak);
            EXPECT_EQ(lhs.far_field_mask, rhs.far_field_mask);
            EXPECT_EQ(lhs.raw_support_mask, rhs.raw_support_mask);
            EXPECT_EQ(lhs.flat_class_mask, rhs.flat_class_mask);
            EXPECT_EQ(lhs.exchange_free_before_growth, rhs.exchange_free_before_growth);
            expect_float_bits(lhs.exchange_importance_sum, rhs.exchange_importance_sum);
            expect_float_bits(lhs.exchange_birth, rhs.exchange_birth);
            expect_float_bits(lhs.exchange_view_count, rhs.exchange_view_count);
            expect_float_bits(lhs.exchange_window_views, rhs.exchange_window_views);
            expect_float_bits(lhs.ray_depth_state, rhs.ray_depth_state);
            EXPECT_EQ(lhs.temporal_motion_rows, rhs.temporal_motion_rows);
            EXPECT_EQ(lhs.shn_lazy_last_step, rhs.shn_lazy_last_step);
            EXPECT_EQ(lhs.geom_lazy_last_step, rhs.geom_lazy_last_step);
            for (size_t group = 0; group < lhs.moments.size(); ++group) {
                expect_float_bits(lhs.moments[group].exp_avg, rhs.moments[group].exp_avg);
                expect_float_bits(lhs.moments[group].exp_avg_sq, rhs.moments[group].exp_avg_sq);
                EXPECT_EQ(lhs.moments[group].joint16, rhs.moments[group].joint16);
                EXPECT_EQ(lhs.moments[group].joint8, rhs.moments[group].joint8);
                expect_float_bits(lhs.moments[group].joint_bounds, rhs.moments[group].joint_bounds);
            }
        }
    }

    double train_raster_step(lfs::core::SplatData& model,
                             lfs::training::AdamOptimizer& optimizer,
                             const CameraFrustumParams& view,
                             int iteration,
                             const std::function<void()>& before_optimizer_step = {}) {
        using namespace lfs::core;
        auto rotation = Tensor::from_vector(
            {view.w2c[0], view.w2c[1], view.w2c[2],
             view.w2c[4], view.w2c[5], view.w2c[6],
             view.w2c[8], view.w2c[9], view.w2c[10]},
            {3, 3}, Device::CPU);
        auto translation = Tensor::from_vector(
            {view.w2c[3], view.w2c[7], view.w2c[11]}, {3}, Device::CPU);
        Camera camera(rotation, translation, view.fx, view.fy, view.cx, view.cy,
                      Tensor{}, Tensor{}, CameraModelType::PINHOLE, "ooc-test", "",
                      std::filesystem::path{}, view.width, view.height, iteration);
        auto background = Tensor::zeros({3}, Device::CUDA);
        optimizer.zero_grad(iteration);
        auto forward = lfs::training::fast_rasterize_forward(
            camera, model, background, 0, 0, 0, 0, false, {}, false, false);
        if (!forward)
            throw std::runtime_error(std::string(forward.error().user_message()));
        const auto image = forward->first.image.cpu().contiguous().to_vector();
        const double loss = image_loss(image);
        auto image_gradient = forward->first.image.clone();
        lfs::training::fast_rasterize_backward(
            forward->second, image_gradient, model, optimizer, {}, {},
            ::DensificationType::None, iteration, {}, {}, {}, true);
        forward->second.release_forward_context();
        if (before_optimizer_step)
            before_optimizer_step();
        optimizer.step(iteration);
        return loss;
    }

    double train_mrnf_raster_step(lfs::training::MRNF& strategy,
                                  const CameraFrustumParams& view,
                                  int iteration,
                                  OutOfCoreCoordinator* coordinator = nullptr) {
        using namespace lfs::core;
        auto& model = strategy.get_model();
        auto& optimizer = strategy.get_optimizer();
        auto rotation = Tensor::from_vector(
            {view.w2c[0], view.w2c[1], view.w2c[2],
             view.w2c[4], view.w2c[5], view.w2c[6],
             view.w2c[8], view.w2c[9], view.w2c[10]},
            {3, 3}, Device::CPU);
        auto translation = Tensor::from_vector(
            {view.w2c[3], view.w2c[7], view.w2c[11]}, {3}, Device::CPU);
        Camera camera(rotation, translation, view.fx, view.fy, view.cx, view.cy,
                      Tensor{}, Tensor{}, CameraModelType::PINHOLE, "ooc-mrnf-test", "",
                      std::filesystem::path{}, view.width, view.height, iteration);
        auto background = Tensor::zeros({3}, Device::CUDA);
        lfs::training::RenderOutput render_output;
        strategy.pre_step(iteration, render_output);
        optimizer.zero_grad(iteration);
        auto forward = lfs::training::fast_rasterize_forward(
            camera, model, background, 0, 0, 0, 0, false, {}, false, false);
        if (!forward)
            throw std::runtime_error(std::string(forward.error().user_message()));
        render_output = forward->first;
        const auto image = render_output.image.cpu().contiguous().to_vector();
        const double loss = image_loss(image);
        strategy.post_render(iteration, render_output);
        auto image_gradient = render_output.image.clone();
        lfs::training::fast_rasterize_backward(
            forward->second, image_gradient, model, optimizer, {}, {},
            ::DensificationType::MRNF, iteration, {}, {}, {}, true);
        strategy.post_backward(iteration, render_output);
        if (coordinator) {
            const auto& config = optimizer.get_config();
            coordinator->record_lr_step(LrHistoryEntry{
                .step = iteration,
                .lr_means = static_cast<float>(optimizer.get_param_lr(lfs::training::ParamType::Means)),
                .lr_sh0 = static_cast<float>(optimizer.get_param_lr(lfs::training::ParamType::Sh0)),
                .lr_shN = model.get_active_sh_degree() > 0 &&
                                  !(config.sh_warmup && iteration <= 1000)
                              ? static_cast<float>(optimizer.get_param_lr(lfs::training::ParamType::ShN))
                              : 0.0f,
                .lr_scaling = static_cast<float>(optimizer.get_param_lr(lfs::training::ParamType::Scaling)),
                .lr_rotation = static_cast<float>(optimizer.get_param_lr(lfs::training::ParamType::Rotation)),
                .lr_opacity = static_cast<float>(optimizer.get_param_lr(lfs::training::ParamType::Opacity)),
                .beta1 = config.beta1,
                .beta2 = config.beta2,
                .eps = static_cast<float>(config.eps)});
        }
        strategy.step(iteration);
        if (coordinator) {
            if (auto epoch = strategy.consume_last_decay_epoch())
                coordinator->record_decay_epoch(*epoch);
        }
        forward->second.release_forward_context();
        return loss;
    }

    std::shared_ptr<lfs::training::CameraDataset> make_test_camera_dataset(const SyntheticScene& scene) {
        std::vector<std::shared_ptr<lfs::core::Camera>> cameras;
        cameras.reserve(scene.cameras.size());
        for (size_t i = 0; i < scene.cameras.size(); ++i) {
            const auto& view = scene.cameras[i];
            auto rotation = lfs::core::Tensor::from_vector(
                {view.w2c[0], view.w2c[1], view.w2c[2],
                 view.w2c[4], view.w2c[5], view.w2c[6],
                 view.w2c[8], view.w2c[9], view.w2c[10]},
                {3, 3}, lfs::core::Device::CPU);
            auto translation = lfs::core::Tensor::from_vector(
                {view.w2c[3], view.w2c[7], view.w2c[11]}, {3}, lfs::core::Device::CPU);
            auto camera = std::make_shared<lfs::core::Camera>(
                rotation, translation, view.fx, view.fy, view.cx, view.cy,
                lfs::core::Tensor{}, lfs::core::Tensor{}, lfs::core::CameraModelType::PINHOLE,
                "ooc-mrnf-dataset", "", std::filesystem::path{}, view.width, view.height,
                static_cast<int>(i));
            camera->set_image_dimensions(view.width, view.height);
            cameras.push_back(std::move(camera));
        }
        return std::make_shared<lfs::training::CameraDataset>(
            std::move(cameras), lfs::training::DatasetConfig{});
    }

    std::vector<float> render_image(lfs::core::SplatData& model,
                                    const CameraFrustumParams& view) {
        using namespace lfs::core;
        auto rotation = Tensor::from_vector(
            {view.w2c[0], view.w2c[1], view.w2c[2],
             view.w2c[4], view.w2c[5], view.w2c[6],
             view.w2c[8], view.w2c[9], view.w2c[10]},
            {3, 3}, Device::CPU);
        auto translation = Tensor::from_vector(
            {view.w2c[3], view.w2c[7], view.w2c[11]}, {3}, Device::CPU);
        Camera camera(rotation, translation, view.fx, view.fy, view.cx, view.cy,
                      Tensor{}, Tensor{}, CameraModelType::PINHOLE, "ooc-validation", "",
                      std::filesystem::path{}, view.width, view.height, 0);
        auto background = Tensor::zeros({3}, Device::CUDA);
        auto rendered = lfs::training::fast_rasterize_forward(
            camera, model, background, 0, 0, 0, 0, false, {}, false, false);
        if (!rendered)
            throw std::runtime_error(std::string(rendered.error().user_message()));
        auto image = rendered->first.image.cpu().contiguous().to_vector();
        rendered->second.release_forward_context();
        return image;
    }

    double image_psnr(const std::vector<float>& reference, const std::vector<float>& actual) {
        if (reference.size() != actual.size())
            return -std::numeric_limits<double>::infinity();
        double mse = 0.0;
        for (size_t i = 0; i < reference.size(); ++i) {
            const double delta = static_cast<double>(reference[i]) - actual[i];
            mse += delta * delta;
        }
        mse /= static_cast<double>(reference.size());
        return mse == 0.0 ? std::numeric_limits<double>::infinity()
                          : 10.0 * std::log10(1.0 / mse);
    }

    void apply_test_decay(lfs::core::SplatData& model, size_t rows, int iteration) {
        const float train_t = static_cast<float>(iteration) / 40.f;
        lfs::training::mrnf_strategy::launch_mrnf_decay(
            model.opacity_raw().ptr<float>(), model.scaling_raw().ptr<float>(),
            nullptr, 0, 0.01f, 0.01f, train_t, rows);
    }

    std::vector<size_t> compute_morton_permutation(const std::vector<float>& means) {
        const size_t count = means.size() / 3;
        std::vector<size_t> permutation(count);
        std::iota(permutation.begin(), permutation.end(), 0);
        if (count == 0)
            return permutation;
        float lo[3]{means[0], means[1], means[2]};
        float hi[3]{means[0], means[1], means[2]};
        for (size_t i = 1; i < count; ++i)
            for (int d = 0; d < 3; ++d) {
                lo[d] = std::min(lo[d], means[i * 3 + d]);
                hi[d] = std::max(hi[d], means[i * 3 + d]);
            }
        const auto spread = [](uint32_t x) {
            uint64_t value = x & 0x3ffu;
            value = (value | (value << 16)) & 0x30000ffu;
            value = (value | (value << 8)) & 0x300f00fu;
            value = (value | (value << 4)) & 0x30c30c3u;
            value = (value | (value << 2)) & 0x9249249u;
            return value;
        };
        const auto code = [&](size_t i) {
            uint32_t q[3]{};
            for (int d = 0; d < 3; ++d)
                if (hi[d] > lo[d])
                    q[d] = static_cast<uint32_t>(std::clamp(
                        (means[i * 3 + d] - lo[d]) / (hi[d] - lo[d]) * 1023.0f, 0.0f, 1023.0f));
            return spread(q[0]) | (spread(q[1]) << 1) | (spread(q[2]) << 2);
        };
        std::stable_sort(permutation.begin(), permutation.end(),
                         [&](size_t a, size_t b) { return code(a) < code(b); });
        return permutation;
    }

    void expect_parameters_by_id(const OutOfCoreCoordinator& coordinator,
                                 std::span<const size_t> stock_row_for_id,
                                 const std::vector<float>& exported,
                                 const std::vector<float>& stock,
                                 size_t width, const char* name,
                                 double max_abs_tolerance, double rmse_tolerance) {
        ASSERT_EQ(exported.size(), stock.size());
        ASSERT_EQ(exported.size(), kGaussianCount * width);
        ASSERT_EQ(stock_row_for_id.size(), kGaussianCount);
        double sum_squared = 0.0;
        double max_abs = 0.0;
        GaussianId worst_id = kInvalidGaussianId;
        size_t worst_component = 0;
        for (GaussianId id = 0; id < kGaussianCount; ++id) {
            const auto location = coordinator.store().id_to_slot_.at(id);
            const size_t exported_row = static_cast<size_t>(location.block_id) * kBlockCapacity + location.slot;
            const size_t stock_row = stock_row_for_id[static_cast<size_t>(id)];
            for (size_t component = 0; component < width; ++component) {
                const double delta = std::abs(static_cast<double>(exported[exported_row * width + component]) -
                                              stock[stock_row * width + component]);
                if (delta > max_abs) {
                    max_abs = delta;
                    worst_id = id;
                    worst_component = component;
                }
                sum_squared += delta * delta;
            }
        }
        const double rmse = std::sqrt(sum_squared / static_cast<double>(exported.size()));
        SCOPED_TRACE(name);
        if (max_abs_tolerance > 0.0)
            EXPECT_LE(max_abs, max_abs_tolerance) << "max_abs=" << max_abs << " rmse=" << rmse
                                                  << " worst_id=" << worst_id
                                                  << " component=" << worst_component;
        EXPECT_LE(rmse, rmse_tolerance) << "max_abs=" << max_abs << " rmse=" << rmse
                                        << " worst_id=" << worst_id
                                        << " component=" << worst_component;
    }

    void expect_moment_tolerances(const OutOfCoreCoordinator& coordinator,
                                  std::span<const size_t> stock_row_for_id,
                                  lfs::training::AdamOptimizer& stock_optimizer,
                                  bool partial_working_set) {
        using namespace lfs::training;
        using joint_adam::Codec16;
        using joint_adam::Codec8;
        const std::array types{ParamType::Means, ParamType::Sh0, ParamType::ShN,
                               ParamType::Scaling, ParamType::Rotation, ParamType::Opacity};
        const std::array<size_t, 6> widths{3, 3, 9, 3, 4, 1};
        const auto packed_index = [](size_t row, size_t component, size_t group) {
            constexpr std::array<size_t, 6> cells{3, 3, 12, 3, 4, 1};
            if (group == 2)
                return (((row / 32) * (cells[group] / 4) + component / 4) * 32 + row % 32) * 4 + component % 4;
            return row * cells[group] + component;
        };
        for (size_t group = 0; group < types.size(); ++group) {
            const auto* state = stock_optimizer.get_state(types[group]);
            ASSERT_NE(state, nullptr);
            const auto stock_packed = state->exp_avg.cpu().contiguous().to_vector_uint8();
            const auto stock_bounds = state->joint_bounds.cpu().contiguous().to_vector();
            double m_squared_error = 0.0, m_squared_reference = 0.0, m_max_abs = 0.0;
            double v_squared_error = 0.0, v_squared_reference = 0.0;
            double log_s_squared_error = 0.0, log_s_squared_reference = 0.0;
            size_t count = 0;
            for (GaussianId id = 0; id < kGaussianCount; ++id) {
                const auto location = coordinator.store().id_to_slot_.find(id);
                ASSERT_NE(location, coordinator.store().id_to_slot_.end());
                const auto& block = coordinator.store().blocks[location->second.block_id];
                const auto& payload = block.moments[group];
                const uint8_t* ooc_packed = state->joint_bits == 16
                                                ? reinterpret_cast<const uint8_t*>(payload.joint16.data())
                                                : reinterpret_cast<const uint8_t*>(payload.joint8.data());
                const auto& ooc_bounds = payload.joint_bounds;
                const size_t stock_row = stock_row_for_id[static_cast<size_t>(id)];
                for (size_t component = 0; component < widths[group]; ++component) {
                    const size_t stock_cell = packed_index(stock_row, component, group);
                    const size_t ooc_cell = block.moment_index(group, location->second.slot, component);
                    const size_t stock_bound = (stock_row / 256) * 4;
                    const size_t ooc_bound = (location->second.slot / 256) * 4;
                    float stock_m = 0.f, stock_v = 0.f, stock_u = 0.f, stock_log_s = 0.f;
                    float ooc_m = 0.f, ooc_v = 0.f, ooc_u = 0.f, ooc_log_s = 0.f;
                    if (state->joint_bits == 16) {
                        Codec16::decode_g1g2(stock_packed.data(), stock_cell,
                                             stock_bounds[stock_bound], stock_bounds[stock_bound + 1],
                                             stock_bounds[stock_bound + 2], stock_bounds[stock_bound + 3], stock_m, stock_v);
                        Codec16::decode_us(stock_packed.data(), stock_cell,
                                           stock_bounds[stock_bound], stock_bounds[stock_bound + 1],
                                           stock_bounds[stock_bound + 2], stock_bounds[stock_bound + 3], stock_u, stock_log_s);
                        Codec16::decode_g1g2(ooc_packed, ooc_cell,
                                             ooc_bounds[ooc_bound], ooc_bounds[ooc_bound + 1],
                                             ooc_bounds[ooc_bound + 2], ooc_bounds[ooc_bound + 3], ooc_m, ooc_v);
                        Codec16::decode_us(ooc_packed, ooc_cell,
                                           ooc_bounds[ooc_bound], ooc_bounds[ooc_bound + 1],
                                           ooc_bounds[ooc_bound + 2], ooc_bounds[ooc_bound + 3], ooc_u, ooc_log_s);
                    } else {
                        Codec8::decode_g1g2(stock_packed.data(), stock_cell,
                                            stock_bounds[stock_bound], stock_bounds[stock_bound + 1],
                                            stock_bounds[stock_bound + 2], stock_bounds[stock_bound + 3], stock_m, stock_v);
                        Codec8::decode_us(stock_packed.data(), stock_cell,
                                          stock_bounds[stock_bound], stock_bounds[stock_bound + 1],
                                          stock_bounds[stock_bound + 2], stock_bounds[stock_bound + 3], stock_u, stock_log_s);
                        Codec8::decode_g1g2(ooc_packed, ooc_cell,
                                            ooc_bounds[ooc_bound], ooc_bounds[ooc_bound + 1],
                                            ooc_bounds[ooc_bound + 2], ooc_bounds[ooc_bound + 3], ooc_m, ooc_v);
                        Codec8::decode_us(ooc_packed, ooc_cell,
                                          ooc_bounds[ooc_bound], ooc_bounds[ooc_bound + 1],
                                          ooc_bounds[ooc_bound + 2], ooc_bounds[ooc_bound + 3], ooc_u, ooc_log_s);
                    }
                    const double dm = static_cast<double>(stock_m) - ooc_m;
                    const double dv = static_cast<double>(stock_v) - ooc_v;
                    const double ds = static_cast<double>(stock_log_s) - ooc_log_s;
                    m_max_abs = std::max(m_max_abs, std::abs(dm));
                    m_squared_error += dm * dm;
                    m_squared_reference += static_cast<double>(stock_m) * stock_m;
                    v_squared_error += dv * dv;
                    v_squared_reference += static_cast<double>(stock_v) * stock_v;
                    log_s_squared_error += ds * ds;
                    log_s_squared_reference += static_cast<double>(stock_log_s) * stock_log_s;
                    ++count;
                }
            }
            const double m_rmse = std::sqrt(m_squared_error / static_cast<double>(count));
            const double m_rel = std::sqrt(m_squared_error) /
                                 std::max(std::sqrt(m_squared_reference), 1e-12);
            const double v_rel = std::sqrt(v_squared_error) /
                                 std::max(std::sqrt(v_squared_reference), 1e-12);
            const double log_s_rel = std::sqrt(log_s_squared_error) /
                                     std::max(std::sqrt(log_s_squared_reference), 1e-12);
            SCOPED_TRACE("moment group=" + std::to_string(group));
            if (group == 2) {
                const double tolerance = partial_working_set ? 5e-2 : 2e-2;
                EXPECT_LE(m_rel, tolerance);
                EXPECT_LE(log_s_rel, tolerance);
            } else {
                EXPECT_LE(m_rmse, partial_working_set ? 1e-3 : 1e-5);
                if (!partial_working_set)
                    EXPECT_LE(m_max_abs, 1e-4);
                EXPECT_LE(v_rel, partial_working_set ? 5e-3 : 1e-4);
            }
        }
    }

    void expect_active_gradients(const OutOfCoreCoordinator& coordinator,
                                 std::span<const size_t> stock_row_for_id,
                                 lfs::training::AdamOptimizer& stock_optimizer,
                                 lfs::training::AdamOptimizer& ooc_optimizer,
                                 double max_abs_tolerance, double rel_l2_tolerance,
                                 bool require_omitted_zero, size_t camera_idx) {
        using lfs::training::ParamType;
        const std::array types{ParamType::Means, ParamType::Sh0, ParamType::ShN,
                               ParamType::Scaling, ParamType::Rotation, ParamType::Opacity};
        const std::array<size_t, 6> widths{3, 3, 9, 3, 4, 1};
        std::vector<size_t> resident_index(coordinator.store().blocks.size(),
                                           std::numeric_limits<size_t>::max());
        for (size_t i = 0; i < coordinator.resident_blocks().size(); ++i)
            resident_index[coordinator.resident_blocks()[i]] = i;
        for (size_t group = 0; group < types.size(); ++group) {
            const auto gradient_rows = [&](lfs::training::AdamOptimizer& optimizer) {
                auto gradient = optimizer.get_grad(types[group]);
                if (group != 2)
                    return gradient.cpu().contiguous().to_vector();
                const size_t rows = optimizer.get_grad(ParamType::Means).shape()[0];
                const auto rest = static_cast<uint32_t>(
                    (coordinator.store().sh_degree + 1) * (coordinator.store().sh_degree + 1) - 1);
                auto canonical = lfs::core::Tensor::zeros({rows, rest, 3}, lfs::core::Device::CUDA);
                lfs::core::undo_reorder_sh_from_swizzled(
                    gradient.ptr<float>(), canonical.ptr<float>(), rows, rest, rest);
                return canonical.cpu().contiguous().to_vector();
            };
            const auto stock = gradient_rows(stock_optimizer);
            const auto ooc = gradient_rows(ooc_optimizer);
            double squared_error = 0.0, squared_reference = 0.0, max_abs = 0.0;
            double worst_stock = 0.0, worst_ooc = 0.0;
            GaussianId worst_id = kInvalidGaussianId;
            size_t worst_block = std::numeric_limits<size_t>::max();
            for (GaussianId id = 0; id < kGaussianCount; ++id) {
                const auto location = coordinator.store().id_to_slot_.find(id);
                ASSERT_NE(location, coordinator.store().id_to_slot_.end());
                const size_t block = location->second.block_id;
                const size_t stock_row = stock_row_for_id[static_cast<size_t>(id)];
                if (resident_index[block] == std::numeric_limits<size_t>::max()) {
                    if (require_omitted_zero)
                        for (size_t c = 0; c < widths[group]; ++c)
                            EXPECT_EQ(stock[stock_row * widths[group] + c], 0.f)
                                << "omitted GaussianId=" << id << " group=" << group;
                    continue;
                }
                const size_t ooc_row = resident_index[block] * kBlockCapacity + location->second.slot;
                for (size_t c = 0; c < widths[group]; ++c) {
                    const double reference = stock[stock_row * widths[group] + c];
                    const double actual = ooc[ooc_row * widths[group] + c];
                    const double delta = std::abs(reference - actual);
                    if (delta > max_abs) {
                        max_abs = delta;
                        worst_stock = reference;
                        worst_ooc = actual;
                        worst_id = id;
                        worst_block = block;
                    }
                    squared_error += delta * delta;
                    squared_reference += reference * reference;
                }
            }
            SCOPED_TRACE("gradient group=" + std::to_string(group));
            EXPECT_LE(max_abs, max_abs_tolerance)
                << "camera_idx=" << camera_idx << " worst_id=" << worst_id
                << " worst_block=" << worst_block << " stock=" << worst_stock
                << " ooc=" << worst_ooc;
            if (rel_l2_tolerance > 0.0)
                EXPECT_LE(std::sqrt(squared_error) / std::max(std::sqrt(squared_reference), 1e-12),
                          rel_l2_tolerance);
        }
    }

    DecayEpoch test_decay_epoch(int iteration) {
        DecayEpoch epoch;
        epoch.iter = iteration;
        epoch.train_t = static_cast<float>(iteration) / 40.f;
        epoch.opacity_decay = 0.01f;
        epoch.scale_decay = 0.01f;
        return epoch;
    }
} // namespace

TEST(OutOfCoreEquivalenceContracts, BlockReductionMatchesExactLiveRows) {
    StorageBlock block(0, kBlockCapacity, 1);
    for (size_t i = 0; i < 3; ++i) {
        ASSERT_EQ(block.allocate_slot(i), i);
        block.means[i * 3] = static_cast<float>(i) - 1.f;
        block.means[i * 3 + 1] = static_cast<float>(2 * i);
        block.means[i * 3 + 2] = 4.f - static_cast<float>(i);
        block.scaling[i * 3] = -3.f + static_cast<float>(i);
        block.scaling[i * 3 + 1] = -1.f + static_cast<float>(i);
        block.scaling[i * 3 + 2] = -2.f + static_cast<float>(i);
        block.opacity[i] = -0.5f + static_cast<float>(i) * 0.25f;
    }
    block.mark_free(1);
    block.recompute_exact_bounds();
    ASSERT_EQ(block.live_count, 2);
    EXPECT_FLOAT_EQ(block.aabb.min[0], -1.f);
    EXPECT_FLOAT_EQ(block.aabb.max[0], 1.f);
    EXPECT_FLOAT_EQ(block.aabb.min[1], 0.f);
    EXPECT_FLOAT_EQ(block.aabb.max[1], 4.f);
    EXPECT_FLOAT_EQ(block.max_log_scale, 1.f);
    EXPECT_FLOAT_EQ(block.max_opacity, 0.5f);
    EXPECT_TRUE(block.validate_invariants());
}

TEST(OutOfCoreEquivalenceContracts, GeometricDriftBoundCoversSeededLRHistory) {
    std::array<LrHistoryEntry, 20> history{};
    for (size_t i = 0; i < history.size(); ++i) {
        history[i].step = static_cast<int64_t>(i + 1);
        history[i].lr_means = 1e-3f;
    }
    const auto bound = compute_geometric_drift_bound(history, 0, 20, 1.f);
    double displacement = 0.0;
    for (const auto& entry : history)
        displacement += entry.lr_means;
    EXPECT_LE(displacement, bound);
}

TEST(OutOfCoreEquivalenceContracts, SyntheticSceneIsDeterministicAndBlockAligned) {
    const auto a = make_scene();
    const auto b = make_scene();
    ASSERT_EQ(a.gaussians.means.size(), kGaussianCount * 3);
    ASSERT_EQ(a.cameras.size(), 12);
    EXPECT_EQ(a.gaussians.means, b.gaussians.means);
    EXPECT_EQ(a.gaussians.shN, b.gaussians.shN);
    EXPECT_EQ(a.cameras[0].width, 64);
    EXPECT_EQ(a.cameras[0].height, 64);
    GlobalGaussianStore store;
    store.initialize_from_host_soa(a.gaussians, 1, kBlockCapacity, ShNCodecMode::Fp32);
    ASSERT_EQ(store.blocks.size(), 8);
    for (const auto& block : store.blocks) {
        EXPECT_EQ(block.capacity, kBlockCapacity);
        EXPECT_EQ(block.live_count, kBlockCapacity);
        EXPECT_TRUE(block.validate_invariants());
    }
    EXPECT_TRUE(store.validate_all_invariants());

    std::vector<BlockVisibilityEntry> entries;
    entries.reserve(store.blocks.size());
    for (const auto& block : store.blocks) {
        BlockVisibilityEntry entry;
        entry.block_id = block.id;
        entry.capacity = static_cast<uint32_t>(block.capacity);
        entry.live_count = static_cast<uint32_t>(block.live_count);
        entry.max_log_scale_ub = block.max_log_scale;
        entry.max_opacity_ub = block.max_opacity;
        for (size_t axis = 0; axis < 3; ++axis) {
            entry.aabb_min[axis] = block.aabb.min[axis];
            entry.aabb_max[axis] = block.aabb.max[axis];
        }
        entries.push_back(entry);
    }
    const BlockDirectory directory(std::move(entries));
    const std::vector<BlockId> cluster_a{0, 1, 2, 3};
    const std::vector<BlockId> cluster_b{4, 5, 6, 7};
    const std::vector<BlockId> all_blocks{0, 1, 2, 3, 4, 5, 6, 7};
    const auto select_visible = [&](std::span<const CameraFrustumParams> cameras, size_t budget) {
        SelectorOptions options;
        options.budget_blocks = budget;
        return WorkingSetSelector::select_for_window(directory, cameras, options);
    };
    for (size_t i = 0; i < 5; ++i) {
        auto visible = select_visible(std::span<const CameraFrustumParams>(&a.cameras[i], 1), 8);
        ASSERT_TRUE(visible) << visible.error();
        EXPECT_EQ(visible->visible, cluster_a) << "camera=" << i;
    }
    for (size_t i = 5; i < 10; ++i) {
        auto visible = select_visible(std::span<const CameraFrustumParams>(&a.cameras[i], 1), 8);
        ASSERT_TRUE(visible) << visible.error();
        EXPECT_EQ(visible->visible, cluster_b) << "camera=" << i;
    }
    auto bridge_a = select_visible(std::span<const CameraFrustumParams>(&a.cameras[10], 1), 4);
    ASSERT_TRUE(bridge_a) << bridge_a.error();
    EXPECT_EQ(bridge_a->visible, cluster_a);
    auto bridge_b = select_visible(std::span<const CameraFrustumParams>(&a.cameras[11], 1), 4);
    ASSERT_TRUE(bridge_b) << bridge_b.error();
    EXPECT_EQ(bridge_b->visible, cluster_b);
    auto bridge = select_visible(std::span<const CameraFrustumParams>(a.cameras.data() + 10, 2), 8);
    ASSERT_TRUE(bridge) << bridge.error();
    EXPECT_GT(bridge->visible.size(), 4);
    EXPECT_EQ(bridge->visible, all_blocks);
    auto full_window = select_visible(a.cameras, 8);
    ASSERT_TRUE(full_window) << full_window.error();
    EXPECT_EQ(full_window->visible, all_blocks);
}

TEST(OutOfCoreEquivalenceContracts, CodecRoundTripsAndCheckpointsBothMomentModes) {
    using lfs::training::joint_adam::Codec16;
    using lfs::training::joint_adam::Codec8;
    using ShCodec16 = lfs::training::sh_value::Codec16;
    const std::array<float, 5> sh_values{-3.f, -1.25f, 0.f, 2.5f, 7.f};
    float sh_bounds[2]{};
    ShCodec16::reduce_bounds(sh_values.data(), sh_values.size(), sh_bounds);
    std::array<uint16_t, sh_values.size()> sh_packed{};
    for (size_t i = 0; i < sh_values.size(); ++i)
        sh_packed[i] = ShCodec16::encode(sh_values[i], sh_bounds[0], sh_bounds[1]);
    EXPECT_FLOAT_EQ(ShCodec16::decode(sh_packed.front(), sh_bounds[0], sh_bounds[1]), sh_values.front());
    EXPECT_FLOAT_EQ(ShCodec16::decode(sh_packed.back(), sh_bounds[0], sh_bounds[1]), sh_values.back());

    auto check_moment_codec = [](auto codec) {
        using Codec = decltype(codec);
        constexpr size_t n = 5;
        std::array<float, n> m{-0.4f, -0.1f, 0.f, 0.3f, 0.8f};
        std::array<float, n> v{0.02f, 0.01f, 0.f, 0.04f, 0.09f};
        float bounds[4]{};
        Codec::reduce_bounds(m.data(), v.data(), n, bounds);
        std::array<uint8_t, n * Codec::kBytesPerCell> packed{};
        for (size_t i = 0; i < n; ++i)
            Codec::encode_g1g2(packed.data(), i, m[i], v[i], bounds[0], bounds[1], bounds[2], bounds[3]);
        std::array<uint8_t, n * Codec::kBytesPerCell> restored{};
        for (size_t i = 0; i < n; ++i) {
            float decoded_m = 0.f, decoded_v = 0.f;
            Codec::decode_g1g2(packed.data(), i, bounds[0], bounds[1], bounds[2], bounds[3], decoded_m, decoded_v);
            Codec::encode_g1g2(restored.data(), i, decoded_m, decoded_v, bounds[0], bounds[1], bounds[2], bounds[3]);
        }
        EXPECT_EQ(packed, restored);
    };
    check_moment_codec(Codec16{});
    check_moment_codec(Codec8{});

    auto scene = make_scene();
    for (const auto mode : {MomentCodecMode::Joint16, MomentCodecMode::Joint8}) {
        GlobalGaussianStore store;
        store.initialize_from_host_soa(scene.gaussians, 1, kBlockCapacity, ShNCodecMode::Q16, mode);
        auto& payload = store.blocks.front();
        payload.rendered_count.resize(kBlockCapacity, 1.25f);
        payload.precomputed_edge_scores.resize(kBlockCapacity, 2.5f);
        payload.edge_score_sum.resize(kBlockCapacity, 3.75f);
        payload.edge_view_scores.resize(kBlockCapacity, 4.5f);
        payload.step_blend_peak.resize(kBlockCapacity, 5.25f);
        payload.far_field_mask.resize(kBlockCapacity, 1);
        payload.raw_support_mask.resize(kBlockCapacity, 0);
        payload.flat_class_mask.resize(kBlockCapacity, 1);
        payload.exchange_free_before_growth.resize(kBlockCapacity, 0);
        payload.exchange_importance_sum.resize(kBlockCapacity, 6.5f);
        payload.exchange_birth.resize(kBlockCapacity, 7.75f);
        payload.exchange_view_count.resize(kBlockCapacity, 8.25f);
        payload.exchange_window_views.resize(kBlockCapacity, 9.5f);
        payload.ray_depth_state.resize(kBlockCapacity * 3, 10.25f);
        payload.enable_refine_weight();
        std::fill(payload.refine_weight_max.begin(), payload.refine_weight_max.end(), 11.5f);
        for (size_t i = 0; i < payload.temporal_motion_rows.size(); ++i)
            payload.temporal_motion_rows[i].resize(kBlockCapacity * 2, static_cast<int32_t>(i + 1));
        payload.shn_lazy_last_step.resize(kBlockCapacity, 17);
        payload.geom_lazy_last_step.resize(kBlockCapacity, 19);
        const auto expected_ids = store.blocks.front().ids;
        const auto path = checkpoint_path();
        ASSERT_TRUE(ExternalStoreCheckpoint::save(store, path));
        auto loaded = ExternalStoreCheckpoint::load(path);
        ASSERT_TRUE(loaded) << loaded.error();
        ASSERT_EQ(loaded->blocks.size(), store.blocks.size());
        for (size_t i = 0; i < store.blocks.size(); ++i) {
            EXPECT_EQ(loaded->blocks[i].shN_q16, store.blocks[i].shN_q16);
            EXPECT_EQ(loaded->blocks[i].shN_bounds, store.blocks[i].shN_bounds);
            EXPECT_EQ(loaded->blocks[i].moments[0].joint16, store.blocks[i].moments[0].joint16);
            EXPECT_EQ(loaded->blocks[i].moments[0].joint8, store.blocks[i].moments[0].joint8);
            EXPECT_EQ(loaded->blocks[i].free_mask, store.blocks[i].free_mask);
        }
        EXPECT_EQ(loaded->blocks.front().ids, expected_ids);
        EXPECT_EQ(loaded->next_gaussian_id_, store.next_gaussian_id_);
        EXPECT_TRUE(loaded->validate_all_invariants());
        std::filesystem::remove_all(path);
    }
}

TEST(OutOfCoreEquivalenceContracts, CoordinatorRelocationCheckpointAndExportSmoke) {
    auto scene = make_scene();
    auto& gaussians = scene.gaussians;
    for (auto* values : {&gaussians.means, &gaussians.sh0, &gaussians.shN, &gaussians.scaling,
                         &gaussians.rotation, &gaussians.opacity}) {
        const auto initial = *values;
        values->reserve(initial.size() * 4);
        for (int copy = 1; copy < 4; ++copy)
            values->insert(values->end(), initial.begin(), initial.end());
    }
    auto model = make_gpu_model(gaussians);
    lfs::training::AdamConfig adam_config;
    adam_config.initial_capacity = 4 * kGaussianCount;
    lfs::training::AdamOptimizer optimizer(model, adam_config);
    OutOfCoreConfig config;
    config.enabled = true;
    config.block_capacity = kDefaultBlockCapacity;
    config.working_set_budget_blocks = 4;
    OutOfCoreCoordinator coordinator(config);
    ASSERT_TRUE(coordinator.initialize(model, optimizer));
    ASSERT_EQ(coordinator.store().blocks.size(), 4);
    EXPECT_FALSE(coordinator.allow_working_set_compaction());
    auto window = coordinator.prepare_window(scene.cameras, 0, model, optimizer);
    ASSERT_TRUE(window) << window.error();
    ASSERT_TRUE(coordinator.commit_all_resident(0, model, optimizer));
    const auto path = checkpoint_path();
    ASSERT_TRUE(coordinator.save_checkpoint(path));
    OutOfCoreCoordinator resumed(config);
    ASSERT_TRUE(resumed.load_checkpoint(path));
    ASSERT_TRUE(resumed.export_full_model_to_gpu(0, model, optimizer));
    EXPECT_TRUE(resumed.store().validate_all_invariants());
    std::filesystem::remove_all(path);
}

TEST(OutOfCoreEquivalenceContracts, ModeC_TopologyParityAndBudgetAdmission) {
    auto scene = make_scene();
    auto model = make_gpu_model(scene.gaussians);
    lfs::training::AdamConfig adam_config;
    adam_config.initial_capacity = kGaussianCount;
    lfs::training::AdamOptimizer optimizer(model, adam_config);
    OutOfCoreConfig config;
    config.enabled = true;
    config.block_capacity = kBlockCapacity;
    config.working_set_budget_blocks = 6;
    OutOfCoreCoordinator coordinator(config);
    ASSERT_TRUE(coordinator.initialize(model, optimizer));
    EXPECT_FALSE(coordinator.allow_working_set_compaction());
    const auto& frustum = scene.cameras.front();
    const size_t visible_blocks = coordinator.visible_blocks_for_camera(frustum).size();
    ASSERT_GT(visible_blocks, 0u);
    ASSERT_LT(visible_blocks, config.working_set_budget_blocks);
    ASSERT_TRUE(coordinator.prepare_window(std::span(&frustum, 1), 0, model, optimizer));
    EXPECT_LE(coordinator.resident_blocks().size(), config.working_set_budget_blocks);

    size_t reference_live = kGaussianCount;
    size_t reference_capacity = kGaussianCount;
    size_t reference_free = reference_capacity - reference_live;
    auto count_free_slots = [&] {
        size_t count = 0;
        for (const auto& block : coordinator.store().blocks)
            count += static_cast<size_t>(std::count(block.free_mask.begin(), block.free_mask.end(), uint8_t{1}));
        return count;
    };
    ASSERT_FALSE(coordinator.resident_blocks().empty());
    const auto block_id = coordinator.resident_blocks().front();
    const auto old_id = coordinator.store().blocks[block_id].ids.front();
    const uint32_t row = 0;
    coordinator.on_soft_delete(std::span(&row, 1));
    --reference_live;
    ++reference_free;
    EXPECT_EQ(coordinator.store().id_to_slot_.size(), reference_live);
    EXPECT_EQ(count_free_slots(), reference_free);
    EXPECT_EQ(coordinator.store().blocks[block_id].free_mask.front(), 1);
    coordinator.on_reuse_free_slots(std::span(&row, 1));
    ++reference_live;
    --reference_free;
    const auto reused_id = coordinator.store().blocks[block_id].ids.front();
    EXPECT_NE(reused_id, old_id);
    EXPECT_EQ(coordinator.store().id_to_slot_.size(), reference_live);
    EXPECT_EQ(count_free_slots(), reference_free);
    EXPECT_EQ(coordinator.store().id_to_slot_.at(reused_id).block_id, block_id);
    const size_t resident_blocks = coordinator.resident_blocks().size();
    const size_t spare_rows = (config.working_set_budget_blocks - resident_blocks) * config.block_capacity;
    const size_t requested = spare_rows + config.block_capacity;
    const size_t expected_admitted = std::min(requested, spare_rows);
    const size_t admitted = coordinator.admit_growth(requested);
    EXPECT_GT(expected_admitted, 0);
    EXPECT_LT(expected_admitted, requested);
    EXPECT_EQ(admitted, expected_admitted);
    const size_t additional_rows = admitted > reference_free ? admitted - reference_free : 0;
    const size_t reserved_blocks =
        (additional_rows + config.block_capacity - 1) / config.block_capacity;
    reference_capacity += reserved_blocks * config.block_capacity;
    reference_free += reserved_blocks * config.block_capacity;
    EXPECT_EQ(coordinator.store().blocks.size(), reference_capacity / config.block_capacity);
    const size_t old_rows = coordinator.resident_blocks().size() * config.block_capacity;
    const size_t new_rows = old_rows + admitted;
    const size_t target_residents = (new_rows + config.block_capacity - 1) / config.block_capacity;
    const size_t appended_blocks = target_residents > coordinator.resident_blocks().size()
                                       ? target_residents - coordinator.resident_blocks().size()
                                       : 0;
    EXPECT_EQ(appended_blocks, reserved_blocks);
    coordinator.on_append(old_rows, new_rows);
    reference_free -= admitted;
    reference_live += admitted;
    EXPECT_EQ(coordinator.store().id_to_slot_.size(), reference_live);
    EXPECT_EQ(coordinator.store().blocks.size() * config.block_capacity, reference_capacity);
    EXPECT_EQ(count_free_slots(), reference_free);
    EXPECT_EQ(coordinator.store().blocks.size(), reference_capacity / config.block_capacity);
    EXPECT_LE(coordinator.resident_blocks().size(), config.working_set_budget_blocks);

    std::vector<BlockId> ids;
    for (const auto& block : coordinator.store().blocks)
        ids.push_back(block.id);
    std::sort(ids.begin(), ids.end());
    EXPECT_EQ(std::adjacent_find(ids.begin(), ids.end()), ids.end());
}
TEST(OutOfCoreEquivalenceContracts, ModeC_MrnfRefinementTopologyParity) {
    struct StockTopologyHook final : ITopologyHook {
        explicit StockTopologyHook(size_t rows) : next_id(rows), row_ids(rows) {
            std::iota(row_ids.begin(), row_ids.end(), GaussianId{0});
        }
        size_t admitted = 0;
        size_t deleted = 0;
        size_t reused = 0;
        size_t appended = 0;
        GaussianId next_id = 0;
        std::vector<GaussianId> row_ids;
        bool allow_working_set_compaction() const override { return false; }
        size_t admit_growth(size_t requested) override {
            admitted += requested;
            return requested;
        }
        void on_soft_delete(std::span<const uint32_t> rows) override {
            deleted += rows.size();
            for (const auto row : rows)
                row_ids[row] = kInvalidGaussianId;
        }
        void on_reuse_free_slots(std::span<const uint32_t> rows) override {
            reused += rows.size();
            for (const auto row : rows)
                row_ids[row] = next_id++;
        }
        void on_append(size_t old_rows, size_t new_rows) override {
            appended += new_rows - old_rows;
            row_ids.resize(new_rows, kInvalidGaussianId);
            for (size_t row = old_rows; row < new_rows; ++row)
                row_ids[row] = next_id++;
        }
    };
    struct QuantReset {
        ~QuantReset() { lfs::training::sh_value::set_sh_value_quant_enabled_for_testing(std::nullopt); }
    } quant_reset;

    auto scene = make_scene();
    const auto camera_dataset = make_test_camera_dataset(scene);
    scene.gaussians.opacity[0] = -10.f;
    const auto camera = scene.cameras.front();
    for (const auto mode : {ShNCodecMode::Fp32, ShNCodecMode::Q16}) {
        lfs::training::sh_value::set_sh_value_quant_enabled_for_testing(mode == ShNCodecMode::Q16);
        auto stock_model = make_gpu_model(scene.gaussians);
        auto ooc_model = make_gpu_model(scene.gaussians);
        lfs::core::param::OptimizationParameters params =
            lfs::core::param::OptimizationParameters::mrnf_defaults();
        params.iterations = 160;
        params.start_refine = 20;
        params.refine_every = 40;
        params.stop_refine = 150;
        params.max_cap = 16384;
        params.grow_fraction = 1.f;
        params.grow_until_iter = 150;
        params.means_noise_weight = 0.f;
        params.prune_opacity = 0.05f;
        params.use_edge_map = false;
        lfs::training::MRNF stock_mrnf(stock_model);
        lfs::training::MRNF ooc_mrnf(ooc_model);
        StockTopologyHook stock_hook(kGaussianCount);
        stock_mrnf.set_topology_hook(&stock_hook);
        stock_mrnf.set_training_dataset(camera_dataset);
        ooc_mrnf.set_training_dataset(camera_dataset);
        OutOfCoreConfig config;
        config.enabled = true;
        // The working-set capacity must cover MRNF's full 16384-row max_cap.
        config.block_capacity = 2 * kBlockCapacity;
        config.working_set_budget_blocks = 16;
        OutOfCoreCoordinator coordinator(config);
        ooc_mrnf.set_topology_hook(&coordinator);
        stock_mrnf.initialize(params);
        ooc_mrnf.initialize(params);
        stock_mrnf.get_optimizer().set_lazy_adam_enabled(false);
        auto row_views = ooc_mrnf.get_ooc_row_views();
        ASSERT_TRUE(coordinator.initialize(ooc_model, ooc_mrnf.get_optimizer(), &row_views));
        EXPECT_FALSE(coordinator.allow_working_set_compaction());
        EXPECT_FALSE(stock_mrnf.is_refining(2));
        EXPECT_FALSE(ooc_mrnf.is_refining(2));
        EXPECT_TRUE(stock_mrnf.is_refining(40));
        EXPECT_TRUE(ooc_mrnf.is_refining(40));

        size_t initial_store_live = 0;
        size_t previous_topology_events = 0;
        for (const auto& block : coordinator.store().blocks)
            initial_store_live += block.live_count;
        const size_t initial_block_count = coordinator.store().blocks.size();
        ASSERT_EQ(initial_store_live, kGaussianCount);
        const auto initial_image = render_image(stock_model, camera);
        for (int iter = 1; iter <= 160; ++iter) {
            row_views = ooc_mrnf.get_ooc_row_views();
            const std::span<const CameraFrustumParams> window(scene.cameras);
            auto prepared = coordinator.prepare_window(window, iter - 1, ooc_model,
                                                       ooc_mrnf.get_optimizer(), &row_views);
            ASSERT_TRUE(prepared) << prepared.error();
            const auto& training_camera = scene.cameras[static_cast<size_t>(iter - 1) % scene.cameras.size()];
            const double stock_step_loss = train_mrnf_raster_step(stock_mrnf, training_camera, iter);
            const double ooc_step_loss = train_mrnf_raster_step(ooc_mrnf, training_camera, iter, &coordinator);
            if (iter == 160) {
                const double relative_loss = std::abs(stock_step_loss - ooc_step_loss) /
                                             std::max(std::abs(stock_step_loss), 1e-12);
                EXPECT_LE(relative_loss, 0.02);
            }
            if (iter == 40 || iter == 80 || iter == 120) {
                const size_t topology_events = stock_hook.deleted + stock_hook.reused + stock_hook.appended;
                EXPECT_GT(topology_events, previous_topology_events)
                    << "refinement at step " << iter << " made no topology change";
                previous_topology_events = topology_events;
                row_views = ooc_mrnf.get_ooc_row_views();
                ASSERT_TRUE(coordinator.commit_all_resident(iter, ooc_model,
                                                            ooc_mrnf.get_optimizer(), &row_views));
                const auto offloaded = coordinator.prepare_window(
                    std::span<const CameraFrustumParams>{}, iter, ooc_model,
                    ooc_mrnf.get_optimizer(), &row_views);
                ASSERT_TRUE(offloaded) << offloaded.error();
                EXPECT_TRUE(coordinator.resident_blocks().empty());
                row_views = ooc_mrnf.get_ooc_row_views();
                const auto reloaded = coordinator.prepare_window(
                    window, iter, ooc_model, ooc_mrnf.get_optimizer(), &row_views);
                ASSERT_TRUE(reloaded) << reloaded.error();
            }
        }
        row_views = ooc_mrnf.get_ooc_row_views();
        const auto exported = coordinator.export_full_model_to_gpu(
            160, ooc_model, ooc_mrnf.get_optimizer(), &row_views);
        ASSERT_TRUE(exported) << (exported ? "" : exported.error());

        auto count_model_live = [](const lfs::core::SplatData& model) {
            if (!model.has_deleted_mask())
                return static_cast<size_t>(model.size());
            return static_cast<size_t>((model.deleted().logical_not()).count_nonzero());
        };
        auto count_store_live = [](const OutOfCoreCoordinator& c) {
            size_t count = 0;
            for (const auto& block : c.store().blocks)
                count += block.live_count;
            return count;
        };
        auto count_store_free = [](const OutOfCoreCoordinator& c) {
            size_t count = 0;
            for (const auto& block : c.store().blocks)
                count += static_cast<size_t>(std::count(block.free_mask.begin(), block.free_mask.end(), uint8_t{1}));
            return count;
        };
        const size_t stock_live = count_model_live(stock_model);
        const size_t ooc_live = count_model_live(ooc_model);
        EXPECT_GT(stock_hook.deleted, 0u) << "MRNF refinement did not soft-delete pruned rows";
        EXPECT_GT(stock_hook.deleted + stock_hook.reused + stock_hook.appended, 0u);
        EXPECT_GT(stock_hook.reused, 0u);
        EXPECT_GT(stock_hook.admitted, 0u);
        EXPECT_GT(stock_hook.appended, 0u);
        EXPECT_GT(coordinator.store().blocks.size(), initial_block_count);
        EXPECT_GT(ooc_model.size(), kGaussianCount);
        EXPECT_EQ(coordinator.store().id_to_slot_.count(0), 0u) << "retired GaussianId 0";
        EXPECT_EQ(ooc_live, count_store_live(coordinator));
        EXPECT_EQ(coordinator.store().id_to_slot_.size(), ooc_live);
        EXPECT_LE(std::abs(static_cast<double>(stock_live) - static_cast<double>(ooc_live)) /
                      static_cast<double>(std::max<size_t>(stock_live, 1)),
                  0.05);
        const size_t ooc_deleted = ooc_model.has_deleted_mask()
                                       ? static_cast<size_t>(ooc_model.deleted().count_nonzero())
                                       : 0;
        EXPECT_LE(ooc_deleted, count_store_free(coordinator));
        EXPECT_FALSE(coordinator.allow_working_set_compaction());

        const auto stock_image = render_image(stock_model, camera);
        const auto ooc_image = render_image(ooc_model, camera);
        ASSERT_EQ(stock_image.size(), ooc_image.size());
        const double stock_psnr = image_psnr(initial_image, stock_image);
        const double ooc_psnr = image_psnr(initial_image, ooc_image);
        ASSERT_TRUE(std::isfinite(stock_psnr));
        ASSERT_TRUE(std::isfinite(ooc_psnr));
        EXPECT_LE(std::abs(stock_psnr - ooc_psnr), 0.25);

        constexpr size_t kMaxGlobalGaussians = kGaussianCount;
        auto capped_model = make_gpu_model(scene.gaussians);
        auto capped_params = params;
        capped_params.max_cap = static_cast<int>(kMaxGlobalGaussians + 1);
        lfs::training::MRNF capped_mrnf(capped_model);
        OutOfCoreConfig capped_config = config;
        capped_config.working_set_budget_blocks = 4;
        OutOfCoreCoordinator capped_coordinator(capped_config);
        capped_mrnf.set_topology_hook(&capped_coordinator);
        capped_mrnf.set_training_dataset(camera_dataset);
        capped_mrnf.initialize(capped_params);
        auto capped_views = capped_mrnf.get_ooc_row_views();
        ASSERT_TRUE(capped_coordinator.initialize(capped_model, capped_mrnf.get_optimizer(), &capped_views));
        for (int iter = 1; iter <= 160; ++iter) {
            capped_views = capped_mrnf.get_ooc_row_views();
            auto prepared = capped_coordinator.prepare_window(std::span(&camera, 1), iter - 1,
                                                              capped_model, capped_mrnf.get_optimizer(),
                                                              &capped_views);
            ASSERT_TRUE(prepared) << prepared.error();
            train_mrnf_raster_step(capped_mrnf, camera, iter, &capped_coordinator);
            if (iter == 40 || iter == 80 || iter == 120) {
                capped_views = capped_mrnf.get_ooc_row_views();
                ASSERT_TRUE(capped_coordinator.commit_all_resident(iter, capped_model,
                                                                   capped_mrnf.get_optimizer(), &capped_views));
                const auto offloaded = capped_coordinator.prepare_window(
                    std::span<const CameraFrustumParams>{}, iter, capped_model,
                    capped_mrnf.get_optimizer(), &capped_views);
                ASSERT_TRUE(offloaded) << offloaded.error();
                EXPECT_TRUE(capped_coordinator.resident_blocks().empty());
                capped_views = capped_mrnf.get_ooc_row_views();
                const auto reloaded = capped_coordinator.prepare_window(
                    std::span(&camera, 1), iter, capped_model,
                    capped_mrnf.get_optimizer(), &capped_views);
                ASSERT_TRUE(reloaded) << reloaded.error();
            }
        }
        capped_views = capped_mrnf.get_ooc_row_views();
        ASSERT_TRUE(capped_coordinator.export_full_model_to_gpu(160, capped_model,
                                                                capped_mrnf.get_optimizer(), &capped_views));
        EXPECT_LE(count_store_live(capped_coordinator), kMaxGlobalGaussians + 1);
        EXPECT_LE(capped_coordinator.store().blocks.size(),
                  (kMaxGlobalGaussians + 1 + capped_config.block_capacity - 1) /
                      capped_config.block_capacity);
        EXPECT_FALSE(capped_coordinator.allow_working_set_compaction());
    }
}

TEST(OutOfCoreEquivalenceContracts, ProductionCapacityCheckpointRoundTrip) {
    auto scene = make_scene();
    auto& gaussians = scene.gaussians;
    for (auto* values : {&gaussians.means, &gaussians.sh0, &gaussians.shN, &gaussians.scaling,
                         &gaussians.rotation, &gaussians.opacity}) {
        const auto initial = *values;
        values->reserve(initial.size() * 4);
        for (int copy = 1; copy < 4; ++copy)
            values->insert(values->end(), initial.begin(), initial.end());
    }
    GlobalGaussianStore store;
    store.initialize_from_host_soa(gaussians, 1, kDefaultBlockCapacity, ShNCodecMode::Fp32,
                                   MomentCodecMode::Joint16);
    ASSERT_EQ(store.blocks.size(), 4);
    for (const auto& block : store.blocks) {
        EXPECT_EQ(block.capacity, kDefaultBlockCapacity);
        EXPECT_EQ(block.live_count, kDefaultBlockCapacity);
    }
    const auto path = checkpoint_path();
    ASSERT_TRUE(ExternalStoreCheckpoint::save(store, path));
    auto loaded = ExternalStoreCheckpoint::load(path);
    ASSERT_TRUE(loaded) << loaded.error();
    ASSERT_EQ(loaded->blocks.size(), 4);
    EXPECT_EQ(loaded->blocks.front().means, store.blocks.front().means);
    EXPECT_EQ(loaded->blocks.front().ids, store.blocks.front().ids);
    std::filesystem::remove_all(path);
}

TEST(OutOfCoreEquivalenceContracts, LazyCatchupMicroOracle) {
    const std::array<size_t, 6> widths{3, 3, 9, 3, 4, 1};
    std::array<std::vector<float>, 6> params, means, variances;
    for (size_t g = 0; g < 6; ++g) {
        params[g].assign(widths[g], g == 5 ? -1.f : .25f);
        means[g].assign(widths[g], .1f);
        variances[g].assign(widths[g], .04f);
    }
    params[0] = {1.f, 2.f, 3.f};
    params[1] = {1.f, 2.f, 3.f};
    params[2].assign(9, .5f);
    params[3].assign(3, -2.f);
    params[4] = {1.f, 0.f, 0.f, 0.f};
    std::vector<LrHistoryEntry> history;
    for (int64_t t = 100; t < 150; ++t) {
        LrHistoryEntry e;
        e.step = t;
        e.lr_means = e.lr_sh0 = e.lr_scaling = e.lr_rotation = e.lr_opacity = .001f;
        e.lr_shN = t < 120 ? 0.f : .001f;
        e.beta1 = .9f;
        e.beta2 = .99f;
        e.eps = 1e-6f;
        history.push_back(e);
    }
    DecayEpoch skipped;
    skipped.iter = 60;
    skipped.opacity_decay = .2f;
    DecayEpoch applied;
    applied.iter = 140;
    applied.opacity_decay = .1f;
    const std::array epochs{skipped, applied};
    auto sigmoid = [](float x) { return 1.f / (1.f + std::exp(-x)); };
    auto logit = [](float x) {x=std::clamp(x,1e-12f,1.f-1e-7f); return std::log(x/(1.f-x)); };
    for (bool rendered_only : {true, false}) {
        auto expected = params;
        auto m = means;
        auto v = variances;
        std::array<int64_t, 6> counts{3, 4, 5, 6, 7, 8};
        std::array<float*, 6> dp{}, dm{}, dv{};
        uint8_t* d_free = nullptr;
        float* d_renders = nullptr;
        const uint8_t free_mask = 0;
        const float renders = 3.f;
        ASSERT_EQ(cudaMalloc(&d_free, 1), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_renders, sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_free, &free_mask, 1, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_renders, &renders, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        LazyCatchupParams p;
        for (size_t g = 0; g < 6; ++g) {
            ASSERT_EQ(cudaMalloc(&dp[g], widths[g] * sizeof(float)), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&dm[g], widths[g] * sizeof(float)), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&dv[g], widths[g] * sizeof(float)), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(dp[g], params[g].data(), widths[g] * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(dm[g], means[g].data(), widths[g] * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(dv[g], variances[g].data(), widths[g] * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
            p.params[g] = dp[g];
            p.exp_avg[g] = dm[g];
            p.exp_avg_sq[g] = dv[g];
            p.elements_per_row[g] = widths[g];
            p.param_step_count[g] = counts[g];
        }
        p.free_mask = d_free;
        p.renders = d_renders;
        p.num_rows = 1;
        p.last_step = 100;
        p.current_step = 150;
        auto local_epochs = epochs;
        local_epochs[1].opacity_decay_rendered_only = rendered_only;
        // CPU float32 oracle: decay at 140 precedes that tick's Adam update.
        float shn_global_step = params[2][0];
        float shn_global_m = means[2][0], shn_global_v = variances[2][0];
        for (const auto& e : history) {
            if (e.step == 140 && !rendered_only)
                expected[5][0] = logit(sigmoid(expected[5][0]) - .1f);
            const float rate[]{e.lr_means, e.lr_sh0, e.lr_shN, e.lr_scaling, e.lr_rotation, e.lr_opacity};
            for (size_t g = 0; g < 6; ++g)
                if (rate[g] > 0.f) {
                    const int64_t count = ++counts[g];
                    const float bc1 = 1.f - std::pow(e.beta1, float(count)), bc2 = 1.f - std::pow(e.beta2, float(count));
                    for (size_t j = 0; j < widths[g]; ++j) {
                        m[g][j] *= e.beta1;
                        v[g][j] *= e.beta2;
                        expected[g][j] -= rate[g] * (m[g][j] / bc1) / (std::sqrt(v[g][j] / bc2) + e.eps);
                    }
                    if (g == 2) {
                        shn_global_m *= e.beta1;
                        shn_global_v *= e.beta2;
                        const float t = static_cast<float>(e.step);
                        const float global_bc1 = 1.f - std::pow(e.beta1, t);
                        const float global_bc2 = 1.f - std::pow(e.beta2, t);
                        shn_global_step -= rate[g] * (shn_global_m / global_bc1) /
                                           (std::sqrt(shn_global_v / global_bc2) + e.eps);
                    }
                }
        }
        launch_ooc_lazy_catchup(p, history, local_epochs);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        for (size_t g = 0; g < 6; ++g) {
            std::vector<float> actual(widths[g]);
            ASSERT_EQ(cudaMemcpy(actual.data(), dp[g], widths[g] * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
            for (size_t j = 0; j < widths[g]; ++j)
                EXPECT_NEAR(actual[j], expected[g][j], 3e-6f) << "g=" << g << " cell=" << j;
            if (g == 2) {
                EXPECT_NEAR(actual[0], expected[g][0], 1e-5f);
                EXPECT_GT(std::abs(actual[0] - shn_global_step), 1e-5f);
            }
            EXPECT_EQ(p.param_step_count[g], int64_t(g + 3));
            cudaFree(dp[g]);
            cudaFree(dm[g]);
            cudaFree(dv[g]);
        }
        EXPECT_EQ(cudaFree(d_free), cudaSuccess);
        EXPECT_EQ(cudaFree(d_renders), cudaSuccess);
        if (rendered_only)
            EXPECT_NE(expected[5][0], -1.f);
    }
}

TEST(OutOfCoreEquivalenceContracts, ModeA_FullResidencyRelocation) {
    auto scene = make_scene();
    const std::span<const CameraFrustumParams> full_window(scene.cameras.data(), scene.cameras.size());
    ASSERT_EQ(full_window.size(), 12);
    const auto stock_row_for_id = compute_morton_permutation(scene.gaussians.means);
    for (size_t row = 0; row < kGaussianCount; ++row)
        ASSERT_EQ(stock_row_for_id[row], row);
    auto ac = make_test_adam_config();
    // Keep every cluster visible for the full-residency relocation oracle.
    ac.param_lrs["opacity"] = 1e-3;
    OutOfCoreConfig cfg;
    cfg.enabled = true;
    cfg.block_capacity = kBlockCapacity;
    cfg.working_set_budget_blocks = 8;
    for (auto mode : {ShNCodecMode::Fp32, ShNCodecMode::Q16}) {
        for (const int relocation_every : {1, 5}) {
            auto model = make_gpu_model(scene.gaussians), ref = make_gpu_model(scene.gaussians);
            if (mode == ShNCodecMode::Q16) {
                ASSERT_TRUE(model.apply_shN_value_quant());
                ASSERT_TRUE(ref.apply_shN_value_quant());
            }
            auto validation_target = render_image(ref, scene.cameras.back());
            for (auto& pixel : validation_target)
                pixel *= 0.9f;
            lfs::training::AdamOptimizer opt(model, ac), refopt(ref, ac);
            refopt.set_lazy_adam_enabled(false);
            OutOfCoreCoordinator c(cfg);
            ASSERT_TRUE(c.initialize(model, opt));
            for (size_t id = 0; id < kGaussianCount; ++id) {
                const auto location = c.store().id_to_slot_.at(id);
                ASSERT_EQ(static_cast<size_t>(location.block_id) * c.store().block_capacity + location.slot, id);
            }
            for (int step = 0; step < 25; ++step) {
                const auto e = test_lr_history(step + 1, ac);
                ASSERT_TRUE(c.prepare_window(full_window, step, model, opt));
                const auto decay = test_decay_epoch(step + 1);
                const auto decay_stock = [&] { apply_test_decay(ref, kGaussianCount, step + 1); };
                const auto& camera = scene.cameras[static_cast<size_t>(step) % scene.cameras.size()];
                const double ooc_loss = train_raster_step(
                    model, opt, camera, step + 1,
                    [&] { apply_test_decay(model, kGaussianCount, step + 1); });
                const double stock_loss = train_raster_step(
                    ref, refopt, camera, step + 1, decay_stock);
                EXPECT_LE(std::abs(ooc_loss - stock_loss), 1e-5);
                EXPECT_LE(std::abs(ooc_loss - stock_loss) / std::max(std::abs(stock_loss), 1e-12), 1e-4);
                SCOPED_TRACE("Mode A codec=" + std::to_string(static_cast<int>(mode)) +
                             " relocation_every=" + std::to_string(relocation_every) +
                             " step=" + std::to_string(step + 1));
                expect_active_gradients(c, stock_row_for_id, refopt, opt, 1e-5, 1e-5, false,
                                        static_cast<size_t>(step) % scene.cameras.size());
                c.record_lr_step(e);
                c.record_decay_epoch(decay);
                if ((step + 1) % relocation_every == 0) {
                    ASSERT_TRUE(c.commit_all_resident(step + 1, model, opt));
                    const auto offloaded = c.prepare_window(
                        std::span<const CameraFrustumParams>{}, step + 1, model, opt);
                    ASSERT_TRUE(offloaded) << offloaded.error();
                    EXPECT_TRUE(c.resident_blocks().empty());
                    const auto reloaded = c.prepare_window(full_window, step + 1, model, opt);
                    ASSERT_TRUE(reloaded) << reloaded.error();
                    EXPECT_EQ(c.resident_blocks().size(), 8);
                }
            }
            ASSERT_TRUE(c.export_full_model_to_gpu(25, model, opt));
            SCOPED_TRACE("Mode A final codec=" + std::to_string(static_cast<int>(mode)) +
                         " relocation_every=" + std::to_string(relocation_every));
            expect_moment_tolerances(c, stock_row_for_id, refopt, false);
            expect_parameters_by_id(c, stock_row_for_id, model.means().cpu().contiguous().to_vector(),
                                    ref.means().cpu().contiguous().to_vector(), 3, "means", 1e-4, 1e-5);
            expect_parameters_by_id(c, stock_row_for_id, model.sh0().cpu().contiguous().to_vector(),
                                    ref.sh0().cpu().contiguous().to_vector(), 3, "sh0", 1e-4, 1e-5);
            expect_parameters_by_id(c, stock_row_for_id, model.shN_canonical_cpu().to_vector(),
                                    ref.shN_canonical_cpu().to_vector(), 9, "shN", 1e-4, 1e-5);
            expect_parameters_by_id(c, stock_row_for_id, model.scaling_raw().cpu().contiguous().to_vector(),
                                    ref.scaling_raw().cpu().contiguous().to_vector(), 3, "scaling", 1e-4, 1e-5);
            expect_parameters_by_id(c, stock_row_for_id, model.rotation_raw().cpu().contiguous().to_vector(),
                                    ref.rotation_raw().cpu().contiguous().to_vector(), 4, "rotation", 1e-4, 1e-5);
            expect_parameters_by_id(c, stock_row_for_id, model.opacity_raw().cpu().contiguous().to_vector(),
                                    ref.opacity_raw().cpu().contiguous().to_vector(), 1, "opacity", 1e-4, 1e-5);
            EXPECT_EQ(c.store().id_to_slot_.size(), kGaussianCount);
            const auto stock_image = render_image(ref, scene.cameras.back());
            const auto ooc_image = render_image(model, scene.cameras.back());
            const double direct_psnr = image_psnr(stock_image, ooc_image);
            EXPECT_TRUE((std::isinf(direct_psnr) && direct_psnr > 0.0) ||
                        direct_psnr >= (mode == ShNCodecMode::Fp32 ? 40.0 : 30.0));
            const double stock_psnr = image_psnr(validation_target, stock_image);
            const double ooc_psnr = image_psnr(validation_target, ooc_image);
            ASSERT_TRUE(std::isfinite(stock_psnr));
            ASSERT_TRUE(std::isfinite(ooc_psnr));
            EXPECT_LE(std::abs(stock_psnr - ooc_psnr), 0.02);
            double image_l1 = 0.0;
            double image_max_abs = 0.0;
            ASSERT_EQ(stock_image.size(), ooc_image.size());
            for (size_t i = 0; i < stock_image.size(); ++i) {
                const double delta = std::abs(static_cast<double>(stock_image[i]) - ooc_image[i]);
                image_l1 += delta;
                image_max_abs = std::max(image_max_abs, delta);
            }
            image_l1 /= static_cast<double>(stock_image.size());
            EXPECT_LE(image_l1, 1e-5);
            EXPECT_LE(image_max_abs, 1e-4);
            size_t live = 0;
            for (const auto& b : c.store().blocks)
                live += b.live_count;
            EXPECT_EQ(live, kGaussianCount);
        }
    }
}

TEST(OutOfCoreEquivalenceContracts, ModeB_PartialWorkingSetLazyCatchup) {
    const auto scene = make_scene();
    const auto stock_row_for_id = compute_morton_permutation(scene.gaussians.means);
    for (size_t row = 0; row < kGaussianCount; ++row)
        ASSERT_EQ(stock_row_for_id[row], row);
    const auto ac = make_test_adam_config();
    for (auto mode : {ShNCodecMode::Fp32, ShNCodecMode::Q16}) {
        auto model = make_gpu_model(scene.gaussians), ref = make_gpu_model(scene.gaussians);
        if (mode == ShNCodecMode::Q16) {
            ASSERT_TRUE(model.apply_shN_value_quant());
            ASSERT_TRUE(ref.apply_shN_value_quant());
        }
        auto validation_target = render_image(ref, scene.cameras.back());
        for (auto& pixel : validation_target)
            pixel *= 0.9f;
        lfs::training::AdamOptimizer opt(model, ac), refopt(ref, ac);
        refopt.set_lazy_adam_enabled(false);
        OutOfCoreConfig cfg;
        cfg.enabled = true;
        cfg.block_capacity = kBlockCapacity;
        cfg.working_set_budget_blocks = 4;
        OutOfCoreCoordinator c(cfg);
        ASSERT_TRUE(c.initialize(model, opt));
        for (size_t id = 0; id < kGaussianCount; ++id) {
            const auto location = c.store().id_to_slot_.at(id);
            ASSERT_EQ(static_cast<size_t>(location.block_id) * c.store().block_capacity + location.slot, id);
        }
        size_t total_evicted = 0, total_hydrated = 0;
        for (size_t step = 0; step < 40; ++step) {
            const size_t phase = step / 10;
            const size_t camera_index = (phase % 2 == 0 ? 0 : 5) + step % 5;
            const auto& camera = scene.cameras[camera_index];
            const auto e = test_lr_history(static_cast<int64_t>(step + 1), ac);
            auto w = c.prepare_window(std::span(&camera, 1),
                                      static_cast<int64_t>(step), model, opt);
            ASSERT_TRUE(w) << w.error();
            EXPECT_LE(w->visible_blocks, 4);
            total_evicted += w->evicted_blocks;
            total_hydrated += w->hydrated_blocks;
            EXPECT_LE(c.resident_blocks().size(), 4);
            const double ooc_loss = train_raster_step(model, opt, camera, static_cast<int>(step + 1));
            const double stock_loss = train_raster_step(ref, refopt, camera, static_cast<int>(step + 1));
            EXPECT_LE(std::abs(ooc_loss - stock_loss), 5e-4);
            SCOPED_TRACE("Mode B codec=" + std::to_string(static_cast<int>(mode)) +
                         " step=" + std::to_string(step + 1));
            expect_active_gradients(c, stock_row_for_id, refopt, opt, 5e-5, 0.0, true, camera_index);
            c.record_lr_step(e);
        }
        EXPECT_GT(total_evicted, 0);
        EXPECT_GT(total_hydrated, 0);
        ASSERT_TRUE(c.export_full_model_to_gpu(40, model, opt));
        expect_moment_tolerances(c, stock_row_for_id, refopt, true);
        expect_parameters_by_id(c, stock_row_for_id, model.means().cpu().contiguous().to_vector(),
                                ref.means().cpu().contiguous().to_vector(), 3, "means", 0.0, 5e-4);
        expect_parameters_by_id(c, stock_row_for_id, model.sh0().cpu().contiguous().to_vector(),
                                ref.sh0().cpu().contiguous().to_vector(), 3, "sh0", 0.0, 5e-4);
        expect_parameters_by_id(c, stock_row_for_id, model.shN_canonical_cpu().to_vector(),
                                ref.shN_canonical_cpu().to_vector(), 9, "shN", 0.0,
                                mode == ShNCodecMode::Fp32 ? 5e-4 : 1e-3);
        expect_parameters_by_id(c, stock_row_for_id, model.scaling_raw().cpu().contiguous().to_vector(),
                                ref.scaling_raw().cpu().contiguous().to_vector(), 3, "scaling", 0.0, 5e-4);
        expect_parameters_by_id(c, stock_row_for_id, model.rotation_raw().cpu().contiguous().to_vector(),
                                ref.rotation_raw().cpu().contiguous().to_vector(), 4, "rotation", 0.0, 5e-4);
        expect_parameters_by_id(c, stock_row_for_id, model.opacity_raw().cpu().contiguous().to_vector(),
                                ref.opacity_raw().cpu().contiguous().to_vector(), 1, "opacity", 0.0, 5e-4);
        EXPECT_EQ(c.store().id_to_slot_.size(), kGaussianCount);
        const auto stock_image = render_image(ref, scene.cameras.back());
        const auto ooc_image = render_image(model, scene.cameras.back());
        const double direct_psnr = image_psnr(stock_image, ooc_image);
        EXPECT_TRUE((std::isinf(direct_psnr) && direct_psnr > 0.0) ||
                    direct_psnr >= (mode == ShNCodecMode::Fp32 ? 40.0 : 30.0));
        const double stock_psnr = image_psnr(validation_target, stock_image);
        const double ooc_psnr = image_psnr(validation_target, ooc_image);
        ASSERT_TRUE(std::isfinite(stock_psnr));
        ASSERT_TRUE(std::isfinite(ooc_psnr));
        EXPECT_LE(std::abs(stock_psnr - ooc_psnr),
                  mode == ShNCodecMode::Fp32 ? 0.05 : 0.10);
        double image_l1 = 0.0;
        ASSERT_EQ(stock_image.size(), ooc_image.size());
        for (size_t i = 0; i < stock_image.size(); ++i)
            image_l1 += std::abs(static_cast<double>(stock_image[i]) - ooc_image[i]);
        image_l1 /= static_cast<double>(stock_image.size());
        EXPECT_LE(image_l1, 5e-4);
        size_t live = 0;
        for (const auto& b : c.store().blocks)
            live += b.live_count;
        EXPECT_EQ(live, kGaussianCount);
    }
}

TEST(OutOfCoreEquivalenceContracts, ModeD_CheckpointSaveTeardownResume) {
    const auto scene = make_scene();
    struct QuantReset {
        ~QuantReset() { lfs::training::sh_value::set_sh_value_quant_enabled_for_testing(std::nullopt); }
    } quant_reset;
    for (const auto mode : {ShNCodecMode::Fp32, ShNCodecMode::Q16}) {
        lfs::training::sh_value::set_sh_value_quant_enabled_for_testing(mode == ShNCodecMode::Q16);
        auto uninterrupted_model = make_gpu_model(scene.gaussians);
        auto resumed_model = std::make_unique<lfs::core::SplatData>(make_gpu_model(scene.gaussians));
        const auto ac = make_test_adam_config();
        lfs::training::AdamOptimizer uninterrupted_opt(uninterrupted_model, ac);
        auto resumed_opt = std::make_unique<lfs::training::AdamOptimizer>(*resumed_model, ac);
        OutOfCoreConfig cfg;
        cfg.enabled = true;
        cfg.block_capacity = kBlockCapacity;
        cfg.working_set_budget_blocks = 4;
        OutOfCoreCoordinator uninterrupted(cfg);
        auto resumed = std::make_unique<OutOfCoreCoordinator>(cfg);
        ASSERT_TRUE(uninterrupted.initialize(uninterrupted_model, uninterrupted_opt));
        const auto validation_target = render_image(uninterrupted_model, scene.cameras.back());
        const auto checkpoint_root = checkpoint_path();
        const auto dir = checkpoint_root /
                         (mode == ShNCodecMode::Fp32 ? "fp32-sh" : "q16-sh");
        std::filesystem::create_directories(checkpoint_root);
        size_t evicted_blocks = 0, hydrated_blocks = 0;
        for (size_t i = 0; i < 40; ++i) {
            const auto e = test_lr_history(static_cast<int64_t>(i + 1), ac);
            std::array<CameraFrustumParams, 1> window_cameras{
                scene.cameras[(i * 5) % scene.cameras.size()]};
            auto a = uninterrupted.prepare_window(window_cameras, static_cast<int64_t>(i),
                                                  uninterrupted_model, uninterrupted_opt);
            ASSERT_TRUE(a) << a.error();
            evicted_blocks += a->evicted_blocks;
            hydrated_blocks += a->hydrated_blocks;
            const double uninterrupted_loss = train_raster_step(
                uninterrupted_model, uninterrupted_opt, window_cameras[0], static_cast<int>(i + 1));
            uninterrupted.record_lr_step(e);
            if (i == 19) {
                ASSERT_TRUE(uninterrupted.commit_all_resident(20, uninterrupted_model, uninterrupted_opt));
                ASSERT_TRUE(uninterrupted.save_checkpoint(dir, "mode-d-snap"));
                resumed.reset();
                resumed_opt.reset();
                resumed_model.reset();
                resumed_model = std::make_unique<lfs::core::SplatData>(make_gpu_model(scene.gaussians));
                resumed_opt = std::make_unique<lfs::training::AdamOptimizer>(*resumed_model, ac);
                resumed = std::make_unique<OutOfCoreCoordinator>(cfg);
                auto loaded = resumed->load_checkpoint(dir, 20, "mode-d-snap");
                ASSERT_TRUE(loaded) << loaded.error();
                expect_equal_store_blocks(uninterrupted.store(), resumed->store());
            }
            if (i >= 20) {
                auto b = resumed->prepare_window(window_cameras, static_cast<int64_t>(i),
                                                 *resumed_model, *resumed_opt);
                ASSERT_TRUE(b) << b.error();
                evicted_blocks += b->evicted_blocks;
                hydrated_blocks += b->hydrated_blocks;
                const double resumed_loss = train_raster_step(
                    *resumed_model, *resumed_opt, window_cameras[0], static_cast<int>(i + 1));
                EXPECT_LE(std::abs(uninterrupted_loss - resumed_loss), 1e-5);
                EXPECT_LE(std::abs(uninterrupted_loss - resumed_loss) /
                              std::max(std::abs(uninterrupted_loss), 1e-12),
                          1e-4);
                resumed->record_lr_step(e);
            }
        }
        EXPECT_GT(evicted_blocks, 0);
        EXPECT_GT(hydrated_blocks, 0);
        ASSERT_TRUE(uninterrupted.export_full_model_to_gpu(40, uninterrupted_model, uninterrupted_opt));
        ASSERT_TRUE(resumed->export_full_model_to_gpu(40, *resumed_model, *resumed_opt));
        const auto values = [](lfs::core::SplatData& model) {
            return std::array{model.means().cpu().contiguous().to_vector(),
                              model.sh0().cpu().contiguous().to_vector(),
                              model.shN_canonical_cpu().to_vector(),
                              model.scaling_raw().cpu().contiguous().to_vector(),
                              model.rotation_raw().cpu().contiguous().to_vector(),
                              model.opacity_raw().cpu().contiguous().to_vector()};
        };
        const auto actual = values(uninterrupted_model), restored = values(*resumed_model);
        for (size_t g = 0; g < actual.size(); ++g) {
            ASSERT_EQ(actual[g].size(), restored[g].size());
            double max_abs = 0.0, sum_squared = 0.0;
            for (size_t i = 0; i < actual[g].size(); ++i) {
                const double delta = std::abs(static_cast<double>(actual[g][i]) - restored[g][i]);
                max_abs = std::max(max_abs, delta);
                sum_squared += delta * delta;
            }
            const double rmse = std::sqrt(sum_squared / static_cast<double>(actual[g].size()));
            EXPECT_LE(max_abs, 1e-5) << "parameter group=" << g << " rmse=" << rmse;
            EXPECT_LE(rmse, 1e-6) << "parameter group=" << g << " max_abs=" << max_abs;
        }
        const auto uninterrupted_image = render_image(uninterrupted_model, scene.cameras.back());
        const auto resumed_image = render_image(*resumed_model, scene.cameras.back());
        ASSERT_EQ(uninterrupted_image.size(), resumed_image.size());
        const double uninterrupted_psnr = image_psnr(validation_target, uninterrupted_image);
        const double resumed_psnr = image_psnr(validation_target, resumed_image);
        EXPECT_LE(std::abs(uninterrupted_psnr - resumed_psnr), 0.02);
        double image_l1 = 0.0, image_max_abs = 0.0;
        for (size_t i = 0; i < uninterrupted_image.size(); ++i) {
            const double delta = std::abs(static_cast<double>(uninterrupted_image[i]) - resumed_image[i]);
            image_l1 += delta;
            image_max_abs = std::max(image_max_abs, delta);
        }
        image_l1 /= static_cast<double>(uninterrupted_image.size());
        EXPECT_LE(image_l1, 1e-5);
        EXPECT_LE(image_max_abs, 1e-4);
        const auto live_count = [](const OutOfCoreCoordinator& coordinator) {
            size_t count = 0;
            for (const auto& block : coordinator.store().blocks)
                count += block.live_count;
            return count;
        };
        EXPECT_EQ(live_count(uninterrupted), live_count(*resumed));
        EXPECT_EQ(uninterrupted.store().global_step_, resumed->store().global_step_);
        std::filesystem::remove_all(checkpoint_root);
    }
}

TEST(OutOfCoreEquivalenceContracts, OverBudgetVisibilityFixture) {
    std::vector<BlockVisibilityEntry> entries;
    for (uint32_t i = 0; i < 8; ++i) {
        BlockVisibilityEntry e;
        e.block_id = i;
        e.capacity = e.live_count = kBlockCapacity;
        e.aabb_min[0] = -.1f;
        e.aabb_max[0] = .1f;
        e.aabb_min[1] = -.2f;
        e.aabb_max[1] = .2f;
        e.aabb_min[2] = i == 0 ? -2.05f : -.05f;
        e.aabb_max[2] = i == 0 ? -1.95f : .05f;
        e.max_log_scale_ub = -3;
        e.max_opacity_ub = i == 0 ? .999f : .008f;
        entries.push_back(e);
    }
    BlockDirectory d(std::move(entries));
    CameraFrustumParams cam;
    cam.width = cam.height = 64;
    cam.fx = cam.fy = 64;
    cam.cx = cam.cy = 32;
    cam.w2c[0] = cam.w2c[5] = cam.w2c[10] = 1.f;
    cam.w2c[11] = 10;
    cam.near_plane = .1f;
    cam.far_plane = 100;
    SelectorOptions exact_opt;
    exact_opt.budget_blocks = 8;
    auto exact = WorkingSetSelector::select_for_window(d, std::span(&cam, 1), exact_opt);
    ASSERT_TRUE(exact);
    ASSERT_EQ(exact->visible.size(), 8);
    SelectorOptions tight;
    tight.budget_blocks = 4;
    tight.allow_approx_drop = true;
    auto got = WorkingSetSelector::select_for_window(d, std::span(&cam, 1), tight);
    ASSERT_TRUE(got);
    ASSERT_EQ(got->visible.size(), 4);
    EXPECT_GT(got->telemetry.dropped_blocks, 0);
    EXPECT_GT(got->telemetry.dropped_weight_ub, 0);
    size_t dropped_live = 0;
    for (const auto& e : d.entries())
        if (!std::binary_search(got->visible.begin(), got->visible.end(), e.block_id))
            dropped_live += e.live_count;
    EXPECT_GT(dropped_live, 0);

    HostGaussianSoA full_scene;
    full_scene.means.resize(kGaussianCount * 3);
    full_scene.sh0.assign(kGaussianCount * 3, 0.f);
    full_scene.scaling.assign(kGaussianCount * 3, -3.f);
    full_scene.rotation.assign(kGaussianCount * 4, 0.f);
    full_scene.opacity.resize(kGaussianCount);
    full_scene.shN.assign(kGaussianCount * 9, 0.f);
    for (size_t block = 0; block < 8; ++block) {
        for (size_t row = 0; row < kBlockCapacity; ++row) {
            const size_t i = block * kBlockCapacity + row;
            full_scene.means[i * 3] = (static_cast<float>(row % 16) - 7.5f) * .01f;
            full_scene.means[i * 3 + 1] = (static_cast<float>(row / 16) - 15.5f) * .01f;
            full_scene.means[i * 3 + 2] = block == 0 ? -2.f : 0.f;
            full_scene.rotation[i * 4] = 1.f;
            const float opacity = block == 0 ? .999f : .008f;
            full_scene.opacity[i] = std::log(opacity / (1.f - opacity));
        }
    }
    auto make_selected_model = [&](const std::vector<BlockId>& visible) {
        HostGaussianSoA selected;
        auto append_blocks = [&](const std::vector<float>& source, size_t width, std::vector<float>& destination) {
            for (const BlockId id : visible) {
                const auto begin = source.begin() + static_cast<size_t>(id) * kBlockCapacity * width;
                destination.insert(destination.end(), begin, begin + kBlockCapacity * width);
            }
        };
        append_blocks(full_scene.means, 3, selected.means);
        append_blocks(full_scene.sh0, 3, selected.sh0);
        append_blocks(full_scene.scaling, 3, selected.scaling);
        append_blocks(full_scene.rotation, 4, selected.rotation);
        append_blocks(full_scene.opacity, 1, selected.opacity);
        append_blocks(full_scene.shN, 9, selected.shN);
        return make_gpu_model(selected);
    };
    auto exact_model = make_selected_model(exact->visible);
    auto approximate_model = make_selected_model(got->visible);
    const auto exact_image = render_image(exact_model, cam);
    const auto approximate_image = render_image(approximate_model, cam);
    const double render_psnr = image_psnr(exact_image, approximate_image);
    EXPECT_TRUE((std::isinf(render_psnr) && render_psnr > 0.0) ||
                render_psnr >= 50.0);
    const std::vector<float> black(exact_image.size(), 0.f);
    const double exact_psnr = image_psnr(black, exact_image);
    const double approximate_psnr = image_psnr(black, approximate_image);
    EXPECT_LE(std::abs(exact_psnr - approximate_psnr), .5);
    SelectorOptions enough;
    enough.budget_blocks = exact->visible.size();
    auto recovered = WorkingSetSelector::select_for_window(d, std::span(&cam, 1), enough);
    ASSERT_TRUE(recovered);
    EXPECT_EQ(recovered->visible, exact->visible);
    EXPECT_EQ(recovered->telemetry.dropped_blocks, 0);
}
