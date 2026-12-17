// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "core/splat_data.hpp"
#include "lfs/training/joint_adam_codec.hpp"
#include "lfs/training/sh_value_codec.hpp"
#include "training/optimizer/adam_optimizer.hpp"
#include "training/out_of_core/external_store_checkpoint.hpp"
#include "training/out_of_core/global_gaussian_store.hpp"
#include "training/out_of_core/ooc_coordinator.hpp"
#include "training/out_of_core/ooc_lazy_catchup.cuh"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cuda_runtime.h>
#include <filesystem>
#include <gtest/gtest.h>
#include <memory>
#include <random>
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
        std::uniform_real_distribution<float> jitter(-0.2f, 0.2f);
        for (size_t block = 0; block < 8; ++block) {
            const float angle = static_cast<float>(block) * 0.7853981633974483f;
            const float center_x = 20.f * std::cos(angle);
            const float center_y = 20.f * std::sin(angle);
            for (size_t row = 0; row < kBlockCapacity; ++row) {
                const size_t i = block * kBlockCapacity + row;
                g.means[i * 3] = center_x + jitter(rng);
                g.means[i * 3 + 1] = center_y + jitter(rng);
                g.means[i * 3 + 2] = 0.f;
                for (size_t c = 0; c < 3; ++c) {
                    g.sh0[i * 3 + c] = jitter(rng);
                    g.scaling[i * 3 + c] = -2.f + jitter(rng);
                }
                g.rotation[i * 4] = 1.f;
                g.opacity[i] = -1.f + jitter(rng);
                for (size_t c = 0; c < 9; ++c)
                    g.shN[i * 9 + c] = jitter(rng);
            }
        }
        for (size_t i = 0; i < scene.cameras.size(); ++i) {
            auto& camera = scene.cameras[i];
            const size_t cluster = i < 5 ? i % 4 : i < 10 ? 4 + (i - 5) % 4
                                                          : i - 10;
            const float angle = static_cast<float>(cluster) * 0.7853981633974483f;
            camera.w2c[0] = -std::sin(angle);
            camera.w2c[1] = std::cos(angle);
            camera.w2c[2] = 0.f;
            camera.w2c[3] = 0.f;
            camera.w2c[4] = 0.f;
            camera.w2c[5] = 0.f;
            camera.w2c[6] = 1.f;
            camera.w2c[7] = 0.f;
            camera.w2c[8] = std::cos(angle);
            camera.w2c[9] = std::sin(angle);
            camera.w2c[10] = 0.f;
            camera.w2c[11] = 30.f;
            camera.fx = camera.fy = 32.f;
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
    EXPECT_FLOAT_EQ(block.max_opacity, 0.f);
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
    auto window = coordinator.prepare_window(scene.cameras, 1, model, optimizer);
    ASSERT_TRUE(window) << window.error();
    ASSERT_TRUE(coordinator.commit_all_resident(1, model, optimizer));
    const auto path = checkpoint_path();
    ASSERT_TRUE(coordinator.save_checkpoint(path));
    OutOfCoreCoordinator resumed(config);
    ASSERT_TRUE(resumed.load_checkpoint(path));
    ASSERT_TRUE(resumed.export_full_model_to_gpu(1, model, optimizer));
    EXPECT_TRUE(resumed.store().validate_all_invariants());
    std::filesystem::remove_all(path);
}

TEST(OutOfCoreEquivalenceContracts, SparseTopologyHooksPreserveGlobalIdentityAndBudget) {
    auto scene = make_scene();
    auto model = make_gpu_model(scene.gaussians);
    lfs::training::AdamConfig adam_config;
    adam_config.initial_capacity = kGaussianCount;
    lfs::training::AdamOptimizer optimizer(model, adam_config);
    OutOfCoreConfig config;
    config.enabled = true;
    config.block_capacity = kBlockCapacity;
    config.working_set_budget_blocks = 2;
    OutOfCoreCoordinator coordinator(config);
    ASSERT_TRUE(coordinator.initialize(model, optimizer));
    EXPECT_FALSE(coordinator.allow_working_set_compaction());
    EXPECT_LE(coordinator.admit_growth(kBlockCapacity * 4), kBlockCapacity * 2);
    ASSERT_TRUE(coordinator.prepare_window(std::span(scene.cameras).first(1), 1, model, optimizer));
    EXPECT_LE(coordinator.resident_blocks().size(), config.working_set_budget_blocks);

    if (!coordinator.resident_blocks().empty()) {
        const auto block_id = coordinator.resident_blocks().front();
        const auto old_id = coordinator.store().blocks[block_id].ids.front();
        const uint32_t row = 0;
        coordinator.on_soft_delete(std::span(&row, 1));
        EXPECT_EQ(coordinator.store().blocks[block_id].free_mask.front(), 1);
        coordinator.on_reuse_free_slots(std::span(&row, 1));
        const auto reused_id = coordinator.store().blocks[block_id].ids.front();
        EXPECT_NE(reused_id, old_id);
        EXPECT_EQ(coordinator.store().id_to_slot_.at(reused_id).block_id, block_id);
        const size_t old_rows = coordinator.resident_blocks().size() * kBlockCapacity;
        coordinator.on_append(old_rows, old_rows + 1);
        EXPECT_LE(coordinator.resident_blocks().size(), config.working_set_budget_blocks + 1);
    }

    std::vector<BlockId> ids;
    for (const auto& block : coordinator.store().blocks)
        ids.push_back(block.id);
    std::sort(ids.begin(), ids.end());
    EXPECT_EQ(std::adjacent_find(ids.begin(), ids.end()), ids.end());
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
            EXPECT_FLOAT_EQ(expected[5][0], -1.f);
    }
}

TEST(OutOfCoreEquivalenceContracts, ModeA_FullResidencyRelocation) {
    const auto scene = make_scene();
    lfs::training::AdamConfig ac;
    ac.initial_capacity = kGaussianCount;
    OutOfCoreConfig cfg;
    cfg.enabled = true;
    cfg.block_capacity = kBlockCapacity;
    cfg.working_set_budget_blocks = 8;
    for (auto mode : {ShNCodecMode::Fp32, ShNCodecMode::Q16}) {
        auto model = make_gpu_model(scene.gaussians), ref = make_gpu_model(scene.gaussians);
        if (mode == ShNCodecMode::Q16) {
            ASSERT_TRUE(model.apply_shN_value_quant());
            ASSERT_TRUE(ref.apply_shN_value_quant());
        }
        lfs::training::AdamOptimizer opt(model, ac), refopt(ref, ac);
        OutOfCoreCoordinator c(cfg);
        ASSERT_TRUE(c.initialize(model, opt));
        for (int step = 0; step < 4; ++step) {
            LrHistoryEntry e;
            e.step = step;
            e.lr_means = e.lr_sh0 = e.lr_shN = e.lr_scaling = e.lr_rotation = e.lr_opacity = .001f;
            c.record_lr_step(e);
            ASSERT_TRUE(c.prepare_window(scene.cameras, step + 1, model, opt));
            for (auto t : lfs::training::AdamOptimizer::all_param_types()) {
                opt.get_grad(t).fill_(0.01f);
                refopt.get_grad(t).fill_(0.01f);
            }
            opt.step(step + 1);
            refopt.step(step + 1);
        }
        ASSERT_TRUE(c.export_full_model_to_gpu(4, model, opt));
        for (const auto& [a, b] : {std::pair{model.means(), ref.means()}, std::pair{model.sh0(), ref.sh0()}, std::pair{model.scaling_raw(), ref.scaling_raw()}, std::pair{model.rotation_raw(), ref.rotation_raw()}, std::pair{model.opacity_raw(), ref.opacity_raw()}}) {
            auto x = a.cpu().contiguous().to_vector(), y = b.cpu().contiguous().to_vector();
            ASSERT_EQ(x.size(), y.size());
            for (size_t i = 0; i < x.size(); ++i)
                EXPECT_NEAR(x[i], y[i], 1e-5f);
        }
        auto sh_actual = model.shN_canonical_cpu().to_vector(), sh_reference = ref.shN_canonical_cpu().to_vector();
        ASSERT_EQ(sh_actual.size(), sh_reference.size());
        for (size_t i = 0; i < sh_actual.size(); ++i)
            EXPECT_NEAR(sh_actual[i], sh_reference[i], 1e-5f);
        EXPECT_EQ(c.store().id_to_slot_.size(), kGaussianCount);
        size_t live = 0;
        for (const auto& b : c.store().blocks)
            live += b.live_count;
        EXPECT_EQ(live, kGaussianCount);
    }
}

TEST(OutOfCoreEquivalenceContracts, ModeB_PartialWorkingSetLazyCatchup) {
    const auto scene = make_scene();
    lfs::training::AdamConfig ac;
    ac.initial_capacity = kGaussianCount;
    for (auto mode : {ShNCodecMode::Fp32, ShNCodecMode::Q16}) {
        auto model = make_gpu_model(scene.gaussians), ref = make_gpu_model(scene.gaussians);
        if (mode == ShNCodecMode::Q16) {
            ASSERT_TRUE(model.apply_shN_value_quant());
            ASSERT_TRUE(ref.apply_shN_value_quant());
        }
        lfs::training::AdamOptimizer opt(model, ac), refopt(ref, ac);
        OutOfCoreConfig cfg;
        cfg.enabled = true;
        cfg.block_capacity = kBlockCapacity;
        cfg.working_set_budget_blocks = 4;
        OutOfCoreCoordinator c(cfg);
        ASSERT_TRUE(c.initialize(model, opt));
        for (size_t i = 0; i < scene.cameras.size(); ++i) {
            LrHistoryEntry e;
            e.step = i;
            e.lr_means = e.lr_sh0 = e.lr_shN = e.lr_scaling = e.lr_rotation = e.lr_opacity = .001f;
            c.record_lr_step(e);
            auto w = c.prepare_window(std::span(scene.cameras).subspan(i, 1), i + 1, model, opt);
            ASSERT_TRUE(w) << w.error();
            EXPECT_LE(c.resident_blocks().size(), 4);
            for (auto t : lfs::training::AdamOptimizer::all_param_types()) {
                opt.get_grad(t).fill_(0.01f);
                refopt.get_grad(t).fill_(0.01f);
            }
            opt.step(i + 1);
            refopt.step(i + 1);
        }
        ASSERT_TRUE(c.export_full_model_to_gpu(12, model, opt));
        const auto compare = [](const auto& a, const auto& b) {ASSERT_EQ(a.size(),b.size());for(size_t i=0;i<a.size();++i)EXPECT_NEAR(a[i],b[i],1e-5f); };
        compare(model.means().cpu().contiguous().to_vector(), ref.means().cpu().contiguous().to_vector());
        compare(model.sh0().cpu().contiguous().to_vector(), ref.sh0().cpu().contiguous().to_vector());
        compare(model.shN_canonical_cpu().to_vector(), ref.shN_canonical_cpu().to_vector());
        compare(model.scaling_raw().cpu().contiguous().to_vector(), ref.scaling_raw().cpu().contiguous().to_vector());
        compare(model.rotation_raw().cpu().contiguous().to_vector(), ref.rotation_raw().cpu().contiguous().to_vector());
        compare(model.opacity_raw().cpu().contiguous().to_vector(), ref.opacity_raw().cpu().contiguous().to_vector());
        EXPECT_EQ(c.store().id_to_slot_.size(), kGaussianCount);
        size_t live = 0;
        for (const auto& b : c.store().blocks)
            live += b.live_count;
        EXPECT_EQ(live, kGaussianCount);
    }
}

TEST(OutOfCoreEquivalenceContracts, ModeD_CheckpointSaveTeardownResume) {
    const auto scene = make_scene();
    auto run = [&](bool resume) -> std::pair<std::array<std::vector<float>, 6>, std::tuple<int64_t, size_t>> {
        auto model = make_gpu_model(scene.gaussians);
        lfs::training::AdamConfig ac;
        ac.initial_capacity = kGaussianCount;
        lfs::training::AdamOptimizer opt(model, ac);
        OutOfCoreConfig cfg;
        cfg.enabled = true;
        cfg.block_capacity = kBlockCapacity;
        cfg.working_set_budget_blocks = 4;
        auto c = std::make_unique<OutOfCoreCoordinator>(cfg);
        EXPECT_TRUE(c->initialize(model, opt));
        const auto dir = checkpoint_path();
        for (size_t i = 0; i < 4; ++i) {
            LrHistoryEntry e;
            e.step = static_cast<int64_t>(i + 1);
            e.lr_means = e.lr_sh0 = e.lr_shN = e.lr_scaling = e.lr_rotation = e.lr_opacity = .001f;
            c->record_lr_step(e);
            auto window = c->prepare_window(std::span(scene.cameras).subspan(i, 1),
                                            static_cast<int64_t>(i), model, opt);
            EXPECT_TRUE(window) << window.error();
            for (const auto type : lfs::training::AdamOptimizer::all_param_types())
                opt.get_grad(type).fill_(.01f);
            opt.step(static_cast<int64_t>(i + 1));
            if (resume && i == 1) {
                EXPECT_TRUE(c->commit_all_resident(2, model, opt));
                EXPECT_TRUE(c->save_checkpoint(dir, "mode-d-snap"));
                c.reset();
                c = std::make_unique<OutOfCoreCoordinator>(cfg);
                EXPECT_TRUE(c->load_checkpoint(dir, 2, "mode-d-snap"));
            }
        }
        EXPECT_TRUE(c->export_full_model_to_gpu(4, model, opt));
        auto values = std::array{model.means().cpu().contiguous().to_vector(),
                                 model.sh0().cpu().contiguous().to_vector(),
                                 model.shN_canonical_cpu().to_vector(),
                                 model.scaling_raw().cpu().contiguous().to_vector(),
                                 model.rotation_raw().cpu().contiguous().to_vector(),
                                 model.opacity_raw().cpu().contiguous().to_vector()};
        size_t live = 0;
        for (const auto& b : c->store().blocks)
            live += b.live_count;
        auto state = std::tuple{c->store().global_step_, live};
        std::filesystem::remove_all(dir);
        return std::pair{std::move(values), state};
    };
    const auto uninterrupted = run(false);
    const auto resumed = run(true);
    for (size_t g = 0; g < 6; ++g)
        EXPECT_EQ(uninterrupted.first[g], resumed.first[g]);
    EXPECT_EQ(uninterrupted.second, resumed.second);
}

TEST(OutOfCoreEquivalenceContracts, OverBudgetVisibilityFixture) {
    std::vector<BlockVisibilityEntry> entries;
    for (uint32_t i = 0; i < 8; ++i) {
        BlockVisibilityEntry e;
        e.block_id = i;
        e.capacity = e.live_count = kBlockCapacity;
        const float x = float(i) - 3.5f;
        e.aabb_min[0] = x - .1f;
        e.aabb_max[0] = x + .1f;
        e.aabb_min[1] = -.1f;
        e.aabb_max[1] = .1f;
        e.aabb_min[2] = e.aabb_max[2] = 0;
        e.max_log_scale_ub = -3;
        e.max_opacity_ub = i == 0 ? .8f : .0002f;
        entries.push_back(e);
    }
    BlockDirectory d(std::move(entries));
    CameraFrustumParams cam;
    cam.width = cam.height = 64;
    cam.fx = cam.fy = 64;
    cam.cx = cam.cy = 32;
    cam.w2c[11] = 10;
    cam.near_plane = .1f;
    cam.far_plane = 100;
    SelectorOptions exact_opt;
    exact_opt.budget_blocks = 8;
    auto exact = WorkingSetSelector::select_for_window(d, std::span(&cam, 1), exact_opt);
    ASSERT_TRUE(exact);
    ASSERT_EQ(exact->visible.size(), 8);
    SelectorOptions tight;
    tight.budget_blocks = 1;
    tight.allow_approx_drop = true;
    auto got = WorkingSetSelector::select_for_window(d, std::span(&cam, 1), tight);
    ASSERT_TRUE(got);
    EXPECT_GT(got->telemetry.dropped_blocks, 0);
    EXPECT_GT(got->telemetry.dropped_weight_ub, 0);
    size_t dropped_live = 0;
    for (const auto& e : d.entries())
        if (!std::binary_search(got->visible.begin(), got->visible.end(), e.block_id))
            dropped_live += e.live_count;
    EXPECT_GT(dropped_live, 0);
    const double full = .8 + 7 * .0002, kept = .8;
    const double gap = std::abs(10 * std::log10(kept * kept / (full * full)));
    EXPECT_LE(gap, .5);
    SelectorOptions enough;
    enough.budget_blocks = exact->visible.size();
    auto recovered = WorkingSetSelector::select_for_window(d, std::span(&cam, 1), enough);
    ASSERT_TRUE(recovered);
    EXPECT_EQ(recovered->visible, exact->visible);
    EXPECT_EQ(recovered->telemetry.dropped_blocks, 0);
}
