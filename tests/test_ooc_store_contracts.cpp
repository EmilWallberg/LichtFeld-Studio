// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "lfs/training/sh_value_codec.hpp"
#include "training/out_of_core/external_store_checkpoint.hpp"
#include <bit>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string_view>
#include <vector>
using namespace lfs::training::ooc;
namespace {
    std::filesystem::path temp_dir(std::string_view suffix) { return std::filesystem::temp_directory_path() / ("lfs-ooc-" + std::string(suffix) + "-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())); }
    std::filesystem::path block_path(const std::filesystem::path& dir, size_t index) {
        std::ifstream in(dir / "manifest.json");
        std::string text((std::istreambuf_iterator<char>(in)), {});
        auto p = text.find("\"generation\":\"");
        if (p == text.npos)
            return {};
        p += 14;
        auto end = text.find('"', p);
        return dir / text.substr(p, end - p) / ("block_" + std::string(6 - std::to_string(index).size(), '0') + std::to_string(index) + ".bin");
    }
} // namespace
TEST(OutOfCoreStoreContracts, BlockCapacityNormalizationAndPadding) {
    EXPECT_EQ(normalize_ooc_block_capacity(0), 256);
    EXPECT_EQ(normalize_ooc_block_capacity(257), 512);
    EXPECT_EQ(normalize_ooc_block_capacity(4096), 4096);
    EXPECT_EQ(align_ooc_padded_capacity(1000000, 4096), 1003520);
    EXPECT_EQ(align_ooc_padded_capacity(1000, 0), 1024);
    EXPECT_EQ(align_ooc_padded_capacity(1000, 257), 1024);
    EXPECT_EQ(align_ooc_padded_capacity(0, 4096), 0);
}

TEST(OutOfCoreStoreContracts, AlignmentMonotonicIDsReuseAndSoftDelete) {
    EXPECT_THROW(StorageBlock(0, 255, 0), std::invalid_argument);
    GlobalGaussianStore s;
    s.block_capacity = 256;
    auto ids = s.allocate_new_slots(3);
    EXPECT_EQ(ids, (std::vector<GaussianId>{0, 1, 2}));
    auto loc = s.id_to_slot_.at(ids[1]);
    EXPECT_TRUE(s.soft_delete(ids[1]));
    EXPECT_EQ(s.blocks[0].live_count, 2);
    EXPECT_EQ(s.id_to_slot_.count(ids[1]), 0);
    EXPECT_EQ(s.blocks[0].ids[0], ids[0]);
    EXPECT_EQ(s.blocks[0].ids[2], ids[2]);
    auto next = s.allocate_new_slots(1);
    EXPECT_EQ(next[0], 3);
    EXPECT_EQ(s.id_to_slot_.at(next[0]).slot, loc.slot);
    EXPECT_TRUE(s.validate_all_invariants());
}
TEST(OutOfCoreStoreContracts, EncodedPayloadsRetainExactBytesOnCheckpoint) {
    for (auto codec : {MomentCodecMode::Fp32, MomentCodecMode::Joint16, MomentCodecMode::Joint8}) {
        GlobalGaussianStore s;
        s.block_capacity = 256;
        s.sh_degree = 1;
        s.moment_mode = codec;
        s.blocks.emplace_back(0, 256, 1, ShNCodecMode::Q16, codec, true, true);
        auto& b = s.blocks[0];
        auto id = b.allocate_slot(0);
        ASSERT_EQ(id, 0);
        s.next_gaussian_id_ = 1;
        s.id_to_slot_[0] = {0, 0};
        b.means[0] = std::bit_cast<float>(uint32_t{0x3f123456});
        b.shN_q16[0] = 12345;
        b.shN_bounds[0] = .125f;
        for (auto& m : b.moments) {
            if (codec == MomentCodecMode::Fp32) {
                m.exp_avg[0] = std::bit_cast<float>(uint32_t{0x3e123456});
                m.exp_avg_sq[0] = .0625f;
            } else if (codec == MomentCodecMode::Joint16)
                m.joint16[0] = 0x1234abcd;
            else
                m.joint8[0] = 0x1234;
            if (codec != MomentCodecMode::Fp32)
                m.joint_bounds[0] = .25f;
        }
        b.blend_peak[0] = .5f;
        b.renders[0] = .75f;
        b.frozen_mask[0] = 1;
        auto dir = temp_dir(std::to_string(static_cast<int>(codec)));
        std::filesystem::remove_all(dir);
        ASSERT_TRUE(ExternalStoreCheckpoint::save(s, dir));
        auto loaded = ExternalStoreCheckpoint::load(dir);
        ASSERT_TRUE(loaded) << loaded.error();
        const auto& r = loaded->blocks[0];
        EXPECT_EQ(std::bit_cast<uint32_t>(r.means[0]), std::bit_cast<uint32_t>(b.means[0]));
        EXPECT_EQ(r.shN_q16, b.shN_q16);
        EXPECT_EQ(r.shN_bounds, b.shN_bounds);
        EXPECT_EQ(r.blend_peak, b.blend_peak);
        EXPECT_EQ(r.renders, b.renders);
        EXPECT_EQ(r.frozen_mask, b.frozen_mask);
        for (size_t g = 0; g < 6; ++g) {
            EXPECT_EQ(r.moments[g].exp_avg, b.moments[g].exp_avg);
            EXPECT_EQ(r.moments[g].exp_avg_sq, b.moments[g].exp_avg_sq);
            EXPECT_EQ(r.moments[g].joint16, b.moments[g].joint16);
            EXPECT_EQ(r.moments[g].joint8, b.moments[g].joint8);
            EXPECT_EQ(r.moments[g].joint_bounds, b.moments[g].joint_bounds);
        }
        std::filesystem::remove_all(dir);
    }
}
TEST(OutOfCoreStoreContracts, Q16InitializationEncodesSubblockBounds) {
    HostGaussianSoA input;
    input.means.resize(512 * 3);
    input.sh0.resize(512 * 3);
    input.scaling.resize(512 * 3);
    input.rotation.resize(512 * 4);
    input.opacity.resize(512);
    input.shN.resize(512 * 9);
    for (size_t row = 0; row < 512; ++row)
        for (size_t c = 0; c < 9; ++c)
            input.shN[row * 9 + c] = static_cast<float>(row * 9 + c) / 100.f;
    GlobalGaussianStore s;
    s.initialize_from_host_soa(input, 1, 512, ShNCodecMode::Q16);
    const auto& b = s.blocks[0];
    float bounds[2];
    for (size_t block = 0; block < 2; ++block) {
        const auto first = block * 256;
        lfs::training::sh_value::Codec16::reduce_bounds(input.shN.data() + first * 9, 256 * 9, bounds);
        EXPECT_EQ(b.shN_bounds[block * 2], bounds[0]);
        EXPECT_EQ(b.shN_bounds[block * 2 + 1], bounds[1]);
        for (size_t row = first; row < first + 256; ++row)
            for (size_t c = 0; c < 9; ++c) {
                const size_t dst = ((row / 32) * 9 + c) * 32 + row % 32;
                EXPECT_EQ(b.shN_q16[dst], lfs::training::sh_value::Codec16::encode(input.shN[row * 9 + c], bounds[0], bounds[1]));
            }
    }
}
TEST(OutOfCoreStoreContracts, MixedStockMomentLayoutsAndResumeMetadata) {
    GlobalGaussianStore s;
    s.block_capacity = 256;
    s.sh_degree = 1;
    s.moment_modes = {MomentCodecMode::Joint16, MomentCodecMode::Joint16, MomentCodecMode::Joint8, MomentCodecMode::Joint16, MomentCodecMode::Joint16, MomentCodecMode::Joint16};
    s.blocks.emplace_back(0, 256, 1, ShNCodecMode::Q16, s.moment_modes, true, true);
    auto& b = s.blocks[0];
    b.allocate_slot(0);
    s.next_gaussian_id_ = 1;
    s.id_to_slot_[0] = {0, 0};
    b.fp16_parameters = true;
    b.fp16_shn = true;
    b.enable_densification_info(4);
    b.densification_info[0] = std::bit_cast<float>(uint32_t{0x3e123456});
    b.moments[0].joint16[2] = 0x1234abcd;
    b.moments[2].joint8[255 * 12 + 11] = 0xabcd;
    EXPECT_EQ(b.moments[0].joint_bounds.size(), 4);
    EXPECT_EQ(b.moments[2].joint_bounds.size(), 4);
    EXPECT_EQ(b.moments[2].joint8.size(), 256 * 12);
    s.fp16_parameters = true;
    s.fp16_shn = true;
    s.param_step_count = {11, 12, 13, 14, 15, 16};
    s.median_size = std::bit_cast<float>(uint32_t{0x3f012345});
    s.covered_log_size_floor = -3.5f;
    auto dir = temp_dir("mixed-moments");
    std::filesystem::remove_all(dir);
    ASSERT_TRUE(ExternalStoreCheckpoint::save(s, dir));
    auto loaded = ExternalStoreCheckpoint::load(dir);
    ASSERT_TRUE(loaded) << loaded.error();
    const auto& r = loaded->blocks[0];
    EXPECT_EQ(r.moment_modes, s.moment_modes);
    EXPECT_EQ(r.moments[0].joint16[2], 0x1234abcd);
    EXPECT_EQ(r.moments[2].joint8[255 * 12 + 11], 0xabcd);
    EXPECT_EQ(r.moments[2].joint_bounds.size(), 4);
    EXPECT_EQ(r.densification_info, b.densification_info);
    EXPECT_TRUE(r.fp16_parameters);
    EXPECT_TRUE(r.fp16_shn);
    EXPECT_TRUE(loaded->fp16_parameters);
    EXPECT_TRUE(loaded->fp16_shn);
    EXPECT_EQ(loaded->param_step_count, s.param_step_count);
    EXPECT_EQ(std::bit_cast<uint32_t>(loaded->median_size), std::bit_cast<uint32_t>(s.median_size));
    EXPECT_EQ(loaded->covered_log_size_floor, s.covered_log_size_floor);
    std::filesystem::remove_all(dir);
}
TEST(OutOfCoreStoreContracts, MultiBlockCheckpointRoundTrip) {
    GlobalGaussianStore s;
    s.block_capacity = 256;
    s.allocate_new_slots(600);
    s.param_step_count = {1, 2, 3, 4, 5, 6};
    s.median_size = std::bit_cast<float>(uint32_t{0x3f123456});
    s.covered_log_size_floor = -1.25f;
    auto dir = temp_dir("multi-block");
    std::filesystem::remove_all(dir);
    ASSERT_TRUE(ExternalStoreCheckpoint::save(s, dir));
    auto loaded = ExternalStoreCheckpoint::load(dir);
    ASSERT_TRUE(loaded) << loaded.error();
    ASSERT_EQ(loaded->blocks.size(), 3);
    EXPECT_EQ(loaded->next_gaussian_id_, 600);
    EXPECT_EQ(loaded->id_to_slot_, s.id_to_slot_);
    EXPECT_EQ(loaded->param_step_count, s.param_step_count);
    EXPECT_EQ(std::bit_cast<uint32_t>(loaded->median_size), std::bit_cast<uint32_t>(s.median_size));
    EXPECT_EQ(loaded->covered_log_size_floor, s.covered_log_size_floor);
    std::filesystem::remove_all(dir);
}
TEST(OutOfCoreStoreContracts, GeometricDriftUpperBoundsZeroGradientAdam) {
    for (int k : {1, 2, 5, 11})
        for (float lr : {.001f, .03f})
            for (float b1 : {.5f, .9f})
                for (float b2 : {.8f, .99f}) {
                    std::vector<LrHistoryEntry> history;
                    double displacement = 0, m = 1, v = 1;
                    constexpr double eps = 1e-8;
                    for (int j = 1; j <= k; ++j) {
                        LrHistoryEntry e;
                        e.step = j;
                        e.lr_means = lr;
                        e.beta1 = b1;
                        e.beta2 = b2;
                        e.eps = eps;
                        history.push_back(e);
                        m *= b1;
                        v *= b2;
                        double mh = m / (1 - std::pow(double(b1), j));
                        double vh = v / (1 - std::pow(double(b2), j));
                        displacement += lr * mh / (std::sqrt(vh) + eps);
                    }
                    EXPECT_GE(compute_geometric_drift_bound(history, 0, k, 1.0f), displacement);
                }
    std::vector<LrHistoryEntry> tiny_history;
    constexpr double eps = 1e-8, m0 = 1e-24, v0 = 1e-40, beta1 = .99, beta2 = .1;
    double m = m0, v = v0, actual = 0;
    for (int j = 1; j <= 8; ++j) {
        LrHistoryEntry e;
        e.step = j - 1;
        e.lr_means = .01f;
        e.beta1 = beta1;
        e.beta2 = beta2;
        e.eps = eps;
        tiny_history.push_back(e);
        m *= beta1;
        v *= beta2;
        const double mh = m / (1 - std::pow(beta1, j)), vh = v / (1 - std::pow(beta2, j));
        actual += .01 * mh / (std::sqrt(vh) + eps);
    }
    const float committed_ratio = static_cast<float>(m0 / (std::sqrt(v0) + eps));
    EXPECT_GE(compute_geometric_drift_bound(tiny_history, 0, 8, committed_ratio), actual);
}
TEST(OutOfCoreStoreContracts, CheckpointHistoryAndCorruptionDiagnostics) {
    GlobalGaussianStore s;
    s.block_capacity = 256;
    s.allocate_new_slots(2);
    s.record_lr_step({.step = 3, .lr_means = .01f, .lr_sh0 = .02f, .lr_shN = .03f, .lr_scaling = .04f, .lr_rotation = .05f, .lr_opacity = .06f, .beta1 = .91f, .beta2 = .98f, .eps = 1e-7f});
    s.record_decay_epoch({.iter = 4, .train_t = .5f, .opacity_decay = .2f, .scale_decay = .3f, .covered_log_size_floor = -.4f, .opaque_preserving_decay = true, .opacity_decay_rendered_only = true, .scale_decay_rendered_only = false});
    auto dir = temp_dir("integrity");
    std::filesystem::remove_all(dir);
    ASSERT_TRUE(ExternalStoreCheckpoint::save(s, dir));
    auto loaded = ExternalStoreCheckpoint::load(dir);
    ASSERT_TRUE(loaded) << loaded.error();
    ASSERT_EQ(loaded->lr_history_.size(), 1);
    ASSERT_EQ(loaded->decay_history_.size(), 1);
    EXPECT_EQ(std::bit_cast<uint32_t>(loaded->lr_history_[0].lr_means), std::bit_cast<uint32_t>(s.lr_history_[0].lr_means));
    EXPECT_EQ(std::bit_cast<uint64_t>(loaded->lr_history_[0].beta2), std::bit_cast<uint64_t>(s.lr_history_[0].beta2));
    EXPECT_EQ(loaded->decay_history_[0].iter, s.decay_history_[0].iter);
    EXPECT_EQ(std::bit_cast<uint32_t>(loaded->decay_history_[0].covered_log_size_floor), std::bit_cast<uint32_t>(s.decay_history_[0].covered_log_size_floor));
    EXPECT_EQ(loaded->decay_history_[0].opacity_decay_rendered_only, s.decay_history_[0].opacity_decay_rendered_only);
    ASSERT_EQ(loaded->blocks.size(), s.blocks.size());
    EXPECT_EQ(loaded->blocks[0].free_mask, s.blocks[0].free_mask);
    EXPECT_EQ(loaded->blocks[0].aabb.min[0], s.blocks[0].aabb.min[0]);
    auto block = block_path(dir, 0);
    {
        std::fstream f(block, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(0);
        char c;
        f.read(&c, 1);
        f.clear();
        f.seekp(0);
        c ^= 1;
        f.write(&c, 1);
    }
    auto corrupt = ExternalStoreCheckpoint::load(dir);
    ASSERT_FALSE(corrupt);
    EXPECT_NE(corrupt.error().find("checksum mismatch"), std::string::npos);
    EXPECT_NE(corrupt.error().find("observed"), std::string::npos);
    ASSERT_TRUE(ExternalStoreCheckpoint::save(s, dir));
    block = block_path(dir, 0);
    std::filesystem::resize_file(block, 8);
    auto truncated = ExternalStoreCheckpoint::load(dir);
    ASSERT_FALSE(truncated);
    EXPECT_TRUE(truncated.error().find("checksum mismatch") != std::string::npos || truncated.error().find("truncated") != std::string::npos);
    std::filesystem::remove_all(dir);
}
