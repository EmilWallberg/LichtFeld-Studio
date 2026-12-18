// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "out_of_core/block_directory.hpp"
#include "out_of_core/windowed_camera_sampler.hpp"
#include "out_of_core/working_set_selector.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <string>
#include <vector>

using namespace lfs::training::ooc;
namespace {
    BlockVisibilityEntry block(uint32_t id, float x, float y, float z, float scale = 0, float opacity = 1,
                               uint32_t live = 1, uint32_t capacity = 1) {
        BlockVisibilityEntry b;
        b.block_id = id;
        b.aabb_min[0] = b.aabb_max[0] = x;
        b.aabb_min[1] = b.aabb_max[1] = y;
        b.aabb_min[2] = b.aabb_max[2] = z;
        b.max_log_scale_ub = scale;
        b.max_opacity_ub = opacity;
        b.live_count = live;
        b.capacity = capacity;
        return b;
    }
    CameraFrustumParams camera() {
        CameraFrustumParams c;
        c.width = 100;
        c.height = 100;
        c.fx = c.fy = 100;
        c.cx = c.cy = 50;
        return c;
    }
    bool overlaps_without_pixel_pad(float center_x_px, float z, float half_extent) {
        return center_x_px + half_extent >= 0 && center_x_px - half_extent <= 112;
    }
} // namespace

TEST(OutOfCoreVisibilityContracts, DirectorySparseIdsRemainMissing) {
    BlockDirectory directory;
    ASSERT_TRUE(directory.update(block(2, 0, 0, 2)));
    ASSERT_TRUE(directory.update(block(0, 0, 0, 2)));
    EXPECT_EQ(directory.find(1), nullptr) << "observed missing ID resolved to a block, expected nullptr";
    ASSERT_NE(directory.find(2), nullptr);
    EXPECT_EQ(directory.find(2)->block_id, 2u);
    ASSERT_NE(directory.find(0), nullptr);
    EXPECT_EQ(directory.find(0)->block_id, 0u);
}

TEST(OutOfCoreVisibilityContracts, FastGsDepthCancellationIsOutwardBounded) {
    auto c = camera();
    c.near_plane = .02f;
    c.w2c[0] = c.w2c[1] = c.w2c[2] = 0.f;
    c.w2c[4] = c.w2c[5] = c.w2c[6] = 0.f;
    c.w2c[8] = .5f;
    c.w2c[9] = 0.f;
    c.w2c[10] = std::sqrt(.75f);
    c.w2c[11] = -131072.f;
    const auto b = block(8, 262144.f, 0.f, .0105f, -10.f);
    BlockDirectory directory({b});
    const float fastgs_depth = c.w2c[8] * b.aabb_min[0] + c.w2c[9] * b.aabb_min[1] +
                               c.w2c[10] * b.aabb_min[2] + c.w2c[11];
    ASSERT_LT(fastgs_depth, c.near_plane) << "observed FastGS-rounded depth=" << fastgs_depth << ", expected below near plane";
    auto result = WorkingSetSelector::select(directory, c);
    ASSERT_TRUE(result) << "expected successful conservative selection; observed error=" << result.error();
    EXPECT_EQ(result->visible, (std::vector<uint32_t>{8}))
        << "observed visible count=" << result->visible.size() << ", expected 1 after outward FP bound";
}

TEST(OutOfCoreVisibilityContracts, TinyOffEdgeSplatUsesDilationPixelPad) {
    auto c = camera();
    c.mip_filter = true;
    const float pad_px = 3.34f * std::sqrt(.1f) + 1.f;
    const float center_x_px = -.8f;
    ASSERT_GT(center_x_px + pad_px, 0.f) << "observed footprint end=" << center_x_px + pad_px << ", expected > 0";
    ASSERT_FALSE(overlaps_without_pixel_pad(center_x_px, 2.f, .001f))
        << "observed no-pad overlap=true, expected false";
    BlockDirectory d({block(1, (center_x_px - c.cx) * 2.f / c.fx, 0, 2, -10)});
    auto result = WorkingSetSelector::select(d, c);
    ASSERT_TRUE(result) << "expected successful selection; observed error=" << result.error();
    EXPECT_EQ(result->visible, (std::vector<uint32_t>{1}))
        << "observed visible count=" << result->visible.size() << ", expected 1 (pad_px=" << pad_px << ")";
}

TEST(OutOfCoreVisibilityContracts, WideFovLargeSplatUsesEwaSecant) {
    auto c = camera();
    c.width = c.height = 1000;
    c.fx = c.fy = 100;
    c.cx = c.cy = 500;
    const float right_clip = (1.15f * c.width - c.cx) / c.fx;
    const float tx_max = std::max(std::abs((-0.15f * c.width - c.cx) / c.fx), std::abs(right_clip));
    const float secant = std::sqrt(1.f + tx_max * tx_max);
    ASSERT_GT(secant, 1.f) << "observed secant=" << secant << ", expected > 1";
    // Center at clip_right; the secant-expanded radius reaches back into the image.
    BlockDirectory d({block(2, right_clip * 2.f, 0, 2, -1)});
    auto result = WorkingSetSelector::select(d, c);
    ASSERT_TRUE(result) << "expected successful selection; observed error=" << result.error();
    EXPECT_EQ(result->visible, (std::vector<uint32_t>{2}))
        << "observed visible count=" << result->visible.size() << ", expected 1 (clip_right=" << right_clip << ", secant=" << secant << ")";
}

TEST(OutOfCoreVisibilityContracts, NearPlaneStraddleAndInsideCameraRemainVisible) {
    auto c = camera();
    c.near_plane = .1f;
    auto straddling = block(3, 0, 0, .1f);
    straddling.aabb_min[2] = -.05f;
    BlockDirectory d({straddling});
    auto result = WorkingSetSelector::select(d, c);
    ASSERT_TRUE(result) << "expected successful selection; observed error=" << result.error();
    EXPECT_EQ(result->visible, (std::vector<uint32_t>{3})) << "observed count=" << result->visible.size() << ", expected 1";
    const float projected_radius = 3.34f * std::exp(std::min(straddling.max_log_scale_ub, 20.f)) * c.fx / c.near_plane;
    EXPECT_TRUE(std::isfinite(projected_radius)) << "observed projected radius=" << projected_radius << ", expected finite clamped area";
    auto inside = block(4, 0, 0, 0);
    inside.aabb_min[0] = inside.aabb_min[1] = inside.aabb_min[2] = -.2f;
    inside.aabb_max[0] = inside.aabb_max[1] = inside.aabb_max[2] = .2f;
    BlockDirectory inside_directory({inside});
    auto inside_result = WorkingSetSelector::select(inside_directory, c);
    ASSERT_TRUE(inside_result) << "expected successful selection; observed error=" << inside_result.error();
    EXPECT_EQ(inside_result->visible, (std::vector<uint32_t>{4})) << "camera-inside block observed count=" << inside_result->visible.size() << ", expected 1";
}

TEST(OutOfCoreVisibilityContracts, DepthAndOpacityRejectOnlyTheirOwnBounds) {
    auto c = camera();
    c.near_plane = .1f;
    BlockDirectory d({block(5, 0, 0, .01f, 20), block(6, 0, 0, 2, 0, .001f)});
    auto result = WorkingSetSelector::select(d, c);
    ASSERT_TRUE(result) << "expected successful selection; observed error=" << result.error();
    EXPECT_TRUE(result->visible.empty()) << "observed visible count=" << result->visible.size() << ", expected 0 (behind-camera and below 1/255 opacity)";
}

TEST(OutOfCoreVisibilityContracts, GutCameraFailsFastWithUndistortDiagnostic) {
    auto c = camera();
    c.is_pinhole_compatible = false;
    BlockDirectory d({block(7, 0, 0, 2)});
    auto result = WorkingSetSelector::select(d, c);
    ASSERT_FALSE(result) << "observed successful result, expected non-pinhole failure";
    EXPECT_NE(result.error().find("--undistort"), std::string::npos)
        << "observed diagnostic='" << result.error() << "', expected --undistort guidance";
}

TEST(OutOfCoreVisibilityContracts, BudgetFailureRankingDroppedWeightAndResidentHysteresis) {
    auto c = camera();
    BlockDirectory d({block(10, 0, 0, 2, 0, .8f), block(11, 0, 0, 2, 0, .8f),
                      block(12, 0, 0, 20, 0, .005f), block(13, 0, 0, 40, 0, .005f)});
    SelectorOptions options;
    options.budget_blocks = 2;
    auto failure = WorkingSetSelector::select(d, c, options);
    ASSERT_FALSE(failure) << "observed success, expected ResourceExhausted";
    EXPECT_NE(failure.error().find("ResourceExhausted"), std::string::npos)
        << "observed error='" << failure.error() << "', expected ResourceExhausted";
    EXPECT_NE(failure.error().find("4"), std::string::npos) << "observed error='" << failure.error() << "', expected visible count 4";
    EXPECT_NE(failure.error().find("2"), std::string::npos) << "observed error='" << failure.error() << "', expected budget 2";

    options.allow_approx_drop = true;
    options.scene_scale = 1.f;
    const std::vector<uint32_t> foreground_resident{11};
    options.prev_resident = foreground_resident;
    auto result = WorkingSetSelector::select(d, c, options);
    ASSERT_TRUE(result) << "expected successful approximate selection; observed error=" << result.error();
    EXPECT_EQ(result->visible, (std::vector<uint32_t>{10, 11}))
        << "observed kept ids=" << (result->visible.empty() ? 0 : result->visible.front()) << ", expected foreground ids 10 and 11";
    EXPECT_EQ(result->telemetry.dropped_blocks, 2u) << "observed dropped=" << result->telemetry.dropped_blocks << ", expected 2";
    const auto expected_score = [&](float depth, float opacity) {
        const float error = static_cast<float>(4.0 * std::numeric_limits<float>::epsilon() * depth);
        const double z = depth - error;
        const double scale = 3.34 * std::exp(0.f);
        const double left = (-.15 * 100 - 50) / 100;
        const double right = (1.15 * 100 - 50) / 100;
        const double tx = std::max(std::abs(left), std::abs(right));
        const double pad = 3.34 * std::sqrt(.3) + 1.;
        const double radius = scale * std::sqrt(1. + tx * tx) * 100. / z + pad;
        const double area = std::min(112. * 112., 4. * radius * radius);
        return area * static_cast<double>(opacity) / (1. + z / 1.f);
    };
    const double expected_dropped_weight = expected_score(20.f, .005f) + expected_score(40.f, .005f);

    EXPECT_NEAR(result->telemetry.dropped_weight_ub, expected_dropped_weight, 1e-8)
        << "observed dropped weight=" << result->telemetry.dropped_weight_ub << ", expected " << expected_dropped_weight;

    BlockDirectory ties({block(20, 0, 0, 2, 0, .5f), block(21, 0, 0, 2, 0, .5f)});
    options.budget_blocks = 1;
    const std::vector<uint32_t> tie_resident{21};
    options.prev_resident = tie_resident;
    auto tie_result = WorkingSetSelector::select(ties, c, options);
    ASSERT_TRUE(tie_result) << "expected successful resident tie-break; observed error=" << tie_result.error();
    EXPECT_EQ(tie_result->visible, (std::vector<uint32_t>{21})) << "observed id=" << (tie_result->visible.empty() ? 0 : tie_result->visible.front()) << ", expected resident 21 via 1.1x hysteresis";
}

TEST(OutOfCoreVisibilityContracts, ApproximateWindowReservesEveryCamera) {
    auto first = camera();
    auto second = camera();
    second.w2c[3] = -1000.f;
    const std::array<CameraFrustumParams, 2> cameras{first, second};
    BlockDirectory directory({block(40, 0, 0, 2, 0, .8f), block(41, 0, 0, 3, 0, .8f),
                              block(42, 1000, 0, 2, 0, .005f), block(43, 1000, 0, 3, 0, .005f)});
    SelectorOptions options;
    options.budget_blocks = 2;
    options.allow_approx_drop = true;
    auto result = WorkingSetSelector::select_for_window(directory, cameras, options);
    ASSERT_TRUE(result) << "expected successful per-camera reservation; observed error=" << result.error();
    EXPECT_EQ(result->visible, (std::vector<uint32_t>{40, 42}))
        << "observed selected IDs=" << (result->visible.empty() ? 0 : result->visible.front())
        << ", expected best visible block 40 for camera 0 and 42 for camera 1";
}

TEST(OutOfCoreVisibilityContracts, WindowedSamplerResumeMortonPackingAndTransition) {
    std::vector<CameraPose> poses(20);
    for (size_t i = 0; i < poses.size(); ++i)
        poses[i].pos[0] = static_cast<float>(i);
    auto one = [](size_t camera_id) { return std::vector<uint32_t>{static_cast<uint32_t>(camera_id)}; };
    WindowedCameraSampler a(poses, 100, 8, one), b(poses, 100, 8, one);
    EXPECT_FALSE(a.grouped()) << "observed grouped=" << a.grouped() << ", expected false";
    a.skip(7);
    for (int i = 0; i < 7; ++i)
        (void)b.next(1);
    EXPECT_EQ(a.next(3), b.next(3)) << "skip(7) continuation differs from seven stepped samples";
    const auto windows = a.current_window_cameras();
    EXPECT_GE(windows.size(), 1u) << "observed window size=0, expected >=1";
    EXPECT_LE(windows.size(), 16u) << "observed window size=" << windows.size() << ", expected <=16";

    std::vector<CameraPose> opposite(2);
    opposite[0].forward[2] = 1.f;
    opposite[1].forward[2] = -1.f;
    WindowedCameraSampler facing(opposite, 100, 100, one);
    const auto first = facing.next(1);
    const auto second = facing.next(1);
    ASSERT_TRUE(first && second) << "observed missing sample(s), expected two cameras";
    EXPECT_NE(first->front(), second->front()) << "co-located opposite-facing cameras collapsed to one sample";
    EXPECT_EQ(first->front(), 1u) << "observed first camera=" << first->front() << ", expected negative-Z look-at key first";

    auto three = [](size_t camera_id) {
        const auto first = static_cast<uint32_t>(camera_id * 3);
        return std::vector<uint32_t>{first, first + 1, first + 2};
    };
    WindowedCameraSampler unlimited(poses, 1, 0, three, 0x4c46535f73616d70ULL, 5);
    for (size_t step = 0; step < poses.size(); step += 5) {
        const size_t window_id = unlimited.window_id_for_step(step);
        size_t window_size = 1;
        while (step + window_size < poses.size() &&
               unlimited.window_id_for_step(step + window_size) == window_id)
            ++window_size;
        EXPECT_EQ(window_size, std::min<size_t>(5, poses.size() - step))
            << "unlimited-budget window size=" << window_size << ", expected up to 5 cameras";
    }

    WindowedCameraSampler packed(poses, 1, 10, three);
    std::vector<size_t> seen;
    const auto all = packed.next(poses.size());
    ASSERT_TRUE(all) << "observed no cameras, expected " << poses.size();
    seen = *all;
    for (size_t step = 0; step < seen.size(); ++step) {
        const size_t window_id = packed.window_id_for_step(step);
        size_t begin = step;
        while (begin > 0 && packed.window_id_for_step(begin - 1) == window_id)
            --begin;
        size_t end = step + 1;
        while (end < seen.size() && packed.window_id_for_step(end) == window_id)
            ++end;
        const size_t window_size = end - begin;
        EXPECT_GE(window_size, 1u) << "observed window size=" << window_size << ", expected >=1";
        EXPECT_LE(window_size, 16u) << "observed window size=" << window_size << ", expected <=16";
        EXPECT_LE(window_size * 3, 8u) << "observed camera cost=" << window_size * 3 << ", expected <= floor(.85*10)=8";
    }

    std::vector<CameraPose> overlapping(4);
    auto shared = [](size_t) { return std::vector<uint32_t>{1, 2, 2, 3}; };
    WindowedCameraSampler shared_views(overlapping, 100, 4, shared);
    EXPECT_EQ(shared_views.window_id_for_step(0), shared_views.window_id_for_step(3))
        << "observed window ids=" << shared_views.window_id_for_step(0) << " and " << shared_views.window_id_for_step(3) << ", expected shared union window";
    EXPECT_EQ(shared_views.current_window_cameras().size(), 4u)
        << "observed packed camera count=" << shared_views.current_window_cameras().size() << ", expected 4 for overlapping union size 3";

    WindowedCameraSampler empty({}, 1, 10, {});
    EXPECT_NO_THROW(empty.skip(10)) << "empty sampler skip(10) must terminate";

    auto c = camera();
    BlockDirectory directory({block(30, 0, 0, 2), block(31, 0, 0, 5), block(32, 500, 0, 2)});
    SelectorOptions transition;
    const std::vector<uint32_t> previous_resident{30, 32, 99};
    transition.prev_resident = previous_resident;
    auto changed = WorkingSetSelector::select_for_window(directory, std::span(&c, 1), transition);
    ASSERT_TRUE(changed) << "expected successful transition; observed error=" << changed.error();
    EXPECT_EQ(changed->keep, (std::vector<uint32_t>{30})) << "observed keep count=" << changed->keep.size() << ", expected {30}";
    EXPECT_EQ(changed->evict, (std::vector<uint32_t>{32, 99})) << "observed evict count=" << changed->evict.size() << ", expected {32,99}";
    EXPECT_EQ(changed->hydrate, (std::vector<uint32_t>{31})) << "observed hydrate count=" << changed->hydrate.size() << ", expected {31}";
}
