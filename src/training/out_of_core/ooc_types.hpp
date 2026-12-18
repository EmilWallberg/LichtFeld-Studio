// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>
namespace lfs::training::ooc {
    using GaussianId = uint64_t;
    inline constexpr GaussianId kInvalidGaussianId = UINT64_MAX;
    using BlockId = uint32_t;
    inline constexpr BlockId kInvalidBlockId = UINT32_MAX;
    inline constexpr size_t kCodecSubBlockSize = 256;
    inline constexpr size_t kDefaultBlockCapacity = 4096;
    inline size_t normalize_ooc_block_capacity(size_t raw_block_capacity) {
        const size_t capacity = std::max(raw_block_capacity, kCodecSubBlockSize);
        return ((capacity + kCodecSubBlockSize - 1) / kCodecSubBlockSize) * kCodecSubBlockSize;
    }
    inline size_t align_ooc_padded_capacity(size_t capacity, size_t raw_block_capacity) {
        if (capacity == 0)
            return 0;
        const size_t block_capacity = normalize_ooc_block_capacity(raw_block_capacity);
        return ((capacity + block_capacity - 1) / block_capacity) * block_capacity;
    }
    struct Aabb3f {
        float min[3]{std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()};
        float max[3]{-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
        bool empty() const noexcept { return min[0] > max[0] || min[1] > max[1] || min[2] > max[2]; }
        void reset() noexcept {
            for (int i = 0; i < 3; ++i) {
                min[i] = std::numeric_limits<float>::infinity();
                max[i] = -min[i];
            }
        }
        void expand(float x, float y, float z) noexcept {
            const float p[]{x, y, z};
            for (int i = 0; i < 3; ++i) {
                min[i] = std::min(min[i], p[i]);
                max[i] = std::max(max[i], p[i]);
            }
        }
        bool valid() const noexcept { return !empty() && std::isfinite(min[0]) && std::isfinite(min[1]) && std::isfinite(min[2]) && std::isfinite(max[0]) && std::isfinite(max[1]) && std::isfinite(max[2]); }
        Aabb3f inflated(float pad) const noexcept {
            auto b = *this;
            if (!b.empty())
                for (int i = 0; i < 3; ++i) {
                    b.min[i] -= pad;
                    b.max[i] += pad;
                }
            return b;
        }
    };
    struct BlockMomentumBounds {
        float max_step_ratio_means = 0, max_step_ratio_scale = 0, max_step_ratio_opacity = 0;
    };
    struct LrHistoryEntry {
        int64_t step = 0;
        float lr_means = 0, lr_sh0 = 0, lr_shN = 0, lr_scaling = 0, lr_rotation = 0, lr_opacity = 0;
        double beta1 = .9, beta2 = .999;
        float eps = 1e-8f;
    };
    // Conservative sum of per-step Adam displacement bounds for a fixed committed ratio.
    inline double compute_geometric_drift_bound(std::span<const LrHistoryEntry> history, int64_t last_step, int64_t current_step, float ratio) {
        double bound = 0.0;
        for (const auto& e : history) {
            if (e.step <= last_step || e.step > current_step)
                continue;
            const int64_t j = e.step - last_step;
            const double b1 = e.beta1, b2 = e.beta2;
            if (j <= 0 || b1 < 0 || b1 >= 1 || b2 < 0 || b2 >= 1)
                continue;
            const double t = static_cast<double>(last_step);
            const double m = std::pow(b1, static_cast<double>(j)) /
                             (1.0 - std::pow(b1, t + static_cast<double>(j)));
            const double v = std::pow(b2, static_cast<double>(j)) /
                             (1.0 - std::pow(b2, t + static_cast<double>(j)));
            if (v > 0.0)
                bound += std::abs(static_cast<double>(e.lr_means)) *
                         std::max(0.0, static_cast<double>(ratio)) * m *
                         std::max(1.0, 1.0 / std::sqrt(v));
        }
        return bound;
    }
    struct DecayEpoch {
        int64_t iter = 0;
        float train_t = 0, opacity_decay = 0, scale_decay = 0, covered_log_size_floor = 0;
        bool opaque_preserving_decay = false, opacity_decay_rendered_only = false, scale_decay_rendered_only = false;
    };
    enum class ShNCodecMode : uint8_t { Fp32 = 0,
                                        Q16 = 1 };
    enum class MomentCodecMode : uint8_t { Fp32 = 0,
                                           Joint16 = 1,
                                           Joint8 = 2 };
    struct OutOfCoreConfig {
        bool enabled = false;
        size_t block_capacity = kDefaultBlockCapacity, working_set_budget_blocks = 0;
        float window_target_fill = .85f;
        size_t max_window_cameras = 16, min_window_cameras = 1;
        bool use_stock_sampler = false, allow_approx_drop = false;
        float fov_margin_rad = 0.05f, opacity_cull_threshold = 0.005f;
    };
} // namespace lfs::training::ooc
