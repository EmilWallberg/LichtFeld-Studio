// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>
namespace lfs::training::ooc {
    struct CameraPose {
        float pos[3]{};
        float forward[3]{0, 0, 1};
    };
    class WindowedCameraSampler {
    public:
        using VisibleBlocks = std::function<std::vector<uint32_t>(size_t)>;
        WindowedCameraSampler(std::vector<CameraPose> cameras, float scene_extent, size_t budget, VisibleBlocks visible_blocks, uint64_t seed = 0x4c46535f73616d70ULL, size_t max_window_cameras = 16);
        std::optional<std::vector<size_t>> next(size_t batch_size);
        void reset(std::optional<size_t> seed = std::nullopt);
        void skip(size_t count);
        bool grouped() const { return false; }
        const std::vector<size_t>& current_window_cameras() const;
        size_t window_id_for_step(size_t step) const;

    private:
        void build();
        std::vector<CameraPose> cameras_;
        float extent_;
        size_t budget_, max_window_cameras_, cursor_ = 0, epoch_ = 0;
        VisibleBlocks visible_blocks_;
        uint64_t seed_;
        std::vector<size_t> order_, offsets_;
    };
} // namespace lfs::training::ooc