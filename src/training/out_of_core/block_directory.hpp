// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace lfs::training::ooc {
    struct BlockVisibilityEntry {
        uint32_t block_id = 0;
        float aabb_min[3]{};
        float aabb_max[3]{};
        float drift_bound = 0;
        float max_log_scale_ub = 0;
        float max_opacity_ub = 0;
        uint32_t live_count = 0;
        uint32_t capacity = 0;
    };

    struct CameraFrustumParams {
        float w2c[12]{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
        float fx = 1, fy = 1, cx = 0, cy = 0;
        int width = 0, height = 0;
        int tile_x_offset = 0, tile_y_offset = 0;
        float near_plane = 0.01f, far_plane = 1e10f;
        bool mip_filter = false;
        float dilation_scale = 1;
        bool is_pinhole_compatible = true;
    };

    class BlockDirectory {
    public:
        explicit BlockDirectory(std::vector<BlockVisibilityEntry> entries = {});
        bool update(const BlockVisibilityEntry& entry);
        const BlockVisibilityEntry* find(uint32_t block_id) const noexcept;
        std::span<const BlockVisibilityEntry> entries() const noexcept { return entries_; }

    private:
        std::vector<BlockVisibilityEntry> entries_;
        std::vector<size_t> index_by_id_;
    };
} // namespace lfs::training::ooc