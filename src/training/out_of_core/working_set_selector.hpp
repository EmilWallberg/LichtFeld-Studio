// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "block_directory.hpp"
#include <expected>
#include <span>
#include <string>
#include <vector>
namespace lfs::training::ooc {
    struct WindowTelemetry {
        size_t visible_blocks = 0, resident_blocks = 0, dropped_blocks = 0, hydrated_blocks = 0, evicted_blocks = 0;
        double dropped_weight_ub = 0;
    };
    struct WorkingSet {
        std::vector<uint32_t> visible, keep, evict, hydrate;
        WindowTelemetry telemetry;
    };
    struct SelectorOptions {
        size_t budget_blocks = 0;
        bool allow_approx_drop = false;
        float scene_scale = 1;
        std::span<const uint32_t> prev_resident{};
    };
    class WorkingSetSelector {
    public:
        static std::expected<WorkingSet, std::string> select(const BlockDirectory&, const CameraFrustumParams&, const SelectorOptions& = {});
        static std::expected<WorkingSet, std::string> select_for_window(const BlockDirectory&, std::span<const CameraFrustumParams>, const SelectorOptions& = {});
    };
} // namespace lfs::training::ooc