// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "ooc_types.hpp"
#include <array>
#include <string>
#include <vector>
namespace lfs::training::ooc {
    struct MomentPayload {
        std::vector<float> exp_avg, exp_avg_sq;
        std::vector<uint32_t> joint16;
        std::vector<uint16_t> joint8;
        std::vector<float> joint_bounds;
    };
    class StorageBlock {
    public:
        BlockId id = kInvalidBlockId;
        size_t capacity = 0, live_count = 0;
        int64_t last_step = 0;
        bool dirty = false;
        Aabb3f aabb;
        float max_log_scale = 0, max_opacity = 0;
        BlockMomentumBounds momentum_bounds;
        int sh_degree = 0;
        ShNCodecMode shn_mode = ShNCodecMode::Fp32;
        MomentCodecMode moment_mode = MomentCodecMode::Fp32;
        std::array<MomentCodecMode, 6> moment_modes{};
        bool fp16_parameters = false;
        bool fp16_shn = false;
        bool peak_rows_enabled = false, has_frozen_rows = false;
        std::vector<GaussianId> ids;
        std::vector<uint8_t> free_mask;
        std::vector<float> means, sh0, shN, scaling, rotation, opacity;
        std::vector<uint16_t> shN_q16;
        std::vector<float> shN_bounds;
        std::array<MomentPayload, 6> moments;
        std::array<int64_t, 6> param_step_count{};
        bool refine_weight_enabled = false;
        std::vector<float> refine_weight_max;
        std::vector<float> blend_peak, renders;
        std::vector<uint8_t> frozen_mask;
        bool densification_info_enabled = false;
        uint32_t densification_channels = 0;
        std::vector<float> densification_info;
        // Per-block MRNF row payloads are checkpointed with the rest of the block state.
        std::vector<float> rendered_count, precomputed_edge_scores, edge_score_sum, edge_view_scores, step_blend_peak;
        std::vector<uint8_t> far_field_mask, raw_support_mask, flat_class_mask, exchange_free_before_growth;
        std::vector<float> exchange_importance_sum, exchange_birth, exchange_view_count, exchange_window_views;
        std::vector<float> ray_depth_state;
        std::array<std::vector<int32_t>, 4> temporal_motion_rows;
        // Encoded per-row Adam clocks preserve lazy updates across residency changes.
        std::vector<uint16_t> shn_lazy_last_step, geom_lazy_last_step;
        void enable_refine_weight() {
            refine_weight_enabled = true;
            refine_weight_max.resize(capacity);
        }

        void enable_densification_info(uint32_t channels = 0) {
            densification_info_enabled = channels != 0;
            densification_channels = channels;
            densification_info.resize(capacity * channels);
        }
        StorageBlock() = default;
        StorageBlock(BlockId id, size_t capacity, int sh_degree, ShNCodecMode shn = ShNCodecMode::Fp32, MomentCodecMode moments = MomentCodecMode::Fp32, bool peak = false, bool frozen = false);
        StorageBlock(BlockId id, size_t capacity, int sh_degree, ShNCodecMode shn, std::array<MomentCodecMode, 6> moments, bool peak = false, bool frozen = false);
        size_t allocate_slot(GaussianId id);
        void mark_free(size_t slot);
        void recompute_exact_bounds();
        bool validate_invariants(std::string* error = nullptr) const;
        size_t shn_cells_per_row() const noexcept { return static_cast<size_t>(3 * (((sh_degree + 1) * (sh_degree + 1)) - 1)); }
        size_t moment_cells_per_row(size_t group) const noexcept {
            const size_t cells[] = {3, 3, ((shn_cells_per_row() + 3) / 4) * 4, 3, 4, 1};
            return group < 6 ? cells[group] : 0;
        }
        size_t moment_index(size_t group, size_t row, size_t component) const noexcept {
            const size_t cells = moment_cells_per_row(group);
            if (group == 2)
                return (((row / 32) * (cells / 4) + component / 4) * 32 + row % 32) * 4 + component % 4;
            return row * cells + component;
        }
    };
} // namespace lfs::training::ooc
