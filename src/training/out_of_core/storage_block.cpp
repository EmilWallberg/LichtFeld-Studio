// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "storage_block.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>
namespace lfs::training::ooc {
    StorageBlock::StorageBlock(BlockId block_id, size_t n, int degree, ShNCodecMode shn, MomentCodecMode mc, bool peak, bool frozen)
        : StorageBlock(block_id, n, degree, shn, std::array<MomentCodecMode, 6>{mc, mc, mc, mc, mc, mc}, peak, frozen) {
        moment_mode = mc;
    }
    StorageBlock::StorageBlock(BlockId block_id, size_t n, int degree, ShNCodecMode shn, std::array<MomentCodecMode, 6> modes, bool peak, bool frozen)
        : id(block_id), capacity(n), sh_degree(degree), shn_mode(shn), moment_modes(modes), peak_rows_enabled(peak), has_frozen_rows(frozen), ids(n, kInvalidGaussianId), free_mask(n, 1), means(n * 3), sh0(n * 3), scaling(n * 3), rotation(n * 4), opacity(n) {
        if (n == 0 || n % kCodecSubBlockSize || degree < 0 || degree > 3)
            throw std::invalid_argument("block capacity must be a positive multiple of 256 and SH degree nonnegative");
        moment_mode = modes[0];
        std::fill(scaling.begin(), scaling.end(), -20.0f);
        std::fill(rotation.begin(), rotation.end(), 0.0f);
        for (size_t r = 0; r < n; ++r)
            rotation[r * 4] = 1.0f;
        std::fill(opacity.begin(), opacity.end(), -100.0f);
        const size_t sh_cells = shn_cells_per_row();
        const size_t sh_padded_cells = ((sh_cells + 3) / 4) * 4;
        if (shn == ShNCodecMode::Fp32)
            shN.resize(n * sh_cells);
        else {
            shN_q16.resize(n * sh_cells);
            shN_bounds.resize(n / kCodecSubBlockSize * 2);
        }
        const size_t element_counts[] = {3, 3, sh_padded_cells, 3, 4, 1};
        for (size_t group = 0; group < moments.size(); ++group) {
            auto& m = moments[group];
            const size_t cells = n * element_counts[group];
            if (modes[group] == MomentCodecMode::Fp32) {
                m.exp_avg.resize(cells);
                m.exp_avg_sq.resize(cells);
            } else {
                m.joint_bounds.resize(n / kCodecSubBlockSize * 4);
                if (modes[group] == MomentCodecMode::Joint16)
                    m.joint16.resize(cells);
                else
                    m.joint8.resize(cells);
            }
        }
        if (peak) {
            blend_peak.resize(n);
            renders.resize(n);
        }
        if (frozen)
            frozen_mask.resize(n);
        aabb.reset();
    }
    size_t StorageBlock::allocate_slot(GaussianId gid) {
        if (gid == kInvalidGaussianId)
            throw std::invalid_argument("invalid GaussianId");
        auto it = std::find(free_mask.begin(), free_mask.end(), uint8_t{1});
        if (it == free_mask.end())
            return capacity;
        size_t slot = static_cast<size_t>(it - free_mask.begin());
        free_mask[slot] = 0;
        ids[slot] = gid;
        ++live_count;
        dirty = true;
        return slot;
    }
    void StorageBlock::mark_free(size_t slot) {
        if (slot >= capacity)
            throw std::out_of_range("slot outside block");
        if (!free_mask[slot]) {
            free_mask[slot] = 1;
            ids[slot] = kInvalidGaussianId;
            --live_count;
            dirty = true;
        }
    }
    void StorageBlock::recompute_exact_bounds() {
        aabb.reset();
        max_log_scale = -std::numeric_limits<float>::infinity();
        max_opacity = -std::numeric_limits<float>::infinity();
        live_count = 0;
        for (size_t i = 0; i < capacity; ++i)
            if (!free_mask[i]) {
                ++live_count;
                aabb.expand(means[3 * i], means[3 * i + 1], means[3 * i + 2]);
                max_log_scale = std::max({max_log_scale, scaling[3 * i], scaling[3 * i + 1], scaling[3 * i + 2]});
                max_opacity = std::max(max_opacity, 1.0f / (1.0f + std::exp(-opacity[i])));
            }
        if (!live_count)
            max_log_scale = max_opacity = 0;
    }
    bool StorageBlock::validate_invariants(std::string* error) const {
        auto fail = [&](const char* s) {if(error)*error=s;return false; };
        if (!capacity || capacity % kCodecSubBlockSize)
            return fail("capacity is not a positive multiple of 256");
        if (ids.size() != capacity || free_mask.size() != capacity)
            return fail("slot metadata size mismatch");
        size_t live = 0;
        std::unordered_set<GaussianId> seen;
        for (size_t i = 0; i < capacity; ++i) {
            if (!free_mask[i]) {
                ++live;
                if (ids[i] == kInvalidGaussianId || !seen.insert(ids[i]).second)
                    return fail("invalid or duplicate live ID");
            }
        }
        if (live != live_count)
            return fail("live_count mismatch");
        if (means.size() != capacity * 3 || sh0.size() != capacity * 3 || scaling.size() != capacity * 3 || rotation.size() != capacity * 4 || opacity.size() != capacity)
            return fail("parameter payload size mismatch");
        const auto cells = capacity * shn_cells_per_row();
        if (shn_mode == ShNCodecMode::Fp32 ? (shN.size() != cells) : (shN_q16.size() != cells || shN_bounds.size() != capacity / kCodecSubBlockSize * 2))
            return fail("SHN payload size mismatch");
        const size_t element_counts[] = {3, 3, ((shn_cells_per_row() + 3) / 4) * 4, 3, 4, 1};
        for (size_t group = 0; group < moments.size(); ++group) {
            const auto& m = moments[group];
            const size_t cells = capacity * element_counts[group];
            if (moment_modes[group] == MomentCodecMode::Fp32 ? (m.exp_avg.size() != cells || m.exp_avg_sq.size() != cells) : (m.joint_bounds.size() != capacity / kCodecSubBlockSize * 4 || (moment_modes[group] == MomentCodecMode::Joint16 ? m.joint16.size() != cells : m.joint8.size() != cells)))
                return fail("moment payload size mismatch");
        }
        if (peak_rows_enabled ? (blend_peak.size() != capacity || renders.size() != capacity) : (!blend_peak.empty() || !renders.empty()))
            return fail("peak payload size mismatch");
        if (has_frozen_rows ? frozen_mask.size() != capacity : !frozen_mask.empty())
            return fail("frozen payload size mismatch");
        if (refine_weight_enabled ? refine_weight_max.size() != capacity : !refine_weight_max.empty())
            return fail("refine-weight payload size mismatch");
        if (densification_info_enabled
                ? (densification_channels == 0 || densification_info.size() != capacity * densification_channels)
                : !densification_info.empty())
            return fail("densification payload size mismatch");
        return true;
    }
} // namespace lfs::training::ooc
