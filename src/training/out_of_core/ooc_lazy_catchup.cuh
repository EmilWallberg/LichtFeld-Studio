// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "ooc_types.hpp"
#include <cstddef>
#include <cuda_runtime_api.h>
#include <span>
namespace lfs::training::ooc {
    struct LazyCatchupParams {
        float* params[6]{};
        float* exp_avg[6]{};
        float* exp_avg_sq[6]{};
        size_t elements_per_row[6]{};
        const uint8_t* free_mask = nullptr;
        const uint8_t* frozen_mask = nullptr;
        float* blend_peak = nullptr;
        const float* renders = nullptr;
        size_t num_rows = 0;
        int64_t last_step = 0, current_step = 0;
        int64_t param_step_count[6]{};
        float peak_half_life_steps = 800.f;
        float blend_peak_scale = 1.f;
        bool peak_rows_on = false;
    };
    void launch_ooc_lazy_catchup(const LazyCatchupParams& params,
                                 std::span<const LrHistoryEntry> lr_history, std::span<const DecayEpoch> decay_history,
                                 cudaStream_t stream = nullptr);
    struct OocBlockReductionParams {
        const float* means = nullptr;
        const float* scaling = nullptr;
        const float* opacity_raw = nullptr;
        const float* exp_avg[3]{}; // means, scaling, opacity
        const float* exp_avg_sq[3]{};
        const uint8_t* free_mask = nullptr;
        size_t num_blocks = 0, block_capacity = 0, total_gpu_rows = 0;
    };
    struct OocBlockReductionResult {
        float aabb_min[3], aabb_max[3];
        float max_log_scale, max_opacity;
        uint32_t live_count;
        float max_step_ratio_means, max_step_ratio_scale, max_step_ratio_opacity;
    };
    void launch_ooc_block_reduce(const OocBlockReductionParams& params,
                                 OocBlockReductionResult* device_results, float eps, cudaStream_t stream = nullptr);
} // namespace lfs::training::ooc
