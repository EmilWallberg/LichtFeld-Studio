// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "core/splat_data.hpp"
#include "ooc_coordinator.hpp"
#include "storage_block.hpp"
#include "training/optimizer/adam_optimizer.hpp"
#include <array>
#include <cuda_runtime.h>
#include <expected>
#include <span>
#include <string>

namespace lfs::training::ooc {
    struct WorkingSetBuffers {
        lfs::core::Tensor means;
        lfs::core::Tensor sh0;
        lfs::core::Tensor shN;
        lfs::core::Tensor shN_value_bounds;
        lfs::core::Tensor scaling;
        lfs::core::Tensor rotation;
        lfs::core::Tensor opacity;
        lfs::core::Tensor deleted;
        std::array<lfs::core::Tensor, 6> exp_avg;
        std::array<lfs::core::Tensor, 6> joint_bounds;
        std::array<lfs::core::Tensor, 6> grad;
        lfs::core::Tensor refine_weight_max;
        lfs::core::Tensor blend_peak;
        lfs::core::Tensor renders;
        lfs::core::Tensor frozen_mask;
        lfs::core::Tensor densification_info;
        lfs::core::Tensor rendered_count;
        lfs::core::Tensor precomputed_edge_scores;
        lfs::core::Tensor edge_score_sum;
        lfs::core::Tensor edge_view_scores;
        lfs::core::Tensor step_blend_peak;
        lfs::core::Tensor far_field_mask;
        lfs::core::Tensor raw_support_mask;
        lfs::core::Tensor flat_class_mask;
        lfs::core::Tensor exchange_importance_sum;
        lfs::core::Tensor exchange_birth;
        lfs::core::Tensor exchange_view_count;
        lfs::core::Tensor exchange_window_views;
        lfs::core::Tensor exchange_free_before_growth;
        lfs::core::Tensor ray_depth_state;
        std::array<lfs::core::Tensor, 4> temporal_motion_rows;
        lfs::core::Tensor shn_lazy_last_step;
        lfs::core::Tensor geom_lazy_last_step;
    };

    std::expected<WorkingSetBuffers, std::string> allocate_working_set_buffers(
        size_t num_blocks, size_t block_capacity, const GlobalGaussianStore& store,
        const lfs::core::SplatData& template_data, const AdamOptimizer& template_opt,
        const MrnfRowViews* mrnf);

    std::expected<void, std::string> copy_gpu_block_to_host(
        size_t gpu_block_idx, StorageBlock& dst, const lfs::core::SplatData& data,
        const AdamOptimizer& opt, const MrnfRowViews* mrnf, cudaStream_t stream);

    std::expected<void, std::string> copy_host_block_to_buffers(
        const StorageBlock& src, size_t dst_block_idx, WorkingSetBuffers& dst,
        const GlobalGaussianStore& store, cudaStream_t stream);

    std::expected<void, std::string> copy_gpu_block_to_buffers(
        size_t src_block_idx, const lfs::core::SplatData& src_data, const AdamOptimizer& src_opt,
        const MrnfRowViews* src_mrnf, size_t dst_block_idx, WorkingSetBuffers& dst,
        const GlobalGaussianStore& store, cudaStream_t stream);

    void install_working_set_buffers(
        WorkingSetBuffers&& bufs, size_t total_rows, lfs::core::SplatData& data,
        AdamOptimizer& opt, MrnfRowViews* mrnf);

    std::expected<void, std::string> copy_initial_moments_to_store(
        const AdamOptimizer& opt, GlobalGaussianStore& store, cudaStream_t stream);
    std::expected<void, std::string> copy_initial_moments_to_store(
        const AdamOptimizer& opt, GlobalGaussianStore& store, std::span<const size_t> permutation, cudaStream_t stream);
} // namespace lfs::training::ooc
