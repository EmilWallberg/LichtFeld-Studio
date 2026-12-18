// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "external_store_checkpoint.hpp"
#include "ooc_lazy_catchup.cuh"
#include "ooc_topology_hook.hpp"
#include "training/optimizer/adam_optimizer.hpp"
#include "windowed_camera_sampler.hpp"
#include "working_set_selector.hpp"

#include <array>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>

namespace lfs::training::ooc {
    struct MrnfRowViews {
        lfs::core::Tensor* refine_weight_max = nullptr;
        lfs::core::Tensor* blend_peak = nullptr;
        lfs::core::Tensor* renders = nullptr;
        lfs::core::Tensor* frozen_mask = nullptr;
        lfs::core::Tensor* free_mask = nullptr;
        lfs::core::Tensor* densification_info = nullptr;
        lfs::core::Tensor* rendered_count = nullptr;
        lfs::core::Tensor* precomputed_edge_scores = nullptr;
        lfs::core::Tensor* edge_score_sum = nullptr;
        lfs::core::Tensor* edge_view_scores = nullptr;
        lfs::core::Tensor* step_blend_peak = nullptr;
        lfs::core::Tensor* far_field_mask = nullptr;
        lfs::core::Tensor* raw_support_mask = nullptr;
        lfs::core::Tensor* flat_class_mask = nullptr;
        lfs::core::Tensor* exchange_importance_sum = nullptr;
        lfs::core::Tensor* exchange_birth = nullptr;
        lfs::core::Tensor* exchange_view_count = nullptr;
        lfs::core::Tensor* exchange_window_views = nullptr;
        lfs::core::Tensor* exchange_free_before_growth = nullptr;
        lfs::core::Tensor* ray_depth_state = nullptr;
        std::array<lfs::core::Tensor*, 4> temporal_motion_rows{};
        float ray_depth_lr = 0.f;
        float blend_peak_scale = 1.f;
        float peak_half_life_steps = 800.f;
        bool peak_rows_on = false;
    };

    class OutOfCoreCoordinator final : public ITopologyHook {
    public:
        explicit OutOfCoreCoordinator(OutOfCoreConfig config = {});

        std::expected<void, std::string> initialize(lfs::core::SplatData&, AdamOptimizer&, const MrnfRowViews* = nullptr);
        // The step argument is the last committed optimizer step (0 before step 1).
        std::expected<WindowTelemetry, std::string> prepare_window(std::span<const CameraFrustumParams>, int64_t,
                                                                   lfs::core::SplatData&, AdamOptimizer&, MrnfRowViews* = nullptr, cudaStream_t = nullptr);
        // export_full_model_to_gpu uses the same committed-step convention.
        std::expected<void, std::string> commit_all_resident(int64_t, lfs::core::SplatData&, AdamOptimizer&,
                                                             MrnfRowViews* = nullptr, cudaStream_t = nullptr);
        std::expected<void, std::string> export_full_model_to_gpu(int64_t, lfs::core::SplatData&, AdamOptimizer&,
                                                                  MrnfRowViews* = nullptr, cudaStream_t = nullptr);

        void record_lr_step(const LrHistoryEntry& e) { store_.record_lr_step(e); }
        void record_decay_epoch(const DecayEpoch& e) { store_.record_decay_epoch(e); }
        std::expected<void, std::string> save_checkpoint(const std::filesystem::path& p, std::string_view snapshot_id = {}) const;
        std::expected<void, std::string> load_checkpoint(const std::filesystem::path& p,
                                                         std::optional<size_t> expected_step = std::nullopt,
                                                         std::string_view expected_snapshot_id = {});

        bool allow_working_set_compaction() const override { return false; }
        size_t admit_growth(size_t requested_children) override;
        size_t admit_growth(size_t requested_children, size_t max_global_gaussians) override;
        void on_soft_delete(std::span<const uint32_t> gpu_rows) override;
        void on_reuse_free_slots(std::span<const uint32_t> gpu_rows) override;
        void on_append(size_t old_rows, size_t new_rows) override;

        const GlobalGaussianStore& store() const noexcept { return store_; }
        [[nodiscard]] const BlockDirectory& directory() const noexcept { return directory_; }
        [[nodiscard]] std::vector<BlockId> visible_blocks_for_camera(const CameraFrustumParams& frustum) const;
        const WindowTelemetry& last_telemetry() const noexcept { return last_telemetry_; }
        const std::vector<BlockId>& resident_blocks() const noexcept { return resident_blocks_; }

    private:
        std::expected<void, std::string> reduce_residents(lfs::core::SplatData&, AdamOptimizer&, cudaStream_t);
        std::expected<void, std::string> catch_up_block_on_gpu(StorageBlock&, int64_t, const MrnfRowViews*, cudaStream_t);
        void rebuild_resident_maps();
        BlockVisibilityEntry visibility_entry(const StorageBlock&, float drift = 0.f) const;

        OutOfCoreConfig config_;
        GlobalGaussianStore store_;
        BlockDirectory directory_;
        std::vector<BlockId> resident_blocks_;
        std::unordered_map<BlockId, size_t> block_to_resident_index_;
        std::vector<GaussianId> gpu_row_to_id_;
        std::unordered_map<GaussianId, uint32_t> resident_id_to_gpu_row_;
        WindowTelemetry last_telemetry_;
    };
} // namespace lfs::training::ooc
