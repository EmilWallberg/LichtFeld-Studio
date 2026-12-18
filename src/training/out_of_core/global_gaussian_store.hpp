// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "storage_block.hpp"
#include <expected>
#include <string>
#include <unordered_map>
namespace lfs::training::ooc {
    struct SlotLocation {
        BlockId block_id = kInvalidBlockId;
        uint32_t slot = 0;
        friend bool operator==(const SlotLocation&, const SlotLocation&) = default;
    };
    struct HostGaussianSoA {
        std::vector<float> means, sh0, shN, scaling, rotation, opacity;
    };
    struct GlobalBounds {
        Aabb3f aabb;
        float median_size = 0;
    };
    class GlobalGaussianStore {
    public:
        std::vector<StorageBlock> blocks;
        int64_t global_step_ = 0;
        std::string snapshot_id;
        std::array<int64_t, 6> param_step_count{};
        float median_size = 0.0f;
        float covered_log_size_floor = 0.0f;
        std::array<MomentCodecMode, 6> moment_modes{};
        bool fp16_parameters = false;
        bool fp16_shn = false;
        GaussianId next_gaussian_id_ = 0;
        std::vector<LrHistoryEntry> lr_history_;
        std::vector<DecayEpoch> decay_history_;
        std::unordered_map<GaussianId, SlotLocation> id_to_slot_;
        size_t block_capacity = kDefaultBlockCapacity;
        int sh_degree = 0;
        ShNCodecMode shn_mode = ShNCodecMode::Fp32;
        MomentCodecMode moment_mode = MomentCodecMode::Joint16;
        void initialize_from_host_soa(const HostGaussianSoA&, int degree, size_t capacity = kDefaultBlockCapacity, ShNCodecMode shn = ShNCodecMode::Fp32, MomentCodecMode moments = MomentCodecMode::Joint16, bool morton_sort = false, std::vector<size_t>* out_permutation = nullptr);
        void initialize_from_host_soa(const HostGaussianSoA&, int degree, size_t capacity, ShNCodecMode shn, std::array<MomentCodecMode, 6> moments, bool morton_sort = false, std::vector<size_t>* out_permutation = nullptr);
        std::vector<GaussianId> allocate_new_slots(size_t count, BlockId preferred_block = kInvalidBlockId);
        bool soft_delete(GaussianId);
        bool mark_slot_free(BlockId, uint32_t);
        void record_lr_step(const LrHistoryEntry& e) {
            lr_history_.push_back(e);
            global_step_ = std::max(global_step_, e.step);
        }
        void record_decay_epoch(const DecayEpoch& e) { decay_history_.push_back(e); }
        GlobalBounds recompute_global_bounds() const;
        std::expected<void, std::string> validate_all_invariants() const;
    };
} // namespace lfs::training::ooc
