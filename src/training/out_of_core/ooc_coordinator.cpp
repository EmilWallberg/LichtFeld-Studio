// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "ooc_coordinator.hpp"
#include "lfs/training/joint_adam_codec.hpp"
#include "lfs/training/sh_value_codec.hpp"
#include "ooc_block_transfer.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace lfs::training::ooc {
    namespace {
        using lfs::core::Device;
        using lfs::core::Tensor;

        std::vector<float> host_f32(const Tensor& tensor) {
            if (!tensor.is_valid())
                return {};
            return tensor.to(lfs::core::DataType::Float32).to(Device::CPU).contiguous().to_vector();
        }

        std::vector<uint8_t> host_u8(const Tensor& tensor) {
            if (!tensor.is_valid())
                return {};
            auto cpu = tensor.to(Device::CPU).contiguous();
            std::vector<uint8_t> result(cpu.numel());
            if (!result.empty())
                std::memcpy(result.data(), cpu.data_ptr(), result.size());
            return result;
        }

        constexpr std::array<lfs::training::ParamType, 6> kParamTypes = {
            lfs::training::ParamType::Means, lfs::training::ParamType::Sh0,
            lfs::training::ParamType::ShN, lfs::training::ParamType::Scaling,
            lfs::training::ParamType::Rotation, lfs::training::ParamType::Opacity};
        struct CudaAllocationSet {
            cudaStream_t stream = nullptr;
            std::vector<void*> pointers;
            ~CudaAllocationSet() {
                for (void* pointer : pointers)
                    cudaFreeAsync(pointer, stream);
            }
        };
    } // namespace

    OutOfCoreCoordinator::OutOfCoreCoordinator(OutOfCoreConfig config) : config_(config) {}

    std::vector<BlockId> OutOfCoreCoordinator::visible_blocks_for_camera(const CameraFrustumParams& frustum) const {
        SelectorOptions options;
        options.budget_blocks = std::numeric_limits<size_t>::max();
        options.allow_approx_drop = false;
        auto selection = WorkingSetSelector::select_for_window(directory_, std::span(&frustum, 1), options);
        return selection ? std::move(selection->visible) : std::vector<BlockId>{};
    }

    BlockVisibilityEntry OutOfCoreCoordinator::visibility_entry(const StorageBlock& b, float drift) const {
        BlockVisibilityEntry out;
        out.block_id = b.id;
        std::copy_n(b.aabb.min, 3, out.aabb_min);
        std::copy_n(b.aabb.max, 3, out.aabb_max);
        out.drift_bound = drift;
        out.max_log_scale_ub = b.max_log_scale + drift;
        out.max_opacity_ub = b.max_opacity;
        out.live_count = static_cast<uint32_t>(b.live_count);
        out.capacity = static_cast<uint32_t>(b.capacity);
        return out;
    }

    void OutOfCoreCoordinator::rebuild_resident_maps() {
        block_to_resident_index_.clear();
        resident_id_to_gpu_row_.clear();
        for (size_t i = 0; i < resident_blocks_.size(); ++i) {
            block_to_resident_index_[resident_blocks_[i]] = i;
            const auto& block = store_.blocks.at(resident_blocks_[i]);
            for (size_t slot = 0; slot < block.capacity; ++slot) {
                const size_t row = i * store_.block_capacity + slot;
                const auto id = block.ids[slot];
                gpu_row_to_id_[row] = id;
                if (id != kInvalidGaussianId && !block.free_mask[slot])
                    resident_id_to_gpu_row_[id] = static_cast<uint32_t>(row);
            }
        }
    }

    std::expected<void, std::string> OutOfCoreCoordinator::initialize(
        lfs::core::SplatData& data, AdamOptimizer& optimizer, const MrnfRowViews* mrnf) {
        try {
            if (!store_.blocks.empty())
                return {};
            const size_t n = data.size();
            HostGaussianSoA host;
            host.means = host_f32(data.means_raw());
            host.sh0 = host_f32(data.sh0());
            host.shN = host_f32(data.shN_canonical_cpu());
            host.scaling = host_f32(data.scaling_raw());
            host.rotation = host_f32(data.rotation_raw());
            host.opacity = host_f32(data.opacity_raw());
            if (host.means.size() != n * 3 || host.sh0.size() != n * 3 || host.scaling.size() != n * 3 ||
                host.rotation.size() != n * 4 || host.opacity.size() != n)
                return std::unexpected("SplatData tensors do not match their row count");

            std::array<MomentCodecMode, 6> modes{};
            for (size_t g = 0; g < kParamTypes.size(); ++g) {
                const auto* state = optimizer.get_state(kParamTypes[g]);
                modes[g] = state && state->is_joint()
                               ? (state->joint_bits == 8 ? MomentCodecMode::Joint8 : MomentCodecMode::Joint16)
                               : (g == 2 ? MomentCodecMode::Joint8 : MomentCodecMode::Joint16);
            }
            const ShNCodecMode shn_mode = data.shN_value_quantized() ? ShNCodecMode::Q16 : ShNCodecMode::Fp32;
            std::vector<size_t> permutation;
            store_.initialize_from_host_soa(host, data.get_max_sh_degree(),
                                            std::max(kCodecSubBlockSize, ((config_.block_capacity + kCodecSubBlockSize - 1) / kCodecSubBlockSize) * kCodecSubBlockSize),
                                            shn_mode, modes, true, &permutation);
            store_.global_step_ = 0;
            store_.param_step_count = {};
            for (size_t g = 0; g < kParamTypes.size(); ++g)
                if (const auto* state = optimizer.get_state(kParamTypes[g])) {
                    store_.param_step_count[g] = state->step_count;
                    store_.global_step_ = std::max(store_.global_step_, state->step_count);
                }
            for (auto& block : store_.blocks) {
                block.param_step_count = store_.param_step_count;
                block.last_step = store_.global_step_;
            }
            store_.fp16_parameters = data.non_sh_attrs_f16();
            store_.fp16_shn = data.shN_ieee_f16();

            const auto deleted = data.has_deleted_mask() ? host_u8(data.deleted()) : std::vector<uint8_t>{};
            const auto initialized = [](const Tensor* tensor) {
                return tensor && tensor->is_valid() && tensor->numel() > 0;
            };
            const auto refine_weight = initialized(mrnf ? mrnf->refine_weight_max : nullptr)
                                           ? host_f32(*mrnf->refine_weight_max)
                                           : std::vector<float>{};
            const auto peak = initialized(mrnf ? mrnf->blend_peak : nullptr) ? host_f32(*mrnf->blend_peak) : std::vector<float>{};
            const auto renders = initialized(mrnf ? mrnf->renders : nullptr) ? host_f32(*mrnf->renders) : std::vector<float>{};
            const auto frozen = initialized(mrnf ? mrnf->frozen_mask : nullptr) ? host_u8(*mrnf->frozen_mask) : std::vector<uint8_t>{};
            const auto free_mask = initialized(mrnf ? mrnf->free_mask : nullptr) ? host_u8(*mrnf->free_mask) : std::vector<uint8_t>{};
            const auto densification = initialized(mrnf ? mrnf->densification_info : nullptr) ? host_f32(*mrnf->densification_info) : std::vector<float>{};
            size_t densification_channels = 0;
            if (!densification.empty()) {
                const auto& shape = mrnf->densification_info->shape();
                densification_channels = shape.rank() == 2 ? shape[0] : 1;
            }
            for (auto& block : store_.blocks) {
                if (refine_weight.size() >= n)
                    block.enable_refine_weight();
                block.peak_rows_enabled = peak.size() >= n && renders.size() >= n;
                block.has_frozen_rows = frozen.size() >= n;
                if (block.peak_rows_enabled) {
                    block.blend_peak.resize(block.capacity);
                    block.renders.resize(block.capacity);
                }
                if (block.has_frozen_rows)
                    block.frozen_mask.resize(block.capacity);
                if (densification_channels && densification.size() >= n * densification_channels)
                    block.enable_densification_info(densification_channels);
                const size_t base = static_cast<size_t>(block.id) * store_.block_capacity;
                for (size_t slot = 0; slot < block.capacity && base + slot < n; ++slot) {
                    const size_t src = permutation[base + slot];
                    if ((!deleted.empty() && deleted[src]) || (!free_mask.empty() && src < free_mask.size() && free_mask[src]))
                        store_.mark_slot_free(block.id, static_cast<uint32_t>(slot));
                    if (block.refine_weight_enabled)
                        block.refine_weight_max[slot] = refine_weight[src];
                    if (block.peak_rows_enabled) {
                        block.blend_peak[slot] = peak[src];
                        block.renders[slot] = renders[src];
                    }
                    if (block.has_frozen_rows)
                        block.frozen_mask[slot] = frozen[src];
                    for (size_t ch = 0; ch < block.densification_channels; ++ch)
                        block.densification_info[ch * block.capacity + slot] =
                            densification[ch * n + src];
                }
            }
            directory_ = BlockDirectory{};
            for (const auto& block : store_.blocks) {
                auto& mutable_block = store_.blocks[block.id];
                mutable_block.recompute_exact_bounds();
                directory_.update(visibility_entry(mutable_block));
            }
            resident_blocks_.clear();
            gpu_row_to_id_.clear();
            block_to_resident_index_.clear();
            resident_id_to_gpu_row_.clear();
            auto moments = copy_initial_moments_to_store(optimizer, store_, permutation, nullptr);
            if (!moments)
                return std::unexpected(moments.error());
            const auto sync_status = cudaStreamSynchronize(nullptr);
            if (sync_status != cudaSuccess)
                return std::unexpected(cudaGetErrorString(sync_status));
            return {};
        } catch (const std::exception& e) {
            return std::unexpected(e.what());
        }
    }

    std::expected<void, std::string> OutOfCoreCoordinator::save_checkpoint(
        const std::filesystem::path& path, std::string_view snapshot_id) const {
        return ExternalStoreCheckpoint::save(store_, path, snapshot_id);
    }
    std::expected<void, std::string> OutOfCoreCoordinator::load_checkpoint(
        const std::filesystem::path& path, std::optional<size_t> expected_step, std::string_view expected_snapshot_id) {
        auto loaded = ExternalStoreCheckpoint::load(path);
        if (!loaded)
            return std::unexpected(loaded.error());
        if (expected_step && loaded->global_step_ != static_cast<int64_t>(*expected_step))
            return std::unexpected("out-of-core checkpoint step does not match expected step");
        if (!expected_snapshot_id.empty() && loaded->snapshot_id != expected_snapshot_id)
            return std::unexpected("OOC checkpoint snapshot_id mismatch");
        store_ = std::move(*loaded);
        config_.block_capacity = store_.block_capacity;
        directory_ = BlockDirectory{};
        for (auto& block : store_.blocks) {
            block.recompute_exact_bounds();
            directory_.update(visibility_entry(block));
        }
        resident_blocks_.clear();
        gpu_row_to_id_.clear();
        rebuild_resident_maps();
        return {};
    }
    size_t OutOfCoreCoordinator::admit_growth(size_t requested) {
        return admit_growth(requested, 0);
    }

    size_t OutOfCoreCoordinator::admit_growth(size_t requested, size_t max_global_gaussians) {
        const size_t resident_free = [&] {
            size_t count = 0;
            for (BlockId id : resident_blocks_)
                count += static_cast<size_t>(std::count(store_.blocks[id].free_mask.begin(), store_.blocks[id].free_mask.end(), uint8_t{1}));
            return count;
        }();
        size_t allowance = requested;
        if (max_global_gaussians) {
            const size_t live = store_.id_to_slot_.size();
            allowance = std::min(allowance, max_global_gaussians > live
                                                ? max_global_gaussians - live
                                                : 0);
        }
        if (config_.working_set_budget_blocks) {
            const size_t budget_capacity = config_.working_set_budget_blocks * store_.block_capacity;
            const size_t occupied = resident_blocks_.size() * store_.block_capacity;
            allowance = std::min(allowance, resident_free + (budget_capacity > occupied ? budget_capacity - occupied : 0));
        }
        if (!allowance)
            return 0;
        const size_t available = [&] {
            size_t n = 0;
            for (const auto& b : store_.blocks)
                n += static_cast<size_t>(std::count(b.free_mask.begin(), b.free_mask.end(), uint8_t{1}));
            return n;
        }();
        const size_t need = allowance > available ? allowance - available : 0;
        const size_t blocks_needed = (need + store_.block_capacity - 1) / store_.block_capacity;
        for (size_t i = 0; i < blocks_needed; ++i) {
            if (store_.blocks.size() >= kInvalidBlockId)
                break;
            store_.blocks.emplace_back(static_cast<BlockId>(store_.blocks.size()), store_.block_capacity, store_.sh_degree,
                                       store_.shn_mode, store_.moment_modes,
                                       !store_.blocks.empty() && store_.blocks.front().peak_rows_enabled,
                                       !store_.blocks.empty() && store_.blocks.front().has_frozen_rows);
            if (!store_.blocks.empty() && store_.blocks.front().refine_weight_enabled)
                store_.blocks.back().enable_refine_weight();
            store_.blocks.back().last_step = store_.global_step_;
            directory_.update(visibility_entry(store_.blocks.back()));
        }
        return std::min(allowance, available + blocks_needed * store_.block_capacity);
    }

    void OutOfCoreCoordinator::on_soft_delete(std::span<const uint32_t> rows) {
        for (uint32_t row : rows) {
            if (row >= gpu_row_to_id_.size())
                continue;
            const GaussianId id = gpu_row_to_id_[row];
            if (id == kInvalidGaussianId)
                continue;
            store_.soft_delete(id);
            resident_id_to_gpu_row_.erase(id);
            gpu_row_to_id_[row] = kInvalidGaussianId;
        }
    }

    void OutOfCoreCoordinator::on_reuse_free_slots(std::span<const uint32_t> rows) {
        for (uint32_t row : rows) {
            if (row >= gpu_row_to_id_.size())
                continue;
            const size_t resident_index = row / store_.block_capacity;
            if (resident_index >= resident_blocks_.size())
                continue;
            const BlockId id = resident_blocks_[resident_index];
            const size_t slot = row % store_.block_capacity;
            const GaussianId gid = store_.next_gaussian_id_++;
            auto& block = store_.blocks[id];
            if (slot < block.capacity && block.free_mask[slot]) {
                block.free_mask[slot] = 0;
                block.ids[slot] = gid;
                ++block.live_count;
                block.dirty = true;
                store_.id_to_slot_[gid] = {id, static_cast<uint32_t>(slot)};
                gpu_row_to_id_[row] = gid;
                resident_id_to_gpu_row_[gid] = row;
            }
        }
    }

    void OutOfCoreCoordinator::on_append(size_t old_rows, size_t new_rows) {
        if (new_rows <= old_rows)
            return;
        const size_t target_residents = (new_rows + store_.block_capacity - 1) / store_.block_capacity;
        while (resident_blocks_.size() < target_residents && store_.blocks.size() < kInvalidBlockId) {
            const auto unused_block = std::find_if(store_.blocks.begin(), store_.blocks.end(), [&](const StorageBlock& block) {
                return block.live_count == 0 &&
                       std::find(resident_blocks_.begin(), resident_blocks_.end(), block.id) == resident_blocks_.end();
            });
            BlockId id;
            if (unused_block != store_.blocks.end()) {
                id = unused_block->id;
                unused_block->last_step = store_.global_step_;
            } else {
                id = static_cast<BlockId>(store_.blocks.size());
                store_.blocks.emplace_back(id, store_.block_capacity, store_.sh_degree, store_.shn_mode, store_.moment_modes,
                                           !store_.blocks.empty() && store_.blocks.front().peak_rows_enabled,
                                           !store_.blocks.empty() && store_.blocks.front().has_frozen_rows);
                if (!store_.blocks.empty() && store_.blocks.front().refine_weight_enabled)
                    store_.blocks.back().enable_refine_weight();
                store_.blocks.back().last_step = store_.global_step_;
            }
            directory_.update(visibility_entry(store_.blocks[id]));
            resident_blocks_.push_back(id);
        }
        for (size_t row = old_rows; row < new_rows; ++row) {
            const size_t resident_index = row / store_.block_capacity;
            if (resident_index >= resident_blocks_.size())
                continue;
            const BlockId id = resident_blocks_[resident_index];
            const size_t slot = row % store_.block_capacity;
            auto& block = store_.blocks[id];
            const GaussianId gid = store_.next_gaussian_id_++;
            block.free_mask[slot] = 0;
            block.ids[slot] = gid;
            ++block.live_count;
            block.dirty = true;
            store_.id_to_slot_[gid] = {id, static_cast<uint32_t>(slot)};
        }
        gpu_row_to_id_.resize(resident_blocks_.size() * store_.block_capacity, kInvalidGaussianId);
        rebuild_resident_maps();
    }

    std::expected<void, std::string> OutOfCoreCoordinator::reduce_residents(
        lfs::core::SplatData& data, AdamOptimizer& optimizer, cudaStream_t stream) {
        try {
            if (resident_blocks_.empty())
                return {};
            const size_t capacity = store_.block_capacity;
            if (data.size() <= (resident_blocks_.size() - 1) * capacity ||
                data.size() > resident_blocks_.size() * capacity)
                return std::unexpected("resident parameter tensor rows do not match the working set");
            Tensor results = Tensor::empty(
                {resident_blocks_.size() * sizeof(OocBlockReductionResult) / sizeof(uint32_t)},
                Device::CUDA, lfs::core::DataType::UInt32);
            OocBlockReductionParams params;
            params.means = static_cast<const float*>(data.means_raw().data_ptr());
            params.scaling = static_cast<const float*>(data.scaling_raw().data_ptr());
            params.opacity_raw = static_cast<const float*>(data.opacity_raw().data_ptr());
            params.free_mask = data.deleted().is_valid()
                                   ? static_cast<const uint8_t*>(data.deleted().data_ptr())
                                   : nullptr;
            params.num_blocks = resident_blocks_.size();
            params.block_capacity = capacity;
            params.total_gpu_rows = data.size();
            for (size_t g = 0; g < 3; ++g) {
                const auto type = kParamTypes[g == 0 ? 0 : (g == 1 ? 3 : 5)];
                const auto* state = optimizer.get_state(type);
                if (state && state->exp_avg.is_valid() && !state->is_joint())
                    params.exp_avg[g] = static_cast<const float*>(state->exp_avg.data_ptr());
            }
            launch_ooc_block_reduce(params, static_cast<OocBlockReductionResult*>(results.data_ptr()), 1e-8f, stream);
            std::vector<OocBlockReductionResult> host(resident_blocks_.size());
            const auto status = cudaMemcpyAsync(host.data(), results.data_ptr(),
                                                host.size() * sizeof(OocBlockReductionResult),
                                                cudaMemcpyDeviceToHost, stream);
            if (status != cudaSuccess)
                return std::unexpected(cudaGetErrorString(status));
            const auto sync_status = cudaStreamSynchronize(stream);
            if (sync_status != cudaSuccess)
                return std::unexpected(cudaGetErrorString(sync_status));
            for (size_t i = 0; i < host.size(); ++i) {
                auto& block = store_.blocks.at(resident_blocks_[i]);
                std::copy_n(host[i].aabb_min, 3, block.aabb.min);
                std::copy_n(host[i].aabb_max, 3, block.aabb.max);
                block.max_log_scale = host[i].max_log_scale;
                block.max_opacity = host[i].max_opacity;
                block.live_count = host[i].live_count;
                block.momentum_bounds = {
                    std::max(block.momentum_bounds.max_step_ratio_means, host[i].max_step_ratio_means),
                    std::max(block.momentum_bounds.max_step_ratio_scale, host[i].max_step_ratio_scale),
                    std::max(block.momentum_bounds.max_step_ratio_opacity, host[i].max_step_ratio_opacity)};
                directory_.update(visibility_entry(block));
                block.dirty = true;
            }
            return {};
        } catch (const std::exception& e) {
            return std::unexpected(e.what());
        }
    }

    std::expected<void, std::string> OutOfCoreCoordinator::catch_up_block_on_gpu(
        StorageBlock& block, int64_t current_step, const MrnfRowViews* mrnf, cudaStream_t stream) {
        const int64_t target_step = std::min(current_step, store_.global_step_);
        if (target_step <= block.last_step || !block.live_count)
            return {};
        const size_t n = block.capacity;
        const size_t cells[6] = {3, 3, block.shn_cells_per_row(), 3, 4, 1};
        std::array<size_t, 6> moment_cells{};
        std::array<std::vector<float>, 6> params, means, variances, stored_means, stored_variances;
        params[0] = block.means;
        params[1] = block.sh0;
        params[3] = block.scaling;
        params[4] = block.rotation;
        params[5] = block.opacity;
        if (block.shn_mode == ShNCodecMode::Fp32)
            params[2] = block.shN;
        else {
            params[2].resize(n * cells[2]);
            for (size_t row = 0; row < n; ++row) {
                const size_t sub = row / kCodecSubBlockSize;
                const float lo = block.shN_bounds[sub * 2], hi = block.shN_bounds[sub * 2 + 1];
                for (size_t c = 0; c < cells[2]; ++c) {
                    const size_t idx = ((row / 32) * cells[2] + c) * 32 + row % 32;
                    params[2][row * cells[2] + c] = sh_value::Codec16::decode(block.shN_q16[idx], lo, hi);
                }
            }
        }
        for (size_t g = 0; g < 6; ++g) {
            moment_cells[g] = block.moment_cells_per_row(g);
            means[g].resize(n * cells[g]);
            variances[g].resize(n * cells[g]);
            stored_means[g].resize(n * moment_cells[g]);
            stored_variances[g].resize(n * moment_cells[g]);
            const auto& m = block.moments[g];
            const auto decode = [&](size_t row, size_t c, float& mv, float& vv) {
                const size_t idx = block.moment_index(g, row, c);
                if (block.moment_modes[g] == MomentCodecMode::Fp32) {
                    mv = m.exp_avg[idx];
                    vv = m.exp_avg_sq[idx];
                    return;
                }
                const size_t sub = row / kCodecSubBlockSize;
                const float* b = m.joint_bounds.data() + sub * 4;
                if (block.moment_modes[g] == MomentCodecMode::Joint16)
                    joint_adam::Codec16::decode_g1g2(reinterpret_cast<const uint8_t*>(m.joint16.data()), idx,
                                                     b[0], b[1], b[2], b[3], mv, vv);
                else
                    joint_adam::Codec8::decode_g1g2(reinterpret_cast<const uint8_t*>(m.joint8.data()), idx,
                                                    b[0], b[1], b[2], b[3], mv, vv);
            };
            for (size_t r = 0; r < n; ++r)
                for (size_t c = 0; c < moment_cells[g]; ++c) {
                    const size_t idx = r * moment_cells[g] + c;
                    decode(r, c, stored_means[g][idx], stored_variances[g][idx]);
                    if (c < cells[g]) {
                        means[g][r * cells[g] + c] = stored_means[g][idx];
                        variances[g][r * cells[g] + c] = stored_variances[g][idx];
                    }
                }
        }
        std::array<float*, 6> dp{}, dm{}, dv{};
        uint8_t* dfree = nullptr;
        uint8_t* dfrozen = nullptr;
        float* dpeak = nullptr;
        float* drenders = nullptr;
        CudaAllocationSet allocations{stream};
        allocations.pointers.reserve(22);
        const auto upload = [&](const void* src, size_t bytes, void** out) -> cudaError_t {
            if (!bytes) {
                *out = nullptr;
                return cudaSuccess;
            }
            auto e = cudaMallocAsync(out, bytes, stream);
            if (e == cudaSuccess) {
                allocations.pointers.push_back(*out);
                e = cudaMemcpyAsync(*out, src, bytes, cudaMemcpyHostToDevice, stream);
            }
            return e;
        };
        auto fail = [&](cudaError_t e) -> std::expected<void, std::string> {
            return std::unexpected(cudaGetErrorString(e));
        };
        for (size_t g = 0; g < 6; ++g) {
            auto e = upload(params[g].data(), params[g].size() * sizeof(float), reinterpret_cast<void**>(&dp[g]));
            if (e != cudaSuccess)
                return fail(e);
            e = upload(means[g].data(), means[g].size() * sizeof(float), reinterpret_cast<void**>(&dm[g]));
            if (e != cudaSuccess)
                return fail(e);
            e = upload(variances[g].data(), variances[g].size() * sizeof(float), reinterpret_cast<void**>(&dv[g]));
            if (e != cudaSuccess)
                return fail(e);
        }
        auto e = upload(block.free_mask.data(), block.free_mask.size(), reinterpret_cast<void**>(&dfree));
        if (e != cudaSuccess)
            return fail(e);
        if (!block.frozen_mask.empty() && (e = upload(block.frozen_mask.data(), block.frozen_mask.size(), reinterpret_cast<void**>(&dfrozen))) != cudaSuccess)
            return fail(e);
        if (!block.blend_peak.empty() && (e = upload(block.blend_peak.data(), block.blend_peak.size() * sizeof(float), reinterpret_cast<void**>(&dpeak))) != cudaSuccess)
            return fail(e);
        if (!block.renders.empty() && (e = upload(block.renders.data(), block.renders.size() * sizeof(float), reinterpret_cast<void**>(&drenders))) != cudaSuccess)
            return fail(e);
        LazyCatchupParams p;
        for (size_t g = 0; g < 6; ++g) {
            p.params[g] = dp[g];
            p.exp_avg[g] = dm[g];
            p.exp_avg_sq[g] = dv[g];
            p.elements_per_row[g] = cells[g];
            p.param_step_count[g] = block.param_step_count[g];
        }
        p.free_mask = dfree;
        p.frozen_mask = dfrozen;
        p.blend_peak = dpeak;
        p.renders = drenders;
        p.num_rows = n;
        p.last_step = block.last_step + 1;
        p.current_step = target_step + 1;
        p.peak_half_life_steps = mrnf ? mrnf->peak_half_life_steps : 800.f;
        p.blend_peak_scale = mrnf ? mrnf->blend_peak_scale : 1.f;
        p.peak_rows_on = mrnf && mrnf->peak_rows_on;
        std::vector<LrHistoryEntry> history;
        for (const auto& entry : store_.lr_history_)
            if (entry.step > block.last_step && entry.step <= target_step)
                history.push_back(entry);
        if (history.size() != static_cast<size_t>(target_step - block.last_step))
            return std::unexpected("learning-rate history is incomplete for block catch-up");
        try {
            launch_ooc_lazy_catchup(p, history, store_.decay_history_, stream);
        } catch (const std::exception& e) {
            return std::unexpected(e.what());
        }
        for (size_t g = 0; g < 6; ++g) {
            e = cudaMemcpyAsync(params[g].data(), dp[g], params[g].size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
            if (e != cudaSuccess)
                return std::unexpected(cudaGetErrorString(e));
            e = cudaMemcpyAsync(means[g].data(), dm[g], means[g].size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
            if (e != cudaSuccess)
                return std::unexpected(cudaGetErrorString(e));
            e = cudaMemcpyAsync(variances[g].data(), dv[g], variances[g].size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
            if (e != cudaSuccess)
                return std::unexpected(cudaGetErrorString(e));
        }
        if (dpeak) {
            e = cudaMemcpyAsync(block.blend_peak.data(), dpeak, block.blend_peak.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
            if (e != cudaSuccess)
                return std::unexpected(cudaGetErrorString(e));
        }
        e = cudaStreamSynchronize(stream);
        if (e != cudaSuccess)
            return std::unexpected(cudaGetErrorString(e));
        block.means = std::move(params[0]);
        block.sh0 = std::move(params[1]);
        block.scaling = std::move(params[3]);
        block.rotation = std::move(params[4]);
        block.opacity = std::move(params[5]);
        if (block.shn_mode == ShNCodecMode::Fp32)
            block.shN = std::move(params[2]);
        else {
            for (size_t sub = 0; sub < n / kCodecSubBlockSize; ++sub) {
                const size_t first = sub * kCodecSubBlockSize;
                float lo = 0.f, hi = 0.f;
                std::vector<float> vals;
                vals.reserve(kCodecSubBlockSize * cells[2]);
                for (size_t r = first; r < first + kCodecSubBlockSize; ++r)
                    if (!block.free_mask[r])
                        vals.insert(vals.end(), params[2].begin() + r * cells[2], params[2].begin() + (r + 1) * cells[2]);
                float bounds[2];
                sh_value::Codec16::reduce_bounds(vals.data(), vals.size(), bounds);
                lo = bounds[0];
                hi = bounds[1];
                block.shN_bounds[sub * 2] = lo;
                block.shN_bounds[sub * 2 + 1] = hi;
                for (size_t r = first; r < first + kCodecSubBlockSize; ++r)
                    for (size_t c = 0; c < cells[2]; ++c) {
                        const size_t idx = ((r / 32) * cells[2] + c) * 32 + r % 32;
                        block.shN_q16[idx] = sh_value::Codec16::encode(params[2][r * cells[2] + c], lo, hi);
                    }
            }
        }
        for (size_t g = 0; g < 6; ++g) {
            auto& m = block.moments[g];
            for (size_t r = 0; r < n; ++r)
                for (size_t c = 0; c < cells[g]; ++c) {
                    const size_t compact = r * cells[g] + c;
                    const size_t stored = r * moment_cells[g] + c;
                    stored_means[g][stored] = means[g][compact];
                    stored_variances[g][stored] = variances[g][compact];
                }
            if (block.moment_modes[g] == MomentCodecMode::Fp32) {
                m.exp_avg = std::move(stored_means[g]);
                m.exp_avg_sq = std::move(stored_variances[g]);
                continue;
            }
            const bool is16 = block.moment_modes[g] == MomentCodecMode::Joint16;
            for (size_t sub = 0; sub < n / kCodecSubBlockSize; ++sub) {
                const size_t first = sub * kCodecSubBlockSize;
                float bounds[4];
                auto mspan = std::span(stored_means[g]).subspan(first * moment_cells[g], kCodecSubBlockSize * moment_cells[g]);
                auto vspan = std::span(stored_variances[g]).subspan(first * moment_cells[g], kCodecSubBlockSize * moment_cells[g]);
                if (is16)
                    joint_adam::Codec16::reduce_bounds(mspan.data(), vspan.data(), mspan.size(), bounds);
                else
                    joint_adam::Codec8::reduce_bounds(mspan.data(), vspan.data(), mspan.size(), bounds);
                std::copy_n(bounds, 4, m.joint_bounds.data() + sub * 4);
                for (size_t r = first; r < first + kCodecSubBlockSize; ++r)
                    for (size_t c = 0; c < moment_cells[g]; ++c) {
                        const size_t idx = block.moment_index(g, r, c);
                        const size_t value = r * moment_cells[g] + c;
                        if (is16)
                            joint_adam::Codec16::encode_g1g2(reinterpret_cast<uint8_t*>(m.joint16.data()), idx, stored_means[g][value], stored_variances[g][value], bounds[0], bounds[1], bounds[2], bounds[3]);
                        else
                            joint_adam::Codec8::encode_g1g2(reinterpret_cast<uint8_t*>(m.joint8.data()), idx, stored_means[g][value], stored_variances[g][value], bounds[0], bounds[1], bounds[2], bounds[3]);
                    }
            }
        }
        for (const auto& entry : history) {
            const float rates[] = {entry.lr_means, entry.lr_sh0, entry.lr_shN, entry.lr_scaling, entry.lr_rotation, entry.lr_opacity};
            for (size_t g = 0; g < 6; ++g)
                if (cells[g] && (g != 2 || block.sh_degree > 0) && rates[g] > 0.f)
                    ++block.param_step_count[g];
        }
        block.last_step = target_step;
        return {};
    }
    std::expected<WindowTelemetry, std::string> OutOfCoreCoordinator::prepare_window(
        std::span<const CameraFrustumParams> cameras, int64_t current_step, lfs::core::SplatData& data,
        AdamOptimizer& optimizer, MrnfRowViews* mrnf, cudaStream_t stream) {
        try {
            if (!resident_blocks_.empty()) {
                auto reduced = reduce_residents(data, optimizer, stream);
                if (!reduced)
                    return std::unexpected(reduced.error());
            }
            for (auto& block : store_.blocks) {
                if (block_to_resident_index_.contains(block.id))
                    continue;
                const float drift = static_cast<float>(compute_geometric_drift_bound(
                    store_.lr_history_, block.last_step, current_step, block.momentum_bounds.max_step_ratio_means));
                directory_.update(visibility_entry(block, drift));
            }
            SelectorOptions options;
            options.budget_blocks = config_.working_set_budget_blocks;
            options.allow_approx_drop = config_.allow_approx_drop;
            options.scene_scale = std::max(store_.median_size, 1e-20f);
            options.prev_resident = resident_blocks_;
            auto selected = WorkingSetSelector::select_for_window(directory_, cameras, options);
            if (!selected)
                return std::unexpected(selected.error());
            auto selection = std::move(*selected);
            if (selection.evict.empty() && selection.hydrate.empty()) {
                last_telemetry_ = selection.telemetry;
                return last_telemetry_;
            }
            for (BlockId id : selection.evict) {
                const size_t idx = block_to_resident_index_.at(id);
                auto& block = store_.blocks.at(id);
                auto copied = copy_gpu_block_to_host(idx, block, data, optimizer, mrnf, stream);
                if (!copied)
                    return std::unexpected(copied.error());
            }
            auto sync = cudaStreamSynchronize(stream);
            if (sync != cudaSuccess)
                return std::unexpected(cudaGetErrorString(sync));
            for (BlockId id : selection.evict) {
                auto& block = store_.blocks.at(id);
                block.last_step = std::min(current_step, store_.global_step_);
                block.dirty = false;
                for (size_t g = 0; g < kParamTypes.size(); ++g)
                    block.param_step_count[g] = optimizer.get_step_count(kParamTypes[g]);
            }
            std::vector<BlockId> next = selection.keep;
            next.insert(next.end(), selection.hydrate.begin(), selection.hydrate.end());
            std::sort(next.begin(), next.end());
            if (!optimizer.get_state(ParamType::Means))
                optimizer.allocate_gradients();
            auto allocated = allocate_working_set_buffers(next.size(), store_.block_capacity, store_, data, optimizer, mrnf);
            if (!allocated)
                return std::unexpected(allocated.error());
            auto bufs = std::move(*allocated);
            for (size_t dst = 0; dst < next.size(); ++dst) {
                const BlockId id = next[dst];
                if (auto it = block_to_resident_index_.find(id); it != block_to_resident_index_.end()) {
                    auto copied = copy_gpu_block_to_buffers(it->second, data, optimizer, mrnf, dst, bufs, store_, stream);
                    if (!copied)
                        return std::unexpected(copied.error());
                    continue;
                }
                auto& block = store_.blocks.at(id);
                auto caught_up = catch_up_block_on_gpu(block, current_step, mrnf, stream);
                if (!caught_up)
                    return std::unexpected(caught_up.error());
                auto copied = copy_host_block_to_buffers(block, dst, bufs, store_, stream);
                if (!copied)
                    return std::unexpected(copied.error());
            }
            sync = cudaStreamSynchronize(stream);
            if (sync != cudaSuccess)
                return std::unexpected(cudaGetErrorString(sync));
            install_working_set_buffers(std::move(bufs), next.size() * store_.block_capacity, data, optimizer, mrnf);
            resident_blocks_ = std::move(next);
            gpu_row_to_id_.resize(resident_blocks_.size() * store_.block_capacity, kInvalidGaussianId);
            rebuild_resident_maps();
            if (!selection.hydrate.empty()) {
                for (size_t g = 0; g < kParamTypes.size(); ++g) {
                    int64_t hydrated_step = 0;
                    for (BlockId id : selection.hydrate)
                        hydrated_step = std::max(hydrated_step, store_.blocks[id].param_step_count[g]);
                    store_.param_step_count[g] = std::max(store_.param_step_count[g], hydrated_step);
                    // Adam bias correction is global per parameter group, not per hydrated block.
                    if (auto* state = optimizer.get_state_mutable(kParamTypes[g]))
                        state->step_count = std::max(state->step_count, store_.param_step_count[g]);
                }
            }
            store_.global_step_ = std::max(store_.global_step_, current_step);
            last_telemetry_ = selection.telemetry;
            return last_telemetry_;
        } catch (const std::exception& e) {
            return std::unexpected(e.what());
        }
    }
    std::expected<void, std::string> OutOfCoreCoordinator::commit_all_resident(
        int64_t current_step, lfs::core::SplatData& data, AdamOptimizer& optimizer, MrnfRowViews* mrnf, cudaStream_t stream) {
        auto reduced = reduce_residents(data, optimizer, stream);
        if (!reduced)
            return reduced;
        for (size_t i = 0; i < resident_blocks_.size(); ++i) {
            const BlockId id = resident_blocks_[i];
            auto& block = store_.blocks.at(id);
            auto copied = copy_gpu_block_to_host(i, block, data, optimizer, mrnf, stream);
            if (!copied)
                return copied;
        }
        const auto status = cudaStreamSynchronize(stream);
        if (status != cudaSuccess)
            return std::unexpected(cudaGetErrorString(status));
        for (auto id : resident_blocks_) {
            auto& block = store_.blocks.at(id);
            block.last_step = std::min(current_step, store_.global_step_);
            block.dirty = false;
            for (size_t g = 0; g < kParamTypes.size(); ++g)
                block.param_step_count[g] = optimizer.get_step_count(kParamTypes[g]);
            directory_.update(visibility_entry(block));
        }
        for (size_t g = 0; g < kParamTypes.size(); ++g)
            store_.param_step_count[g] = optimizer.get_step_count(kParamTypes[g]);
        store_.global_step_ = std::max(store_.global_step_, current_step);
        return {};
    }
    std::expected<void, std::string> OutOfCoreCoordinator::export_full_model_to_gpu(
        int64_t current_step, lfs::core::SplatData& data, AdamOptimizer& optimizer, MrnfRowViews* mrnf, cudaStream_t stream) {
        auto committed = commit_all_resident(current_step, data, optimizer, mrnf, stream);
        if (!committed)
            return committed;
        try {
            if (!optimizer.get_state(ParamType::Means))
                optimizer.allocate_gradients();
            for (auto& block : store_.blocks) {
                auto caught_up = catch_up_block_on_gpu(block, current_step, mrnf, stream);
                if (!caught_up)
                    return caught_up;
                block.recompute_exact_bounds();
                directory_.update(visibility_entry(block));
            }
            auto allocated = allocate_working_set_buffers(store_.blocks.size(), store_.block_capacity, store_, data, optimizer, mrnf);
            if (!allocated)
                return std::unexpected(allocated.error());
            auto bufs = std::move(*allocated);
            std::vector<BlockId> all;
            all.reserve(store_.blocks.size());
            for (size_t i = 0; i < store_.blocks.size(); ++i) {
                all.push_back(static_cast<BlockId>(i));
                auto copied = copy_host_block_to_buffers(store_.blocks[i], i, bufs, store_, stream);
                if (!copied)
                    return copied;
            }
            auto sync = cudaStreamSynchronize(stream);
            if (sync != cudaSuccess)
                return std::unexpected(cudaGetErrorString(sync));
            install_working_set_buffers(std::move(bufs), all.size() * store_.block_capacity, data, optimizer, mrnf);
            resident_blocks_ = std::move(all);
            gpu_row_to_id_.resize(resident_blocks_.size() * store_.block_capacity, kInvalidGaussianId);
            rebuild_resident_maps();
            for (size_t g = 0; g < kParamTypes.size(); ++g) {
                for (const auto& block : store_.blocks)
                    store_.param_step_count[g] = std::max(store_.param_step_count[g], block.param_step_count[g]);
                if (auto* state = optimizer.get_state_mutable(kParamTypes[g]))
                    state->step_count = store_.param_step_count[g];
            }
            store_.global_step_ = std::max(store_.global_step_, current_step);
            return {};
        } catch (const std::exception& e) {
            return std::unexpected(e.what());
        }
    }
} // namespace lfs::training::ooc
