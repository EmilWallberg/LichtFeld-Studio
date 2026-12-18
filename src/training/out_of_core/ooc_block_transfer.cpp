// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "ooc_block_transfer.hpp"

#include "core/cuda/sh_layout.cuh"
#include "lfs/training/joint_adam_codec.hpp"
#include "lfs/training/ray_depth_step.cuh"
#include <algorithm>
#include <array>
#include <cstring>
#include <cuda_fp16.h>
#include <vector>

namespace lfs::training::ooc {
    namespace {
        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::Tensor;
        using lfs::core::TensorShape;
        using lfs::training::ParamType;

        constexpr std::array<ParamType, 6> kParamTypes{
            ParamType::Means, ParamType::Sh0, ParamType::ShN,
            ParamType::Scaling, ParamType::Rotation, ParamType::Opacity};

        std::expected<void, std::string> cuda_copy(void* dst, const void* src, size_t bytes,
                                                   cudaMemcpyKind kind, cudaStream_t stream) {
            if (!bytes)
                return {};
            const auto err = cudaMemcpyAsync(dst, src, bytes, kind, stream);
            if (err != cudaSuccess)
                return std::unexpected(cudaGetErrorString(err));
            return {};
        }

        uint32_t rest_coeffs(int degree) {
            return static_cast<uint32_t>((degree + 1) * (degree + 1) - 1);
        }

        Tensor allocate_rows(size_t rows, size_t columns, DataType dtype, Device device = Device::CUDA) {
            return Tensor::zeros_direct(TensorShape({rows, columns}), rows, device, dtype);
        }

        Tensor allocate_vector(size_t elements, DataType dtype, Device device = Device::CUDA) {
            return Tensor::zeros_direct(TensorShape({elements}), elements, device, dtype);
        }

        Tensor allocate_aux_rows(const Tensor& exemplar, size_t rows) {
            if (!exemplar.is_valid())
                return {};
            std::vector<size_t> dims;
            dims.reserve(exemplar.shape().rank());
            for (size_t i = 0; i < exemplar.shape().rank(); ++i)
                dims.push_back(exemplar.shape()[i]);
            if (dims.size() == 1) {
                dims[0] = rows;
                return Tensor::zeros_direct(TensorShape(dims), rows, exemplar.device(), exemplar.dtype());
            }
            dims.back() = rows;
            return Tensor::zeros(TensorShape(dims), exemplar.device(), exemplar.dtype());
        }

        std::expected<void, std::string> vector_to_gpu_tensor(const void* src, size_t bytes,
                                                              Tensor& dst, size_t row,
                                                              size_t bytes_per_row, cudaStream_t stream) {
            if (!dst.is_valid() || !bytes)
                return {};
            return cuda_copy(static_cast<std::byte*>(dst.data_ptr()) + row * bytes_per_row,
                             src, bytes, cudaMemcpyHostToDevice, stream);
        }

        std::expected<void, std::string> gpu_tensor_to_tensor(const Tensor& src, size_t src_row,
                                                              Tensor& dst, size_t dst_row,
                                                              size_t bytes, size_t src_stride,
                                                              size_t dst_stride, cudaStream_t stream) {
            if (!src.is_valid() || !dst.is_valid() || !bytes)
                return {};
            return cuda_copy(static_cast<std::byte*>(dst.data_ptr()) + dst_row * dst_stride,
                             static_cast<const std::byte*>(src.data_ptr()) + src_row * src_stride,
                             bytes, cudaMemcpyDeviceToDevice, stream);
        }

        template <class T>
        std::expected<void, std::string> host_vector_to_tensor(const std::vector<T>& src, Tensor& dst,
                                                               size_t dst_row, size_t block_capacity,
                                                               size_t total_rows, cudaStream_t stream) {
            if (src.empty() || !dst.is_valid())
                return {};
            const size_t stride = dst.bytes() / total_rows;
            return vector_to_gpu_tensor(src.data(), std::min(src.size() * sizeof(T), stride * block_capacity),
                                        dst, dst_row, stride, stream);
        }

        template <class T>
        std::expected<void, std::string> copy_host_to_working(const std::vector<T>& src, Tensor& dst,
                                                              size_t dst_block, size_t capacity,
                                                              size_t total_rows, cudaStream_t stream) {
            return host_vector_to_tensor(src, dst, dst_block * capacity, capacity, total_rows, stream);
        }
    } // namespace

    std::expected<WorkingSetBuffers, std::string> allocate_working_set_buffers(
        size_t num_blocks, size_t block_capacity, const GlobalGaussianStore& store,
        const lfs::core::SplatData&, const AdamOptimizer& opt, const MrnfRowViews* mrnf) {
        if (block_capacity != store.block_capacity || block_capacity % kCodecSubBlockSize != 0)
            return std::unexpected("working-set block capacity does not match store metadata");
        WorkingSetBuffers b;
        const size_t rows = num_blocks * block_capacity;
        if (store.fp16_shn)
            return std::unexpected("FP16 SH-N is not supported in M1 out-of-core mode");
        const uint32_t rest = rest_coeffs(store.sh_degree);
        const size_t sh_cells = static_cast<size_t>(rest) * 3;
        const auto attr_type = store.fp16_parameters ? DataType::Float16 : DataType::Float32;
        b.means = allocate_rows(rows, 3, DataType::Float32);
        b.sh0 = Tensor::zeros_direct({rows, 1, 3}, rows, Device::CUDA);
        b.shN = store.shn_mode == ShNCodecMode::Q16
                    ? allocate_vector(rows * sh_cells, DataType::Float16)
                    : allocate_vector(lfs::core::sh_swizzled_float_count(rows, rest),
                                      store.fp16_shn ? DataType::Float16 : DataType::Float32);
        if (store.shn_mode == ShNCodecMode::Q16)
            b.shN_value_bounds = Tensor::zeros_direct({(rows / 256) * 2}, (rows / 256) * 2, Device::CUDA);
        b.scaling = allocate_rows(rows, 3, attr_type);
        b.rotation = allocate_rows(rows, 4, attr_type);
        b.opacity = allocate_rows(rows, 1, attr_type);
        b.opacity.fill_(-100.0f);
        b.deleted = Tensor::zeros_direct({rows}, rows, Device::CUDA, DataType::Bool);
        b.deleted.fill_(true);
        if (rows && opt.lazy_last_step().is_valid())
            b.shn_lazy_last_step = Tensor::zeros_direct({rows, 2}, rows, Device::CUDA, DataType::UInt8);
        if (rows && opt.geom_last_step().is_valid())
            b.geom_lazy_last_step = Tensor::zeros_direct({rows, 2}, rows, Device::CUDA, DataType::UInt8);
        if (mrnf) {
            if (mrnf->refine_weight_max)
                b.refine_weight_max = allocate_vector(rows, DataType::Float32);
            if (mrnf->blend_peak)
                b.blend_peak = allocate_vector(rows, DataType::Float32);
            if (mrnf->renders)
                b.renders = allocate_vector(rows, DataType::Float32);
            if (mrnf->frozen_mask)
                b.frozen_mask = allocate_vector(rows, DataType::Bool);
            if (mrnf->free_mask && mrnf->free_mask->is_valid()) {
                b.deleted = Tensor::zeros_direct({rows}, rows, Device::CUDA, DataType::Bool);
                b.deleted.fill_(true);
            }
            if (mrnf->densification_info && mrnf->densification_info->is_valid())
                b.densification_info = allocate_aux_rows(*mrnf->densification_info, rows);
            if (mrnf->rendered_count && mrnf->rendered_count->is_valid())
                b.rendered_count = allocate_vector(rows, DataType::Float32);
            if (mrnf->precomputed_edge_scores && mrnf->precomputed_edge_scores->is_valid())
                b.precomputed_edge_scores = allocate_vector(rows, DataType::Float32);
            if (mrnf->edge_score_sum && mrnf->edge_score_sum->is_valid())
                b.edge_score_sum = allocate_vector(rows, DataType::Float32);
            if (mrnf->edge_view_scores && mrnf->edge_view_scores->is_valid())
                b.edge_view_scores = allocate_vector(rows, DataType::Float32);
            if (mrnf->step_blend_peak && mrnf->step_blend_peak->is_valid())
                b.step_blend_peak = allocate_vector(rows, DataType::Float32);
            if (mrnf->far_field_mask && mrnf->far_field_mask->is_valid())
                b.far_field_mask = allocate_vector(rows, DataType::Bool);
            if (mrnf->raw_support_mask && mrnf->raw_support_mask->is_valid())
                b.raw_support_mask = allocate_vector(rows, DataType::Bool);
            if (mrnf->flat_class_mask && mrnf->flat_class_mask->is_valid())
                b.flat_class_mask = allocate_vector(rows, DataType::Bool);
            if (mrnf->exchange_free_before_growth && mrnf->exchange_free_before_growth->is_valid())
                b.exchange_free_before_growth = allocate_vector(rows, DataType::Bool);
            if (mrnf->exchange_importance_sum && mrnf->exchange_importance_sum->is_valid())
                b.exchange_importance_sum = allocate_vector(rows, DataType::Float32);
            if (mrnf->exchange_birth && mrnf->exchange_birth->is_valid())
                b.exchange_birth = allocate_vector(rows, DataType::Float32);
            if (mrnf->exchange_view_count && mrnf->exchange_view_count->is_valid())
                b.exchange_view_count = allocate_vector(rows, DataType::Float32);
            if (mrnf->exchange_window_views && mrnf->exchange_window_views->is_valid())
                b.exchange_window_views = allocate_vector(rows, DataType::Float32);
            if (mrnf->ray_depth_state && (mrnf->ray_depth_state->is_valid() || mrnf->ray_depth_lr > 0.f)) {
                b.ray_depth_state = allocate_rows(rows, lfs::training::ray_depth::kStateStride, DataType::Float32);
                b.ray_depth_state.fill_(lfs::training::ray_depth::kUnobserved);
            }
            for (size_t i = 0; i < mrnf->temporal_motion_rows.size(); ++i) {
                const auto* tensor = mrnf->temporal_motion_rows[i];
                if (tensor && tensor->is_valid() && tensor->ndim() == 2 &&
                    tensor->dtype() == DataType::Int32)
                    b.temporal_motion_rows[i] = allocate_rows(rows, tensor->shape()[1], DataType::Int32);
            }
        }
        if (rows == 0)
            return b;
        const size_t cell_counts[]{3, 3, lfs::core::sh_swizzled_float_count(rows, rest), 3, 4, 1};
        for (size_t g = 0; g < 6; ++g) {
            const auto* st = opt.get_state(kParamTypes[g]);
            if (!st)
                continue;
            const auto mode = store.moment_modes[g];
            if (mode == MomentCodecMode::Joint16 || mode == MomentCodecMode::Joint8) {
                const size_t bytes_per_cell = mode == MomentCodecMode::Joint16 ? 4 : 2;
                const size_t cells = g == 2 ? lfs::core::sh_swizzled_float_count(rows, rest)
                                            : rows * (g == 4 ? 4 : g == 2                   ? sh_cells
                                                               : g == 0 || g == 1 || g == 3 ? 3
                                                                                            : 1);
                const size_t packed_bytes = cells * bytes_per_cell;
                b.exp_avg[g] = g == 2 ? allocate_vector(packed_bytes, DataType::UInt8)
                                      : Tensor::zeros_direct({rows, packed_bytes / rows}, rows,
                                                             Device::CUDA, DataType::UInt8);
                b.joint_bounds[g] = Tensor::zeros_direct({rows / 256, 4}, rows / 256, Device::CUDA);
            } else {
                if (st->exp_avg.is_valid()) {
                    b.exp_avg[g] = g == 2 ? allocate_vector(cell_counts[g], DataType::Float32)
                                          : allocate_rows(rows, g == 4 ? 4 : g == 2                   ? 1
                                                                         : g == 0 || g == 1 || g == 3 ? 3
                                                                                                      : 1,
                                                          DataType::Float32);
                }
            }
            if (st->grad.is_valid())
                b.grad[g] = g == 2 ? allocate_vector(cell_counts[g], DataType::Float32)
                                   : allocate_rows(rows, g == 4 ? 4 : g == 0 || g == 1 || g == 3 ? 3
                                                                                                 : 1,
                                                   DataType::Float32);
        }
        return b;
    }

    std::expected<void, std::string> copy_gpu_block_to_host(size_t block, StorageBlock& dst,
                                                            const lfs::core::SplatData& data, const AdamOptimizer& opt, const MrnfRowViews* mrnf,
                                                            cudaStream_t stream) {
        const size_t c = dst.capacity;
        const size_t base_row = block * c;
        const size_t source_rows = data.means_raw().shape()[0];
        const size_t live_rows = base_row < source_rows ? std::min(c, source_rows - base_row) : 0;
        if (live_rows == 0)
            return std::unexpected("GPU block starts beyond the live parameter rows");
        std::fill(dst.free_mask.begin() + live_rows, dst.free_mask.end(), uint8_t{1});
        auto float_rows = [&](const Tensor& src, std::vector<float>& out, size_t cells) -> std::expected<void, std::string> {
            if (!src.is_valid() || cells == 0)
                return {};
            const size_t n = live_rows * cells;
            const size_t offset = base_row * cells * lfs::core::dtype_size(src.dtype());
            if (src.dtype() == DataType::Float32)
                return cuda_copy(out.data(), static_cast<const std::byte*>(src.data_ptr()) + offset,
                                 n * sizeof(float), cudaMemcpyDeviceToHost, stream);
            if (src.dtype() != DataType::Float16)
                return std::unexpected("unsupported parameter dtype in out-of-core transfer");
            std::vector<__half> half(n);
            auto copied = cuda_copy(half.data(), static_cast<const std::byte*>(src.data_ptr()) + offset,
                                    n * sizeof(__half), cudaMemcpyDeviceToHost, stream);
            if (!copied)
                return copied;
            const auto err = cudaStreamSynchronize(stream);
            if (err != cudaSuccess)
                return std::unexpected(cudaGetErrorString(err));
            for (size_t i = 0; i < n; ++i)
                out[i] = __half2float(half[i]);
            return {};
        };
        auto s = float_rows(data.means_raw(), dst.means, 3);
        if (!s)
            return s;
        s = float_rows(data.sh0_raw(), dst.sh0, 3);
        if (!s)
            return s;
        s = float_rows(data.scaling_raw(), dst.scaling, 3);
        if (!s)
            return s;
        s = float_rows(data.rotation_raw(), dst.rotation, 4);
        if (!s)
            return s;
        s = float_rows(data.opacity_raw(), dst.opacity, 1);
        if (!s)
            return s;
        if (!dst.shN_q16.empty()) {
            const size_t cells = dst.shn_cells_per_row();
            const size_t allocated_rows = data.shN_raw().capacity() / cells;
            const size_t copy_rows = std::min(allocated_rows - base_row,
                                              std::min(c, ((live_rows + 31) / 32) * 32));
            const size_t bytes = copy_rows * cells * sizeof(uint16_t);
            s = cuda_copy(dst.shN_q16.data(), static_cast<const std::byte*>(data.shN_raw().data_ptr()) + base_row * cells * sizeof(uint16_t),
                          bytes, cudaMemcpyDeviceToHost, stream);
            if (!s)
                return s;
            const size_t bounds_count = std::min(c / 256, (live_rows + 255) / 256);
            s = cuda_copy(dst.shN_bounds.data(), static_cast<const std::byte*>(data.shN_value_bounds().data_ptr()) + block * (c / 256) * 2 * sizeof(float), bounds_count * 2 * sizeof(float),
                          cudaMemcpyDeviceToHost, stream);
            if (!s)
                return s;
        } else {
            if (data.shN_raw().dtype() == DataType::Float16)
                return std::unexpected("IEEE-half SH block transfer is unsupported");
            const uint32_t rest = static_cast<uint32_t>(data.max_sh_coeffs_rest());
            Tensor canonical = Tensor::zeros({live_rows, rest, 3}, Device::CUDA);
            const size_t block_floats = lfs::core::sh_swizzled_float_count(c, rest);
            lfs::core::undo_reorder_sh_from_swizzled(
                static_cast<const float*>(data.shN_raw().data_ptr()) + block * block_floats,
                canonical.ptr<float>(), live_rows, rest, rest, stream);
            s = cuda_copy(dst.shN.data(), canonical.data_ptr(), live_rows * dst.shn_cells_per_row() * sizeof(float),
                          cudaMemcpyDeviceToHost, stream);
            if (!s)
                return s;
        }
        const Tensor* free_mask = mrnf && mrnf->free_mask ? mrnf->free_mask : &data.deleted();
        if (free_mask->is_valid()) {
            s = cuda_copy(dst.free_mask.data(), static_cast<const std::byte*>(free_mask->data_ptr()) + base_row,
                          live_rows, cudaMemcpyDeviceToHost, stream);
            if (!s)
                return s;
        }
        const auto copy_step_clock = [&](const Tensor& source, std::vector<uint16_t>& out) {
            if (!source.is_valid() || base_row >= source.shape()[0])
                return std::expected<void, std::string>{};
            const size_t count = std::min(live_rows, source.shape()[0] - base_row);
            out.resize(c);
            return cuda_copy(out.data(), static_cast<const std::byte*>(source.data_ptr()) + base_row * sizeof(uint16_t),
                             count * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream);
        };
        s = copy_step_clock(opt.lazy_last_step(), dst.shn_lazy_last_step);
        if (!s)
            return s;
        s = copy_step_clock(opt.geom_last_step(), dst.geom_lazy_last_step);
        if (!s)
            return s;
        for (size_t g = 0; g < 6; ++g) {
            const auto* st = opt.get_state(kParamTypes[g]);
            if (!st || !st->exp_avg.is_valid())
                continue;
            if (st->joint_bits == 0)
                return std::unexpected("out-of-core transfer requires joint Adam moments; FP32 second moments are not available");
            auto& m = dst.moments[g];
            const size_t bytes_per_cell = st->joint_bits == 16 ? sizeof(uint32_t) : sizeof(uint16_t);
            const size_t cells = g == 2 ? dst.moment_cells_per_row(g) : (g == 4 ? 4 : g == 5 ? 1
                                                                                             : 3);
            const size_t live_cells = g == 2 ? lfs::core::sh_swizzled_float_count(live_rows, dst.shn_cells_per_row() / 3)
                                             : live_rows * cells;
            const size_t block_bytes = live_cells * bytes_per_cell;
            void* host = st->joint_bits == 16 ? static_cast<void*>(m.joint16.data())
                                              : static_cast<void*>(m.joint8.data());
            const size_t host_bytes = st->joint_bits == 16 ? m.joint16.size() * sizeof(uint32_t)
                                                           : m.joint8.size() * sizeof(uint16_t);
            if (g == 2) {
                if (st->joint_bits == 16) {
                    std::vector<uint32_t> packed(c * cells);
                    s = cuda_copy(packed.data(), static_cast<const std::byte*>(st->exp_avg.data_ptr()) + block * c * cells * bytes_per_cell,
                                  block_bytes, cudaMemcpyDeviceToHost, stream);
                    if (!s)
                        return s;
                    for (size_t r = 0; r < live_rows; ++r)
                        for (size_t cell = 0; cell < cells; ++cell)
                            m.joint16[dst.moment_index(g, r, cell)] =
                                packed[dst.moment_index(g, r, cell)];
                } else {
                    std::vector<uint16_t> packed(c * cells);
                    s = cuda_copy(packed.data(), static_cast<const std::byte*>(st->exp_avg.data_ptr()) + block * c * cells * bytes_per_cell,
                                  block_bytes, cudaMemcpyDeviceToHost, stream);
                    if (!s)
                        return s;
                    for (size_t r = 0; r < live_rows; ++r)
                        for (size_t cell = 0; cell < cells; ++cell)
                            m.joint8[dst.moment_index(g, r, cell)] =
                                packed[dst.moment_index(g, r, cell)];
                }
            } else {
                s = cuda_copy(host, static_cast<const std::byte*>(st->exp_avg.data_ptr()) + block * c * cells * bytes_per_cell,
                              std::min(block_bytes, host_bytes), cudaMemcpyDeviceToHost, stream);
                if (!s)
                    return s;
            }
            if (st->joint_bounds.is_valid()) {
                const size_t bounds_per_block = std::min(c / 256, (live_rows + 255) / 256);
                const size_t bounds_block_bytes = (c / 256) * 4 * sizeof(float);
                s = cuda_copy(m.joint_bounds.data(),
                              static_cast<const std::byte*>(st->joint_bounds.data_ptr()) +
                                  block * bounds_block_bytes,
                              bounds_per_block * 4 * sizeof(float), cudaMemcpyDeviceToHost, stream);
                if (!s)
                    return s;
            }
        }
        const auto sync_err = cudaStreamSynchronize(stream);
        if (sync_err != cudaSuccess)
            return std::unexpected(cudaGetErrorString(sync_err));
        for (size_t r = 0; r < c; ++r) {
            if (!dst.free_mask[r])
                continue;
            dst.opacity[r] = -100.0f;
            std::fill_n(dst.scaling.data() + r * 3, 3, -20.0f);
            std::fill_n(dst.rotation.data() + r * 4, 4, 0.0f);
            dst.rotation[r * 4] = 1.0f;
        }
        for (size_t r = 0; r < c; ++r) {
            if (!dst.free_mask[r])
                continue;
            for (size_t g = 0; g < 6; ++g) {
                auto& m = dst.moments[g];
                const size_t cells = dst.moment_cells_per_row(g);
                for (size_t cell = 0; cell < cells; ++cell) {
                    const size_t index = dst.moment_index(g, r, cell);
                    if (!m.exp_avg.empty())
                        m.exp_avg[index] = 0.0f;
                    if (!m.exp_avg_sq.empty())
                        m.exp_avg_sq[index] = 0.0f;
                    if (!m.joint16.empty())
                        m.joint16[index] = 0;
                    if (!m.joint8.empty())
                        m.joint8[index] = 0;
                }
            }
        }
        if (mrnf) {
            if (mrnf->refine_weight_max && mrnf->refine_weight_max->is_valid() &&
                mrnf->refine_weight_max->numel() > 0 && dst.refine_weight_max.empty()) {
                dst.enable_refine_weight();
            }
            if (mrnf->blend_peak && mrnf->blend_peak->is_valid() &&
                mrnf->blend_peak->numel() > 0 && dst.blend_peak.empty())
                dst.blend_peak.resize(dst.capacity);
            if (mrnf->renders && mrnf->renders->is_valid() &&
                mrnf->renders->numel() > 0 && dst.renders.empty())
                dst.renders.resize(dst.capacity);
            if ((mrnf->blend_peak && mrnf->blend_peak->is_valid() && mrnf->blend_peak->numel() > 0) ||
                (mrnf->renders && mrnf->renders->is_valid() && mrnf->renders->numel() > 0))
                dst.peak_rows_enabled = true;
            if (mrnf->densification_info && mrnf->densification_info->is_valid() &&
                mrnf->densification_info->numel() > 0) {
                const uint32_t channels = mrnf->densification_info->ndim() > 1
                                              ? static_cast<uint32_t>(mrnf->densification_info->shape()[0])
                                              : 1;
                if (dst.densification_info.empty())
                    dst.enable_densification_info(channels);
            }
            auto prepare_vector = [&](Tensor* tensor, std::vector<float>& rows) {
                if (tensor && tensor->is_valid() && rows.empty())
                    rows.resize(c);
            };
            prepare_vector(mrnf->rendered_count, dst.rendered_count);
            prepare_vector(mrnf->precomputed_edge_scores, dst.precomputed_edge_scores);
            prepare_vector(mrnf->edge_score_sum, dst.edge_score_sum);
            prepare_vector(mrnf->edge_view_scores, dst.edge_view_scores);
            prepare_vector(mrnf->step_blend_peak, dst.step_blend_peak);
            prepare_vector(mrnf->exchange_importance_sum, dst.exchange_importance_sum);
            prepare_vector(mrnf->exchange_birth, dst.exchange_birth);
            prepare_vector(mrnf->exchange_view_count, dst.exchange_view_count);
            prepare_vector(mrnf->exchange_window_views, dst.exchange_window_views);
            auto prepare_mask = [&](Tensor* tensor, std::vector<uint8_t>& rows) {
                if (tensor && tensor->is_valid() && rows.empty())
                    rows.resize(c);
            };
            prepare_mask(mrnf->far_field_mask, dst.far_field_mask);
            prepare_mask(mrnf->raw_support_mask, dst.raw_support_mask);
            prepare_mask(mrnf->flat_class_mask, dst.flat_class_mask);
            prepare_mask(mrnf->exchange_free_before_growth, dst.exchange_free_before_growth);
            if (mrnf->rendered_count && !mrnf->rendered_count->is_valid())
                dst.rendered_count.clear();
            if (mrnf->precomputed_edge_scores && !mrnf->precomputed_edge_scores->is_valid())
                dst.precomputed_edge_scores.clear();
            if (mrnf->edge_score_sum && !mrnf->edge_score_sum->is_valid())
                dst.edge_score_sum.clear();
            if (mrnf->edge_view_scores && !mrnf->edge_view_scores->is_valid())
                dst.edge_view_scores.clear();
            if (mrnf->step_blend_peak && !mrnf->step_blend_peak->is_valid())
                dst.step_blend_peak.clear();
            if (mrnf->far_field_mask && !mrnf->far_field_mask->is_valid())
                dst.far_field_mask.clear();
            if (mrnf->raw_support_mask && !mrnf->raw_support_mask->is_valid())
                dst.raw_support_mask.clear();
            if (mrnf->flat_class_mask && !mrnf->flat_class_mask->is_valid())
                dst.flat_class_mask.clear();
            if (mrnf->exchange_free_before_growth && !mrnf->exchange_free_before_growth->is_valid())
                dst.exchange_free_before_growth.clear();
            if (mrnf->exchange_importance_sum && !mrnf->exchange_importance_sum->is_valid())
                dst.exchange_importance_sum.clear();
            if (mrnf->exchange_birth && !mrnf->exchange_birth->is_valid())
                dst.exchange_birth.clear();
            if (mrnf->exchange_view_count && !mrnf->exchange_view_count->is_valid())
                dst.exchange_view_count.clear();
            if (mrnf->exchange_window_views && !mrnf->exchange_window_views->is_valid())
                dst.exchange_window_views.clear();
            auto copy_rows = [&](Tensor* t, std::vector<float>& out) -> std::expected<void, std::string> {
                if (!t || !t->is_valid() || out.empty())
                    return {};
                const size_t channels = t == mrnf->densification_info && t->ndim() > 1 ? t->shape()[0] : 1;
                const size_t total_rows = t->ndim() > 1 ? t->shape()[1] : t->shape()[0];
                const size_t available = block * c < total_rows ? std::min(live_rows, total_rows - block * c) : 0;
                for (size_t ch = 0; ch < channels; ++ch) {
                    if (available > 0) {
                        const size_t offset = (ch * total_rows + block * c) * sizeof(float);
                        auto e = cuda_copy(out.data() + ch * c,
                                           static_cast<const std::byte*>(t->data_ptr()) + offset,
                                           available * sizeof(float), cudaMemcpyDeviceToHost, stream);
                        if (!e)
                            return e;
                    }
                    std::fill(out.begin() + ch * c + available, out.begin() + (ch + 1) * c, 0.f);
                }
                return {};
            };
            s = copy_rows(mrnf->refine_weight_max, dst.refine_weight_max);
            if (!s)
                return s;
            s = copy_rows(mrnf->blend_peak, dst.blend_peak);
            if (!s)
                return s;
            s = copy_rows(mrnf->rendered_count, dst.rendered_count);
            if (!s)
                return s;
            s = copy_rows(mrnf->precomputed_edge_scores, dst.precomputed_edge_scores);
            if (!s)
                return s;
            s = copy_rows(mrnf->edge_score_sum, dst.edge_score_sum);
            if (!s)
                return s;
            s = copy_rows(mrnf->edge_view_scores, dst.edge_view_scores);
            if (!s)
                return s;
            s = copy_rows(mrnf->step_blend_peak, dst.step_blend_peak);
            if (!s)
                return s;
            s = copy_rows(mrnf->renders, dst.renders);
            if (!s)
                return s;
            s = copy_rows(mrnf->exchange_importance_sum, dst.exchange_importance_sum);
            if (!s)
                return s;
            s = copy_rows(mrnf->exchange_birth, dst.exchange_birth);
            if (!s)
                return s;
            s = copy_rows(mrnf->exchange_view_count, dst.exchange_view_count);
            if (!s)
                return s;
            s = copy_rows(mrnf->exchange_window_views, dst.exchange_window_views);
            if (!s)
                return s;
            s = copy_rows(mrnf->densification_info, dst.densification_info);
            if (!s)
                return s;
            if (mrnf->frozen_mask && mrnf->frozen_mask->is_valid() && !dst.frozen_mask.empty()) {
                s = cuda_copy(dst.frozen_mask.data(), static_cast<const std::byte*>(mrnf->frozen_mask->data_ptr()) + base_row,
                              live_rows, cudaMemcpyDeviceToHost, stream);
                if (!s)
                    return s;
            }
            auto copy_mask = [&](Tensor* tensor, std::vector<uint8_t>& out) -> std::expected<void, std::string> {
                if (!tensor || !tensor->is_valid() || out.empty())
                    return {};
                const size_t total_rows = tensor->ndim() > 1 ? tensor->shape()[1] : tensor->shape()[0];
                const size_t available = block * c < total_rows ? std::min(live_rows, total_rows - block * c) : 0;
                if (available > 0) {
                    auto e = cuda_copy(out.data(),
                                       static_cast<const std::byte*>(tensor->data_ptr()) + block * c,
                                       available, cudaMemcpyDeviceToHost, stream);
                    if (!e)
                        return e;
                }
                std::fill(out.begin() + available, out.end(), uint8_t{0});
                return {};
            };
            for (auto [tensor, rows] : {std::pair{mrnf->far_field_mask, &dst.far_field_mask},
                                        std::pair{mrnf->raw_support_mask, &dst.raw_support_mask},
                                        std::pair{mrnf->flat_class_mask, &dst.flat_class_mask},
                                        std::pair{mrnf->exchange_free_before_growth, &dst.exchange_free_before_growth}}) {
                s = copy_mask(tensor, *rows);
                if (!s)
                    return s;
            }
            if (mrnf->ray_depth_state && mrnf->ray_depth_state->is_valid()) {
                if (mrnf->ray_depth_state->ndim() != 2 ||
                    mrnf->ray_depth_state->shape()[1] != lfs::training::ray_depth::kStateStride ||
                    mrnf->ray_depth_state->dtype() != DataType::Float32)
                    return std::unexpected("MRNF ray-depth state must be float32 [rows, kStateStride]");
                const size_t stride = mrnf->ray_depth_state->shape()[1];
                if (dst.ray_depth_state.empty())
                    dst.ray_depth_state.resize(c * stride, lfs::training::ray_depth::kUnobserved);
                const size_t available = base_row < mrnf->ray_depth_state->shape()[0]
                                             ? std::min(live_rows, mrnf->ray_depth_state->shape()[0] - base_row)
                                             : 0;
                if (available > 0) {
                    s = cuda_copy(dst.ray_depth_state.data(),
                                  static_cast<const std::byte*>(mrnf->ray_depth_state->data_ptr()) +
                                      base_row * stride * sizeof(float),
                                  available * stride * sizeof(float), cudaMemcpyDeviceToHost, stream);
                    if (!s)
                        return s;
                }
                std::fill(dst.ray_depth_state.begin() + available * stride, dst.ray_depth_state.end(),
                          lfs::training::ray_depth::kUnobserved);
            } else if (mrnf->ray_depth_state) {
                dst.ray_depth_state.clear();
            }
            for (size_t i = 0; i < mrnf->temporal_motion_rows.size(); ++i) {
                const auto* tensor = mrnf->temporal_motion_rows[i];
                auto& out = dst.temporal_motion_rows[i];
                if (!tensor || !tensor->is_valid() || tensor->ndim() != 2 ||
                    tensor->dtype() != DataType::Int32) {
                    out.clear();
                    continue;
                }
                const size_t stride = tensor->shape()[1];
                if (out.empty())
                    out.resize(c * stride);
                const size_t total_rows = tensor->shape()[0];
                const size_t available = block * c < total_rows ? std::min(live_rows, total_rows - block * c) : 0;
                if (available > 0) {
                    s = cuda_copy(out.data(),
                                  static_cast<const std::byte*>(tensor->data_ptr()) + block * c * stride * sizeof(int32_t),
                                  available * stride * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
                    if (!s)
                        return s;
                }
                std::fill(out.begin() + available * stride, out.end(), int32_t{0});
            }
        }
        return {};
    }

    std::expected<void, std::string> copy_host_block_to_buffers(StorageBlock& src, size_t dst_block,
                                                                WorkingSetBuffers& dst, const GlobalGaussianStore& store, cudaStream_t stream) {
        const size_t c = src.capacity, rows = dst.means.shape()[0];
        for (size_t r = 0; r < c; ++r) {
            if (!src.free_mask[r])
                continue;
            src.opacity[r] = -100.0f;
            std::fill_n(src.scaling.data() + r * 3, 3, -20.0f);
            std::fill_n(src.rotation.data() + r * 4, 4, 0.0f);
            src.rotation[r * 4] = 1.0f;
        }
        const size_t row = dst_block * c;
        const size_t rest = rest_coeffs(store.sh_degree);
        auto fcopy = [&](const std::vector<float>& v, Tensor& t, size_t cells) -> std::expected<void, std::string> {
            if (v.empty() || !t.is_valid())
                return {};
            if (t.dtype() == DataType::Float16) {
                std::vector<__half> half(v.size());
                for (size_t i = 0; i < v.size(); ++i)
                    half[i] = __float2half(v[i]);
                return vector_to_gpu_tensor(half.data(), std::min(c * cells, v.size()) * sizeof(__half), t,
                                            row, cells * sizeof(__half), stream);
            }
            return vector_to_gpu_tensor(v.data(), std::min(c * cells, v.size()) * sizeof(float), t,
                                        row, cells * sizeof(float), stream);
        };
        auto s = fcopy(src.means, dst.means, 3);
        if (!s)
            return s;
        s = fcopy(src.sh0, dst.sh0, 3);
        if (!s)
            return s;
        s = fcopy(src.scaling, dst.scaling, 3);
        if (!s)
            return s;
        s = fcopy(src.rotation, dst.rotation, 4);
        if (!s)
            return s;
        s = fcopy(src.opacity, dst.opacity, 1);
        if (!s)
            return s;
        if (!src.shN_q16.empty()) {
            const size_t q16_block_bytes = c * src.shn_cells_per_row() * sizeof(uint16_t);
            s = cuda_copy(static_cast<std::byte*>(dst.shN.data_ptr()) + dst_block * q16_block_bytes,
                          src.shN_q16.data(), q16_block_bytes, cudaMemcpyHostToDevice, stream);
            if (!s)
                return s;
            const size_t bounds_block_bytes = (c / 256) * 2 * sizeof(float);
            s = cuda_copy(static_cast<std::byte*>(dst.shN_value_bounds.data_ptr()) +
                              dst_block * bounds_block_bytes,
                          src.shN_bounds.data(), bounds_block_bytes, cudaMemcpyHostToDevice, stream);
            if (!s)
                return s;
        } else {
            Tensor canonical = Tensor::zeros({c, rest, 3}, Device::CUDA);
            s = cuda_copy(canonical.data_ptr(), src.shN.data(), c * src.shn_cells_per_row() * sizeof(float), cudaMemcpyHostToDevice, stream);
            if (!s)
                return s;
            lfs::core::reorder_sh_to_swizzled(canonical.ptr<float>(),
                                              static_cast<float*>(dst.shN.data_ptr()) + dst_block * lfs::core::sh_swizzled_float_count(c, rest),
                                              c, rest, rest, stream);
            s = {};
        }
        if (!src.free_mask.empty()) {
            s = vector_to_gpu_tensor(src.free_mask.data(), src.free_mask.size(), dst.deleted, row, 1, stream);
            if (!s)
                return s;
        }
        for (const auto& [source, target] : {
                 std::pair{&src.shn_lazy_last_step, &dst.shn_lazy_last_step},
                 std::pair{&src.geom_lazy_last_step, &dst.geom_lazy_last_step}}) {
            if (source->empty())
                continue;
            s = vector_to_gpu_tensor(source->data(), source->size() * sizeof(uint16_t), *target,
                                     dst_block * c, sizeof(uint16_t), stream);
            if (!s)
                return s;
        }
        for (size_t g = 0; g < 6; ++g) {
            const auto& m = src.moments[g];
            if (!m.exp_avg_sq.empty())
                return std::unexpected("FP32 second moments are unsupported by AdamParamState");
            if (!m.exp_avg.empty()) {
                s = copy_host_to_working(m.exp_avg, dst.exp_avg[g], dst_block, c, rows, stream);
                if (!s)
                    return s;
            } else if (!m.joint16.empty()) {
                const size_t cells = src.moment_cells_per_row(g);
                std::vector<uint32_t> packed(c * cells);
                for (size_t r = 0; r < c; ++r)
                    for (size_t cell = 0; cell < cells; ++cell)
                        packed[src.moment_index(g, r, cell)] = m.joint16[src.moment_index(g, r, cell)];
                s = vector_to_gpu_tensor(packed.data(), packed.size() * sizeof(uint32_t),
                                         dst.exp_avg[g], dst_block * c, cells * sizeof(uint32_t), stream);
                if (!s)
                    return s;
            } else if (!m.joint8.empty()) {
                const size_t cells = src.moment_cells_per_row(g);
                std::vector<uint16_t> packed(c * cells);
                for (size_t r = 0; r < c; ++r)
                    for (size_t cell = 0; cell < cells; ++cell)
                        packed[src.moment_index(g, r, cell)] = m.joint8[src.moment_index(g, r, cell)];
                s = vector_to_gpu_tensor(packed.data(), packed.size() * sizeof(uint16_t),
                                         dst.exp_avg[g], dst_block * c, cells * sizeof(uint16_t), stream);
                if (!s)
                    return s;
            }
            if (!m.joint_bounds.empty() && dst.joint_bounds[g].is_valid()) {
                const size_t bounds_block_bytes = (c / 256) * 4 * sizeof(float);
                s = cuda_copy(static_cast<std::byte*>(dst.joint_bounds[g].data_ptr()) +
                                  dst_block * bounds_block_bytes,
                              m.joint_bounds.data(), bounds_block_bytes,
                              cudaMemcpyHostToDevice, stream);
                if (!s)
                    return s;
            }
        }
        if (!src.refine_weight_max.empty()) {
            s = copy_host_to_working(src.refine_weight_max, dst.refine_weight_max, dst_block, c, rows, stream);
            if (!s)
                return s;
        }
        if (!src.blend_peak.empty()) {
            s = copy_host_to_working(src.blend_peak, dst.blend_peak, dst_block, c, rows, stream);
            if (!s)
                return s;
        }
        if (!src.renders.empty()) {
            s = copy_host_to_working(src.renders, dst.renders, dst_block, c, rows, stream);
            if (!s)
                return s;
        }
        if (!src.frozen_mask.empty()) {
            s = vector_to_gpu_tensor(src.frozen_mask.data(), src.frozen_mask.size(), dst.frozen_mask, row, dst.frozen_mask.bytes() / rows, stream);
            if (!s)
                return s;
        }
        if (!src.densification_info.empty() && dst.densification_info.is_valid()) {
            const size_t channels = dst.densification_info.ndim() > 1 ? dst.densification_info.shape()[0] : 1;
            const size_t valid_rows = std::min(c, src.densification_info.size() / channels);
            for (size_t ch = 0; ch < channels; ++ch) {
                s = vector_to_gpu_tensor(src.densification_info.data() + ch * c, valid_rows * sizeof(float),
                                         dst.densification_info, ch * rows + row, sizeof(float), stream);
                if (!s)
                    return s;
            }
        }
        for (auto [source, target] : {
                 std::pair{&src.rendered_count, &dst.rendered_count},
                 std::pair{&src.precomputed_edge_scores, &dst.precomputed_edge_scores},
                 std::pair{&src.edge_score_sum, &dst.edge_score_sum},
                 std::pair{&src.edge_view_scores, &dst.edge_view_scores},
                 std::pair{&src.step_blend_peak, &dst.step_blend_peak}}) {
            if (source->empty())
                continue;
            s = copy_host_to_working(*source, *target, dst_block, c, rows, stream);
            if (!s)
                return s;
        }
        for (auto [source, target] : {
                 std::pair{&src.far_field_mask, &dst.far_field_mask},
                 std::pair{&src.raw_support_mask, &dst.raw_support_mask},
                 std::pair{&src.flat_class_mask, &dst.flat_class_mask},
                 std::pair{&src.exchange_free_before_growth, &dst.exchange_free_before_growth}}) {
            if (source->empty())
                continue;
            s = copy_host_to_working(*source, *target, dst_block, c, rows, stream);
            if (!s)
                return s;
        }
        for (size_t i = 0; i < src.temporal_motion_rows.size(); ++i) {
            if (src.temporal_motion_rows[i].empty() || !dst.temporal_motion_rows[i].is_valid())
                continue;
            s = copy_host_to_working(src.temporal_motion_rows[i], dst.temporal_motion_rows[i],
                                     dst_block, c, rows, stream);
            if (!s)
                return s;
        }
        for (auto [source, target] : {
                 std::pair{&src.exchange_importance_sum, &dst.exchange_importance_sum},
                 std::pair{&src.exchange_birth, &dst.exchange_birth},
                 std::pair{&src.exchange_view_count, &dst.exchange_view_count},
                 std::pair{&src.exchange_window_views, &dst.exchange_window_views}}) {
            if (source->empty())
                continue;
            s = copy_host_to_working(*source, *target, dst_block, c, rows, stream);
            if (!s)
                return s;
        }
        if (!src.ray_depth_state.empty()) {
            s = copy_host_to_working(src.ray_depth_state, dst.ray_depth_state, dst_block, c,
                                     rows, stream);
            if (!s)
                return s;
        }
        return {};
    }

    std::expected<void, std::string> copy_gpu_block_to_buffers(size_t src_block,
                                                               const lfs::core::SplatData& src_data, const AdamOptimizer& src_opt, const MrnfRowViews* mrnf,
                                                               size_t dst_block, WorkingSetBuffers& dst, const GlobalGaussianStore& store, cudaStream_t stream) {
        const size_t c = store.block_capacity;
        const size_t rows = dst.means.shape()[0];
        const size_t base_row = src_block * c;
        const size_t source_rows = src_data.means_raw().shape()[0];
        const size_t live_rows = base_row < source_rows ? std::min(c, source_rows - base_row) : 0;
        if (live_rows == 0)
            return std::unexpected("GPU block starts beyond the live parameter rows");
        auto cp = [&](const Tensor& src, Tensor& out, size_t source_row, size_t target_row,
                      size_t bytes) {
            return gpu_tensor_to_tensor(src, source_row, out, target_row, bytes,
                                        1, 1, stream);
        };
        auto rows_copy = [&](const Tensor& src, Tensor& out, size_t src_stride, size_t dst_stride) {
            if (!src.is_valid() || !out.is_valid())
                return std::expected<void, std::string>{};
            const size_t source_rows = src.ndim() > 0 ? src.shape()[0] : 0;
            const size_t available = src_block * c < source_rows
                                         ? std::min(live_rows, source_rows - src_block * c)
                                         : 0;
            return cp(src, out, src_block * c * src_stride, dst_block * c * dst_stride,
                      available * std::min(src_stride, dst_stride));
        };
        const size_t param_bytes = store.fp16_parameters ? sizeof(uint16_t) : sizeof(float);
        auto s = rows_copy(src_data.means_raw(), dst.means, 3 * param_bytes, 3 * param_bytes);
        if (!s)
            return s;
        s = rows_copy(src_opt.lazy_last_step(), dst.shn_lazy_last_step, sizeof(uint16_t), sizeof(uint16_t));
        if (!s)
            return s;
        s = rows_copy(src_opt.geom_last_step(), dst.geom_lazy_last_step, sizeof(uint16_t), sizeof(uint16_t));
        if (!s)
            return s;
        s = rows_copy(src_data.sh0_raw(), dst.sh0, 3 * sizeof(float), 3 * sizeof(float));
        if (!s)
            return s;
        const size_t rest = rest_coeffs(store.sh_degree);
        if (store.shn_mode == ShNCodecMode::Q16) {
            const size_t cells = rest * 3;
            const size_t source_capacity_rows = src_data.shN_raw().capacity() / cells;
            const size_t target_capacity_rows = dst.shN.capacity() / cells;
            const size_t copy_rows = std::min({source_capacity_rows - base_row,
                                               target_capacity_rows - dst_block * c,
                                               c, ((live_rows + 31) / 32) * 32});
            s = cp(src_data.shN_raw(), dst.shN,
                   base_row * cells * sizeof(uint16_t),
                   dst_block * c * cells * sizeof(uint16_t),
                   copy_rows * cells * sizeof(uint16_t));
        } else {
            const size_t block_floats = lfs::core::sh_swizzled_float_count(c, rest);
            const size_t elt = store.fp16_shn ? sizeof(uint16_t) : sizeof(float);
            s = cp(src_data.shN_raw(), dst.shN, src_block * block_floats * elt,
                   dst_block * block_floats * elt,
                   lfs::core::sh_swizzled_float_count(live_rows, rest) * elt);
        }
        if (!s)
            return s;
        s = rows_copy(src_data.scaling_raw(), dst.scaling, 3 * param_bytes, 3 * param_bytes);
        if (!s)
            return s;
        s = rows_copy(src_data.rotation_raw(), dst.rotation, 4 * param_bytes, 4 * param_bytes);
        if (!s)
            return s;
        s = rows_copy(src_data.opacity_raw(), dst.opacity, param_bytes, param_bytes);
        if (!s)
            return s;
        if (live_rows < c) {
            std::vector<uint8_t> deleted_tail(c - live_rows, 1);
            s = vector_to_gpu_tensor(deleted_tail.data(), deleted_tail.size(), dst.deleted,
                                     dst_block * c + live_rows, 1, stream);
            if (!s)
                return s;
        }
        s = rows_copy(src_data.deleted(), dst.deleted, sizeof(uint8_t), sizeof(uint8_t));
        if (!s)
            return s;
        if (src_data.shN_value_bounds().is_valid() && dst.shN_value_bounds.is_valid()) {
            const size_t so = src_block * (c / 256) * 2 * sizeof(float);
            const size_t doff = dst_block * (c / 256) * 2 * sizeof(float);
            s = cp(src_data.shN_value_bounds(), dst.shN_value_bounds, so, doff,
                   ((live_rows + 255) / 256) * 2 * sizeof(float));
            if (!s)
                return s;
        }
        for (size_t g = 0; g < 6; ++g) {
            const auto* st = src_opt.get_state(kParamTypes[g]);
            if (!st)
                continue;
            const auto mode = store.moment_modes[g];
            if (mode == MomentCodecMode::Joint16 || mode == MomentCodecMode::Joint8) {
                const size_t packed = mode == MomentCodecMode::Joint16 ? sizeof(uint32_t) : sizeof(uint16_t);
                const size_t block_cells = g == 2 ? lfs::core::sh_swizzled_float_count(c, rest)
                                                  : c * (g == 4 ? 4 : g == 5 ? 1
                                                                             : 3);
                const size_t live_cells = g == 2 ? lfs::core::sh_swizzled_float_count(live_rows, rest)
                                                 : live_rows * (g == 4 ? 4 : g == 5 ? 1
                                                                                    : 3);
                s = cp(st->exp_avg, dst.exp_avg[g], src_block * block_cells * packed,
                       dst_block * block_cells * packed, live_cells * packed);
            } else {
                const size_t block_cells = g == 2 ? lfs::core::sh_swizzled_float_count(c, rest)
                                                  : c * (g == 4 ? 4 : g == 5 ? 1
                                                                             : 3);
                const size_t live_cells = g == 2 ? lfs::core::sh_swizzled_float_count(live_rows, rest)
                                                 : live_rows * (g == 4 ? 4 : g == 5 ? 1
                                                                                    : 3);
                s = cp(st->exp_avg, dst.exp_avg[g], src_block * block_cells * sizeof(float),
                       dst_block * block_cells * sizeof(float), live_cells * sizeof(float));
            }
            if (!s)
                return s;
            const size_t grad_block_cells = g == 2 ? lfs::core::sh_swizzled_float_count(c, rest)
                                                   : c * (g == 4 ? 4 : g == 5 ? 1
                                                                              : 3);
            const size_t grad_live_cells = g == 2 ? lfs::core::sh_swizzled_float_count(live_rows, rest)
                                                  : live_rows * (g == 4 ? 4 : g == 5 ? 1
                                                                                     : 3);
            s = cp(st->grad, dst.grad[g], src_block * grad_block_cells * sizeof(float),
                   dst_block * grad_block_cells * sizeof(float), grad_live_cells * sizeof(float));
            if (st->joint_bounds.is_valid() && dst.joint_bounds[g].is_valid()) {
                const size_t offset = (c / 256) * 4 * sizeof(float);
                const size_t live_bytes = std::min(c / 256, (live_rows + 255) / 256) * 4 * sizeof(float);
                s = cp(st->joint_bounds, dst.joint_bounds[g], src_block * offset,
                       dst_block * offset, live_bytes);
                if (!s)
                    return s;
            }
        }
        if (mrnf) {
            for (size_t i = 0; i < mrnf->temporal_motion_rows.size(); ++i) {
                const auto* src = mrnf->temporal_motion_rows[i];
                auto& out = dst.temporal_motion_rows[i];
                if (!src || !src->is_valid() || !out.is_valid() || src->ndim() != 2 ||
                    src->dtype() != DataType::Int32 || src->shape()[0] == 0)
                    continue;
                const size_t row_bytes = src->bytes() / src->shape()[0];
                s = rows_copy(*src, out, row_bytes, row_bytes);
                if (!s)
                    return s;
            }
            for (auto [src, out] : {std::pair{mrnf->refine_weight_max, &dst.refine_weight_max},
                                    std::pair{mrnf->blend_peak, &dst.blend_peak},
                                    std::pair{mrnf->renders, &dst.renders},
                                    std::pair{mrnf->frozen_mask, &dst.frozen_mask},
                                    std::pair{mrnf->exchange_importance_sum, &dst.exchange_importance_sum},
                                    std::pair{mrnf->exchange_birth, &dst.exchange_birth},
                                    std::pair{mrnf->exchange_view_count, &dst.exchange_view_count},
                                    std::pair{mrnf->exchange_window_views, &dst.exchange_window_views},
                                    std::pair{mrnf->ray_depth_state, &dst.ray_depth_state},
                                    std::pair{mrnf->rendered_count, &dst.rendered_count},
                                    std::pair{mrnf->precomputed_edge_scores, &dst.precomputed_edge_scores},
                                    std::pair{mrnf->edge_score_sum, &dst.edge_score_sum},
                                    std::pair{mrnf->edge_view_scores, &dst.edge_view_scores},
                                    std::pair{mrnf->step_blend_peak, &dst.step_blend_peak},
                                    std::pair{mrnf->far_field_mask, &dst.far_field_mask},
                                    std::pair{mrnf->raw_support_mask, &dst.raw_support_mask},
                                    std::pair{mrnf->flat_class_mask, &dst.flat_class_mask},
                                    std::pair{mrnf->exchange_free_before_growth, &dst.exchange_free_before_growth},
                                    std::pair{mrnf->densification_info, &dst.densification_info}}) {
                if (!src || !src->is_valid() || !out->is_valid())
                    continue;
                if (src == mrnf->densification_info && src->ndim() > 1) {
                    const size_t channels = src->shape()[0];
                    const size_t total = src->shape()[1];
                    const size_t valid_rows = base_row < total ? std::min(c, total - base_row) : 0;
                    for (size_t ch = 0; ch < channels; ++ch) {
                        s = cp(*src, *out, (ch * total + base_row) * sizeof(float),
                               ch * rows * sizeof(float) + dst_block * c * sizeof(float), valid_rows * sizeof(float));
                        if (!s)
                            return s;
                    }
                } else {
                    const bool is_mask = src == mrnf->frozen_mask || src == mrnf->far_field_mask ||
                                         src == mrnf->raw_support_mask || src == mrnf->flat_class_mask ||
                                         src == mrnf->exchange_free_before_growth;
                    const size_t row_bytes = src == mrnf->ray_depth_state
                                                 ? lfs::training::ray_depth::kStateStride * sizeof(float)
                                             : is_mask ? sizeof(uint8_t)
                                                       : sizeof(float);
                    s = rows_copy(*src, *out, row_bytes, row_bytes);
                    if (!s)
                        return s;
                }
            }
        }
        return {};
    }

    void install_working_set_buffers(WorkingSetBuffers&& b, size_t total_rows,
                                     lfs::core::SplatData& data, AdamOptimizer& opt, MrnfRowViews* mrnf) {
        opt.set_lazy_adam_enabled(false);
        data.means_raw() = std::move(b.means);
        data.sh0_raw() = std::move(b.sh0);
        data.shN_raw() = std::move(b.shN);
        data.shN_value_bounds() = std::move(b.shN_value_bounds);
        data.scaling_raw() = std::move(b.scaling);
        data.rotation_raw() = std::move(b.rotation);
        data.opacity_raw() = std::move(b.opacity);
        data.deleted() = std::move(b.deleted);
        for (size_t g = 0; g < 6; ++g)
            if (auto* st = opt.get_state_mutable(kParamTypes[g])) {
                st->exp_avg = std::move(b.exp_avg[g]);
                st->joint_bounds = std::move(b.joint_bounds[g]);
                st->grad = std::move(b.grad[g]);
                if (kParamTypes[g] == ParamType::ShN) {
                    const auto sh_size = lfs::core::sh_swizzled_float_count(total_rows,
                                                                            rest_coeffs(data.get_max_sh_degree()));
                    st->size = sh_size;
                    st->capacity = sh_size;
                } else {
                    st->size = total_rows;
                    st->capacity = total_rows;
                }
            }
        opt.lazy_last_step_mutable() = std::move(b.shn_lazy_last_step);
        opt.geom_last_step_mutable() = std::move(b.geom_lazy_last_step);
        if (mrnf) {
            if (mrnf->refine_weight_max)
                *mrnf->refine_weight_max = std::move(b.refine_weight_max);
            if (mrnf->blend_peak)
                *mrnf->blend_peak = std::move(b.blend_peak);
            if (mrnf->renders)
                *mrnf->renders = std::move(b.renders);
            if (mrnf->frozen_mask) {
                *mrnf->frozen_mask = std::move(b.frozen_mask);
                opt.set_frozen_mask(*mrnf->frozen_mask);
            }
            if (mrnf->densification_info)
                *mrnf->densification_info = std::move(b.densification_info);
            if (mrnf->rendered_count)
                *mrnf->rendered_count = std::move(b.rendered_count);
            if (mrnf->precomputed_edge_scores)
                *mrnf->precomputed_edge_scores = std::move(b.precomputed_edge_scores);
            if (mrnf->edge_score_sum)
                *mrnf->edge_score_sum = std::move(b.edge_score_sum);
            if (mrnf->edge_view_scores)
                *mrnf->edge_view_scores = std::move(b.edge_view_scores);
            if (mrnf->step_blend_peak)
                *mrnf->step_blend_peak = std::move(b.step_blend_peak);
            if (mrnf->far_field_mask) {
                *mrnf->far_field_mask = std::move(b.far_field_mask);
                opt.set_mean_step_far_mask(*mrnf->far_field_mask);
            }
            if (mrnf->raw_support_mask)
                *mrnf->raw_support_mask = std::move(b.raw_support_mask);
            if (mrnf->flat_class_mask)
                *mrnf->flat_class_mask = std::move(b.flat_class_mask);
            if (mrnf->exchange_free_before_growth)
                *mrnf->exchange_free_before_growth = std::move(b.exchange_free_before_growth);
            if (mrnf->exchange_importance_sum)
                *mrnf->exchange_importance_sum = std::move(b.exchange_importance_sum);
            if (mrnf->exchange_birth)
                *mrnf->exchange_birth = std::move(b.exchange_birth);
            if (mrnf->exchange_view_count)
                *mrnf->exchange_view_count = std::move(b.exchange_view_count);
            if (mrnf->exchange_window_views)
                *mrnf->exchange_window_views = std::move(b.exchange_window_views);
            if (mrnf->ray_depth_state) {
                *mrnf->ray_depth_state = std::move(b.ray_depth_state);
                opt.set_ray_depth(*mrnf->ray_depth_state, mrnf->ray_depth_lr);
            }
            for (size_t i = 0; i < mrnf->temporal_motion_rows.size(); ++i)
                if (mrnf->temporal_motion_rows[i])
                    *mrnf->temporal_motion_rows[i] = std::move(b.temporal_motion_rows[i]);
            if (mrnf->free_mask && mrnf->free_mask->is_valid())
                *mrnf->free_mask = data.deleted().clone();
        }
        data.refresh_deleted_count();
    }

    std::expected<void, std::string> copy_initial_moments_to_store(
        const AdamOptimizer& opt, GlobalGaussianStore& store, cudaStream_t stream) {
        return copy_initial_moments_to_store(opt, store, std::span<const size_t>{}, stream);
    }

    std::expected<void, std::string> copy_initial_moments_to_store(
        const AdamOptimizer& opt, GlobalGaussianStore& store, std::span<const size_t> permutation, cudaStream_t) {
        const size_t total = store.blocks.size() * store.block_capacity;
        for (size_t g = 0; g < 6; ++g) {
            const auto* state = opt.get_state(kParamTypes[g]);
            if (!state || !state->exp_avg.is_valid())
                continue;
            auto packed = state->exp_avg.to(Device::CPU).contiguous();
            auto bounds = state->joint_bounds.is_valid() ? state->joint_bounds.to(Device::CPU).contiguous() : Tensor{};
            const auto* packed_bytes = static_cast<const uint8_t*>(packed.data_ptr());
            const auto* fp32 = static_cast<const float*>(packed.data_ptr());
            const auto* source_bounds = bounds.is_valid() ? static_cast<const float*>(bounds.data_ptr()) : nullptr;
            for (size_t bi = 0; bi < store.blocks.size(); ++bi) {
                auto& block = store.blocks[bi];
                auto& payload = block.moments[g];
                const size_t cells = block.moment_cells_per_row(g);
                std::vector<float> first(block.capacity * cells, 0.f);
                std::vector<float> second(block.capacity * cells, 0.f);
                for (size_t row = 0; row < block.capacity; ++row) {
                    const size_t dst_global = bi * store.block_capacity + row;
                    if (dst_global >= total || (!permutation.empty() && dst_global >= permutation.size()))
                        continue;
                    const size_t src_row = permutation.empty() ? dst_global : permutation[dst_global];
                    if (src_row >= total)
                        continue;
                    for (size_t c = 0; c < cells; ++c) {
                        const size_t src_cell = g == 2 ? block.moment_index(g, src_row, c)
                                                       : src_row * cells + c;
                        if (state->is_joint()) {
                            if (!source_bounds)
                                return std::unexpected("joint optimizer state is missing its bounds");
                            const float* b = source_bounds + (src_row / 256) * 4;
                            float m = 0.f, v = 0.f;
                            if (state->joint_bits == 16)
                                joint_adam::Codec16::decode_g1g2(packed_bytes, src_cell, b[0], b[1], b[2], b[3], m, v);
                            else
                                joint_adam::Codec8::decode_g1g2(packed_bytes, src_cell, b[0], b[1], b[2], b[3], m, v);
                            first[row * cells + c] = m;
                            second[row * cells + c] = v;
                        } else {
                            first[row * cells + c] = fp32[src_cell];
                        }
                    }
                }
                if (block.moment_modes[g] == MomentCodecMode::Fp32) {
                    for (size_t row = 0; row < block.capacity; ++row)
                        for (size_t c = 0; c < cells; ++c) {
                            const size_t src = row * cells + c;
                            const size_t dst = block.moment_index(g, row, c);
                            payload.exp_avg[dst] = first[src];
                            payload.exp_avg_sq[dst] = second[src];
                        }
                    continue;
                }
                const bool is16 = block.moment_modes[g] == MomentCodecMode::Joint16;
                for (size_t sub = 0; sub < block.capacity / 256; ++sub) {
                    const size_t first_row = sub * 256;
                    const size_t offset = first_row * cells;
                    float b[4];
                    if (is16)
                        joint_adam::Codec16::reduce_bounds(first.data() + offset, second.data() + offset, 256 * cells, b);
                    else
                        joint_adam::Codec8::reduce_bounds(first.data() + offset, second.data() + offset, 256 * cells, b);
                    std::copy_n(b, 4, payload.joint_bounds.data() + sub * 4);
                    for (size_t row = first_row; row < first_row + 256; ++row)
                        for (size_t c = 0; c < cells; ++c) {
                            const size_t idx = block.moment_index(g, row, c);
                            const size_t value = row * cells + c;
                            if (is16)
                                joint_adam::Codec16::encode_g1g2(reinterpret_cast<uint8_t*>(payload.joint16.data()), idx, first[value], second[value], b[0], b[1], b[2], b[3]);
                            else
                                joint_adam::Codec8::encode_g1g2(reinterpret_cast<uint8_t*>(payload.joint8.data()), idx, first[value], second[value], b[0], b[1], b[2], b[3]);
                        }
                }
            }
        }
        return {};
    }
} // namespace lfs::training::ooc
