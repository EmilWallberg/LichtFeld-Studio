// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "ooc_lazy_catchup.cuh"
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>
namespace lfs::training::ooc {
    namespace {
        constexpr float kRetireGrace = 30.f;
        constexpr float kCoveredReach = .5f;
        __device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
        __device__ float logit(float p) {
            if (isnan(p))
                return p;
            p = fminf(fmaxf(p, 1e-12f), nextafterf(1.f, 0.f));
            return logf(p / (1.f - p));
        }
        __device__ float row_reach(float peak, float raw_opacity) {
            const float op = fmaxf(sigmoid(raw_opacity), 1e-6f);
            return peak >= op ? 1.f : fminf(fmaxf(peak / op, 0.f), 1.f);
        }
        __device__ float lr_for(const LrHistoryEntry& e, int g) {
            switch (g) {
            case 0: return e.lr_means;
            case 1: return e.lr_sh0;
            case 2: return e.lr_shN;
            case 3: return e.lr_scaling;
            case 4: return e.lr_rotation;
            default: return e.lr_opacity;
            }
        }
        __device__ void apply_decay_row(const LazyCatchupParams& p, size_t row, const DecayEpoch& e, float peak) {
            if (!p.params[5] || !p.params[3])
                return;
            float* opacity = p.params[5] + row;
            float* scale = p.params[3] + row * p.elements_per_row[3];
            float reach = 1.f;
            if (p.peak_rows_on && p.blend_peak && p.renders) {
                const float raw_op = *opacity;
                const float op = sigmoid(raw_op);
                const float r = p.renders[row] >= kRetireGrace ? row_reach(peak * p.blend_peak_scale, raw_op) : 1.f;
                const float largest = fmaxf(scale[0], fmaxf(scale[1], scale[2]));
                reach = op >= .35f && r < kCoveredReach && largest >= e.covered_log_size_floor ? r : 1.f;
            }
            const float t_shrink = (1.f - e.train_t) * reach;
            const float delta = e.opacity_decay * t_shrink;
            // Nonresident rows have no per-refine rendered_count, irrespective of lifetime _renders.
            if (!e.opacity_decay_rendered_only && (delta != 0.f || isinf(*opacity))) {
                const float op = sigmoid(*opacity);
                const float eff = e.opaque_preserving_decay ? delta * powf(fmaxf(1.f - op, 0.f), 2.f) : delta;
                if (eff != 0.f || isinf(*opacity))
                    *opacity = logit(op - eff);
            }
            if (reach > 0.f && !e.scale_decay_rendered_only) {
                const float factor = 1.f - e.scale_decay * t_shrink;
                for (int d = 0; d < 3; ++d)
                    scale[d] = logf(fmaxf(expf(scale[d]) * factor, 1e-12f));
            }
        }
        __global__ void catchup_kernel(LazyCatchupParams p, const LrHistoryEntry* lr, size_t n_lr,
                                       const DecayEpoch* decay, size_t n_decay) {
            const size_t row = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
            if (row >= p.num_rows || (p.free_mask && p.free_mask[row]) || (p.frozen_mask && p.frozen_mask[row]))
                return;
            size_t lr_i = 0, decay_i = 0;
            while (lr_i < n_lr && lr[lr_i].step < p.last_step)
                ++lr_i;
            while (decay_i < n_decay && decay[decay_i].iter < p.last_step)
                ++decay_i;
            int64_t step_count[6];
            for (int g = 0; g < 6; ++g)
                step_count[g] = p.param_step_count[g];
            float peak = p.blend_peak ? p.blend_peak[row] : 0.f;
            int64_t peak_cursor = p.last_step;
            for (int64_t tick = p.last_step; tick < p.current_step; ++tick) {
                while (decay_i < n_decay && decay[decay_i].iter == tick) {
                    if (p.peak_rows_on && p.blend_peak) {
                        const int64_t k = tick - peak_cursor;
                        if (k > 0)
                            peak *= powf(.5f, static_cast<float>(k) / p.peak_half_life_steps);
                        peak_cursor = tick;
                    }
                    apply_decay_row(p, row, decay[decay_i], peak);
                    ++decay_i;
                }
                if (lr_i >= n_lr || lr[lr_i].step != tick)
                    continue;
                const LrHistoryEntry& e = lr[lr_i++];
                for (int g = 0; g < 6; ++g) {
                    float* param = p.params[g];
                    float* m = p.exp_avg[g];
                    float* v = p.exp_avg_sq[g];
                    const float rate = lr_for(e, g);
                    if (!param || !m || !v || (g == 2 && !(rate > 0.f)))
                        continue;
                    const float b1 = static_cast<float>(e.beta1), b2 = static_cast<float>(e.beta2);
                    const int64_t count = ++step_count[g];
                    const float bias_correction1_rcp = static_cast<float>(
                        1.0 / (1.0 - pow(e.beta1, static_cast<double>(count))));
                    const float bias_correction2_sqrt_rcp = static_cast<float>(
                        1.0 / sqrt(1.0 - pow(e.beta2, static_cast<double>(count))));
                    const float step_size = rate * bias_correction1_rcp;
                    const size_t base = row * p.elements_per_row[g];
                    for (size_t d = 0; d < p.elements_per_row[g]; ++d) {
                        const size_t j = base + d;
                        m[j] *= b1;
                        v[j] *= b2;
                        const float denom = sqrtf(v[j]) * bias_correction2_sqrt_rcp + e.eps;
                        param[j] -= step_size * m[j] / denom;
                    }
                }
            }
            while (decay_i < n_decay && decay[decay_i].iter < p.current_step) {
                const int64_t epoch_step = decay[decay_i].iter;
                if (p.peak_rows_on && p.blend_peak) {
                    const int64_t k = epoch_step - peak_cursor;
                    if (k > 0)
                        peak *= powf(.5f, static_cast<float>(k) / p.peak_half_life_steps);
                    peak_cursor = epoch_step;
                }
                apply_decay_row(p, row, decay[decay_i], peak);
                ++decay_i;
            }
            if (p.peak_rows_on && p.blend_peak) {
                const int64_t k = p.current_step - peak_cursor;
                if (k > 0)
                    peak *= powf(.5f, static_cast<float>(k) / p.peak_half_life_steps);
                p.blend_peak[row] = peak;
            }
        }
        __device__ void atomic_max_f(float* addr, float val) {
            int* bits = reinterpret_cast<int*>(addr);
            int old = atomicCAS(bits, 0, 0), assumed;
            do {
                assumed = old;
                if (__int_as_float(assumed) >= val)
                    break;
                old = atomicCAS(bits, assumed, __float_as_int(val));
            } while (old != assumed);
        }
        __device__ void atomic_min_f(float* addr, float val) {
            int* bits = reinterpret_cast<int*>(addr);
            int old = atomicCAS(bits, 0, 0), assumed;
            do {
                assumed = old;
                if (__int_as_float(assumed) <= val)
                    break;
                old = atomicCAS(bits, assumed, __float_as_int(val));
            } while (old != assumed);
        }
        __global__ void init_reduce(OocBlockReductionResult* out, size_t n) {
            const size_t b = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
            if (b >= n)
                return;
            auto& r = out[b];
            for (int d = 0; d < 3; ++d) {
                r.aabb_min[d] = INFINITY;
                r.aabb_max[d] = -INFINITY;
            }
            r.max_log_scale = r.max_opacity = -INFINITY;
            r.live_count = 0;
            r.max_step_ratio_means = r.max_step_ratio_scale = r.max_step_ratio_opacity = 0.f;
        }
        __global__ void reduce_blocks(OocBlockReductionParams p, OocBlockReductionResult* out, float eps) {
            __shared__ float mins[3][256], maxs[3][256], max_scale[256], max_opacity[256], ratios[3][256];
            __shared__ uint32_t live[256];
            const unsigned lane = threadIdx.x;
            const size_t row = blockIdx.x * size_t(blockDim.x) + lane;
            const bool is_live = row < p.total_gpu_rows &&
                                 !(p.free_mask && p.free_mask[row]);
            live[lane] = is_live ? 1u : 0u;
            for (int d = 0; d < 3; ++d) {
                const float x = is_live ? p.means[row * 3 + d] : 0.f;
                mins[d][lane] = is_live ? x : INFINITY;
                maxs[d][lane] = is_live ? x : -INFINITY;
                max_scale[lane] = d == 0 ? (is_live ? p.scaling[row * 3] : -INFINITY)
                                         : fmaxf(max_scale[lane], is_live ? p.scaling[row * 3 + d] : -INFINITY);
            }
            max_opacity[lane] = is_live ? sigmoid(p.opacity_raw[row]) : -INFINITY;
            const int widths[3] = {3, 3, 1};
            for (int g = 0; g < 3; ++g) {
                float ratio = 0.f;
                if (is_live && p.exp_avg[g] && p.exp_avg_sq[g])
                    for (int d = 0; d < widths[g]; ++d) {
                        const size_t j = row * widths[g] + d;
                        ratio = fmaxf(ratio, fabsf(p.exp_avg[g][j]) / (sqrtf(fmaxf(p.exp_avg_sq[g][j], 0.f)) + eps));
                    }
                ratios[g][lane] = ratio;
            }
            __syncthreads();
            for (unsigned stride = 128; stride; stride >>= 1) {
                if (lane < stride) {
                    live[lane] += live[lane + stride];
                    for (int d = 0; d < 3; ++d) {
                        mins[d][lane] = fminf(mins[d][lane], mins[d][lane + stride]);
                        maxs[d][lane] = fmaxf(maxs[d][lane], maxs[d][lane + stride]);
                    }
                    max_scale[lane] = fmaxf(max_scale[lane], max_scale[lane + stride]);
                    max_opacity[lane] = fmaxf(max_opacity[lane], max_opacity[lane + stride]);
                    for (int g = 0; g < 3; ++g)
                        ratios[g][lane] = fmaxf(ratios[g][lane], ratios[g][lane + stride]);
                }
                __syncthreads();
            }
            if (lane == 0) {
                const size_t b = row / p.block_capacity;
                auto& r = out[b];
                atomicAdd(&r.live_count, live[0]);
                for (int d = 0; d < 3; ++d) {
                    atomic_min_f(&r.aabb_min[d], mins[d][0]);
                    atomic_max_f(&r.aabb_max[d], maxs[d][0]);
                }
                atomic_max_f(&r.max_log_scale, max_scale[0]);
                atomic_max_f(&r.max_opacity, max_opacity[0]);
                atomic_max_f(&r.max_step_ratio_means, ratios[0][0]);
                atomic_max_f(&r.max_step_ratio_scale, ratios[1][0]);
                atomic_max_f(&r.max_step_ratio_opacity, ratios[2][0]);
            }
        }
        __global__ void finalize_reduce(OocBlockReductionResult* out, size_t n) {
            const size_t b = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
            if (b < n && out[b].live_count == 0)
                out[b].max_log_scale = out[b].max_opacity = 0.f;
        }
        struct CudaBufferSet {
            cudaStream_t stream;
            std::vector<void*> pointers;
            ~CudaBufferSet() {
                for (void* pointer : pointers)
                    cudaFreeAsync(pointer, stream);
            }
        };
        template <class T>
        T* upload(std::span<const T> src, CudaBufferSet& buffers) {
            if (src.empty())
                return nullptr;
            T* ptr = nullptr;
            auto status = cudaMallocAsync(reinterpret_cast<void**>(&ptr), src.size_bytes(), buffers.stream);
            if (status != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(status));
            buffers.pointers.push_back(ptr);
            status = cudaMemcpyAsync(ptr, src.data(), src.size_bytes(), cudaMemcpyHostToDevice, buffers.stream);
            if (status != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(status));
            return ptr;
        }
    } // namespace
    void launch_ooc_lazy_catchup(const LazyCatchupParams& p, std::span<const LrHistoryEntry> lr_history,
                                 std::span<const DecayEpoch> decay_history, cudaStream_t stream) {
        if (!p.num_rows || p.last_step == p.current_step)
            return;
        if (p.last_step < 0 || p.current_step < p.last_step ||
            lr_history.size() != static_cast<size_t>(p.current_step - p.last_step))
            throw std::invalid_argument("OoC catch-up requires one LR entry per step in [last_step,current_step)");
        for (size_t i = 0; i < lr_history.size(); ++i)
            if (lr_history[i].step != p.last_step + static_cast<int64_t>(i))
                throw std::invalid_argument("OoC LR history is not contiguous and chronological");
        for (size_t i = 1; i < decay_history.size(); ++i)
            if (decay_history[i - 1].iter > decay_history[i].iter)
                throw std::invalid_argument("OoC decay history is not chronological");
        CudaBufferSet buffers{stream};
        buffers.pointers.reserve(2);
        auto* lr = upload(lr_history, buffers);
        auto* decay = upload(decay_history, buffers);
        catchup_kernel<<<static_cast<unsigned>((p.num_rows + 255) / 256), 256, 0, stream>>>(p, lr, lr_history.size(), decay, decay_history.size());
        const auto status = cudaPeekAtLastError();
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
    }
    void launch_ooc_block_reduce(const OocBlockReductionParams& p, OocBlockReductionResult* out, float eps, cudaStream_t stream) {
        if (!p.num_blocks || !p.block_capacity || p.block_capacity % kCodecSubBlockSize)
            return;
        if (!out || !p.means || !p.scaling || !p.opacity_raw)
            throw std::invalid_argument("OoC reduction requires output, means, scaling, and raw opacity buffers");
        init_reduce<<<static_cast<unsigned>((p.num_blocks + 255) / 256), 256, 0, stream>>>(out, p.num_blocks);
        OocBlockReductionParams bounded = p;
        if (!bounded.total_gpu_rows)
            bounded.total_gpu_rows = p.num_blocks * p.block_capacity;
        const size_t total = p.num_blocks * p.block_capacity;
        reduce_blocks<<<static_cast<unsigned>((total + 255) / 256), 256, 0, stream>>>(bounded, out, eps);
        finalize_reduce<<<static_cast<unsigned>((p.num_blocks + 255) / 256), 256, 0, stream>>>(out, p.num_blocks);
        const auto status = cudaPeekAtLastError();
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
    }
} // namespace lfs::training::ooc
