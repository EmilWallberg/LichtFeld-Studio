// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "training/out_of_core/ooc_lazy_catchup.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <vector>
using namespace lfs::training::ooc;
#define CHECK_TRUE(expr)                                                                    \
    do {                                                                                    \
        if (!(expr)) {                                                                      \
            std::fprintf(stderr, "check failed at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            std::abort();                                                                   \
        }                                                                                   \
    } while (false)
#define CHECK_CUDA(call)                                                                                         \
    do {                                                                                                         \
        const cudaError_t status = (call);                                                                       \
        if (status != cudaSuccess) {                                                                             \
            std::fprintf(stderr, "CUDA failure at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(status)); \
            std::abort();                                                                                        \
        }                                                                                                        \
    } while (false)
namespace {
    template <class T>
    T* device_copy(const std::vector<T>& values) {
        T* p = nullptr;
        CHECK_CUDA(cudaMalloc(&p, values.size() * sizeof(T)));
        CHECK_CUDA(cudaMemcpy(p, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
    float logit(float x) {
        x = std::clamp(x, 1e-12f, std::nextafter(1.f, 0.f));
        return std::log(x / (1.f - x));
    }
    float row_reach(float peak, float raw) {
        const float op = std::max(sigmoid(raw), 1e-6f);
        return peak >= op ? 1.f : std::clamp(peak / op, 0.f, 1.f);
    }
    void check_close(const std::vector<float>& actual, const std::vector<float>& expected) {
        CHECK_TRUE(actual.size() == expected.size());
        for (size_t i = 0; i < actual.size(); ++i)
            if (std::abs(actual[i] - expected[i]) > 1e-6f) {
                std::fprintf(stderr, "mismatch %zu: %.9g != %.9g (diff %.9g)\n", i, actual[i], expected[i], std::abs(actual[i] - expected[i]));
                std::abort();
            }
    }
    void reference_decay(size_t row, const DecayEpoch& e, std::array<std::vector<float>, 6>& params, float peak, float lifetime_renders) {
        float* op = &params[5][row];
        float* scale = &params[3][row * 3];
        float reach = 1.f;
        if (lifetime_renders >= 30.f) {
            const float candidate = row_reach(peak * .8f, *op);
            const float largest = std::max(scale[0], std::max(scale[1], scale[2]));
            if (sigmoid(*op) >= .35f && candidate < .5f && largest >= e.covered_log_size_floor)
                reach = candidate;
        }
        const float shrink = (1.f - e.train_t) * reach, delta = e.opacity_decay * shrink;
        // Nonresident rendered_count is zero; lifetime renders is only used for covered-factor grace.
        if (!e.opacity_decay_rendered_only && (delta != 0.f || std::isinf(*op))) {
            const float opac = sigmoid(*op);
            const float eff = e.opaque_preserving_decay ? delta * std::pow(std::max(1.f - opac, 0.f), 2.f) : delta;
            if (eff != 0.f || std::isinf(*op))
                *op = logit(opac - eff);
        }
        if (reach > 0.f && !e.scale_decay_rendered_only) {
            const float factor = 1.f - e.scale_decay * shrink;
            for (int d = 0; d < 3; ++d)
                scale[d] = std::log(std::max(std::exp(scale[d]) * factor, 1e-12f));
        }
    }
    void reference(size_t row, const size_t* widths, std::array<std::vector<float>, 6>& params,
                   std::array<std::vector<float>, 6>& m, std::array<std::vector<float>, 6>& v,
                   float& peak, float lifetime_renders, uint8_t is_free, uint8_t frozen,
                   const std::vector<LrHistoryEntry>& lrs, const std::vector<DecayEpoch>& epochs,
                   const int64_t* initial_counts, int64_t last, int64_t current, float half_life) {
        if (is_free || frozen)
            return;
        int64_t counts[6];
        for (int g = 0; g < 6; ++g)
            counts[g] = initial_counts[g];
        size_t ei = 0;
        while (ei < epochs.size() && epochs[ei].iter < last)
            ++ei;
        int64_t peak_cursor = last;
        for (int64_t tick = last; tick < current; ++tick) {
            while (ei < epochs.size() && epochs[ei].iter == tick) {
                const int64_t k = tick - peak_cursor;
                if (k > 0)
                    peak *= std::pow(.5f, float(k) / half_life);
                peak_cursor = tick;
                reference_decay(row, epochs[ei++], params, peak, lifetime_renders);
            }
            const auto& e = lrs[static_cast<size_t>(tick - last)];
            const float rates[6] = {e.lr_means, e.lr_sh0, e.lr_shN, e.lr_scaling, e.lr_rotation, e.lr_opacity};
            for (int g = 0; g < 6; ++g)
                if (rates[g] > 0.f) {
                    const int64_t count = ++counts[g];
                    for (size_t d = 0; d < widths[g]; ++d) {
                        const size_t j = row * widths[g] + d;
                        m[g][j] *= e.beta1;
                        v[g][j] *= e.beta2;
                        params[g][j] -= rates[g] * (m[g][j] / (1.f - std::pow(e.beta1, float(count)))) /
                                        (std::sqrt(v[g][j] / (1.f - std::pow(e.beta2, float(count)))) + e.eps);
                    }
                }
        }
        while (ei < epochs.size() && epochs[ei].iter < current) {
            const int64_t k = epochs[ei].iter - peak_cursor;
            if (k > 0)
                peak *= std::pow(.5f, float(k) / half_life);
            peak_cursor = epochs[ei].iter;
            reference_decay(row, epochs[ei++], params, peak, lifetime_renders);
        }
        if (current > peak_cursor)
            peak *= std::pow(.5f, float(current - peak_cursor) / half_life);
    }
    void catchup_test() {
        constexpr size_t n = 6;
        const size_t widths[6] = {3, 3, 2, 3, 4, 1};
        LazyCatchupParams p;
        p.num_rows = n;
        p.last_step = 0;
        p.current_step = 200;
        p.peak_rows_on = true;
        p.peak_half_life_steps = 37.f;
        p.blend_peak_scale = .8f;
        for (int g = 0; g < 6; ++g)
            p.param_step_count[g] = g * 3 + 1;
        std::array<std::vector<float>, 6> initial, m0, v0, expected;
        std::array<float*, 6> dp{}, dm{}, dv{};
        for (int g = 0; g < 6; ++g) {
            initial[g].resize(n * widths[g]);
            m0[g].resize(initial[g].size());
            v0[g].resize(initial[g].size());
            for (size_t j = 0; j < initial[g].size(); ++j) {
                initial[g][j] = g == 5 ? .8f : (g == 3 ? -.3f : .1f) + .001f * float(j);
                m0[g][j] = .03f + .0001f * float(j);
                v0[g][j] = .2f + .0002f * float(j);
            }
            dp[g] = device_copy(initial[g]);
            dm[g] = device_copy(m0[g]);
            dv[g] = device_copy(v0[g]);
            p.params[g] = dp[g];
            p.exp_avg[g] = dm[g];
            p.exp_avg_sq[g] = dv[g];
            p.elements_per_row[g] = widths[g];
        }
        std::vector<uint8_t> free{0, 0, 1, 0, 0, 0}, frozen{0, 1, 0, 0, 0, 0};
        p.free_mask = device_copy(free);
        p.frozen_mask = device_copy(frozen);
        std::vector<float> peak0{.1f, .2f, .3f, .4f, .5f, .6f}, renders{0.f, 0.f, 0.f, 35.f, 0.f, 100.f};
        p.blend_peak = device_copy(peak0);
        p.renders = device_copy(renders);
        std::vector<LrHistoryEntry> lr(200);
        for (int t = 0; t < 200; ++t) {
            lr[t].step = t;
            lr[t].lr_means = .001f;
            lr[t].lr_sh0 = .0002f;
            lr[t].lr_shN = t < 80 ? 0.f : .0003f;
            lr[t].lr_scaling = .0004f;
            lr[t].lr_rotation = .0001f;
            lr[t].lr_opacity = .0002f;
            lr[t].beta1 = .9f;
            lr[t].beta2 = .99f;
            lr[t].eps = 1e-8f;
        }
        std::vector<DecayEpoch> epochs{{60, .8f, .07f, .03f, -2.f, true, true, true}, {140, .7f, .04f, .02f, -2.f, true, false, false}};
        expected = initial;
        auto em = m0, ev = v0;
        auto peak_expected = peak0;
        int64_t counts[6];
        for (int g = 0; g < 6; ++g)
            counts[g] = p.param_step_count[g];
        for (size_t row = 0; row < n; ++row)
            reference(row, widths, expected, em, ev, peak_expected[row], renders[row], free[row], frozen[row], lr, epochs, counts, 0, 200, p.peak_half_life_steps);
        launch_ooc_lazy_catchup(p, lr, epochs);
        CHECK_CUDA(cudaDeviceSynchronize());
        for (int g = 0; g < 6; ++g) {
            std::vector<float> got(initial[g].size());
            CHECK_CUDA(cudaMemcpy(got.data(), dp[g], got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            check_close(got, expected[g]);
            CHECK_CUDA(cudaMemcpy(got.data(), dm[g], got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            check_close(got, em[g]);
            CHECK_CUDA(cudaMemcpy(got.data(), dv[g], got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            check_close(got, ev[g]);
            CHECK_CUDA(cudaFree(dp[g]));
            CHECK_CUDA(cudaFree(dm[g]));
            CHECK_CUDA(cudaFree(dv[g]));
        }
        std::vector<float> got_peak(n);
        CHECK_CUDA(cudaMemcpy(got_peak.data(), p.blend_peak, n * sizeof(float), cudaMemcpyDeviceToHost));
        check_close(got_peak, peak_expected);
        CHECK_CUDA(cudaFree(const_cast<uint8_t*>(p.free_mask)));
        CHECK_CUDA(cudaFree(const_cast<uint8_t*>(p.frozen_mask)));
        CHECK_CUDA(cudaFree(p.blend_peak));
        CHECK_CUDA(cudaFree(const_cast<float*>(p.renders)));
    }
    void old_epoch_test() {
        constexpr size_t n = 1;
        const size_t widths[6] = {3, 3, 2, 3, 4, 1};
        LazyCatchupParams p;
        p.num_rows = n;
        p.last_step = 100;
        p.current_step = 150;
        p.peak_rows_on = true;
        p.peak_half_life_steps = 20.f;
        p.blend_peak_scale = 1.f;
        std::array<std::vector<float>, 6> initial, m0, v0, expected;
        std::array<float*, 6> dp{}, dm{}, dv{};
        for (int g = 0; g < 6; ++g) {
            initial[g].assign(widths[g], g == 5 ? .7f : (g == 3 ? -.2f : .1f));
            m0[g].assign(widths[g], .1f);
            v0[g].assign(widths[g], .2f);
            dp[g] = device_copy(initial[g]);
            dm[g] = device_copy(m0[g]);
            dv[g] = device_copy(v0[g]);
            p.params[g] = dp[g];
            p.exp_avg[g] = dm[g];
            p.exp_avg_sq[g] = dv[g];
            p.elements_per_row[g] = widths[g];
        }
        std::vector<float> peak0{.01f};
        p.blend_peak = device_copy(peak0);
        std::vector<float> renders{0.f};
        p.renders = device_copy(renders);
        std::vector<LrHistoryEntry> lr(50);
        for (int i = 0; i < 50; ++i) {
            lr[i].step = 100 + i;
            lr[i].lr_means = lr[i].lr_sh0 = lr[i].lr_shN = lr[i].lr_scaling = lr[i].lr_rotation = lr[i].lr_opacity = 0.f;
        }
        std::vector<DecayEpoch> epochs{{60, .5f, .9f, .8f, -2.f, false, false, false},
                                       {100, .5f, .2f, .1f, -2.f, false, false, false},
                                       {140, .5f, .1f, .2f, -2.f, false, false, false},
                                       {150, .5f, .8f, .9f, -2.f, false, false, false}};
        expected = initial;
        auto em = m0, ev = v0;
        float expected_peak = peak0[0];
        reference(0, widths, expected, em, ev, expected_peak, 0.f, 0, 0, lr, epochs, p.param_step_count, 100, 150, p.peak_half_life_steps);
        launch_ooc_lazy_catchup(p, lr, epochs);
        CHECK_CUDA(cudaDeviceSynchronize());
        for (int g = 0; g < 6; ++g) {
            std::vector<float> got(widths[g]);
            CHECK_CUDA(cudaMemcpy(got.data(), dp[g], got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            check_close(got, expected[g]);
            CHECK_CUDA(cudaFree(dp[g]));
            CHECK_CUDA(cudaFree(dm[g]));
            CHECK_CUDA(cudaFree(dv[g]));
        }
        std::vector<float> got_peak(1);
        CHECK_CUDA(cudaMemcpy(got_peak.data(), p.blend_peak, sizeof(float), cudaMemcpyDeviceToHost));
        check_close(got_peak, {expected_peak});
        CHECK_CUDA(cudaFree(p.blend_peak));
        CHECK_CUDA(cudaFree(const_cast<float*>(p.renders)));
    }
    void reduce_test() {
        constexpr size_t blocks = 3, cap = 4096, total = blocks * cap;
        std::vector<float> means(total * 3), scaling(total * 3), opacity(total), m0(total * 3, .1f), v0(total * 3, .25f), m1(total * 3, .2f), v1(total * 3, .36f), m2(total, .3f), v2(total, .49f);
        std::vector<uint8_t> free(total);
        for (size_t i = 0; i < total; ++i) {
            free[i] = (i >= 2 * cap) || (i % 7 == 0);
            opacity[i] = float(int(i % 17) - 8) * .1f;
            for (int d = 0; d < 3; ++d) {
                means[3 * i + d] = float(int(i % 101) - 50) + d * .25f;
                scaling[3 * i + d] = float(i % 23) * .01f - d * .02f;
            }
        }
        OocBlockReductionParams p;
        p.num_blocks = blocks;
        p.block_capacity = cap;
        p.means = device_copy(means);
        p.scaling = device_copy(scaling);
        p.opacity_raw = device_copy(opacity);
        p.free_mask = device_copy(free);
        for (int g = 0; g < 3; ++g) {
            const auto& m = g == 0 ? m0 : (g == 1 ? m1 : m2);
            const auto& v = g == 0 ? v0 : (g == 1 ? v1 : v2);
            p.exp_avg[g] = device_copy(m);
            p.exp_avg_sq[g] = device_copy(v);
        }
        OocBlockReductionResult* out = nullptr;
        CHECK_CUDA(cudaMalloc(&out, blocks * sizeof(*out)));
        launch_ooc_block_reduce(p, out, 1e-8f);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<OocBlockReductionResult> got(blocks);
        CHECK_CUDA(cudaMemcpy(got.data(), out, blocks * sizeof(*out), cudaMemcpyDeviceToHost));
        for (size_t b = 0; b < blocks; ++b) {
            OocBlockReductionResult r{};
            for (int d = 0; d < 3; ++d) {
                r.aabb_min[d] = INFINITY;
                r.aabb_max[d] = -INFINITY;
            }
            for (size_t i = b * cap; i < (b + 1) * cap; ++i)
                if (!free[i]) {
                    ++r.live_count;
                    for (int d = 0; d < 3; ++d) {
                        r.aabb_min[d] = std::min(r.aabb_min[d], means[3 * i + d]);
                        r.aabb_max[d] = std::max(r.aabb_max[d], means[3 * i + d]);
                        r.max_log_scale = std::max(r.max_log_scale, scaling[3 * i + d]);
                    }
                    r.max_opacity = std::max(r.max_opacity, sigmoid(opacity[i]));
                    r.max_step_ratio_means = std::max(r.max_step_ratio_means, .1f / (.5f + 1e-8f));
                    r.max_step_ratio_scale = std::max(r.max_step_ratio_scale, .2f / (.6f + 1e-8f));
                    r.max_step_ratio_opacity = std::max(r.max_step_ratio_opacity, .3f / (.7f + 1e-8f));
                }
            if (!r.live_count)
                r.max_log_scale = r.max_opacity = 0.f;
            CHECK_TRUE(got[b].live_count == r.live_count);
            for (int d = 0; d < 3; ++d) {
                CHECK_TRUE(got[b].aabb_min[d] == r.aabb_min[d]);
                CHECK_TRUE(got[b].aabb_max[d] == r.aabb_max[d]);
            }
            CHECK_TRUE(std::abs(got[b].max_log_scale - r.max_log_scale) < 1e-6f);
            CHECK_TRUE(std::abs(got[b].max_opacity - r.max_opacity) < 1e-6f);
            CHECK_TRUE(std::abs(got[b].max_step_ratio_means - r.max_step_ratio_means) < 1e-6f);
            CHECK_TRUE(std::abs(got[b].max_step_ratio_scale - r.max_step_ratio_scale) < 1e-6f);
            CHECK_TRUE(std::abs(got[b].max_step_ratio_opacity - r.max_step_ratio_opacity) < 1e-6f);
        }
        CHECK_CUDA(cudaFree(out));
        CHECK_CUDA(cudaFree(const_cast<float*>(p.means)));
        CHECK_CUDA(cudaFree(const_cast<float*>(p.scaling)));
        CHECK_CUDA(cudaFree(const_cast<float*>(p.opacity_raw)));
        CHECK_CUDA(cudaFree(const_cast<uint8_t*>(p.free_mask)));
        for (int g = 0; g < 3; ++g) {
            CHECK_CUDA(cudaFree(const_cast<float*>(p.exp_avg[g])));
            CHECK_CUDA(cudaFree(const_cast<float*>(p.exp_avg_sq[g])));
        }
    }
} // namespace
int main() {
    catchup_test();
    old_epoch_test();
    reduce_test();
}
