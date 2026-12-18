// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "windowed_camera_sampler.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <unordered_set>
namespace lfs::training::ooc {
    namespace {
        uint64_t spread(uint32_t x) {
            uint64_t v = x & 0x1fffff;
            v = (v | (v << 32)) & 0x1f00000000ffffULL;
            v = (v | (v << 16)) & 0x1f0000ff0000ffULL;
            v = (v | (v << 8)) & 0x100f00f00f00f00fULL;
            v = (v | (v << 4)) & 0x10c30c30c30c30c3ULL;
            v = (v | (v << 2)) & 0x1249249249249249ULL;
            return v;
        }
        uint32_t quant(float x) { return static_cast<uint32_t>(std::clamp((x + 1e6f) * 2.f, 0.f, 2097151.f)); }
    } // namespace
    WindowedCameraSampler::WindowedCameraSampler(std::vector<CameraPose> c, float e, size_t b, VisibleBlocks visible_blocks, uint64_t s, size_t max_window_cameras) : cameras_(std::move(c)), extent_(e), budget_(b), max_window_cameras_(std::max<size_t>(1, max_window_cameras)), visible_blocks_(std::move(visible_blocks)), seed_(s) { build(); }
    void WindowedCameraSampler::build() {
        order_.resize(cameras_.size());
        std::iota(order_.begin(), order_.end(), 0);
        std::mt19937_64 rng(seed_ + epoch_);
        std::vector<uint64_t> keys(cameras_.size());
        for (size_t i = 0; i < cameras_.size(); ++i) {
            auto& p = cameras_[i];
            float x = p.pos[0] + .25f * extent_ * p.forward[0], y = p.pos[1] + .25f * extent_ * p.forward[1], z = p.pos[2] + .25f * extent_ * p.forward[2];
            keys[i] = spread(quant(x)) | (spread(quant(y)) << 1) | (spread(quant(z)) << 2);
            keys[i] ^= (rng() & 0xffu);
        }
        std::stable_sort(order_.begin(), order_.end(), [&](size_t a, size_t b) { return keys[a] < keys[b]; });
        const size_t target = budget_ > 0 ? std::max<size_t>(1, static_cast<size_t>(.85 * budget_)) : 0;
        std::vector<std::vector<uint32_t>> visible(cameras_.size());
        for (size_t i = 0; i < cameras_.size(); ++i) {
            visible[i] = visible_blocks_ ? visible_blocks_(i) : std::vector<uint32_t>{static_cast<uint32_t>(i)};
            auto& ids = visible[i];
            std::sort(ids.begin(), ids.end());
            ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        }
        offsets_ = {0};
        std::unordered_set<uint32_t> window_blocks;
        size_t nwin = 0;
        for (size_t position = 0; position < order_.size(); ++position) {
            const auto& camera_blocks = visible[order_[position]];
            size_t additional = 0;
            for (auto id : camera_blocks)
                additional += !window_blocks.contains(id);
            if (nwin && (nwin >= max_window_cameras_ ||
                         (budget_ > 0 && window_blocks.size() + additional > target))) {
                offsets_.push_back(position);
                window_blocks.clear();
                nwin = 0;
            }
            window_blocks.insert(camera_blocks.begin(), camera_blocks.end());
            ++nwin;
        }
        if (offsets_.back() != order_.size())
            offsets_.push_back(order_.size());
        cursor_ = 0;
    }
    std::optional<std::vector<size_t>> WindowedCameraSampler::next(size_t n) {
        if (order_.empty())
            return std::nullopt;
        if (cursor_ >= order_.size()) {
            ++epoch_;
            build();
        }
        const auto boundary = std::upper_bound(offsets_.begin(), offsets_.end(), cursor_);
        const size_t window_end = boundary == offsets_.end() ? order_.size() : *boundary;
        size_t end = std::min({cursor_ + n, window_end, order_.size()});
        std::vector<size_t> r(order_.begin() + cursor_, order_.begin() + end);
        cursor_ = end;
        return r;
    }
    void WindowedCameraSampler::reset(std::optional<size_t> s) {
        if (s)
            seed_ = *s;
        cursor_ = 0;
        ++epoch_;
        build();
    }
    void WindowedCameraSampler::skip(size_t n) {
        if (order_.empty())
            return;
        while (n) {
            if (cursor_ >= order_.size()) {
                ++epoch_;
                build();
            }
            size_t step = std::min(n, order_.size() - cursor_);
            cursor_ += step;
            n -= step;
        }
    }
    const std::vector<size_t>& WindowedCameraSampler::current_window_cameras() const {
        static thread_local std::vector<size_t> result;
        result.clear();
        if (order_.empty())
            return result;
        size_t p = std::min(cursor_ ? cursor_ - 1 : 0, order_.size() - 1);
        auto it = std::upper_bound(offsets_.begin(), offsets_.end(), p);
        size_t wi = it == offsets_.begin() ? 0 : static_cast<size_t>(it - offsets_.begin() - 1);
        result.assign(order_.begin() + offsets_[wi], order_.begin() + offsets_[wi + 1]);
        return result;
    }
    size_t WindowedCameraSampler::window_id_for_step(size_t s) const {
        if (order_.empty())
            return 0;
        size_t p = s % order_.size();
        auto it = std::upper_bound(offsets_.begin(), offsets_.end(), p);
        return it == offsets_.begin() ? 0 : static_cast<size_t>(it - offsets_.begin() - 1);
    }
} // namespace lfs::training::ooc