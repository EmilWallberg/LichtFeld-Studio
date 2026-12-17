// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "working_set_selector.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>
namespace lfs::training::ooc {
    namespace {
        bool visible(const BlockVisibilityEntry& b, const CameraFrustumParams& c, float& zlo) {
            if (!b.live_count || b.max_opacity_ub < 1.f / 255.f)
                return false;
            float lo[3], hi[3];
            for (int i = 0; i < 3; ++i) {
                lo[i] = b.aabb_min[i] - b.drift_bound;
                hi[i] = b.aabb_max[i] + b.drift_bound;
            }
            float mn[3]{}, mx[3]{};
            for (int r = 0; r < 3; ++r) {
                float lower = 0.f, upper = 0.f;
                double magnitude = std::abs(c.w2c[r * 4 + 3]);
                for (int j = 0; j < 3; ++j) {
                    const float a = c.w2c[r * 4 + j] * lo[j];
                    const float d = c.w2c[r * 4 + j] * hi[j];
                    lower += std::min(a, d);
                    upper += std::max(a, d);
                    magnitude += std::abs(c.w2c[r * 4 + j]) * std::max(std::abs(lo[j]), std::abs(hi[j]));
                }
                const float translation = c.w2c[r * 4 + 3];
                const float error = static_cast<float>(4.0 * std::numeric_limits<float>::epsilon() * magnitude);
                mn[r] = lower + translation - error;
                mx[r] = upper + translation + error;
            }
            if (mx[2] < c.near_plane || mn[2] > c.far_plane)
                return false;
            zlo = std::max(mn[2], c.near_plane);
            float zhi = std::min(mx[2], c.far_plane);
            float R = 3.34f * std::exp(std::min(b.max_log_scale_ub, 20.f));
            float w = c.width, h = c.height, fx = c.fx, fy = c.fy, cx = c.cx - c.tile_x_offset, cy = c.cy - c.tile_y_offset;
            float cl = (-.15f * w - cx) / fx, cr = (1.15f * w - cx) / fx, ct = (-.15f * h - cy) / fy, cb = (1.15f * h - cy) / fy;
            float rx = R * std::sqrt(1 + std::max(std::abs(cl), std::abs(cr)) * std::max(std::abs(cl), std::abs(cr))), ry = R * std::sqrt(1 + std::max(std::abs(ct), std::abs(cb)) * std::max(std::abs(ct), std::abs(cb)));
            float ks = (c.mip_filter ? .1f : .3f) * c.dilation_scale, pad = 3.34f * std::sqrt(ks) + 1;
            float wt = ((c.width + 15) / 16) * 16, ht = ((c.height + 15) / 16) * 16;
            float u0 = (-cx - pad) / fx, u1 = (wt - cx + pad) / fx, v0 = (-cy - pad) / fy, v1 = (ht - cy + pad) / fy;
            return mx[0] + rx >= u0 * (u0 >= 0 ? zlo : zhi) && mn[0] - rx <= u1 * (u1 >= 0 ? zhi : zlo) && mx[1] + ry >= v0 * (v0 >= 0 ? zlo : zhi) && mn[1] - ry <= v1 * (v1 >= 0 ? zhi : zlo);
        }
        double projected_area(const BlockVisibilityEntry& b, const CameraFrustumParams& c, float z) {
            const double scale = 3.34 * std::exp(std::min(b.max_log_scale_ub, 20.f));
            const double w = c.width, h = c.height;
            const double cx = c.cx - c.tile_x_offset, cy = c.cy - c.tile_y_offset;
            const double tx = std::max(std::abs((-.15 * w - cx) / c.fx), std::abs((1.15 * w - cx) / c.fx));
            const double ty = std::max(std::abs((-.15 * h - cy) / c.fy), std::abs((1.15 * h - cy) / c.fy));
            const double pad = 3.34 * std::sqrt((c.mip_filter ? .1 : .3) * c.dilation_scale) + 1.;
            const double rx = scale * std::sqrt(1. + tx * tx) * c.fx / z + pad;
            const double ry = scale * std::sqrt(1. + ty * ty) * c.fy / z + pad;
            const double tiles_w = ((c.width + 15) / 16) * 16;
            const double tiles_h = ((c.height + 15) / 16) * 16;
            return std::clamp((2. * rx) * (2. * ry), 1., tiles_w * tiles_h);
        }
    } // namespace
    std::expected<WorkingSet, std::string> WorkingSetSelector::select(const BlockDirectory& d, const CameraFrustumParams& c, const SelectorOptions& o) { return select_for_window(d, std::span(&c, 1), o); }
    std::expected<WorkingSet, std::string> WorkingSetSelector::select_for_window(const BlockDirectory& d, std::span<const CameraFrustumParams> cams, const SelectorOptions& o) {
        for (auto& c : cams)
            if (!c.is_pinhole_compatible)
                return std::unexpected("Non-pinhole camera cannot be culled; prepare views with --undistort.");
        WorkingSet out;
        struct Ranked {
            const BlockVisibilityEntry* b;
            double score;
            std::vector<bool> cameras;
        };
        std::vector<Ranked> v;
        std::unordered_set<uint32_t> resident(o.prev_resident.begin(), o.prev_resident.end());
        for (const auto& b : d.entries()) {
            double best_score = 0;
            bool has_visible = false;
            std::vector<bool> covered(cams.size(), false);
            const double fill = b.capacity ? double(b.live_count) / b.capacity : 0;
            for (size_t i = 0; i < cams.size(); ++i) {
                float z = 0;
                if (!visible(b, cams[i], z))
                    continue;
                has_visible = true;
                covered[i] = true;
                const double score = projected_area(b, cams[i], z) * b.max_opacity_ub * fill /
                                     (1. + z / std::max(o.scene_scale, 1e-20f));
                best_score = std::max(best_score, score);
            }
            if (!has_visible)
                continue;
            if (resident.contains(b.block_id))
                best_score *= 1.1;
            v.push_back({&b, best_score, std::move(covered)});
        }
        out.telemetry.visible_blocks = v.size();
        for (auto& x : v)
            if (resident.contains(x.b->block_id))
                ++out.telemetry.resident_blocks;
        if (o.budget_blocks && v.size() > o.budget_blocks) {
            if (!o.allow_approx_drop)
                return std::unexpected("ResourceExhausted: visible blocks=" + std::to_string(v.size()) + ", budget_blocks=" + std::to_string(o.budget_blocks));
            std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.score != b.score ? a.score > b.score : a.b->block_id < b.b->block_id; });
            const size_t keep = std::max<size_t>(1, o.budget_blocks);
            std::vector<bool> selected(v.size(), false), camera_covered(cams.size(), false);
            size_t selected_count = 0;
            for (size_t camera = 0; camera < cams.size(); ++camera) {
                if (camera_covered[camera])
                    continue;
                auto best = std::find_if(v.begin(), v.end(), [&](const Ranked& r) { return r.cameras[camera]; });
                if (best == v.end())
                    continue;
                const size_t index = static_cast<size_t>(best - v.begin());
                if (selected[index]) {
                    for (size_t i = 0; i < cams.size(); ++i)
                        camera_covered[i] = camera_covered[i] || v[index].cameras[i];
                    continue;
                }
                if (selected_count == keep)
                    return std::unexpected("ResourceExhausted: budget_blocks cannot reserve a visible block for every camera in the window");
                selected[index] = true;
                ++selected_count;
                for (size_t i = 0; i < cams.size(); ++i)
                    camera_covered[i] = camera_covered[i] || v[index].cameras[i];
            }
            for (size_t i = 0; i < v.size() && selected_count < keep; ++i) {
                if (!selected[i]) {
                    selected[i] = true;
                    ++selected_count;
                }
            }
            std::vector<Ranked> retained;
            retained.reserve(keep);
            for (size_t i = 0; i < v.size(); ++i) {
                if (selected[i])
                    retained.push_back(std::move(v[i]));
                else {
                    ++out.telemetry.dropped_blocks;
                    out.telemetry.dropped_weight_ub += v[i].score;
                }
            }
            v = std::move(retained);
        }
        for (auto& x : v)
            out.visible.push_back(x.b->block_id);
        std::sort(out.visible.begin(), out.visible.end());
        for (auto id : out.visible)
            (resident.contains(id) ? out.keep : out.hydrate).push_back(id);
        for (auto id : o.prev_resident)
            if (!std::binary_search(out.visible.begin(), out.visible.end(), id))
                out.evict.push_back(id);
        out.telemetry.hydrated_blocks = out.hydrate.size();
        out.telemetry.evicted_blocks = out.evict.size();
        return out;
    }
} // namespace lfs::training::ooc