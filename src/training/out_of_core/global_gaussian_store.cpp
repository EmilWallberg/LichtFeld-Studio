// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "global_gaussian_store.hpp"
#include "lfs/training/sh_value_codec.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
namespace lfs::training::ooc {
    void GlobalGaussianStore::initialize_from_host_soa(const HostGaussianSoA& h, int degree, size_t cap, ShNCodecMode shn, MomentCodecMode mc, bool morton_sort, std::vector<size_t>* out_permutation) {
        initialize_from_host_soa(h, degree, cap, shn, std::array<MomentCodecMode, 6>{mc, mc, mc, mc, mc, mc}, morton_sort, out_permutation);
    }
    void GlobalGaussianStore::initialize_from_host_soa(const HostGaussianSoA& h, int degree, size_t cap, ShNCodecMode shn, std::array<MomentCodecMode, 6> mc_modes, bool morton_sort, std::vector<size_t>* out_permutation) {
        if (!cap || cap % kCodecSubBlockSize)
            throw std::invalid_argument("block capacity must be a positive multiple of 256");
        const size_t n = h.opacity.size();
        if (h.means.size() != n * 3 || h.sh0.size() != n * 3 || h.scaling.size() != n * 3 || h.rotation.size() != n * 4)
            throw std::invalid_argument("host SoA payload size mismatch");
        const size_t cells = static_cast<size_t>(3 * ((degree + 1) * (degree + 1) - 1));
        std::vector<size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        if (morton_sort && n) {
            float lo[3]{h.means[0], h.means[1], h.means[2]}, hi[3]{lo[0], lo[1], lo[2]};
            for (size_t i = 1; i < n; ++i)
                for (int d = 0; d < 3; ++d) {
                    lo[d] = std::min(lo[d], h.means[i * 3 + d]);
                    hi[d] = std::max(hi[d], h.means[i * 3 + d]);
                }
            auto spread = [](uint32_t x) {
                uint64_t v = x & 0x3ffu;
                v = (v | (v << 16)) & 0x30000ffu;
                v = (v | (v << 8)) & 0x300f00fu;
                v = (v | (v << 4)) & 0x30c30c3u;
                v = (v | (v << 2)) & 0x9249249u;
                return v;
            };
            auto code = [&](size_t i) {
                uint32_t q[3]{};
                for (int d = 0; d < 3; ++d)
                    if (hi[d] > lo[d])
                        q[d] = static_cast<uint32_t>(std::clamp((h.means[i * 3 + d] - lo[d]) / (hi[d] - lo[d]) * 1023.0f, 0.0f, 1023.0f));
                return spread(q[0]) | (spread(q[1]) << 1) | (spread(q[2]) << 2);
            };
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return code(a) < code(b); });
        }
        if (out_permutation)
            *out_permutation = order;
        if (h.shN.size() != n * cells)
            throw std::invalid_argument("host SHN payload size mismatch");
        blocks.clear();
        id_to_slot_.clear();
        next_gaussian_id_ = 0;
        sh_degree = degree;
        block_capacity = cap;
        shn_mode = shn;
        moment_mode = mc_modes[0];
        moment_modes = mc_modes;
        for (size_t base = 0; base < n; base += cap) {
            auto& b = blocks.emplace_back(static_cast<BlockId>(blocks.size()), cap, degree, shn, moment_modes);
            for (size_t j = base; j < std::min(n, base + cap); ++j) {
                const size_t src = order[j];
                size_t s = b.allocate_slot(next_gaussian_id_);
                id_to_slot_.emplace(next_gaussian_id_++, SlotLocation{b.id, static_cast<uint32_t>(s)});
                std::copy_n(h.means.data() + src * 3, 3, b.means.data() + s * 3);
                std::copy_n(h.sh0.data() + src * 3, 3, b.sh0.data() + s * 3);
                std::copy_n(h.scaling.data() + src * 3, 3, b.scaling.data() + s * 3);
                std::copy_n(h.rotation.data() + src * 4, 4, b.rotation.data() + s * 4);
                b.opacity[s] = h.opacity[src];
                if (shn == ShNCodecMode::Fp32) {
                    std::copy_n(h.shN.data() + src * cells, cells, b.shN.data() + s * cells);
                }
            }
            if (shn == ShNCodecMode::Q16 && cells) {
                for (size_t block = 0; block < cap / kCodecSubBlockSize; ++block) {
                    const size_t first = block * kCodecSubBlockSize;
                    std::vector<float> values;
                    values.reserve(kCodecSubBlockSize * cells);
                    for (size_t row = first; row < first + kCodecSubBlockSize; ++row)
                        if (!b.free_mask[row])
                            values.insert(values.end(), h.shN.begin() + order[base + row] * cells,
                                          h.shN.begin() + (order[base + row] + 1) * cells);
                    float bounds[2];
                    lfs::training::sh_value::Codec16::reduce_bounds(values.data(), values.size(), bounds);
                    b.shN_bounds[block * 2] = bounds[0];
                    b.shN_bounds[block * 2 + 1] = bounds[1];
                    for (size_t row = first; row < first + kCodecSubBlockSize; ++row) {
                        if (b.free_mask[row])
                            continue;
                        for (size_t c = 0; c < cells; ++c) {
                            const size_t dst = ((row / 32) * cells + c) * 32 + row % 32;
                            b.shN_q16[dst] = lfs::training::sh_value::Codec16::encode(
                                h.shN[order[base + row] * cells + c], bounds[0], bounds[1]);
                        }
                    }
                }
            }
            b.recompute_exact_bounds();
        }
    }
    std::vector<GaussianId> GlobalGaussianStore::allocate_new_slots(size_t count, BlockId preferred) {
        std::vector<GaussianId> out;
        out.reserve(count);
        for (size_t n = 0; n < count; ++n) {
            StorageBlock* b = nullptr;
            if (preferred < blocks.size() && std::find(blocks[preferred].free_mask.begin(), blocks[preferred].free_mask.end(), uint8_t{1}) != blocks[preferred].free_mask.end())
                b = &blocks[preferred];
            if (!b)
                for (auto& x : blocks)
                    if (std::find(x.free_mask.begin(), x.free_mask.end(), uint8_t{1}) != x.free_mask.end()) {
                        b = &x;
                        break;
                    }
            if (!b) {
                if (blocks.size() >= kInvalidBlockId)
                    throw std::overflow_error("BlockId space exhausted");
                b = &blocks.emplace_back(static_cast<BlockId>(blocks.size()), block_capacity, sh_degree, shn_mode, moment_modes);
            }
            GaussianId id = next_gaussian_id_++;
            size_t slot = b->allocate_slot(id);
            id_to_slot_.emplace(id, SlotLocation{b->id, static_cast<uint32_t>(slot)});
            out.push_back(id);
        }
        return out;
    }
    bool GlobalGaussianStore::soft_delete(GaussianId id) {
        auto it = id_to_slot_.find(id);
        if (it == id_to_slot_.end())
            return false;
        blocks[it->second.block_id].mark_free(it->second.slot);
        id_to_slot_.erase(it);
        return true;
    }
    bool GlobalGaussianStore::mark_slot_free(BlockId id, uint32_t slot) {
        if (id >= blocks.size() || slot >= blocks[id].capacity || blocks[id].free_mask[slot])
            return false;
        id_to_slot_.erase(blocks[id].ids[slot]);
        blocks[id].mark_free(slot);
        return true;
    }
    GlobalBounds GlobalGaussianStore::recompute_global_bounds() const {
        GlobalBounds r;
        std::vector<float> sizes;
        for (const auto& b : blocks)
            if (b.live_count) {
                if (r.aabb.empty())
                    r.aabb = b.aabb;
                else
                    for (int d = 0; d < 3; ++d) {
                        r.aabb.min[d] = std::min(r.aabb.min[d], b.aabb.min[d]);
                        r.aabb.max[d] = std::max(r.aabb.max[d], b.aabb.max[d]);
                    }
                for (size_t i = 0; i < b.capacity; ++i)
                    if (!b.free_mask[i])
                        sizes.push_back((b.scaling[i * 3] + b.scaling[i * 3 + 1] + b.scaling[i * 3 + 2]) / 3);
            }
        if (!sizes.empty()) {
            auto m = sizes.begin() + sizes.size() / 2;
            std::nth_element(sizes.begin(), m, sizes.end());
            r.median_size = std::exp(*m);
        }
        return r;
    }
    std::expected<void, std::string> GlobalGaussianStore::validate_all_invariants() const {
        size_t count = 0;
        for (size_t i = 0; i < blocks.size(); ++i) {
            std::string e;
            if (blocks[i].id != i)
                return std::unexpected("block ID/index mismatch");
            if (!blocks[i].validate_invariants(&e))
                return std::unexpected("block " + std::to_string(i) + ": " + e);
            for (size_t s = 0; s < blocks[i].capacity; ++s)
                if (!blocks[i].free_mask[s]) {
                    ++count;
                    auto it = id_to_slot_.find(blocks[i].ids[s]);
                    if (it == id_to_slot_.end() || it->second.block_id != i || it->second.slot != s)
                        return std::unexpected("ID map mismatch");
                }
        }
        if (count != id_to_slot_.size())
            return std::unexpected("ID map size mismatch");
        return {};
    }
} // namespace lfs::training::ooc
