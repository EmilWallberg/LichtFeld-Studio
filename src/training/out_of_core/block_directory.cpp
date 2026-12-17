// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "block_directory.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>
namespace lfs::training::ooc {
    namespace {
        constexpr size_t kInvalidIndex = std::numeric_limits<size_t>::max();
    }
    BlockDirectory::BlockDirectory(std::vector<BlockVisibilityEntry> entries) : entries_(std::move(entries)) {
        uint32_t max_id = 0;
        for (const auto& e : entries_)
            max_id = std::max(max_id, e.block_id);
        if (!entries_.empty())
            index_by_id_.assign(static_cast<size_t>(max_id) + 1, kInvalidIndex);
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (index_by_id_[entries_[i].block_id] != kInvalidIndex)
                throw std::invalid_argument("duplicate block id");
            index_by_id_[entries_[i].block_id] = i;
        }
    }
    bool BlockDirectory::update(const BlockVisibilityEntry& e) {
        if (e.block_id >= index_by_id_.size())
            index_by_id_.resize(static_cast<size_t>(e.block_id) + 1, kInvalidIndex);
        auto& i = index_by_id_[e.block_id];
        if (i == kInvalidIndex) {
            entries_.push_back(e);
            i = entries_.size() - 1;
        } else
            entries_[i] = e;
        return true;
    }
    const BlockVisibilityEntry* BlockDirectory::find(uint32_t id) const noexcept { return id < index_by_id_.size() && index_by_id_[id] != kInvalidIndex ? &entries_[index_by_id_[id]] : nullptr; }
} // namespace lfs::training::ooc