// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
namespace lfs::training::ooc {
    class ITopologyHook {
    public:
        virtual ~ITopologyHook() = default;
        virtual bool allow_working_set_compaction() const { return false; }
        virtual size_t admit_growth(size_t requested_children) = 0;
        virtual size_t admit_growth(size_t requested_children, size_t max_global_gaussians) {
            return admit_growth(requested_children);
        }
        virtual void on_soft_delete(std::span<const uint32_t> gpu_rows) = 0;
        virtual void on_reuse_free_slots(std::span<const uint32_t> gpu_rows) = 0;
        virtual void on_append(size_t old_rows, size_t new_rows) = 0;
    };
} // namespace lfs::training::ooc
