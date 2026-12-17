// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "global_gaussian_store.hpp"
#include <filesystem>
#include <string_view>
namespace lfs::training::ooc {
    class ExternalStoreCheckpoint {
    public:
        static std::expected<void, std::string> save(const GlobalGaussianStore&, const std::filesystem::path&,
                                                     std::string_view snapshot_id = {});
        static std::expected<GlobalGaussianStore, std::string> load(const std::filesystem::path&);
    };
} // namespace lfs::training::ooc
