// SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
// SPDX-License-Identifier: GPL-3.0-or-later
#include "external_store_checkpoint.hpp"
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <string_view>
#include <system_error>
#ifdef _WIN32
#include <process.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif
namespace lfs::training::ooc {
    namespace {
        uint64_t process_id() {
#ifdef _WIN32
            return static_cast<uint64_t>(_getpid());
#else
            return static_cast<uint64_t>(::getpid());
#endif
        }
        bool sync_file(const std::filesystem::path& path) {
#ifdef _WIN32
            HANDLE h = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h == INVALID_HANDLE_VALUE)
                return false;
            const bool ok = FlushFileBuffers(h) != 0;
            CloseHandle(h);
            return ok;
#else
            int fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0)
                return false;
            const bool ok = ::fsync(fd) == 0;
            ::close(fd);
            return ok;
#endif
        }
        bool sync_directory(const std::filesystem::path& path) {
#ifdef _WIN32
            return true;
#else
            int fd = ::open(path.c_str(), O_RDONLY | O_DIRECTORY);
            if (fd < 0)
                return false;
            const bool ok = ::fsync(fd) == 0;
            ::close(fd);
            return ok;
#endif
        }
        bool atomic_replace(const std::filesystem::path& from, const std::filesystem::path& to) {
#ifdef _WIN32
            return MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
            return ::rename(from.c_str(), to.c_str()) == 0;
#endif
        }
        template <class T>
        void put(std::ostream& o, const T& v) { o.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
        template <class T>
        bool get(std::istream& i, T& v) { return bool(i.read(reinterpret_cast<char*>(&v), sizeof(v))); }
        template <class T>
        void vecput(std::ostream& o, const std::vector<T>& v) {
            uint64_t n = v.size();
            put(o, n);
            if (n)
                o.write(reinterpret_cast<const char*>(v.data()), n * sizeof(T));
        }
        template <class T>
        bool vecget(std::istream& i, std::vector<T>& v, size_t expected, uint64_t file_size) {
            uint64_t n;
            if (!get(i, n) || n != expected || n > SIZE_MAX / sizeof(T))
                return false;
            const auto pos = i.tellg();
            if (pos < 0 || static_cast<uint64_t>(pos) > file_size ||
                n * sizeof(T) > file_size - static_cast<uint64_t>(pos))
                return false;
            v.resize(expected);
            return !n || bool(i.read(reinterpret_cast<char*>(v.data()), n * sizeof(T)));
        }
        template <class T>
        bool vecget_any(std::istream& i, std::vector<T>& v, uint64_t file_size) {
            uint64_t n;
            if (!get(i, n) || n > SIZE_MAX / sizeof(T))
                return false;
            const auto pos = i.tellg();
            if (pos < 0 || static_cast<uint64_t>(pos) > file_size ||
                n * sizeof(T) > file_size - static_cast<uint64_t>(pos))
                return false;
            v.resize(static_cast<size_t>(n));
            return !n || bool(i.read(reinterpret_cast<char*>(v.data()), n * sizeof(T)));
        }
        bool is_valid_generation_name(std::string_view name) {
            if (name.empty() || name == "." || name == ".." ||
                name.find('/') != name.npos || name.find('\\') != name.npos)
                return false;
            return std::all_of(name.begin(), name.end(), [](unsigned char c) {
                return std::isalnum(c) || c == '_';
            });
        }
        uint64_t checksum(const std::filesystem::path& p) {
            std::ifstream f(p, std::ios::binary);
            uint64_t h = 14695981039346656037ull;
            char c;
            while (f.get(c)) {
                h ^= static_cast<uint8_t>(c);
                h *= 1099511628211ull;
            }
            return h;
        }
        bool write_block(const StorageBlock& b, const std::filesystem::path& p) {
            std::ofstream o(p, std::ios::binary);
            put(o, b.id);
            put(o, b.capacity);
            put(o, b.live_count);
            put(o, b.last_step);
            put(o, b.dirty);
            put(o, b.aabb);
            put(o, b.max_log_scale);
            put(o, b.max_opacity);
            put(o, b.momentum_bounds);
            put(o, b.sh_degree);
            put(o, b.shn_mode);
            put(o, b.moment_mode);
            put(o, b.moment_modes);
            put(o, b.fp16_parameters);
            put(o, b.fp16_shn);
            put(o, b.peak_rows_enabled);
            put(o, b.has_frozen_rows);
            put(o, b.densification_info_enabled);
            put(o, b.densification_channels);
            vecput(o, b.ids);
            vecput(o, b.free_mask);
            vecput(o, b.means);
            vecput(o, b.sh0);
            vecput(o, b.shN);
            vecput(o, b.shN_q16);
            vecput(o, b.shN_bounds);
            vecput(o, b.scaling);
            vecput(o, b.rotation);
            vecput(o, b.opacity);
            for (auto& m : b.moments) {
                vecput(o, m.exp_avg);
                vecput(o, m.exp_avg_sq);
                vecput(o, m.joint16);
                vecput(o, m.joint8);
                vecput(o, m.joint_bounds);
            }
            put(o, b.param_step_count);
            vecput(o, b.blend_peak);
            vecput(o, b.renders);
            vecput(o, b.frozen_mask);
            vecput(o, b.densification_info);
            put(o, b.refine_weight_enabled);
            vecput(o, b.refine_weight_max);
            vecput(o, b.rendered_count);
            vecput(o, b.precomputed_edge_scores);
            vecput(o, b.edge_score_sum);
            vecput(o, b.edge_view_scores);
            vecput(o, b.step_blend_peak);
            vecput(o, b.far_field_mask);
            vecput(o, b.raw_support_mask);
            vecput(o, b.flat_class_mask);
            vecput(o, b.exchange_free_before_growth);
            vecput(o, b.exchange_importance_sum);
            vecput(o, b.exchange_birth);
            vecput(o, b.exchange_view_count);
            vecput(o, b.exchange_window_views);
            vecput(o, b.ray_depth_state);
            for (const auto& rows : b.temporal_motion_rows)
                vecput(o, rows);
            vecput(o, b.shn_lazy_last_step);
            vecput(o, b.geom_lazy_last_step);
            o.flush();
            const bool ok = bool(o);
            o.close();
            return ok && !o.fail();
        }
        bool read_block(StorageBlock& b, const std::filesystem::path& p) {
            std::ifstream i(p, std::ios::binary);
            std::error_code ec;
            const uint64_t file_size = std::filesystem::file_size(p, ec);
            if (ec)
                return false;
            BlockId id;
            size_t capacity;
            size_t live_count;
            int64_t last_step;
            bool dirty;
            Aabb3f aabb;
            float max_log_scale, max_opacity;
            BlockMomentumBounds momentum;
            int degree;
            ShNCodecMode shn;
            MomentCodecMode mc;
            std::array<MomentCodecMode, 6> modes;
            bool fp16_params, fp16_shn, peak, frozen, densification;
            uint32_t densification_channels;
            if (!get(i, id) || !get(i, capacity) || !get(i, live_count) || !get(i, last_step) || !get(i, dirty) ||
                !get(i, aabb) || !get(i, max_log_scale) || !get(i, max_opacity) || !get(i, momentum) ||
                !get(i, degree) || !get(i, shn) || !get(i, mc) || !get(i, modes) || !get(i, fp16_params) ||
                !get(i, fp16_shn) || !get(i, peak) || !get(i, frozen) || !get(i, densification) ||
                !get(i, densification_channels))
                return false;
            if (!capacity || capacity % kCodecSubBlockSize || capacity > file_size || capacity > SIZE_MAX / 48 ||
                degree < 0 || degree > 3 || static_cast<unsigned>(shn) > static_cast<unsigned>(ShNCodecMode::Q16))
                return false;
            for (auto mode : modes)
                if (static_cast<unsigned>(mode) > static_cast<unsigned>(MomentCodecMode::Joint8))
                    return false;
            b = StorageBlock(id, capacity, degree, shn, modes, peak, frozen);
            b.moment_mode = mc;
            b.live_count = live_count;
            b.last_step = last_step;
            b.dirty = dirty;
            b.aabb = aabb;
            b.max_log_scale = max_log_scale;
            b.max_opacity = max_opacity;
            b.momentum_bounds = momentum;
            b.fp16_parameters = fp16_params;
            b.fp16_shn = fp16_shn;
            b.densification_info_enabled = densification;
            b.densification_channels = densification_channels;
            if (densification && densification_channels)
                b.densification_info.resize(capacity * densification_channels);
            const size_t cells = b.shn_cells_per_row();
#define VEC(x, n)                        \
    if (!vecget(i, b.x, (n), file_size)) \
    return false
            VEC(ids, capacity);
            VEC(free_mask, capacity);
            VEC(means, capacity * 3);
            VEC(sh0, capacity * 3);
            VEC(shN, shn == ShNCodecMode::Fp32 ? capacity * cells : 0);
            VEC(shN_q16, shn == ShNCodecMode::Q16 ? capacity * cells : 0);
            VEC(shN_bounds, shn == ShNCodecMode::Q16 ? capacity / kCodecSubBlockSize * 2 : 0);
            VEC(scaling, capacity * 3);
            VEC(rotation, capacity * 4);
            VEC(opacity, capacity);
            const size_t element_counts[] = {3, 3, ((cells + 3) / 4) * 4, 3, 4, 1};
            for (size_t g = 0; g < 6; ++g) {
                auto& m = b.moments[g];
                const size_t count = capacity * element_counts[g];
                if (!vecget(i, m.exp_avg, modes[g] == MomentCodecMode::Fp32 ? count : 0, file_size) ||
                    !vecget(i, m.exp_avg_sq, modes[g] == MomentCodecMode::Fp32 ? count : 0, file_size) ||
                    !vecget(i, m.joint16, modes[g] == MomentCodecMode::Joint16 ? count : 0, file_size) ||
                    !vecget(i, m.joint8, modes[g] == MomentCodecMode::Joint8 ? count : 0, file_size) ||
                    !vecget(i, m.joint_bounds, modes[g] == MomentCodecMode::Fp32 ? 0 : capacity / kCodecSubBlockSize * 4, file_size))
                    return false;
            }
            if (!get(i, b.param_step_count))
                return false;
            VEC(blend_peak, peak ? capacity : 0);
            VEC(renders, peak ? capacity : 0);
            VEC(frozen_mask, frozen ? capacity : 0);
            VEC(densification_info, densification ? capacity * densification_channels : 0);
            bool refine_weight_enabled;
            if (!get(i, refine_weight_enabled) ||
                !vecget_any(i, b.refine_weight_max, file_size))
                return false;
            b.refine_weight_enabled = refine_weight_enabled;
            if (!vecget_any(i, b.rendered_count, file_size) ||
                !vecget_any(i, b.precomputed_edge_scores, file_size) ||
                !vecget_any(i, b.edge_score_sum, file_size) ||
                !vecget_any(i, b.edge_view_scores, file_size) ||
                !vecget_any(i, b.step_blend_peak, file_size) ||
                !vecget_any(i, b.far_field_mask, file_size) ||
                !vecget_any(i, b.raw_support_mask, file_size) ||
                !vecget_any(i, b.flat_class_mask, file_size) ||
                !vecget_any(i, b.exchange_free_before_growth, file_size) ||
                !vecget_any(i, b.exchange_importance_sum, file_size) ||
                !vecget_any(i, b.exchange_birth, file_size) ||
                !vecget_any(i, b.exchange_view_count, file_size) ||
                !vecget_any(i, b.exchange_window_views, file_size) ||
                !vecget_any(i, b.ray_depth_state, file_size))
                return false;
            for (auto& rows : b.temporal_motion_rows)
                if (!vecget_any(i, rows, file_size))
                    return false;
            if (!vecget_any(i, b.shn_lazy_last_step, file_size) ||
                !vecget_any(i, b.geom_lazy_last_step, file_size))
                return false;
#undef VEC
            return i.peek() == std::char_traits<char>::eof();
        }
        std::optional<std::string_view> scalar(const std::string& text, std::string_view key) {
            const auto k = text.find(std::string("\"") + std::string(key) + "\"");
            if (k == text.npos)
                return {};
            size_t p = text.find(':', k);
            if (p == text.npos)
                return {};
            ++p;
            while (p < text.size() && std::isspace(static_cast<unsigned char>(text[p])))
                ++p;
            size_t e = p;
            while (e < text.size() && text[e] != ',' && text[e] != '}' && text[e] != ']')
                ++e;
            while (e > p && std::isspace(static_cast<unsigned char>(text[e - 1])))
                --e;
            return std::string_view(text).substr(p, e - p);
        }
        template <class T>
        bool integer_field(const std::string& text, std::string_view key, T& out) {
            auto v = scalar(text, key);
            if (!v)
                return false;
            auto [p, ec] = std::from_chars(v->data(), v->data() + v->size(), out);
            return ec == std::errc{} && p == v->data() + v->size();
        }
        std::optional<std::string> string_field(const std::string& text, std::string_view key) {
            auto v = scalar(text, key);
            if (!v || v->size() < 2 || (*v)[0] != '"' || v->back() != '"')
                return {};
            return std::string(v->substr(1, v->size() - 2));
        }
        std::optional<std::vector<uint64_t>> integer_array(const std::string& text, std::string_view key) {
            const auto k = text.find(std::string("\"") + std::string(key) + "\"");
            if (k == text.npos)
                return {};
            size_t p = text.find('[', k);
            if (p == text.npos)
                return {};
            ++p;
            std::vector<uint64_t> out;
            while (p < text.size()) {
                while (p < text.size() && (std::isspace(static_cast<unsigned char>(text[p])) || text[p] == ','))
                    ++p;
                if (p < text.size() && text[p] == ']')
                    return out;
                uint64_t value;
                auto [e, ec] = std::from_chars(text.data() + p, text.data() + text.size(), value);
                if (ec != std::errc{} || e == text.data() + p)
                    return {};
                out.push_back(value);
                p = static_cast<size_t>(e - text.data());
            }
            return {};
        }
        std::vector<std::vector<std::string_view>> parse_rows(const std::string& text, std::string_view key) {
            std::vector<std::vector<std::string_view>> rows;
            const auto k = text.find(std::string("\"") + std::string(key) + "\"");
            if (k == text.npos)
                return rows;
            size_t p = text.find('[', k);
            if (p == text.npos)
                return rows;
            ++p;
            while (p < text.size() && text[p] != ']') {
                if (text[p] != '[') {
                    ++p;
                    continue;
                }
                ++p;
                std::vector<std::string_view> row;
                while (p < text.size() && text[p] != ']') {
                    if (text[p] == ',' || std::isspace(static_cast<unsigned char>(text[p]))) {
                        ++p;
                        continue;
                    }
                    size_t e = p;
                    while (e < text.size() && text[e] != ',' && text[e] != ']')
                        ++e;
                    if (e == text.size())
                        return {};
                    row.emplace_back(text.data() + p, e - p);
                    p = e;
                }
                if (p == text.size())
                    return {};
                ++p;
                rows.push_back(std::move(row));
            }
            return rows;
        }
    } // namespace
    std::expected<void, std::string> ExternalStoreCheckpoint::save(
        const GlobalGaussianStore& s, const std::filesystem::path& dir, std::string_view snapshot_id) {
        static std::atomic<uint64_t> sequence{0};
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        if (ec)
            return std::unexpected("cannot create checkpoint directory: " + ec.message());
        const std::string generation = "gen_" + std::to_string(process_id()) + "_" +
                                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "_" +
                                       std::to_string(sequence.fetch_add(1));
        const auto tmp = dir / (generation + ".tmp");
        const auto generation_dir = dir / generation;
        std::filesystem::remove_all(tmp, ec);
        std::filesystem::create_directories(tmp, ec);
        if (ec)
            return std::unexpected("cannot create generation temp directory: " + ec.message());
        std::ostringstream manifest;
        manifest << std::setprecision(std::numeric_limits<double>::max_digits10);
        manifest << "{\"schema_version\":4,\"global_step\":" << s.global_step_ << ",\"snapshot_id\":\"" << snapshot_id << "\",\"next_gaussian_id\":" << s.next_gaussian_id_ << ",\"sh_degree\":" << s.sh_degree << ",\"block_capacity\":" << s.block_capacity << ",\"shn_mode\":" << int(s.shn_mode) << ",\"moment_mode\":" << int(s.moment_mode) << ",\"median_size\":" << s.median_size << ",\"covered_log_size_floor\":" << s.covered_log_size_floor << ",\"param_step_count\":[";
        for (size_t g = 0; g < 6; ++g) {
            if (g)
                manifest << ',';
            manifest << s.param_step_count[g];
        }
        manifest << "],\"fp16_parameters\":" << s.fp16_parameters << ",\"fp16_shn\":" << s.fp16_shn << ",\"moment_modes\":[";
        for (size_t g = 0; g < 6; ++g) {
            if (g)
                manifest << ',';
            manifest << int(s.moment_modes[g]);
        }
        manifest << "],\"block_count\":" << s.blocks.size() << ",\"generation\":\"" << generation << "\",\"lr_history\":[";
        for (size_t i = 0; i < s.lr_history_.size(); ++i) {
            const auto& e = s.lr_history_[i];
            if (i)
                manifest << ',';
            manifest << '[' << e.step << ',' << e.lr_means << ',' << e.lr_sh0 << ',' << e.lr_shN << ',' << e.lr_scaling << ',' << e.lr_rotation << ',' << e.lr_opacity << ',' << e.beta1 << ',' << e.beta2 << ',' << e.eps << ']';
        }
        manifest << "],\"decay_history\":[";
        for (size_t i = 0; i < s.decay_history_.size(); ++i) {
            const auto& e = s.decay_history_[i];
            if (i)
                manifest << ',';
            manifest << '[' << e.iter << ',' << e.train_t << ',' << e.opacity_decay << ',' << e.scale_decay << ',' << e.covered_log_size_floor << ',' << e.opaque_preserving_decay << ',' << e.opacity_decay_rendered_only << ',' << e.scale_decay_rendered_only << ']';
        }
        manifest << "],\"block_descriptors\":[";
        for (size_t n = 0; n < s.blocks.size(); ++n) {
            if (n)
                manifest << ',';
            const auto& b = s.blocks[n];
            manifest << "{\"id\":" << b.id << ",\"capacity\":" << b.capacity
                     << ",\"live_count\":" << b.live_count << ",\"file\":\"block_"
                     << std::string(6 - std::to_string(n).size(), '0') << n << ".bin\"}";
        }
        manifest << "],\"checksums\":[";
        for (size_t n = 0; n < s.blocks.size(); ++n) {
            auto name = std::string("block_") + std::string(6 - std::to_string(n).size(), '0') + std::to_string(n) + ".bin";
            if (!write_block(s.blocks[n], tmp / name) || !sync_file(tmp / name))
                return std::unexpected("failed to write or sync block file: " + name);
            if (n)
                manifest << ',';
            manifest << checksum(tmp / name);
        }
        manifest << "]}\n";
        if (!sync_directory(tmp))
            return std::unexpected("failed to sync generation files directory");
        std::filesystem::rename(tmp, generation_dir, ec);
        if (ec)
            return std::unexpected("cannot publish generation files: " + ec.message());
        if (!sync_directory(dir))
            return std::unexpected("failed to sync checkpoint generation directory");
        const auto manifest_tmp = dir / "manifest.json.tmp";
        std::ofstream manifest_file(manifest_tmp, std::ios::binary | std::ios::trunc);
        manifest_file << manifest.str();
        manifest_file.flush();
        if (!manifest_file)
            return std::unexpected("failed writing checkpoint manifest");
        manifest_file.close();
        if (manifest_file.fail() || !sync_file(manifest_tmp))
            return std::unexpected("failed to durably sync checkpoint manifest");
        const auto manifest_path = dir / "manifest.json";
        std::string old_generation;
        {
            std::ifstream old(manifest_path);
            std::string previous((std::istreambuf_iterator<char>(old)), {});
            const auto key = previous.find("\"generation\":\"");
            if (key != previous.npos) {
                const auto begin = key + 14;
                const auto end = previous.find('"', begin);
                if (end != previous.npos)
                    old_generation = previous.substr(begin, end - begin);
            }
        }
        if (!atomic_replace(manifest_tmp, manifest_path))
            return std::unexpected("atomic checkpoint manifest replacement failed");
        if (!sync_directory(dir))
            return std::unexpected("failed to durably sync checkpoint manifest replacement");
        if (is_valid_generation_name(old_generation) && old_generation != generation) {
            std::filesystem::remove_all(dir / old_generation, ec);
            if (!sync_directory(dir))
                return std::unexpected("failed to sync checkpoint generation cleanup");
        }
        return {};
    }
    std::expected<GlobalGaussianStore, std::string> ExternalStoreCheckpoint::load(const std::filesystem::path& dir) {
        std::ifstream m(dir / "manifest.json");
        if (!m)
            return std::unexpected("missing manifest.json");
        std::string text((std::istreambuf_iterator<char>(m)), {});
        uint32_t schema = 0;
        int32_t degree = 0;
        uint64_t next_id = 0, capacity = 0, shn_value = 0, moment_value = 0, block_count = 0;
        int64_t global_step = 0;
        if (!integer_field(text, "schema_version", schema) || schema != 4)
            return std::unexpected("unsupported schema_version: observed " + (scalar(text, "schema_version") ? std::string(*scalar(text, "schema_version")) : "missing") + ", expected 4");
        if (!integer_field(text, "global_step", global_step) || !integer_field(text, "next_gaussian_id", next_id) ||
            !integer_field(text, "sh_degree", degree) || !integer_field(text, "block_capacity", capacity) ||
            !integer_field(text, "shn_mode", shn_value) || !integer_field(text, "moment_mode", moment_value) ||
            !integer_field(text, "block_count", block_count))
            return std::unexpected("manifest missing or invalid required typed metadata field");
        GlobalGaussianStore s;
        s.global_step_ = global_step;
        s.snapshot_id = string_field(text, "snapshot_id").value_or("");
        s.next_gaussian_id_ = next_id;
        if (degree < 0 || degree > 3 || !capacity || capacity % kCodecSubBlockSize ||
            shn_value > static_cast<uint64_t>(ShNCodecMode::Q16) ||
            moment_value > static_cast<uint64_t>(MomentCodecMode::Joint8) ||
            block_count >= kInvalidBlockId)
            return std::unexpected("manifest metadata value outside supported range");
        s.sh_degree = degree;
        s.block_capacity = static_cast<size_t>(capacity);
        s.shn_mode = static_cast<ShNCodecMode>(shn_value);
        s.moment_mode = static_cast<MomentCodecMode>(moment_value);
        uint32_t fp16_params = 0, fp16_shn = 0;
        if (!integer_field(text, "fp16_parameters", fp16_params) || !integer_field(text, "fp16_shn", fp16_shn) || fp16_params > 1 || fp16_shn > 1)
            return std::unexpected("manifest missing or invalid FP16 storage metadata");
        s.fp16_parameters = fp16_params != 0;
        s.fp16_shn = fp16_shn != 0;
        auto parse_float_field = [&](std::string_view key, float& value) {auto v=scalar(text,key);if(!v)return false;std::string t(*v);char* end=nullptr;value=std::strtof(t.c_str(),&end);return end&&*end=='\0'; };
        if (!parse_float_field("median_size", s.median_size) || !parse_float_field("covered_log_size_floor", s.covered_log_size_floor))
            return std::unexpected("manifest missing or invalid MRNF global state");
        auto steps = integer_array(text, "param_step_count");
        auto modes = integer_array(text, "moment_modes");
        if (!steps || steps->size() != 6 || !modes || modes->size() != 6)
            return std::unexpected("manifest param_step_count/moment_modes: expected 6 entries");
        for (size_t g = 0; g < 6; ++g) {
            s.param_step_count[g] = static_cast<int64_t>((*steps)[g]);
            if ((*modes)[g] > static_cast<uint64_t>(MomentCodecMode::Joint8))
                return std::unexpected("invalid moment codec mode");
            s.moment_modes[g] = static_cast<MomentCodecMode>((*modes)[g]);
        }
        auto generation = string_field(text, "generation");
        if (!generation || !is_valid_generation_name(*generation) || generation->rfind("gen_", 0) != 0)
            return std::unexpected("manifest missing or invalid generation");
        auto lr = parse_rows(text, "lr_history");
        auto decay = parse_rows(text, "decay_history");
        if (text.find("\"lr_history\":[") == text.npos || text.find("\"decay_history\":[") == text.npos)
            return std::unexpected("manifest missing required history arrays");
        auto number = [](std::string_view v, int64_t& x) {auto [p,e]=std::from_chars(v.data(),v.data()+v.size(),x);return e==std::errc{}&&p==v.data()+v.size(); };
        auto real = [](std::string_view v, float& x) {std::string t(v);char*e=nullptr;x=std::strtof(t.c_str(),&e);return e&&*e=='\0'; };
        auto real_double = [](std::string_view v, double& x) {std::string t(v);char*e=nullptr;x=std::strtod(t.c_str(),&e);return e&&*e=='\0'; };
        for (const auto& r : lr) {
            if (r.size() != 10)
                return std::unexpected("lr_history entry: observed " + std::to_string(r.size()) + " fields, expected 10");
            LrHistoryEntry e;
            if (!number(r[0], e.step) || !real(r[1], e.lr_means) || !real(r[2], e.lr_sh0) || !real(r[3], e.lr_shN) || !real(r[4], e.lr_scaling) || !real(r[5], e.lr_rotation) || !real(r[6], e.lr_opacity) || !real_double(r[7], e.beta1) || !real_double(r[8], e.beta2) || !real(r[9], e.eps))
                return std::unexpected("invalid lr_history entry");
            s.lr_history_.push_back(e);
        }
        for (const auto& r : decay) {
            if (r.size() != 8)
                return std::unexpected("decay_history entry: observed " + std::to_string(r.size()) + " fields, expected 8");
            DecayEpoch e;
            int64_t iter;
            int64_t a, b, c;
            if (!number(r[0], iter) || !real(r[1], e.train_t) || !real(r[2], e.opacity_decay) || !real(r[3], e.scale_decay) || !real(r[4], e.covered_log_size_floor) || !number(r[5], a) || !number(r[6], b) || !number(r[7], c))
                return std::unexpected("invalid decay_history entry");
            e.iter = iter;
            e.opaque_preserving_decay = a != 0;
            e.opacity_decay_rendered_only = b != 0;
            e.scale_decay_rendered_only = c != 0;
            s.decay_history_.push_back(e);
        }
        auto checksums = integer_array(text, "checksums");
        if (!checksums || checksums->size() != block_count)
            return std::unexpected("manifest checksums: observed " + std::to_string(checksums ? checksums->size() : 0) + ", expected " + std::to_string(block_count));
        const auto descriptor = text.find("\"block_descriptors\":[");
        if (descriptor == text.npos)
            return std::unexpected("manifest missing block_descriptors");
        const auto descriptor_end = text.find("],\"checksums\"", descriptor);
        if (descriptor_end == text.npos)
            return std::unexpected("malformed block_descriptors");
        size_t descriptor_count = 0;
        size_t descriptor_pos = descriptor;
        while ((descriptor_pos = text.find("\"file\":", descriptor_pos + 1)) != text.npos && descriptor_pos < descriptor_end)
            ++descriptor_count;
        if (descriptor_count != block_count)
            return std::unexpected("manifest block_descriptors: observed " + std::to_string(descriptor_count) + ", expected " + std::to_string(block_count));
        uint64_t max_live_id = 0;
        bool any_id = false;
        size_t descriptor_cursor = text.find('[', descriptor) + 1;
        for (size_t n = 0; n < block_count; ++n) {
            const size_t object_begin = text.find('{', descriptor_cursor);
            const size_t object_end = object_begin == text.npos ? text.npos : text.find('}', object_begin);
            if (object_begin == text.npos || object_end == text.npos || object_end > descriptor_end)
                return std::unexpected("block descriptor " + std::to_string(n) + " missing or malformed");
            const std::string descriptor_text = text.substr(object_begin, object_end - object_begin + 1);
            uint64_t descriptor_id = 0, descriptor_capacity = 0, descriptor_live = 0;
            auto descriptor_file = string_field(descriptor_text, "file");
            if (!integer_field(descriptor_text, "id", descriptor_id) || !integer_field(descriptor_text, "capacity", descriptor_capacity) ||
                !integer_field(descriptor_text, "live_count", descriptor_live) || !descriptor_file)
                return std::unexpected("block descriptor " + std::to_string(n) + " missing typed fields");
            auto name = std::string("block_") + std::string(6 - std::to_string(n).size(), '0') + std::to_string(n) + ".bin";
            if (descriptor_id != n || *descriptor_file != name)
                return std::unexpected("block descriptor ID/file mismatch: observed " + std::to_string(descriptor_id) + "/" + *descriptor_file + ", expected " + std::to_string(n) + "/" + name);
            descriptor_cursor = object_end + 1;
            auto path = dir / *generation / name;
            if (!std::filesystem::exists(path))
                return std::unexpected("missing block file: " + name);
            const uint64_t observed = checksum(path), expected = (*checksums)[n];
            if (observed != expected)
                return std::unexpected("checksum mismatch for " + name + ": observed " + std::to_string(observed) + ", expected " + std::to_string(expected));
            StorageBlock b;
            if (!read_block(b, path))
                return std::unexpected("truncated or malformed block file " + name + ": observed size " + std::to_string(std::filesystem::file_size(path)) + ", expected valid block payload");
            if (b.id != n)
                return std::unexpected("block ID mismatch: observed " + std::to_string(b.id) + ", expected " + std::to_string(n));
            if (b.capacity != descriptor_capacity || b.live_count != descriptor_live)
                return std::unexpected("block descriptor size mismatch for " + name + ": observed capacity/live_count " +
                                       std::to_string(b.capacity) + "/" + std::to_string(b.live_count) + ", expected " +
                                       std::to_string(descriptor_capacity) + "/" + std::to_string(descriptor_live));
            for (size_t i = 0; i < b.capacity; ++i)
                if (!b.free_mask[i]) {
                    any_id = true;
                    max_live_id = std::max(max_live_id, b.ids[i]);
                    s.id_to_slot_.emplace(b.ids[i], SlotLocation{b.id, static_cast<uint32_t>(i)});
                }
            s.blocks.push_back(std::move(b));
        }
        if (any_id && next_id <= max_live_id)
            return std::unexpected("next_gaussian_id invalid: observed " + std::to_string(next_id) + ", expected greater than maximum live ID " + std::to_string(max_live_id));
        auto valid = s.validate_all_invariants();
        if (!valid)
            return std::unexpected(valid.error());
        return s;
    }
} // namespace lfs::training::ooc
