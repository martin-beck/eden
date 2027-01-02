// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "dynarmic/backend/x64/hot_tier_liveness.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <io.h>
#include <share.h>
#include <windows.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace Dynarmic::A64::HotTier {
namespace {

constexpr std::uint64_t pc_mask = (1ULL << 56) - 1;

struct Registry {
    std::mutex mutex;
    std::weak_ptr<Liveness> active;
    std::filesystem::path path;
    std::filesystem::path route_path;
};

Registry& GetRegistry() {
    // Keep setup-time synchronization available through late static teardown.
    static auto* registry = new Registry;
    return *registry;
}

std::uint64_t PC(std::uint64_t descriptor) noexcept {
    const auto pc = descriptor & pc_mask;
    return pc & (1ULL << 55) ? pc | ~pc_mask : pc;
}

std::uint64_t Load(const std::atomic<std::uint64_t>& value) noexcept {
    return value.load(std::memory_order_relaxed);
}

std::string Hex(std::uint64_t value) {
    std::ostringstream result;
    result << "0x" << std::hex << std::setfill('0') << std::setw(16) << value;
    return result.str();
}

#ifdef _WIN32
bool IsLocalFixedPath(const std::filesystem::path& path) {
    const auto& text = path.native();
    if (text.size() < 4 || !((text[0] >= L'A' && text[0] <= L'Z') ||
                             (text[0] >= L'a' && text[0] <= L'z')) ||
        text[1] != L':' || (text[2] != L'\\' && text[2] != L'/') ||
        text.find(L':', 2) != std::wstring::npos) return false;
    const wchar_t root[] = {text[0], L':', L'\\', L'\0'};
    if (GetDriveTypeW(root) != DRIVE_FIXED) return false;

    auto prefix = path.root_path();
    for (const auto& part : path.relative_path()) {
        prefix /= part;
        const auto attributes = GetFileAttributesW(prefix.c_str());
        if (attributes == INVALID_FILE_ATTRIBUTES) {
            return prefix == path && GetLastError() == ERROR_FILE_NOT_FOUND;
        }
        if (attributes & FILE_ATTRIBUTE_REPARSE_POINT) return false;
    }
    return true;
}
#endif

bool DistinctOpenFiles(std::FILE* first, std::FILE* second) noexcept {
#ifdef _WIN32
    const auto first_handle = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(first)));
    const auto second_handle = reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(second)));
    BY_HANDLE_FILE_INFORMATION a{}, b{};
    if (first_handle == INVALID_HANDLE_VALUE || second_handle == INVALID_HANDLE_VALUE ||
        !GetFileInformationByHandle(first_handle, &a) || !GetFileInformationByHandle(second_handle, &b)) return false;
    return a.dwVolumeSerialNumber != b.dwVolumeSerialNumber || a.nFileIndexHigh != b.nFileIndexHigh ||
           a.nFileIndexLow != b.nFileIndexLow;
#else
    struct stat a{}, b{};
    if (fstat(fileno(first), &a) != 0 || fstat(fileno(second), &b) != 0) return false;
    return a.st_dev != b.st_dev || a.st_ino != b.st_ino;
#endif
}

bool WriteRouteFile(std::string_view data, void* context) noexcept {
    auto* file = static_cast<std::FILE*>(context);
    if (std::fwrite(data.data(), 1, data.size(), file) != data.size() || std::fflush(file) != 0) return false;
#ifdef _WIN32
    return _commit(_fileno(file)) == 0;
#else
    return fsync(fileno(file)) == 0;
#endif
}

} // namespace

bool BoundedRouteWriter::WriteLine(std::string_view line, void* context, Sink sink, std::size_t limit) noexcept {
    if (Stopped()) return false;
    constexpr std::string_view marker = "{\"schema\":1,\"truncated\":true,\"reason\":\"byte_limit\"}\n";
    if (bytes > limit || marker.size() > limit - bytes) {
        failed = true;
        return false;
    }
    if (line.size() > limit - bytes - marker.size()) {
        truncated = true;
        line = marker;
    }
    if (!sink(line, context)) {
        failed = true;
        return false;
    }
    bytes += line.size();
    return !truncated;
}

std::shared_ptr<Liveness> Liveness::AcquireFromEnv() noexcept {
    const char* text = std::getenv("EDEN_A64_HOT_TIER_LIVENESS_JSONL");
    if (!text || !*text || std::strlen(text) > 4096) return {};
    try {
        const auto path = std::filesystem::path{text}.lexically_normal();
        if (!path.is_absolute() || path.filename().empty()) return {};
        std::filesystem::path route_path;
        if (const char* route = std::getenv("EDEN_A64_HOT_TIER_ROUTE_JSONL"); route && *route) {
            if (std::strlen(route) > 4096) return {};
            route_path = std::filesystem::path{route}.lexically_normal();
            if (!route_path.is_absolute() || route_path.filename().empty() || route_path == path) return {};
#ifdef _WIN32
            if (_wcsicmp(route_path.c_str(), path.c_str()) == 0) return {};
#endif
        }
#ifdef _WIN32
        if (!IsLocalFixedPath(path) || (!route_path.empty() && !IsLocalFixedPath(route_path))) return {};
#endif
        // Setup-time registry only: concurrent cores share one writer per path.
        auto& registry = GetRegistry();
        std::lock_guard lock{registry.mutex};
        if (auto existing = registry.active.lock()) {
            if (registry.path == path && registry.route_path == route_path) return existing;
            return {};
        }
        auto reporter = std::shared_ptr<Liveness>(new Liveness(path, route_path));
        if (!reporter->file || (!route_path.empty() &&
            (!reporter->route_file || !DistinctOpenFiles(reporter->file, reporter->route_file)))) return {};
        registry.path = path;
        registry.route_path = route_path;
        reporter->worker = std::jthread([ptr = reporter.get()](std::stop_token stop) { ptr->Run(stop); });
        registry.active = reporter;
        return reporter;
    } catch (...) {
        return {};
    }
}

Liveness::Liveness(const std::filesystem::path& path, const std::filesystem::path& route_path) noexcept {
    session_start_unix_ms = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
#ifdef _WIN32
    file = _wfsopen(path.c_str(), L"ab", _SH_DENYNO);
    if (!route_path.empty()) route_file = _wfsopen(route_path.c_str(), L"ab", _SH_DENYNO);
#else
    file = std::fopen(path.c_str(), "ab");
    if (!route_path.empty()) route_file = std::fopen(route_path.c_str(), "ab");
#endif
}

Liveness::~Liveness() {
    if (worker.joinable()) {
        std::lock_guard lock{GetRegistry().mutex};
        worker.request_stop();
        wake.notify_all();
        worker.join();
    }
    if (file) std::fclose(file);
    if (route_file) std::fclose(route_file);
}

Liveness::RouteSegment* Liveness::NewRouteSegment(std::uint8_t core) noexcept {
    if (!route_file) return nullptr;
    try {
        std::lock_guard lock{route_registration_mutex};
        const auto count = route_segment_count.load(std::memory_order_relaxed);
        if (count == route_segment_limit) {
            route_segment_overflow.fetch_add(1, std::memory_order_relaxed);
            return nullptr;
        }
        auto segment = std::make_unique<RouteSegment>();
        segment->core = core;
        segment->id = static_cast<std::uint32_t>(count);
        segment->overflow_precompiled.precompiled = true;
        auto* result = segment.get();
        route_segments[count] = std::move(segment);
        route_segment_count.store(count + 1, std::memory_order_release);
        return result;
    } catch (...) {
        route_segment_overflow.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
}

Liveness::RouteRow* Liveness::RegisterRouteRow(RouteSegment* segment, std::uint64_t descriptor,
                                               bool precompiled) noexcept {
    if (!segment) return nullptr;
    std::lock_guard lock{route_registration_mutex};
    const auto count = segment->row_count.load(std::memory_order_relaxed);
    for (std::size_t i = 0; i < count; ++i) {
        auto& row = segment->rows[i];
        if (row.descriptor == descriptor && row.precompiled == precompiled) return &row;
    }
    if (count == RouteSegment::row_limit) {
        return precompiled ? &segment->overflow_precompiled : &segment->overflow_jit;
    }
    auto& row = segment->rows[count];
    row.descriptor = descriptor;
    row.precompiled = precompiled;
    segment->row_count.store(count + 1, std::memory_order_release);
    return &row;
}

void Liveness::Dispatch(std::uint64_t descriptor, bool selected) noexcept {
    last_descriptor.store(descriptor, std::memory_order_relaxed);
    (selected ? selected_dispatches : jit_dispatches).fetch_add(1, std::memory_order_relaxed);
}

std::uint8_t Liveness::BridgeEnter(std::uint8_t core, std::uint64_t descriptor) noexcept {
    last_bridge_descriptor.store(descriptor, std::memory_order_relaxed);
    bridge_in_flight.fetch_add(1, std::memory_order_relaxed);
    bridge_entries.fetch_add(1, std::memory_order_relaxed);
    for (std::uint8_t i = 0; i < active_slots.size(); ++i) {
        auto& slot = active_slots[i];
        std::uint8_t empty = 0;
        if (!slot.occupied.compare_exchange_strong(empty, 1, std::memory_order_relaxed)) continue;
        slot.core.store(core, std::memory_order_relaxed);
        slot.descriptor.store(descriptor, std::memory_order_relaxed);
        slot.occupied.store(2, std::memory_order_release);
        return i;
    }
    active_untracked.fetch_add(1, std::memory_order_relaxed);
    return untracked_slot;
}

void Liveness::BridgeExit(std::uint8_t slot) noexcept {
    if (slot < active_slots.size()) active_slots[slot].occupied.store(0, std::memory_order_release);
    else active_untracked.fetch_sub(1, std::memory_order_relaxed);
    bridge_exits.fetch_add(1, std::memory_order_relaxed);
    bridge_in_flight.fetch_sub(1, std::memory_order_relaxed);
}

void Liveness::ScalarCallbackRead() noexcept { scalar_callback_reads.fetch_add(1, std::memory_order_relaxed); }
void Liveness::ScalarCallbackWrite() noexcept { scalar_callback_writes.fetch_add(1, std::memory_order_relaxed); }
void Liveness::PageTableHit() noexcept { page_table_hits.fetch_add(1, std::memory_order_relaxed); }
void Liveness::PageTableFallback() noexcept { page_table_fallbacks.fetch_add(1, std::memory_order_relaxed); }

void Liveness::Run(std::stop_token stop) noexcept {
    if (!Snapshot(false)) return;
    bool route_active = route_file && SnapshotRoutes(false);
    std::unique_lock lock{wait_mutex};
    // A stop arriving during a snapshot must still produce a final record.
    while (true) {
        wake.wait_for(lock, stop, std::chrono::seconds{1}, [] { return false; });
        lock.unlock();
        const bool final = stop.stop_requested();
        const bool ok = Snapshot(final);
        if (route_active && (final || sequence % 10 == 0)) route_active = SnapshotRoutes(final);
        if (!ok || final) return;
        lock.lock();
    }
}

bool Liveness::SnapshotRoutes(bool final) noexcept {
    if (route_output.Stopped()) return false;
    try {
        std::ostringstream line;
        line << "{\"schema\":1,\"session_start_unix_ms\":" << session_start_unix_ms
             << ",\"seq\":" << route_sequence++ << ",\"final\":" << (final ? "true" : "false")
             << ",\"scope\":\"executed_block_entry\",\"edge_scope\":\"incoming_other_tier_by_destination_descriptor\""
             << ",\"sample_consistency\":\"relaxed\",\"segment_overflow\":" << Load(route_segment_overflow)
             << ",\"segments\":[";
        const auto count = route_segment_count.load(std::memory_order_acquire);
        for (std::size_t i = 0; i < count; ++i) {
            const auto& segment = *route_segments[i];
            if (i) line << ',';
            const auto rows = segment.row_count.load(std::memory_order_acquire);
            std::vector<std::uint64_t> sampled(rows);
            for (std::size_t j = 0; j < rows; ++j) sampled[j] = Load(segment.rows[j].entries);
            std::vector<std::size_t> order(rows);
            std::iota(order.begin(), order.end(), 0);
            if (!final && order.size() > 32) {
                std::partial_sort(order.begin(), order.begin() + 32, order.end(), [&](auto a, auto b) {
                    return sampled[a] == sampled[b] ? a < b : sampled[a] > sampled[b];
                });
                order.resize(32);
            }
            line << "{\"id\":" << segment.id << ",\"core\":" << static_cast<unsigned>(segment.core)
                 << ",\"registered\":" << rows << ",\"rows\":[";
            for (std::size_t j = 0; j < order.size(); ++j) {
                const auto& row = segment.rows[order[j]];
                if (j) line << ',';
                line << "{\"descriptor\":\"" << Hex(row.descriptor) << "\",\"tier\":\""
                     << (row.precompiled ? "precompiled" : "jit") << "\",\"entries\":" << Load(row.entries)
                     << ",\"incoming_other_tier\":" << Load(row.incoming_other_tier) << '}';
            }
            line << "],\"overflow_precompiled_entries\":" << Load(segment.overflow_precompiled.entries)
                 << ",\"overflow_precompiled_incoming\":" << Load(segment.overflow_precompiled.incoming_other_tier)
                 << ",\"overflow_jit_entries\":" << Load(segment.overflow_jit.entries)
                 << ",\"overflow_jit_incoming\":" << Load(segment.overflow_jit.incoming_other_tier) << '}';
        }
        line << "]}\n";
        return route_output.WriteLine(line.str(), route_file, WriteRouteFile);
    } catch (...) {
        route_output.Fail();
        return false;
    }
}

bool Liveness::Snapshot(bool final) noexcept {
    try {
        const auto dispatch_descriptor = Load(last_descriptor);
        const auto bridge_descriptor = Load(last_bridge_descriptor);
        std::ostringstream line;
        line << "{\"schema\":2,\"session_start_unix_ms\":" << session_start_unix_ms
             << ",\"seq\":" << sequence++ << ",\"final\":" << (final ? "true" : "false")
             << ",\"dispatch_scope\":\"lookup\",\"sample_consistency\":\"relaxed\""
             << ",\"selected_dispatches\":" << Load(selected_dispatches)
             << ",\"jit_dispatches\":" << Load(jit_dispatches)
             << ",\"native_scope\":\"executed_block_entry\""
             << ",\"precompiled_entries\":" << Load(native_counters.precompiled_entries)
             << ",\"jit_entries\":" << Load(native_counters.jit_entries)
             << ",\"precompiled_to_jit\":" << Load(native_counters.precompiled_to_jit)
             << ",\"jit_to_precompiled\":" << Load(native_counters.jit_to_precompiled)
             << ",\"last_descriptor\":\"" << Hex(dispatch_descriptor) << '"'
             << ",\"last_pc\":\"" << Hex(PC(dispatch_descriptor)) << '"'
             << ",\"bridge_entries\":" << Load(bridge_entries)
             << ",\"bridge_exits\":" << Load(bridge_exits)
             << ",\"bridge_in_flight\":" << Load(bridge_in_flight)
             << ",\"last_bridge_descriptor\":\"" << Hex(bridge_descriptor) << '"'
             << ",\"last_bridge_pc\":\"" << Hex(PC(bridge_descriptor)) << '"'
             << ",\"active\":[";
        bool first = true;
        for (const auto& slot : active_slots) {
            if (slot.occupied.load(std::memory_order_acquire) != 2) continue;
            const auto descriptor = Load(slot.descriptor);
            const auto core = slot.core.load(std::memory_order_relaxed);
            if (!first) line << ',';
            first = false;
            line << "{\"core\":" << static_cast<unsigned>(core) << ",\"descriptor\":\"" << Hex(descriptor)
                 << "\",\"pc\":\"" << Hex(PC(descriptor)) << "\"}";
        }
        line << "],\"active_untracked\":" << Load(active_untracked)
             << ",\"scalar_callback_reads\":" << Load(scalar_callback_reads)
             << ",\"scalar_callback_writes\":" << Load(scalar_callback_writes)
             << ",\"page_table_hits\":" << Load(page_table_hits)
             << ",\"page_table_fallbacks\":" << Load(page_table_fallbacks) << "}\n";
        const std::string data = line.str();
        if (std::fwrite(data.data(), 1, data.size(), file) != data.size() || std::fflush(file) != 0) return false;
#ifdef _WIN32
        return _commit(_fileno(file)) == 0;
#else
        return fsync(fileno(file)) == 0;
#endif
    } catch (...) {
        return false;
    }
}

} // namespace Dynarmic::A64::HotTier
