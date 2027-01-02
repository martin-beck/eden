// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stop_token>
#include <string_view>
#include <thread>

namespace Dynarmic::A64::HotTier {

// Worker-side output guard. A failed or truncated sidecar is never resumed.
class BoundedRouteWriter final {
public:
    using Sink = bool (*)(std::string_view, void*) noexcept;
    bool WriteLine(std::string_view line, void* context, Sink sink,
                   std::size_t limit = 16 * 1024 * 1024) noexcept;
    void Fail() noexcept { failed = true; }
    bool Stopped() const noexcept { return failed || truncated; }

private:
    std::size_t bytes{};
    bool failed{};
    bool truncated{};
};

// Diagnostic only. The worker owns all I/O; guest paths touch relaxed atomics only.
class Liveness final {
public:
    struct NativeCounters {
        std::atomic<std::uint64_t> precompiled_entries{};
        std::atomic<std::uint64_t> jit_entries{};
        std::atomic<std::uint64_t> precompiled_to_jit{};
        std::atomic<std::uint64_t> jit_to_precompiled{};
    };

    struct RouteRow {
        std::uint64_t descriptor{};
        bool precompiled{};
        std::atomic<std::uint64_t> entries{};
        std::atomic<std::uint64_t> incoming_other_tier{};
    };
    struct RouteSegment {
        static constexpr std::size_t row_limit = 2048;
        std::uint8_t core{};
        std::uint32_t id{};
        std::array<RouteRow, row_limit> rows{};
        std::atomic<std::size_t> row_count{};
        RouteRow overflow_precompiled{};
        RouteRow overflow_jit{};
    };

    static std::shared_ptr<Liveness> AcquireFromEnv() noexcept;
    ~Liveness();

    Liveness(const Liveness&) = delete;
    Liveness& operator=(const Liveness&) = delete;

    void Dispatch(std::uint64_t descriptor, bool selected) noexcept;
    std::uint8_t BridgeEnter(std::uint8_t core, std::uint64_t descriptor) noexcept;
    void BridgeExit(std::uint8_t slot) noexcept;
    void ScalarCallbackRead() noexcept;
    void ScalarCallbackWrite() noexcept;
    void PageTableHit() noexcept;
    void PageTableFallback() noexcept;
    NativeCounters& ExecutedBlocks() noexcept { return native_counters; }
    RouteSegment* NewRouteSegment(std::uint8_t core) noexcept;
    RouteRow* RegisterRouteRow(RouteSegment* segment, std::uint64_t descriptor, bool precompiled) noexcept;

private:
    explicit Liveness(const std::filesystem::path& path, const std::filesystem::path& route_path) noexcept;
    void Run(std::stop_token stop) noexcept;
    bool Snapshot(bool final) noexcept;
    bool SnapshotRoutes(bool final) noexcept;

    struct ActiveSlot {
        std::atomic<std::uint8_t> occupied{};
        std::atomic<std::uint8_t> core{};
        std::atomic<std::uint64_t> descriptor{};
    };
    static constexpr std::uint8_t untracked_slot = 0xff;
    std::FILE* file{};
    std::FILE* route_file{};
    static constexpr std::size_t route_segment_limit = 16;
    std::array<std::unique_ptr<RouteSegment>, route_segment_limit> route_segments{};
    std::atomic<std::size_t> route_segment_count{};
    std::atomic<std::uint64_t> route_segment_overflow{};
    std::mutex route_registration_mutex;
    std::uint64_t route_sequence{};
    BoundedRouteWriter route_output;
    std::uint64_t session_start_unix_ms{};
    std::uint64_t sequence{};
    std::atomic<std::uint64_t> selected_dispatches{};
    std::atomic<std::uint64_t> jit_dispatches{};
    NativeCounters native_counters{};
    std::atomic<std::uint64_t> last_descriptor{};
    std::atomic<std::uint64_t> bridge_entries{};
    std::atomic<std::uint64_t> bridge_exits{};
    std::atomic<std::uint64_t> bridge_in_flight{};
    std::atomic<std::uint64_t> last_bridge_descriptor{};
    std::array<ActiveSlot, 16> active_slots{};
    std::atomic<std::uint64_t> active_untracked{};
    std::atomic<std::uint64_t> scalar_callback_reads{};
    std::atomic<std::uint64_t> scalar_callback_writes{};
    std::atomic<std::uint64_t> page_table_hits{};
    std::atomic<std::uint64_t> page_table_fallbacks{};
    std::mutex wait_mutex;
    std::condition_variable_any wake;
    std::jthread worker;
};

} // namespace Dynarmic::A64::HotTier
