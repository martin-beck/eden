// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stop_token>
#include <thread>

namespace Dynarmic::A64::HotTier {

// Diagnostic only. The worker owns all I/O; guest paths touch relaxed atomics only.
class Liveness final {
public:
    struct NativeCounters {
        std::atomic<std::uint64_t> precompiled_entries{};
        std::atomic<std::uint64_t> jit_entries{};
        std::atomic<std::uint64_t> precompiled_to_jit{};
        std::atomic<std::uint64_t> jit_to_precompiled{};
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

private:
    explicit Liveness(const std::filesystem::path& path) noexcept;
    void Run(std::stop_token stop) noexcept;
    bool Snapshot(bool final) noexcept;

    struct ActiveSlot {
        std::atomic<std::uint8_t> occupied{};
        std::atomic<std::uint8_t> core{};
        std::atomic<std::uint64_t> descriptor{};
    };
    static constexpr std::uint8_t untracked_slot = 0xff;
    std::FILE* file{};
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
