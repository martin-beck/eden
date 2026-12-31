// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "common/performance_profile.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <map>
#include <mutex>
#include <vector>

namespace Common::PerformanceProfile {
namespace {

constexpr std::array names{
    "jit_run", "jit_code", "jit_compile", "jit_translate", "jit_optimize", "jit_emit",
    "memory_fallback", "code_fetch", "kernel_svc", "hle_ipc", "shader_translate",
    "shader_spirv", "shader_module_driver", "pipeline_driver", "queue_submit", "gpu_wait",
    "vulkan_worker_execute",
};
static_assert(names.size() == static_cast<std::size_t>(Metric::Count));

struct Totals {
    std::atomic<std::uint64_t> count{0};
    std::atomic<std::uint64_t> nanoseconds{0};
};
struct Block {
    std::uint64_t guest_pc{0};
    std::uint64_t executions{0};
    std::uint64_t compilations{0};
    std::uint64_t compile_ns{0};
    std::size_t guest_cycles{0};
    std::size_t ir_ops{0};
    std::size_t host_bytes{0};
};
struct State {
    std::atomic<bool> enabled{false};
    std::atomic<std::uint64_t> next_session{1};
    bool started = false;
    std::array<Totals, names.size()> totals;
    std::mutex mutex;
    std::map<std::pair<std::uint64_t, std::uint64_t>, std::unique_ptr<Block>> blocks;
    std::filesystem::path output_path;
};

State& GetState() {
    static State state;
    return state;
}

void WriteAtExit() {
    try {
        WriteReport();
    } catch (...) {
        std::fprintf(stderr, "Could not finish performance profile\n");
    }
}

} // namespace

bool Start(const std::string& output_path) noexcept try {
    if (output_path.empty()) {
        return false;
    }
    auto& state = GetState();
    std::scoped_lock lock{state.mutex};
    if (state.started) {
        return false;
    }
    const auto path = std::filesystem::u8path(output_path);
    std::ofstream probe{path, std::ios::trunc};
    if (!probe) {
        return false;
    }
    state.output_path = path;
    static const bool registered = std::atexit(WriteAtExit) == 0;
    if (!registered) {
        return false;
    }
    state.started = true;
    state.enabled.store(true, std::memory_order_release);
    return true;
} catch (...) {
    return false;
}

bool Enabled() noexcept {
    return GetState().enabled.load(std::memory_order_relaxed);
}

void Record(Metric metric, std::chrono::nanoseconds elapsed) noexcept {
    if (!Enabled()) {
        return;
    }
    auto& total = GetState().totals.at(static_cast<std::size_t>(metric));
    total.count.fetch_add(1, std::memory_order_relaxed);
    total.nanoseconds.fetch_add(static_cast<std::uint64_t>(elapsed.count()), std::memory_order_relaxed);
}

std::uint64_t NewJitSession() noexcept {
    return GetState().next_session.fetch_add(1, std::memory_order_relaxed);
}

std::uint64_t* BlockCounter(std::uint64_t session, std::uint64_t descriptor,
                            std::uint64_t guest_pc) noexcept try {
    if (!Enabled()) {
        return nullptr;
    }
    auto& state = GetState();
    std::scoped_lock lock{state.mutex};
    auto& block = state.blocks[{session, descriptor}];
    if (!block) {
        block = std::make_unique<Block>();
        block->guest_pc = guest_pc;
    }
    return &block->executions;
} catch (...) {
    return nullptr;
}

void RecordBlockCompilation(std::uint64_t session, std::uint64_t descriptor, std::uint64_t guest_pc,
                            std::chrono::nanoseconds elapsed, std::size_t guest_cycles,
                            std::size_t ir_ops, std::size_t host_bytes) noexcept try {
    if (!Enabled()) {
        return;
    }
    auto& state = GetState();
    std::scoped_lock lock{state.mutex};
    auto& block = state.blocks[{session, descriptor}];
    if (!block) {
        block = std::make_unique<Block>();
        block->guest_pc = guest_pc;
    }
    ++block->compilations;
    block->compile_ns += static_cast<std::uint64_t>(elapsed.count());
    block->guest_cycles = guest_cycles;
    block->ir_ops = ir_ops;
    block->host_bytes = host_bytes;
} catch (...) {
    // Profiling must never fail guest code compilation.
}

void WriteReport() {
    auto& state = GetState();
    if (!state.enabled.exchange(false, std::memory_order_acq_rel)) {
        return;
    }
    std::scoped_lock lock{state.mutex};
    std::ofstream out{state.output_path, std::ios::trunc};
    if (!out) {
        std::fprintf(stderr, "Could not write performance profile\n");
        return;
    }
    out << "{\"version\":1,\"time_unit\":\"wall_ns\",\"metrics\":{\n";
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (i != 0) {
            out << ",\n";
        }
        out << std::format("\"{}\":{{\"count\":{},\"total_ns\":{}}}", names[i],
                           state.totals[i].count.load(std::memory_order_relaxed),
                           state.totals[i].nanoseconds.load(std::memory_order_relaxed));
    }
    out << "},\"blocks\":[\n";
    std::vector<std::pair<std::pair<std::uint64_t, std::uint64_t>, const Block*>> blocks;
    blocks.reserve(state.blocks.size());
    for (const auto& [key, block] : state.blocks) {
        blocks.emplace_back(key, block.get());
    }
    std::ranges::sort(blocks, [](const auto& a, const auto& b) {
        return a.second->executions > b.second->executions;
    });
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        if (i != 0) {
            out << ",\n";
        }
        const auto [key, block] = blocks[i];
        out << std::format("{{\"jit_session\":{},\"location_descriptor\":\"{:#x}\",\"guest_pc\":\"{:#x}\",\"executions\":{},\"compilations\":{},\"compile_ns\":{},\"guest_cycles\":{},\"ir_ops\":{},\"host_bytes\":{}}}",
                           key.first, key.second, block->guest_pc, block->executions,
                           block->compilations, block->compile_ns, block->guest_cycles,
                           block->ir_ops, block->host_bytes);
    }
    out << "]}\n";
    if (!out) {
        std::fprintf(stderr, "Could not finish performance profile\n");
    }
}

} // namespace Common::PerformanceProfile
