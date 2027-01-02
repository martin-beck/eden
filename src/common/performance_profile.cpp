// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "common/performance_profile.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <map>
#include <mutex>
#include <sstream>
#include <unordered_set>
#include <vector>

namespace Common::PerformanceProfile {
namespace {

constexpr std::array names{
    "jit_run", "jit_code", "jit_compile", "jit_translate", "jit_optimize", "jit_emit",
    "memory_fallback", "code_fetch", "kernel_svc", "hle_ipc", "shader_translate",
    "shader_spirv", "shader_module_driver", "pipeline_driver", "queue_submit", "gpu_wait",
    "vulkan_worker_execute",
    "opengl_prepare_draw", "opengl_pipeline_lookup", "opengl_pipeline_configure",
    "opengl_sync_state", "opengl_draw_call", "opengl_fence_wait",
    "opengl_descriptor_sync", "opengl_resolve_views", "opengl_render_targets",
    "opengl_buffers", "opengl_program_bind", "opengl_resource_bind",
    "opengl_stage_setup", "opengl_buffer_update", "opengl_geometry_bind",
    "opengl_pipeline_build_wait", "opengl_composite", "opengl_screen_blit",
    "opengl_frame_end", "opengl_swap_buffers", "opengl_buffer_finish",
    "opengl_texture_finish",
    "gpu_thread_submit", "gpu_thread_tick", "dma_step", "dma_process_commands",
    "dma_sync_wait", "dma_flush_commands", "dma_end_list", "dma_puller_method",
    "dma_puller_multi_method", "dma_method_sink", "dma_consume_sink",
    "dma_engine_method", "dma_engine_multi_method", "maxwell_process_macro",
    "maxwell_macro_execute", "macro_draw_arrays_indirect", "macro_draw_indexed_indirect",
    "macro_multi_draw_indexed_indirect_count", "macro_multi_layer_clear",
    "macro_c713c83d8f63ccf3", "macro_d7333d26e0a93ede", "macro_bind_shader",
    "macro_set_raster_bounding_box", "macro_clear_const_buffer", "macro_clear_memory",
    "macro_transform_feedback_setup", "macro_draw_indirect_byte_count", "macro_interpreter",
    "macro_multi_draw_arrays_indirect_count", "macro_dynamic_cached",
    "macro_refresh_parameters", "macro_jit_resolve_indirect", "macro_jit_program",
    "maxwell_draw_deferred", "maxwell_process_method_call",
    "maxwell_cb_multi_data", "maxwell_upload_data", "host1x_wait_host",
    "syncpoint_host_increment_latency", "nv_event_signal_latency",
};
static_assert(names.size() == static_cast<std::size_t>(Metric::Count));

constexpr std::array frame_metrics{
    Metric::GpuThreadSubmit, Metric::DmaProcessCommands, Metric::MaxwellMacroExecute,
    Metric::VulkanWorkerExecute, Metric::QueueSubmit, Metric::GpuWait,
    Metric::ShaderTranslate, Metric::PipelineDriver,
};

struct Totals {
    std::atomic<std::uint64_t> count{0};
    std::atomic<std::uint64_t> nanoseconds{0};
    std::atomic<std::uint64_t> maximum{0};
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
struct CompositeSample {
    std::uint64_t request_index;
    std::uint64_t request_delay_ns;
    std::uint64_t renderer_ns;
};
struct VulkanCompositeSnapshot {
    std::uint64_t index;
    std::uint64_t elapsed_ns;
    std::array<std::uint64_t, frame_metrics.size()> cumulative_ns;
};
struct State {
    std::atomic<bool> enabled{false};
    std::atomic<std::uint64_t> next_session{1};
    std::atomic<std::uint64_t> next_composite_index{1};
    bool started = false;
    std::array<Totals, names.size()> totals;
    std::mutex mutex;
    std::vector<CompositeSample> composites;
    std::uint64_t dropped_composites = 0;
    std::deque<VulkanCompositeSnapshot> vulkan_snapshots;
    std::uint64_t next_vulkan_snapshot_index = 1;
    std::uint64_t dropped_vulkan_snapshots = 0;
    std::chrono::steady_clock::time_point started_at;
    std::map<std::pair<std::uint64_t, std::uint64_t>, std::unique_ptr<Block>> blocks;
    std::map<std::uint64_t, std::unique_ptr<HotTransitionCounters>> transition_sessions;
    std::unordered_set<std::uint64_t> selected_descriptors;
    std::uint64_t candidate_load_base = 0;
    std::uint64_t runtime_load_base = 0;
    std::string candidate_profile_sha256;
    std::string pending_candidate_path;
    std::string candidate_status;
    std::uint32_t nro_loads = 0;
    std::filesystem::path output_path;
};

struct CandidateSelection {
    std::unordered_set<std::uint64_t> descriptors;
    std::uint64_t original_base = 0;
    std::uint64_t runtime_base = 0;
    std::string profile_sha256;
};

std::uint64_t ParseHex(const std::string& text) {
    if (text.size() < 3 || text.substr(0, 2) != "0x") throw std::invalid_argument{"Expected hex address"};
    std::uint64_t value = 0;
    const auto [end, error] = std::from_chars(text.data() + 2, text.data() + text.size(), value, 16);
    if (error != std::errc{} || end != text.data() + text.size()) throw std::invalid_argument{"Invalid hex address"};
    return value;
}

std::uint64_t ParseDecimal(const std::string& text) {
    std::uint64_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, 10);
    if (text.empty() || error != std::errc{} || end != text.data() + text.size()) {
        throw std::invalid_argument{"Invalid decimal value"};
    }
    return value;
}

bool ReadCandidates(const std::string& path, std::uint64_t runtime_base, CandidateSelection& selection) try {
    std::ifstream input{std::filesystem::u8path(path)};
    if (!input) return false;
    std::string header;
    if (!std::getline(input, header)) return false;
    std::istringstream fields{header};
    std::string magic, version, original_text, work_text, offset_text, size_text, hash, extra;
    std::size_t count = 0;
    if (!(fields >> magic >> version >> original_text >> work_text >> offset_text >> size_text >> count >> hash) ||
        fields >> extra || magic != "EDEN_A64_IR_CANDIDATES" || version != "3" ||
        count == 0 || count > 4096 || hash.size() != 64 ||
        !std::ranges::all_of(hash, [](unsigned char ch) { return (ch >= '0' && ch <= '9') ||
                                                            (ch >= 'a' && ch <= 'f'); })) return false;
    const auto original_base = ParseHex(original_text);
    const auto work = ParseDecimal(work_text), text_offset = ParseDecimal(offset_text);
    const auto text_size = ParseDecimal(size_text);
    constexpr std::uint64_t pc_mask = (std::uint64_t{1} << 56) - 1;
    constexpr std::uint64_t fpcr_flags = std::uint64_t{0x07c80000} << 37;
    if (original_base > pc_mask || runtime_base > pc_mask || (original_base & 3) != 0 ||
        (runtime_base & 3) != 0 ||
        work == 0 || text_size == 0 ||
        text_offset > pc_mask || text_size > pc_mask - text_offset) return false;
    std::unordered_set<std::uint64_t> selected;
    std::uint64_t selected_work = 0;
    for (std::size_t i = 0; i < count; ++i) {
        std::string line, pc_text, descriptor_text, executions_text, word;
        std::size_t cycles = 0;
        if (!std::getline(input, line)) return false;
        std::istringstream candidate{line};
        if (!(candidate >> pc_text >> descriptor_text >> cycles >> executions_text) ||
            cycles == 0 || cycles > 1024) return false;
        const auto pc = ParseHex(pc_text), descriptor = ParseHex(descriptor_text);
        const auto executions = ParseDecimal(executions_text);
        if (executions == 0 || pc > pc_mask || (pc & 3) != 0 || pc < original_base ||
            (descriptor & pc_mask) != pc || (descriptor & ~(pc_mask | fpcr_flags)) != 0 ||
            pc - original_base < text_offset || pc - original_base - text_offset > text_size ||
            cycles > (text_size - (pc - original_base - text_offset)) / 4 ||
            pc - original_base > pc_mask - runtime_base || executions > (work - selected_work) / cycles) return false;
        selected_work += executions * cycles;
        for (std::size_t j = 0; j < cycles; ++j) {
            if (!(candidate >> word)) return false;
            if (ParseHex(word) > std::numeric_limits<std::uint32_t>::max()) return false;
        }
        if (candidate >> extra || !selected.insert((descriptor & ~pc_mask) |
            (runtime_base + pc - original_base)).second) return false;
    }
    std::string trailing;
    while (std::getline(input, trailing)) if (!trailing.empty()) return false;
    selection = {std::move(selected), original_base, runtime_base, std::move(hash)};
    return true;
} catch (...) {
    return false;
}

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

bool Start(const std::string& output_path, const std::string& candidate_path,
           std::optional<std::uint64_t> runtime_load_base) noexcept try {
    if (output_path.empty() || (candidate_path.empty() && runtime_load_base)) {
        return false;
    }
    auto& state = GetState();
    std::scoped_lock lock{state.mutex};
    if (state.started) {
        return false;
    }
    CandidateSelection selection;
    if (!candidate_path.empty() && runtime_load_base &&
        !ReadCandidates(candidate_path, *runtime_load_base, selection)) return false;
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
    state.selected_descriptors = std::move(selection.descriptors);
    state.candidate_load_base = selection.original_base;
    state.runtime_load_base = selection.runtime_base;
    state.candidate_profile_sha256 = std::move(selection.profile_sha256);
    state.pending_candidate_path = runtime_load_base ? "" : candidate_path;
    state.candidate_status = candidate_path.empty() ? "" : (runtime_load_base ? "resolved" : "pending");
    state.started_at = std::chrono::steady_clock::now();
    state.started = true;
    state.enabled.store(true, std::memory_order_release);
    return true;
} catch (...) {
    return false;
}

bool SetCandidateLoadBase(std::uint64_t runtime_load_base) noexcept try {
    if (!Enabled()) return true;
    auto& state = GetState();
    std::scoped_lock lock{state.mutex};
    if (state.candidate_status.empty()) return true;
    if (++state.nro_loads != 1) {
        state.candidate_status = "multiple_nro_loads";
        return false;
    }
    if (state.pending_candidate_path.empty()) {
        if (state.runtime_load_base != runtime_load_base) {
            state.candidate_status = "base_mismatch";
            return false;
        }
        return true;
    }
    CandidateSelection selection;
    if (!ReadCandidates(state.pending_candidate_path, runtime_load_base, selection)) {
        state.candidate_status = "invalid_manifest";
        return false;
    }
    state.selected_descriptors = std::move(selection.descriptors);
    state.candidate_load_base = selection.original_base;
    state.runtime_load_base = selection.runtime_base;
    state.candidate_profile_sha256 = std::move(selection.profile_sha256);
    state.pending_candidate_path.clear();
    state.candidate_status = "resolved";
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
    const auto value = static_cast<std::uint64_t>(elapsed.count());
    total.count.fetch_add(1, std::memory_order_relaxed);
    total.nanoseconds.fetch_add(value, std::memory_order_relaxed);
    auto maximum = total.maximum.load(std::memory_order_relaxed);
    while (value > maximum &&
           !total.maximum.compare_exchange_weak(maximum, value, std::memory_order_relaxed)) {}
}

std::uint64_t NewCompositeIndex() noexcept {
    if (!Enabled()) return 0;
    return GetState().next_composite_index.fetch_add(1, std::memory_order_relaxed);
}

void RecordComposite(std::uint64_t request_index, std::chrono::nanoseconds request_delay,
                     std::chrono::nanoseconds renderer_time) noexcept try {
    if (!Enabled()) return;
    auto& state = GetState();
    std::scoped_lock lock{state.mutex};
    constexpr std::size_t max_samples = 4096;
    if (state.composites.size() == max_samples) {
        ++state.dropped_composites;
        return;
    }
    state.composites.push_back({request_index, static_cast<std::uint64_t>(request_delay.count()),
                                static_cast<std::uint64_t>(renderer_time.count())});
} catch (...) {
    // Profiling must not interrupt presentation.
}

void RecordVulkanCompositeSnapshot() noexcept try {
    if (!Enabled()) return;
    auto& state = GetState();
    std::scoped_lock lock{state.mutex};
    if (!state.enabled.load(std::memory_order_relaxed)) return;
    VulkanCompositeSnapshot sample{
        .index = state.next_vulkan_snapshot_index++,
        .elapsed_ns = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - state.started_at).count()),
    };
    for (std::size_t i = 0; i < frame_metrics.size(); ++i) {
        sample.cumulative_ns[i] =
            state.totals[static_cast<std::size_t>(frame_metrics[i])].nanoseconds.load(std::memory_order_relaxed);
    }
    constexpr std::size_t max_samples = 4096;
    if (state.vulkan_snapshots.size() == max_samples) {
        state.vulkan_snapshots.pop_front();
        ++state.dropped_vulkan_snapshots;
    }
    state.vulkan_snapshots.push_back(sample);
} catch (...) {
    // Profiling must not interrupt presentation.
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

HotTransitionProbe TransitionProbe(std::uint64_t session, std::uint64_t descriptor) noexcept try {
    if (!Enabled()) return {};
    auto& state = GetState();
    std::scoped_lock lock{state.mutex};
    if (state.candidate_status != "resolved") return {};
    auto& counters = state.transition_sessions[session];
    if (!counters) counters = std::make_unique<HotTransitionCounters>();
    return {counters.get(), state.selected_descriptors.contains(descriptor)};
} catch (...) {
    return {};
}

void ResetTransitionHistory(std::uint64_t session) noexcept {
    if (!Enabled()) return;
    auto& state = GetState();
    std::scoped_lock lock{state.mutex};
    if (auto it = state.transition_sessions.find(session); it != state.transition_sessions.end()) {
        it->second->previous_class = 2;
    }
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
        out << std::format("\"{}\":{{\"count\":{},\"total_ns\":{},\"max_ns\":{}}}", names[i],
                           state.totals[i].count.load(std::memory_order_relaxed),
                           state.totals[i].nanoseconds.load(std::memory_order_relaxed),
                           state.totals[i].maximum.load(std::memory_order_relaxed));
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
    out << "],\"composites\":{\"time_unit\":\"host_wall_ns\",\"dropped\":"
        << state.dropped_composites << ",\"samples\":[";
    std::ranges::sort(state.composites, {}, &CompositeSample::request_index);
    for (std::size_t i = 0; i < state.composites.size(); ++i) {
        if (i != 0) out << ',';
        const auto& sample = state.composites[i];
        out << std::format("{{\"request_index\":{},\"request_delay_ns\":{},\"renderer_ns\":{}}}",
                           sample.request_index, sample.request_delay_ns, sample.renderer_ns);
    }
    out << "]},\"vulkan_composite_snapshots\":{\"time_unit\":\"host_wall_ns\","
           "\"semantics\":\"cumulative_host_scopes_at_composite_return\",\"dropped\":"
        << state.dropped_vulkan_snapshots << ",\"samples\":[";
    for (std::size_t i = 0; i < state.vulkan_snapshots.size(); ++i) {
        if (i != 0) out << ',';
        const auto& sample = state.vulkan_snapshots[i];
        out << std::format("{{\"index\":{},\"elapsed_ns\":{},\"cumulative_ns\":{{",
                           sample.index, sample.elapsed_ns);
        for (std::size_t j = 0; j < frame_metrics.size(); ++j) {
            if (j != 0) out << ',';
            out << std::format("\"{}\":{}", names[static_cast<std::size_t>(frame_metrics[j])],
                               sample.cumulative_ns[j]);
        }
        out << "}}";
    }
    out << "]}";
    if (!state.candidate_status.empty()) {
        out << std::format(",\"selected_boundaries\":{{\"mode\":\"dynarmic_only_descriptor_proxy\",\"status\":\"{}\"",
                           state.candidate_status);
        if (state.candidate_status == "resolved") {
            HotTransitionCounters totals{};
            std::unordered_set<std::uint64_t> observed;
            for (const auto& [session, counters] : state.transition_sessions) {
                totals.selected_entries += counters->selected_entries;
                totals.other_entries += counters->other_entries;
                totals.selected_to_other += counters->selected_to_other;
                totals.other_to_selected += counters->other_to_selected;
            }
            for (const auto& [key, block] : state.blocks) {
                if (block->executions && state.selected_descriptors.contains(key.second)) observed.insert(key.second);
            }
            out << std::format(",\"candidate_profile_sha256\":\"{}\",\"candidate_load_base\":\"{:#x}\",\"runtime_load_base\":\"{:#x}\",\"selected_descriptors\":{},\"observed_selected_descriptors\":{},\"selected_entries\":{},\"other_entries\":{},\"selected_to_other\":{},\"other_to_selected\":{},\"jit_sessions\":{}",
                               state.candidate_profile_sha256, state.candidate_load_base,
                               state.runtime_load_base, state.selected_descriptors.size(), observed.size(),
                               totals.selected_entries, totals.other_entries, totals.selected_to_other,
                               totals.other_to_selected, state.transition_sessions.size());
        }
        out << '}';
    }
    out << "}\n";
    if (!out) {
        std::fprintf(stderr, "Could not finish performance profile\n");
    }
}

} // namespace Common::PerformanceProfile
