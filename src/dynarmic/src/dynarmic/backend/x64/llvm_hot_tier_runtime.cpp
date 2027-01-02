// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <bit>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>

#include "dynarmic/backend/x64/llvm_hot_tier.h"
#include "dynarmic/backend/x64/hot_tier_liveness.h"
#include "dynarmic/backend/x64/llvm_hot_tier_runtime.h"

namespace Dynarmic::A64::HotTier {
namespace {

bool HasGuestMemoryWrite(const IR::Block& block) {
    return std::any_of(block.instructions.begin(), block.instructions.end(), [](const IR::Inst& inst) {
        switch (inst.GetOpcode()) {
        case IR::Opcode::A64WriteMemory8:
        case IR::Opcode::A64WriteMemory16:
        case IR::Opcode::A64WriteMemory32:
        case IR::Opcode::A64WriteMemory64:
        case IR::Opcode::A64WriteMemory128:
        case IR::Opcode::A64ExclusiveWriteMemory8:
        case IR::Opcode::A64ExclusiveWriteMemory16:
        case IR::Opcode::A64ExclusiveWriteMemory32:
        case IR::Opcode::A64ExclusiveWriteMemory64:
        case IR::Opcode::A64ExclusiveWriteMemory128:
            return true;
        default:
            return false;
        }
    });
}

struct Bridge {
    std::shared_ptr<LLVMCompileSession> session;
    std::shared_ptr<LLVMIntegerLoop> compiled;
    UserCallbacks* callbacks;
    const std::uint64_t* tpidrro;
    bool check_memory_abort;
    bool enable_cycle_counting;
    bool page_table_reads;
    std::shared_ptr<Liveness> liveness;
    std::uint64_t descriptor;
    std::uint8_t core;
};

struct CallbackContext {
    UserCallbacks* callbacks;
    Jit* jit;
    ProbeState* state;
    bool check_memory_abort;
    bool page_table_reads;
    Liveness* liveness;

    void CheckAbort() const noexcept {
        if (check_memory_abort && jit->HasHaltReason(HaltReason::MemoryAbort)) {
            state->memory_aborted = 1;
        }
    }
};

std::uint64_t ReadMemory(void* context, std::uint64_t address, std::uint64_t size) noexcept {
    const auto& bridge = *static_cast<CallbackContext*>(context);
    try {
        std::uint64_t direct{};
        if (bridge.page_table_reads && bridge.callbacks->TryReadHotTierScalar(address, static_cast<std::size_t>(size), direct)) {
            if (bridge.liveness) bridge.liveness->PageTableHit();
            bridge.CheckAbort();
            return direct;
        }
        if (bridge.liveness) {
            if (bridge.page_table_reads) bridge.liveness->PageTableFallback();
            bridge.liveness->ScalarCallbackRead();
        }
        const auto value = bridge.callbacks->MemoryRead(address, static_cast<std::size_t>(size));
        bridge.CheckAbort();
        return value;
    } catch (...) {
        std::terminate();
    }
}

void WriteMemory(void* context, std::uint64_t address, std::uint64_t value, std::uint64_t size) noexcept {
    const auto& bridge = *static_cast<CallbackContext*>(context);
    try {
        if (bridge.liveness) bridge.liveness->ScalarCallbackWrite();
        bridge.callbacks->MemoryWrite(address, value, static_cast<std::size_t>(size));
        bridge.CheckAbort();
    } catch (...) {
        std::terminate();
    }
}

void ReadMemory128(void* context, std::uint64_t address, std::uint64_t* out) noexcept {
    const auto& bridge = *static_cast<CallbackContext*>(context);
    try {
        const auto value = bridge.callbacks->MemoryRead128(address);
        out[0] = value[0];
        out[1] = value[1];
        bridge.CheckAbort();
    } catch (...) {
        std::terminate();
    }
}

void WriteMemory128(void* context, std::uint64_t address, std::uint64_t low, std::uint64_t high) noexcept {
    const auto& bridge = *static_cast<CallbackContext*>(context);
    try {
        bridge.callbacks->MemoryWrite128(address, {low, high});
        bridge.CheckAbort();
    } catch (...) {
        std::terminate();
    }
}

std::uint64_t ReadCNTPCT(void* context) noexcept {
    const auto& bridge = *static_cast<CallbackContext*>(context);
    try {
        return bridge.callbacks->GetCNTPCT();
    } catch (...) {
        std::terminate();
    }
}

void Execute(Jit& jit, std::int64_t& remaining, void* context) noexcept {
    const auto& bridge = *static_cast<Bridge*>(context);
    Liveness* const liveness = bridge.liveness.get();
    const auto active_slot = liveness ? liveness->BridgeEnter(bridge.core, bridge.descriptor) : std::uint8_t{};
    struct Exit {
        Liveness* liveness;
        std::uint8_t slot;
        ~Exit() { if (liveness) liveness->BridgeExit(slot); }
    } exit{liveness, active_slot};
    try {
        ProbeState state{};
        state.reg = jit.GetRegisters();
        state.sp = jit.GetSP();
        state.pc = jit.GetPC();
        state.nzcv = jit.GetPstate();
        // Return to Dynarmic after each block so halt and cache invalidation
        // requests are observed at the same dispatch boundary as JIT blocks.
        state.ticks = bridge.enable_cycle_counting
                          ? (remaining > 0 ? std::min(static_cast<std::uint64_t>(remaining), bridge.compiled->cycle_count) : 0)
                          : bridge.compiled->cycle_count;
        state.fpcr = jit.GetFpcr();
        state.fpsr = jit.GetFpsr();
        state.tpidrro = bridge.tpidrro ? *bridge.tpidrro : 0;
        for (auto mask = bridge.compiled->vector_reads; mask; mask &= mask - 1) {
            state.vector[std::countr_zero(mask)] = jit.GetVector(std::countr_zero(mask));
        }
        CallbackContext memory{bridge.callbacks, &jit, &state, bridge.check_memory_abort,
                               bridge.page_table_reads, liveness};
        state.memory_context = &memory;
        state.read_memory = ReadMemory;
        state.write_memory = WriteMemory;
        state.read_memory128 = ReadMemory128;
        state.write_memory128 = WriteMemory128;
        state.get_cntpct = ReadCNTPCT;
        bridge.compiled->Run(&state);
        jit.SetRegisters(state.reg);
        jit.SetSP(state.sp);
        jit.SetPC(state.pc);
        jit.SetPstate(static_cast<std::uint32_t>(state.nzcv));
        jit.SetFpcr(static_cast<std::uint32_t>(state.fpcr));
        jit.SetFpsr(static_cast<std::uint32_t>(state.fpsr));
        for (auto mask = bridge.compiled->vector_writes; mask; mask &= mask - 1) {
            jit.SetVector(std::countr_zero(mask), state.vector[std::countr_zero(mask)]);
        }
        if (state.pending_svc) {
            bridge.callbacks->CallSVC(static_cast<std::uint32_t>(state.pending_svc));
            jit.ClearExclusiveState();
        }
        if (bridge.enable_cycle_counting) remaining -= static_cast<std::int64_t>(state.consumed_cycles);
    } catch (...) {
        // A native entry must not silently replay a partially executed block.
        std::terminate();
    }
}

} // namespace

PreparedBatch Prepare(const std::vector<HotBlockCandidate>& candidates, std::uint64_t load_base,
                      const UserConfig& config) {
    auto blocks = std::make_shared<PrecompiledBlockSet>();
    blocks->load_base = load_base;
    blocks->callbacks = config.callbacks;
    blocks->tpidrro_el0 = config.tpidrro_el0;
    blocks->dczid_el0 = config.dczid_el0;
    blocks->check_halt_on_memory_access = config.check_halt_on_memory_access;
    blocks->enable_cycle_counting = config.enable_cycle_counting;
    blocks->wall_clock_cntpct = config.wall_clock_cntpct;
    if (!config.callbacks) return {blocks, candidates.size()};
    const char* page_table_reads_env = std::getenv("EDEN_A64_HOT_TIER_PAGE_TABLE_READS");
    const bool page_table_reads = page_table_reads_env && std::strcmp(page_table_reads_env, "1") == 0;
    const auto liveness = Liveness::AcquireFromEnv();
    const char* skip_writes_env = std::getenv("EDEN_A64_HOT_TIER_SKIP_WRITES");
    const bool skip_writes = skip_writes_env && std::strcmp(skip_writes_env, "1") == 0;
    if (skip_writes_env && !skip_writes && std::strcmp(skip_writes_env, "0") != 0) {
        return {blocks, candidates.size()};
    }
    std::uint32_t min_words = 0;
    if (const char* text = std::getenv("EDEN_A64_HOT_TIER_MIN_WORDS")) {
        const char* end = text + std::strlen(text);
        const auto [parsed_end, error] = std::from_chars(text, end, min_words, 10);
        // A malformed opt-in must not accidentally install the unfiltered set.
        if (error != std::errc{} || parsed_end != end || min_words == 0 || min_words > 1024) {
            return {blocks, candidates.size()};
        }
    }
    auto session = std::make_shared<LLVMCompileSession>();
    std::size_t rejected = 0;
    for (const auto& candidate : candidates) {
        if (candidate.ByteSize() / sizeof(std::uint32_t) < min_words) {
            ++rejected;
            continue;
        }
        const auto location = candidate.Validate(*config.callbacks, load_base);
        if (!location) {
            ++rejected;
            continue;
        }
        try {
            IR::Block block{*location};
            Translate(block, *location, config);
            // JIT construction and cache invalidation validate exactly this span.
            if (block.CycleCount() != candidate.ByteSize() / sizeof(std::uint32_t)) {
                ++rejected;
                continue;
            }
            Optimization::Optimize(block, config, {});
            const bool wall_clock_cntpct = config.wall_clock_cntpct && !config.enable_cycle_counting;
            if (!wall_clock_cntpct && std::any_of(block.instructions.begin(), block.instructions.end(), [](const IR::Inst& inst) {
                    return inst.GetOpcode() == IR::Opcode::A64GetCNTPCT;
                })) {
                ++rejected;
                continue;
            }
            if (SingleInstructionSvcImmediate(block)) {
                if (candidate.ByteSize() != 4) {
                    ++rejected;
                    continue;
                }
            }
            if (skip_writes && HasGuestMemoryWrite(block)) {
                ++rejected;
                continue;
            }
            const bool ordered_read = std::any_of(block.instructions.begin(), block.instructions.end(), [](const IR::Inst& inst) {
                return inst.GetOpcode() == IR::Opcode::A64ReadMemory32 &&
                       inst.GetArg(2).GetAccType() == IR::AccType::ORDERED;
            });
            auto compiled = std::make_shared<LLVMIntegerLoop>(block, session.get(), false,
                                                               config.check_halt_on_memory_access,
                                                               config.dczid_el0, nullptr, nullptr, wall_clock_cntpct);
            auto bridge = std::make_shared<Bridge>(session, std::move(compiled), config.callbacks,
                                                   config.tpidrro_el0, config.check_halt_on_memory_access,
                                                   config.enable_cycle_counting, page_table_reads && !ordered_read,
                                                   liveness, location->UniqueHash(), config.processor_id);
            blocks->blocks.push_back({candidate, Execute, bridge.get(), std::move(bridge)});
        } catch (...) {
            ++rejected;
        }
    }
    return {std::move(blocks), rejected};
}

} // namespace Dynarmic::A64::HotTier
