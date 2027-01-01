// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <bit>
#include <exception>
#include <memory>

#include "dynarmic/backend/x64/llvm_hot_tier.h"
#include "dynarmic/backend/x64/llvm_hot_tier_runtime.h"

namespace Dynarmic::A64::HotTier {
namespace {

struct Bridge {
    std::shared_ptr<LLVMCompileSession> session;
    std::shared_ptr<LLVMIntegerLoop> compiled;
    const std::uint64_t* tpidrro;
};

void Execute(Jit& jit, std::int64_t& remaining, void* context) noexcept {
    const auto& bridge = *static_cast<Bridge*>(context);
    try {
        ProbeState state{};
        state.reg = jit.GetRegisters();
        state.sp = jit.GetSP();
        state.pc = jit.GetPC();
        state.nzcv = jit.GetPstate();
        // Return to Dynarmic after each block so halt and cache invalidation
        // requests are observed at the same dispatch boundary as JIT blocks.
        state.ticks = remaining > 0 ? std::min(static_cast<std::uint64_t>(remaining), bridge.compiled->cycle_count) : 0;
        state.fpcr = jit.GetFpcr();
        state.fpsr = jit.GetFpsr();
        state.tpidrro = bridge.tpidrro ? *bridge.tpidrro : 0;
        for (auto mask = bridge.compiled->vector_reads; mask; mask &= mask - 1) {
            state.vector[std::countr_zero(mask)] = jit.GetVector(std::countr_zero(mask));
        }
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
        remaining -= static_cast<std::int64_t>(state.consumed_cycles);
    } catch (...) {
        // A native entry must not silently replay a partially executed block.
        std::terminate();
    }
}

bool RequiresMemoryCallback(const IR::Block& block) {
    return std::any_of(block.instructions.begin(), block.instructions.end(), [](const IR::Inst& inst) {
        switch (inst.GetOpcode()) {
        case IR::Opcode::A64ReadMemory8:
        case IR::Opcode::A64ReadMemory16:
        case IR::Opcode::A64ReadMemory32:
        case IR::Opcode::A64ReadMemory64:
        case IR::Opcode::A64ReadMemory128:
        case IR::Opcode::A64WriteMemory8:
        case IR::Opcode::A64WriteMemory16:
        case IR::Opcode::A64WriteMemory32:
        case IR::Opcode::A64WriteMemory64:
        case IR::Opcode::A64WriteMemory128:
            return true;
        default:
            return false;
        }
    });
}

} // namespace

PreparedBatch Prepare(const std::vector<HotBlockCandidate>& candidates, std::uint64_t load_base,
                      const UserConfig& config) {
    auto blocks = std::make_shared<PrecompiledBlockSet>();
    blocks->load_base = load_base;
    if (!config.callbacks || !config.enable_cycle_counting) return {blocks, candidates.size()};
    auto session = std::make_shared<LLVMCompileSession>();
    std::size_t rejected = 0;
    for (const auto& candidate : candidates) {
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
            // Memory callbacks can throw or request a halt mid-block. Until
            // native state can be committed at that point, use Dynarmic.
            if (RequiresMemoryCallback(block)) {
                ++rejected;
                continue;
            }
            auto compiled = std::make_shared<LLVMIntegerLoop>(block, session.get());
            auto bridge = std::make_shared<Bridge>(session, std::move(compiled), config.tpidrro_el0);
            blocks->blocks.push_back({candidate, Execute, bridge.get(), std::move(bridge)});
        } catch (...) {
            ++rejected;
        }
    }
    return {std::move(blocks), rejected};
}

} // namespace Dynarmic::A64::HotTier
