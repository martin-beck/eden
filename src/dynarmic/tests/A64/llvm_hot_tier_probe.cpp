// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>
#include <oaknut/oaknut.hpp>

#include <llvm-c/Analysis.h>
#include <llvm-c/Core.h>
#include <llvm-c/LLJIT.h>
#include <llvm-c/Target.h>
#include <llvm-c/Transforms/PassBuilder.h>

#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/translate/a64_translate.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/common/fp/fpsr.h"
#include "dynarmic/common/fp/info.h"
#include "dynarmic/common/fp/util.h"
#include "dynarmic/common/fp/op/FPMulAdd.h"
#include "dynarmic/common/fp/op/FPConvert.h"
#include "dynarmic/common/fp/op/FPToFixed.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/A64/hot_block_manifest.h"
#include "dynarmic/interface/A64/precompiled_blocks.h"
#include "dynarmic/ir/acc_type.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/cond.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opt_passes.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/backend/x64/llvm_hot_tier.h"
#include "dynarmic/backend/x64/llvm_hot_tier_runtime.h"
#include "dynarmic/tests/A64/testenv.h"

using namespace Dynarmic;

namespace {

struct RecordingA64TestEnv : A64TestEnv {
    A64::Jit* svc_jit{};
    bool contaminate_host_fp = false;
    bool record_memory = true;
    struct Event {
        char kind;
        std::uint64_t address;
        std::uint64_t value;
        std::size_t size;
        bool operator==(const Event&) const = default;
    };
    std::vector<Event> events;
    std::vector<std::pair<std::uint64_t, std::size_t>> reads;
    struct Write {
        std::uint64_t address;
        std::uint64_t value;
        std::size_t size;
        bool operator==(const Write&) const = default;
    };
    std::vector<Write> writes;

    std::uint64_t MemoryRead(std::uint64_t vaddr, std::size_t size) override {
        if (record_memory) {
            events.push_back({'r', vaddr, 0, size});
            reads.emplace_back(vaddr, size);
        }
        return A64TestEnv::MemoryRead(vaddr, size);
    }

    void MemoryWrite(std::uint64_t vaddr, std::uint64_t value, std::size_t size) override {
        if (record_memory) {
            events.push_back({'w', vaddr, value, size});
            writes.push_back({vaddr, value, size});
        }
        A64TestEnv::MemoryWrite(vaddr, value, size);
        if (contaminate_host_fp) _mm_setcsr(_mm_getcsr() | 0x20);
    }

    void CallSVC(std::uint32_t immediate) override {
        ASSERT(svc_jit);
        events.push_back({'s', svc_jit->GetPC(), immediate, 0});
        svc_jit->HaltExecution(HaltReason::UserDefined1);
    }
};

struct Trace128Env : RecordingA64TestEnv {
    struct VectorWrite {
        std::uint64_t address;
        std::uint64_t low;
        std::uint64_t high;
        bool operator==(const VectorWrite&) const = default;
    };
    std::vector<VectorWrite> vector_writes;
    A64::Jit* jit{};
    std::size_t halt_after{};
    HaltReason halt_reason{HaltReason::MemoryAbort};

    void MemoryWrite128(std::uint64_t address, Vector value) override {
        vector_writes.push_back({address, value[0], value[1]});
        A64TestEnv::MemoryWrite128(address, value);
        if (jit && halt_after == vector_writes.size()) jit->HaltExecution(halt_reason);
    }
};

struct MappedProbeEnv : RecordingA64TestEnv {
    static constexpr std::uint64_t start = 0x1000;
    std::array<std::uint8_t, 4096> mapped{};
    std::size_t mapped_reads{};
    std::size_t mapped_writes{};

    bool Contains(std::uint64_t address, std::size_t size) const {
        return address >= start && size <= mapped.size() && address - start <= mapped.size() - size;
    }

    std::uint64_t MemoryRead(std::uint64_t address, std::size_t size) override {
        if (!Contains(address, size)) return RecordingA64TestEnv::MemoryRead(address, size);
        ++mapped_reads;
        std::uint64_t result = 0;
        for (std::size_t i = 0; i < size; ++i) result |= std::uint64_t{mapped[address - start + i]} << (i * 8);
        return result;
    }

    void MemoryWrite(std::uint64_t address, std::uint64_t value, std::size_t size) override {
        if (!Contains(address, size)) return RecordingA64TestEnv::MemoryWrite(address, value, size);
        ++mapped_writes;
        for (std::size_t i = 0; i < size; ++i) mapped[address - start + i] = static_cast<std::uint8_t>(value >> (i * 8));
    }
};

std::uint64_t ProbeMemoryRead(void* context, std::uint64_t address, std::uint64_t size) {
    ScopedProbeHostMxcsr host_fp;
    return static_cast<RecordingA64TestEnv*>(context)->MemoryRead(address, static_cast<std::size_t>(size));
}

void ProbeMemoryWrite(void* context, std::uint64_t address, std::uint64_t value, std::uint64_t size) {
    ScopedProbeHostMxcsr host_fp;
    static_cast<RecordingA64TestEnv*>(context)->MemoryWrite(address, value, static_cast<std::size_t>(size));
}

void ProbeMemoryRead128(void* context, std::uint64_t address, std::uint64_t* out) {
    ScopedProbeHostMxcsr host_fp;
    const auto value = static_cast<RecordingA64TestEnv*>(context)->MemoryRead128(address);
    out[0] = value[0];
    out[1] = value[1];
}

void ProbeMemoryWrite128(void* context, std::uint64_t address, std::uint64_t low, std::uint64_t high) {
    ScopedProbeHostMxcsr host_fp;
    static_cast<RecordingA64TestEnv*>(context)->MemoryWrite128(address, {low, high});
}

IR::Block MakeLoop(A64TestEnv& env, A64::UserConfig& config, std::vector<std::uint32_t> code) {
    env.code_mem = std::move(code);
    config.callbacks = &env;
    const A64::LocationDescriptor location{0, {}};
    IR::Block block{location};
    A64::Translate(block, location, config);
    Optimization::Optimize(block, config, {});
    return block;
}

struct PreparedProbeBridge {
    std::shared_ptr<LLVMCompileSession> session;
    std::shared_ptr<LLVMIntegerLoop> compiled;
    RecordingA64TestEnv* memory{};
    std::uint64_t tpidrro{};
    std::uint64_t entries{};
    bool copy_all_vectors{};
};

struct CountedPreparedBlock {
    void (*execute)(A64::Jit&, std::int64_t&, void*) noexcept{};
    void* context{};
    std::uint64_t hits{};
};

void ExecuteCountedPreparedBlock(A64::Jit& jit, std::int64_t& remaining, void* context) noexcept {
    auto& block = *static_cast<CountedPreparedBlock*>(context);
    ++block.hits;
    block.execute(jit, remaining, block.context);
}

void ExecutePreparedProbe(A64::Jit& jit, std::int64_t& remaining, void* context) noexcept {
    auto& bridge = *static_cast<PreparedProbeBridge*>(context);
    ++bridge.entries;
    if (bridge.entries > 8) {
        jit.HaltExecution(HaltReason::UserDefined1);
        return;
    }
    ProbeState state{};
    state.reg = jit.GetRegisters();
    state.sp = jit.GetSP();
    state.pc = jit.GetPC();
    state.nzcv = jit.GetPstate();
    state.ticks = remaining > 0 ? static_cast<std::uint64_t>(remaining) : 0;
    state.fpcr = jit.GetFpcr();
    state.fpsr = jit.GetFpsr();
    state.tpidrro = bridge.tpidrro;
    if (bridge.copy_all_vectors) {
        for (std::size_t i = 0; i < state.vector.size(); ++i) state.vector[i] = jit.GetVector(i);
    } else {
        for (auto mask = bridge.compiled->vector_reads; mask; mask &= mask - 1) {
            const auto i = std::countr_zero(mask);
            state.vector[i] = jit.GetVector(i);
        }
    }
    if (bridge.memory) {
        state.memory_context = bridge.memory;
        state.read_memory = ProbeMemoryRead;
        state.write_memory = ProbeMemoryWrite;
        state.read_memory128 = ProbeMemoryRead128;
        state.write_memory128 = ProbeMemoryWrite128;
    }
    bridge.compiled->Run(&state);
    jit.SetRegisters(state.reg);
    jit.SetSP(state.sp);
    jit.SetPC(state.pc);
    jit.SetPstate(static_cast<std::uint32_t>(state.nzcv));
    jit.SetFpcr(static_cast<std::uint32_t>(state.fpcr));
    jit.SetFpsr(static_cast<std::uint32_t>(state.fpsr));
    if (bridge.copy_all_vectors) {
        for (std::size_t i = 0; i < state.vector.size(); ++i) jit.SetVector(i, state.vector[i]);
    } else {
        for (auto mask = bridge.compiled->vector_writes; mask; mask &= mask - 1) {
            const auto i = std::countr_zero(mask);
            jit.SetVector(i, state.vector[i]);
        }
    }
    remaining -= static_cast<std::int64_t>(state.consumed_cycles);
}

} // namespace

TEST_CASE("A64: LLVM allowlisted SVC has exact one-instruction terminal", "[a64][llvm-probe][hot-block]") {
    const auto translate = [](std::uint64_t pc, std::vector<std::uint32_t> words, bool step = false) {
        A64TestEnv env;
        env.code_mem_start_address = pc;
        env.code_mem = std::move(words);
        A64::UserConfig config{};
        config.callbacks = &env;
        const A64::LocationDescriptor location{pc, FP::FPCR{}, step};
        IR::Block block{location};
        A64::Translate(block, location, config);
        Optimization::Optimize(block, config, {});
        return block;
    };
    for (const auto& [pc, word, immediate] : {
             std::tuple{0x8034cab8ULL, 0xd4000421U, 0x21U},
             std::tuple{0x8034cac8ULL, 0xd40004e1U, 0x27U}}) {
        auto block = translate(pc, {word});
        REQUIRE(SingleInstructionSvcImmediate(block) == immediate);
        REQUIRE(SupportedOperations(block));
        REQUIRE(SupportedTerminal(block));
        LLVMIntegerLoop compiled{block};
        ProbeState state{};
        state.pc = pc;
        state.ticks = 1;
        state.reg[0] = 0x123456789abcdef0ULL;
        compiled.Run(&state);
        REQUIRE(state.pending_svc == immediate);
        REQUIRE(state.pc == pc + 4);
        REQUIRE(state.consumed_cycles == 1);
        REQUIRE(state.ticks == 0);
        REQUIRE(state.reg[0] == 0x123456789abcdef0ULL);

        auto wrong_imm = translate(pc, {0xd4000461}); // SVC #0x23 is not allowlisted.
        REQUIRE_FALSE(SupportedTerminal(wrong_imm));
        auto rebased = translate(pc + 0x100000, {word});
        REQUIRE(SingleInstructionSvcImmediate(rebased) == immediate);
        auto prefixed = translate(pc, {0x91000400, word}); // ADD; SVC.
        REQUIRE_FALSE(SupportedTerminal(prefixed));
        auto single_step = translate(pc, {word}, true);
        REQUIRE_FALSE(SupportedTerminal(single_step));
    }
}

TEST_CASE("A64: shared LLVM preparation enters the JIT", "[a64][llvm-probe][hot-block]") {
    A64TestEnv native_env;
    native_env.code_mem = {0x91000400, 0x17ffffff}; // add x0, x0, #1; b to PC 0
    A64::UserConfig native_config{};
    native_config.callbacks = &native_env;
    auto candidate = A64::HotBlockCandidate::FromProfile(0, 0, 0, 0, 8, native_env.code_mem);
    REQUIRE(candidate);
    const auto prepared = A64::HotTier::Prepare({*candidate}, 0, native_config);
    REQUIRE(prepared.rejected == 0);
    REQUIRE(prepared.blocks->blocks.size() == 1);
    native_config.precompiled_blocks = prepared.blocks;
    A64::Jit native{native_config};
    native.SetPC(0);
    native_env.ticks_left = 8;
    native.Run();

    A64TestEnv baseline_env;
    baseline_env.code_mem = native_env.code_mem;
    A64::UserConfig baseline_config{};
    baseline_config.callbacks = &baseline_env;
    A64::Jit baseline{baseline_config};
    baseline.SetPC(0);
    baseline_env.ticks_left = 8;
    baseline.Run();
    REQUIRE(native.GetRegisters() == baseline.GetRegisters());
    REQUIRE(native.GetPC() == baseline.GetPC());
    REQUIRE(native_env.ticks_left == baseline_env.ticks_left);
    REQUIRE(native.GetRegister(0) == 4);
}

TEST_CASE("A64: prepared memory load and store match Dynarmic", "[a64][llvm-probe][hot-block]") {
    RecordingA64TestEnv native_env;
    native_env.code_mem = {
        0xf9400020, // ldr x0, [x1]
        0x91000400, // add x0, x0, #1
        0xf9000020, // str x0, [x1]
        0x17fffffd, // b to PC 0
    };
    A64::UserConfig native_config{};
    native_config.callbacks = &native_env;
    native_config.check_halt_on_memory_access = true;
    auto candidate = A64::HotBlockCandidate::FromProfile(0, 0, 0, 0, 16, native_env.code_mem);
    REQUIRE(candidate);
    const auto prepared = A64::HotTier::Prepare({*candidate}, 0, native_config);
    REQUIRE(prepared.rejected == 0);
    REQUIRE(prepared.blocks->blocks.size() == 1);
    native_config.precompiled_blocks = prepared.blocks;
    A64::Jit native{native_config};
    native.SetPC(0);
    native.SetRegister(1, 0x1000);
    native_env.modified_memory[0x1000] = 7;
    native_env.ticks_left = 8;
    const auto native_reason = native.Run();

    RecordingA64TestEnv baseline_env;
    baseline_env.code_mem = native_env.code_mem;
    baseline_env.modified_memory[0x1000] = 7;
    A64::UserConfig baseline_config{};
    baseline_config.callbacks = &baseline_env;
    baseline_config.check_halt_on_memory_access = true;
    A64::Jit baseline{baseline_config};
    baseline.SetPC(0);
    baseline.SetRegister(1, 0x1000);
    baseline_env.ticks_left = 8;
    const auto baseline_reason = baseline.Run();
    REQUIRE(native_reason == baseline_reason);
    REQUIRE(native.GetRegisters() == baseline.GetRegisters());
    REQUIRE(native.GetPC() == baseline.GetPC());
    REQUIRE(native_env.ticks_left == baseline_env.ticks_left);
    REQUIRE(native_env.modified_memory == baseline_env.modified_memory);
    REQUIRE(native_env.events == baseline_env.events);
}

TEST_CASE("A64: prepared 128-bit memory matches Dynarmic", "[a64][llvm-probe][hot-block]") {
    RecordingA64TestEnv native_env;
    native_env.code_mem = {0x3dc00020, 0x3d800040, 0x17fffffe}; // ldr q0, [x1]; str q0, [x2]; b to 0
    A64::UserConfig native_config{};
    native_config.callbacks = &native_env;
    native_config.check_halt_on_memory_access = true;
    auto candidate = A64::HotBlockCandidate::FromProfile(0, 0, 0, 0, 12, native_env.code_mem);
    REQUIRE(candidate);
    const auto prepared = A64::HotTier::Prepare({*candidate}, 0, native_config);
    REQUIRE(prepared.rejected == 0);
    REQUIRE(prepared.blocks->blocks.size() == 1);
    native_config.precompiled_blocks = prepared.blocks;
    A64::Jit native{native_config};
    native.SetPC(0);
    native.SetRegister(1, 0x1000);
    native.SetRegister(2, 0x2000);
    for (std::uint64_t i = 0; i < 16; ++i) native_env.modified_memory[0x1000 + i] = i * 7;
    native_env.ticks_left = 3;
    const auto native_reason = native.Run();

    RecordingA64TestEnv baseline_env;
    baseline_env.code_mem = native_env.code_mem;
    for (std::uint64_t i = 0; i < 16; ++i) baseline_env.modified_memory[0x1000 + i] = i * 7;
    A64::UserConfig baseline_config{};
    baseline_config.callbacks = &baseline_env;
    baseline_config.check_halt_on_memory_access = true;
    A64::Jit baseline{baseline_config};
    baseline.SetPC(0);
    baseline.SetRegister(1, 0x1000);
    baseline.SetRegister(2, 0x2000);
    baseline_env.ticks_left = 3;
    const auto baseline_reason = baseline.Run();
    REQUIRE(native_reason == baseline_reason);
    REQUIRE(native.GetRegisters() == baseline.GetRegisters());
    REQUIRE(native.GetVector(0) == baseline.GetVector(0));
    REQUIRE(native.GetPC() == baseline.GetPC());
    REQUIRE(native_env.ticks_left == baseline_env.ticks_left);
    REQUIRE(native_env.modified_memory == baseline_env.modified_memory);
    REQUIRE(native_env.events == baseline_env.events);
}

TEST_CASE("A64: prepared memory abort stops before later instructions", "[a64][llvm-probe][hot-block]") {
    struct AbortEnv : RecordingA64TestEnv {
        A64::Jit* jit{};
        std::uint64_t MemoryRead(std::uint64_t address, std::size_t size) override {
            const auto value = RecordingA64TestEnv::MemoryRead(address, size);
            jit->HaltExecution(HaltReason::MemoryAbort);
            return value;
        }
    } native_env, baseline_env;
    native_env.code_mem = {0x91000400, 0xf9400022, 0x91000463, 0x17fffffd};
    baseline_env.code_mem = native_env.code_mem;
    A64::UserConfig native_config{};
    native_config.callbacks = &native_env;
    native_config.check_halt_on_memory_access = true;
    auto candidate = A64::HotBlockCandidate::FromProfile(0, 0, 0, 0, 16, native_env.code_mem);
    REQUIRE(candidate);
    const auto prepared = A64::HotTier::Prepare({*candidate}, 0, native_config);
    REQUIRE(prepared.rejected == 0);
    REQUIRE(prepared.blocks->blocks.size() == 1);
    native_config.precompiled_blocks = prepared.blocks;
    A64::Jit native{native_config};
    native_env.jit = &native;
    native.SetPC(0);
    native.SetRegister(1, 0x1000);
    native_env.ticks_left = 10;
    const auto native_reason = native.Run();

    A64::UserConfig baseline_config{};
    baseline_config.callbacks = &baseline_env;
    baseline_config.check_halt_on_memory_access = true;
    A64::Jit baseline{baseline_config};
    baseline_env.jit = &baseline;
    baseline.SetPC(0);
    baseline.SetRegister(1, 0x1000);
    baseline_env.ticks_left = 10;
    const auto baseline_reason = baseline.Run();
    REQUIRE(native_reason == baseline_reason);
    REQUIRE(native_reason == HaltReason::MemoryAbort);
    REQUIRE(native.GetRegisters() == baseline.GetRegisters());
    REQUIRE(native.GetPC() == baseline.GetPC());
    REQUIRE(native_env.ticks_left == baseline_env.ticks_left);
    REQUIRE(native_env.events == baseline_env.events);
}

TEST_CASE("A64: prepared memory write abort preserves callback effects", "[a64][llvm-probe][hot-block]") {
    struct AbortWriteEnv : RecordingA64TestEnv {
        A64::Jit* jit{};
        void MemoryWrite(std::uint64_t address, std::uint64_t value, std::size_t size) override {
            RecordingA64TestEnv::MemoryWrite(address, value, size);
            jit->HaltExecution(HaltReason::MemoryAbort);
        }
    } native_env, baseline_env;
    native_env.code_mem = {0x91000400, 0xf9000020, 0x91000463, 0x17fffffd};
    baseline_env.code_mem = native_env.code_mem;
    A64::UserConfig native_config{};
    native_config.callbacks = &native_env;
    native_config.check_halt_on_memory_access = true;
    auto candidate = A64::HotBlockCandidate::FromProfile(0, 0, 0, 0, 16, native_env.code_mem);
    REQUIRE(candidate);
    const auto prepared = A64::HotTier::Prepare({*candidate}, 0, native_config);
    REQUIRE(prepared.rejected == 0);
    native_config.precompiled_blocks = prepared.blocks;
    A64::Jit native{native_config};
    native_env.jit = &native;
    native.SetPC(0);
    native.SetRegister(1, 0x1000);
    native_env.ticks_left = 10;
    const auto native_reason = native.Run();

    A64::UserConfig baseline_config{};
    baseline_config.callbacks = &baseline_env;
    baseline_config.check_halt_on_memory_access = true;
    A64::Jit baseline{baseline_config};
    baseline_env.jit = &baseline;
    baseline.SetPC(0);
    baseline.SetRegister(1, 0x1000);
    baseline_env.ticks_left = 10;
    const auto baseline_reason = baseline.Run();
    REQUIRE(native_reason == baseline_reason);
    REQUIRE(native_reason == HaltReason::MemoryAbort);
    REQUIRE(native.GetRegisters() == baseline.GetRegisters());
    REQUIRE(native.GetPC() == baseline.GetPC());
    REQUIRE(native_env.ticks_left == baseline_env.ticks_left);
    REQUIRE(native_env.modified_memory == baseline_env.modified_memory);
    REQUIRE(native_env.events == baseline_env.events);
}

TEST_CASE("A64: prepared memory rejects another callback address space", "[a64][llvm-probe][hot-block]") {
    RecordingA64TestEnv preparing_env, installing_env;
    preparing_env.code_mem = {0xf9400020, 0x17ffffff}; // ldr x0, [x1]; b to 0
    installing_env.code_mem = preparing_env.code_mem;
    preparing_env.modified_memory[0x1000] = 7;
    installing_env.modified_memory[0x1000] = 42;
    A64::UserConfig config{};
    config.callbacks = &preparing_env;
    const auto candidate = A64::HotBlockCandidate::FromProfile(0, 0, 0, 0, 8, preparing_env.code_mem);
    REQUIRE(candidate);
    const auto prepared = A64::HotTier::Prepare({*candidate}, 0, config);
    REQUIRE(prepared.rejected == 0);
    config.callbacks = &installing_env;
    config.precompiled_blocks = prepared.blocks;
    A64::Jit jit{config};
    jit.SetPC(0);
    jit.SetRegister(1, 0x1000);
    installing_env.ticks_left = 2;
    REQUIRE(!jit.Run());
    REQUIRE((jit.GetRegister(0) & 0xffU) == 42);
    REQUIRE(preparing_env.events.empty());
    REQUIRE_FALSE(installing_env.events.empty());
}

TEST_CASE("A64: prepared memory callbacks observe guest FP rounding", "[a64][llvm-probe][hot-block]") {
    struct FpEnv : RecordingA64TestEnv {
        std::uint32_t callback_mxcsr{};
        std::uint64_t MemoryRead(std::uint64_t address, std::size_t size) override {
            callback_mxcsr = _mm_getcsr();
            return RecordingA64TestEnv::MemoryRead(address, size);
        }
    } native_env, baseline_env;
    native_env.code_mem = {0xf9400020, 0x17ffffff};
    baseline_env.code_mem = native_env.code_mem;
    A64::UserConfig native_config{};
    native_config.callbacks = &native_env;
    const auto candidate = A64::HotBlockCandidate::FromProfile(0, 0, 0, 0, 8, native_env.code_mem);
    REQUIRE(candidate);
    const auto prepared = A64::HotTier::Prepare({*candidate}, 0, native_config);
    REQUIRE(prepared.rejected == 0);
    native_config.precompiled_blocks = prepared.blocks;
    A64::Jit native{native_config};
    A64::UserConfig baseline_config{};
    baseline_config.callbacks = &baseline_env;
    A64::Jit baseline{baseline_config};
    for (auto* jit : {&native, &baseline}) {
        jit->SetPC(0);
        jit->SetRegister(1, 0x1000);
        jit->SetFpcr(1U << 22);
    }
    native_env.ticks_left = 2;
    baseline_env.ticks_left = 2;
    REQUIRE(!native.Run());
    REQUIRE(!baseline.Run());
    REQUIRE(native_env.callback_mxcsr != 0);
    REQUIRE((native_env.callback_mxcsr & 0x6000U) == 0x4000U);
    REQUIRE((native_env.callback_mxcsr & 0x6000U) == (baseline_env.callback_mxcsr & 0x6000U));
    REQUIRE(native.GetRegisters() == baseline.GetRegisters());
    REQUIRE(native.GetFpsr() == baseline.GetFpsr());
}

TEST_CASE("A64: prepared entry rejects changed system-register and abort configuration", "[a64][llvm-probe][hot-block]") {
    RecordingA64TestEnv env;
    env.code_mem = {0xd53bd060, 0x17ffffff}; // mrs x0, tpidrro_el0; b to 0
    std::uint64_t preparing_tpidrro = 0x1234;
    std::uint64_t installing_tpidrro = 0x5678;
    A64::UserConfig config{};
    config.callbacks = &env;
    config.tpidrro_el0 = &preparing_tpidrro;
    config.check_halt_on_memory_access = true;
    const auto candidate = A64::HotBlockCandidate::FromProfile(0, 0, 0, 0, 8, env.code_mem);
    REQUIRE(candidate);
    const auto prepared = A64::HotTier::Prepare({*candidate}, 0, config);
    REQUIRE(prepared.rejected == 0);
    auto counted = std::make_shared<A64::PrecompiledBlockSet>(*prepared.blocks);
    CountedPreparedBlock counter{counted->blocks[0].execute, counted->blocks[0].context, 0};
    counted->blocks[0].execute = ExecuteCountedPreparedBlock;
    counted->blocks[0].context = &counter;
    config.precompiled_blocks = counted;

    config.tpidrro_el0 = &installing_tpidrro;
    A64::Jit changed_tpidrro{config};
    changed_tpidrro.SetPC(0);
    env.ticks_left = 2;
    REQUIRE(!changed_tpidrro.Run());
    REQUIRE(changed_tpidrro.GetRegister(0) == installing_tpidrro);
    REQUIRE(counter.hits == 0);

    config.tpidrro_el0 = &preparing_tpidrro;
    config.check_halt_on_memory_access = false;
    A64::Jit changed_abort{config};
    changed_abort.SetPC(0);
    env.ticks_left = 2;
    REQUIRE(!changed_abort.Run());
    REQUIRE(counter.hits == 0);
}

TEST_CASE("A64: prepared wall-clock block observes halt without cycle callbacks", "[a64][llvm-probe][hot-block]") {
    struct WallClockEnv : RecordingA64TestEnv {
        A64::Jit* jit{};
        std::size_t tick_calls{};
        std::size_t reads{};
        std::uint64_t MemoryRead(std::uint64_t address, std::size_t size) override {
            ++reads;
            const auto value = RecordingA64TestEnv::MemoryRead(address, size);
            jit->HaltExecution(HaltReason::UserDefined1);
            return value;
        }
        void AddTicks(std::uint64_t) override { ++tick_calls; }
        std::uint64_t GetTicksRemaining() override { ++tick_calls; return 100; }
    } native_env, baseline_env;
    native_env.code_mem = {0xf9400020, 0x17ffffff}; // ldr x0, [x1]; b to 0
    baseline_env.code_mem = native_env.code_mem;
    A64::UserConfig config{};
    config.callbacks = &native_env;
    config.enable_cycle_counting = false;
    config.wall_clock_cntpct = true;
    const auto candidate = A64::HotBlockCandidate::FromProfile(0, 0, 0, 0, 8, native_env.code_mem);
    REQUIRE(candidate);
    const auto prepared = A64::HotTier::Prepare({*candidate}, 0, config);
    REQUIRE(prepared.rejected == 0);
    auto counted = std::make_shared<A64::PrecompiledBlockSet>(*prepared.blocks);
    CountedPreparedBlock counter{counted->blocks[0].execute, counted->blocks[0].context, 0};
    counted->blocks[0].execute = ExecuteCountedPreparedBlock;
    counted->blocks[0].context = &counter;
    config.precompiled_blocks = counted;
    A64::Jit native{config};
    native_env.jit = &native;

    config.callbacks = &baseline_env;
    config.precompiled_blocks.reset();
    config.optimizations &= ~(OptimizationFlag::BlockLinking | OptimizationFlag::FastDispatch |
                              OptimizationFlag::ReturnStackBuffer);
    A64::Jit baseline{config};
    baseline_env.jit = &baseline;
    for (auto* jit : {&native, &baseline}) {
        jit->SetPC(0);
        jit->SetRegister(1, 0x1000);
    }
    REQUIRE(native.Run() == HaltReason::UserDefined1);
    REQUIRE(baseline.Run() == HaltReason::UserDefined1);
    REQUIRE(counter.hits == 1);
    REQUIRE(native_env.reads > 0);
    REQUIRE(native_env.reads == baseline_env.reads);
    REQUIRE(native_env.tick_calls == 0);
    REQUIRE(baseline_env.tick_calls == 0);
    REQUIRE(native.GetPC() == baseline.GetPC());
    REQUIRE(native.GetRegisters() == baseline.GetRegisters());
}

TEST_CASE("A64: prepared FP and integer countdown matches Dynarmic", "[a64][llvm-probe][hot-block]") {
    A64TestEnv native_env;
    native_env.code_mem = {
        0xd1000484, // sub x4, x4, #1
        0x1e622820, // fadd d0, d1, d2
        0xb5ffffc4, // cbnz x4, start
    };
    A64::UserConfig native_config{};
    native_config.callbacks = &native_env;
    auto candidate = A64::HotBlockCandidate::FromProfile(0, 0, 0, 0, 12, native_env.code_mem);
    REQUIRE(candidate);
    const auto prepared = A64::HotTier::Prepare({*candidate}, 0, native_config);
    REQUIRE(prepared.rejected == 0);
    REQUIRE(prepared.blocks->blocks.size() == 1);
    native_config.precompiled_blocks = prepared.blocks;
    A64::Jit native{native_config};

    A64TestEnv baseline_env;
    baseline_env.code_mem = native_env.code_mem;
    A64::UserConfig baseline_config{};
    baseline_config.callbacks = &baseline_env;
    A64::Jit baseline{baseline_config};
    constexpr std::array values{
        std::array<std::uint64_t, 2>{0x3ff0000000000000ULL, 0x4000000000000000ULL},
        std::array<std::uint64_t, 2>{0x7ff0000000000001ULL, 0x3ff0000000000000ULL},
        std::array<std::uint64_t, 2>{0x7fefffffffffffffULL, 0x7fefffffffffffffULL},
        std::array<std::uint64_t, 2>{0x0000000000000001ULL, 0x0010000000000000ULL},
    };
    for (std::size_t trial = 0; trial < values.size(); ++trial) {
        native.Reset();
        baseline.Reset();
        const auto count = static_cast<std::uint64_t>(trial + 1);
        const auto budget = count * 3;
        for (auto* jit : {&native, &baseline}) {
            jit->SetPC(0);
            jit->SetRegister(4, count);
            jit->SetVector(1, {values[trial][0], 0});
            jit->SetVector(2, {values[trial][1], 0});
        }
        native_env.ticks_left = budget;
        baseline_env.ticks_left = budget;
        native.Run();
        baseline.Run();
        INFO("trial=" << trial);
        REQUIRE(native.GetRegisters() == baseline.GetRegisters());
        REQUIRE(native.GetPC() == baseline.GetPC());
        REQUIRE(native.GetVector(0) == baseline.GetVector(0));
        REQUIRE(native.GetFpsr() == baseline.GetFpsr());
        REQUIRE(native_env.ticks_left == baseline_env.ticks_left);
    }
}

TEST_CASE("A64: native preparation validates the entire translated span", "[a64][llvm-probe][hot-block]") {
    A64TestEnv env;
    env.code_mem = {0x91000400, 0x17ffffff}; // add x0, x0, #1; b to PC 0
    A64::UserConfig config{};
    config.callbacks = &env;
    auto short_candidate = A64::HotBlockCandidate::FromProfile(0, 0, 0, 0, 8, {env.code_mem[0]});
    REQUIRE(short_candidate);
    const auto prepared = A64::HotTier::Prepare({*short_candidate}, 0, config);
    REQUIRE(prepared.rejected == 1);
    REQUIRE(prepared.blocks->blocks.empty());
}

TEST_CASE("A64: LLVM census rejects invalid text spans", "[a64][llvm-probe]") {
    REQUIRE(TextSpanFits(0x1040, 0x1000, 0x40, 0x10, 4));
    REQUIRE_FALSE(TextSpanFits(0x103c, 0x1000, 0x40, 0x10, 1));
    REQUIRE_FALSE(TextSpanFits(0x1044, 0x1000, 0x40, 0x10, 4));
    REQUIRE_FALSE(TextSpanFits(0x1040, 0x1000, 0x40, 0x10, 0));
    REQUIRE_FALSE(TextSpanFits(std::numeric_limits<std::uint64_t>::max(), 0x1000, 0x40, 0x10, 4));
    REQUIRE_FALSE(TextSpanFits(0x1040, std::numeric_limits<std::uint64_t>::max(), 0x40, 0x10, 1));
    REQUIRE(ManifestChecksum("abc") == 0xe71fa2190541574bULL);
    REQUIRE(ManifestChecksum("abd") != ManifestChecksum("abc"));
}

TEST_CASE("A64: LLVM compilation session retains distinct native entries", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {0x91000400, 0x14000000}); // ADD X0, X0, #1; B .
    LLVMCompileSession session;
    LLVMIntegerLoop first{block, &session};
    LLVMIntegerLoop second{block, &session};
    REQUIRE(first.entry != second.entry);
    for (const auto* probe : {&first, &second}) {
        ProbeState state{};
        state.reg[0] = 41;
        state.ticks = block.CycleCount();
        probe->Run(&state);
        REQUIRE(state.reg[0] == 42);
        REQUIRE(state.ticks == 0);
        REQUIRE(state.pc == 4);
    }
}

TEST_CASE("A64: pre-run LLVM integer block enters Dynarmic dispatcher", "[a64][llvm-probe][hot-block]") {
    struct CountingEnv : RecordingA64TestEnv {
        std::uint64_t total_ticks{};
        void AddTicks(std::uint64_t ticks) override {
            total_ticks += ticks;
            RecordingA64TestEnv::AddTicks(ticks);
        }
    } env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {0x91000400, 0x14000002, 0xd503201f, 0x91000800, 0x17fffffc};
    // Hot ADD +1 / B -> baseline ADD +2 / B -> hot.
    A64::UserConfig config{};
    config.callbacks = &env;
    const A64::LocationDescriptor location{0x1040, {}};
    IR::Block block{location};
    A64::Translate(block, location, config);
    Optimization::Optimize(block, config, {});
    REQUIRE(block.CycleCount() == 2);
    REQUIRE(SupportedOperations(block));
    auto bridge = std::make_shared<PreparedProbeBridge>();
    bridge->session = std::make_shared<LLVMCompileSession>();
    bridge->compiled = std::make_shared<LLVMIntegerLoop>(block, bridge->session.get());
    auto candidate = A64::HotBlockCandidate::FromProfile(0x1040, location.UniqueHash(),
                                                         0x1000, 0x40, 0x100,
                                                         {env.code_mem[0], env.code_mem[1]});
    REQUIRE(candidate);
    auto prepared = std::make_shared<A64::PrecompiledBlockSet>();
    prepared->load_base = 0x1000;
    prepared->blocks.push_back({*candidate, ExecutePreparedProbe, bridge.get(), bridge});
    config.precompiled_blocks = prepared;
    A64::Jit tier{config};
    config.precompiled_blocks.reset();
    config.optimizations &= ~(OptimizationFlag::BlockLinking | OptimizationFlag::FastDispatch |
                              OptimizationFlag::ReturnStackBuffer);
    A64::Jit baseline{config};
    std::mt19937_64 random{0xa4b119};
    for (int trial = 0; trial < 100; ++trial) {
        std::array<std::uint64_t, 31> initial{};
        for (auto& reg : initial) reg = random();
        const auto initial_sp = random();
        const auto initial_nzcv = static_cast<std::uint32_t>(random()) & 0xf0000000U;
        tier.SetRegisters(initial);
        tier.SetSP(initial_sp);
        tier.SetPstate(initial_nzcv);
        tier.SetPC(0x1040);
        const auto budget = std::array<std::uint64_t, 4>{0, 1, 2, 8}[trial % 4];
        bridge->entries = 0;
        env.ticks_left = budget;
        env.total_ticks = 0;
        tier.Run();
        const auto tier_ticks = env.ticks_left;
        const auto tier_consumed = env.total_ticks;
        baseline.SetRegisters(initial);
        baseline.SetSP(initial_sp);
        baseline.SetPstate(initial_nzcv);
        baseline.SetPC(0x1040);
        env.ticks_left = budget;
        env.total_ticks = 0;
        baseline.Run();
        INFO("trial=" << trial);
        REQUIRE(bridge->entries == (budget == 8 ? 2U : 1U));
        REQUIRE(tier.GetRegisters() == baseline.GetRegisters());
        REQUIRE(tier.GetSP() == baseline.GetSP());
        REQUIRE(tier.GetPC() == baseline.GetPC());
        REQUIRE(tier.GetPstate() == baseline.GetPstate());
        REQUIRE(tier_ticks == env.ticks_left);
        REQUIRE(tier_consumed == env.total_ticks);
    }
}

TEST_CASE("A64: LLVM integer loop differential", "[a64][llvm-probe]") {
    struct Program {
        const char* name;
        std::vector<std::uint32_t> code;
        bool countdown;
    };
    const std::array programs{
        Program{"increment", {0x91000400, 0xb5ffffe1}, false},
        Program{"register arithmetic and Boolean chain", {
            0x8b020000, // add x0, x0, x2
            0xca000063, // eor x3, x3, x0
            0x8a030084, // and x4, x4, x3
            0xaa0200a5, // orr x5, x5, x2
            0xcb0500c6, // sub x6, x6, x5
            0xb5ffff61, // cbnz x1, start
        }, false},
        Program{"bitfield shifts and dependent arithmetic", {
            0xd37be8e7, // lsl x7, x7, #5
            0xd343fd08, // lsr x8, x8, #3
            0x8b0800e9, // add x9, x7, x8
            0xca02012a, // eor x10, x9, x2
            0xb5ffff81, // cbnz x1, start
        }, false},
        Program{"countdown branch", {
            0x8b020000, // add x0, x0, x2
            0xd1000442, // sub x2, x2, #1
            0xb5ffffc2, // cbnz x2, start
        }, true},
        Program{"mixed integer kernel", {
            0x8b030000, // add x0, x0, x3
            0xca000084, // eor x4, x4, x0
            0x9b027c85, // mul x5, x4, x2
            0x93c534a6, // ror x6, x5, #13
            0x8a0300c7, // and x7, x6, x3
            0xaa0000e8, // orr x8, x7, x0
            0xcb050109, // sub x9, x8, x5
            0xd379e12a, // lsl x10, x9, #7
            0xd349fd4b, // lsr x11, x10, #9
            0xca00016c, // eor x12, x11, x0
            0x8b0c0063, // add x3, x3, x12
            0xd1000442, // sub x2, x2, #1
            0xb5fffe82, // cbnz x2, start
        }, true},
    };
    std::mt19937_64 random{0x41164};
    for (const auto& program : programs) {
        A64TestEnv env;
        A64::UserConfig config{};
        auto block = MakeLoop(env, config, program.code);
        REQUIRE(SupportedOperations(block));
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (int i = 0; i < 220; ++i) {
            ProbeState state{};
            for (auto& reg : state.reg) {
                reg = random();
            }
            state.reg[0] = i == 0 ? std::numeric_limits<std::uint64_t>::max() : random();
            state.reg[1] = i % 4 == 0 ? 0 : 1;
            if (program.countdown) {
                state.reg[2] = 1 + random() % 50;
            }
            const auto cycles = block.CycleCount();
            const auto iterations = program.countdown ? state.reg[2] : 1 + random() % 50;
            const auto available = program.countdown ? iterations * cycles :
                                   state.reg[1] == 0 ? cycles : std::uint64_t{50} * cycles;
            const auto requested = i < 20 ? static_cast<std::uint64_t>(i) :
                                   (1 + random() % iterations) * cycles - static_cast<unsigned>(i % 3 == 0);
            const auto ticks = i == 19 ? std::numeric_limits<std::uint64_t>::max() :
                               std::min(requested, available);
            state.ticks = ticks;
            const auto initial_regs = state.reg;
            state.nzcv = random() & 0xf0000000;
            const auto initial_nzcv = state.nzcv;
            probe.entry(&state);

            for (std::size_t reg = 0; reg < initial_regs.size(); ++reg) {
                baseline.SetRegister(reg, initial_regs[reg]);
            }
            baseline.SetPC(0);
            baseline.SetPstate(static_cast<std::uint32_t>(initial_nzcv));
            env.ticks_left = ticks;
            baseline.Run();
            INFO(program.name << " case=" << i << " budget=" << ticks);
            for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                INFO("register=" << reg);
                REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
            }
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
        }
    }

    A64TestEnv unsupported_env;
    unsupported_env.code_mem = {0xc85f7c20, 0x14000000}; // ldxr x0, [x1]; b .
    A64::UserConfig unsupported_config{};
    unsupported_config.callbacks = &unsupported_env;
    const A64::LocationDescriptor location{0, {}};
    IR::Block unsupported{location};
    A64::Translate(unsupported, location, unsupported_config);
    Optimization::Optimize(unsupported, unsupported_config, {});
    REQUIRE_FALSE(SupportedOperations(unsupported));
}

TEST_CASE("A64: LLVM conditional comparison differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x91001021, // add x1, x1, #4
        0x91004000, // add x0, x0, #16
        0xeb01005f, // cmp x2, x1
        0x54000041, // b.ne +8
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(block.CycleCount() == 4);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    std::mt19937_64 random{0xc04d1};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{4},
        std::uint64_t{0x7fffffffffffffff}, std::uint64_t{0x8000000000000000},
        std::numeric_limits<std::uint64_t>::max(),
    };
    for (int i = 0; i < 500; ++i) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        state.reg[1] = i < 36 ? boundaries[i / 6] : random();
        state.reg[2] = i < 36 ? boundaries[i % 6] + 4 :
                       i % 2 == 0 ? state.reg[1] + 4 : random();
        state.nzcv = random() & 0xf0000000;
        state.ticks = 1 + i % 4;
        const auto initial = state;
        probe.entry(&state);

        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
            baseline.SetRegister(reg, initial.reg[reg]);
        }
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("case=" << i << " budget=" << initial.ticks);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
    }
}

TEST_CASE("A64: LLVM arithmetic and logical NZCV differential", "[a64][llvm-probe]") {
    struct Program {
        const char* name;
        std::uint32_t instruction;
        unsigned lhs;
        unsigned rhs;
    };
    constexpr std::array programs{
        Program{"adds x", 0xab020020, 1, 2},
        Program{"adds w", 0x2b050083, 4, 5},
        Program{"subs x", 0xeb0800e6, 7, 8},
        Program{"subs w", 0x6b0800e6, 7, 8},
        Program{"ands x", 0xea0b0149, 10, 11},
        Program{"ands w", 0x6a0e01ac, 13, 14},
    };
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x7fffffff},
        std::uint64_t{0x80000000}, std::uint64_t{0x7fffffffffffffff},
        std::uint64_t{0x8000000000000000}, std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xf1a65};
    for (const auto& program : programs) {
        for (std::uint32_t cond = 0; cond < 16; ++cond) {
            A64TestEnv env;
            A64::UserConfig config{};
            auto block = MakeLoop(env, config, {
                program.instruction,
                0x9a9602b4 | cond << 12, // csel x20, x21, x22, cond
                0x54000040 | cond, // b.cond +8
            });
            INFO(program.name << " condition=" << cond);
            REQUIRE(SupportedOperations(block));
            REQUIRE(SupportedTerminal(block));
            REQUIRE(block.CycleCount() == 3);
            LLVMIntegerLoop probe{block};
            A64::Jit baseline{config};
            for (int trial = 0; trial < 112; ++trial) {
                ProbeState state{};
                for (auto& reg : state.reg) reg = random();
                if (trial < 49) {
                    state.reg[program.lhs] = boundaries[trial / 7];
                    state.reg[program.rhs] = boundaries[trial % 7];
                }
                state.nzcv = std::uint64_t{static_cast<unsigned>(trial) & 15} << 28;
                state.ticks = block.CycleCount();
                const auto initial = state;
                probe.entry(&state);
                for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
                    baseline.SetRegister(reg, initial.reg[reg]);
                }
                baseline.SetPC(0);
                baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
                env.ticks_left = initial.ticks;
                baseline.Run();
                INFO("trial=" << trial);
                for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                    INFO("register=" << reg);
                    REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
                }
                REQUIRE(state.pc == baseline.GetPC());
                REQUIRE(state.ticks == env.ticks_left);
                REQUIRE(state.nzcv == baseline.GetPstate());
            }
        }
    }
}

TEST_CASE("A64: LLVM dynamic 64-bit carry differential", "[a64][llvm-probe]") {
    struct Operation {
        const char* name;
        std::uint32_t encoding;
        bool subtract;
        bool sets_flags;
    };
    constexpr std::array operations{
        Operation{"adc", 0x9a000000, false, false},
        Operation{"adcs", 0xba000000, false, true},
        Operation{"sbc", 0xda000000, true, false},
        Operation{"sbcs", 0xfa000000, true, true},
    };
    struct Registers {
        unsigned rd;
        unsigned rn;
        unsigned rm;
    };
    constexpr std::array aliases{
        Registers{0, 1, 2}, Registers{1, 1, 2}, Registers{2, 1, 2},
        Registers{1, 1, 1}, Registers{0, 0, 0},
    };
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{2},
        std::uint64_t{0x7ffffffffffffffe}, std::uint64_t{0x7fffffffffffffff},
        std::uint64_t{0x8000000000000000}, std::uint64_t{0x8000000000000001},
        std::numeric_limits<std::uint64_t>::max() - 1,
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xadc5bc5};
    for (const auto& operation : operations) {
        for (const auto& alias : aliases) {
            A64TestEnv env;
            A64::UserConfig config{};
            const auto instruction = operation.encoding | alias.rm << 16 | alias.rn << 5 | alias.rd;
            auto block = MakeLoop(env, config, {instruction, 0x14000001}); // b +4
            INFO(operation.name << " rd=" << alias.rd << " rn=" << alias.rn << " rm=" << alias.rm);
            REQUIRE(block.CycleCount() == 2);
            REQUIRE(SupportedOperations(block));
            REQUIRE(SupportedTerminal(block));
            REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [&](const auto& inst) {
                return inst.GetOpcode() == (operation.subtract ? IR::Opcode::Sub64 : IR::Opcode::Add64) &&
                       !inst.GetArg(2).IsImmediate();
            }));
            REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
                return inst.GetOpcode() == IR::Opcode::GetNZCVFromOp;
            }) == operation.sets_flags);
            LLVMIntegerLoop probe{block};
            A64::Jit baseline{config};
            for (std::size_t trial = 0; trial < boundaries.size() * boundaries.size() * 2 + 64; ++trial) {
                ProbeState state{};
                for (auto& reg : state.reg) reg = random();
                if (trial < boundaries.size() * boundaries.size() * 2) {
                    state.reg[alias.rn] = boundaries[(trial / 2) % boundaries.size()];
                    state.reg[alias.rm] = boundaries[(trial / (2 * boundaries.size())) % boundaries.size()];
                }
                state.nzcv = (random() & 0xdULL) << 28 | std::uint64_t{trial % 2} << 29;
                state.ticks = block.CycleCount();
                const auto initial = state;
                const auto lhs = initial.reg[alias.rn];
                const auto rhs = initial.reg[alias.rm];
                const bool carry_in = (initial.nzcv & 0x20000000) != 0;
                const auto intermediate = operation.subtract ? lhs - rhs : lhs + rhs;
                const auto result = operation.subtract ? intermediate - !carry_in : intermediate + carry_in;
                const bool carry_out = operation.subtract ? lhs > rhs || (carry_in && lhs == rhs) :
                    intermediate < lhs || (carry_in && result < intermediate);
                const bool overflow = ((operation.subtract ? lhs ^ rhs : ~(lhs ^ rhs)) &
                                       (lhs ^ result) & 0x8000000000000000ULL) != 0;
                const std::uint64_t expected_flags = (result >> 63) << 31 |
                    std::uint64_t{result == 0} << 30 | std::uint64_t{carry_out} << 29 |
                    std::uint64_t{overflow} << 28;

                probe.entry(&state);
                for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
                    baseline.SetRegister(reg, initial.reg[reg]);
                }
                baseline.SetPC(0);
                baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
                env.ticks_left = initial.ticks;
                baseline.Run();
                INFO("trial=" << trial << " lhs=" << lhs << " rhs=" << rhs << " carry=" << carry_in);
                REQUIRE(state.reg[alias.rd] == result);
                REQUIRE(state.nzcv == (operation.sets_flags ? expected_flags : initial.nzcv));
                for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
                    INFO("register=" << reg);
                    REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
                }
                REQUIRE(state.nzcv == baseline.GetPstate());
                REQUIRE(state.pc == baseline.GetPC());
                REQUIRE(state.ticks == env.ticks_left);
            }
        }
    }
}

TEST_CASE("A64: LLVM conditional select differential", "[a64][llvm-probe]") {
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x7fffffff},
        std::uint64_t{0x80000000}, std::uint64_t{0x7fffffffffffffff},
        std::uint64_t{0x8000000000000000}, std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xc5e1ec7};
    for (bool compare : {false, true}) {
        for (std::uint32_t cond = 0; cond < 16; ++cond) {
            A64TestEnv env;
            A64::UserConfig config{};
            std::vector<std::uint32_t> code;
            if (compare) code.push_back(0xeb01001f); // cmp x0, x1
            code.push_back(0x1a840062 | cond << 12); // csel w2, w3, w4, cond
            code.push_back(0x9a8700c5 | cond << 12); // csel x5, x6, x7, cond
            code.push_back(0x4a050048); // eor w8, w2, w5
            code.push_back(0x8b0800aa); // add x10, x5, x8
            code.push_back(compare ? 0x54000041 : 0xb5ffff89); // b.ne +8 / cbnz x9, start
            auto block = MakeLoop(env, config, code);
            INFO("compare=" << compare << " condition=" << cond);
            REQUIRE(SupportedOperations(block));
            REQUIRE(SupportedTerminal(block));
            REQUIRE(block.CycleCount() == code.size());
            std::set<IR::Opcode> operations;
            for (const auto& inst : block.instructions) operations.insert(inst.GetOpcode());
            REQUIRE(operations.contains(IR::Opcode::ConditionalSelect32));
            REQUIRE(operations.contains(IR::Opcode::ConditionalSelect64));
            LLVMIntegerLoop probe{block};
            A64::Jit baseline{config};
            for (int trial = 0; trial < 96; ++trial) {
                ProbeState state{};
                for (auto& reg : state.reg) reg = random();
                if (trial < 49) {
                    state.reg[0] = boundaries[trial / 7];
                    state.reg[1] = boundaries[trial % 7];
                }
                state.reg[3] = trial % 2 ? std::numeric_limits<std::uint64_t>::max() : 0x80000000;
                state.reg[4] = trial % 2 ? 0x100000000 : 0x7fffffff;
                state.reg[6] = trial % 2 ? 0 : std::numeric_limits<std::uint64_t>::max();
                state.reg[7] = trial % 2 ? 0x8000000000000000 : 1;
                state.reg[9] = trial % 2;
                state.nzcv = std::uint64_t{static_cast<unsigned>(trial) & 15} << 28;
                state.ticks = block.CycleCount();
                const auto initial = state;
                probe.entry(&state);
                for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
                    baseline.SetRegister(reg, initial.reg[reg]);
                }
                baseline.SetPC(0);
                baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
                env.ticks_left = initial.ticks;
                baseline.Run();
                INFO("trial=" << trial);
                for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                    INFO("register=" << reg);
                    REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
                }
                REQUIRE(state.pc == baseline.GetPC());
                REQUIRE(state.ticks == env.ticks_left);
                REQUIRE(state.nzcv == baseline.GetPstate());
            }
        }
    }
}

TEST_CASE("A64: LLVM non-looping check-bit exits", "[a64][llvm-probe]") {
    std::mt19937_64 random{0xb17b4a};
    constexpr std::array bits{-1, 0, 1, 31, 32, 63};
    for (int variant = 0; variant < 24; ++variant) {
        const bool nonzero = variant & 1;
        const bool backward = variant & 2;
        const int bit = bits[variant / 4];
        const std::uint32_t displacement = backward ?
            (bit < 0 ? 0x00ffffe0 : 0x0007ffe0) : 0x40; // -4 / +8 bytes
        const std::uint32_t branch = bit < 0 ?
            ((nonzero ? 0xb5000001 : 0xb4000001) | displacement) :
            ((nonzero ? 0x37000001 : 0x36000001) |
             (static_cast<std::uint32_t>(bit >> 5) << 31) |
             (static_cast<std::uint32_t>(bit & 31) << 19) | displacement);
        A64TestEnv env;
        A64::UserConfig config{};
        auto block = MakeLoop(env, config, {
            0x91000400, // add x0, x0, #1
            0x4a030042, // eor w2, w2, w3
            branch, // cbz/cbnz/tbz/tbnz x1, +8 or -4
        });
        INFO("nonzero=" << nonzero << " bit=" << bit << " backward=" << backward);
        REQUIRE(SupportedOperations(block));
        REQUIRE(SupportedTerminal(block));
        REQUIRE(block.CycleCount() == 3);
        if (bit >= 0) {
            REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
                return inst.GetOpcode() == IR::Opcode::TestBit;
            }));
        }
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (int trial = 0; trial < 120; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            const auto mask = bit < 0 ? std::uint64_t{1} : std::uint64_t{1} << bit;
            switch (trial % 6) {
            case 0: state.reg[1] = 0; break;
            case 1: state.reg[1] = mask; break;
            case 2: state.reg[1] = ~mask; break;
            case 3: state.reg[1] = std::numeric_limits<std::uint64_t>::max(); break;
            case 4: state.reg[1] = bit < 32 ? 0x100000000 : 0x80000000; break;
            default:
                break;
            }
            state.nzcv = random() & 0xf0000000;
            state.ticks = 1 + trial % 3;
            const auto initial = state;
            probe.entry(&state);
            for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
                baseline.SetRegister(reg, initial.reg[reg]);
            }
            baseline.SetPC(0);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("trial=" << trial);
            for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                INFO("register=" << reg);
                REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
            }
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
        }
    }
}

TEST_CASE("A64: LLVM signed halfword widening multiply differential", "[a64][llvm-probe]") {
    struct Variant {
        const char* name;
        std::uint32_t instruction;
    };
    constexpr std::array variants{
        Variant{"smull lower", 0x0e62c020},
        Variant{"smull upper", 0x4e62c020},
        Variant{"smlal lower", 0x0e628020},
        Variant{"smlal upper", 0x4e628020},
        Variant{"smlsl lower", 0x0e62a020},
        Variant{"smlsl upper", 0x4e62a020},
        Variant{"smlal destination aliases lhs", 0x0e628021},
        Variant{"smlal upper destination aliases rhs", 0x4e628022},
    };
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0xffffffffffffffff},
        std::uint64_t{0x80007fff0001ffff}, std::uint64_t{0x7fff8000ffff0001},
        std::uint64_t{0x8000800080008000}, std::uint64_t{0x7fff7fff7fff7fff},
        std::uint64_t{0x00010000ffff8000}, std::uint64_t{0x4000c00000027ffe},
    };
    std::mt19937_64 random{0x516e4d};
    for (const auto& variant : variants) {
        A64TestEnv env;
        A64::UserConfig config{};
        config.optimizations &= ~OptimizationFlag::BlockLinking;
        auto block = MakeLoop(env, config, {variant.instruction, 0x14000000}); // b .
        INFO(variant.name);
        REQUIRE(SupportedOperations(block));
        REQUIRE(SupportedTerminal(block));
        REQUIRE(block.CycleCount() == 2);
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::VectorMultiplySignedWiden16;
        }));
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (int trial = 0; trial < 256; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            for (auto& vec : state.vector) vec = {random(), random()};
            if (trial < 128) {
                state.vector[0] = {patterns[(trial / 8) % patterns.size()],
                                   patterns[(trial / 16 + 3) % patterns.size()]};
                state.vector[1] = {patterns[trial % patterns.size()],
                                   patterns[(trial / 2 + 5) % patterns.size()]};
                state.vector[2] = {patterns[(trial / 4 + 1) % patterns.size()],
                                   patterns[(trial + 3) % patterns.size()]};
            }
            state.sp = random();
            state.nzcv = random() & 0xf0000000;
            state.fpcr = 0;
            state.fpsr = static_cast<std::uint32_t>(random() & 0x0800001f);
            state.ticks = block.CycleCount();
            const auto initial = state;
            probe.Run(&state);
            baseline.Reset();
            baseline.SetRegisters(initial.reg);
            baseline.SetVectors(initial.vector);
            baseline.SetSP(initial.sp);
            baseline.SetPC(initial.pc);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            baseline.SetFpcr(initial.fpcr);
            baseline.SetFpsr(initial.fpsr);
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("trial=" << trial);
            REQUIRE(state.reg == baseline.GetRegisters());
            for (std::size_t i = 0; i < state.vector.size(); ++i)
                REQUIRE(state.vector[i] == baseline.GetVector(i));
            REQUIRE(state.sp == baseline.GetSP());
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
            REQUIRE(state.fpcr == baseline.GetFpcr());
            REQUIRE(state.fpsr == baseline.GetFpsr());
        }
    }
    for (const auto unsupported : {0x0e22c020u, 0x0ea2c020u, 0x4e22c020u, 0x4ea2c020u}) {
        A64TestEnv env;
        A64::UserConfig config{};
        const auto block = MakeLoop(env, config, {unsupported, 0x14000000});
        INFO("unsupported instruction=" << unsupported);
        REQUIRE_FALSE(SupportedOperations(block));
        REQUIRE_THROWS_AS(LLVMIntegerLoop{block}, std::runtime_error);
    }
}

TEST_CASE("A64: LLVM DCZID config and prepared-set compatibility", "[a64][llvm-probe]") {
    constexpr std::array code{0xd53b00e5u, 0x14000000u}; // mrs x5, dczid_el0; b .
    constexpr std::array configurations{0u, 1u, 4u, 0x10u, 0x14u, 0x80000004u, 0xffffffffu};
    std::mt19937_64 random{0xdc21d0};
    for (const auto dczid : configurations) {
        RecordingA64TestEnv env;
        A64::UserConfig config{};
        config.dczid_el0 = dczid;
        auto block = MakeLoop(env, config, std::vector<std::uint32_t>{code.begin(), code.end()});
        INFO("dczid=" << dczid);
        REQUIRE(SupportedOperations(block));
        REQUIRE(SupportedTerminal(block));
        REQUIRE(block.CycleCount() == 2);
        REQUIRE_THROWS_AS(LLVMIntegerLoop{block}, std::runtime_error);
        LLVMIntegerLoop probe{block, nullptr, false, false, dczid};
        A64::Jit baseline{config};
        for (int trial = 0; trial < 48; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            for (auto& vec : state.vector) vec = {random(), random()};
            state.sp = random();
            state.nzcv = random() & 0xf0000000;
            state.fpcr = 0;
            state.fpsr = static_cast<std::uint32_t>(random() & 0x0800001f);
            state.ticks = block.CycleCount();
            const auto initial = state;
            probe.Run(&state);
            baseline.Reset();
            baseline.SetRegisters(initial.reg);
            baseline.SetVectors(initial.vector);
            baseline.SetSP(initial.sp);
            baseline.SetPC(initial.pc);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            baseline.SetFpcr(initial.fpcr);
            baseline.SetFpsr(initial.fpsr);
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("trial=" << trial);
            REQUIRE(state.reg == baseline.GetRegisters());
            REQUIRE(state.reg[5] == dczid);
            for (std::size_t i = 0; i < state.vector.size(); ++i)
                REQUIRE(state.vector[i] == baseline.GetVector(i));
            REQUIRE(state.sp == baseline.GetSP());
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
            REQUIRE(state.fpcr == baseline.GetFpcr());
            REQUIRE(state.fpsr == baseline.GetFpsr());
        }

        const auto candidate = A64::HotBlockCandidate::FromProfile(
            0, 0, 0, 0, 8, std::vector<std::uint32_t>{code.begin(), code.end()});
        REQUIRE(candidate);
        const auto batch = A64::HotTier::Prepare({*candidate}, 0, config);
        REQUIRE(batch.blocks->blocks.size() == 1);
        REQUIRE(batch.rejected == 0);
        REQUIRE(batch.blocks->dczid_el0 == dczid);
        auto counted = std::make_shared<A64::PrecompiledBlockSet>(*batch.blocks);
        CountedPreparedBlock counter{counted->blocks[0].execute, counted->blocks[0].context, 0};
        counted->blocks[0].execute = ExecuteCountedPreparedBlock;
        counted->blocks[0].context = &counter;
        auto native_config = config;
        native_config.precompiled_blocks = counted;
        A64::Jit native{native_config};
        native.SetPC(0);
        env.ticks_left = 2;
        native.Run();
        REQUIRE(counter.hits == 1);
        REQUIRE(native.GetRegister(5) == dczid);
        REQUIRE(native.GetPC() == 4);
        REQUIRE(env.ticks_left == 0);

        auto mismatch_config = native_config;
        mismatch_config.dczid_el0 ^= 0x10;
        A64::Jit fallback{mismatch_config};
        fallback.SetPC(0);
        env.ticks_left = 2;
        fallback.Run();
        REQUIRE(counter.hits == 1);
        REQUIRE(fallback.GetRegister(5) == mismatch_config.dczid_el0);
        REQUIRE(fallback.GetPC() == 4);
        REQUIRE(env.ticks_left == 0);

        auto unbound = std::make_shared<A64::PrecompiledBlockSet>(*counted);
        unbound->callbacks = nullptr;
        mismatch_config.precompiled_blocks = unbound;
        A64::Jit unbound_fallback{mismatch_config};
        unbound_fallback.SetPC(0);
        env.ticks_left = 2;
        unbound_fallback.Run();
        REQUIRE(counter.hits == 1);
        REQUIRE(unbound_fallback.GetRegister(5) == mismatch_config.dczid_el0);
        REQUIRE(unbound_fallback.GetPC() == 4);
        REQUIRE(env.ticks_left == 0);
    }
}

TEST_CASE("A64: LLVM true-arm self-loop and exit differential", "[a64][llvm-probe]") {
    std::mt19937_64 random{0xcb2a641};
    for (int variant = 0; variant < 3; ++variant) {
        const bool memory = variant == 1;
        const bool changing_condition = variant == 2;
        RecordingA64TestEnv env;
        A64::UserConfig config{};
        config.optimizations &= ~OptimizationFlag::BlockLinking;
        std::vector<std::uint32_t> code;
        if (memory) {
            code = {0xf9000040, // str x0, [x2]
                    0x91000400, // add x0, x0, #1
                    0xb4ffffc1}; // cbz x1, PC 0
        } else {
            code = {changing_condition ? 0xd1000421u : 0x91000400u, // sub x1 or add x0, #1
                    0xb4ffffe1}; // cbz x1, PC 0
        }
        const auto block = MakeLoop(env, config, std::move(code));
        INFO("variant=" << variant);
        REQUIRE(SupportedOperations(block));
        REQUIRE(SupportedTerminal(block));
        REQUIRE(block.CycleCount() == (memory ? 3 : 2));
        const auto& terminal = std::get<IR::Term::CheckBit>(block.terminal);
        REQUIRE(A64::LocationDescriptor{std::get<IR::Term::LinkBlock>(terminal.then_).next}.PC() == 0);
        REQUIRE(A64::LocationDescriptor{std::get<IR::Term::LinkBlock>(terminal.else_).next}.PC() ==
                block.CycleCount() * 4);
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (int trial = 0; trial < 160; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            for (auto& vec : state.vector) vec = {random(), random()};
            state.reg[1] = changing_condition ? trial % 2 :
                (trial % 2 == 0 ? 0 : (trial % 3 == 0 ? 1 : random() | 1));
            state.reg[2] = 0x1000 + trial % 16;
            state.sp = random();
            state.nzcv = random() & 0xf0000000;
            state.fpcr = 0;
            state.fpsr = static_cast<std::uint32_t>(random() & 0x0800001f);
            state.ticks = changing_condition ? block.CycleCount() * (state.reg[1] ? 2 : 1) :
                (state.reg[1] == 0 ? 1 + trial % 23 : block.CycleCount());
            state.memory_context = &env;
            state.read_memory = ProbeMemoryRead;
            state.write_memory = ProbeMemoryWrite;
            env.modified_memory.clear();
            env.events.clear();
            const auto initial = state;
            probe.Run(&state);
            const auto probe_memory = env.modified_memory;
            const auto probe_events = env.events;
            env.modified_memory.clear();
            env.events.clear();
            baseline.Reset();
            baseline.SetRegisters(initial.reg);
            baseline.SetVectors(initial.vector);
            baseline.SetSP(initial.sp);
            baseline.SetPC(initial.pc);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            baseline.SetFpcr(initial.fpcr);
            baseline.SetFpsr(initial.fpsr);
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("trial=" << trial << " initial ticks=" << initial.ticks);
            REQUIRE(state.reg == baseline.GetRegisters());
            for (std::size_t i = 0; i < state.vector.size(); ++i)
                REQUIRE(state.vector[i] == baseline.GetVector(i));
            REQUIRE(state.sp == baseline.GetSP());
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
            REQUIRE(state.fpcr == baseline.GetFpcr());
            REQUIRE(state.fpsr == baseline.GetFpsr());
            REQUIRE(env.modified_memory == probe_memory);
            REQUIRE(env.events == probe_events);
        }
    }
}

TEST_CASE("A64: LLVM three-block memory and branch graph", "[a64][llvm-probe]") {
    RecordingA64TestEnv env;
    env.code_mem = {
        0x39400024, // ldrb w4, [x1]
        0x11000484, // add w4, w4, #1
        0x39000024, // strb w4, [x1]
        0x6b02009f, // cmp w4, w2
        0x54000041, // b.ne to PC 24, otherwise PC 20
        0xb5ffff63, // PC 20: cbnz x3, PC 0, otherwise PC 24
        0x91000400, // PC 24: add x0, x0, #1
        0xb5ffff23, // cbnz x3, PC 0, otherwise PC 32
    };
    A64::UserConfig config{};
    config.callbacks = &env;
    auto translate = [&](std::uint64_t pc) {
        const A64::LocationDescriptor location{pc, {}};
        IR::Block block{location};
        A64::Translate(block, location, config);
        Optimization::Optimize(block, config, {});
        return block;
    };
    const auto first = translate(0);
    const auto equal = translate(20);
    const auto unequal = translate(24);
    REQUIRE(first.CycleCount() == 5);
    REQUIRE(equal.CycleCount() == 1);
    REQUIRE(unequal.CycleCount() == 2);
    for (const auto* block : {&first, &equal, &unequal}) {
        REQUIRE(SupportedOperations(*block));
        REQUIRE(SupportedTerminal(*block));
    }
    LLVMIntegerLoop first_llvm{first};
    LLVMIntegerLoop equal_llvm{equal};
    LLVMIntegerLoop unequal_llvm{unequal};
    A64::Jit baseline{config};
    std::mt19937_64 random{0x3b10c};
    std::size_t equal_exits = 0;
    std::size_t unequal_exits = 0;
    for (int trial = 0; trial < 240; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        const auto initial_byte = static_cast<std::uint8_t>(random() % 240);
        state.reg[1] = 0x1000 + trial % 8;
        state.reg[2] = initial_byte + 1 + trial % 3;
        state.reg[3] = 1;
        state.pc = 0;
        state.ticks = 1 + trial % 51;
        state.nzcv = random() & 0xf0000000;
        state.sp = random();
        state.memory_context = &env;
        state.read_memory = ProbeMemoryRead;
        state.write_memory = ProbeMemoryWrite;
        env.modified_memory.clear();
        env.modified_memory[state.reg[1]] = initial_byte;
        const auto initial = state;
        const auto initial_memory = env.modified_memory;
        while (state.ticks) {
            switch (state.pc) {
            case 0: first_llvm.entry(&state); break;
            case 20: ++equal_exits; equal_llvm.entry(&state); break;
            case 24: ++unequal_exits; unequal_llvm.entry(&state); break;
            default: FAIL("unexpected LLVM graph exit");
            }
        }
        const auto probe_events = env.events;
        const auto probe_memory = env.modified_memory;
        env.events.clear();
        env.reads.clear();
        env.writes.clear();
        env.modified_memory = initial_memory;
        env.code_mem_modified_by_guest = false;
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
            baseline.SetRegister(reg, initial.reg[reg]);
        }
        baseline.SetSP(initial.sp);
        baseline.SetPC(initial.pc);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " initial ticks=" << initial.ticks);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(env.events == probe_events);
        REQUIRE(env.modified_memory == probe_memory);
        REQUIRE_FALSE(env.code_mem_modified_by_guest);
        env.events.clear();
        env.reads.clear();
        env.writes.clear();
    }
    REQUIRE(equal_exits > 0);
    REQUIRE(unequal_exits > 0);
}

TEST_CASE("A64: LLVM direct and indirect dispatch differential", "[a64][llvm-probe]") {
    struct Program {
        const char* name;
        std::uint32_t instruction;
    };
    constexpr std::array programs{
        Program{"b +8", 0x14000002},
        Program{"b self", 0x14000000},
        Program{"bl +8", 0x94000002},
        Program{"br x2", 0xd61f0040},
        Program{"blr x2", 0xd63f0040},
        Program{"br x30", 0xd61f03c0},
        Program{"blr x30", 0xd63f03c0},
        Program{"ret x2", 0xd65f0040},
        Program{"ret x30", 0xd65f03c0},
    };
    std::mt19937_64 random{0xd15ba7c};
    constexpr std::array targets{
        std::uint64_t{0}, std::uint64_t{4}, std::uint64_t{0x1000},
        std::uint64_t{0x801f3148}, std::uint64_t{0x7ffffffffffffc},
        std::uint64_t{0x3611ecc7a27d5830}, std::uint64_t{0x0080000000000000},
        std::uint64_t{0xff80000000000000},
    };
    for (const auto& program : programs) {
        A64TestEnv env;
        A64::UserConfig config{};
        config.optimizations &= ~OptimizationFlag::BlockLinking;
        config.optimizations &= ~OptimizationFlag::FastDispatch;
        config.optimizations &= ~OptimizationFlag::ReturnStackBuffer;
        auto block = MakeLoop(env, config, {program.instruction});
        INFO(program.name);
        REQUIRE(SupportedOperations(block));
        REQUIRE(SupportedTerminal(block));
        REQUIRE(block.CycleCount() == 1);
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (int trial = 0; trial < 120; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            const auto target = trial < 40 ? targets[trial % targets.size()] : random() & ~std::uint64_t{3};
            state.reg[2] = target;
            state.reg[30] = target ^ 0x1000;
            state.nzcv = random() & 0xf0000000;
            state.sp = random();
            state.ticks = 1;
            const auto initial = state;
            probe.entry(&state);
            for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
                baseline.SetRegister(reg, initial.reg[reg]);
            }
            baseline.SetSP(initial.sp);
            baseline.SetPC(0);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("trial=" << trial << " target=" << target);
            for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                INFO("register=" << reg);
                REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
            }
            REQUIRE(state.sp == baseline.GetSP());
            REQUIRE(state.pc == baseline.GetPC());
            if (std::string_view{program.name} == "ret x2") REQUIRE(state.pc == target);
            if (std::string_view{program.name} == "ret x30") REQUIRE(state.pc == (target ^ 0x1000));
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
        }
    }
}

TEST_CASE("A64: LLVM mixed-width arithmetic differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x2a0103e0, // mov w0, w1
        0x11000400, // add w0, w0, #1
        0x4a020003, // eor w3, w0, w2
        0x2a010064, // orr w4, w3, w1
        0x1b027c85, // mul w5, w4, w2
        0x510004a6, // sub w6, w5, #1
        0x35ffff47, // cbnz w7, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(block.CycleCount() == 7);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    std::mt19937_64 random{0x32a64};
    for (int i = 0; i < 250; ++i) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        state.reg[1] = i % 5 == 0 ? 0xffffffff : random();
        state.reg[7] = i % 3 == 0 ? 0x100000000 : 0x100000001;
        state.ticks = (i % 3 == 0 ? 1 : 1 + i % 11) * block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        const auto initial = state;
        probe.entry(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
            baseline.SetRegister(reg, initial.reg[reg]);
        }
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("case=" << i << " budget=" << initial.ticks);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
    }
}

TEST_CASE("A64: LLVM vector register transfer differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x9e670020, // fmov d0, x1
        0x9e660002, // fmov x2, d0
        0x1e604083, // fmov d3, d4
        0x4e183cc5, // mov x5, v6.d[1]
        0x4e181d07, // mov v7.d[1], x8
        0x4e1c1dac, // mov v12.s[3], w13
        0x0e1c3d8e, // mov w14, v12.s[3]
        0x1e270149, // fmov s9, w10
        0x1e26012b, // fmov w11, s9
        0x1e204251, // fmov s17, s18
        0x54000041, // b.ne +8
    });
    std::set<IR::Opcode> operations;
    for (const auto& inst : block.instructions) {
        operations.insert(inst.GetOpcode());
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(operations.contains(IR::Opcode::A64SetQ));
    REQUIRE(operations.contains(IR::Opcode::A64GetQ));
    REQUIRE(operations.contains(IR::Opcode::VectorGetElement32));
    REQUIRE(operations.contains(IR::Opcode::VectorGetElement64));
    REQUIRE(operations.contains(IR::Opcode::VectorSetElement32));
    REQUIRE(operations.contains(IR::Opcode::VectorSetElement64));
    REQUIRE(operations.contains(IR::Opcode::ZeroExtendLongToQuad));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 11);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    std::mt19937_64 random{0x128d64};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0xffffffff},
        std::uint64_t{0x8000000000000000}, std::numeric_limits<std::uint64_t>::max(),
    };
    for (int trial = 0; trial < 240; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 50) {
            state.reg[1] = boundaries[trial % boundaries.size()];
            state.vector[4][0] = boundaries[(trial / 5) % boundaries.size()];
            state.vector[4][1] = boundaries[(trial / 10) % boundaries.size()];
            state.vector[6][1] = boundaries[(trial / 2) % boundaries.size()];
            state.reg[8] = boundaries[(trial / 3) % boundaries.size()];
            state.reg[10] = boundaries[(trial / 4) % boundaries.size()];
            state.reg[13] = boundaries[(trial / 6) % boundaries.size()];
            state.vector[7][0] = boundaries[(trial / 7) % boundaries.size()];
            state.vector[7][1] = boundaries[(trial / 8) % boundaries.size()];
            state.vector[12][0] = boundaries[(trial / 9) % boundaries.size()];
            state.vector[12][1] = boundaries[(trial / 10) % boundaries.size()];
        }
        state.nzcv = trial % 2 ? 0 : 0x40000000;
        state.ticks = block.CycleCount();
        const auto initial = state;
        probe.entry(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
    }
}

TEST_CASE("A64: LLVM byte vector lane differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x4e1f1e30, // mov v16.b[15], w17
        0x0e1f3e12, // umov w18, v16.b[15]
        0x4e111e93, // mov v19.b[8], w20
        0x0e113e75, // umov w21, v19.b[8]
        0x4e0f1ef6, // mov v22.b[7], w23
        0x0e0f3ed8, // umov w24, v22.b[7]
        0xb5ffff59, // cbnz x25, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 7);
    REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::VectorSetElement8;
    }));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0xff},
        std::uint64_t{0x100}, std::uint64_t{0xffffffff},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xb1708e};
    for (int trial = 0; trial < 240; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        state.reg[17] = boundaries[trial % boundaries.size()];
        state.reg[20] = boundaries[(trial / 2) % boundaries.size()];
        state.reg[23] = boundaries[(trial / 3) % boundaries.size()];
        state.reg[25] = trial % 2;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        const auto initial = state;
        probe.entry(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
    }
}

TEST_CASE("A64: LLVM FP64 overwritten-result exceptions", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e622820, // fadd d0, d1, d2
        0x1e604060, // fmov d0, d3
        0xb5ffffc4, // cbnz x4, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPAdd64;
    }));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array pairs{
        std::array<std::uint64_t, 2>{0x7ff0000000000001ULL, 0x3ff0000000000000ULL},
        std::array<std::uint64_t, 2>{0x7fefffffffffffffULL, 0x7fefffffffffffffULL},
        std::array<std::uint64_t, 2>{0x3ff0000000000000ULL, 0x3ca0000000000000ULL},
        std::array<std::uint64_t, 2>{0x7ff0000000000000ULL, 0xfff0000000000000ULL},
    };
    for (std::size_t trial = 0; trial < pairs.size(); ++trial) {
        ProbeState state{};
        state.vector[1][0] = pairs[trial][0];
        state.vector[2][0] = pairs[trial][1];
        state.vector[3][0] = 0x3ff0000000000000ULL;
        state.ticks = block.CycleCount();
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetRegister(4, 0);
        baseline.SetPC(0);
        baseline.SetFpcr(0);
        baseline.SetFpsr(0);
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        REQUIRE(state.vector[0] == baseline.GetVector(0));
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
#if defined(__x86_64__) || defined(_M_X64)
    const auto original_entry = probe.entry;
    probe.entry = +[](ProbeState*) {
        _mm_setcsr(0x5f80);
        throw std::runtime_error{"forced probe failure"};
    };
    ProbeState interrupted{};
    const auto host_mxcsr = _mm_getcsr();
    REQUIRE_THROWS_AS(probe.Run(&interrupted), std::runtime_error);
    REQUIRE(_mm_getcsr() == host_mxcsr);
    probe.entry = original_entry;
#endif
}

TEST_CASE("A64: LLVM FP64 overwritten multiply exceptions", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e620820, // fmul d0, d1, d2
        0x1e604060, // fmov d0, d3
        0xb5ffffc4, // cbnz x4, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPMul64;
    }));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array pairs{
        std::array<std::uint64_t, 2>{0x7ff0000000000001ULL, 0x3ff0000000000000ULL},
        std::array<std::uint64_t, 2>{0, 0x7ff0000000000000ULL},
        std::array<std::uint64_t, 2>{0x7fefffffffffffffULL, 0x4000000000000000ULL},
        std::array<std::uint64_t, 2>{0x0010000000000000ULL, 0x0010000000000000ULL},
    };
    for (std::size_t trial = 0; trial < pairs.size(); ++trial) {
        ProbeState state{};
        state.vector[1][0] = pairs[trial][0];
        state.vector[2][0] = pairs[trial][1];
        state.vector[3][0] = 0x3ff0000000000000ULL;
        state.ticks = block.CycleCount();
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetRegister(4, 0);
        baseline.SetPC(0);
        baseline.SetFpcr(0);
        baseline.SetFpsr(0);
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        REQUIRE(state.vector[0] == baseline.GetVector(0));
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM FP64 multiply differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e620820, // fmul d0, d1, d2
        0x1e640803, // fmul d3, d0, d4
        0x1e6708c5, // fmul d5, d6, d7
        0xb5ffffab, // cbnz x11, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001},
        std::uint64_t{0x000fffffffffffff}, std::uint64_t{0x0010000000000000},
        std::uint64_t{0x3fe0000000000000}, std::uint64_t{0x3ff0000000000000},
        std::uint64_t{0x4000000000000000}, std::uint64_t{0xbff0000000000000},
        std::uint64_t{0x7fefffffffffffff}, std::uint64_t{0x7ff0000000000000},
        std::uint64_t{0xfff0000000000000}, std::uint64_t{0x7ff8000000000001},
        std::uint64_t{0xfff8000000000001}, std::uint64_t{0x7ff0000000000001},
        std::uint64_t{0xfff0000000000001}, std::uint64_t{0x3ca0000000000000},
    };
    constexpr std::array modes{
        std::uint64_t{0}, std::uint64_t{1} << 24,
        std::uint64_t{1} << 25, std::uint64_t{1} << 22,
        std::uint64_t{2} << 22, std::uint64_t{3} << 22,
        (std::uint64_t{1} << 24) | (std::uint64_t{1} << 25),
        (std::uint64_t{1} << 24) | (std::uint64_t{2} << 22),
    };
    std::mt19937_64 random{0xf6a164};
    constexpr int matrix_size = static_cast<int>(patterns.size() * patterns.size());
    for (int trial = 0; trial < matrix_size * static_cast<int>(modes.size()) + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < matrix_size * static_cast<int>(modes.size())) {
            const auto pair = trial % matrix_size;
            state.vector[1][0] = patterns[pair / patterns.size()];
            state.vector[2][0] = patterns[pair % patterns.size()];
            state.vector[4][0] = patterns[(pair / 7) % patterns.size()];
            state.vector[6][0] = patterns[(pair / 3) % patterns.size()];
            state.vector[7][0] = patterns[(pair / 5) % patterns.size()];
        }
        state.reg[11] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[11] ? 1 + trial % 4 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = modes[(trial / matrix_size) % modes.size()];
        state.fpsr = trial % 4 == 0 ? 0 : trial % 4 == 1 ? 1 : trial % 4 == 2 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM FP64 divide differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e621820, // fdiv d0, d1, d2
        0x1e641803, // fdiv d3, d0, d4
        0x1e6718c5, // fdiv d5, d6, d7
        0xb5ffffab, // cbnz x11, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001},
        std::uint64_t{0x000fffffffffffff}, std::uint64_t{0x0010000000000000},
        std::uint64_t{0x3fe0000000000000}, std::uint64_t{0x3ff0000000000000},
        std::uint64_t{0x4000000000000000}, std::uint64_t{0xbff0000000000000},
        std::uint64_t{0x7fefffffffffffff}, std::uint64_t{0x7ff0000000000000},
        std::uint64_t{0xfff0000000000000}, std::uint64_t{0x7ff8000000000001},
        std::uint64_t{0xfff8000000000001}, std::uint64_t{0x7ff0000000000001},
        std::uint64_t{0xfff0000000000001}, std::uint64_t{0x3ca0000000000000},
    };
    constexpr std::array modes{
        std::uint64_t{0}, std::uint64_t{1} << 24,
        std::uint64_t{1} << 25, std::uint64_t{1} << 22,
        std::uint64_t{2} << 22, std::uint64_t{3} << 22,
        (std::uint64_t{1} << 24) | (std::uint64_t{1} << 25),
        (std::uint64_t{1} << 24) | (std::uint64_t{2} << 22),
    };
    std::mt19937_64 random{0xf6d164};
    constexpr int matrix_size = static_cast<int>(patterns.size() * patterns.size());
    for (int trial = 0; trial < matrix_size * static_cast<int>(modes.size()) + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < matrix_size * static_cast<int>(modes.size())) {
            const auto pair = trial % matrix_size;
            state.vector[1][0] = patterns[pair / patterns.size()];
            state.vector[2][0] = patterns[pair % patterns.size()];
            state.vector[4][0] = patterns[(pair / 7) % patterns.size()];
            state.vector[6][0] = patterns[(pair / 3) % patterns.size()];
            state.vector[7][0] = patterns[(pair / 5) % patterns.size()];
        }
        state.reg[11] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[11] ? 1 + trial % 4 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = modes[(trial / matrix_size) % modes.size()];
        state.fpsr = trial % 4 == 0 ? 0 : trial % 4 == 1 ? 1 : trial % 4 == 2 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM FP64 overwritten divide exceptions", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e621820, // fdiv d0, d1, d2
        0x1e604060, // fmov d0, d3
        0xb5ffffc4, // cbnz x4, start
    });
    REQUIRE(SupportedOperations(block));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array pairs{
        std::array<std::uint64_t, 2>{0x7ff0000000000001ULL, 0x3ff0000000000000ULL},
        std::array<std::uint64_t, 2>{0, 0},
        std::array<std::uint64_t, 2>{0x3ff0000000000000ULL, 0},
        std::array<std::uint64_t, 2>{0x7fefffffffffffffULL, 1},
        std::array<std::uint64_t, 2>{1, 0x7fefffffffffffffULL},
        std::array<std::uint64_t, 2>{0x3ff0000000000000ULL, 0x4008000000000000ULL},
    };
    for (std::size_t trial = 0; trial < pairs.size(); ++trial) {
        ProbeState state{};
        state.vector[1][0] = pairs[trial][0];
        state.vector[2][0] = pairs[trial][1];
        state.vector[3][0] = 0x3ff0000000000000ULL;
        state.ticks = block.CycleCount();
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetRegister(4, 0);
        baseline.SetPC(0);
        baseline.SetFpcr(0);
        baseline.SetFpsr(0);
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        REQUIRE(state.vector[0] == baseline.GetVector(0));
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM FP64 add/sub differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e622820, // fadd d0, d1, d2
        0x1e643803, // fsub d3, d0, d4
        0x1e6728c5, // fadd d5, d6, d7
        0x1e6a3928, // fsub d8, d9, d10
        0xb5ffff8b, // cbnz x11, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 5);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001},
        std::uint64_t{0x0010000000000000}, std::uint64_t{0x3ff0000000000000},
        std::uint64_t{0xbff0000000000000}, std::uint64_t{0x7fefffffffffffff},
        std::uint64_t{0x7ff0000000000000}, std::uint64_t{0xfff0000000000000},
        std::uint64_t{0x7ff8000000000001}, std::uint64_t{0xfff8000000000001},
        std::uint64_t{0x7ff0000000000001}, std::uint64_t{0xfff0000000000001},
        std::uint64_t{0x000fffffffffffff}, std::uint64_t{0x3ca0000000000000},
        std::uint64_t{0x7fe0000000000000}, std::uint64_t{0xbca0000000000000},
    };
    constexpr std::array modes{
        std::uint64_t{0}, std::uint64_t{1} << 24,
        std::uint64_t{1} << 25, std::uint64_t{1} << 22,
        std::uint64_t{2} << 22, std::uint64_t{3} << 22,
        (std::uint64_t{1} << 24) | (std::uint64_t{1} << 25),
        (std::uint64_t{1} << 24) | (std::uint64_t{2} << 22),
    };
    std::mt19937_64 random{0xfadd64};
    constexpr int matrix_size = static_cast<int>(patterns.size() * patterns.size());
    for (int trial = 0; trial < matrix_size * static_cast<int>(modes.size()) + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < matrix_size * static_cast<int>(modes.size())) {
            const auto pair = trial % matrix_size;
            state.vector[1][0] = patterns[pair / patterns.size()];
            state.vector[2][0] = patterns[pair % patterns.size()];
            state.vector[4][0] = patterns[(pair / 7) % patterns.size()];
            state.vector[6][0] = patterns[(pair / 3) % patterns.size()];
            state.vector[7][0] = patterns[(pair / 5) % patterns.size()];
            state.vector[9][0] = patterns[(pair / 2) % patterns.size()];
            state.vector[10][0] = patterns[(pair / 11) % patterns.size()];
        }
        state.reg[11] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[11] ? 1 + trial % 4 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = modes[(trial / matrix_size) % modes.size()];
        state.fpsr = trial % 4 == 0 ? 0 : trial % 4 == 1 ? 1 : trial % 4 == 2 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM FP64 fused multiply-add/sub differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1f420c20, // fmadd d0, d1, d2, d3
        0x1f469ca4, // fmsub d4, d5, d6, d7
        0x1f442408, // fmadd d8, d0, d4, d9
        0x1f4bb10a, // fmsub d10, d8, d11, d12
        0xb5ffff8d, // cbnz x13, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 5);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001},
        std::uint64_t{0x000fffffffffffff}, std::uint64_t{0x0010000000000000},
        std::uint64_t{0x3fe0000000000000}, std::uint64_t{0x3ff0000000000000},
        std::uint64_t{0x4000000000000000}, std::uint64_t{0xbff0000000000000},
        std::uint64_t{0x7fefffffffffffff}, std::uint64_t{0x7ff0000000000000},
        std::uint64_t{0xfff0000000000000}, std::uint64_t{0x7ff8000000000001},
        std::uint64_t{0xfff8000000000001}, std::uint64_t{0x7ff0000000000001},
        std::uint64_t{0xfff0000000000001}, std::uint64_t{0x3ca0000000000000},
    };
    constexpr std::array modes{
        std::uint64_t{0},
        std::uint64_t{1} << 22,
        std::uint64_t{2} << 22, std::uint64_t{3} << 22,
    };
    std::mt19937_64 random{0xf6aadd64};
    constexpr int matrix_size = static_cast<int>(patterns.size() * patterns.size() * patterns.size());
    for (int trial = 0; trial < matrix_size * static_cast<int>(modes.size()) + 512; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < matrix_size * static_cast<int>(modes.size())) {
            const auto triple = trial % matrix_size;
            state.vector[1][0] = patterns[triple / (patterns.size() * patterns.size())];
            state.vector[2][0] = patterns[(triple / patterns.size()) % patterns.size()];
            state.vector[3][0] = patterns[triple % patterns.size()];
            state.vector[5][0] = patterns[(triple / 7) % patterns.size()];
            state.vector[6][0] = patterns[(triple / 13) % patterns.size()];
            state.vector[7][0] = patterns[(triple / 19) % patterns.size()];
            state.vector[9][0] = patterns[(triple / 23) % patterns.size()];
            state.vector[11][0] = patterns[(triple / 29) % patterns.size()];
            state.vector[12][0] = patterns[(triple / 31) % patterns.size()];
        }
        state.reg[13] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[13] ? 1 + trial % 4 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = modes[(trial / matrix_size) % modes.size()];
        state.fpsr = trial % 4 == 0 ? 0 : trial % 4 == 1 ? 1 : trial % 4 == 2 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM FP64 fused overwritten-result exceptions", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1f420c20, // fmadd d0, d1, d2, d3
        0x1e604080, // fmov d0, d4
        0xb5ffffc5, // cbnz x5, start
    });
    REQUIRE(SupportedOperations(block));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array inputs{
        std::array<std::uint64_t, 3>{0x7ff0000000000001ULL, 1, 1},
        std::array<std::uint64_t, 3>{0, 0x7ff0000000000000ULL, 0},
        std::array<std::uint64_t, 3>{0x7fefffffffffffffULL, 0x4000000000000000ULL, 0},
        std::array<std::uint64_t, 3>{0x3ff0000000000000ULL, 0x3ca0000000000000ULL, 0x3ff0000000000000ULL},
    };
    for (std::size_t trial = 0; trial < inputs.size(); ++trial) {
        ProbeState state{};
        state.vector[1][0] = inputs[trial][0];
        state.vector[2][0] = inputs[trial][1];
        state.vector[3][0] = inputs[trial][2];
        state.vector[4][0] = 0x3ff0000000000000ULL;
        state.ticks = block.CycleCount();
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetRegister(5, 0);
        baseline.SetPC(0);
        baseline.SetFpcr(0);
        baseline.SetFpsr(0);
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        REQUIRE(state.vector[0] == baseline.GetVector(0));
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM FP64 fused FZ fallback matches the software FP model", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1f420c20, // fmadd d0, d1, d2, d3
        0x1f469ca4, // fmsub d4, d5, d6, d7
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(block.CycleCount() == 3);
    LLVMIntegerLoop probe{block};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001},
        std::uint64_t{0x000fffffffffffff}, std::uint64_t{0x0010000000000000},
        std::uint64_t{0x3ff0000000000000}, std::uint64_t{0xbff0000000000000},
        std::uint64_t{0x7ff0000000000000}, std::uint64_t{0x7ff8000000000001},
        std::uint64_t{0x7ff0000000000001}, std::uint64_t{0x7fefffffffffffff},
    };
    for (int trial = 0; trial < 2400; ++trial) {
        ProbeState state{};
        state.vector[1][0] = patterns[trial % patterns.size()];
        state.vector[2][0] = patterns[(trial / patterns.size()) % patterns.size()];
        state.vector[3][0] = patterns[(trial / 7) % patterns.size()];
        state.vector[5][0] = patterns[(trial / 11) % patterns.size()];
        state.vector[6][0] = patterns[(trial / 13) % patterns.size()];
        state.vector[7][0] = patterns[(trial / 17) % patterns.size()];
        state.ticks = block.CycleCount();
        state.fpcr = (1ULL << 24) | ((trial / 600) << 22) | (trial % 2 ? 1ULL << 25 : 0);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        FP::FPSR expected_fpsr{static_cast<std::uint32_t>(initial.fpsr)};
        const FP::FPCR fpcr{static_cast<std::uint32_t>(initial.fpcr)};
        const auto expected_add = FP::FPMulAdd<std::uint64_t>(initial.vector[3][0], initial.vector[1][0],
                                                               initial.vector[2][0], fpcr, expected_fpsr);
        const auto expected_sub = FP::FPMulSub<std::uint64_t>(initial.vector[7][0], initial.vector[5][0],
                                                               initial.vector[6][0], fpcr, expected_fpsr);
        probe.Run(&state);
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        REQUIRE(state.vector[0] == (std::array<std::uint64_t, 2>{expected_add, 0}));
        REQUIRE(state.vector[4] == (std::array<std::uint64_t, 2>{expected_sub, 0}));
        REQUIRE(state.fpsr == expected_fpsr.Value());
        REQUIRE(state.fpcr == initial.fpcr);
        REQUIRE(state.pc == 12);
        REQUIRE(state.ticks == 0);
    }
}

TEST_CASE("A64: LLVM FP64 square root linked differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e61c020, // fsqrt d0, d1
        0x1e61c002, // fsqrt d2, d0
        0x1e61c083, // fsqrt d3, d4
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPSqrt64;
    }));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x800fffffffffffffULL},
        std::uint64_t{0x0010000000000000ULL}, std::bit_cast<std::uint64_t>(0.5),
        std::bit_cast<std::uint64_t>(1.0), std::bit_cast<std::uint64_t>(2.0),
        std::bit_cast<std::uint64_t>(4.0), std::bit_cast<std::uint64_t>(-1.0),
        std::bit_cast<std::uint64_t>(-4.0), std::uint64_t{0x7fefffffffffffffULL},
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0xfff8000000000001ULL},
        std::uint64_t{0x7ff0000000000001ULL}, std::uint64_t{0xfff0000000000001ULL},
    };
    std::mt19937_64 random{0xf5a474};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    for (std::size_t trial = 0; trial < matrix_size * 16 + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < matrix_size * 16) {
            state.vector[1][0] = patterns[(trial % matrix_size) / patterns.size()];
            state.vector[4][0] = patterns[(trial % matrix_size) % patterns.size()];
        }
        state.reg[9] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[9] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr << " source=0x" << std::hex << initial.vector[1][0]);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM FP32 square root linked differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e21c020, // fsqrt s0, s1
        0x1e21c002, // fsqrt s2, s0
        0x1e21c3ff, // fsqrt s31, s31
        0x1e21c083, // fsqrt s3, s4
        0xb5ffff89, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 5);
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPSqrt32;
    }) == 4);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x807fffff},
        std::uint32_t{0x00800000}, std::uint32_t{0x80800000},
        std::bit_cast<std::uint32_t>(0.5f), std::bit_cast<std::uint32_t>(1.0f),
        std::bit_cast<std::uint32_t>(2.0f), std::bit_cast<std::uint32_t>(4.0f),
        std::bit_cast<std::uint32_t>(-1.0f), std::bit_cast<std::uint32_t>(-4.0f),
        std::uint32_t{0x7f7fffff}, std::uint32_t{0x7f800000},
        std::uint32_t{0xff800000}, std::uint32_t{0x7fc00001},
        std::uint32_t{0xffc00001}, std::uint32_t{0x7f800001},
        std::uint32_t{0xff800001},
    };
    std::mt19937_64 random{0xf532f32};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    for (std::size_t trial = 0; trial < matrix_size * 16 + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < matrix_size * 16) {
            state.vector[1][0] = (state.vector[1][0] & 0xffffffff00000000ULL) |
                                  patterns[(trial % matrix_size) / patterns.size()];
            state.vector[4][0] = (state.vector[4][0] & 0xffffffff00000000ULL) |
                                  patterns[(trial % matrix_size) % patterns.size()];
            state.vector[31][0] = (state.vector[31][0] & 0xffffffff00000000ULL) |
                                   patterns[(trial / 7) % patterns.size()];
        }
        state.reg[9] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[9] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr << " source=0x" << std::hex
                       << static_cast<std::uint32_t>(initial.vector[1][0]));
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM double-to-unsigned-word ceiling differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e690020, // fcvtpu w0, d1
        0x1e690062, // fcvtpu w2, d3
        0x1e6900a4, // fcvtpu w4, d5
        0xb5ffffa9, // cbnz x9, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPDoubleToFixedU32 && inst.GetArg(2).IsImmediate() &&
               inst.GetArg(2).GetImmediateAsU64() ==
                   static_cast<std::uint64_t>(FP::RoundingMode::TowardsPlusInfinity);
    }));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x800fffffffffffffULL},
        std::bit_cast<std::uint64_t>(0.25), std::bit_cast<std::uint64_t>(0.5),
        std::bit_cast<std::uint64_t>(1.5), std::bit_cast<std::uint64_t>(4294967294.5),
        std::bit_cast<std::uint64_t>(4294967295.0), std::bit_cast<std::uint64_t>(4294967295.5),
        std::bit_cast<std::uint64_t>(4294967296.0),
        std::bit_cast<std::uint64_t>(-0.25), std::bit_cast<std::uint64_t>(-0.5),
        std::bit_cast<std::uint64_t>(-1.0),
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0x7ff0000000000001ULL},
        std::uint64_t{0xfff8000000000001ULL},
    };
    std::mt19937_64 random{0x8c32ce11};
    for (int trial = 0; trial < 1600; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 1200) {
            state.vector[1][0] = patterns[trial % patterns.size()];
            state.vector[3][0] = patterns[(trial / patterns.size()) % patterns.size()];
            state.vector[5][0] = patterns[(trial * 7) % patterns.size()];
        }
        state.reg[9] = trial % 2;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        state.sp = random();
        state.fpcr = (((trial / 4) % 4) << 22) | ((trial % 2) << 24) | (((trial / 2) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM double-to-unsigned-word conversion and callback isolation differential", "[a64][llvm-probe]") {
    RecordingA64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e6143ff, // fneg d31, d31
        0x1e7903e0, // fcvtzu w0, d31
        0x1e710062, // fcvtmu w2, d3
        0xb9000020, // str w0, [x1]
        0xb5ffff89, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x800fffffffffffffULL},
        std::bit_cast<std::uint64_t>(0.5), std::bit_cast<std::uint64_t>(1.5),
        std::bit_cast<std::uint64_t>(4294967295.0),
        std::bit_cast<std::uint64_t>(4294967295.5),
        std::bit_cast<std::uint64_t>(4294967296.0),
        std::bit_cast<std::uint64_t>(-0.5), std::bit_cast<std::uint64_t>(-1.0),
        std::bit_cast<std::uint64_t>(-1.5),
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0x7ff0000000000001ULL},
        std::uint64_t{0xfff8000000000001ULL}, std::uint64_t{0xd9efdbdbadf4cd86ULL},
    };
    std::mt19937_64 random{0xf2f32d64};
    for (std::size_t trial = 0; trial < patterns.size() * patterns.size() + 1024; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        state.reg[1] = 0x4000 + 4 * (trial % 8);
        state.reg[9] = 0;
        state.vector[31][0] = trial < patterns.size() * patterns.size() ? patterns[trial % patterns.size()] : random();
        state.vector[3][0] = trial < patterns.size() * patterns.size() ? patterns[trial / patterns.size()] : random();
        state.ticks = block.CycleCount();
        state.fpcr = (((trial / 4) % 4) << 22) | ((trial % 2) << 24) | (((trial / 2) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        state.memory_context = &env;
        state.read_memory = ProbeMemoryRead;
        state.write_memory = ProbeMemoryWrite;
        env.contaminate_host_fp = trial % 2 == 0;
        const auto initial = state;
        env.modified_memory.clear();
        env.events.clear();
        probe.Run(&state);
        if (trial == 0) REQUIRE(state.fpsr == 0);
        const auto probe_events = env.events;
        const auto probe_memory = env.modified_memory;
        env.events.clear();
        env.modified_memory.clear();
        env.contaminate_host_fp = false;
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr << " source=0x" << std::hex << initial.vector[31][0]);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(env.events == probe_events);
        REQUIRE(env.modified_memory == probe_memory);
    }
}

TEST_CASE("A64: LLVM FP64 square root linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e61c020, // fsqrt d0, d1
        0xd1000442, // sub x2, x2, #1
        0xb5ffffc2, // cbnz x2, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP64 sqrt LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    constexpr auto input = std::bit_cast<std::uint64_t>(2.0);
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[1][0] = input;
        state.reg[2] = iterations;
        state.ticks = iterations * 3;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(1, {input, 0});
        jit.SetRegister(2, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 3;
        jit.Run();
        return jit.GetVector(0);
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.reg[2] == 0);
    REQUIRE(probe_result.fpsr == 0x10);
    REQUIRE(probe_result.pc == 12);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == probe_result.vector[0]);
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(2) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled FP64 sqrt trace") {
        return run_probe().vector[0][0];
    };
    BENCHMARK("Dynarmic fresh FP64 sqrt JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh)[0];
    };
    BENCHMARK("Dynarmic warmed FP64 sqrt linked x64") {
        return run_baseline(warmed)[0];
    };
}

TEST_CASE("A64: LLVM double-to-signed-long conversion differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x9e780020, // fcvtzs x0, d1
        0x9e780062, // fcvtzs x2, d3
        0xb5ffffc9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 3);
    REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPDoubleToFixedS64;
    }));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x800fffffffffffffULL},
        std::bit_cast<std::uint64_t>(0.5), std::bit_cast<std::uint64_t>(1.5),
        std::bit_cast<std::uint64_t>(-0.5), std::bit_cast<std::uint64_t>(-1.5),
        std::bit_cast<std::uint64_t>(9223372036854774784.0),
        std::bit_cast<std::uint64_t>(9223372036854775808.0),
        std::bit_cast<std::uint64_t>(-9223372036854775808.0),
        std::bit_cast<std::uint64_t>(-9223372036854777856.0),
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0x7ff0000000000001ULL},
        std::uint64_t{0xfff8000000000001ULL}, std::uint64_t{0xfff0000000000001ULL},
    };
    std::mt19937_64 random{0xf2f364};
    for (std::size_t trial = 0; trial < patterns.size() * patterns.size() + 1024; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        state.vector[1][0] = trial < patterns.size() * patterns.size() ? patterns[trial % patterns.size()] : random();
        state.vector[3][0] = trial < patterns.size() * patterns.size() ? patterns[trial / patterns.size()] : random();
        state.reg[9] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[9] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = (((trial / 4) % 4) << 22) | ((trial % 2) << 24) | (((trial / 2) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr << " source=0x" << std::hex << initial.vector[1][0]);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM directed double-to-signed-long differential", "[a64][llvm-probe]") {
    struct Form {
        std::uint32_t instruction;
        std::size_t source;
        std::size_t destination;
        FP::RoundingMode rounding;
    };
    constexpr std::array forms{
        Form{0x9e7003c3, 30, 3, FP::RoundingMode::TowardsMinusInfinity}, // pinned rank 8032
        Form{0x9e6803a6, 29, 6, FP::RoundingMode::TowardsPlusInfinity},  // pinned rank 8032
        Form{0x9e7003c5, 30, 5, FP::RoundingMode::TowardsMinusInfinity}, // pinned rank 8448
        Form{0x9e6803e4, 31, 4, FP::RoundingMode::TowardsPlusInfinity},  // pinned rank 8448
        Form{0x9e700000, 0, 0, FP::RoundingMode::TowardsMinusInfinity},  // x0, d0
        Form{0x9e680021, 1, 1, FP::RoundingMode::TowardsPlusInfinity},   // x1, d1
    };
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x800fffffffffffffULL},
        std::uint64_t{0x0010000000000000ULL}, std::uint64_t{0x8010000000000000ULL},
        std::bit_cast<std::uint64_t>(0.5), std::bit_cast<std::uint64_t>(1.5),
        std::bit_cast<std::uint64_t>(-0.5), std::bit_cast<std::uint64_t>(-1.5),
        std::uint64_t{0x43dfffffffffffffULL}, std::uint64_t{0x43e0000000000000ULL},
        std::uint64_t{0x43e0000000000001ULL}, std::uint64_t{0xc3e0000000000000ULL},
        std::uint64_t{0xc3e0000000000001ULL}, std::uint64_t{0x7fefffffffffffffULL},
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0xfff8000000000001ULL},
        std::uint64_t{0x7ff0000000000001ULL}, std::uint64_t{0xfff0000000000001ULL},
    };
    std::mt19937_64 random{0x9e7003c3};
    for (const auto& form : forms) {
        A64TestEnv env;
        A64::UserConfig config{};
        auto block = MakeLoop(env, config, {form.instruction, 0xb5ffffe9}); // cbnz x9, start
        REQUIRE(SupportedTerminal(block));
        REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [&](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::FPDoubleToFixedS64 && inst.GetArg(1).IsImmediate() &&
                   inst.GetArg(1).GetImmediateAsU64() == 0 && inst.GetArg(2).IsImmediate() &&
                   inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(form.rounding);
        }) == 1);
        for (const auto& inst : block.instructions) {
            if (inst.GetOpcode() != IR::Opcode::FPDoubleToFixedS64) continue;
            REQUIRE_FALSE(SupportedOperationWithFeatures(inst, Backend::X64::HostFeature{}));
            REQUIRE_FALSE(SupportedOperationWithFeatures(inst, Backend::X64::HostFeature::SSE41));
            REQUIRE(SupportedOperationWithFeatures(inst,
                Backend::X64::HostFeature::SSE41 | Backend::X64::HostFeature::AVX));
            REQUIRE_FALSE(SupportedOperationWithFeatures(inst,
                Backend::X64::HostFeature::SSE41 | Backend::X64::HostFeature::AVX |
                Backend::X64::HostFeature::AVX512_OrthoFloat));
        }
        const auto host_features = Backend::X64::GetHostFeatures();
        const bool compatible_host =
            (host_features & Backend::X64::HostFeature::SSE41) == Backend::X64::HostFeature::SSE41 &&
            (host_features & Backend::X64::HostFeature::AVX) == Backend::X64::HostFeature::AVX &&
            (host_features & Backend::X64::HostFeature::AVX512_OrthoFloat) != Backend::X64::HostFeature::AVX512_OrthoFloat;
        REQUIRE(SupportedOperations(block) == compatible_host);
        if (!compatible_host) continue;
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (std::size_t trial = 0; trial < patterns.size() * 16 + 512; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            for (auto& vec : state.vector) vec = {random(), random()};
            const auto input = trial < patterns.size() * 16 ? patterns[trial % patterns.size()] : random();
            state.vector[form.source][0] = input;
            state.reg[9] = 0;
            state.ticks = block.CycleCount();
            state.sp = random();
            state.nzcv = random() & 0xf0000000;
            const auto mode = (trial / patterns.size()) % 16;
            state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
            constexpr std::array<std::uint64_t, 5> sticky_flags{0, 0x10, 0x80, 0x81, 0x08000000};
            state.fpsr = sticky_flags[trial % sticky_flags.size()];
            const auto initial = state;
            FP::FPSR software_fpsr{static_cast<std::uint32_t>(initial.fpsr)};
            const auto software_result = FP::FPToFixed<std::uint64_t>(64, input, 0, false,
                FP::FPCR{static_cast<std::uint32_t>(initial.fpcr)}, form.rounding, software_fpsr);
#if defined(__x86_64__) || defined(_M_X64)
            const auto host_mxcsr = _mm_getcsr();
#endif
            probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
            REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
            for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
            for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
            baseline.SetSP(initial.sp);
            baseline.SetPC(0);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
            baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("instruction=0x" << std::hex << form.instruction << " input=0x" << input
                 << " trial=" << std::dec << trial << " fpcr=" << initial.fpcr);
            REQUIRE(state.reg[form.destination] == software_result);
            REQUIRE(state.reg[form.destination] == baseline.GetRegister(form.destination));
            REQUIRE(state.reg == baseline.GetRegisters());
            for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
                INFO("vector=" << vec);
                REQUIRE(state.vector[vec] == baseline.GetVector(vec));
            }
            REQUIRE(state.sp == baseline.GetSP());
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
            REQUIRE(state.fpcr == baseline.GetFpcr());
            REQUIRE(state.fpsr == baseline.GetFpsr());
        }
    }
    A64TestEnv env;
    A64::UserConfig config{};
    for (const auto unsupported : {
             0x9e58fc20U, // fcvtzs x0, d1, #1
             0x9e600020U, // fcvtns x0, d1
         }) {
        auto rejected = MakeLoop(env, config, {unsupported, 0x14000000});
        REQUIRE(std::any_of(rejected.instructions.begin(), rejected.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::FPDoubleToFixedS64;
        }));
        REQUIRE_FALSE(SupportedOperations(rejected));
    }
}

TEST_CASE("A64: LLVM isolated single-to-signed-word exceptions", "[a64][llvm-probe]") {
    struct Pattern {
        std::uint32_t unscaled;
        std::uint32_t scaled;
        bool invalid;
    };
    constexpr std::array patterns{
        Pattern{0x4effffff, 0x4d7fffff, false}, // Largest representable below +2^31.
        Pattern{0x4f000000, 0x4d800000, true},  // +2^31 after scaling.
        Pattern{0x7f800000, 0x7f800000, true},  // +infinity.
        Pattern{0xcf000000, 0xcd800000, false}, // -2^31 is valid.
        Pattern{0xcf000001, 0xcd800001, true},  // Negative overflow.
        Pattern{0xff800000, 0xff800000, true},  // -infinity.
        Pattern{0x7fc00001, 0x7fc00001, true},  // Quiet NaN.
        Pattern{0xffc00001, 0xffc00001, true},  // Negative quiet NaN.
        Pattern{0x7f800001, 0x7f800001, true},  // Signaling NaN.
        Pattern{0xff800001, 0xff800001, true},  // Negative signaling NaN.
        Pattern{0x80000000, 0x80000000, false}, // Negative zero.
        Pattern{0x3fe00000, 0x3e000000, false}, // Inexact +1.75 / +0.125.
    };
    for (const bool scaled : {false, true}) {
        for (const bool scalar_destination : {false, true}) {
            A64TestEnv env;
            A64::UserConfig config{};
            const auto code = scaled ? (scalar_destination ? 0x5f3dfc20U : 0x1e18f420U) :
                                       (scalar_destination ? 0x5ea1b820U : 0x1e380020U);
            auto block = MakeLoop(env, config, {code, 0xb5ffffe9}); // fcvtzs {w0/s0}, s1[, #3]; cbnz x9, start
            REQUIRE(SupportedOperations(block));
            REQUIRE(SupportedTerminal(block));
            REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
                return inst.GetOpcode() == IR::Opcode::FPSingleToFixedS32;
            }) == 1);
            LLVMIntegerLoop probe{block};
            A64::Jit baseline{config};
            for (std::size_t mode = 0; mode < 16; ++mode) {
                for (std::size_t index = 0; index < patterns.size(); ++index) {
                    ProbeState state{};
                    state.vector[1] = {scaled ? patterns[index].scaled : patterns[index].unscaled,
                                       0xdeadbeefdeadbeefULL};
                    state.vector[0] = {0xfeedfacecafebabeULL, 0x123456789abcdef0ULL};
                    state.reg[0] = 0xfeedfacecafebabeULL;
                    state.reg[9] = index % 2;
                    state.ticks = block.CycleCount();
                    state.nzcv = 0xa0000000;
                    state.sp = 0x12340000;
                    state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
                    state.fpsr = 0;
#if defined(__x86_64__) || defined(_M_X64)
                    const auto host_mxcsr = _mm_getcsr();
#endif
                    probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
                    REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
                    baseline.SetVector(0, {0xfeedfacecafebabeULL, 0x123456789abcdef0ULL});
                    baseline.SetVector(1, {scaled ? patterns[index].scaled : patterns[index].unscaled,
                                           0xdeadbeefdeadbeefULL});
                    baseline.SetRegister(0, 0xfeedfacecafebabeULL);
                    baseline.SetRegister(9, index % 2);
                    baseline.SetSP(0x12340000);
                    baseline.SetPC(0);
                    baseline.SetPstate(0xa0000000);
                    baseline.SetFpcr(static_cast<std::uint32_t>(state.fpcr));
                    baseline.SetFpsr(0);
                    env.ticks_left = block.CycleCount();
                    baseline.Run();
                    INFO("scaled=" << scaled << " scalar=" << scalar_destination << " mode=" << mode
                         << " source=0x" << std::hex << (scaled ? patterns[index].scaled : patterns[index].unscaled)
                         << " tier_fpsr=0x" << state.fpsr << " baseline_fpsr=0x" << baseline.GetFpsr());
                    REQUIRE(state.fpsr == baseline.GetFpsr());
                    REQUIRE((baseline.GetFpsr() & 1) == static_cast<std::uint32_t>(patterns[index].invalid));
                    REQUIRE(state.reg == baseline.GetRegisters());
                    for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
                        INFO("vector=" << vec);
                        REQUIRE(state.vector[vec] == baseline.GetVector(vec));
                    }
                    REQUIRE(state.sp == baseline.GetSP());
                    REQUIRE(state.nzcv == baseline.GetPstate());
                    REQUIRE(state.fpcr == baseline.GetFpcr());
                    REQUIRE(state.pc == baseline.GetPC());
                    REQUIRE(state.ticks == env.ticks_left);
                }
            }
        }
    }
}

TEST_CASE("A64: LLVM single-to-signed-word truncation differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    for (const auto unsupported : {
             0x1e18fd49U, // fcvtzs w9, s10, #1
             0x1e18818bU, // fcvtzs w11, s12, #32
             0x1e3001cdU, // fcvtms w13, s14
             0x1e28020fU, // fcvtps w15, s16
             0x1e200251U, // fcvtns w17, s18
             0x1e240293U, // fcvtas w19, s20
         }) {
        auto rejected = MakeLoop(env, config, {unsupported, 0xb5ffffe9});
        REQUIRE_FALSE(SupportedOperations(rejected));
        REQUIRE(std::any_of(rejected.instructions.begin(), rejected.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::FPSingleToFixedS32;
        }));
    }
    auto block = MakeLoop(env, config, {
        0x1e380000, // fcvtzs w0, s0 (register number aliases vector source)
        0x1e18f7e1, // fcvtzs w1, s31, #3 (pinned form)
        0x5ea1b863, // fcvtzs s3, s3 (scalar destination aliases source)
        0x5f3dfca4, // fcvtzs s4, s5, #3
        0x1e3800c6, // fcvtzs w6, s6
        0x1e18f507, // fcvtzs w7, s8, #3
        0xb5ffff29, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 7);
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPSingleToFixedS32 && inst.GetArg(1).IsImmediate() &&
               inst.GetArg(2).IsImmediate() &&
               inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::TowardsZero);
    }) == 6);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x807fffff},
        std::uint32_t{0x00800000}, std::uint32_t{0x80800000},
        std::bit_cast<std::uint32_t>(0.125f), std::bit_cast<std::uint32_t>(0.5f),
        std::bit_cast<std::uint32_t>(-0.125f), std::bit_cast<std::uint32_t>(-0.5f),
        std::bit_cast<std::uint32_t>(1.75f), std::bit_cast<std::uint32_t>(-1.75f),
        std::uint32_t{0x4effffff}, std::uint32_t{0x4f000000},
        std::uint32_t{0x4f000001}, std::uint32_t{0xcf000000},
        std::uint32_t{0xcf000001}, std::uint32_t{0x7f7fffff},
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0xffc00001},
        std::uint32_t{0x7f800001}, std::uint32_t{0xff800001},
    };
    constexpr std::array<std::uint32_t, 4> initial_fpsr{0, 0x10, 0x08000000, 0x81};
    std::mt19937_64 random{0x1e18f7e1};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    for (std::size_t trial = 0; trial < matrix_size * 16 + 512; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        if (trial < matrix_size * 16) {
            const auto pair = trial % matrix_size;
            const auto left = patterns[pair / patterns.size()];
            const auto right = patterns[pair % patterns.size()];
            for (const auto index : {0, 3, 6}) {
                state.vector[index][0] = (state.vector[index][0] & 0xffffffff00000000ULL) | left;
            }
            for (const auto index : {31, 5, 8}) {
                state.vector[index][0] = (state.vector[index][0] & 0xffffffff00000000ULL) | right;
            }
        }
        state.reg[9] = trial % 2;
        state.ticks = block.CycleCount();
        state.sp = random();
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = initial_fpsr[trial % initial_fpsr.size()];
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(initial.pc);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr << " left=0x" << std::hex << initial.vector[0][0]
                      << " right=0x" << initial.vector[31][0]);
        REQUIRE(state.reg == baseline.GetRegisters());
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM double-to-signed-word conversion differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e780020, // fcvtzs w0, d1
        0x1e780062, // fcvtzs w2, d3
        0xb5ffffc9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 3);
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPDoubleToFixedS32;
    }) == 2);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x800fffffffffffffULL},
        std::bit_cast<std::uint64_t>(0.5), std::bit_cast<std::uint64_t>(1.5),
        std::bit_cast<std::uint64_t>(-0.5), std::bit_cast<std::uint64_t>(-1.5),
        std::bit_cast<std::uint64_t>(2147483647.0),
        std::bit_cast<std::uint64_t>(2147483648.0),
        std::bit_cast<std::uint64_t>(-2147483648.0),
        std::bit_cast<std::uint64_t>(-2147483649.0),
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0x7ff0000000000001ULL},
        std::uint64_t{0xfff8000000000001ULL}, std::uint64_t{0xfff0000000000001ULL},
    };
    std::mt19937_64 random{0xf2f332};
    for (std::size_t trial = 0; trial < patterns.size() * patterns.size() + 1024; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        state.vector[1][0] = trial < patterns.size() * patterns.size() ? patterns[trial % patterns.size()] : random();
        state.vector[3][0] = trial < patterns.size() * patterns.size() ? patterns[trial / patterns.size()] : random();
        state.reg[9] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[9] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = (((trial / 4) % 4) << 22) | ((trial % 2) << 24) | (((trial / 2) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr << " source=0x" << std::hex << initial.vector[1][0]);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM double-to-signed-word floor differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e700020, // fcvtms w0, d1
        0x1e700062, // fcvtms w2, d3
        0xb5ffffc9, // cbnz x9, start
    });
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 3);
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPDoubleToFixedS32 &&
               inst.GetArg(1).IsImmediate() && inst.GetArg(1).GetImmediateAsU64() == 0 &&
               inst.GetArg(2).IsImmediate() &&
               inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::TowardsMinusInfinity);
    }) == 2);
    for (const auto& inst : block.instructions) {
        if (inst.GetOpcode() != IR::Opcode::FPDoubleToFixedS32) continue;
        REQUIRE_FALSE(SupportedOperationWithFeatures(inst, Backend::X64::HostFeature{}));
        REQUIRE(SupportedOperationWithFeatures(inst, Backend::X64::HostFeature::SSE41));
    }
    if ((Backend::X64::GetHostFeatures() & Backend::X64::HostFeature::SSE41) != Backend::X64::HostFeature::SSE41) {
        REQUIRE_FALSE(SupportedOperations(block));
        return;
    }
    REQUIRE(SupportedOperations(block));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x800fffffffffffffULL},
        std::uint64_t{0x0010000000000000ULL}, std::uint64_t{0x8010000000000000ULL},
        std::bit_cast<std::uint64_t>(0.5), std::bit_cast<std::uint64_t>(1.5),
        std::bit_cast<std::uint64_t>(-0.5), std::bit_cast<std::uint64_t>(-1.5),
        std::bit_cast<std::uint64_t>(2147483646.5),
        std::bit_cast<std::uint64_t>(2147483647.0),
        std::bit_cast<std::uint64_t>(2147483647.5),
        std::bit_cast<std::uint64_t>(2147483648.0),
        std::bit_cast<std::uint64_t>(-2147483647.5),
        std::bit_cast<std::uint64_t>(-2147483648.0),
        std::bit_cast<std::uint64_t>(-2147483648.5),
        std::bit_cast<std::uint64_t>(-2147483649.0),
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0xfff8000000000001ULL},
        std::uint64_t{0x7ff0000000000001ULL}, std::uint64_t{0xfff0000000000001ULL},
    };
    constexpr std::array<std::uint32_t, 4> initial_fpsr{0, 0x10, 0x08000000, 0x81};
    std::mt19937_64 random{0xf2f332a};
    for (std::size_t trial = 0; trial < patterns.size() * patterns.size() * 16 + 1024; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        if (trial < patterns.size() * patterns.size() * 16) {
            const auto pair = trial / 16;
            state.vector[1][0] = patterns[pair % patterns.size()];
            state.vector[3][0] = patterns[pair / patterns.size()];
        }
        state.reg[9] = trial % 2;
        state.sp = random();
        state.ticks = block.CycleCount() * (state.reg[9] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = (((trial / 4) % 4) << 22) | ((trial % 2) << 24) | (((trial / 2) % 2) << 25);
        state.fpsr = initial_fpsr[trial % initial_fpsr.size()];
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(initial.pc);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr << " source=0x" << std::hex << initial.vector[1][0]);
        REQUIRE(state.reg == baseline.GetRegisters());
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE_FALSE(env.code_mem_modified_by_guest);
    }
}

TEST_CASE("A64: LLVM FP32 and FP64 round-toward-minus-infinity differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e254020, // frintm s0, s1
        0x1e654062, // frintm d2, d3
        0xb5ffffc9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 3);
    for (const auto opcode : {IR::Opcode::FPRoundInt32, IR::Opcode::FPRoundInt64}) {
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [&](const auto& inst) {
            return inst.GetOpcode() == opcode && inst.GetArg(1).IsImmediate() &&
                   inst.GetArg(1).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::TowardsMinusInfinity) &&
                   inst.GetArg(2).IsImmediate() && inst.GetArg(2).GetImmediateAsU64() == 0;
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array single{
        std::uint32_t{0}, std::uint32_t{0x80000000}, std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x807fffff}, std::uint32_t{0x00800000},
        std::bit_cast<std::uint32_t>(0.5f), std::bit_cast<std::uint32_t>(1.5f),
        std::bit_cast<std::uint32_t>(-0.5f), std::bit_cast<std::uint32_t>(-1.5f),
        std::uint32_t{0x7f7fffff}, std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0xffc00001},
        std::uint32_t{0x7f800001}, std::uint32_t{0xff800001},
    };
    constexpr std::array double_bits{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x800fffffffffffffULL},
        std::uint64_t{0x0010000000000000ULL}, std::bit_cast<std::uint64_t>(0.5),
        std::bit_cast<std::uint64_t>(1.5), std::bit_cast<std::uint64_t>(-0.5),
        std::bit_cast<std::uint64_t>(-1.5), std::uint64_t{0x7fefffffffffffffULL},
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0xfff8000000000001ULL},
        std::uint64_t{0x7ff0000000000001ULL}, std::uint64_t{0xfff0000000000001ULL},
    };
    std::mt19937_64 random{0xf00323};
    constexpr auto matrix_size = single.size() * double_bits.size();
    for (std::size_t trial = 0; trial < matrix_size * 16 + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        if (trial < matrix_size * 16) {
            const auto pair = trial % matrix_size;
            state.vector[1][0] = (state.vector[1][0] & 0xffffffff00000000ULL) | single[pair / double_bits.size()];
            state.vector[3][0] = double_bits[pair % double_bits.size()];
        }
        state.reg[9] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[9] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM FP32 and FP64 floor linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e254020, // frintm s0, s1
        0x1e654062, // frintm d2, d3
        0xd1000484, // sub x4, x4, #1
        0xb5ffffa4, // cbnz x4, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP floor LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    const auto single = std::bit_cast<std::uint32_t>(-1.5f);
    const auto double_bits = std::bit_cast<std::uint64_t>(1.5);
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[1][0] = single;
        state.vector[3][0] = double_bits;
        state.reg[4] = iterations;
        state.ticks = iterations * 4;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(1, {single, 0});
        jit.SetVector(3, {double_bits, 0});
        jit.SetRegister(4, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 4;
        jit.Run();
        return std::array{jit.GetVector(0), jit.GetVector(2)};
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.vector[0] == (std::array<std::uint64_t, 2>{std::bit_cast<std::uint32_t>(-2.0f), 0}));
    REQUIRE(probe_result.vector[2] == (std::array<std::uint64_t, 2>{std::bit_cast<std::uint64_t>(1.0), 0}));
    REQUIRE(probe_result.reg[4] == 0);
    REQUIRE(probe_result.fpsr == 0);
    REQUIRE(probe_result.pc == 16);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == (std::array{probe_result.vector[0], probe_result.vector[2]}));
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(4) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled FP32/64 floor trace") {
        return run_probe().vector[0][0];
    };
    BENCHMARK("Dynarmic fresh FP32/64 floor JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh)[0][0];
    };
    BENCHMARK("Dynarmic warmed FP32/64 floor linked x64") {
        return run_baseline(warmed)[0][0];
    };
}

TEST_CASE("A64: LLVM tie-away round and signed-long conversion differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e664020, // frinta d0, d1
        0x9e640062, // fcvtas x2, d3
        0xb5ffffc9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    for (const auto opcode : {IR::Opcode::FPRoundInt64, IR::Opcode::FPDoubleToFixedS64}) {
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [&](const auto& inst) {
            return inst.GetOpcode() == opcode && inst.GetArg(1).IsImmediate() &&
                   (opcode == IR::Opcode::FPRoundInt64 ? inst.GetArg(1).GetImmediateAsU64() ==
                        static_cast<std::uint64_t>(FP::RoundingMode::ToNearest_TieAwayFromZero) :
                        inst.GetArg(1).GetImmediateAsU64() == 0) &&
                   inst.GetArg(2).IsImmediate() && inst.GetArg(2).GetImmediateAsU64() ==
                        (opcode == IR::Opcode::FPRoundInt64 ? 0 :
                            static_cast<std::uint64_t>(FP::RoundingMode::ToNearest_TieAwayFromZero));
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x800fffffffffffffULL},
        std::bit_cast<std::uint64_t>(0.5), std::bit_cast<std::uint64_t>(1.5),
        std::bit_cast<std::uint64_t>(-0.5), std::bit_cast<std::uint64_t>(-1.5),
        std::bit_cast<std::uint64_t>(9223372036854774784.0),
        std::bit_cast<std::uint64_t>(9223372036854775808.0),
        std::bit_cast<std::uint64_t>(-9223372036854775808.0),
        std::bit_cast<std::uint64_t>(-9223372036854777856.0),
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0xfff8000000000001ULL},
        std::uint64_t{0x7ff0000000000001ULL}, std::uint64_t{0xfff0000000000001ULL},
    };
    std::mt19937_64 random{0xf00324};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    for (std::size_t trial = 0; trial < matrix_size * 16 + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        if (trial < matrix_size * 16) {
            const auto pair = trial % matrix_size;
            state.vector[1][0] = patterns[pair / patterns.size()];
            state.vector[3][0] = patterns[pair % patterns.size()];
        }
        state.reg[9] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[9] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM tie-away mixed linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e664020, // frinta d0, d1
        0x9e640062, // fcvtas x2, d3
        0xd1000484, // sub x4, x4, #1
        0xb5ffffa4, // cbnz x4, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP tie-away LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 200'000;
    const auto lhs = std::bit_cast<std::uint64_t>(-1.5);
    const auto rhs = std::bit_cast<std::uint64_t>(1.5);
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[1][0] = lhs;
        state.vector[3][0] = rhs;
        state.reg[4] = iterations;
        state.ticks = iterations * 4;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(1, {lhs, 0});
        jit.SetVector(3, {rhs, 0});
        jit.SetRegister(4, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 4;
        jit.Run();
        return std::pair{jit.GetVector(0), jit.GetRegister(2)};
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.vector[0] == (std::array<std::uint64_t, 2>{std::bit_cast<std::uint64_t>(-2.0), 0}));
    REQUIRE(probe_result.reg[2] == 2);
    REQUIRE(probe_result.reg[4] == 0);
    REQUIRE(probe_result.fpsr == 0x10);
    REQUIRE(probe_result.pc == 16);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == (std::pair{probe_result.vector[0], probe_result.reg[2]}));
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(4) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled tie-away callback trace") {
        return run_probe().reg[2];
    };
    BENCHMARK("Dynarmic fresh tie-away JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh).second;
    };
    BENCHMARK("Dynarmic warmed tie-away linked x64") {
        return run_baseline(warmed).second;
    };
}

TEST_CASE("A64: LLVM double-to-unsigned-word linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e790020, // fcvtzu w0, d1
        0xd1000442, // sub x2, x2, #1
        0xb5ffffc2, // cbnz x2, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP64 to U32 LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    constexpr auto input = std::bit_cast<std::uint64_t>(12345.5);
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[1][0] = input;
        state.reg[2] = iterations;
        state.ticks = iterations * 3;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(1, {input, 0});
        jit.SetRegister(2, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 3;
        jit.Run();
        return jit.GetRegister(0);
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.reg[0] == 12345);
    REQUIRE(probe_result.reg[2] == 0);
    REQUIRE(probe_result.fpsr == 0x10);
    REQUIRE(probe_result.pc == 12);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == probe_result.reg[0]);
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(2) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled FP64 to U32 trace") {
        return run_probe().reg[0];
    };
    BENCHMARK("Dynarmic fresh FP64 to U32 JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh);
    };
    BENCHMARK("Dynarmic warmed FP64 to U32 linked x64") {
        return run_baseline(warmed);
    };
}

TEST_CASE("A64: LLVM double-to-signed-long linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x9e780020, // fcvtzs x0, d1
        0xd1000442, // sub x2, x2, #1
        0xb5ffffc2, // cbnz x2, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP64 to S64 LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    constexpr auto input = std::bit_cast<std::uint64_t>(-12345.5);
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[1][0] = input;
        state.reg[2] = iterations;
        state.ticks = iterations * 3;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(1, {input, 0});
        jit.SetRegister(2, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 3;
        jit.Run();
        return jit.GetRegister(0);
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.reg[0] == static_cast<std::uint64_t>(-12345LL));
    REQUIRE(probe_result.reg[2] == 0);
    REQUIRE(probe_result.fpsr == 0x10);
    REQUIRE(probe_result.pc == 12);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == probe_result.reg[0]);
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(2) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled FP64 to S64 trace") {
        return run_probe().reg[0];
    };
    BENCHMARK("Dynarmic fresh FP64 to S64 JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh);
    };
    BENCHMARK("Dynarmic warmed FP64 to S64 linked x64") {
        return run_baseline(warmed);
    };
}

TEST_CASE("A64: LLVM FP32 division and unsigned fixed-to-single differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e221820, // fdiv s0, s1, s2
        0x1e241803, // fdiv s3, s0, s4
        0x1e2300c5, // ucvtf s5, w6
        0x1e230107, // ucvtf s7, w8
        0xb5ffff89, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 5);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x00800000},
        std::bit_cast<std::uint32_t>(0.5f), std::bit_cast<std::uint32_t>(1.0f),
        std::bit_cast<std::uint32_t>(1.5f), std::bit_cast<std::uint32_t>(-1.0f),
        std::uint32_t{0x7f7fffff}, std::uint32_t{0xff7fffff},
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0x7f800001},
        std::uint32_t{0xffc00001},
    };
    constexpr std::array integers{
        std::uint32_t{0}, std::uint32_t{1}, std::uint32_t{0x00ffffff},
        std::uint32_t{0x01000001}, std::uint32_t{0x7fffffff},
        std::uint32_t{0x80000001}, std::uint32_t{0xffffffff},
    };
    std::mt19937_64 random{0xf32d1f32};
    for (std::size_t trial = 0; trial < patterns.size() * patterns.size() + 1024; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        state.vector[1][0] = trial < patterns.size() * patterns.size() ? patterns[trial % patterns.size()] : random();
        state.vector[2][0] = trial < patterns.size() * patterns.size() ? patterns[trial / patterns.size()] : random();
        state.vector[4][0] = patterns[(trial / 7) % patterns.size()];
        state.reg[6] = integers[trial % integers.size()];
        state.reg[8] = trial % 2 ? random() : integers[(trial / 3) % integers.size()];
        state.reg[9] = 0;
        state.ticks = block.CycleCount();
        state.fpcr = ((trial % 2) << 24) | (((trial / 2) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr << " lhs=0x" << std::hex << initial.vector[1][0]
                      << " rhs=0x" << initial.vector[2][0]);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM FP32 division rounding differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e221820, // fdiv s0, s1, s2
        0x1e241803, // fdiv s3, s0, s4
        0xb5ffffc9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x00800000},
        std::bit_cast<std::uint32_t>(0.5f), std::bit_cast<std::uint32_t>(1.0f),
        std::bit_cast<std::uint32_t>(1.5f), std::bit_cast<std::uint32_t>(-1.0f),
        std::uint32_t{0x7f7fffff}, std::uint32_t{0xff7fffff},
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0x7f800001},
    };
    std::mt19937_64 random{0xf32d1d1f};
    for (std::size_t trial = 0; trial < patterns.size() * patterns.size() + 1024; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        state.vector[1][0] = trial < patterns.size() * patterns.size() ? patterns[trial % patterns.size()] : random();
        state.vector[2][0] = trial < patterns.size() * patterns.size() ? patterns[trial / patterns.size()] : random();
        state.vector[4][0] = patterns[(trial / 7) % patterns.size()];
        state.reg[9] = 0;
        state.ticks = block.CycleCount();
        state.fpcr = (((trial / 4) % 4) << 22) | ((trial % 2) << 24) | (((trial / 2) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM double-to-single narrowing differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e6140a5, // fneg d5, d5
        0x1e6240a0, // fcvt s0, d5
        0x1e624062, // fcvt s2, d3
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x0010000000000000ULL},
        std::uint64_t{0x36a0000000000000ULL}, // 2^-149, smallest single subnormal
        std::bit_cast<std::uint64_t>(0.1),
        std::bit_cast<std::uint64_t>(1.0 + 0x1p-24), // halfway between single 1 and its successor
        std::bit_cast<std::uint64_t>(1.0),
        std::bit_cast<std::uint64_t>(static_cast<double>(std::numeric_limits<float>::max())),
        std::bit_cast<std::uint64_t>(0x1p128),
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0x7ff0000000000001ULL},
        std::uint64_t{0xfff8000000000001ULL},
    };
    std::mt19937_64 random{0xd64f32a5};
    for (std::size_t trial = 0; trial < patterns.size() * patterns.size() + 1024; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        state.vector[5][0] = trial < patterns.size() * patterns.size() ? patterns[trial % patterns.size()] : random();
        state.vector[3][0] = trial < patterns.size() * patterns.size() ? patterns[trial / patterns.size()] : random();
        state.reg[9] = 0;
        state.ticks = block.CycleCount();
        state.fpcr = ((trial % 2) << 24) | (((trial / 2) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr << " source=0x" << std::hex << initial.vector[5][0]);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM double-to-single linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e624020, // fcvt s0, d1
        0xd1000442, // sub x2, x2, #1
        0xb5ffffc2, // cbnz x2, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP64 to FP32 LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    constexpr auto input = std::bit_cast<std::uint64_t>(0.1);
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[1][0] = input;
        state.reg[2] = iterations;
        state.ticks = iterations * 3;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(1, {input, 0});
        jit.SetRegister(2, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 3;
        jit.Run();
        return jit.GetVector(0)[0];
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.vector[0][0] == std::bit_cast<std::uint32_t>(0.1f));
    REQUIRE(probe_result.reg[2] == 0);
    REQUIRE(probe_result.fpsr == 0x10);
    REQUIRE(probe_result.pc == 12);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == probe_result.vector[0][0]);
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(2) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled FP64-to-FP32 trace") {
        return run_probe().vector[0][0];
    };
    BENCHMARK("Dynarmic fresh FP64-to-FP32 JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh);
    };
    BENCHMARK("Dynarmic warmed FP64-to-FP32 linked x64") {
        return run_baseline(warmed);
    };
}

TEST_CASE("A64: LLVM FP32 divide and convert linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e221820, // fdiv s0, s1, s2
        0x1e230083, // ucvtf s3, w4
        0xd10004a5, // sub x5, x5, #1
        0xb5ffffa5, // cbnz x5, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP32 LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[1][0] = std::bit_cast<std::uint32_t>(1.5f);
        state.vector[2][0] = std::bit_cast<std::uint32_t>(0.5f);
        state.reg[4] = 0xffffffffULL;
        state.reg[5] = iterations;
        state.ticks = iterations * 4;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(1, {std::bit_cast<std::uint32_t>(1.5f), 0});
        jit.SetVector(2, {std::bit_cast<std::uint32_t>(0.5f), 0});
        jit.SetRegister(4, 0xffffffffULL);
        jit.SetRegister(5, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 4;
        jit.Run();
        return jit.GetVector(0)[0];
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.vector[0][0] == std::bit_cast<std::uint32_t>(3.0f));
    REQUIRE(probe_result.vector[3][0] == std::bit_cast<std::uint32_t>(4294967296.0f));
    REQUIRE(probe_result.reg[5] == 0);
    REQUIRE(probe_result.fpsr == 0x10);
    REQUIRE(probe_result.pc == 16);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == probe_result.vector[0][0]);
    REQUIRE(warmed.GetVector(3) == probe_result.vector[3]);
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(5) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled FP32 divide/convert trace") {
        return run_probe().vector[0][0];
    };
    BENCHMARK("Dynarmic fresh FP32 JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh);
    };
    BENCHMARK("Dynarmic warmed FP32 linked x64") {
        return run_baseline(warmed);
    };
}

TEST_CASE("A64: LLVM signed and unsigned fixed-to-double conversion differential", "[a64][llvm-probe]") {
    for (bool signed_conversion : {false, true}) {
        A64TestEnv env;
        A64::UserConfig config{};
        const std::vector<std::uint32_t> unsigned_code{
            0x1e438020,  // ucvtf d0, w1, #32
            0x1e43c022,  // ucvtf d2, w1, #16
            0x1e630024,  // ucvtf d4, w1
            0x1e43fc26,  // ucvtf d6, w1, #1
            0x11000421,  // add w1, w1, #1
            0xb5ffff69,  // cbnz x9, start
        };
        const std::vector<std::uint32_t> signed_code{
            0x1e428020,  // scvtf d0, w1, #32
            0x1e42c022,  // scvtf d2, w1, #16
            0x1e620024,  // scvtf d4, w1
            0x1e42fc26,  // scvtf d6, w1, #1
            0x11000421,  // add w1, w1, #1
            0xb5ffff69,  // cbnz x9, start
        };
        auto block = MakeLoop(env, config, signed_conversion ? signed_code : unsigned_code);
        for (const auto& inst : block.instructions) {
            INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
            REQUIRE(SupportedOperation(inst));
        }
        REQUIRE(SupportedTerminal(block));
        REQUIRE(block.CycleCount() == 6);
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        constexpr std::array inputs{
            std::uint32_t{0},
            std::uint32_t{1},
            std::uint32_t{0x7fff},
            std::uint32_t{0x7fffffff},
            std::uint32_t{0x80000000},
            std::uint32_t{0x80000001},
            std::uint32_t{0xfffffffe},
            std::uint32_t{0xffffffff},
        };
        constexpr std::array modes{
            std::uint64_t{0},
            std::uint64_t{1} << 22,
            std::uint64_t{2} << 22,
            std::uint64_t{3} << 22,
            std::uint64_t{1} << 24,
            std::uint64_t{1} << 25,
        };
        std::mt19937_64 random{0xf132d64};
        for (int trial = 0; trial < 400; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg)
                reg = random();
            for (auto& vec : state.vector)
                for (auto& lane : vec)
                    lane = random();
            state.reg[1] = trial < static_cast<int>(inputs.size() * modes.size()) ? inputs[trial % inputs.size()] : random();
            state.reg[9] = trial % 2;
            state.ticks = block.CycleCount() * (state.reg[9] ? 1 + trial % 3 : 1);
            state.nzcv = random() & 0xf0000000;
            state.fpcr = modes[(trial / inputs.size()) % modes.size()];
            state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10
                                                             : 0x08000000;
            const auto initial = state;
            probe.Run(&state);
            for (std::size_t reg = 0; reg < initial.reg.size(); ++reg)
                baseline.SetRegister(reg, initial.reg[reg]);
            for (std::size_t vec = 0; vec < initial.vector.size(); ++vec)
                baseline.SetVector(vec, initial.vector[vec]);
            baseline.SetPC(0);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
            baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("trial=" << trial << " signed=" << signed_conversion << " fpcr=" << initial.fpcr);
            for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                INFO("register=" << reg);
                REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
            }
            for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
                INFO("vector=" << vec);
                REQUIRE(state.vector[vec] == baseline.GetVector(vec));
            }
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
            REQUIRE(state.fpcr == baseline.GetFpcr());
            REQUIRE(state.fpsr == baseline.GetFpsr());
        }
    }
}

TEST_CASE("A64: LLVM single-to-double conversion differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e22c020, // fcvt d0, s1
        0x1e22c062, // fcvt d2, s3
        0x1e622804, // fadd d4, d0, d2
        0xb5ffffa9, // cbnz x9, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x00800000},
        std::uint32_t{0x3f800000}, std::uint32_t{0xbf800000},
        std::uint32_t{0x7f7fffff}, std::uint32_t{0xff7fffff},
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0xffc00001},
        std::uint32_t{0x7f800001}, std::uint32_t{0xff800001},
        std::uint32_t{0x3f000001}, std::uint32_t{0x7f000001},
    };
    constexpr std::array modes{
        std::uint64_t{0}, std::uint64_t{1} << 22,
        std::uint64_t{2} << 22, std::uint64_t{3} << 22,
        std::uint64_t{1} << 25,
    };
    std::mt19937_64 random{0xf32d64};
    constexpr int matrix_size = static_cast<int>(patterns.size() * patterns.size());
    for (int trial = 0; trial < matrix_size * static_cast<int>(modes.size()) + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < matrix_size * static_cast<int>(modes.size())) {
            const auto pair = trial % matrix_size;
            state.vector[1][0] = (state.vector[1][0] & 0xffffffff00000000ULL) | patterns[pair / patterns.size()];
            state.vector[3][0] = (state.vector[3][0] & 0xffffffff00000000ULL) | patterns[pair % patterns.size()];
        }
        state.reg[9] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[9] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = modes[(trial / matrix_size) % modes.size()];
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM single-to-double FZ fallback matches software model", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e22c020, // fcvt d0, s1
        0x1e22c062, // fcvt d2, s3
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    LLVMIntegerLoop probe{block};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x00800000},
        std::uint32_t{0x3f800000}, std::uint32_t{0x7f800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0x7f800001},
    };
    for (int trial = 0; trial < 1600; ++trial) {
        ProbeState state{};
        state.vector[1][0] = patterns[trial % patterns.size()];
        state.vector[3][0] = patterns[(trial / patterns.size()) % patterns.size()];
        state.ticks = block.CycleCount();
        state.fpcr = (1ULL << 24) | ((trial / 400) << 22) | (trial % 2 ? 1ULL << 25 : 0);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        FP::FPSR expected_fpsr{static_cast<std::uint32_t>(initial.fpsr)};
        const FP::FPCR fpcr{static_cast<std::uint32_t>(initial.fpcr)};
        const auto expected0 = FP::FPConvert<std::uint64_t, std::uint32_t>(
            static_cast<std::uint32_t>(initial.vector[1][0]), fpcr, fpcr.RMode(), expected_fpsr);
        const auto expected2 = FP::FPConvert<std::uint64_t, std::uint32_t>(
            static_cast<std::uint32_t>(initial.vector[3][0]), fpcr, fpcr.RMode(), expected_fpsr);
        probe.Run(&state);
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        REQUIRE(state.vector[0] == (std::array<std::uint64_t, 2>{expected0, 0}));
        REQUIRE(state.vector[2] == (std::array<std::uint64_t, 2>{expected2, 0}));
        REQUIRE(state.fpsr == expected_fpsr.Value());
        REQUIRE(state.pc == 12);
        REQUIRE(state.ticks == 0);
    }
}

TEST_CASE("A64: LLVM single-to-double overwritten-result exceptions", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e22c020, // fcvt d0, s1
        0x1e604080, // fmov d0, d4
        0xb5ffffc5, // cbnz x5, start
    });
    REQUIRE(SupportedOperations(block));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0x7f800001}, // signaling NaN raises IOC
        std::uint32_t{0xff800001},
        std::uint32_t{0x7fc00001}, // quiet NaN does not raise IOC
        std::uint32_t{1},          // finite subnormal widens exactly
    };
    for (std::size_t trial = 0; trial < patterns.size() * 2; ++trial) {
        ProbeState state{};
        state.vector[1][0] = patterns[trial / 2];
        state.vector[4][0] = 0x3ff0000000000000ULL;
        state.fpcr = trial % 2 ? 1ULL << 25 : 0;
        state.ticks = block.CycleCount();
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetRegister(5, 0);
        baseline.SetPC(0);
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(0);
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        REQUIRE(state.vector[0] == baseline.GetVector(0));
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM FP sign differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e60c020, // fabs d0, d1
        0x1e614002, // fneg d2, d0
        0x1e20c083, // fabs s3, s4
        0x1e214065, // fneg s5, s3
        0x1e614128, // fneg d8, d9
        0x1e21416a, // fneg s10, s11
        0xb5ffff46, // cbnz x6, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 7);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001},
        std::uint64_t{0x7ff0000000000000}, std::uint64_t{0xfff0000000000000},
        std::uint64_t{0x7ff8000000000001}, std::uint64_t{0xfff0000000000001},
        std::uint64_t{0xffffffffffffffff},
    };
    constexpr std::array single_patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0xff800001},
        std::uint32_t{0xffffffff},
    };
    std::mt19937_64 random{0xf51a64};
    for (int trial = 0; trial < 240; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 81) {
            state.vector[1][0] = patterns[trial / 9];
            state.vector[4][0] = (state.vector[4][0] & 0xffffffff00000000ULL) | single_patterns[trial % 9];
            state.vector[9][0] = patterns[trial % 9];
            state.vector[11][0] = (state.vector[11][0] & 0xffffffff00000000ULL) | single_patterns[trial / 9];
        }
        state.reg[6] = trial % 2;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        state.fpsr = trial % 3 == 0 ? 1 : trial % 3 == 1 ? 0x10 : 0x08000000;
        state.fpcr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 1ULL << 24 : 1ULL << 25;
        const auto initial = state;
        probe.entry(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.fpcr == baseline.GetFpcr());
    }
}

TEST_CASE("A64: LLVM FP compare differential", "[a64][llvm-probe]") {
    struct Program {
        const char* name;
        std::uint32_t instruction;
    };
    constexpr std::array programs{
        Program{"fcmp d0, d1", 0x1e612000},
        Program{"fcmpe d0, d1", 0x1e612010},
        Program{"fcmp s2, s3", 0x1e232040},
        Program{"fcmpe s2, s3", 0x1e232050},
        Program{"fcmp d4, zero", 0x1e602088},
    };
    struct Pattern {
        std::uint64_t double_bits;
        std::uint32_t single_bits;
    };
    constexpr std::array patterns{
        Pattern{0, 0}, Pattern{0x8000000000000000ULL, 0x80000000},
        Pattern{1, 1}, Pattern{0x8000000000000001ULL, 0x80000001},
        Pattern{0x000fffffffffffffULL, 0x007fffff},
        Pattern{0x0010000000000000ULL, 0x00800000},
        Pattern{0x3ff0000000000000ULL, 0x3f800000},
        Pattern{0xbff0000000000000ULL, 0xbf800000},
        Pattern{0x7ff0000000000000ULL, 0x7f800000},
        Pattern{0xfff0000000000000ULL, 0xff800000},
        Pattern{0x7ff8000000000001ULL, 0x7fc00001},
        Pattern{0xfff8000000000001ULL, 0xffc00001},
        Pattern{0x7ff0000000000001ULL, 0x7f800001},
        Pattern{0xfff0000000000001ULL, 0xff800001},
    };
    constexpr std::array fpcr_modes{std::uint64_t{0}, std::uint64_t{1} << 24,
                                    std::uint64_t{1} << 25, std::uint64_t{2} << 22};
    std::mt19937_64 random{0xf0c0a64};
    for (const auto& program : programs) {
        for (std::uint32_t cond = 0; cond < 16; ++cond) {
            A64TestEnv env;
            A64::UserConfig config{};
            auto block = MakeLoop(env, config, {program.instruction, 0x54000040 | cond});
            INFO(program.name << " condition=" << cond);
            REQUIRE(SupportedOperations(block));
            REQUIRE(SupportedTerminal(block));
            REQUIRE(block.CycleCount() == 2);
            LLVMIntegerLoop probe{block};
            A64::Jit baseline{config};
            for (int trial = 0; trial < 224; ++trial) {
                ProbeState state{};
                for (auto& reg : state.reg) reg = random();
                for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
                if (trial < 196) {
                    const auto& lhs = patterns[trial / 14];
                    const auto& rhs = patterns[trial % 14];
                    state.vector[0][0] = lhs.double_bits;
                    state.vector[1][0] = rhs.double_bits;
                    state.vector[2][0] = lhs.single_bits;
                    state.vector[3][0] = rhs.single_bits;
                    state.vector[4][0] = lhs.double_bits;
                }
                state.nzcv = random() & 0xf0000000;
                state.fpcr = fpcr_modes[trial % fpcr_modes.size()];
                state.fpsr = trial % 3 == 0 ? 0x08000000 : trial % 3 == 1 ? 1 : 0x10;
                state.ticks = block.CycleCount();
                const auto initial = state;
                probe.entry(&state);
                for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
                for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
                baseline.SetPC(0);
                baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
                baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
                baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
                env.ticks_left = initial.ticks;
                baseline.Run();
                INFO("trial=" << trial << " fpcr=" << initial.fpcr);
                for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                    INFO("register=" << reg);
                    REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
                }
                for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
                    INFO("vector=" << vec);
                    REQUIRE(state.vector[vec] == baseline.GetVector(vec));
                }
                REQUIRE(state.pc == baseline.GetPC());
                REQUIRE(state.ticks == env.ticks_left);
                REQUIRE(state.nzcv == baseline.GetPstate());
                REQUIRE(state.fpsr == baseline.GetFpsr());
                REQUIRE(state.fpcr == baseline.GetFpcr());
            }
        }
    }
}

TEST_CASE("A64: LLVM logical shift differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1ac22420, // lsrv w0, w1, w2
        0x53037ce6, // lsr w6, w7, #3
        0x9aca2128, // lslv x8, x9, x10
        0xd379e083, // lsl x3, x4, #7
        0xb5ffff8b, // cbnz x11, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 5);
    std::set<IR::Opcode> operations;
    for (const auto& inst : block.instructions) operations.insert(inst.GetOpcode());
    REQUIRE(operations.contains(IR::Opcode::LogicalShiftRightMasked32));
    REQUIRE(operations.contains(IR::Opcode::BitRotateRight32));
    REQUIRE(operations.contains(IR::Opcode::LogicalShiftLeftMasked64));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{31}, std::uint64_t{32},
        std::uint64_t{63}, std::uint64_t{64}, std::uint64_t{255},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xa4b117};
    for (int trial = 0; trial < 240; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        state.reg[2] = trial < 64 ? boundaries[trial % boundaries.size()] : random();
        state.reg[10] = trial < 64 ? boundaries[(trial / 8) % boundaries.size()] : random();
        state.reg[11] = trial % 2;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        const auto initial = state;
        probe.entry(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
            baseline.SetRegister(reg, initial.reg[reg]);
        }
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
    }
}

TEST_CASE("A64: LLVM masked arithmetic shift differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1ac22820, // asrv w0, w1, w2
        0x9ac52883, // asrv x3, x4, x5
        0x9ac22868, // asrv x8, x3, x2
        0x1ac52809, // asrv w9, w0, w5
        0xb5ffff86, // cbnz x6, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 5);
    std::set<IR::Opcode> operations;
    for (const auto& inst : block.instructions) operations.insert(inst.GetOpcode());
    REQUIRE(operations.contains(IR::Opcode::ArithmeticShiftRightMasked32));
    REQUIRE(operations.contains(IR::Opcode::ArithmeticShiftRightMasked64));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{31}, std::uint64_t{32},
        std::uint64_t{63}, std::uint64_t{64}, std::uint64_t{255},
        std::numeric_limits<std::uint64_t>::max(),
    };
    constexpr std::array signed_inputs{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x7fffffff},
        std::uint64_t{0x80000000}, std::uint64_t{0xffffffff},
        std::uint64_t{0x7fffffffffffffff}, std::uint64_t{0x8000000000000000},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xa4b119};
    for (int trial = 0; trial < 400; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 128) {
            state.reg[1] = signed_inputs[trial % signed_inputs.size()];
            state.reg[4] = signed_inputs[(trial / 8) % signed_inputs.size()];
            state.reg[2] = boundaries[trial % boundaries.size()];
            state.reg[5] = boundaries[(trial / 8) % boundaries.size()];
        }
        state.reg[6] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[6] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = trial % 2 ? 0 : 1ULL << 24;
        state.fpsr = trial % 3 == 0 ? 1 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM integer near-miss mixed block differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x9ac22420, // lsr x0, x1, x2
        0x1ac52083, // lsl w3, w4, w5
        0x138b0549, // extr w9, w10, w11, #1
        0x138e7dac, // extr w12, w13, w14, #31
        0x93407e0f, // sxtw x15, w16
        0x2a3203f1, // mvn w17, w18
        0x1ad50a93, // udiv w19, w20, w21
        0xb5ffff36, // cbnz x22, start
    });
    REQUIRE(std::holds_alternative<IR::Term::CheckBit>(block.terminal));
    const auto& terminal = std::get<IR::Term::CheckBit>(block.terminal);
    const auto then_pc = A64::LocationDescriptor{std::get<IR::Term::LinkBlock>(terminal.then_).next}.PC();
    const auto else_pc = A64::LocationDescriptor{std::get<IR::Term::LinkBlock>(terminal.else_).next}.PC();
    REQUIRE(then_pc == 32);
    REQUIRE(else_pc == 0);
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 8);
    std::set<IR::Opcode> operations;
    for (const auto& inst : block.instructions) operations.insert(inst.GetOpcode());
    REQUIRE(operations.contains(IR::Opcode::LogicalShiftRightMasked64));
    REQUIRE(operations.contains(IR::Opcode::LogicalShiftLeftMasked32));
    REQUIRE(operations.contains(IR::Opcode::ExtractRegister32));
    REQUIRE(operations.contains(IR::Opcode::SignExtendWordToLong));
    REQUIRE(operations.contains(IR::Opcode::Not32));
    REQUIRE(operations.contains(IR::Opcode::UnsignedDiv32));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{31}, std::uint64_t{32},
        std::uint64_t{63}, std::uint64_t{64}, std::uint64_t{255},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xa4b11a};
    for (int trial = 0; trial < 512; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 256) {
            state.reg[2] = boundaries[trial % boundaries.size()];
            state.reg[5] = boundaries[(trial / 8) % boundaries.size()];
            state.reg[16] = boundaries[(trial / 32) % boundaries.size()];
            state.reg[20] = boundaries[(trial / 64) % boundaries.size()];
            state.reg[21] = boundaries[(trial / 16) % boundaries.size()];
        }
        if (trial % 4 == 0) state.reg[21] = 0;
        state.reg[22] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[22] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = trial % 2 ? 0 : 1ULL << 24;
        state.fpsr = trial % 3 == 0 ? 1 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM expanded scalar block differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x13003c20, // sxth w0, w1
        0x93403c62, // sxth x2, w3
        0x0a2600a4, // bic w4, w5, w6
        0x6a290107, // bics w7, w8, w9
        0xaa2b03ea, // mvn x10, x11
        0x9ace09ac, // udiv x12, x13, x14
        0x14000000, // b .
    });
    REQUIRE(block.CycleCount() == 7);
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    std::set<IR::Opcode> operations;
    for (const auto& inst : block.instructions) operations.insert(inst.GetOpcode());
    REQUIRE(operations.contains(IR::Opcode::SignExtendHalfToWord));
    REQUIRE(operations.contains(IR::Opcode::SignExtendHalfToLong));
    REQUIRE(operations.contains(IR::Opcode::AndNot32));
    REQUIRE(operations.contains(IR::Opcode::Not64));
    REQUIRE(operations.contains(IR::Opcode::UnsignedDiv64));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x7fff},
        std::uint64_t{0x8000}, std::uint64_t{0xffff},
        std::uint64_t{0x8000000000000000ULL}, std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xa4b128};
    for (int trial = 0; trial < 512; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 256) {
            for (std::size_t reg : {1, 3, 5, 6, 8, 9, 11, 13, 14}) {
                state.reg[reg] = boundaries[(trial + reg * 3) % boundaries.size()];
            }
        }
        if (trial % 4 == 0) state.reg[14] = 0;
        state.pc = 0;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        state.sp = random();
        state.fpcr = 0;
        state.fpsr = trial % 2 ? 0x10 : 1;
        const auto initial = state;
        probe.Run(&state);
        baseline.SetRegisters(initial.reg);
        baseline.SetVectors(initial.vector);
        baseline.SetSP(initial.sp);
        baseline.SetPC(initial.pc);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        REQUIRE(state.reg == baseline.GetRegisters());
        REQUIRE(state.vector == baseline.GetVectors());
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM TPIDRRO linked loop differential", "[a64][llvm-probe]") {
    std::mt19937_64 random{0x71d220};
    for (bool configured : {false, true}) {
        A64TestEnv env;
        A64::UserConfig config{};
        std::uint64_t tpidrro = 0;
        config.tpidrro_el0 = configured ? &tpidrro : nullptr;
        auto block = MakeLoop(env, config, {
            0xd53bd060, // mrs x0, tpidrro_el0
            0xca020001, // eor x1, x0, x2
            0xb5ffffc9, // cbnz x9, start
        });
        REQUIRE(SupportedOperations(block));
        REQUIRE(SupportedTerminal(block));
        REQUIRE(block.CycleCount() == 3);
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::A64GetTPIDRRO;
        }));
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (int trial = 0; trial < 256; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
            tpidrro = trial % 4 == 0 ? 0 : trial % 4 == 1 ? 0xffffffffffffffffULL : random();
            state.tpidrro = configured ? tpidrro : 0;
            state.reg[9] = trial % 2;
            state.ticks = block.CycleCount() * (state.reg[9] ? 1 + trial % 3 : 1);
            state.nzcv = random() & 0xf0000000;
            state.fpcr = trial % 2 ? 0 : 1ULL << 24;
            state.fpsr = trial % 3 == 0 ? 1 : trial % 3 == 1 ? 0x10 : 0x08000000;
            const auto initial = state;
            probe.Run(&state);
            for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
            for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
            baseline.SetPC(0);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
            baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("configured=" << configured << " trial=" << trial);
            for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                INFO("register=" << reg);
                REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
            }
            for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
                INFO("vector=" << vec);
                REQUIRE(state.vector[vec] == baseline.GetVector(vec));
            }
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
            REQUIRE(state.fpcr == baseline.GetFpcr());
            REQUIRE(state.fpsr == baseline.GetFpsr());
        }
    }
}

TEST_CASE("A64: LLVM integer tail mixed block differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x9b427c20, // smulh x0, x1, x2
        0x1ac50c83, // sdiv w3, w4, w5
        0x9ac80ce6, // sdiv x6, x7, x8
        0x8b9a1d6a, // add x10, x11, x26, asr #7
        0x8a2e01ac, // bic x12, x13, x14
        0xea31020f, // bics x15, x16, x17
        0xdac00e72, // rev x18, x19
        0xdac012d5, // clz x21, x22
        0x8b5b0f17, // add x23, x24, x27, lsr #3
        0xb5fffef9, // cbnz x25, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 10);
    std::set<IR::Opcode> operations;
    std::ostringstream opcode_names;
    for (const auto& inst : block.instructions) {
        operations.insert(inst.GetOpcode());
        opcode_names << IR::GetNameOf(inst.GetOpcode()) << ' ';
    }
    INFO(opcode_names.str());
    REQUIRE(operations.contains(IR::Opcode::SignedMultiplyHigh64));
    REQUIRE(operations.contains(IR::Opcode::SignedDiv32));
    REQUIRE(operations.contains(IR::Opcode::SignedDiv64));
    REQUIRE(operations.contains(IR::Opcode::ArithmeticShiftRight64));
    REQUIRE(operations.contains(IR::Opcode::AndNot64));
    REQUIRE(operations.contains(IR::Opcode::ByteReverseDual));
    REQUIRE(operations.contains(IR::Opcode::CountLeadingZeros64));
    REQUIRE(operations.contains(IR::Opcode::LogicalShiftRight64));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x7fffffff},
        std::uint64_t{0x80000000}, std::uint64_t{0xffffffff},
        std::uint64_t{0x7fffffffffffffffULL}, std::uint64_t{0x8000000000000000ULL},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0x1a67e7};
    for (int trial = 0; trial < 512; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 256) {
            state.reg[1] = boundaries[trial % boundaries.size()];
            state.reg[2] = boundaries[(trial / 8) % boundaries.size()];
            state.reg[4] = boundaries[(trial / 16) % boundaries.size()];
            state.reg[5] = boundaries[(trial / 32) % boundaries.size()];
            state.reg[7] = boundaries[(trial / 4) % boundaries.size()];
            state.reg[8] = boundaries[(trial / 64) % boundaries.size()];
            state.reg[11] = boundaries[(trial / 2) % boundaries.size()];
            state.reg[22] = boundaries[(trial / 8) % boundaries.size()];
        }
        if (trial % 4 == 0) {
            state.reg[5] = 0;
            state.reg[8] = 0;
        } else if (trial % 4 == 1) {
            state.reg[4] = 0x80000000;
            state.reg[5] = 0xffffffff;
            state.reg[7] = 0x8000000000000000ULL;
            state.reg[8] = 0xffffffffffffffffULL;
        }
        state.reg[25] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[25] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = trial % 2 ? 0 : 1ULL << 24;
        state.fpsr = trial % 3 == 0 ? 1 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM unmasked shift overshoot", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    const std::vector<std::uint32_t> code{
        0x8b021c20, // add x0, x1, x2, lsl #7
        0x0b450c83, // add w3, w4, w5, lsr #3
        0x0b091d07, // add w7, w8, w9, lsl #7
        0xb5ffffa6, // cbnz x6, start
    };
    auto block = MakeLoop(env, config, code);
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    auto left = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::LogicalShiftLeft64;
    });
    auto right = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::LogicalShiftRight32;
    });
    auto left32 = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::LogicalShiftLeft32;
    });
    REQUIRE(left != block.instructions.end());
    REQUIRE(right != block.instructions.end());
    REQUIRE(left32 != block.instructions.end());
    LLVMIntegerLoop original{block};
    A64::Jit baseline{config};
    std::mt19937_64 random{0xa4b118};
    for (int trial = 0; trial < 80; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        state.reg[6] = trial % 2;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        const auto initial = state;
        original.entry(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
            baseline.SetRegister(reg, initial.reg[reg]);
        }
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("legal shift trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
    }
    constexpr std::array<std::uint8_t, 9> amounts{0, 1, 7, 31, 32, 63, 64, 128, 255};
    for (auto amount : amounts) {
        auto modified = MakeLoop(env, config, code);
        auto left_inst = std::find_if(modified.instructions.begin(), modified.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::LogicalShiftLeft64;
        });
        auto right_inst = std::find_if(modified.instructions.begin(), modified.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::LogicalShiftRight32;
        });
        auto left32_inst = std::find_if(modified.instructions.begin(), modified.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::LogicalShiftLeft32;
        });
        REQUIRE(left_inst != modified.instructions.end());
        REQUIRE(right_inst != modified.instructions.end());
        REQUIRE(left32_inst != modified.instructions.end());
        left_inst->SetArg(1, IR::Value{amount});
        right_inst->SetArg(1, IR::Value{amount});
        left32_inst->SetArg(1, IR::Value{amount});
        LLVMIntegerLoop probe{modified};
        for (int trial = 0; trial < 20; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            state.reg[6] = trial % 2;
            state.nzcv = random() & 0xf0000000;
            state.ticks = modified.CycleCount();
            const auto initial = state;
            probe.entry(&state);
            const auto left_value = amount < 64 ? initial.reg[2] << amount : 0;
            const auto right_value = amount < 32 ? static_cast<std::uint32_t>(initial.reg[5]) >> amount : 0;
            const auto left32_value = amount < 32 ? static_cast<std::uint32_t>(initial.reg[9]) << amount : 0;
            INFO("IR-only shift amount=" << static_cast<unsigned>(amount) << " trial=" << trial);
            REQUIRE(state.reg[0] == initial.reg[1] + left_value);
            REQUIRE(state.reg[3] == static_cast<std::uint32_t>(initial.reg[4] + right_value));
            REQUIRE(state.reg[7] == static_cast<std::uint32_t>(initial.reg[8] + left32_value));
            REQUIRE(state.pc == (initial.reg[6] ? 0 : 16));
            REQUIRE(state.ticks == 0);
            REQUIRE(state.nzcv == initial.nzcv);
        }
    }
}

TEST_CASE("A64: LLVM unmasked 64-bit shift overshoot", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    const std::vector<std::uint32_t> code{
        0x8b821c20, // add x0, x1, x2, asr #7
        0x8b450c83, // add x3, x4, x5, lsr #3
        0xb5ffffc6, // cbnz x6, start
    };
    auto block = MakeLoop(env, config, code);
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 3);
    auto asr = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::ArithmeticShiftRight64;
    });
    auto lsr = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::LogicalShiftRight64;
    });
    REQUIRE(asr != block.instructions.end());
    REQUIRE(lsr != block.instructions.end());
    LLVMIntegerLoop original{block};
    A64::Jit baseline{config};
    std::mt19937_64 random{0xa4b120};
    for (int trial = 0; trial < 80; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        state.reg[6] = trial % 2;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        const auto initial = state;
        original.entry(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("legal shift trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
    }
    constexpr std::array<std::uint8_t, 9> amounts{0, 1, 7, 31, 32, 63, 64, 128, 255};
    for (auto amount : amounts) {
        auto modified = MakeLoop(env, config, code);
        auto asr_inst = std::find_if(modified.instructions.begin(), modified.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::ArithmeticShiftRight64;
        });
        auto lsr_inst = std::find_if(modified.instructions.begin(), modified.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::LogicalShiftRight64;
        });
        REQUIRE(asr_inst != modified.instructions.end());
        REQUIRE(lsr_inst != modified.instructions.end());
        asr_inst->SetArg(1, IR::Value{amount});
        lsr_inst->SetArg(1, IR::Value{amount});
        LLVMIntegerLoop probe{modified};
        for (int trial = 0; trial < 20; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            state.reg[6] = trial % 2;
            state.ticks = modified.CycleCount();
            state.nzcv = random() & 0xf0000000;
            const auto initial = state;
            probe.entry(&state);
            const auto arithmetic = static_cast<std::uint64_t>(std::bit_cast<std::int64_t>(initial.reg[2]) >>
                std::min<unsigned>(amount, 63));
            const auto logical = amount < 64 ? initial.reg[5] >> amount : 0;
            INFO("IR-only shift amount=" << static_cast<unsigned>(amount) << " trial=" << trial);
            REQUIRE(state.reg[0] == initial.reg[1] + arithmetic);
            REQUIRE(state.reg[3] == initial.reg[4] + logical);
            REQUIRE(state.pc == (initial.reg[6] ? 0 : 12));
            REQUIRE(state.ticks == 0);
            REQUIRE(state.nzcv == initial.nzcv);
        }
    }
}

TEST_CASE("A64: LLVM mixed-width memory read differential", "[a64][llvm-probe]") {
    RecordingA64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x39400020, // ldrb w0, [x1]
        0xb9400062, // ldr w2, [x3]
        0xf94000a4, // ldr x4, [x5]
        0xb5ffffa6, // cbnz x6, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    auto first_read = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::A64ReadMemory8;
    });
    REQUIRE(first_read != block.instructions.end());
    REQUIRE(first_read->GetArg(2).GetAccType() == IR::AccType::NORMAL);
    first_read->SetArg(2, IR::Value{IR::AccType::ORDERED});
    REQUIRE_FALSE(SupportedOperations(block));
    first_read->SetArg(2, IR::Value{IR::AccType::NORMAL});
    REQUIRE(SupportedOperations(block));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    for (std::uint64_t i = 0; i < 128; ++i) {
        env.modified_memory[0x1000 + i] = static_cast<std::uint8_t>(i * 37 + 11);
    }
    const std::array addresses{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x1000},
        std::uint64_t{0x1001}, std::uint64_t{0x1078},
        std::numeric_limits<std::uint64_t>::max() - 3,
    };
    std::mt19937_64 random{0xa4b114};
    for (int trial = 0; trial < 120; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        state.reg[1] = addresses[trial % addresses.size()];
        state.reg[3] = addresses[(trial / 2) % addresses.size()];
        state.reg[5] = addresses[(trial / 3) % addresses.size()];
        state.reg[6] = trial % 2;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        state.memory_context = &env;
        state.read_memory = ProbeMemoryRead;
        const auto initial = state;
        probe.entry(&state);
        const auto probe_reads = env.reads;
        env.reads.clear();
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
            baseline.SetRegister(reg, initial.reg[reg]);
        }
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(env.reads == probe_reads);
        for (std::size_t size : {1, 4, 8}) {
            REQUIRE(std::any_of(probe_reads.begin(), probe_reads.end(), [size](const auto& read) {
                return read.second == size;
            }));
        }
        env.reads.clear();
    }
}

TEST_CASE("A64: LLVM stack-pointer memory differential", "[a64][llvm-probe]") {
    RecordingA64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x910043ff, // add sp, sp, #16
        0xf94003e0, // ldr x0, [sp]
        0xb94007e1, // ldr w1, [sp, #4]
        0xb5ffffa2, // cbnz x2, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    for (std::uint64_t i = 0; i < 128; ++i) {
        env.modified_memory[0x1000 + i] = static_cast<std::uint8_t>(i * 13 + 19);
    }
    const std::array addresses{
        std::uint64_t{0}, std::uint64_t{0x1000}, std::uint64_t{0x1070},
        std::numeric_limits<std::uint64_t>::max() - 15,
    };
    std::mt19937_64 random{0xa4b115};
    for (int trial = 0; trial < 120; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        state.sp = trial < 40 ? addresses[(trial / 10) % addresses.size()] : random() & ~std::uint64_t{15};
        state.reg[2] = trial % 2;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        state.memory_context = &env;
        state.read_memory = ProbeMemoryRead;
        const auto initial = state;
        probe.entry(&state);
        const auto probe_reads = env.reads;
        env.reads.clear();
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
            baseline.SetRegister(reg, initial.reg[reg]);
        }
        baseline.SetSP(initial.sp);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        REQUIRE(state.sp == initial.sp + 16);
        REQUIRE(state.sp == baseline.GetSP());
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(env.reads == probe_reads);
        env.reads.clear();
    }
}

TEST_CASE("A64: LLVM vector128 memory and zero differential", "[a64][llvm-probe]") {
    RecordingA64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x3dc00020, // ldr q0, [x1]
        0x3d800040, // str q0, [x2]
        0x0e617883, // fcvtl v3.2d, v4.2s
        0x3d800443, // str q3, [x2, #16]
        0xb5ffff89, // cbnz x9, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    for (const auto opcode : {IR::Opcode::A64ReadMemory128, IR::Opcode::A64WriteMemory128, IR::Opcode::ZeroVector}) {
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [opcode](const auto& inst) {
            return inst.GetOpcode() == opcode;
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    std::mt19937_64 random{0x128a64};
    for (int trial = 0; trial < 240; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        state.vector[4][0] = (std::uint64_t{std::bit_cast<std::uint32_t>(1.5f)} << 32) |
                             std::bit_cast<std::uint32_t>(0.5f);
        state.reg[1] = 0x1000 + (trial % 8) * 16;
        state.reg[2] = 0x2000 + (trial % 8) * 32;
        state.reg[9] = 0;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        state.sp = random();
        state.fpsr = trial % 2 ? 0x10 : 0x08000000;
        state.memory_context = &env;
        state.read_memory = ProbeMemoryRead;
        state.write_memory = ProbeMemoryWrite;
        state.read_memory128 = ProbeMemoryRead128;
        state.write_memory128 = ProbeMemoryWrite128;
        env.modified_memory.clear();
        env.events.clear();
        env.reads.clear();
        env.writes.clear();
        for (std::size_t byte = 0; byte < 16; ++byte) {
            env.modified_memory[state.reg[1] + byte] = static_cast<std::uint8_t>(random());
        }
        const auto initial = state;
        const auto initial_memory = env.modified_memory;
        probe.Run(&state);
        const auto probe_events = env.events;
        const auto probe_memory = env.modified_memory;
        env.events.clear();
        env.reads.clear();
        env.writes.clear();
        env.modified_memory = initial_memory;
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(0);
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(env.events == probe_events);
        REQUIRE(env.modified_memory == probe_memory);
        REQUIRE_FALSE(env.code_mem_modified_by_guest);
    }
}

TEST_CASE("A64: LLVM DC ZVA and overlapping vector stores preserve memory callbacks", "[a64][llvm-probe]") {
    Trace128Env env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x3d800020, // str q0, [x1]
        0x3d800041, // str q1, [x2]
        0x3dc00022, // ldr q2, [x1]
        0xd50b7423, // dc zva, x3
        0x91000484, // add x4, x4, #1
        0xb5ffff69, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 6);
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::A64WriteMemory128 &&
               inst.GetArg(3).GetAccType() == IR::AccType::DCZVA;
    }) == 4);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array addresses{
        std::array<std::uint64_t, 3>{0x2000, 0x2008, 0x0ff0},
        std::array<std::uint64_t, 3>{0x0ff9, 0x1001, 0x3000},
        std::array<std::uint64_t, 3>{0x2001, 0x2005, 0x0ff9},
        std::array<std::uint64_t, 3>{0x200f, 0x200e, 0x3008},
    };
    std::mt19937_64 random{0xdca128};
    for (std::size_t trial = 0; trial < 160; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        const auto& address = addresses[trial % addresses.size()];
        state.reg[1] = address[0];
        state.reg[2] = address[1];
        state.reg[3] = address[2];
        state.reg[9] = trial % 2;
        state.sp = random();
        state.nzcv = random() & 0xf0000000;
        state.fpcr = (trial % 4) << 22;
        state.fpsr = trial % 2 ? 0x10 : 0x08000000;
        state.ticks = block.CycleCount();
        state.memory_context = &env;
        state.read_memory = ProbeMemoryRead;
        state.write_memory = ProbeMemoryWrite;
        state.read_memory128 = ProbeMemoryRead128;
        state.write_memory128 = ProbeMemoryWrite128;
        env.modified_memory.clear();
        env.events.clear();
        env.vector_writes.clear();
        for (std::size_t i = 0; i < 80; ++i) {
            env.modified_memory[state.reg[1] + i] = static_cast<std::uint8_t>(random());
            env.modified_memory[state.reg[3] + i] = static_cast<std::uint8_t>(random());
        }
        const auto initial = state;
        const auto initial_memory = env.modified_memory;
        probe.Run(&state);
        const auto probe_events = env.events;
        const auto probe_writes = env.vector_writes;
        const auto probe_memory = env.modified_memory;
        REQUIRE(probe_writes.size() == 6);
        REQUIRE(probe_writes[0] == (Trace128Env::VectorWrite{initial.reg[1], initial.vector[0][0], initial.vector[0][1]}));
        REQUIRE(probe_writes[1] == (Trace128Env::VectorWrite{initial.reg[2], initial.vector[1][0], initial.vector[1][1]}));
        for (std::size_t i = 0; i < 4; ++i) {
            REQUIRE(probe_writes[i + 2] == (Trace128Env::VectorWrite{initial.reg[3] + i * 16, 0, 0}));
        }
        for (std::size_t i = 0; i < 16; ++i) {
            const auto lane = initial.vector[1][i / 8];
            REQUIRE(probe_memory.at(initial.reg[2] + i) == static_cast<std::uint8_t>(lane >> (i % 8) * 8));
        }
        env.events.clear();
        env.vector_writes.clear();
        env.modified_memory = initial_memory;
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(initial.pc);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        REQUIRE(state.reg == baseline.GetRegisters());
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(env.vector_writes == probe_writes);
        REQUIRE(env.events == probe_events);
        REQUIRE(env.modified_memory == probe_memory);
        REQUIRE_FALSE(env.code_mem_modified_by_guest);
    }
}

TEST_CASE("A64: prepared DC ZVA write abort and halt match Dynarmic", "[a64][llvm-probe][hot-block]") {
    for (const auto reason : {HaltReason::MemoryAbort, HaltReason::UserDefined1}) {
        for (const auto halt_after : {std::size_t{1}, std::size_t{2}, std::size_t{4}, std::size_t{5}}) {
            Trace128Env native_env, baseline_env;
            native_env.code_mem = {
                0x3d800020, // str q0, [x1]
                0xd50b7423, // dc zva, x3
                0x91000484, // add x4, x4, #1
                0xb5ffffa9, // cbnz x9, start
            };
            baseline_env.code_mem = native_env.code_mem;
            A64::UserConfig native_config{};
            native_config.callbacks = &native_env;
            native_config.check_halt_on_memory_access = true;
            const auto candidate = A64::HotBlockCandidate::FromProfile(0, 0, 0, 0, 16, native_env.code_mem);
            REQUIRE(candidate);
            const auto prepared = A64::HotTier::Prepare({*candidate}, 0, native_config);
            REQUIRE(prepared.rejected == 0);
            REQUIRE(prepared.blocks->blocks.size() == 1);
            auto counted_blocks = std::make_shared<A64::PrecompiledBlockSet>(*prepared.blocks);
            CountedPreparedBlock counted{counted_blocks->blocks[0].execute,
                                         counted_blocks->blocks[0].context};
            counted_blocks->blocks[0].execute = ExecuteCountedPreparedBlock;
            counted_blocks->blocks[0].context = &counted;
            native_config.precompiled_blocks = counted_blocks;
            A64::Jit native{native_config};
            native_env.jit = &native;
            native_env.halt_after = halt_after;
            native_env.halt_reason = reason;
            A64::UserConfig baseline_config{};
            baseline_config.callbacks = &baseline_env;
            baseline_config.check_halt_on_memory_access = true;
            A64::Jit baseline{baseline_config};
            baseline_env.jit = &baseline;
            baseline_env.halt_after = halt_after;
            baseline_env.halt_reason = reason;
            std::mt19937_64 random{0x128abc + halt_after};
            for (std::size_t reg = 0; reg < 31; ++reg) {
                const auto value = random();
                native.SetRegister(reg, value);
                baseline.SetRegister(reg, value);
            }
            for (std::size_t vec = 0; vec < 32; ++vec) {
                const Vector value{random(), random()};
                native.SetVector(vec, value);
                baseline.SetVector(vec, value);
            }
            native.SetRegister(1, 0x0ff9);
            baseline.SetRegister(1, 0x0ff9);
            native.SetRegister(3, 0x2000);
            baseline.SetRegister(3, 0x2000);
            native.SetRegister(9, 0);
            baseline.SetRegister(9, 0);
            native.SetSP(0x5ff0);
            baseline.SetSP(0x5ff0);
            native.SetPstate(0xa0000000);
            baseline.SetPstate(0xa0000000);
            native.SetFpcr(0);
            baseline.SetFpcr(0);
            native.SetFpsr(0x08000010);
            baseline.SetFpsr(0x08000010);
            native.SetPC(0);
            baseline.SetPC(0);
            for (std::size_t i = 0; i < 80; ++i) {
                native_env.modified_memory[0x0ff9 + i] = static_cast<std::uint8_t>(random());
                native_env.modified_memory[0x2000 + i] = static_cast<std::uint8_t>(random());
            }
            baseline_env.modified_memory = native_env.modified_memory;
            native_env.ticks_left = 4;
            baseline_env.ticks_left = 4;
            const auto native_reason = native.Run();
            const auto baseline_reason = baseline.Run();
            INFO("reason=" << static_cast<int>(reason) << " halt_after=" << halt_after);
            REQUIRE(counted.hits == 1);
            REQUIRE(native_reason == reason);
            REQUIRE(native_reason == baseline_reason);
            REQUIRE(native.GetRegisters() == baseline.GetRegisters());
            for (std::size_t vec = 0; vec < 32; ++vec) REQUIRE(native.GetVector(vec) == baseline.GetVector(vec));
            REQUIRE(native.GetSP() == baseline.GetSP());
            REQUIRE(native.GetPstate() == baseline.GetPstate());
            REQUIRE(native.GetFpcr() == baseline.GetFpcr());
            REQUIRE(native.GetFpsr() == baseline.GetFpsr());
            REQUIRE(native.GetPC() == baseline.GetPC());
            REQUIRE(native_env.ticks_left == baseline_env.ticks_left);
            REQUIRE(native_env.vector_writes == baseline_env.vector_writes);
            REQUIRE(native_env.events == baseline_env.events);
            REQUIRE(native_env.modified_memory == baseline_env.modified_memory);
        }
    }
}

TEST_CASE("A64: LLVM word across-lane reduction differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    for (const auto unsupported : {
             0x0e31b8e6U, // addv b6, v7.8b
             0x4e31b928U, // addv b8, v9.16b
             0x0e71b96aU, // addv h10, v11.4h
             0x4e71b9acU, // addv h12, v13.8h
         }) {
        auto rejected = MakeLoop(env, config, {unsupported, 0xb5ffffe9});
        REQUIRE_FALSE(SupportedOperations(rejected));
        REQUIRE(std::any_of(rejected.instructions.begin(), rejected.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::VectorReduceAdd8 ||
                   inst.GetOpcode() == IR::Opcode::VectorReduceAdd16;
        }));
    }
    auto invalid_d = MakeLoop(env, config, {0x0eb1b820U, 0xd65f03c0}); // addv s0, v1.2s is reserved.
    REQUIRE_FALSE((SupportedOperations(invalid_d) && SupportedTerminal(invalid_d)));
    auto block = MakeLoop(env, config, {
        0x4eb1b820, // addv s0, v1.4s
        0x4eb1b842, // addv s2, v2.4s (destination aliases source)
        0x4eb1b883, // addv s3, v4.4s
        0x4eb1b8a5, // addv s5, v5.4s (destination aliases source)
        0xb5ffff94, // cbnz x20, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 5);
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::VectorReduceAdd32;
    }) == 4);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array<std::array<std::uint32_t, 4>, 10> patterns{{
        {0, 0, 0, 0}, {1, 0, 0, 0}, {0, 0, 0, 0x80000000},
        {0xffffffff, 1, 0, 0}, {0xffffffff, 1, 1, 1},
        {0x80000000, 0x80000000, 0, 0}, {0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff},
        {0x7fffffff, 0x7fffffff, 1, 1}, {0xaaaaaaaa, 0x55555555, 0x80000000, 0x7fffffff},
        {0x01020304, 0xfedcba98, 0x80000001, 0x7ffffffe},
    }};
    auto reduction = [](const std::array<std::uint64_t, 2>& source) {
        const auto first = static_cast<std::uint32_t>(source[0]);
        const auto second = static_cast<std::uint32_t>(source[0] >> 32);
        const auto third = static_cast<std::uint32_t>(source[1]);
        const auto fourth = static_cast<std::uint32_t>(source[1] >> 32);
        return std::array<std::uint64_t, 2>{static_cast<std::uint32_t>(first + second + third + fourth), 0};
    };
    REQUIRE(reduction({0x00000001ffffffffULL, 0x0000000100000001ULL}) ==
            (std::array<std::uint64_t, 2>{2, 0}));
    std::mt19937_64 random{0x4eb1b820};
    for (unsigned trial = 0; trial < 600; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        if (trial < 400) {
            for (const unsigned source : {1U, 2U, 4U, 5U}) {
                const auto& lanes = patterns[(trial + source) % patterns.size()];
                state.vector[source] = {
                    std::uint64_t{lanes[0]} | (std::uint64_t{lanes[1]} << 32),
                    std::uint64_t{lanes[2]} | (std::uint64_t{lanes[3]} << 32),
                };
            }
        }
        state.reg[20] = trial % 2;
        state.ticks = block.CycleCount();
        state.sp = random();
        state.nzcv = random() & 0xf0000000;
        state.fpcr = random() & 0x07c00000;
        state.fpsr = random() & 0x0800009f;
        const auto initial = state;
        probe.Run(&state);
        INFO("trial=" << trial);
        for (const auto& [dest, source] : {std::pair{0U, 1U}, std::pair{2U, 2U},
                                          std::pair{3U, 4U}, std::pair{5U, 5U}}) {
            INFO("destination=" << dest);
            REQUIRE(state.vector[dest] == reduction(initial.vector[source]));
        }
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(initial.pc);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        REQUIRE(state.reg == baseline.GetRegisters());
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM polynomial long multiply differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    for (const auto byte_form : {0x0e22e020U, 0x4e25e083U}) {
        auto rejected = MakeLoop(env, config, {byte_form, 0xb5ffff14});
        REQUIRE_FALSE(SupportedOperations(rejected));
        REQUIRE(std::any_of(rejected.instructions.begin(), rejected.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::VectorPolynomialMultiplyLong8;
        }));
    }
    auto block = MakeLoop(env, config, {
        0x0ee2e020, // pmull v0.1q, v1.1d, v2.1d
        0x4ee5e083, // pmull2 v3.1q, v4.2d, v5.2d
        0x0ee7e0c6, // pmull v6.1q, v6.1d, v7.1d (destination aliases lhs)
        0x4ee8e128, // pmull2 v8.1q, v9.2d, v8.2d (destination aliases rhs)
        0x0eebe16a, // pmull v10.1q, v11.1d, v11.1d (sources alias)
        0x4eece18c, // pmull2 v12.1q, v12.2d, v12.2d (all alias)
        0x0eefe1cd, // pmull v13.1q, v14.1d, v15.1d
        0xb5ffff14, // cbnz x20, start
    });
    REQUIRE(block.CycleCount() == 8);
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::VectorPolynomialMultiplyLong64;
    }) == 7);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array edges{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{2},
        std::uint64_t{0x8000000000000000ULL}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x7fffffffffffffffULL}, std::uint64_t{0xffffffffffffffffULL},
        std::uint64_t{0xaaaaaaaaaaaaaaaaULL}, std::uint64_t{0x5555555555555555ULL},
        std::uint64_t{0x0102040810204080ULL},
    };
    constexpr std::array<std::array<unsigned, 4>, 7> forms{{
        {0, 1, 2, 0}, {3, 4, 5, 1}, {6, 6, 7, 0}, {8, 9, 8, 1},
        {10, 11, 11, 0}, {12, 12, 12, 1}, {13, 14, 15, 0},
    }};
    auto product = [](std::uint64_t lhs, std::uint64_t rhs) {
        std::array<std::uint64_t, 2> result{};
        for (unsigned bit = 0; bit < 64; ++bit) {
            if ((rhs >> bit) & 1) {
                result[0] ^= lhs << bit;
                if (bit) result[1] ^= lhs >> (64 - bit);
            }
        }
        return result;
    };
    REQUIRE(product(0x8000000000000000ULL, 0x8000000000000000ULL) ==
            (std::array<std::uint64_t, 2>{0, 0x4000000000000000ULL}));
    REQUIRE(product(0xffffffffffffffffULL, 2) ==
            (std::array<std::uint64_t, 2>{0xfffffffffffffffeULL, 1}));
    std::mt19937_64 random{0x0ee2e020};
    for (unsigned trial = 0; trial < 400; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        if (trial < 200) {
            for (unsigned vec = 0; vec < state.vector.size(); ++vec) {
                state.vector[vec] = {edges[(trial + vec) % edges.size()],
                                     edges[(trial / 10 + 3 * vec) % edges.size()]};
            }
        }
        state.reg[20] = trial % 2;
        state.ticks = block.CycleCount();
        state.sp = random();
        state.nzcv = random() & 0xf0000000;
        state.fpcr = random() & 0x07c00000;
        state.fpsr = random() & 0x0800009f;
        const auto initial = state;
        probe.Run(&state);
        INFO("trial=" << trial);
        for (const auto& [dest, lhs, rhs, lane] : forms) {
            INFO("destination=" << dest);
            REQUIRE(state.vector[dest] == product(initial.vector[lhs][lane], initial.vector[rhs][lane]));
        }
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(initial.pc);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        REQUIRE(state.reg == baseline.GetRegisters());
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM scalar unsigned variable long shifts differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x7ee24420, // ushl d0, d1, d2
        0x7ee44463, // ushl d3, d3, d4 (destination aliases data)
        0x7ee544c5, // ushl d5, d6, d5 (destination aliases counts)
        0x7ee84507, // ushl d7, d8, d8 (data and counts alias)
        0x7ee94529, // ushl d9, d9, d9 (all operands alias)
        0x7ee3440a, // ushl d10, d0, d3 (chained results)
        0xb5ffff54, // cbnz x20, start
    });
    REQUIRE(block.CycleCount() == 7);
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::VectorLogicalVShift64;
    }) == 6);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array<std::uint8_t, 22> counts{
        0, 1, 2, 31, 32, 62, 63, 64, 65, 66, 127, 128, 129, 191, 192, 193,
        194, 224, 240, 253, 254, 255,
    };
    constexpr std::array<std::uint64_t, 8> data{
        0, 1, 0x7fffffffffffffffULL, 0x8000000000000000ULL,
        0xfffffffffffffffeULL, 0xffffffffffffffffULL, 0x55555555aaaaaaaaULL, 0x8000000000000001ULL,
    };
    std::mt19937_64 random{0x7ee24420};
    for (int trial = 0; trial < 400; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 264) {
            for (const unsigned reg : {1U, 3U, 6U, 8U, 9U}) {
                state.vector[reg][0] = data[(trial + reg) % data.size()];
            }
            for (const unsigned reg : {2U, 4U, 5U, 8U, 9U}) {
                state.vector[reg][0] = (state.vector[reg][0] & ~std::uint64_t{0xff}) |
                    counts[(trial + 7 * reg) % counts.size()];
            }
        }
        for (const unsigned reg : {0U, 3U, 5U, 7U, 9U, 10U}) {
            state.vector[reg][1] |= 0x8000000000000000ULL;
        }
        state.reg[20] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[20] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.sp = random();
        state.fpcr = random() & 0x07c00000;
        state.fpsr = random() & 0x0800009f;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        for (const unsigned reg : {0U, 3U, 5U, 7U, 9U, 10U}) REQUIRE(state.vector[reg][1] == 0);
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM unsigned variable long shifts differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x6ee24420, // ushl v0.2d, v1.2d, v2.2d
        0x6ee44463, // ushl v3.2d, v3.2d, v4.2d (destination aliases data)
        0x6ee544c5, // ushl v5.2d, v6.2d, v5.2d (destination aliases counts)
        0x6ee84507, // ushl v7.2d, v8.2d, v8.2d (data and counts alias)
        0x6ee94529, // ushl v9.2d, v9.2d, v9.2d (all operands alias)
        0x6ee3440a, // ushl v10.2d, v0.2d, v3.2d (chained results)
        0xb5ffff54, // cbnz x20, start
    });
    REQUIRE(block.CycleCount() == 7);
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::VectorLogicalVShift64;
    }) == 6);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array<std::uint8_t, 18> counts{
        0, 1, 2, 31, 32, 62, 63, 64, 65, 66, 127, 128, 129, 191, 192, 193, 254, 255,
    };
    constexpr std::array<std::uint64_t, 8> data{
        0, 1, 0x7fffffffffffffffULL, 0x8000000000000000ULL,
        0xfffffffffffffffeULL, 0xffffffffffffffffULL, 0x55555555aaaaaaaaULL, 0x8000000000000001ULL,
    };
    std::mt19937_64 random{0x6ee24420};
    for (int trial = 0; trial < 400; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 256) {
            for (const unsigned reg : {1U, 3U, 6U, 8U, 9U}) {
                state.vector[reg] = {data[(trial + reg) % data.size()],
                                     data[(trial / 8 + 3 * reg) % data.size()]};
            }
            for (const unsigned reg : {2U, 4U, 5U, 8U, 9U}) {
                for (unsigned lane = 0; lane < 2; ++lane) {
                    state.vector[reg][lane] = (state.vector[reg][lane] & ~std::uint64_t{0xff}) |
                        counts[(trial + 7 * reg + lane * 11) % counts.size()];
                }
            }
        }
        state.reg[20] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[20] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.sp = random();
        state.fpcr = random() & 0x07c00000;
        state.fpsr = random() & 0x0800009f;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }

    // USHL on a single 64-bit D lane is a reserved A64 encoding.
    auto invalid_d = MakeLoop(env, config, {0x2ee24420, 0xd65f03c0});
    REQUIRE_FALSE((SupportedOperations(invalid_d) && SupportedTerminal(invalid_d)));
}

TEST_CASE("A64: LLVM vector long subtraction differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x6ee28420, // sub v0.2d, v1.2d, v2.2d
        0x6ee48463, // sub v3.2d, v3.2d, v4.2d (destination aliases lhs)
        0x6ee584c5, // sub v5.2d, v6.2d, v5.2d (destination aliases rhs)
        0x6ee88507, // sub v7.2d, v8.2d, v8.2d (identical operands)
        0x6ee38409, // sub v9.2d, v0.2d, v3.2d (chained results)
        0xb5ffff74, // cbnz x20, start
    });
    REQUIRE(block.CycleCount() == 6);
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::VectorSub64;
    }) >= 4);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array<std::uint64_t, 8> edges{
        0, 1, 2, 0x7fffffffffffffffULL, 0x8000000000000000ULL,
        0xfffffffffffffffeULL, 0xffffffffffffffffULL, 0x55555555aaaaaaaaULL,
    };
    std::mt19937_64 random{0x6ee28420};
    for (int trial = 0; trial < 400; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 256) {
            for (const unsigned reg : {3U, 4U, 5U, 6U, 8U}) {
                state.vector[reg] = {edges[(trial + reg) % edges.size()],
                                     edges[(trial / 8 + 3 * reg) % edges.size()]};
            }
            state.vector[1] = {edges[trial % edges.size()], edges[(trial / 64) % edges.size()]};
            state.vector[2] = {edges[(trial / 8) % edges.size()], edges[(trial / 8 + 3) % edges.size()]};
        }
        state.reg[20] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[20] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.sp = random();
        state.fpcr = random() & 0x07c00000;
        state.fpsr = random() & 0x0800009f;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.vector[7] == (std::array<std::uint64_t, 2>{0, 0}));
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }

    // The D-sized 1D encoding is reserved by the A64 translator, not a 64-bit lane SUB.
    auto invalid_d = MakeLoop(env, config, {0x2ee28420, 0xd65f03c0});
    REQUIRE_FALSE((SupportedOperations(invalid_d) && SupportedTerminal(invalid_d)));
}

TEST_CASE("A64: LLVM byte and half element broadcasts differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    constexpr std::array<std::uint8_t, 8> edges{0, 1, 0x7f, 0x80, 0xff, 0x55, 0xaa, 0x81};
    std::mt19937_64 random{0x4e1f07ff};
    for (const bool q : {true, false}) {
        std::vector<std::uint32_t> instructions;
        const std::uint32_t base = q ? 0x4e000400 : 0x0e000400;
        for (unsigned index = 0; index < 16; ++index) {
            // dup v[index].(16b|8b), v31.b[index]
            instructions.push_back(base | ((2 * index + 1) << 16) | (31U << 5) | index);
        }
        for (unsigned index = 0; index < 8; ++index) {
            // dup v[16+index].(8h|4h), v31.h[index]
            instructions.push_back(base | ((4 * index + 2) << 16) | (31U << 5) | (16 + index));
        }
        instructions.push_back(base | (30U << 16) | (29U << 5) | 29U); // dup v29, v29.h[7]
        instructions.push_back(base | (31U << 16) | (31U << 5) | 31U); // dup v31, v31.b[15]
        REQUIRE(instructions.size() == 26);
        instructions.push_back(0xb5000014 | ((0x80000U - 26U) << 5)); // cbnz x20, start
        auto block = MakeLoop(env, config, std::move(instructions));
        REQUIRE(block.CycleCount() == 27);
        REQUIRE(SupportedOperations(block));
        REQUIRE(SupportedTerminal(block));
        const auto byte_opcode = q ? IR::Opcode::VectorBroadcastElement8 :
                                     IR::Opcode::VectorBroadcastElementLower8;
        const auto half_opcode = q ? IR::Opcode::VectorBroadcastElement16 :
                                     IR::Opcode::VectorBroadcastElementLower16;
        REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [&](const auto& inst) {
            return inst.GetOpcode() == byte_opcode;
        }) == 17);
        REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [&](const auto& inst) {
            return inst.GetOpcode() == half_opcode;
        }) == 9);
        for (const auto [opcode, invalid_index] : {
                 std::pair{byte_opcode, std::uint8_t{16}}, std::pair{half_opcode, std::uint8_t{8}}}) {
            auto inst = std::find_if(block.instructions.begin(), block.instructions.end(), [&](const auto& candidate) {
                return candidate.GetOpcode() == opcode;
            });
            REQUIRE(inst != block.instructions.end());
            const auto original = inst->GetArg(1);
            inst->SetArg(1, IR::Value{invalid_index});
            REQUIRE_FALSE(SupportedOperation(*inst));
            inst->SetArg(1, original);
            REQUIRE(SupportedOperation(*inst));
        }
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (int trial = 0; trial < 320; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
            if (trial < 200) {
                for (const unsigned reg : {29U, 31U}) {
                    for (unsigned byte = 0; byte < 16; ++byte) {
                        const auto datum = trial < 96 ? std::uint8_t(17 + trial + 13 * byte + reg) :
                                                        edges[(trial + byte + reg) % edges.size()];
                        auto& lane = state.vector[reg][byte / 8];
                        const unsigned shift = 8 * (byte % 8);
                        lane = (lane & ~(std::uint64_t{0xff} << shift)) | (std::uint64_t{datum} << shift);
                    }
                }
            }
            state.reg[20] = trial % 2;
            state.ticks = block.CycleCount() * (state.reg[20] ? 1 + trial % 3 : 1);
            state.nzcv = random() & 0xf0000000;
            state.sp = random();
            state.fpcr = random() & 0x07c00000;
            state.fpsr = random() & 0x0800009f;
            const auto initial = state;
            probe.Run(&state);
            for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
            for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
            baseline.SetSP(initial.sp);
            baseline.SetPC(0);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
            baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("Q=" << q << " trial=" << trial);
            for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                INFO("register=" << reg);
                REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
            }
            for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
                INFO("vector=" << vec);
                REQUIRE(state.vector[vec] == baseline.GetVector(vec));
            }
            if (!q) {
                for (unsigned reg = 0; reg < 24; ++reg) REQUIRE(state.vector[reg][1] == 0);
                REQUIRE(state.vector[29][1] == 0);
                REQUIRE(state.vector[31][1] == 0);
            }
            REQUIRE(state.sp == baseline.GetSP());
            REQUIRE(state.nzcv == baseline.GetPstate());
            REQUIRE(state.fpcr == baseline.GetFpcr());
            REQUIRE(state.fpsr == baseline.GetFpsr());
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
        }
    }
}

TEST_CASE("A64: LLVM vector integer lane and bitwise differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x4e180420, // dup v0.2d, v1.d[1]
        0x4e140462, // dup v2.4s, v3.s[2]
        0x4e080ca4, // dup v4.2d, x5
        0x4e281ce6, // and v6.16b, v7.16b, v8.16b
        0x6e2b1d49, // eor v9.16b, v10.16b, v11.16b
        0x0e6129ac, // xtn v12.4h, v13.4s
        0x5e0805ee, // mov d14, v15.d[0]
        0x6ee0fa30, // fneg v16.2d, v17.2d
        0xb5ffff14, // cbnz x20, start
    });
    auto source = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::A64GetQ &&
               static_cast<std::size_t>(inst.GetArg(0).GetA64VecRef()) == 17;
    });
    auto destination = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::A64SetQ &&
               static_cast<std::size_t>(inst.GetArg(0).GetA64VecRef()) == 16;
    });
    REQUIRE(source != block.instructions.end());
    REQUIRE(destination != block.instructions.end());
    auto negate = block.PrependNewInst(destination, IR::Opcode::FPVectorNeg64, {IR::Value{&*source}});
    destination->SetArg(1, IR::Value{&*negate});
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 9);
    std::set<IR::Opcode> operations;
    for (const auto& inst : block.instructions) operations.insert(inst.GetOpcode());
    REQUIRE(operations.contains(IR::Opcode::VectorBroadcastElement32));
    REQUIRE(operations.contains(IR::Opcode::VectorBroadcastElement64));
    REQUIRE(operations.contains(IR::Opcode::VectorBroadcast64));
    REQUIRE(operations.contains(IR::Opcode::VectorAnd));
    REQUIRE(operations.contains(IR::Opcode::VectorEor));
    REQUIRE(operations.contains(IR::Opcode::VectorNarrow32));
    REQUIRE(operations.contains(IR::Opcode::VectorZeroExtend64));
    REQUIRE(operations.contains(IR::Opcode::FPVectorNeg64));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0xffff},
        std::uint64_t{0x80000000}, std::uint64_t{0xffffffff},
        std::uint64_t{0x8000000000000000ULL}, std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0x5eed123};
    for (int trial = 0; trial < 320; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 196) {
            state.reg[5] = boundaries[trial % boundaries.size()];
            state.vector[1] = {boundaries[trial % boundaries.size()], boundaries[(trial / 7) % boundaries.size()]};
            state.vector[3] = {boundaries[(trial / 7) % boundaries.size()], boundaries[trial % boundaries.size()]};
            state.vector[13] = {boundaries[trial % boundaries.size()], boundaries[(trial / 7) % boundaries.size()]};
            state.vector[17] = {trial % 2 ? 0x7ff8000000000001ULL : 0x8000000000000000ULL,
                                trial % 3 ? 0x7ff0000000000001ULL : 0xfff0000000000000ULL};
        }
        state.reg[20] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[20] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = trial % 2 ? 0 : 1ULL << 24;
        state.fpsr = trial % 3 == 0 ? 1 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM vector integer broadcast and word arithmetic differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x4e020c20, // dup v0.8h, w1
        0x4e040c62, // dup v2.4s, w3
        0x4ea21c04, // orr v4.16b, v0.16b, v2.16b
        0x4ea98487, // add v7.4s, v4.4s, v9.4s
        0x4eac9cea, // mul v10.4s, v7.4s, v12.4s
        0x6f21054d, // ushr v13.4s, v10.4s, #31
        0x6f2005af, // ushr v15.4s, v13.4s, #32
        0x4e1c05f1, // dup v17.4s, v15.s[3]
        0x0eb51e33, // orr v19.8b, v17.8b, v21.8b
        0x0eb88676, // add v22.2s, v19.2s, v24.2s
        0x0ebb9ed9, // mul v25.2s, v22.2s, v27.2s
        0x2f3f073c, // ushr v28.2s, v25.2s, #1
        0xb5fffe94, // cbnz x20, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 13);
    for (const auto opcode : {IR::Opcode::VectorBroadcast16, IR::Opcode::VectorBroadcast32,
                              IR::Opcode::VectorOr, IR::Opcode::VectorAdd32,
                              IR::Opcode::VectorMultiply32, IR::Opcode::VectorLogicalShiftRight32}) {
        INFO("IR opcode=" << IR::GetNameOf(opcode));
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [opcode](const auto& inst) {
            return inst.GetOpcode() == opcode;
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0xffff},
        std::uint64_t{0x80000000}, std::uint64_t{0xffffffff},
        std::uint64_t{0xaaaaaaaa55555555ULL}, std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0x10000a64};
    for (int trial = 0; trial < 240; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 196) {
            state.reg[1] = boundaries[trial % boundaries.size()];
            state.reg[3] = boundaries[(trial / 7) % boundaries.size()];
            for (const auto reg : {9, 12, 21, 24, 27}) {
                state.vector[reg] = {boundaries[trial % boundaries.size()],
                                     boundaries[(trial / 7) % boundaries.size()]};
            }
        }
        state.reg[20] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[20] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.sp = random();
        state.fpcr = random() & 0x07c00000;
        state.fpsr = random() & 0x0800009f;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM unsigned variable byte and half shifts differential", "[a64][llvm-probe]") {
    using namespace oaknut::util;
    A64TestEnv env;
    A64::UserConfig config{};
    std::vector<std::uint32_t> instructions;
    oaknut::VectorCodeGenerator code{instructions, nullptr};
    code.USHL(V0.B16(), V1.B16(), V2.B16());
    code.USHL(V3.B8(), V4.B8(), V5.B8());
    code.USHL(V6.H8(), V7.H8(), V8.H8());
    code.USHL(V9.H4(), V10.H4(), V11.H4());
    code.USHL(V12.B16(), V12.B16(), V13.B16());
    code.USHL(V14.B8(), V15.B8(), V14.B8());
    code.USHL(V16.H8(), V16.H8(), V16.H8());
    code.USHL(V17.H4(), V18.H4(), V17.H4());
    code.USHL(V19.B16(), V20.B16(), V20.B16());
    code.USHL(V21.H4(), V21.H4(), V22.H4());
    code.SUB(V24.B16(), V24.B16(), V25.B16());
    code.SUB(V26.B8(), V27.B8(), V26.B8());
    instructions.push_back(0xb5fffe97); // cbnz x23, start
    auto block = MakeLoop(env, config, std::move(instructions));
    REQUIRE(block.CycleCount() == 13);
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::VectorLogicalVShift8;
    }) == 5);
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::VectorLogicalVShift16;
    }) == 5);
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::VectorSub8;
    }) == 2);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array<std::uint8_t, 22> counts{
        0, 1, 2, 6, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 127,
        128, 192, 224, 240, 248, 249, 255,
    };
    constexpr std::array<std::uint8_t, 8> data{0, 1, 0x7f, 0x80, 0xff, 0x55, 0xaa, 0x81};
    std::mt19937_64 random{0x6e20bb9c};
    for (int trial = 0; trial < 400; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 256) {
            for (const unsigned reg : {1U, 4U, 7U, 10U, 12U, 15U, 16U, 18U, 20U, 21U, 24U, 25U, 26U, 27U}) {
                for (unsigned lane = 0; lane < 16; ++lane) {
                    const auto byte = data[(trial + lane + reg) % data.size()];
                    auto& word = state.vector[reg][lane / 8];
                    word = (word & ~(std::uint64_t{0xff} << (8 * (lane % 8)))) |
                           (std::uint64_t{byte} << (8 * (lane % 8)));
                }
            }
            for (const unsigned reg : {2U, 5U, 8U, 11U, 13U, 14U, 16U, 17U, 20U, 22U}) {
                const bool half = reg == 8 || reg == 11 || reg == 16 || reg == 17 || reg == 22;
                for (unsigned lane = 0; lane < (half ? 8U : 16U); ++lane) {
                    const auto low = counts[(trial + lane + reg) % counts.size()];
                    const unsigned byte_index = lane * (half ? 2 : 1);
                    auto& word = state.vector[reg][byte_index / 8];
                    const unsigned shift = 8 * (byte_index % 8);
                    word = (word & ~(std::uint64_t{0xff} << shift)) | (std::uint64_t{low} << shift);
                    if (half) {
                        const unsigned high_shift = shift + 8;
                        word = (word & ~(std::uint64_t{0xff} << high_shift)) |
                               ((random() & 0xff) << high_shift);
                    }
                }
            }
        }
        state.reg[23] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[23] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.sp = random();
        state.fpcr = random() & 0x07c00000;
        state.fpsr = random() & 0x0800009f;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        for (const unsigned reg : {3U, 9U, 14U, 17U, 21U, 26U}) REQUIRE(state.vector[reg][1] == 0);
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM unsigned variable word shifts differential", "[a64][llvm-probe]") {
    using namespace oaknut::util;
    A64TestEnv env;
    A64::UserConfig config{};
    std::vector<std::uint32_t> instructions;
    oaknut::VectorCodeGenerator code{instructions, nullptr};
    code.USHL(V0.S4(), V1.S4(), V2.S4());
    code.USHL(V3.S2(), V4.S2(), V5.S2());
    code.USHL(V6.S4(), V6.S4(), V7.S4());
    code.USHL(V8.S4(), V9.S4(), V8.S4());
    code.USHL(V10.S2(), V10.S2(), V10.S2());
    instructions.push_back(0xb5ffff74); // cbnz x20, start
    auto block = MakeLoop(env, config, std::move(instructions));
    REQUIRE(block.CycleCount() == 6);
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::VectorLogicalVShift32;
    }) == 5);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array<std::uint8_t, 12> counts{
        0, 1, 31, 32, 33, 127, 128, 223, 224, 225, 255, 254,
    };
    constexpr std::array<std::uint32_t, 4> data{0x80000001, 0xffffffff, 1, 0x7fffffff};
    std::mt19937_64 random{0x132a64};
    for (int trial = 0; trial < 320; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 192) {
            auto set_words = [&](unsigned reg, const std::array<std::uint32_t, 4>& words) {
                state.vector[reg] = {std::uint64_t{words[0]} | std::uint64_t{words[1]} << 32,
                                     std::uint64_t{words[2]} | std::uint64_t{words[3]} << 32};
            };
            for (const unsigned reg : {1U, 4U, 6U, 9U}) {
                std::array<std::uint32_t, 4> words{};
                for (unsigned lane = 0; lane < 4; ++lane) words[lane] = data[(trial + lane) % data.size()];
                set_words(reg, words);
            }
            for (const unsigned reg : {2U, 5U, 7U, 8U, 10U}) {
                std::array<std::uint32_t, 4> words{};
                for (unsigned lane = 0; lane < 4; ++lane) {
                    const auto low = counts[(trial + lane + reg) % counts.size()];
                    words[lane] = (static_cast<std::uint32_t>(random()) & 0xffffff00U) | low;
                    if (reg == 10) words[lane] |= 0x80000000U;
                }
                set_words(reg, words);
            }
        }
        state.reg[20] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[20] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.sp = random();
        state.fpcr = random() & 0x07c00000;
        state.fpsr = random() & 0x0800009f;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.vector[3][1] == 0);
        REQUIRE(state.vector[10][1] == 0);
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM vector half equality and scalar high arithmetic differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x4e010c20, // dup v0.16b, w1
        0x6e648c62, // cmeq v2.8h, v3.8h, v4.8h
        0x6e205845, // mvn v5.16b, v2.16b
        0x2f20a4e6, // ushll v6.2d, v7.2s, #0 (uxtl)
        0x4f3f54a8, // shl v8.4s, v5.4s, #31
        0x0f2154c9, // shl v9.2s, v6.2s, #1
        0x9bcc7d6a, // umulh x10, x11, x12
        0x5ac011cd, // clz w13, w14
        0x2e648c6f, // cmeq v15.4h, v3.4h, v4.4h
        0x2e2059f0, // mvn v16.8b, v15.8b
        0xb5fffed4, // cbnz x20, start
    });
    // UXTL #0 emits an identity 64-bit lane shift after zero-extension.
    unsigned removed_zero_shifts = 0;
    for (auto& inst : block.instructions) {
        if (inst.GetOpcode() == IR::Opcode::VectorLogicalShiftLeft64 &&
            inst.GetArg(1).IsImmediate() && inst.GetArg(1).GetImmediateAsU64() == 0) {
            inst.ReplaceUsesWith(inst.GetArg(0));
            ++removed_zero_shifts;
        }
    }
    REQUIRE(removed_zero_shifts == 1);
    Optimization::Optimize(block, config, {});
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 11);
    for (const auto opcode : {IR::Opcode::VectorEqual16, IR::Opcode::VectorNot,
                              IR::Opcode::VectorZeroExtend32, IR::Opcode::VectorLogicalShiftLeft32,
                              IR::Opcode::VectorBroadcast8, IR::Opcode::UnsignedMultiplyHigh64,
                              IR::Opcode::CountLeadingZeros32}) {
        INFO("IR opcode=" << IR::GetNameOf(opcode));
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [opcode](const auto& inst) {
            return inst.GetOpcode() == opcode;
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0xffff},
        std::uint64_t{0x80000000}, std::uint64_t{0xffffffff},
        std::uint64_t{0x8000000000000000ULL}, std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0x1033a64};
    for (int trial = 0; trial < 320; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 196) {
            state.reg[1] = boundaries[trial % boundaries.size()];
            state.reg[11] = boundaries[trial % boundaries.size()];
            state.reg[12] = boundaries[(trial / 7) % boundaries.size()];
            state.reg[14] = boundaries[(trial / 7) % boundaries.size()];
            state.vector[7] = {boundaries[trial % boundaries.size()], boundaries[(trial / 7) % boundaries.size()]};
        }
        state.vector[4] = trial % 3 == 0 ? state.vector[3] :
                          trial % 3 == 1 ? std::array{state.vector[3][0] ^ 0x0000ffff0000ffffULL,
                                                      state.vector[3][1] ^ 0xffff0000ffff0000ULL} :
                                           state.vector[4];
        state.reg[20] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[20] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.sp = random();
        state.fpcr = random() & 0x07c00000;
        state.fpsr = random() & 0x0800009f;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM signed word min, lane shuffles, and halfword shifts differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x4ea26c20, // smin v0.4s, v1.4s, v2.4s
        0x0ea56c83, // smin v3.2s, v4.2s, v5.2s
        0x4e4818e6, // uzp1 v6.8h, v7.8h, v8.8h
        0x4e0b7949, // zip2 v9.16b, v10.16b, v11.16b
        0x6f1005ac, // ushr v12.8h, v13.8h, #16
        0x2f1f05ee, // ushr v14.4h, v15.4h, #1
        0x6f1f0630, // ushr v16.8h, v17.8h, #1
        0x2f100672, // ushr v18.4h, v19.4h, #16
        0xb5ffff14, // cbnz x20, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 9);
    for (const auto opcode : {IR::Opcode::VectorMinS32, IR::Opcode::VectorDeinterleaveEven16,
                              IR::Opcode::VectorInterleaveUpper8, IR::Opcode::VectorLogicalShiftRight16}) {
        INFO("IR opcode=" << IR::GetNameOf(opcode));
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [opcode](const auto& inst) {
            return inst.GetOpcode() == opcode;
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x0000000080000000ULL},
        std::uint64_t{0x000000007fffffffULL}, std::uint64_t{0x7fffffff80000000ULL},
        std::uint64_t{0x800000007fffffffULL}, std::uint64_t{0x8000800080008000ULL},
        std::uint64_t{0x0102030405060708ULL}, std::uint64_t{0xff00ff00ff00ff00ULL},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0x16a64b51};
    for (int trial = 0; trial < 400; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 300) {
            for (const auto source : {1, 2, 4, 5, 7, 8, 10, 11, 13, 15, 17, 19}) {
                state.vector[source] = {boundaries[(trial + source) % boundaries.size()],
                                        boundaries[(trial / 10 + source) % boundaries.size()]};
            }
        }
        state.vector[2] = trial % 3 == 0 ? state.vector[1] : state.vector[2];
        state.reg[20] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[20] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.sp = random();
        state.fpcr = random() & 0x07c00000;
        state.fpsr = random() & 0x0800009f;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM word max, lower-byte interleave, and byte narrowing differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x4ea26420, // smax v0.4s, v1.4s, v2.4s
        0x0ea56483, // smax v3.2s, v4.2s, v5.2s
        0x6ea864e6, // umax v6.4s, v7.4s, v8.4s
        0x2eab6549, // umax v9.2s, v10.2s, v11.2s
        0x4e0e39ac, // zip1 v12.16b, v13.16b, v14.16b
        0x0e212a0f, // xtn v15.8b, v16.8h
        0x4e212a51, // xtn2 v17.16b, v18.8h
        0xb5ffff34, // cbnz x20, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 8);
    for (const auto opcode : {IR::Opcode::VectorMaxS32, IR::Opcode::VectorMaxU32,
                              IR::Opcode::VectorInterleaveLower8, IR::Opcode::VectorInterleaveLower64,
                              IR::Opcode::VectorNarrow16}) {
        INFO("IR opcode=" << IR::GetNameOf(opcode));
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [opcode](const auto& inst) {
            return inst.GetOpcode() == opcode;
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x0000000080000000ULL},
        std::uint64_t{0x000000007fffffffULL}, std::uint64_t{0x7fffffff80000000ULL},
        std::uint64_t{0x800000007fffffffULL}, std::uint64_t{0x8000800080008000ULL},
        std::uint64_t{0x0102030405060708ULL}, std::uint64_t{0xff00ff00ff00ff00ULL},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0x16975a64};
    for (int trial = 0; trial < 400; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 300) {
            for (const auto source : {1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 18}) {
                state.vector[source] = {boundaries[(trial + source) % boundaries.size()],
                                        boundaries[(trial / 10 + source) % boundaries.size()]};
            }
        }
        state.vector[2] = trial % 3 == 0 ? state.vector[1] : state.vector[2];
        state.reg[20] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[20] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.sp = random();
        state.fpcr = random() & 0x07c00000;
        state.fpsr = random() & 0x0800009f;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM word equality, upper halfword interleave, and long shifts differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x6ea28c20, // cmeq v0.4s, v1.4s, v2.4s
        0x2ea58c83, // cmeq v3.2s, v4.2s, v5.2s
        0x4e4878e6, // zip2 v6.8h, v7.8h, v8.8h
        0x6f400549, // ushr v9.2d, v10.2d, #64
        0x6f7f058b, // ushr v11.2d, v12.2d, #1
        0x4f7f55cd, // shl v13.2d, v14.2d, #63
        0x4f40560f, // shl v15.2d, v16.2d, #0
        0x4e533a51, // zip1 v17.8h, v18.8h, v19.8h
        0xb5ffff14, // cbnz x20, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 9);
    for (const auto opcode : {IR::Opcode::VectorEqual32, IR::Opcode::VectorInterleaveUpper16,
                              IR::Opcode::VectorInterleaveLower16,
                              IR::Opcode::VectorLogicalShiftRight64, IR::Opcode::VectorLogicalShiftLeft64}) {
        INFO("IR opcode=" << IR::GetNameOf(opcode));
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [opcode](const auto& inst) {
            return inst.GetOpcode() == opcode;
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x0000000080000000ULL},
        std::uint64_t{0x000000007fffffffULL}, std::uint64_t{0x7fffffff80000000ULL},
        std::uint64_t{0x800000007fffffffULL}, std::uint64_t{0x8000800080008000ULL},
        std::uint64_t{0x0102030405060708ULL}, std::uint64_t{0xff00ff00ff00ff00ULL},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0x6451a64};
    for (int trial = 0; trial < 400; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 300) {
            for (const auto source : {1, 2, 4, 5, 7, 8, 10, 12, 14, 16, 18, 19}) {
                state.vector[source] = {boundaries[(trial + source) % boundaries.size()],
                                        boundaries[(trial / 10 + source) % boundaries.size()]};
            }
        }
        if (trial % 3 == 0) state.vector[2] = state.vector[1];
        if (trial % 3 == 1) state.vector[5][0] = state.vector[4][0];
        state.reg[20] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[20] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.sp = random();
        state.fpcr = random() & 0x07c00000;
        state.fpsr = random() & 0x0800009f;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM word packing, byte reverse, and vector width conversion differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0xdac00820, // rev32 x0, x1
        0x2f10a462, // uxtl v2.4s, v3.4h
        0x0ea128a4, // xtn v4.2s, v5.2d
        0x4ea128e6, // xtn2 v6.4s, v7.2d
        0xdac00128, // rbit x8, x9
        0xb5ffff74, // cbnz x20, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 6);
    for (const auto opcode : {IR::Opcode::Pack2x32To1x64, IR::Opcode::ByteReverseWord,
                              IR::Opcode::VectorZeroExtend16, IR::Opcode::VectorNarrow64}) {
        INFO("IR opcode=" << IR::GetNameOf(opcode));
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [opcode](const auto& inst) {
            return inst.GetOpcode() == opcode;
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x0000000080000000ULL},
        std::uint64_t{0x000000007fffffffULL}, std::uint64_t{0x7fffffff80000000ULL},
        std::uint64_t{0x800000007fffffffULL}, std::uint64_t{0x8000800080008000ULL},
        std::uint64_t{0x0102030405060708ULL}, std::uint64_t{0xff00ff00ff00ff00ULL},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0x325a64b51};
    for (int trial = 0; trial < 400; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 300) {
            state.reg[1] = boundaries[trial % boundaries.size()];
            state.reg[9] = boundaries[(trial / 10) % boundaries.size()];
            for (const auto source : {3, 5, 6, 7}) {
                state.vector[source] = {boundaries[(trial + source) % boundaries.size()],
                                        boundaries[(trial / 10 + source) % boundaries.size()]};
            }
        }
        state.reg[20] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[20] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.sp = random();
        state.fpcr = random() & 0x07c00000;
        state.fpsr = random() & 0x0800009f;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM byte widening and signed lanes differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x4e821820, // uzp1 v0.4s, v1.4s, v2.4s
        0x2f08a483, // uxtl v3.8h, v4.8b
        0x4e60b8c5, // abs v5.8h, v6.8h
        0x0e60b907, // abs v7.4h, v8.4h
        0x4f200549, // sshr v9.4s, v10.4s, #32
        0x0f3f058b, // sshr v11.2s, v12.2s, #1
        0x4f3f05cd, // sshr v13.4s, v14.4s, #1
        0x0f20060f, // sshr v15.2s, v16.2s, #32
        0x2f0ba651, // ushll v17.8h, v18.8b, #3
        0xb5fffef4, // cbnz x20, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 10);
    for (const auto opcode : {IR::Opcode::VectorDeinterleaveEven32, IR::Opcode::VectorZeroExtend8,
                              IR::Opcode::VectorAbs16, IR::Opcode::VectorArithmeticShiftRight32,
                              IR::Opcode::VectorLogicalShiftLeft16}) {
        INFO("IR opcode=" << IR::GetNameOf(opcode));
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [opcode](const auto& inst) {
            return inst.GetOpcode() == opcode;
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x0000000080000000ULL},
        std::uint64_t{0x000000007fffffffULL}, std::uint64_t{0x7fffffff80000000ULL},
        std::uint64_t{0x800000007fffffffULL}, std::uint64_t{0x8000800080008000ULL},
        std::uint64_t{0x0102030405060708ULL}, std::uint64_t{0xff00ff00ff00ff00ULL},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0x8a64b51};
    for (int trial = 0; trial < 400; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 300) {
            for (const auto source : {1, 2, 4, 6, 8, 10, 12, 14, 16, 18}) {
                state.vector[source] = {boundaries[(trial + source) % boundaries.size()],
                                        boundaries[(trial / 10 + source) % boundaries.size()]};
            }
        }
        state.reg[20] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[20] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.sp = random();
        state.fpcr = random() & 0x07c00000;
        state.fpsr = random() & 0x0800009f;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM residual integer vector differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x4e021820, // uzp1 v0.16b, v1.16b, v2.16b
        0x4ec51883, // uzp1 v3.2d, v4.2d, v5.2d
        0x4e8838e6, // zip1 v6.4s, v7.4s, v8.4s
        0x4e6b3549, // cmgt v9.8h, v10.8h, v11.8h
        0x0e6e35ac, // cmgt v12.4h, v13.4h, v14.4h
        0x4e31be0f, // addp v15.16b, v16.16b, v17.16b
        0x0e34be72, // addp v18.8b, v19.8b, v20.8b
        0x4e205ad5, // cnt v21.16b, v22.16b
        0x0e205b17, // cnt v23.8b, v24.8b
        0x6efb8f59, // cmeq v25.2d, v26.2d, v27.2d
        0xb5fffed4, // cbnz x20, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 11);
    for (const auto opcode : {IR::Opcode::VectorDeinterleaveEven8, IR::Opcode::VectorDeinterleaveEven64,
                              IR::Opcode::VectorInterleaveLower32, IR::Opcode::VectorGreaterS16,
                              IR::Opcode::VectorPairedAdd8, IR::Opcode::VectorPairedAddLower8,
                              IR::Opcode::VectorPopulationCount,
                              IR::Opcode::VectorEqual64}) {
        INFO("IR opcode=" << IR::GetNameOf(opcode));
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [opcode](const auto& inst) {
            return inst.GetOpcode() == opcode;
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x0101010101010101ULL},
        std::uint64_t{0x7f80ff007f80ff00ULL}, std::uint64_t{0x8000800080008000ULL},
        std::uint64_t{0x5555aaaa5555aaaaULL}, std::uint64_t{0xfefdfcfbfaf9f8f7ULL},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0x381627a64};
    for (int trial = 0; trial < 400; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 320) {
            for (const auto source : {1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 19, 20, 22, 24, 26, 27}) {
                state.vector[source] = {boundaries[(trial + source) % boundaries.size()],
                                        boundaries[(trial / 8 + source) % boundaries.size()]};
            }
        }
        state.vector[27] = trial % 2 == 0 ? state.vector[26] : state.vector[27];
        state.reg[20] = trial % 2;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        state.sp = random();
        state.fpcr = random() & 0x07c00000;
        state.fpsr = random() & 0x0800009f;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM residual lane arithmetic differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x4e628420, // add v0.8h, v1.8h, v2.8h
        0x0e658483, // add v3.4h, v4.4h, v5.4h
        0x6ea884e6, // sub v6.4s, v7.4s, v8.4s
        0x2eab8549, // sub v9.2s, v10.2s, v11.2s
        0x6e2e65ac, // umax v12.16b, v13.16b, v14.16b
        0x2e31660f, // umax v15.8b, v16.8b, v17.8b
        0x6eb46e72, // umin v18.4s, v19.4s, v20.4s
        0x2eb76ed5, // umin v21.2s, v22.2s, v23.2s
        0x4e9a7b38, // zip2 v24.4s, v25.4s, v26.4s
        0x0f10a79b, // sxtl v27.4s, v28.4h
        0x6e600bdd, // rev32 v29.8h, v30.8h
        0x2e600820, // rev32 v0.4h, v1.4h
        0xb5fffe94, // cbnz x20, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 13);
    for (const auto opcode : {IR::Opcode::VectorAdd16, IR::Opcode::VectorSub32,
                              IR::Opcode::VectorMaxU8, IR::Opcode::VectorMinU32,
                              IR::Opcode::VectorInterleaveUpper32, IR::Opcode::VectorSignExtend16,
                              IR::Opcode::VectorReverseElementsInWordGroups16}) {
        INFO("IR opcode=" << IR::GetNameOf(opcode));
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [opcode](const auto& inst) {
            return inst.GetOpcode() == opcode;
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x0001000100010001ULL},
        std::uint64_t{0x7f80ff007f80ff00ULL}, std::uint64_t{0x8000800080008000ULL},
        std::uint64_t{0x5555aaaa5555aaaaULL}, std::uint64_t{0xfefdfcfbfaf9f8f7ULL},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0x927136aa64};
    for (int trial = 0; trial < 400; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 320) {
            for (const auto source : {1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 19, 20, 22, 23, 25, 26, 28, 30}) {
                state.vector[source] = {boundaries[(trial + source) % boundaries.size()],
                                        boundaries[(trial / 8 + source) % boundaries.size()]};
            }
        }
        state.reg[20] = trial % 2;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        state.sp = random();
        state.fpcr = random() & 0x07c00000;
        state.fpsr = random() & 0x0800009f;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM 64-bit vector paired add differential", "[a64][llvm-probe]") {
    struct Registers { std::uint32_t rd, rn, rm; };
    constexpr std::array aliases{
        Registers{0, 1, 2}, Registers{1, 1, 2}, Registers{2, 1, 2},
        Registers{1, 1, 1}, Registers{31, 31, 30}, Registers{31, 31, 31},
    };
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{2},
        std::uint64_t{0x7fffffffffffffffULL}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{0xfffffffffffffffeULL}, std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xa64add2d};
    for (const auto alias : aliases) {
        A64TestEnv env;
        A64::UserConfig config{};
        const auto instruction = 0x4ee0bc00 | alias.rm << 16 | alias.rn << 5 | alias.rd; // addp vd.2d, vn.2d, vm.2d
        auto block = MakeLoop(env, config, {instruction, 0x14000001}); // b +4
        INFO("rd=" << alias.rd << " rn=" << alias.rn << " rm=" << alias.rm);
        REQUIRE(block.CycleCount() == 2);
        REQUIRE(SupportedOperations(block));
        REQUIRE(SupportedTerminal(block));
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::VectorPairedAdd64;
        }));
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (std::size_t trial = 0; trial < boundaries.size() * boundaries.size() * 2 + 128; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
            if (trial < boundaries.size() * boundaries.size() * 2) {
                state.vector[alias.rn] = {boundaries[trial % boundaries.size()],
                                          boundaries[(trial / boundaries.size()) % boundaries.size()]};
                state.vector[alias.rm] = {boundaries[(trial + 3) % boundaries.size()],
                                          boundaries[(trial / 3 + 5) % boundaries.size()]};
            }
            state.ticks = block.CycleCount();
            state.nzcv = random() & 0xf0000000;
            state.sp = random();
            state.fpcr = random() & 0x07c00000;
            state.fpsr = random() & 0x0800009f;
            const auto initial = state;
            const std::array expected{
                initial.vector[alias.rn][0] + initial.vector[alias.rn][1],
                initial.vector[alias.rm][0] + initial.vector[alias.rm][1],
            };
            probe.Run(&state);
            for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
            for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
            baseline.SetSP(initial.sp);
            baseline.SetPC(0);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
            baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("trial=" << trial);
            REQUIRE(state.vector[alias.rd] == expected);
            for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                INFO("register=" << reg);
                REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
            }
            for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
                INFO("vector=" << vec);
                REQUIRE(state.vector[vec] == baseline.GetVector(vec));
            }
            REQUIRE(state.sp == baseline.GetSP());
            REQUIRE(state.nzcv == baseline.GetPstate());
            REQUIRE(state.fpcr == baseline.GetFpcr());
            REQUIRE(state.fpsr == baseline.GetFpsr());
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
        }
    }

    A64TestEnv env;
    A64::UserConfig config{};
    auto other_width = MakeLoop(env, config, {0x4ea0bc00, 0x14000001}); // addp v0.4s, v0.4s, v0.4s
    REQUIRE(std::any_of(other_width.instructions.begin(), other_width.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::VectorPairedAdd32;
    }));
    REQUIRE_FALSE(SupportedOperations(other_width));
    auto reserved = MakeLoop(env, config, {0x0ee0bc00, 0x14000001}); // reserved addp v0.1d form
    REQUIRE(std::none_of(reserved.instructions.begin(), reserved.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::VectorPairedAdd64;
    }));
    REQUIRE_FALSE((SupportedOperations(reserved) && SupportedTerminal(reserved)));
}

TEST_CASE("A64: LLVM paired unsigned lanes and byte equality differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x6ea2a420, // umaxp v0.4s, v1.4s, v2.4s
        0x6e25a483, // umaxp v3.16b, v4.16b, v5.16b
        0x6e28ace6, // uminp v6.16b, v7.16b, v8.16b
        0x4eeb8549, // add v9.2d, v10.2d, v11.2d
        0x6e2e8dac, // cmeq v12.16b, v13.16b, v14.16b
        0x2e318e0f, // cmeq v15.8b, v16.8b, v17.8b
        0x13001e72, // sxtb w18, w19
        0xd360fed5, // lsr x21, x22, #32
        0xb5ffff14, // cbnz x20, start
    });
    auto masked = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        if (inst.GetOpcode() != IR::Opcode::And64 || !inst.GetArg(1).IsImmediate() ||
            inst.GetArg(1).GetImmediateAsU64() != 0xffffffffULL || inst.GetArg(0).IsImmediate()) return false;
        const auto* rotate = inst.GetArg(0).GetInstRecursive();
        return rotate->GetOpcode() == IR::Opcode::BitRotateRight64 && rotate->GetArg(1).IsImmediate() &&
               rotate->GetArg(1).GetImmediateAsU64() == 32;
    });
    REQUIRE(masked != block.instructions.end());
    // ROR #32 masked to 32 bits is the zero-extended high word.
    auto high = block.PrependNewInst(masked, IR::Opcode::MostSignificantWord,
        {masked->GetArg(0).GetInstRecursive()->GetArg(0)});
    auto extended = block.PrependNewInst(masked, IR::Opcode::ZeroExtendWordToLong, {IR::Value{&*high}});
    masked->ReplaceUsesWith(IR::Value{&*extended});
    Optimization::Optimize(block, config, {});
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 9);
    for (const auto opcode : {IR::Opcode::VectorPairedMaxU32, IR::Opcode::VectorPairedMaxU8,
                              IR::Opcode::VectorPairedMinU8, IR::Opcode::VectorAdd64,
                              IR::Opcode::VectorEqual8, IR::Opcode::MostSignificantWord,
                              IR::Opcode::SignExtendByteToWord}) {
        INFO("IR opcode=" << IR::GetNameOf(opcode));
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [opcode](const auto& inst) {
            return inst.GetOpcode() == opcode;
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x7f},
        std::uint64_t{0x80}, std::uint64_t{0xff},
        std::uint64_t{0xffffffff00000000ULL}, std::uint64_t{0x8000000000000000ULL},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0x1393a64};
    for (int trial = 0; trial < 320; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 256) {
            state.reg[19] = boundaries[trial % boundaries.size()];
            state.reg[22] = boundaries[(trial / 8) % boundaries.size()];
            for (const auto reg : {1, 2, 4, 5, 7, 8, 10, 11}) {
                state.vector[reg] = {boundaries[trial % boundaries.size()], boundaries[(trial / 8) % boundaries.size()]};
            }
        }
        state.vector[14] = trial % 3 == 0 ? state.vector[13] :
                           trial % 3 == 1 ? std::array{state.vector[13][0] ^ 0x00ff00ff00ff00ffULL,
                                                       state.vector[13][1] ^ 0xff00ff00ff00ff00ULL} :
                                            state.vector[14];
        state.vector[17] = trial % 2 == 0 ? state.vector[16] :
                           std::array{state.vector[16][0] ^ 0x0000ff000000ff00ULL, state.vector[17][1]};
        state.reg[20] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[20] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.sp = random();
        state.fpcr = random() & 0x07c00000;
        state.fpsr = random() & 0x0800009f;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM sign-extend byte to long differential", "[a64][llvm-probe][signext-byte-long]") {
    struct Registers { unsigned destination; unsigned source; };
    constexpr std::array aliases{
        Registers{0, 1}, Registers{1, 1}, Registers{2, 1}, Registers{0, 0}, Registers{30, 30},
    };
    constexpr std::array bytes{0x00U, 0x01U, 0x7fU, 0x80U, 0x81U, 0xffU};
    std::mt19937_64 random{0x517eb8};
    for (const auto& alias : aliases) {
        A64TestEnv env;
        A64::UserConfig config{};
        const auto instruction = 0x93401c00U | alias.source << 5 | alias.destination;
        auto block = MakeLoop(env, config, {instruction, 0x14000001}); // SXTB Xd, Wn; B +4
        INFO("destination=" << alias.destination << " source=" << alias.source);
        REQUIRE(block.CycleCount() == 2);
        REQUIRE(SupportedOperations(block));
        REQUIRE(SupportedTerminal(block));
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::SignExtendByteToLong;
        }));
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (std::size_t trial = 0; trial < 256; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
            const auto low = trial < bytes.size() * 8 ? bytes[trial % bytes.size()] :
                static_cast<unsigned>(random() & 0xff);
            state.reg[alias.source] = (random() & ~0xffULL) | low;
            state.pc = 0;
            state.ticks = block.CycleCount();
            state.sp = random();
            state.nzcv = random() & 0xf0000000;
            state.fpcr = random() & 0x07c00000;
            state.fpsr = random() & 0x0800009f;
            const auto initial = state;
            probe.entry(&state);
            baseline.SetRegisters(initial.reg);
            baseline.SetVectors(initial.vector);
            baseline.SetSP(initial.sp);
            baseline.SetPC(initial.pc);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
            baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("trial=" << trial << " low=" << low);
            const auto expected = static_cast<std::uint64_t>(static_cast<std::int64_t>(
                static_cast<std::int8_t>(low)));
            REQUIRE(state.reg[alias.destination] == expected);
            REQUIRE(state.reg == baseline.GetRegisters());
            REQUIRE(state.vector == baseline.GetVectors());
            REQUIRE(state.sp == baseline.GetSP());
            REQUIRE(state.nzcv == baseline.GetPstate());
            REQUIRE(state.fpcr == baseline.GetFpcr());
            REQUIRE(state.fpsr == baseline.GetFpsr());
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.consumed_cycles == block.CycleCount());
        }
    }
}

TEST_CASE("A64: LLVM pinned sign-extend byte block differential", "[a64][llvm-probe][signext-byte-long]") {
    struct ByteReadEnv final : RecordingA64TestEnv {
        std::uint8_t input{};
        std::uint64_t MemoryRead(std::uint64_t address, std::size_t size) override {
            const auto original = RecordingA64TestEnv::MemoryRead(address, size);
            return size == 1 ? input : original;
        }
    } probe_env, baseline_env;
    constexpr std::uint64_t pc = 0x801d85c4;
    const std::vector<std::uint32_t> pinned{
        0xb0001341, 0x911ae021, 0x38604821, 0x10000060, 0x8b218801, 0xd61f0020,
    };
    probe_env.code_mem_start_address = pc;
    probe_env.code_mem = pinned;
    baseline_env.code_mem_start_address = pc;
    baseline_env.code_mem = pinned;
    A64::UserConfig config{};
    config.callbacks = &probe_env;
    const A64::LocationDescriptor location{pc, {}};
    IR::Block block{location};
    A64::Translate(block, location, config);
    Optimization::Optimize(block, config, {});
    REQUIRE(block.CycleCount() == pinned.size());
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::SignExtendByteToLong;
    }));
    LLVMIntegerLoop probe{block};
    A64::UserConfig baseline_config{};
    baseline_config.callbacks = &baseline_env;
    A64::Jit baseline{baseline_config};
    constexpr std::array bytes{0x00U, 0x01U, 0x7fU, 0x80U, 0x81U, 0xffU};
    std::mt19937_64 random{0x801d85c4};
    for (std::size_t trial = 0; trial < 128; ++trial) {
        probe_env.input = baseline_env.input = static_cast<std::uint8_t>(
            trial < bytes.size() * 8 ? bytes[trial % bytes.size()] : random());
        probe_env.events.clear();
        baseline_env.events.clear();
        probe_env.reads.clear();
        baseline_env.reads.clear();
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        state.pc = pc;
        state.ticks = block.CycleCount();
        state.sp = random();
        state.nzcv = random() & 0xf0000000;
        state.fpcr = random() & 0x07c00000;
        state.fpsr = random() & 0x0800009f;
        state.memory_context = &probe_env;
        state.read_memory = ProbeMemoryRead;
        const auto initial = state;
        probe.Run(&state);
        baseline.SetRegisters(initial.reg);
        baseline.SetVectors(initial.vector);
        baseline.SetSP(initial.sp);
        baseline.SetPC(initial.pc);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        baseline_env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " byte=" << static_cast<unsigned>(probe_env.input));
        REQUIRE(probe_env.reads.size() == 1);
        REQUIRE(probe_env.events == baseline_env.events);
        REQUIRE(state.reg == baseline.GetRegisters());
        REQUIRE(state.vector == baseline.GetVectors());
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == baseline_env.ticks_left);
        REQUIRE(state.consumed_cycles == block.CycleCount());
    }
}

TEST_CASE("A64: LLVM FP64 vector greater-than differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x6ee2e420, // fcmgt v0.2d, v1.2d, v2.2d
        0x6ee5e483, // fcmgt v3.2d, v4.2d, v5.2d
        0xb5ffffc9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 3);
    REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPVectorGreater64 &&
               inst.GetArg(2).IsImmediate() && inst.GetArg(2).GetImmediateAsU64() == 1;
    }));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x800fffffffffffffULL},
        std::uint64_t{0x0010000000000000ULL}, std::bit_cast<std::uint64_t>(0.5),
        std::bit_cast<std::uint64_t>(1.0), std::bit_cast<std::uint64_t>(2.0),
        std::bit_cast<std::uint64_t>(-1.0), std::bit_cast<std::uint64_t>(-2.0),
        std::uint64_t{0x7fefffffffffffffULL}, std::uint64_t{0xffefffffffffffffULL},
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0xfff8000000000001ULL},
        std::uint64_t{0x7ff0000000000001ULL}, std::uint64_t{0xfff0000000000001ULL},
    };
    std::mt19937_64 random{0xf6c676};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    for (std::size_t trial = 0; trial < matrix_size * 16 + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < matrix_size * 16) {
            const auto pair = trial % matrix_size;
            state.vector[1] = {patterns[pair / patterns.size()], patterns[(pair / 7) % patterns.size()]};
            state.vector[2] = {patterns[pair % patterns.size()], patterns[(pair / 11) % patterns.size()]};
            state.vector[4] = {patterns[(pair / 13) % patterns.size()], patterns[(pair / 17) % patterns.size()]};
            state.vector[5] = {patterns[(pair / 19) % patterns.size()], patterns[(pair / 23) % patterns.size()]};
        }
        state.reg[9] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[9] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM FP64 vector greater-than linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x6ee2e420, // fcmgt v0.2d, v1.2d, v2.2d
        0xd1000463, // sub x3, x3, #1
        0xb5ffffc3, // cbnz x3, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP64 vector compare LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    const std::array<std::uint64_t, 2> left{std::bit_cast<std::uint64_t>(2.0), std::bit_cast<std::uint64_t>(-1.0)};
    const std::array<std::uint64_t, 2> right{std::bit_cast<std::uint64_t>(1.0), std::bit_cast<std::uint64_t>(0.0)};
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[1] = left;
        state.vector[2] = right;
        state.reg[3] = iterations;
        state.ticks = iterations * 3;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(1, left);
        jit.SetVector(2, right);
        jit.SetRegister(3, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 3;
        jit.Run();
        return jit.GetVector(0);
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.vector[0] == (std::array<std::uint64_t, 2>{~std::uint64_t{0}, 0}));
    REQUIRE(probe_result.reg[3] == 0);
    REQUIRE(probe_result.fpsr == 0);
    REQUIRE(probe_result.pc == 12);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == probe_result.vector[0]);
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(3) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled FP64 vector compare trace") {
        return run_probe().vector[0][0];
    };
    BENCHMARK("Dynarmic fresh FP64 vector compare JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh)[0];
    };
    BENCHMARK("Dynarmic warmed FP64 vector compare linked x64") {
        return run_baseline(warmed)[0];
    };
}

TEST_CASE("A64: LLVM FP64 vector subtract differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x4ee2d420, // fsub v0.2d, v1.2d, v2.2d
        0x4ee5d483, // fsub v3.2d, v4.2d, v5.2d
        0xd1000529, // sub x9, x9, #1
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPVectorSub64 &&
               inst.GetArg(2).IsImmediate() && inst.GetArg(2).GetImmediateAsU64() == 1;
    }) == 2);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x800fffffffffffffULL},
        std::uint64_t{0x0010000000000000ULL}, std::bit_cast<std::uint64_t>(0.5),
        std::bit_cast<std::uint64_t>(1.0), std::bit_cast<std::uint64_t>(2.0),
        std::bit_cast<std::uint64_t>(-1.0), std::bit_cast<std::uint64_t>(-2.0),
        std::uint64_t{0x7fefffffffffffffULL}, std::uint64_t{0xffefffffffffffffULL},
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0xfff8000000000001ULL},
        std::uint64_t{0x7ff0000000000001ULL}, std::uint64_t{0xfff0000000000001ULL},
    };
    std::mt19937_64 random{0xf6b643};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    for (std::size_t trial = 0; trial < matrix_size * 16 + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < matrix_size * 16) {
            const auto pair = trial % matrix_size;
            state.vector[1] = {patterns[pair / patterns.size()], patterns[(pair / 7) % patterns.size()]};
            state.vector[2] = {patterns[pair % patterns.size()], patterns[(pair / 11) % patterns.size()]};
            state.vector[4] = {patterns[(pair / 13) % patterns.size()], patterns[(pair / 17) % patterns.size()]};
            state.vector[5] = {patterns[(pair / 19) % patterns.size()], patterns[(pair / 23) % patterns.size()]};
        }
        state.reg[9] = 1 + trial % 3;
        state.ticks = block.CycleCount() * state.reg[9];
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM FP32 vector multiply Q and D differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x6e22dc20, // fmul v0.4s, v1.4s, v2.4s
        0x2e25dc83, // fmul v3.2s, v4.2s, v5.2s
        0x6e28dce6, // fmul v6.4s, v7.4s, v8.4s
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPVectorMul32 &&
               inst.GetArg(2).IsImmediate() && inst.GetArg(2).GetImmediateAsU64() == 1;
    }) == 3);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x00800000},
        std::bit_cast<std::uint32_t>(0.5f), std::bit_cast<std::uint32_t>(1.0f),
        std::bit_cast<std::uint32_t>(2.0f), std::bit_cast<std::uint32_t>(-1.0f),
        std::uint32_t{0x7f7fffff}, std::uint32_t{0xff7fffff},
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0xffc00002},
        std::uint32_t{0x7f800001}, std::uint32_t{0xff800002},
        std::uint32_t{0x3f800001}, std::uint32_t{0x3f7fffff},
    };
    constexpr auto matrix_size = patterns.size() * patterns.size();
    std::mt19937_64 random{0xf32a011};
    for (std::size_t trial = 0; trial < matrix_size * 16 + 512; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        if (trial < matrix_size * 16) {
            const auto pair = trial % matrix_size;
            auto lanes = [&](std::size_t offset, bool right) {
                const auto p0 = patterns[((right ? pair : pair / patterns.size()) + offset) % patterns.size()];
                const auto p1 = patterns[((right ? pair / 7 : pair / 11) + offset) % patterns.size()];
                const auto p2 = patterns[((right ? pair / 13 : pair / 17) + offset) % patterns.size()];
                const auto p3 = patterns[((right ? pair / 19 : pair / 23) + offset) % patterns.size()];
                return std::array<std::uint64_t, 2>{
                    std::uint64_t{p0} | (std::uint64_t{p1} << 32),
                    std::uint64_t{p2} | (std::uint64_t{p3} << 32),
                };
            };
            state.vector[1] = lanes(0, false);
            state.vector[2] = lanes(0, true);
            state.vector[4] = lanes(5, false);
            state.vector[5] = lanes(5, true);
            state.vector[7] = lanes(12, false);
            state.vector[8] = lanes(12, true);
        }
        state.reg[9] = 1 + trial % 3;
        state.sp = random();
        state.ticks = block.CycleCount() * state.reg[9];
        state.nzcv = random() & 0xf0000000;
        const auto mode = trial < matrix_size * 16 ? trial / matrix_size : trial % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        constexpr std::array<std::uint32_t, 4> initial_fpsr{0, 0x10, 0x08000000, 0x81};
        state.fpsr = initial_fpsr[trial % initial_fpsr.size()];
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(initial.pc);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        REQUIRE(state.reg == baseline.GetRegisters());
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE_FALSE(env.code_mem_modified_by_guest);
    }
}

TEST_CASE("A64: LLVM scalar FP32 add subtract multiply differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e220820, // fmul s0, s1, s2
        0x1e253883, // fsub s3, s4, s5
        0x1e2828e6, // fadd s6, s7, s8
        0xd1000529, // sub x9, x9, #1
        0xb5ffff89, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 5);
    for (const auto opcode : {IR::Opcode::FPMul32, IR::Opcode::FPSub32, IR::Opcode::FPAdd32}) {
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [&](const auto& inst) {
            return inst.GetOpcode() == opcode;
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x807fffff},
        std::uint32_t{0x00800000}, std::bit_cast<std::uint32_t>(0.5f),
        std::bit_cast<std::uint32_t>(1.0f), std::bit_cast<std::uint32_t>(2.0f),
        std::bit_cast<std::uint32_t>(-1.0f), std::bit_cast<std::uint32_t>(-2.0f),
        std::uint32_t{0x7f7fffff}, std::uint32_t{0xff7fffff},
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0xffc00001},
        std::uint32_t{0x7f800001}, std::uint32_t{0xff800001},
    };
    std::mt19937_64 random{0xf32143};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    for (std::size_t trial = 0; trial < matrix_size * 16 + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < matrix_size * 16) {
            const auto pair = trial % matrix_size;
            const std::array<std::uint32_t, 6> inputs{
                patterns[pair / patterns.size()], patterns[pair % patterns.size()],
                patterns[(pair / 7) % patterns.size()], patterns[(pair / 11) % patterns.size()],
                patterns[(pair / 13) % patterns.size()], patterns[(pair / 17) % patterns.size()],
            };
            for (std::size_t i = 0; i < inputs.size(); ++i) {
                const auto reg = std::array<std::size_t, 6>{1, 2, 4, 5, 7, 8}[i];
                state.vector[reg][0] = (state.vector[reg][0] & 0xffffffff00000000ULL) | inputs[i];
            }
        }
        state.reg[9] = 1 + trial % 3;
        state.ticks = block.CycleCount() * state.reg[9];
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM carry, replicate-bit and word arithmetic shift differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x5a020020, // sbc w0, w1, w2
        0x934000c5, // sbfx x5, x6, #0, #1
        0x131f7c83, // asr w3, w4, #31
        0xd1000529, // sub x9, x9, #1
        0xb5ffff89, // cbnz x9, start
    });
    auto shift_source = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::A64GetW &&
               static_cast<std::size_t>(inst.GetArg(0).GetA64RegRef()) == 4;
    });
    auto shift_destination = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::A64SetW &&
               static_cast<std::size_t>(inst.GetArg(0).GetA64RegRef()) == 3;
    });
    REQUIRE(shift_source != block.instructions.end());
    REQUIRE(shift_destination != block.instructions.end());
    auto shift = block.PrependNewInst(shift_destination, IR::Opcode::ArithmeticShiftRight32,
        {IR::Value{&*shift_source}, IR::Value{static_cast<std::uint8_t>(31)}, IR::Value{false}});
    shift_destination->SetArg(1, IR::Value{&*shift});
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 5);
    for (const auto opcode : {IR::Opcode::A64GetCFlag, IR::Opcode::Sub32,
                              IR::Opcode::ReplicateBit64, IR::Opcode::ArithmeticShiftRight32}) {
        INFO("expected opcode=" << static_cast<int>(opcode));
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [&](const auto& inst) {
            return inst.GetOpcode() == opcode;
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{2},
        std::uint64_t{0x7fffffff}, std::uint64_t{0x80000000},
        std::uint64_t{0xffffffff}, std::uint64_t{0x8000000000000000ULL},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xcafef00d};
    for (std::size_t trial = 0; trial < 512; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 256) {
            state.reg[1] = boundaries[trial % boundaries.size()];
            state.reg[2] = boundaries[(trial / 8) % boundaries.size()];
            state.reg[4] = boundaries[(trial / 32) % boundaries.size()];
            state.reg[6] = boundaries[(trial / 4) % boundaries.size()];
        }
        state.reg[9] = 1 + trial % 3;
        state.ticks = block.CycleCount() * state.reg[9];
        state.nzcv = (trial % 16) << 28;
        state.fpcr = (trial % 4) << 22;
        state.fpsr = trial % 2 ? 0x10 : 0;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM unmasked word arithmetic overshift", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    constexpr std::array<std::uint8_t, 9> amounts{0, 1, 7, 31, 32, 63, 64, 128, 255};
    constexpr std::array<std::uint32_t, 7> inputs{0, 1, 0x7fffffff, 0x80000000,
                                                  0xffffffff, 0x80000001, 0x12345678};
    for (const auto amount : amounts) {
        auto block = MakeLoop(env, config, {
            0x131f7c83, // asr w3, w4, #31; replace only the optimized IR result
            0xd1000529, // sub x9, x9, #1
            0xb5ffffc9, // cbnz x9, start
        });
        auto source = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::A64GetW &&
                   static_cast<std::size_t>(inst.GetArg(0).GetA64RegRef()) == 4;
        });
        auto destination = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::A64SetW &&
                   static_cast<std::size_t>(inst.GetArg(0).GetA64RegRef()) == 3;
        });
        REQUIRE(source != block.instructions.end());
        REQUIRE(destination != block.instructions.end());
        auto shift = block.PrependNewInst(destination, IR::Opcode::ArithmeticShiftRight32,
            {IR::Value{&*source}, IR::Value{amount}, IR::Value{false}});
        destination->SetArg(1, IR::Value{&*shift});
        REQUIRE(SupportedOperations(block));
        LLVMIntegerLoop probe{block};
        for (const auto input : inputs) {
            ProbeState state{};
            state.reg[4] = input;
            state.reg[9] = 1;
            state.ticks = block.CycleCount();
            probe.Run(&state);
            const auto signed_input = std::bit_cast<std::int32_t>(input);
            const auto expected = static_cast<std::uint32_t>(signed_input >> std::min<unsigned>(amount, 31));
            INFO("amount=" << static_cast<unsigned>(amount) << " input=" << input);
            REQUIRE(state.reg[3] == expected);
            REQUIRE(state.pc == 12);
            REQUIRE(state.ticks == 0);
        }
    }
}

TEST_CASE("A64: LLVM scalar FP32 fused multiply-add/subtract differential", "[a64][llvm-probe]") {
    scalar_fma32_corrections = 0;
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1f020c20, // fmadd s0, s1, s2, s3
        0x1f069ca4, // fmsub s4, s5, s6, s7
        0xd1000529, // sub x9, x9, #1
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    for (const auto opcode : {IR::Opcode::FPMulAdd32, IR::Opcode::FPMulSub32}) {
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [&](const auto& inst) {
            return inst.GetOpcode() == opcode;
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x807fffff},
        std::uint32_t{0x00800000}, std::bit_cast<std::uint32_t>(0.5f),
        std::bit_cast<std::uint32_t>(1.0f), std::bit_cast<std::uint32_t>(2.0f),
        std::bit_cast<std::uint32_t>(-1.0f), std::bit_cast<std::uint32_t>(-2.0f),
        std::uint32_t{0x7f7fffff}, std::uint32_t{0xff7fffff},
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0xffc00001},
        std::uint32_t{0x7f800001}, std::uint32_t{0xff800001},
    };
    std::mt19937_64 random{0xf3a643};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    for (std::size_t trial = 0; trial < matrix_size * 16 + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        if (trial < matrix_size * 16) {
            const auto pair = trial % matrix_size;
            const std::array<std::uint32_t, 6> inputs{
                patterns[pair / patterns.size()], patterns[pair % patterns.size()],
                patterns[(pair / 7) % patterns.size()], patterns[(pair / 11) % patterns.size()],
                patterns[(pair / 13) % patterns.size()], patterns[(pair / 17) % patterns.size()],
            };
            for (std::size_t i = 0; i < inputs.size(); ++i) {
                const auto reg = std::array<std::size_t, 6>{1, 2, 3, 5, 6, 7}[i];
                state.vector[reg][0] = (state.vector[reg][0] & 0xffffffff00000000ULL) | inputs[i];
            }
        }
        state.reg[9] = 1 + trial % 3;
        state.ticks = block.CycleCount() * state.reg[9];
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
    REQUIRE(scalar_fma32_corrections > 0);
}

TEST_CASE("A64: LLVM FP32 fused exceptional paths and callback boundaries", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1f020c20, // fmadd s0, s1, s2, s3
        0x1f069ca4, // fmsub s4, s5, s6, s7
        0xb5ffffc9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    struct Case {
        std::uint32_t addend, lhs, rhs;
        std::uint32_t fpcr;
        std::size_t corrections;
    };
    constexpr std::array cases{
        Case{0, 0, 1, 1U << 24, 0},
        Case{0x00800000, 1, 1, 1U << 24, 2},
        Case{0x00800000, 0x80000001, 1, 1U << 24, 2},
        Case{0x7fc00001, 0x7f800000, 0, 0, 2},
        Case{0x7fc00001, 0, 0x7f800000, 1U << 24, 2},
        Case{0x7fc00001, 0x7f800001, 0xffc00002, 0, 2},
        Case{0x7f800001, 0x7fc00002, 0xff800001, 1U << 25, 2},
        Case{0x3f800000, 0x3f000000, 0x3f000000, 3U << 22, 0},
    };
    for (std::size_t trial = 0; trial < cases.size(); ++trial) {
        const auto& input = cases[trial];
        ProbeState state{};
        state.vector[3][0] = input.addend;
        state.vector[1][0] = input.lhs;
        state.vector[2][0] = input.rhs;
        state.vector[7][0] = input.addend;
        state.vector[5][0] = input.lhs;
        state.vector[6][0] = input.rhs;
        state.reg[9] = 0;
        state.fpcr = input.fpcr;
        state.fpsr = trial % 2 ? 0x10 : 0;
        state.ticks = block.CycleCount();
        scalar_fma32_corrections = 0;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetRegister(9, 0);
        baseline.SetPC(0);
        baseline.SetFpcr(input.fpcr);
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        REQUIRE(scalar_fma32_corrections == input.corrections);
        REQUIRE(state.vector[0] == baseline.GetVector(0));
        REQUIRE(state.vector[4] == baseline.GetVector(4));
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM FP32 fused per-operation exception flags", "[a64][llvm-probe]") {
    struct Case {
        std::uint32_t addend, lhs, rhs, fpcr;
        std::size_t corrections;
    };
    constexpr std::array cases{
        Case{0, 0, 1, 1U << 24, 0},
        Case{0x00800000, 1, 1, 1U << 24, 1},
        Case{0x00800000, 0x80000001, 1, 1U << 24, 1},
        Case{0x7fc00001, 0x7f800000, 0, 0, 1},
        Case{0x7fc00001, 0, 0x7f800000, 1U << 24, 1},
        Case{0x7fc00001, 0x7f800001, 0xffc00002, 0, 1},
        Case{0x7f800001, 0x7fc00002, 0xff800001, 1U << 25, 1},
        Case{0x3f800000, 0x3f000000, 0x3f000000, 3U << 22, 0},
    };
    for (const bool subtract : {false, true}) {
        A64TestEnv env;
        A64::UserConfig config{};
        auto block = MakeLoop(env, config, {
            subtract ? 0x1f069ca4U : 0x1f020c20U,
            0xb5ffffe9, // cbnz x9, start
        });
        REQUIRE(SupportedOperations(block));
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (std::size_t trial = 0; trial < cases.size(); ++trial) {
            const auto& input = cases[trial];
            ProbeState state{};
            state.vector[subtract ? 7 : 3][0] = input.addend;
            state.vector[subtract ? 5 : 1][0] = input.lhs;
            state.vector[subtract ? 6 : 2][0] = input.rhs;
            state.reg[9] = 0;
            state.fpcr = input.fpcr;
            state.ticks = block.CycleCount();
            scalar_fma32_corrections = 0;
            const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
            const auto host_mxcsr = _mm_getcsr();
#endif
            probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
            REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
            for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
            baseline.SetRegister(9, 0);
            baseline.SetPC(0);
            baseline.SetFpcr(input.fpcr);
            baseline.SetFpsr(0);
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("subtract=" << subtract << " trial=" << trial);
            REQUIRE(scalar_fma32_corrections == input.corrections);
            REQUIRE(state.vector[subtract ? 4 : 0] == baseline.GetVector(subtract ? 4 : 0));
            REQUIRE(state.fpsr == baseline.GetFpsr());
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
        }
    }
}

TEST_CASE("A64: LLVM unsigned word-to-scaled-single differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e03f420, // ucvtf s0, w1, #3
        0x1e03f462, // ucvtf s2, w3, #3
        0x1e2300a4, // ucvtf s4, w5
        0xd1000529, // sub x9, x9, #1
        0xb5ffff89, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPFixedU32ToSingle && inst.GetArg(1).IsImmediate() &&
               inst.GetArg(1).GetImmediateAsU64() == 3 && SupportedOperation(inst);
    }) == 2);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{1}, std::uint32_t{2}, std::uint32_t{3},
        std::uint32_t{0x007ffffe}, std::uint32_t{0x007fffff},
        std::uint32_t{0x00800000}, std::uint32_t{0x00800001},
        std::uint32_t{0x00fffffe}, std::uint32_t{0x00ffffff},
        std::uint32_t{0x01000000}, std::uint32_t{0x01000001},
        std::uint32_t{0x01000002}, std::uint32_t{0x01000003},
        std::uint32_t{0x7fffffff}, std::uint32_t{0x80000000},
        std::uint32_t{0x80000001}, std::uint32_t{0xfffffffe}, std::uint32_t{0xffffffff},
    };
    std::mt19937_64 random{0xf325033};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    for (std::size_t trial = 0; trial < matrix_size * 16 + 512; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        if (trial < matrix_size * 16) {
            const auto pair = trial % matrix_size;
            state.reg[1] = (state.reg[1] & 0xffffffff00000000ULL) | patterns[pair / patterns.size()];
            state.reg[3] = (state.reg[3] & 0xffffffff00000000ULL) | patterns[pair % patterns.size()];
        }
        state.reg[5] = trial % 2 ? 0x00ffffff : 0x01000000;
        state.reg[9] = 1 + trial % 3;
        state.ticks = block.CycleCount() * state.reg[9];
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = std::array<std::uint64_t, 4>{0, 0x10, 0x08000000, 0x0800001f}[trial % 4];
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }

    A64TestEnv rejected_env;
    A64::UserConfig rejected_config{};
    auto rejected = MakeLoop(rejected_env, rejected_config, {0x1e03f820, 0x14000000}); // #2 is not admitted.
    REQUIRE(std::any_of(rejected.instructions.begin(), rejected.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPFixedU32ToSingle && !SupportedOperation(inst);
    }));
    REQUIRE_FALSE(SupportedOperations(rejected));
    for (std::uint32_t mode = 1; mode < 4; ++mode) {
        A64TestEnv mode_env;
        A64::UserConfig mode_config{};
        mode_env.code_mem = {0x1e03f420, 0x14000000};
        mode_config.callbacks = &mode_env;
        const A64::LocationDescriptor location{0, FP::FPCR{mode << 22}};
        IR::Block mode_block{location};
        A64::Translate(mode_block, location, mode_config);
        Optimization::Optimize(mode_block, mode_config, {});
        REQUIRE(std::any_of(mode_block.instructions.begin(), mode_block.instructions.end(), [&](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::FPFixedU32ToSingle && inst.GetArg(1).IsImmediate() &&
                   inst.GetArg(1).GetImmediateAsU64() == 3 && inst.GetArg(2).IsImmediate() &&
                   inst.GetArg(2).GetImmediateAsU64() == mode && !SupportedOperation(inst);
        }));
        REQUIRE_FALSE(SupportedOperations(mode_block));
    }
}

TEST_CASE("A64: LLVM signed word-to-single differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e220020, // scvtf s0, w1
        0x1e220062, // scvtf s2, w3
        0xd1000529, // sub x9, x9, #1
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPFixedS32ToSingle && inst.GetArg(1).IsImmediate() &&
               inst.GetArg(1).GetImmediateAsU64() == 0 && inst.GetArg(2).IsImmediate() &&
               inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::ToNearest_TieEven);
    }) == 2);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{1}, std::uint32_t{0xffffffff},
        std::uint32_t{0x80000000}, std::uint32_t{0x7fffffff},
        std::uint32_t{0x00ffffff}, std::uint32_t{0x01000000},
        std::uint32_t{0x01000001}, std::uint32_t{0x01000002},
        std::uint32_t{0xfeffffff}, std::uint32_t{0xff000000},
        std::uint32_t{0xff000001}, std::uint32_t{0xff000002},
        std::uint32_t{0x3f800000}, std::uint32_t{0xc0800000},
        std::uint32_t{0x40000000},
    };
    std::mt19937_64 random{0xf32532};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    for (std::size_t trial = 0; trial < matrix_size * 4 + 512; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        if (trial < matrix_size * 4) {
            const auto pair = trial % matrix_size;
            state.reg[1] = (state.reg[1] & 0xffffffff00000000ULL) | patterns[pair / patterns.size()];
            state.reg[3] = (state.reg[3] & 0xffffffff00000000ULL) | patterns[pair % patterns.size()];
        }
        state.reg[9] = 1 + trial % 3;
        state.ticks = block.CycleCount() * state.reg[9];
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 4;
        state.fpcr = ((mode % 2) << 24) | ((mode / 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM pinned signed word-to-scaled-single differential", "[a64][llvm-probe]") {
    constexpr std::array code{
        0x1e02f81fU, // Pinned rank 8540: scvtf s31, w0, #2
        0x1e02f800U, // scvtf s0, w0, #2
        0x1e02f820U, // scvtf s0, w1, #2; repeated destination
        0xd1000529U, // sub x9, x9, #1
        0xb5ffff89U, // cbnz x9, start
    };
    constexpr std::array patterns{
        0U, 1U, 2U, 3U, 0xffffffffU, 0xfffffffeU, 0xfffffffdU,
        0x007ffffeU, 0x007fffffU, 0x00800000U, 0x00800001U,
        0x00fffffeU, 0x00ffffffU, 0x01000000U, 0x01000001U,
        0x01000002U, 0x01000003U, 0xfefffffdU, 0xfefffffeU,
        0xfeffffffU, 0xff000000U, 0xff000001U, 0xff000002U,
        0x7ffffffeU, 0x7fffffffU, 0x80000000U, 0x80000001U,
    };
    std::mt19937_64 random{0x8540f532};
    for (std::uint32_t mode = 0; mode < 4; ++mode) {
        A64TestEnv env;
        A64::UserConfig config{};
        env.code_mem.assign(code.begin(), code.end());
        config.callbacks = &env;
        const A64::LocationDescriptor location{0, FP::FPCR{mode << 22}};
        IR::Block block{location};
        A64::Translate(block, location, config);
        Optimization::Optimize(block, config, {});
        REQUIRE(SupportedOperations(block));
        REQUIRE(SupportedTerminal(block));
        REQUIRE(block.CycleCount() == code.size());
        REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [&](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::FPFixedS32ToSingle && inst.GetArg(1).IsImmediate() &&
                   inst.GetArg(1).GetImmediateAsU64() == 2 && inst.GetArg(2).IsImmediate() &&
                   inst.GetArg(2).GetImmediateAsU64() == mode && SupportedOperation(inst);
        }) == 3);
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (std::size_t trial = 0; trial < patterns.size() * patterns.size() + 256; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            for (auto& vec : state.vector) vec = {random(), random()};
            if (trial < patterns.size() * patterns.size()) {
                state.reg[0] = (state.reg[0] & 0xffffffff00000000ULL) | patterns[trial / patterns.size()];
                state.reg[1] = (state.reg[1] & 0xffffffff00000000ULL) | patterns[trial % patterns.size()];
            }
            state.reg[9] = 1 + trial % 3;
            state.ticks = block.CycleCount() * state.reg[9];
            state.sp = random();
            state.nzcv = random() & 0xf0000000;
            state.fpcr = (mode << 22) | (((trial / 4) % 2) << 24) | (((trial / 8) % 2) << 25);
            state.fpsr = std::array<std::uint64_t, 4>{0, 0x10, 0x08000000, 0x0800001f}[trial % 4];
            const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
            {
                struct RestoreMxcsr {
                    std::uint32_t value = _mm_getcsr();
                    ~RestoreMxcsr() { _mm_setcsr(value); }
                } restore;
                _mm_setcsr(0x1f80 | 0x4000 | 0x20);
                const auto host_mxcsr = _mm_getcsr();
                probe.Run(&state);
                REQUIRE(_mm_getcsr() == host_mxcsr);
            }
#else
            probe.Run(&state);
#endif
            for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
            for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
            baseline.SetSP(initial.sp);
            baseline.SetPC(initial.pc);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
            baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("mode=" << mode << " trial=" << trial);
            for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                INFO("register=" << reg);
                REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
            }
            for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
                INFO("vector=" << vec);
                REQUIRE(state.vector[vec] == baseline.GetVector(vec));
            }
            REQUIRE(state.sp == baseline.GetSP());
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
            REQUIRE(state.fpcr == baseline.GetFpcr());
            REQUIRE(state.fpsr == baseline.GetFpsr());
        }
    }

    for (const std::uint32_t instruction : {0x1e02fc20U, 0x1e02f420U}) {
        A64TestEnv env;
        A64::UserConfig config{};
        const auto block = MakeLoop(env, config, {instruction, 0x14000000}); // #1 and #3 remain rejected.
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::FPFixedS32ToSingle && !SupportedOperation(inst);
        }));
        REQUIRE_FALSE(SupportedOperations(block));
    }
    for (std::uint32_t mode = 1; mode < 4; ++mode) {
        A64TestEnv env;
        A64::UserConfig config{};
        env.code_mem = {0x1e220020, 0x14000000}; // Unscaled non-nearest remains rejected.
        config.callbacks = &env;
        const A64::LocationDescriptor location{0, FP::FPCR{mode << 22}};
        IR::Block block{location};
        A64::Translate(block, location, config);
        Optimization::Optimize(block, config, {});
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::FPFixedS32ToSingle && !SupportedOperation(inst);
        }));
        REQUIRE_FALSE(SupportedOperations(block));
    }
}

TEST_CASE("A64: LLVM pinned signed scaled single block differential", "[a64][llvm-probe]") {
    constexpr std::uint64_t pc = 0x80183878;
    constexpr std::array code{
        0x531d7060U, 0x5291c721U, 0x72a71c61U, 0x4b030000U, 0x90001544U, 0x91084084U,
        0x9ba17c01U, 0x5291c725U, 0x72a79c65U, 0x1e2700a2U, 0xd361fc21U, 0x0b010c21U,
        0x4b010000U, 0x528cccc1U, 0x72a7ecc1U, 0x51001000U, 0x1e02f81fU, 0x52955560U,
        0x72b55540U, 0x1e270023U, 0x9ba07c60U, 0x29400921U, 0xd362fc00U, 0x1e3f0bfdU,
        0x1e3f2bffU, 0x0b000400U, 0x51000421U, 0x51000442U, 0x4b000460U, 0xd37df000U,
        0x8b000086U, 0xb8606880U, 0x1e3a2bbeU, 0x1e3d3b5aU, 0xb94004c6U, 0x1b007c20U,
        0x91018141U, 0x1e3e1bffU, 0x1b067c42U, 0x1e230000U, 0x11000c60U, 0x1e230041U,
        0x91018162U, 0x1e390800U, 0x1e390821U, 0x1e3e1b5aU, 0x0f00041eU, 0x1e3e0be4U,
        0x1e3a3884U, 0x1e3e0b5aU, 0x1e3f2b5aU, 0x1e230884U, 0x1e230b43U, 0x97fffec9U,
    };
    RecordingA64TestEnv probe_env, baseline_env;
    probe_env.code_mem_start_address = baseline_env.code_mem_start_address = pc;
    probe_env.code_mem.assign(code.begin(), code.end());
    baseline_env.code_mem = probe_env.code_mem;
    A64::UserConfig config{};
    config.callbacks = &probe_env;
    const A64::LocationDescriptor location{pc, {}};
    IR::Block block{location};
    A64::Translate(block, location, config);
    Optimization::Optimize(block, config, {});
    REQUIRE(block.CycleCount() == code.size());
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPFixedS32ToSingle && inst.GetArg(1).IsImmediate() &&
               inst.GetArg(1).GetImmediateAsU64() == 2 && SupportedOperation(inst);
    }) == 1);
    LLVMIntegerLoop probe{block};
    A64::UserConfig baseline_config{};
    baseline_config.callbacks = &baseline_env;
    A64::Jit baseline{baseline_config};
    constexpr std::array inputs{0U, 1U, 0xffffffffU, 0x00ffffffU, 0x01000001U,
                                0x7fffffffU, 0x80000000U, 0xff000001U};
    std::mt19937_64 random{pc};
    for (std::size_t trial = 0; trial < 64; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        state.reg[0] = (state.reg[0] & 0xffffffff00000000ULL) |
                       (trial < inputs.size() ? inputs[trial] : static_cast<std::uint32_t>(random()));
        state.pc = pc;
        state.ticks = block.CycleCount();
        state.sp = random();
        state.nzcv = random() & 0xf0000000;
        state.fpcr = 0; // The pinned location descriptor has default FPCR.
        state.fpsr = std::array<std::uint64_t, 4>{0, 0x10, 0x08000000, 0x0800001f}[trial % 4];
        state.memory_context = &probe_env;
        state.read_memory = ProbeMemoryRead;
        state.write_memory = ProbeMemoryWrite;
        state.read_memory128 = ProbeMemoryRead128;
        state.write_memory128 = ProbeMemoryWrite128;
        const auto initial = state;
        probe.Run(&state);
        baseline.SetRegisters(initial.reg);
        baseline.SetVectors(initial.vector);
        baseline.SetSP(initial.sp);
        baseline.SetPC(initial.pc);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        baseline_env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("rank=8540 trial=" << trial);
        REQUIRE(state.reg == baseline.GetRegisters());
        REQUIRE(state.vector == baseline.GetVectors());
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == baseline_env.ticks_left);
        REQUIRE(state.consumed_cycles == block.CycleCount());
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(probe_env.events == baseline_env.events);
        REQUIRE(probe_env.modified_memory == baseline_env.modified_memory);
        probe_env.events.clear();
        baseline_env.events.clear();
        probe_env.reads.clear();
        baseline_env.reads.clear();
        probe_env.writes.clear();
        baseline_env.writes.clear();
        probe_env.modified_memory.clear();
        baseline_env.modified_memory.clear();
    }
}

TEST_CASE("A64: LLVM unscaled signed long-to-FP differential", "[a64][llvm-probe]") {
    constexpr std::array code{
        0x9e220020U, // scvtf s0, x1
        0x9e620062U, // scvtf d2, x3
        0x9e2200a4U, // scvtf s4, x5
        0x9e6200e6U, // scvtf d6, x7
        0xb5ffff89U, // cbnz x9, start
    };
    constexpr auto negative = [](std::int64_t value) { return static_cast<std::uint64_t>(-value); };
    constexpr std::array patterns{
        0ULL, 1ULL, 2ULL, 3ULL, ~0ULL, ~1ULL, ~2ULL,
        (1ULL << 24) - 2, (1ULL << 24) - 1, 1ULL << 24,
        (1ULL << 24) + 1, (1ULL << 24) + 2, (1ULL << 24) + 3,
        negative((1LL << 24) - 1), negative(1LL << 24), negative((1LL << 24) + 1),
        negative((1LL << 24) + 2), negative((1LL << 24) + 3),
        (1ULL << 53) - 2, (1ULL << 53) - 1, 1ULL << 53,
        (1ULL << 53) + 1, (1ULL << 53) + 2, (1ULL << 53) + 3,
        negative((1LL << 53) - 1), negative(1LL << 53), negative((1LL << 53) + 1),
        negative((1LL << 53) + 2), negative((1LL << 53) + 3),
        0x7fffffffffffffffULL, 0x7ffffffffffffffeULL,
        0x8000000000000000ULL, 0x8000000000000001ULL,
    };
    std::mt19937_64 random{0x5c64f20};
    for (std::uint32_t mode = 0; mode < 4; ++mode) {
        A64TestEnv env;
        A64::UserConfig config{};
        env.code_mem.assign(code.begin(), code.end());
        config.callbacks = &env;
        const auto fpcr = mode << 22;
        const A64::LocationDescriptor location{0, FP::FPCR{fpcr}};
        IR::Block block{location};
        A64::Translate(block, location, config);
        Optimization::Optimize(block, config, {});
        REQUIRE(SupportedOperations(block));
        REQUIRE(SupportedTerminal(block));
        REQUIRE(block.CycleCount() == code.size());
        for (const auto opcode : {IR::Opcode::FPFixedS64ToSingle, IR::Opcode::FPFixedS64ToDouble}) {
            REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [&](const auto& inst) {
                return inst.GetOpcode() == opcode && inst.GetArg(1).IsImmediate() &&
                       inst.GetArg(1).GetImmediateAsU64() == 0 && inst.GetArg(2).IsImmediate() &&
                       inst.GetArg(2).GetImmediateAsU64() == mode;
            }) == 2);
        }
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (std::size_t trial = 0; trial < patterns.size() + 256; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            for (auto& vec : state.vector) vec = {random(), random()};
            if (trial < patterns.size()) {
                state.reg[1] = patterns[trial];
                state.reg[3] = patterns[(trial + 7) % patterns.size()];
                state.reg[5] = patterns[(trial + 13) % patterns.size()];
                state.reg[7] = patterns[(trial + 19) % patterns.size()];
            }
            state.reg[9] = trial % 2;
            state.sp = random();
            state.nzcv = random() & 0xf0000000;
            state.fpcr = fpcr;
            state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
            state.ticks = block.CycleCount();
            const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
            {
                struct RestoreMxcsr {
                    std::uint32_t value = _mm_getcsr();
                    ~RestoreMxcsr() { _mm_setcsr(value); }
                } restore;
                _mm_setcsr(0x1f80 | 0x2000 | 0x20);
                const auto host_mxcsr = _mm_getcsr();
                probe.Run(&state);
                REQUIRE(_mm_getcsr() == host_mxcsr);
            }
#else
            probe.Run(&state);
#endif
            for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
            for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
            baseline.SetSP(initial.sp);
            baseline.SetPC(initial.pc);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            baseline.SetFpcr(fpcr);
            baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("mode=" << mode << " trial=" << trial);
            for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                INFO("register=" << reg);
                REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
            }
            for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
                INFO("vector=" << vec);
                REQUIRE(state.vector[vec] == baseline.GetVector(vec));
            }
            REQUIRE(state.sp == baseline.GetSP());
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
            REQUIRE(state.fpcr == baseline.GetFpcr());
            REQUIRE(state.fpsr == baseline.GetFpsr());
        }
    }
}

TEST_CASE("A64: LLVM scaled signed long-to-FP remains unsupported", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x9e02fc20, // scvtf s0, x1, #1
        0x9e42fc62, // scvtf d2, x3, #1
        0xb5ffffc9, // cbnz x9, start
    });
    for (const auto opcode : {IR::Opcode::FPFixedS64ToSingle, IR::Opcode::FPFixedS64ToDouble}) {
        REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [&](const auto& inst) {
            return inst.GetOpcode() == opcode && inst.GetArg(1).IsImmediate() &&
                   inst.GetArg(1).GetImmediateAsU64() == 1 && !SupportedOperation(inst);
        }) == 1);
    }
    REQUIRE_FALSE(SupportedOperations(block));
}

TEST_CASE("A64: LLVM unscaled unsigned long-to-double differential", "[a64][llvm-probe]") {
    constexpr std::array code{
        0x9e630020U, // ucvtf d0, x1
        0x9e630062U, // ucvtf d2, x3
        0x9e6300a4U, // ucvtf d4, x5
        0x9e6300e6U, // ucvtf d6, x7
        0xb5ffff89U, // cbnz x9, start
    };
    constexpr std::array patterns{
        0ULL, 1ULL, 2ULL, 3ULL,
        (1ULL << 52) - 1, (1ULL << 52), (1ULL << 52) + 1,
        (1ULL << 53) - 3, (1ULL << 53) - 2, (1ULL << 53) - 1,
        (1ULL << 53), (1ULL << 53) + 1, (1ULL << 53) + 2, (1ULL << 53) + 3,
        (1ULL << 54) - 2, (1ULL << 54) - 1, (1ULL << 54), (1ULL << 54) + 1,
        (1ULL << 63) - 2, (1ULL << 63) - 1, (1ULL << 63), (1ULL << 63) + 1,
        (1ULL << 63) + 1024, (1ULL << 63) + 2048,
        ~0ULL - 4097, ~0ULL - 4096, ~0ULL - 4095, ~0ULL - 2048,
        ~0ULL - 1024, ~0ULL - 1023, ~0ULL - 1022,
        ~0ULL - 1, ~0ULL,
    };
    std::mt19937_64 random{0x64d0f11};
    for (std::uint32_t setting = 0; setting < 16; ++setting) {
        A64TestEnv env;
        A64::UserConfig config{};
        env.code_mem.assign(code.begin(), code.end());
        config.callbacks = &env;
        const auto mode = setting % 4;
        const auto fpcr = (mode << 22) | (((setting / 4) & 1) << 24) | (((setting / 8) & 1) << 25);
        const A64::LocationDescriptor location{0, FP::FPCR{fpcr}};
        IR::Block block{location};
        A64::Translate(block, location, config);
        Optimization::Optimize(block, config, {});
        REQUIRE(SupportedOperations(block));
        REQUIRE(SupportedTerminal(block));
        REQUIRE(block.CycleCount() == code.size());
        REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [&](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::FPFixedU64ToDouble &&
                   inst.GetArg(1).IsImmediate() && inst.GetArg(1).GetImmediateAsU64() == 0 &&
                   inst.GetArg(2).IsImmediate() && inst.GetArg(2).GetImmediateAsU64() == mode;
        }) == 4);
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (std::size_t trial = 0; trial < patterns.size() * 4 + 512; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            for (auto& vec : state.vector) vec = {random(), random()};
            if (trial < patterns.size() * 4) {
                state.reg[1] = patterns[trial / 4];
                state.reg[3] = patterns[(trial / 4 + 7) % patterns.size()];
                state.reg[5] = patterns[(trial / 4 + 13) % patterns.size()];
                state.reg[7] = patterns[(trial / 4 + 19) % patterns.size()];
            }
            state.reg[9] = trial % 2;
            state.sp = random();
            state.nzcv = random() & 0xf0000000;
            state.fpcr = fpcr;
            constexpr std::array<std::uint32_t, 4> initial_fpsr{0, 0x10, 0x08000000, 0x81};
            state.fpsr = initial_fpsr[trial % initial_fpsr.size()];
            state.ticks = block.CycleCount();
            const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
            {
                struct RestoreMxcsr {
                    std::uint32_t value = _mm_getcsr();
                    ~RestoreMxcsr() { _mm_setcsr(value); }
                } restore;
                _mm_setcsr(0x1f80 | 0x2000 | 0x20);
                const auto host_mxcsr = _mm_getcsr();
                probe.Run(&state);
                REQUIRE(_mm_getcsr() == host_mxcsr);
            }
#else
            probe.Run(&state);
#endif
            for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
            for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
            baseline.SetSP(initial.sp);
            baseline.SetPC(initial.pc);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            baseline.SetFpcr(fpcr);
            baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("mode=" << mode << " trial=" << trial);
            REQUIRE(state.reg == baseline.GetRegisters());
            for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
                INFO("vector=" << vec);
                REQUIRE(state.vector[vec] == baseline.GetVector(vec));
            }
            REQUIRE(state.sp == baseline.GetSP());
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
            REQUIRE(state.fpcr == baseline.GetFpcr());
            REQUIRE(state.fpsr == baseline.GetFpsr());
        }
    }
}

TEST_CASE("A64: LLVM scaled unsigned long-to-double remains unsupported", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x9e43fc20, // ucvtf d0, x1, #1
        0xb5ffffc9, // cbnz x9, start
    });
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPFixedU64ToDouble &&
               inst.GetArg(1).IsImmediate() && inst.GetArg(1).GetImmediateAsU64() == 1 &&
               !SupportedOperation(inst);
    }) == 1);
    REQUIRE_FALSE(SupportedOperations(block));
}

TEST_CASE("A64: LLVM FP32 numeric max/min differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e226820, // fmaxnm s0, s1, s2
        0x1e2678a4, // fminnm s4, s5, s6
        0xd1000529, // sub x9, x9, #1
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    for (const auto opcode : {IR::Opcode::FPMaxNumeric32, IR::Opcode::FPMinNumeric32}) {
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [&](const auto& inst) {
            return inst.GetOpcode() == opcode;
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x807fffff},
        std::uint32_t{0x00800000}, std::uint32_t{0x80800000},
        std::bit_cast<std::uint32_t>(1.0f), std::bit_cast<std::uint32_t>(-1.0f),
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0xffc00002},
        std::uint32_t{0x7f800001}, std::uint32_t{0xff800002},
    };
    std::mt19937_64 random{0xf32a11};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    for (std::size_t trial = 0; trial < matrix_size * 16 + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        if (trial < matrix_size * 16) {
            const auto pair = trial % matrix_size;
            state.vector[1][0] = (state.vector[1][0] & 0xffffffff00000000ULL) | patterns[pair / patterns.size()];
            state.vector[2][0] = (state.vector[2][0] & 0xffffffff00000000ULL) | patterns[pair % patterns.size()];
            state.vector[5][0] = (state.vector[5][0] & 0xffffffff00000000ULL) | patterns[pair % patterns.size()];
            state.vector[6][0] = (state.vector[6][0] & 0xffffffff00000000ULL) | patterns[pair / patterns.size()];
        }
        state.reg[9] = 1 + trial % 3;
        state.ticks = block.CycleCount() * state.reg[9];
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 1 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM FP64 numeric maximum differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e626820, // fmaxnm d0, d1, d2
        0x1e6668a4, // fmaxnm d4, d5, d6
        0x7e70c907, // fmaxnmp d7, v8.2d
        0xd1000529, // sub x9, x9, #1
        0xb5ffff89, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPMaxNumeric64;
    }) == 3);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x800fffffffffffffULL},
        std::uint64_t{0x0010000000000000ULL}, std::uint64_t{0x8010000000000000ULL},
        std::bit_cast<std::uint64_t>(1.0), std::bit_cast<std::uint64_t>(-1.0),
        std::uint64_t{0x7fefffffffffffffULL}, std::uint64_t{0xffefffffffffffffULL},
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0xfff8000000000002ULL},
        std::uint64_t{0x7ff0000000000001ULL}, std::uint64_t{0xfff0000000000002ULL},
    };
    std::mt19937_64 random{0xf64a11};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    for (std::size_t trial = 0; trial < matrix_size * 16 + 512; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        if (trial < matrix_size * 16) {
            const auto pair = trial % matrix_size;
            const auto lhs = patterns[pair / patterns.size()];
            const auto rhs = patterns[pair % patterns.size()];
            state.vector[1][0] = lhs;
            state.vector[2][0] = rhs;
            state.vector[5][0] = rhs;
            state.vector[6][0] = lhs;
            state.vector[8] = {lhs, rhs};
        }
        state.reg[9] = 1 + trial % 3;
        state.ticks = block.CycleCount() * state.reg[9];
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = std::array<std::uint64_t, 4>{0, 1, 0x80, 0x0800001f}[trial % 4];
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM single-to-unsigned-word floor differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e310020, // fcvtmu w0, s1
        0x1e310062, // fcvtmu w2, s3
        0xd1000529, // sub x9, x9, #1
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPSingleToFixedU32 && inst.GetArg(1).IsImmediate() &&
               inst.GetArg(1).GetImmediateAsU64() == 0 && inst.GetArg(2).IsImmediate() &&
               inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::TowardsMinusInfinity);
    }) == 2);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x807fffff},
        std::uint32_t{0x00800000}, std::uint32_t{0x80800000},
        std::bit_cast<std::uint32_t>(0.5f), std::bit_cast<std::uint32_t>(1.5f),
        std::bit_cast<std::uint32_t>(-0.5f), std::bit_cast<std::uint32_t>(-1.5f),
        std::uint32_t{0x4f7fffff}, std::uint32_t{0x4f800000},
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0xffc00001},
        std::uint32_t{0x7f800001}, std::uint32_t{0xff800001},
    };
    std::mt19937_64 random{0xf32532};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    for (std::size_t trial = 0; trial < matrix_size * 16 + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        if (trial < matrix_size * 16) {
            const auto pair = trial % matrix_size;
            state.vector[1][0] = (state.vector[1][0] & 0xffffffff00000000ULL) | patterns[pair / patterns.size()];
            state.vector[3][0] = (state.vector[3][0] & 0xffffffff00000000ULL) | patterns[pair % patterns.size()];
        }
        state.reg[9] = 1 + trial % 3;
        state.ticks = block.CycleCount() * state.reg[9];
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM single-to-unsigned-word trunc differential", "[a64][llvm-probe]") {
    struct Form {
        std::uint32_t instruction;
        std::size_t source;
        std::size_t destination;
        bool vector_destination;
    };
    constexpr std::array forms{
        Form{0x1e3903e0, 31, 0, false}, // pinned rank 7601: fcvtzu w0, s31
        Form{0x7ea1bbdf, 30, 31, true}, // pinned rank 8416: fcvtzu s31, s30
        Form{0x7ea1b821, 1, 1, true},  // fcvtzu s1, s1
    };
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x807fffff},
        std::uint32_t{0x00800000}, std::uint32_t{0x80800000},
        std::bit_cast<std::uint32_t>(0.5f), std::bit_cast<std::uint32_t>(1.5f),
        std::bit_cast<std::uint32_t>(-0.5f), std::bit_cast<std::uint32_t>(-1.5f),
        std::uint32_t{0x4f000000}, std::uint32_t{0x4f000001},
        std::uint32_t{0x4f7fffff}, std::uint32_t{0x4f800000}, std::uint32_t{0x4f800001},
        std::uint32_t{0x7f7fffff},
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0xffc00001},
        std::uint32_t{0x7f800001}, std::uint32_t{0xff800001},
    };
    std::mt19937_64 random{0xfc127032};
    for (const auto& form : forms) {
        A64TestEnv env;
        A64::UserConfig config{};
        auto block = MakeLoop(env, config, {form.instruction, 0xb5ffffe9}); // cbnz x9, start
        REQUIRE(SupportedOperations(block));
        REQUIRE(SupportedTerminal(block));
        REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::FPSingleToFixedU32 && inst.GetArg(1).IsImmediate() &&
                   inst.GetArg(1).GetImmediateAsU64() == 0 && inst.GetArg(2).IsImmediate() &&
                   inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::TowardsZero);
        }) == 1);
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (std::size_t trial = 0; trial < patterns.size() * 16 + 512; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            for (auto& vec : state.vector) vec = {random(), random()};
            const auto input = trial < patterns.size() * 16 ? patterns[trial % patterns.size()] :
                static_cast<std::uint32_t>(random());
            state.vector[form.source][0] = (state.vector[form.source][0] & 0xffffffff00000000ULL) | input;
            state.reg[9] = 0;
            state.ticks = block.CycleCount();
            state.nzcv = random() & 0xf0000000;
            const auto mode = (trial / patterns.size()) % 16;
            state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
            constexpr std::array<std::uint64_t, 5> sticky_flags{0, 0x10, 0x80, 0x90, 0x08000000};
            state.fpsr = sticky_flags[trial % sticky_flags.size()];
            const auto initial = state;
            FP::FPSR oracle_fpsr{static_cast<std::uint32_t>(initial.fpsr)};
            const auto oracle = static_cast<std::uint32_t>(FP::FPToFixed<std::uint32_t>(32, input, 0, true,
                FP::FPCR{static_cast<std::uint32_t>(initial.fpcr)}, FP::RoundingMode::TowardsZero, oracle_fpsr));
            auto oracle_flags = oracle_fpsr.Value();
            const auto magnitude = input & 0x7fffffff;
            if ((initial.fpcr & (1ULL << 24)) && magnitude != 0 && magnitude < 0x00800000) {
                oracle_flags = (oracle_flags & ~0x80U) | (static_cast<std::uint32_t>(initial.fpsr) & 0x80U);
            }
#if defined(__x86_64__) || defined(_M_X64)
            const auto host_mxcsr = _mm_getcsr();
#endif
            probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
            REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
            for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
            for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
            baseline.SetPC(0);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
            baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("instruction=" << std::hex << form.instruction << " input=" << input << std::dec
                 << " trial=" << trial << " fpcr=" << initial.fpcr);
            if (form.vector_destination) {
                REQUIRE(static_cast<std::uint32_t>(state.vector[form.destination][0]) == oracle);
            } else {
                REQUIRE(static_cast<std::uint32_t>(state.reg[form.destination]) == oracle);
            }
            REQUIRE(state.fpsr == oracle_flags);
            for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                INFO("register=" << reg);
                REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
            }
            for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
                INFO("vector=" << vec);
                REQUIRE(state.vector[vec] == baseline.GetVector(vec));
            }
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
            REQUIRE(state.fpcr == baseline.GetFpcr());
            REQUIRE(state.fpsr == baseline.GetFpsr());
        }
    }
    A64TestEnv env;
    A64::UserConfig config{};
    const auto scaled = MakeLoop(env, config, {0x1e19f7e0, 0x14000000}); // fcvtzu w0, s31, #3
    REQUIRE(std::any_of(scaled.instructions.begin(), scaled.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPSingleToFixedU32 && inst.GetArg(1).IsImmediate() &&
               inst.GetArg(1).GetImmediateAsU64() == 3;
    }));
    REQUIRE_FALSE(SupportedOperations(scaled));
}

TEST_CASE("A64: LLVM FP32 numeric per-operation exception flags", "[a64][llvm-probe]") {
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x807fffff},
        std::uint32_t{0x00800000}, std::uint32_t{0x80800000},
        std::bit_cast<std::uint32_t>(1.0f), std::bit_cast<std::uint32_t>(-1.0f),
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0xffc00002},
        std::uint32_t{0x7f800001}, std::uint32_t{0xff800002},
    };
    for (const bool maximum : {false, true}) {
        A64TestEnv env;
        A64::UserConfig config{};
        auto block = MakeLoop(env, config, {
            maximum ? 0x1e226820U : 0x1e227820U, // fmaxnm/fminnm s0, s1, s2
            0xb5ffffe9, // cbnz x9, start
        });
        REQUIRE(SupportedOperations(block));
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (std::size_t trial = 0; trial < patterns.size() * patterns.size() * 4; ++trial) {
            const auto pair = trial % (patterns.size() * patterns.size());
            const auto mode = trial / (patterns.size() * patterns.size());
            ProbeState state{};
            state.vector[1][0] = patterns[pair / patterns.size()];
            state.vector[2][0] = patterns[pair % patterns.size()];
            state.fpcr = ((mode % 2) << 24) | ((mode / 2) << 25);
            state.ticks = block.CycleCount();
#if defined(__x86_64__) || defined(_M_X64)
            const auto host_mxcsr = _mm_getcsr();
#endif
            probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
            REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
            baseline.SetVector(1, {patterns[pair / patterns.size()], 0});
            baseline.SetVector(2, {patterns[pair % patterns.size()], 0});
            baseline.SetRegister(9, 0);
            baseline.SetPC(0);
            baseline.SetFpcr(static_cast<std::uint32_t>(state.fpcr));
            baseline.SetFpsr(0);
            env.ticks_left = block.CycleCount();
            baseline.Run();
            INFO("maximum=" << maximum << " trial=" << trial);
            REQUIRE(state.vector[0] == baseline.GetVector(0));
            REQUIRE(state.fpsr == baseline.GetFpsr());
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
        }
    }
}

TEST_CASE("A64: LLVM unsigned floor per-operation exception flags", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {0x1e310020, 0xb5ffffe9}); // fcvtmu w0, s1; cbnz x9, start
    REQUIRE(SupportedOperations(block));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x807fffff},
        std::uint32_t{0x00800000}, std::uint32_t{0x80800000},
        std::bit_cast<std::uint32_t>(0.5f), std::bit_cast<std::uint32_t>(1.5f),
        std::bit_cast<std::uint32_t>(-0.5f), std::bit_cast<std::uint32_t>(-1.5f),
        std::uint32_t{0x4f7fffff}, std::uint32_t{0x4f800000},
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0xffc00001},
        std::uint32_t{0x7f800001}, std::uint32_t{0xff800001},
    };
    for (std::size_t trial = 0; trial < patterns.size() * 4; ++trial) {
        const auto mode = trial / patterns.size();
        const auto input = patterns[trial % patterns.size()];
        ProbeState state{};
        state.vector[1][0] = input;
        state.fpcr = ((mode % 2) << 24) | ((mode / 2) << 25);
        state.ticks = block.CycleCount();
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        baseline.SetVector(1, {input, 0});
        baseline.SetRegister(9, 0);
        baseline.SetPC(0);
        baseline.SetFpcr(static_cast<std::uint32_t>(state.fpcr));
        baseline.SetFpsr(0);
        env.ticks_left = block.CycleCount();
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << state.fpcr);
        REQUIRE(state.reg[0] == baseline.GetRegister(0));
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM FP32 numeric and unsigned linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e226820, // fmaxnm s0, s1, s2
        0x1e2678a4, // fminnm s4, s5, s6
        0x1e310107, // fcvtmu w7, s8
        0xd1000529, // sub x9, x9, #1
        0xb5ffff89, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP32 numeric LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    constexpr auto one = std::bit_cast<std::uint32_t>(1.0f);
    constexpr auto two = std::bit_cast<std::uint32_t>(2.0f);
    constexpr auto half = std::bit_cast<std::uint32_t>(0.5f);
    constexpr auto one_half = std::bit_cast<std::uint32_t>(1.5f);
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[1][0] = one;
        state.vector[2][0] = two;
        state.vector[5][0] = one;
        state.vector[6][0] = half;
        state.vector[8][0] = one_half;
        state.reg[9] = iterations;
        state.ticks = iterations * 5;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(1, {one, 0});
        jit.SetVector(2, {two, 0});
        jit.SetVector(5, {one, 0});
        jit.SetVector(6, {half, 0});
        jit.SetVector(8, {one_half, 0});
        jit.SetRegister(9, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 5;
        jit.Run();
        return std::array{jit.GetVector(0)[0], jit.GetVector(4)[0], jit.GetRegister(7)};
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.vector[0][0] == two);
    REQUIRE(probe_result.vector[4][0] == half);
    REQUIRE(probe_result.reg[7] == 1);
    REQUIRE(probe_result.reg[9] == 0);
    REQUIRE(probe_result.fpsr == 0x10);
    REQUIRE(probe_result.pc == 20);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == (std::array{probe_result.vector[0][0], probe_result.vector[4][0], probe_result.reg[7]}));
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(9) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled FP32 numeric trace") {
        return run_probe().reg[7];
    };
    BENCHMARK("Dynarmic fresh FP32 numeric JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh)[2];
    };
    BENCHMARK("Dynarmic warmed FP32 numeric linked x64") {
        return run_baseline(warmed)[2];
    };
}

TEST_CASE("A64: LLVM signed word-to-single linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e220020, // scvtf s0, w1
        0x1e220062, // scvtf s2, w3
        0xd1000529, // sub x9, x9, #1
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "Signed word LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    auto run_probe = [&] {
        ProbeState state{};
        state.reg[1] = 0x01000001;
        state.reg[3] = 0xfeffffff;
        state.reg[9] = iterations;
        state.ticks = iterations * 4;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetRegister(1, 0x01000001);
        jit.SetRegister(3, 0xfeffffff);
        jit.SetRegister(9, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 4;
        jit.Run();
        return std::pair{jit.GetVector(0), jit.GetVector(2)};
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.vector[0] == (std::array<std::uint64_t, 2>{std::bit_cast<std::uint32_t>(16777216.0f), 0}));
    REQUIRE(probe_result.vector[2] == (std::array<std::uint64_t, 2>{std::bit_cast<std::uint32_t>(-16777216.0f), 0}));
    REQUIRE(probe_result.reg[9] == 0);
    REQUIRE(probe_result.fpsr == 0x10);
    REQUIRE(probe_result.pc == 16);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == (std::pair{probe_result.vector[0], probe_result.vector[2]}));
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(9) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled signed-word trace") {
        return run_probe().vector[0][0];
    };
    BENCHMARK("Dynarmic fresh signed-word JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh).first[0];
    };
    BENCHMARK("Dynarmic warmed signed-word linked x64") {
        return run_baseline(warmed).first[0];
    };
}

TEST_CASE("A64: LLVM scalar FP32 fused linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1f020c20, // fmadd s0, s1, s2, s3
        0x1f069ca4, // fmsub s4, s5, s6, s7
        0xd1000529, // sub x9, x9, #1
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP32 fused LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    constexpr auto one = std::bit_cast<std::uint32_t>(1.0f);
    constexpr auto half = std::bit_cast<std::uint32_t>(0.5f);
    constexpr auto two = std::bit_cast<std::uint32_t>(2.0f);
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[1][0] = one;
        state.vector[2][0] = half;
        state.vector[3][0] = one;
        state.vector[5][0] = one;
        state.vector[6][0] = half;
        state.vector[7][0] = two;
        state.reg[9] = iterations;
        state.ticks = iterations * 4;
        scalar_fma32_corrections = 0;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(1, {one, 0});
        jit.SetVector(2, {half, 0});
        jit.SetVector(3, {one, 0});
        jit.SetVector(5, {one, 0});
        jit.SetVector(6, {half, 0});
        jit.SetVector(7, {two, 0});
        jit.SetRegister(9, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 4;
        jit.Run();
        return std::pair{jit.GetVector(0), jit.GetVector(4)};
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.vector[0] == (std::array<std::uint64_t, 2>{std::bit_cast<std::uint32_t>(1.5f), 0}));
    REQUIRE(probe_result.vector[4] == (std::array<std::uint64_t, 2>{std::bit_cast<std::uint32_t>(1.5f), 0}));
    REQUIRE(probe_result.reg[9] == 0);
    REQUIRE(probe_result.fpsr == 0);
    REQUIRE(probe_result.pc == 16);
    REQUIRE(probe_result.ticks == 0);
    REQUIRE(scalar_fma32_corrections == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == (std::pair{probe_result.vector[0], probe_result.vector[4]}));
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(9) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled FP32 fused trace") {
        return run_probe().vector[0][0];
    };
    BENCHMARK("Dynarmic fresh FP32 fused JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh).first[0];
    };
    BENCHMARK("Dynarmic warmed FP32 fused linked x64") {
        return run_baseline(warmed).first[0];
    };
}

TEST_CASE("A64: LLVM scalar FP32 arithmetic linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e212800, // fadd s0, s0, s1
        0x1e223800, // fsub s0, s0, s2
        0x1e230800, // fmul s0, s0, s3
        0xd1000484, // sub x4, x4, #1
        0xb5ffff84, // cbnz x4, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP32 arithmetic LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    const std::array<std::uint32_t, 4> inputs{
        std::bit_cast<std::uint32_t>(1.0f), std::bit_cast<std::uint32_t>(0.5f),
        std::bit_cast<std::uint32_t>(0.25f), std::bit_cast<std::uint32_t>(1.0f),
    };
    auto run_probe = [&] {
        ProbeState state{};
        for (std::size_t reg = 0; reg < inputs.size(); ++reg) state.vector[reg][0] = inputs[reg];
        state.reg[4] = iterations;
        state.ticks = iterations * 5;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        for (std::size_t reg = 0; reg < inputs.size(); ++reg) jit.SetVector(reg, {inputs[reg], 0});
        jit.SetRegister(4, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 5;
        jit.Run();
        return jit.GetVector(0);
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.vector[0] == (std::array<std::uint64_t, 2>{std::bit_cast<std::uint32_t>(500'001.0f), 0}));
    REQUIRE(probe_result.reg[4] == 0);
    REQUIRE(probe_result.fpsr == 0);
    REQUIRE(probe_result.pc == 20);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == probe_result.vector[0]);
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(4) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled scalar FP32 arithmetic trace") {
        return run_probe().vector[0][0];
    };
    BENCHMARK("Dynarmic fresh scalar FP32 arithmetic JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh)[0];
    };
    BENCHMARK("Dynarmic warmed scalar FP32 arithmetic linked x64") {
        return run_baseline(warmed)[0];
    };
}

TEST_CASE("A64: LLVM FP64 vector subtract linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x4ee2d420, // fsub v0.2d, v1.2d, v2.2d
        0xd1000463, // sub x3, x3, #1
        0xb5ffffc3, // cbnz x3, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP64 vector subtract LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    const std::array<std::uint64_t, 2> left{std::bit_cast<std::uint64_t>(2.0), std::bit_cast<std::uint64_t>(-1.0)};
    const std::array<std::uint64_t, 2> right{std::bit_cast<std::uint64_t>(1.0), std::bit_cast<std::uint64_t>(0.5)};
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[1] = left;
        state.vector[2] = right;
        state.reg[3] = iterations;
        state.ticks = iterations * 3;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(1, left);
        jit.SetVector(2, right);
        jit.SetRegister(3, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 3;
        jit.Run();
        return jit.GetVector(0);
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.vector[0] == (std::array<std::uint64_t, 2>{
        std::bit_cast<std::uint64_t>(1.0), std::bit_cast<std::uint64_t>(-1.5)}));
    REQUIRE(probe_result.reg[3] == 0);
    REQUIRE(probe_result.fpsr == 0);
    REQUIRE(probe_result.pc == 12);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == probe_result.vector[0]);
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(3) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled FP64 vector subtract trace") {
        return run_probe().vector[0][0];
    };
    BENCHMARK("Dynarmic fresh FP64 vector subtract JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh)[0];
    };
    BENCHMARK("Dynarmic warmed FP64 vector subtract linked x64") {
        return run_baseline(warmed)[0];
    };
}

TEST_CASE("A64: LLVM FP64 vector fused multiply-add differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x4e62cc20, // fmla v0.2d, v1.2d, v2.2d
        0x4e65cc83, // fmla v3.2d, v4.2d, v5.2d
        0xd1000529, // sub x9, x9, #1
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPVectorMulAdd64 &&
               inst.GetArg(3).IsImmediate() && inst.GetArg(3).GetImmediateAsU64() == 1;
    }));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x800fffffffffffffULL},
        std::uint64_t{0x0010000000000000ULL}, std::bit_cast<std::uint64_t>(0.5),
        std::bit_cast<std::uint64_t>(1.0), std::bit_cast<std::uint64_t>(2.0),
        std::bit_cast<std::uint64_t>(-1.0), std::bit_cast<std::uint64_t>(-2.0),
        std::uint64_t{0x7fefffffffffffffULL}, std::uint64_t{0xffefffffffffffffULL},
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0xfff8000000000001ULL},
        std::uint64_t{0x7ff0000000000001ULL}, std::uint64_t{0xfff0000000000001ULL},
    };
    std::mt19937_64 random{0xf6a643};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    constexpr std::array directed{
        std::array<std::uint64_t, 3>{0x7ff8000000000001ULL, 0, 0x7ff0000000000000ULL},
        std::array<std::uint64_t, 3>{0x7ff8000000000001ULL, 0x7ff0000000000000ULL, 0},
        std::array<std::uint64_t, 3>{0, 0x0010000000000000ULL, 0x3fefffffffffffffULL},
        std::array<std::uint64_t, 3>{0, 0x8010000000000000ULL, 0x3fefffffffffffffULL},
        std::array<std::uint64_t, 3>{0x0010000000000000ULL, 0x8010000000000000ULL, 0x3ca0000000000000ULL},
        std::array<std::uint64_t, 3>{0, 0x0010000000000000ULL, std::bit_cast<std::uint64_t>(1.0)},
    };
    constexpr auto directed_start = matrix_size * 16 + 256;
    for (std::size_t trial = 0; trial < directed_start + directed.size() * 16; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < matrix_size * 16) {
            const auto pair = trial % matrix_size;
            state.vector[0] = {patterns[(pair / 3) % patterns.size()], patterns[(pair / 7) % patterns.size()]};
            state.vector[1] = {patterns[pair / patterns.size()], patterns[(pair / 11) % patterns.size()]};
            state.vector[2] = {patterns[pair % patterns.size()], patterns[(pair / 13) % patterns.size()]};
            state.vector[3] = {patterns[(pair / 17) % patterns.size()], patterns[(pair / 19) % patterns.size()]};
            state.vector[4] = {patterns[(pair / 23) % patterns.size()], patterns[(pair / 29) % patterns.size()]};
            state.vector[5] = {patterns[(pair / 31) % patterns.size()], patterns[(pair / 37) % patterns.size()]};
        } else if (trial >= directed_start) {
            const auto& operands = directed[(trial - directed_start) / 16];
            state.vector[0] = {operands[0], 0};
            state.vector[1] = {operands[1], std::bit_cast<std::uint64_t>(1.0)};
            state.vector[2] = {operands[2], std::bit_cast<std::uint64_t>(1.0)};
            state.vector[3] = {0, 0};
            state.vector[4] = {std::bit_cast<std::uint64_t>(1.0), std::bit_cast<std::uint64_t>(1.0)};
            state.vector[5] = {std::bit_cast<std::uint64_t>(1.0), std::bit_cast<std::uint64_t>(1.0)};
        }
        state.reg[9] = trial >= directed_start ? 1 : 1 + trial % 3;
        state.ticks = block.CycleCount() * state.reg[9];
        state.nzcv = random() & 0xf0000000;
        const auto mode = trial >= directed_start ? (trial - directed_start) % 16 : (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = trial >= directed_start ? 0 : trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        if (trial >= directed_start) vector_fma_corrections = 0;
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        if (trial >= directed_start && trial < directed_start + 2 * 16) {
            REQUIRE((state.fpsr & 1) == 0);
        }
        if (trial >= directed_start + 2 * 16 && trial < directed_start + 3 * 16 && (mode / 4) % 2) {
            REQUIRE(state.vector[0][0] == 0);
        }
        if (trial >= directed_start + 5 * 16 && (mode / 4) % 2) {
            REQUIRE(state.vector[0][0] == 0x0010000000000000ULL);
            REQUIRE(vector_fma_corrections != 0);
        }
    }
}

TEST_CASE("A64: LLVM FP64 vector fused multiply-add linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x4e62cc20, // fmla v0.2d, v1.2d, v2.2d
        0xd1000463, // sub x3, x3, #1
        0xb5ffffc3, // cbnz x3, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP64 vector FMA LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    const std::array<std::uint64_t, 2> addend{std::bit_cast<std::uint64_t>(1.0), std::bit_cast<std::uint64_t>(-2.0)};
    const std::array<std::uint64_t, 2> lhs{std::bit_cast<std::uint64_t>(0.5), std::bit_cast<std::uint64_t>(-1.0)};
    const std::array<std::uint64_t, 2> rhs{std::bit_cast<std::uint64_t>(2.0), std::bit_cast<std::uint64_t>(0.5)};
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[0] = addend;
        state.vector[1] = lhs;
        state.vector[2] = rhs;
        state.reg[3] = iterations;
        state.ticks = iterations * 3;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(0, addend);
        jit.SetVector(1, lhs);
        jit.SetVector(2, rhs);
        jit.SetRegister(3, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 3;
        jit.Run();
        return jit.GetVector(0);
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.vector[0] == (std::array<std::uint64_t, 2>{
        std::bit_cast<std::uint64_t>(2'000'001.0), std::bit_cast<std::uint64_t>(-1'000'002.0)}));
    REQUIRE(probe_result.reg[3] == 0);
    REQUIRE(probe_result.fpsr == 0);
    REQUIRE(probe_result.pc == 12);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == probe_result.vector[0]);
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(3) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled FP64 vector FMA trace") {
        return run_probe().vector[0][0];
    };
    BENCHMARK("Dynarmic fresh FP64 vector FMA JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh)[0];
    };
    BENCHMARK("Dynarmic warmed FP64 vector FMA linked x64") {
        return run_baseline(warmed)[0];
    };
}

TEST_CASE("A64: LLVM mixed-width memory write differential", "[a64][llvm-probe]") {
    RecordingA64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x39000020, // strb w0, [x1]
        0xb9000062, // str w2, [x3]
        0xf90000a4, // str x4, [x5]
        0x39400027, // ldrb w7, [x1]
        0xb5ffff86, // cbnz x6, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 5);
    auto first_write = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::A64WriteMemory8;
    });
    REQUIRE(first_write != block.instructions.end());
    first_write->SetArg(3, IR::Value{IR::AccType::ORDERED});
    REQUIRE_FALSE(SupportedOperations(block));
    first_write->SetArg(3, IR::Value{IR::AccType::NORMAL});
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    for (std::uint64_t i = 0; i < 128; ++i) {
        env.modified_memory[0x1000 + i] = static_cast<std::uint8_t>(i * 17 + 3);
    }
    const std::array addresses{
        std::uint64_t{0}, std::uint64_t{4}, std::uint64_t{0x1000},
        std::uint64_t{0x1001}, std::uint64_t{0x1078},
        std::numeric_limits<std::uint64_t>::max() - 7,
    };
    std::mt19937_64 random{0xa4b116};
    for (int trial = 0; trial < 120; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        state.reg[1] = addresses[trial % addresses.size()];
        state.reg[3] = addresses[(trial / 2) % addresses.size()];
        state.reg[5] = addresses[(trial / 3) % addresses.size()];
        state.reg[6] = trial % 2;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        state.memory_context = &env;
        state.read_memory = ProbeMemoryRead;
        state.write_memory = ProbeMemoryWrite;
        env.code_mem_modified_by_guest = false;
        const auto initial = state;
        const auto initial_memory = env.modified_memory;
        const auto initial_code_modified = env.code_mem_modified_by_guest;
        probe.entry(&state);
        const auto probe_events = env.events;
        const auto probe_reads = env.reads;
        const auto probe_writes = env.writes;
        const auto probe_memory = env.modified_memory;
        const auto probe_code_modified = env.code_mem_modified_by_guest;
        const bool expected_code_write = env.IsInCodeMem(initial.reg[1]) ||
                                         env.IsInCodeMem(initial.reg[3]) || env.IsInCodeMem(initial.reg[5]);
        REQUIRE(probe_code_modified == expected_code_write);
        env.events.clear();
        env.reads.clear();
        env.writes.clear();
        env.modified_memory = initial_memory;
        env.code_mem_modified_by_guest = initial_code_modified;
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
            baseline.SetRegister(reg, initial.reg[reg]);
        }
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(env.events == probe_events);
        REQUIRE(env.reads == probe_reads);
        REQUIRE(env.writes == probe_writes);
        REQUIRE(env.code_mem_modified_by_guest == probe_code_modified);
        REQUIRE(env.modified_memory.size() == probe_memory.size());
        for (const auto& [address, value] : probe_memory) {
            const auto found = env.modified_memory.find(address);
            REQUIRE(found != env.modified_memory.end());
            REQUIRE(found->second == value);
        }
        for (std::size_t size : {1, 4, 8}) {
            REQUIRE(std::any_of(probe_writes.begin(), probe_writes.end(), [size](const auto& write) {
                return write.size == size;
            }));
        }
        env.events.clear();
        env.reads.clear();
        env.writes.clear();
    }
}

TEST_CASE("A64: LLVM halfword memory and lane differential", "[a64][llvm-probe]") {
    RecordingA64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x79400020, // ldrh w0, [x1]
        0x79000040, // strh w0, [x2]
        0x7d400083, // ldr h3, [x4]
        0x7d0000a3, // str h3, [x5]
        0x4e1e1e30, // mov v16.h[7], w17
        0x0e1e3e12, // umov w18, v16.h[7]
        0x4e0e1e93, // mov v19.h[3], w20
        0x0e0e3e75, // umov w21, v19.h[3]
        0x4e121ef6, // mov v22.h[4], w23
        0x0e123ed8, // umov w24, v22.h[4]
        0xb5fffecd, // cbnz x13, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 11);
    REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::VectorSetElement16;
    }));
    auto rejected = MakeLoop(env, config, {
        0x79400020, 0x79000040, 0x7d400083, 0x7d0000a3,
        0x4e1e1e30, 0x0e1e3e12, 0x4e0e1e93, 0x0e0e3e75,
        0x4e121ef6, 0x0e123ed8, 0xb5fffecd,
    });
    auto half_read = std::find_if(rejected.instructions.begin(), rejected.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::A64ReadMemory16;
    });
    REQUIRE(half_read != rejected.instructions.end());
    half_read->SetArg(2, IR::Value{IR::AccType::ATOMIC});
    REQUIRE_FALSE(SupportedOperations(rejected));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    for (std::uint64_t i = 0; i < 128; ++i) {
        env.modified_memory[0x1000 + i] = static_cast<std::uint8_t>(i * 19 + 7);
    }
    constexpr std::array addresses{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x1000},
        std::uint64_t{0x1003}, std::uint64_t{0x107f},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xa4b11a};
    for (int trial = 0; trial < 240; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        state.reg[1] = addresses[trial % addresses.size()];
        state.reg[2] = addresses[(trial / 2) % addresses.size()];
        state.reg[4] = addresses[(trial / 3) % addresses.size()];
        state.reg[5] = addresses[(trial / 4) % addresses.size()];
        state.reg[13] = trial % 2;
        state.reg[17] = trial % 3 == 0 ? 0xffffffffffffffffULL : trial % 3 == 1 ? 0x10000 : random();
        state.reg[20] = trial % 3 == 0 ? 0xffffffffffffffffULL : trial % 3 == 1 ? 0x10000 : random();
        state.reg[23] = trial % 3 == 0 ? 0xffffffffffffffffULL : trial % 3 == 1 ? 0x10000 : random();
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        state.memory_context = &env;
        state.read_memory = ProbeMemoryRead;
        state.write_memory = ProbeMemoryWrite;
        env.code_mem_modified_by_guest = false;
        const auto initial = state;
        const auto initial_memory = env.modified_memory;
        probe.entry(&state);
        const auto probe_events = env.events;
        const auto probe_memory = env.modified_memory;
        const auto probe_code_modified = env.code_mem_modified_by_guest;
        env.events.clear();
        env.reads.clear();
        env.writes.clear();
        env.modified_memory = initial_memory;
        env.code_mem_modified_by_guest = false;
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(env.events == probe_events);
        REQUIRE(env.modified_memory == probe_memory);
        REQUIRE(env.code_mem_modified_by_guest == probe_code_modified);
        env.events.clear();
        env.reads.clear();
        env.writes.clear();
    }
}

TEST_CASE("A64: optimized ordered word read retains a seq-cst fence", "[a64][llvm-probe][ordered-read]") {
    struct Inspection {
        std::size_t fences{};
        std::size_t seq_cst_fences{};
        std::size_t calls_before_fence{};
        std::size_t calls_after_fence{};
    } ordered, normal;
    const auto inspect = +[](LLVMModuleRef module, void* context) {
        auto& result = *static_cast<Inspection*>(context);
        for (auto* function = LLVMGetFirstFunction(module); function; function = LLVMGetNextFunction(function)) {
            for (auto* basic_block = LLVMGetFirstBasicBlock(function); basic_block;
                 basic_block = LLVMGetNextBasicBlock(basic_block)) {
                bool saw_fence = false;
                std::size_t preceding_calls = 0;
                for (auto* inst = LLVMGetFirstInstruction(basic_block); inst; inst = LLVMGetNextInstruction(inst)) {
                    switch (LLVMGetInstructionOpcode(inst)) {
                    case LLVMFence:
                        ++result.fences;
                        result.calls_before_fence += preceding_calls;
                        if (LLVMGetOrdering(inst) == LLVMAtomicOrderingSequentiallyConsistent) {
                            ++result.seq_cst_fences;
                        }
                        saw_fence = true;
                        break;
                    case LLVMCall:
                        if (saw_fence) ++result.calls_after_fence;
                        else ++preceding_calls;
                        break;
                    default: break;
                    }
                }
            }
        }
    };
    RecordingA64TestEnv env;
    A64::UserConfig config{};
    auto ordered_block = MakeLoop(env, config, {0x88dffc20, 0x14000000}); // ldar w0, [x1]
    auto normal_block = MakeLoop(env, config, {0xb9400020, 0x14000000}); // ldr w0, [x1]
    REQUIRE(SupportedOperations(ordered_block));
    REQUIRE(SupportedOperations(normal_block));
    LLVMIntegerLoop ordered_probe{ordered_block, nullptr, false, false, std::nullopt, inspect, &ordered};
    LLVMIntegerLoop normal_probe{normal_block, nullptr, false, false, std::nullopt, inspect, &normal};
    REQUIRE(ordered.fences == 1);
    REQUIRE(ordered.seq_cst_fences == 1);
    REQUIRE(ordered.calls_before_fence == 0);
    REQUIRE(ordered.calls_after_fence >= 1);
    REQUIRE(normal.fences == 0);
    REQUIRE(normal.seq_cst_fences == 0);
}

TEST_CASE("A64: LLVM pinned ordered word reads match Dynarmic", "[a64][llvm-probe][ordered-read]") {
    struct ReadEnv final : RecordingA64TestEnv {
        std::uint32_t result{};
        std::uint64_t MemoryRead(std::uint64_t address, std::size_t size) override {
            events.push_back({'r', address, 0, size});
            reads.emplace_back(address, size);
            return result;
        }
    } probe_env, baseline_env;
    struct Pinned {
        std::uint64_t pc;
        std::vector<std::uint32_t> code;
    };
    const std::array pinned{
        Pinned{0x80348aa0, {0xb00137a0, 0x91045000, 0x88dffc00, 0x12007800, 0xd65f03c0}},
        Pinned{0x801bc74c, {0x11000423, 0x8b030803, 0x88dffc64, 0x35ffff84}},
    };
    std::mt19937_64 random{0x88dffc00};
    for (const auto& candidate : pinned) {
        probe_env.code_mem_start_address = baseline_env.code_mem_start_address = candidate.pc;
        probe_env.code_mem = baseline_env.code_mem = candidate.code;
        A64::UserConfig config{};
        config.callbacks = &probe_env;
        const A64::LocationDescriptor location{candidate.pc, {}};
        IR::Block block{location};
        A64::Translate(block, location, config);
        Optimization::Optimize(block, config, {});
        REQUIRE(block.CycleCount() == candidate.code.size());
        REQUIRE(SupportedOperations(block));
        REQUIRE(SupportedTerminal(block));
        REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::A64ReadMemory32 &&
                   inst.GetArg(2).GetAccType() == IR::AccType::ORDERED && SupportedOperation(inst);
        }) == 1);
        LLVMIntegerLoop probe{block};
        A64::UserConfig baseline_config{};
        baseline_config.callbacks = &baseline_env;
        A64::Jit baseline{baseline_config};
        for (std::size_t trial = 0; trial < 64; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            for (auto& vec : state.vector) vec = {random(), random()};
            state.pc = candidate.pc;
            state.ticks = block.CycleCount();
            state.sp = random();
            state.nzcv = random() & 0xf0000000;
            state.fpcr = (trial % 4) << 22;
            state.fpsr = trial % 2 ? 0x08000010 : 0;
            state.memory_context = &probe_env;
            state.read_memory = ProbeMemoryRead;
            probe_env.result = baseline_env.result = candidate.code.size() == 4 ? 0 :
                static_cast<std::uint32_t>(random());
            const auto initial = state;
            probe.Run(&state);
            baseline.SetRegisters(initial.reg);
            baseline.SetVectors(initial.vector);
            baseline.SetSP(initial.sp);
            baseline.SetPC(initial.pc);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
            baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
            baseline_env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("pc=" << candidate.pc << " trial=" << trial);
            REQUIRE(probe_env.reads.size() == 1);
            REQUIRE(probe_env.reads == baseline_env.reads);
            REQUIRE(probe_env.events == baseline_env.events);
            REQUIRE(state.reg == baseline.GetRegisters());
            REQUIRE(state.vector == baseline.GetVectors());
            REQUIRE(state.sp == baseline.GetSP());
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == baseline_env.ticks_left);
            REQUIRE(state.consumed_cycles == block.CycleCount());
            REQUIRE(state.nzcv == baseline.GetPstate());
            REQUIRE(state.fpcr == baseline.GetFpcr());
            REQUIRE(state.fpsr == baseline.GetFpsr());
            probe_env.events.clear();
            baseline_env.events.clear();
            probe_env.reads.clear();
            baseline_env.reads.clear();
        }
    }
}

TEST_CASE("A64: LLVM ordered word read stays callback-only", "[a64][llvm-probe][ordered-read]") {
    RecordingA64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {0x88dffc20, 0x14000000}); // ldar w0, [x1]
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    auto read = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::A64ReadMemory32;
    });
    REQUIRE(read != block.instructions.end());
    REQUIRE(read->GetArg(2).GetAccType() == IR::AccType::ORDERED);
    for (const auto access : {IR::AccType::ORDEREDRW, IR::AccType::LIMITEDORDERED,
                              IR::AccType::ATOMIC, IR::AccType::VECSTREAM}) {
        read->SetArg(2, IR::Value{access});
        REQUIRE_FALSE(SupportedOperations(block));
    }
    read->SetArg(2, IR::Value{IR::AccType::ORDERED});
    auto store = MakeLoop(env, config, {0x889ffc20, 0x14000000}); // stlr w0, [x1]
    REQUIRE(SupportedOperations(store));
    auto exclusive = MakeLoop(env, config, {0x885ffc20, 0x14000000}); // ldaxr w0, [x1]
    REQUIRE_FALSE(SupportedOperations(exclusive));
    LLVMIntegerLoop probe{block, nullptr, true, true};
    std::array<std::uint8_t, 4> mapped{0x11, 0x22, 0x33, 0x44};
    ProbeState state{};
    state.reg[1] = 0x1000;
    state.ticks = block.CycleCount();
    state.memory_context = &env;
    state.read_memory = ProbeMemoryRead;
    state.mapped_base = mapped.data();
    state.mapped_start = 0x1000;
    state.mapped_size = mapped.size();
    env.modified_memory[0x1000] = 0xa5;
    probe.Run(&state);
    REQUIRE_FALSE(env.reads.empty());
    REQUIRE(env.reads.front() == std::pair<std::uint64_t, std::size_t>{0x1000, 4});
    REQUIRE(state.reg[0] == env.MemoryRead(0x1000, 4));
    REQUIRE(mapped == std::array<std::uint8_t, 4>{0x11, 0x22, 0x33, 0x44});
}

TEST_CASE("A64: prepared ordered read bypasses page-table shortcut", "[a64][llvm-probe][ordered-read]") {
    constexpr const char* name = "EDEN_A64_HOT_TIER_PAGE_TABLE_READS";
    struct RestoreEnv {
        std::optional<std::string> prior;
        ~RestoreEnv() {
#if defined(_WIN32)
            _putenv_s("EDEN_A64_HOT_TIER_PAGE_TABLE_READS", prior ? prior->c_str() : "");
#else
            if (prior) setenv("EDEN_A64_HOT_TIER_PAGE_TABLE_READS", prior->c_str(), 1);
            else unsetenv("EDEN_A64_HOT_TIER_PAGE_TABLE_READS");
#endif
        }
    } restore{std::getenv(name) ? std::optional<std::string>{std::getenv(name)} : std::nullopt};
#if defined(_WIN32)
    REQUIRE(_putenv_s(name, "1") == 0);
#else
    REQUIRE(setenv(name, "1", 1) == 0);
#endif
    struct PageEnv final : RecordingA64TestEnv {
        std::size_t direct_reads{};
        std::size_t callback_reads{};
        bool TryReadHotTierScalar(std::uint64_t, std::size_t, std::uint64_t& value) override {
            ++direct_reads;
            value = 0xdeadbeef;
            return true;
        }
        std::uint64_t MemoryRead(std::uint64_t address, std::size_t size) override {
            ++callback_reads;
            events.push_back({'r', address, 0, size});
            return 0x12345678;
        }
    } native_env, baseline_env;
    native_env.code_mem = baseline_env.code_mem = {0x88dffc20, 0x17ffffff};
    A64::UserConfig config{};
    config.callbacks = &native_env;
    auto candidate = A64::HotBlockCandidate::FromProfile(0, 0, 0, 0, 8, native_env.code_mem);
    REQUIRE(candidate);
    const auto prepared = A64::HotTier::Prepare({*candidate}, 0, config);
    REQUIRE(prepared.rejected == 0);
    REQUIRE(prepared.blocks->blocks.size() == 1);
    auto counted_blocks = std::make_shared<A64::PrecompiledBlockSet>(*prepared.blocks);
    CountedPreparedBlock counted{counted_blocks->blocks[0].execute, counted_blocks->blocks[0].context};
    counted_blocks->blocks[0].execute = ExecuteCountedPreparedBlock;
    counted_blocks->blocks[0].context = &counted;
    config.precompiled_blocks = counted_blocks;
    A64::Jit native{config};
    native.SetPC(0);
    native.SetRegister(1, 0x1000);
    native_env.ticks_left = 2;
    const auto native_reason = native.Run();
    A64::UserConfig baseline_config{};
    baseline_config.callbacks = &baseline_env;
    A64::Jit baseline{baseline_config};
    baseline.SetPC(0);
    baseline.SetRegister(1, 0x1000);
    baseline_env.ticks_left = 2;
    const auto baseline_reason = baseline.Run();
    REQUIRE(counted.hits == 1);
    REQUIRE(native_env.direct_reads == 0);
    REQUIRE(native_env.callback_reads == 1);
    REQUIRE(native.GetRegister(0) == 0x12345678);
    REQUIRE(native_reason == baseline_reason);
    REQUIRE(native.GetRegisters() == baseline.GetRegisters());
    REQUIRE(native.GetPC() == baseline.GetPC());
    REQUIRE(native_env.ticks_left == baseline_env.ticks_left);
    REQUIRE(native_env.events == baseline_env.events);
}

TEST_CASE("A64: prepared ordered read memory abort matches Dynarmic", "[a64][llvm-probe][ordered-read]") {
    struct AbortEnv final : RecordingA64TestEnv {
        A64::Jit* jit{};
        std::uint64_t MemoryRead(std::uint64_t address, std::size_t size) override {
            events.push_back({'r', address, 0, size});
            jit->HaltExecution(HaltReason::MemoryAbort);
            return 0xabcdef01;
        }
    } native_env, baseline_env;
    native_env.code_mem = baseline_env.code_mem = {
        0x88dffc20, // ldar w0, [x1]
        0x91000442, // add x2, x2, #1
        0x17fffffe, // b to start
    };
    A64::UserConfig config{};
    config.callbacks = &native_env;
    config.check_halt_on_memory_access = true;
    auto candidate = A64::HotBlockCandidate::FromProfile(0, 0, 0, 0, 12, native_env.code_mem);
    REQUIRE(candidate);
    const auto prepared = A64::HotTier::Prepare({*candidate}, 0, config);
    REQUIRE(prepared.rejected == 0);
    auto counted_blocks = std::make_shared<A64::PrecompiledBlockSet>(*prepared.blocks);
    CountedPreparedBlock counted{counted_blocks->blocks[0].execute, counted_blocks->blocks[0].context};
    counted_blocks->blocks[0].execute = ExecuteCountedPreparedBlock;
    counted_blocks->blocks[0].context = &counted;
    config.precompiled_blocks = counted_blocks;
    A64::Jit native{config};
    native_env.jit = &native;
    A64::UserConfig baseline_config{};
    baseline_config.callbacks = &baseline_env;
    baseline_config.check_halt_on_memory_access = true;
    A64::Jit baseline{baseline_config};
    baseline_env.jit = &baseline;
    for (std::size_t reg = 0; reg < 31; ++reg) {
        native.SetRegister(reg, 0x1000 + reg * 7);
        baseline.SetRegister(reg, 0x1000 + reg * 7);
    }
    native.SetSP(0x5000);
    baseline.SetSP(0x5000);
    native.SetPstate(0xa0000000);
    baseline.SetPstate(0xa0000000);
    native.SetFpcr(0);
    baseline.SetFpcr(0);
    native.SetFpsr(0x08000010);
    baseline.SetFpsr(0x08000010);
    native.SetPC(0);
    baseline.SetPC(0);
    native_env.ticks_left = baseline_env.ticks_left = 9;
    const auto native_reason = native.Run();
    const auto baseline_reason = baseline.Run();
    REQUIRE(counted.hits == 1);
    REQUIRE(native_reason == HaltReason::MemoryAbort);
    REQUIRE(native_reason == baseline_reason);
    REQUIRE(native.GetRegisters() == baseline.GetRegisters());
    REQUIRE(native.GetSP() == baseline.GetSP());
    REQUIRE(native.GetPstate() == baseline.GetPstate());
    REQUIRE(native.GetFpcr() == baseline.GetFpcr());
    REQUIRE(native.GetFpsr() == baseline.GetFpsr());
    REQUIRE(native.GetPC() == baseline.GetPC());
    REQUIRE(native_env.ticks_left == baseline_env.ticks_left);
    REQUIRE(native_env.events == baseline_env.events);
}

TEST_CASE("A64: LLVM ordered read release handoff", "[a64][llvm-probe][ordered-read]") {
    struct AtomicEnv final : A64TestEnv {
        std::atomic<std::uint32_t> flag{};
        std::atomic<std::uint32_t> payload{};
        std::uint64_t MemoryRead(std::uint64_t address, std::size_t size) override {
            if (size != 4) std::abort();
            if (address == 0x1000) return flag.load(std::memory_order_relaxed);
            if (address == 0x2000) return payload.load(std::memory_order_relaxed);
            std::abort();
        }
    } env;
    A64::UserConfig config{};
    env.code_mem = {
        0x88dffc20, // ldar w0, [x1]
        0xb9400062, // ldr w2, [x3]
        0x34ffffc0, // cbz w0, start
    };
    config.callbacks = &env;
    const A64::LocationDescriptor location{0, {}};
    IR::Block block{location};
    A64::Translate(block, location, config);
    Optimization::Optimize(block, config, {});
    REQUIRE(block.CycleCount() == 3);
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    for (std::uint32_t trial = 1; trial <= 16; ++trial) {
        const auto value = trial * 0x12345;
        env.flag.store(0, std::memory_order_relaxed);
        env.payload.store(0, std::memory_order_relaxed);
        ProbeState state{};
        state.reg[1] = 0x1000;
        state.reg[3] = 0x2000;
        state.sp = 0x5000;
        state.memory_context = &env;
        state.read_memory = +[](void* context, std::uint64_t address, std::uint64_t size) {
            return static_cast<AtomicEnv*>(context)->MemoryRead(address, static_cast<std::size_t>(size));
        };
        const auto initial = state;
        std::atomic<bool> ready{false};
        std::jthread producer{[&] {
            while (!ready.load(std::memory_order_acquire)) std::this_thread::yield();
            env.payload.store(value, std::memory_order_relaxed);
            env.flag.store(value, std::memory_order_release);
        }};
        ready.store(true, std::memory_order_release);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{2};
        do {
            state.ticks = 8192;
            state.consumed_cycles = 0;
            probe.Run(&state);
        } while (state.pc == 0 && std::chrono::steady_clock::now() < deadline);
        producer.join();
        INFO("trial=" << trial);
        REQUIRE(state.pc == 12);
        REQUIRE(state.reg[0] == value);
        REQUIRE(state.reg[2] == value);
        baseline.SetRegisters(initial.reg);
        baseline.SetSP(initial.sp);
        baseline.SetPC(0);
        env.ticks_left = 3;
        baseline.Run();
        REQUIRE(state.reg == baseline.GetRegisters());
        REQUIRE(state.pc == baseline.GetPC());
    }
}

TEST_CASE("A64: LLVM STLR W to LDAR W release handoff", "[a64][llvm-probe][ordered-write]") {
    struct AtomicEnv final : A64TestEnv {
        std::atomic<std::uint32_t> flag{};
        std::atomic<std::uint32_t> payload{};
        std::uint64_t MemoryRead(std::uint64_t address, std::size_t size) override {
            if (size != 4) std::abort();
            if (address == 0x1000) return flag.load(std::memory_order_relaxed);
            if (address == 0x2000) return payload.load(std::memory_order_relaxed);
            std::abort();
        }
        void MemoryWrite(std::uint64_t address, std::uint64_t value, std::size_t size) override {
            if (address != 0x1000 || size != 4) std::abort();
            flag.store(static_cast<std::uint32_t>(value), std::memory_order_relaxed);
        }
    } env;
    A64::UserConfig config{};
    config.callbacks = &env;
    const A64::LocationDescriptor location{0, {}};
    env.code_mem = {0x889ffc61, 0xd65f03c0}; // stlr w1, [x3]; ret
    IR::Block writer_block{location};
    A64::Translate(writer_block, location, config);
    Optimization::Optimize(writer_block, config, {});
    REQUIRE(writer_block.CycleCount() == 2);
    REQUIRE(SupportedOperations(writer_block));
    REQUIRE(SupportedTerminal(writer_block));
    LLVMIntegerLoop writer{writer_block};
    env.code_mem = {0x88dffc20, 0xb9400062, 0x34ffffc0}; // ldar w0, [x1]; ldr w2, [x3]; cbz w0, start
    IR::Block reader_block{location};
    A64::Translate(reader_block, location, config);
    Optimization::Optimize(reader_block, config, {});
    REQUIRE(reader_block.CycleCount() == 3);
    REQUIRE(SupportedOperations(reader_block));
    REQUIRE(SupportedTerminal(reader_block));
    LLVMIntegerLoop reader{reader_block};
    for (std::uint32_t trial = 1; trial <= 16; ++trial) {
        const auto value = trial * 0x12345;
        env.flag.store(0, std::memory_order_relaxed);
        env.payload.store(0, std::memory_order_relaxed);
        ProbeState writer_state{};
        writer_state.reg[1] = value;
        writer_state.reg[3] = 0x1000;
        writer_state.reg[30] = 8;
        writer_state.ticks = 2;
        writer_state.memory_context = &env;
        writer_state.write_memory = +[](void* context, std::uint64_t address, std::uint64_t data, std::uint64_t size) {
            static_cast<AtomicEnv*>(context)->MemoryWrite(address, data, static_cast<std::size_t>(size));
        };
        ProbeState reader_state{};
        reader_state.reg[1] = 0x1000;
        reader_state.reg[3] = 0x2000;
        reader_state.memory_context = &env;
        reader_state.read_memory = +[](void* context, std::uint64_t address, std::uint64_t size) {
            return static_cast<AtomicEnv*>(context)->MemoryRead(address, static_cast<std::size_t>(size));
        };
        std::atomic<bool> ready{false};
        std::jthread producer{[&] {
            while (!ready.load(std::memory_order_acquire)) std::this_thread::yield();
            env.payload.store(value, std::memory_order_relaxed);
            writer.Run(&writer_state);
        }};
        ready.store(true, std::memory_order_release);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{2};
        do {
            reader_state.ticks = 8192;
            reader_state.consumed_cycles = 0;
            reader.Run(&reader_state);
        } while (reader_state.pc == 0 && std::chrono::steady_clock::now() < deadline);
        producer.join();
        INFO("trial=" << trial);
        REQUIRE(writer_state.pc == 8);
        REQUIRE(writer_state.consumed_cycles == 2);
        REQUIRE(reader_state.pc == 12);
        REQUIRE(reader_state.reg[0] == value);
        REQUIRE(reader_state.reg[2] == value);
    }
}

TEST_CASE("A64: ordered STLR W has a post-callback fence and no mapped store", "[a64][llvm-probe][ordered-write]") {
    struct Inspection {
        std::size_t fences{};
        std::size_t calls_before{};
        std::size_t calls_after{};
    } ordered, normal;
    const auto inspect = +[](LLVMModuleRef module, void* context) {
        auto& result = *static_cast<Inspection*>(context);
        for (auto* function = LLVMGetFirstFunction(module); function; function = LLVMGetNextFunction(function)) {
            for (auto* block = LLVMGetFirstBasicBlock(function); block; block = LLVMGetNextBasicBlock(block)) {
                std::size_t preceding_calls = 0;
                bool saw_fence = false;
                for (auto* inst = LLVMGetFirstInstruction(block); inst; inst = LLVMGetNextInstruction(inst)) {
                    if (LLVMGetInstructionOpcode(inst) == LLVMFence) {
                        REQUIRE(LLVMGetOrdering(inst) == LLVMAtomicOrderingSequentiallyConsistent);
                        ++result.fences;
                        result.calls_before += preceding_calls;
                        saw_fence = true;
                    } else if (LLVMGetInstructionOpcode(inst) == LLVMCall) {
                        if (saw_fence) ++result.calls_after;
                        else ++preceding_calls;
                    }
                }
            }
        }
    };
    RecordingA64TestEnv env;
    A64::UserConfig config{};
    const auto ordered_block = MakeLoop(env, config, {0x889ffc61, 0xd65f03c0});
    const auto normal_block = MakeLoop(env, config, {0xb9000061, 0xd65f03c0});
    REQUIRE(ordered_block.CycleCount() == 2);
    REQUIRE(SupportedOperations(ordered_block));
    REQUIRE(SupportedTerminal(ordered_block));
    LLVMIntegerLoop ordered_probe{ordered_block, nullptr, true, true, std::nullopt, inspect, &ordered};
    LLVMIntegerLoop normal_probe{normal_block, nullptr, true, true, std::nullopt, inspect, &normal};
    REQUIRE(ordered.fences == 1);
    REQUIRE(ordered.calls_before >= 1);
    REQUIRE(ordered.calls_after == 0);
    REQUIRE(normal.fences == 0);
    std::array<std::uint8_t, 4> mapped{0x11, 0x22, 0x33, 0x44};
    ProbeState state{};
    state.reg[1] = 0xabcdef01;
    state.reg[3] = 0x1000;
    state.reg[30] = 0x2000;
    state.ticks = 2;
    state.memory_context = &env;
    state.write_memory = ProbeMemoryWrite;
    state.mapped_base = mapped.data();
    state.mapped_start = 0x1000;
    state.mapped_size = mapped.size();
    ordered_probe.Run(&state);
    REQUIRE_FALSE(env.writes.empty());
    REQUIRE(env.writes.front() == RecordingA64TestEnv::Write{0x1000, 0xabcdef01, 4});
    REQUIRE(mapped == std::array<std::uint8_t, 4>{0x11, 0x22, 0x33, 0x44});
    REQUIRE(state.pc == 0x2000);
    REQUIRE(state.consumed_cycles == 2);
}

TEST_CASE("A64: pinned ordered STLR W matches callback-only Dynarmic", "[a64][llvm-probe][ordered-write]") {
    constexpr std::uint64_t pc = 0x801bc778;
    constexpr std::array words{0x889ffc61U, 0xd65f03c0U};
    RecordingA64TestEnv native_env, baseline_env;
    native_env.code_mem_start_address = baseline_env.code_mem_start_address = pc;
    native_env.code_mem.assign(words.begin(), words.end());
    baseline_env.code_mem = native_env.code_mem;
    A64::UserConfig config{};
    config.callbacks = &native_env;
    const auto candidate = A64::HotBlockCandidate::FromProfile(pc, pc, pc, 0, 8, native_env.code_mem);
    REQUIRE(candidate);
    const auto prepared = A64::HotTier::Prepare({*candidate}, pc, config);
    REQUIRE(prepared.rejected == 0);
    REQUIRE(prepared.blocks->blocks.size() == 1);
    auto counted_blocks = std::make_shared<A64::PrecompiledBlockSet>(*prepared.blocks);
    CountedPreparedBlock counted{counted_blocks->blocks[0].execute, counted_blocks->blocks[0].context};
    counted_blocks->blocks[0].execute = ExecuteCountedPreparedBlock;
    counted_blocks->blocks[0].context = &counted;
    config.precompiled_blocks = counted_blocks;
    A64::Jit native{config};
    A64::UserConfig baseline_config{};
    baseline_config.callbacks = &baseline_env;
    A64::Jit baseline{baseline_config};
    std::mt19937_64 random{0x889ffc61};
    for (unsigned trial = 0; trial < 48; ++trial) {
        std::array<std::uint64_t, 31> regs{};
        std::array<A64::Vector, 32> vectors{};
        for (auto& reg : regs) reg = random();
        for (auto& vector : vectors) vector = {random(), random()};
        regs[1] = trial % 2 ? 0x80000000U : 0xffffffffU;
        regs[3] = trial % 2 ? 0x1000 : 0x1ffc;
        regs[30] = 0x9000;
        native.SetRegisters(regs);
        baseline.SetRegisters(regs);
        native.SetVectors(vectors);
        baseline.SetVectors(vectors);
        native.SetSP(0x5000 + trial * 16);
        baseline.SetSP(0x5000 + trial * 16);
        native.SetPC(pc);
        baseline.SetPC(pc);
        native.SetPstate(0xa0000000);
        baseline.SetPstate(0xa0000000);
        native.SetFpcr(0);
        baseline.SetFpcr(0);
        native.SetFpsr(0x08000010);
        baseline.SetFpsr(0x08000010);
        native_env.ticks_left = baseline_env.ticks_left = 2;
        const auto hits = counted.hits;
        const auto native_reason = native.Run();
        const auto baseline_reason = baseline.Run();
        INFO("trial=" << trial);
        REQUIRE(counted.hits == hits + 1);
        REQUIRE(native_reason == baseline_reason);
        REQUIRE(native.GetRegisters() == baseline.GetRegisters());
        REQUIRE(native.GetVectors() == baseline.GetVectors());
        REQUIRE(native.GetSP() == baseline.GetSP());
        REQUIRE(native.GetPC() == baseline.GetPC());
        REQUIRE(native.GetPstate() == baseline.GetPstate());
        REQUIRE(native.GetFpcr() == baseline.GetFpcr());
        REQUIRE(native.GetFpsr() == baseline.GetFpsr());
        REQUIRE(native_env.ticks_left == baseline_env.ticks_left);
        REQUIRE(native_env.events == baseline_env.events);
        REQUIRE(native_env.modified_memory == baseline_env.modified_memory);
        REQUIRE_FALSE(native_env.writes.empty());
        REQUIRE(native_env.writes.front() == RecordingA64TestEnv::Write{regs[3], regs[1] & 0xffffffffU, 4});
        native_env.events.clear();
        baseline_env.events.clear();
        native_env.writes.clear();
        baseline_env.writes.clear();
    }
}

TEST_CASE("A64: ordered STLR W rejects mapped JIT configurations", "[a64][llvm-probe][ordered-write]") {
    RecordingA64TestEnv env;
    env.code_mem = {0x889ffc61, 0xd65f03c0};
    const auto candidate = A64::HotBlockCandidate::FromProfile(0, 0, 0, 0, 8, env.code_mem);
    REQUIRE(candidate);
    A64::UserConfig config{};
    config.callbacks = &env;
    void* page = nullptr;
    config.page_table = &page;
    auto prepared = A64::HotTier::Prepare({*candidate}, 0, config);
    REQUIRE(prepared.rejected == 1);
    REQUIRE(prepared.blocks->blocks.empty());
    config.page_table = nullptr;
    config.fastmem_pointer = std::uintptr_t{0x1000};
    prepared = A64::HotTier::Prepare({*candidate}, 0, config);
    REQUIRE(prepared.rejected == 1);
    REQUIRE(prepared.blocks->blocks.empty());
    config.fastmem_pointer = std::nullopt;
    auto callback_batch = A64::HotTier::Prepare({*candidate}, 0, config);
    REQUIRE(callback_batch.rejected == 0);
    REQUIRE(callback_batch.blocks->requires_callback_only_memory);
    auto counted_blocks = std::make_shared<A64::PrecompiledBlockSet>(*callback_batch.blocks);
    CountedPreparedBlock counted{counted_blocks->blocks[0].execute, counted_blocks->blocks[0].context};
    counted_blocks->blocks[0].execute = ExecuteCountedPreparedBlock;
    counted_blocks->blocks[0].context = &counted;
    config.precompiled_blocks = counted_blocks;
    config.page_table = &page;
    A64::Jit mapped_jit{config};
    mapped_jit.SetRegister(1, 0x12345678);
    mapped_jit.SetRegister(3, 0);
    mapped_jit.SetRegister(30, 0x100);
    mapped_jit.SetPC(0);
    env.ticks_left = 2;
    mapped_jit.Run();
    REQUIRE(counted.hits == 0);
    REQUIRE(mapped_jit.GetPC() == 0x100);
    REQUIRE_FALSE(env.writes.empty());
    REQUIRE(env.writes.front() == RecordingA64TestEnv::Write{0, 0x12345678, 4});
    config.page_table = nullptr;
    env.writes.clear();
    std::array<std::uint32_t, 1024> fastmem{};
    config.fastmem_pointer = reinterpret_cast<std::uintptr_t>(fastmem.data());
    A64::Jit fastmem_jit{config};
    fastmem_jit.SetRegister(1, 0x12345678);
    fastmem_jit.SetRegister(3, 0);
    fastmem_jit.SetRegister(30, 0x100);
    fastmem_jit.SetPC(0);
    env.ticks_left = 2;
    fastmem_jit.Run();
    REQUIRE(counted.hits == 0);
    REQUIRE(fastmem_jit.GetPC() == 0x100);
    REQUIRE((fastmem[0] == 0x12345678 ||
             (!env.writes.empty() && env.writes.front() == RecordingA64TestEnv::Write{0, 0x12345678, 4})));
    config.fastmem_pointer = std::nullopt;
    config.precompiled_blocks.reset();
    auto other = MakeLoop(env, config, {0x889ffc61, 0xd65f03c0});
    auto write = std::find_if(other.instructions.begin(), other.instructions.end(), [](const IR::Inst& inst) {
        return inst.GetOpcode() == IR::Opcode::A64WriteMemory32;
    });
    REQUIRE(write != other.instructions.end());
    REQUIRE(write->GetArg(3).GetAccType() == IR::AccType::ORDERED);
    for (auto access : {IR::AccType::ORDEREDRW, IR::AccType::LIMITEDORDERED,
                        IR::AccType::ATOMIC, IR::AccType::VECSTREAM}) {
        write->SetArg(3, IR::Value{access});
        REQUIRE_FALSE(SupportedOperations(other));
    }
}

TEST_CASE("A64: prepared STLR W memory halts match Dynarmic", "[a64][llvm-probe][ordered-write]") {
    constexpr std::uint64_t pc = 0x801bc778;
    struct HaltEnv final : RecordingA64TestEnv {
        A64::Jit* jit{};
        HaltReason halt_reason{};
        void MemoryWrite(std::uint64_t address, std::uint64_t value, std::size_t size) override {
            events.push_back({'w', address, value, size});
            writes.push_back({address, value, size});
            jit->HaltExecution(halt_reason);
        }
    } native_env, baseline_env;
    native_env.code_mem_start_address = baseline_env.code_mem_start_address = pc;
    native_env.code_mem = baseline_env.code_mem = {0x889ffc61, 0xd65f03c0};
    A64::UserConfig config{};
    config.callbacks = &native_env;
    config.check_halt_on_memory_access = true;
    const auto candidate = A64::HotBlockCandidate::FromProfile(pc, pc, pc, 0, 8, native_env.code_mem);
    REQUIRE(candidate);
    const auto prepared = A64::HotTier::Prepare({*candidate}, pc, config);
    REQUIRE(prepared.rejected == 0);
    auto blocks = std::make_shared<A64::PrecompiledBlockSet>(*prepared.blocks);
    CountedPreparedBlock counted{blocks->blocks[0].execute, blocks->blocks[0].context};
    blocks->blocks[0].execute = ExecuteCountedPreparedBlock;
    blocks->blocks[0].context = &counted;
    config.precompiled_blocks = blocks;
    A64::Jit native{config};
    native_env.jit = &native;
    A64::UserConfig baseline_config{};
    baseline_config.callbacks = &baseline_env;
    baseline_config.check_halt_on_memory_access = true;
    A64::Jit baseline{baseline_config};
    baseline_env.jit = &baseline;
    for (const auto& [address, reason] : {
             std::pair{0xffff'ffff'ffff'fff0ULL, HaltReason::MemoryAbort},
             std::pair{0x1000ULL, HaltReason::MemoryAbort}}) {
        native_env.halt_reason = baseline_env.halt_reason = reason;
        std::array<std::uint64_t, 31> regs{};
        regs[1] = 0xabcdefff;
        regs[3] = address;
        regs[30] = 0x9000;
        native.SetRegisters(regs);
        baseline.SetRegisters(regs);
        native.SetPC(pc);
        baseline.SetPC(pc);
        native.SetPstate(0xa0000000);
        baseline.SetPstate(0xa0000000);
        native.SetFpcr(0);
        baseline.SetFpcr(0);
        native.SetFpsr(0x08000010);
        baseline.SetFpsr(0x08000010);
        native_env.ticks_left = baseline_env.ticks_left = 2;
        const auto hits = counted.hits;
        const auto native_reason = native.Run();
        const auto baseline_reason = baseline.Run();
        INFO("address=" << address);
        REQUIRE(counted.hits == hits + 1);
        REQUIRE(native_reason == reason);
        REQUIRE(native_reason == baseline_reason);
        REQUIRE(native.GetRegisters() == baseline.GetRegisters());
        REQUIRE(native.GetPC() == baseline.GetPC());
        REQUIRE(native.GetPstate() == baseline.GetPstate());
        REQUIRE(native.GetFpcr() == baseline.GetFpcr());
        REQUIRE(native.GetFpsr() == baseline.GetFpsr());
        REQUIRE(native_env.ticks_left == baseline_env.ticks_left);
        REQUIRE(native_env.events == baseline_env.events);
        REQUIRE(native_env.writes.size() == 1);
        REQUIRE(native_env.modified_memory.empty());
        REQUIRE(baseline_env.modified_memory.empty());
        native_env.events.clear();
        baseline_env.events.clear();
        native_env.writes.clear();
        baseline_env.writes.clear();
    }
}

TEST_CASE("A64: LLVM mixed scalar and vector memory differential", "[a64][llvm-probe]") {
    RecordingA64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0xfd400020, // ldr d0, [x1]
        0xfd000040, // str d0, [x2]
        0xbd400083, // ldr s3, [x4]
        0xbd0000a3, // str s3, [x5]
        0xf9400107, // ldr x7, [x8]
        0xf9000127, // str x7, [x9]
        0x3940016a, // ldrb w10, [x11]
        0x3900018a, // strb w10, [x12]
        0x3d4001d0, // ldr b16, [x14]
        0x3d0001f0, // str b16, [x15]
        0xb5fffecd, // cbnz x13, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 11);
    std::size_t vec_reads = 0;
    std::size_t vec_writes = 0;
    for (auto& inst : block.instructions) {
        if (inst.GetOpcode() == IR::Opcode::A64ReadMemory8 ||
            inst.GetOpcode() == IR::Opcode::A64ReadMemory64 ||
            inst.GetOpcode() == IR::Opcode::A64ReadMemory32) {
            vec_reads += inst.GetArg(2).GetAccType() == IR::AccType::VEC;
        }
        if (inst.GetOpcode() == IR::Opcode::A64WriteMemory8 ||
            inst.GetOpcode() == IR::Opcode::A64WriteMemory64 ||
            inst.GetOpcode() == IR::Opcode::A64WriteMemory32) {
            vec_writes += inst.GetArg(3).GetAccType() == IR::AccType::VEC;
        }
    }
    REQUIRE(vec_reads == 3);
    REQUIRE(vec_writes == 3);
    auto rejected = MakeLoop(env, config, {
        0xfd400020, 0xfd000040, 0xbd400083, 0xbd0000a3,
        0xf9400107, 0xf9000127, 0x3940016a, 0x3900018a,
        0x3d4001d0, 0x3d0001f0, 0xb5fffecd,
    });
    auto vec_read = std::find_if(rejected.instructions.begin(), rejected.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::A64ReadMemory64 &&
               inst.GetArg(2).GetAccType() == IR::AccType::VEC;
    });
    REQUIRE(vec_read != rejected.instructions.end());
    vec_read->SetArg(2, IR::Value{IR::AccType::VECSTREAM});
    REQUIRE_FALSE(SupportedOperations(rejected));

    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    for (std::uint64_t i = 0; i < 128; ++i) {
        env.modified_memory[0x1000 + i] = static_cast<std::uint8_t>(i * 43 + 17);
    }
    constexpr std::array addresses{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x1000},
        std::uint64_t{0x1003}, std::uint64_t{0x1078},
        std::numeric_limits<std::uint64_t>::max() - 3,
    };
    std::mt19937_64 random{0xa4b119};
    for (int trial = 0; trial < 240; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        state.reg[1] = addresses[trial % addresses.size()];
        state.reg[2] = addresses[(trial / 2) % addresses.size()];
        state.reg[4] = addresses[(trial / 3) % addresses.size()];
        state.reg[5] = addresses[(trial / 4) % addresses.size()];
        state.reg[8] = addresses[(trial / 5) % addresses.size()];
        state.reg[9] = addresses[(trial / 6) % addresses.size()];
        state.reg[11] = addresses[(trial / 7) % addresses.size()];
        state.reg[12] = addresses[(trial / 8) % addresses.size()];
        state.reg[14] = addresses[(trial / 9) % addresses.size()];
        state.reg[15] = addresses[(trial / 10) % addresses.size()];
        state.reg[13] = trial % 2;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        state.fpsr = random() & 0x0800001f;
        state.memory_context = &env;
        state.read_memory = ProbeMemoryRead;
        state.write_memory = ProbeMemoryWrite;
        env.code_mem_modified_by_guest = false;
        const auto initial = state;
        const auto initial_memory = env.modified_memory;
        probe.entry(&state);
        const auto probe_events = env.events;
        const auto probe_memory = env.modified_memory;
        const auto probe_code_modified = env.code_mem_modified_by_guest;
        env.events.clear();
        env.reads.clear();
        env.writes.clear();
        env.modified_memory = initial_memory;
        env.code_mem_modified_by_guest = false;
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(0);
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(env.events == probe_events);
        REQUIRE(env.modified_memory == probe_memory);
        REQUIRE(env.code_mem_modified_by_guest == probe_code_modified);
        env.events.clear();
        env.reads.clear();
        env.writes.clear();
    }
}

TEST_CASE("A64: LLVM mapped scalar memory differential", "[a64][llvm-probe]") {
    constexpr std::array addresses{
        std::uint64_t{0x1000}, std::uint64_t{0x1003}, std::uint64_t{0x1ff8},
        std::uint64_t{0x1fff}, std::uint64_t{0x2000}, std::uint64_t{0},
        std::numeric_limits<std::uint64_t>::max() - 3,
    };
    const std::array programs{
        std::vector<std::uint32_t>{
            0xfd400020, 0xfd000040, 0xbd400083, 0xbd0000a3,
            0xf9400107, 0xf9000127, 0x3940016a, 0x3900018a,
            0x3d4001d0, 0x3d0001f0, 0xb5fffecd,
        },
        std::vector<std::uint32_t>{
            0x79400020, 0x79000040, 0x7d400083, 0x7d0000a3,
            0x4e1e1e30, 0x0e1e3e12, 0x4e0e1e93, 0x0e0e3e75,
            0x4e121ef6, 0x0e123ed8, 0xb5fffecd,
        },
        std::vector<std::uint32_t>{
            0x3dc00020, 0x3d800040, 0x0e617883, 0x3d800443,
            0xb5ffff89,
        },
    };
    std::mt19937_64 random{0xa4b120};
    for (std::size_t program = 0; program < programs.size(); ++program) {
        MappedProbeEnv env;
        A64::UserConfig config{};
        const auto block = MakeLoop(env, config, programs[program]);
        REQUIRE(SupportedOperations(block));
        REQUIRE(block.CycleCount() == programs[program].size());
        LLVMIntegerLoop probe{block, nullptr, true};
        A64::Jit baseline{config};
        for (int trial = 0; trial < 210; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
            state.vector[4][0] = (std::uint64_t{std::bit_cast<std::uint32_t>(1.5f)} << 32) |
                                 std::bit_cast<std::uint32_t>(0.5f);
            for (auto& byte : env.mapped) byte = static_cast<std::uint8_t>(random());
            state.reg[1] = addresses[trial % addresses.size()];
            state.reg[2] = addresses[(trial / 2) % addresses.size()];
            state.reg[4] = addresses[(trial / 3) % addresses.size()];
            state.reg[5] = addresses[(trial / 4) % addresses.size()];
            state.reg[8] = addresses[(trial / 5) % addresses.size()];
            state.reg[9] = addresses[(trial / 6) % addresses.size()];
            state.reg[11] = addresses[(trial / 7) % addresses.size()];
            state.reg[12] = addresses[(trial / 8) % addresses.size()];
            state.reg[14] = addresses[(trial / 9) % addresses.size()];
            state.reg[15] = addresses[(trial / 10) % addresses.size()];
            if (trial == 3 || trial == 7) {
                const auto address = trial == 3 ? MappedProbeEnv::start + 8 : MappedProbeEnv::start + env.mapped.size();
                for (auto index : {1, 2, 4, 5, 8, 9, 11, 12, 14, 15}) state.reg[index] = address;
            }
            state.reg[13] = trial % 2;
            state.ticks = block.CycleCount();
            state.nzcv = random() & 0xf0000000;
            state.fpsr = random() & 0x0800001f;
            state.memory_context = &env;
            state.read_memory = ProbeMemoryRead;
            state.write_memory = ProbeMemoryWrite;
            state.read_memory128 = ProbeMemoryRead128;
            state.write_memory128 = ProbeMemoryWrite128;
            state.mapped_base = trial % 4 == 0 ? nullptr : env.mapped.data();
            state.mapped_start = MappedProbeEnv::start;
            state.mapped_size = trial % 4 == 1 ? 1 : env.mapped.size();
            const auto initial = state;
            const auto initial_mapped = env.mapped;
            const auto initial_memory = env.modified_memory;
            env.code_mem_modified_by_guest = false;
            probe.entry(&state);
            const auto probe_events = env.events;
            const auto probe_reads = env.reads;
            const auto probe_writes = env.writes;
            const auto probe_mapped = env.mapped;
            const auto probe_memory = env.modified_memory;
            const auto probe_code_modified = env.code_mem_modified_by_guest;
            const auto probe_mapped_reads = env.mapped_reads;
            const auto probe_mapped_writes = env.mapped_writes;
            env.events.clear();
            env.reads.clear();
            env.writes.clear();
            env.mapped = initial_mapped;
            env.modified_memory = initial_memory;
            env.code_mem_modified_by_guest = false;
            env.mapped_reads = 0;
            env.mapped_writes = 0;
            for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
            for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
            baseline.SetPC(0);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            baseline.SetFpcr(0);
            baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("program=" << program << " trial=" << trial);
            for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                INFO("register=" << reg);
                REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
            }
            for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
                INFO("vector=" << vec);
                REQUIRE(state.vector[vec] == baseline.GetVector(vec));
            }
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
            REQUIRE(state.fpsr == baseline.GetFpsr());
            REQUIRE(env.events == probe_events);
            REQUIRE(env.reads == probe_reads);
            REQUIRE(env.writes == probe_writes);
            REQUIRE(env.mapped == probe_mapped);
            REQUIRE(env.modified_memory == probe_memory);
            REQUIRE(env.code_mem_modified_by_guest == probe_code_modified);
            REQUIRE(env.mapped_reads >= probe_mapped_reads);
            REQUIRE(env.mapped_writes >= probe_mapped_writes);
            if (trial == 3 && program != 2) {
                REQUIRE(env.mapped_reads > probe_mapped_reads);
                REQUIRE(env.mapped_writes > probe_mapped_writes);
            }
            if (trial % 4 == 0 || trial == 7 || program == 2) {
                REQUIRE(env.mapped_reads == probe_mapped_reads);
                REQUIRE(env.mapped_writes == probe_mapped_writes);
            }
            env.events.clear();
            env.reads.clear();
            env.writes.clear();
            env.mapped_reads = 0;
            env.mapped_writes = 0;
        }
    }
}

TEST_CASE("A64: LLVM 32-bit NZCV differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x11001021, // add w1, w1, #4
        0x2a0103e0, // mov w0, w1
        0x6b01005f, // cmp w2, w1
        0x54000041, // b.ne +8
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(block.CycleCount() == 4);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    std::mt19937_64 random{0x3241};
    constexpr std::array boundaries{
        std::uint32_t{0}, std::uint32_t{1}, std::uint32_t{0x7fffffff},
        std::uint32_t{0x80000000}, std::uint32_t{0xffffffff},
    };
    for (int i = 0; i < 300; ++i) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        state.reg[1] = i < 25 ? boundaries[i / 5] : random();
        state.reg[2] = i < 25 ? static_cast<std::uint32_t>(boundaries[i % 5] + 4) :
                       i % 2 == 0 ? static_cast<std::uint32_t>(state.reg[1] + 4) : random();
        state.nzcv = random() & 0xf0000000;
        state.ticks = 1 + i % 4;
        const auto initial = state;
        probe.entry(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
            baseline.SetRegister(reg, initial.reg[reg]);
        }
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("case=" << i << " budget=" << initial.ticks);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
    }
}

TEST_CASE("A64: LLVM condition flags differential", "[a64][llvm-probe]") {
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3},
        std::uint64_t{0x7fffffffffffffff}, std::uint64_t{0x8000000000000000},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xc0ad17};
    for (unsigned condition = 0; condition < 16; ++condition) {
        A64TestEnv env;
        A64::UserConfig config{};
        auto block = MakeLoop(env, config, {0xeb01001f, 0x54000040 | condition}); // cmp x0, x1; b.cond +8
        REQUIRE(SupportedOperations(block));
        REQUIRE(std::holds_alternative<IR::Term::If>(block.terminal));
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        std::size_t taken = 0;
        std::size_t not_taken = 0;
        for (int i = 0; i < 80; ++i) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            state.reg[0] = i < 36 ? boundaries[i / 6] : random();
            state.reg[1] = i < 36 ? boundaries[i % 6] : random();
            state.nzcv = random() & 0xf0000000;
            state.ticks = block.CycleCount();
            const auto initial = state;
            probe.entry(&state);
            for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
                baseline.SetRegister(reg, initial.reg[reg]);
            }
            baseline.SetPC(0);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("condition=" << condition << " case=" << i);
            for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                INFO("register=" << reg);
                REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
            }
            REQUIRE(state.pc == baseline.GetPC());
            if (state.pc == 12) ++taken;
            else if (state.pc == 8) ++not_taken;
            else FAIL("Unexpected conditional branch target");
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
        }
        if (condition < 14) {
            REQUIRE(taken > 0);
            REQUIRE(not_taken > 0);
        } else {
            REQUIRE(taken == 80);
            REQUIRE(not_taken == 0);
        }
    }
}

TEST_CASE("A64: LLVM chained conditional NZCV differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0xfa420025, // ccmp x1, x2, #5, eq
        0xba47186a, // ccmn x3, #7, #10, ne
        0x7a454083, // ccmp w4, w5, #3, mi
        0x3a47a0cc, // ccmn w6, w7, #12, ge
        0x1a9f17e8, // cset w8, eq
        0xb5ffff69, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 6);
    std::set<IR::Opcode> operations;
    for (const auto& inst : block.instructions) operations.insert(inst.GetOpcode());
    REQUIRE(operations.contains(IR::Opcode::NZCVFromPackedFlags));
    REQUIRE(operations.contains(IR::Opcode::ConditionalSelectNZCV));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{7},
        std::uint64_t{0x7fffffff}, std::uint64_t{0x80000000},
        std::uint64_t{0x7fffffffffffffffULL}, std::uint64_t{0x8000000000000000ULL},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xcc0a0a};
    for (int trial = 0; trial < 512; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 256) {
            state.reg[1] = boundaries[trial % boundaries.size()];
            state.reg[2] = boundaries[(trial / 8) % boundaries.size()];
            state.reg[3] = boundaries[(trial / 16) % boundaries.size()];
            state.reg[4] = boundaries[(trial / 32) % boundaries.size()];
            state.reg[5] = boundaries[(trial / 4) % boundaries.size()];
            state.reg[6] = boundaries[(trial / 2) % boundaries.size()];
            state.reg[7] = boundaries[(trial / 64) % boundaries.size()];
        }
        state.reg[9] = trial % 2;
        state.nzcv = static_cast<std::uint64_t>(trial % 16) << 28;
        state.ticks = block.CycleCount() * (state.reg[9] ? 1 + trial % 3 : 1);
        state.fpcr = trial % 2 ? 0 : 1ULL << 24;
        state.fpsr = trial % 3 == 0 ? 1 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " initial_nzcv=" << initial.nzcv);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM Amberlith integer branch blocks", "[a64][llvm-probe][.amberlith]") {
    const char* path = std::getenv("EDEN_AMBERLITH_NRO");
    if (!path) {
        SKIP("Set EDEN_AMBERLITH_NRO to the locally supplied Amberlith 1.32.0 NRO");
    }
    std::ifstream file{path, std::ios::binary};
    REQUIRE(file.good());
    const std::vector<std::uint8_t> image{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
    REQUIRE(image.size() > 0x28);
    REQUIRE(std::string_view{reinterpret_cast<const char*>(image.data() + 0x10), 4} == "NRO0");
    auto word = [&](std::size_t address) -> std::uint32_t {
        return std::uint32_t{image[address]} | std::uint32_t{image[address + 1]} << 8 |
               std::uint32_t{image[address + 2]} << 16 | std::uint32_t{image[address + 3]} << 24;
    };
    REQUIRE(word(0x20) == 0);
    struct Case {
        std::uint64_t pc;
        std::vector<std::uint32_t> code;
    };
    const std::array cases{
        Case{0x801f1a88, {0x910043de, 0xeb1e027f, 0x54ffff21}},
        Case{0x801f3158, {0x110004c6, 0x910040a5, 0x6b06023f, 0x54fff721}},
        Case{0x801f93c0, {0x7100103f, 0x54000508}},
        Case{0x801f8708, {0x11000739, 0x91004318, 0x6b19005f, 0x54ffef28}},
        Case{0x801f0f88, {0xf1000d5f, 0x540000a0}},
        Case{0x801f7550, {0xeb1902bf, 0x5400006b}},
        Case{0x801f1e80, {0x11000673, 0x91004129, 0x6b16027f, 0x54fffb61}},
    };
    std::mt19937_64 random{0xa4b112};
    for (const auto& candidate : cases) {
        const auto offset = static_cast<std::size_t>(candidate.pc - 0x80171000);
        REQUIRE(offset + candidate.code.size() * 4 <= word(0x24));
        REQUIRE(offset + candidate.code.size() * 4 <= image.size());
        A64TestEnv env;
        env.code_mem_start_address = candidate.pc;
        for (std::size_t i = 0; i < candidate.code.size(); ++i) env.code_mem.push_back(word(offset + i * 4));
        REQUIRE(env.code_mem == candidate.code);
        A64::UserConfig config{};
        config.callbacks = &env;
        const A64::LocationDescriptor location{candidate.pc, {}};
        IR::Block block{location};
        A64::Translate(block, location, config);
        Optimization::Optimize(block, config, {});
        REQUIRE(block.CycleCount() == candidate.code.size());
        REQUIRE(SupportedOperations(block));
        const auto* branch = std::get_if<IR::Term::If>(&block.terminal);
        REQUIRE(branch);
        const auto* taken = std::get_if<IR::Term::LinkBlock>(&branch->then_);
        const auto* not_taken = std::get_if<IR::Term::LinkBlock>(&branch->else_);
        REQUIRE(taken);
        REQUIRE(not_taken);
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (int i = 0; i < 120; ++i) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            const bool take = i % 2 == 0;
            switch (candidate.pc) {
            case 0x801f1a88: state.reg[19] = state.reg[30] + 16 + take; break;
            case 0x801f3158: state.reg[17] = static_cast<std::uint32_t>(state.reg[6] + 1 + take); break;
            case 0x801f93c0: state.reg[1] = take ? 5 : 4; break;
            case 0x801f8708: state.reg[2] = static_cast<std::uint32_t>(state.reg[25] + 1 + take); break;
            case 0x801f0f88: state.reg[10] = take ? 3 : 4; break;
            case 0x801f7550: state.reg[21] = take ? 0x8000000000000000 : 0x7fffffffffffffff;
                                 state.reg[25] = 0; break;
            case 0x801f1e80: state.reg[22] = static_cast<std::uint32_t>(state.reg[19] + 1 + take); break;
            }
            state.pc = candidate.pc;
            state.nzcv = random() & 0xf0000000;
            state.ticks = block.CycleCount();
            const auto initial = state;
            probe.entry(&state);
            for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
                baseline.SetRegister(reg, initial.reg[reg]);
            }
            baseline.SetPC(candidate.pc);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("pc=" << candidate.pc << " case=" << i);
            for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                INFO("register=" << reg);
                REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
            }
            const auto expected = A64::LocationDescriptor{take ? taken->next : not_taken->next}.PC();
            REQUIRE(state.pc == expected);
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
        }
    }
}

TEST_CASE("A64: LLVM Amberlith hot block differential", "[a64][llvm-probe][.amberlith]") {
    const char* path = std::getenv("EDEN_AMBERLITH_NRO");
    if (!path) {
        SKIP("Set EDEN_AMBERLITH_NRO to the locally supplied Amberlith 1.32.0 NRO");
    }
    std::ifstream file{path, std::ios::binary};
    REQUIRE(file.good());
    const std::vector<std::uint8_t> image{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
    constexpr std::uint64_t load_base = 0x80171000;
    constexpr std::uint64_t guest_pc = 0x801f3148;
    const auto offset = static_cast<std::size_t>(guest_pc - load_base);
    REQUIRE(image.size() >= offset + 16);
    REQUIRE(std::string_view{reinterpret_cast<const char*>(image.data() + 0x10), 4} == "NRO0");
    auto word = [&](std::size_t address) -> std::uint32_t {
        return std::uint32_t{image[address]} | std::uint32_t{image[address + 1]} << 8 |
               std::uint32_t{image[address + 2]} << 16 | std::uint32_t{image[address + 3]} << 24;
    };
    REQUIRE(word(0x20) == 0); // This recorded image maps text from file offset zero.
    REQUIRE(offset + 16 <= word(0x24));

    A64TestEnv env;
    A64::UserConfig config{};
    config.callbacks = &env;
    env.code_mem_start_address = guest_pc;
    for (std::size_t i = 0; i < 4; ++i) {
        env.code_mem.push_back(word(offset + i * 4));
    }
    const std::vector<std::uint32_t> expected_code{0x91001021, 0x91004000, 0xeb01005f, 0x54fffb21};
    REQUIRE(env.code_mem == expected_code);
    const A64::LocationDescriptor location{guest_pc, {}};
    IR::Block block{location};
    A64::Translate(block, location, config);
    Optimization::Optimize(block, config, {});
    REQUIRE(block.CycleCount() == 4);
    REQUIRE(SupportedOperations(block));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    std::mt19937_64 random{0xa4b111};
    std::size_t taken = 0;
    std::size_t not_taken = 0;
    for (int i = 0; i < 400; ++i) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        state.reg[1] = i % 2 == 0 ? state.reg[2] - 4 : state.reg[2] + 1;
        state.nzcv = random() & 0xf0000000;
        state.pc = guest_pc;
        state.ticks = 1 + i % 4;
        const auto initial = state;
        probe.entry(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
            baseline.SetRegister(reg, initial.reg[reg]);
        }
        baseline.SetPC(guest_pc);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("case=" << i << " budget=" << initial.ticks);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        if (state.pc == guest_pc + 16) {
            ++not_taken;
        } else {
            REQUIRE(state.pc == guest_pc - 0x90);
            ++taken;
        }
    }
    REQUIRE(taken > 0);
    REQUIRE(not_taken > 0);
}

TEST_CASE("A64: LLVM mapped memory loop benchmark", "[a64][llvm-probe][.benchmark]") {
    MappedProbeEnv env;
    env.record_memory = false;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0xf9400020, // ldr x0, [x1]
        0x91000400, // add x0, x0, #1
        0xf9000020, // str x0, [x1]
        0xb5ffffa2, // cbnz x2, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(block.CycleCount() == 4);
    LLVMIntegerLoop mapped{block, nullptr, true};
    LLVMIntegerLoop callback{block};
    std::cout << "LLVM mapped/callback preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(mapped.preparation_time).count() << "/"
              << std::chrono::duration<double, std::milli>(callback.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 100'000;
    auto run_native = [&](LLVMIntegerLoop& probe) {
        env.mapped.fill(0);
        env.mapped_reads = 0;
        env.mapped_writes = 0;
        ProbeState state{};
        state.reg[1] = MappedProbeEnv::start + 8;
        state.reg[2] = 1;
        state.ticks = iterations * block.CycleCount();
        state.memory_context = &env;
        state.read_memory = ProbeMemoryRead;
        state.write_memory = ProbeMemoryWrite;
        state.mapped_base = env.mapped.data();
        state.mapped_start = MappedProbeEnv::start;
        state.mapped_size = env.mapped.size();
        probe.entry(&state);
        const auto reads = env.mapped_reads;
        const auto writes = env.mapped_writes;
        return std::array{state.reg[0], state.pc, state.ticks,
                          env.MemoryRead(MappedProbeEnv::start + 8, 8), reads, writes};
    };
    A64::Jit baseline{config};
    std::array<void*, 16> pages{};
    pages[MappedProbeEnv::start >> 12] = env.mapped.data();
    auto table_config = config;
    table_config.page_table = pages.data();
    table_config.page_table_address_space_bits = 16;
    table_config.absolute_offset_page_table = false;
    table_config.detect_misaligned_access_via_page_table = 16 | 32 | 64 | 128;
    table_config.only_detect_misalignment_via_page_table_on_page_boundary = true;
    A64::Jit table_baseline{table_config};
    auto run_baseline = [&](A64::Jit& jit) {
        env.mapped.fill(0);
        env.mapped_reads = 0;
        env.mapped_writes = 0;
        jit.SetRegister(1, MappedProbeEnv::start + 8);
        jit.SetRegister(2, 1);
        jit.SetPC(0);
        env.ticks_left = iterations * block.CycleCount();
        jit.Run();
        const auto reads = env.mapped_reads;
        const auto writes = env.mapped_writes;
        return std::array{jit.GetRegister(0), jit.GetPC(), env.ticks_left,
                          env.MemoryRead(MappedProbeEnv::start + 8, 8), reads, writes};
    };
    const std::array expected_direct{iterations, std::uint64_t{0}, std::uint64_t{0}, iterations,
                                     std::uint64_t{0}, std::uint64_t{0}};
    const std::array expected_callback{iterations, std::uint64_t{0}, std::uint64_t{0}, iterations,
                                       iterations, iterations};
    REQUIRE(run_native(mapped) == expected_direct);
    REQUIRE(run_native(callback) == expected_callback);
    REQUIRE(run_baseline(baseline) == expected_callback);
    REQUIRE(run_baseline(table_baseline) == expected_direct);
    BENCHMARK("LLVM mapped memory precompiled x64") {
        return run_native(mapped)[0];
    };
    BENCHMARK("LLVM callback memory precompiled x64") {
        return run_native(callback)[0];
    };
    BENCHMARK("Dynarmic fresh JIT plus first Run mapped callbacks") {
        A64::Jit fresh{config};
        return run_baseline(fresh)[0];
    };
    BENCHMARK("Dynarmic warmed x64 mapped callbacks") {
        return run_baseline(baseline)[0];
    };
    BENCHMARK("Dynarmic fresh JIT plus first Run page table") {
        A64::Jit fresh{table_config};
        return run_baseline(fresh)[0];
    };
    BENCHMARK("Dynarmic warmed x64 page table") {
        return run_baseline(table_baseline)[0];
    };
}

TEST_CASE("A64: LLVM integer loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {0x91000400, 0xb5ffffe1});
    LLVMIntegerLoop probe{block};
    std::cout << "LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count()
              << " ms\n";
    A64::Jit baseline{config};
    auto run_baseline = [&] {
        baseline.SetRegister(0, 0);
        baseline.SetRegister(1, 1);
        baseline.SetPC(0);
        env.ticks_left = 2'000'000;
        baseline.Run();
        return baseline.GetRegister(0);
    };
    REQUIRE(run_baseline() == 1'000'000);

    BENCHMARK("LLVM O2 trace") {
        ProbeState state{};
        state.reg[1] = 1;
        state.ticks = 2'000'000;
        probe.entry(&state);
        return state.reg[0];
    };
    BENCHMARK("Dynarmic fresh JIT plus first Run") {
        A64::Jit fresh{config};
        fresh.SetRegister(0, 0);
        fresh.SetRegister(1, 1);
        fresh.SetPC(0);
        env.ticks_left = 2'000'000;
        fresh.Run();
        return fresh.GetRegister(0);
    };
    BENCHMARK("Dynarmic warmed linked x64") {
        return run_baseline();
    };
}

TEST_CASE("A64: LLVM FP64 linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e612800, // fadd d0, d0, d1
        0xd1000442, // sub x2, x2, #1
        0xb5ffffc2, // cbnz x2, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP64 LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count()
              << " ms\n";
    constexpr std::uint64_t iterations = 1'000'000;
    constexpr auto increment = std::bit_cast<std::uint64_t>(1.5);
    constexpr auto expected = std::bit_cast<std::uint64_t>(1'500'000.0);
    A64::Jit baseline{config};
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(0, {0, 0});
        jit.SetVector(1, {increment, 0});
        jit.SetRegister(2, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * block.CycleCount();
        jit.Run();
        return jit.GetVector(0)[0];
    };
    REQUIRE(run_baseline(baseline) == expected);
    ProbeState checked{};
    checked.vector[1][0] = increment;
    checked.reg[2] = iterations;
    checked.ticks = iterations * block.CycleCount();
    probe.Run(&checked);
    REQUIRE(checked.vector[0][0] == expected);
    REQUIRE(checked.reg[2] == 0);
    REQUIRE(checked.ticks == 0);
    REQUIRE(checked.pc == block.CycleCount() * 4);

    BENCHMARK("LLVM O2 strict FP64 trace") {
        ProbeState state{};
        state.vector[1][0] = increment;
        state.reg[2] = iterations;
        state.ticks = iterations * block.CycleCount();
        probe.Run(&state);
        return state.vector[0][0];
    };
    BENCHMARK("Dynarmic fresh FP64 JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh);
    };
    BENCHMARK("Dynarmic warmed linked FP64 x64") {
        return run_baseline(baseline);
    };
}

TEST_CASE("A64: LLVM FP64 fused linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1f410800, // fmadd d0, d0, d1, d2
        0xd1000463, // sub x3, x3, #1
        0xb5ffffc3, // cbnz x3, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP64 fused LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count()
              << " ms\n";
    constexpr std::uint64_t iterations = 1'000'000;
    constexpr auto multiplicand = std::bit_cast<std::uint64_t>(1.0);
    constexpr auto addend = std::bit_cast<std::uint64_t>(1.5);
    constexpr auto expected = std::bit_cast<std::uint64_t>(1'500'000.0);
    A64::Jit baseline{config};
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(0, {0, 0});
        jit.SetVector(1, {multiplicand, 0});
        jit.SetVector(2, {addend, 0});
        jit.SetRegister(3, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * block.CycleCount();
        jit.Run();
        return jit.GetVector(0)[0];
    };
    REQUIRE(run_baseline(baseline) == expected);
    ProbeState checked{};
    checked.vector[1][0] = multiplicand;
    checked.vector[2][0] = addend;
    checked.reg[3] = iterations;
    checked.ticks = iterations * block.CycleCount();
    probe.Run(&checked);
    REQUIRE(checked.vector[0][0] == expected);
    REQUIRE(checked.reg[3] == 0);
    REQUIRE(checked.ticks == 0);
    REQUIRE(checked.pc == block.CycleCount() * 4);
    REQUIRE(checked.fpsr == baseline.GetFpsr());

    BENCHMARK("LLVM O2 strict FP64 fused trace") {
        ProbeState state{};
        state.vector[1][0] = multiplicand;
        state.vector[2][0] = addend;
        state.reg[3] = iterations;
        state.ticks = iterations * block.CycleCount();
        probe.Run(&state);
        return state.vector[0][0];
    };
    BENCHMARK("Dynarmic fresh fused JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh);
    };
    BENCHMARK("Dynarmic warmed linked fused x64") {
        return run_baseline(baseline);
    };
}

TEST_CASE("A64: LLVM FP64 divide linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e611800, // fdiv d0, d0, d1
        0xd1000442, // sub x2, x2, #1
        0xb5ffffc2, // cbnz x2, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP64 divide LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count()
              << " ms\n";
    constexpr std::uint64_t iterations = 1'000'000;
    constexpr auto numerator = std::bit_cast<std::uint64_t>(1.5);
    constexpr auto denominator = std::bit_cast<std::uint64_t>(1.0);
    A64::Jit baseline{config};
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(0, {numerator, 0});
        jit.SetVector(1, {denominator, 0});
        jit.SetRegister(2, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * block.CycleCount();
        jit.Run();
        return jit.GetVector(0)[0];
    };
    REQUIRE(run_baseline(baseline) == numerator);
    ProbeState checked{};
    checked.vector[0][0] = numerator;
    checked.vector[1][0] = denominator;
    checked.reg[2] = iterations;
    checked.ticks = iterations * block.CycleCount();
    probe.Run(&checked);
    REQUIRE(checked.vector[0][0] == numerator);
    REQUIRE(checked.reg[2] == 0);
    REQUIRE(checked.ticks == 0);
    REQUIRE(checked.pc == block.CycleCount() * 4);
    REQUIRE(checked.fpsr == baseline.GetFpsr());

    BENCHMARK("LLVM O2 strict FP64 divide trace") {
        ProbeState state{};
        state.vector[0][0] = numerator;
        state.vector[1][0] = denominator;
        state.reg[2] = iterations;
        state.ticks = iterations * block.CycleCount();
        probe.Run(&state);
        return state.vector[0][0];
    };
    BENCHMARK("Dynarmic fresh divide JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh);
    };
    BENCHMARK("Dynarmic warmed linked divide x64") {
        return run_baseline(baseline);
    };
}

TEST_CASE("A64: LLVM Amberlith optimized IR census", "[a64][llvm-probe][.amberlith]") {
    const char* nro_path = std::getenv("EDEN_AMBERLITH_NRO");
    const char* manifest_path = std::getenv("EDEN_AMBERLITH_IR_CANDIDATES");
    if (!nro_path || !manifest_path) {
        SKIP("Set EDEN_AMBERLITH_NRO and EDEN_AMBERLITH_IR_CANDIDATES to matching local inputs");
    }
    std::ifstream image_file{nro_path, std::ios::binary};
    std::ifstream manifest_file{manifest_path, std::ios::binary};
    REQUIRE(image_file.good());
    REQUIRE(manifest_file.good());
    const std::string manifest_bytes{std::istreambuf_iterator<char>{manifest_file},
                                     std::istreambuf_iterator<char>{}};
    const auto checksum = ManifestChecksum(manifest_bytes);
    const std::size_t expected_count = checksum == 0x121d239c1e9eede1ULL ? 1000 :
                                       checksum == 0xc089ddb91819928bULL ? 10000 : 0;
    REQUIRE(expected_count != 0);
    std::istringstream manifest{manifest_bytes};
    const std::vector<std::uint8_t> image{std::istreambuf_iterator<char>{image_file},
                                          std::istreambuf_iterator<char>{}};
    REQUIRE(image.size() >= 0x28);
    REQUIRE(std::string_view{reinterpret_cast<const char*>(image.data() + 0x10), 4} == "NRO0");
    auto word = [&](std::size_t offset) -> std::uint32_t {
        return std::uint32_t{image[offset]} | std::uint32_t{image[offset + 1]} << 8 |
               std::uint32_t{image[offset + 2]} << 16 | std::uint32_t{image[offset + 3]} << 24;
    };
    const auto text_offset = word(0x20);
    const auto text_size = word(0x24);
    REQUIRE(text_size > 0);
    REQUIRE(std::uint64_t{text_offset} + text_size <= image.size());
    std::string magic;
    std::string base_text;
    std::uint32_t version = 0;
    std::uint64_t full_work = 0;
    std::uint32_t manifest_text_offset = 0;
    std::uint32_t manifest_text_size = 0;
    std::size_t count = 0;
    std::string profile_sha256;
    REQUIRE(static_cast<bool>(manifest >> magic >> version >> base_text >> full_work >>
                              manifest_text_offset >> manifest_text_size >> count >> profile_sha256));
    REQUIRE(magic == "EDEN_A64_IR_CANDIDATES");
    REQUIRE(version == 3);
    REQUIRE(profile_sha256 == "2f5f954589ec01fa7ab9efaaf96b1b5235bee283703672d0a35a959a49a54ef5");
    REQUIRE(full_work == 418216379757ULL); // Recorded profile, not a user-supplied denominator.
    REQUIRE(manifest_text_offset == text_offset);
    REQUIRE(manifest_text_size == text_size);
    REQUIRE(count == expected_count);
    const auto load_base = std::stoull(base_text, nullptr, 0);
    REQUIRE(load_base == 0x80171000);
    struct Candidate {
        std::uint64_t pc;
        std::uint32_t cycles;
        std::uint64_t weight;
        A64::HotBlockCandidate identity;
    };
    std::vector<Candidate> candidates;
    std::set<std::uint64_t> seen_pcs;
    std::uint64_t previous_weight = std::numeric_limits<std::uint64_t>::max();
    for (std::size_t i = 0; i < count; ++i) {
        std::string pc_text;
        std::string descriptor;
        std::uint32_t cycles = 0;
        std::uint64_t executions = 0;
        REQUIRE(static_cast<bool>(manifest >> pc_text >> descriptor >> cycles >> executions));
        REQUIRE(descriptor == pc_text); // Only default A64 descriptors match this probe state.
        const auto pc = std::stoull(pc_text, nullptr, 0);
        REQUIRE(TextSpanFits(pc, load_base, text_offset, text_size, cycles));
        const auto relative = pc - load_base;
        REQUIRE(executions <= std::numeric_limits<std::uint64_t>::max() / cycles);
        const auto weight = executions * cycles;
        REQUIRE(weight <= previous_weight);
        REQUIRE(seen_pcs.insert(pc).second);
        previous_weight = weight;
        const auto offset = static_cast<std::size_t>(relative);
        std::vector<std::uint32_t> expected_words;
        for (std::uint32_t j = 0; j < cycles; ++j) {
            std::string expected_text;
            REQUIRE(static_cast<bool>(manifest >> expected_text));
            const auto expected = std::stoull(expected_text, nullptr, 0);
            REQUIRE(expected == word(offset + j * 4));
            expected_words.push_back(static_cast<std::uint32_t>(expected));
        }
        auto identity = A64::HotBlockCandidate::FromProfile(pc, std::stoull(descriptor, nullptr, 0),
                                                            load_base, text_offset, text_size,
                                                            std::move(expected_words));
        REQUIRE(identity);
        candidates.push_back({pc, cycles, weight, std::move(*identity)});
    }
    std::string trailing;
    REQUIRE_FALSE(static_cast<bool>(manifest >> trailing));
    REQUIRE(full_work > 0);

    if (const char* focused = std::getenv("EDEN_AMBERLITH_VIRTUAL_CNTPCT_TWO_BLOCKS");
        focused && std::string_view{focused} == "1") {
        REQUIRE(expected_count == 10000);
        const char* opt_in = std::getenv("EDEN_A64_HOT_TIER_VIRTUAL_CNTPCT");
        REQUIRE(opt_in != nullptr);
        REQUIRE(std::string_view{opt_in} == "1");
        struct ClockEnv : RecordingA64TestEnv {
            std::vector<std::uint64_t> counter_ticks;
            std::vector<std::uint64_t> charged_ticks;
            std::uint64_t GetCNTPCT() override {
                counter_ticks.push_back(ticks_left);
                return A64TestEnv::GetCNTPCT();
            }
            void AddTicks(std::uint64_t ticks) override {
                charged_ticks.push_back(ticks);
                A64TestEnv::AddTicks(ticks);
            }
        } native_env, baseline_env;
        for (auto* env : {&native_env, &baseline_env}) {
            env->code_mem_start_address = load_base;
            env->code_mem.reserve(image.size() / 4);
            for (std::size_t offset = 0; offset + 4 <= image.size(); offset += 4) {
                env->code_mem.push_back(word(offset));
            }
        }
        std::uint64_t tpidrro = 0x1234fedcba987650ULL;
        A64::UserConfig config{};
        config.callbacks = &native_env;
        config.tpidrro_el0 = &tpidrro;
        config.check_halt_on_memory_access = true;
        const std::array ranks{7382U, 8864U};
        const std::array pcs{0x8021c9a8ULL, 0x8021c994ULL};
        std::vector<A64::HotBlockCandidate> identities;
        for (std::size_t i = 0; i < ranks.size(); ++i) {
            REQUIRE(candidates[ranks[i]].pc == pcs[i]);
            REQUIRE(candidates[ranks[i]].cycles > 1);
            identities.push_back(candidates[ranks[i]].identity);
        }
        const auto batch = A64::HotTier::Prepare(identities, load_base, config);
        REQUIRE(batch.rejected == 0);
        REQUIRE(batch.blocks->blocks.size() == ranks.size());
        auto counted = std::make_shared<A64::PrecompiledBlockSet>(*batch.blocks);
        std::array<CountedPreparedBlock, 2> counters{};
        for (std::size_t i = 0; i < counters.size(); ++i) {
            counters[i] = {counted->blocks[i].execute, counted->blocks[i].context, 0};
            counted->blocks[i].execute = ExecuteCountedPreparedBlock;
            counted->blocks[i].context = &counters[i];
        }
        config.precompiled_blocks = counted;
        A64::Jit native{config};
        config.callbacks = &baseline_env;
        config.precompiled_blocks.reset();
        config.optimizations &= ~(OptimizationFlag::BlockLinking | OptimizationFlag::FastDispatch |
                                  OptimizationFlag::ReturnStackBuffer);
        A64::Jit baseline{config};
        std::mt19937_64 random{0xc017c7};
        for (std::size_t i = 0; i < ranks.size(); ++i) {
            const auto& candidate = candidates[ranks[i]];
            for (std::size_t trial = 0; trial < 12; ++trial) {
                native.Reset();
                baseline.Reset();
                std::array<std::uint64_t, 31> regs;
                std::array<A64::Vector, 32> vectors;
                for (auto& reg : regs) reg = random();
                for (auto& vector : vectors) vector = {random(), random()};
                const auto sp = random() & ~15ULL;
                const auto nzcv = static_cast<std::uint32_t>(random()) & 0xf0000000U;
                for (auto* jit : {&native, &baseline}) {
                    jit->SetRegisters(regs);
                    jit->SetVectors(vectors);
                    jit->SetSP(sp);
                    jit->SetPC(candidate.pc);
                    jit->SetPstate(nzcv);
                    jit->SetFpcr(0);
                    jit->SetFpsr(0);
                }
                for (auto* env : {&native_env, &baseline_env}) {
                    env->ticks_left = candidate.cycles;
                    env->modified_memory.clear();
                    env->events.clear();
                    env->counter_ticks.clear();
                    env->charged_ticks.clear();
                }
                const auto hits = counters[i].hits;
                const auto native_reason = native.Run();
                const auto baseline_reason = baseline.Run();
                INFO("rank=" << ranks[i] << " trial=" << trial);
                REQUIRE(counters[i].hits == hits + 1);
                REQUIRE(native_reason == baseline_reason);
                REQUIRE(native.GetPC() == baseline.GetPC());
                REQUIRE(native.GetRegisters() == baseline.GetRegisters());
                REQUIRE(native.GetVectors() == baseline.GetVectors());
                REQUIRE(native.GetSP() == baseline.GetSP());
                REQUIRE(native.GetPstate() == baseline.GetPstate());
                REQUIRE(native.GetFpcr() == baseline.GetFpcr());
                REQUIRE(native.GetFpsr() == baseline.GetFpsr());
                REQUIRE(native_env.ticks_left == baseline_env.ticks_left);
                REQUIRE(native_env.counter_ticks == baseline_env.counter_ticks);
                REQUIRE(native_env.counter_ticks.size() == 1);
                REQUIRE(native_env.counter_ticks.front() == candidate.cycles);
                REQUIRE(native_env.charged_ticks == baseline_env.charged_ticks);
                REQUIRE(native_env.modified_memory == baseline_env.modified_memory);
                REQUIRE(native_env.events == baseline_env.events);
            }
        }
        std::cout << "Amberlith virtual CNTPCT focused differential: 2 pinned blocks x 12 states passed\n";
    }

    if (const char* census = std::getenv("EDEN_AMBERLITH_RUNTIME_ACCEPTANCE");
        census && std::string_view{census} == "1") {
        RecordingA64TestEnv runtime_env;
        runtime_env.code_mem_start_address = load_base;
        runtime_env.code_mem.reserve(image.size() / 4);
        for (std::size_t offset = 0; offset + 4 <= image.size(); offset += 4) {
            runtime_env.code_mem.push_back(word(offset));
        }
        A64::UserConfig runtime_config{};
        runtime_config.callbacks = &runtime_env;
        std::uint64_t tpidrro = 0x1234fedcba987650ULL;
        runtime_config.tpidrro_el0 = &tpidrro;
        runtime_config.check_halt_on_memory_access = true;
        const char* wall_env = std::getenv("EDEN_AMBERLITH_WALL_CLOCK_ACCEPTANCE");
        const bool wall_clock_census = wall_env && std::string_view{wall_env} == "1";
        if (wall_clock_census) {
            runtime_config.wall_clock_cntpct = true;
            runtime_config.enable_cycle_counting = false;
        }
        std::vector<A64::HotBlockCandidate> identities;
        identities.reserve(candidates.size());
        for (const auto& candidate : candidates) identities.push_back(candidate.identity);
        const auto batch = A64::HotTier::Prepare(identities, load_base, runtime_config);
        REQUIRE(batch.blocks->blocks.size() + batch.rejected == candidates.size());
        std::unordered_set<std::uint64_t> accepted_offsets;
        for (const auto& block : batch.blocks->blocks) {
            REQUIRE(accepted_offsets.insert(block.candidate.ImageOffset()).second);
        }
        std::uint64_t accepted_entries = 0;
        std::uint64_t accepted_work = 0;
        std::size_t accepted_instances = 0;
        std::set<std::uint32_t> accepted_words;
        for (const auto& candidate : candidates) {
            if (!accepted_offsets.contains(candidate.identity.ImageOffset())) continue;
            accepted_entries += candidate.weight / candidate.cycles;
            accepted_work += candidate.weight;
            accepted_instances += candidate.cycles;
            for (std::size_t i = 0; i < candidate.cycles; ++i) {
                accepted_words.insert(word(candidate.identity.ImageOffset() + i * 4));
            }
        }
        std::cout << (wall_clock_census ? "Amberlith wall-clock runtime-eligible prepared blocks: " :
                                         "Amberlith runtime-eligible prepared blocks: ") << batch.blocks->blocks.size()
                  << " / " << candidates.size() << "; entries=" << accepted_entries
                  << "; work=" << accepted_work << "; static-instances=" << accepted_instances
                  << "; distinct-encodings=" << accepted_words.size() << '\n';
        if (const char* report = std::getenv("EDEN_AMBERLITH_REJECTION_REPORT");
            report && std::string_view{report} == "1") {
            std::map<std::string, std::pair<std::size_t, std::uint64_t>> rejected_reasons;
            for (std::size_t rank = 0; rank < candidates.size(); ++rank) {
                const auto& candidate = candidates[rank];
                if (accepted_offsets.contains(candidate.identity.ImageOffset())) continue;
                std::string reason;
                try {
                    const auto location = candidate.identity.Validate(runtime_env, load_base);
                    if (!location) {
                        reason = "identity";
                    } else {
                        IR::Block block{*location};
                        A64::Translate(block, *location, runtime_config);
                        if (block.CycleCount() != candidate.cycles) {
                            reason = "span";
                        } else {
                            Optimization::Optimize(block, runtime_config, {});
                            for (const auto& inst : block.instructions) {
                                if (!SupportedOperation(inst)) {
                                    reason = "IR/";
                                    reason += IR::GetNameOf(inst.GetOpcode());
                                    break;
                                }
                            }
                            if (reason.empty() && !SupportedTerminal(block)) reason = "terminal";
                            if (reason.empty()) reason = "LLVM compile/other";
                        }
                    }
                } catch (...) {
                    reason = "translate/optimize exception";
                }
                auto& [count, work] = rejected_reasons[reason];
                ++count;
                work += candidate.weight;
                std::cout << "Amberlith rejected rank=" << rank << " pc=0x" << std::hex
                          << candidate.pc << std::dec << " reason=" << reason << '\n';
            }
            for (const auto& [reason, totals] : rejected_reasons) {
                std::cout << "Amberlith rejected summary " << reason << " count=" << totals.first
                          << " work=" << totals.second << '\n';
            }
        }
        if (const char* differential = std::getenv("EDEN_AMBERLITH_RUNTIME_DIFFERENTIAL");
            differential && std::string_view{differential} == "1") {
            REQUIRE_FALSE(wall_clock_census); // This differential's baseline uses virtual-tick config.
            if (expected_count == 1000) REQUIRE(batch.blocks->blocks.size() == candidates.size());
            auto counted = std::make_shared<A64::PrecompiledBlockSet>(*batch.blocks);
            std::vector<CountedPreparedBlock> counters(counted->blocks.size());
            std::unordered_map<std::uint64_t, std::size_t> counter_by_offset;
            for (std::size_t i = 0; i < counted->blocks.size(); ++i) {
                auto& block = counted->blocks[i];
                counters[i] = {block.execute, block.context, 0};
                REQUIRE(counter_by_offset.emplace(block.candidate.ImageOffset(), i).second);
                block.execute = ExecuteCountedPreparedBlock;
                block.context = &counters[i];
            }
            runtime_config.precompiled_blocks = counted;
            A64::Jit native{runtime_config};
            RecordingA64TestEnv baseline_env;
            baseline_env.code_mem_start_address = load_base;
            baseline_env.code_mem = runtime_env.code_mem;
            A64::UserConfig baseline_config{};
            baseline_config.callbacks = &baseline_env;
            baseline_config.tpidrro_el0 = &tpidrro;
            baseline_config.check_halt_on_memory_access = true;
            baseline_config.optimizations &= ~(OptimizationFlag::BlockLinking |
                                               OptimizationFlag::FastDispatch |
                                               OptimizationFlag::ReturnStackBuffer);
            A64::Jit baseline{baseline_config};
            runtime_env.svc_jit = &native;
            baseline_env.svc_jit = &baseline;
            std::mt19937_64 random{0xa4b127};
            constexpr std::size_t trials = 12;
            for (std::size_t rank = 0; rank < candidates.size(); ++rank) {
                const auto& candidate = candidates[rank];
                const auto counter = counter_by_offset.find(candidate.identity.ImageOffset());
                if (counter == counter_by_offset.end()) continue;
                for (std::size_t trial = 0; trial < trials; ++trial) {
                    native.Reset();
                    baseline.Reset();
                    std::array<std::uint64_t, 31> regs;
                    std::array<A64::Vector, 32> vectors;
                    for (auto& reg : regs) reg = random();
                    for (auto& vec : vectors) vec = {random(), random()};
                    const auto pc = load_base + candidate.identity.ImageOffset();
                    const auto sp = random();
                    const auto nzcv = static_cast<std::uint32_t>(random() & 0xf0000000);
                    const auto fpsr = static_cast<std::uint32_t>(random() & 0x0800001f);
                    for (auto* jit : {&native, &baseline}) {
                        jit->SetRegisters(regs);
                        jit->SetVectors(vectors);
                        jit->SetSP(sp);
                        jit->SetPC(pc);
                        jit->SetPstate(nzcv);
                        jit->SetFpcr(0);
                        jit->SetFpsr(fpsr);
                    }
                    for (auto* env : {&runtime_env, &baseline_env}) {
                        env->modified_memory.clear();
                        env->events.clear();
                        env->reads.clear();
                        env->writes.clear();
                        env->code_mem_modified_by_guest = false;
                        env->ticks_left = candidate.cycles;
                    }
                    const auto hits_before = counters[counter->second].hits;
                    const auto native_reason = native.Run();
                    const auto baseline_reason = baseline.Run();
                    INFO("rank=" << rank << " trial=" << trial);
                    REQUIRE(counters[counter->second].hits > hits_before);
                    REQUIRE(native_reason == baseline_reason);
                    REQUIRE(native.GetPC() == baseline.GetPC());
                    REQUIRE(runtime_env.ticks_left == baseline_env.ticks_left);
                    REQUIRE(native.GetRegisters() == baseline.GetRegisters());
                    REQUIRE(native.GetVectors() == baseline.GetVectors());
                    REQUIRE(native.GetSP() == baseline.GetSP());
                    REQUIRE(native.GetPstate() == baseline.GetPstate());
                    REQUIRE(native.GetFpcr() == baseline.GetFpcr());
                    REQUIRE(native.GetFpsr() == baseline.GetFpsr());
                    REQUIRE(runtime_env.modified_memory == baseline_env.modified_memory);
                    REQUIRE(runtime_env.code_mem_modified_by_guest == baseline_env.code_mem_modified_by_guest);
                    REQUIRE(runtime_env.events == baseline_env.events);
                }
            }
            std::cout << "Amberlith production bridge differential: " << counted->blocks.size()
                      << " blocks x " << trials << " randomized states passed\n";
        }
    }

    std::shared_ptr<LLVMCompileSession> compile_session;
    std::vector<std::shared_ptr<LLVMIntegerLoop>> prepared;
    if (const char* batch = std::getenv("EDEN_AMBERLITH_PRECOMPILE_COUNT")) {
        const auto batch_count = std::stoull(batch);
        REQUIRE(batch_count <= candidates.size());
        const auto start = std::chrono::steady_clock::now();
        compile_session = std::make_shared<LLVMCompileSession>();
        for (std::size_t i = 0; i < batch_count; ++i) {
            const auto& candidate = candidates[i];
            RecordingA64TestEnv env;
            env.code_mem_start_address = load_base + candidate.identity.ImageOffset();
            const auto offset = static_cast<std::size_t>(candidate.identity.ImageOffset());
            for (std::size_t j = 0; j < candidate.cycles; ++j) {
                env.code_mem.push_back(word(offset + j * 4));
            }
            const auto location = candidate.identity.Validate(env, load_base);
            REQUIRE(location);
            A64::UserConfig config{};
            config.optimizations &= ~OptimizationFlag::BlockLinking;
            config.optimizations &= ~OptimizationFlag::FastDispatch;
            config.optimizations &= ~OptimizationFlag::ReturnStackBuffer;
            config.callbacks = &env;
            IR::Block block{*location};
            A64::Translate(block, *location, config);
            Optimization::Optimize(block, config, {});
            REQUIRE(block.CycleCount() == candidate.cycles);
            REQUIRE(SupportedOperations(block));
            REQUIRE(SupportedTerminal(block));
            prepared.emplace_back(std::make_shared<LLVMIntegerLoop>(block, compile_session.get()));
        }
        const auto elapsed = std::chrono::steady_clock::now() - start;
        std::cout << "Amberlith pre-run prepared=" << prepared.size() << " elapsed_ms="
                  << std::chrono::duration<double, std::milli>(elapsed).count() << '\n';
    }

    if (prepared.size() >= 3) {
        std::mt19937_64 bridge_random{0xa4b114};
        for (std::size_t rank = 0; rank < 3; ++rank) {
            const auto& candidate = candidates[rank];
            RecordingA64TestEnv env;
            env.code_mem_start_address = load_base + candidate.identity.ImageOffset();
            const auto offset = static_cast<std::size_t>(candidate.identity.ImageOffset());
            for (std::size_t i = 0; i < candidate.cycles; ++i) {
                env.code_mem.push_back(word(offset + i * 4));
            }
            for (std::uint64_t i = 0; i < 128; ++i) {
                env.modified_memory[0x1000 + i] = static_cast<std::uint8_t>(i * 37 + 11);
            }
            const auto location = candidate.identity.Validate(env, load_base);
            REQUIRE(location);
            A64::UserConfig config{};
            config.callbacks = &env;
            config.optimizations &= ~(OptimizationFlag::BlockLinking | OptimizationFlag::FastDispatch |
                                      OptimizationFlag::ReturnStackBuffer);
            IR::Block block{*location};
            A64::Translate(block, *location, config);
            Optimization::Optimize(block, config, {});
            REQUIRE(block.CycleCount() == candidate.cycles);
            REQUIRE(SupportedOperations(block));
            REQUIRE(SupportedTerminal(block));
            auto bridge = std::make_shared<PreparedProbeBridge>();
            bridge->session = compile_session;
            bridge->compiled = prepared[rank];
            bridge->memory = &env;
            auto blocks = std::make_shared<A64::PrecompiledBlockSet>();
            blocks->load_base = load_base;
            blocks->blocks.push_back({candidate.identity, ExecutePreparedProbe, bridge.get(), bridge});
            config.precompiled_blocks = blocks;
            A64::Jit tier{config};
            config.precompiled_blocks.reset();
            A64::Jit baseline{config};

            if (std::getenv("EDEN_AMBERLITH_BRIDGE_BENCH")) {
                struct BenchResult {
                    std::array<std::uint64_t, 31> regs{};
                    std::array<std::array<std::uint64_t, 2>, 32> vectors{};
                    std::uint64_t sp{};
                    std::uint64_t pc{};
                    std::uint32_t pstate{};
                    std::uint32_t fpcr{};
                    std::uint32_t fpsr{};
                    std::uint64_t ticks{};
                    decltype(env.modified_memory) memory;
                    std::vector<RecordingA64TestEnv::Event> events;
                    bool operator==(const BenchResult&) const = default;
                };
                std::array<std::uint64_t, 31> bench_regs{};
                for (std::size_t i = 0; i < bench_regs.size(); ++i) bench_regs[i] = 0x1000 + i * 4;
                const auto bench_memory = env.modified_memory;
                auto time_one_block = [&](A64::Jit& jit, BenchResult* result = nullptr) {
                    jit.SetRegisters(bench_regs);
                    jit.SetSP(0x1080);
                    jit.SetPC(location->PC());
                    jit.SetPstate(0);
                    jit.SetFpcr(0);
                    jit.SetFpsr(0);
                    for (std::size_t i = 0; i < 32; ++i) jit.SetVector(i, {0, 0});
                    env.ticks_left = candidate.cycles;
                    bridge->entries = 0;
                    const auto start = std::chrono::steady_clock::now();
                    const auto reason = jit.Run();
                    const auto elapsed = std::chrono::steady_clock::now() - start;
                    REQUIRE(!reason);
                    REQUIRE(env.ticks_left == 0);
                    if (&jit == &tier) REQUIRE(bridge->entries == 1);
                    if (result) {
                        result->regs = jit.GetRegisters();
                        for (std::size_t i = 0; i < 32; ++i) result->vectors[i] = jit.GetVector(i);
                        result->sp = jit.GetSP();
                        result->pc = jit.GetPC();
                        result->pstate = jit.GetPstate();
                        result->fpcr = jit.GetFpcr();
                        result->fpsr = jit.GetFpsr();
                        result->ticks = env.ticks_left;
                        result->memory = env.modified_memory;
                        result->events = env.events;
                    }
                    env.events.clear();
                    env.reads.clear();
                    env.writes.clear();
                    env.modified_memory = bench_memory;
                    return std::chrono::duration<double, std::nano>(elapsed).count();
                };
                // LLVM preparation preceded this timer; Dynarmic's first run compiles here.
                BenchResult prepared_result;
                BenchResult dynarmic_result;
                const double prepared_first_ns = time_one_block(tier, &prepared_result);
                const double dynarmic_first_ns = time_one_block(baseline, &dynarmic_result);
                REQUIRE(prepared_result == dynarmic_result);
                auto time_full_vector_copy = [&](BenchResult* result = nullptr) {
                    bridge->copy_all_vectors = true;
                    const auto elapsed = time_one_block(tier, result);
                    bridge->copy_all_vectors = false;
                    return elapsed;
                };
                BenchResult full_vector_result;
                time_full_vector_copy(&full_vector_result);
                REQUIRE(full_vector_result == prepared_result);
                auto time_native_entry = [&](BenchResult* result = nullptr) {
                    ProbeState state{};
                    state.reg = bench_regs;
                    state.sp = 0x1080;
                    state.pc = location->PC();
                    state.ticks = candidate.cycles;
                    state.memory_context = &env;
                    state.read_memory = ProbeMemoryRead;
                    state.write_memory = ProbeMemoryWrite;
                    state.read_memory128 = ProbeMemoryRead128;
                    state.write_memory128 = ProbeMemoryWrite128;
                    const auto start = std::chrono::steady_clock::now();
                    bridge->compiled->Run(&state);
                    const auto elapsed = std::chrono::steady_clock::now() - start;
                    REQUIRE(state.ticks == 0);
                    if (result) {
                        result->regs = state.reg;
                        result->vectors = state.vector;
                        result->sp = state.sp;
                        result->pc = state.pc;
                        result->pstate = static_cast<std::uint32_t>(state.nzcv);
                        result->fpcr = static_cast<std::uint32_t>(state.fpcr);
                        result->fpsr = static_cast<std::uint32_t>(state.fpsr);
                        result->ticks = state.ticks;
                        result->memory = env.modified_memory;
                        result->events = env.events;
                    }
                    env.events.clear();
                    env.reads.clear();
                    env.writes.clear();
                    env.modified_memory = bench_memory;
                    return std::chrono::duration<double, std::nano>(elapsed).count();
                };
                BenchResult native_result;
                time_native_entry(&native_result);
                REQUIRE(native_result == prepared_result);
                std::array<double, 7> prepared_samples{};
                std::array<double, 7> full_vector_samples{};
                std::array<double, 7> dynarmic_samples{};
                std::array<double, 7> native_samples{};
                for (std::size_t sample = 0; sample < prepared_samples.size(); ++sample) {
                    constexpr int repeats = 64;
                    for (int repeat = 0; repeat < repeats; ++repeat) {
                        if (sample % 2 == 0) {
                            prepared_samples[sample] += time_one_block(tier);
                            full_vector_samples[sample] += time_full_vector_copy();
                            dynarmic_samples[sample] += time_one_block(baseline);
                            native_samples[sample] += time_native_entry();
                        } else {
                            native_samples[sample] += time_native_entry();
                            dynarmic_samples[sample] += time_one_block(baseline);
                            full_vector_samples[sample] += time_full_vector_copy();
                            prepared_samples[sample] += time_one_block(tier);
                        }
                    }
                    prepared_samples[sample] /= repeats;
                    full_vector_samples[sample] /= repeats;
                    dynarmic_samples[sample] /= repeats;
                    native_samples[sample] /= repeats;
                }
                std::sort(prepared_samples.begin(), prepared_samples.end());
                std::sort(full_vector_samples.begin(), full_vector_samples.end());
                std::sort(dynarmic_samples.begin(), dynarmic_samples.end());
                std::sort(native_samples.begin(), native_samples.end());
                const auto recorded_events = prepared_result.events.size();
                env.record_memory = false;
                BenchResult prepared_light_result;
                BenchResult dynarmic_light_result;
                BenchResult native_light_result;
                time_one_block(tier, &prepared_light_result);
                time_one_block(baseline, &dynarmic_light_result);
                time_native_entry(&native_light_result);
                REQUIRE(prepared_light_result == dynarmic_light_result);
                REQUIRE(native_light_result == prepared_light_result);
                std::array<double, 7> prepared_light_samples{};
                std::array<double, 7> dynarmic_light_samples{};
                std::array<double, 7> native_light_samples{};
                for (std::size_t sample = 0; sample < prepared_light_samples.size(); ++sample) {
                    constexpr int repeats = 64;
                    for (int repeat = 0; repeat < repeats; ++repeat) {
                        if (sample % 2 == 0) {
                            prepared_light_samples[sample] += time_one_block(tier);
                            dynarmic_light_samples[sample] += time_one_block(baseline);
                            native_light_samples[sample] += time_native_entry();
                        } else {
                            native_light_samples[sample] += time_native_entry();
                            dynarmic_light_samples[sample] += time_one_block(baseline);
                            prepared_light_samples[sample] += time_one_block(tier);
                        }
                    }
                    prepared_light_samples[sample] /= repeats;
                    dynarmic_light_samples[sample] /= repeats;
                    native_light_samples[sample] /= repeats;
                }
                std::sort(prepared_light_samples.begin(), prepared_light_samples.end());
                std::sort(dynarmic_light_samples.begin(), dynarmic_light_samples.end());
                std::sort(native_light_samples.begin(), native_light_samples.end());
                env.record_memory = true;
                std::cout << "Amberlith bridge rank=" << rank
                          << " vector_reads=" << std::popcount(bridge->compiled->vector_reads)
                          << " vector_writes=" << std::popcount(bridge->compiled->vector_writes)
                          << " prepared_first_ns=" << prepared_first_ns
                          << " dynarmic_first_with_jit_ns=" << dynarmic_first_ns
                          << " prepared_warm_median_ns=" << prepared_samples[3]
                          << " full_vector_warm_median_ns=" << full_vector_samples[3]
                          << " dynarmic_warm_median_ns=" << dynarmic_samples[3]
                          << " native_entry_median_ns=" << native_samples[3]
                          << " recorded_events=" << recorded_events
                          << " prepared_light_median_ns=" << prepared_light_samples[3]
                          << " dynarmic_light_median_ns=" << dynarmic_light_samples[3]
                          << " native_light_median_ns=" << native_light_samples[3] << '\n';
            }

            for (int trial = 0; trial < 12; ++trial) {
                std::array<std::uint64_t, 31> regs{};
                for (auto& reg : regs) reg = trial % 3 == 0 ? 0x1000 + bridge_random() % 96 : bridge_random();
                std::array<std::array<std::uint64_t, 2>, 32> vectors{};
                for (auto& vec : vectors) for (auto& lane : vec) lane = bridge_random();
                const auto sp = trial % 3 == 0 ? 0x1000 + trial * 8 : bridge_random();
                const auto nzcv = static_cast<std::uint32_t>(bridge_random()) & 0xf0000000U;
                const auto fpsr = std::array<std::uint32_t, 3>{1, 0x10, 0x08000000}[trial % 3];
                auto initialize = [&](A64::Jit& jit) {
                    jit.SetRegisters(regs);
                    jit.SetSP(sp);
                    jit.SetPC(location->PC());
                    jit.SetPstate(nzcv);
                    jit.SetFpcr(0);
                    jit.SetFpsr(fpsr);
                    for (std::size_t i = 0; i < vectors.size(); ++i) jit.SetVector(i, vectors[i]);
                };
                const auto initial_memory = env.modified_memory;
                bridge->entries = 0;
                initialize(tier);
                env.ticks_left = candidate.cycles;
                REQUIRE(!tier.Run());
                const auto tier_ticks = env.ticks_left;
                const auto tier_events = env.events;
                const auto tier_memory = env.modified_memory;
                env.events.clear();
                env.reads.clear();
                env.writes.clear();
                env.modified_memory = initial_memory;
                initialize(baseline);
                env.ticks_left = candidate.cycles;
                REQUIRE(!baseline.Run());
                INFO("prepared bridge rank=" << rank << " trial=" << trial);
                REQUIRE(bridge->entries == 1);
                REQUIRE(tier.GetRegisters() == baseline.GetRegisters());
                REQUIRE(tier.GetSP() == baseline.GetSP());
                REQUIRE(tier.GetPC() == baseline.GetPC());
                REQUIRE(tier.GetPstate() == baseline.GetPstate());
                REQUIRE(tier.GetFpcr() == baseline.GetFpcr());
                REQUIRE(tier.GetFpsr() == baseline.GetFpsr());
                for (std::size_t i = 0; i < vectors.size(); ++i) {
                    INFO("vector=" << i);
                    REQUIRE(tier.GetVector(i) == baseline.GetVector(i));
                }
                REQUIRE(tier_ticks == env.ticks_left);
                REQUIRE(tier_events == env.events);
                REQUIRE(tier_memory == env.modified_memory);
                env.events.clear();
                env.reads.clear();
                env.writes.clear();
                env.modified_memory = initial_memory;
            }
        }
    }

    if (prepared.size() == candidates.size()) {
        struct CensusEnv : RecordingA64TestEnv {
            std::size_t compiles{};
            void CompileBegin() override { ++compiles; }
        } env;
        env.events.reserve(4096);
        env.reads.reserve(4096);
        env.writes.reserve(4096);
        env.modified_memory.reserve(8192);
        env.code_mem_start_address = load_base;
        REQUIRE(text_size % 4 == 0);
        env.code_mem.reserve(text_size / 4);
        for (std::size_t offset = 0; offset < text_size; offset += 4) {
            env.code_mem.push_back(word(offset));
        }
        for (std::uint64_t i = 0; i < 128; ++i) {
            env.modified_memory[0x1000 + i] = static_cast<std::uint8_t>(i * 37 + 11);
        }
        auto table = std::make_shared<A64::PrecompiledBlockSet>();
        table->load_base = load_base;
        std::vector<std::shared_ptr<PreparedProbeBridge>> bridges;
        for (std::size_t rank = 0; rank < candidates.size(); ++rank) {
            auto bridge = std::make_shared<PreparedProbeBridge>();
            bridge->session = compile_session;
            bridge->compiled = prepared[rank];
            bridge->memory = &env;
            table->blocks.push_back({candidates[rank].identity, ExecutePreparedProbe, bridge.get(), bridge});
            bridges.push_back(std::move(bridge));
        }
        A64::UserConfig config{};
        config.callbacks = &env;
        config.optimizations &= ~(OptimizationFlag::BlockLinking | OptimizationFlag::FastDispatch |
                                  OptimizationFlag::ReturnStackBuffer);
        config.precompiled_blocks = table;
        A64::Jit tier{config};
        config.precompiled_blocks.reset();
        A64::Jit baseline{config};
        std::mt19937_64 dispatch_random{0xa4b115};
        std::size_t dispatched = 0;
        for (std::size_t rank = 0; rank < candidates.size(); ++rank) {
            const auto& candidate = candidates[rank];
            std::array<std::uint64_t, 31> regs{};
            for (auto& reg : regs) {
                reg = rank % 3 == 0 ? 0x1000 + dispatch_random() % 96 :
                      dispatch_random() & 0x0000fffffffffffcULL;
            }
            std::array<std::array<std::uint64_t, 2>, 32> vectors{};
            for (auto& vec : vectors) for (auto& lane : vec) lane = dispatch_random();
            const auto sp = rank % 3 == 0 ? 0x1000 + rank % 96 : dispatch_random();
            const auto nzcv = static_cast<std::uint32_t>(dispatch_random()) & 0xf0000000U;
            const auto fpsr = std::array<std::uint32_t, 3>{1, 0x10, 0x08000000}[rank % 3];
            auto initialize = [&](A64::Jit& jit) {
                jit.SetRegisters(regs);
                jit.SetSP(sp);
                jit.SetPC(candidate.pc);
                jit.SetPstate(nzcv);
                jit.SetFpcr(0);
                jit.SetFpsr(fpsr);
                for (std::size_t i = 0; i < vectors.size(); ++i) jit.SetVector(i, vectors[i]);
            };
            const auto initial_memory = env.modified_memory;
            env.code_mem_modified_by_guest = false;
            initialize(tier);
            env.ticks_left = candidate.cycles;
            REQUIRE(!tier.Run());
            const auto tier_ticks = env.ticks_left;
            const auto tier_events = env.events;
            const auto tier_memory = env.modified_memory;
            const auto tier_code_modified = env.code_mem_modified_by_guest;
            env.events.clear();
            env.reads.clear();
            env.writes.clear();
            env.modified_memory = initial_memory;
            env.code_mem_modified_by_guest = false;
            initialize(baseline);
            env.ticks_left = candidate.cycles;
            REQUIRE(!baseline.Run());
            INFO("batch dispatcher rank=" << rank << " pc=" << candidate.pc);
            REQUIRE(bridges[rank]->entries == 1);
            ++dispatched;
            REQUIRE(tier.GetRegisters() == baseline.GetRegisters());
            REQUIRE(tier.GetSP() == baseline.GetSP());
            REQUIRE(tier.GetPC() == baseline.GetPC());
            REQUIRE(tier.GetPstate() == baseline.GetPstate());
            REQUIRE(tier.GetFpcr() == baseline.GetFpcr());
            REQUIRE(tier.GetFpsr() == baseline.GetFpsr());
            for (std::size_t i = 0; i < vectors.size(); ++i) {
                INFO("vector=" << i);
                REQUIRE(tier.GetVector(i) == baseline.GetVector(i));
            }
            REQUIRE(tier_ticks == env.ticks_left);
            REQUIRE(tier_events == env.events);
            REQUIRE(tier_memory == env.modified_memory);
            REQUIRE(tier_code_modified == env.code_mem_modified_by_guest);
            env.events.clear();
            env.reads.clear();
            env.writes.clear();
            env.modified_memory = initial_memory;
        }
        REQUIRE(dispatched == 1000);
        std::cout << "Amberlith prepared dispatcher entries=" << dispatched << '\n';

        for (auto& bridge : bridges) bridge->entries = 0;
        std::mt19937_64 mixed_random{0xa4b116};
        std::size_t distinct_prepared_followups = 0;
        std::size_t compiled_fallback_followups = 0;
        std::size_t unclassified_followups = 0;
        for (std::size_t rank = 0; rank < candidates.size() &&
                                   (distinct_prepared_followups < 10 || compiled_fallback_followups < 10); ++rank) {
            const auto& candidate = candidates[rank];
            std::array<std::uint64_t, 31> regs{};
            for (auto& reg : regs) reg = 0x1000 + mixed_random() % 96;
            std::array<std::array<std::uint64_t, 2>, 32> vectors{};
            for (auto& vec : vectors) for (auto& lane : vec) lane = mixed_random();
            const auto nzcv = static_cast<std::uint32_t>(mixed_random()) & 0xf0000000U;
            auto initialize = [&](A64::Jit& jit) {
                jit.SetRegisters(regs);
                jit.SetSP(0x1040);
                jit.SetPC(candidate.pc);
                jit.SetPstate(nzcv);
                jit.SetFpcr(0);
                jit.SetFpsr(0);
                for (std::size_t i = 0; i < vectors.size(); ++i) jit.SetVector(i, vectors[i]);
            };
            const auto initial_memory = env.modified_memory;
            const auto before_entries = std::accumulate(bridges.begin(), bridges.end(), std::size_t{0},
                [](std::size_t total, const auto& bridge) { return total + bridge->entries; });
            std::vector<std::size_t> entry_counts;
            entry_counts.reserve(bridges.size());
            for (const auto& bridge : bridges) entry_counts.push_back(bridge->entries);
            const auto before_compiles = env.compiles;
            env.code_mem_modified_by_guest = false;
            initialize(tier);
            env.ticks_left = candidate.cycles + 1;
            const auto tier_reason = tier.Run();
            const auto tier_ticks = env.ticks_left;
            const auto tier_events = env.events;
            const auto tier_memory = env.modified_memory;
            const auto tier_code_modified = env.code_mem_modified_by_guest;
            const auto after_entries = std::accumulate(bridges.begin(), bridges.end(), std::size_t{0},
                [](std::size_t total, const auto& bridge) { return total + bridge->entries; });
            const auto compiled_fallback = env.compiles > before_compiles;
            bool distinct_prepared = false;
            for (std::size_t i = 0; i < bridges.size(); ++i) {
                if (i != rank && bridges[i]->entries > entry_counts[i]) distinct_prepared = true;
            }
            env.events.clear();
            env.reads.clear();
            env.writes.clear();
            env.modified_memory = initial_memory;
            env.code_mem_modified_by_guest = false;
            initialize(baseline);
            env.ticks_left = candidate.cycles + 1;
            const auto baseline_reason = baseline.Run();
            INFO("mixed dispatcher rank=" << rank << " pc=" << candidate.pc);
            REQUIRE(tier_reason == baseline_reason);
            REQUIRE(after_entries > before_entries);
            REQUIRE(bridges[rank]->entries > entry_counts[rank]);
            REQUIRE(tier_ticks == 0);
            REQUIRE(tier.GetRegisters() == baseline.GetRegisters());
            REQUIRE(tier.GetSP() == baseline.GetSP());
            REQUIRE(tier.GetPC() == baseline.GetPC());
            REQUIRE(tier.GetPstate() == baseline.GetPstate());
            REQUIRE(tier.GetFpcr() == baseline.GetFpcr());
            REQUIRE(tier.GetFpsr() == baseline.GetFpsr());
            for (std::size_t i = 0; i < vectors.size(); ++i) {
                INFO("vector=" << i);
                REQUIRE(tier.GetVector(i) == baseline.GetVector(i));
            }
            REQUIRE(tier_ticks == env.ticks_left);
            REQUIRE(tier_events == env.events);
            REQUIRE(tier_memory == env.modified_memory);
            REQUIRE(tier_code_modified == env.code_mem_modified_by_guest);
            if (distinct_prepared) ++distinct_prepared_followups;
            if (compiled_fallback) ++compiled_fallback_followups;
            if (!distinct_prepared && !compiled_fallback) ++unclassified_followups;
            env.events.clear();
            env.reads.clear();
            env.writes.clear();
            env.modified_memory = initial_memory;
        }
        REQUIRE(distinct_prepared_followups >= 10);
        REQUIRE(compiled_fallback_followups >= 10);
        std::cout << "Amberlith mixed dispatcher distinct_prepared=" << distinct_prepared_followups
                  << " compiled_fallback=" << compiled_fallback_followups
                  << " unclassified=" << unclassified_followups << '\n';
    }

    std::uint64_t selected_work = 0;
    std::uint64_t eligible_work = 0;
    std::size_t eligible_count = 0;
    std::size_t span_mismatches = 0;
    std::map<std::string, std::uint64_t> blockers;
    std::map<std::string, std::pair<std::size_t, std::uint64_t>> near_misses;
    std::vector<std::uint64_t> eligible_pcs;
    std::mt19937_64 random{0xa4b113};
    for (std::size_t index = 0; index < 1003; ++index) {
        const bool relocated = index >= 1000;
        const auto& candidate = candidates[index % 1000];
        if (!relocated) selected_work += candidate.weight;
        RecordingA64TestEnv env;
        const std::uint64_t actual_base = relocated ? 0x90171000 : load_base;
        env.code_mem_start_address = actual_base + candidate.identity.ImageOffset();
        for (std::uint64_t i = 0; i < 128; ++i) {
            env.modified_memory[0x1000 + i] = static_cast<std::uint8_t>(i * 37 + 11);
        }
        const auto offset = static_cast<std::size_t>(candidate.pc - load_base);
        for (std::size_t i = 0; i < candidate.cycles; ++i) {
            env.code_mem.push_back(word(offset + i * 4));
        }
        const auto verified_location = candidate.identity.Validate(env, actual_base);
        REQUIRE(verified_location);
        REQUIRE(verified_location->PC() == env.code_mem_start_address);
        A64::UserConfig config{};
        config.optimizations &= ~OptimizationFlag::BlockLinking;
        config.optimizations &= ~OptimizationFlag::FastDispatch;
        config.optimizations &= ~OptimizationFlag::ReturnStackBuffer;
        config.callbacks = &env;
        const A64::LocationDescriptor location = *verified_location;
        IR::Block block{location};
        A64::Translate(block, location, config);
        Optimization::Optimize(block, config, {});
        if (block.CycleCount() != candidate.cycles) {
            ++span_mismatches;
            continue;
        }
        if (const char* inspect = std::getenv("EDEN_AMBERLITH_IR_INSPECT_OPCODE")) {
            for (const auto& inst : block.instructions) {
                if (std::string_view{inspect} != IR::GetNameOf(inst.GetOpcode())) continue;
                std::cout << "IR inspect rank=" << index << " pc=0x" << std::hex << candidate.pc
                          << std::dec << " work=" << candidate.weight;
                for (std::size_t arg = 0; arg < inst.NumArgs(); ++arg) {
                    std::cout << " arg" << arg << '=';
                    const auto value = inst.GetArg(arg);
                    if (!value.IsImmediate()) {
                        std::cout << "dynamic";
                    } else {
                        switch (value.GetType()) {
                        case IR::Type::U1:
                        case IR::Type::U8:
                        case IR::Type::U16:
                        case IR::Type::U32:
                        case IR::Type::U64:
                            std::cout << value.GetImmediateAsU64();
                            break;
                        case IR::Type::AccType:
                            std::cout << "AccType(" << static_cast<unsigned>(value.GetAccType()) << ')';
                            break;
                        default:
                            std::cout << IR::GetNameOf(value.GetType());
                            break;
                        }
                    }
                }
                std::cout << '\n';
            }
        }
        std::set<std::string> missing;
        for (const auto& inst : block.instructions) {
            if (!SupportedOperation(inst))
                missing.emplace(IR::GetNameOf(inst.GetOpcode()));
        }
        if (!SupportedTerminal(block)) {
            const auto& terminal = block.terminal;
            const char* kind = "Other";
            if (std::holds_alternative<IR::Term::CheckBit>(terminal)) kind = "CheckBit";
            if (std::holds_alternative<IR::Term::If>(terminal)) kind = "If";
            if (std::holds_alternative<IR::Term::CheckHalt>(terminal)) kind = "CheckHalt";
            if (const auto* leaf = std::get_if<IR::Term::LeafTerminal>(&terminal)) {
                if (std::holds_alternative<IR::Term::ReturnToDispatch>(*leaf)) kind = "ReturnToDispatch";
                if (std::holds_alternative<IR::Term::PopRSBHint>(*leaf)) kind = "PopRSBHint";
                if (std::holds_alternative<IR::Term::FastDispatchHint>(*leaf)) kind = "FastDispatchHint";
                if (std::holds_alternative<std::monostate>(*leaf)) kind = "EmptyLeaf";
            }
            missing.emplace(std::string{"terminal/"} + kind);
        }
        if (missing.empty()) {
            std::unique_ptr<LLVMIntegerLoop> transient;
            const LLVMIntegerLoop* probe = nullptr;
            if (index < prepared.size()) {
                probe = prepared[index].get();
            } else {
                transient = std::make_unique<LLVMIntegerLoop>(block);
                probe = transient.get();
            }
            A64::Jit baseline{config};
            const auto* leaf = std::get_if<IR::Term::LeafTerminal>(&block.terminal);
            const bool indirect = leaf &&
                (std::holds_alternative<IR::Term::FastDispatchHint>(*leaf) ||
                 std::holds_alternative<IR::Term::PopRSBHint>(*leaf));
            for (int trial = 0; trial < 24; ++trial) {
                ProbeState state{};
                for (auto& reg : state.reg) reg = random();
                if (trial % 3 == 0) {
                    for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                        state.reg[reg] = 0x1000 + (trial + reg * 3) % 96;
                    }
                } else {
                    state.reg[trial % state.reg.size()] = trial % 3 == 1 ? 0 :
                        std::numeric_limits<std::uint64_t>::max();
                }
                if (indirect) {
                    for (auto& reg : state.reg) reg &= 0x0000fffffffffffcULL;
                }
                state.pc = location.PC();
                state.ticks = block.CycleCount();
                state.nzcv = random() & 0xf0000000;
                state.sp = trial % 3 == 0 ? 0x1000 + trial * 8 : random();
                for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
                state.fpcr = 0;
                state.fpsr = trial % 3 == 0 ? 1 : trial % 3 == 1 ? 0x10 : 0x08000000;
                state.memory_context = &env;
                state.read_memory = ProbeMemoryRead;
                state.write_memory = ProbeMemoryWrite;
                state.read_memory128 = ProbeMemoryRead128;
                state.write_memory128 = ProbeMemoryWrite128;
                env.code_mem_modified_by_guest = false;
                const auto initial = state;
                const auto initial_memory = env.modified_memory;
                const auto initial_code_modified = env.code_mem_modified_by_guest;
                probe->Run(&state);
                const auto probe_events = env.events;
                const auto probe_reads = env.reads;
                const auto probe_writes = env.writes;
                const auto probe_memory = env.modified_memory;
                const auto probe_code_modified = env.code_mem_modified_by_guest;
                env.events.clear();
                env.reads.clear();
                env.writes.clear();
                env.modified_memory = initial_memory;
                env.code_mem_modified_by_guest = initial_code_modified;
                for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
                    baseline.SetRegister(reg, initial.reg[reg]);
                }
                baseline.SetPC(initial.pc);
                baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
                baseline.SetSP(initial.sp);
                baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
                baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
                for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) {
                    baseline.SetVector(vec, initial.vector[vec]);
                }
                env.ticks_left = initial.ticks;
                baseline.Run();
                INFO("pc=" << location.PC() << " rank=" << index << " trial=" << trial);
                for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                    INFO("register=" << reg);
                    REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
                }
                REQUIRE(state.pc == baseline.GetPC());
                REQUIRE(state.ticks == env.ticks_left);
                REQUIRE(state.nzcv == baseline.GetPstate());
                REQUIRE(state.sp == baseline.GetSP());
                REQUIRE(state.fpcr == baseline.GetFpcr());
                REQUIRE(state.fpsr == baseline.GetFpsr());
                for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
                    INFO("vector=" << vec);
                    REQUIRE(state.vector[vec] == baseline.GetVector(vec));
                }
                REQUIRE(env.events == probe_events);
                REQUIRE(env.reads == probe_reads);
                REQUIRE(env.writes == probe_writes);
                REQUIRE(env.code_mem_modified_by_guest == probe_code_modified);
                REQUIRE(env.modified_memory.size() == probe_memory.size());
                for (const auto& [address, value] : probe_memory) {
                    const auto found = env.modified_memory.find(address);
                    REQUIRE(found != env.modified_memory.end());
                    REQUIRE(found->second == value);
                }
                env.events.clear();
                env.reads.clear();
                env.writes.clear();
            }
            if (!relocated) {
                ++eligible_count;
                eligible_work += candidate.weight;
                eligible_pcs.push_back(candidate.pc);
            }
        } else {
            for (const auto& name : missing)
                blockers[name] += candidate.weight;
            if (missing.size() <= 2) {
                std::string group;
                for (const auto& name : missing) {
                    if (!group.empty()) group += " + ";
                    group += name;
                }
                auto& [count, weight] = near_misses[group];
                ++count;
                weight += candidate.weight;
            }
        }
    }
    std::vector<std::pair<std::string, std::uint64_t>> ordered{blockers.begin(), blockers.end()};
    std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) {
        return a.second != b.second ? a.second > b.second : a.first < b.first;
    });
    auto percent = [&](std::uint64_t weight) { return 100.0 * static_cast<double>(weight) / full_work; };
    std::cout << "Amberlith optimized IR census: selected=" << selected_work << " ("
              << percent(selected_work) << "%), eligible=" << eligible_count << "/1000, work="
              << eligible_work << " (" << percent(eligible_work) << "%), span mismatches="
              << span_mismatches << "\n";
    for (std::size_t i = 0; i < std::min<std::size_t>(20, ordered.size()); ++i) {
        std::cout << "  blocker " << ordered[i].first << ": " << percent(ordered[i].second)
                  << "% of full guest-work proxy\n";
    }
    std::vector<std::pair<std::string, std::pair<std::size_t, std::uint64_t>>> near_ordered{
        near_misses.begin(), near_misses.end()};
    std::sort(near_ordered.begin(), near_ordered.end(), [](const auto& a, const auto& b) {
        return a.second.second != b.second.second ? a.second.second > b.second.second : a.first < b.first;
    });
    for (std::size_t i = 0; i < std::min<std::size_t>(12, near_ordered.size()); ++i) {
        std::cout << "  near miss " << near_ordered[i].first << ": " << near_ordered[i].second.first
                  << " blocks, " << percent(near_ordered[i].second.second) << "% of full guest-work proxy\n";
    }
    std::cout << "  first eligible PCs:";
    for (std::size_t i = 0; i < std::min<std::size_t>(12, eligible_pcs.size()); ++i)
        std::cout << " 0x" << std::hex << eligible_pcs[i] << std::dec;
    std::cout << "\n";
    REQUIRE(span_mismatches == 0);
    REQUIRE(selected_work == 415522334812ULL); // Exact top-1,000 weight in the pinned profile.
}
