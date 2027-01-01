// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstdint>
#include <memory>
#include <vector>

#include <xmmintrin.h>

#include <catch2/catch_test_macros.hpp>

#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/A64/precompiled_blocks.h"
#include "dynarmic/tests/A64/testenv.h"

namespace {

void ExecuteIncrement(Dynarmic::A64::Jit& jit, std::int64_t& remaining, void* context) noexcept {
    ++*static_cast<int*>(context);
    jit.SetRegister(0, jit.GetRegister(0) + 1);
    jit.SetPC(0x1044);
    remaining -= 2;
}

void ExecuteAndHalt(Dynarmic::A64::Jit& jit, std::int64_t& remaining, void* context) noexcept {
    ExecuteIncrement(jit, remaining, context);
    jit.HaltExecution(Dynarmic::HaltReason::UserDefined1);
}

void ExecuteWithHostFpChange(Dynarmic::A64::Jit& jit, std::int64_t& remaining, void* context) noexcept {
    ExecuteIncrement(jit, remaining, context);
    _mm_setcsr(_mm_getcsr() ^ 0x4020U);
}

}  // namespace

TEST_CASE("A64 precompiled entry dispatches and revokes on invalidation", "[a64][hot-block]") {
    A64TestEnv env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {0x91000400, 0x14000000}; // ADD X0, X0, #1; B .
    auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1040, 0x1040, 0x1000, 0x40, 0x100, env.code_mem);
    REQUIRE(candidate);
    int calls = 0;
    auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
    prepared->load_base = 0x1000;
    prepared->blocks.push_back({*candidate, ExecuteIncrement, &calls, {}});

    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.precompiled_blocks = prepared;
    Dynarmic::A64::Jit jit{config};

    jit.SetPC(0x1040);
    env.ticks_left = 2;
    REQUIRE(!jit.Run());
    REQUIRE(calls == 1);
    REQUIRE(jit.GetRegister(0) == 1);
    REQUIRE(jit.GetPC() == 0x1044);
    REQUIRE(env.ticks_left == 0);

    jit.SetPC(0x1040);
    env.ticks_left = 1;
    jit.Step();
    REQUIRE(calls == 1);
    REQUIRE(jit.GetRegister(0) == 2);

    env.code_mem[0] = 0x91000800; // ADD X0, X0, #2
    jit.InvalidateCacheRange(0x1040, 4);
    jit.SetPC(0x1040);
    env.ticks_left = 2;
    jit.Run();
    REQUIRE(calls == 1);
    REQUIRE(jit.GetRegister(0) == 4);
    REQUIRE(env.ticks_left == 0);

    env.code_mem[0] = 0x91000c00; // ADD X0, X0, #3
    jit.ClearCache();
    jit.SetPC(0x1040);
    env.ticks_left = 2;
    jit.Run();
    REQUIRE(calls == 1);
    REQUIRE(jit.GetRegister(0) == 7);

    auto stale_config = config;
    Dynarmic::A64::Jit stale{stale_config};
    stale.SetPC(0x1040);
    env.ticks_left = 2;
    stale.Run();
    REQUIRE(calls == 1);
    REQUIRE(stale.GetRegister(0) == 3);
}

TEST_CASE("A64 precompiled entry preserves halt and consumed cycles", "[a64][hot-block]") {
    A64TestEnv env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {0x91000400, 0x14000000};
    auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1040, 0x1040, 0x1000, 0x40, 0x100, env.code_mem);
    REQUIRE(candidate);
    int calls = 0;
    auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
    prepared->load_base = 0x1000;
    prepared->blocks.push_back({*candidate, ExecuteAndHalt, &calls, {}});
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.precompiled_blocks = prepared;
    Dynarmic::A64::Jit jit{config};
    jit.SetPC(0x1040);
    env.ticks_left = 5;
    REQUIRE(jit.Run() == Dynarmic::HaltReason::UserDefined1);
    REQUIRE(calls == 1);
    REQUIRE(jit.GetPC() == 0x1044);
    REQUIRE(jit.GetRegister(0) == 1);
    REQUIRE(env.ticks_left == 3);
}

TEST_CASE("A64 precompiled entries dispatch beyond the former 4096 limit", "[a64][hot-block]") {
    constexpr std::size_t count = 4097;
    constexpr std::uint64_t load_base = 0x1000;
    constexpr std::uint64_t first_pc = 0x1040;
    A64TestEnv env;
    env.code_mem_start_address = first_pc;
    env.code_mem.resize(count * 2);
    for (std::size_t i = 0; i < count; ++i) {
        env.code_mem[i * 2] = 0x91000400; // ADD X0, X0, #1
        env.code_mem[i * 2 + 1] = 0x14000000; // B .
    }
    int calls = 0;
    auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
    prepared->load_base = load_base;
    prepared->blocks.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto pc = first_pc + i * 8;
        const std::vector<std::uint32_t> words{env.code_mem[i * 2], env.code_mem[i * 2 + 1]};
        const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
            pc, pc, load_base, 0x40, count * 8, words);
        REQUIRE(candidate);
        prepared->blocks.push_back({*candidate, ExecuteIncrement, &calls, {}});
    }
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.precompiled_blocks = prepared;
    Dynarmic::A64::Jit jit{config};
    jit.SetPC(first_pc + (count - 1) * 8);
    env.ticks_left = 2;
    REQUIRE_FALSE(jit.Run());
    REQUIRE(calls == 1);
    REQUIRE(jit.GetRegister(0) == 1);
}

TEST_CASE("A64 precompiled entry reinstalls after full clear when code is unchanged", "[a64][hot-block]") {
    A64TestEnv env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {0x91000400, 0x14000000};
    const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1040, 0x1040, 0x1000, 0x40, 0x100, env.code_mem);
    REQUIRE(candidate);
    int calls = 0;
    auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
    prepared->load_base = 0x1000;
    prepared->blocks.push_back({*candidate, ExecuteIncrement, &calls, {}});
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.precompiled_blocks = prepared;
    Dynarmic::A64::Jit jit{config};
    jit.SetPC(0x1040);
    env.ticks_left = 2;
    jit.Run();
    REQUIRE(calls == 1);
    jit.ClearCache();
    jit.SetPC(0x1040);
    env.ticks_left = 2;
    jit.Run();
    REQUIRE(calls == 2);
    REQUIRE(jit.GetRegister(0) == 2);
}

TEST_CASE("A64 full clear revalidates the original load base", "[a64][hot-block]") {
    struct MirroredEnv : A64TestEnv {
        std::optional<std::uint32_t> MemoryReadCode(u64 address) override {
            if (address == 0x2040) return 0x91000400;
            if (address == 0x2044) return 0x14000000;
            return A64TestEnv::MemoryReadCode(address);
        }
    } env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {0x91000400, 0x14000000};
    const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1040, 0x1040, 0x1000, 0x40, 0x100, env.code_mem);
    REQUIRE(candidate);
    int calls = 0;
    auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
    prepared->load_base = 0x1000;
    prepared->blocks.push_back({*candidate, ExecuteIncrement, &calls, {}});
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.precompiled_blocks = prepared;
    Dynarmic::A64::Jit jit{config};
    jit.SetPC(0x1040);
    env.ticks_left = 2;
    jit.Run();
    REQUIRE(calls == 1);

    prepared->load_base = 0x2000;
    env.code_mem[0] = 0x91000800; // Old address now adds two; new base retains original words.
    jit.ClearCache();
    jit.SetPC(0x1040);
    env.ticks_left = 2;
    jit.Run();
    REQUIRE(calls == 1);
    REQUIRE(jit.GetRegister(0) == 3);
}

TEST_CASE("A64 precompiled entry owns its context across full clears", "[a64][hot-block]") {
    A64TestEnv env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {0x91000400, 0x14000000};
    auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1040, 0x1040, 0x1000, 0x40, 0x100, env.code_mem);
    REQUIRE(candidate);
    auto calls = std::make_shared<int>(0);
    std::weak_ptr<int> weak_calls = calls;
    auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
    prepared->load_base = 0x1000;
    prepared->blocks.push_back({*candidate, ExecuteIncrement, calls.get(), calls});
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.precompiled_blocks = prepared;
    Dynarmic::A64::Jit jit{config};
    prepared->blocks.clear();
    config.precompiled_blocks.reset();
    prepared.reset();
    calls.reset();
    REQUIRE_FALSE(weak_calls.expired());

    jit.SetPC(0x1040);
    env.ticks_left = 2;
    jit.Run();
    REQUIRE(*weak_calls.lock() == 1);
    jit.ClearCache();
    jit.SetPC(0x1040);
    env.ticks_left = 2;
    jit.Run();
    REQUIRE(*weak_calls.lock() == 2);
    REQUIRE(jit.GetRegister(0) == 2);
}

TEST_CASE("A64 precompiled entry restores host MXCSR after callback", "[a64][hot-block]") {
    A64TestEnv env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {0x91000400, 0x14000000};
    auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1040, 0x1040, 0x1000, 0x40, 0x100, env.code_mem);
    REQUIRE(candidate);
    int calls = 0;
    auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
    prepared->load_base = 0x1000;
    prepared->blocks.push_back({*candidate, ExecuteWithHostFpChange, &calls, {}});
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.precompiled_blocks = prepared;
    Dynarmic::A64::Jit jit{config};
    jit.SetPC(0x1040);
    env.ticks_left = 2;
    const auto host_mxcsr = _mm_getcsr();
    jit.Run();
    const auto returned_mxcsr = _mm_getcsr();
    _mm_setcsr(host_mxcsr);
    REQUIRE(returned_mxcsr == host_mxcsr);
    REQUIRE(calls == 1);
}
