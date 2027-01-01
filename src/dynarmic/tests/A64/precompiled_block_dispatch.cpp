// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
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

void ExecuteToJit(Dynarmic::A64::Jit& jit, std::int64_t& remaining, void* context) noexcept {
    ++*static_cast<int*>(context);
    jit.SetRegister(0, jit.GetRegister(0) + 1);
    jit.SetPC(0x1048);
    remaining -= 2;
}

struct ScopedLinkExperiment {
    std::optional<std::string> previous;

    ScopedLinkExperiment() {
        if (const char* value = std::getenv("EDEN_A64_PRECOMPILED_LINK_EXPERIMENT")) previous = value;
        Set("1");
    }
    ~ScopedLinkExperiment() { Set(previous ? previous->c_str() : ""); }

    static void Set(const char* value) {
#ifdef _WIN32
        _putenv_s("EDEN_A64_PRECOMPILED_LINK_EXPERIMENT", value);
#else
        if (*value) setenv("EDEN_A64_PRECOMPILED_LINK_EXPERIMENT", value, 1);
        else unsetenv("EDEN_A64_PRECOMPILED_LINK_EXPERIMENT");
#endif
    }
};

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

TEST_CASE("A64 opt-in linked dispatch revokes prepared and JIT targets", "[a64][hot-block]") {
    ScopedLinkExperiment experiment;
    A64TestEnv env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {
        0x91000400, 0x14000001, // ADD X0, X0, #1; B 0x1048 (prepared)
        0x91000421, 0x14000001, // ADD X1, X1, #1; B 0x1050 (JIT linked)
        0xd61f0040,             // BR X2 to 0x1040 (JIT fast dispatch)
    };
    const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1040, 0x1040, 0x1000, 0x40, 0x20, {env.code_mem[0], env.code_mem[1]});
    REQUIRE(candidate);
    int calls = 0;
    auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
    prepared->load_base = 0x1000;
    prepared->blocks.push_back({*candidate, ExecuteToJit, &calls, {}});
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.precompiled_blocks = prepared;
    Dynarmic::A64::Jit jit{config};
    jit.SetRegister(2, 0x1040);

    auto run = [&] {
        jit.SetPC(0x1040);
        env.ticks_left = 10;
        REQUIRE_FALSE(jit.Run());
        REQUIRE(env.ticks_left == 0);
        REQUIRE(jit.GetPC() == 0x1040);
    };
    run();
    run(); // The indirect JIT-to-prepared edge can now hit fast dispatch's cached stub.
    REQUIRE(calls == 4);
    REQUIRE(jit.GetRegister(0) == 4);
    REQUIRE(jit.GetRegister(1) == 4);

    env.code_mem[2] = 0x91000c21; // JIT target now adds three.
    jit.InvalidateCacheRange(0x1048, 4);
    run();
    REQUIRE(calls == 6);
    REQUIRE(jit.GetRegister(1) == 10);

    env.code_mem[0] = 0x91000800; // Prepared target now adds two.
    jit.InvalidateCacheRange(0x1040, 4);
    run();
    REQUIRE(calls == 6); // No cached fast-dispatch entry may call the revoked stub.
    REQUIRE(jit.GetRegister(0) == 10);
    REQUIRE(jit.GetRegister(1) == 16);

    jit.ClearCache(); // Changed code must not reinstall the prepared entry.
    run();
    REQUIRE(calls == 6);
    REQUIRE(jit.GetRegister(0) == 14);

    env.code_mem[0] = 0x91000400;
    env.code_mem[2] = 0x91000421;
    jit.ClearCache();
    run();
    REQUIRE(calls == 8);
    REQUIRE(jit.GetRegister(0) == 16);
    REQUIRE(jit.GetRegister(1) == 24);
}
