// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <vector>

#include <Windows.h>
#include <bcrypt.h>
#include <catch2/catch_test_macros.hpp>

#include "dynarmic/backend/x64/llvm_hot_tier_runtime.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/tests/A64/testenv.h"

using namespace Dynarmic;

namespace {

std::array<std::uint8_t, 32> DigestFixture(const std::filesystem::path& path) {
    std::ifstream input{path, std::ios::binary};
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    std::array<std::uint8_t, 32> digest{};
    REQUIRE_FALSE(bytes.empty());
    REQUIRE(BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, bytes.data(), static_cast<ULONG>(bytes.size()),
                       digest.data(), static_cast<ULONG>(digest.size())) >= 0);
    return digest;
}

struct Counted {
    A64::PrecompiledBlock original;
    std::size_t calls{};
};

void CountExecute(A64::Jit& jit, std::int64_t& remaining, void* context) noexcept {
    auto& counted = *static_cast<Counted*>(context);
    ++counted.calls;
    counted.original.execute(jit, remaining, counted.original.context);
}

} // namespace

TEST_CASE("A64 fixed-base AOT DLL executes without runtime ORC", "[a64][aot-pilot]") {
    constexpr std::uint64_t base = 0x1000;
    constexpr std::uint64_t pc = 0x1040;
    constexpr std::array<std::uint32_t, 2> words{0x91000400, 0x17ffffff};
    const std::filesystem::path dll_path{DYNARMIC_AOT_PILOT_DLL_PATH};
    const auto digest = DigestFixture(dll_path);
    A64TestEnv native_env, jit_env;
    for (auto* env : {&native_env, &jit_env}) {
        env->code_mem_start_address = pc;
        env->code_mem.assign(words.begin(), words.end());
    }
    auto candidate = A64::HotBlockCandidate::FromProfile(pc, pc, base, pc - base, 8,
                                                          std::vector<std::uint32_t>{words.begin(), words.end()});
    REQUIRE(candidate);
    A64::UserConfig native_config{}, jit_config{};
    native_config.callbacks = &native_env;
    jit_config.callbacks = &jit_env;
    const auto orc_before = A64::HotTier::RuntimeOrcModuleCount();
    const auto batch = A64::HotTier::LoadFixedBaseIntegerPilot(*candidate, base, native_config,
                                                                dll_path, digest);
    REQUIRE(batch.rejected == 0);
    REQUIRE(batch.blocks->blocks.size() == 1);
    REQUIRE(A64::HotTier::RuntimeOrcModuleCount() == orc_before);
    auto counted = std::make_shared<Counted>(Counted{batch.blocks->blocks.front()});
    auto routed = std::make_shared<A64::PrecompiledBlockSet>(*batch.blocks);
    routed->blocks.front().execute = CountExecute;
    routed->blocks.front().context = counted.get();
    routed->blocks.front().owner = counted;
    native_config.precompiled_blocks = routed;
    A64::Jit native{native_config}, baseline{jit_config};
    for (const auto initial : {0ULL, 1ULL, 0xffffffffffffffffULL, 0x123456789abcdef0ULL}) {
        for (const auto ticks : {1ULL, 2ULL, 3ULL, 8ULL}) {
            native.SetPC(pc);
            baseline.SetPC(pc);
            native.SetRegister(0, initial);
            baseline.SetRegister(0, initial);
            native.SetRegister(7, 0x12345678);
            baseline.SetRegister(7, 0x12345678);
            native.SetSP(0x5678);
            baseline.SetSP(0x5678);
            native.SetPstate(0xa0000000);
            baseline.SetPstate(0xa0000000);
            native.SetFpsr(0x10);
            baseline.SetFpsr(0x10);
            native.SetVector(3, {0x123456789abcdef0, 0xfedcba9876543210});
            baseline.SetVector(3, {0x123456789abcdef0, 0xfedcba9876543210});
            native_env.ticks_left = jit_env.ticks_left = ticks;
            const auto prior_calls = counted->calls;
            REQUIRE(native.Run() == baseline.Run());
            REQUIRE(counted->calls == prior_calls + (ticks + 1) / 2);
            REQUIRE(native.GetRegisters() == baseline.GetRegisters());
            REQUIRE(native.GetRegister(0) == initial + (ticks + 1) / 2);
            REQUIRE(native.GetSP() == baseline.GetSP());
            REQUIRE(native.GetVector(3) == baseline.GetVector(3));
            REQUIRE(native.GetPC() == baseline.GetPC());
            REQUIRE(native.GetPC() == pc);
            REQUIRE(native_env.ticks_left == jit_env.ticks_left);
            REQUIRE(native_env.ticks_left == 0);
            REQUIRE(native.GetPstate() == baseline.GetPstate());
            REQUIRE(native.GetFpsr() == baseline.GetFpsr());
            REQUIRE(native.GetFpcr() == baseline.GetFpcr());
        }
    }
    REQUIRE(A64::HotTier::RuntimeOrcModuleCount() == orc_before);

    auto wrong_digest = digest;
    wrong_digest[0] ^= 0xff;
    const auto wrong = A64::HotTier::LoadFixedBaseIntegerPilot(*candidate, base, native_config,
                                                                dll_path, wrong_digest);
    REQUIRE(wrong.rejected == 1);
    REQUIRE(wrong.blocks->blocks.empty());
    const auto absent = A64::HotTier::LoadFixedBaseIntegerPilot(*candidate, base, native_config,
                                                                 dll_path.parent_path() / "absent-aot-pilot.dll", digest);
    REQUIRE(absent.rejected == 1);
    REQUIRE(absent.blocks->blocks.empty());
    const auto rebased = A64::HotTier::LoadFixedBaseIntegerPilot(*candidate, base + 0x1000,
                                                                  native_config, dll_path, digest);
    REQUIRE(rebased.rejected == 1);
    REQUIRE(rebased.blocks->blocks.empty());
    native_env.code_mem[0] = 0x91000800; // ADD X0,#2, so the recorded candidate is stale.
    const auto stale = A64::HotTier::LoadFixedBaseIntegerPilot(*candidate, base, native_config,
                                                                dll_path, digest);
    REQUIRE(stale.rejected == 1);
    REQUIRE(stale.blocks->blocks.empty());
    native_config.precompiled_blocks = stale.blocks;
    A64::Jit fallback{native_config};
    fallback.SetPC(pc);
    fallback.SetRegister(0, 7);
    native_env.ticks_left = 2;
    REQUIRE(fallback.Run() == HaltReason{});
    REQUIRE(fallback.GetRegister(0) == 9);
    REQUIRE(A64::HotTier::RuntimeOrcModuleCount() == orc_before);
}
