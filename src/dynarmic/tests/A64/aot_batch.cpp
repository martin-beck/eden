// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

#include <Windows.h>
#include <bcrypt.h>
#include <catch2/catch_test_macros.hpp>

#include "dynarmic/backend/x64/aot_batch_fixture.h"
#include "dynarmic/backend/x64/llvm_hot_tier.h"
#include "dynarmic/backend/x64/llvm_hot_tier_runtime.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/tests/A64/testenv.h"

namespace Batch = Dynarmic::A64::HotTier::BatchPilot;

namespace {
std::array<std::uint8_t, 32> Hash(const std::uint8_t* bytes, std::size_t count) {
    std::array<std::uint8_t, 32> hash{};
    REQUIRE(BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0,
                       const_cast<std::uint8_t*>(bytes), static_cast<ULONG>(count),
                       hash.data(), static_cast<ULONG>(hash.size())) >= 0);
    return hash;
}

std::array<std::uint8_t, 32> CodeHash(const Batch::Spec& spec) {
    std::array<std::uint8_t, 16> bytes{};
    for (std::size_t i = 0; i < spec.count; ++i) {
        for (std::size_t j = 0; j < 4; ++j) {
            bytes[i * 4 + j] = static_cast<std::uint8_t>(spec.words[i] >> (j * 8));
        }
    }
    return Hash(bytes.data(), spec.count * 4);
}

bool Matches(const Batch::Metadata& metadata, const Batch::Spec& spec) {
    const Batch::Metadata expected_prefix{Batch::magic, Batch::version, Batch::base,
        spec.pc, spec.rank, spec.count, spec.executions, sizeof(ProbeState), Batch::blocks.size(), Batch::manifest_fnv};
    for (std::size_t i = 0; i < 10; ++i) {
        if (metadata[i] != expected_prefix[i]) return false;
    }
    const auto hash = CodeHash(spec);
    for (std::size_t i = 0; i < hash.size(); ++i) {
        if (static_cast<std::uint8_t>(metadata[10 + i / 8] >> ((i % 8) * 8)) != hash[i]) return false;
    }
    return true;
}

std::uint64_t Next(std::uint64_t& seed) {
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    return seed;
}

void Seed(ProbeState& state, Dynarmic::A64::Jit& jit, const Batch::Spec& spec,
          std::uint64_t seed, std::size_t trial) {
    state.pc = spec.pc;
    state.ticks = spec.count;
    state.sp = Next(seed);
    state.nzcv = (trial % 16) * 0x10000000ULL;
    state.fpcr = 0;
    state.fpsr = Next(seed) & 0x9f;
    jit.SetPC(state.pc);
    jit.SetSP(state.sp);
    jit.SetPstate(static_cast<std::uint32_t>(state.nzcv));
    jit.SetFpcr(0);
    jit.SetFpsr(static_cast<std::uint32_t>(state.fpsr));
    for (std::size_t i = 0; i < 31; ++i) {
        state.reg[i] = Next(seed);
        jit.SetRegister(i, state.reg[i]);
    }
    const auto set_reg = [&](std::size_t index, std::uint64_t value) {
        state.reg[index] = value;
        jit.SetRegister(index, value);
    };
    // Both sides and equality, including W/X boundaries, for every compare.
    if (trial < 8) {
        const std::array<std::uint64_t, 8> edges{0, 1, 4, 5, 0x7fffffff,
                                                 0xffffffff, 0x8000000000000000ULL, UINT64_MAX};
        set_reg(1, edges[trial]);
    }
    if (trial < 12) {
        const auto pattern = trial % 3;
        const auto other = pattern == 0 ? 8ULL : pattern == 1 ? 7ULL : 9ULL;
        switch (spec.rank) {
        case 19: set_reg(1, 8); set_reg(2, other + 4); break;
        case 56: set_reg(30, 8); set_reg(19, pattern == 0 ? 24 : pattern == 1 ? 23 : 25); break;
        case 124: set_reg(1, pattern == 0 ? 4 : pattern == 1 ? 3 : 5); break;
        case 139: set_reg(10, pattern == 0 ? 3 : pattern == 1 ? 2 : 4); break;
        case 141: set_reg(25, 8); set_reg(21, other); break;
        case 230: set_reg(26, 8); set_reg(19, other); break;
        default: break;
        }
    }
    for (std::size_t i = 0; i < 32; ++i) {
        state.vector[i] = {Next(seed), Next(seed)};
        jit.SetVector(i, state.vector[i]);
    }
}
} // namespace

TEST_CASE("A64 pinned integer batch exports match Dynarmic JIT", "[a64][aot-batch]") {
    const std::filesystem::path dll{DYNARMIC_AOT_BATCH_DLL_PATH};
    const std::filesystem::path hash_file{DYNARMIC_AOT_BATCH_HASH_PATH};
    std::ifstream input{dll, std::ios::binary};
    const std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
    REQUIRE_FALSE(bytes.empty());
    REQUIRE(bytes.size() < 8 * 1024 * 1024);
    const auto digest = Hash(bytes.data(), bytes.size());
    std::ifstream sidecar{hash_file};
    std::string hex, filename, extra;
    REQUIRE(static_cast<bool>(sidecar >> hex >> filename));
    REQUIRE(filename == "amberlith_batch_v1.dll");
    REQUIRE(hex.size() == 64);
    REQUIRE_FALSE(static_cast<bool>(sidecar >> extra));
    for (std::size_t i = 0; i < digest.size(); ++i) {
        unsigned value{};
        const auto [end, error] = std::from_chars(hex.data() + i * 2, hex.data() + i * 2 + 2, value, 16);
        REQUIRE(error == std::errc{});
        REQUIRE(end == hex.data() + i * 2 + 2);
        REQUIRE(value == digest[i]);
    }
    const auto module = LoadLibraryExW(dll.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR);
    REQUIRE(module != nullptr);
    struct Unload { HMODULE module; ~Unload() { FreeLibrary(module); } } unload{module};
    const auto orc_before = Dynarmic::A64::HotTier::RuntimeOrcModuleCount();

    for (const auto& spec : Batch::blocks) {
        INFO("rank=" << spec.rank << " pc=" << spec.pc);
        const auto* metadata = reinterpret_cast<const Batch::Metadata*>(GetProcAddress(module, spec.metadata));
        const auto entry = reinterpret_cast<void (*)(ProbeState*)>(GetProcAddress(module, spec.entry));
        REQUIRE(metadata != nullptr);
        REQUIRE(entry != nullptr);
        REQUIRE(Matches(*metadata, spec));
        auto wrong = *metadata;
        wrong[2] ^= 0x1000; // wrong base
        REQUIRE_FALSE(Matches(wrong, spec));
        wrong = *metadata;
        wrong[10] ^= 1; // changed code bytes
        REQUIRE_FALSE(Matches(wrong, spec));
        A64TestEnv env;
        env.code_mem_start_address = spec.pc;
        env.code_mem.assign(spec.words.begin(), spec.words.begin() + spec.count);
        Dynarmic::A64::UserConfig config{};
        config.callbacks = &env;
        Dynarmic::A64::Jit jit{config};
        std::uint64_t random = 0x1d0eafb3c4796285ULL ^ spec.pc;
        std::set<std::uint64_t> exits;
        for (std::size_t trial = 0; trial < 72; ++trial) {
            ProbeState state{};
            Seed(state, jit, spec, Next(random), trial);
            env.ticks_left = spec.count;
            entry(&state);
            INFO("trial=" << trial);
            REQUIRE(jit.Run() == Dynarmic::HaltReason{});
            REQUIRE(state.reg == jit.GetRegisters());
            REQUIRE(state.pc == jit.GetPC());
            exits.insert(state.pc);
            REQUIRE(state.sp == jit.GetSP());
            REQUIRE(state.nzcv == jit.GetPstate());
            REQUIRE(state.fpsr == jit.GetFpsr());
            REQUIRE(state.fpcr == jit.GetFpcr());
            REQUIRE(state.vector == jit.GetVectors());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.consumed_cycles == spec.count);
            REQUIRE_FALSE(env.code_mem_modified_by_guest);
            REQUIRE(env.modified_memory.empty());
        }
        REQUIRE(exits.size() == (spec.rank == 213 ? 1 : 2));
    }
    REQUIRE(Dynarmic::A64::HotTier::RuntimeOrcModuleCount() == orc_before);
}
