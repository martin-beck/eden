// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "dynarmic/interface/A64/hot_block_manifest.h"
#include "dynarmic/tests/A64/testenv.h"

namespace {

struct CodeEnv final : A64TestEnv {
    std::optional<std::uint32_t> MemoryReadCode(std::uint64_t address) override {
        if (!IsInCodeMem(address)) {
            return std::nullopt;
        }
        return A64TestEnv::MemoryReadCode(address);
    }
};

}  // namespace

TEST_CASE("A64 hot block candidate validates relocated code and FPCR descriptor", "[a64][hot-block]") {
    constexpr std::uint64_t recorded_base = 0x80171000;
    constexpr std::uint64_t recorded_pc = recorded_base + 0x80;
    constexpr std::uint32_t fpcr = 1U << 24;
    const Dynarmic::A64::LocationDescriptor recorded{recorded_pc, Dynarmic::FP::FPCR{fpcr}};
    const std::vector<std::uint32_t> words{0x91000400, 0x7100041f, 0x54ffffa1};
    const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        recorded_pc, recorded.UniqueHash(), recorded_base, 0x40, 0x100, words);
    REQUIRE(candidate);
    REQUIRE(candidate->ImageOffset() == 0x80);

    CodeEnv env;
    constexpr std::uint64_t new_base = 0x90000000;
    env.code_mem_start_address = new_base + 0x80;
    env.code_mem = words;
    const auto location = candidate->Validate(env, new_base);
    REQUIRE(location);
    REQUIRE(location->PC() == new_base + 0x80);
    REQUIRE(location->FPCR().Value() == fpcr);
    REQUIRE_FALSE(location->SingleStepping());

    env.code_mem[1] ^= 1;
    REQUIRE_FALSE(candidate->Validate(env, new_base));
    env.code_mem[1] ^= 1;
    env.code_mem.pop_back();
    REQUIRE_FALSE(candidate->Validate(env, new_base));
    REQUIRE_FALSE(candidate->Validate(env, new_base + 0x1000));
}

TEST_CASE("A64 hot block candidate rejects malformed spans and descriptors", "[a64][hot-block]") {
    using Dynarmic::A64::HotBlockCandidate;
    constexpr std::uint64_t base = 0x80000000;
    const std::vector<std::uint32_t> words{0x91000400, 0x14000000};
    REQUIRE_FALSE(HotBlockCandidate::FromProfile(base + 0x40, base + 0x40, base, 0x40, 4, words));
    REQUIRE_FALSE(HotBlockCandidate::FromProfile(base + 0x3c, base + 0x3c, base, 0x40, 0x80, words));
    REQUIRE_FALSE(HotBlockCandidate::FromProfile(base - 4, base - 4, base, 0x40, 0x80, words));
    REQUIRE_FALSE(HotBlockCandidate::FromProfile(base + 0x40, base + 0x44, base, 0x40, 0x80, words));
    REQUIRE_FALSE(HotBlockCandidate::FromProfile(base + 0x40, base + 0x40 | (1ULL << 57),
                                                 base, 0x40, 0x80, words));
    REQUIRE_FALSE(HotBlockCandidate::FromProfile(base + 0x41, base + 0x41, base, 0x40, 0x80, words));
    REQUIRE_FALSE(HotBlockCandidate::FromProfile(base + 0x40, base + 0x40, base, 0x40, 0x80, {}));
    REQUIRE_FALSE(HotBlockCandidate::FromProfile(base + 0x40, base + 0x40, base, 0x40, 0x1000,
                                                 std::vector<std::uint32_t>(1025)));

    const auto candidate = HotBlockCandidate::FromProfile(base + 0x40, base + 0x40,
                                                           base, 0x40, 0x80, words);
    REQUIRE(candidate);
    CodeEnv env;
    env.code_mem_start_address = base + 0x40;
    env.code_mem = words;
    REQUIRE(candidate->Validate(env, base));
    REQUIRE_FALSE(candidate->Validate(env, std::numeric_limits<std::uint64_t>::max() - 0x40));
    REQUIRE_FALSE(candidate->Validate(env, 1ULL << 56));
    REQUIRE_FALSE(candidate->Validate(env, base + 1));
}
