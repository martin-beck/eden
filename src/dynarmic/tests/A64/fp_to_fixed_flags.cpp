// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <bit>
#include <cstdint>
#include <random>
#include <utility>

#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>

#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/common/fp/fpsr.h"
#include "dynarmic/common/fp/op/FPToFixed.h"
#include "dynarmic/tests/A64/testenv.h"

using namespace Dynarmic;

TEST_CASE("A64: x64 double-to-unsigned-word agrees with software FP model", "[a64][fp]") {
    A64TestEnv env;
    A64::UserConfig config{};
    config.callbacks = &env;
    env.code_mem = {
        0x1e790020, // fcvtzu w0, d1
        0x1e710062, // fcvtmu w2, d3
        0x1e59c0a4, // fcvtzu w4, d5, #16
        0xb5ffffa9, // cbnz x9, start
    };
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::bit_cast<std::uint64_t>(0.5), std::bit_cast<std::uint64_t>(1.5),
        std::bit_cast<std::uint64_t>(4294967295.0),
        std::bit_cast<std::uint64_t>(4294967295.5),
        std::bit_cast<std::uint64_t>(4294967296.0),
        std::bit_cast<std::uint64_t>(2147483648.0),
        std::bit_cast<std::uint64_t>(-0.5), std::bit_cast<std::uint64_t>(-1.0),
        std::bit_cast<std::uint64_t>(-1.5),
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0x7ff0000000000001ULL},
        std::uint64_t{0xfff8000000000001ULL},
    };
    constexpr std::array fpcr_modes{
        std::uint32_t{0}, std::uint32_t{1} << 24,
        std::uint32_t{1} << 25, (std::uint32_t{1} << 24) | (std::uint32_t{1} << 25),
    };
    std::mt19937_64 random{0xf2f32d64};
    const auto matrix_size = patterns.size() * patterns.size() * fpcr_modes.size();
    for (std::size_t trial = 0; trial < matrix_size + 512; ++trial) {
        const auto lhs = trial < matrix_size ? patterns[trial % patterns.size()] : random();
        const auto rhs = trial < matrix_size ? patterns[(trial / patterns.size()) % patterns.size()] : random();
        const auto scaled = trial < matrix_size ? patterns[(trial / (patterns.size() * fpcr_modes.size())) % patterns.size()] : random();
        const auto fpcr = fpcr_modes[(trial / (patterns.size() * patterns.size())) % fpcr_modes.size()];
        const auto sticky = trial % 5 == 0 ? std::uint32_t{0x10} : std::uint32_t{0};
        FP::FPSR expected_fpsr{sticky};
        const auto expected0 = FP::FPToFixed<std::uint64_t>(32, lhs, 0, true,
            FP::FPCR{fpcr}, FP::RoundingMode::TowardsZero, expected_fpsr);
        const auto expected2 = FP::FPToFixed<std::uint64_t>(32, rhs, 0, true,
            FP::FPCR{fpcr}, FP::RoundingMode::TowardsMinusInfinity, expected_fpsr);
        const auto expected4 = FP::FPToFixed<std::uint64_t>(32, scaled, 16, true,
            FP::FPCR{fpcr}, FP::RoundingMode::TowardsZero, expected_fpsr);
        baseline.SetVector(1, {lhs, 0});
        baseline.SetVector(3, {rhs, 0});
        baseline.SetVector(5, {scaled, 0});
        baseline.SetRegister(9, 0);
        baseline.SetPC(0);
        baseline.SetFpcr(fpcr);
        baseline.SetFpsr(sticky);
        env.ticks_left = 4;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << fpcr);
        REQUIRE(baseline.GetRegister(0) == expected0);
        REQUIRE(baseline.GetRegister(2) == expected2);
        REQUIRE(baseline.GetRegister(4) == expected4);
        REQUIRE(baseline.GetFpsr() == expected_fpsr.Value());
    }
}

TEST_CASE("A64: x64 unsigned word conversion preserves inexact at saturation boundary", "[a64][fp]") {
    A64TestEnv env;
    A64::UserConfig config{};
    config.callbacks = &env;
    env.code_mem = {0x1e790020, 0xb5ffffe9}; // fcvtzu w0, d1; cbnz x9, start
    A64::Jit baseline{config};
    baseline.SetVector(1, {std::bit_cast<std::uint64_t>(4294967295.5), 0});
    baseline.SetRegister(9, 0);
    baseline.SetPC(0);
    baseline.SetFpcr(0);
    baseline.SetFpsr(0);
    env.ticks_left = 2;
    baseline.Run();
    REQUIRE(baseline.GetRegister(0) == 0xffffffffULL);
    REQUIRE(baseline.GetFpsr() == 0x10);
}

TEST_CASE("A64: x64 signed single-to-word truncation flags agree with software FP model", "[a64][fp]") {
    A64TestEnv env;
    A64::UserConfig config{};
    config.callbacks = &env;
    std::mt19937 random{0xfc72032};
    for (const std::uint32_t scale : {0U, 1U, 3U, 16U, 32U}) {
        const std::uint32_t threshold = 0x4f000000U - (scale << 23); // 2^(31 - scale).
        const std::array<std::pair<std::uint32_t, bool>, 21> patterns{{
            {0, false}, {0x80000000U, false}, {1, false}, {0x80000001U, false},
            {0x3f800000U, false}, {0x3fc00000U, false}, {0xbf800000U, false},
            {threshold - 1, false}, {threshold, true}, {threshold + 1, true},
            {0x80000000U | (threshold - 1), false}, {0x80000000U | threshold, false},
            {0x80000000U | (threshold + 1), true},
            {0x7f800000U, true}, {0xff800000U, true},
            {0x7fc00001U, true}, {0xffc00001U, true},
            {0x7f800001U, true}, {0xff800001U, true},
            {0x7f7fffffU, true}, {0xff7fffffU, true},
        }};
        const std::uint32_t conversion = scale == 0 ? 0x1e380020U :
            0x1e188020U | ((32 - scale) << 10); // fcvtzs w0, s1[, #scale]
        env.code_mem = {conversion, 0xb5ffffe9}; // cbnz x9, start
        A64::Jit jit{config};
        for (std::uint32_t mode = 0; mode < 16; ++mode) {
            const std::uint32_t fpcr = ((mode % 4) << 22) |
                (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
            for (std::size_t trial = 0; trial < patterns.size() + 64; ++trial) {
                const std::uint32_t input = trial < patterns.size() ? patterns[trial].first : random();
                FP::FPSR expected_fpsr{0};
                const auto expected = FP::FPToFixed<std::uint32_t>(32, input, scale, false,
                    FP::FPCR{fpcr}, FP::RoundingMode::TowardsZero, expected_fpsr);
                jit.SetVector(1, {input, 0x123456789abcdef0ULL});
                jit.SetRegister(0, 0xfeedfacecafebabeULL);
                jit.SetRegister(9, 0);
                jit.SetPC(0);
                jit.SetFpcr(fpcr);
                jit.SetFpsr(0);
                env.ticks_left = 2;
                jit.Run();
                INFO("scale=" << scale << " mode=" << mode << " input=0x" << std::hex << input);
                if (trial >= 7 && trial < patterns.size()) {
                    REQUIRE((expected_fpsr.Value() & 1) == static_cast<std::uint32_t>(patterns[trial].second));
                }
                REQUIRE(jit.GetRegister(0) == expected);
                REQUIRE((jit.GetFpsr() & 1) == (expected_fpsr.Value() & 1));
                REQUIRE(jit.GetPC() == 8);
                REQUIRE(env.ticks_left == 0);
            }
        }
    }
}

TEST_CASE("A64: double-to-unsigned-word linked loop benchmark", "[a64][fp][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    config.callbacks = &env;
    env.code_mem = {
        0x1e790020, // fcvtzu w0, d1
        0xd1000442, // sub x2, x2, #1
        0xb5ffffc2, // cbnz x2, start
    };
    constexpr std::uint64_t iterations = 10'000'000;
    constexpr auto input = std::bit_cast<std::uint64_t>(12345.5);
    auto run = [&](A64::Jit& jit) {
        jit.SetVector(1, {input, 0});
        jit.SetRegister(2, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 3;
        jit.Run();
        return jit.GetRegister(0);
    };
    A64::Jit warmed{config};
    REQUIRE(run(warmed) == 12345);
    REQUIRE(warmed.GetRegister(2) == 0);
    REQUIRE(warmed.GetPC() == 12);
    REQUIRE(env.ticks_left == 0);
    REQUIRE(warmed.GetFpsr() == 0x10);
    BENCHMARK("warmed x64 unsigned word conversion") {
        return run(warmed);
    };
    BENCHMARK("fresh JIT plus first unsigned word conversion run") {
        A64::Jit fresh{config};
        return run(fresh);
    };
}
