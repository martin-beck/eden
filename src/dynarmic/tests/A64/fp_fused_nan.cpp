// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <cstdint>

#include <catch2/catch_test_macros.hpp>

#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/common/fp/fpsr.h"
#include "dynarmic/common/fp/op/FPMulAdd.h"
#include "dynarmic/tests/A64/testenv.h"

using namespace Dynarmic;

TEST_CASE("A64: x64 fused NaN correction has no diagnostic FP exceptions", "[a64][fp]") {
    constexpr std::array opcodes{
        std::uint32_t{0x1f020c20}, // fmadd s0, s1, s2, s3
        std::uint32_t{0x1f028c20}, // fmsub s0, s1, s2, s3
        std::uint32_t{0x1f420c20}, // fmadd d0, d1, d2, d3
        std::uint32_t{0x1f428c20}, // fmsub d0, d1, d2, d3
    };
    for (std::size_t op = 0; op < opcodes.size(); ++op) {
        A64TestEnv env;
        A64::UserConfig config{};
        config.callbacks = &env;
        env.code_mem = {opcodes[op], 0xb5ffffc4}; // cbnz x4, start
        A64::Jit baseline{config};
        const bool single = op < 2;
        const bool subtract = (op % 2) != 0;
        const auto qnan = single ? 0x7fc00001ULL : 0x7ff8000000000001ULL;
        const auto infinity = single ? 0x7f800000ULL : 0x7ff0000000000000ULL;
        const auto max_finite = single ? 0x7f7fffffULL : 0x7fefffffffffffffULL;
        constexpr std::array cases{
            std::array<int, 2>{0, 0}, // tiny * tiny + QNaN
            std::array<int, 2>{1, 2}, // infinity * zero + QNaN
            std::array<int, 2>{2, 1}, // zero * infinity + QNaN
            std::array<int, 2>{3, 3}, // overflow-sized product + QNaN
        };
        for (std::size_t trial = 0; trial < cases.size() * 2; ++trial) {
            const auto select = [&](int kind) -> std::uint64_t {
                switch (kind) {
                case 0: return 1;
                case 1: return infinity;
                case 2: return 0;
                default: return max_finite;
                }
            };
            const auto lhs = select(cases[trial / 2][0]);
            const auto rhs = select(cases[trial / 2][1]);
            const auto sticky = trial % 2 ? std::uint32_t{0x10} : std::uint32_t{0};
            FP::FPSR expected_fpsr{sticky};
            const auto expected = single ? (subtract ? FP::FPMulSub<std::uint32_t>(static_cast<std::uint32_t>(qnan),
                static_cast<std::uint32_t>(lhs), static_cast<std::uint32_t>(rhs), FP::FPCR{}, expected_fpsr) :
                FP::FPMulAdd<std::uint32_t>(static_cast<std::uint32_t>(qnan), static_cast<std::uint32_t>(lhs),
                static_cast<std::uint32_t>(rhs), FP::FPCR{}, expected_fpsr)) :
                (subtract ? FP::FPMulSub<std::uint64_t>(qnan, lhs, rhs, FP::FPCR{}, expected_fpsr) :
                            FP::FPMulAdd<std::uint64_t>(qnan, lhs, rhs, FP::FPCR{}, expected_fpsr));
            baseline.SetVector(1, {lhs, 0});
            baseline.SetVector(2, {rhs, 0});
            baseline.SetVector(3, {qnan, 0});
            baseline.SetPC(0);
            baseline.SetFpcr(0);
            baseline.SetFpsr(sticky);
            baseline.SetRegister(4, 0);
            env.ticks_left = 2;
            baseline.Run();
            INFO("op=" << op << " trial=" << trial);
            REQUIRE((baseline.GetVector(0)[0] & (single ? 0xffffffffULL : ~std::uint64_t{0})) == expected);
            REQUIRE(baseline.GetFpsr() == expected_fpsr.Value());
        }
    }
}
