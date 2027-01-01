// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>

#include <catch2/catch_test_macros.hpp>

#include "dynarmic/tests/A64/testenv.h"

namespace {

struct RoundCase {
    u32 instruction;
    u32 fpcr;
    u32 expected;
    bool exact;
};

constexpr u32 FRINTN = 0x4e218802; // frintn v2.4s, v0.4s
constexpr u32 FRINTI = 0x6ea19802; // frinti v2.4s, v0.4s
constexpr u32 FRINTX = 0x6e219802; // frintx v2.4s, v0.4s

} // namespace

TEST_CASE("A64 vector FRINT suppresses inexact unless exact is requested", "[a64][fp]") {
    constexpr std::array cases{
        RoundCase{FRINTN, 0, 0x40000000, false},
        RoundCase{FRINTN, 2u << 22, 0x40000000, false},
        RoundCase{FRINTI, 0, 0x40000000, false},
        RoundCase{FRINTI, 1u << 22, 0x40000000, false},
        RoundCase{FRINTI, 2u << 22, 0x3f800000, false},
        RoundCase{FRINTI, 3u << 22, 0x3f800000, false},
        RoundCase{FRINTX, 0, 0x40000000, true},
    };

    for (const auto& test : cases) {
        for (const u32 sticky : {0u, 1u, 0x10u}) {
            A64TestEnv env;
            env.code_mem = {test.instruction, 0xb5ffffe9}; // cbnz x9, start
            Dynarmic::A64::UserConfig config{};
            config.callbacks = &env;
            Dynarmic::A64::Jit jit{config};
            jit.SetVector(0, {0x3fc000003fc00000, 0x3fc000003fc00000});
            jit.SetVector(2, {0, 0});
            jit.SetFpcr(test.fpcr);
            jit.SetFpsr(sticky);
            jit.SetRegister(9, 0);
            jit.SetPC(0);
            env.ticks_left = 2;
            jit.Run();

            const u64 packed = static_cast<u64>(test.expected) << 32 | test.expected;
            INFO("instruction=" << test.instruction << " fpcr=" << test.fpcr
                                << " sticky=" << sticky);
            REQUIRE(jit.GetVector(2) == Dynarmic::A64::Vector{packed, packed});
            REQUIRE(jit.GetFpsr() == (sticky | (test.exact ? 0x10u : 0u)));
        }
    }
}

TEST_CASE("A64 vector FRINT double lanes preserve preexisting inexact", "[a64][fp]") {
    for (const u32 instruction : {0x4e618802u, 0x6ee19802u}) { // frintn/frinti v2.2d, v0.2d
        for (const u32 sticky : {0u, 0x10u}) {
            A64TestEnv env;
            env.code_mem = {instruction, 0xb5ffffe9};
            Dynarmic::A64::UserConfig config{};
            config.callbacks = &env;
            Dynarmic::A64::Jit jit{config};
            jit.SetVector(0, {0x3ff8000000000000, 0x3ff8000000000000});
            jit.SetFpsr(sticky);
            jit.SetRegister(9, 0);
            jit.SetPC(0);
            env.ticks_left = 2;
            jit.Run();

            INFO("instruction=" << instruction << " sticky=" << sticky);
            REQUIRE(jit.GetVector(2) ==
                    Dynarmic::A64::Vector{0x4000000000000000, 0x4000000000000000});
            REQUIRE(jit.GetFpsr() == sticky);
        }
    }
}
