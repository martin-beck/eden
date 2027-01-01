// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "dynarmic/tests/A64/testenv.h"

TEST_CASE("A64 vector reciprocal square root estimate preserves FPSR on normal inputs",
          "[a64][fp]") {
    for (const u32 sticky : {0u, 1u, 0x10u}) {
        A64TestEnv env;
        env.code_mem = {0x6ea1d802, 0xb5ffffe9}; // frsqrte v2.4s, v0.4s; cbnz x9, start
        Dynarmic::A64::UserConfig config{};
        config.callbacks = &env;
        Dynarmic::A64::Jit jit{config};
        jit.SetVector(0, {0x3f8000003f800000, 0x3f8000003f800000});
        jit.SetFpsr(sticky);
        jit.SetRegister(9, 0);
        jit.SetPC(0);
        env.ticks_left = 2;
        jit.Run();

        INFO("initial FPSR=" << sticky);
        REQUIRE(jit.GetVector(2) == Dynarmic::A64::Vector{0x3f7f80003f7f8000, 0x3f7f80003f7f8000});
        REQUIRE(jit.GetFpsr() == sticky);
    }
}

TEST_CASE("A64 vector reciprocal square root estimate preserves FPSR for double lanes",
          "[a64][fp]") {
    A64TestEnv env;
    env.code_mem = {0x6ee1d802, 0xb5ffffe9}; // frsqrte v2.2d, v0.2d; cbnz x9, start
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    Dynarmic::A64::Jit jit{config};
    jit.SetVector(0, {0x3ff0000000000000, 0x3ff0000000000000});
    jit.SetFpsr(1);
    jit.SetRegister(9, 0);
    jit.SetPC(0);
    env.ticks_left = 2;
    jit.Run();

    REQUIRE(jit.GetVector(2) == Dynarmic::A64::Vector{0x3feff00000000000, 0x3feff00000000000});
    REQUIRE(jit.GetFpsr() == 1);
}

TEST_CASE("A64 vector reciprocal square root estimate zero fallback raises divide by zero",
          "[a64][fp]") {
    A64TestEnv env;
    env.code_mem = {0x6ea1d802, 0xb5ffffe9}; // frsqrte v2.4s, v0.4s; cbnz x9, start
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    Dynarmic::A64::Jit jit{config};
    jit.SetVector(0, {0, 0});
    jit.SetRegister(9, 0);
    jit.SetPC(0);
    env.ticks_left = 2;
    jit.Run();

    REQUIRE(jit.GetVector(2) == Dynarmic::A64::Vector{0x7f8000007f800000, 0x7f8000007f800000});
    REQUIRE(jit.GetFpsr() == 2);
}
