// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>

#include <catch2/catch_test_macros.hpp>

#include "dynarmic/tests/A64/testenv.h"

namespace {

struct NarrowCase {
    u32 instruction;
    u64 input;
    u64 expected;
    bool saturated;
};

constexpr u32 QC = 1u << 27;
constexpr u32 STICKY_INEXACT = 1u << 4;

} // namespace

TEST_CASE("A64 scalar rounded narrowing decodes, rounds and sets QC", "[a64][video_core]") {
    constexpr std::array cases{
        NarrowCase{0x5f0f9c02, 0x00fd, 0x7f, false}, // sqrshrn b2, h0, #1
        NarrowCase{0x5f0f9c02, 0x00ff, 0x7f, true},
        NarrowCase{0x5f0f9c02, 0xfffd, 0xff, false},
        NarrowCase{0x5f1f9c02, 0x0000fffd, 0x7fff, false}, // sqrshrn h2, s0, #1
        NarrowCase{0x5f1f9c02, 0x0001ffff, 0x7fff, true},
        NarrowCase{0x5f3f9c02, 0x00000000fffffffdULL, 0x7fffffff, false},
        NarrowCase{0x5f3f9c02, 0x00000001ffffffffULL, 0x7fffffff, true},
        NarrowCase{0x7f0f9c02, 0x01fd, 0xff, false}, // uqrshrn b2, h0, #1
        NarrowCase{0x7f0f9c02, 0x01ff, 0xff, true},
        NarrowCase{0x7f3f9c02, 0x00000001ffffffffULL, 0xffffffff, true},
        NarrowCase{0x7f0f8c02, 0xffff, 0x00, false}, // sqrshrun b2, h0, #1
        NarrowCase{0x7f0f8c02, 0xfffd, 0x00, true},
        NarrowCase{0x7f0f8c02, 0x01ff, 0xff, true},
    };

    for (const auto& test : cases) {
        A64TestEnv env;
        env.code_mem = {test.instruction, 0xb5ffffe9}; // cbnz x9, start
        Dynarmic::A64::UserConfig config{};
        config.callbacks = &env;
        Dynarmic::A64::Jit jit{config};
        jit.SetVector(0, {test.input, ~u64{0}});
        jit.SetVector(2, {~u64{0}, ~u64{0}});
        jit.SetRegister(9, 0);
        jit.SetPC(0);
        jit.SetFpsr(STICKY_INEXACT);
        env.ticks_left = 2;
        jit.Run();

        INFO("instruction=" << test.instruction << " input=" << test.input);
        REQUIRE(jit.GetVector(2) == Dynarmic::A64::Vector{test.expected, 0});
        REQUIRE(jit.GetFpsr() == (STICKY_INEXACT | (test.saturated ? QC : 0)));
    }
}
