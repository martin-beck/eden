// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>

#include <catch2/catch_test_macros.hpp>

#include "dynarmic/tests/A64/testenv.h"

namespace {

using Dynarmic::A64::Vector;

struct MultiplyCase {
    u32 instruction;
    bool wide;
    Vector expected;
};

Vector RunMultiply(u32 instruction, Vector operand1, Vector operand2, Vector accumulator,
                   u32& fpsr) {
    A64TestEnv env;
    env.code_mem = {instruction, 0xb5ffffe9}; // cbnz x9, start
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    Dynarmic::A64::Jit jit{config};
    jit.SetVector(0, operand1);
    jit.SetVector(1, operand2);
    jit.SetVector(2, accumulator);
    jit.SetRegister(9, 0);
    jit.SetPC(0);
    env.ticks_left = 2;
    jit.Run();
    fpsr = jit.GetFpsr();
    return jit.GetVector(2);
}

} // namespace

TEST_CASE("A64 saturating doubling multiply long decodes scalar, vector and indexed forms",
          "[a64][simd]") {
    constexpr std::array cases{
        MultiplyCase{0x5e619002, false, Vector{22, 0}},         // sqdmlal s2, h0, h1
        MultiplyCase{0x5e61b002, false, Vector{0xfffffffe, 0}}, // sqdmlsl s2, h0, h1
        MultiplyCase{0x5e61d002, false, Vector{12, 0}},         // sqdmull s2, h0, h1
        MultiplyCase{0x0e619002, false,
                     Vector{0x0000001600000016, 0x0000001600000016}}, // sqdmlal v2.4s
        MultiplyCase{0x4e619002, false,
                     Vector{0x0000001600000016, 0x0000001600000016}}, // sqdmlal2 v2.4s
        MultiplyCase{0x0f513802, false,
                     Vector{0x0000001600000016, 0x0000001600000016}},  // sqdmlal by h[5]
        MultiplyCase{0x5f417802, false, Vector{0xfffffffe, 0}},        // sqdmlsl s2, h0, v1.h[4]
        MultiplyCase{0x5ea19002, true, Vector{22, 0}},                 // sqdmlal d2, s0, s1
        MultiplyCase{0x5ea1b002, true, Vector{0xfffffffffffffffe, 0}}, // sqdmlsl d2, s0, s1
        MultiplyCase{0x5ea1d002, true, Vector{12, 0}},                 // sqdmull d2, s0, s1
        MultiplyCase{0x0ea1b002, true,
                     Vector{0xfffffffffffffffe, 0xfffffffffffffffe}}, // sqdmlsl v2.2d
        MultiplyCase{0x4fa13002, true, Vector{22, 22}},               // sqdmlal2 v2.2d by s[1]
        MultiplyCase{0x5f813802, true, Vector{22, 0}},                // sqdmlal d2, s0, v1.s[2]
    };

    for (const auto& test : cases) {
        const Vector operand1 = test.wide ? Vector{0x0000000200000002, 0x0000000200000002}
                                          : Vector{0x0002000200020002, 0x0002000200020002};
        const Vector operand2 = test.wide ? Vector{0x0000000300000003, 0x0000000300000003}
                                          : Vector{0x0003000300030003, 0x0003000300030003};
        const Vector accumulator =
            test.wide ? Vector{10, 10} : Vector{0x0000000a0000000a, 0x0000000a0000000a};
        u32 fpsr = 0;
        const Vector result = RunMultiply(test.instruction, operand1, operand2, accumulator, fpsr);
        INFO("instruction=" << test.instruction);
        REQUIRE(result == test.expected);
        REQUIRE(fpsr == 0);
    }
}

TEST_CASE("A64 saturating doubling multiply long sets QC for product saturation", "[a64][simd]") {
    const Vector operand{0x8000800080008000, 0x8000800080008000};
    u32 fpsr = 0;
    const Vector result = RunMultiply(0x0e619002, operand, operand, {0, 0}, fpsr);
    REQUIRE(result == Vector{0x7fffffff7fffffff, 0x7fffffff7fffffff});
    REQUIRE((fpsr & (1u << 27)) != 0);
}

TEST_CASE("A64 saturating doubling multiply long selects upper and indexed lanes", "[a64][simd]") {
    u32 fpsr = 0;
    const Vector upper = RunMultiply(0x4e619002, {0x0002000200020002, 0x0004000400040004},
                                     {0x0003000300030003, 0x0005000500050005},
                                     {0x0000000a0000000a, 0x0000000a0000000a}, fpsr);
    REQUIRE(upper == Vector{0x0000003200000032, 0x0000003200000032});
    REQUIRE(fpsr == 0);

    const Vector indexed = RunMultiply(0x0f513802, {0x0002000200020002, 0x0002000200020002},
                                       {0x0003000300030003, 0x0003000300070003},
                                       {0x0000000a0000000a, 0x0000000a0000000a}, fpsr);
    REQUIRE(indexed == Vector{0x0000002600000026, 0x0000002600000026});
    REQUIRE(fpsr == 0);

    const Vector scalar = RunMultiply(0x5f417802, {2, 0}, {0x0003000300030003, 0x0003000300030007},
                                      {10, ~u64{0}}, fpsr);
    REQUIRE(scalar == Vector{0xffffffee, 0});
    REQUIRE(fpsr == 0);

    const Vector wide = RunMultiply(0x4fa13002, {0x0000000200000002, 0x0000000400000004},
                                    {0x0000000700000003, 0x0000000300000003}, {10, 10}, fpsr);
    REQUIRE(wide == Vector{66, 66});
    REQUIRE(fpsr == 0);
}

TEST_CASE("A64 saturating doubling multiply long sets QC at each saturation stage", "[a64][simd]") {
    u32 fpsr = 0;
    const Vector accumulate = RunMultiply(0x5e619002, {0x7fff, 0}, {1, 0}, {0x7ffffffe, 0}, fpsr);
    REQUIRE(accumulate == Vector{0x7fffffff, 0});
    REQUIRE((fpsr & (1u << 27)) != 0);

    const Vector product = RunMultiply(0x5e619002, {0x8000, 0}, {0x8000, 0}, {0xfffffff6, 0}, fpsr);
    REQUIRE(product == Vector{0x7ffffff5, 0});
    REQUIRE((fpsr & (1u << 27)) != 0);
}
