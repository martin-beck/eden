// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>

#include <catch2/catch_test_macros.hpp>

#include "dynarmic/tests/A64/testenv.h"

namespace {

using Dynarmic::A64::Vector;

struct ShiftCase {
    u32 instruction;
    Vector value;
    Vector shift;
    Vector expected;
    bool qc;
};

Vector RunShift(u32 instruction, Vector value, Vector shift, u32& fpsr) {
    A64TestEnv env;
    env.code_mem = {instruction, 0xb5ffffe9}; // cbnz x9, start
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    Dynarmic::A64::Jit jit{config};
    jit.SetVector(0, value);
    jit.SetVector(1, shift);
    jit.SetVector(2, {~u64{0}, ~u64{0}});
    jit.SetRegister(9, 0);
    jit.SetPC(0);
    env.ticks_left = 2;
    jit.Run();
    fpsr = jit.GetFpsr();
    return jit.GetVector(2);
}

} // namespace

TEST_CASE("A64 saturating rounding shift handles mixed lanes and QC", "[a64][simd]") {
    constexpr std::array cases{
        ShiftCase{0x4e215c02,
                  {0x000000000580037f, 0x000000000580037f},
                  {0x00000000fe01ff01, 0x00000000fe01ff01},
                  {0x000000000180027f, 0x000000000180027f},
                  true},
        ShiftCase{0x6e215c02,
                  {0x000000000580037f, 0x000000000580037f},
                  {0x00000000fe01ff01, 0x00000000fe01ff01},
                  {0x0000000001ff02fe, 0x0000000001ff02fe},
                  true},
        ShiftCase{0x4e615c02,
                  {0x0001000340007fff, 0x0001000340007fff},
                  {0xffffffff00010001, 0xffffffff00010001},
                  {0x000100027fff7fff, 0x000100027fff7fff},
                  true},
        ShiftCase{0x6e615c02,
                  {0x0001000340007fff, 0x0001000340007fff},
                  {0xffffffff00010001, 0xffffffff00010001},
                  {0x000100028000fffe, 0x000100028000fffe},
                  false},
        ShiftCase{0x4ea15c02,
                  {0x000000037fffffff, 0x0000000580000000},
                  {0xffffffff00000001, 0xfffffffe00000001},
                  {0x000000027fffffff, 0x0000000180000000},
                  true},
        ShiftCase{0x6ea15c02,
                  {0x000000037fffffff, 0x0000000580000000},
                  {0xffffffff00000001, 0xfffffffe00000001},
                  {0x00000002fffffffe, 0x00000001ffffffff},
                  true},
        ShiftCase{0x4ee15c02, {0x7fffffffffffffff, 3}, {1, ~u64{0}}, {0x7fffffffffffffff, 2}, true},
        ShiftCase{
            0x6ee15c02, {0x7fffffffffffffff, 3}, {1, ~u64{0}}, {0xfffffffffffffffe, 2}, false},
        ShiftCase{0x0e215c02,
                  {0x000000000580037f, ~u64{0}},
                  {0x00000000fe01ff01, ~u64{0}},
                  {0x000000000180027f, 0},
                  true},
        ShiftCase{0x2e215c02,
                  {0x000000000580037f, ~u64{0}},
                  {0x00000000fe01ff01, ~u64{0}},
                  {0x0000000001ff02fe, 0},
                  true},
    };

    for (const auto& test : cases) {
        u32 fpsr = 0;
        const Vector result = RunShift(test.instruction, test.value, test.shift, fpsr);
        INFO("instruction=" << test.instruction);
        REQUIRE(result == test.expected);
        REQUIRE(((fpsr >> 27) & 1) == test.qc);
    }
}

TEST_CASE("A64 scalar saturating rounding shift clears upper bits", "[a64][simd]") {
    constexpr std::array cases{
        ShiftCase{0x5e215c02, {0x7f, ~u64{0}}, {1, ~u64{0}}, {0x7f, 0}, true},
        ShiftCase{0x7e215c02, {0x7f, ~u64{0}}, {1, ~u64{0}}, {0xfe, 0}, false},
        ShiftCase{0x5e615c02, {0x7fff, ~u64{0}}, {1, ~u64{0}}, {0x7fff, 0}, true},
        ShiftCase{0x7e615c02, {0x7fff, ~u64{0}}, {1, ~u64{0}}, {0xfffe, 0}, false},
        ShiftCase{0x5ea15c02, {0x7fffffff, ~u64{0}}, {1, ~u64{0}}, {0x7fffffff, 0}, true},
        ShiftCase{0x7ea15c02, {0x7fffffff, ~u64{0}}, {1, ~u64{0}}, {0xfffffffe, 0}, false},
        ShiftCase{
            0x5ee15c02, {0x7fffffffffffffff, ~u64{0}}, {1, ~u64{0}}, {0x7fffffffffffffff, 0}, true},
        ShiftCase{0x7ee15c02,
                  {0x7fffffffffffffff, ~u64{0}},
                  {1, ~u64{0}},
                  {0xfffffffffffffffe, 0},
                  false},
        ShiftCase{0x5e215c02, {0xfd, ~u64{0}}, {~u64{0}, ~u64{0}}, {0xff, 0}, false},
        ShiftCase{0x7e215c02, {3, ~u64{0}}, {~u64{0}, ~u64{0}}, {2, 0}, false},
    };

    for (const auto& test : cases) {
        u32 fpsr = 0;
        const Vector result = RunShift(test.instruction, test.value, test.shift, fpsr);
        INFO("instruction=" << test.instruction << " value=" << test.value[0]);
        REQUIRE(result == test.expected);
        REQUIRE(((fpsr >> 27) & 1) == test.qc);
    }
}

TEST_CASE("A64 saturating rounding shift handles boundary counts", "[a64][simd]") {
    constexpr std::array cases{
        ShiftCase{0x5e215c02, {0x80, ~u64{0}}, {0x80, ~u64{0}}, {0, 0}, false},
        ShiftCase{0x5e215c02, {0x80, ~u64{0}}, {0xf8, ~u64{0}}, {0, 0}, false},
        ShiftCase{0x7e215c02, {0x80, ~u64{0}}, {0xf8, ~u64{0}}, {1, 0}, false},
        ShiftCase{0x7e215c02, {0x80, ~u64{0}}, {0x80, ~u64{0}}, {0, 0}, false},
        ShiftCase{0x5e215c02, {1, ~u64{0}}, {8, ~u64{0}}, {0x7f, 0}, true},
        ShiftCase{0x7e215c02, {1, ~u64{0}}, {8, ~u64{0}}, {0xff, 0}, true},
        ShiftCase{0x5ee15c02, {3, ~u64{0}}, {0x1000000000000ff, ~u64{0}}, {2, 0}, false},
    };

    for (const auto& test : cases) {
        u32 fpsr = 0;
        const Vector result = RunShift(test.instruction, test.value, test.shift, fpsr);
        INFO("instruction=" << test.instruction << " shift=" << test.shift[0]);
        REQUIRE(result == test.expected);
        REQUIRE(((fpsr >> 27) & 1) == test.qc);
    }
}

TEST_CASE("A64 saturating rounding shift keeps QC after a non-saturating shift", "[a64][simd]") {
    A64TestEnv env;
    env.code_mem = {0x5e215c02, 0x7e215c02, 0xb5ffffe9}; // sqrshl b2; uqrshl b2; cbnz x9, start
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    Dynarmic::A64::Jit jit{config};
    jit.SetVector(0, {0x7f, 0});
    jit.SetVector(1, {1, 0});
    jit.SetVector(2, {0, 0});
    jit.SetRegister(9, 0);
    jit.SetPC(0);
    env.ticks_left = 3;
    jit.Run();
    REQUIRE(jit.GetVector(2) == Vector{0xfe, 0});
    REQUIRE((jit.GetFpsr() & (1u << 27)) != 0);
}
