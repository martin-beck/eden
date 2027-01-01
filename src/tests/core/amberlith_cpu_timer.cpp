// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <chrono>
#include <memory>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/amberlith_cpu_identity.h"
#include "core/amberlith_cpu_timer.h"
#include "core/file_sys/vfs/vfs_vector.h"

TEST_CASE("Amberlith CPU timer requires opt-in and an exact completion", "[core][amberlith]") {
    using Timer = Core::AmberlithCpuTimer;
    const Timer::Clock::time_point start{std::chrono::nanoseconds{100}};
    const auto end = start + std::chrono::nanoseconds{1234};
    constexpr auto done = "AMBERLITH DONE passed=954 failed=0 skipped=1 crashed=0";

    Timer timer;
    REQUIRE_FALSE(timer.Start(7, start));
    REQUIRE_FALSE(timer.Finish(7, done));
    REQUIRE_FALSE(timer.Finish(7, done, end));

    timer.Configure(true);
    REQUIRE(timer.Start(7, start));
    REQUIRE_FALSE(timer.Start(7, end));
    REQUIRE_FALSE(timer.Finish(8, done, end));
    REQUIRE_FALSE(timer.Finish(7, "prefix AMBERLITH DONE passed=1 failed=0 skipped=0 crashed=0", end));
    REQUIRE_FALSE(timer.Finish(7, "AMBERLITH DONE passed=1 failed=0 skipped=0 crashed=0 trailing", end));
    REQUIRE_FALSE(timer.Finish(7, "AMBERLITH DONE passed=1 failed=0 skipped=0", end));
    REQUIRE_FALSE(timer.Finish(7, "AMBERLITH DONE passed=x failed=0 skipped=0 crashed=0", end));
    REQUIRE_FALSE(timer.Finish(7, "not the DONE marker"));
    REQUIRE_FALSE(timer.Finish(7, done, start - std::chrono::nanoseconds{1}));
    REQUIRE(timer.Finish(7, done, end) == 1234);
    REQUIRE_FALSE(timer.Finish(7, done, end));
    REQUIRE_FALSE(timer.Start(7, end));
}

TEST_CASE("Amberlith CPU timer cancels failed launches and resets between runs", "[core][amberlith]") {
    using Timer = Core::AmberlithCpuTimer;
    const Timer::Clock::time_point start{std::chrono::nanoseconds{100}};
    constexpr auto done = "AMBERLITH DONE passed=0 failed=1 skipped=0 crashed=0";

    Timer timer;
    timer.Configure(true);
    REQUIRE(timer.Start(1, start));
    timer.Cancel(2);
    REQUIRE_FALSE(timer.Start(2, start));
    timer.Cancel(1);
    REQUIRE_FALSE(timer.Finish(1, done, start));
    REQUIRE(timer.Start(2, start));
    timer.Configure(false);
    REQUIRE_FALSE(timer.Finish(2, done, start));
    REQUIRE_FALSE(timer.Start(3, start));
    timer.Configure(true);
    REQUIRE(timer.Start(3, start));
    REQUIRE(timer.Finish(3, done, start + std::chrono::nanoseconds{10}) == 10);
}

TEST_CASE("Amberlith CPU timer requires the pinned NRO content, regardless of name", "[core][amberlith]") {
    constexpr std::array<std::uint8_t, 32> abc_sha256{
        0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40,
        0xde, 0x5d, 0xae, 0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17,
        0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
    };
    auto renamed = std::make_shared<FileSys::VectorVfsFile>(
        std::vector<std::uint8_t>{'a', 'b', 'c'}, "amberlith-1.32.0-dbbecac.nro");
    auto wrong = std::make_shared<FileSys::VectorVfsFile>(
        std::vector<std::uint8_t>{'a', 'b', 'd'}, "amberlith.nro");

    REQUIRE(Core::IsAmberlithCpuTimerNro(renamed, true, abc_sha256));
    REQUIRE_FALSE(Core::IsAmberlithCpuTimerNro(renamed, false, abc_sha256));
    REQUIRE_FALSE(Core::IsAmberlithCpuTimerNro(wrong, true, abc_sha256));
    REQUIRE_FALSE(Core::IsAmberlithCpuTimerNro(renamed, true));
    REQUIRE_FALSE(Core::IsAmberlithCpuTimerNro({}, true, abc_sha256));
}
