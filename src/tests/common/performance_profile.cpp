// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "common/performance_profile.h"

TEST_CASE("Performance profile records block activity and writes JSON", "[common]") {
    namespace profile = Common::PerformanceProfile;
    const auto path = std::filesystem::temp_directory_path() /
        ("eden-profile-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json");
    REQUIRE_FALSE(profile::Enabled());
    REQUIRE(profile::BlockCounter(1, 0x1234) == nullptr);
    REQUIRE(profile::Start(path.string()));
    profile::Record(profile::Metric::JitTranslate, std::chrono::nanoseconds{75});
    const auto session = profile::NewJitSession();
    auto* const executions = profile::BlockCounter(session, 0x1234);
    REQUIRE(executions != nullptr);
    *executions += 3;
    profile::RecordBlockCompilation(session, 0x1234, std::chrono::nanoseconds{100});
    auto* const other_session = profile::BlockCounter(profile::NewJitSession(), 0x1234);
    REQUIRE(other_session != executions);
    profile::WriteReport();
    REQUIRE_FALSE(profile::Enabled());
    REQUIRE_FALSE(profile::Start(path.string()));

    std::ifstream input{path};
    REQUIRE(input.good());
    const std::string report{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
    REQUIRE(report.find("\"jit_translate\":{\"count\":1,\"total_ns\":75}") != std::string::npos);
    REQUIRE(report.find("\"guest_pc\":\"0x1234\",\"executions\":3,\"compilations\":1,\"compile_ns\":100") != std::string::npos);
    input.close();
    std::filesystem::remove(path);
}
