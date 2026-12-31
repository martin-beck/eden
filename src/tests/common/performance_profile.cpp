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
    REQUIRE(profile::BlockCounter(1, 0x1234, 0x1234) == nullptr);
    REQUIRE(profile::Start(path.string()));
    profile::Record(profile::Metric::JitTranslate, std::chrono::nanoseconds{75});
    profile::Record(profile::Metric::VulkanWorkerExecute, std::chrono::nanoseconds{125});
    const auto session = profile::NewJitSession();
    auto* const executions = profile::BlockCounter(session, 0x1234, 0x1234);
    REQUIRE(executions != nullptr);
    *executions += 3;
    profile::RecordBlockCompilation(session, 0x1234, 0x1234, std::chrono::nanoseconds{100}, 2, 5, 42);
    profile::RecordBlockCompilation(session, 0x1234, 0x1234, std::chrono::nanoseconds{25}, 7, 9, 84);
    auto* const other_location = profile::BlockCounter(session, 0x100000001234, 0x1234);
    REQUIRE(other_location != executions);
    auto* const other_session = profile::BlockCounter(profile::NewJitSession(), 0x1234, 0x1234);
    REQUIRE(other_session != executions);
    profile::WriteReport();
    REQUIRE_FALSE(profile::Enabled());
    REQUIRE_FALSE(profile::Start(path.string()));

    std::ifstream input{path};
    REQUIRE(input.good());
    const std::string report{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
    REQUIRE(report.find("\"jit_translate\":{\"count\":1,\"total_ns\":75}") != std::string::npos);
    REQUIRE(report.find("\"vulkan_worker_execute\":{\"count\":1,\"total_ns\":125}") != std::string::npos);
    REQUIRE(report.find("\"location_descriptor\":\"0x1234\",\"guest_pc\":\"0x1234\",\"executions\":3,\"compilations\":2,\"compile_ns\":125,\"guest_cycles\":7,\"ir_ops\":9,\"host_bytes\":84") != std::string::npos);
    REQUIRE(report.find("\"location_descriptor\":\"0x100000001234\",\"guest_pc\":\"0x1234\"") != std::string::npos);
    input.close();
    std::filesystem::remove(path);
}
