// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "common/performance_profile.h"
#include "dynarmic/interface/A64/hot_block_manifest.h"
#include "dynarmic/interface/A64/precompiled_blocks.h"
#include "dynarmic/tests/A64/testenv.h"

TEST_CASE("Performance profile records block activity and writes JSON", "[common]") {
    namespace profile = Common::PerformanceProfile;
    const auto path = std::filesystem::temp_directory_path() /
        ("eden-profile-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json");
    const auto candidates = path.string() + ".candidates";
    const auto write_candidates = [&](const std::string& line, const std::string& base = "0x1000") {
        std::ofstream manifest{candidates};
        manifest << "EDEN_A64_IR_CANDIDATES 3 " << base << " 6 0 12 1 "
                    "2f5f954589ec01fa7ab9efaaf96b1b5235bee283703672d0a35a959a49a54ef5\n"
                 << line << '\n';
    };
    write_candidates("0x1000 0x1000 1 invalid 0x14000002");
    REQUIRE_FALSE(profile::Start(path.string(), candidates, 0));
    write_candidates("0x1000 0x1000 1 3 0x114000002");
    REQUIRE_FALSE(profile::Start(path.string(), candidates, 0));
    write_candidates("0x100c 0x100c 1 3 0x14000002");
    REQUIRE_FALSE(profile::Start(path.string(), candidates, 0));
    write_candidates("0x1000 0x0400000000001000 1 3 0x14000002");
    REQUIRE_FALSE(profile::Start(path.string(), candidates, 0));
    write_candidates("0x1001 0x1001 1 3 0x14000002");
    REQUIRE_FALSE(profile::Start(path.string(), candidates, 0));
    write_candidates("0x1000 0x1000 1 7 0x14000002");
    REQUIRE_FALSE(profile::Start(path.string(), candidates, 0));
    write_candidates("0x1004 0x1004 1 3 0x14000002", "0x1001");
    REQUIRE_FALSE(profile::Start(path.string(), candidates, 0));
    write_candidates("0x1000 0x1000 1 3 0x14000002");
    REQUIRE_FALSE(profile::Enabled());
    REQUIRE(profile::BlockCounter(1, 0x1234, 0x1234) == nullptr);
    REQUIRE_FALSE(profile::Start(path.string(), {}, 0));
    REQUIRE_FALSE(profile::Start((path.parent_path() / "nonexistent-profile-directory" / "profile.json").string(),
                                 candidates, 0));
    REQUIRE(profile::Start(path.string(), candidates));
    REQUIRE(profile::SetCandidateLoadBase(0));
    profile::Record(profile::Metric::JitTranslate, std::chrono::nanoseconds{75});
    profile::Record(profile::Metric::VulkanWorkerExecute, std::chrono::nanoseconds{125});
    const auto session = profile::NewJitSession();
    auto* const executions = profile::BlockCounter(session, 0x1234, 0x1234);
    REQUIRE(executions != nullptr);
    *executions += 3;
    auto* const native_executions = profile::NativeBlockCounter(session, 0x1234, 0x1234);
    REQUIRE(native_executions != nullptr);
    *native_executions += 2;
    profile::RecordBlockCompilation(session, 0x1234, 0x1234, std::chrono::nanoseconds{100}, 2, 5, 42);
    profile::RecordBlockCompilation(session, 0x1234, 0x1234, std::chrono::nanoseconds{25}, 7, 9, 84);
    auto* const other_location = profile::BlockCounter(session, 0x100000001234, 0x1234);
    REQUIRE(other_location != executions);
    auto* const other_session = profile::BlockCounter(profile::NewJitSession(), 0x1234, 0x1234);
    REQUIRE(other_session != executions);

#if defined(__x86_64__) || defined(_M_X64)
    A64TestEnv env;
    env.code_mem = {0x14000002, 0xd503201f, 0x17fffffe}; // B +8, NOP, B -8
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    Dynarmic::A64::Jit jit{config};
    jit.SetPC(0);
    env.ticks_left = 6;
    jit.Run();
    REQUIRE(jit.GetPC() == 0);
    env.ticks_left = 2;
    jit.Run();
    REQUIRE(jit.GetPC() == 0);

    A64TestEnv hybrid_env;
    hybrid_env.code_mem_start_address = 0x1040;
    hybrid_env.code_mem = {0x91000400, 0x17ffffff}; // ADD X0, X0, #1; B back to 0x1040.
    const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1040, 0x1040, 0x1000, 0x40, 0x100, {hybrid_env.code_mem[0]});
    REQUIRE(candidate);
    int native_calls = 0;
    auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
    prepared->load_base = 0x1000;
    prepared->blocks.push_back({*candidate,
        +[](Dynarmic::A64::Jit& guest, std::int64_t& remaining, void* context) noexcept {
            ++*static_cast<int*>(context);
            guest.SetRegister(0, guest.GetRegister(0) + 1);
            guest.SetPC(0x1044);
            --remaining;
        }, &native_calls, {}});
    config.callbacks = &hybrid_env;
    config.precompiled_blocks = prepared;
    Dynarmic::A64::Jit hybrid{config};
    hybrid.SetPC(0x1040);
    hybrid_env.ticks_left = 4;
    REQUIRE(!hybrid.Run());
    REQUIRE(native_calls == 2);
    REQUIRE(hybrid.GetPC() == 0x1040);
    hybrid_env.ticks_left = 2;
    REQUIRE(!hybrid.Run());
    REQUIRE(native_calls == 3);
#endif
    profile::WriteReport();
    REQUIRE_FALSE(profile::Enabled());
    REQUIRE_FALSE(profile::Start(path.string()));

    std::ifstream input{path};
    REQUIRE(input.good());
    const std::string report{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
    REQUIRE(report.find("\"jit_translate\":{\"count\":") != std::string::npos);
    REQUIRE(report.find("\"vulkan_worker_execute\":{\"count\":1,\"total_ns\":125}") != std::string::npos);
    REQUIRE(report.find("\"location_descriptor\":\"0x1234\",\"guest_pc\":\"0x1234\",\"executions\":3,\"native_executions\":2,\"compilations\":2,\"compile_ns\":125,\"guest_cycles\":7,\"ir_ops\":9,\"host_bytes\":84") != std::string::npos);
    REQUIRE(report.find("\"location_descriptor\":\"0x100000001234\",\"guest_pc\":\"0x1234\"") != std::string::npos);
    REQUIRE(report.find("\"selected_boundaries\":{\"mode\":\"dynarmic_only_descriptor_proxy\",\"status\":\"resolved\"") != std::string::npos);
#if defined(__x86_64__) || defined(_M_X64)
    REQUIRE(report.find("\"native_boundaries\":{\"mode\":\"actual_precompiled_jit\",\"precompiled_entries\":3,\"jit_entries\":3,\"precompiled_to_jit\":3,\"jit_to_precompiled\":1") != std::string::npos);
    REQUIRE(report.find("\"selected_descriptors\":1,\"observed_selected_descriptors\":1,\"selected_entries\":4,\"other_entries\":7,\"selected_to_other\":4,\"other_to_selected\":2") != std::string::npos);
#else
    REQUIRE(report.find("\"native_boundaries\"") == std::string::npos);
    REQUIRE(report.find("\"selected_descriptors\":1,\"observed_selected_descriptors\":0,\"selected_entries\":0,\"other_entries\":0") != std::string::npos);
#endif
    input.close();
    std::filesystem::remove(path);
    std::filesystem::remove(candidates);
}

TEST_CASE("Performance profile reports deferred candidate failure", "[common][.profile-error]") {
    namespace profile = Common::PerformanceProfile;
    const auto path = std::filesystem::temp_directory_path() /
        ("eden-profile-error-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".json");
    const auto candidates = path.string() + ".candidates";
    {
        std::ofstream manifest{candidates};
        manifest << "EDEN_A64_IR_CANDIDATES 3 0x1000 6 0 12 1 "
                    "2f5f954589ec01fa7ab9efaaf96b1b5235bee283703672d0a35a959a49a54ef5\n"
                    "0x1000 0x1000 1 invalid 0x14000002\n";
    }
    REQUIRE(profile::Start(path.string(), candidates));
    REQUIRE_FALSE(profile::SetCandidateLoadBase(0));
    profile::WriteReport();
    std::ifstream input{path};
    const std::string report{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
    REQUIRE(report.find("\"selected_boundaries\":{\"mode\":\"dynarmic_only_descriptor_proxy\",\"status\":\"invalid_manifest\"}") != std::string::npos);
    input.close();
    std::filesystem::remove(path);
    std::filesystem::remove(candidates);
}
