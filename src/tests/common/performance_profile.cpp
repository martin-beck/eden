// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "common/performance_profile.h"
#include "dynarmic/tests/A64/testenv.h"

TEST_CASE("Performance profile records block activity and writes JSON", "[common]") {
    namespace profile = Common::PerformanceProfile;
    const char* const kept_report = std::getenv("EDEN_PROFILE_TEST_KEEP_REPORT");
    const auto path = kept_report && *kept_report ? std::filesystem::path{kept_report}
        : std::filesystem::temp_directory_path() /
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
    REQUIRE(profile::NewCompositeIndex() == 0);
    REQUIRE(profile::BlockCounter(1, 0x1234, 0x1234) == nullptr);
    REQUIRE_FALSE(profile::Start(path.string(), {}, 0));
    REQUIRE_FALSE(profile::Start((path.parent_path() / "nonexistent-profile-directory" / "profile.json").string(),
                                 candidates, 0));
    REQUIRE(profile::Start(path.string(), candidates));
    REQUIRE(profile::SetCandidateLoadBase(0));
    profile::Record(profile::Metric::JitTranslate, std::chrono::nanoseconds{75});
    profile::Record(profile::Metric::VulkanWorkerExecute, std::chrono::nanoseconds{125});
    profile::Record(profile::Metric::OpenGLFenceWait, std::chrono::nanoseconds{250});
    profile::Record(profile::Metric::OpenGLBuffers, std::chrono::nanoseconds{375});
    profile::Record(profile::Metric::OpenGLPipelineBuildWait, std::chrono::nanoseconds{425});
    profile::Record(profile::Metric::OpenGLComposite, std::chrono::nanoseconds{525});
    profile::Record(profile::Metric::OpenGLScreenBlit, std::chrono::nanoseconds{575});
    profile::Record(profile::Metric::OpenGLFrameEnd, std::chrono::nanoseconds{600});
    profile::Record(profile::Metric::OpenGLSwapBuffers, std::chrono::nanoseconds{625});
    profile::Record(profile::Metric::OpenGLBufferFinish, std::chrono::nanoseconds{725});
    profile::Record(profile::Metric::OpenGLTextureFinish, std::chrono::nanoseconds{825});
    profile::Record(profile::Metric::GpuThreadSubmit, std::chrono::nanoseconds{925});
    profile::Record(profile::Metric::GpuThreadTick, std::chrono::nanoseconds{1025});
    profile::Record(profile::Metric::DmaStep, std::chrono::nanoseconds{1100});
    profile::Record(profile::Metric::DmaProcessCommands, std::chrono::nanoseconds{1200});
    profile::Record(profile::Metric::DmaSyncWait, std::chrono::nanoseconds{1300});
    profile::Record(profile::Metric::DmaFlushCommands, std::chrono::nanoseconds{1400});
    profile::Record(profile::Metric::DmaEndList, std::chrono::nanoseconds{1500});
    profile::Record(profile::Metric::DmaPullerMethod, std::chrono::nanoseconds{1501});
    profile::Record(profile::Metric::DmaPullerMultiMethod, std::chrono::nanoseconds{1502});
    profile::Record(profile::Metric::DmaMethodSink, std::chrono::nanoseconds{1503});
    profile::Record(profile::Metric::DmaConsumeSink, std::chrono::nanoseconds{1504});
    profile::Record(profile::Metric::DmaEngineMethod, std::chrono::nanoseconds{1505});
    profile::Record(profile::Metric::DmaEngineMultiMethod, std::chrono::nanoseconds{1506});
    profile::Record(profile::Metric::MaxwellProcessMacro, std::chrono::nanoseconds{1507});
    profile::Record(profile::Metric::MaxwellMacroExecute, std::chrono::nanoseconds{1508});
    profile::Record(profile::Metric::MacroDrawArraysIndirect, std::chrono::nanoseconds{1600});
    profile::Record(profile::Metric::MacroDynamicCached, std::chrono::nanoseconds{1700});
    profile::Record(profile::Metric::MacroRefreshParameters, std::chrono::nanoseconds{1800});
    profile::Record(profile::Metric::MacroJitResolveIndirect, std::chrono::nanoseconds{1900});
    profile::Record(profile::Metric::MacroJitProgram, std::chrono::nanoseconds{2000});
    profile::Record(profile::Metric::MaxwellDrawDeferred, std::chrono::nanoseconds{1509});
    profile::Record(profile::Metric::MaxwellProcessMethodCall, std::chrono::nanoseconds{1510});
    profile::Record(profile::Metric::MaxwellCBMultiData, std::chrono::nanoseconds{1511});
    profile::Record(profile::Metric::MaxwellUploadData, std::chrono::nanoseconds{1512});
    profile::Record(profile::Metric::Host1xWaitHost, std::chrono::nanoseconds{1125});
    profile::Record(profile::Metric::SyncpointHostIncrementLatency, std::chrono::nanoseconds{1225});
    profile::Record(profile::Metric::NvEventSignalLatency, std::chrono::nanoseconds{1325});
    profile::Record(profile::Metric::NvEventSignalLatency, std::chrono::nanoseconds{250});
    profile::RecordVulkanCompositeSnapshot();
    profile::Record(profile::Metric::GpuThreadSubmit, std::chrono::nanoseconds{75});
    profile::RecordVulkanCompositeSnapshot();
    for (std::size_t i = 0; i < 4095; ++i) {
        profile::RecordVulkanCompositeSnapshot();
    }
    const auto first_composite = profile::NewCompositeIndex();
    const auto canceled_composite = profile::NewCompositeIndex();
    const auto second_composite = profile::NewCompositeIndex();
    REQUIRE(canceled_composite == first_composite + 1);
    REQUIRE(second_composite == canceled_composite + 1);
    profile::RecordComposite(second_composite, std::chrono::nanoseconds{1500}, std::chrono::nanoseconds{500});
    profile::RecordComposite(first_composite, std::chrono::nanoseconds{1000}, std::chrono::nanoseconds{400});
    for (std::size_t i = 0; i < 4095; ++i) {
        profile::RecordComposite(profile::NewCompositeIndex(), std::chrono::nanoseconds{1},
                                 std::chrono::nanoseconds{1});
    }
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
#endif
    profile::WriteReport();
    REQUIRE_FALSE(profile::Enabled());
    REQUIRE_FALSE(profile::Start(path.string()));

    std::ifstream input{path};
    REQUIRE(input.good());
    const std::string report{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
    REQUIRE(report.find("\"jit_translate\":{\"count\":") != std::string::npos);
    REQUIRE(report.find("\"vulkan_worker_execute\":{\"count\":1,\"total_ns\":125,\"max_ns\":125}") != std::string::npos);
    REQUIRE(report.find("\"opengl_fence_wait\":{\"count\":1,\"total_ns\":250,\"max_ns\":250}") != std::string::npos);
    REQUIRE(report.find("\"opengl_buffers\":{\"count\":1,\"total_ns\":375,\"max_ns\":375}") != std::string::npos);
    REQUIRE(report.find("\"opengl_pipeline_build_wait\":{\"count\":1,\"total_ns\":425,\"max_ns\":425}") != std::string::npos);
    REQUIRE(report.find("\"opengl_composite\":{\"count\":1,\"total_ns\":525,\"max_ns\":525}") != std::string::npos);
    REQUIRE(report.find("\"opengl_screen_blit\":{\"count\":1,\"total_ns\":575,\"max_ns\":575}") != std::string::npos);
    REQUIRE(report.find("\"opengl_frame_end\":{\"count\":1,\"total_ns\":600,\"max_ns\":600}") != std::string::npos);
    REQUIRE(report.find("\"opengl_swap_buffers\":{\"count\":1,\"total_ns\":625,\"max_ns\":625}") != std::string::npos);
    REQUIRE(report.find("\"opengl_buffer_finish\":{\"count\":1,\"total_ns\":725,\"max_ns\":725}") != std::string::npos);
    REQUIRE(report.find("\"opengl_texture_finish\":{\"count\":1,\"total_ns\":825,\"max_ns\":825}") != std::string::npos);
    REQUIRE(report.find("\"gpu_thread_submit\":{\"count\":2,\"total_ns\":1000,\"max_ns\":925}") != std::string::npos);
    REQUIRE(report.find("\"gpu_thread_tick\":{\"count\":1,\"total_ns\":1025,\"max_ns\":1025}") != std::string::npos);
    REQUIRE(report.find("\"dma_step\":{\"count\":1,\"total_ns\":1100,\"max_ns\":1100}") != std::string::npos);
    REQUIRE(report.find("\"dma_process_commands\":{\"count\":1,\"total_ns\":1200,\"max_ns\":1200}") != std::string::npos);
    REQUIRE(report.find("\"dma_sync_wait\":{\"count\":1,\"total_ns\":1300,\"max_ns\":1300}") != std::string::npos);
    REQUIRE(report.find("\"dma_flush_commands\":{\"count\":1,\"total_ns\":1400,\"max_ns\":1400}") != std::string::npos);
    REQUIRE(report.find("\"dma_end_list\":{\"count\":1,\"total_ns\":1500,\"max_ns\":1500}") != std::string::npos);
    REQUIRE(report.find("\"dma_puller_method\":{\"count\":1,\"total_ns\":1501,\"max_ns\":1501}") != std::string::npos);
    REQUIRE(report.find("\"dma_puller_multi_method\":{\"count\":1,\"total_ns\":1502,\"max_ns\":1502}") != std::string::npos);
    REQUIRE(report.find("\"dma_method_sink\":{\"count\":1,\"total_ns\":1503,\"max_ns\":1503}") != std::string::npos);
    REQUIRE(report.find("\"dma_consume_sink\":{\"count\":1,\"total_ns\":1504,\"max_ns\":1504}") != std::string::npos);
    REQUIRE(report.find("\"dma_engine_method\":{\"count\":1,\"total_ns\":1505,\"max_ns\":1505}") != std::string::npos);
    REQUIRE(report.find("\"dma_engine_multi_method\":{\"count\":1,\"total_ns\":1506,\"max_ns\":1506}") != std::string::npos);
    REQUIRE(report.find("\"maxwell_process_macro\":{\"count\":1,\"total_ns\":1507,\"max_ns\":1507}") != std::string::npos);
    REQUIRE(report.find("\"maxwell_macro_execute\":{\"count\":1,\"total_ns\":1508,\"max_ns\":1508}") != std::string::npos);
    REQUIRE(report.find("\"macro_draw_arrays_indirect\":{\"count\":1,\"total_ns\":1600,\"max_ns\":1600}") != std::string::npos);
    REQUIRE(report.find("\"macro_dynamic_cached\":{\"count\":1,\"total_ns\":1700,\"max_ns\":1700}") != std::string::npos);
    REQUIRE(report.find("\"macro_refresh_parameters\":{\"count\":1,\"total_ns\":1800,\"max_ns\":1800}") != std::string::npos);
    REQUIRE(report.find("\"macro_jit_resolve_indirect\":{\"count\":1,\"total_ns\":1900,\"max_ns\":1900}") != std::string::npos);
    REQUIRE(report.find("\"macro_jit_program\":{\"count\":1,\"total_ns\":2000,\"max_ns\":2000}") != std::string::npos);
    REQUIRE(report.find("\"maxwell_draw_deferred\":{\"count\":1,\"total_ns\":1509,\"max_ns\":1509}") != std::string::npos);
    REQUIRE(report.find("\"maxwell_process_method_call\":{\"count\":1,\"total_ns\":1510,\"max_ns\":1510}") != std::string::npos);
    REQUIRE(report.find("\"maxwell_cb_multi_data\":{\"count\":1,\"total_ns\":1511,\"max_ns\":1511}") != std::string::npos);
    REQUIRE(report.find("\"maxwell_upload_data\":{\"count\":1,\"total_ns\":1512,\"max_ns\":1512}") != std::string::npos);
    REQUIRE(report.find("\"host1x_wait_host\":{\"count\":1,\"total_ns\":1125,\"max_ns\":1125}") != std::string::npos);
    REQUIRE(report.find("\"syncpoint_host_increment_latency\":{\"count\":1,\"total_ns\":1225,\"max_ns\":1225}") != std::string::npos);
    REQUIRE(report.find("\"nv_event_signal_latency\":{\"count\":2,\"total_ns\":1575,\"max_ns\":1325}") != std::string::npos);
    const auto first_sample = "\"request_index\":" + std::to_string(first_composite) +
                              ",\"request_delay_ns\":1000,\"renderer_ns\":400";
    const auto second_sample = "\"request_index\":" + std::to_string(second_composite) +
                               ",\"request_delay_ns\":1500,\"renderer_ns\":500";
    REQUIRE(report.find("\"composites\":{\"time_unit\":\"host_wall_ns\",\"dropped\":1,\"samples\":[{") != std::string::npos);
    const auto first_position = report.find(first_sample);
    const auto second_position = report.find(second_sample);
    REQUIRE(first_position != std::string::npos);
    REQUIRE(second_position != std::string::npos);
    REQUIRE(first_position < second_position);
    REQUIRE(report.find("\"vulkan_composite_snapshots\":{\"time_unit\":\"host_wall_ns\",\"semantics\":\"cumulative_host_scopes_at_composite_return\",\"dropped\":1,\"samples\":[{\"index\":2,") != std::string::npos);
    REQUIRE(report.find("\"gpu_thread_submit\":1000") != std::string::npos);
    REQUIRE(report.find("\"index\":1,\"elapsed_ns\":") == std::string::npos);
    REQUIRE(report.find("\"index\":4097,\"elapsed_ns\":") != std::string::npos);
    REQUIRE(report.find("\"request_index\":" + std::to_string(second_composite + 4095)) == std::string::npos);
    REQUIRE(report.find("\"shader_translate\":{\"count\":0,\"total_ns\":0,\"max_ns\":0}") != std::string::npos);
    REQUIRE(report.find("\"location_descriptor\":\"0x1234\",\"guest_pc\":\"0x1234\",\"executions\":3,\"compilations\":2,\"compile_ns\":125,\"guest_cycles\":7,\"ir_ops\":9,\"host_bytes\":84") != std::string::npos);
    REQUIRE(report.find("\"location_descriptor\":\"0x100000001234\",\"guest_pc\":\"0x1234\"") != std::string::npos);
    REQUIRE(report.find("\"selected_boundaries\":{\"mode\":\"dynarmic_only_descriptor_proxy\",\"status\":\"resolved\"") != std::string::npos);
#if defined(__x86_64__) || defined(_M_X64)
    REQUIRE(report.find("\"selected_descriptors\":1,\"observed_selected_descriptors\":1,\"selected_entries\":4,\"other_entries\":4,\"selected_to_other\":4,\"other_to_selected\":2") != std::string::npos);
#else
    REQUIRE(report.find("\"selected_descriptors\":1,\"observed_selected_descriptors\":0,\"selected_entries\":0,\"other_entries\":0") != std::string::npos);
#endif
    input.close();
    if (!kept_report || !*kept_report) std::filesystem::remove(path);
    std::filesystem::remove(candidates);
}

TEST_CASE("Performance profile reports deferred candidate failure", "[.profile-error]") {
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
