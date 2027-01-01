// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/engines/maxwell_3d.h"
#include "video_core/host.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/memory_manager.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_vulkan/vk_graphics_pipeline.h"

namespace {

struct TestHost final : VideoCore::Host {
    bool IsPoweredOn() const override {
        return true;
    }
    Tegra::GPU& GPU() override {
        throw std::logic_error("unexpected GPU access");
    }
    Tegra::Host1x::Host1x& Host1x() override {
        throw std::logic_error("unexpected Host1x access");
    }
    const u8* DeviceMemoryBase() override {
        return nullptr;
    }
    Core::Memory::GuestMemoryAccess& ApplicationGuestMemory() override {
        throw std::logic_error("unexpected guest memory access");
    }
    void RegisterHostThread() override {}
    void GatherGPUDirtyMemory(std::function<void(PAddr, size_t)>&) override {}
    u64 GPUTicks() override {
        return 0;
    }
    void EndGameFrame() override {}
};

struct DrawRecord {
    bool indexed;
    u32 instances;
    u32 base_instance;
    u32 first;
    u32 count;
    u32 base_vertex;
    bool deferred;

    bool operator==(const DrawRecord&) const = default;
};

struct RecordingRasterizer final : VideoCore::RasterizerInterface {
    explicit RecordingRasterizer(Tegra::Engines::Maxwell3D& engine_) : engine{engine_} {}

    void Draw(bool indexed, u32 instances) override {
        const auto& state = engine.draw_manager.draw_state;
        draws.push_back({indexed, instances, state.base_instance,
                         indexed ? state.index_buffer.first : state.vertex_buffer.first,
                         indexed ? state.index_buffer.count : state.vertex_buffer.count,
                         state.base_index, state.deferred_instance_draw});
    }
    void DrawTexture() override {}
    void Clear(u32) override {}
    void DispatchCompute() override {}
    void ResetCounter(VideoCommon::QueryType) override {}
    void Query(GPUVAddr, VideoCommon::QueryType, VideoCommon::QueryPropertiesFlags, u32,
               u32) override {}
    void BindGraphicsUniformBuffer(size_t, u32, GPUVAddr, u32) override {}
    void DisableGraphicsUniformBuffer(size_t, u32) override {}
    void SignalFence(std::function<void()>&&) override {}
    void SyncOperation(std::function<void()>&&) override {}
    void SignalSyncPoint(u32) override {}
    void SignalReference() override {}
    void ReleaseFences(bool) override {}
    void FlushAll() override {}
    void FlushRegion(DAddr, u64, VideoCommon::CacheType) override {}
    bool MustFlushRegion(DAddr, u64, VideoCommon::CacheType) override {
        return false;
    }
    VideoCore::RasterizerDownloadArea GetFlushArea(DAddr, u64) override {
        return {};
    }
    void InvalidateRegion(DAddr, u64, VideoCommon::CacheType) override {}
    void OnCacheInvalidation(PAddr, u64) override {}
    bool OnCPUWrite(PAddr, u64) override {
        return false;
    }
    void InvalidateGPUCache() override {}
    void UnmapMemory(DAddr, u64) override {}
    void ModifyGPUMemory(size_t, GPUVAddr, u64) override {}
    void FlushAndInvalidateRegion(DAddr, u64, VideoCommon::CacheType) override {}
    void WaitForIdle() override {}
    void FragmentBarrier() override {}
    void TiledCacheBarrier() override {}
    void FlushCommands() override {}
    void TickFrame() override {}
    Tegra::Engines::AccelerateDMAInterface& AccessAccelerateDMA() override {
        throw std::logic_error("unexpected DMA access");
    }
    void AccelerateInlineToMemory(GPUVAddr, size_t, std::span<const u8>) override {}

    Tegra::Engines::Maxwell3D& engine;
    std::vector<DrawRecord> draws;
};

struct DrawHarness {
    TestHost host;
    Tegra::MaxwellDeviceMemoryManager device_memory{nullptr};
    Tegra::MemoryManager memory{host, device_memory, 32, 1ULL << 30};
    Tegra::Engines::Maxwell3D engine{memory};
    RecordingRasterizer rasterizer{engine};

    DrawHarness() {
        engine.BindRasterizer(&rasterizer);
    }
};

using Maxwell = Tegra::Engines::Maxwell3D;
using Maxwell3D = Maxwell;

void Begin(DrawHarness& harness, Maxwell::Regs::Draw::InstanceId id, bool indexed) {
    auto& engine = harness.engine;
    engine.regs.draw.instance_id.Assign(id);
    engine.regs.draw.topology.Assign(Maxwell::Regs::PrimitiveTopology::Triangles);
    engine.draw_manager.DrawBegin(engine);
    if (indexed) {
        engine.draw_manager.ProcessMethodCall(engine, MAXWELL3D_REG_INDEX(index_buffer.count),
                                              engine.regs.index_buffer.count);
    }
    engine.draw_manager.DrawEnd(engine);
}

} // namespace

TEST_CASE("Maxwell deferred instancing marks the array tail", "[video_core]") {
    DrawHarness harness;
    auto& engine = harness.engine;
    engine.regs.vertex_buffer.first = 12;
    engine.regs.vertex_buffer.count = 6;
    engine.regs.global_base_instance_index = 7;

    Begin(harness, Maxwell::Regs::Draw::InstanceId::First, false);
    for (u32 i = 0; i < 3; ++i) {
        Begin(harness, Maxwell::Regs::Draw::InstanceId::Subsequent, false);
    }
    engine.regs.global_base_instance_index = 0;
    engine.regs.vertex_buffer.first = 99;
    engine.regs.vertex_buffer.count = 1;
    engine.draw_manager.DrawDeferred(engine);
    engine.draw_manager.DrawDeferred(engine);

    REQUIRE(harness.rasterizer.draws ==
            std::vector<DrawRecord>{{false, 1, 7, 12, 6, 0, false}, {false, 4, 7, 12, 6, 0, true}});
    REQUIRE_FALSE(engine.draw_manager.draw_state.deferred_instance_draw);
}

TEST_CASE("Maxwell deferred instancing preserves the indexed draw", "[video_core]") {
    DrawHarness harness;
    auto& engine = harness.engine;
    engine.regs.index_buffer.first = 4;
    engine.regs.index_buffer.count = 12;
    engine.regs.global_base_vertex_index = 5;
    engine.regs.global_base_instance_index = 9;

    Begin(harness, Maxwell::Regs::Draw::InstanceId::First, true);
    Begin(harness, Maxwell::Regs::Draw::InstanceId::Subsequent, true);
    engine.regs.global_base_vertex_index = 0;
    engine.regs.global_base_instance_index = 0;
    engine.regs.index_buffer.first = 40;
    engine.draw_manager.DrawDeferred(engine);

    REQUIRE(harness.rasterizer.draws ==
            std::vector<DrawRecord>{{true, 1, 9, 4, 12, 5, false}, {true, 2, 9, 4, 12, 5, true}});
}

TEST_CASE("Maxwell deferred instancing flushes only when a tail exists", "[video_core]") {
    DrawHarness harness;
    auto& engine = harness.engine;
    engine.regs.vertex_buffer.count = 6;
    engine.regs.global_base_instance_index = 2;

    Begin(harness, Maxwell::Regs::Draw::InstanceId::First, false);
    engine.draw_manager.DrawDeferred(engine);
    REQUIRE(harness.rasterizer.draws == std::vector<DrawRecord>{{false, 1, 2, 0, 6, 0, false}});

    Begin(harness, Maxwell::Regs::Draw::InstanceId::Subsequent, false);
    engine.regs.global_base_instance_index = 10;
    Begin(harness, Maxwell::Regs::Draw::InstanceId::First, false);
    REQUIRE(harness.rasterizer.draws == std::vector<DrawRecord>{{false, 1, 2, 0, 6, 0, false},
                                                                {false, 2, 2, 0, 6, 0, true},
                                                                {false, 1, 10, 0, 6, 0, false}});
}

TEST_CASE("Maxwell immediate vertex array instances stay separate", "[video_core]") {
    DrawHarness harness;
    auto& engine = harness.engine;
    auto& manager = engine.draw_manager;
    manager.DrawArrayInstanced(engine, Maxwell::Regs::PrimitiveTopology::Triangles, 12, 6, false);
    manager.DrawArrayInstanced(engine, Maxwell::Regs::PrimitiveTopology::Triangles, 12, 6, true);
    manager.DrawDeferred(engine);

    REQUIRE(harness.rasterizer.draws == std::vector<DrawRecord>{{false, 1, 0, 12, 6, 0, false},
                                                                {false, 1, 1, 12, 6, 0, false}});
}

TEST_CASE("Vulkan deferred instance shift requires compatible shader and divisors",
          "[video_core]") {
    std::array<Shader::Info, Maxwell::Regs::MaxShaderStage> infos{};
    Maxwell::Regs regs{};
    auto can_shift = [&] {
        return Vulkan::GraphicsPipeline::CanAdvanceDeferredInstance(infos, regs);
    };

    REQUIRE(can_shift());
    infos[0].loads.Set(Shader::IR::Attribute::Generic0X);
    regs.vertex_attrib_format[0].buffer.Assign(3);
    regs.vertex_stream_instances.is_instanced[3] = 1;
    regs.vertex_streams[3].frequency = 1;
    REQUIRE(can_shift());

    regs.vertex_streams[3].frequency = 2;
    REQUIRE_FALSE(can_shift());
    regs.vertex_streams[3].frequency = 0;
    REQUIRE_FALSE(can_shift());
    regs.vertex_attrib_format[0].constant.Assign(1);
    REQUIRE(can_shift());
    regs.vertex_attrib_format[0].constant.Assign(0);
    regs.vertex_stream_instances.is_instanced[3] = 0;
    REQUIRE(can_shift());

    infos[1].loads.Set(Shader::IR::Attribute::InstanceId);
    REQUIRE_FALSE(can_shift());
    infos[1].loads.Set(Shader::IR::Attribute::InstanceId, false);
    infos[0].loads.Set(Shader::IR::Attribute::BaseInstance);
    REQUIRE_FALSE(can_shift());
}
