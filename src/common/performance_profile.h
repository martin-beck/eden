// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace Common::PerformanceProfile {

enum class Metric {
    JitRun,
    JitCode,
    JitCompile,
    JitTranslate,
    JitOptimize,
    JitEmit,
    MemoryFallback,
    CodeFetch,
    KernelSvc,
    HleIpc,
    ShaderTranslate,
    ShaderSpirv,
    ShaderModuleDriver,
    PipelineDriver,
    QueueSubmit,
    GpuWait,
    VulkanWorkerExecute,
    OpenGLPrepareDraw,
    OpenGLPipelineLookup,
    OpenGLPipelineConfigure,
    OpenGLSyncState,
    OpenGLDrawCall,
    OpenGLFenceWait,
    OpenGLDescriptorSync,
    OpenGLResolveViews,
    OpenGLRenderTargets,
    OpenGLBuffers,
    OpenGLProgramBind,
    OpenGLResourceBind,
    OpenGLStageSetup,
    OpenGLBufferUpdate,
    OpenGLGeometryBind,
    OpenGLPipelineBuildWait,
    OpenGLComposite,
    OpenGLScreenBlit,
    OpenGLFrameEnd,
    OpenGLSwapBuffers,
    OpenGLBufferFinish,
    OpenGLTextureFinish,
    GpuThreadSubmit,
    GpuThreadTick,
    DmaStep,
    DmaProcessCommands,
    DmaSyncWait,
    DmaFlushCommands,
    DmaEndList,
    DmaPullerMethod,
    DmaPullerMultiMethod,
    DmaMethodSink,
    DmaConsumeSink,
    DmaEngineMethod,
    DmaEngineMultiMethod,
    MaxwellProcessMacro,
    MaxwellMacroExecute,
    MacroDrawArraysIndirect,
    MacroDrawIndexedIndirect,
    MacroMultiDrawIndexedIndirectCount,
    MacroMultiLayerClear,
    MacroC713C83D8F63CCF3,
    MacroD7333D26E0A93EDE,
    MacroBindShader,
    MacroSetRasterBoundingBox,
    MacroClearConstBuffer,
    MacroClearMemory,
    MacroTransformFeedbackSetup,
    MacroDrawIndirectByteCount,
    MacroInterpreter,
    MacroMultiDrawArraysIndirectCount,
    MacroDynamicCached,
    MacroRefreshParameters,
    MacroJitResolveIndirect,
    MacroJitProgram,
    MaxwellDrawDeferred,
    MaxwellProcessMethodCall,
    MaxwellCBMultiData,
    MaxwellUploadData,
    Host1xWaitHost,
    SyncpointHostIncrementLatency,
    NvEventSignalLatency,
    Count,
};

struct HotTransitionCounters {
    std::uint64_t previous_class = 2; // 0: other, 1: selected, 2: no previous entry
    std::uint64_t selected_entries = 0;
    std::uint64_t other_entries = 0;
    std::uint64_t selected_to_other = 0;
    std::uint64_t other_to_selected = 0;
};

struct HotTransitionProbe {
    HotTransitionCounters* counters = nullptr;
    bool selected = false;
};

bool Start(const std::string& output_path, const std::string& candidate_path = {},
           std::optional<std::uint64_t> runtime_load_base = std::nullopt) noexcept;
bool SetCandidateLoadBase(std::uint64_t runtime_load_base) noexcept;
bool Enabled() noexcept;
void Record(Metric metric, std::chrono::nanoseconds elapsed) noexcept;
std::uint64_t NewCompositeIndex() noexcept;
void RecordComposite(std::uint64_t request_index, std::chrono::nanoseconds request_delay,
                     std::chrono::nanoseconds renderer_time) noexcept;
void RecordVulkanCompositeSnapshot() noexcept;
std::uint64_t NewJitSession() noexcept;
void RecordBlockCompilation(std::uint64_t session, std::uint64_t descriptor, std::uint64_t guest_pc,
                            std::chrono::nanoseconds elapsed, std::size_t guest_cycles,
                            std::size_t ir_ops, std::size_t host_bytes) noexcept;
std::uint64_t* BlockCounter(std::uint64_t session, std::uint64_t descriptor,
                            std::uint64_t guest_pc) noexcept;
HotTransitionProbe TransitionProbe(std::uint64_t session, std::uint64_t descriptor) noexcept;
void ResetTransitionHistory(std::uint64_t session) noexcept;
// Only call after emulation worker threads have stopped. Normal exits call this automatically.
void WriteReport();

class ScopedTimer {
public:
    explicit ScopedTimer(Metric metric) noexcept : ScopedTimer(metric, Enabled()) {}
    ScopedTimer(Metric metric, bool enabled) noexcept
        : metric{metric}, active{enabled}, start{active ? Clock::now() : Clock::time_point{}} {}
    ~ScopedTimer() {
        if (active) {
            Record(metric, std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start));
        }
    }
    ScopedTimer(const ScopedTimer&) = delete;
    ScopedTimer& operator=(const ScopedTimer&) = delete;

private:
    using Clock = std::chrono::steady_clock;
    Metric metric;
    bool active;
    Clock::time_point start;
};

} // namespace Common::PerformanceProfile
