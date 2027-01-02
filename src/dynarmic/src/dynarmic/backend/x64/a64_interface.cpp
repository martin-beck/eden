// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <cstring>
#include <algorithm>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

#include <boost/icl/interval_set.hpp>
#include "common/assert.h"
#include "common/performance_profile.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/common/llvm_disassemble.h"
#include <bit>

#include "dynarmic/backend/x64/a64_emit_x64.h"
#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/backend/x64/block_of_code.h"
#include "dynarmic/backend/x64/compile_mxcsr_guard.h"
#include "dynarmic/backend/x64/devirtualize.h"
#ifdef DYNARMIC_LLVM_HOT_TIER_RUNTIME
#include "dynarmic/backend/x64/hot_tier_liveness.h"
#endif
#include "dynarmic/backend/x64/jitstate_info.h"
#include "dynarmic/common/atomic.h"
#include "dynarmic/frontend/A64/translate/a64_translate.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/A64/precompiled_blocks.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/opt_passes.h"

namespace Dynarmic::A64 {

using namespace Backend::X64;

static RunCodeCallbacks GenRunCodeCallbacks(A64::UserCallbacks* cb, CodePtr (*LookupBlock)(void* lookup_block_arg), void* arg, const A64::UserConfig& conf) {
    return RunCodeCallbacks{
        ArgCallback(LookupBlock, reinterpret_cast<u64>(arg)),
        ArgCallback(Devirtualize<&A64::UserCallbacks::AddTicks>(cb)),
        ArgCallback(Devirtualize<&A64::UserCallbacks::GetTicksRemaining>(cb)),
        conf.enable_cycle_counting,
    };
}

static std::function<void(BlockOfCode&)> GenRCP(const A64::UserConfig& conf) {
    return [conf](BlockOfCode& code) {
        if (conf.page_table) {
            code.mov(code.r14, std::bit_cast<u64>(conf.page_table));
        }
        if (conf.fastmem_pointer) {
            code.mov(code.r13, *conf.fastmem_pointer);
        }
    };
}

static Optimization::PolyfillOptions GenPolyfillOptions(const BlockOfCode& code) {
    return Optimization::PolyfillOptions{
        .sha256 = !code.HasHostFeature(HostFeature::SHA),
        .vector_multiply_widen = true,
    };
}

struct ValidatedPrecompiledBlock {
    u64 descriptor;
    u64 start;
    u64 end;
    A64::HotBlockCandidate candidate;
    void (*execute)(Jit&, std::int64_t&, void*) noexcept;
    void* context;
    std::shared_ptr<void> owner;
    bool sync_virtual_ticks_on_entry;
};

struct PreparedConfig {
    UserConfig conf;
    std::vector<ValidatedPrecompiledBlock> blocks;
    u64 load_base;
};

static PreparedConfig PreparePrecompiledConfig(UserConfig conf) {
    std::vector<ValidatedPrecompiledBlock> blocks;
    if (!conf.precompiled_blocks || conf.precompiled_blocks->blocks.empty() ||
        conf.precompiled_blocks->dczid_el0 != conf.dczid_el0 ||
        (conf.precompiled_blocks->requires_callback_only_memory &&
         (conf.page_table || conf.fastmem_pointer)) ||
        (std::any_of(conf.precompiled_blocks->blocks.begin(), conf.precompiled_blocks->blocks.end(),
                     [](const PrecompiledBlock& block) { return block.sync_virtual_ticks_on_entry; }) &&
         (!conf.enable_cycle_counting || conf.wall_clock_cntpct)) ||
        (conf.precompiled_blocks->callbacks &&
         (conf.precompiled_blocks->callbacks != conf.callbacks ||
          conf.precompiled_blocks->tpidrro_el0 != conf.tpidrro_el0 ||
          conf.precompiled_blocks->check_halt_on_memory_access != conf.check_halt_on_memory_access ||
          conf.precompiled_blocks->enable_cycle_counting != conf.enable_cycle_counting ||
          conf.precompiled_blocks->wall_clock_cntpct != conf.wall_clock_cntpct))) {
        conf.precompiled_blocks.reset();
    } else {
        std::unordered_set<u64> seen;
        const auto limit = std::min<std::size_t>(conf.precompiled_blocks->blocks.size(), 16384);
        for (std::size_t i = 0; i < limit; ++i) {
            const auto& block = conf.precompiled_blocks->blocks[i];
            if (!block.execute) continue;
            const auto location = block.candidate.Validate(*conf.callbacks, conf.precompiled_blocks->load_base);
            if (!location || !seen.insert(location->UniqueHash()).second) continue;
            const auto pc = location->PC();
            blocks.push_back({location->UniqueHash(), pc, pc + block.candidate.ByteSize() - 1, block.candidate,
                              block.execute, block.context, block.owner, block.sync_virtual_ticks_on_entry});
        }
    }
    if (blocks.empty()) {
        conf.precompiled_blocks.reset();
    } else {
        const char* experiment = std::getenv("EDEN_A64_PRECOMPILED_LINK_EXPERIMENT");
        if (!experiment || std::strcmp(experiment, "1") != 0) {
            conf.optimizations &= ~OptimizationFlag::BlockLinking;
            const char* fast_dispatch = std::getenv("EDEN_A64_PRECOMPILED_FAST_DISPATCH_EXPERIMENT");
            if (!fast_dispatch || std::strcmp(fast_dispatch, "1") != 0) {
                conf.optimizations &= ~OptimizationFlag::FastDispatch;
            }
        }
        // Diagnostic opt-in: RSB holds JIT targets or dispatcher returns, not prepared stubs.
        // Range/full invalidation resets slots before code or candidates are revoked.
        const char* rsb_experiment = std::getenv("EDEN_A64_PRECOMPILED_RSB_EXPERIMENT");
        if (!rsb_experiment || std::strcmp(rsb_experiment, "1") != 0) {
            conf.optimizations &= ~OptimizationFlag::ReturnStackBuffer;
        }
    }
    const u64 load_base = conf.precompiled_blocks ? conf.precompiled_blocks->load_base : 0;
    return {std::move(conf), std::move(blocks), load_base};
}

struct Jit::Impl final {
public:
    Impl(Jit* jit, UserConfig conf)
        : Impl(jit, PreparePrecompiledConfig(std::move(conf))) {}

    Impl(Jit* jit, PreparedConfig prepared)
        : parent_jit(jit)
        , conf(std::move(prepared.conf))
        , block_of_code(GenRunCodeCallbacks(this->conf.callbacks,
              this->conf.precompiled_blocks ? &GetCurrentPrecompiledBlockThunk : &GetCurrentBlockThunk,
              this, this->conf), JitStateInfo{jit_state}, this->conf.code_cache_size, GenRCP(this->conf))
        , emitter(block_of_code, this->conf, jit)
        , polyfill_options(GenPolyfillOptions(block_of_code))
        , prepared_load_base(prepared.load_base)
        , prepared_blocks(std::move(prepared.blocks))
    {
        ASSERT(this->conf.page_table_address_space_bits >= 12 && this->conf.page_table_address_space_bits <= 64);
        if (!prepared_blocks.empty()) {
#ifdef DYNARMIC_LLVM_HOT_TIER_RUNTIME
            liveness = HotTier::Liveness::AcquireFromEnv();
            if (liveness) emitter.SetLiveness(liveness.get());
#endif
            ::Common::PerformanceProfile::EnableNativeTransitions(emitter.ProfileSession());
        }
        InstallPreparedBlocks();
    }

    ~Impl() = default;

    HaltReason Run() {
        ASSERT(!is_executing);
        PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&jit_state.halt_reason)));
        ::Common::PerformanceProfile::ResetTransitionHistory(emitter.ProfileSession());
#ifdef DYNARMIC_LLVM_HOT_TIER_RUNTIME
        if (liveness) emitter.ResetLivenessTier();
#endif
        is_executing = true;
        // TODO: Check code alignment
        const CodePtr current_code_ptr = [this] {
            // RSB optimization
            const u32 new_rsb_ptr = (jit_state.rsb_ptr - 1) & A64JitState::RSB_PTR_MASK;
            if (conf.HasOptimization(OptimizationFlag::ReturnStackBuffer) &&
                jit_state.GetUniqueHash() == jit_state.rsb_location_descriptors[new_rsb_ptr]) {
                jit_state.rsb_ptr = new_rsb_ptr;
                return CodePtr(jit_state.rsb_codeptrs[new_rsb_ptr]);
            }
            const auto entry = conf.precompiled_blocks ? GetCurrentPrecompiledBlock() : GetCurrentBlock();
            return CodePtr((uintptr_t(entry) + 15) & ~uintptr_t(15));
        }();
        const HaltReason hr = [this, current_code_ptr] {
            ::Common::PerformanceProfile::ScopedTimer code_timer{::Common::PerformanceProfile::Metric::JitCode};
            in_jit_code = true;
            const auto result = block_of_code.RunCode(&jit_state, current_code_ptr);
            in_jit_code = false;
            return result;
        }();
        PerformRequestedCacheInvalidation(hr);
        is_executing = false;
        return hr;
    }

    HaltReason Step() {
        ASSERT(!is_executing);
        PerformRequestedCacheInvalidation(static_cast<HaltReason>(Atomic::Load(&jit_state.halt_reason)));
        ::Common::PerformanceProfile::ResetTransitionHistory(emitter.ProfileSession());
#ifdef DYNARMIC_LLVM_HOT_TIER_RUNTIME
        if (liveness) emitter.ResetLivenessTier();
#endif
        is_executing = true;
        const CodePtr step_ptr = GetCurrentSingleStep();
        const HaltReason hr = [this, step_ptr] {
            ::Common::PerformanceProfile::ScopedTimer timer{::Common::PerformanceProfile::Metric::JitCode};
            in_jit_code = true;
            const auto result = block_of_code.StepCode(&jit_state, step_ptr);
            in_jit_code = false;
            return result;
        }();
        PerformRequestedCacheInvalidation(hr);
        is_executing = false;
        return hr;
    }

    void ClearCache() {
        std::unique_lock lock{invalidation_mutex};
        invalidate_entire_cache = true;
        HaltExecution(HaltReason::CacheInvalidation);
    }

    void InvalidateCacheRange(u64 start_address, size_t length) {
        std::unique_lock lock{invalidation_mutex};
        const auto end_address = static_cast<u64>(start_address + length - 1);
        const auto range = boost::icl::discrete_interval<u64>::closed(start_address, end_address);
        invalid_cache_ranges.add(range);
        HaltExecution(HaltReason::CacheInvalidation);
    }

    void Reset() {
        ASSERT(!is_executing);
        jit_state = {};
    }

    void HaltExecution(HaltReason hr) {
        Atomic::Or(&jit_state.halt_reason, static_cast<u32>(hr));
    }

    void ClearHalt(HaltReason hr) {
        Atomic::And(&jit_state.halt_reason, ~static_cast<u32>(hr));
    }

    bool HasHaltReason(HaltReason hr) {
        return Has(static_cast<HaltReason>(Atomic::Load(&jit_state.halt_reason)), hr);
    }

    u64 GetSP() const {
        return jit_state.sp;
    }

    void SetSP(u64 value) {
        jit_state.sp = value;
    }

    u64 GetPC() const {
        return jit_state.pc;
    }

    void SetPC(u64 value) {
        jit_state.pc = value;
    }

    u64 GetRegister(size_t index) const {
        if (index == 31)
            return GetSP();
        return jit_state.reg.at(index);
    }

    void SetRegister(size_t index, u64 value) {
        if (index == 31)
            return SetSP(value);
        jit_state.reg.at(index) = value;
    }

    std::array<u64, 31> GetRegisters() const {
        return jit_state.reg;
    }

    void SetRegisters(const std::array<u64, 31>& value) {
        jit_state.reg = value;
    }

    Vector GetVector(size_t index) const {
        return {jit_state.vec.at(index * 2), jit_state.vec.at(index * 2 + 1)};
    }

    void SetVector(size_t index, Vector value) {
        jit_state.vec.at(index * 2) = value[0];
        jit_state.vec.at(index * 2 + 1) = value[1];
    }

    std::array<Vector, 32> GetVectors() const {
        std::array<Vector, 32> ret;
        static_assert(sizeof(ret) == sizeof(jit_state.vec));
        std::memcpy(ret.data(), jit_state.vec.data(), sizeof(jit_state.vec));
        return ret;
    }

    void SetVectors(const std::array<Vector, 32>& value) {
        static_assert(sizeof(value) == sizeof(jit_state.vec));
        std::memcpy(jit_state.vec.data(), value.data(), sizeof(jit_state.vec));
    }

    u32 GetFpcr() const {
        return jit_state.GetFpcr();
    }

    void SetFpcr(u32 value) {
        jit_state.SetFpcr(value);
    }

    u32 GetFpsr() const {
        return jit_state.GetFpsr();
    }

    void SetFpsr(u32 value) {
        jit_state.SetFpsr(value);
    }

    u32 GetPstate() const {
        return jit_state.GetPstate();
    }

    void SetPstate(u32 value) {
        jit_state.SetPstate(value);
    }

    void ClearExclusiveState() {
        jit_state.exclusive_state = 0;
    }

    bool IsExecuting() const {
        return is_executing;
    }

    std::string Disassemble() const {
        const size_t size = reinterpret_cast<const char*>(block_of_code.getCurr()) - reinterpret_cast<const char*>(block_of_code.GetCodeBegin());
        auto const* p = reinterpret_cast<const char*>(block_of_code.GetCodeBegin());
        return Common::DisassembleX64(p, p + size);
    }

private:
    void InstallPreparedBlocks() {
        constexpr std::size_t stub_reserve = 512;
        for (const auto& block : prepared_blocks) {
            if (block_of_code.SpaceRemaining() < stub_reserve) break;
            const auto location = block.candidate.Validate(*conf.callbacks, prepared_load_base);
            if (!location || location->UniqueHash() != block.descriptor) continue;
            block_of_code.EnsureMemoryCommitted(stub_reserve);
            const auto entry = emitter.EmitPrecompiledStub(parent_jit, block.descriptor,
                                                           block.execute, block.context,
                                                           block.sync_virtual_ticks_on_entry);
            precompiled.emplace(block.descriptor, PrecompiledEntry{entry, block.start, block.end, block.owner});
        }
    }

    static CodePtr GetCurrentBlockThunk(void* thisptr) {
        Jit::Impl* this_ = static_cast<Jit::Impl*>(thisptr);
        return this_->GetCurrentBlock();
    }

    static CodePtr GetCurrentPrecompiledBlockThunk(void* thisptr) {
        return static_cast<Jit::Impl*>(thisptr)->GetCurrentPrecompiledBlock();
    }

    CodePtr GetCurrentPrecompiledBlock() {
        const auto descriptor = jit_state.GetUniqueHash();
        if (const auto it = precompiled.find(descriptor); it != precompiled.end()) {
#ifdef DYNARMIC_LLVM_HOT_TIER_RUNTIME
            if (liveness) liveness->Dispatch(descriptor, true);
#endif
            return it->second.entry;
        }
#ifdef DYNARMIC_LLVM_HOT_TIER_RUNTIME
        if (liveness) liveness->Dispatch(descriptor, false);
#endif
        return GetCurrentBlock();
    }

    IR::LocationDescriptor GetCurrentLocation() const {
        return IR::LocationDescriptor{jit_state.GetUniqueHash()};
    }

    CodePtr GetCurrentBlock() {
        return GetBlock(GetCurrentLocation());
    }

    CodePtr GetCurrentSingleStep() {
        const auto descriptor = A64::LocationDescriptor{GetCurrentLocation()}.SetSingleStepping(true);
#ifdef DYNARMIC_LLVM_HOT_TIER_RUNTIME
        if (liveness && conf.precompiled_blocks) liveness->Dispatch(descriptor.UniqueHash(), false);
#endif
        return GetBlock(descriptor);
    }

    CodePtr GetBlock(IR::LocationDescriptor descriptor) {
        if (auto block = emitter.GetBasicBlock(descriptor)) {
            return block->entrypoint;
        }

        ScopedCompileGuestMxcsr compile_fp{jit_state.guest_MXCSR, in_jit_code};

        constexpr size_t MINIMUM_REMAINING_CODESIZE = 1 * 1024 * 1024;
        if (block_of_code.SpaceRemaining() < MINIMUM_REMAINING_CODESIZE) {
            // Immediately evacuate cache
            invalidate_entire_cache = true;
            PerformRequestedCacheInvalidation(HaltReason::CacheInvalidation);
        }
        block_of_code.EnsureMemoryCommitted(MINIMUM_REMAINING_CODESIZE);

        // JIT Compile
        // LocationDescriptor ctor() does important ops (like tflags) do not skip
        auto const arch_descriptor = A64::LocationDescriptor{descriptor};
        conf.callbacks->CompileBegin();
        const bool profiling = ::Common::PerformanceProfile::Enabled();
        const auto compile_start = profiling ? std::chrono::steady_clock::now()
                                             : std::chrono::steady_clock::time_point{};
        ir_block.Reset(arch_descriptor);
        {
            ::Common::PerformanceProfile::ScopedTimer timer{::Common::PerformanceProfile::Metric::JitTranslate};
            A64::Translate(ir_block, arch_descriptor, conf);
        }
        {
            ::Common::PerformanceProfile::ScopedTimer timer{::Common::PerformanceProfile::Metric::JitOptimize};
            Optimization::Optimize(ir_block, conf, polyfill_options);
        }
        const auto ir_ops = profiling ? ir_block.instructions.size() : 0;
        const auto guest_cycles = profiling ? ir_block.CycleCount() : 0;
        const auto emitted = [this] {
            ::Common::PerformanceProfile::ScopedTimer timer{::Common::PerformanceProfile::Metric::JitEmit};
            return emitter.Emit(ir_block);
        }();
        if (profiling) {
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - compile_start);
            ::Common::PerformanceProfile::Record(::Common::PerformanceProfile::Metric::JitCompile, elapsed);
            ::Common::PerformanceProfile::RecordBlockCompilation(emitter.ProfileSession(),
                descriptor.Value(), arch_descriptor.PC(), elapsed, guest_cycles, ir_ops, emitted.size);
        }
        conf.callbacks->CompileEnd();
        return emitted.entrypoint;
    }

    void PerformRequestedCacheInvalidation(HaltReason hr) {
        if (Has(hr, HaltReason::CacheInvalidation)) {
            std::unique_lock lock{invalidation_mutex};

            ClearHalt(HaltReason::CacheInvalidation);

            if (!invalidate_entire_cache && invalid_cache_ranges.empty()) {
                return;
            }

            jit_state.ResetRSB();
            if (invalidate_entire_cache) {
                precompiled.clear();
                block_of_code.ClearCache();
                emitter.ClearCache();
                if (conf.precompiled_blocks) InstallPreparedBlocks();
            } else {
                // Fast dispatch may have cached a prepared stub that this range revokes.
                if (conf.precompiled_blocks && conf.HasOptimization(OptimizationFlag::FastDispatch)) {
                    emitter.ClearFastDispatchTable();
                }
                for (auto it = precompiled.begin(); it != precompiled.end();) {
                    const auto range = boost::icl::discrete_interval<u64>::closed(it->second.start, it->second.end);
                    it = boost::icl::intersects(invalid_cache_ranges, range) ? precompiled.erase(it) : std::next(it);
                }
                emitter.InvalidateCacheRanges(invalid_cache_ranges);
            }
            invalid_cache_ranges.clear();
            invalidate_entire_cache = false;
        }
    }

    IR::Block ir_block = {LocationDescriptor(0, FP::FPCR(0), false)};
    Jit* const parent_jit;
    const UserConfig conf;
    A64JitState jit_state;
    BlockOfCode block_of_code;
    A64EmitX64 emitter;
    Optimization::PolyfillOptions polyfill_options;
    struct PrecompiledEntry {
        CodePtr entry;
        u64 start;
        u64 end;
        std::shared_ptr<void> owner;
    };
    std::unordered_map<u64, PrecompiledEntry> precompiled;
    const u64 prepared_load_base;
    std::vector<ValidatedPrecompiledBlock> prepared_blocks;
#ifdef DYNARMIC_LLVM_HOT_TIER_RUNTIME
    std::shared_ptr<HotTier::Liveness> liveness;
#endif
    bool is_executing = false;
    bool in_jit_code = false;
    bool invalidate_entire_cache = false;
    boost::icl::interval_set<u64> invalid_cache_ranges;
    std::mutex invalidation_mutex;
};

Jit::Jit(UserConfig conf)
        : impl(std::make_unique<Jit::Impl>(this, conf)) {}

Jit::~Jit() = default;

HaltReason Jit::Run() {
    ::Common::PerformanceProfile::ScopedTimer timer{::Common::PerformanceProfile::Metric::JitRun};
    return impl->Run();
}

HaltReason Jit::Step() {
    ::Common::PerformanceProfile::ScopedTimer timer{::Common::PerformanceProfile::Metric::JitRun};
    return impl->Step();
}

void Jit::ClearCache() {
    impl->ClearCache();
}

void Jit::InvalidateCacheRange(u64 start_address, size_t length) {
    impl->InvalidateCacheRange(start_address, length);
}

void Jit::Reset() {
    impl->Reset();
}

void Jit::HaltExecution(HaltReason hr) {
    impl->HaltExecution(hr);
}

void Jit::ClearHalt(HaltReason hr) {
    impl->ClearHalt(hr);
}

bool Jit::HasHaltReason(HaltReason hr) {
    return impl->HasHaltReason(hr);
}

u64 Jit::GetSP() const {
    return impl->GetSP();
}

void Jit::SetSP(u64 value) {
    impl->SetSP(value);
}

u64 Jit::GetPC() const {
    return impl->GetPC();
}

void Jit::SetPC(u64 value) {
    impl->SetPC(value);
}

u64 Jit::GetRegister(size_t index) const {
    return impl->GetRegister(index);
}

void Jit::SetRegister(size_t index, u64 value) {
    impl->SetRegister(index, value);
}

std::array<u64, 31> Jit::GetRegisters() const {
    return impl->GetRegisters();
}

void Jit::SetRegisters(const std::array<u64, 31>& value) {
    impl->SetRegisters(value);
}

Vector Jit::GetVector(size_t index) const {
    return impl->GetVector(index);
}

void Jit::SetVector(size_t index, Vector value) {
    impl->SetVector(index, value);
}

std::array<Vector, 32> Jit::GetVectors() const {
    return impl->GetVectors();
}

void Jit::SetVectors(const std::array<Vector, 32>& value) {
    impl->SetVectors(value);
}

u32 Jit::GetFpcr() const {
    return impl->GetFpcr();
}

void Jit::SetFpcr(u32 value) {
    impl->SetFpcr(value);
}

u32 Jit::GetFpsr() const {
    return impl->GetFpsr();
}

void Jit::SetFpsr(u32 value) {
    impl->SetFpsr(value);
}

u32 Jit::GetPstate() const {
    return impl->GetPstate();
}

void Jit::SetPstate(u32 value) {
    impl->SetPstate(value);
}

void Jit::ClearExclusiveState() {
    impl->ClearExclusiveState();
}

bool Jit::IsExecuting() const {
    return impl->IsExecuting();
}

std::string Jit::Disassemble() const {
    return impl->Disassemble();
}

}  // namespace Dynarmic::A64
