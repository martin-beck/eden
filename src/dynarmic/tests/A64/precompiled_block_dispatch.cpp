// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <xmmintrin.h>

#include <catch2/catch_test_macros.hpp>

#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/A64/precompiled_blocks.h"
#include "dynarmic/interface/exclusive_monitor.h"
#include "dynarmic/tests/A64/testenv.h"
#ifdef DYNARMIC_LLVM_HOT_TIER_RUNTIME
#include "dynarmic/backend/x64/llvm_hot_tier_runtime.h"
#endif

namespace {

void ExecuteIncrement(Dynarmic::A64::Jit& jit, std::int64_t& remaining, void* context) noexcept {
    ++*static_cast<int*>(context);
    jit.SetRegister(0, jit.GetRegister(0) + 1);
    jit.SetPC(0x1044);
    remaining -= 2;
}

void ExecuteAndHalt(Dynarmic::A64::Jit& jit, std::int64_t& remaining, void* context) noexcept {
    ExecuteIncrement(jit, remaining, context);
    jit.HaltExecution(Dynarmic::HaltReason::UserDefined1);
}

void ExecuteWithHostFpChange(Dynarmic::A64::Jit& jit, std::int64_t& remaining, void* context) noexcept {
    ExecuteIncrement(jit, remaining, context);
    _mm_setcsr(_mm_getcsr() ^ 0x4020U);
}

void ExecuteToJit(Dynarmic::A64::Jit& jit, std::int64_t& remaining, void* context) noexcept {
    ++*static_cast<int*>(context);
    jit.SetRegister(0, jit.GetRegister(0) + 1);
    jit.SetPC(0x1048);
    remaining -= 2;
}

struct ScopedLinkExperiment {
    std::optional<std::string> previous;

    ScopedLinkExperiment() {
        if (const char* value = std::getenv("EDEN_A64_PRECOMPILED_LINK_EXPERIMENT")) previous = value;
        Set("1");
    }
    ~ScopedLinkExperiment() { Set(previous ? previous->c_str() : ""); }

    static void Set(const char* value) {
#ifdef _WIN32
        _putenv_s("EDEN_A64_PRECOMPILED_LINK_EXPERIMENT", value);
#else
        if (*value) setenv("EDEN_A64_PRECOMPILED_LINK_EXPERIMENT", value, 1);
        else unsetenv("EDEN_A64_PRECOMPILED_LINK_EXPERIMENT");
#endif
    }
};

struct ScopedFastDispatchExperiment {
    std::optional<std::string> previous_fast;
    std::optional<std::string> previous_link;

    ScopedFastDispatchExperiment() {
        if (const char* value = std::getenv("EDEN_A64_PRECOMPILED_FAST_DISPATCH_EXPERIMENT")) previous_fast = value;
        if (const char* value = std::getenv("EDEN_A64_PRECOMPILED_LINK_EXPERIMENT")) previous_link = value;
        ScopedLinkExperiment::Set("0");
        Set("1");
    }
    ~ScopedFastDispatchExperiment() {
        Set(previous_fast ? previous_fast->c_str() : "");
        ScopedLinkExperiment::Set(previous_link ? previous_link->c_str() : "");
    }

    static void Set(const char* value) {
#ifdef _WIN32
        _putenv_s("EDEN_A64_PRECOMPILED_FAST_DISPATCH_EXPERIMENT", value);
#else
        if (*value) setenv("EDEN_A64_PRECOMPILED_FAST_DISPATCH_EXPERIMENT", value, 1);
        else unsetenv("EDEN_A64_PRECOMPILED_FAST_DISPATCH_EXPERIMENT");
#endif
    }
};

#ifdef DYNARMIC_LLVM_HOT_TIER_RUNTIME
struct ScopedDispatchCounts {
    std::optional<std::string> previous;
    std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("eden-fast-dispatch-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".jsonl");

    ScopedDispatchCounts() {
        if (const char* value = std::getenv("EDEN_A64_HOT_TIER_LIVENESS_JSONL")) previous = value;
#ifdef _WIN32
        _putenv_s("EDEN_A64_HOT_TIER_LIVENESS_JSONL", path.string().c_str());
#else
        setenv("EDEN_A64_HOT_TIER_LIVENESS_JSONL", path.string().c_str(), 1);
#endif
    }
    ~ScopedDispatchCounts() {
#ifdef _WIN32
        _putenv_s("EDEN_A64_HOT_TIER_LIVENESS_JSONL", previous ? previous->c_str() : "");
#else
        if (previous) setenv("EDEN_A64_HOT_TIER_LIVENESS_JSONL", previous->c_str(), 1);
        else unsetenv("EDEN_A64_HOT_TIER_LIVENESS_JSONL");
#endif
        std::error_code error;
        std::filesystem::remove(path, error);
    }

    std::pair<std::uint64_t, std::uint64_t> FinalCounts() const {
        std::ifstream input{path};
        std::string line, last;
        while (std::getline(input, line)) last = std::move(line);
        if (last.find("\"final\":true") == std::string::npos ||
            last.find("\"dispatch_scope\":\"lookup\"") == std::string::npos) {
            throw std::runtime_error("Missing final dispatch snapshot");
        }
        const auto count = [&](std::string_view field) {
            const auto offset = last.find(field);
            if (offset == std::string::npos) throw std::runtime_error("Missing dispatch count");
            const auto* begin = last.data() + offset + field.size();
            std::uint64_t value{};
            const auto result = std::from_chars(begin, last.data() + last.size(), value);
            if (result.ec != std::errc{} || result.ptr == begin) {
                throw std::runtime_error("Invalid dispatch count");
            }
            return value;
        };
        return {count("\"selected_dispatches\":"), count("\"jit_dispatches\":")};
    }
};

struct SvcBridgeEnv : A64TestEnv {
    Dynarmic::A64::Jit* jit{};
    bool halt{};
    std::vector<std::string> events;
    std::uint32_t immediate{};
    std::uint64_t callback_pc{};
    std::uint64_t callback_x0{};
    std::uint64_t callback_sp{};
    std::uint32_t callback_pstate{};
    bool callback_executing{};

    void CallSVC(std::uint32_t value) override {
        events.emplace_back("svc");
        immediate = value;
        callback_pc = jit->GetPC();
        callback_x0 = jit->GetRegister(0);
        callback_sp = jit->GetSP();
        callback_pstate = jit->GetPstate();
        callback_executing = jit->IsExecuting();
        if (halt) jit->HaltExecution(Dynarmic::HaltReason::UserDefined1);
    }

    void AddTicks(std::uint64_t ticks) override {
        events.emplace_back("ticks:" + std::to_string(ticks));
        A64TestEnv::AddTicks(ticks);
    }
};

struct ScriptedClockEnv : A64TestEnv {
    Dynarmic::A64::Jit* jit{};
    std::vector<std::uint64_t> script;
    std::vector<std::string> events;
    std::size_t reads{};
    std::size_t halt_after_read{};
    std::size_t tick_queries{};
    std::size_t tick_charges{};
    std::size_t compilations{};
    bool executing_at_read{};

    std::uint64_t GetCNTPCT() override {
        events.emplace_back("counter:" + std::to_string(reads));
        executing_at_read = jit->IsExecuting();
        const auto index = reads++;
        if (reads >= (halt_after_read ? halt_after_read : script.size())) {
            jit->HaltExecution(Dynarmic::HaltReason::UserDefined1);
        }
        return index < script.size() ? script[index] : 0;
    }

    void CompileBegin() override { ++compilations; }

    void AddTicks(std::uint64_t ticks) override {
        ++tick_charges;
        events.emplace_back("ticks:" + std::to_string(ticks));
        A64TestEnv::AddTicks(ticks);
    }

    std::uint64_t GetTicksRemaining() override {
        ++tick_queries;
        return A64TestEnv::GetTicksRemaining();
    }

    void MemoryWrite(std::uint64_t address, std::uint64_t value, std::size_t size) override {
        events.emplace_back("write:" + std::to_string(address) + ":" + std::to_string(size));
        A64TestEnv::MemoryWrite(address, value, size);
    }
};

struct CountedSvcEntry {
    Dynarmic::A64::PrecompiledBlock original;
    std::size_t calls{};
};

void ExecuteCountedSvc(Dynarmic::A64::Jit& jit, std::int64_t& remaining, void* context) noexcept {
    auto& entry = *static_cast<CountedSvcEntry*>(context);
    ++entry.calls;
    entry.original.execute(jit, remaining, entry.original.context);
}

std::shared_ptr<CountedSvcEntry> CountSvcEntry(Dynarmic::A64::PrecompiledBlock& block) {
    auto counter = std::make_shared<CountedSvcEntry>(CountedSvcEntry{block, 0});
    block.execute = ExecuteCountedSvc;
    block.context = counter.get();
    block.owner = counter;
    return counter;
}

struct ScopedRsbExperiment {
    std::optional<std::string> previous;

    ScopedRsbExperiment() {
        if (const char* value = std::getenv("EDEN_A64_PRECOMPILED_RSB_EXPERIMENT")) previous = value;
    }
    ~ScopedRsbExperiment() { Set(previous ? previous->c_str() : nullptr); }

    static void Set(const char* value) {
#ifdef _WIN32
        _putenv_s("EDEN_A64_PRECOMPILED_RSB_EXPERIMENT", value ? value : "");
#else
        if (value) setenv("EDEN_A64_PRECOMPILED_RSB_EXPERIMENT", value, 1);
        else unsetenv("EDEN_A64_PRECOMPILED_RSB_EXPERIMENT");
#endif
    }
};
#endif

#ifdef DYNARMIC_LLVM_HOT_TIER_RUNTIME
struct ScopedMinWords {
    std::optional<std::string> previous;

    ScopedMinWords() {
        if (const char* value = std::getenv("EDEN_A64_HOT_TIER_MIN_WORDS")) previous = value;
    }
    ~ScopedMinWords() { Set(previous ? previous->c_str() : nullptr); }

    static void Set(const char* value) {
#ifdef _WIN32
        _putenv_s("EDEN_A64_HOT_TIER_MIN_WORDS", value ? value : "");
#else
        if (value) setenv("EDEN_A64_HOT_TIER_MIN_WORDS", value, 1);
        else unsetenv("EDEN_A64_HOT_TIER_MIN_WORDS");
#endif
    }
};

struct ScopedPageTableReads {
    std::optional<std::string> previous;

    ScopedPageTableReads() {
        if (const char* value = std::getenv("EDEN_A64_HOT_TIER_PAGE_TABLE_READS")) previous = value;
    }
    ~ScopedPageTableReads() { Set(previous ? previous->c_str() : nullptr); }

    static void Set(const char* value) {
#ifdef _WIN32
        _putenv_s("EDEN_A64_HOT_TIER_PAGE_TABLE_READS", value ? value : "");
#else
        if (value) setenv("EDEN_A64_HOT_TIER_PAGE_TABLE_READS", value, 1);
        else unsetenv("EDEN_A64_HOT_TIER_PAGE_TABLE_READS");
#endif
    }
};

struct ScopedSkipWrites {
    std::optional<std::string> previous;

    ScopedSkipWrites() {
        if (const char* value = std::getenv("EDEN_A64_HOT_TIER_SKIP_WRITES")) previous = value;
    }
    ~ScopedSkipWrites() { Set(previous ? previous->c_str() : nullptr); }

    static void Set(const char* value) {
#ifdef _WIN32
        _putenv_s("EDEN_A64_HOT_TIER_SKIP_WRITES", value ? value : "");
#else
        if (value) setenv("EDEN_A64_HOT_TIER_SKIP_WRITES", value, 1);
        else unsetenv("EDEN_A64_HOT_TIER_SKIP_WRITES");
#endif
    }
};

struct ScopedVirtualCntpct {
    std::optional<std::string> previous;

    ScopedVirtualCntpct() {
        if (const char* value = std::getenv("EDEN_A64_HOT_TIER_VIRTUAL_CNTPCT")) previous = value;
    }
    ~ScopedVirtualCntpct() { Set(previous ? previous->c_str() : nullptr); }

    static void Set(const char* value) {
#ifdef _WIN32
        _putenv_s("EDEN_A64_HOT_TIER_VIRTUAL_CNTPCT", value ? value : "");
#else
        if (value) setenv("EDEN_A64_HOT_TIER_VIRTUAL_CNTPCT", value, 1);
        else unsetenv("EDEN_A64_HOT_TIER_VIRTUAL_CNTPCT");
#endif
    }
};
#endif

}  // namespace

#ifdef DYNARMIC_LLVM_HOT_TIER_RUNTIME
TEST_CASE("A64 LLVM virtual CNTPCT synchronizes at prepared entry", "[a64][hot-block][llvm]") {
    ScopedMinWords min_words;
    ScopedSkipWrites skip_writes;
    ScopedVirtualCntpct virtual_cntpct;
    ScopedMinWords::Set(nullptr);
    ScopedSkipWrites::Set(nullptr);
    constexpr std::uint64_t base = 0x1000;
    constexpr std::uint64_t pc = 0x1048;
    struct Env : A64TestEnv {
        Dynarmic::A64::Jit* jit{};
        std::vector<std::uint64_t> counter_ticks;
        std::vector<std::uint64_t> charges;
        std::size_t counter_calls{};

        void AddTicks(std::uint64_t ticks) override {
            charges.push_back(ticks);
            A64TestEnv::AddTicks(ticks);
        }
        std::uint64_t GetCNTPCT() override {
            counter_ticks.push_back(ticks_left);
            if (++counter_calls == 2) jit->HaltExecution(Dynarmic::HaltReason::UserDefined1);
            return A64TestEnv::GetCNTPCT();
        }
    } native_env, baseline_env;
    const std::vector<std::uint32_t> words{
        0x91000463, 0x14000001, // ADD X3, X3, #1; B to first counter.
        0xd53be020, 0x91000401, 0xf1000442, 0x14000001, // MRS; ADD; SUBS; B.
        0xd53be024, 0x91000484, 0x14000000, // Fallback MRS; ADD; B .
    };
    native_env.code_mem_start_address = baseline_env.code_mem_start_address = 0x1040;
    native_env.code_mem = baseline_env.code_mem = words;
    const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        pc, pc, base, pc - base, 100, {words[2], words[3], words[4], words[5]});
    REQUIRE(candidate);
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &native_env;
    ScopedVirtualCntpct::Set(nullptr);
    REQUIRE(Dynarmic::A64::HotTier::Prepare({*candidate}, base, config).rejected == 1);
    ScopedVirtualCntpct::Set("true");
    REQUIRE(Dynarmic::A64::HotTier::Prepare({*candidate}, base, config).rejected == 1);
    ScopedVirtualCntpct::Set("1");
    config.enable_cycle_counting = false;
    REQUIRE(Dynarmic::A64::HotTier::Prepare({*candidate}, base, config).rejected == 1);
    config.enable_cycle_counting = true;
    config.wall_clock_cntpct = true;
    REQUIRE(Dynarmic::A64::HotTier::Prepare({*candidate}, base, config).rejected == 1);
    config.wall_clock_cntpct = false;
    const auto prepared = Dynarmic::A64::HotTier::Prepare({*candidate}, base, config);
    REQUIRE(prepared.rejected == 0);
    REQUIRE(prepared.blocks->blocks.size() == 1);
    auto counted = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>(*prepared.blocks);
    auto entry = CountSvcEntry(counted->blocks.front());
    config.precompiled_blocks = counted;
    Dynarmic::A64::Jit native{config};
    native_env.jit = &native;
    config.callbacks = &baseline_env;
    config.precompiled_blocks.reset();
    config.optimizations &= ~(Dynarmic::OptimizationFlag::BlockLinking |
                              Dynarmic::OptimizationFlag::FastDispatch |
                              Dynarmic::OptimizationFlag::ReturnStackBuffer);
    Dynarmic::A64::Jit baseline{config};
    baseline_env.jit = &baseline;

    for (const auto budget : {2ULL, 3ULL, 5ULL, 9ULL, 20ULL}) {
        for (auto* env : {&native_env, &baseline_env}) {
            env->ticks_left = budget;
            env->counter_ticks.clear();
            env->charges.clear();
            env->counter_calls = 0;
        }
        for (auto* jit : {&native, &baseline}) {
            jit->Reset();
            jit->SetPC(budget == 2 ? pc : 0x1040);
            jit->SetRegister(2, 10);
            jit->SetRegister(3, 0x1234);
            jit->SetSP(0x1080);
            jit->SetPstate(0xf0000000);
            jit->SetFpcr(0);
            jit->SetFpsr(0);
        }
        const auto hits = entry->calls;
        const auto native_reason = native.Run();
        const auto baseline_reason = baseline.Run();
        INFO("budget=" << budget);
        REQUIRE(native_reason == baseline_reason);
        REQUIRE(native.GetPC() == baseline.GetPC());
        REQUIRE(native.GetRegisters() == baseline.GetRegisters());
        REQUIRE(native.GetVectors() == baseline.GetVectors());
        REQUIRE(native.GetSP() == baseline.GetSP());
        REQUIRE(native.GetPstate() == baseline.GetPstate());
        REQUIRE(native.GetFpcr() == baseline.GetFpcr());
        REQUIRE(native.GetFpsr() == baseline.GetFpsr());
        REQUIRE(native_env.ticks_left == baseline_env.ticks_left);
        REQUIRE(native_env.counter_ticks == baseline_env.counter_ticks);
        REQUIRE(native_env.charges == baseline_env.charges);
        REQUIRE(entry->calls > hits);
        if (budget == 20) {
            REQUIRE(native_env.counter_ticks == std::vector<std::uint64_t>{18, 14});
        } else if (budget == 2) {
            REQUIRE(native_env.counter_ticks == std::vector<std::uint64_t>{2});
        }
    }

    const auto compare_after_invalidation = [&](bool expect_prepared, bool full_clear) {
        for (auto* env : {&native_env, &baseline_env}) {
            env->ticks_left = 20;
            env->counter_ticks.clear();
            env->charges.clear();
            env->counter_calls = 0;
        }
        for (auto* jit : {&native, &baseline}) {
            jit->Reset();
            jit->SetPC(0x1040);
            jit->SetRegister(2, 10);
            jit->SetRegister(3, 0x1234);
            jit->SetSP(0x1080);
            jit->SetPstate(0xf0000000);
            jit->SetFpcr(0);
            jit->SetFpsr(0);
            if (full_clear) jit->ClearCache();
            else jit->InvalidateCacheRange(pc, 4);
        }
        const auto hits = entry->calls;
        const auto native_reason = native.Run();
        const auto baseline_reason = baseline.Run();
        INFO("prepared=" << expect_prepared << " full_clear=" << full_clear);
        REQUIRE(native_reason == baseline_reason);
        REQUIRE(native.GetPC() == baseline.GetPC());
        REQUIRE(native.GetRegisters() == baseline.GetRegisters());
        REQUIRE(native.GetVectors() == baseline.GetVectors());
        REQUIRE(native.GetSP() == baseline.GetSP());
        REQUIRE(native.GetPstate() == baseline.GetPstate());
        REQUIRE(native.GetFpcr() == baseline.GetFpcr());
        REQUIRE(native.GetFpsr() == baseline.GetFpsr());
        REQUIRE(native_env.ticks_left == baseline_env.ticks_left);
        REQUIRE(native_env.counter_ticks == baseline_env.counter_ticks);
        if (expect_prepared) {
            REQUIRE(native_env.counter_ticks == std::vector<std::uint64_t>{18, 14});
        } else {
            REQUIRE(native_env.counter_ticks == std::vector<std::uint64_t>{14});
        }
        REQUIRE(native_env.charges == baseline_env.charges);
        REQUIRE(entry->calls == hits + (expect_prepared ? 1 : 0));
    };

    compare_after_invalidation(true, true); // Unchanged bytes reinstall the flagged stub.
    native_env.code_mem[2] = baseline_env.code_mem[2] = 0xd503201f; // Replace MRS with NOP.
    compare_after_invalidation(false, false); // Range invalidation revokes the prepared entry.
    compare_after_invalidation(false, true); // A full clear cannot reinstall changed bytes.
}

TEST_CASE("A64 LLVM virtual CNTPCT rejects a read behind an elided NOP and repeated reads", "[a64][hot-block][llvm]") {
    ScopedMinWords min_words;
    ScopedSkipWrites skip_writes;
    ScopedVirtualCntpct virtual_cntpct;
    ScopedMinWords::Set(nullptr);
    ScopedSkipWrites::Set(nullptr);
    ScopedVirtualCntpct::Set("1");
    constexpr std::uint64_t base = 0x1000;
    constexpr std::uint64_t pc = 0x1040;
    for (const auto& words : {
             std::vector<std::uint32_t>{0xd503201f, 0xd53be021, 0x14000000},
             std::vector<std::uint32_t>{0xd53be020, 0x91000400, 0xd53be021, 0x14000000},
         }) {
        A64TestEnv env;
        env.code_mem_start_address = pc;
        env.code_mem = words;
        const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
            pc, pc, base, pc - base, static_cast<std::uint32_t>(words.size() * 4), words);
        REQUIRE(candidate);
        Dynarmic::A64::UserConfig config{};
        config.callbacks = &env;
        const auto prepared = Dynarmic::A64::HotTier::Prepare({*candidate}, base, config);
        REQUIRE(prepared.rejected == 1);
        REQUIRE(prepared.blocks->blocks.empty());
    }
}

TEST_CASE("A64 LLVM wall-clock CNTPCT calls stay ordered and virtual ticks reject", "[a64][hot-block][llvm]") {
    ScopedMinWords min_words;
    ScopedSkipWrites skip_writes;
    ScopedVirtualCntpct virtual_cntpct;
    ScopedMinWords::Set(nullptr);
    ScopedSkipWrites::Set(nullptr);
    ScopedVirtualCntpct::Set(nullptr);
    constexpr std::uint64_t base = 0x1000;
    constexpr std::uint64_t pc = 0x1040;
    const std::vector<std::uint32_t> words{
        0xd53be020, // mrs x0, cntpct_el0
        0x91000400, // add x0, x0, #1
        0xd53be021, // mrs x1, cntpct_el0
        0xca010002, // eor x2, x0, x1
        0x14000000, // b .
    };
    const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(pc, pc, base, pc - base, 100, words);
    REQUIRE(candidate);
    ScriptedClockEnv gate_env;
    gate_env.code_mem_start_address = pc;
    gate_env.code_mem = words;
    Dynarmic::A64::UserConfig gate{};
    gate.callbacks = &gate_env;
    for (const auto& [wall, cycles] : {std::pair{false, true}, std::pair{false, false}, std::pair{true, true}}) {
        gate.wall_clock_cntpct = wall;
        gate.enable_cycle_counting = cycles;
        const auto rejected = Dynarmic::A64::HotTier::Prepare({*candidate}, base, gate);
        REQUIRE(rejected.rejected == 1);
        REQUIRE(rejected.blocks->blocks.empty());
    }
    gate.wall_clock_cntpct = true;
    gate.enable_cycle_counting = false;
    const auto wall_prepared = Dynarmic::A64::HotTier::Prepare({*candidate}, base, gate);
    REQUIRE(wall_prepared.rejected == 0);
    auto counted = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>(*wall_prepared.blocks);
    auto wall_entry = CountSvcEntry(counted->blocks.front());
    gate.precompiled_blocks = counted;
    gate.wall_clock_cntpct = false;
    gate.enable_cycle_counting = true;
    gate_env.script = {0x1122334455667788ULL};
    Dynarmic::A64::Jit virtual_ticks{gate};
    gate_env.jit = &virtual_ticks;
    virtual_ticks.SetPC(pc);
    gate_env.ticks_left = 8;
    REQUIRE(virtual_ticks.Run() == Dynarmic::HaltReason::UserDefined1);
    REQUIRE(gate_env.reads == 1);
    REQUIRE(wall_entry->calls == 0);

    const auto run = [&](bool native) {
        ScriptedClockEnv env;
        env.code_mem_start_address = pc;
        env.code_mem = words;
        env.script = {0x123456789abcdef0ULL, 0xfedcba9876543210ULL};
        Dynarmic::A64::UserConfig config{};
        config.callbacks = &env;
        config.wall_clock_cntpct = true;
        config.enable_cycle_counting = false;
        std::shared_ptr<CountedSvcEntry> entry;
        if (native) {
            const auto prepared = Dynarmic::A64::HotTier::Prepare({*candidate}, base, config);
            REQUIRE(prepared.rejected == 0);
            REQUIRE(prepared.blocks->blocks.size() == 1);
            auto counted = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>(*prepared.blocks);
            entry = CountSvcEntry(counted->blocks.front());
            config.precompiled_blocks = counted;
        }
        Dynarmic::A64::Jit jit{config};
        env.jit = &jit;
        jit.SetPC(pc);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = 8;
        REQUIRE(jit.Run() == Dynarmic::HaltReason::UserDefined1);
        if (entry) REQUIRE(entry->calls == 1);
        REQUIRE(env.reads == 2);
        REQUIRE(env.executing_at_read);
        REQUIRE(env.events[0] == "counter:0");
        REQUIRE(env.events[1] == "counter:1");
        REQUIRE(jit.GetRegister(0) == env.script[0] + 1);
        REQUIRE(jit.GetRegister(1) == env.script[1]);
        REQUIRE(jit.GetRegister(2) == ((env.script[0] + 1) ^ env.script[1]));
        REQUIRE(env.ticks_left == 8);
        return std::tuple{jit.GetRegisters(), jit.GetSP(), jit.GetPC(), jit.GetPstate(),
                          jit.GetFpcr(), jit.GetFpsr(), jit.GetVectors(), env.events, env.ticks_left};
    };
    REQUIRE(run(true) == run(false));
}

TEST_CASE("A64 LLVM wall-clock CNTPCT continues across prepared entries without tick callbacks", "[a64][hot-block][llvm]") {
    ScopedMinWords min_words;
    ScopedSkipWrites skip_writes;
    ScopedMinWords::Set(nullptr);
    ScopedSkipWrites::Set(nullptr);
    constexpr std::uint64_t base = 0x1000;
    constexpr std::uint64_t first_pc = 0x1040;
    constexpr std::uint64_t second_pc = first_pc + 8;
    const std::vector<std::uint32_t> words{
        0xd53be020, 0x14000001, // MRS X0, CNTPCT; B second_pc
        0xd53be021, 0x14000000, // MRS X1, CNTPCT; B .
    };
    const auto first = Dynarmic::A64::HotBlockCandidate::FromProfile(
        first_pc, first_pc, base, first_pc - base, 20, {words[0], words[1]});
    const auto second = Dynarmic::A64::HotBlockCandidate::FromProfile(
        second_pc, second_pc, base, second_pc - base, 20, {words[2], words[3]});
    REQUIRE(first);
    REQUIRE(second);

    const auto run = [&](bool native) {
        ScriptedClockEnv env;
        env.code_mem_start_address = first_pc;
        env.code_mem = words;
        env.script = {0x1122334455667788ULL, 0x8877665544332211ULL};
        Dynarmic::A64::UserConfig config{};
        config.callbacks = &env;
        config.wall_clock_cntpct = true;
        config.enable_cycle_counting = false;
        std::shared_ptr<CountedSvcEntry> first_entry, second_entry;
        if (native) {
            const auto prepared = Dynarmic::A64::HotTier::Prepare({*first, *second}, base, config);
            REQUIRE(prepared.rejected == 0);
            REQUIRE(prepared.blocks->blocks.size() == 2);
            auto counted = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>(*prepared.blocks);
            first_entry = CountSvcEntry(counted->blocks[0]);
            second_entry = CountSvcEntry(counted->blocks[1]);
            config.precompiled_blocks = counted;
        }
        Dynarmic::A64::Jit jit{config};
        env.jit = &jit;
        const auto reset = [&] {
            jit.Reset();
            jit.SetPC(first_pc);
            jit.SetFpcr(0);
            jit.SetFpsr(0);
            env.reads = 0;
            env.events.clear();
            env.tick_queries = 0;
            env.tick_charges = 0;
            env.ticks_left = 8;
        };
        const auto snapshot = [&] {
            return std::tuple{jit.GetRegisters(), jit.GetSP(), jit.GetPC(), jit.GetPstate(),
                              jit.GetFpcr(), jit.GetFpsr(), jit.GetVectors()};
        };

        // A cold dispatcher lookup can compile under guest MXCSR and set IXC.
        // Warm both JIT blocks, then compare cache hits from identical state.
        reset();
        REQUIRE(jit.Run() == Dynarmic::HaltReason::UserDefined1);
        REQUIRE(env.reads == 2);
        const auto warmed_compilations = env.compilations;
        if (!native) REQUIRE(warmed_compilations >= 2);

        reset();
        env.halt_after_read = 1;
        REQUIRE(jit.Run() == Dynarmic::HaltReason::UserDefined1);
        REQUIRE(env.reads == 1);
        REQUIRE(jit.GetPC() == second_pc);
        REQUIRE(jit.GetFpsr() == 0);
        const auto after_first = snapshot();
        env.halt_after_read = 2;
        REQUIRE(jit.Run() == Dynarmic::HaltReason::UserDefined1);
        REQUIRE(env.reads == 2);
        REQUIRE(jit.GetPC() == second_pc + 4);
        REQUIRE(jit.GetFpsr() == 0);
        const auto after_second = snapshot();

        reset();
        env.halt_after_read = 2;
        REQUIRE(jit.Run() == Dynarmic::HaltReason::UserDefined1);
        REQUIRE(env.reads == 2);
        REQUIRE(env.executing_at_read);
        REQUIRE(env.events == std::vector<std::string>{"counter:0", "counter:1"});
        REQUIRE(env.tick_queries == 0);
        REQUIRE(env.tick_charges == 0);
        REQUIRE(env.ticks_left == 8);
        REQUIRE(env.compilations == warmed_compilations);
        REQUIRE(jit.GetFpsr() == 0);
        REQUIRE(jit.GetRegister(0) == env.script[0]);
        REQUIRE(jit.GetRegister(1) == env.script[1]);
        if (native) {
            REQUIRE(first_entry->calls == 3);
            REQUIRE(second_entry->calls == 3);
        }
        return std::tuple{after_first, after_second, snapshot(), env.events, env.ticks_left};
    };
    const auto prepared_state = run(true);
    const auto jit_state = run(false);
    REQUIRE(prepared_state == jit_state);
}

TEST_CASE("A64 LLVM wall-clock CNTPCT pinned candidates match JIT", "[a64][hot-block][llvm]") {
    ScopedMinWords min_words;
    ScopedSkipWrites skip_writes;
    ScopedMinWords::Set(nullptr);
    ScopedSkipWrites::Set(nullptr);
    constexpr std::uint64_t base = 0x80171000;
    for (const auto& [pc, words] : {
             std::pair{0x8021c9a8ULL, std::vector<std::uint32_t>{
                 0xd53be020, 0xa94babe2, 0xcb020000, 0xd2804e22, 0x8b0a0e81, 0x9b027c00, 0xb201f3e2,
                 0xf2955562, 0x9bc27c00, 0xd343fc00, 0xf81f8020, 0x310006df, 0x54000260}},
             std::pair{0x8021c994ULL, std::vector<std::uint32_t>{
                 0xd53be022, 0xf94067e1, 0xaa1503e0, 0xf9005fe2, 0xd63f0020}}}) {
        const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
            pc, pc, base, static_cast<std::uint32_t>(pc - base), 98, words);
        REQUIRE(candidate);
        const auto run = [&](bool native) {
            ScriptedClockEnv env;
            env.code_mem_start_address = pc;
            env.code_mem = words;
            env.script = {0x123456789abcdef0ULL};
            Dynarmic::A64::UserConfig config{};
            config.callbacks = &env;
            config.wall_clock_cntpct = true;
            config.enable_cycle_counting = false;
            std::shared_ptr<CountedSvcEntry> entry;
            if (native) {
                const auto prepared = Dynarmic::A64::HotTier::Prepare({*candidate}, base, config);
                REQUIRE(prepared.rejected == 0);
                REQUIRE(prepared.blocks->blocks.size() == 1);
                auto counted = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>(*prepared.blocks);
                entry = CountSvcEntry(counted->blocks.front());
                config.precompiled_blocks = counted;
            }
            Dynarmic::A64::Jit jit{config};
            env.jit = &jit;
            jit.SetPC(pc);
            jit.SetSP(0x4000);
            for (std::size_t i = 0; i < 31; ++i) jit.SetRegister(i, 0x1000 + i * 8);
            jit.SetFpcr(0);
            jit.SetFpsr(0);
            env.ticks_left = 32;
            REQUIRE(jit.Run() == Dynarmic::HaltReason::UserDefined1);
            REQUIRE(env.reads == 1);
            if (entry) REQUIRE(entry->calls == 1);
            return std::tuple{jit.GetRegisters(), jit.GetSP(), jit.GetPC(), jit.GetPstate(),
                              jit.GetFpcr(), jit.GetFpsr(), jit.GetVectors(), env.modified_memory, env.events};
        };
        REQUIRE(run(true) == run(false));
    }
}

TEST_CASE("A64 LLVM wall-clock CNTPCT revokes changed code", "[a64][hot-block][llvm]") {
    ScopedMinWords min_words;
    ScopedSkipWrites skip_writes;
    ScopedMinWords::Set(nullptr);
    ScopedSkipWrites::Set(nullptr);
    constexpr std::uint64_t base = 0x1000;
    constexpr std::uint64_t pc = 0x1040;
    ScriptedClockEnv env;
    env.code_mem_start_address = pc;
    env.code_mem = {0xd53be020, 0x14000000}; // MRS X0, CNTPCT; B .
    const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(pc, pc, base, pc - base, 20, env.code_mem);
    REQUIRE(candidate);
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.wall_clock_cntpct = true;
    config.enable_cycle_counting = false;
    const auto prepared = Dynarmic::A64::HotTier::Prepare({*candidate}, base, config);
    REQUIRE(prepared.rejected == 0);
    REQUIRE(prepared.blocks->blocks.size() == 1);
    auto counted = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>(*prepared.blocks);
    auto entry = CountSvcEntry(counted->blocks.front());
    config.precompiled_blocks = counted;
    Dynarmic::A64::Jit jit{config};
    env.jit = &jit;
    const auto run = [&](std::uint64_t value, std::size_t native_calls, bool changed) {
        jit.ClearHalt();
        jit.SetPC(pc);
        env.reads = 0;
        env.events.clear();
        env.script = {value};
        env.ticks_left = 4;
        REQUIRE(jit.Run() == Dynarmic::HaltReason::UserDefined1);
        REQUIRE(env.reads == 1);
        REQUIRE(entry->calls == native_calls);
        REQUIRE(jit.GetRegister(changed ? 1 : 0) == value);
    };
    run(0x1020304050607080ULL, 1, false);
    env.code_mem[0] = 0xd53be021; // MRS X1, CNTPCT changes the candidate identity.
    jit.InvalidateCacheRange(pc, 4);
    run(0x8877665544332211ULL, 1, true);
    jit.ClearCache();
    run(0x1122334455667788ULL, 1, true);
    env.code_mem[0] = 0xd53be020;
    jit.ClearCache();
    run(0xaabbccddeeff0011ULL, 2, false);
}

TEST_CASE("A64 LLVM allowlisted SVC bridge matches callback and CheckHalt", "[a64][hot-block][llvm]") {
    ScopedMinWords min_words;
    ScopedSkipWrites skip_writes;
    ScopedRsbExperiment rsb_setting;
    ScopedMinWords::Set(nullptr);
    ScopedSkipWrites::Set(nullptr);
    constexpr std::uint64_t recorded_base = 0x80171000;
    for (const auto& [recorded_pc, word, immediate] : {
             std::tuple{0x8034cab8ULL, 0xd4000421U, 0x21U},
             std::tuple{0x8034cac8ULL, 0xd40004e1U, 0x27U}}) {
        for (const auto rebase : {0ULL, 0x100000ULL}) {
            for (const bool rsb : {false, true}) {
                ScopedRsbExperiment::Set(rsb ? "1" : "0");
                const auto base = recorded_base + rebase;
                const auto pc = recorded_pc + rebase;
                for (const bool halt : {false, true}) {
                    const auto run = [&](bool native) {
                        SvcBridgeEnv env;
                        env.code_mem_start_address = pc;
                        env.code_mem = {word, 0x14000000}; // SVC; B .
                        env.halt = halt;
                        const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
                            recorded_pc, recorded_pc, recorded_base,
                            static_cast<std::uint32_t>(recorded_pc - recorded_base), 8, {word});
                        REQUIRE(candidate);
                        Dynarmic::A64::UserConfig config{};
                        config.callbacks = &env;
                        std::shared_ptr<CountedSvcEntry> entry;
                        if (native) {
                            const auto batch = Dynarmic::A64::HotTier::Prepare({*candidate}, base, config);
                            REQUIRE(batch.rejected == 0);
                            REQUIRE(batch.blocks->blocks.size() == 1);
                            auto counted = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>(*batch.blocks);
                            entry = CountSvcEntry(counted->blocks.front());
                            config.precompiled_blocks = counted;
                        }
                        Dynarmic::A64::Jit jit{config};
                        env.jit = &jit;
                        jit.SetPC(pc);
                        jit.SetRegister(0, 0x123456789abcdef0ULL);
                        jit.SetSP(0x171800);
                        jit.SetPstate(0xa0000000);
                        env.ticks_left = 2;
                        const auto reason = jit.Run();
                        if (entry) REQUIRE(entry->calls == 1);
                        REQUIRE(env.events == (halt ? std::vector<std::string>{"svc", "ticks:1"} :
                                                    std::vector<std::string>{"svc", "ticks:2"}));
                        REQUIRE(env.immediate == immediate);
                        REQUIRE(env.callback_pc == pc + 4);
                        REQUIRE(env.callback_x0 == 0x123456789abcdef0ULL);
                        REQUIRE(env.callback_sp == 0x171800);
                        REQUIRE(env.callback_pstate == 0xa0000000);
                        REQUIRE(env.callback_executing);
                        REQUIRE(jit.GetPC() == pc + 4);
                        REQUIRE(env.ticks_left == (halt ? 1 : 0));
                        REQUIRE(reason == (halt ? Dynarmic::HaltReason::UserDefined1 : Dynarmic::HaltReason{}));
                        return std::tuple{jit.GetRegisters(), jit.GetSP(), jit.GetPC(), jit.GetPstate(),
                                          jit.GetFpcr(), jit.GetFpsr(), jit.GetVectors()};
                    };
                    REQUIRE(run(true) == run(false));
                }
            }
        }
    }
}

TEST_CASE("A64 LLVM allowlisted SVC bridge revokes changed code", "[a64][hot-block][llvm]") {
    ScopedMinWords min_words;
    ScopedSkipWrites skip_writes;
    ScopedRsbExperiment rsb;
    ScopedLinkExperiment link;
    ScopedMinWords::Set(nullptr);
    ScopedSkipWrites::Set(nullptr);
    ScopedRsbExperiment::Set("1");
    constexpr std::uint64_t base = 0x80171000;
    constexpr std::uint64_t pc = 0x8034cab8;
    SvcBridgeEnv env;
    env.halt = true;
    env.code_mem_start_address = pc;
    env.code_mem = {0xd4000421};
    const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        pc, pc, base, static_cast<std::uint32_t>(pc - base), 4, {env.code_mem[0]});
    REQUIRE(candidate);
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    const auto batch = Dynarmic::A64::HotTier::Prepare({*candidate}, base, config);
    REQUIRE(batch.blocks->blocks.size() == 1);
    auto counted = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>(*batch.blocks);
    auto entry = CountSvcEntry(counted->blocks.front());
    config.precompiled_blocks = counted;
    Dynarmic::A64::Jit jit{config};
    env.jit = &jit;
    const auto run = [&](std::uint32_t expected, std::size_t entries) {
        jit.ClearHalt();
        jit.SetPC(pc);
        env.ticks_left = 1;
        REQUIRE(jit.Run() == Dynarmic::HaltReason::UserDefined1);
        REQUIRE(env.immediate == expected);
        REQUIRE(env.callback_pc == pc + 4);
        REQUIRE(env.ticks_left == 0);
        REQUIRE(entry->calls == entries);
    };
    run(0x21, 1);
    env.code_mem[0] = 0xd4000461; // SVC #0x23, no longer the prepared candidate.
    jit.InvalidateCacheRange(pc, 4);
    run(0x23, 1);
    jit.ClearCache();
    run(0x23, 1);
    env.code_mem[0] = 0xd4000421;
    jit.ClearCache();
    run(0x21, 2);

    for (const auto other_word : {0xd4000461U, 0xd4000501U}) {
        SvcBridgeEnv other;
        other.code_mem_start_address = pc;
        other.code_mem = {other_word};
        Dynarmic::A64::UserConfig other_config{};
        other_config.callbacks = &other;
        const auto unsupported = Dynarmic::A64::HotBlockCandidate::FromProfile(
            pc, pc, base, static_cast<std::uint32_t>(pc - base), 4, {other_word});
        REQUIRE(unsupported);
        const auto rejected = Dynarmic::A64::HotTier::Prepare({*unsupported}, base, other_config);
        REQUIRE(rejected.rejected == 1);
        REQUIRE(rejected.blocks->blocks.empty());
    }

    SvcBridgeEnv relocated;
    constexpr std::uint64_t other_pc = pc + 0x40;
    relocated.code_mem_start_address = other_pc;
    relocated.code_mem = {0xd4000421};
    Dynarmic::A64::UserConfig relocated_config{};
    relocated_config.callbacks = &relocated;
    const auto valid = Dynarmic::A64::HotBlockCandidate::FromProfile(
        other_pc, other_pc, base, static_cast<std::uint32_t>(other_pc - base), 4, {relocated.code_mem[0]});
    REQUIRE(valid);
    const auto accepted = Dynarmic::A64::HotTier::Prepare({*valid}, base, relocated_config);
    REQUIRE(accepted.rejected == 0);
    REQUIRE(accepted.blocks->blocks.size() == 1);
}

TEST_CASE("A64 LLVM allowlisted SVC clears local exclusive state", "[a64][hot-block][llvm]") {
    ScopedMinWords min_words;
    ScopedSkipWrites skip_writes;
    ScopedMinWords::Set(nullptr);
    ScopedSkipWrites::Set(nullptr);
    constexpr std::uint64_t base = 0x80171000;
    constexpr std::uint64_t pc = 0x8034cab8;
    const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        pc, pc, base, static_cast<std::uint32_t>(pc - base), 4, {0xd4000421});
    REQUIRE(candidate);
    const auto run = [&](bool native) {
        SvcBridgeEnv env;
        Dynarmic::ExclusiveMonitor monitor{1};
        env.code_mem_start_address = pc - 8;
        env.code_mem = {0xc85f7c20, 0x14000001, 0xd4000421, 0xc8027c20, 0x14000000};
        Dynarmic::A64::UserConfig config{};
        config.callbacks = &env;
        config.global_monitor = &monitor;
        std::shared_ptr<CountedSvcEntry> entry;
        if (native) {
            const auto batch = Dynarmic::A64::HotTier::Prepare({*candidate}, base, config);
            REQUIRE(batch.rejected == 0);
            auto counted = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>(*batch.blocks);
            entry = CountSvcEntry(counted->blocks.front());
            config.precompiled_blocks = counted;
        }
        Dynarmic::A64::Jit jit{config};
        env.jit = &jit;
        jit.SetPC(pc - 8);
        jit.SetRegister(1, 0x2000);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = 2;
        REQUIRE(jit.Run() == Dynarmic::HaltReason{}); // LDXR; B to the SVC.
        REQUIRE(jit.GetPC() == pc);
        jit.SetFpsr(0); // Isolate SVC from host FP status left by the preceding JIT block.
        env.ticks_left = 1;
        REQUIRE(jit.Run() == Dynarmic::HaltReason{});
        REQUIRE(jit.GetPC() == pc + 4);
        REQUIRE(jit.GetFpsr() == 0);
        if (entry) REQUIRE(entry->calls == 1);
        jit.SetRegister(0, 0xdeadbeef12345678ULL);
        env.ticks_left = 2;
        REQUIRE(jit.Run() == Dynarmic::HaltReason{}); // STXR; B .
        REQUIRE(jit.GetRegister(2) == 1);
        REQUIRE(env.modified_memory.empty());
        // FPSR was checked at the SVC boundary; the following JIT STXR may alter host MXCSR status.
        return std::tuple{jit.GetRegisters(), jit.GetSP(), jit.GetPC(), jit.GetPstate(),
                          jit.GetFpcr(), jit.GetVectors()};
    };
    const auto native = run(true);
    const auto baseline = run(false);
    REQUIRE(std::get<0>(native) == std::get<0>(baseline));
    REQUIRE(std::get<1>(native) == std::get<1>(baseline));
    REQUIRE(std::get<2>(native) == std::get<2>(baseline));
    REQUIRE(std::get<3>(native) == std::get<3>(baseline));
    REQUIRE(std::get<4>(native) == std::get<4>(baseline));
    REQUIRE(std::get<5>(native) == std::get<5>(baseline));
}

TEST_CASE("A64 LLVM neutral block preserves JIT word reservation across tiers", "[a64][hot-block][llvm][reservation]") {
    ScopedMinWords min_words;
    ScopedSkipWrites skip_writes;
    ScopedMinWords::Set(nullptr);
    ScopedSkipWrites::Set(nullptr);
    constexpr std::uint64_t load_base = 0x1000;
    constexpr std::uint64_t pc = 0x1040;
    constexpr std::uint64_t address = 0x2000;
    const std::vector<std::uint32_t> code{
        0x885f7c20, // ldxr w0, [x1]
        0x14000001, // b to the prepared block
        0x91000484, // add x4, x4, #1
        0x14000001, // b to stxr
        0x88027c20, // stxr w2, w0, [x1]
        0x14000000, // b .
    };
    const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        pc + 8, pc + 8, load_base, pc + 8 - load_base, 100, {code[2], code[3]});
    REQUIRE(candidate);

    enum class Variant { Success, OtherCore, LocalClear, RangeInvalidate, FullClear, ReadAbort, WriteAbort };
    const auto run = [&](bool prepared, Variant variant) {
        struct ExclusiveEnv final : A64TestEnv {
            Dynarmic::A64::Jit* active{};
            bool abort_read{};
            bool abort_write{};
            std::size_t exclusive_reads{};
            std::size_t exclusive_writes{};
            std::uint64_t MemoryRead(std::uint64_t addr, std::size_t size) override {
                if (addr == 0x2000 && size == 4) {
                    ++exclusive_reads;
                    if (abort_read) active->HaltExecution(Dynarmic::HaltReason::MemoryAbort);
                }
                return A64TestEnv::MemoryRead(addr, size);
            }
            bool MemoryWriteExclusive32(std::uint64_t addr, std::uint32_t value,
                                        std::uint32_t expected) override {
                ++exclusive_writes;
                if (abort_write) {
                    active->HaltExecution(Dynarmic::HaltReason::MemoryAbort);
                    return false;
                }
                return A64TestEnv::MemoryWriteExclusive32(addr, value, expected);
            }
        } env;
        Dynarmic::ExclusiveMonitor monitor{2};
        env.code_mem_start_address = pc;
        env.code_mem = code;
        env.MemoryWrite(address, 0x11223344, 4);
        Dynarmic::A64::UserConfig config{};
        config.callbacks = &env;
        config.global_monitor = &monitor;
        config.check_halt_on_memory_access = true;
        std::shared_ptr<CountedSvcEntry> entry;
        if (prepared) {
            const auto batch = Dynarmic::A64::HotTier::Prepare({*candidate}, load_base, config);
            REQUIRE(batch.rejected == 0);
            REQUIRE(batch.blocks->blocks.size() == 1);
            auto counted = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>(*batch.blocks);
            entry = CountSvcEntry(counted->blocks.front());
            config.precompiled_blocks = counted;
        }
        Dynarmic::A64::Jit jit{config};
        env.active = &jit;
        jit.SetPC(pc);
        jit.SetRegister(1, address);
        jit.SetRegister(4, 0x10);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.abort_read = variant == Variant::ReadAbort;
        env.ticks_left = 2;
        const auto read_reason = jit.Run();
        if (variant == Variant::ReadAbort) {
            REQUIRE(read_reason == Dynarmic::HaltReason::MemoryAbort);
            REQUIRE(jit.GetPC() == pc);
            REQUIRE((entry == nullptr || entry->calls == 0));
        } else {
            REQUIRE(read_reason == Dynarmic::HaltReason{});
            REQUIRE(jit.GetPC() == pc + 8);
            REQUIRE(jit.GetRegister(0) == 0x11223344);
            REQUIRE(env.exclusive_reads == 1);
            jit.SetFpsr(0); // Isolate the neutral block from host status left by the JIT LDXR.
            if (variant == Variant::RangeInvalidate) jit.InvalidateCacheRange(pc + 8, 8);
            if (variant == Variant::FullClear) jit.ClearCache();
            env.ticks_left = 2;
            REQUIRE(jit.Run() == Dynarmic::HaltReason{});
            REQUIRE(jit.GetPC() == pc + 16);
            REQUIRE(jit.GetRegister(4) == 0x11);
            REQUIRE(jit.GetFpsr() == 0);
            if (entry) REQUIRE(entry->calls == (variant == Variant::RangeInvalidate ? 0 : 1));
            if (variant == Variant::OtherCore) {
                auto other_config = config;
                other_config.precompiled_blocks.reset();
                other_config.processor_id = 1;
                Dynarmic::A64::Jit other{other_config};
                env.active = &other;
                other.SetPC(pc);
                other.SetRegister(1, address);
                env.ticks_left = 2;
                REQUIRE(other.Run() == Dynarmic::HaltReason{});
                other.SetPC(pc + 16);
                other.SetRegister(0, 0xaabbccdd);
                env.ticks_left = 2;
                REQUIRE(other.Run() == Dynarmic::HaltReason{});
                REQUIRE(other.GetRegister(2) == 0);
                REQUIRE(env.A64TestEnv::MemoryRead(address, 4) == 0xaabbccdd);
                env.active = &jit;
            }
            if (variant == Variant::LocalClear) jit.ClearExclusiveState();
            jit.SetRegister(0, 0x55667788);
            jit.SetFpsr(0); // The following JIT STXR may expose host MXCSR status.
            env.abort_write = variant == Variant::WriteAbort;
            env.ticks_left = 2;
            const auto write_reason = jit.Run();
            REQUIRE(write_reason == (variant == Variant::WriteAbort ?
                Dynarmic::HaltReason::MemoryAbort : Dynarmic::HaltReason{}));
            REQUIRE(jit.GetRegister(2) == (variant == Variant::Success ||
                variant == Variant::RangeInvalidate || variant == Variant::FullClear ||
                variant == Variant::WriteAbort ? 0 : 1));
            REQUIRE(env.exclusive_writes == (variant == Variant::LocalClear || variant == Variant::OtherCore ? 0 : 1) +
                                             (variant == Variant::OtherCore ? 1 : 0));
            REQUIRE(env.A64TestEnv::MemoryRead(address, 4) == (variant == Variant::OtherCore ? 0xaabbccdd :
                variant == Variant::LocalClear || variant == Variant::WriteAbort ? 0x11223344 : 0x55667788));
        }
        return std::tuple{jit.GetRegisters(), jit.GetSP(), jit.GetPC(), jit.GetPstate(),
                          jit.GetFpcr(), jit.GetVectors(), env.modified_memory,
                          env.exclusive_reads, env.exclusive_writes, env.ticks_left, read_reason};
    };
    for (const auto variant : {Variant::Success, Variant::OtherCore, Variant::LocalClear,
                               Variant::RangeInvalidate, Variant::FullClear, Variant::ReadAbort,
                               Variant::WriteAbort}) {
        INFO("variant=" << static_cast<int>(variant));
        const auto native = run(true, variant);
        const auto baseline = run(false, variant);
        REQUIRE(std::get<0>(native) == std::get<0>(baseline)); // Registers
        REQUIRE(std::get<1>(native) == std::get<1>(baseline)); // SP
        REQUIRE(std::get<2>(native) == std::get<2>(baseline)); // PC
        REQUIRE(std::get<3>(native) == std::get<3>(baseline)); // PSTATE
        REQUIRE(std::get<4>(native) == std::get<4>(baseline)); // FPCR
        REQUIRE(std::get<5>(native) == std::get<5>(baseline)); // Vectors
        REQUIRE(std::get<6>(native) == std::get<6>(baseline)); // Writes
        REQUIRE(std::get<7>(native) == std::get<7>(baseline)); // Reads
        REQUIRE(std::get<8>(native) == std::get<8>(baseline)); // Exclusive writes
        REQUIRE(std::get<9>(native) == std::get<9>(baseline)); // Ticks
        REQUIRE(std::get<10>(native) == std::get<10>(baseline)); // Halt reason
    }
}

TEST_CASE("A64 LLVM skip-writes opt-in keeps stores on JIT fallback", "[a64][hot-block][llvm]") {
    ScopedSkipWrites setting;
    ScopedMinWords min_words;
    ScopedMinWords::Set(nullptr);
    constexpr std::uint64_t load_base = 0x1000;
    constexpr std::uint64_t first_pc = 0x1040;
    constexpr std::uint64_t store_address = 0x2000;
    // LDR X3, [X1]; STRB/STRH/STR W/STR X to [X1]; STR Q0 to [X2].
    const std::vector<std::uint32_t> operations{
        0xf9400023, 0x39000020, 0x79000020, 0xb9000020, 0xf9000020, 0x3d800040,
    };
    A64TestEnv env;
    env.code_mem_start_address = first_pc;
    std::vector<Dynarmic::A64::HotBlockCandidate> candidates;
    for (std::size_t i = 0; i < operations.size(); ++i) {
        const auto pc = first_pc + i * 8;
        env.code_mem.push_back(operations[i]);
        env.code_mem.push_back(0x14000000); // B .
        const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
            pc, pc, load_base, pc - load_base, 0x100, {operations[i], 0x14000000});
        REQUIRE(candidate);
        candidates.push_back(*candidate);
    }
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;

    for (const char* off : {static_cast<const char*>(nullptr), "0"}) {
        ScopedSkipWrites::Set(off);
        const auto batch = Dynarmic::A64::HotTier::Prepare(candidates, load_base, config);
        REQUIRE(batch.blocks->blocks.size() == candidates.size());
        REQUIRE(batch.rejected == 0);
        auto native_config = config;
        native_config.precompiled_blocks = batch.blocks;
        Dynarmic::A64::Jit native{native_config};
        native.SetPC(first_pc + 5 * 8);
        native.SetRegister(2, store_address);
        native.SetVector(0, {0x1122334455667788, 0x99aabbccddeeff00});
        env.modified_memory.clear();
        env.ticks_left = 2;
        REQUIRE_FALSE(native.Run());
        REQUIRE(env.modified_memory.size() == 16);
        REQUIRE(env.MemoryRead(store_address + 15, 1) == 0x99);
    }

    ScopedSkipWrites::Set("1");
    const auto filtered = Dynarmic::A64::HotTier::Prepare(candidates, load_base, config);
    REQUIRE(filtered.blocks->blocks.size() == 1);
    REQUIRE(filtered.blocks->blocks[0].candidate.ImageOffset() == candidates[0].ImageOffset());
    REQUIRE(filtered.rejected == operations.size() - 1);
    config.precompiled_blocks = filtered.blocks;
    Dynarmic::A64::Jit jit{config};
    jit.SetRegister(0, 0x1122334455667788);
    jit.SetRegister(1, store_address);
    jit.SetRegister(2, store_address);
    jit.SetVector(0, {0x1122334455667788, 0x99aabbccddeeff00});

    jit.SetPC(first_pc);
    env.ticks_left = 2;
    REQUIRE_FALSE(jit.Run());
    REQUIRE(jit.GetRegister(3) == env.MemoryRead(store_address, 8));

    for (std::size_t i = 1; i < operations.size(); ++i) {
        env.modified_memory.clear();
        jit.SetPC(first_pc + i * 8);
        env.ticks_left = 2;
        REQUIRE_FALSE(jit.Run());
        const auto size = i == operations.size() - 1 ? 16 : std::size_t{1} << (i - 1);
        REQUIRE(env.modified_memory.size() == size);
        REQUIRE(env.MemoryRead(store_address, 1) == 0x88);
        REQUIRE(env.MemoryRead(store_address + size - 1, 1) ==
                (size == 16 ? 0x99 : (0x1122334455667788ULL >> (8 * (size - 1))) & 0xff));
    }

    for (const char* invalid : {"2", "true", " 1", "1x", "-1"}) {
        ScopedSkipWrites::Set(invalid);
        const auto batch = Dynarmic::A64::HotTier::Prepare(candidates, load_base, config);
        INFO(invalid);
        REQUIRE(batch.blocks->blocks.empty());
        REQUIRE(batch.rejected == candidates.size());
        auto fallback_config = config;
        fallback_config.precompiled_blocks = batch.blocks;
        Dynarmic::A64::Jit fallback{fallback_config};
        fallback.SetPC(first_pc + 8);
        fallback.SetRegister(0, 0x88);
        fallback.SetRegister(1, store_address);
        env.modified_memory.clear();
        env.ticks_left = 2;
        REQUIRE_FALSE(fallback.Run());
        REQUIRE(env.modified_memory.size() == 1);
        REQUIRE(env.MemoryRead(store_address, 1) == 0x88);
    }
}

TEST_CASE("A64 LLVM page-table read opt-in preserves fallback and abort", "[a64][hot-block][llvm]") {
    struct ReadEnv : A64TestEnv {
        int direct_reads{};
        int fallback_reads{};
        bool direct_available{true};
        bool abort_on_fallback{};
        Dynarmic::A64::Jit* jit{};

        bool TryReadHotTierScalar(std::uint64_t address, std::size_t size, std::uint64_t& value) override {
            if (!direct_available || address != 0x2000 || size != 8) return false;
            ++direct_reads;
            value = 0x12345678;
            return true;
        }

        std::uint64_t MemoryRead(std::uint64_t address, std::size_t size) override {
            if (address == 0x2000 && size == 8) ++fallback_reads;
            const auto value = A64TestEnv::MemoryRead(address, size);
            if (abort_on_fallback && address == 0x2000 && size == 8) {
                jit->HaltExecution(Dynarmic::HaltReason::MemoryAbort);
            }
            return value;
        }
    } env;
    ScopedMinWords min_words;
    ScopedMinWords::Set(nullptr);
    ScopedPageTableReads setting;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {0xf9400020, 0x91000442, 0x14000000}; // LDR X0, [X1]; ADD X2, X2, #1; B .
    const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1040, 0x1040, 0x1000, 0x40, 0x100, env.code_mem);
    REQUIRE(candidate);
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.check_halt_on_memory_access = true;

    auto run = [&](const char* setting_value, bool direct, bool abort) {
        ScopedPageTableReads::Set(setting_value);
        env.direct_available = direct;
        env.abort_on_fallback = abort;
        env.direct_reads = 0;
        env.fallback_reads = 0;
        const auto batch = Dynarmic::A64::HotTier::Prepare({*candidate}, 0x1000, config);
        REQUIRE(batch.rejected == 0);
        REQUIRE(batch.blocks->blocks.size() == 1);
        config.precompiled_blocks = batch.blocks;
        Dynarmic::A64::Jit jit{config};
        env.jit = &jit;
        jit.SetPC(0x1040);
        jit.SetRegister(1, 0x2000);
        env.ticks_left = 3;
        const auto reason = jit.Run();
        REQUIRE(env.direct_reads == (setting_value && std::string{setting_value} == "1" && direct ? 1 : 0));
        REQUIRE(env.fallback_reads == (env.direct_reads ? 0 : 1));
        if (abort) {
            REQUIRE(reason == Dynarmic::HaltReason::MemoryAbort);
            REQUIRE(jit.GetPC() == 0x1040);
            REQUIRE(jit.GetRegister(2) == 0);
        } else {
            REQUIRE_FALSE(reason);
            REQUIRE(jit.GetRegister(2) == 1);
            REQUIRE(jit.GetRegister(0) == (env.direct_reads ? 0x12345678 : env.A64TestEnv::MemoryRead(0x2000, 8)));
        }
        env.jit = nullptr;
    };
    run(nullptr, true, false);
    run("invalid", true, false);
    run("1", true, false);
    run("1", false, false); // A live mark/unmap forces the ordinary callback.
    run("1", false, true); // The fallback still stops at the faulting PC.
}

TEST_CASE("A64 LLVM minimum words filters installs without changing the manifest", "[a64][hot-block][llvm]") {
    ScopedMinWords setting;
    constexpr std::uint64_t load_base = 0x1000;
    constexpr std::uint64_t short_pc = 0x1040;
    constexpr std::uint64_t long_pc = 0x1048;
    A64TestEnv env;
    env.code_mem_start_address = short_pc;
    env.code_mem = {0x91000400, 0x14000000}; // ADD X0, X0, #1; B .
    std::vector<std::uint32_t> long_words(15, 0x91000421); // ADD X1, X1, #1
    long_words.push_back(0x14000000); // B .
    env.code_mem.insert(env.code_mem.end(), long_words.begin(), long_words.end());
    const auto short_candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        short_pc, short_pc, load_base, 0x40, 0x100, {env.code_mem[0], env.code_mem[1]});
    const auto long_candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        long_pc, long_pc, load_base, 0x48, 0x100, long_words);
    REQUIRE(short_candidate);
    REQUIRE(long_candidate);
    const std::vector<Dynarmic::A64::HotBlockCandidate> candidates{*short_candidate, *long_candidate};
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;

    ScopedMinWords::Set(nullptr);
    const auto unfiltered = Dynarmic::A64::HotTier::Prepare(candidates, load_base, config);
    REQUIRE(unfiltered.blocks->blocks.size() == 2);
    REQUIRE(unfiltered.rejected == 0);

    ScopedMinWords::Set("16");
    const auto filtered = Dynarmic::A64::HotTier::Prepare(candidates, load_base, config);
    REQUIRE(candidates.size() == 2);
    REQUIRE(filtered.blocks->blocks.size() == 1);
    REQUIRE(filtered.blocks->blocks[0].candidate.ImageOffset() == long_candidate->ImageOffset());
    REQUIRE(filtered.rejected == 1);

    config.precompiled_blocks = filtered.blocks;
    Dynarmic::A64::Jit jit{config};
    jit.SetPC(short_pc);
    env.ticks_left = 2;
    REQUIRE_FALSE(jit.Run());
    REQUIRE(jit.GetRegister(0) == 1); // The filtered entry uses ordinary JIT fallback.
    REQUIRE(env.ticks_left == 0);

    jit.SetPC(long_pc);
    env.ticks_left = 16;
    REQUIRE_FALSE(jit.Run());
    REQUIRE(jit.GetRegister(1) == 15);
    REQUIRE(env.ticks_left == 0);

    env.code_mem[2] = 0x91000821; // Change the native entry to ADD X1, X1, #2.
    jit.InvalidateCacheRange(long_pc, 4);
    jit.SetPC(long_pc);
    env.ticks_left = 16;
    REQUIRE_FALSE(jit.Run());
    REQUIRE(jit.GetRegister(1) == 31); // Revoked entry must read the new code.
    jit.ClearCache();
    jit.SetPC(long_pc);
    env.ticks_left = 16;
    REQUIRE_FALSE(jit.Run());
    REQUIRE(jit.GetRegister(1) == 47);

    for (const char* above_block : {"17", "1024"}) {
        ScopedMinWords::Set(above_block);
        const auto rejected = Dynarmic::A64::HotTier::Prepare(candidates, load_base, config);
        REQUIRE(rejected.blocks->blocks.empty());
        REQUIRE(rejected.rejected == candidates.size());
    }

    for (const char* invalid : {"0", "16x", "-1", "+16", " 16", "1025", "99999999999999999999999999999"}) {
        ScopedMinWords::Set(invalid);
        const auto rejected = Dynarmic::A64::HotTier::Prepare(candidates, load_base, config);
        INFO(invalid);
        REQUIRE(rejected.blocks->blocks.empty());
        REQUIRE(rejected.rejected == candidates.size());
    }
}
#endif

TEST_CASE("A64 precompiled entry dispatches and revokes on invalidation", "[a64][hot-block]") {
    A64TestEnv env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {0x91000400, 0x14000000}; // ADD X0, X0, #1; B .
    auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1040, 0x1040, 0x1000, 0x40, 0x100, env.code_mem);
    REQUIRE(candidate);
    int calls = 0;
    auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
    prepared->load_base = 0x1000;
    prepared->blocks.push_back({*candidate, ExecuteIncrement, &calls, {}});

    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.precompiled_blocks = prepared;
    Dynarmic::A64::Jit jit{config};

    jit.SetPC(0x1040);
    env.ticks_left = 2;
    REQUIRE(!jit.Run());
    REQUIRE(calls == 1);
    REQUIRE(jit.GetRegister(0) == 1);
    REQUIRE(jit.GetPC() == 0x1044);
    REQUIRE(env.ticks_left == 0);

    jit.SetPC(0x1040);
    env.ticks_left = 1;
    jit.Step();
    REQUIRE(calls == 1);
    REQUIRE(jit.GetRegister(0) == 2);

    env.code_mem[0] = 0x91000800; // ADD X0, X0, #2
    jit.InvalidateCacheRange(0x1040, 4);
    jit.SetPC(0x1040);
    env.ticks_left = 2;
    jit.Run();
    REQUIRE(calls == 1);
    REQUIRE(jit.GetRegister(0) == 4);
    REQUIRE(env.ticks_left == 0);

    env.code_mem[0] = 0x91000c00; // ADD X0, X0, #3
    jit.ClearCache();
    jit.SetPC(0x1040);
    env.ticks_left = 2;
    jit.Run();
    REQUIRE(calls == 1);
    REQUIRE(jit.GetRegister(0) == 7);

    auto stale_config = config;
    Dynarmic::A64::Jit stale{stale_config};
    stale.SetPC(0x1040);
    env.ticks_left = 2;
    stale.Run();
    REQUIRE(calls == 1);
    REQUIRE(stale.GetRegister(0) == 3);
}

TEST_CASE("A64 precompiled entry preserves halt and consumed cycles", "[a64][hot-block]") {
    A64TestEnv env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {0x91000400, 0x14000000};
    auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1040, 0x1040, 0x1000, 0x40, 0x100, env.code_mem);
    REQUIRE(candidate);
    int calls = 0;
    auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
    prepared->load_base = 0x1000;
    prepared->blocks.push_back({*candidate, ExecuteAndHalt, &calls, {}});
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.precompiled_blocks = prepared;
    Dynarmic::A64::Jit jit{config};
    jit.SetPC(0x1040);
    env.ticks_left = 5;
    REQUIRE(jit.Run() == Dynarmic::HaltReason::UserDefined1);
    REQUIRE(calls == 1);
    REQUIRE(jit.GetPC() == 0x1044);
    REQUIRE(jit.GetRegister(0) == 1);
    REQUIRE(env.ticks_left == 3);
}

TEST_CASE("A64 precompiled entries dispatch beyond the former 4096 limit", "[a64][hot-block]") {
    constexpr std::size_t count = 4097;
    constexpr std::uint64_t load_base = 0x1000;
    constexpr std::uint64_t first_pc = 0x1040;
    A64TestEnv env;
    env.code_mem_start_address = first_pc;
    env.code_mem.resize(count * 2);
    for (std::size_t i = 0; i < count; ++i) {
        env.code_mem[i * 2] = 0x91000400; // ADD X0, X0, #1
        env.code_mem[i * 2 + 1] = 0x14000000; // B .
    }
    int calls = 0;
    auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
    prepared->load_base = load_base;
    prepared->blocks.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto pc = first_pc + i * 8;
        const std::vector<std::uint32_t> words{env.code_mem[i * 2], env.code_mem[i * 2 + 1]};
        const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
            pc, pc, load_base, 0x40, count * 8, words);
        REQUIRE(candidate);
        prepared->blocks.push_back({*candidate, ExecuteIncrement, &calls, {}});
    }
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.precompiled_blocks = prepared;
    Dynarmic::A64::Jit jit{config};
    jit.SetPC(first_pc + (count - 1) * 8);
    env.ticks_left = 2;
    REQUIRE_FALSE(jit.Run());
    REQUIRE(calls == 1);
    REQUIRE(jit.GetRegister(0) == 1);
}

TEST_CASE("A64 precompiled entry reinstalls after full clear when code is unchanged", "[a64][hot-block]") {
    A64TestEnv env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {0x91000400, 0x14000000};
    const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1040, 0x1040, 0x1000, 0x40, 0x100, env.code_mem);
    REQUIRE(candidate);
    int calls = 0;
    auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
    prepared->load_base = 0x1000;
    prepared->blocks.push_back({*candidate, ExecuteIncrement, &calls, {}});
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.precompiled_blocks = prepared;
    Dynarmic::A64::Jit jit{config};
    jit.SetPC(0x1040);
    env.ticks_left = 2;
    jit.Run();
    REQUIRE(calls == 1);
    jit.ClearCache();
    jit.SetPC(0x1040);
    env.ticks_left = 2;
    jit.Run();
    REQUIRE(calls == 2);
    REQUIRE(jit.GetRegister(0) == 2);
}

TEST_CASE("A64 full clear revalidates the original load base", "[a64][hot-block]") {
    struct MirroredEnv : A64TestEnv {
        std::optional<std::uint32_t> MemoryReadCode(u64 address) override {
            if (address == 0x2040) return 0x91000400;
            if (address == 0x2044) return 0x14000000;
            return A64TestEnv::MemoryReadCode(address);
        }
    } env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {0x91000400, 0x14000000};
    const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1040, 0x1040, 0x1000, 0x40, 0x100, env.code_mem);
    REQUIRE(candidate);
    int calls = 0;
    auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
    prepared->load_base = 0x1000;
    prepared->blocks.push_back({*candidate, ExecuteIncrement, &calls, {}});
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.precompiled_blocks = prepared;
    Dynarmic::A64::Jit jit{config};
    jit.SetPC(0x1040);
    env.ticks_left = 2;
    jit.Run();
    REQUIRE(calls == 1);

    prepared->load_base = 0x2000;
    env.code_mem[0] = 0x91000800; // Old address now adds two; new base retains original words.
    jit.ClearCache();
    jit.SetPC(0x1040);
    env.ticks_left = 2;
    jit.Run();
    REQUIRE(calls == 1);
    REQUIRE(jit.GetRegister(0) == 3);
}

TEST_CASE("A64 precompiled entry owns its context across full clears", "[a64][hot-block]") {
    A64TestEnv env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {0x91000400, 0x14000000};
    auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1040, 0x1040, 0x1000, 0x40, 0x100, env.code_mem);
    REQUIRE(candidate);
    auto calls = std::make_shared<int>(0);
    std::weak_ptr<int> weak_calls = calls;
    auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
    prepared->load_base = 0x1000;
    prepared->blocks.push_back({*candidate, ExecuteIncrement, calls.get(), calls});
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.precompiled_blocks = prepared;
    Dynarmic::A64::Jit jit{config};
    prepared->blocks.clear();
    config.precompiled_blocks.reset();
    prepared.reset();
    calls.reset();
    REQUIRE_FALSE(weak_calls.expired());

    jit.SetPC(0x1040);
    env.ticks_left = 2;
    jit.Run();
    REQUIRE(*weak_calls.lock() == 1);
    jit.ClearCache();
    jit.SetPC(0x1040);
    env.ticks_left = 2;
    jit.Run();
    REQUIRE(*weak_calls.lock() == 2);
    REQUIRE(jit.GetRegister(0) == 2);
}

TEST_CASE("A64 precompiled entry restores host MXCSR after callback", "[a64][hot-block]") {
    A64TestEnv env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {0x91000400, 0x14000000};
    auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1040, 0x1040, 0x1000, 0x40, 0x100, env.code_mem);
    REQUIRE(candidate);
    int calls = 0;
    auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
    prepared->load_base = 0x1000;
    prepared->blocks.push_back({*candidate, ExecuteWithHostFpChange, &calls, {}});
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.precompiled_blocks = prepared;
    Dynarmic::A64::Jit jit{config};
    jit.SetPC(0x1040);
    env.ticks_left = 2;
    const auto host_mxcsr = _mm_getcsr();
    jit.Run();
    const auto returned_mxcsr = _mm_getcsr();
    _mm_setcsr(host_mxcsr);
    REQUIRE(returned_mxcsr == host_mxcsr);
    REQUIRE(calls == 1);
}

TEST_CASE("A64 cold lookup discards compilation MXCSR status", "[a64][hot-block]") {
    struct RestoreHost {
        const std::uint32_t value{_mm_getcsr()};
        ~RestoreHost() { _mm_setcsr(value); }
    } restore;
    const std::uint32_t host = (restore.value & ~0x603fU) | 0x6000U;
    constexpr std::uint64_t first_pc = 0x1040;
    constexpr std::uint64_t second_pc = first_pc + 8;

    for (const int route : {0, 1, 2}) {
        const bool prepared_first = route == 1;
        const bool fast_dispatch = route == 2;
        struct Env : A64TestEnv {
            Dynarmic::A64::Jit* jit{};
            bool change_guest_state{};
            std::size_t compilations{};
            std::size_t reads{};
            std::size_t prepared_calls{};
            std::uint32_t compile_mxcsr[2]{};
            std::uint32_t callback_mxcsr{};
            std::uint32_t prepared_fpcr_after{};

            void CompileBegin() override {
                if (compilations < 2) compile_mxcsr[compilations] = _mm_getcsr();
                ++compilations;
            }
            void CompileEnd() override { _mm_setcsr(_mm_getcsr() | 0x20U); }
            std::uint64_t GetCNTPCT() override {
                const auto index = reads++;
                if (index == 0 && change_guest_state) {
                    jit->SetFpcr(0x00400000);
                    jit->SetFpsr(1);
                }
                if (index == 1) {
                    callback_mxcsr = _mm_getcsr();
                    jit->HaltExecution(Dynarmic::HaltReason::UserDefined1);
                }
                return index == 0 ? 0x1122334455667788ULL : 0x8877665544332211ULL;
            }
        } env;
        env.change_guest_state = prepared_first;
        env.code_mem_start_address = first_pc;
        env.code_mem = {
            0xd53be020, fast_dispatch ? 0xd61f0040U : 0x14000001U,
            0xd53be021, 0x14000000,
        };
        Dynarmic::A64::UserConfig config{};
        config.callbacks = &env;
        config.wall_clock_cntpct = true;
        config.enable_cycle_counting = false;
        if (prepared_first) {
            const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
                first_pc, first_pc, 0x1000, first_pc - 0x1000, 20, {env.code_mem[0], env.code_mem[1]});
            REQUIRE(candidate);
            auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
            prepared->load_base = 0x1000;
            prepared->blocks.push_back({*candidate,
                [](Dynarmic::A64::Jit& jit, std::int64_t&, void* context) noexcept {
                    auto& callbacks = *static_cast<Env*>(context);
                    ++callbacks.prepared_calls;
                    jit.SetRegister(0, callbacks.GetCNTPCT());
                    callbacks.prepared_fpcr_after = jit.GetFpcr();
                    jit.SetPC(second_pc);
                }, &env, {}});
            config.precompiled_blocks = prepared;
        }
        Dynarmic::A64::Jit jit{config};
        env.jit = &jit;
        const auto run = [&](std::uint32_t fpsr) {
            jit.Reset();
            jit.SetPC(first_pc);
            jit.SetRegister(2, second_pc);
            jit.SetFpcr(0);
            jit.SetFpsr(fpsr);
            env.reads = 0;
            env.ticks_left = 8;
            _mm_setcsr(host);
            REQUIRE(jit.Run() == Dynarmic::HaltReason::UserDefined1);
            REQUIRE(_mm_getcsr() == host);
            REQUIRE(env.reads == 2);
            if (prepared_first) {
                REQUIRE(env.prepared_fpcr_after == 0x00400000U);
                REQUIRE((env.compile_mxcsr[0] & 0x6000U) == 0x4000U);
            }
            REQUIRE(jit.GetFpcr() == (prepared_first ? 0x00400000U : 0U));
            REQUIRE((env.callback_mxcsr & 0x20U) == 0);
            REQUIRE((env.callback_mxcsr & 0x6000U) == (prepared_first ? 0x4000U : 0U));
            REQUIRE(jit.GetFpcr() == (prepared_first ? 0x00400000U : 0U));
            REQUIRE(jit.GetFpsr() == (prepared_first ? 1U : fpsr));
            REQUIRE(jit.GetRegister(0) == 0x1122334455667788ULL);
            REQUIRE(jit.GetRegister(1) == 0x8877665544332211ULL);
            REQUIRE(jit.GetPC() == second_pc + 4);
            return std::tuple{jit.GetRegisters(), jit.GetFpcr(), jit.GetFpsr(), jit.GetPC()};
        };
        const auto cold = run(0);
        const auto compiled = env.compilations;
        REQUIRE(compiled == (prepared_first ? 1 : 2));
        REQUIRE((env.compile_mxcsr[0] & 0x6000U) == (prepared_first ? 0x4000U : 0x6000U));
        if (!prepared_first) REQUIRE((env.compile_mxcsr[1] & 0x6000U) == 0U);
        const auto warm = run(0);
        run(1);
        REQUIRE(env.compilations == compiled);
        REQUIRE(env.prepared_calls == (prepared_first ? 3 : 0));
        REQUIRE(cold == warm);
    }
}

TEST_CASE("A64 CompileBegin FP state survives cold guest lookup", "[a64][hot-block]") {
    struct RestoreHost {
        const std::uint32_t value{_mm_getcsr()};
        ~RestoreHost() { _mm_setcsr(value); }
    } restore;
    const std::uint32_t host = (restore.value & ~0x603fU) | 0x6000U;
    struct Env : A64TestEnv {
        Dynarmic::A64::Jit* jit{};
        std::size_t compilations{};
        std::size_t reads{};
        std::uint32_t second_compile_mxcsr{};
        std::uint32_t callback_mxcsr{};
        void CompileBegin() override {
            ++compilations;
            if (compilations == 2) {
                second_compile_mxcsr = _mm_getcsr();
                jit->SetFpcr(0x00800000);
                jit->SetFpsr(1);
            }
        }
        void CompileEnd() override { _mm_setcsr(_mm_getcsr() | 0x20U); }
        std::uint64_t GetCNTPCT() override {
            ++reads;
            callback_mxcsr = _mm_getcsr();
            jit->HaltExecution(Dynarmic::HaltReason::UserDefined1);
            return 0x1122334455667788ULL;
        }
    } env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {0x14000002, 0xd503201f, 0xd53be020, 0x14000000};
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.wall_clock_cntpct = true;
    config.enable_cycle_counting = false;
    Dynarmic::A64::Jit jit{config};
    env.jit = &jit;

    jit.SetPC(0x1040);
    jit.SetFpcr(0x00400000);
    jit.SetFpsr(0);
    env.ticks_left = 8;
    _mm_setcsr(host);
    REQUIRE(jit.Run() == Dynarmic::HaltReason::UserDefined1);
    REQUIRE(_mm_getcsr() == host);
    REQUIRE(env.compilations == 2);
    REQUIRE((env.second_compile_mxcsr & 0x6000U) == 0x4000U);
    REQUIRE((env.callback_mxcsr & 0x6000U) == 0x2000U);
    REQUIRE((env.callback_mxcsr & 0x20U) == 0);
    REQUIRE(jit.GetFpcr() == 0x00800000);
    REQUIRE(jit.GetFpsr() == 1);
    REQUIRE(jit.GetRegister(0) == 0x1122334455667788ULL);

    jit.Reset();
    jit.SetPC(0x1040);
    jit.SetFpcr(0x00400000);
    jit.SetFpsr(0);
    env.ticks_left = 8;
    _mm_setcsr(host);
    REQUIRE(jit.Run() == Dynarmic::HaltReason::UserDefined1);
    REQUIRE(_mm_getcsr() == host);
    REQUIRE(env.compilations == 2);
    REQUIRE(jit.GetFpcr() == 0x00400000);
    REQUIRE(jit.GetFpsr() == 0);
}

TEST_CASE("A64 opt-in linked dispatch revokes prepared and JIT targets", "[a64][hot-block]") {
    ScopedLinkExperiment experiment;
    A64TestEnv env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {
        0x91000400, 0x14000001, // ADD X0, X0, #1; B 0x1048 (prepared)
        0x91000421, 0x14000001, // ADD X1, X1, #1; B 0x1050 (JIT linked)
        0xd61f0040,             // BR X2 to 0x1040 (JIT fast dispatch)
    };
    const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1040, 0x1040, 0x1000, 0x40, 0x20, {env.code_mem[0], env.code_mem[1]});
    REQUIRE(candidate);
    int calls = 0;
    auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
    prepared->load_base = 0x1000;
    prepared->blocks.push_back({*candidate, ExecuteToJit, &calls, {}});
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.precompiled_blocks = prepared;
    Dynarmic::A64::Jit jit{config};
    jit.SetRegister(2, 0x1040);

    auto run = [&] {
        jit.SetPC(0x1040);
        env.ticks_left = 10;
        REQUIRE_FALSE(jit.Run());
        REQUIRE(env.ticks_left == 0);
        REQUIRE(jit.GetPC() == 0x1040);
    };
    run();
    run(); // The indirect JIT-to-prepared edge can now hit fast dispatch's cached stub.
    REQUIRE(calls == 4);
    REQUIRE(jit.GetRegister(0) == 4);
    REQUIRE(jit.GetRegister(1) == 4);

    env.code_mem[2] = 0x91000c21; // JIT target now adds three.
    jit.InvalidateCacheRange(0x1048, 4);
    run();
    REQUIRE(calls == 6);
    REQUIRE(jit.GetRegister(1) == 10);

    env.code_mem[0] = 0x91000800; // Prepared target now adds two.
    jit.InvalidateCacheRange(0x1040, 4);
    run();
    REQUIRE(calls == 6); // No cached fast-dispatch entry may call the revoked stub.
    REQUIRE(jit.GetRegister(0) == 10);
    REQUIRE(jit.GetRegister(1) == 16);

    jit.ClearCache(); // Changed code must not reinstall the prepared entry.
    run();
    REQUIRE(calls == 6);
    REQUIRE(jit.GetRegister(0) == 14);

    env.code_mem[0] = 0x91000400;
    env.code_mem[2] = 0x91000421;
    jit.ClearCache();
    run();
    REQUIRE(calls == 8);
    REQUIRE(jit.GetRegister(0) == 16);
    REQUIRE(jit.GetRegister(1) == 24);
}

TEST_CASE("A64 fast-only opt-in caches indirect JIT and prepared targets", "[a64][hot-block]") {
    ScopedFastDispatchExperiment experiment;
    for (const char* flag : {"", "0", "invalid", "1"}) {
        ScopedFastDispatchExperiment::Set(flag);
#ifdef DYNARMIC_LLVM_HOT_TIER_RUNTIME
        ScopedDispatchCounts counts;
#endif
        struct CountingEnv : A64TestEnv {
            int compilations{};
            void CompileBegin() override { ++compilations; }
        } env;
        env.code_mem_start_address = 0x1040;
        env.code_mem = {
            0x91000400, 0x14000001, // Prepared: ADD X0, X0, #1; B 0x1048
            0x91000421, 0xd61f0040, // JIT: ADD X1, X1, #1; BR X2 (0x1050)
            0x91000463, 0xd61f0080, // JIT: ADD X3, X3, #1; BR X4 (0x1040)
        };
        const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
            0x1040, 0x1040, 0x1000, 0x40, 0x20, {env.code_mem[0], env.code_mem[1]});
        REQUIRE(candidate);
        int calls = 0;
        auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
        prepared->load_base = 0x1000;
        prepared->blocks.push_back({*candidate, ExecuteToJit, &calls, {}});
        Dynarmic::A64::UserConfig config{};
        config.callbacks = &env;
        config.precompiled_blocks = prepared;
        {
            Dynarmic::A64::Jit jit{config};
            jit.SetRegister(2, 0x1050);
            jit.SetRegister(4, 0x1040);
            for (int repeat = 1; repeat <= 2; ++repeat) {
                jit.SetPC(0x1040);
                env.ticks_left = 12;
                REQUIRE_FALSE(jit.Run());
                INFO(flag);
                REQUIRE(env.ticks_left == 0);
                REQUIRE(jit.GetPC() == 0x1040);
                REQUIRE(calls == repeat * 2);
                REQUIRE(jit.GetRegister(0) == static_cast<std::uint64_t>(repeat * 2));
                REQUIRE(jit.GetRegister(1) == static_cast<std::uint64_t>(repeat * 2));
                REQUIRE(jit.GetRegister(3) == static_cast<std::uint64_t>(repeat * 2));
                REQUIRE(env.compilations == 2);
            }
        }
#ifdef DYNARMIC_LLVM_HOT_TIER_RUNTIME
        const auto [selected, jit_lookups] = counts.FinalCounts();
        INFO(flag);
        REQUIRE(selected == (std::string{flag} == "1" ? 3 : 4));
        REQUIRE(jit_lookups == (std::string{flag} == "1" ? 5 : 8));
#endif
    }
}

TEST_CASE("A64 fast-only opt-in leaves direct JIT block linking disabled", "[a64][hot-block]") {
    ScopedFastDispatchExperiment experiment;
#ifdef DYNARMIC_LLVM_HOT_TIER_RUNTIME
    ScopedDispatchCounts counts;
#endif
    A64TestEnv env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {
        0x91000400, 0x14000001, // Prepared: ADD X0, X0, #1; B 0x1048
        0x91000421, 0x14000001, // JIT: ADD X1, X1, #1; B 0x1050 (linkable)
        0xd61f0040,             // JIT: BR X2 (0x1040)
    };
    const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1040, 0x1040, 0x1000, 0x40, 0x20, {env.code_mem[0], env.code_mem[1]});
    REQUIRE(candidate);
    int calls = 0;
    auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
    prepared->load_base = 0x1000;
    prepared->blocks.push_back({*candidate, ExecuteToJit, &calls, {}});
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.precompiled_blocks = prepared;
    {
        Dynarmic::A64::Jit jit{config};
        jit.SetRegister(2, 0x1040);
        for (int repeat = 1; repeat <= 2; ++repeat) {
            jit.SetPC(0x1040);
            env.ticks_left = 10;
            REQUIRE_FALSE(jit.Run());
            REQUIRE(env.ticks_left == 0);
            REQUIRE(jit.GetPC() == 0x1040);
            REQUIRE(calls == repeat * 2);
            REQUIRE(jit.GetRegister(1) == static_cast<std::uint64_t>(repeat * 2));
        }
    }
#ifdef DYNARMIC_LLVM_HOT_TIER_RUNTIME
    const auto [selected, jit_lookups] = counts.FinalCounts();
    REQUIRE(selected == 3); // Repeated indirect edge hits the prepared-stub cache.
    REQUIRE(jit_lookups == 8); // Each direct B still returns to the JIT lookup dispatcher.
#endif
}

TEST_CASE("A64 fast-only dispatch separates FPCR and revokes both target kinds", "[a64][hot-block]") {
    ScopedFastDispatchExperiment experiment;
    A64TestEnv env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {
        0x91000400, 0x14000001, // ADD X0, X0, #1; B 0x1048
        0x91000421, 0xd61f0040, // ADD X1, X1, #1; BR X2 (0x1050)
        0x91000463, 0xd61f0080, // ADD X3, X3, #1; BR X4 (0x1040)
    };
    const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1040, 0x1040, 0x1000, 0x40, 0x20, {env.code_mem[0], env.code_mem[1]});
    REQUIRE(candidate);
    int calls = 0;
    auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
    prepared->load_base = 0x1000;
    prepared->blocks.push_back({*candidate, ExecuteToJit, &calls, {}});
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.precompiled_blocks = prepared;
    Dynarmic::A64::Jit jit{config};
    jit.SetRegister(2, 0x1050);
    jit.SetRegister(4, 0x1040);
    auto run = [&] {
        jit.SetPC(0x1040);
        env.ticks_left = 12;
        REQUIRE_FALSE(jit.Run());
        REQUIRE(env.ticks_left == 0);
        REQUIRE(jit.GetPC() == 0x1040);
    };
    run();
    run(); // Warm both JIT-to-JIT and JIT-to-prepared indirect edges.
    REQUIRE(calls == 4);
    REQUIRE(jit.GetRegister(0) == 4);
    REQUIRE(jit.GetRegister(1) == 4);
    REQUIRE(jit.GetRegister(3) == 4);

    jit.SetFpcr(1U << 25); // DN changes the location descriptor; no FPCR=0 prepared entry.
    jit.SetPC(0x1040);
    env.ticks_left = 2;
    REQUIRE_FALSE(jit.Run());
    REQUIRE(env.ticks_left == 0);
    REQUIRE(jit.GetPC() == 0x1048);
    REQUIRE(jit.GetRegister(0) == 5);
    REQUIRE(calls == 4);
    jit.SetFpcr(0);
    run();
    REQUIRE(calls == 6);

    env.code_mem[2] = 0x91000c21; // JIT target adds three after range invalidation.
    jit.InvalidateCacheRange(0x1048, 4);
    run();
    REQUIRE(calls == 8);
    REQUIRE(jit.GetRegister(1) == 12);

    env.code_mem[0] = 0x91000800; // Revoked prepared target adds two in the JIT.
    jit.InvalidateCacheRange(0x1040, 4);
    run();
    REQUIRE(calls == 8);
    REQUIRE(jit.GetRegister(0) == 13);
    REQUIRE(jit.GetRegister(1) == 18);

    jit.ClearCache();
    run();
    REQUIRE(calls == 8); // Changed code is not reinstalled.
    REQUIRE(jit.GetRegister(0) == 17);
    env.code_mem[0] = 0x91000400;
    env.code_mem[2] = 0x91000421;
    jit.ClearCache();
    run();
    REQUIRE(calls == 10);
    REQUIRE(jit.GetRegister(0) == 19);
}

TEST_CASE("A64 fast-only indirect prepared entry observes halt and ticks", "[a64][hot-block]") {
    ScopedFastDispatchExperiment experiment;
    A64TestEnv env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {0x91000400, 0x14000000, 0xd61f0040}; // Prepared 0x1040; BR X2 at 0x1048.
    const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1040, 0x1040, 0x1000, 0x40, 0x20, {env.code_mem[0], env.code_mem[1]});
    REQUIRE(candidate);
    int calls = 0;
    auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
    prepared->load_base = 0x1000;
    prepared->blocks.push_back({*candidate, ExecuteAndHalt, &calls, {}});
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.precompiled_blocks = prepared;
    Dynarmic::A64::Jit jit{config};
    jit.SetRegister(2, 0x1040);
    for (int repeat = 1; repeat <= 2; ++repeat) {
        jit.SetPC(0x1048);
        env.ticks_left = 10;
        REQUIRE(jit.Run() == Dynarmic::HaltReason::UserDefined1);
        REQUIRE(calls == repeat);
        REQUIRE(jit.GetPC() == 0x1044);
        REQUIRE(jit.GetRegister(0) == static_cast<std::uint64_t>(repeat));
        REQUIRE(env.ticks_left == 7); // BR and prepared callback each consume their own cycles.
        jit.ClearHalt(Dynarmic::HaltReason::UserDefined1);
    }
    jit.SetPC(0x1048);
    env.ticks_left = 1;
    REQUIRE_FALSE(jit.Run()); // No cached indirect jump may run after the BR exhausts ticks.
    REQUIRE(calls == 2);
    REQUIRE(env.ticks_left == 0);
    REQUIRE(jit.GetPC() == 0x1040);
}
