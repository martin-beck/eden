// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <unordered_map>
#include <utility>
#include <vector>

#include <boost/unordered/unordered_flat_map.hpp>

#include "common/performance_profile.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/tests/A64/testenv.h"
#ifdef DYNARMIC_LLVM_HOT_TIER_RUNTIME
#include "dynarmic/backend/x64/llvm_hot_tier_runtime.h"
#endif

using namespace Dynarmic;

TEST_CASE("A64: linked arithmetic loop benchmark", "[a64][.benchmark]") {
    A64TestEnv linked_env;
    linked_env.code_mem = {0x91000400, 0xb5ffffe1}; // add x0, x0, #1; cbnz x1, back to add
    A64::UserConfig linked_config{};
    linked_config.callbacks = &linked_env;
    A64::Jit linked{linked_config};

    A64TestEnv unlinked_env;
    unlinked_env.code_mem = linked_env.code_mem;
    A64::UserConfig unlinked_config{};
    unlinked_config.callbacks = &unlinked_env;
    unlinked_config.optimizations &= ~OptimizationFlag::BlockLinking;
    A64::Jit unlinked{unlinked_config};

    auto run = [](A64::Jit& jit, A64TestEnv& env, std::uint64_t ticks) {
        jit.SetPC(0);
        jit.SetRegister(0, 0);
        jit.SetRegister(1, 1);
        env.ticks_left = ticks;
        jit.Run();
        return jit.GetRegister(0);
    };

    REQUIRE(run(linked, linked_env, 20) == 10);
    REQUIRE(run(unlinked, unlinked_env, 20) == 10);

    BENCHMARK("linked x64") {
        return run(linked, linked_env, 2'000'000);
    };
    BENCHMARK("unlinked x64") {
        return run(unlinked, unlinked_env, 2'000'000);
    };
}

TEST_CASE("A64: prepared fallback lookup microbenchmark", "[a64][.benchmark][lookup]") {
    // Model the two cache containers in a64_interface.cpp, without executing guest code.
    struct PreparedEntry {
        std::uintptr_t entry;
        std::uint64_t start;
        std::uint64_t end;
        std::shared_ptr<void> owner;
    };
    struct JitEntry {
        std::uintptr_t entry;
        std::size_t size;
    };
    constexpr std::size_t prepared_count = 176;
    constexpr std::size_t fallback_count = 4096;
    constexpr std::size_t iterations = 2'097'152;
    constexpr std::size_t repeats = 7;
    std::vector<std::uint64_t> descriptors(16'384);
    std::iota(descriptors.begin(), descriptors.end(), 0);
    for (auto& descriptor : descriptors) descriptor = 0x8000'0000 + descriptor * 4;
    std::mt19937 generator{0x176};
    std::shuffle(descriptors.begin(), descriptors.end(), generator);

    std::unordered_map<std::uint64_t, PreparedEntry> prepared;
    boost::unordered::unordered_flat_map<std::uint64_t, JitEntry> jit;
    prepared.reserve(prepared_count);
    jit.reserve(descriptors.size());
    for (const auto descriptor : descriptors) jit.emplace(descriptor, JitEntry{descriptor, 4});
    for (std::size_t i = 0; i < prepared_count; ++i) {
        const auto key = descriptors[i];
        prepared.emplace(key, PreparedEntry{key, key, key + 3, {}});
    }
    const std::vector<std::uint64_t> fallback(descriptors.begin() + prepared_count,
                                               descriptors.begin() + prepared_count + fallback_count);

    // A positive-only bit filter can skip map misses; stale bits after invalidation are harmless.
    std::array<std::uint64_t, 32> bits{};
    const auto positions = [](std::uint64_t key) {
        auto hash = (key >> 2) * 0x9e3779b97f4a7c15ULL;
        hash ^= hash >> 32;
        return std::pair{std::size_t(hash & 2047), std::size_t((hash >> 21) & 2047)};
    };
    for (std::size_t i = 0; i < prepared_count; ++i) {
        const auto [first, second] = positions(descriptors[i]);
        bits[first / 64] |= 1ULL << (first % 64);
        bits[second / 64] |= 1ULL << (second % 64);
    }
    const auto may_contain = [&](std::uint64_t key) {
        const auto [first, second] = positions(key);
        return (bits[first / 64] & (1ULL << (first % 64))) &&
               (bits[second / 64] & (1ULL << (second % 64)));
    };
    for (std::size_t i = 0; i < prepared_count; ++i) REQUIRE(may_contain(descriptors[i]));
    const auto false_positives = std::count_if(fallback.begin(), fallback.end(), may_contain);

    enum class Mode { Baseline, MapMiss, FilteredMiss };
    const auto execute = [&]<Mode mode>() {
        volatile std::uint64_t checksum = 0;
        for (std::size_t i = 0; i < iterations; ++i) {
            const auto key = fallback[i & (fallback_count - 1)];
            if constexpr (mode != Mode::Baseline) {
                if constexpr (mode == Mode::MapMiss) {
                    if (const auto found = prepared.find(key); found != prepared.end()) {
                        checksum = checksum + found->second.entry;
                        continue;
                    }
                } else {
                    if (may_contain(key)) {
                        if (const auto found = prepared.find(key); found != prepared.end()) {
                            checksum = checksum + found->second.entry;
                            continue;
                        }
                    }
                }
            }
            const auto found = jit.find(key);
            checksum = checksum + found->second.entry;
        }
        return checksum;
    };
    const auto expected = execute.template operator()<Mode::Baseline>();
    REQUIRE(execute.template operator()<Mode::MapMiss>() == expected);
    REQUIRE(execute.template operator()<Mode::FilteredMiss>() == expected);

    std::array<std::array<double, repeats>, 3> samples{};
    const auto measure = [&](auto mode, std::size_t round) {
        const auto start = std::chrono::steady_clock::now();
        const auto checksum = [&] {
            if (mode == Mode::Baseline) return execute.template operator()<Mode::Baseline>();
            if (mode == Mode::MapMiss) return execute.template operator()<Mode::MapMiss>();
            return execute.template operator()<Mode::FilteredMiss>();
        }();
        const auto elapsed = std::chrono::steady_clock::now() - start;
        REQUIRE(checksum == expected);
        samples[static_cast<std::size_t>(mode)][round] =
            std::chrono::duration<double, std::nano>(elapsed).count() / iterations;
    };
    for (std::size_t round = 0; round < repeats; ++round) {
        if (round & 1) {
            measure(Mode::FilteredMiss, round);
            measure(Mode::MapMiss, round);
            measure(Mode::Baseline, round);
        } else {
            measure(Mode::Baseline, round);
            measure(Mode::MapMiss, round);
            measure(Mode::FilteredMiss, round);
        }
    }
    const auto median = [](auto values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };
    std::cout << "lookup ns/fallback (local synthetic, 176 prepared, 16384 JIT map entries, "
              << "4096 sampled fallback keys, " << false_positives
              << " filter false positives/4096): baseline="
              << median(samples[0]) << " map_miss=" << median(samples[1])
              << " filtered_miss=" << median(samples[2]) << '\n';
}

#ifdef DYNARMIC_LLVM_HOT_TIER_RUNTIME
TEST_CASE("A64: warmed prepared entry bridge microbenchmark", "[a64][.benchmark][bridge]") {
    REQUIRE_FALSE(Common::PerformanceProfile::Enabled());
    REQUIRE(std::getenv("EDEN_A64_HOT_TIER_LIVENESS_JSONL") == nullptr);
    REQUIRE(std::getenv("EDEN_A64_HOT_TIER_MIN_WORDS") == nullptr);
    constexpr std::uint64_t pc = 0x1040;
    constexpr std::uint64_t base = 0x1000;
    constexpr std::size_t entries_per_sample = 200'000;
    constexpr std::size_t repeats = 10;
    const std::vector<std::uint32_t> code{0x91000400, 0x17ffffff}; // ADD X0,#1; B back to ADD.
    const auto candidate = A64::HotBlockCandidate::FromProfile(pc, pc, base, pc - base, 100, code);
    REQUIRE(candidate);

    A64TestEnv baseline_env, direct_env, copy_env, native_env;
    for (auto* env : {&baseline_env, &direct_env, &copy_env, &native_env}) {
        env->code_mem_start_address = pc;
        env->code_mem = code;
    }
    const auto config_for = [](A64TestEnv& env) {
        A64::UserConfig config{};
        config.callbacks = &env;
        config.optimizations &= ~OptimizationFlag::BlockLinking;
        config.optimizations &= ~OptimizationFlag::FastDispatch;
        config.optimizations &= ~OptimizationFlag::ReturnStackBuffer;
        return config;
    };
    auto baseline_config = config_for(baseline_env);
    auto direct_config = config_for(direct_env);
    auto copy_config = config_for(copy_env);
    auto native_config = config_for(native_env);

    const auto batch = A64::HotTier::Prepare({*candidate}, base, native_config);
    REQUIRE(batch.rejected == 0);
    REQUIRE(batch.blocks->blocks.size() == 1);
    struct CountedEntry {
        A64::PrecompiledBlock original;
        std::size_t calls{};
    };
    auto counted = std::make_shared<CountedEntry>(CountedEntry{batch.blocks->blocks.front()});
    auto validation_set = std::make_shared<A64::PrecompiledBlockSet>(*batch.blocks);
    const auto count_execute = +[](A64::Jit& jit, std::int64_t& remaining, void* context) noexcept {
        auto& entry = *static_cast<CountedEntry*>(context);
        ++entry.calls;
        entry.original.execute(jit, remaining, entry.original.context);
    };
    validation_set->blocks.front().execute = count_execute;
    validation_set->blocks.front().context = counted.get();
    validation_set->blocks.front().owner = counted;
    native_config.precompiled_blocks = validation_set;
    {
        A64::Jit validation{native_config};
        validation.SetPC(pc);
        native_env.ticks_left = 2;
        REQUIRE(validation.Run() == HaltReason{});
        REQUIRE(validation.GetRegister(0) == 1);
        REQUIRE(validation.GetPC() == pc);
        REQUIRE(native_env.ticks_left == 0);
        REQUIRE(counted->calls == 1);
    }

    auto direct_set = std::make_shared<A64::PrecompiledBlockSet>();
    direct_set->load_base = base;
    direct_set->blocks.push_back({*candidate,
        +[](A64::Jit& jit, std::int64_t& remaining, void*) noexcept {
            jit.SetRegister(0, jit.GetRegister(0) + 1);
            jit.SetPC(pc);
            remaining -= 2;
        }, nullptr, {}});
    auto direct_counted = std::make_shared<CountedEntry>(CountedEntry{direct_set->blocks.front()});
    auto direct_validation_set = std::make_shared<A64::PrecompiledBlockSet>(*direct_set);
    direct_validation_set->blocks.front().execute = count_execute;
    direct_validation_set->blocks.front().context = direct_counted.get();
    direct_validation_set->blocks.front().owner = direct_counted;
    direct_config.precompiled_blocks = direct_validation_set;
    {
        A64::Jit validation{direct_config};
        validation.SetPC(pc);
        direct_env.ticks_left = 2;
        REQUIRE(validation.Run() == HaltReason{});
        REQUIRE(validation.GetRegister(0) == 1);
        REQUIRE(validation.GetPC() == pc);
        REQUIRE(direct_env.ticks_left == 0);
        REQUIRE(direct_counted->calls == 1);
    }
    auto copy_set = std::make_shared<A64::PrecompiledBlockSet>();
    copy_set->load_base = base;
    copy_set->blocks.push_back({*candidate,
        +[](A64::Jit& jit, std::int64_t& remaining, void*) noexcept {
            // Architectural roundtrip for this no-memory block without LLVM execution.
            auto registers = jit.GetRegisters();
            const auto sp = jit.GetSP();
            const auto pc_value = jit.GetPC();
            const auto pstate = jit.GetPstate();
            const auto fpcr = jit.GetFpcr();
            const auto fpsr = jit.GetFpsr();
            ++registers[0];
            jit.SetRegisters(registers);
            jit.SetSP(sp);
            jit.SetPC(pc_value);
            jit.SetPstate(pstate);
            jit.SetFpcr(fpcr);
            jit.SetFpsr(fpsr);
            remaining -= 2;
        }, nullptr, {}});
    auto copy_counted = std::make_shared<CountedEntry>(CountedEntry{copy_set->blocks.front()});
    copy_set->blocks.front().execute = count_execute;
    copy_set->blocks.front().context = copy_counted.get();
    copy_set->blocks.front().owner = copy_counted;
    copy_config.precompiled_blocks = copy_set;
    // Keep counters on the exact JITs used for timed samples.
    A64::Jit baseline{baseline_config}, direct{direct_config}, copy{copy_config}, native{native_config};
    for (auto* jit : {&baseline, &direct, &copy, &native}) {
        jit->SetPC(pc);
        jit->SetRegister(0, 0);
        jit->SetFpcr(0);
        jit->SetFpsr(0);
    }

    const auto run_entries = [&](A64::Jit& jit, A64TestEnv& env, std::size_t count) {
        std::size_t halts{};
        for (std::size_t i = 0; i < count; ++i) {
            env.ticks_left = 2;
            if (jit.Run() != HaltReason{}) ++halts;
        }
        return halts;
    };
    for (auto [jit, env] : {std::pair{&baseline, &baseline_env}, std::pair{&direct, &direct_env},
                            std::pair{&copy, &copy_env}, std::pair{&native, &native_env}}) {
        REQUIRE(run_entries(*jit, *env, 1024) == 0);
        REQUIRE(jit->GetRegister(0) == 1024);
        REQUIRE(jit->GetPC() == pc);
        REQUIRE(env->ticks_left == 0);
        jit->SetRegister(0, 0);
        jit->SetFpsr(0);
    }
    REQUIRE(direct_counted->calls == 1025);
    REQUIRE(copy_counted->calls == 1024);
    REQUIRE(counted->calls == 1025);

    std::array<std::array<double, repeats>, 4> samples{};
    std::cout << "bridge_config entries_per_sample=" << entries_per_sample
              << " repeats=" << repeats << " guest_words=2 cycle_counting=1"
              << " linking=0 fast_dispatch=0 rsb=0 profile=0 liveness=0"
              << " prepared_routes_counted=1 data_memory_callbacks=0\n";
    const auto measure = [&](std::size_t arm, std::size_t round) {
        auto* jit = arm == 0 ? &baseline : arm == 1 ? &direct : arm == 2 ? &copy : &native;
        auto* env = arm == 0 ? &baseline_env : arm == 1 ? &direct_env : arm == 2 ? &copy_env : &native_env;
        const auto before = jit->GetRegister(0);
        const auto start = std::chrono::steady_clock::now();
        const auto halts = run_entries(*jit, *env, entries_per_sample);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        REQUIRE(halts == 0);
        REQUIRE(jit->GetRegister(0) == before + entries_per_sample);
        REQUIRE(jit->GetPC() == pc);
        REQUIRE(env->ticks_left == 0);
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
        samples[arm][round] = static_cast<double>(ns) / entries_per_sample;
        std::cout << "bridge_sample round=" << round << " arm="
                  << (arm == 0 ? "jit" : arm == 1 ? "direct_stub" : arm == 2 ? "state_roundtrip" : "llvm_bridge")
                  << " entries=" << entries_per_sample << " elapsed_ns=" << ns
                  << " ns_per_entry=" << samples[arm][round] << '\n';
    };
    for (std::size_t round = 0; round < repeats; ++round) {
        if (round & 1) {
            for (const auto arm : {3U, 2U, 1U, 0U}) measure(arm, round);
        } else {
            for (const auto arm : {0U, 1U, 2U, 3U}) measure(arm, round);
        }
    }
    REQUIRE(direct_counted->calls == 1025 + entries_per_sample * repeats);
    REQUIRE(copy_counted->calls == 1024 + entries_per_sample * repeats);
    REQUIRE(counted->calls == 1025 + entries_per_sample * repeats);
    std::cout << "bridge_routes direct=" << direct_counted->calls
              << " state_roundtrip=" << copy_counted->calls
              << " llvm=" << counted->calls << '\n';
    REQUIRE(baseline.GetRegisters() == direct.GetRegisters());
    REQUIRE(baseline.GetRegisters() == copy.GetRegisters());
    REQUIRE(baseline.GetRegisters() == native.GetRegisters());
    REQUIRE(baseline.GetPC() == direct.GetPC());
    REQUIRE(baseline.GetPC() == copy.GetPC());
    REQUIRE(baseline.GetPC() == native.GetPC());
    REQUIRE(baseline.GetPstate() == direct.GetPstate());
    REQUIRE(baseline.GetPstate() == copy.GetPstate());
    REQUIRE(baseline.GetPstate() == native.GetPstate());
    REQUIRE(baseline.GetSP() == direct.GetSP());
    REQUIRE(baseline.GetSP() == copy.GetSP());
    REQUIRE(baseline.GetSP() == native.GetSP());
    REQUIRE(baseline.GetFpcr() == direct.GetFpcr());
    REQUIRE(baseline.GetFpcr() == copy.GetFpcr());
    REQUIRE(baseline.GetFpcr() == native.GetFpcr());
    REQUIRE(baseline.GetFpsr() == direct.GetFpsr());
    REQUIRE(baseline.GetFpsr() == copy.GetFpsr());
    REQUIRE(baseline.GetFpsr() == native.GetFpsr());
    REQUIRE(baseline.GetVectors() == direct.GetVectors());
    REQUIRE(baseline.GetVectors() == copy.GetVectors());
    REQUIRE(baseline.GetVectors() == native.GetVectors());
    const auto median = [](auto values) {
        std::sort(values.begin(), values.end());
        return (values[values.size() / 2 - 1] + values[values.size() / 2]) / 2;
    };
    std::cout << "bridge_median ns/entry: jit=" << median(samples[0])
              << " direct_stub=" << median(samples[1])
              << " state_roundtrip=" << median(samples[2])
              << " llvm_bridge=" << median(samples[3]) << '\n';
}
#endif
