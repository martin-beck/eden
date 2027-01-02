// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "common/performance_profile.h"
#include "dynarmic/backend/x64/aot_pilot_fixture.h"
#include "dynarmic/backend/x64/llvm_hot_tier_runtime.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/tests/A64/testenv.h"

#ifndef DYNARMIC_LLVM_AOT_PILOT_TEST
#error "The pinned AOT benchmark is a local test fixture only"
#endif

namespace {

namespace Pilot = Dynarmic::A64::HotTier::Pilot;
namespace A64 = Dynarmic::A64;
using Clock = std::chrono::steady_clock;

// Independent of the artifact's generated .sha256 sidecar. A different toolchain
// output must be reviewed and pinned before it can be benchmarked.
constexpr std::string_view pinned_sha256 = "7b15458174605897f12d8137b7e9fa2672f155f5d088026c88561d605913f687";
constexpr std::array<std::uint8_t, 32> pinned_digest{
    0x7b, 0x15, 0x45, 0x81, 0x74, 0x60, 0x58, 0x97,
    0xf1, 0x2d, 0x81, 0x37, 0xb7, 0xe9, 0xfa, 0x26,
    0x72, 0xf1, 0x55, 0xf5, 0xd0, 0x88, 0x02, 0x6c,
    0x88, 0x56, 0x1d, 0x60, 0x59, 0x13, 0xf6, 0x87,
};
constexpr std::array<std::uint64_t, 16> inputs{
    0, 5, 3, 4, 0xffffffffULL, 2, UINT64_MAX, 1,
    0x100000004ULL, 0x100000005ULL, 0x8000000000000000ULL, 6,
    0xdeadbeef00000003ULL, 0xdeadbeef00000005ULL, 4, 7,
};

void Require(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error{std::string{message}};
}

std::int64_t Ns(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
}

std::filesystem::path ArtifactPath() {
    const wchar_t* override_path = _wgetenv(L"EDEN_AOT_PINNED_DLL_PATH");
    const std::filesystem::path path = override_path ? std::filesystem::path{override_path}
                                                     : std::filesystem::path{DYNARMIC_AOT_PINNED_DLL_PATH};
    Require(path.is_absolute(), "Pinned AOT DLL path must be absolute");
    return path;
}

void CheckEnvironment() {
    Require(!Common::PerformanceProfile::Enabled(), "Profiler must be disabled");
    for (const char* name : {"EDEN_A64_HOT_TIER_LIVENESS_JSONL", "EDEN_A64_HOT_TIER_MIN_WORDS",
                             "EDEN_A64_PRECOMPILED_LINK_EXPERIMENT",
                             "EDEN_A64_PRECOMPILED_FAST_DISPATCH_EXPERIMENT",
                             "EDEN_A64_PRECOMPILED_RSB_EXPERIMENT", "EDEN_A64_AOT_RANK124_SPARSE"}) {
        Require(std::getenv(name) == nullptr, "Hot-tier diagnostic environment must be clear");
    }
}

A64::HotBlockCandidate Candidate() {
    const auto& spec = Pilot::amberlith_rank124[0];
    auto candidate = A64::HotBlockCandidate::FromProfile(
        spec.pc, spec.pc, Pilot::amberlith_base, 0, 2150400,
        std::vector<std::uint32_t>{spec.words.begin(), spec.words.end()});
    Require(candidate.has_value() && candidate->ImageOffset() == 0x883c0, "Pinned candidate is invalid");
    return std::move(*candidate);
}

struct Arm {
    A64TestEnv env;
    A64::UserConfig config{};
    std::unique_ptr<A64::Jit> jit;

    Arm() {
        const auto& spec = Pilot::amberlith_rank124[0];
        env.code_mem_start_address = spec.pc;
        env.code_mem.assign(spec.words.begin(), spec.words.end());
        config.callbacks = &env;
        config.optimizations &= ~Dynarmic::OptimizationFlag::BlockLinking;
        config.optimizations &= ~Dynarmic::OptimizationFlag::FastDispatch;
        config.optimizations &= ~Dynarmic::OptimizationFlag::ReturnStackBuffer;
    }
};

void LoadAot(Arm& arm, const A64::HotBlockCandidate& candidate, const std::filesystem::path& dll,
             bool sparse = false) {
    const auto loaded = A64::HotTier::LoadPinnedAmberlithRank124(
        candidate, Pilot::amberlith_base, arm.config, dll, pinned_digest,
        sparse ? A64::HotTier::Rank124Transfer::Sparse : A64::HotTier::Rank124Transfer::Generic);
    Require(loaded.rejected == 0 && loaded.blocks && loaded.blocks->blocks.size() == 1,
            "Pinned AOT DLL/candidate was rejected");
    arm.config.precompiled_blocks = loaded.blocks;
}

void Seed(A64::Jit& jit, std::uint64_t x1) {
    std::array<std::uint64_t, 31> registers{};
    for (std::size_t i = 0; i < registers.size(); ++i) registers[i] = 0x1234567800000000ULL + i;
    registers[1] = x1;
    std::array<A64::Vector, 32> vectors{};
    for (std::size_t i = 0; i < vectors.size(); ++i) vectors[i] = {i + 1, 0xfedcba9876543210ULL + i};
    jit.SetRegisters(registers);
    jit.SetVectors(vectors);
    jit.SetSP(0x5678);
    jit.SetPC(Pilot::amberlith_rank124[0].pc);
    jit.SetPstate(0xa0000000);
    jit.SetFpcr(0);
    jit.SetFpsr(0x10);
}

void CheckState(const Arm& aot, const Arm& jit) {
    Require(aot.jit->GetRegisters() == jit.jit->GetRegisters(), "Register mismatch");
    Require(aot.jit->GetVectors() == jit.jit->GetVectors(), "Vector mismatch");
    Require(aot.jit->GetSP() == jit.jit->GetSP(), "SP mismatch");
    Require(aot.jit->GetPC() == jit.jit->GetPC(), "PC mismatch");
    Require(aot.jit->GetPstate() == jit.jit->GetPstate(), "NZCV mismatch");
    Require(aot.jit->GetFpcr() == jit.jit->GetFpcr(), "FPCR mismatch");
    Require(aot.jit->GetFpsr() == jit.jit->GetFpsr(), "FPSR mismatch");
    Require(aot.env.ticks_left == jit.env.ticks_left, "Tick mismatch");
    Require(aot.env.modified_memory == jit.env.modified_memory, "Memory mismatch");
}

struct Counted {
    A64::PrecompiledBlock original;
    std::uint64_t calls{};
};

void CountExecute(A64::Jit& jit, std::int64_t& remaining, void* context) noexcept {
    auto& count = *static_cast<Counted*>(context);
    ++count.calls;
    count.original.execute(jit, remaining, count.original.context);
}

std::uint64_t RouteDiagnostic(const A64::HotBlockCandidate& candidate, const std::filesystem::path& dll,
                              bool sparse = false) {
    Arm arm;
    LoadAot(arm, candidate, dll, sparse);
    auto counted = std::make_shared<Counted>(Counted{arm.config.precompiled_blocks->blocks.front()});
    auto routed = std::make_shared<A64::PrecompiledBlockSet>(*arm.config.precompiled_blocks);
    routed->blocks.front().execute = CountExecute;
    routed->blocks.front().context = counted.get();
    routed->blocks.front().owner = counted;
    arm.config.precompiled_blocks = routed;
    arm.jit = std::make_unique<A64::Jit>(arm.config);
    Seed(*arm.jit, 5);
    arm.env.ticks_left = 2;
    Require(arm.jit->Run() == Dynarmic::HaltReason{}, "Route diagnostic halted");
    Require(counted->calls == 1 && arm.env.ticks_left == 0, "Prepared entry was not executed");
    return counted->calls;
}

void Correctness(const A64::HotBlockCandidate& candidate, const std::filesystem::path& dll,
                 bool sparse = false) {
    Arm aot, jit;
    LoadAot(aot, candidate, dll, sparse);
    aot.jit = std::make_unique<A64::Jit>(aot.config);
    jit.jit = std::make_unique<A64::Jit>(jit.config);
    const auto orc_before = A64::HotTier::RuntimeOrcModuleCount();
    std::uint64_t cases{};
    const auto check = [&](std::uint64_t x1, std::uint64_t ticks) {
        Seed(*aot.jit, x1);
        Seed(*jit.jit, x1);
        aot.env.ticks_left = jit.env.ticks_left = ticks;
        const auto aot_halt = aot.jit->Run();
        const auto jit_halt = jit.jit->Run();
        Require(aot_halt == jit_halt && aot_halt == Dynarmic::HaltReason{}, "Halt mismatch");
        CheckState(aot, jit);
        const auto target = Pilot::amberlith_rank124[0].pc +
                            (static_cast<std::uint32_t>(x1) > 4 ? 0xa4 : 8);
        Require(aot.jit->GetPC() == target, "Wrong branch target");
        ++cases;
    };
    for (const auto x1 : inputs) {
        for (const auto ticks : {1ULL, 2ULL, 3ULL, 7ULL}) check(x1, ticks);
    }
    std::uint64_t random = 0x7d74d1b3ac153e93ULL;
    for (std::size_t i = 0; i < 64; ++i) {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        check(random, 2);
    }
    Require(A64::HotTier::RuntimeOrcModuleCount() == orc_before, "Runtime ORC compilation occurred");
    const auto route = RouteDiagnostic(candidate, dll, sparse);
    std::cout << "diagnostic cases=" << cases << " prepared_entries=" << route
              << " runtime_orc_delta=0 full_state=1";
    if (sparse) std::cout << " transfer=sparse";
    std::cout << '\n';

    auto wrong_digest = pinned_digest;
    wrong_digest[0] ^= 0xff;
    const auto rejected_digest = A64::HotTier::LoadPinnedAmberlithRank124(
        candidate, Pilot::amberlith_base, aot.config, dll, wrong_digest);
    Require(rejected_digest.rejected == 1 && rejected_digest.blocks->blocks.empty(), "Digest mismatch admitted");
    const auto rejected_base = A64::HotTier::LoadPinnedAmberlithRank124(
        candidate, Pilot::amberlith_base + 0x1000, aot.config, dll, pinned_digest);
    Require(rejected_base.rejected == 1 && rejected_base.blocks->blocks.empty(), "Base mismatch admitted");
    Arm stale, fallback;
    stale.env.code_mem[0] = fallback.env.code_mem[0] = 0x7100143f; // CMP W1,#5.
    const auto rejected_code = A64::HotTier::LoadPinnedAmberlithRank124(
        candidate, Pilot::amberlith_base, stale.config, dll, pinned_digest);
    Require(rejected_code.rejected == 1 && rejected_code.blocks->blocks.empty(), "Stale code admitted");
    stale.config.precompiled_blocks = rejected_code.blocks;
    stale.jit = std::make_unique<A64::Jit>(stale.config);
    fallback.jit = std::make_unique<A64::Jit>(fallback.config);
    Seed(*stale.jit, 5);
    Seed(*fallback.jit, 5);
    stale.env.ticks_left = fallback.env.ticks_left = 2;
    Require(stale.jit->Run() == fallback.jit->Run(), "Rejected batch fallback halted");
    CheckState(stale, fallback);
    Require(stale.jit->GetPC() == Pilot::amberlith_rank124[0].pc + 8, "Fallback used stale code");
    Arm wall_clock;
    wall_clock.config.wall_clock_cntpct = true;
    const auto rejected_mode = A64::HotTier::LoadPinnedAmberlithRank124(
        candidate, Pilot::amberlith_base, wall_clock.config, dll, pinned_digest);
    Require(rejected_mode.rejected == 1 && rejected_mode.blocks->blocks.empty(), "Wall-clock mode admitted");
    Require(A64::HotTier::RuntimeOrcModuleCount() == orc_before, "Diagnostic caused runtime ORC compilation");
    aot.env.code_mem[0] = 0x7100143f;
    aot.jit->InvalidateCacheRange(Pilot::amberlith_rank124[0].pc, 8);
    Arm changed;
    changed.env.code_mem[0] = aot.env.code_mem[0];
    changed.jit = std::make_unique<A64::Jit>(changed.config);
    Seed(*aot.jit, 5);
    Seed(*changed.jit, 5);
    aot.env.ticks_left = changed.env.ticks_left = 2;
    Require(aot.jit->Run() == changed.jit->Run(), "Invalidated entry halted");
    CheckState(aot, changed);
    Require(aot.jit->GetPC() == Pilot::amberlith_rank124[0].pc + 8, "Invalidated entry used stale code");
    std::cout << "diagnostic digest_base_stale_wallclock_rejected=1 fallback=jit invalidated_entry=jit\n";
}

void Cold(bool aot, const A64::HotBlockCandidate& candidate, const std::filesystem::path& dll) {
    Arm arm;
    const auto orc_before = A64::HotTier::RuntimeOrcModuleCount();
    const auto start = Clock::now();
    if (aot) LoadAot(arm, candidate, dll);
    const auto loaded = Clock::now();
    arm.jit = std::make_unique<A64::Jit>(arm.config);
    const auto constructed = Clock::now();
    Seed(*arm.jit, 5);
    arm.env.ticks_left = 2;
    const auto first_start = Clock::now();
    const auto halt = arm.jit->Run();
    const auto first_end = Clock::now();
    Require(halt == Dynarmic::HaltReason{} && arm.env.ticks_left == 0 &&
                arm.jit->GetPC() == Pilot::amberlith_rank124[0].pc + 0xa4,
            "First entry failed");
    Require(A64::HotTier::RuntimeOrcModuleCount() == orc_before, "Runtime ORC compilation occurred");
    std::cout << "cold arm=" << (aot ? "aot" : "jit")
              << " load_ns=" << Ns(start, loaded) << " construct_ns=" << Ns(loaded, constructed)
              << " seed_ns=" << Ns(constructed, first_start)
              << " first_run_ns=" << Ns(first_start, first_end)
              << " total_ns=" << Ns(start, first_end) << " entries=1 runtime_orc_delta=0\n";
    std::cout.flush();
    Arm reference;
    if (!aot) LoadAot(reference, candidate, dll);
    reference.jit = std::make_unique<A64::Jit>(reference.config);
    Seed(*reference.jit, 5);
    reference.env.ticks_left = 2;
    Require(reference.jit->Run() == Dynarmic::HaltReason{}, "Cold reference halted");
    if (aot) CheckState(arm, reference);
    else CheckState(reference, arm);
    std::cout << "diagnostic cold_first_full_state_match=1\n";
    Correctness(candidate, dll);
}

struct BatchResult {
    std::int64_t elapsed_ns;
    std::uint64_t checksum;
};

BatchResult Batch(Arm& arm, std::size_t entries, std::size_t phase) {
    Dynarmic::HaltReason halts{};
    const auto start = Clock::now();
    for (std::size_t i = 0; i < entries; ++i) {
        const auto x1 = inputs[(i + phase) & (inputs.size() - 1)];
        arm.jit->SetPC(Pilot::amberlith_rank124[0].pc);
        arm.jit->SetRegister(1, x1);
        arm.jit->SetPstate(0xa0000000);
        arm.env.ticks_left = 2;
        halts |= arm.jit->Run();
    }
    const auto end = Clock::now();
    const auto final_x1 = inputs[(entries - 1 + phase) & (inputs.size() - 1)];
    const auto pc = arm.jit->GetPC();
    Require(halts == Dynarmic::HaltReason{} && arm.env.ticks_left == 0 &&
                pc == Pilot::amberlith_rank124[0].pc +
                          (static_cast<std::uint32_t>(final_x1) > 4 ? 0xa4 : 8),
            "Timed batch state mismatch");
    return {Ns(start, end), pc ^ arm.jit->GetPstate() ^ arm.jit->GetRegister(1)};
}

void Warm(const A64::HotBlockCandidate& candidate, const std::filesystem::path& dll) {
    Correctness(candidate, dll);
    Arm aot, jit;
    LoadAot(aot, candidate, dll);
    aot.jit = std::make_unique<A64::Jit>(aot.config);
    jit.jit = std::make_unique<A64::Jit>(jit.config);
    Seed(*aot.jit, 0);
    Seed(*jit.jit, 0);
    Batch(aot, 1024, 0);
    Batch(jit, 1024, 0);
    std::size_t entries = 65536;
    constexpr std::int64_t minimum_ns = 250'000'000;
    for (;;) {
        const auto a = Batch(aot, entries, 0);
        const auto j = Batch(jit, entries, 0);
        std::cout << "calibration entries=" << entries << " aot_ns=" << a.elapsed_ns
                  << " jit_ns=" << j.elapsed_ns << '\n';
        if (a.elapsed_ns >= minimum_ns && j.elapsed_ns >= minimum_ns) break;
        Require(entries < 8'388'608, "Cannot obtain 250 ms batches within calibration cap");
        entries *= 2;
    }
    std::cout << "warm_config rounds=20 samples_per_arm=40 entries_per_sample=" << entries
              << " guest_words=2 ticks_per_run=2 linking=0 fast_dispatch=0 rsb=0"
              << " profile=0 liveness=0 timed_route_wrapper=0 reset_pc_per_entry=1\n";
    std::cout.flush();
    for (std::size_t round = 0; round < 20; ++round) {
        const std::array<bool, 4> order = round & 1 ? std::array{false, true, true, false}
                                                     : std::array{true, false, false, true};
        std::array<std::uint64_t, 4> checksums{};
        for (std::size_t sample = 0; sample < order.size(); ++sample) {
            const bool use_aot = order[sample];
            const auto result = Batch(use_aot ? aot : jit, entries, round & 15);
            checksums[sample] = result.checksum;
            std::cout << "sample round=" << round << " slot=" << sample
                      << " arm=" << (use_aot ? "aot" : "jit") << " entries=" << entries
                      << " elapsed_ns=" << result.elapsed_ns << " checksum=" << result.checksum << '\n';
            std::cout.flush();
        }
        Require(checksums[0] == checksums[1] && checksums[1] == checksums[2] &&
                    checksums[2] == checksums[3], "Warm round checksum mismatch");
        CheckState(aot, jit);
        std::cout << "round_verified round=" << round << " full_state=1\n";
    }
    Require(A64::HotTier::RuntimeOrcModuleCount() == 0, "Runtime ORC compilation occurred");
}

void WarmBridge(const A64::HotBlockCandidate& candidate, const std::filesystem::path& dll) {
    Correctness(candidate, dll, true);
    Arm generic, sparse;
    LoadAot(generic, candidate, dll);
    LoadAot(sparse, candidate, dll, true);
    generic.jit = std::make_unique<A64::Jit>(generic.config);
    sparse.jit = std::make_unique<A64::Jit>(sparse.config);
    Seed(*generic.jit, 0);
    Seed(*sparse.jit, 0);
    Batch(generic, 1024, 0);
    Batch(sparse, 1024, 0);
    std::size_t entries = 65536;
    constexpr std::int64_t minimum_ns = 250'000'000;
    for (;;) {
        const auto b = Batch(generic, entries, 0);
        const auto c = Batch(sparse, entries, 0);
        std::cout << "bridge_calibration entries=" << entries << " generic_ns=" << b.elapsed_ns
                  << " sparse_ns=" << c.elapsed_ns << '\n';
        if (b.elapsed_ns >= minimum_ns && c.elapsed_ns >= minimum_ns) break;
        Require(entries < 8'388'608, "Cannot obtain 250 ms batches within calibration cap");
        entries *= 2;
    }
    std::cout << "bridge_warm_config rounds=20 samples_per_arm=40 entries_per_sample=" << entries
              << " guest_words=2 ticks_per_run=2 linking=0 fast_dispatch=0 rsb=0"
              << " profile=0 liveness=0 timed_route_wrapper=0 reset_pc_per_entry=1"
              << " generic_vs_sparse=1 full_state_check=round_end\n";
    std::cout.flush();
    for (std::size_t round = 0; round < 20; ++round) {
        const std::array<bool, 4> order = round & 1 ? std::array{false, true, true, false}
                                                     : std::array{true, false, false, true};
        std::array<std::uint64_t, 4> checksums{};
        for (std::size_t sample = 0; sample < order.size(); ++sample) {
            const bool use_sparse = order[sample];
            const auto result = Batch(use_sparse ? sparse : generic, entries, round & 15);
            checksums[sample] = result.checksum;
            std::cout << "bridge_sample round=" << round << " slot=" << sample
                      << " arm=" << (use_sparse ? "sparse" : "generic") << " entries=" << entries
                      << " elapsed_ns=" << result.elapsed_ns << " checksum=" << result.checksum << '\n';
            std::cout.flush();
        }
        Require(checksums[0] == checksums[1] && checksums[1] == checksums[2] &&
                    checksums[2] == checksums[3], "Bridge warm round checksum mismatch");
        CheckState(sparse, generic);
        std::cout << "bridge_round_verified round=" << round << " round_end_full_state=1\n";
    }
    Require(A64::HotTier::RuntimeOrcModuleCount() == 0, "Runtime ORC compilation occurred");
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: aot_pinned_benchmark --smoke|--smoke-sparse|--cold-aot|--cold-jit|--warm|--warm-bridge\n";
        return 2;
    }
    try {
        CheckEnvironment();
        const auto dll = ArtifactPath();
        const auto candidate = Candidate();
        std::cout << "fixture rank=124 pc=0x801f93c0 base=0x80171000 dll_sha256=" << pinned_sha256
                  << " process_cold_means_fresh_process_not_disk_cache=1\n";
        std::cout.flush();
        const std::string_view mode{argv[1]};
        if (mode == "--smoke") Correctness(candidate, dll);
        else if (mode == "--smoke-sparse") Correctness(candidate, dll, true);
        else if (mode == "--cold-aot") Cold(true, candidate, dll);
        else if (mode == "--cold-jit") Cold(false, candidate, dll);
        else if (mode == "--warm") Warm(candidate, dll);
        else if (mode == "--warm-bridge") WarmBridge(candidate, dll);
        else return 2;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "aot_pinned_benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
