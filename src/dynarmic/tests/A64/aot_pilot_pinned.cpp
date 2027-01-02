// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <Windows.h>
#include <bcrypt.h>
#include <catch2/catch_test_macros.hpp>

#include "dynarmic/backend/x64/aot_pilot_fixture.h"
#include "dynarmic/backend/x64/llvm_hot_tier_runtime.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/tests/A64/testenv.h"

using namespace Dynarmic;
namespace Pilot = Dynarmic::A64::HotTier::Pilot;

namespace {

std::array<std::uint8_t, 32> ArtifactDigest(const std::filesystem::path& dll, const std::filesystem::path& hash_file) {
    std::ifstream input{dll, std::ios::binary};
    std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
    REQUIRE_FALSE(bytes.empty());
    std::array<std::uint8_t, 32> digest{};
    REQUIRE(BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, bytes.data(), static_cast<ULONG>(bytes.size()),
                       digest.data(), static_cast<ULONG>(digest.size())) >= 0);
    std::ifstream hash_input{hash_file};
    std::string hex, filename, trailing;
    REQUIRE(static_cast<bool>(hash_input >> hex >> filename));
    REQUIRE(filename == "amberlith_rank124.dll");
    REQUIRE_FALSE(static_cast<bool>(hash_input >> trailing));
    REQUIRE(hex.size() == 64);
    for (std::size_t i = 0; i < digest.size(); ++i) {
        unsigned value{};
        const auto [end, error] = std::from_chars(hex.data() + i * 2, hex.data() + i * 2 + 2, value, 16);
        REQUIRE(error == std::errc{});
        REQUIRE(end == hex.data() + i * 2 + 2);
        REQUIRE(value == digest[i]);
    }
    return digest;
}

void Seed(A64::Jit& jit, std::uint64_t x1) {
    jit.SetPC(Pilot::amberlith_rank124[0].pc);
    jit.SetRegister(0, 0xdeadbeef);
    jit.SetRegister(1, x1);
    jit.SetRegister(7, 0x12345678);
    jit.SetSP(0x5678);
    jit.SetPstate(0xa0000000);
    jit.SetFpcr(0);
    jit.SetFpsr(0x10);
    jit.SetVector(3, {0x123456789abcdef0, 0xfedcba9876543210});
}

void CheckState(A64::Jit& aot, A64::Jit& baseline, A64TestEnv& aot_env, A64TestEnv& jit_env) {
    REQUIRE(aot.GetRegisters() == baseline.GetRegisters());
    REQUIRE(aot.GetPC() == baseline.GetPC());
    REQUIRE(aot.GetSP() == baseline.GetSP());
    REQUIRE(aot.GetPstate() == baseline.GetPstate());
    REQUIRE(aot.GetFpcr() == baseline.GetFpcr());
    REQUIRE(aot.GetFpsr() == baseline.GetFpsr());
    REQUIRE(aot.GetVectors() == baseline.GetVectors());
    REQUIRE(aot_env.ticks_left == jit_env.ticks_left);
}

struct Counted {
    A64::PrecompiledBlock original;
    std::size_t calls{};
};

void CountExecute(A64::Jit& jit, std::int64_t& remaining, void* context) noexcept {
    auto& count = *static_cast<Counted*>(context);
    ++count.calls;
    count.original.execute(jit, remaining, count.original.context);
}

struct WallClockEnv final : A64TestEnv {
    A64::Jit* jit{};
    std::size_t clock_reads{};
    std::size_t tick_reads{};
    std::size_t tick_writes{};

    std::uint64_t GetCNTPCT() override {
        ++clock_reads;
        jit->HaltExecution(HaltReason::UserDefined1);
        return 0x1122334455667788ULL;
    }
    std::uint64_t GetTicksRemaining() override {
        ++tick_reads;
        return A64TestEnv::GetTicksRemaining();
    }
    void AddTicks(std::uint64_t ticks) override {
        ++tick_writes;
        A64TestEnv::AddTicks(ticks);
    }
};

void CheckState(A64::Jit& aot, A64::Jit& baseline, WallClockEnv& aot_env, WallClockEnv& jit_env) {
    CheckState(aot, baseline, static_cast<A64TestEnv&>(aot_env), static_cast<A64TestEnv&>(jit_env));
    REQUIRE(aot_env.clock_reads == jit_env.clock_reads);
    REQUIRE(aot_env.tick_reads == jit_env.tick_reads);
    REQUIRE(aot_env.tick_writes == jit_env.tick_writes);
}

void SeedWallClock(A64::Jit& jit, std::uint64_t x1, std::uint64_t seed) {
    const auto next = [&seed] {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return seed;
    };
    jit.SetPC(Pilot::amberlith_rank124[0].pc);
    for (std::size_t i = 0; i < 31; ++i) jit.SetRegister(i, next());
    jit.SetRegister(1, x1);
    jit.SetSP(next());
    jit.SetPstate(static_cast<std::uint32_t>(next() & 0xf0000000U));
    jit.SetFpcr(0); // The pinned export's descriptor has no FPCR flags.
    jit.SetFpsr(static_cast<std::uint32_t>(next() & 0x9fU));
    for (std::size_t i = 0; i < 32; ++i) jit.SetVector(i, {next(), next()});
}

struct SparseEnvOverride {
    static constexpr const char* name = "EDEN_A64_AOT_RANK124_SPARSE";
    std::optional<std::string> previous;

    explicit SparseEnvOverride(const char* value) {
        if (const char* prior = std::getenv(name)) previous = prior;
        REQUIRE(_putenv_s(name, value) == 0);
    }
    ~SparseEnvOverride() { _putenv_s(name, previous ? previous->c_str() : ""); }
};

} // namespace

TEST_CASE("A64 pinned rank-124 sparse transfer matches generic AOT and JIT", "[a64][aot-pinned][aot-sparse]") {
    SparseEnvOverride sparse_off{"0"};
    const std::filesystem::path dll{DYNARMIC_AOT_PINNED_DLL_PATH};
    const auto digest = ArtifactDigest(dll, DYNARMIC_AOT_PINNED_HASH_PATH);
    REQUIRE(digest == Pilot::amberlith_rank124_sha256);
    const auto& spec = Pilot::amberlith_rank124[0];
    const auto candidate = A64::HotBlockCandidate::FromProfile(
        spec.pc, spec.pc, Pilot::amberlith_base, 0, 2150400,
        std::vector<std::uint32_t>{spec.words.begin(), spec.words.end()});
    REQUIRE(candidate);
    const auto orc_before = A64::HotTier::RuntimeOrcModuleCount();
    for (const bool wall_clock : {false, true}) {
        WallClockEnv sparse_env, generic_env, jit_env;
        for (auto* env : {&sparse_env, &generic_env, &jit_env}) {
            env->code_mem_start_address = spec.pc;
            env->code_mem.assign(0xa4 / 4 + 2, 0x14000000);
            env->code_mem[0] = spec.words[0];
            env->code_mem[1] = spec.words[1];
            env->code_mem[2] = 0xd53be020;
            env->code_mem[0xa4 / 4] = 0xd53be020;
        }
        A64::UserConfig sparse_config{}, generic_config{}, jit_config{};
        sparse_config.callbacks = &sparse_env;
        generic_config.callbacks = &generic_env;
        jit_config.callbacks = &jit_env;
        for (auto* config : {&sparse_config, &generic_config, &jit_config}) {
            config->enable_cycle_counting = !wall_clock;
            config->wall_clock_cntpct = wall_clock;
        }
        const auto sparse_batch = A64::HotTier::LoadPinnedAmberlithRank124(
            *candidate, Pilot::amberlith_base, sparse_config, dll, digest, A64::HotTier::Rank124Transfer::Sparse);
        const auto generic_batch = A64::HotTier::LoadPinnedAmberlithRank124(
            *candidate, Pilot::amberlith_base, generic_config, dll, digest);
        REQUIRE(sparse_batch.rejected == 0);
        REQUIRE(generic_batch.rejected == 0);
        REQUIRE(sparse_batch.blocks->blocks.size() == 1);
        REQUIRE(generic_batch.blocks->blocks.size() == 1);
        auto sparse_counted = std::make_shared<Counted>(Counted{sparse_batch.blocks->blocks.front()});
        auto generic_counted = std::make_shared<Counted>(Counted{generic_batch.blocks->blocks.front()});
        auto route = [](const A64::HotTier::PreparedBatch& batch, const std::shared_ptr<Counted>& counted) {
            auto blocks = std::make_shared<A64::PrecompiledBlockSet>(*batch.blocks);
            blocks->blocks.front().execute = CountExecute;
            blocks->blocks.front().context = counted.get();
            blocks->blocks.front().owner = counted;
            return blocks;
        };
        sparse_config.precompiled_blocks = route(sparse_batch, sparse_counted);
        generic_config.precompiled_blocks = route(generic_batch, generic_counted);
        A64::Jit sparse{sparse_config}, generic{generic_config}, baseline{jit_config};
        sparse_env.jit = &sparse;
        generic_env.jit = &generic;
        jit_env.jit = &baseline;
        std::uint64_t seed = 0x72a859f13c0be477ULL;
        for (const auto x1 : {0ULL, 3ULL, 4ULL, 5ULL, 0xffffffffULL,
                              0xdeadbeef00000003ULL, 0x8000000000000005ULL, UINT64_MAX}) {
            for (const auto budget : {0ULL, 1ULL, 2ULL, 3ULL, 7ULL}) {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                SeedWallClock(sparse, x1, seed);
                SeedWallClock(generic, x1, seed);
                SeedWallClock(baseline, x1, seed);
                sparse_env.ticks_left = generic_env.ticks_left = jit_env.ticks_left = budget;
                const auto sparse_before = sparse_counted->calls;
                const auto generic_before = generic_counted->calls;
                const auto sparse_halt = sparse.Run();
                const auto generic_halt = generic.Run();
                const auto jit_halt = baseline.Run();
                INFO("wall_clock=" << wall_clock << " x1=" << x1 << " budget=" << budget);
                REQUIRE(sparse_halt == generic_halt);
                REQUIRE(generic_halt == jit_halt);
                REQUIRE(sparse_counted->calls - sparse_before == generic_counted->calls - generic_before);
                if (wall_clock || budget >= 2) REQUIRE(sparse_counted->calls == sparse_before + 1);
                CheckState(sparse, generic, sparse_env, generic_env);
                CheckState(generic, baseline, generic_env, jit_env);
            }
        }
        SeedWallClock(sparse, 5, seed);
        SeedWallClock(generic, 5, seed);
        SeedWallClock(baseline, 5, seed);
        const auto sparse_before = sparse_counted->calls;
        const auto generic_before = generic_counted->calls;
        sparse.HaltExecution(HaltReason::UserDefined1);
        generic.HaltExecution(HaltReason::UserDefined1);
        baseline.HaltExecution(HaltReason::UserDefined1);
        REQUIRE(sparse.Run() == HaltReason::UserDefined1);
        REQUIRE(generic.Run() == HaltReason::UserDefined1);
        REQUIRE(baseline.Run() == HaltReason::UserDefined1);
        REQUIRE(sparse_counted->calls == sparse_before);
        REQUIRE(generic_counted->calls == generic_before);
        CheckState(sparse, generic, sparse_env, generic_env);
        CheckState(generic, baseline, generic_env, jit_env);

        for (const bool full_clear : {false, true}) {
            for (auto* env : {&sparse_env, &generic_env, &jit_env}) env->code_mem[0] = spec.words[0];
            A64::Jit invalid_sparse{sparse_config}, invalid_generic{generic_config}, invalid_baseline{jit_config};
            sparse_env.jit = &invalid_sparse;
            generic_env.jit = &invalid_generic;
            jit_env.jit = &invalid_baseline;
            SeedWallClock(invalid_sparse, 5, seed ^ 0x1234);
            SeedWallClock(invalid_generic, 5, seed ^ 0x1234);
            SeedWallClock(invalid_baseline, 5, seed ^ 0x1234);
            sparse_env.ticks_left = generic_env.ticks_left = jit_env.ticks_left = 2;
            const auto warm_sparse_before = sparse_counted->calls;
            const auto warm_generic_before = generic_counted->calls;
            const auto warm_sparse_halt = invalid_sparse.Run();
            const auto warm_generic_halt = invalid_generic.Run();
            const auto warm_baseline_halt = invalid_baseline.Run();
            INFO("wall_clock=" << wall_clock << " full_clear=" << full_clear);
            REQUIRE(warm_sparse_halt == warm_generic_halt);
            REQUIRE(warm_generic_halt == warm_baseline_halt);
            REQUIRE(sparse_counted->calls == warm_sparse_before + 1);
            REQUIRE(generic_counted->calls == warm_generic_before + 1);
            CheckState(invalid_sparse, invalid_generic, sparse_env, generic_env);
            CheckState(invalid_generic, invalid_baseline, generic_env, jit_env);

            for (auto* env : {&sparse_env, &generic_env, &jit_env}) env->code_mem[0] = 0x7100143f;
            for (auto* jit : {&invalid_sparse, &invalid_generic, &invalid_baseline}) {
                if (full_clear) jit->ClearCache();
                else jit->InvalidateCacheRange(spec.pc, 8);
                SeedWallClock(*jit, 5, seed ^ 0x5678);
            }
            sparse_env.ticks_left = generic_env.ticks_left = jit_env.ticks_left = 2;
            const auto changed_sparse_halt = invalid_sparse.Run();
            const auto changed_generic_halt = invalid_generic.Run();
            const auto changed_baseline_halt = invalid_baseline.Run();
            REQUIRE(changed_sparse_halt == changed_generic_halt);
            REQUIRE(changed_generic_halt == changed_baseline_halt);
            REQUIRE(sparse_counted->calls == warm_sparse_before + 1);
            REQUIRE(generic_counted->calls == warm_generic_before + 1);
            CheckState(invalid_sparse, invalid_generic, sparse_env, generic_env);
            CheckState(invalid_generic, invalid_baseline, generic_env, jit_env);
            REQUIRE((invalid_sparse.GetPC() == spec.pc + 8 || invalid_sparse.GetPC() == spec.pc + 12));
        }
    }
    REQUIRE(A64::HotTier::RuntimeOrcModuleCount() == orc_before);
}

TEST_CASE("A64 pinned rank-124 sparse opt-in fails closed", "[a64][aot-pinned][aot-sparse]") {
    const std::filesystem::path dll{DYNARMIC_AOT_PINNED_DLL_PATH};
    const auto digest = ArtifactDigest(dll, DYNARMIC_AOT_PINNED_HASH_PATH);
    const auto& spec = Pilot::amberlith_rank124[0];
    A64TestEnv env;
    env.code_mem_start_address = spec.pc;
    env.code_mem.assign(spec.words.begin(), spec.words.end());
    A64::UserConfig config{};
    config.callbacks = &env;
    const auto candidate = A64::HotBlockCandidate::FromProfile(
        spec.pc, spec.pc, Pilot::amberlith_base, 0, 2150400,
        std::vector<std::uint32_t>{spec.words.begin(), spec.words.end()});
    REQUIRE(candidate);
    for (const auto* malformed : {"true", "01", "2"}) {
        SparseEnvOverride override{malformed};
        for (const auto mode : {A64::HotTier::Rank124Transfer::Generic, A64::HotTier::Rank124Transfer::Sparse}) {
            const auto rejected = A64::HotTier::LoadPinnedAmberlithRank124(
                *candidate, Pilot::amberlith_base, config, dll, digest, mode);
            REQUIRE(rejected.rejected == 1);
            REQUIRE(rejected.blocks->blocks.empty());
        }
        A64TestEnv baseline_env;
        baseline_env.code_mem_start_address = spec.pc;
        baseline_env.code_mem = env.code_mem;
        A64::UserConfig fallback_config = config;
        fallback_config.precompiled_blocks = A64::HotTier::LoadPinnedAmberlithRank124(
            *candidate, Pilot::amberlith_base, config, dll, digest).blocks;
        A64::UserConfig baseline_config{};
        baseline_config.callbacks = &baseline_env;
        A64::Jit fallback{fallback_config}, baseline{baseline_config};
        Seed(fallback, 5);
        Seed(baseline, 5);
        env.ticks_left = baseline_env.ticks_left = 2;
        REQUIRE(fallback.Run() == baseline.Run());
        CheckState(fallback, baseline, env, baseline_env);
    }
    {
        SparseEnvOverride override{"0"};
        REQUIRE(SetEnvironmentVariableA(SparseEnvOverride::name, "") != 0);
        const auto rejected = A64::HotTier::LoadPinnedAmberlithRank124(
            *candidate, Pilot::amberlith_base, config, dll, digest);
        REQUIRE(rejected.rejected == 1);
        REQUIRE(rejected.blocks->blocks.empty());
    }
    {
        SparseEnvOverride override{"1"};
        const auto loaded = A64::HotTier::LoadPinnedAmberlithRank124(
            *candidate, Pilot::amberlith_base, config, dll, digest);
        REQUIRE(loaded.rejected == 0);
        REQUIRE(loaded.blocks->blocks.size() == 1);
        auto wrong_digest = digest;
        wrong_digest[0] ^= 0xff;
        const auto rejected = A64::HotTier::LoadPinnedAmberlithRank124(
            *candidate, Pilot::amberlith_base, config, dll, wrong_digest);
        REQUIRE(rejected.rejected == 1);
        REQUIRE(rejected.blocks->blocks.empty());
    }
    {
        SparseEnvOverride override{"0"};
        const auto loaded = A64::HotTier::LoadPinnedAmberlithRank124(
            *candidate, Pilot::amberlith_base, config, dll, digest);
        REQUIRE(loaded.rejected == 0);
        REQUIRE(loaded.blocks->blocks.size() == 1);
    }
    const auto rejected_mode = A64::HotTier::LoadPinnedAmberlithRank124(
        *candidate, Pilot::amberlith_base, config, dll, digest,
        static_cast<A64::HotTier::Rank124Transfer>(3));
    REQUIRE(rejected_mode.rejected == 1);
    REQUIRE(rejected_mode.blocks->blocks.empty());
}

TEST_CASE("A64 original-address rank-124 AOT bridge matches wall-clock JIT", "[a64][aot-pinned]") {
    const std::filesystem::path dll{DYNARMIC_AOT_PINNED_DLL_PATH};
    const auto digest = ArtifactDigest(dll, DYNARMIC_AOT_PINNED_HASH_PATH);
    const auto& spec = Pilot::amberlith_rank124[0];
    WallClockEnv aot_env, jit_env;
    for (auto* env : {&aot_env, &jit_env}) {
        env->code_mem_start_address = spec.pc;
        env->code_mem.assign(0xa4 / 4 + 2, 0x14000000); // B . outside the two controlled exits.
        env->code_mem[0] = spec.words[0];
        env->code_mem[1] = spec.words[1];
        env->code_mem[2] = 0xd53be020; // MRS X0,CNTPCT: halt both routes at the fallthrough.
        env->code_mem[0xa4 / 4] = 0xd53be020; // Same sentinel at the taken target.
    }
    const auto candidate = A64::HotBlockCandidate::FromProfile(
        spec.pc, spec.pc, Pilot::amberlith_base, 0, 2150400,
        std::vector<std::uint32_t>{spec.words.begin(), spec.words.end()});
    REQUIRE(candidate);
    A64::UserConfig aot_config{}, jit_config{};
    aot_config.callbacks = &aot_env;
    aot_config.wall_clock_cntpct = true;
    aot_config.enable_cycle_counting = false;
    jit_config.callbacks = &jit_env;
    jit_config.wall_clock_cntpct = true;
    jit_config.enable_cycle_counting = false;
    const auto orc_before = A64::HotTier::RuntimeOrcModuleCount();
    const auto loaded = A64::HotTier::LoadPinnedAmberlithRank124(
        *candidate, Pilot::amberlith_base, aot_config, dll, digest);
    REQUIRE(loaded.rejected == 0);
    REQUIRE(loaded.blocks->blocks.size() == 1);
    auto counted = std::make_shared<Counted>(Counted{loaded.blocks->blocks.front()});
    auto routed = std::make_shared<A64::PrecompiledBlockSet>(*loaded.blocks);
    routed->blocks.front().execute = CountExecute;
    routed->blocks.front().context = counted.get();
    routed->blocks.front().owner = counted;
    aot_config.precompiled_blocks = routed;
    A64::Jit aot{aot_config}, baseline{jit_config};
    aot_env.jit = &aot;
    jit_env.jit = &baseline;

    const auto run = [&](std::uint64_t x1, std::uint64_t seed, std::uint64_t budget) {
        SeedWallClock(aot, x1, seed);
        SeedWallClock(baseline, x1, seed);
        aot_env.ticks_left = jit_env.ticks_left = budget;
        aot_env.clock_reads = jit_env.clock_reads = 0;
        aot_env.tick_reads = jit_env.tick_reads = 0;
        aot_env.tick_writes = jit_env.tick_writes = 0;
        const auto prior = counted->calls;
        REQUIRE(aot.Run() == HaltReason::UserDefined1);
        REQUIRE(baseline.Run() == HaltReason::UserDefined1);
        REQUIRE(counted->calls == prior + 1);
        REQUIRE(aot_env.clock_reads == 1);
        REQUIRE(jit_env.clock_reads == 1);
        REQUIRE(aot_env.tick_reads == 0);
        REQUIRE(jit_env.tick_reads == 0);
        REQUIRE(aot_env.tick_writes == 0);
        REQUIRE(jit_env.tick_writes == 0);
        REQUIRE(aot_env.ticks_left == budget);
        CheckState(aot, baseline, aot_env, jit_env);
        REQUIRE(aot.GetPC() == spec.pc + (static_cast<std::uint32_t>(x1) > 4 ? 0xa4 : 8) + 4);
    };
    for (const auto x1 : {0ULL, 3ULL, 4ULL, 5ULL, 0xffffffffULL, UINT64_MAX}) {
        for (const auto budget : {0ULL, 1ULL, 2ULL, 7ULL}) {
            run(x1, 0xb12e09ac3574f681ULL ^ x1 ^ budget, budget);
        }
    }
    std::uint64_t random = 0x7d74d1b3ac153e93ULL;
    for (std::size_t i = 0; i < 64; ++i) {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        run(random, random ^ 0x924e86049cb105f3ULL, i % 3);
    }

    SeedWallClock(aot, 5, 0x1234);
    SeedWallClock(baseline, 5, 0x1234);
    const auto prior = counted->calls;
    aot.HaltExecution(HaltReason::UserDefined1);
    baseline.HaltExecution(HaltReason::UserDefined1);
    REQUIRE(aot.Run() == HaltReason::UserDefined1);
    REQUIRE(baseline.Run() == HaltReason::UserDefined1);
    REQUIRE(counted->calls == prior);
    CheckState(aot, baseline, aot_env, jit_env);

    auto wrong_digest = digest;
    wrong_digest[0] ^= 0xff;
    const auto rejected = A64::HotTier::LoadPinnedAmberlithRank124(
        *candidate, Pilot::amberlith_base, aot_config, dll, wrong_digest);
    REQUIRE(rejected.rejected == 1);
    REQUIRE(rejected.blocks->blocks.empty());
    aot_config.precompiled_blocks = rejected.blocks;
    A64::Jit fallback{aot_config};
    aot_env.jit = &fallback;
    SeedWallClock(fallback, 5, 0x4567);
    SeedWallClock(baseline, 5, 0x4567);
    aot_env.ticks_left = jit_env.ticks_left = 0;
    aot_env.clock_reads = jit_env.clock_reads = 0;
    REQUIRE(fallback.Run() == HaltReason::UserDefined1);
    REQUIRE(baseline.Run() == HaltReason::UserDefined1);
    REQUIRE(counted->calls == prior);
    CheckState(fallback, baseline, aot_env, jit_env);
    REQUIRE(A64::HotTier::RuntimeOrcModuleCount() == orc_before);
}

TEST_CASE("A64 original-address Amberlith rank-124 offline export matches Dynarmic", "[a64][aot-pinned]") {
    const std::filesystem::path dll{DYNARMIC_AOT_PINNED_DLL_PATH};
    const auto digest = ArtifactDigest(dll, DYNARMIC_AOT_PINNED_HASH_PATH);
    const auto& spec = Pilot::amberlith_rank124[0];
    A64TestEnv aot_env, jit_env;
    for (auto* env : {&aot_env, &jit_env}) {
        env->code_mem_start_address = spec.pc;
        env->code_mem.assign(spec.words.begin(), spec.words.end());
    }
    auto candidate = A64::HotBlockCandidate::FromProfile(
        spec.pc, spec.pc, Pilot::amberlith_base, 0, 2150400,
        std::vector<std::uint32_t>{spec.words.begin(), spec.words.end()});
    REQUIRE(candidate);
    REQUIRE(candidate->ImageOffset() == 0x883c0);
    A64::UserConfig aot_config{}, jit_config{};
    aot_config.callbacks = &aot_env;
    jit_config.callbacks = &jit_env;
    const auto orc_before = A64::HotTier::RuntimeOrcModuleCount();
    const auto loaded = A64::HotTier::LoadPinnedAmberlithRank124(*candidate, Pilot::amberlith_base,
                                                                  aot_config, dll, digest);
    REQUIRE(loaded.rejected == 0);
    REQUIRE(loaded.blocks->blocks.size() == 1);
    REQUIRE(A64::HotTier::RuntimeOrcModuleCount() == orc_before);
    auto counted = std::make_shared<Counted>(Counted{loaded.blocks->blocks.front()});
    auto routed = std::make_shared<A64::PrecompiledBlockSet>(*loaded.blocks);
    routed->blocks.front().execute = CountExecute;
    routed->blocks.front().context = counted.get();
    routed->blocks.front().owner = counted;
    aot_config.precompiled_blocks = routed;
    A64::Jit aot{aot_config}, baseline{jit_config};
    for (const auto x1 : {0ULL, 3ULL, 4ULL, 5ULL, 0xffffffffULL, UINT64_MAX}) {
        for (const auto ticks : {1ULL, 2ULL, 3ULL, 7ULL}) {
            Seed(aot, x1);
            Seed(baseline, x1);
            aot_env.ticks_left = jit_env.ticks_left = ticks;
            const auto prior = counted->calls;
            REQUIRE(aot.Run() == baseline.Run());
            REQUIRE(counted->calls == prior + 1);
            CheckState(aot, baseline, aot_env, jit_env);
            REQUIRE(aot.GetPC() == spec.pc + (static_cast<std::uint32_t>(x1) > 4 ? 0xa4 : 8));
        }
    }
    std::uint64_t random = 0x7d74d1b3ac153e93;
    for (std::size_t iteration = 0; iteration < 64; ++iteration) {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        Seed(aot, random);
        Seed(baseline, random);
        aot_env.ticks_left = jit_env.ticks_left = 2;
        const auto prior = counted->calls;
        REQUIRE(aot.Run() == baseline.Run());
        REQUIRE(counted->calls == prior + 1);
        CheckState(aot, baseline, aot_env, jit_env);
        REQUIRE(aot.GetPC() == spec.pc + (static_cast<std::uint32_t>(random) > 4 ? 0xa4 : 8));
    }
    REQUIRE(A64::HotTier::RuntimeOrcModuleCount() == orc_before);

    auto wrong_candidate = A64::HotBlockCandidate::FromProfile(
        spec.pc + 4, spec.pc + 4, Pilot::amberlith_base, 0, 2150400,
        std::vector<std::uint32_t>{spec.words.begin(), spec.words.end()});
    REQUIRE(wrong_candidate);
    const auto wrong_identity = A64::HotTier::LoadPinnedAmberlithRank124(
        *wrong_candidate, Pilot::amberlith_base, aot_config, dll, digest);
    REQUIRE(wrong_identity.rejected == 1);
    REQUIRE(wrong_identity.blocks->blocks.empty());

    auto wrong_digest = digest;
    wrong_digest[0] ^= 0xff;
    for (const auto& [path, hash, base] : {
             std::tuple{dll, wrong_digest, Pilot::amberlith_base},
             std::tuple{dll.parent_path() / "absent-rank124.dll", digest, Pilot::amberlith_base},
             std::tuple{dll, digest, Pilot::amberlith_base + 0x1000}}) {
        const auto rejected = A64::HotTier::LoadPinnedAmberlithRank124(*candidate, base, aot_config, path, hash);
        REQUIRE(rejected.rejected == 1);
        REQUIRE(rejected.blocks->blocks.empty());
        aot_config.precompiled_blocks = rejected.blocks;
        A64::Jit fallback{aot_config};
        Seed(fallback, 5);
        Seed(baseline, 5);
        aot_env.ticks_left = jit_env.ticks_left = 2;
        REQUIRE(fallback.Run() == baseline.Run());
        CheckState(fallback, baseline, aot_env, jit_env);
    }

    aot_env.code_mem[0] = 0x7100143f; // CMP W1,#5, not the pinned CMP W1,#4.
    jit_env.code_mem[0] = aot_env.code_mem[0];
    const auto stale = A64::HotTier::LoadPinnedAmberlithRank124(*candidate, Pilot::amberlith_base,
                                                                 aot_config, dll, digest);
    REQUIRE(stale.rejected == 1);
    REQUIRE(stale.blocks->blocks.empty());
    aot_config.precompiled_blocks = stale.blocks;
    A64::Jit stale_jit{aot_config}, stale_baseline{jit_config};
    Seed(stale_jit, 5);
    Seed(stale_baseline, 5);
    aot_env.ticks_left = jit_env.ticks_left = 2;
    REQUIRE(stale_jit.Run() == stale_baseline.Run());
    CheckState(stale_jit, stale_baseline, aot_env, jit_env);
    REQUIRE(stale_jit.GetPC() == spec.pc + 8);

    aot_env.code_mem[0] = spec.words[0];
    for (const auto& [cycle_counting, wall_clock] : {
             std::pair{false, false}, std::pair{true, true}}) {
        aot_config.enable_cycle_counting = cycle_counting;
        aot_config.wall_clock_cntpct = wall_clock;
        const auto unsupported_mode = A64::HotTier::LoadPinnedAmberlithRank124(
            *candidate, Pilot::amberlith_base, aot_config, dll, digest);
        REQUIRE(unsupported_mode.rejected == 1);
        REQUIRE(unsupported_mode.blocks->blocks.empty());
    }
    aot_config.enable_cycle_counting = false;
    aot_config.wall_clock_cntpct = true;
    aot_config.check_halt_on_memory_access = true;
    const auto debugger_mode = A64::HotTier::LoadPinnedAmberlithRank124(
        *candidate, Pilot::amberlith_base, aot_config, dll, digest);
    REQUIRE(debugger_mode.rejected == 1);
    REQUIRE(debugger_mode.blocks->blocks.empty());
    REQUIRE(A64::HotTier::RuntimeOrcModuleCount() == orc_before);
}
