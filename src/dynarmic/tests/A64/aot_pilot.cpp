// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <tuple>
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

std::array<std::uint8_t, 32> DigestFixture(const std::filesystem::path& path) {
    std::ifstream input{path, std::ios::binary};
    std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    std::array<std::uint8_t, 32> digest{};
    REQUIRE_FALSE(bytes.empty());
    REQUIRE(BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, bytes.data(), static_cast<ULONG>(bytes.size()),
                       digest.data(), static_cast<ULONG>(digest.size())) >= 0);
    return digest;
}

void FillCode(A64TestEnv& env) {
    env.code_mem_start_address = Pilot::blocks.front().pc;
    const auto count = (Pilot::blocks.back().pc - env.code_mem_start_address) / 4 + 2;
    env.code_mem.assign(count, 0x14000000);
    for (const auto& spec : Pilot::blocks) {
        const auto offset = (spec.pc - env.code_mem_start_address) / 4;
        env.code_mem[offset] = spec.words[0];
        env.code_mem[offset + 1] = spec.words[1];
    }
}

struct ThrowingCodeEnv final : A64TestEnv {
    std::optional<std::uint64_t> throw_at;
    std::vector<std::uint64_t> reads;

    std::optional<std::uint32_t> MemoryReadCode(std::uint64_t pc) override {
        reads.push_back(pc);
        if (throw_at == pc) {
            throw std::runtime_error{"later candidate code read"};
        }
        return A64TestEnv::MemoryReadCode(pc);
    }
};

std::vector<A64::HotBlockCandidate> Candidates() {
    std::vector<A64::HotBlockCandidate> result;
    for (const auto& spec : Pilot::blocks) {
        auto candidate = A64::HotBlockCandidate::FromProfile(
            spec.pc, spec.pc, Pilot::load_base, static_cast<std::uint32_t>(spec.pc - Pilot::load_base),
            static_cast<std::uint32_t>(spec.words.size() * 4),
            std::vector<std::uint32_t>{spec.words.begin(), spec.words.end()});
        REQUIRE(candidate);
        result.push_back(*candidate);
    }
    return result;
}

struct Counted {
    A64::PrecompiledBlock original;
    std::size_t calls{};
};

void CountExecute(A64::Jit& jit, std::int64_t& remaining, void* context) noexcept {
    auto& counted = *static_cast<Counted*>(context);
    ++counted.calls;
    counted.original.execute(jit, remaining, counted.original.context);
}

void Seed(A64::Jit& jit, std::uint64_t pc, std::uint64_t x0, std::uint64_t x1, std::uint64_t x2) {
    jit.SetPC(pc);
    jit.SetRegister(0, x0);
    jit.SetRegister(1, x1);
    jit.SetRegister(2, x2);
    jit.SetRegister(7, 0x12345678);
    jit.SetSP(0x5678);
    jit.SetPstate(0xa0000000);
    jit.SetFpcr(0);
    jit.SetFpsr(0x10);
    jit.SetVector(3, {0x123456789abcdef0, 0xfedcba9876543210});
}

void CheckState(A64::Jit& native, A64::Jit& baseline, A64TestEnv& native_env, A64TestEnv& jit_env) {
    REQUIRE(native.GetRegisters() == baseline.GetRegisters());
    REQUIRE(native.GetSP() == baseline.GetSP());
    REQUIRE(native.GetVector(3) == baseline.GetVector(3));
    REQUIRE(native.GetPC() == baseline.GetPC());
    REQUIRE(native_env.ticks_left == jit_env.ticks_left);
    REQUIRE(native.GetPstate() == baseline.GetPstate());
    REQUIRE(native.GetFpsr() == baseline.GetFpsr());
    REQUIRE(native.GetFpcr() == baseline.GetFpcr());
}

} // namespace

TEST_CASE("A64 fixed-base AOT batch executes without runtime ORC", "[a64][aot-pilot]") {
    const std::filesystem::path dll_path{DYNARMIC_AOT_PILOT_DLL_PATH};
    const auto digest = DigestFixture(dll_path);
    auto candidates = Candidates();
    A64TestEnv native_env, jit_env;
    FillCode(native_env);
    FillCode(jit_env);
    A64::UserConfig native_config{}, jit_config{};
    native_config.callbacks = &native_env;
    jit_config.callbacks = &jit_env;
    const auto orc_before = A64::HotTier::RuntimeOrcModuleCount();
    const auto batch = A64::HotTier::LoadFixedBaseIntegerBatch(candidates, Pilot::load_base, native_config,
                                                               dll_path, digest);
    REQUIRE(batch.rejected == 0);
    REQUIRE(batch.blocks->blocks.size() == Pilot::blocks.size());
    REQUIRE(A64::HotTier::RuntimeOrcModuleCount() == orc_before);

    std::vector<std::shared_ptr<Counted>> counts;
    auto routed = std::make_shared<A64::PrecompiledBlockSet>(*batch.blocks);
    for (auto& block : routed->blocks) {
        auto counted = std::make_shared<Counted>(Counted{block});
        block.execute = CountExecute;
        block.context = counted.get();
        block.owner = counted;
        counts.push_back(std::move(counted));
    }
    native_config.precompiled_blocks = routed;
    A64::Jit native{native_config}, baseline{jit_config};
    for (const auto initial : {0ULL, 1ULL, UINT64_MAX, 0x123456789abcdef0ULL}) {
        for (const auto ticks : {1ULL, 2ULL, 3ULL, 8ULL}) {
            Seed(native, Pilot::blocks[0].pc, initial, 0, 0);
            Seed(baseline, Pilot::blocks[0].pc, initial, 0, 0);
            native_env.ticks_left = jit_env.ticks_left = ticks;
            const auto prior = counts[0]->calls;
            REQUIRE(native.Run() == baseline.Run());
            REQUIRE(counts[0]->calls == prior + (ticks + 1) / 2);
            CheckState(native, baseline, native_env, jit_env);
            REQUIRE(native.GetRegister(0) == initial + (ticks + 1) / 2);
            REQUIRE(native.GetPC() == Pilot::blocks[0].pc);
        }
    }
    for (const auto x1 : {0ULL, UINT64_MAX, 0x123456789abcdef0ULL}) {
        Seed(native, Pilot::blocks[1].pc, 0xaaa, x1, 0xf0f0f0f0f0f0f0f0ULL);
        Seed(baseline, Pilot::blocks[1].pc, 0xaaa, x1, 0xf0f0f0f0f0f0f0f0ULL);
        native_env.ticks_left = jit_env.ticks_left = 2;
        const auto prior = counts[1]->calls;
        REQUIRE(native.Run() == baseline.Run());
        REQUIRE(counts[1]->calls == prior + 1);
        CheckState(native, baseline, native_env, jit_env);
        REQUIRE(native.GetRegister(1) == (x1 ^ 0xf0f0f0f0f0f0f0f0ULL));
    }
    // Exact words from Amberlith rank 124 are rebased, not patched or re-encoded.
    for (const auto x1 : {0ULL, 3ULL, 4ULL, 5ULL, 0xffffffffULL, UINT64_MAX}) {
        Seed(native, Pilot::blocks[2].pc, 0xaaa, x1, 0xbbb);
        Seed(baseline, Pilot::blocks[2].pc, 0xaaa, x1, 0xbbb);
        native_env.ticks_left = jit_env.ticks_left = 2;
        const auto prior = counts[2]->calls;
        REQUIRE(native.Run() == baseline.Run());
        REQUIRE(counts[2]->calls == prior + 1);
        CheckState(native, baseline, native_env, jit_env);
        REQUIRE(native.GetPC() == Pilot::blocks[2].pc + (static_cast<std::uint32_t>(x1) > 4 ? 0xa4 : 8));
    }
    std::uint64_t random = 0x4ab781cc561e2d03;
    for (std::size_t iteration = 0; iteration < 128; ++iteration) {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        const auto x1 = random;
        const auto x2 = random >> 11;
        const auto index = iteration % 2 + 1;
        Seed(native, Pilot::blocks[index].pc, random ^ 0xdeadbeef, x1, x2);
        Seed(baseline, Pilot::blocks[index].pc, random ^ 0xdeadbeef, x1, x2);
        native_env.ticks_left = jit_env.ticks_left = 2;
        const auto prior = counts[index]->calls;
        REQUIRE(native.Run() == baseline.Run());
        REQUIRE(counts[index]->calls == prior + 1);
        CheckState(native, baseline, native_env, jit_env);
        if (index == 2) {
            REQUIRE(native.GetPC() == Pilot::blocks[2].pc + (static_cast<std::uint32_t>(x1) > 4 ? 0xa4 : 8));
        }
    }
    REQUIRE(A64::HotTier::RuntimeOrcModuleCount() == orc_before);

    Seed(native, Pilot::blocks[1].pc, 0, 7, 3);
    native.SetFpcr(0x800000);
    native_env.ticks_left = 2;
    const auto fpcr_prior = counts[1]->calls;
    REQUIRE(native.Run() == HaltReason{});
    REQUIRE(counts[1]->calls == fpcr_prior);
    REQUIRE(native.GetRegister(1) == 4);

    auto wrong_digest = digest;
    wrong_digest[0] ^= 0xff;
    for (const auto& [path, hash, load] : {
             std::tuple{dll_path, wrong_digest, Pilot::load_base},
             std::tuple{dll_path.parent_path() / "absent-aot-pilot.dll", digest, Pilot::load_base},
             std::tuple{dll_path, digest, Pilot::load_base + 0x1000}}) {
        const auto invalid = A64::HotTier::LoadFixedBaseIntegerBatch(candidates, load, native_config, path, hash);
        REQUIRE(invalid.rejected == Pilot::blocks.size());
        REQUIRE(invalid.blocks->blocks.empty());
    }
    auto wrong_candidates = candidates;
    wrong_candidates[1] = candidates[0];
    const auto wrong = A64::HotTier::LoadFixedBaseIntegerBatch(wrong_candidates, Pilot::load_base,
                                                               native_config, dll_path, digest);
    REQUIRE(wrong.rejected == 1);
    REQUIRE(wrong.blocks->blocks.size() == 2);

    native_env.code_mem[(Pilot::blocks[1].pc - native_env.code_mem_start_address) / 4] = 0x91000821;
    const auto stale = A64::HotTier::LoadFixedBaseIntegerBatch(candidates, Pilot::load_base,
                                                               native_config, dll_path, digest);
    REQUIRE(stale.rejected == 1);
    REQUIRE(stale.blocks->blocks.size() == 2);
    native_config.precompiled_blocks = stale.blocks;
    A64::Jit fallback{native_config};
    Seed(fallback, Pilot::blocks[1].pc, 0, 7, 3);
    native_env.ticks_left = 2;
    REQUIRE(fallback.Run() == HaltReason{});
    REQUIRE(fallback.GetRegister(1) == 9);

    // A changed word followed by invalidation revokes the prepared entry.
    native.InvalidateCacheRange(Pilot::blocks[1].pc, 4);
    const auto prior = counts[1]->calls;
    Seed(native, Pilot::blocks[1].pc, 0, 7, 3);
    native_env.ticks_left = 2;
    REQUIRE(native.Run() == HaltReason{});
    REQUIRE(counts[1]->calls == prior);
    REQUIRE(native.GetRegister(1) == 9);
    native_env.code_mem[(Pilot::blocks[1].pc - native_env.code_mem_start_address) / 4] = Pilot::blocks[1].words[0];
    native.ClearCache();
    Seed(native, Pilot::blocks[1].pc, 0, 7, 3);
    native_env.ticks_left = 2;
    REQUIRE(native.Run() == HaltReason{});
    REQUIRE(counts[1]->calls == prior + 1);
    REQUIRE(native.GetRegister(1) == 4);
    REQUIRE(A64::HotTier::RuntimeOrcModuleCount() == orc_before);
}

TEST_CASE("A64 AOT batch fails closed on a later callback exception and retains accepted code owner", "[a64][aot-pilot]") {
    const std::filesystem::path dll_path{DYNARMIC_AOT_PILOT_DLL_PATH};
    const auto digest = DigestFixture(dll_path);
    const auto candidates = Candidates();
    ThrowingCodeEnv env;
    FillCode(env);
    A64::UserConfig config{};
    config.callbacks = &env;
    const auto orc_before = A64::HotTier::RuntimeOrcModuleCount();
    REQUIRE(GetModuleHandleW(dll_path.c_str()) == nullptr);

    for (const auto index : {1U, 2U}) {
        env.reads.clear();
        env.throw_at = Pilot::blocks[index].pc;
        const auto failed = A64::HotTier::LoadFixedBaseIntegerBatch(candidates, Pilot::load_base, config,
                                                                    dll_path, digest);
        REQUIRE(env.reads.front() == Pilot::blocks[0].pc);
        REQUIRE(std::find(env.reads.begin(), env.reads.end(), Pilot::blocks[index].pc) != env.reads.end());
        REQUIRE(failed.rejected == candidates.size());
        REQUIRE(failed.blocks->blocks.empty());
        REQUIRE(GetModuleHandleW(dll_path.c_str()) == nullptr);
    }

    env.throw_at.reset();
    std::shared_ptr<const A64::PrecompiledBlockSet> retained;
    {
        const auto accepted = A64::HotTier::LoadFixedBaseIntegerBatch(candidates, Pilot::load_base, config,
                                                                       dll_path, digest);
        REQUIRE(accepted.rejected == 0);
        REQUIRE(accepted.blocks->blocks.size() == candidates.size());
        retained = accepted.blocks;
    }
    REQUIRE(GetModuleHandleW(dll_path.c_str()) != nullptr);
    {
        config.precompiled_blocks = retained;
        A64::Jit jit{config};
        retained.reset();
        config.precompiled_blocks.reset();
        REQUIRE(GetModuleHandleW(dll_path.c_str()) != nullptr);
        Seed(jit, Pilot::blocks[0].pc, 7, 0, 0);
        env.ticks_left = 2;
        REQUIRE(jit.Run() == HaltReason{});
        REQUIRE(jit.GetRegister(0) == 8);
    }
    REQUIRE(GetModuleHandleW(dll_path.c_str()) == nullptr);
    REQUIRE(A64::HotTier::RuntimeOrcModuleCount() == orc_before);
}
