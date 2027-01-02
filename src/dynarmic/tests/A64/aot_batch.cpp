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
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <Windows.h>
#include <bcrypt.h>
#include <catch2/catch_test_macros.hpp>

#include "dynarmic/backend/x64/aot_batch_fixture.h"
#include "dynarmic/backend/x64/llvm_hot_tier.h"
#include "dynarmic/backend/x64/llvm_hot_tier_runtime.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/tests/A64/testenv.h"

namespace Batch = Dynarmic::A64::HotTier::BatchPilot;

namespace {
std::array<std::uint8_t, 32> Hash(const std::uint8_t* bytes, std::size_t count) {
    std::array<std::uint8_t, 32> hash{};
    REQUIRE(BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0,
                       const_cast<std::uint8_t*>(bytes), static_cast<ULONG>(count),
                       hash.data(), static_cast<ULONG>(hash.size())) >= 0);
    return hash;
}

std::array<std::uint8_t, 32> CodeHash(const Batch::Spec& spec) {
    std::array<std::uint8_t, 16> bytes{};
    for (std::size_t i = 0; i < spec.count; ++i) {
        for (std::size_t j = 0; j < 4; ++j) {
            bytes[i * 4 + j] = static_cast<std::uint8_t>(spec.words[i] >> (j * 8));
        }
    }
    return Hash(bytes.data(), spec.count * 4);
}

bool Matches(const Batch::Metadata& metadata, const Batch::Spec& spec) {
    const Batch::Metadata expected_prefix{Batch::magic, Batch::version, Batch::base,
        spec.pc, spec.rank, spec.count, spec.executions, sizeof(ProbeState), Batch::blocks.size(),
        Batch::manifest_fnv, Batch::StateAbi<ProbeState>(), Batch::required_host_features};
    for (std::size_t i = 0; i < 12; ++i) {
        if (metadata[i] != expected_prefix[i]) return false;
    }
    const auto hash = CodeHash(spec);
    for (std::size_t i = 0; i < hash.size(); ++i) {
        if (static_cast<std::uint8_t>(metadata[12 + i / 8] >> ((i % 8) * 8)) != hash[i]) return false;
    }
    return true;
}

std::uint64_t Next(std::uint64_t& seed) {
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    return seed;
}

void Seed(ProbeState& state, Dynarmic::A64::Jit& jit, const Batch::Spec& spec,
          std::uint64_t seed, std::size_t trial) {
    state.pc = spec.pc;
    state.ticks = spec.count;
    state.sp = Next(seed);
    state.nzcv = (trial % 16) * 0x10000000ULL;
    state.fpcr = 0;
    state.fpsr = Next(seed) & 0x9f;
    jit.SetPC(state.pc);
    jit.SetSP(state.sp);
    jit.SetPstate(static_cast<std::uint32_t>(state.nzcv));
    jit.SetFpcr(0);
    jit.SetFpsr(static_cast<std::uint32_t>(state.fpsr));
    for (std::size_t i = 0; i < 31; ++i) {
        state.reg[i] = Next(seed);
        jit.SetRegister(i, state.reg[i]);
    }
    const auto set_reg = [&](std::size_t index, std::uint64_t value) {
        state.reg[index] = value;
        jit.SetRegister(index, value);
    };
    // Both sides and equality, including W/X boundaries, for every compare.
    if (trial < 8) {
        const std::array<std::uint64_t, 8> edges{0, 1, 4, 5, 0x7fffffff,
                                                 0xffffffff, 0x8000000000000000ULL, UINT64_MAX};
        set_reg(1, edges[trial]);
    }
    if (trial < 12) {
        const auto pattern = trial % 3;
        const auto other = pattern == 0 ? 8ULL : pattern == 1 ? 7ULL : 9ULL;
        switch (spec.rank) {
        case 19: set_reg(1, 8); set_reg(2, other + 4); break;
        case 56: set_reg(30, 8); set_reg(19, pattern == 0 ? 24 : pattern == 1 ? 23 : 25); break;
        case 124: set_reg(1, pattern == 0 ? 4 : pattern == 1 ? 3 : 5); break;
        case 139: set_reg(10, pattern == 0 ? 3 : pattern == 1 ? 2 : 4); break;
        case 141: set_reg(25, 8); set_reg(21, other); break;
        case 230: set_reg(26, 8); set_reg(19, other); break;
        default: break;
        }
    }
    for (std::size_t i = 0; i < 32; ++i) {
        state.vector[i] = {Next(seed), Next(seed)};
        jit.SetVector(i, state.vector[i]);
    }
}

struct BatchOptIn {
    std::optional<std::string> previous;
    explicit BatchOptIn(const char* value) {
        if (const char* prior = std::getenv("EDEN_A64_AOT_BATCH7")) previous = prior;
        REQUIRE(_putenv_s("EDEN_A64_AOT_BATCH7", value) == 0);
    }
    ~BatchOptIn() { _putenv_s("EDEN_A64_AOT_BATCH7", previous ? previous->c_str() : ""); }
};

std::vector<Dynarmic::A64::HotBlockCandidate> Candidates() {
    std::vector<Dynarmic::A64::HotBlockCandidate> candidates;
    for (const auto& spec : Batch::blocks) {
        auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
            spec.pc, spec.pc, Batch::base, 0, 2150400,
            {spec.words.begin(), spec.words.begin() + spec.count});
        REQUIRE(candidate);
        candidates.push_back(std::move(*candidate));
    }
    return candidates;
}

void MapBlocks(A64TestEnv& env) {
    constexpr std::uint64_t start = 0x801f0f88;
    constexpr std::uint64_t end = 0x801f93c8;
    env.code_mem_start_address = start;
    env.code_mem.assign((end - start) / 4, 0x14000000);
    for (const auto& spec : Batch::blocks) {
        const auto offset = (spec.pc - start) / 4;
        for (std::size_t word = 0; word < spec.count; ++word) {
            env.code_mem[offset + word] = spec.words[word];
        }
    }
}

void CheckJits(Dynarmic::A64::Jit& aot, Dynarmic::A64::Jit& jit,
               const A64TestEnv& aot_env, const A64TestEnv& jit_env) {
    REQUIRE(aot.GetRegisters() == jit.GetRegisters());
    REQUIRE(aot.GetPC() == jit.GetPC());
    REQUIRE(aot.GetSP() == jit.GetSP());
    REQUIRE(aot.GetPstate() == jit.GetPstate());
    REQUIRE(aot.GetFpcr() == jit.GetFpcr());
    REQUIRE(aot.GetFpsr() == jit.GetFpsr());
    REQUIRE(aot.GetVectors() == jit.GetVectors());
    REQUIRE(aot_env.ticks_left == jit_env.ticks_left);
    REQUIRE(aot_env.modified_memory == jit_env.modified_memory);
}

struct Counted {
    Dynarmic::A64::PrecompiledBlock original;
    std::size_t calls{};
};

void CountExecute(Dynarmic::A64::Jit& jit, std::int64_t& remaining, void* context) noexcept {
    auto& count = *static_cast<Counted*>(context);
    ++count.calls;
    count.original.execute(jit, remaining, count.original.context);
}

struct Routed {
    std::shared_ptr<Dynarmic::A64::PrecompiledBlockSet> blocks;
    std::vector<std::shared_ptr<Counted>> counts;
};

Routed CountedRoute(const Dynarmic::A64::HotTier::PreparedBatch& batch) {
    Routed route{std::make_shared<Dynarmic::A64::PrecompiledBlockSet>(*batch.blocks), {}};
    for (auto& block : route.blocks->blocks) {
        auto counted = std::make_shared<Counted>(Counted{block});
        block.execute = CountExecute;
        block.context = counted.get();
        block.owner = counted;
        route.counts.push_back(std::move(counted));
    }
    return route;
}

std::size_t Calls(const Routed& route, std::uint64_t pc) {
    for (const auto& count : route.counts) {
        if (count->original.candidate.ImageOffset() == pc - Batch::base) return count->calls;
    }
    return 0;
}
} // namespace

TEST_CASE("A64 pinned integer batch exports match Dynarmic JIT", "[a64][aot-batch]") {
    const std::filesystem::path dll{DYNARMIC_AOT_BATCH_DLL_PATH};
    const std::filesystem::path hash_file{DYNARMIC_AOT_BATCH_HASH_PATH};
    std::ifstream input{dll, std::ios::binary};
    const std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
    REQUIRE_FALSE(bytes.empty());
    REQUIRE(bytes.size() < 8 * 1024 * 1024);
    const auto digest = Hash(bytes.data(), bytes.size());
    std::ifstream sidecar{hash_file};
    std::string hex, filename, extra;
    REQUIRE(static_cast<bool>(sidecar >> hex >> filename));
    REQUIRE(filename == "amberlith_batch_v2.dll");
    REQUIRE(hex.size() == 64);
    REQUIRE_FALSE(static_cast<bool>(sidecar >> extra));
    for (std::size_t i = 0; i < digest.size(); ++i) {
        unsigned value{};
        const auto [end, error] = std::from_chars(hex.data() + i * 2, hex.data() + i * 2 + 2, value, 16);
        REQUIRE(error == std::errc{});
        REQUIRE(end == hex.data() + i * 2 + 2);
        REQUIRE(value == digest[i]);
    }
    REQUIRE(digest == Batch::artifact_sha256);
    const auto module = LoadLibraryExW(dll.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR);
    REQUIRE(module != nullptr);
    struct Unload { HMODULE module; ~Unload() { FreeLibrary(module); } } unload{module};
    const auto orc_before = Dynarmic::A64::HotTier::RuntimeOrcModuleCount();

    for (const auto& spec : Batch::blocks) {
        INFO("rank=" << spec.rank << " pc=" << spec.pc);
        const auto* metadata = reinterpret_cast<const Batch::Metadata*>(GetProcAddress(module, spec.metadata));
        const auto entry = reinterpret_cast<void (*)(ProbeState*)>(GetProcAddress(module, spec.entry));
        REQUIRE(metadata != nullptr);
        REQUIRE(entry != nullptr);
        REQUIRE(Matches(*metadata, spec));
        auto wrong = *metadata;
        wrong[2] ^= 0x1000; // wrong base
        REQUIRE_FALSE(Matches(wrong, spec));
        wrong = *metadata;
        wrong[1] ^= 1; // incompatible metadata version
        REQUIRE_FALSE(Matches(wrong, spec));
        wrong = *metadata;
        wrong[10] ^= 1; // incompatible state ABI
        REQUIRE_FALSE(Matches(wrong, spec));
        wrong = *metadata;
        wrong[11] ^= 1; // unsupported host feature contract
        REQUIRE_FALSE(Matches(wrong, spec));
        wrong = *metadata;
        wrong[12] ^= 1; // changed code bytes
        REQUIRE_FALSE(Matches(wrong, spec));
        A64TestEnv env;
        env.code_mem_start_address = spec.pc;
        env.code_mem.assign(spec.words.begin(), spec.words.begin() + spec.count);
        Dynarmic::A64::UserConfig config{};
        config.callbacks = &env;
        Dynarmic::A64::Jit jit{config};
        std::uint64_t random = 0x1d0eafb3c4796285ULL ^ spec.pc;
        std::set<std::uint64_t> exits;
        for (std::size_t trial = 0; trial < 72; ++trial) {
            ProbeState state{};
            Seed(state, jit, spec, Next(random), trial);
            env.ticks_left = spec.count;
            entry(&state);
            INFO("trial=" << trial);
            REQUIRE(jit.Run() == Dynarmic::HaltReason{});
            REQUIRE(state.reg == jit.GetRegisters());
            REQUIRE(state.pc == jit.GetPC());
            exits.insert(state.pc);
            REQUIRE(state.sp == jit.GetSP());
            REQUIRE(state.nzcv == jit.GetPstate());
            REQUIRE(state.fpsr == jit.GetFpsr());
            REQUIRE(state.fpcr == jit.GetFpcr());
            REQUIRE(state.vector == jit.GetVectors());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.consumed_cycles == spec.count);
            REQUIRE_FALSE(env.code_mem_modified_by_guest);
            REQUIRE(env.modified_memory.empty());
        }
        REQUIRE(exits.size() == (spec.rank == 213 ? 1 : 2));
    }
    REQUIRE(Dynarmic::A64::HotTier::RuntimeOrcModuleCount() == orc_before);
}

TEST_CASE("A64 pinned batch prepared stubs match independent JIT", "[a64][aot-batch][aot-batch-bridge]") {
    BatchOptIn enabled{"1"};
    A64TestEnv native_env, jit_env;
    MapBlocks(native_env);
    MapBlocks(jit_env);
    Dynarmic::A64::UserConfig native_config{}, jit_config{};
    native_config.callbacks = &native_env;
    jit_config.callbacks = &jit_env;
    const auto orc_before = Dynarmic::A64::HotTier::RuntimeOrcModuleCount();
    const auto batch = Dynarmic::A64::HotTier::LoadPinnedAmberlithBatch7(
        Candidates(), Batch::base, native_config, DYNARMIC_AOT_BATCH_DLL_PATH, Batch::image_sha256);
    REQUIRE(batch.rejected == 0);
    REQUIRE(batch.blocks->blocks.size() == 7);
    auto route = CountedRoute(batch);
    native_config.precompiled_blocks = route.blocks;
    Dynarmic::A64::Jit native{native_config}, baseline{jit_config};
    for (const auto& spec : Batch::blocks) {
        INFO("rank=" << spec.rank);
        std::set<std::uint64_t> exits;
        std::uint64_t random = 0x9b7e8133f528473dULL ^ spec.pc;
        for (std::size_t trial = 0; trial < 48; ++trial) {
            for (const auto budget : {1U, spec.count}) {
                const auto seed = Next(random);
                ProbeState initial{};
                Seed(initial, native, spec, seed, trial);
                Seed(initial, baseline, spec, seed, trial);
                native_env.ticks_left = jit_env.ticks_left = budget;
                const auto prior = Calls(route, spec.pc);
                INFO("trial=" << trial << " budget=" << budget);
                REQUIRE(native.Run() == baseline.Run());
                REQUIRE(Calls(route, spec.pc) == prior + 1);
                CheckJits(native, baseline, native_env, jit_env);
                REQUIRE(native_env.ticks_left == 0);
                exits.insert(native.GetPC());
            }
        }
        REQUIRE(exits.size() == (spec.rank == 213 ? 1 : 2));
    }
    REQUIRE(Dynarmic::A64::HotTier::RuntimeOrcModuleCount() == orc_before);
}

TEST_CASE("A64 pinned batch admission fails closed and rejects only changed code", "[a64][aot-batch][aot-batch-bridge]") {
    A64TestEnv native_env, jit_env;
    MapBlocks(native_env);
    MapBlocks(jit_env);
    Dynarmic::A64::UserConfig config{}, jit_config{};
    config.callbacks = &native_env;
    jit_config.callbacks = &jit_env;
    const auto candidates = Candidates();
    const std::filesystem::path dll{DYNARMIC_AOT_BATCH_DLL_PATH};
    const auto load = [&](const std::filesystem::path& path = DYNARMIC_AOT_BATCH_DLL_PATH,
                          std::uint64_t base = Batch::base,
                          const std::array<std::uint8_t, 32>& image = Batch::image_sha256) {
        return Dynarmic::A64::HotTier::LoadPinnedAmberlithBatch7(candidates, base, config, path, image);
    };
    {
        BatchOptIn disabled{"0"};
        const auto batch = load();
        REQUIRE(batch.rejected == 7);
        REQUIRE(batch.blocks->blocks.empty());
    }
    {
        BatchOptIn invalid{"01"};
        REQUIRE(load().rejected == 7);
    }
    {
        BatchOptIn invalid{""};
        REQUIRE(load().rejected == 7);
    }
    BatchOptIn enabled{"1"};
    auto wrong_image = Batch::image_sha256;
    wrong_image[0] ^= 1;
    REQUIRE(load(dll, Batch::base, wrong_image).rejected == 7);
    REQUIRE(load(dll, Batch::base + 0x1000).rejected == 7);
    REQUIRE(load(dll.parent_path() / "missing-batch.dll").rejected == 7);
    REQUIRE(load(std::filesystem::path{LR"(\\server\share\amberlith_batch_v2.dll)"}).rejected == 7);
    REQUIRE(load(DYNARMIC_AOT_PINNED_DLL_PATH).rejected == 7);
    auto malformed = candidates;
    malformed.pop_back();
    REQUIRE(Dynarmic::A64::HotTier::LoadPinnedAmberlithBatch7(
        malformed, Batch::base, config, dll, Batch::image_sha256).rejected == 6);

    const auto& rank19 = Batch::blocks[0];
    const auto word4 = (rank19.pc + 12 - native_env.code_mem_start_address) / 4;
    native_env.code_mem[word4] = jit_env.code_mem[word4] = 0x54fffb20;
    const auto partial = load();
    REQUIRE(partial.rejected == 1);
    REQUIRE(partial.blocks->blocks.size() == 6);
    auto route = CountedRoute(partial);
    config.precompiled_blocks = route.blocks;
    Dynarmic::A64::Jit native{config}, baseline{jit_config};
    for (const auto& spec : {Batch::blocks[0], Batch::blocks[1]}) {
        ProbeState initial{};
        Seed(initial, native, spec, 0x3e740578abcdU, 0);
        Seed(initial, baseline, spec, 0x3e740578abcdU, 0);
        native_env.ticks_left = jit_env.ticks_left = spec.count;
        const auto prior = Calls(route, spec.pc);
        REQUIRE(native.Run() == baseline.Run());
        REQUIRE(Calls(route, spec.pc) == prior + (spec.rank == 19 ? 0 : 1));
        CheckJits(native, baseline, native_env, jit_env);
    }
}

TEST_CASE("A64 pinned batch range and full invalidation revoke stale stubs", "[a64][aot-batch][aot-batch-bridge]") {
    BatchOptIn enabled{"1"};
    A64TestEnv native_env, jit_env;
    MapBlocks(native_env);
    MapBlocks(jit_env);
    Dynarmic::A64::UserConfig config{}, jit_config{};
    config.callbacks = &native_env;
    jit_config.callbacks = &jit_env;
    const auto orc_before = Dynarmic::A64::HotTier::RuntimeOrcModuleCount();
    const auto batch = Dynarmic::A64::HotTier::LoadPinnedAmberlithBatch7(
        Candidates(), Batch::base, config, DYNARMIC_AOT_BATCH_DLL_PATH, Batch::image_sha256);
    REQUIRE(batch.rejected == 0);
    auto route = CountedRoute(batch);
    config.precompiled_blocks = route.blocks;
    Dynarmic::A64::Jit native{config}, baseline{jit_config};
    const auto run = [&](const Batch::Spec& spec, bool prepared) {
        ProbeState initial{};
        Seed(initial, native, spec, 0x46fe90375184ULL, 2);
        Seed(initial, baseline, spec, 0x46fe90375184ULL, 2);
        native_env.ticks_left = jit_env.ticks_left = spec.count;
        const auto prior = Calls(route, spec.pc);
        REQUIRE(native.Run() == baseline.Run());
        REQUIRE(Calls(route, spec.pc) == prior + (prepared ? 1 : 0));
        CheckJits(native, baseline, native_env, jit_env);
    };
    run(Batch::blocks[0], true);
    run(Batch::blocks[2], true);
    run(Batch::blocks[4], true);
    run(Batch::blocks[5], true);
    const auto word4 = (Batch::blocks[0].pc + 12 - native_env.code_mem_start_address) / 4;
    native_env.code_mem[word4] = jit_env.code_mem[word4] = 0x54fffb20;
    native.InvalidateCacheRange(Batch::blocks[0].pc + 12, 4);
    baseline.InvalidateCacheRange(Batch::blocks[0].pc + 12, 4);
    run(Batch::blocks[0], false);
    run(Batch::blocks[2], true);
    run(Batch::blocks[5], true);
    native.ClearCache();
    baseline.ClearCache();
    run(Batch::blocks[0], false);
    native_env.code_mem[word4] = jit_env.code_mem[word4] = Batch::blocks[0].words[3];
    native.ClearCache();
    baseline.ClearCache();
    run(Batch::blocks[0], true);
    REQUIRE(Dynarmic::A64::HotTier::RuntimeOrcModuleCount() == orc_before);
}
