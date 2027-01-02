// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/loader/nro_hot_tier.h"

#ifdef DYNARMIC_LLVM_AOT_NRO_EXPERIMENT
#include "core/amberlith_cpu_identity.h"
#include "dynarmic/backend/x64/llvm_hot_tier_runtime.h"

namespace {
struct CodeCallbacks final : Dynarmic::A64::UserCallbacks {
    std::unordered_map<std::uint64_t, std::uint32_t> code;

    std::optional<std::uint32_t> MemoryReadCode(Dynarmic::A64::VAddr addr) override {
        const auto it = code.find(addr);
        return it == code.end() ? std::nullopt : std::optional{it->second};
    }
    std::uint64_t MemoryRead(Dynarmic::A64::VAddr, std::size_t) override { return 0; }
    Dynarmic::A64::Vector MemoryRead128(Dynarmic::A64::VAddr) override { return {}; }
    void MemoryWrite(Dynarmic::A64::VAddr, std::uint64_t, std::size_t) override {}
    void MemoryWrite128(Dynarmic::A64::VAddr, Dynarmic::A64::Vector) override {}
    void CallSVC(std::uint32_t) override {}
    void ExceptionRaised(Dynarmic::A64::VAddr, Dynarmic::A64::Exception) override {}
    void AddTicks(std::uint64_t) override {}
    std::uint64_t GetTicksRemaining() override { return 1; }
    std::uint64_t GetCNTPCT() override { return 0; }
};

struct BatchOptIn final {
    std::optional<std::string> previous;
    explicit BatchOptIn(const char* value) {
        if (const char* prior = std::getenv("EDEN_A64_AOT_BATCH7")) previous = prior;
        REQUIRE(_putenv_s("EDEN_A64_AOT_BATCH7", value) == 0);
    }
    ~BatchOptIn() {
        _putenv_s("EDEN_A64_AOT_BATCH7", previous ? previous->c_str() : "");
    }
    void Set(const char* value) { REQUIRE(_putenv_s("EDEN_A64_AOT_BATCH7", value) == 0); }
};
} // namespace
#endif

TEST_CASE("NRO AOT mode selection fails closed", "[core][nro-aot]") {
    using Loader::NroHotTierMode;
    using Loader::SelectNroHotTierMode;
    REQUIRE(SelectNroHotTierMode(nullptr, nullptr, nullptr) == NroHotTierMode::None);
    REQUIRE(SelectNroHotTierMode(nullptr, nullptr, "manifest") == NroHotTierMode::Manifest);
    REQUIRE(SelectNroHotTierMode(nullptr, nullptr, "") == NroHotTierMode::None);
    REQUIRE(SelectNroHotTierMode("1", nullptr, "manifest") == NroHotTierMode::Rank124);
    REQUIRE(SelectNroHotTierMode(nullptr, "1", nullptr) == NroHotTierMode::Batch7);
    REQUIRE(SelectNroHotTierMode(nullptr, "1", "") == NroHotTierMode::Batch7);
    REQUIRE(SelectNroHotTierMode(nullptr, "1", "manifest") == NroHotTierMode::None);
    for (const char* invalid : {"", "0", "1 ", "01", "true"}) {
        REQUIRE(SelectNroHotTierMode(invalid, nullptr, "manifest") == NroHotTierMode::None);
        REQUIRE(SelectNroHotTierMode(nullptr, invalid, "manifest") == NroHotTierMode::None);
    }
    REQUIRE(SelectNroHotTierMode("1", "1", "manifest") == NroHotTierMode::None);
    REQUIRE(SelectNroHotTierMode("0", "1", "manifest") == NroHotTierMode::None);
    REQUIRE(SelectNroHotTierMode("1", "0", "manifest") == NroHotTierMode::None);
}

TEST_CASE("Pinned NRO layout requires exact base and text", "[core][nro-aot]") {
    REQUIRE(Loader::IsPinnedAmberlithNroLayout(0x80171000, 0, 2150400));
    REQUIRE_FALSE(Loader::IsPinnedAmberlithNroLayout(0x80172000, 0, 2150400));
    REQUIRE_FALSE(Loader::IsPinnedAmberlithNroLayout(0x80171000, 4096, 2150400));
    REQUIRE_FALSE(Loader::IsPinnedAmberlithNroLayout(0x80171000, 0, 2150404));
}

#ifdef DYNARMIC_LLVM_AOT_NRO_EXPERIMENT
TEST_CASE("NRO image hash is computed from original bytes", "[core][nro-aot]") {
    const std::array<std::uint8_t, 3> abc{'a', 'b', 'c'};
    const std::array<std::uint8_t, 32> digest{
        0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea,
        0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
        0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c,
        0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
    };
    REQUIRE(Loader::MatchesNroImageSha256(abc, digest));
    auto changed = abc;
    changed[2] ^= 1;
    REQUIRE_FALSE(Loader::MatchesNroImageSha256(changed, digest));
    auto wrong_digest = digest;
    wrong_digest[31] ^= 1;
    REQUIRE_FALSE(Loader::MatchesNroImageSha256(abc, wrong_digest));
}

TEST_CASE("Pinned NRO batch candidates have seven exact spans", "[core][nro-aot]") {
    using Dynarmic::A64::HotTier::PinnedAmberlithBatch7Candidates;
    REQUIRE_FALSE(PinnedAmberlithBatch7Candidates(0x80172000, 2150400));
    REQUIRE_FALSE(PinnedAmberlithBatch7Candidates(0x80171000, 2150396));
    const auto candidates = PinnedAmberlithBatch7Candidates(0x80171000, 2150400);
    REQUIRE(candidates);
    REQUIRE(candidates->size() == 7);
    const std::array<std::uint64_t, 7> pcs{0x801f3148, 0x801f1a88, 0x801f93c0,
                                          0x801f0f88, 0x801f7550, 0x801f7558, 0x801f7560};
    const std::array<std::size_t, 7> sizes{16, 12, 8, 8, 8, 8, 8};
    for (std::size_t i = 0; i < candidates->size(); ++i) {
        REQUIRE((*candidates)[i].ImageOffset() == pcs[i] - 0x80171000);
        REQUIRE((*candidates)[i].ByteSize() == sizes[i]);
    }

    CodeCallbacks callbacks;
    const std::array<std::array<std::uint32_t, 4>, 7> words{{
        {0x91001021, 0x91004000, 0xeb01005f, 0x54fffb21},
        {0x910043de, 0xeb1e027f, 0x54ffff21, 0},
        {0x7100103f, 0x54000508, 0, 0},
        {0xf1000d5f, 0x540000a0, 0, 0},
        {0xeb1902bf, 0x5400006b, 0, 0},
        {0x91000739, 0x17ffffe9, 0, 0},
        {0xeb1a027f, 0x540002cc, 0, 0},
    }};
    for (std::size_t i = 0; i < pcs.size(); ++i) {
        for (std::size_t j = 0; j < sizes[i] / 4; ++j) {
            callbacks.code.emplace(pcs[i] + j * 4, words[i][j]);
        }
        const auto location = (*candidates)[i].Validate(callbacks, 0x80171000);
        REQUIRE(location);
        REQUIRE(location->UniqueHash() == pcs[i]);
    }
    callbacks.code[pcs[0] + 12] ^= 1;
    REQUIRE_FALSE((*candidates)[0].Validate(callbacks, 0x80171000));
}

TEST_CASE("Batch loader rejects invalid configuration without pilot fixtures", "[core][nro-aot]") {
    const auto candidates = Dynarmic::A64::HotTier::PinnedAmberlithBatch7Candidates(0x80171000, 2150400);
    REQUIRE(candidates);
    CodeCallbacks callbacks;
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &callbacks;
    config.enable_cycle_counting = true;
    config.wall_clock_cntpct = false;
    const std::filesystem::path absent_dll{L"C:\\missing-batch-seven\\artifact.dll"};
    BatchOptIn opt_in{"invalid"};
    const auto rejected = [&](std::uint64_t base, const std::array<std::uint8_t, 32>& image) {
        const auto result = Dynarmic::A64::HotTier::LoadPinnedAmberlithBatch7(
            *candidates, base, config, absent_dll, image);
        REQUIRE(result.rejected == 7);
        REQUIRE(result.blocks);
        REQUIRE(result.blocks->blocks.empty());
    };
    rejected(0x80171000, Core::PinnedAmberlithNroSha256);
    opt_in.Set("1");
    auto wrong_image = Core::PinnedAmberlithNroSha256;
    wrong_image[0] ^= 1;
    rejected(0x80171000, wrong_image);
    rejected(0x80172000, Core::PinnedAmberlithNroSha256);
    rejected(0x80171000, Core::PinnedAmberlithNroSha256);
}

TEST_CASE("Pinned batch candidates match the original Amberlith NRO", "[core][nro-aot][.amberlith]") {
    const char* image_path = std::getenv("EDEN_AMBERLITH_NRO");
    const char* dll_path = std::getenv("EDEN_AMBERLITH_BATCH_DLL");
    if (!image_path || !*image_path || !dll_path || !*dll_path) {
        SKIP("Set EDEN_AMBERLITH_NRO and EDEN_AMBERLITH_BATCH_DLL to local pinned inputs");
    }
    std::ifstream input{std::filesystem::u8path(image_path), std::ios::binary};
    const std::vector<std::uint8_t> image{std::istreambuf_iterator<char>{input}, {}};
    REQUIRE(image.size() >= 2150400);
    REQUIRE(image.size() < 16 * 1024 * 1024);
    REQUIRE(Loader::MatchesNroImageSha256(image, Core::PinnedAmberlithNroSha256));

    constexpr std::uint64_t base = 0x80171000;
    const auto candidates = Dynarmic::A64::HotTier::PinnedAmberlithBatch7Candidates(base, 2150400);
    REQUIRE(candidates);
    REQUIRE(candidates->size() == 7);
    CodeCallbacks callbacks;
    for (const auto& candidate : *candidates) {
        for (std::size_t offset = 0; offset < candidate.ByteSize(); offset += sizeof(std::uint32_t)) {
            const auto image_offset = candidate.ImageOffset() + offset;
            REQUIRE(image_offset + sizeof(std::uint32_t) <= image.size());
            std::uint32_t word{};
            std::memcpy(&word, image.data() + image_offset, sizeof(word));
            callbacks.code.emplace(base + image_offset, word);
        }
        REQUIRE(candidate.Validate(callbacks, base));
    }
    BatchOptIn opt_in{"1"};
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &callbacks;
    const auto prepared = Dynarmic::A64::HotTier::LoadPinnedAmberlithBatch7(
        *candidates, base, config, std::filesystem::u8path(dll_path), Core::PinnedAmberlithNroSha256);
    REQUIRE(prepared.rejected == 0);
    REQUIRE(prepared.blocks);
    REQUIRE(prepared.blocks->blocks.size() == candidates->size());
}
#endif
