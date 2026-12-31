// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/object_pool.h"

namespace {

class ReturnEnvironment final : public Shader::Environment {
public:
    explicit ReturnEnvironment(std::unordered_map<u32, u64> instructions)
        : instructions{std::move(instructions)} {}

    u64 ReadInstruction(u32 address) override {
        const auto it{instructions.find(address)};
        if (it == instructions.end()) {
            throw std::out_of_range("Unexpected shader address");
        }
        return it->second;
    }

    u32 ReadCbufValue(u32, u32) override { return 0; }
    Shader::TextureType ReadTextureType(u32) override { return {}; }
    Shader::TexturePixelFormat ReadTexturePixelFormat(u32) override { return {}; }
    bool IsTexturePixelFormatInteger(u32) override { return false; }
    u32 ReadViewportTransformState() override { return 0; }
    u32 TextureBoundBuffer() const override { return 0; }
    u32 LocalMemorySize() const override { return 0; }
    u32 SharedMemorySize() const override { return 0; }
    std::array<u32, 3> WorkgroupSize() const override { return {}; }
    bool HasHLEMacroState() const override { return false; }
    std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32, u32) override {
        return std::nullopt;
    }
    void Dump(u64, u64) override {}

private:
    std::unordered_map<u32, u64> instructions;
};

} // namespace

TEST_CASE("Maxwell PRET returns to its target", "[shader_recompiler]") {
    const bool conditional = GENERATE(false, true);
    ReturnEnvironment env{{
        {0x08, conditional ? 0xe270000001800000ULL : 0xe270000001870000ULL},
        {0x10, conditional ? 0xe32000000000000fULL : 0xe32000000007000fULL},
        {0x18, 0xe30000000007000fULL},
        {0x28, 0xe30000000007000fULL},
    }};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> pool{8};
    Shader::Maxwell::Flow::CFG cfg{env, pool, Shader::Maxwell::Location{8}};

    const auto& blocks = cfg.Functions().front().blocks;
    const auto& entry = *blocks.begin();
    REQUIRE(entry.begin.Offset() == 0x08);
    REQUIRE(entry.end.Offset() == 0x10);
    REQUIRE(entry.end_class == Shader::Maxwell::Flow::EndClass::Branch);
    REQUIRE(entry.branch_true->begin.Offset() == 0x28);
    REQUIRE_FALSE(entry.branch_true->stack.Peek(Shader::Maxwell::Flow::Token::PRET));
    if (conditional) {
        REQUIRE(entry.branch_false->begin.Offset() == 0x18);
    } else {
        REQUIRE(entry.branch_false == nullptr);
    }
}

TEST_CASE("Maxwell PRET rejects conflicting return stacks", "[shader_recompiler]") {
    ReturnEnvironment env{{
        {0x08, 0xe270000004800000ULL},
        {0x10, 0xe24000000200000fULL},
        {0x18, 0xe270000004800000ULL},
        {0x28, 0xe24000000087000fULL},
        {0x38, 0xe32000000007000fULL},
        {0x58, 0xe30000000007000fULL},
    }};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> pool{8};
    REQUIRE_THROWS_AS(
        ([&] { Shader::Maxwell::Flow::CFG cfg{env, pool, Shader::Maxwell::Location{8}}; }()),
        Shader::NotImplementedException);
}

TEST_CASE("Maxwell PRET paths may converge at an unconditional EXIT", "[shader_recompiler]") {
    ReturnEnvironment env{{
        {0x08, 0xe270000001870000ULL},
        {0x10, 0xe32000000000000fULL},
        {0x18, 0x50b0000000070f00ULL},
        {0x28, 0xe30000000007000fULL},
    }};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> pool{8};
    Shader::Maxwell::Flow::CFG cfg{env, pool, Shader::Maxwell::Location{8}};
    const auto& entry = *cfg.Functions().front().blocks.begin();
    REQUIRE(entry.branch_true->begin.Offset() == 0x28);
    REQUIRE(entry.branch_false->begin.Offset() == 0x18);
}

TEST_CASE("Maxwell PRET paths cannot merge at a conditional EXIT", "[shader_recompiler]") {
    ReturnEnvironment env{{
        {0x08, 0xe270000001870000ULL},
        {0x10, 0xe32000000000000fULL},
        {0x18, 0x50b0000000070f00ULL},
        {0x28, 0xe30000000000000fULL},
        {0x30, 0xe30000000007000fULL},
    }};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> pool{8};
    REQUIRE_THROWS_AS(
        ([&] { Shader::Maxwell::Flow::CFG cfg{env, pool, Shader::Maxwell::Location{8}}; }()),
        Shader::NotImplementedException);
}

TEST_CASE("Maxwell PRET paths cannot merge with a PEXIT token", "[shader_recompiler]") {
    ReturnEnvironment env{{
        {0x08, 0xe270000002800000ULL},
        {0x10, 0xe230000004000000ULL},
        {0x18, 0xe32000000000000fULL},
        {0x28, 0x50b0000000070f00ULL},
        {0x30, 0x50b0000000070f00ULL},
        {0x38, 0xe30000000007000fULL},
        {0x58, 0xe30000000007000fULL},
    }};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> pool{8};
    REQUIRE_THROWS_AS(
        ([&] { Shader::Maxwell::Flow::CFG cfg{env, pool, Shader::Maxwell::Location{8}}; }()),
        Shader::NotImplementedException);
}

TEST_CASE("Maxwell PRET rejects a fallthrough with another return target",
          "[shader_recompiler]") {
    ReturnEnvironment env{{
        {0x08, 0xe270000004800000ULL},
        {0x10, 0xe24000000100000fULL},
        {0x18, 0xe270000004800000ULL},
        {0x28, 0xe32000000007000fULL},
        {0x58, 0xe30000000007000fULL},
    }};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> pool{8};
    REQUIRE_THROWS_AS(
        ([&] { Shader::Maxwell::Flow::CFG cfg{env, pool, Shader::Maxwell::Location{8}}; }()),
        Shader::NotImplementedException);
}

TEST_CASE("Maxwell PRET rejects a jump into a return block", "[shader_recompiler]") {
    const bool jump_inside = GENERATE(false, true);
    ReturnEnvironment env{{
        {0x08, 0xe24000000080000fULL},
        {0x10, jump_inside ? 0xe24000000187000fULL : 0xe24000000207000fULL},
        {0x18, 0xe270000003800000ULL},
        {0x28, 0x50b0000000070f00ULL},
        {0x30, 0x50b0000000070f00ULL},
        {0x38, 0xe32000000007000fULL},
        {0x58, 0xe30000000007000fULL},
    }};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> pool{8};
    REQUIRE_THROWS_AS(
        ([&] { Shader::Maxwell::Flow::CFG cfg{env, pool, Shader::Maxwell::Location{8}}; }()),
        Shader::NotImplementedException);
}
