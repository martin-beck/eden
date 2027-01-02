// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <optional>

#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/maxwell/decode.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"
#include "shader_recompiler/object_pool.h"

namespace {
class TestEnvironment final : public Shader::Environment {
public:
    u64 ReadInstruction(u32) override { return 0; }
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
};

void CheckBarrier(u64 instruction) {
    TestEnvironment env;
    Shader::ObjectPool<Shader::IR::Inst> pool;
    Shader::IR::Block block{pool};
    Shader::Maxwell::TranslatorVisitor visitor{env, block};
    REQUIRE(Shader::Maxwell::Decode(instruction) == Shader::Maxwell::Opcode::BAR);
    visitor.BAR(instruction);
    REQUIRE(block.Instructions().size() == 1);
    CHECK(block.Instructions().front().GetOpcode() == Shader::IR::Opcode::Barrier);
}

void CheckUnsupported(u64 instruction) {
    TestEnvironment env;
    Shader::ObjectPool<Shader::IR::Inst> pool;
    Shader::IR::Block block{pool};
    Shader::Maxwell::TranslatorVisitor visitor{env, block};
    REQUIRE_THROWS_AS(visitor.BAR(instruction), Shader::NotImplementedException);
}
} // namespace

TEST_CASE("Maxwell BAR.SYNC with RZ index and count", "[shader_recompiler]") {
    // Amberlith 1.32.0 NRO (SHA-256 223000EC2FA8), shared_swap.comp DKSH at 0x37D5A0.
    constexpr u64 instruction = 0xF0A803800FF7FF00ULL;
    CheckBarrier(instruction);
    constexpr u64 index_mask = 0xffULL << 8;
    constexpr u64 count_mask = 0xfffULL << 20;
    CheckBarrier((instruction & ~(index_mask | count_mask)) | (1ULL << 43) | (1ULL << 44));

    CheckUnsupported(instruction & ~index_mask);
    CheckUnsupported(instruction & ~count_mask);
    CheckUnsupported(((instruction & ~(index_mask | count_mask)) | (1ULL << 43) |
                      (1ULL << 44) | (1ULL << 8)));
    CheckUnsupported(((instruction & ~(index_mask | count_mask)) | (1ULL << 43) |
                      (1ULL << 44) | (1ULL << 20)));
    CheckUnsupported(instruction & ~(7ULL << 39));
    CheckUnsupported(instruction | (1ULL << 42));
}
