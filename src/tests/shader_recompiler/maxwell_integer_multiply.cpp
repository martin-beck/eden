// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <cstdint>
#include <optional>
#include <unordered_map>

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

enum class ImulForm { Reg, Cbuf, Imm, Imm32 };

u32 RunImul(ImulForm form, u32 a, u32 b, bool high, bool signed_a, bool signed_b) {
    const u64 prefix = form == ImulForm::Reg    ? 0x5c38000000000000ULL
                       : form == ImulForm::Cbuf ? 0x4c38000000000000ULL
                       : form == ImulForm::Imm  ? 0x3838000000000000ULL
                                                : 0x1f00000000000000ULL;
    u64 insn = prefix | (4ULL << 8) | 7;
    if (form == ImulForm::Imm32) {
        insn |= static_cast<u64>(b) << 20;
        insn |= static_cast<u64>(high) << 53;
        insn |= static_cast<u64>(signed_a) << 54;
        insn |= static_cast<u64>(signed_b) << 55;
    } else {
        insn |= static_cast<u64>(high) << 39;
        insn |= static_cast<u64>(signed_a) << 40;
        insn |= static_cast<u64>(signed_b) << 41;
        if (form == ImulForm::Reg) {
            insn |= 5ULL << 20;
        } else if (form == ImulForm::Cbuf) {
            insn |= (3ULL << 34) | (1ULL << 20);
        } else {
            REQUIRE(b == 0xfffffffd);
            insn |= (1ULL << 56) | (0x7fffdULL << 20);
        }
    }

    TestEnvironment env;
    Shader::ObjectPool<Shader::IR::Inst> pool;
    Shader::IR::Block block{pool};
    Shader::Maxwell::TranslatorVisitor visitor{env, block};
    switch (form) {
    case ImulForm::Reg:
        REQUIRE(Shader::Maxwell::Decode(insn) == Shader::Maxwell::Opcode::IMUL_reg);
        visitor.IMUL_reg(insn);
        break;
    case ImulForm::Cbuf:
        REQUIRE(Shader::Maxwell::Decode(insn) == Shader::Maxwell::Opcode::IMUL_cbuf);
        visitor.IMUL_cbuf(insn);
        break;
    case ImulForm::Imm:
        REQUIRE(Shader::Maxwell::Decode(insn) == Shader::Maxwell::Opcode::IMUL_imm);
        visitor.IMUL_imm(insn);
        break;
    case ImulForm::Imm32:
        REQUIRE(Shader::Maxwell::Decode(insn) == Shader::Maxwell::Opcode::IMUL32I);
        visitor.IMUL32I(insn);
        break;
    }

    std::unordered_map<const Shader::IR::Inst*, u32> values;
    const auto value = [&](Shader::IR::Value arg) -> u32 {
        return arg.IsImmediate() ? arg.U32() : values.at(arg.Inst());
    };
    u32 result = 0;
    for (const auto& inst : block.Instructions()) {
        const auto lhs = [&] { return value(inst.Arg(0)); };
        const auto rhs = [&] { return value(inst.Arg(1)); };
        switch (inst.GetOpcode()) {
        case Shader::IR::Opcode::GetRegister: {
            const u32 reg = static_cast<u32>(inst.Arg(0).Reg());
            REQUIRE((reg == 4 || (form == ImulForm::Reg && reg == 5)));
            values[&inst] = reg == 4 ? a : b;
            break;
        }
        case Shader::IR::Opcode::GetCbufU32:
            REQUIRE(lhs() == 3);
            REQUIRE(rhs() == 4);
            values[&inst] = b;
            break;
        case Shader::IR::Opcode::IAdd32:
            values[&inst] = lhs() + rhs();
            break;
        case Shader::IR::Opcode::ISub32:
            values[&inst] = lhs() - rhs();
            break;
        case Shader::IR::Opcode::IMul32:
            values[&inst] = lhs() * rhs();
            break;
        case Shader::IR::Opcode::BitwiseAnd32:
            values[&inst] = lhs() & rhs();
            break;
        case Shader::IR::Opcode::ShiftRightLogical32:
            values[&inst] = lhs() >> rhs();
            break;
        case Shader::IR::Opcode::ShiftRightArithmetic32:
            values[&inst] = static_cast<u32>(static_cast<s32>(lhs()) >> rhs());
            break;
        case Shader::IR::Opcode::SetRegister:
            REQUIRE(static_cast<u32>(inst.Arg(0).Reg()) == 7);
            result = rhs();
            break;
        default:
            FAIL("Unexpected IMUL IR opcode");
        }
    }
    return result;
}

u32 ExpectedHigh(u32 a, u32 b, bool signed_a, bool signed_b) {
    const u64 lhs = signed_a ? static_cast<u64>(static_cast<s64>(static_cast<s32>(a))) : a;
    const u64 rhs = signed_b ? static_cast<u64>(static_cast<s64>(static_cast<s32>(b))) : b;
    return static_cast<u32>((lhs * rhs) >> 32);
}
} // namespace

TEST_CASE("Maxwell IMUL low and high products", "[shader_recompiler]") {
    for (const auto form : {ImulForm::Reg, ImulForm::Cbuf, ImulForm::Imm32}) {
        for (const u32 a : {0u, 1u, 0x80000001u, 0xffffffffu}) {
            for (const u32 b : {0u, 3u, 0x80000003u, 0xffffffffu}) {
                for (const bool signed_a : {false, true}) {
                    for (const bool signed_b : {false, true}) {
                        CHECK(RunImul(form, a, b, false, signed_a, signed_b) == a * b);
                        CHECK(RunImul(form, a, b, true, signed_a, signed_b) ==
                              ExpectedHigh(a, b, signed_a, signed_b));
                    }
                }
            }
        }
    }
    for (const bool signed_a : {false, true}) {
        for (const bool signed_b : {false, true}) {
            const u32 a = 0x80000001;
            const u32 b = 0xfffffffd;
            CHECK(RunImul(ImulForm::Imm, a, b, false, signed_a, signed_b) == a * b);
            CHECK(RunImul(ImulForm::Imm, a, b, true, signed_a, signed_b) ==
                  ExpectedHigh(a, b, signed_a, signed_b));
        }
    }
}

TEST_CASE("Maxwell IMUL CC remains unsupported", "[shader_recompiler]") {
    TestEnvironment env;
    Shader::ObjectPool<Shader::IR::Inst> pool;
    Shader::IR::Block block{pool};
    Shader::Maxwell::TranslatorVisitor visitor{env, block};
    REQUIRE_THROWS_AS(visitor.IMUL_reg(0x5c38000000000000ULL | (1ULL << 47)),
                      Shader::NotImplementedException);
    REQUIRE_THROWS_AS(visitor.IMUL_cbuf(0x4c38000000000000ULL | (1ULL << 47)),
                      Shader::NotImplementedException);
    REQUIRE_THROWS_AS(visitor.IMUL_imm(0x3838000000000000ULL | (1ULL << 47)),
                      Shader::NotImplementedException);
}
