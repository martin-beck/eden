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
enum class ImadForm { Reg, Rc, Cr, Imm, Imm32 };

u32 RunImad(ImadForm form, u32 a, u32 b, u32 c, u64 negate_mode,
            std::optional<u64> captured_instruction = std::nullopt) {
    const u64 prefix = form == ImadForm::Reg    ? 0x5a00000000000000ULL
                       : form == ImadForm::Rc  ? 0x5200000000000000ULL
                       : form == ImadForm::Cr  ? 0x4a00000000000000ULL
                       : form == ImadForm::Imm ? 0x3400000000000000ULL
                                                : 0x8000000000000000ULL;
    u64 insn = prefix | (4ULL << 8) | 7;
    if (form == ImadForm::Imm32) {
        insn |= static_cast<u64>(b) << 20;
        insn |= negate_mode << 55;
    } else {
        insn |= negate_mode << 51;
        insn |= 6ULL << 39;
        if (form == ImadForm::Reg) {
            insn |= 5ULL << 20;
        } else if (form == ImadForm::Rc || form == ImadForm::Cr) {
            insn |= (3ULL << 34) | (1ULL << 20);
        } else {
            REQUIRE(b == 0xfffffffd);
            insn |= (1ULL << 56) | (0x7fffdULL << 20);
        }
    }
    if (captured_instruction) {
        REQUIRE(form == ImadForm::Reg);
        insn = *captured_instruction;
    }

    TestEnvironment env;
    Shader::ObjectPool<Shader::IR::Inst> pool;
    Shader::IR::Block block{pool};
    Shader::Maxwell::TranslatorVisitor visitor{env, block};
    switch (form) {
    case ImadForm::Reg:
        REQUIRE(Shader::Maxwell::Decode(insn) == Shader::Maxwell::Opcode::IMAD_reg);
        visitor.IMAD_reg(insn);
        break;
    case ImadForm::Rc:
        REQUIRE(Shader::Maxwell::Decode(insn) == Shader::Maxwell::Opcode::IMAD_rc);
        visitor.IMAD_rc(insn);
        break;
    case ImadForm::Cr:
        REQUIRE(Shader::Maxwell::Decode(insn) == Shader::Maxwell::Opcode::IMAD_cr);
        visitor.IMAD_cr(insn);
        break;
    case ImadForm::Imm:
        REQUIRE(Shader::Maxwell::Decode(insn) == Shader::Maxwell::Opcode::IMAD_imm);
        visitor.IMAD_imm(insn);
        break;
    case ImadForm::Imm32:
        REQUIRE(Shader::Maxwell::Decode(insn) == Shader::Maxwell::Opcode::IMAD32I);
        visitor.IMAD32I(insn);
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
            if (captured_instruction) {
                REQUIRE((reg == 0 || reg == 1 || reg == 3));
                values[&inst] = reg == 0 ? a : reg == 3 ? b : c;
            } else {
                REQUIRE((reg == 4 || reg == 5 || reg == 6 || reg == 7));
                values[&inst] = reg == 4 ? a : reg == 7 ? c :
                                reg == 5 || form == ImadForm::Rc ? b : c;
            }
            break;
        }
        case Shader::IR::Opcode::GetCbufU32:
            REQUIRE(lhs() == 3);
            REQUIRE(rhs() == 4);
            values[&inst] = form == ImadForm::Cr ? b : c;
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
        case Shader::IR::Opcode::SetRegister:
            REQUIRE(static_cast<u32>(inst.Arg(0).Reg()) == (captured_instruction ? 0u : 7u));
            result = rhs();
            break;
        default:
            FAIL("Unexpected IMAD IR opcode");
        }
    }
    return result;
}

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

TEST_CASE("Maxwell IMAD low product and negate modes", "[shader_recompiler]") {
    for (const auto form : {ImadForm::Reg, ImadForm::Rc, ImadForm::Cr, ImadForm::Imm,
                            ImadForm::Imm32}) {
        for (const u32 a : {0u, 3u, 0x80000001u, 0xffffffffu}) {
            for (const u32 c : {0u, 7u, 0x80000003u, 0xffffffffu}) {
                const u32 b = 0xfffffffd;
                CHECK(RunImad(form, a, b, c, 0) == a * b + c);
                CHECK(RunImad(form, a, b, c, 1) == a * b - c);
                CHECK(RunImad(form, a, b, c, 2) == c - a * b);
            }
        }
    }
    for (const u32 b : {0u, 1u, 0x12345678u, 0x80000000u, 0xffffffffu}) {
        for (const u32 a : {0u, 17u, 0x80000001u}) {
            const u32 c = 0x76543210u;
            CHECK(RunImad(ImadForm::Imm32, a, b, c, 0) == a * b + c);
            CHECK(RunImad(ImadForm::Imm32, a, b, c, 1) == a * b - c);
            CHECK(RunImad(ImadForm::Imm32, a, b, c, 2) == c - a * b);
        }
    }
}

TEST_CASE("Maxwell IMAD from Amberlith intrem shader", "[shader_recompiler]") {
    // Amberlith 1.32.0 NRO (SHA-256 223000EC2FA8), intrem.frag DKSH, file offset 0x3743D0.
    constexpr u64 instruction = 0x5A21008000300000ULL;
    for (const u32 a : {0u, 5u, 0x80000001u, 0xffffffffu}) {
        const u32 b = 0xfffffffd;
        const u32 c = 0x76543210u;
        CHECK(RunImad(ImadForm::Reg, a, b, c, 0, instruction) == a * b + c);
    }
}

TEST_CASE("Maxwell IMAD unsupported modifiers remain explicit", "[shader_recompiler]") {
    TestEnvironment env;
    Shader::ObjectPool<Shader::IR::Inst> pool;
    Shader::IR::Block block{pool};
    Shader::Maxwell::TranslatorVisitor visitor{env, block};
    constexpr u64 reg = 0x5a00000000000000ULL;
    REQUIRE_THROWS_AS(visitor.IMAD_reg(reg | (1ULL << 47)), Shader::NotImplementedException);
    REQUIRE_THROWS_AS(visitor.IMAD_reg(reg | (1ULL << 49)), Shader::NotImplementedException);
    REQUIRE_THROWS_AS(visitor.IMAD_reg(reg | (1ULL << 50)), Shader::NotImplementedException);
    REQUIRE_THROWS_AS(visitor.IMAD_reg(reg | (3ULL << 51)), Shader::NotImplementedException);
    REQUIRE_THROWS_AS(visitor.IMAD_reg(reg | (1ULL << 54)), Shader::NotImplementedException);
    constexpr u64 imm32 = 0x8000000000000000ULL;
    REQUIRE_THROWS_AS(visitor.IMAD32I(imm32 | (1ULL << 52)), Shader::NotImplementedException);
    REQUIRE_THROWS_AS(visitor.IMAD32I(imm32 | (1ULL << 53)), Shader::NotImplementedException);
    REQUIRE_THROWS_AS(visitor.IMAD32I(imm32 | (3ULL << 55)), Shader::NotImplementedException);
}
