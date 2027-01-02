// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

import common.bit;

namespace Shader::Maxwell {
namespace {
IR::U32 MultiplyHigh(TranslatorVisitor& v, const IR::U32& a, const IR::U32& b, bool signed_a,
                     bool signed_b) {
    auto& ir = v.ir;
    // Form the high product with 16-bit limbs, without requiring host Int64 support.
    const IR::U32 shift{ir.Imm32(16)};
    const IR::U32 mask{ir.Imm32(0xffff)};
    const IR::U32 a_low{ir.BitwiseAnd(a, mask)};
    const IR::U32 a_high{ir.ShiftRightLogical(a, shift)};
    const IR::U32 b_low{ir.BitwiseAnd(b, mask)};
    const IR::U32 b_high{ir.ShiftRightLogical(b, shift)};
    const IR::U32 low_product{ir.IMul(a_low, b_low)};
    const IR::U32 cross_a{
        ir.IAdd(ir.IMul(a_high, b_low), ir.ShiftRightLogical(low_product, shift))};
    const IR::U32 cross_b{ir.IAdd(ir.IMul(a_low, b_high), ir.BitwiseAnd(cross_a, mask))};
    IR::U32 result{ir.IAdd(ir.IMul(a_high, b_high), ir.ShiftRightLogical(cross_a, shift))};
    result = ir.IAdd(result, ir.ShiftRightLogical(cross_b, shift));

    if (signed_a) {
        const IR::U32 sign{ir.ShiftRightArithmetic(a, ir.Imm32(31))};
        result = ir.ISub(result, ir.BitwiseAnd(sign, b));
    }
    if (signed_b) {
        const IR::U32 sign{ir.ShiftRightArithmetic(b, ir.Imm32(31))};
        result = ir.ISub(result, ir.BitwiseAnd(sign, a));
    }
    return result;
}

void IMUL(TranslatorVisitor& v, u64 insn, const IR::U32& b) {
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> src_reg;
        BitField<39, 1, u64> high;
        BitField<40, 1, u64> is_a_signed;
        BitField<41, 1, u64> is_b_signed;
        BitField<47, 1, u64> cc;
    } const imul{insn};

    if (imul.cc) {
        throw NotImplementedException("IMUL CC");
    }
    const IR::U32 a{v.X(imul.src_reg)};
    v.X(imul.dest_reg, imul.high ? MultiplyHigh(v, a, b, imul.is_a_signed, imul.is_b_signed)
                                : v.ir.IMul(a, b));
}

void IMAD(TranslatorVisitor& v, u64 insn, const IR::U32& b, const IR::U32& c) {
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> src_reg;
        BitField<47, 1, u64> cc;
        BitField<49, 1, u64> x;
        BitField<50, 1, u64> saturate;
        BitField<51, 2, u64> negate_mode;
        BitField<54, 1, u64> high;
    } const imad{insn};

    if (imad.cc || imad.x || imad.saturate || imad.high || imad.negate_mode == 3) {
        throw NotImplementedException("IMAD modifiers CC={} X={} SAT={} HI={} mode={}", imad.cc,
                                      imad.x, imad.saturate, imad.high, imad.negate_mode);
    }
    auto& ir = v.ir;
    IR::U32 product{ir.IMul(v.X(imad.src_reg), b)};
    if (imad.negate_mode == 2) {
        product = ir.ISub(ir.Imm32(0), product);
    }
    IR::U32 addend{c};
    if (imad.negate_mode == 1) {
        addend = ir.ISub(ir.Imm32(0), c);
    }
    v.X(imad.dest_reg, ir.IAdd(product, addend));
}
} // Anonymous namespace

void TranslatorVisitor::IMUL_reg(u64 insn) {
    IMUL(*this, insn, GetReg20(insn));
}

void TranslatorVisitor::IMUL_cbuf(u64 insn) {
    IMUL(*this, insn, GetCbuf(insn));
}

void TranslatorVisitor::IMUL_imm(u64 insn) {
    IMUL(*this, insn, GetImm20(insn));
}

void TranslatorVisitor::IMUL32I(u64 insn) {
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> src_reg;
        BitField<52, 1, u64> cc;
        BitField<53, 1, u64> high;
        BitField<54, 1, u64> is_a_signed;
        BitField<55, 1, u64> is_b_signed;
    } const imul{insn};

    if (imul.cc) {
        throw NotImplementedException("IMUL32I CC");
    }

    const IR::U32 a{X(imul.src_reg)};
    const IR::U32 b{GetImm32(insn)};
    if (!imul.high) {
        X(imul.dest_reg, ir.IMul(a, b));
        return;
    }

    X(imul.dest_reg, MultiplyHigh(*this, a, b, imul.is_a_signed, imul.is_b_signed));
}

void TranslatorVisitor::IMAD_reg(u64 insn) {
    IMAD(*this, insn, GetReg20(insn), GetReg39(insn));
}

void TranslatorVisitor::IMAD_rc(u64 insn) {
    IMAD(*this, insn, GetReg39(insn), GetCbuf(insn));
}

void TranslatorVisitor::IMAD_cr(u64 insn) {
    IMAD(*this, insn, GetCbuf(insn), GetReg39(insn));
}

void TranslatorVisitor::IMAD_imm(u64 insn) {
    IMAD(*this, insn, GetImm20(insn), GetReg39(insn));
}

void TranslatorVisitor::IMAD32I(u64 insn) {
    union {
        u64 raw;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> src_reg;
        BitField<52, 1, u64> cc;
        BitField<53, 1, u64> high;
        BitField<55, 2, u64> negate_mode;
    } const imad{insn};

    if (imad.cc || imad.high || imad.negate_mode == 3) {
        throw NotImplementedException("IMAD32I modifiers CC={} HI={} mode={}", imad.cc,
                                      imad.high, imad.negate_mode);
    }
    const IR::U32 addend{X(imad.dest_reg)};
    IR::U32 product{ir.IMul(X(imad.src_reg), GetImm32(insn))};
    if (imad.negate_mode == 2) {
        product = ir.ISub(ir.Imm32(0), product);
    }
    IR::U32 adjusted_addend{addend};
    if (imad.negate_mode == 1) {
        adjusted_addend = ir.ISub(ir.Imm32(0), addend);
    }
    X(imad.dest_reg, ir.IAdd(product, adjusted_addend));
}

} // namespace Shader::Maxwell
