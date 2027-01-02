// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#ifdef DYNARMIC_LLVM_AOT_PILOT_TEST
#include <atomic>
#endif
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

#include <llvm-c/Analysis.h>
#include <llvm-c/Core.h>
#include <llvm-c/LLJIT.h>
#include <llvm-c/Target.h>
#include <llvm-c/Transforms/PassBuilder.h>

#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/translate/a64_translate.h"
#include "dynarmic/backend/x64/host_feature.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/common/fp/fpsr.h"
#include "dynarmic/common/fp/info.h"
#include "dynarmic/common/fp/util.h"
#include "dynarmic/common/fp/op/FPMulAdd.h"
#include "dynarmic/common/fp/op/FPConvert.h"
#include "dynarmic/common/fp/op/FPToFixed.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/ir/acc_type.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/cond.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opt_passes.h"
#include "dynarmic/ir/opcodes.h"

namespace {
using namespace Dynarmic;

struct ProbeState {
    std::array<std::uint64_t, 31> reg{};
    std::uint64_t pc{};
    std::uint64_t ticks{};
    std::uint64_t nzcv{};
    void* memory_context{};
    std::uint64_t (*read_memory)(void*, std::uint64_t, std::uint64_t){};
    std::uint64_t sp{};
    void (*write_memory)(void*, std::uint64_t, std::uint64_t, std::uint64_t){};
    std::array<std::array<std::uint64_t, 2>, 32> vector{};
    std::uint64_t fpsr{};
    std::uint64_t fpcr{};
    void (*read_memory128)(void*, std::uint64_t, std::uint64_t*){};
    void (*write_memory128)(void*, std::uint64_t, std::uint64_t, std::uint64_t){};
    std::uint64_t tpidrro{};
    std::uint64_t consumed_cycles{};
    std::uint8_t* mapped_base{};
    std::uint64_t mapped_start{};
    std::uint64_t mapped_size{};
    std::uint64_t memory_aborted{};
    std::uint64_t pending_svc{};
    std::uint64_t (*get_cntpct)(void*){};
};
static_assert(offsetof(ProbeState, pc) == 31 * sizeof(std::uint64_t));
static_assert(offsetof(ProbeState, ticks) == 32 * sizeof(std::uint64_t));
static_assert(offsetof(ProbeState, nzcv) == 33 * sizeof(std::uint64_t));
static_assert(offsetof(ProbeState, memory_context) == 34 * sizeof(std::uint64_t));
static_assert(offsetof(ProbeState, read_memory) == 35 * sizeof(std::uint64_t));
static_assert(offsetof(ProbeState, sp) == 36 * sizeof(std::uint64_t));
static_assert(offsetof(ProbeState, write_memory) == 37 * sizeof(std::uint64_t));
static_assert(offsetof(ProbeState, vector) == 38 * sizeof(std::uint64_t));
static_assert(offsetof(ProbeState, fpsr) == 102 * sizeof(std::uint64_t));
static_assert(offsetof(ProbeState, fpcr) == 103 * sizeof(std::uint64_t));
static_assert(offsetof(ProbeState, read_memory128) == 104 * sizeof(std::uint64_t));
static_assert(offsetof(ProbeState, write_memory128) == 105 * sizeof(std::uint64_t));
static_assert(offsetof(ProbeState, tpidrro) == 106 * sizeof(std::uint64_t));
static_assert(offsetof(ProbeState, consumed_cycles) == 107 * sizeof(std::uint64_t));
static_assert(offsetof(ProbeState, mapped_base) == 108 * sizeof(std::uint64_t));
static_assert(offsetof(ProbeState, mapped_start) == 109 * sizeof(std::uint64_t));
static_assert(offsetof(ProbeState, mapped_size) == 110 * sizeof(std::uint64_t));
static_assert(offsetof(ProbeState, memory_aborted) == 111 * sizeof(std::uint64_t));
static_assert(offsetof(ProbeState, pending_svc) == 112 * sizeof(std::uint64_t));
static_assert(offsetof(ProbeState, get_cntpct) == 113 * sizeof(std::uint64_t));


struct ScopedProbeHostMxcsr {
    std::uint32_t guest_mxcsr = _mm_getcsr();
    ScopedProbeHostMxcsr() { _mm_setcsr(0x1f80); }
    ~ScopedProbeHostMxcsr() { _mm_setcsr(guest_mxcsr); }
};


std::uint64_t ProbeFmaFallback(std::uint64_t addend, std::uint64_t lhs, std::uint64_t rhs,
                               ProbeState* state, bool subtract) {
    FP::FPSR fpsr{static_cast<std::uint32_t>(state->fpsr)};
    const FP::FPCR fpcr{static_cast<std::uint32_t>(state->fpcr)};
    const auto result = subtract ? FP::FPMulSub<std::uint64_t>(addend, lhs, rhs, fpcr, fpsr) :
                                   FP::FPMulAdd<std::uint64_t>(addend, lhs, rhs, fpcr, fpsr);
    state->fpsr = fpsr.Value();
    return result;
}

thread_local std::uint64_t scalar_fma32_corrections{};

std::uint32_t ProbeFmaCorrection32(std::uint32_t addend, std::uint32_t lhs, std::uint32_t rhs,
                                   std::uint32_t native_result, ProbeState* state, bool subtract) {
    ++scalar_fma32_corrections;
    constexpr std::uint32_t magnitude = 0x7fffffff;
    constexpr std::uint32_t exponent = 0x7f800000;
    constexpr std::uint32_t fraction = 0x007fffff;
    constexpr std::uint32_t quiet = 0x00400000;
    constexpr std::uint32_t sign = 0x80000000;
    auto is_nan = [&](std::uint32_t bits) { return (bits & exponent) == exponent && (bits & fraction) != 0; };
    auto is_snan = [&](std::uint32_t bits) { return is_nan(bits) && (bits & quiet) == 0; };
    const FP::FPCR fpcr{static_cast<std::uint32_t>(state->fpcr)};
    if (fpcr.FZ() && (native_result & magnitude) == 0x00800000) {
        ScopedProbeHostMxcsr host_fp;
        FP::FPSR fpsr{static_cast<std::uint32_t>(state->fpsr)};
        const auto result = subtract ? FP::FPMulSub<std::uint32_t>(addend, lhs, rhs, fpcr, fpsr) :
                                       FP::FPMulAdd<std::uint32_t>(addend, lhs, rhs, fpcr, fpsr);
        state->fpsr = fpsr.Value();
        return result;
    }
    if (!is_nan(native_result)) return native_result;
    if (fpcr.DN()) return 0x7fc00000;
    if (is_snan(addend)) return addend | quiet;
    if (is_snan(lhs)) return (lhs | quiet) ^ (subtract ? sign : 0);
    if (is_snan(rhs)) return rhs | quiet;
    if (is_nan(addend)) {
        if (((lhs & magnitude) == exponent && (rhs & magnitude) == 0) ||
            ((rhs & magnitude) == exponent && (lhs & magnitude) == 0)) {
            state->fpsr |= 1;
            return 0x7fc00000;
        }
        return addend;
    }
    if (is_nan(lhs)) return lhs ^ (subtract ? sign : 0);
    if (is_nan(rhs)) return rhs;
    return 0x7fc00000;
}

thread_local std::uint64_t vector_fma_corrections{};

std::uint64_t ProbeVectorFmaFallback(std::uint64_t addend, std::uint64_t lhs, std::uint64_t rhs,
                                     std::uint64_t native_result, ProbeState* state) {
    ++vector_fma_corrections;
    FP::FPSR fpsr{static_cast<std::uint32_t>(state->fpsr)};
    const FP::FPCR fpcr{static_cast<std::uint32_t>(state->fpcr)};
    constexpr std::uint64_t non_sign_mask = 0x7fffffffffffffffULL;
    if (fpcr.FZ() && (native_result & non_sign_mask) == 0x0010000000000000ULL) {
        native_result = FP::FPMulAdd<std::uint64_t>(addend, lhs, rhs, fpcr, fpsr);
    } else if (FP::IsNaN(native_result)) {
        if (fpcr.DN() || (FP::IsQNaN(addend) &&
            ((FP::IsZero(lhs, fpcr) && FP::IsInf(rhs)) || (FP::IsInf(lhs) && FP::IsZero(rhs, fpcr))))) {
            native_result = FP::FPInfo<std::uint64_t>::DefaultNaN();
        } else if (auto processed = FP::ProcessNaNs(addend, lhs, rhs)) {
            native_result = *processed;
        } else {
            native_result = FP::FPInfo<std::uint64_t>::DefaultNaN();
        }
    }
    state->fpsr = fpsr.Value();
    return native_result;
}

std::uint64_t ProbeSingleToDoubleFallback(std::uint32_t bits, ProbeState* state, std::uint64_t rounding) {
    FP::FPSR fpsr{static_cast<std::uint32_t>(state->fpsr)};
    const auto result = FP::FPConvert<std::uint64_t, std::uint32_t>(bits,
        FP::FPCR{static_cast<std::uint32_t>(state->fpcr)}, static_cast<FP::RoundingMode>(rounding), fpsr);
    state->fpsr = fpsr.Value();
    return result;
}

std::uint32_t ProbeDoubleToSingleFallback(std::uint64_t bits, ProbeState* state) {
    FP::FPSR fpsr{static_cast<std::uint32_t>(state->fpsr)};
    const auto result = FP::FPConvert<std::uint32_t, std::uint64_t>(bits,
        FP::FPCR{static_cast<std::uint32_t>(state->fpcr)}, FP::RoundingMode::ToNearest_TieEven, fpsr);
    state->fpsr = fpsr.Value();
    return result;
}

std::uint64_t ProbeDoubleToSignedFallback(std::uint64_t bits, ProbeState* state) {
    ScopedProbeHostMxcsr host_fp;
    if (bits >= 0x43e0000000000000ULL && bits <= 0x7ff0000000000000ULL) {
        return 0x7fffffffffffffffULL;
    }
    if ((bits & 0x7ff8000000000000ULL) == 0x7ff8000000000000ULL) {
        return 0;
    }
    FP::FPSR fpsr{static_cast<std::uint32_t>(state->fpsr)};
    const auto result = FP::FPToFixed<std::uint64_t>(64, bits, 0, false,
        FP::FPCR{static_cast<std::uint32_t>(state->fpcr)}, FP::RoundingMode::TowardsZero, fpsr);
    state->fpsr = fpsr.Value();
    return result;
}

std::uint64_t ProbeDoubleToSignedTieAway(std::uint64_t bits, ProbeState* state) {
    ScopedProbeHostMxcsr host_fp;
    FP::FPSR fpsr{static_cast<std::uint32_t>(state->fpsr)};
    const auto result = FP::FPToFixed<std::uint64_t>(64, bits, 0, false,
        FP::FPCR{static_cast<std::uint32_t>(state->fpcr)}, FP::RoundingMode::ToNearest_TieAwayFromZero, fpsr);
    state->fpsr = fpsr.Value();
    return result;
}

std::uint64_t ProbeDoubleToSignedDirected(std::uint64_t bits, ProbeState* state, std::uint64_t rounding) {
    ScopedProbeHostMxcsr host_fp;
    // The x64 rounded conversion saturates positive overflow and quiet NaNs without a new IOC.
    if (bits >= 0x43e0000000000000ULL && bits <= 0x7ff0000000000000ULL) {
        return 0x7fffffffffffffffULL;
    }
    if ((bits & 0x7ff8000000000000ULL) == 0x7ff8000000000000ULL) {
        return 0;
    }
    FP::FPSR fpsr{static_cast<std::uint32_t>(state->fpsr)};
    const auto result = FP::FPToFixed<std::uint64_t>(64, bits, 0, false,
        FP::FPCR{static_cast<std::uint32_t>(state->fpcr)}, static_cast<FP::RoundingMode>(rounding), fpsr);
    auto flags = fpsr.Value();
    const auto magnitude = bits & 0x7fffffffffffffffULL;
    if ((state->fpcr & (1ULL << 24)) && magnitude != 0 && magnitude < 0x0010000000000000ULL) {
        // The x64 directed conversion flushes subnormals without raising IDC.
        flags = (flags & ~0x80U) | (static_cast<std::uint32_t>(state->fpsr) & 0x80U);
    }
    state->fpsr = flags;
    return result;
}

std::uint32_t ProbeDoubleToSignedWordFallback(std::uint64_t bits, ProbeState* state) {
    ScopedProbeHostMxcsr host_fp;
    if (bits >= 0x41e0000000000000ULL && bits <= 0x7ff0000000000000ULL) {
        return 0x7fffffffU;
    }
    if ((bits & 0x7ff8000000000000ULL) == 0x7ff8000000000000ULL) {
        return 0;
    }
    FP::FPSR fpsr{static_cast<std::uint32_t>(state->fpsr)};
    const auto result = FP::FPToFixed<std::uint64_t>(32, bits, 0, false,
        FP::FPCR{static_cast<std::uint32_t>(state->fpcr)}, FP::RoundingMode::TowardsZero, fpsr);
    state->fpsr = fpsr.Value();
    return static_cast<std::uint32_t>(result);
}

std::uint32_t ProbeDoubleToSignedWordFloor(std::uint64_t bits, ProbeState* state) {
    ScopedProbeHostMxcsr host_fp;
    FP::FPSR fpsr{0};
    const auto result = FP::FPToFixed<std::uint64_t>(32, bits, 0, false,
        FP::FPCR{static_cast<std::uint32_t>(state->fpcr)}, FP::RoundingMode::TowardsMinusInfinity, fpsr);
    constexpr std::uint64_t fraction_mask = 0x000fffffffffffffULL;
    const auto magnitude = bits & 0x7fffffffffffffffULL;
    const auto exponent = (magnitude >> 52) & 0x7ff;
    const auto fraction = magnitude & fraction_mask;
    const bool nan = exponent == 0x7ff && fraction != 0;
    const bool signaling_nan = nan && (fraction & 0x0008000000000000ULL) == 0;
    const bool negative_overflow = (bits >> 63) && !nan && magnitude > 0x41e0000000000000ULL;
    const bool flushed = (state->fpcr & (1ULL << 24)) && exponent == 0;
    const bool fractional = exponent < 1023 ||
        (exponent < 1075 && (fraction & ((1ULL << (1075 - exponent)) - 1)) != 0);
    // The x64 JIT rounds before clamping positive values; it reports the host conversion flags.
    state->fpsr |= (signaling_nan || negative_overflow ? 1U : 0U) |
                   (exponent != 0x7ff && magnitude != 0 && !flushed && fractional ? 0x10U : 0U);
    return static_cast<std::uint32_t>(result);
}

std::uint32_t ProbeDoubleToUnsignedWordCeil(std::uint64_t bits, ProbeState* state) {
    ScopedProbeHostMxcsr host_fp;
    FP::FPSR fpsr{static_cast<std::uint32_t>(state->fpsr)};
    const auto result = FP::FPToFixed<std::uint64_t>(32, bits, 0, true,
        FP::FPCR{static_cast<std::uint32_t>(state->fpcr)}, FP::RoundingMode::TowardsPlusInfinity, fpsr);
    state->fpsr = fpsr.Value();
    return static_cast<std::uint32_t>(result);
}

std::uint32_t ProbeSingleToUnsignedWordTrunc(std::uint32_t bits, ProbeState* state) {
    ScopedProbeHostMxcsr host_fp;
    FP::FPSR fpsr{static_cast<std::uint32_t>(state->fpsr)};
    const auto result = FP::FPToFixed<std::uint32_t>(32, bits, 0, true,
        FP::FPCR{static_cast<std::uint32_t>(state->fpcr)}, FP::RoundingMode::TowardsZero, fpsr);
    auto flags = fpsr.Value();
    const auto magnitude = bits & 0x7fffffff;
    if ((state->fpcr & (1ULL << 24)) && magnitude != 0 && magnitude < 0x00800000) {
        // The x64 truncation path flushes this input without raising IDC.
        flags = (flags & ~0x80U) | (static_cast<std::uint32_t>(state->fpsr) & 0x80U);
    }
    state->fpsr = flags;
    return static_cast<std::uint32_t>(result);
}

void CheckLLVM(LLVMErrorRef error) {
    if (!error) {
        return;
    }
    char* message = LLVMGetErrorMessage(error);
    const std::string detail{message};
    LLVMDisposeErrorMessage(message);
    throw std::runtime_error{detail};
}

class LLVMCompileSession {
public:
    LLVMCompileSession() {
        if (LLVMInitializeNativeTarget() || LLVMInitializeNativeAsmPrinter()) {
            throw std::runtime_error{"LLVM native target unavailable"};
        }
        CheckLLVM(LLVMOrcCreateLLJIT(&jit, nullptr));
    }

    ~LLVMCompileSession() {
        if (jit) LLVMConsumeError(LLVMOrcDisposeLLJIT(jit));
    }

    LLVMCompileSession(const LLVMCompileSession&) = delete;
    LLVMCompileSession& operator=(const LLVMCompileSession&) = delete;

    LLVMOrcLLJITRef jit{};
    std::uint64_t next_symbol{};
};

#ifdef DYNARMIC_LLVM_AOT_PILOT_TEST
inline std::atomic_uint64_t runtime_orc_modules{};
#endif

bool SupportedOperationWithFeatures(const IR::Inst& inst, Backend::X64::HostFeature features) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::A64GetTPIDRRO:
    case IR::Opcode::A64GetDCZID:
        break;
    case IR::Opcode::A64GetX:
    case IR::Opcode::A64SetX:
    case IR::Opcode::A64GetW:
    case IR::Opcode::A64SetW:
        if (static_cast<std::size_t>(inst.GetArg(0).GetA64RegRef()) >= 31) {
            return false;
        }
        break;
    case IR::Opcode::A64GetS:
    case IR::Opcode::A64GetD:
    case IR::Opcode::A64GetQ:
    case IR::Opcode::A64SetS:
    case IR::Opcode::A64SetD:
    case IR::Opcode::A64SetQ:
        return static_cast<std::size_t>(inst.GetArg(0).GetA64VecRef()) < 32;
    case IR::Opcode::Add64:
    case IR::Opcode::Sub64:
        break;
    case IR::Opcode::Add32:
        if (!inst.GetArg(2).IsImmediate()) {
            return false;
        }
        break;
    case IR::Opcode::Sub32:
    case IR::Opcode::A64GetCFlag:
    case IR::Opcode::ArithmeticShiftRight32:
        break;
    case IR::Opcode::ReplicateBit64:
        return inst.GetArg(1).IsImmediate() && inst.GetArg(1).GetImmediateAsU64() < 64;
    case IR::Opcode::And64:
    case IR::Opcode::Eor64:
    case IR::Opcode::Or64:
    case IR::Opcode::Mul64:
    case IR::Opcode::And32:
    case IR::Opcode::Eor32:
    case IR::Opcode::Or32:
    case IR::Opcode::Mul32:
    case IR::Opcode::Not32:
    case IR::Opcode::Not64:
    case IR::Opcode::SignExtendByteToWord:
    case IR::Opcode::SignExtendByteToLong:
    case IR::Opcode::SignExtendHalfToWord:
    case IR::Opcode::SignExtendHalfToLong:
    case IR::Opcode::SignExtendWordToLong:
    case IR::Opcode::UnsignedDiv32:
    case IR::Opcode::UnsignedDiv64:
    case IR::Opcode::UnsignedMultiplyHigh64:
    case IR::Opcode::SignedDiv32:
    case IR::Opcode::SignedDiv64:
    case IR::Opcode::SignedMultiplyHigh64:
    case IR::Opcode::AndNot64:
    case IR::Opcode::AndNot32:
    case IR::Opcode::ByteReverseDual:
    case IR::Opcode::ByteReverseWord:
    case IR::Opcode::MostSignificantWord:
    case IR::Opcode::CountLeadingZeros64:
    case IR::Opcode::CountLeadingZeros32:
    case IR::Opcode::NZCVFromPackedFlags:
    case IR::Opcode::ConditionalSelectNZCV:
        break;
    case IR::Opcode::BitRotateRight64:
    case IR::Opcode::BitRotateRight32:
        if (!inst.GetArg(1).IsImmediate()) {
            return false;
        }
        break;
    case IR::Opcode::ExtractRegister64:
    case IR::Opcode::ExtractRegister32:
        if (!inst.GetArg(2).IsImmediate() || inst.GetArg(2).GetImmediateAsU64() >=
            (inst.GetOpcode() == IR::Opcode::ExtractRegister32 ? 32 : 64)) {
            return false;
        }
        break;
    case IR::Opcode::TestBit:
        return inst.GetArg(1).IsImmediate() && inst.GetArg(1).GetImmediateAsU64() < 64;
    case IR::Opcode::VectorGetElement8:
    case IR::Opcode::VectorGetElement16:
    case IR::Opcode::VectorGetElement32:
    case IR::Opcode::VectorGetElement64:
    case IR::Opcode::VectorSetElement8:
    case IR::Opcode::VectorSetElement16:
    case IR::Opcode::VectorSetElement32:
    case IR::Opcode::VectorSetElement64:
        return inst.GetArg(1).IsImmediate() &&
               inst.GetArg(1).GetImmediateAsU64() <
                   (inst.GetOpcode() == IR::Opcode::VectorGetElement8 ||
                    inst.GetOpcode() == IR::Opcode::VectorSetElement8 ? 16 :
                    inst.GetOpcode() == IR::Opcode::VectorGetElement16 ||
                    inst.GetOpcode() == IR::Opcode::VectorSetElement16 ? 8 :
                    inst.GetOpcode() == IR::Opcode::VectorGetElement32 ||
                    inst.GetOpcode() == IR::Opcode::VectorSetElement32 ? 4 : 2);
    case IR::Opcode::VectorBroadcastElementLower8:
    case IR::Opcode::VectorBroadcastElementLower16:
    case IR::Opcode::VectorBroadcastElement8:
    case IR::Opcode::VectorBroadcastElement16:
    case IR::Opcode::VectorBroadcastElement32:
    case IR::Opcode::VectorBroadcastElement64:
        return inst.GetArg(1).IsImmediate() && inst.GetArg(1).GetImmediateAsU64() <
            (inst.GetOpcode() == IR::Opcode::VectorBroadcastElementLower8 ||
             inst.GetOpcode() == IR::Opcode::VectorBroadcastElement8 ? 16 :
             inst.GetOpcode() == IR::Opcode::VectorBroadcastElementLower16 ||
             inst.GetOpcode() == IR::Opcode::VectorBroadcastElement16 ? 8 :
             inst.GetOpcode() == IR::Opcode::VectorBroadcastElement32 ? 4 : 2);
    case IR::Opcode::VectorLogicalShiftRight32:
    case IR::Opcode::VectorLogicalShiftLeft32:
    case IR::Opcode::VectorLogicalShiftRight16:
    case IR::Opcode::VectorLogicalShiftLeft16:
    case IR::Opcode::VectorLogicalShiftRight64:
    case IR::Opcode::VectorLogicalShiftLeft64:
    case IR::Opcode::VectorArithmeticShiftRight32:
        return inst.GetArg(1).IsImmediate();
    case IR::Opcode::FPCompare32:
    case IR::Opcode::FPCompare64:
        return inst.GetArg(2).IsImmediate();
    case IR::Opcode::FPVectorGreater64:
        return inst.GetArg(2).IsImmediate() && inst.GetArg(2).GetImmediateAsU64() == 1;
    case IR::Opcode::FPVectorMulAdd64:
        return inst.GetArg(3).IsImmediate() && inst.GetArg(3).GetImmediateAsU64() == 1;
    case IR::Opcode::FPVectorSub64:
        return inst.GetArg(2).IsImmediate() && inst.GetArg(2).GetImmediateAsU64() == 1;
    case IR::Opcode::FPVectorMul32:
        return inst.GetArg(2).IsImmediate() && inst.GetArg(2).GetImmediateAsU64() == 1;
    case IR::Opcode::FPAbs32:
    case IR::Opcode::FPAbs64:
    case IR::Opcode::FPNeg32:
    case IR::Opcode::FPNeg64:
    case IR::Opcode::FPVectorNeg64:
    case IR::Opcode::FPAdd64:
    case IR::Opcode::FPAdd32:
    case IR::Opcode::FPSub64:
    case IR::Opcode::FPSub32:
    case IR::Opcode::FPMul64:
    case IR::Opcode::FPMul32:
    case IR::Opcode::FPDiv64:
    case IR::Opcode::FPDiv32:
    case IR::Opcode::FPSqrt32:
    case IR::Opcode::FPSqrt64:
    case IR::Opcode::FPMulAdd64:
    case IR::Opcode::FPMulSub64:
    case IR::Opcode::FPMulAdd32:
    case IR::Opcode::FPMulSub32:
    case IR::Opcode::FPMaxNumeric32:
    case IR::Opcode::FPMaxNumeric64:
    case IR::Opcode::FPMinNumeric32:
        break;
    case IR::Opcode::FPSingleToDouble:
        return inst.GetArg(1).IsImmediate();
    case IR::Opcode::FPDoubleToSingle:
        return inst.GetArg(1).IsImmediate() &&
               inst.GetArg(1).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::ToNearest_TieEven);
    case IR::Opcode::FPFixedU32ToDouble:
    case IR::Opcode::FPFixedS32ToDouble:
        return inst.GetArg(1).IsImmediate() && inst.GetArg(1).GetImmediateAsU64() <= 32 &&
               inst.GetArg(2).IsImmediate();
    case IR::Opcode::FPFixedS64ToSingle:
    case IR::Opcode::FPFixedS64ToDouble:
    case IR::Opcode::FPFixedU64ToDouble:
        return inst.GetArg(1).IsImmediate() && inst.GetArg(1).GetImmediateAsU64() == 0 &&
               inst.GetArg(2).IsImmediate() &&
               inst.GetArg(2).GetImmediateAsU64() <= static_cast<std::uint64_t>(FP::RoundingMode::TowardsZero);
    case IR::Opcode::FPFixedU32ToSingle:
        return inst.GetArg(1).IsImmediate() &&
               (inst.GetArg(1).GetImmediateAsU64() == 0 || inst.GetArg(1).GetImmediateAsU64() == 3) &&
               inst.GetArg(2).IsImmediate() &&
               inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::ToNearest_TieEven);
    case IR::Opcode::FPFixedS32ToSingle:
        return inst.GetArg(1).IsImmediate() &&
               (inst.GetArg(1).GetImmediateAsU64() == 0 || inst.GetArg(1).GetImmediateAsU64() == 2) &&
               inst.GetArg(2).IsImmediate() &&
               (inst.GetArg(1).GetImmediateAsU64() == 2 ?
                inst.GetArg(2).GetImmediateAsU64() <= static_cast<std::uint64_t>(FP::RoundingMode::TowardsZero) :
                inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::ToNearest_TieEven));
    case IR::Opcode::FPDoubleToFixedU32:
        return inst.GetArg(1).IsImmediate() && inst.GetArg(1).GetImmediateAsU64() == 0 &&
               inst.GetArg(2).IsImmediate() &&
               (inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::TowardsZero) ||
                inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::TowardsMinusInfinity) ||
                inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::TowardsPlusInfinity));
    case IR::Opcode::FPSingleToFixedU32:
        return inst.GetArg(1).IsImmediate() && inst.GetArg(1).GetImmediateAsU64() == 0 &&
               inst.GetArg(2).IsImmediate() &&
               (inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::TowardsMinusInfinity) ||
                inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::TowardsZero));
    case IR::Opcode::FPSingleToFixedS32:
        return inst.GetArg(1).IsImmediate() &&
               (inst.GetArg(1).GetImmediateAsU64() == 0 || inst.GetArg(1).GetImmediateAsU64() == 3) &&
               inst.GetArg(2).IsImmediate() &&
               inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::TowardsZero);
    case IR::Opcode::FPDoubleToFixedS64:
    case IR::Opcode::FPDoubleToFixedS32:
        return inst.GetArg(1).IsImmediate() && inst.GetArg(1).GetImmediateAsU64() == 0 &&
               inst.GetArg(2).IsImmediate() &&
               (inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::TowardsZero) ||
                (inst.GetOpcode() == IR::Opcode::FPDoubleToFixedS32 &&
                 (features & Backend::X64::HostFeature::SSE41) == Backend::X64::HostFeature::SSE41 &&
                 inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::TowardsMinusInfinity)) ||
                (inst.GetOpcode() == IR::Opcode::FPDoubleToFixedS64 &&
                 (inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::ToNearest_TieAwayFromZero) ||
                  ((features & Backend::X64::HostFeature::SSE41) == Backend::X64::HostFeature::SSE41 &&
                   (features & Backend::X64::HostFeature::AVX) == Backend::X64::HostFeature::AVX &&
                   (features & Backend::X64::HostFeature::AVX512_OrthoFloat) != Backend::X64::HostFeature::AVX512_OrthoFloat &&
                   (inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::TowardsMinusInfinity) ||
                    inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::TowardsPlusInfinity))))));
    case IR::Opcode::FPRoundInt32:
    case IR::Opcode::FPRoundInt64:
        return inst.GetArg(1).IsImmediate() &&
               (inst.GetArg(1).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::TowardsMinusInfinity) ||
                (inst.GetOpcode() == IR::Opcode::FPRoundInt64 &&
                 inst.GetArg(1).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::ToNearest_TieAwayFromZero))) &&
               inst.GetArg(2).IsImmediate() && inst.GetArg(2).GetImmediateAsU64() == 0;
    case IR::Opcode::IsZero64:
    case IR::Opcode::IsZero32:
    case IR::Opcode::ConditionalSelect32:
    case IR::Opcode::ConditionalSelect64:
    case IR::Opcode::A64SetCheckBit:
        break;
    case IR::Opcode::GetNZCVFromOp: {
        const auto* source = inst.GetArg(0).GetInstRecursive();
        switch (source->GetOpcode()) {
        case IR::Opcode::And32:
        case IR::Opcode::And64:
        case IR::Opcode::AndNot32:
        case IR::Opcode::AndNot64:
            break;
        case IR::Opcode::Add32:
            return source->GetArg(2).IsImmediate() && !source->GetArg(2).GetImmediateAsU64();
        case IR::Opcode::Add64:
        case IR::Opcode::Sub64:
            break;
        case IR::Opcode::Sub32:
            return source->GetArg(2).IsImmediate() && source->GetArg(2).GetImmediateAsU64() == 1;
        default:
            return false;
        }
        break;
    }
    case IR::Opcode::A64SetNZCV:
    case IR::Opcode::A64SetPC:
    case IR::Opcode::A64GetSP:
    case IR::Opcode::A64SetSP:
    case IR::Opcode::PushRSB:
    case IR::Opcode::ZeroExtendByteToWord:
    case IR::Opcode::ZeroExtendByteToLong:
    case IR::Opcode::ZeroExtendHalfToWord:
    case IR::Opcode::ZeroExtendHalfToLong:
    case IR::Opcode::ZeroExtendWordToLong:
    case IR::Opcode::ZeroExtendLongToQuad:
    case IR::Opcode::LeastSignificantWord:
    case IR::Opcode::LeastSignificantByte:
    case IR::Opcode::LeastSignificantHalf:
    case IR::Opcode::Pack2x32To1x64:
    case IR::Opcode::LogicalShiftLeft64:
    case IR::Opcode::LogicalShiftLeft32:
    case IR::Opcode::LogicalShiftRight32:
    case IR::Opcode::LogicalShiftRight64:
    case IR::Opcode::ArithmeticShiftRight64:
    case IR::Opcode::LogicalShiftRightMasked32:
    case IR::Opcode::LogicalShiftRightMasked64:
    case IR::Opcode::ArithmeticShiftRightMasked32:
    case IR::Opcode::ArithmeticShiftRightMasked64:
    case IR::Opcode::LogicalShiftLeftMasked64:
    case IR::Opcode::LogicalShiftLeftMasked32:
    case IR::Opcode::VectorZeroUpper:
    case IR::Opcode::ZeroVector:
    case IR::Opcode::VectorAnd:
    case IR::Opcode::VectorEor:
    case IR::Opcode::VectorOr:
    case IR::Opcode::VectorNot:
    case IR::Opcode::VectorAbs16:
    case IR::Opcode::VectorEqual8:
    case IR::Opcode::VectorEqual16:
    case IR::Opcode::VectorEqual32:
    case IR::Opcode::VectorEqual64:
    case IR::Opcode::VectorGreaterS16:
    case IR::Opcode::VectorAdd32:
    case IR::Opcode::VectorAdd16:
    case IR::Opcode::VectorAdd64:
    case IR::Opcode::VectorSub32:
    case IR::Opcode::VectorSub64:
    case IR::Opcode::VectorMinS32:
    case IR::Opcode::VectorMaxS32:
    case IR::Opcode::VectorMaxU32:
    case IR::Opcode::VectorMinU32:
    case IR::Opcode::VectorMaxU8:
    case IR::Opcode::VectorDeinterleaveEven16:
    case IR::Opcode::VectorDeinterleaveEven32:
    case IR::Opcode::VectorDeinterleaveEven8:
    case IR::Opcode::VectorDeinterleaveEven64:
    case IR::Opcode::VectorInterleaveUpper8:
    case IR::Opcode::VectorInterleaveUpper16:
    case IR::Opcode::VectorInterleaveUpper32:
    case IR::Opcode::VectorInterleaveLower8:
    case IR::Opcode::VectorInterleaveLower16:
    case IR::Opcode::VectorInterleaveLower32:
    case IR::Opcode::VectorInterleaveLower64:
    case IR::Opcode::VectorPopulationCount:
    case IR::Opcode::VectorMultiply32:
    case IR::Opcode::VectorReduceAdd32:
    case IR::Opcode::VectorSub8:
    case IR::Opcode::VectorMultiplySignedWiden16:
    case IR::Opcode::VectorPolynomialMultiplyLong64:
    case IR::Opcode::VectorPairedMaxU32:
    case IR::Opcode::VectorPairedMaxU8:
    case IR::Opcode::VectorPairedMinU8:
    case IR::Opcode::VectorPairedAdd8:
    case IR::Opcode::VectorPairedAddLower8:
    case IR::Opcode::VectorPairedAdd64:
    case IR::Opcode::VectorBroadcast8:
    case IR::Opcode::VectorBroadcast16:
    case IR::Opcode::VectorBroadcast32:
    case IR::Opcode::VectorBroadcast64:
    case IR::Opcode::VectorNarrow32:
    case IR::Opcode::VectorNarrow16:
    case IR::Opcode::VectorNarrow64:
    case IR::Opcode::VectorZeroExtend16:
    case IR::Opcode::VectorSignExtend16:
    case IR::Opcode::VectorReverseElementsInWordGroups16:
    case IR::Opcode::VectorZeroExtend8:
    case IR::Opcode::VectorZeroExtend32:
    case IR::Opcode::VectorZeroExtend64:
    case IR::Opcode::VectorLogicalVShift8:
    case IR::Opcode::VectorLogicalVShift16:
    case IR::Opcode::VectorLogicalVShift32:
    case IR::Opcode::VectorLogicalVShift64:
        break;
    case IR::Opcode::A64CallSupervisor:
        return inst.GetArg(0).IsImmediate() &&
               (inst.GetArg(0).GetImmediateAsU64() == 0x21 ||
                inst.GetArg(0).GetImmediateAsU64() == 0x27);
    case IR::Opcode::A64ReadMemory8:
    case IR::Opcode::A64ReadMemory16:
    case IR::Opcode::A64ReadMemory64:
    case IR::Opcode::A64ReadMemory128:
        return inst.GetArg(2).GetAccType() == IR::AccType::NORMAL ||
               inst.GetArg(2).GetAccType() == IR::AccType::VEC;
    case IR::Opcode::A64ReadMemory32:
        return inst.GetArg(2).GetAccType() == IR::AccType::NORMAL ||
               inst.GetArg(2).GetAccType() == IR::AccType::VEC ||
               inst.GetArg(2).GetAccType() == IR::AccType::ORDERED;
    case IR::Opcode::A64WriteMemory8:
    case IR::Opcode::A64WriteMemory16:
    case IR::Opcode::A64WriteMemory64:
        return inst.GetArg(3).GetAccType() == IR::AccType::NORMAL ||
               inst.GetArg(3).GetAccType() == IR::AccType::VEC;
    case IR::Opcode::A64WriteMemory32:
        return inst.GetArg(3).GetAccType() == IR::AccType::NORMAL ||
               inst.GetArg(3).GetAccType() == IR::AccType::VEC ||
               inst.GetArg(3).GetAccType() == IR::AccType::ORDERED;
    case IR::Opcode::A64WriteMemory128:
        return inst.GetArg(3).GetAccType() == IR::AccType::NORMAL ||
               inst.GetArg(3).GetAccType() == IR::AccType::VEC ||
               inst.GetArg(3).GetAccType() == IR::AccType::DCZVA;
    default:
        return false;
    }
    return true;
}

bool SupportedOperation(const IR::Inst& inst) {
    return SupportedOperationWithFeatures(inst, Backend::X64::GetHostFeatures());
}

bool SupportedOperations(const IR::Block& block, bool wall_clock_cntpct = false) {
    return std::all_of(block.instructions.begin(), block.instructions.end(), [wall_clock_cntpct](const IR::Inst& inst) {
        return (wall_clock_cntpct && inst.GetOpcode() == IR::Opcode::A64GetCNTPCT) || SupportedOperation(inst);
    });
}

std::optional<std::uint32_t> SingleInstructionSvcImmediate(const IR::Block& block) {
    const A64::LocationDescriptor location{block.Location()};
    if (location.SingleStepping() || block.HasConditionFailedLocation() ||
        A64::LocationDescriptor{block.EndLocation()}.PC() != location.PC() + 4 ||
        block.CycleCount() != 1 || block.instructions.size() != 3 ||
        !std::holds_alternative<IR::Term::CheckHalt>(block.terminal)) return std::nullopt;
    const auto& terminal = std::get<IR::Term::CheckHalt>(block.terminal);
    if (!std::holds_alternative<IR::Term::PopRSBHint>(terminal.else_)) return std::nullopt;
    auto it = block.instructions.begin();
    const auto& push = *it++;
    const auto& set_pc = *it++;
    const auto& svc = *it;
    if (push.GetOpcode() != IR::Opcode::PushRSB ||
        !push.GetArg(0).IsImmediate() ||
        push.GetArg(0).GetImmediateAsU64() != location.AdvancePC(4).UniqueHash() ||
        set_pc.GetOpcode() != IR::Opcode::A64SetPC ||
        !set_pc.GetArg(0).IsImmediate() || set_pc.GetArg(0).GetImmediateAsU64() != location.PC() + 4 ||
        svc.GetOpcode() != IR::Opcode::A64CallSupervisor ||
        !svc.GetArg(0).IsImmediate()) return std::nullopt;
    const auto immediate = svc.GetArg(0).GetImmediateAsU64();
    if (immediate != 0x21 && immediate != 0x27) return std::nullopt;
    return static_cast<std::uint32_t>(immediate);
}

bool SupportedTerminal(const IR::Block& block) {
    if (std::any_of(block.instructions.begin(), block.instructions.end(), [](const IR::Inst& inst) {
            return inst.GetOpcode() == IR::Opcode::A64CallSupervisor;
        })) return SingleInstructionSvcImmediate(block).has_value();
    const auto* leaf = std::get_if<IR::Term::LeafTerminal>(&block.terminal);
    const auto* check = std::get_if<IR::Term::CheckBit>(&block.terminal);
    const auto* conditional = std::get_if<IR::Term::If>(&block.terminal);
    const auto* exit = check ? std::get_if<IR::Term::LinkBlock>(&check->then_) : nullptr;
    const auto* loop = check ? std::get_if<IR::Term::LinkBlock>(&check->else_) : nullptr;
    const auto* then_exit = conditional ? std::get_if<IR::Term::LinkBlock>(&conditional->then_) : nullptr;
    const auto* else_exit = conditional ? std::get_if<IR::Term::LinkBlock>(&conditional->else_) : nullptr;
    const bool sets_pc = std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::A64SetPC;
    });
    const bool linked = leaf && (std::holds_alternative<IR::Term::LinkBlock>(*leaf) ||
                                  std::holds_alternative<IR::Term::LinkBlockFast>(*leaf));
    const bool dynamic = leaf && sets_pc &&
        (std::holds_alternative<IR::Term::FastDispatchHint>(*leaf) ||
         std::holds_alternative<IR::Term::PopRSBHint>(*leaf));
    return linked || dynamic ||
           (exit && loop &&
            (A64::LocationDescriptor{exit->next}.PC() != A64::LocationDescriptor{block.Location()}.PC() ||
             A64::LocationDescriptor{loop->next}.PC() != A64::LocationDescriptor{block.Location()}.PC())) ||
           (conditional && then_exit && else_exit);
}

[[maybe_unused]] bool TextSpanFits(std::uint64_t pc, std::uint64_t load_base, std::uint32_t text_offset,
                  std::uint32_t text_size, std::uint32_t cycles) {
    if (pc < load_base || cycles == 0) return false;
    const auto relative = pc - load_base;
    const auto end = std::uint64_t{text_offset} + text_size;
    return relative >= text_offset && relative <= end && cycles <= (end - relative) / 4;
}

[[maybe_unused]] std::uint64_t ManifestChecksum(std::string_view bytes) {
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    for (unsigned char byte : bytes) {
        hash = (hash ^ byte) * 0x100000001b3ULL;
    }
    return hash;
}


class LLVMIntegerLoop {
public:
    using Entry = void (*)(ProbeState*);
    using ModuleInspector = void (*)(LLVMModuleRef, void*);

    explicit LLVMIntegerLoop(const IR::Block& block, LLVMCompileSession* session = nullptr,
                             bool mapped_memory = false, bool check_memory_abort = false,
                             std::optional<std::uint32_t> dczid_el0 = std::nullopt,
                             ModuleInspector inspect_optimized_module = nullptr, void* inspection_context = nullptr,
                             bool wall_clock_cntpct = false)
        : cycle_count{block.CycleCount()}, shared_session{session} {
        if (!SupportedOperations(block, wall_clock_cntpct) || block.CycleCount() == 0) {
            throw std::runtime_error{"unsupported IR operation"};
        }
        if (!SupportedTerminal(block)) {
            throw std::runtime_error{"unsupported terminal"};
        }
        if (!dczid_el0 && std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
                return inst.GetOpcode() == IR::Opcode::A64GetDCZID;
            })) {
            throw std::runtime_error{"DCZID requires a bound guest config"};
        }
        for (const auto& inst : block.instructions) {
            const auto opcode = inst.GetOpcode();
            if (opcode != IR::Opcode::A64GetS && opcode != IR::Opcode::A64GetD &&
                opcode != IR::Opcode::A64GetQ && opcode != IR::Opcode::A64SetS &&
                opcode != IR::Opcode::A64SetD && opcode != IR::Opcode::A64SetQ) continue;
            const auto mask = std::uint32_t{1} << static_cast<std::size_t>(inst.GetArg(0).GetA64VecRef());
            if (opcode == IR::Opcode::A64GetS || opcode == IR::Opcode::A64GetD ||
                opcode == IR::Opcode::A64GetQ) vector_reads |= mask;
            else vector_writes |= mask;
        }
        has_fp_arithmetic = std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::FPAdd64 || inst.GetOpcode() == IR::Opcode::FPSub64 ||
                   inst.GetOpcode() == IR::Opcode::FPAdd32 || inst.GetOpcode() == IR::Opcode::FPSub32 ||
                   inst.GetOpcode() == IR::Opcode::FPMul32 ||
                   inst.GetOpcode() == IR::Opcode::FPMul64 || inst.GetOpcode() == IR::Opcode::FPDiv64 ||
                   inst.GetOpcode() == IR::Opcode::FPDiv32 || inst.GetOpcode() == IR::Opcode::FPFixedU32ToSingle ||
                   inst.GetOpcode() == IR::Opcode::FPFixedS32ToSingle ||
                   inst.GetOpcode() == IR::Opcode::FPFixedS64ToSingle ||
                   inst.GetOpcode() == IR::Opcode::FPFixedS64ToDouble ||
                   inst.GetOpcode() == IR::Opcode::FPFixedU64ToDouble ||
                   inst.GetOpcode() == IR::Opcode::FPSqrt32 ||
                   inst.GetOpcode() == IR::Opcode::FPSqrt64 ||
                   inst.GetOpcode() == IR::Opcode::FPRoundInt32 || inst.GetOpcode() == IR::Opcode::FPRoundInt64 ||
                   inst.GetOpcode() == IR::Opcode::FPVectorGreater64 ||
                   inst.GetOpcode() == IR::Opcode::FPVectorMulAdd64 ||
                   inst.GetOpcode() == IR::Opcode::FPVectorSub64 ||
                   inst.GetOpcode() == IR::Opcode::FPVectorMul32 ||
                   inst.GetOpcode() == IR::Opcode::FPMulAdd64 || inst.GetOpcode() == IR::Opcode::FPMulSub64 ||
                   inst.GetOpcode() == IR::Opcode::FPMulAdd32 || inst.GetOpcode() == IR::Opcode::FPMulSub32 ||
                   inst.GetOpcode() == IR::Opcode::FPMaxNumeric32 || inst.GetOpcode() == IR::Opcode::FPMaxNumeric64 ||
                   inst.GetOpcode() == IR::Opcode::FPMinNumeric32 ||
                   inst.GetOpcode() == IR::Opcode::FPSingleToDouble || inst.GetOpcode() == IR::Opcode::FPDoubleToSingle ||
                   inst.GetOpcode() == IR::Opcode::FPDoubleToFixedU32 ||
                   inst.GetOpcode() == IR::Opcode::FPSingleToFixedU32 ||
                   inst.GetOpcode() == IR::Opcode::FPSingleToFixedS32 ||
                   inst.GetOpcode() == IR::Opcode::FPDoubleToFixedS64 ||
                   inst.GetOpcode() == IR::Opcode::FPDoubleToFixedS32;
        });
        has_callback_memory = std::any_of(block.instructions.begin(), block.instructions.end(),
            [mapped_memory](const auto& inst) {
                if (inst.GetOpcode() == IR::Opcode::A64GetCNTPCT) return true;
                if (inst.GetOpcode() == IR::Opcode::A64ReadMemory32 &&
                    inst.GetArg(2).GetAccType() == IR::AccType::ORDERED) return true;
                if (inst.GetOpcode() == IR::Opcode::A64WriteMemory32 &&
                    inst.GetArg(3).GetAccType() == IR::AccType::ORDERED) return true;
                if (mapped_memory) return false;
                switch (inst.GetOpcode()) {
                case IR::Opcode::A64ReadMemory8:
                case IR::Opcode::A64ReadMemory16:
                case IR::Opcode::A64ReadMemory32:
                case IR::Opcode::A64ReadMemory64:
                case IR::Opcode::A64ReadMemory128:
                case IR::Opcode::A64WriteMemory8:
                case IR::Opcode::A64WriteMemory16:
                case IR::Opcode::A64WriteMemory32:
                case IR::Opcode::A64WriteMemory64:
                case IR::Opcode::A64WriteMemory128: return true;
                default: return false;
                }
            });
        const auto* check = std::get_if<IR::Term::CheckBit>(&block.terminal);
        const auto* conditional = std::get_if<IR::Term::If>(&block.terminal);
        const auto* leaf = std::get_if<IR::Term::LeafTerminal>(&block.terminal);
        const auto* link = leaf ? std::get_if<IR::Term::LinkBlock>(leaf) : nullptr;
        const auto* fast_link = leaf ? std::get_if<IR::Term::LinkBlockFast>(leaf) : nullptr;
        const auto* exit = check ? std::get_if<IR::Term::LinkBlock>(&check->then_) : nullptr;
        const auto* loop_exit = check ? std::get_if<IR::Term::LinkBlock>(&check->else_) : nullptr;
        const auto* then_exit = conditional ? std::get_if<IR::Term::LinkBlock>(&conditional->then_) : nullptr;
        const auto* else_exit = conditional ? std::get_if<IR::Term::LinkBlock>(&conditional->else_) : nullptr;
        const bool then_self_loop = exit && A64::LocationDescriptor{exit->next}.PC() == A64::LocationDescriptor{block.Location()}.PC();
        const bool else_self_loop = loop_exit && A64::LocationDescriptor{loop_exit->next}.PC() == A64::LocationDescriptor{block.Location()}.PC();
        const bool self_loop = then_self_loop || else_self_loop;

        const auto preparation_start = std::chrono::steady_clock::now();
        if (session) {
            jit = session->jit;
        } else {
            if (LLVMInitializeNativeTarget() || LLVMInitializeNativeAsmPrinter()) {
                throw std::runtime_error{"LLVM native target unavailable"};
            }
            CheckLLVM(LLVMOrcCreateLLJIT(&jit, nullptr));
        }
        const std::string symbol = session ? "a64_integer_loop_" + std::to_string(session->next_symbol++)
                                           : "a64_integer_loop";
        LLVMModuleRef module = nullptr;
        LLVMBuilderRef builder = nullptr;
        try {
            LLVMContextRef ctx = LLVMContextCreate();
            context = LLVMOrcCreateNewThreadSafeContextFromLLVMContext(ctx);
            module = LLVMModuleCreateWithNameInContext("a64_integer_loop", ctx);
            builder = LLVMCreateBuilderInContext(ctx);
            LLVMSetTarget(module, LLVMOrcLLJITGetTripleString(jit));
            LLVMSetDataLayout(module, LLVMOrcLLJITGetDataLayoutStr(jit));
            const auto i64 = LLVMInt64TypeInContext(ctx);
            const auto i128 = LLVMInt128TypeInContext(ctx);
            const auto i32 = LLVMInt32TypeInContext(ctx);
            const auto i16 = LLVMInt16TypeInContext(ctx);
            const auto i8 = LLVMInt8TypeInContext(ctx);
            const auto i1 = LLVMInt1TypeInContext(ctx);
            const auto pointer = LLVMPointerTypeInContext(ctx, 0);
            LLVMTypeRef params[] = {pointer};
            auto* signature = LLVMFunctionType(LLVMVoidTypeInContext(ctx), params, 1, 0);
            auto* function = LLVMAddFunction(module, symbol.c_str(), signature);
            const auto strictfp_kind = LLVMGetEnumAttributeKindForName("strictfp", 8);
            auto* strictfp = LLVMCreateEnumAttribute(ctx, strictfp_kind, 0);
            if (has_fp_arithmetic) {
                LLVMAddAttributeAtIndex(function, LLVMAttributeFunctionIndex, strictfp);
            }
            auto* state = LLVMGetParam(function, 0);
            auto* entry = LLVMAppendBasicBlockInContext(ctx, function, "entry");
            auto* header = self_loop ? LLVMAppendBasicBlockInContext(ctx, function, "header") : nullptr;
            auto* body = LLVMAppendBasicBlockInContext(ctx, function, "body");
            auto* exhausted = self_loop ? LLVMAppendBasicBlockInContext(ctx, function, "exhausted") : nullptr;
            auto* completed = self_loop ? LLVMAppendBasicBlockInContext(ctx, function, "completed") : nullptr;

            auto slot = [&](std::uint64_t index) {
                auto* offset = LLVMConstInt(i64, index, 0);
                return LLVMBuildGEP2(builder, i64, state, &offset, 1, "slot");
            };
            LLVMPositionBuilderAtEnd(builder, entry);
            auto* pc_slot = slot(31);
            auto* tick_slot = slot(32);
            auto* consumed_cycles_slot = slot(107);
            auto* nzcv_slot = slot(33);
            auto* sp_slot = slot(36);
            auto* fpsr_slot = slot(102);
            auto* fpcr_slot = slot(103);
            auto* vector_read_slot = LLVMBuildAlloca(builder, i128, "vector_read_buffer");
            LLVMBuildBr(builder, body);
            LLVMPositionBuilderAtEnd(builder, body);
            auto* remaining = LLVMBuildLoad2(builder, i64, tick_slot, "remaining");
            std::unordered_map<const IR::Inst*, LLVMValueRef> values;
            auto resolve = [&](IR::Value arg, LLVMTypeRef type) -> LLVMValueRef {
                if (arg.IsImmediate()) {
                    return LLVMConstInt(type, arg.GetImmediateAsU64(), 0);
                }
                return values.at(arg.GetInstRecursive());
            };
            auto mapped_access = [&](LLVMValueRef address, std::uint64_t width) {
                auto* base = LLVMBuildLoad2(builder, pointer, slot(108), "mapped_base");
                auto* start = LLVMBuildLoad2(builder, i64, slot(109), "mapped_start");
                auto* size = LLVMBuildLoad2(builder, i64, slot(110), "mapped_size");
                auto* offset = LLVMBuildSub(builder, address, start, "mapped_offset");
                auto* enough = LLVMBuildICmp(builder, LLVMIntUGE, size, LLVMConstInt(i64, width, 0), "mapped_size_ok");
                auto* in_range = LLVMBuildICmp(builder, LLVMIntULE, offset,
                    LLVMBuildSub(builder, size, LLVMConstInt(i64, width, 0), "mapped_last"), "mapped_in_range");
                auto* after_start = LLVMBuildICmp(builder, LLVMIntUGE, address, start, "mapped_after_start");
                auto* has_base = LLVMBuildICmp(builder, LLVMIntNE, LLVMBuildPtrToInt(builder, base, i64, "mapped_base_bits"),
                    LLVMConstInt(i64, 0, 0), "mapped_has_base");
                auto* eligible = LLVMBuildAnd(builder, has_base,
                    LLVMBuildAnd(builder, after_start, LLVMBuildAnd(builder, enough, in_range, "mapped_span"), "mapped_address"),
                    "mapped_eligible");
                auto* data = LLVMBuildGEP2(builder, i8, base, &offset, 1, "mapped_data");
                return std::pair{eligible, data};
            };
            auto check_abort = [&](const IR::Inst& inst) {
                if (!check_memory_abort) return;
                auto* aborted = LLVMBuildLoad2(builder, i64, slot(111), "memory_aborted");
                auto* fault = LLVMAppendBasicBlockInContext(ctx, function, "memory_fault");
                auto* resume = LLVMAppendBasicBlockInContext(ctx, function, "memory_resume");
                LLVMBuildCondBr(builder, LLVMBuildICmp(builder, LLVMIntNE, aborted,
                    LLVMConstInt(i64, 0, 0), "has_memory_abort"), fault, resume);
                LLVMPositionBuilderAtEnd(builder, fault);
                const A64::LocationDescriptor location{IR::LocationDescriptor{inst.GetArg(0).GetU64()}};
                LLVMBuildStore(builder, LLVMConstInt(i64, location.PC(), 0), pc_slot);
                LLVMBuildRetVoid(builder);
                LLVMPositionBuilderAtEnd(builder, resume);
            };
            auto vector_load = [&](std::size_t reg, bool full) -> LLVMValueRef {
                auto* low = LLVMBuildLoad2(builder, i64, slot(38 + 2 * reg), "vector_low");
                auto* result = LLVMBuildZExt(builder, low, i128, "vector_low128");
                if (full) {
                    auto* high = LLVMBuildLoad2(builder, i64, slot(39 + 2 * reg), "vector_high");
                    result = LLVMBuildOr(builder, result,
                        LLVMBuildShl(builder, LLVMBuildZExt(builder, high, i128, "vector_high128"),
                                     LLVMConstInt(i128, 64, 0), "upper_lane"), "vector128");
                }
                return result;
            };
            auto vector_store = [&](std::size_t reg, LLVMValueRef value, bool full) {
                LLVMBuildStore(builder, LLVMBuildTrunc(builder, value, i64, "stored_low"), slot(38 + 2 * reg));
                auto* high = full ? LLVMBuildTrunc(builder,
                    LLVMBuildLShr(builder, value, LLVMConstInt(i128, 64, 0), "stored_upper"), i64, "stored_high") :
                    LLVMConstInt(i64, 0, 0);
                LLVMBuildStore(builder, high, slot(39 + 2 * reg));
            };
            auto shift = [&](LLVMValueRef input, LLVMValueRef amount, LLVMTypeRef type,
                             std::uint64_t width, bool right, bool masked) -> LLVMValueRef {
                auto* extended = LLVMBuildZExt(builder, amount, type, "shift_amount");
                auto* safe_amount = LLVMBuildAnd(builder, extended,
                                                LLVMConstInt(type, width - 1, 0), "safe_amount");
                auto* shifted = right ? LLVMBuildLShr(builder, input, safe_amount, "shift_right") :
                                        LLVMBuildShl(builder, input, safe_amount, "shift_left");
                if (masked) return shifted;
                auto* in_range = LLVMBuildICmp(builder, LLVMIntULT, extended,
                                               LLVMConstInt(type, width, 0), "shift_in_range");
                return LLVMBuildSelect(builder, in_range, shifted, LLVMConstInt(type, 0, 0), "shift_result");
            };
            auto condition_for = [&](IR::Cond cond) -> LLVMValueRef {
                auto* flags = LLVMBuildLoad2(builder, i64, nzcv_slot, "flags");
                auto bit = [&](unsigned index) {
                    return LLVMBuildICmp(builder, LLVMIntNE,
                        LLVMBuildAnd(builder, flags, LLVMConstInt(i64, std::uint64_t{1} << index, 0), "flag"),
                        LLVMConstInt(i64, 0, 0), "flag_set");
                };
                auto* n = bit(31);
                auto* z = bit(30);
                auto* c = bit(29);
                auto* v = bit(28);
                auto* not_z = LLVMBuildNot(builder, z, "not_z");
                auto* same_sign = LLVMBuildICmp(builder, LLVMIntEQ, n, v, "same_sign");
                switch (cond) {
                case IR::Cond::EQ: return z;
                case IR::Cond::NE: return not_z;
                case IR::Cond::CS: return c;
                case IR::Cond::CC: return LLVMBuildNot(builder, c, "not_c");
                case IR::Cond::MI: return n;
                case IR::Cond::PL: return LLVMBuildNot(builder, n, "not_n");
                case IR::Cond::VS: return v;
                case IR::Cond::VC: return LLVMBuildNot(builder, v, "not_v");
                case IR::Cond::HI: return LLVMBuildAnd(builder, c, not_z, "hi");
                case IR::Cond::LS: return LLVMBuildOr(builder, LLVMBuildNot(builder, c, "not_c"), z, "ls");
                case IR::Cond::GE: return same_sign;
                case IR::Cond::LT: return LLVMBuildNot(builder, same_sign, "lt");
                case IR::Cond::GT: return LLVMBuildAnd(builder, not_z, same_sign, "gt");
                case IR::Cond::LE: return LLVMBuildOr(builder, z, LLVMBuildNot(builder, same_sign, "lt"), "le");
                case IR::Cond::AL:
                case IR::Cond::NV: return LLVMConstInt(i1, 1, 0);
                }
                throw std::runtime_error{"unsupported condition"};
            };
            LLVMValueRef check_bit = nullptr;
            for (const auto& inst : block.instructions) {
                LLVMValueRef value = nullptr;
                switch (inst.GetOpcode()) {
                case IR::Opcode::A64GetX: {
                    auto* address = slot(static_cast<std::size_t>(inst.GetArg(0).GetA64RegRef()));
                    value = LLVMBuildLoad2(builder, i64, address, "get_x");
                    break;
                }
                case IR::Opcode::A64GetW: {
                    auto* address = slot(static_cast<std::size_t>(inst.GetArg(0).GetA64RegRef()));
                    value = LLVMBuildTrunc(builder, LLVMBuildLoad2(builder, i64, address, "get_x"), i32, "get_w");
                    break;
                }
                case IR::Opcode::A64GetSP:
                    value = LLVMBuildLoad2(builder, i64, sp_slot, "get_sp");
                    break;
                case IR::Opcode::A64GetS:
                case IR::Opcode::A64GetD:
                case IR::Opcode::A64GetQ:
                    value = vector_load(static_cast<std::size_t>(inst.GetArg(0).GetA64VecRef()),
                                        inst.GetOpcode() == IR::Opcode::A64GetQ);
                    if (inst.GetOpcode() == IR::Opcode::A64GetS) {
                        value = LLVMBuildZExt(builder, LLVMBuildTrunc(builder, value, i32, "scalar_word"),
                                             i128, "get_s");
                    }
                    break;
                case IR::Opcode::A64SetS:
                case IR::Opcode::A64SetD:
                case IR::Opcode::A64SetQ:
                    if (inst.GetOpcode() == IR::Opcode::A64SetS) {
                        auto* scalar = resolve(inst.GetArg(1), i128);
                        vector_store(static_cast<std::size_t>(inst.GetArg(0).GetA64VecRef()),
                            LLVMBuildZExt(builder, LLVMBuildTrunc(builder, scalar, i32, "set_s_low"), i128, "set_s"), false);
                    } else {
                        vector_store(static_cast<std::size_t>(inst.GetArg(0).GetA64VecRef()),
                                     resolve(inst.GetArg(1), i128), inst.GetOpcode() == IR::Opcode::A64SetQ);
                    }
                    break;
                case IR::Opcode::A64SetSP:
                    LLVMBuildStore(builder, resolve(inst.GetArg(0), i64), sp_slot);
                    break;
                case IR::Opcode::A64SetPC:
                    LLVMBuildStore(builder, resolve(inst.GetArg(0), i64), pc_slot);
                    break;
                case IR::Opcode::A64CallSupervisor:
                    LLVMBuildStore(builder, resolve(inst.GetArg(0), i64), slot(112));
                    break;
                case IR::Opcode::PushRSB:
                    break; // Guest-visible call state is in X30; the return stack is a JIT hint.
                case IR::Opcode::A64ReadMemory8:
                case IR::Opcode::A64ReadMemory16:
                case IR::Opcode::A64ReadMemory32:
                case IR::Opcode::A64ReadMemory64: {
                    const bool ordered = inst.GetOpcode() == IR::Opcode::A64ReadMemory32 &&
                                         inst.GetArg(2).GetAccType() == IR::AccType::ORDERED;
                    const auto width = inst.GetOpcode() == IR::Opcode::A64ReadMemory8 ? 1ULL :
                                       inst.GetOpcode() == IR::Opcode::A64ReadMemory16 ? 2ULL :
                                       inst.GetOpcode() == IR::Opcode::A64ReadMemory32 ? 4ULL : 8ULL;
                    LLVMTypeRef read_params[] = {pointer, i64, i64};
                    auto* read_type = LLVMFunctionType(i64, read_params, 3, 0);
                    auto* address = resolve(inst.GetArg(1), i64);
                    auto call_read = [&] {
                        auto* callback = LLVMBuildLoad2(builder, pointer, slot(35), "read_callback");
                        LLVMValueRef args[] = {
                            LLVMBuildLoad2(builder, pointer, slot(34), "memory_context"),
                            address, LLVMConstInt(i64, width, 0),
                        };
                        return LLVMBuildCall2(builder, read_type, callback, args, 3, "read_memory");
                    };
                    LLVMValueRef result;
                    if (ordered) LLVMBuildFence(builder, LLVMAtomicOrderingSequentiallyConsistent, 0, "");
                    if (mapped_memory && !ordered) {
                        auto [eligible, data] = mapped_access(address, width);
                        auto* mapped = LLVMAppendBasicBlockInContext(ctx, function, "mapped_read");
                        auto* fallback = LLVMAppendBasicBlockInContext(ctx, function, "callback_read");
                        auto* joined = LLVMAppendBasicBlockInContext(ctx, function, "read_joined");
                        LLVMBuildCondBr(builder, eligible, mapped, fallback);
                        LLVMPositionBuilderAtEnd(builder, mapped);
                        auto* access_type = width == 1 ? i8 : width == 2 ? i16 : width == 4 ? i32 : i64;
                        auto* loaded = LLVMBuildLoad2(builder, access_type, data, "mapped_value");
                        LLVMSetAlignment(loaded, 1);
                        auto* mapped_value = width == 8 ? loaded : LLVMBuildZExt(builder, loaded, i64, "mapped_extended");
                        LLVMBuildBr(builder, joined);
                        LLVMPositionBuilderAtEnd(builder, fallback);
                        auto* callback_value = call_read();
                        LLVMBuildBr(builder, joined);
                        LLVMPositionBuilderAtEnd(builder, joined);
                        result = LLVMBuildPhi(builder, i64, "read_value");
                        LLVMValueRef incoming[] = {mapped_value, callback_value};
                        LLVMBasicBlockRef blocks[] = {mapped, fallback};
                        LLVMAddIncoming(result, incoming, blocks, 2);
                    } else {
                        result = call_read();
                    }
                    value = inst.GetOpcode() == IR::Opcode::A64ReadMemory8 ? LLVMBuildTrunc(builder, result, i8, "byte") :
                            inst.GetOpcode() == IR::Opcode::A64ReadMemory16 ? LLVMBuildTrunc(builder, result, i16, "half") :
                            inst.GetOpcode() == IR::Opcode::A64ReadMemory32 ? LLVMBuildTrunc(builder, result, i32, "word") : result;
                    check_abort(inst);
                    break;
                }
                case IR::Opcode::A64ReadMemory128: {
                    LLVMTypeRef params[] = {pointer, i64, pointer};
                    auto* callback_type = LLVMFunctionType(LLVMVoidTypeInContext(ctx), params, 3, 0);
                    auto* callback = LLVMBuildLoad2(builder, pointer, slot(104), "read128_callback");
                    LLVMValueRef args[] = {
                        LLVMBuildLoad2(builder, pointer, slot(34), "memory_context"),
                        resolve(inst.GetArg(1), i64), vector_read_slot,
                    };
                    LLVMBuildCall2(builder, callback_type, callback, args, 3, "");
                    value = LLVMBuildLoad2(builder, i128, vector_read_slot, "read_vector");
                    check_abort(inst);
                    break;
                }
                case IR::Opcode::ZeroExtendByteToWord:
                    value = LLVMBuildZExt(builder, resolve(inst.GetArg(0), i8), i32, "byte_to_word");
                    break;
                case IR::Opcode::ZeroExtendByteToLong:
                    value = LLVMBuildZExt(builder, resolve(inst.GetArg(0), i8), i64, "byte_to_long");
                    break;
                case IR::Opcode::ZeroExtendHalfToWord:
                    value = LLVMBuildZExt(builder, resolve(inst.GetArg(0), i16), i32, "half_to_word");
                    break;
                case IR::Opcode::ZeroExtendHalfToLong:
                    value = LLVMBuildZExt(builder, resolve(inst.GetArg(0), i16), i64, "half_to_long");
                    break;
                case IR::Opcode::ZeroExtendWordToLong:
                    value = LLVMBuildZExt(builder, resolve(inst.GetArg(0), i32), i64, "word_to_long");
                    break;
                case IR::Opcode::Pack2x32To1x64: {
                    auto* low = LLVMBuildZExt(builder, resolve(inst.GetArg(0), i32), i64, "pack_low");
                    auto* high = LLVMBuildZExt(builder, resolve(inst.GetArg(1), i32), i64, "pack_high");
                    value = LLVMBuildOr(builder, low,
                        LLVMBuildShl(builder, high, LLVMConstInt(i64, 32, 0), "pack_high_shifted"), "packed_words");
                    break;
                }
                case IR::Opcode::ZeroExtendLongToQuad:
                    value = LLVMBuildZExt(builder, resolve(inst.GetArg(0), i64), i128, "long_to_quad");
                    break;
                case IR::Opcode::VectorZeroUpper:
                case IR::Opcode::VectorZeroExtend64:
                    value = LLVMBuildZExt(builder, LLVMBuildTrunc(builder, resolve(inst.GetArg(0), i128), i64, "lower_lane"),
                                         i128, "zero_upper");
                    break;
                case IR::Opcode::VectorZeroExtend32: {
                    auto* words = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), LLVMVectorType(i32, 4), "source_words");
                    auto* result = LLVMGetUndef(LLVMVectorType(i64, 2));
                    for (unsigned index = 0; index < 2; ++index) {
                        auto* word = LLVMBuildExtractElement(builder, words, LLVMConstInt(i32, index, 0), "source_word");
                        result = LLVMBuildInsertElement(builder, result, LLVMBuildZExt(builder, word, i64, "extended_word"),
                            LLVMConstInt(i32, index, 0), "extended_lane");
                    }
                    value = LLVMBuildBitCast(builder, result, i128, "extended_vector");
                    break;
                }
                case IR::Opcode::VectorZeroExtend16: {
                    auto* halves = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), LLVMVectorType(i16, 8), "source_halves");
                    auto* result = LLVMGetUndef(LLVMVectorType(i32, 4));
                    for (unsigned index = 0; index < 4; ++index) {
                        auto* half = LLVMBuildExtractElement(builder, halves, LLVMConstInt(i32, index, 0), "source_half");
                        result = LLVMBuildInsertElement(builder, result, LLVMBuildZExt(builder, half, i32, "extended_half"),
                            LLVMConstInt(i32, index, 0), "extended_lane");
                    }
                    value = LLVMBuildBitCast(builder, result, i128, "extended_half_vector");
                    break;
                }
                case IR::Opcode::VectorZeroExtend8: {
                    auto* bytes = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), LLVMVectorType(i8, 16), "source_bytes");
                    auto* result = LLVMGetUndef(LLVMVectorType(i16, 8));
                    for (unsigned index = 0; index < 8; ++index) {
                        auto* byte = LLVMBuildExtractElement(builder, bytes, LLVMConstInt(i32, index, 0), "source_byte");
                        result = LLVMBuildInsertElement(builder, result, LLVMBuildZExt(builder, byte, i16, "extended_byte"),
                            LLVMConstInt(i32, index, 0), "extended_lane");
                    }
                    value = LLVMBuildBitCast(builder, result, i128, "extended_byte_vector");
                    break;
                }
                case IR::Opcode::ZeroVector:
                    value = LLVMConstInt(i128, 0, 0);
                    break;
                case IR::Opcode::VectorAnd:
                case IR::Opcode::VectorEor:
                case IR::Opcode::VectorOr: {
                    auto* lhs = resolve(inst.GetArg(0), i128);
                    auto* rhs = resolve(inst.GetArg(1), i128);
                    if (inst.GetOpcode() == IR::Opcode::VectorAnd) {
                        value = LLVMBuildAnd(builder, lhs, rhs, "vector_and");
                    } else if (inst.GetOpcode() == IR::Opcode::VectorEor) {
                        value = LLVMBuildXor(builder, lhs, rhs, "vector_eor");
                    } else {
                        value = LLVMBuildOr(builder, lhs, rhs, "vector_or");
                    }
                    break;
                }
                case IR::Opcode::VectorNot:
                    value = LLVMBuildNot(builder, resolve(inst.GetArg(0), i128), "vector_not");
                    break;
                case IR::Opcode::VectorAbs16: {
                    auto* lanes = LLVMVectorType(i16, 8);
                    auto* input = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), lanes, "abs_half_input");
                    auto* zero = LLVMConstNull(lanes);
                    auto* negative = LLVMBuildICmp(builder, LLVMIntSLT, input, zero, "negative_halves");
                    auto* negated = LLVMBuildSub(builder, zero, input, "negated_halves");
                    value = LLVMBuildBitCast(builder, LLVMBuildSelect(builder, negative, negated, input, "abs_halves"),
                        i128, "abs_half_vector");
                    break;
                }
                case IR::Opcode::VectorEqual16: {
                    auto* lanes = LLVMVectorType(i16, 8);
                    auto* lhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), lanes, "equal_lhs");
                    auto* rhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(1), i128), lanes, "equal_rhs");
                    auto* equal = LLVMBuildICmp(builder, LLVMIntEQ, lhs, rhs, "equal_half_lanes");
                    value = LLVMBuildBitCast(builder, LLVMBuildSExt(builder, equal, lanes, "equal_masks"), i128, "equal_vector");
                    break;
                }
                case IR::Opcode::VectorEqual8: {
                    auto* lanes = LLVMVectorType(i8, 16);
                    auto* lhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), lanes, "equal_byte_lhs");
                    auto* rhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(1), i128), lanes, "equal_byte_rhs");
                    auto* equal = LLVMBuildICmp(builder, LLVMIntEQ, lhs, rhs, "equal_byte_lanes");
                    value = LLVMBuildBitCast(builder, LLVMBuildSExt(builder, equal, lanes, "equal_byte_masks"), i128,
                        "equal_byte_vector");
                    break;
                }
                case IR::Opcode::VectorEqual32: {
                    auto* lanes = LLVMVectorType(i32, 4);
                    auto* lhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), lanes, "equal_word_lhs");
                    auto* rhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(1), i128), lanes, "equal_word_rhs");
                    auto* equal = LLVMBuildICmp(builder, LLVMIntEQ, lhs, rhs, "equal_word_lanes");
                    value = LLVMBuildBitCast(builder, LLVMBuildSExt(builder, equal, lanes, "equal_word_masks"),
                        i128, "equal_word_vector");
                    break;
                }
                case IR::Opcode::VectorEqual64:
                case IR::Opcode::VectorGreaterS16: {
                    const bool half = inst.GetOpcode() == IR::Opcode::VectorGreaterS16;
                    auto* lanes = LLVMVectorType(half ? i16 : i64, half ? 8 : 2);
                    auto* lhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), lanes, "compare_lhs");
                    auto* rhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(1), i128), lanes, "compare_rhs");
                    auto* compared = LLVMBuildICmp(builder, half ? LLVMIntSGT : LLVMIntEQ, lhs, rhs, "compared_lanes");
                    value = LLVMBuildBitCast(builder, LLVMBuildSExt(builder, compared, lanes, "compare_masks"),
                        i128, "compare_vector");
                    break;
                }
                case IR::Opcode::VectorMaxU8: {
                    auto* lanes = LLVMVectorType(i8, 16);
                    auto* lhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), lanes, "max_byte_lhs");
                    auto* rhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(1), i128), lanes, "max_byte_rhs");
                    auto* choose_lhs = LLVMBuildICmp(builder, LLVMIntUGE, lhs, rhs, "max_byte_choice");
                    value = LLVMBuildBitCast(builder, LLVMBuildSelect(builder, choose_lhs, lhs, rhs, "max_bytes"),
                        i128, "max_byte_vector");
                    break;
                }
                case IR::Opcode::VectorMinS32:
                case IR::Opcode::VectorMaxS32:
                case IR::Opcode::VectorMaxU32:
                case IR::Opcode::VectorMinU32: {
                    auto* lanes = LLVMVectorType(i32, 4);
                    auto* lhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), lanes, "word_lhs");
                    auto* rhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(1), i128), lanes, "word_rhs");
                    const auto predicate = inst.GetOpcode() == IR::Opcode::VectorMinS32 ? LLVMIntSLE :
                        inst.GetOpcode() == IR::Opcode::VectorMaxS32 ? LLVMIntSGE :
                        inst.GetOpcode() == IR::Opcode::VectorMinU32 ? LLVMIntULE : LLVMIntUGE;
                    auto* choose_lhs = LLVMBuildICmp(builder, predicate, lhs, rhs, "chosen_word_lanes");
                    value = LLVMBuildBitCast(builder, LLVMBuildSelect(builder, choose_lhs, lhs, rhs, "selected_word_lanes"),
                        i128, "selected_word_vector");
                    break;
                }
                case IR::Opcode::VectorDeinterleaveEven8:
                case IR::Opcode::VectorDeinterleaveEven16:
                case IR::Opcode::VectorDeinterleaveEven32:
                case IR::Opcode::VectorDeinterleaveEven64:
                case IR::Opcode::VectorInterleaveUpper8:
                case IR::Opcode::VectorInterleaveUpper16:
                case IR::Opcode::VectorInterleaveUpper32:
                case IR::Opcode::VectorInterleaveLower8:
                case IR::Opcode::VectorInterleaveLower16:
                case IR::Opcode::VectorInterleaveLower32:
                case IR::Opcode::VectorInterleaveLower64: {
                    const bool deinterleave = inst.GetOpcode() == IR::Opcode::VectorDeinterleaveEven8 ||
                                              inst.GetOpcode() == IR::Opcode::VectorDeinterleaveEven16 ||
                                              inst.GetOpcode() == IR::Opcode::VectorDeinterleaveEven32 ||
                                              inst.GetOpcode() == IR::Opcode::VectorDeinterleaveEven64;
                    const bool upper = inst.GetOpcode() == IR::Opcode::VectorInterleaveUpper8 ||
                                       inst.GetOpcode() == IR::Opcode::VectorInterleaveUpper16 ||
                                       inst.GetOpcode() == IR::Opcode::VectorInterleaveUpper32;
                    const bool half_lanes = inst.GetOpcode() == IR::Opcode::VectorDeinterleaveEven16 ||
                                            inst.GetOpcode() == IR::Opcode::VectorInterleaveUpper16 ||
                                            inst.GetOpcode() == IR::Opcode::VectorInterleaveLower16;
                    const bool word_lanes = inst.GetOpcode() == IR::Opcode::VectorDeinterleaveEven32 ||
                                            inst.GetOpcode() == IR::Opcode::VectorInterleaveUpper32 ||
                                            inst.GetOpcode() == IR::Opcode::VectorInterleaveLower32;
                    const bool long_lanes = inst.GetOpcode() == IR::Opcode::VectorDeinterleaveEven64 ||
                                            inst.GetOpcode() == IR::Opcode::VectorInterleaveLower64;
                    const unsigned count = long_lanes ? 2 : word_lanes ? 4 : half_lanes ? 8 : 16;
                    auto* lanes = LLVMVectorType(long_lanes ? i64 : word_lanes ? i32 : half_lanes ? i16 : i8, count);
                    auto* lhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), lanes, "shuffle_lhs");
                    auto* rhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(1), i128), lanes, "shuffle_rhs");
                    LLVMValueRef indices[16];
                    for (unsigned index = 0; index < count; ++index) {
                        const unsigned source = deinterleave ?
                            (index < count / 2 ? index * 2 : count + (index - count / 2) * 2) :
                            (index % 2 ? count + (upper ? count / 2 : 0) + index / 2 :
                                         (upper ? count / 2 : 0) + index / 2);
                        indices[index] = LLVMConstInt(i32, source, 0);
                    }
                    auto* shuffled = LLVMBuildShuffleVector(builder, lhs, rhs,
                        LLVMConstVector(indices, count), "shuffled_lanes");
                    value = LLVMBuildBitCast(builder, shuffled, i128, "shuffled_vector");
                    break;
                }
                case IR::Opcode::VectorLogicalShiftRight16:
                case IR::Opcode::VectorLogicalShiftLeft16: {
                    auto* lanes = LLVMVectorType(i16, 8);
                    auto* input = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), lanes, "half_lanes");
                    const auto amount = inst.GetArg(1).GetImmediateAsU64();
                    if (amount >= 16) {
                        value = LLVMConstNull(i128);
                    } else {
                        LLVMValueRef shifts[8];
                        for (auto& shift : shifts) shift = LLVMConstInt(i16, amount, 0);
                        auto* shifted = inst.GetOpcode() == IR::Opcode::VectorLogicalShiftRight16 ?
                            LLVMBuildLShr(builder, input, LLVMConstVector(shifts, 8), "shift_half_lanes_right") :
                            LLVMBuildShl(builder, input, LLVMConstVector(shifts, 8), "shift_half_lanes_left");
                        value = LLVMBuildBitCast(builder, shifted, i128, "shift_half_vector");
                    }
                    break;
                }
                case IR::Opcode::VectorArithmeticShiftRight32: {
                    auto* lanes = LLVMVectorType(i32, 4);
                    auto* input = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), lanes, "signed_word_lanes");
                    const auto amount = (std::min)(inst.GetArg(1).GetImmediateAsU64(), std::uint64_t{31});
                    LLVMValueRef shifts[4];
                    for (auto& shift : shifts) shift = LLVMConstInt(i32, amount, 0);
                    value = LLVMBuildBitCast(builder,
                        LLVMBuildAShr(builder, input, LLVMConstVector(shifts, 4), "shift_signed_word_lanes"),
                        i128, "shift_signed_word_vector");
                    break;
                }
                case IR::Opcode::VectorLogicalShiftRight64:
                case IR::Opcode::VectorLogicalShiftLeft64: {
                    auto* lanes = LLVMVectorType(i64, 2);
                    auto* input = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), lanes, "long_lanes");
                    const auto amount = inst.GetArg(1).GetImmediateAsU64();
                    LLVMValueRef result;
                    if (amount >= 64) {
                        result = LLVMConstNull(lanes);
                    } else {
                        LLVMValueRef shifts[] = {LLVMConstInt(i64, amount, 0), LLVMConstInt(i64, amount, 0)};
                        result = inst.GetOpcode() == IR::Opcode::VectorLogicalShiftRight64 ?
                            LLVMBuildLShr(builder, input, LLVMConstVector(shifts, 2), "shift_long_lanes_right") :
                            LLVMBuildShl(builder, input, LLVMConstVector(shifts, 2), "shift_long_lanes_left");
                    }
                    value = LLVMBuildBitCast(builder, result, i128, "shift_long_vector");
                    break;
                }
                case IR::Opcode::VectorAdd32:
                case IR::Opcode::VectorSub32:
                case IR::Opcode::VectorMultiply32:
                case IR::Opcode::VectorLogicalShiftRight32:
                case IR::Opcode::VectorLogicalShiftLeft32: {
                    auto* lanes = LLVMVectorType(i32, 4);
                    auto* input = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), lanes, "word_lanes");
                    LLVMValueRef result;
                    if (inst.GetOpcode() == IR::Opcode::VectorLogicalShiftRight32 ||
                        inst.GetOpcode() == IR::Opcode::VectorLogicalShiftLeft32) {
                        const auto amount = inst.GetArg(1).GetImmediateAsU64();
                        if (amount >= 32) {
                            result = LLVMConstNull(lanes);
                        } else {
                            LLVMValueRef shifts[] = {LLVMConstInt(i32, amount, 0), LLVMConstInt(i32, amount, 0),
                                                     LLVMConstInt(i32, amount, 0), LLVMConstInt(i32, amount, 0)};
                            result = inst.GetOpcode() == IR::Opcode::VectorLogicalShiftRight32 ?
                                LLVMBuildLShr(builder, input, LLVMConstVector(shifts, 4), "shift_word_lanes_right") :
                                LLVMBuildShl(builder, input, LLVMConstVector(shifts, 4), "shift_word_lanes_left");
                        }
                    } else {
                        auto* rhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(1), i128), lanes, "word_rhs");
                        result = inst.GetOpcode() == IR::Opcode::VectorAdd32 ?
                            LLVMBuildAdd(builder, input, rhs, "add_word_lanes") :
                            inst.GetOpcode() == IR::Opcode::VectorSub32 ?
                            LLVMBuildSub(builder, input, rhs, "subtract_word_lanes") :
                            LLVMBuildMul(builder, input, rhs, "multiply_word_lanes");
                    }
                    value = LLVMBuildBitCast(builder, result, i128, "word_vector");
                    break;
                }
                case IR::Opcode::VectorSub8: {
                    auto* lanes = LLVMVectorType(i8, 16);
                    auto* lhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), lanes, "subtract_byte_lhs");
                    auto* rhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(1), i128), lanes, "subtract_byte_rhs");
                    value = LLVMBuildBitCast(builder, LLVMBuildSub(builder, lhs, rhs, "subtract_byte_lanes"),
                                             i128, "subtract_byte_vector");
                    break;
                }
                case IR::Opcode::VectorReduceAdd32: {
                    auto* lanes = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128),
                        LLVMVectorType(i32, 4), "reduce_word_lanes");
                    auto* sum = LLVMConstInt(i32, 0, 0);
                    for (unsigned index = 0; index < 4; ++index) {
                        sum = LLVMBuildAdd(builder, sum,
                            LLVMBuildExtractElement(builder, lanes, LLVMConstInt(i32, index, 0), "reduce_word"),
                            "reduce_word_sum");
                    }
                    value = LLVMBuildZExt(builder, sum, i128, "reduce_word_scalar");
                    break;
                }
                case IR::Opcode::VectorLogicalVShift8:
                case IR::Opcode::VectorLogicalVShift16:
                case IR::Opcode::VectorLogicalVShift32:
                case IR::Opcode::VectorLogicalVShift64: {
                    const unsigned bits = inst.GetOpcode() == IR::Opcode::VectorLogicalVShift8 ? 8 :
                                          inst.GetOpcode() == IR::Opcode::VectorLogicalVShift16 ? 16 :
                                          inst.GetOpcode() == IR::Opcode::VectorLogicalVShift32 ? 32 : 64;
                    const unsigned count = 128 / bits;
                    auto* lane_type = bits == 8 ? i8 : bits == 16 ? i16 : bits == 32 ? i32 : i64;
                    auto* lanes = LLVMVectorType(lane_type, count);
                    auto* bytes = LLVMVectorType(i8, count);
                    auto* input = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), lanes, "vshift_words");
                    auto* counts = LLVMBuildBitCast(builder, resolve(inst.GetArg(1), i128), lanes, "vshift_counts");
                    auto* arithmetic_lanes = LLVMVectorType(bits == 8 ? i16 : lane_type, count);
                    auto* signed_counts = LLVMBuildSExt(builder,
                        bits == 8 ? counts : LLVMBuildTrunc(builder, counts, bytes, "vshift_low_bytes"),
                        arithmetic_lanes, "vshift_signed_counts");
                    LLVMValueRef widths[16], masks[16];
                    for (unsigned index = 0; index < count; ++index) {
                        widths[index] = LLVMConstInt(bits == 8 ? i16 : lane_type, bits, 0);
                        masks[index] = LLVMConstInt(bits == 8 ? i16 : lane_type, bits - 1, 0);
                    }
                    auto* zero = LLVMConstNull(arithmetic_lanes);
                    auto* negative = LLVMBuildICmp(builder, LLVMIntSLT, signed_counts, zero, "vshift_negative");
                    auto* magnitude = LLVMBuildSelect(builder, negative,
                        LLVMBuildNeg(builder, signed_counts, "vshift_negated"), signed_counts, "vshift_magnitude");
                    auto* amount = LLVMBuildAnd(builder, magnitude, LLVMConstVector(masks, count), "vshift_safe_amount");
                    if (bits == 8) amount = LLVMBuildTrunc(builder, amount, lanes, "vshift_byte_amount");
                    auto* left = LLVMBuildShl(builder, input, amount, "vshift_left");
                    auto* right = LLVMBuildLShr(builder, input, amount, "vshift_right");
                    auto* shifted = LLVMBuildSelect(builder, negative, right, left, "vshift_direction");
                    auto* in_range = LLVMBuildICmp(builder, LLVMIntULT, magnitude,
                        LLVMConstVector(widths, count), "vshift_in_range");
                    value = LLVMBuildBitCast(builder,
                        LLVMBuildSelect(builder, in_range, shifted, LLVMConstNull(lanes), "vshift_result"),
                        i128, "vshift_vector");
                    break;
                }
                case IR::Opcode::VectorMultiplySignedWiden16: {
                    auto widen_low = [&](const IR::Value& operand) {
                        auto* low = LLVMBuildTrunc(builder, resolve(operand, i128), i64, "low_signed_halves");
                        auto* halves = LLVMBuildBitCast(builder, low, LLVMVectorType(i16, 4), "signed_half_lanes");
                        return LLVMBuildSExt(builder, halves, LLVMVectorType(i32, 4), "widen_signed_halves");
                    };
                    auto* lhs = widen_low(inst.GetArg(0));
                    auto* rhs = widen_low(inst.GetArg(1));
                    value = LLVMBuildBitCast(builder, LLVMBuildMul(builder, lhs, rhs, "multiply_widened_halves"),
                                             i128, "signed_widened_products");
                    break;
                }
                case IR::Opcode::VectorPolynomialMultiplyLong64: {
                    auto* lhs = LLVMBuildZExt(builder,
                        LLVMBuildTrunc(builder, resolve(inst.GetArg(0), i128), i64, "polynomial_lhs_low"),
                        i128, "polynomial_lhs");
                    auto* rhs = LLVMBuildTrunc(builder, resolve(inst.GetArg(1), i128), i64, "polynomial_rhs_low");
                    value = LLVMConstInt(i128, 0, 0);
                    for (unsigned bit = 0; bit < 64; ++bit) {
                        auto* selected = LLVMBuildTrunc(builder,
                            LLVMBuildLShr(builder, rhs, LLVMConstInt(i64, bit, 0), "polynomial_rhs_bit"),
                            LLVMInt1TypeInContext(ctx), "polynomial_selected");
                        auto* mask = LLVMBuildSExt(builder, selected, i128, "polynomial_mask");
                        auto* shifted = bit == 0 ? lhs : LLVMBuildShl(builder, lhs,
                            LLVMConstInt(i128, bit, 0), "polynomial_shift");
                        value = LLVMBuildXor(builder, value,
                            LLVMBuildAnd(builder, shifted, mask, "polynomial_term"), "polynomial_product");
                    }
                    break;
                }
                case IR::Opcode::VectorAdd64:
                case IR::Opcode::VectorSub64: {
                    auto* lanes = LLVMVectorType(i64, 2);
                    auto* lhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), lanes, "add_long_lhs");
                    auto* rhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(1), i128), lanes, "add_long_rhs");
                    auto* result = inst.GetOpcode() == IR::Opcode::VectorAdd64 ?
                        LLVMBuildAdd(builder, lhs, rhs, "add_long_lanes") :
                        LLVMBuildSub(builder, lhs, rhs, "subtract_long_lanes");
                    value = LLVMBuildBitCast(builder, result, i128, "long_vector");
                    break;
                }
                case IR::Opcode::VectorAdd16: {
                    auto* lanes = LLVMVectorType(i16, 8);
                    auto* lhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), lanes, "add_half_lhs");
                    auto* rhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(1), i128), lanes, "add_half_rhs");
                    value = LLVMBuildBitCast(builder, LLVMBuildAdd(builder, lhs, rhs, "add_half_lanes"),
                        i128, "add_half_vector");
                    break;
                }
                case IR::Opcode::VectorSignExtend16: {
                    auto* halves = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), LLVMVectorType(i16, 8),
                        "signed_halves");
                    auto* result = LLVMGetUndef(LLVMVectorType(i32, 4));
                    for (unsigned index = 0; index < 4; ++index) {
                        auto* half = LLVMBuildExtractElement(builder, halves, LLVMConstInt(i32, index, 0), "signed_half");
                        result = LLVMBuildInsertElement(builder, result, LLVMBuildSExt(builder, half, i32, "extended_half"),
                            LLVMConstInt(i32, index, 0), "extended_word");
                    }
                    value = LLVMBuildBitCast(builder, result, i128, "signed_word_vector");
                    break;
                }
                case IR::Opcode::VectorReverseElementsInWordGroups16: {
                    auto* lanes = LLVMVectorType(i16, 8);
                    auto* input = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), lanes, "reverse_halves");
                    LLVMValueRef indices[8];
                    for (unsigned index = 0; index < 8; ++index)
                        indices[index] = LLVMConstInt(i32, index ^ 1, 0);
                    value = LLVMBuildBitCast(builder, LLVMBuildShuffleVector(builder, input, input,
                        LLVMConstVector(indices, 8), "reverse_word_groups"), i128, "reversed_halves");
                    break;
                }
                case IR::Opcode::VectorPairedAdd8:
                case IR::Opcode::VectorPairedAddLower8: {
                    const bool lower = inst.GetOpcode() == IR::Opcode::VectorPairedAddLower8;
                    const unsigned half = lower ? 4 : 8;
                    auto* lanes = LLVMVectorType(i8, 16);
                    auto* lhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), lanes, "paired_add_lhs");
                    auto* rhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(1), i128), lanes, "paired_add_rhs");
                    LLVMValueRef even_indices[16], odd_indices[16];
                    for (unsigned index = 0; index < 16; ++index) {
                        const unsigned source = index < half ? index * 2 :
                                                index < 2 * half ? 16 + (index - half) * 2 : 0;
                        even_indices[index] = LLVMConstInt(i32, source, 0);
                        odd_indices[index] = LLVMConstInt(i32, source + 1, 0);
                    }
                    auto* even = LLVMBuildShuffleVector(builder, lhs, rhs, LLVMConstVector(even_indices, 16), "paired_even");
                    auto* odd = LLVMBuildShuffleVector(builder, lhs, rhs, LLVMConstVector(odd_indices, 16), "paired_odd");
                    auto* sum = LLVMBuildBitCast(builder, LLVMBuildAdd(builder, even, odd, "paired_byte_sums"),
                        i128, "paired_add_vector");
                    value = lower ? LLVMBuildZExt(builder, LLVMBuildTrunc(builder, sum, i64, "lower_sums"),
                        i128, "zero_upper_sums") : sum;
                    break;
                }
                case IR::Opcode::VectorPairedAdd64: {
                    auto* lanes = LLVMVectorType(i64, 2);
                    auto* lhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), lanes, "paired_long_lhs");
                    auto* rhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(1), i128), lanes, "paired_long_rhs");
                    LLVMValueRef first_indices[] = {LLVMConstInt(i32, 0, 0), LLVMConstInt(i32, 2, 0)};
                    LLVMValueRef second_indices[] = {LLVMConstInt(i32, 1, 0), LLVMConstInt(i32, 3, 0)};
                    auto* first = LLVMBuildShuffleVector(builder, lhs, rhs, LLVMConstVector(first_indices, 2), "paired_long_first");
                    auto* second = LLVMBuildShuffleVector(builder, lhs, rhs, LLVMConstVector(second_indices, 2), "paired_long_second");
                    value = LLVMBuildBitCast(builder, LLVMBuildAdd(builder, first, second, "paired_long_sums"),
                        i128, "paired_long_vector");
                    break;
                }
                case IR::Opcode::VectorPopulationCount: {
                    auto* lanes = LLVMVectorType(i8, 16);
                    auto* input = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), lanes, "count_bytes");
                    auto splat = [&](unsigned byte) {
                        LLVMValueRef elements[16];
                        for (auto& element : elements) element = LLVMConstInt(i8, byte, 0);
                        return LLVMConstVector(elements, 16);
                    };
                    auto* first = LLVMBuildSub(builder, input,
                        LLVMBuildAnd(builder, LLVMBuildLShr(builder, input, splat(1), "count_shift_1"),
                            splat(0x55), "count_mask_1"), "count_pairs");
                    auto* second = LLVMBuildAdd(builder, LLVMBuildAnd(builder, first, splat(0x33), "count_low_pairs"),
                        LLVMBuildAnd(builder, LLVMBuildLShr(builder, first, splat(2), "count_shift_2"),
                            splat(0x33), "count_high_pairs"), "count_quads");
                    auto* result = LLVMBuildAnd(builder,
                        LLVMBuildAdd(builder, second, LLVMBuildLShr(builder, second, splat(4), "count_shift_4"),
                            "count_eights"), splat(0x0f), "count_result");
                    value = LLVMBuildBitCast(builder, result, i128, "population_vector");
                    break;
                }
                case IR::Opcode::VectorPairedMaxU32:
                case IR::Opcode::VectorPairedMaxU8:
                case IR::Opcode::VectorPairedMinU8: {
                    const bool word = inst.GetOpcode() == IR::Opcode::VectorPairedMaxU32;
                    const bool minimum = inst.GetOpcode() == IR::Opcode::VectorPairedMinU8;
                    const auto type = word ? i32 : i8;
                    const unsigned count = word ? 4 : 16;
                    const unsigned half = count / 2;
                    auto* lanes = LLVMVectorType(type, count);
                    auto* lhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), lanes, "paired_lhs");
                    auto* rhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(1), i128), lanes, "paired_rhs");
                    auto* result = LLVMGetUndef(lanes);
                    for (unsigned index = 0; index < count; ++index) {
                        auto* source = index < half ? lhs : rhs;
                        const unsigned pair = 2 * (index % half);
                        auto* first = LLVMBuildExtractElement(builder, source, LLVMConstInt(i32, pair, 0), "paired_first");
                        auto* second = LLVMBuildExtractElement(builder, source, LLVMConstInt(i32, pair + 1, 0), "paired_second");
                        auto* choose_first = LLVMBuildICmp(builder, minimum ? LLVMIntULE : LLVMIntUGE,
                            first, second, "paired_choose_first");
                        auto* selected = LLVMBuildSelect(builder, choose_first, first, second, "paired_selected");
                        result = LLVMBuildInsertElement(builder, result, selected, LLVMConstInt(i32, index, 0), "paired_lane");
                    }
                    value = LLVMBuildBitCast(builder, result, i128, "paired_vector");
                    break;
                }
                case IR::Opcode::FPVectorNeg64: {
                    auto* sign = LLVMConstInt(i128, 0x8000000000000000ULL, 0);
                    auto* both_signs = LLVMBuildOr(builder, sign,
                        LLVMBuildShl(builder, sign, LLVMConstInt(i128, 64, 0), "upper_sign"), "vector_signs");
                    value = LLVMBuildXor(builder, resolve(inst.GetArg(0), i128), both_signs, "vector_neg_bits");
                    break;
                }
                case IR::Opcode::FPVectorGreater64: {
                    auto* float_vector = LLVMVectorType(LLVMDoubleTypeInContext(ctx), 2);
                    auto* bool_vector = LLVMVectorType(i1, 2);
                    auto* intrinsic = LLVMGetNamedFunction(module, "llvm.experimental.constrained.fcmps.v2f64");
                    LLVMTypeRef params[] = {float_vector, float_vector, LLVMMetadataTypeInContext(ctx), LLVMMetadataTypeInContext(ctx)};
                    auto* intrinsic_type = LLVMFunctionType(bool_vector, params, 4, 0);
                    if (!intrinsic) intrinsic = LLVMAddFunction(module, "llvm.experimental.constrained.fcmps.v2f64", intrinsic_type);
                    LLVMValueRef args[] = {
                        LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), float_vector, "greater_lhs"),
                        LLVMBuildBitCast(builder, resolve(inst.GetArg(1), i128), float_vector, "greater_rhs"),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "ogt", 3)),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "fpexcept.strict", 15)),
                    };
                    auto* compared = LLVMBuildCall2(builder, intrinsic_type, intrinsic, args, 4, "greater_lanes");
                    LLVMAddCallSiteAttribute(compared, LLVMAttributeFunctionIndex, strictfp);
                    value = LLVMConstInt(i128, 0, 0);
                    for (unsigned index = 0; index < 2; ++index) {
                        auto* lane = LLVMBuildExtractElement(builder, compared, LLVMConstInt(i32, index, 0), "greater_lane");
                        auto* mask = LLVMBuildSelect(builder, lane, LLVMConstInt(i64, ~std::uint64_t{0}, 0),
                            LLVMConstInt(i64, 0, 0), "greater_mask");
                        auto* extended = LLVMBuildZExt(builder, mask, i128, "greater_mask128");
                        if (index != 0) extended = LLVMBuildShl(builder, extended,
                            LLVMConstInt(i128, 64, 0), "greater_high_mask");
                        value = LLVMBuildOr(builder, value, extended, "greater_vector");
                    }
                    break;
                }
                case IR::Opcode::FPVectorSub64: {
                    auto* float_vector = LLVMVectorType(LLVMDoubleTypeInContext(ctx), 2);
                    auto* int_vector = LLVMVectorType(i64, 2);
                    auto* lhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), float_vector, "sub_lhs");
                    auto* rhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(1), i128), float_vector, "sub_rhs");
                    LLVMTypeRef params[] = {float_vector, float_vector,
                                            LLVMMetadataTypeInContext(ctx), LLVMMetadataTypeInContext(ctx)};
                    auto* intrinsic_type = LLVMFunctionType(float_vector, params, 4, 0);
                    auto* intrinsic = LLVMGetNamedFunction(module, "llvm.experimental.constrained.fsub.v2f64");
                    if (!intrinsic) intrinsic = LLVMAddFunction(module, "llvm.experimental.constrained.fsub.v2f64", intrinsic_type);
                    LLVMValueRef args[] = {
                        lhs, rhs,
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "round.dynamic", 13)),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "fpexcept.strict", 15)),
                    };
                    auto* computed = LLVMBuildCall2(builder, intrinsic_type, intrinsic, args, 4, "vector_sub");
                    LLVMAddCallSiteAttribute(computed, LLVMAttributeFunctionIndex, strictfp);
                    auto* left_bits = LLVMBuildBitCast(builder, lhs, int_vector, "sub_left_bits");
                    auto* right_bits = LLVMBuildBitCast(builder, rhs, int_vector, "sub_right_bits");
                    auto* result_bits = LLVMBuildBitCast(builder, computed, int_vector, "sub_result_bits");
                    auto* exponent = LLVMConstInt(i64, 0x7ff0000000000000ULL, 0);
                    auto* fraction = LLVMConstInt(i64, 0x000fffffffffffffULL, 0);
                    auto* quiet = LLVMConstInt(i64, 0x0008000000000000ULL, 0);
                    auto* zero = LLVMConstInt(i64, 0, 0);
                    auto is_nan = [&](LLVMValueRef bits) {
                        return LLVMBuildAnd(builder,
                            LLVMBuildICmp(builder, LLVMIntEQ,
                                LLVMBuildAnd(builder, bits, exponent, "sub_exponent"), exponent, "sub_max_exponent"),
                            LLVMBuildICmp(builder, LLVMIntNE,
                                LLVMBuildAnd(builder, bits, fraction, "sub_fraction"), zero, "sub_nonzero_fraction"), "sub_nan");
                    };
                    auto* fpcr = LLVMBuildLoad2(builder, i64, fpcr_slot, "fpcr");
                    auto* default_nan = LLVMBuildICmp(builder, LLVMIntNE,
                        LLVMBuildAnd(builder, fpcr, LLVMConstInt(i64, 1ULL << 25, 0), "dn_bit"),
                        LLVMConstInt(i64, 0, 0), "sub_default_nan");
                    for (unsigned lane = 0; lane < 2; ++lane) {
                        auto* index = LLVMConstInt(i32, lane, 0);
                        auto* left = LLVMBuildExtractElement(builder, left_bits, index, "sub_left_lane");
                        auto* right = LLVMBuildExtractElement(builder, right_bits, index, "sub_right_lane");
                        auto* result = LLVMBuildExtractElement(builder, result_bits, index, "sub_result_lane");
                        auto* left_nan = is_nan(left);
                        auto* right_nan = is_nan(right);
                        auto* left_signaling = LLVMBuildAnd(builder, left_nan,
                            LLVMBuildICmp(builder, LLVMIntEQ,
                                LLVMBuildAnd(builder, left, quiet, "sub_left_quiet"), zero, "sub_left_snan"), "sub_left_signal");
                        auto* right_signaling = LLVMBuildAnd(builder, right_nan,
                            LLVMBuildICmp(builder, LLVMIntEQ,
                                LLVMBuildAnd(builder, right, quiet, "sub_right_quiet"), zero, "sub_right_snan"), "sub_right_signal");
                        auto* selected = LLVMBuildSelect(builder, left_signaling, left,
                            LLVMBuildSelect(builder, right_signaling, right,
                                LLVMBuildSelect(builder, left_nan, left, right, "sub_first_nan"), "sub_second_snan"), "sub_first_snan");
                        auto* propagated = LLVMBuildSelect(builder, LLVMBuildOr(builder, left_nan, right_nan, "sub_input_nan"),
                            LLVMBuildOr(builder, selected, quiet, "sub_quiet_nan"),
                            LLVMConstInt(i64, 0x7ff8000000000000ULL, 0), "sub_nan_value");
                        auto* corrected = LLVMBuildSelect(builder, is_nan(result),
                            LLVMBuildSelect(builder, default_nan, LLVMConstInt(i64, 0x7ff8000000000000ULL, 0),
                                propagated, "sub_nan_mode"), result, "sub_corrected_lane");
                        result_bits = LLVMBuildInsertElement(builder, result_bits, corrected, index, "sub_corrected_vector");
                    }
                    value = LLVMBuildBitCast(builder, result_bits, i128, "vector_sub_result");
                    break;
                }
                case IR::Opcode::FPVectorMul32: {
                    auto* float_vector = LLVMVectorType(LLVMFloatTypeInContext(ctx), 4);
                    auto* int_vector = LLVMVectorType(i32, 4);
                    auto* lhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), float_vector, "mul_lhs");
                    auto* rhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(1), i128), float_vector, "mul_rhs");
                    LLVMTypeRef params[] = {float_vector, float_vector,
                                            LLVMMetadataTypeInContext(ctx), LLVMMetadataTypeInContext(ctx)};
                    auto* intrinsic_type = LLVMFunctionType(float_vector, params, 4, 0);
                    auto* intrinsic = LLVMGetNamedFunction(module, "llvm.experimental.constrained.fmul.v4f32");
                    if (!intrinsic) intrinsic = LLVMAddFunction(module, "llvm.experimental.constrained.fmul.v4f32", intrinsic_type);
                    LLVMValueRef args[] = {
                        lhs, rhs,
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "round.dynamic", 13)),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "fpexcept.strict", 15)),
                    };
                    auto* computed = LLVMBuildCall2(builder, intrinsic_type, intrinsic, args, 4, "vector_mul");
                    LLVMAddCallSiteAttribute(computed, LLVMAttributeFunctionIndex, strictfp);
                    auto* left_bits = LLVMBuildBitCast(builder, lhs, int_vector, "mul_left_bits");
                    auto* right_bits = LLVMBuildBitCast(builder, rhs, int_vector, "mul_right_bits");
                    auto* result_bits = LLVMBuildBitCast(builder, computed, int_vector, "mul_result_bits");
                    auto* exponent = LLVMConstInt(i32, 0x7f800000, 0);
                    auto* fraction = LLVMConstInt(i32, 0x007fffff, 0);
                    auto* quiet = LLVMConstInt(i32, 0x00400000, 0);
                    auto* zero = LLVMConstInt(i32, 0, 0);
                    auto is_nan = [&](LLVMValueRef bits) {
                        return LLVMBuildAnd(builder,
                            LLVMBuildICmp(builder, LLVMIntEQ,
                                LLVMBuildAnd(builder, bits, exponent, "mul_exponent"), exponent, "mul_max_exponent"),
                            LLVMBuildICmp(builder, LLVMIntNE,
                                LLVMBuildAnd(builder, bits, fraction, "mul_fraction"), zero, "mul_nonzero_fraction"), "mul_nan");
                    };
                    auto* fpcr = LLVMBuildLoad2(builder, i64, fpcr_slot, "fpcr");
                    auto* default_nan = LLVMBuildICmp(builder, LLVMIntNE,
                        LLVMBuildAnd(builder, fpcr, LLVMConstInt(i64, 1ULL << 25, 0), "dn_bit"),
                        LLVMConstInt(i64, 0, 0), "mul_default_nan");
                    for (unsigned lane = 0; lane < 4; ++lane) {
                        auto* index = LLVMConstInt(i32, lane, 0);
                        auto* left = LLVMBuildExtractElement(builder, left_bits, index, "mul_left_lane");
                        auto* right = LLVMBuildExtractElement(builder, right_bits, index, "mul_right_lane");
                        auto* result = LLVMBuildExtractElement(builder, result_bits, index, "mul_result_lane");
                        auto* left_nan = is_nan(left);
                        auto* right_nan = is_nan(right);
                        auto* left_signaling = LLVMBuildAnd(builder, left_nan,
                            LLVMBuildICmp(builder, LLVMIntEQ,
                                LLVMBuildAnd(builder, left, quiet, "mul_left_quiet"), zero, "mul_left_snan"), "mul_left_signal");
                        auto* right_signaling = LLVMBuildAnd(builder, right_nan,
                            LLVMBuildICmp(builder, LLVMIntEQ,
                                LLVMBuildAnd(builder, right, quiet, "mul_right_quiet"), zero, "mul_right_snan"), "mul_right_signal");
                        auto* selected = LLVMBuildSelect(builder, left_signaling, left,
                            LLVMBuildSelect(builder, right_signaling, right,
                                LLVMBuildSelect(builder, left_nan, left, right, "mul_first_nan"), "mul_second_snan"), "mul_first_snan");
                        auto* propagated = LLVMBuildSelect(builder, LLVMBuildOr(builder, left_nan, right_nan, "mul_input_nan"),
                            LLVMBuildOr(builder, selected, quiet, "mul_quiet_nan"),
                            LLVMConstInt(i32, 0x7fc00000, 0), "mul_nan_value");
                        auto* corrected = LLVMBuildSelect(builder, is_nan(result),
                            LLVMBuildSelect(builder, default_nan, LLVMConstInt(i32, 0x7fc00000, 0),
                                propagated, "mul_nan_mode"), result, "mul_corrected_lane");
                        result_bits = LLVMBuildInsertElement(builder, result_bits, corrected, index, "mul_corrected_vector");
                    }
                    value = LLVMBuildBitCast(builder, result_bits, i128, "vector_mul_result");
                    break;
                }
                case IR::Opcode::FPVectorMulAdd64: {
                    auto* float_vector = LLVMVectorType(LLVMDoubleTypeInContext(ctx), 2);
                    auto* int_vector = LLVMVectorType(i64, 2);
                    auto* addend = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), int_vector, "fma_addend_bits");
                    auto* lhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(1), i128), int_vector, "fma_lhs_bits");
                    auto* rhs = LLVMBuildBitCast(builder, resolve(inst.GetArg(2), i128), int_vector, "fma_rhs_bits");
                    auto* fpcr = LLVMBuildLoad2(builder, i64, fpcr_slot, "fpcr");
                    auto* fz = LLVMBuildICmp(builder, LLVMIntNE,
                        LLVMBuildAnd(builder, fpcr, LLVMConstInt(i64, 1ULL << 24, 0), "fz_bit"),
                        LLVMConstInt(i64, 0, 0), "fma_flush_to_zero");
                    LLVMTypeRef params[] = {float_vector, float_vector, float_vector,
                                            LLVMMetadataTypeInContext(ctx), LLVMMetadataTypeInContext(ctx)};
                    auto* intrinsic_type = LLVMFunctionType(float_vector, params, 5, 0);
                    auto* intrinsic = LLVMGetNamedFunction(module, "llvm.experimental.constrained.fma.v2f64");
                    if (!intrinsic) intrinsic = LLVMAddFunction(module, "llvm.experimental.constrained.fma.v2f64", intrinsic_type);
                    LLVMValueRef args[] = {
                        LLVMBuildBitCast(builder, lhs, float_vector, "fma_lhs"),
                        LLVMBuildBitCast(builder, rhs, float_vector, "fma_rhs"),
                        LLVMBuildBitCast(builder, addend, float_vector, "fma_addend"),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "round.dynamic", 13)),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "fpexcept.strict", 15)),
                    };
                    auto* computed = LLVMBuildCall2(builder, intrinsic_type, intrinsic, args, 5, "vector_fma");
                    LLVMAddCallSiteAttribute(computed, LLVMAttributeFunctionIndex, strictfp);
                    auto* native_lanes = LLVMBuildBitCast(builder, computed, int_vector, "vector_fma_bits");
                    LLVMTypeRef fallback_params[] = {i64, i64, i64, i64, pointer};
                    auto* fallback_type = LLVMFunctionType(i64, fallback_params, 5, 0);
                    auto* callback = LLVMConstIntToPtr(LLVMConstInt(i64,
                        reinterpret_cast<std::uintptr_t>(&ProbeVectorFmaFallback), 0), pointer);
                    auto* result_lanes = native_lanes;
                    for (unsigned lane = 0; lane < 2; ++lane) {
                        auto* index = LLVMConstInt(i32, lane, 0);
                        auto* native_bits = LLVMBuildExtractElement(builder, native_lanes, index, "fma_native_lane");
                        auto* nan = LLVMBuildAnd(builder, native_bits,
                            LLVMConstInt(i64, 0x7fffffffffffffffULL, 0), "fma_magnitude");
                        auto* is_nan = LLVMBuildICmp(builder, LLVMIntUGT, nan,
                            LLVMConstInt(i64, 0x7ff0000000000000ULL, 0), "fma_nan");
                        auto* smallest_normal = LLVMBuildICmp(builder, LLVMIntEQ, nan,
                            LLVMConstInt(i64, 0x0010000000000000ULL, 0), "fma_smallest_normal");
                        auto* needs_correction = LLVMBuildOr(builder, is_nan,
                            LLVMBuildAnd(builder, fz, smallest_normal, "fma_rounding_correction"), "fma_correction");
                        auto* fix = LLVMAppendBasicBlockInContext(ctx, function, "vector_fma_fix");
                        auto* normal = LLVMAppendBasicBlockInContext(ctx, function, "vector_fma_normal");
                        auto* joined = LLVMAppendBasicBlockInContext(ctx, function, "vector_fma_joined");
                        LLVMBuildCondBr(builder, needs_correction, fix, normal);
                        LLVMPositionBuilderAtEnd(builder, fix);
                        LLVMValueRef fallback_args[] = {
                            LLVMBuildExtractElement(builder, addend, index, "fma_addend_lane"),
                            LLVMBuildExtractElement(builder, lhs, index, "fma_lhs_lane"),
                            LLVMBuildExtractElement(builder, rhs, index, "fma_rhs_lane"), native_bits, state,
                        };
                        auto* fixed = LLVMBuildCall2(builder, fallback_type, callback, fallback_args, 5, "corrected_fma_lane");
                        LLVMBuildBr(builder, joined);
                        LLVMPositionBuilderAtEnd(builder, normal);
                        LLVMBuildBr(builder, joined);
                        LLVMPositionBuilderAtEnd(builder, joined);
                        auto* lane_value = LLVMBuildPhi(builder, i64, "fma_lane_result");
                        LLVMValueRef incoming[] = {fixed, native_bits};
                        LLVMBasicBlockRef blocks[] = {fix, normal};
                        LLVMAddIncoming(lane_value, incoming, blocks, 2);
                        result_lanes = LLVMBuildInsertElement(builder, result_lanes, lane_value, index, "fma_result_lanes");
                    }
                    value = LLVMBuildBitCast(builder, result_lanes, i128, "vector_fma_result");
                    break;
                }
                case IR::Opcode::VectorBroadcast8:
                case IR::Opcode::VectorBroadcast16:
                case IR::Opcode::VectorBroadcast32: {
                    const bool byte = inst.GetOpcode() == IR::Opcode::VectorBroadcast8;
                    const bool half = inst.GetOpcode() == IR::Opcode::VectorBroadcast16;
                    const auto type = byte ? i8 : half ? i16 : i32;
                    const auto count = byte ? 16U : half ? 8U : 4U;
                    auto* lanes = LLVMVectorType(type, count);
                    auto* scalar = resolve(inst.GetArg(0), type);
                    auto* result = LLVMGetUndef(lanes);
                    for (unsigned index = 0; index < count; ++index) {
                        result = LLVMBuildInsertElement(builder, result, scalar, LLVMConstInt(i32, index, 0), "broadcast_lane");
                    }
                    value = LLVMBuildBitCast(builder, result, i128, "broadcast_vector");
                    break;
                }
                case IR::Opcode::VectorBroadcastElementLower8:
                case IR::Opcode::VectorBroadcastElementLower16:
                case IR::Opcode::VectorBroadcastElement8:
                case IR::Opcode::VectorBroadcastElement16: {
                    const bool byte = inst.GetOpcode() == IR::Opcode::VectorBroadcastElementLower8 ||
                                      inst.GetOpcode() == IR::Opcode::VectorBroadcastElement8;
                    const bool lower = inst.GetOpcode() == IR::Opcode::VectorBroadcastElementLower8 ||
                                       inst.GetOpcode() == IR::Opcode::VectorBroadcastElementLower16;
                    auto* lane_type = byte ? i8 : i16;
                    auto* lanes = LLVMVectorType(lane_type, byte ? 16 : 8);
                    auto* source = LLVMBuildBitCast(builder, resolve(inst.GetArg(0), i128), lanes, "broadcast_source_lanes");
                    auto* element = LLVMBuildExtractElement(builder, source,
                        LLVMConstInt(i32, inst.GetArg(1).GetImmediateAsU64(), 0), "broadcast_selected_lane");
                    auto* result = LLVMConstNull(lanes);
                    for (unsigned index = 0; index < (lower ? (byte ? 8U : 4U) : (byte ? 16U : 8U)); ++index) {
                        result = LLVMBuildInsertElement(builder, result, element,
                            LLVMConstInt(i32, index, 0), "broadcast_element_lane");
                    }
                    value = LLVMBuildBitCast(builder, result, i128, "broadcast_element_vector");
                    break;
                }
                case IR::Opcode::VectorBroadcast64:
                case IR::Opcode::VectorBroadcastElement32:
                case IR::Opcode::VectorBroadcastElement64: {
                    const bool scalar = inst.GetOpcode() == IR::Opcode::VectorBroadcast64;
                    const bool word = inst.GetOpcode() == IR::Opcode::VectorBroadcastElement32;
                    auto* source = resolve(inst.GetArg(0), scalar ? i64 : i128);
                    if (!scalar && inst.GetArg(1).GetImmediateAsU64() != 0) {
                        source = LLVMBuildLShr(builder, source,
                            LLVMConstInt(i128, inst.GetArg(1).GetImmediateAsU64() * (word ? 32 : 64), 0), "broadcast_lane");
                    }
                    auto* lane = scalar ? source : LLVMBuildTrunc(builder, source, i64, "broadcast_low");
                    if (word) {
                        auto* element = LLVMBuildTrunc(builder, lane, i32, "broadcast_word");
                        lane = LLVMBuildZExt(builder, element, i64, "broadcast_word64");
                        lane = LLVMBuildOr(builder, lane,
                            LLVMBuildShl(builder, lane, LLVMConstInt(i64, 32, 0), "broadcast_word_high"), "broadcast_dword_pair");
                    }
                    auto* low = LLVMBuildZExt(builder, lane, i128, "broadcast_low128");
                    value = LLVMBuildOr(builder, low,
                        LLVMBuildShl(builder, low, LLVMConstInt(i128, 64, 0), "broadcast_upper"), "broadcast_vector");
                    break;
                }
                case IR::Opcode::VectorNarrow16:
                case IR::Opcode::VectorNarrow32:
                case IR::Opcode::VectorNarrow64: {
                    auto* input = resolve(inst.GetArg(0), i128);
                    const bool byte = inst.GetOpcode() == IR::Opcode::VectorNarrow16;
                    const bool word = inst.GetOpcode() == IR::Opcode::VectorNarrow64;
                    const unsigned count = word ? 2 : byte ? 8 : 4;
                    const unsigned source_bits = word ? 64 : byte ? 16 : 32;
                    const unsigned target_bits = source_bits / 2;
                    value = LLVMConstInt(i128, 0, 0);
                    for (unsigned index = 0; index < count; ++index) {
                        auto* shifted = index == 0 ? input : LLVMBuildLShr(builder, input,
                            LLVMConstInt(i128, index * source_bits, 0), "narrow_source");
                        auto* element = LLVMBuildZExt(builder, LLVMBuildTrunc(builder, shifted, word ? i32 : byte ? i8 : i16, "narrow_half"),
                            i128, "narrow_element");
                        if (index != 0) element = LLVMBuildShl(builder, element,
                            LLVMConstInt(i128, index * target_bits, 0), "narrow_position");
                        value = LLVMBuildOr(builder, value, element, "narrow_vector");
                    }
                    break;
                }
                case IR::Opcode::VectorGetElement8:
                case IR::Opcode::VectorGetElement16:
                case IR::Opcode::VectorGetElement32:
                case IR::Opcode::VectorGetElement64: {
                    const bool byte = inst.GetOpcode() == IR::Opcode::VectorGetElement8;
                    const bool half = inst.GetOpcode() == IR::Opcode::VectorGetElement16;
                    const auto index = inst.GetArg(1).GetImmediateAsU64();
                    auto* vector = resolve(inst.GetArg(0), i128);
                    auto* shifted = index == 0 ? vector : LLVMBuildLShr(builder, vector,
                        LLVMConstInt(i128, index * (byte ? 8 : half ? 16 : inst.GetOpcode() == IR::Opcode::VectorGetElement32 ? 32 : 64), 0),
                        "element_shift");
                    value = LLVMBuildTrunc(builder, shifted,
                        byte ? i8 : half ? i16 : inst.GetOpcode() == IR::Opcode::VectorGetElement32 ? i32 : i64, "vector_element");
                    break;
                }
                case IR::Opcode::VectorSetElement8:
                case IR::Opcode::VectorSetElement16:
                case IR::Opcode::VectorSetElement32:
                case IR::Opcode::VectorSetElement64: {
                    const bool byte = inst.GetOpcode() == IR::Opcode::VectorSetElement8;
                    const bool half = inst.GetOpcode() == IR::Opcode::VectorSetElement16;
                    const bool word = inst.GetOpcode() == IR::Opcode::VectorSetElement32;
                    const auto type = byte ? i8 : half ? i16 : word ? i32 : i64;
                    const auto amount = inst.GetArg(1).GetImmediateAsU64() * (byte ? 8 : half ? 16 : word ? 32 : 64);
                    auto* original = resolve(inst.GetArg(0), i128);
                    auto* lane_mask = LLVMBuildShl(builder,
                        LLVMBuildZExt(builder, LLVMConstInt(type,
                            byte ? 0xffULL : half ? 0xffffULL : word ? 0xffffffffULL : ~std::uint64_t{0}, 0), i128, "lane_ones"),
                        LLVMConstInt(i128, amount, 0), "lane_mask");
                    auto* element = LLVMBuildShl(builder, LLVMBuildZExt(builder, resolve(inst.GetArg(2), type), i128, "lane_value"),
                                                 LLVMConstInt(i128, amount, 0), "shifted_lane");
                    value = LLVMBuildOr(builder, LLVMBuildAnd(builder, original, LLVMBuildNot(builder, lane_mask, "keep_lanes"),
                                                               "preserved_lanes"), element, "insert_lane");
                    break;
                }
                case IR::Opcode::FPCompare32:
                case IR::Opcode::FPCompare64: {
                    const bool word = inst.GetOpcode() == IR::Opcode::FPCompare32;
                    const auto type = word ? i32 : i64;
                    const auto sign_mask = LLVMConstInt(type, word ? 0x80000000ULL : 0x8000000000000000ULL, 0);
                    const auto exponent_mask = LLVMConstInt(type, word ? 0x7f800000ULL : 0x7ff0000000000000ULL, 0);
                    const auto fraction_mask = LLVMConstInt(type, word ? 0x007fffffULL : 0x000fffffffffffffULL, 0);
                    const auto quiet_mask = LLVMConstInt(type, word ? 0x00400000ULL : 0x0008000000000000ULL, 0);
                    const auto zero = LLVMConstInt(type, 0, 0);
                    auto* lhs = resolve(inst.GetArg(0), type);
                    auto* rhs = resolve(inst.GetArg(1), type);
                    auto is_set = [&](LLVMValueRef bits, LLVMValueRef mask) {
                        return LLVMBuildICmp(builder, LLVMIntNE, LLVMBuildAnd(builder, bits, mask, "masked_bits"), zero, "bits_set");
                    };
                    auto is_nan = [&](LLVMValueRef bits) {
                        auto* exponent = LLVMBuildAnd(builder, bits, exponent_mask, "exponent");
                        return LLVMBuildAnd(builder, LLVMBuildICmp(builder, LLVMIntEQ, exponent, exponent_mask, "max_exponent"),
                                            is_set(bits, fraction_mask), "is_nan");
                    };
                    auto* lhs_nan = is_nan(lhs);
                    auto* rhs_nan = is_nan(rhs);
                    auto* unordered = LLVMBuildOr(builder, lhs_nan, rhs_nan, "unordered");
                    auto* signaling = LLVMBuildOr(builder,
                        LLVMBuildAnd(builder, lhs_nan, LLVMBuildNot(builder, is_set(lhs, quiet_mask), "lhs_signaling"), "lhs_snan"),
                        LLVMBuildAnd(builder, rhs_nan, LLVMBuildNot(builder, is_set(rhs, quiet_mask), "rhs_signaling"), "rhs_snan"),
                        "signaling_nan");
                    auto* invalid = inst.GetArg(2).GetImmediateAsU64() ? unordered : signaling;
                    auto* old_fpsr = LLVMBuildLoad2(builder, i64, fpsr_slot, "fpsr");
                    LLVMBuildStore(builder, LLVMBuildOr(builder, old_fpsr, LLVMBuildZExt(builder, invalid, i64, "ioc"), "updated_fpsr"), fpsr_slot);

                    auto* fpcr = LLVMBuildLoad2(builder, i64, fpcr_slot, "fpcr");
                    auto* flush = LLVMBuildICmp(builder, LLVMIntNE,
                        LLVMBuildAnd(builder, fpcr, LLVMConstInt(i64, 1ULL << 24, 0), "fz_bit"),
                        LLVMConstInt(i64, 0, 0), "flush_subnormals");
                    auto normal_input = [&](LLVMValueRef bits) {
                        auto* subnormal = LLVMBuildAnd(builder,
                            LLVMBuildICmp(builder, LLVMIntEQ, LLVMBuildAnd(builder, bits, exponent_mask, "input_exponent"), zero, "zero_exponent"),
                            is_set(bits, fraction_mask), "subnormal");
                        return LLVMBuildSelect(builder, LLVMBuildAnd(builder, flush, subnormal, "flush_input"),
                            LLVMBuildAnd(builder, bits, sign_mask, "signed_zero"), bits, "normal_input");
                    };
                    lhs = normal_input(lhs);
                    rhs = normal_input(rhs);
                    auto sortable = [&](LLVMValueRef bits) {
                        return LLVMBuildSelect(builder, is_set(bits, sign_mask), LLVMBuildNot(builder, bits, "negative_order"),
                            LLVMBuildXor(builder, bits, sign_mask, "positive_order"), "float_order");
                    };
                    auto* zero_pair = LLVMBuildAnd(builder,
                        LLVMBuildICmp(builder, LLVMIntEQ, LLVMBuildAnd(builder, lhs, LLVMBuildNot(builder, sign_mask, "magnitude_mask"), "lhs_magnitude"), zero, "lhs_zero"),
                        LLVMBuildICmp(builder, LLVMIntEQ, LLVMBuildAnd(builder, rhs, LLVMBuildNot(builder, sign_mask, "magnitude_mask"), "rhs_magnitude"), zero, "rhs_zero"),
                        "both_zero");
                    auto* equal = LLVMBuildOr(builder, LLVMBuildICmp(builder, LLVMIntEQ, lhs, rhs, "bits_equal"), zero_pair, "fp_equal");
                    auto* less = LLVMBuildICmp(builder, LLVMIntULT, sortable(lhs), sortable(rhs), "fp_less");
                    value = LLVMBuildSelect(builder, unordered, LLVMConstInt(i64, 0x30000000, 0),
                        LLVMBuildSelect(builder, equal, LLVMConstInt(i64, 0x60000000, 0),
                            LLVMBuildSelect(builder, less, LLVMConstInt(i64, 0x80000000, 0),
                                LLVMConstInt(i64, 0x20000000, 0), "greater_or_less"), "equal_or_ordered"), "fp_nzcv");
                    break;
                }
                case IR::Opcode::FPAdd64:
                case IR::Opcode::FPAdd32:
                case IR::Opcode::FPSub64:
                case IR::Opcode::FPSub32:
                case IR::Opcode::FPMul64:
                case IR::Opcode::FPMul32:
                case IR::Opcode::FPDiv64:
                case IR::Opcode::FPDiv32: {
                    const bool word = inst.GetOpcode() == IR::Opcode::FPDiv32 ||
                        inst.GetOpcode() == IR::Opcode::FPAdd32 || inst.GetOpcode() == IR::Opcode::FPSub32 ||
                        inst.GetOpcode() == IR::Opcode::FPMul32;
                    auto* integer_type = word ? i32 : i64;
                    auto* lhs = resolve(inst.GetArg(0), integer_type);
                    auto* rhs = resolve(inst.GetArg(1), integer_type);
                    auto* float_type = word ? LLVMFloatTypeInContext(ctx) : LLVMDoubleTypeInContext(ctx);
                    auto* left = LLVMBuildBitCast(builder, lhs, float_type, "left_double");
                    auto* right = LLVMBuildBitCast(builder, rhs, float_type, "right_double");
                    const bool add = inst.GetOpcode() == IR::Opcode::FPAdd64 || inst.GetOpcode() == IR::Opcode::FPAdd32;
                    const bool multiply = inst.GetOpcode() == IR::Opcode::FPMul64 || inst.GetOpcode() == IR::Opcode::FPMul32;
                    const bool divide = inst.GetOpcode() == IR::Opcode::FPDiv64 || inst.GetOpcode() == IR::Opcode::FPDiv32;
                    const char* intrinsic_name = add ? word ? "llvm.experimental.constrained.fadd.f32" :
                                                          "llvm.experimental.constrained.fadd.f64" :
                        multiply ? word ? "llvm.experimental.constrained.fmul.f32" :
                                          "llvm.experimental.constrained.fmul.f64" :
                        divide ? word ? "llvm.experimental.constrained.fdiv.f32" :
                                        "llvm.experimental.constrained.fdiv.f64" :
                                   word ? "llvm.experimental.constrained.fsub.f32" :
                                          "llvm.experimental.constrained.fsub.f64";
                    auto* intrinsic = LLVMGetNamedFunction(module, intrinsic_name);
                    LLVMTypeRef fp_params[] = {float_type, float_type, LLVMMetadataTypeInContext(ctx), LLVMMetadataTypeInContext(ctx)};
                    auto* fp_type = LLVMFunctionType(float_type, fp_params, 4, 0);
                    if (!intrinsic) intrinsic = LLVMAddFunction(module, intrinsic_name, fp_type);
                    LLVMValueRef fp_args[] = {
                        left, right,
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "round.dynamic", 13)),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "fpexcept.strict", 15)),
                    };
                    auto* computed = LLVMBuildCall2(builder, fp_type, intrinsic, fp_args, 4,
                        add ? "fp_add" : multiply ? "fp_mul" : divide ? "fp_div" : "fp_sub");
                    LLVMAddCallSiteAttribute(computed, LLVMAttributeFunctionIndex, strictfp);
                    auto* bits = LLVMBuildBitCast(builder, computed, integer_type, "fp_bits");
                    const auto exponent = LLVMConstInt(integer_type, word ? 0x7f800000ULL : 0x7ff0000000000000ULL, 0);
                    const auto fraction = LLVMConstInt(integer_type, word ? 0x007fffffULL : 0x000fffffffffffffULL, 0);
                    const auto quiet = LLVMConstInt(integer_type, word ? 0x00400000ULL : 0x0008000000000000ULL, 0);
                    auto is_nan = [&](LLVMValueRef input) {
                        auto* exp = LLVMBuildAnd(builder, input, exponent, "fp_exponent");
                        auto* frac = LLVMBuildAnd(builder, input, fraction, "fp_fraction");
                        return LLVMBuildAnd(builder, LLVMBuildICmp(builder, LLVMIntEQ, exp, exponent, "max_exponent"),
                            LLVMBuildICmp(builder, LLVMIntNE, frac, LLVMConstInt(integer_type, 0, 0), "nonzero_fraction"), "is_nan");
                    };
                    auto is_signaling = [&](LLVMValueRef input) {
                        return LLVMBuildAnd(builder, is_nan(input),
                            LLVMBuildICmp(builder, LLVMIntEQ, LLVMBuildAnd(builder, input, quiet, "quiet_bit"),
                                LLVMConstInt(integer_type, 0, 0), "is_signaling"), "signaling_nan");
                    };
                    auto* selected_nan = LLVMBuildSelect(builder, is_signaling(lhs), lhs,
                        LLVMBuildSelect(builder, is_signaling(rhs), rhs,
                            LLVMBuildSelect(builder, is_nan(lhs), lhs, rhs, "first_nan"), "signaling_rhs"), "signaling_lhs");
                    auto* canonical = LLVMBuildOr(builder, selected_nan, quiet, "quiet_nan");
                    auto* any_operand_nan = LLVMBuildOr(builder, is_nan(lhs), is_nan(rhs), "operand_nan");
                    auto* fpcr = LLVMBuildLoad2(builder, i64, fpcr_slot, "fpcr");
                    auto* default_nan = LLVMBuildICmp(builder, LLVMIntNE,
                        LLVMBuildAnd(builder, fpcr, LLVMConstInt(i64, 1ULL << 25, 0), "dn_bit"),
                        LLVMConstInt(i64, 0, 0), "use_default_nan");
                    value = LLVMBuildSelect(builder, is_nan(bits),
                        LLVMBuildSelect(builder, default_nan, LLVMConstInt(integer_type,
                            word ? 0x7fc00000ULL : 0x7ff8000000000000ULL, 0),
                            LLVMBuildSelect(builder, any_operand_nan, canonical,
                                LLVMConstInt(integer_type, word ? 0x7fc00000ULL : 0x7ff8000000000000ULL, 0),
                                "propagated_nan"), "nan_mode"),
                        bits, "fp_result");
                    break;
                }
                case IR::Opcode::FPSqrt32:
                case IR::Opcode::FPSqrt64: {
                    const bool word = inst.GetOpcode() == IR::Opcode::FPSqrt32;
                    const auto integer_type = word ? i32 : i64;
                    auto* source = resolve(inst.GetArg(0), integer_type);
                    auto* float_type = word ? LLVMFloatTypeInContext(ctx) : LLVMDoubleTypeInContext(ctx);
                    const char* intrinsic_name = word ? "llvm.experimental.constrained.sqrt.f32" :
                                                        "llvm.experimental.constrained.sqrt.f64";
                    auto* intrinsic = LLVMGetNamedFunction(module, intrinsic_name);
                    LLVMTypeRef params[] = {float_type, LLVMMetadataTypeInContext(ctx), LLVMMetadataTypeInContext(ctx)};
                    auto* intrinsic_type = LLVMFunctionType(float_type, params, 3, 0);
                    if (!intrinsic) intrinsic = LLVMAddFunction(module, intrinsic_name, intrinsic_type);
                    LLVMValueRef args[] = {
                        LLVMBuildBitCast(builder, source, float_type, "sqrt_input"),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "round.dynamic", 13)),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "fpexcept.strict", 15)),
                    };
                    auto* computed = LLVMBuildCall2(builder, intrinsic_type, intrinsic, args, 3, "fp_sqrt");
                    LLVMAddCallSiteAttribute(computed, LLVMAttributeFunctionIndex, strictfp);
                    auto* bits = LLVMBuildBitCast(builder, computed, integer_type, "sqrt_bits");
                    auto* exponent = LLVMConstInt(integer_type, word ? 0x7f800000ULL : 0x7ff0000000000000ULL, 0);
                    auto* fraction = LLVMConstInt(integer_type, word ? 0x007fffffULL : 0x000fffffffffffffULL, 0);
                    auto* quiet = LLVMConstInt(integer_type, word ? 0x00400000ULL : 0x0008000000000000ULL, 0);
                    auto is_nan = [&](LLVMValueRef input) {
                        return LLVMBuildAnd(builder,
                            LLVMBuildICmp(builder, LLVMIntEQ, LLVMBuildAnd(builder, input, exponent, "sqrt_exponent"),
                                exponent, "sqrt_max_exponent"),
                            LLVMBuildICmp(builder, LLVMIntNE, LLVMBuildAnd(builder, input, fraction, "sqrt_fraction"),
                                LLVMConstInt(integer_type, 0, 0), "sqrt_fraction_nonzero"), "sqrt_is_nan");
                    };
                    auto* fpcr = LLVMBuildLoad2(builder, i64, fpcr_slot, "fpcr");
                    auto* default_nan = LLVMBuildICmp(builder, LLVMIntNE,
                        LLVMBuildAnd(builder, fpcr, LLVMConstInt(i64, 1ULL << 25, 0), "sqrt_dn_bit"),
                        LLVMConstInt(i64, 0, 0), "sqrt_default_nan");
                    value = LLVMBuildSelect(builder, is_nan(bits),
                        LLVMBuildSelect(builder, default_nan, LLVMConstInt(integer_type,
                            word ? 0x7fc00000ULL : 0x7ff8000000000000ULL, 0),
                            LLVMBuildSelect(builder, is_nan(source), LLVMBuildOr(builder, source, quiet, "sqrt_quiet_nan"),
                                LLVMConstInt(integer_type, word ? 0x7fc00000ULL : 0x7ff8000000000000ULL, 0),
                                "sqrt_nan_input"), "sqrt_nan_mode"),
                        bits, "sqrt_result");
                    break;
                }
                case IR::Opcode::FPRoundInt32:
                case IR::Opcode::FPRoundInt64: {
                    const bool word = inst.GetOpcode() == IR::Opcode::FPRoundInt32;
                    auto* integer_type = word ? i32 : i64;
                    auto* float_type = word ? LLVMFloatTypeInContext(ctx) : LLVMDoubleTypeInContext(ctx);
                    auto* source = resolve(inst.GetArg(0), integer_type);
                    const bool tie_away = inst.GetArg(1).GetImmediateAsU64() ==
                        static_cast<std::uint64_t>(FP::RoundingMode::ToNearest_TieAwayFromZero);
                    const char* intrinsic_name = tie_away ? "llvm.experimental.constrained.round.f64" :
                        word ? "llvm.experimental.constrained.floor.f32" : "llvm.experimental.constrained.floor.f64";
                    auto* intrinsic = LLVMGetNamedFunction(module, intrinsic_name);
                    LLVMTypeRef params[] = {float_type, LLVMMetadataTypeInContext(ctx)};
                    auto* intrinsic_type = LLVMFunctionType(float_type, params, 2, 0);
                    if (!intrinsic) intrinsic = LLVMAddFunction(module, intrinsic_name, intrinsic_type);
                    LLVMValueRef args[] = {
                        LLVMBuildBitCast(builder, source, float_type, "round_input"),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "fpexcept.strict", 15)),
                    };
                    auto* computed = LLVMBuildCall2(builder, intrinsic_type, intrinsic, args, 2, "round_floor");
                    LLVMAddCallSiteAttribute(computed, LLVMAttributeFunctionIndex, strictfp);
                    auto* bits = LLVMBuildBitCast(builder, computed, integer_type, "round_bits");
                    auto* exponent = LLVMConstInt(integer_type, word ? 0x7f800000ULL : 0x7ff0000000000000ULL, 0);
                    auto* fraction = LLVMConstInt(integer_type, word ? 0x007fffffULL : 0x000fffffffffffffULL, 0);
                    auto* quiet = LLVMConstInt(integer_type, word ? 0x00400000ULL : 0x0008000000000000ULL, 0);
                    auto* zero = LLVMConstInt(integer_type, 0, 0);
                    auto is_nan = [&](LLVMValueRef input) {
                        return LLVMBuildAnd(builder,
                            LLVMBuildICmp(builder, LLVMIntEQ,
                                LLVMBuildAnd(builder, input, exponent, "round_exponent"), exponent, "round_max_exponent"),
                            LLVMBuildICmp(builder, LLVMIntNE,
                                LLVMBuildAnd(builder, input, fraction, "round_fraction"), zero, "round_fraction_nonzero"), "round_nan");
                    };
                    auto* fpcr = LLVMBuildLoad2(builder, i64, fpcr_slot, "fpcr");
                    auto* dn = LLVMBuildICmp(builder, LLVMIntNE,
                        LLVMBuildAnd(builder, fpcr, LLVMConstInt(i64, 1ULL << 25, 0), "dn_bit"),
                        LLVMConstInt(i64, 0, 0), "round_default_nan");
                    if (tie_away) {
                        auto* signaling = LLVMBuildAnd(builder, is_nan(source),
                            LLVMBuildICmp(builder, LLVMIntEQ,
                                LLVMBuildAnd(builder, source, quiet, "quiet_bit"), zero, "signaling_bit"),
                            "signaling_nan");
                        auto* flushed = LLVMBuildAnd(builder,
                            LLVMBuildICmp(builder, LLVMIntNE,
                                LLVMBuildAnd(builder, fpcr, LLVMConstInt(i64, 1ULL << 24, 0), "fz_bit"),
                                LLVMConstInt(i64, 0, 0), "round_fz"),
                            LLVMBuildAnd(builder,
                                LLVMBuildICmp(builder, LLVMIntEQ,
                                    LLVMBuildAnd(builder, source, exponent, "round_source_exponent"), zero, "zero_exponent"),
                                LLVMBuildICmp(builder, LLVMIntNE,
                                    LLVMBuildAnd(builder, source, fraction, "round_source_fraction"), zero, "nonzero_fraction"),
                                "round_subnormal"), "flushed_round_input");
                        LLVMBuildStore(builder, LLVMBuildOr(builder,
                            LLVMBuildLoad2(builder, i64, fpsr_slot, "round_fpsr"),
                            LLVMBuildOr(builder, LLVMBuildZExt(builder, signaling, i64, "invalid_round"),
                                LLVMBuildShl(builder, LLVMBuildZExt(builder, flushed, i64, "denormal_round"),
                                    LLVMConstInt(i64, 7, 0), "input_denormal_flag"), "round_flags"),
                            "updated_round_fpsr"), fpsr_slot);
                    }
                    value = LLVMBuildSelect(builder, is_nan(bits),
                        LLVMBuildSelect(builder, dn,
                            LLVMConstInt(integer_type, word ? 0x7fc00000ULL : 0x7ff8000000000000ULL, 0),
                            LLVMBuildSelect(builder, is_nan(source), LLVMBuildOr(builder, source, quiet, "round_quiet_nan"),
                                LLVMConstInt(integer_type, word ? 0x7fc00000ULL : 0x7ff8000000000000ULL, 0),
                                "round_nan_source"), "round_nan_mode"), bits, "round_result");
                    break;
                }
                case IR::Opcode::FPFixedU32ToDouble:
                case IR::Opcode::FPFixedS32ToDouble: {
                    auto* float_type = LLVMDoubleTypeInContext(ctx);
                    auto* integer = resolve(inst.GetArg(0), i32);
                    auto* converted = inst.GetOpcode() == IR::Opcode::FPFixedU32ToDouble ?
                        LLVMBuildUIToFP(builder, integer, float_type, "unsigned_to_double") :
                        LLVMBuildSIToFP(builder, integer, float_type, "signed_to_double");
                    const auto fbits = inst.GetArg(1).GetImmediateAsU64();
                    if (fbits != 0) {
                        auto* scale_bits = LLVMConstInt(i64, (1023ULL - fbits) << 52, 0);
                        auto* scale = LLVMConstBitCast(scale_bits, float_type);
                        converted = LLVMBuildFMul(builder, converted, scale, "fixed_to_double");
                    }
                    value = LLVMBuildBitCast(builder, converted, i64, "fixed_double_bits");
                    break;
                }
                case IR::Opcode::FPFixedU32ToSingle:
                case IR::Opcode::FPFixedS32ToSingle: {
                    const bool signed_word = inst.GetOpcode() == IR::Opcode::FPFixedS32ToSingle;
                    const auto fbits = inst.GetArg(1).GetImmediateAsU64();
                    const bool dynamic_rounding = fbits != 0;
                    auto* source = resolve(inst.GetArg(0), i32);
                    auto* float_type = LLVMFloatTypeInContext(ctx);
                    const char* intrinsic_name = signed_word ? "llvm.experimental.constrained.sitofp.f32.i32" :
                        "llvm.experimental.constrained.uitofp.f32.i32";
                    auto* intrinsic = LLVMGetNamedFunction(module, intrinsic_name);
                    LLVMTypeRef params[] = {i32, LLVMMetadataTypeInContext(ctx), LLVMMetadataTypeInContext(ctx)};
                    auto* intrinsic_type = LLVMFunctionType(float_type, params, 3, 0);
                    if (!intrinsic) intrinsic = LLVMAddFunction(module, intrinsic_name, intrinsic_type);
                    LLVMValueRef args[] = {
                        source,
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx,
                            dynamic_rounding ? "round.dynamic" : "round.tonearest",
                            dynamic_rounding ? 13 : 15)),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "fpexcept.strict", 15)),
                    };
                    auto* converted = LLVMBuildCall2(builder, intrinsic_type, intrinsic, args, 3, "fixed_to_single");
                    LLVMAddCallSiteAttribute(converted, LLVMAttributeFunctionIndex, strictfp);
                    if (fbits != 0) {
                        converted = LLVMBuildFMul(builder, converted,
                            LLVMConstReal(float_type, signed_word ? 0.25 : 0.125), "scaled_fixed_to_single");
                    }
                    value = LLVMBuildBitCast(builder, converted, i32, "fixed_single_bits");
                    break;
                }
                case IR::Opcode::FPFixedS64ToSingle:
                case IR::Opcode::FPFixedS64ToDouble:
                case IR::Opcode::FPFixedU64ToDouble: {
                    const bool single = inst.GetOpcode() == IR::Opcode::FPFixedS64ToSingle;
                    const bool unsigned_long = inst.GetOpcode() == IR::Opcode::FPFixedU64ToDouble;
                    auto* float_type = single ? LLVMFloatTypeInContext(ctx) : LLVMDoubleTypeInContext(ctx);
                    const char* intrinsic_name = unsigned_long ? "llvm.experimental.constrained.uitofp.f64.i64" :
                        single ? "llvm.experimental.constrained.sitofp.f32.i64" :
                                 "llvm.experimental.constrained.sitofp.f64.i64";
                    auto* intrinsic = LLVMGetNamedFunction(module, intrinsic_name);
                    LLVMTypeRef params[] = {i64, LLVMMetadataTypeInContext(ctx), LLVMMetadataTypeInContext(ctx)};
                    auto* intrinsic_type = LLVMFunctionType(float_type, params, 3, 0);
                    if (!intrinsic) intrinsic = LLVMAddFunction(module, intrinsic_name, intrinsic_type);
                    LLVMValueRef args[] = {
                        resolve(inst.GetArg(0), i64),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "round.dynamic", 13)),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "fpexcept.strict", 15)),
                    };
                    auto* converted = LLVMBuildCall2(builder, intrinsic_type, intrinsic, args, 3, "long_to_fp");
                    LLVMAddCallSiteAttribute(converted, LLVMAttributeFunctionIndex, strictfp);
                    value = LLVMBuildBitCast(builder, converted, single ? i32 : i64, "long_fp_bits");
                    break;
                }
                case IR::Opcode::FPDoubleToFixedU32: {
                    auto* bits = resolve(inst.GetArg(0), i64);
                    if (inst.GetArg(2).GetImmediateAsU64() ==
                        static_cast<std::uint64_t>(FP::RoundingMode::TowardsPlusInfinity)) {
                        LLVMTypeRef params[] = {i64, pointer};
                        auto* callback_type = LLVMFunctionType(i32, params, 2, 0);
                        auto* callback = LLVMConstIntToPtr(LLVMConstInt(i64,
                            reinterpret_cast<std::uintptr_t>(&ProbeDoubleToUnsignedWordCeil), 0), pointer);
                        LLVMValueRef args[] = {bits, state};
                        value = LLVMBuildCall2(builder, callback_type, callback, args, 2, "ceil_unsigned_word");
                        break;
                    }
                    const auto zero = LLVMConstInt(i64, 0, 0);
                    const auto max_word = LLVMConstInt(i64, 0x41efffffffe00000ULL, 0);
                    const auto word_limit = LLVMConstInt(i64, 0x41f0000000000000ULL, 0);
                    auto* magnitude = LLVMBuildAnd(builder, bits, LLVMConstInt(i64, 0x7fffffffffffffffULL, 0), "fp_magnitude");
                    auto* negative = LLVMBuildICmp(builder, LLVMIntNE,
                        LLVMBuildAnd(builder, bits, LLVMConstInt(i64, 0x8000000000000000ULL, 0), "fp_sign"), zero, "negative");
                    auto* nan = LLVMBuildAnd(builder,
                        LLVMBuildICmp(builder, LLVMIntEQ,
                            LLVMBuildAnd(builder, magnitude, LLVMConstInt(i64, 0x7ff0000000000000ULL, 0), "fp_exponent"),
                            LLVMConstInt(i64, 0x7ff0000000000000ULL, 0), "max_exponent"),
                        LLVMBuildICmp(builder, LLVMIntNE,
                            LLVMBuildAnd(builder, magnitude, LLVMConstInt(i64, 0x000fffffffffffffULL, 0), "fp_fraction"),
                            zero, "nonzero_fraction"), "nan");
                    auto* fpcr = LLVMBuildLoad2(builder, i64, fpcr_slot, "fpcr");
                    auto* fz = LLVMBuildICmp(builder, LLVMIntNE,
                        LLVMBuildAnd(builder, fpcr, LLVMConstInt(i64, 1ULL << 24, 0), "fz_bit"), zero, "fz");
                    auto* denormal = LLVMBuildAnd(builder,
                        LLVMBuildICmp(builder, LLVMIntNE, magnitude, zero, "nonzero_input"),
                        LLVMBuildICmp(builder, LLVMIntULT, magnitude,
                            LLVMConstInt(i64, 0x0010000000000000ULL, 0), "subnormal_input"), "denormal");
                    auto* flushed = LLVMBuildAnd(builder, fz, denormal, "flushed_input");
                    auto* positive_overflow = LLVMBuildAnd(builder, LLVMBuildNot(builder, negative, "positive"),
                        LLVMBuildAnd(builder, LLVMBuildICmp(builder, LLVMIntUGE, bits, word_limit, "above_u32"),
                            LLVMBuildNot(builder, nan, "not_nan"), "positive_overflow"), "overflow");
                    auto* invalid = LLVMBuildOr(builder, nan,
                        LLVMBuildOr(builder, positive_overflow,
                            LLVMBuildAnd(builder, negative,
                                LLVMBuildAnd(builder, LLVMBuildICmp(builder, LLVMIntNE, magnitude, zero, "negative_nonzero"),
                                    LLVMBuildNot(builder, flushed, "not_flushed"), "negative_invalid"), "signed_invalid"),
                            "range_invalid"), "invalid");
                    auto* near_limit = LLVMBuildAnd(builder, LLVMBuildICmp(builder, LLVMIntUGT, bits, max_word, "fractional_limit"),
                        LLVMBuildICmp(builder, LLVMIntULT, bits, word_limit, "below_limit"), "near_limit");
                    auto* flags = LLVMBuildOr(builder, LLVMBuildZExt(builder, invalid, i64, "ioc"),
                        LLVMBuildOr(builder, LLVMBuildShl(builder, LLVMBuildZExt(builder, near_limit, i64, "ixc"),
                                LLVMConstInt(i64, 4, 0), "inexact_bit"),
                            LLVMBuildShl(builder, LLVMBuildZExt(builder, flushed, i64, "idc"),
                                LLVMConstInt(i64, 7, 0), "denormal_bit"), "additional_flags"), "conversion_flags");
                    LLVMBuildStore(builder, LLVMBuildOr(builder, LLVMBuildLoad2(builder, i64, fpsr_slot, "fpsr"),
                        flags, "updated_fpsr"), fpsr_slot);

                    auto* safe = LLVMBuildAnd(builder, LLVMBuildNot(builder, negative, "nonnegative"),
                        LLVMBuildAnd(builder, LLVMBuildICmp(builder, LLVMIntULT, bits, word_limit, "in_range"),
                            LLVMBuildNot(builder, flushed, "not_denormal"), "finite_range"), "safe_input");
                    auto* input = LLVMBuildBitCast(builder, LLVMBuildSelect(builder, safe, bits, zero, "sanitized_bits"),
                        LLVMDoubleTypeInContext(ctx), "safe_double");
                    auto* intrinsic = LLVMGetNamedFunction(module, "llvm.experimental.constrained.fptoui.i32.f64");
                    LLVMTypeRef params[] = {LLVMDoubleTypeInContext(ctx), LLVMMetadataTypeInContext(ctx)};
                    auto* intrinsic_type = LLVMFunctionType(i32, params, 2, 0);
                    if (!intrinsic) intrinsic = LLVMAddFunction(module, "llvm.experimental.constrained.fptoui.i32.f64", intrinsic_type);
                    LLVMValueRef args[] = {input, LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "fpexcept.strict", 15))};
                    auto* converted = LLVMBuildCall2(builder, intrinsic_type, intrinsic, args, 2, "to_unsigned_word");
                    LLVMAddCallSiteAttribute(converted, LLVMAttributeFunctionIndex, strictfp);
                    value = LLVMBuildSelect(builder, positive_overflow, LLVMConstInt(i32, 0xffffffffULL, 0),
                                            converted, "saturated_word");
                    break;
                }
                case IR::Opcode::FPSingleToFixedU32: {
                    auto* source = resolve(inst.GetArg(0), i32);
                    if (inst.GetArg(2).GetImmediateAsU64() ==
                        static_cast<std::uint64_t>(FP::RoundingMode::TowardsZero)) {
                        LLVMTypeRef params[] = {i32, pointer};
                        auto* callback_type = LLVMFunctionType(i32, params, 2, 0);
                        auto* callback = LLVMConstIntToPtr(LLVMConstInt(i64,
                            reinterpret_cast<std::uintptr_t>(&ProbeSingleToUnsignedWordTrunc), 0), pointer);
                        LLVMValueRef args[] = {source, state};
                        value = LLVMBuildCall2(builder, callback_type, callback, args, 2, "trunc_unsigned_word");
                        break;
                    }
                    auto* float_type = LLVMFloatTypeInContext(ctx);
                    auto* floor_intrinsic = LLVMGetNamedFunction(module, "llvm.experimental.constrained.floor.f32");
                    LLVMTypeRef floor_params[] = {float_type, LLVMMetadataTypeInContext(ctx)};
                    auto* floor_type = LLVMFunctionType(float_type, floor_params, 2, 0);
                    if (!floor_intrinsic) floor_intrinsic = LLVMAddFunction(module, "llvm.experimental.constrained.floor.f32", floor_type);
                    LLVMValueRef floor_args[] = {
                        LLVMBuildBitCast(builder, source, float_type, "unsigned_input"),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "fpexcept.strict", 15)),
                    };
                    auto* rounded = LLVMBuildCall2(builder, floor_type, floor_intrinsic, floor_args, 2, "unsigned_floor");
                    LLVMAddCallSiteAttribute(rounded, LLVMAttributeFunctionIndex, strictfp);
                    auto* bits = LLVMBuildBitCast(builder, rounded, i32, "unsigned_floor_bits");
                    auto* zero = LLVMConstInt(i32, 0, 0);
                    auto* source_magnitude = LLVMBuildAnd(builder, source,
                        LLVMConstInt(i32, 0x7fffffff, 0), "source_magnitude");
                    auto* source_nan = LLVMBuildICmp(builder, LLVMIntUGT, source_magnitude,
                        LLVMConstInt(i32, 0x7f800000, 0), "source_nan");
                    auto* fpcr = LLVMBuildLoad2(builder, i64, fpcr_slot, "fpcr");
                    auto* fz = LLVMBuildICmp(builder, LLVMIntNE,
                        LLVMBuildAnd(builder, fpcr, LLVMConstInt(i64, 1ULL << 24, 0), "fz_bit"),
                        LLVMConstInt(i64, 0, 0), "unsigned_fz");
                    auto* subnormal = LLVMBuildAnd(builder,
                        LLVMBuildICmp(builder, LLVMIntNE, source_magnitude, zero, "source_nonzero"),
                        LLVMBuildICmp(builder, LLVMIntULT, source_magnitude,
                            LLVMConstInt(i32, 0x00800000, 0), "source_subnormal"), "subnormal_input");
                    auto* inexact = LLVMBuildAnd(builder,
                        LLVMBuildICmp(builder, LLVMIntNE, source, bits, "rounded_input"),
                        LLVMBuildAnd(builder, LLVMBuildNot(builder, source_nan, "not_nan"),
                            LLVMBuildNot(builder, LLVMBuildAnd(builder, fz, subnormal, "flushed_input"),
                                "not_flushed"), "inexact_candidate"), "unsigned_inexact");
                    auto* sign = LLVMBuildICmp(builder, LLVMIntNE,
                        LLVMBuildAnd(builder, bits, LLVMConstInt(i32, 0x80000000, 0), "unsigned_sign"),
                        zero, "negative");
                    auto* nonzero = LLVMBuildICmp(builder, LLVMIntNE,
                        LLVMBuildAnd(builder, bits, LLVMConstInt(i32, 0x7fffffff, 0), "unsigned_magnitude"),
                        zero, "nonzero");
                    auto* overflow = LLVMBuildAnd(builder, LLVMBuildNot(builder, sign, "positive"),
                        LLVMBuildAnd(builder, LLVMBuildICmp(builder, LLVMIntUGE, bits,
                            LLVMConstInt(i32, 0x4f800000, 0), "unsigned_overflow"),
                            LLVMBuildNot(builder, source_nan, "not_nan_overflow"), "finite_overflow"), "positive_overflow");
                    auto* invalid = LLVMBuildOr(builder, LLVMBuildAnd(builder, sign, nonzero, "negative_nonzero"),
                        LLVMBuildOr(builder, overflow, source_nan, "overflow_or_nan"), "unsigned_invalid");
                    LLVMBuildStore(builder, LLVMBuildOr(builder,
                        LLVMBuildLoad2(builder, i64, fpsr_slot, "unsigned_fpsr"),
                        LLVMBuildOr(builder, LLVMBuildZExt(builder, invalid, i64, "unsigned_ioc"),
                            LLVMBuildShl(builder, LLVMBuildZExt(builder, inexact, i64, "unsigned_ixc"),
                                LLVMConstInt(i64, 4, 0), "precision_flag"), "unsigned_flags"),
                        "updated_unsigned_fpsr"), fpsr_slot);
                    auto* safe = LLVMBuildICmp(builder, LLVMIntULT, bits,
                        LLVMConstInt(i32, 0x4f800000, 0), "safe_unsigned_input");
                    auto* sanitized = LLVMBuildBitCast(builder,
                        LLVMBuildSelect(builder, safe, bits, zero, "sanitized_unsigned_bits"), float_type, "safe_unsigned_float");
                    auto* conversion = LLVMGetNamedFunction(module, "llvm.experimental.constrained.fptoui.i32.f32");
                    LLVMTypeRef params[] = {float_type, LLVMMetadataTypeInContext(ctx)};
                    auto* conversion_type = LLVMFunctionType(i32, params, 2, 0);
                    if (!conversion) conversion = LLVMAddFunction(module, "llvm.experimental.constrained.fptoui.i32.f32", conversion_type);
                    LLVMValueRef args[] = {sanitized,
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "fpexcept.strict", 15))};
                    auto* converted = LLVMBuildCall2(builder, conversion_type, conversion, args, 2, "unsigned_word");
                    LLVMAddCallSiteAttribute(converted, LLVMAttributeFunctionIndex, strictfp);
                    value = LLVMBuildSelect(builder, overflow, LLVMConstInt(i32, 0xffffffff, 0), converted,
                        "saturated_unsigned_word");
                    break;
                }
                case IR::Opcode::FPSingleToFixedS32: {
                    auto* float_type = LLVMFloatTypeInContext(ctx);
                    auto* double_type = LLVMDoubleTypeInContext(ctx);
                    auto* source = resolve(inst.GetArg(0), i32);
                    auto* input = LLVMBuildBitCast(builder, source, float_type, "signed_single_input");
                    if (inst.GetArg(1).GetImmediateAsU64() == 3) {
                        auto* intrinsic = LLVMGetNamedFunction(module, "llvm.experimental.constrained.fmul.f32");
                        LLVMTypeRef params[] = {float_type, float_type,
                            LLVMMetadataTypeInContext(ctx), LLVMMetadataTypeInContext(ctx)};
                        auto* intrinsic_type = LLVMFunctionType(float_type, params, 4, 0);
                        if (!intrinsic) intrinsic = LLVMAddFunction(module, "llvm.experimental.constrained.fmul.f32", intrinsic_type);
                        LLVMValueRef args[] = {
                            input, LLVMConstReal(float_type, 8.0),
                            LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "round.dynamic", 13)),
                            LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "fpexcept.strict", 15)),
                        };
                        input = LLVMBuildCall2(builder, intrinsic_type, intrinsic, args, 4, "scaled_signed_single");
                        LLVMAddCallSiteAttribute(input, LLVMAttributeFunctionIndex, strictfp);
                    }
                    auto* widened = LLVMBuildFPExt(builder, input, double_type, "signed_single_widened");
                    auto* bits = LLVMBuildBitCast(builder, widened, i64, "signed_single_bits");
                    auto* magnitude = LLVMBuildAnd(builder, bits,
                        LLVMConstInt(i64, 0x7fffffffffffffffULL, 0), "signed_single_magnitude");
                    auto* nan = LLVMBuildICmp(builder, LLVMIntUGT, magnitude,
                        LLVMConstInt(i64, 0x7ff0000000000000ULL, 0), "signed_single_nan");
                    auto* negative_overflow = LLVMBuildAnd(builder,
                        LLVMBuildICmp(builder, LLVMIntUGT, bits,
                            LLVMConstInt(i64, 0xc1e0000000000000ULL, 0), "signed_single_below_minimum"),
                        LLVMBuildNot(builder, nan, "signed_single_not_nan"), "signed_single_negative_overflow");
                    auto* positive_overflow = LLVMBuildICmp(builder, LLVMIntUGT,
                        LLVMBuildAnd(builder, bits, LLVMConstInt(i64, 0x7fffffffffffffffULL, 0), "positive_magnitude"),
                        LLVMConstInt(i64, 0x41dfffffffc00000ULL, 0), "signed_single_positive_overflow");
                    positive_overflow = LLVMBuildAnd(builder, positive_overflow,
                        LLVMBuildICmp(builder, LLVMIntEQ,
                            LLVMBuildAnd(builder, bits, LLVMConstInt(i64, 0x8000000000000000ULL, 0), "sign_bit"),
                            LLVMConstInt(i64, 0, 0), "positive_sign"), "positive_clamp");
                    auto* invalid = LLVMBuildOr(builder, nan,
                        LLVMBuildOr(builder, negative_overflow, positive_overflow, "signed_single_overflow"),
                        "signed_single_invalid");
                    LLVMBuildStore(builder, LLVMBuildOr(builder, LLVMBuildLoad2(builder, i64, fpsr_slot, "fpsr"),
                        LLVMBuildZExt(builder, invalid, i64, "invalid_bit"), "signed_single_fpsr"), fpsr_slot);
                    auto* sanitized = LLVMBuildSelect(builder, LLVMBuildOr(builder, nan, negative_overflow,
                        "invalid_input"), LLVMConstReal(double_type, 0.0),
                        LLVMBuildSelect(builder, positive_overflow, LLVMConstReal(double_type, 2147483647.0),
                            widened, "clamped_positive"), "sanitized_signed_single");
                    auto* intrinsic = LLVMGetNamedFunction(module, "llvm.experimental.constrained.fptosi.i32.f64");
                    LLVMTypeRef params[] = {double_type, LLVMMetadataTypeInContext(ctx)};
                    auto* intrinsic_type = LLVMFunctionType(i32, params, 2, 0);
                    if (!intrinsic) intrinsic = LLVMAddFunction(module, "llvm.experimental.constrained.fptosi.i32.f64", intrinsic_type);
                    LLVMValueRef args[] = {sanitized,
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "fpexcept.strict", 15))};
                    auto* converted = LLVMBuildCall2(builder, intrinsic_type, intrinsic, args, 2, "signed_single_word");
                    LLVMAddCallSiteAttribute(converted, LLVMAttributeFunctionIndex, strictfp);
                    value = LLVMBuildSelect(builder, negative_overflow, LLVMConstInt(i32, 0x80000000ULL, 0),
                        converted, "signed_single_result");
                    break;
                }
                case IR::Opcode::FPDoubleToFixedS64:
                case IR::Opcode::FPDoubleToFixedS32: {
                    const bool word = inst.GetOpcode() == IR::Opcode::FPDoubleToFixedS32;
                    auto* result_type = word ? i32 : i64;
                    auto* bits = resolve(inst.GetArg(0), i64);
                    if (!word && (inst.GetArg(2).GetImmediateAsU64() ==
                        static_cast<std::uint64_t>(FP::RoundingMode::TowardsMinusInfinity) ||
                        inst.GetArg(2).GetImmediateAsU64() ==
                        static_cast<std::uint64_t>(FP::RoundingMode::TowardsPlusInfinity))) {
                        LLVMTypeRef params[] = {i64, pointer, i64};
                        auto* callback_type = LLVMFunctionType(i64, params, 3, 0);
                        auto* callback = LLVMConstIntToPtr(LLVMConstInt(i64,
                            reinterpret_cast<std::uintptr_t>(&ProbeDoubleToSignedDirected), 0), pointer);
                        LLVMValueRef args[] = {bits, state, LLVMConstInt(i64, inst.GetArg(2).GetImmediateAsU64(), 0)};
                        value = LLVMBuildCall2(builder, callback_type, callback, args, 3, "directed_signed_long");
                        break;
                    }
                    if (word && inst.GetArg(2).GetImmediateAsU64() ==
                        static_cast<std::uint64_t>(FP::RoundingMode::TowardsMinusInfinity)) {
                        LLVMTypeRef params[] = {i64, pointer};
                        auto* callback_type = LLVMFunctionType(i32, params, 2, 0);
                        auto* callback = LLVMConstIntToPtr(LLVMConstInt(i64,
                            reinterpret_cast<std::uintptr_t>(&ProbeDoubleToSignedWordFloor), 0), pointer);
                        LLVMValueRef args[] = {bits, state};
                        value = LLVMBuildCall2(builder, callback_type, callback, args, 2, "floor_signed_word");
                        break;
                    }
                    if (inst.GetArg(2).GetImmediateAsU64() ==
                        static_cast<std::uint64_t>(FP::RoundingMode::ToNearest_TieAwayFromZero)) {
                        LLVMTypeRef params[] = {i64, pointer};
                        auto* callback_type = LLVMFunctionType(i64, params, 2, 0);
                        auto* callback = LLVMConstIntToPtr(LLVMConstInt(i64,
                            reinterpret_cast<std::uintptr_t>(&ProbeDoubleToSignedTieAway), 0), pointer);
                        LLVMValueRef args[] = {bits, state};
                        value = LLVMBuildCall2(builder, callback_type, callback, args, 2, "tie_away_signed_fixed");
                        break;
                    }
                    auto* magnitude = LLVMBuildAnd(builder, bits,
                        LLVMConstInt(i64, 0x7fffffffffffffffULL, 0), "signed_magnitude");
                    auto* negative = LLVMBuildICmp(builder, LLVMIntNE,
                        LLVMBuildAnd(builder, bits, LLVMConstInt(i64, 0x8000000000000000ULL, 0), "signed_sign"),
                        LLVMConstInt(i64, 0, 0), "signed_negative");
                    auto* bound = LLVMConstInt(i64, word ? 0x41e0000000000000ULL : 0x43e0000000000000ULL, 0);
                    auto* safe = LLVMBuildSelect(builder, negative,
                        LLVMBuildICmp(builder, LLVMIntULE, magnitude, bound, "negative_in_range"),
                        LLVMBuildICmp(builder, LLVMIntULT, magnitude, bound, "positive_in_range"), "signed_in_range");
                    auto* native = LLVMAppendBasicBlockInContext(ctx, function, "signed_native");
                    auto* fallback = LLVMAppendBasicBlockInContext(ctx, function, "signed_fallback");
                    auto* joined = LLVMAppendBasicBlockInContext(ctx, function, "signed_joined");
                    LLVMBuildCondBr(builder, safe, native, fallback);

                    LLVMPositionBuilderAtEnd(builder, native);
                    auto* input = LLVMBuildBitCast(builder, bits, LLVMDoubleTypeInContext(ctx), "signed_double");
                    const char* intrinsic_name = word ? "llvm.experimental.constrained.fptosi.i32.f64" :
                                                        "llvm.experimental.constrained.fptosi.i64.f64";
                    auto* intrinsic = LLVMGetNamedFunction(module, intrinsic_name);
                    LLVMTypeRef params[] = {LLVMDoubleTypeInContext(ctx), LLVMMetadataTypeInContext(ctx)};
                    auto* intrinsic_type = LLVMFunctionType(result_type, params, 2, 0);
                    if (!intrinsic) intrinsic = LLVMAddFunction(module, intrinsic_name, intrinsic_type);
                    LLVMValueRef args[] = {input, LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "fpexcept.strict", 15))};
                    auto* native_result = LLVMBuildCall2(builder, intrinsic_type, intrinsic, args, 2, "signed_fixed");
                    LLVMAddCallSiteAttribute(native_result, LLVMAttributeFunctionIndex, strictfp);
                    LLVMBuildBr(builder, joined);

                    LLVMPositionBuilderAtEnd(builder, fallback);
                    LLVMTypeRef fallback_params[] = {i64, pointer};
                    auto* fallback_type = LLVMFunctionType(result_type, fallback_params, 2, 0);
                    auto* callback = LLVMConstIntToPtr(LLVMConstInt(i64,
                        word ? reinterpret_cast<std::uintptr_t>(&ProbeDoubleToSignedWordFallback) :
                               reinterpret_cast<std::uintptr_t>(&ProbeDoubleToSignedFallback), 0), pointer);
                    LLVMValueRef fallback_args[] = {bits, state};
                    auto* fallback_result = LLVMBuildCall2(builder, fallback_type, callback, fallback_args, 2, "software_signed_fixed");
                    LLVMBuildBr(builder, joined);

                    LLVMPositionBuilderAtEnd(builder, joined);
                    value = LLVMBuildPhi(builder, result_type, "signed_fixed_result");
                    LLVMValueRef incoming[] = {native_result, fallback_result};
                    LLVMBasicBlockRef blocks[] = {native, fallback};
                    LLVMAddIncoming(value, incoming, blocks, 2);
                    break;
                }
                case IR::Opcode::FPMulAdd64:
                case IR::Opcode::FPMulSub64: {
                    const bool subtract = inst.GetOpcode() == IR::Opcode::FPMulSub64;
                    auto* addend = resolve(inst.GetArg(0), i64);
                    auto* lhs = resolve(inst.GetArg(1), i64);
                    auto* rhs = resolve(inst.GetArg(2), i64);
                    auto* native = LLVMAppendBasicBlockInContext(ctx, function, "fma_native");
                    auto* fallback = LLVMAppendBasicBlockInContext(ctx, function, "fma_fallback");
                    auto* joined = LLVMAppendBasicBlockInContext(ctx, function, "fma_joined");
                    auto* exponent = LLVMConstInt(i64, 0x7ff0000000000000ULL, 0);
                    auto is_nonfinite = [&](LLVMValueRef bits) {
                        return LLVMBuildICmp(builder, LLVMIntEQ,
                            LLVMBuildAnd(builder, bits, exponent, "exponent_bits"), exponent, "nonfinite");
                    };
                    auto* special = LLVMBuildOr(builder, is_nonfinite(addend),
                        LLVMBuildOr(builder, is_nonfinite(lhs), is_nonfinite(rhs), "product_nonfinite"), "nonfinite_operand");
                    auto* fpcr = LLVMBuildLoad2(builder, i64, fpcr_slot, "fpcr");
                    auto* fz = LLVMBuildICmp(builder, LLVMIntNE,
                        LLVMBuildAnd(builder, fpcr, LLVMConstInt(i64, 1ULL << 24, 0), "fz_bit"),
                        LLVMConstInt(i64, 0, 0), "flush_to_zero");
                    LLVMBuildCondBr(builder, LLVMBuildOr(builder, special, fz, "fma_fallback_needed"), fallback, native);

                    LLVMPositionBuilderAtEnd(builder, native);
                    auto* float_type = LLVMDoubleTypeInContext(ctx);
                    LLVMTypeRef fp_params[] = {float_type, float_type, float_type,
                                                LLVMMetadataTypeInContext(ctx), LLVMMetadataTypeInContext(ctx)};
                    auto* fp_type = LLVMFunctionType(float_type, fp_params, 5, 0);
                    constexpr const char* intrinsic_name = "llvm.experimental.constrained.fma.f64";
                    auto* intrinsic = LLVMGetNamedFunction(module, intrinsic_name);
                    if (!intrinsic) intrinsic = LLVMAddFunction(module, intrinsic_name, fp_type);
                    auto* product_lhs = subtract ? LLVMBuildXor(builder, lhs,
                        LLVMConstInt(i64, 0x8000000000000000ULL, 0), "negated_product") : lhs;
                    LLVMValueRef fp_args[] = {
                        LLVMBuildBitCast(builder, product_lhs, float_type, "fma_lhs"),
                        LLVMBuildBitCast(builder, rhs, float_type, "fma_rhs"),
                        LLVMBuildBitCast(builder, addend, float_type, "fma_addend"),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "round.dynamic", 13)),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "fpexcept.strict", 15)),
                    };
                    auto* computed = LLVMBuildCall2(builder, fp_type, intrinsic, fp_args, 5, "fma");
                    LLVMAddCallSiteAttribute(computed, LLVMAttributeFunctionIndex, strictfp);
                    auto* finite_bits = LLVMBuildBitCast(builder, computed, i64, "fma_bits");
                    LLVMBuildBr(builder, joined);

                    LLVMPositionBuilderAtEnd(builder, fallback);
                    LLVMTypeRef fallback_params[] = {i64, i64, i64, pointer, LLVMInt1TypeInContext(ctx)};
                    auto* fallback_type = LLVMFunctionType(i64, fallback_params, 5, 0);
                    auto* callback = LLVMConstIntToPtr(LLVMConstInt(i64,
                        reinterpret_cast<std::uintptr_t>(&ProbeFmaFallback), 0), pointer);
                    LLVMValueRef fallback_args[] = {addend, lhs, rhs, state, LLVMConstInt(i1, subtract, 0)};
                    auto* fallback_bits = LLVMBuildCall2(builder, fallback_type, callback, fallback_args, 5, "software_fma");
                    LLVMBuildBr(builder, joined);

                    LLVMPositionBuilderAtEnd(builder, joined);
                    value = LLVMBuildPhi(builder, i64, "fma_result");
                    LLVMValueRef incoming[] = {finite_bits, fallback_bits};
                    LLVMBasicBlockRef blocks[] = {native, fallback};
                    LLVMAddIncoming(value, incoming, blocks, 2);
                    break;
                }
                case IR::Opcode::FPMulAdd32:
                case IR::Opcode::FPMulSub32: {
                    const bool subtract = inst.GetOpcode() == IR::Opcode::FPMulSub32;
                    auto* addend = resolve(inst.GetArg(0), i32);
                    auto* lhs = resolve(inst.GetArg(1), i32);
                    auto* rhs = resolve(inst.GetArg(2), i32);
                    auto* float_type = LLVMFloatTypeInContext(ctx);
                    LLVMTypeRef params[] = {float_type, float_type, float_type,
                        LLVMMetadataTypeInContext(ctx), LLVMMetadataTypeInContext(ctx)};
                    auto* fma_type = LLVMFunctionType(float_type, params, 5, 0);
                    auto* intrinsic = LLVMGetNamedFunction(module, "llvm.experimental.constrained.fma.f32");
                    if (!intrinsic) intrinsic = LLVMAddFunction(module, "llvm.experimental.constrained.fma.f32", fma_type);
                    auto* product_lhs = subtract ? LLVMBuildXor(builder, lhs,
                        LLVMConstInt(i32, 0x80000000, 0), "negated_product") : lhs;
                    LLVMValueRef args[] = {
                        LLVMBuildBitCast(builder, product_lhs, float_type, "fma_lhs"),
                        LLVMBuildBitCast(builder, rhs, float_type, "fma_rhs"),
                        LLVMBuildBitCast(builder, addend, float_type, "fma_addend"),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "round.dynamic", 13)),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "fpexcept.strict", 15)),
                    };
                    auto* computed = LLVMBuildCall2(builder, fma_type, intrinsic, args, 5, "fma32");
                    LLVMAddCallSiteAttribute(computed, LLVMAttributeFunctionIndex, strictfp);
                    auto* native_bits = LLVMBuildBitCast(builder, computed, i32, "fma32_bits");
                    auto* magnitude = LLVMBuildAnd(builder, native_bits, LLVMConstInt(i32, 0x7fffffff, 0), "fma32_magnitude");
                    auto* fpcr = LLVMBuildLoad2(builder, i64, fpcr_slot, "fpcr");
                    auto* fz = LLVMBuildICmp(builder, LLVMIntNE,
                        LLVMBuildAnd(builder, fpcr, LLVMConstInt(i64, 1ULL << 24, 0), "fz_bit"),
                        LLVMConstInt(i64, 0, 0), "fma32_fz");
                    auto* smallest_normal = LLVMBuildAnd(builder, fz,
                        LLVMBuildICmp(builder, LLVMIntEQ, magnitude, LLVMConstInt(i32, 0x00800000, 0),
                            "fma32_boundary"), "fma32_rounding_correction");
                    auto* nan = LLVMBuildICmp(builder, LLVMIntUGT, magnitude,
                        LLVMConstInt(i32, 0x7f800000, 0), "fma32_nan");
                    auto* corrected = LLVMAppendBasicBlockInContext(ctx, function, "fma32_corrected");
                    auto* joined = LLVMAppendBasicBlockInContext(ctx, function, "fma32_joined");
                    LLVMBuildCondBr(builder, LLVMBuildOr(builder, smallest_normal, nan, "fma32_needs_correction"),
                        corrected, joined);
                    auto* native = LLVMGetInsertBlock(builder);

                    LLVMPositionBuilderAtEnd(builder, corrected);
                    LLVMTypeRef callback_params[] = {i32, i32, i32, i32, pointer, i1};
                    auto* callback_type = LLVMFunctionType(i32, callback_params, 6, 0);
                    auto* callback = LLVMConstIntToPtr(LLVMConstInt(i64,
                        reinterpret_cast<std::uintptr_t>(&ProbeFmaCorrection32), 0), pointer);
                    LLVMValueRef callback_args[] = {addend, lhs, rhs, native_bits, state, LLVMConstInt(i1, subtract, 0)};
                    auto* corrected_bits = LLVMBuildCall2(builder, callback_type, callback, callback_args, 6, "corrected_fma32");
                    LLVMBuildBr(builder, joined);

                    LLVMPositionBuilderAtEnd(builder, joined);
                    value = LLVMBuildPhi(builder, i32, "fma32_result");
                    LLVMValueRef incoming[] = {native_bits, corrected_bits};
                    LLVMBasicBlockRef blocks[] = {native, corrected};
                    LLVMAddIncoming(value, incoming, blocks, 2);
                    break;
                }
                case IR::Opcode::FPMaxNumeric32:
                case IR::Opcode::FPMaxNumeric64:
                case IR::Opcode::FPMinNumeric32: {
                    const bool word = inst.GetOpcode() != IR::Opcode::FPMaxNumeric64;
                    const bool maximum = inst.GetOpcode() != IR::Opcode::FPMinNumeric32;
                    auto* integer_type = word ? i32 : i64;
                    auto* fpcr = LLVMBuildLoad2(builder, i64, fpcr_slot, "fpcr");
                    auto* fz = LLVMBuildICmp(builder, LLVMIntNE,
                        LLVMBuildAnd(builder, fpcr, LLVMConstInt(i64, 1ULL << 24, 0), "fz_bit"),
                        LLVMConstInt(i64, 0, 0), "minmax_fz");
                    auto* dn = LLVMBuildICmp(builder, LLVMIntNE,
                        LLVMBuildAnd(builder, fpcr, LLVMConstInt(i64, 1ULL << 25, 0), "dn_bit"),
                        LLVMConstInt(i64, 0, 0), "minmax_dn");
                    auto* sign = LLVMConstInt(integer_type, word ? 0x80000000ULL : 0x8000000000000000ULL, 0);
                    auto* magnitude_mask = LLVMConstInt(integer_type, word ? 0x7fffffffULL : 0x7fffffffffffffffULL, 0);
                    auto* zero = LLVMConstInt(integer_type, 0, 0);
                    auto flush = [&](LLVMValueRef bits) {
                        auto* magnitude = LLVMBuildAnd(builder, bits, magnitude_mask, "operand_magnitude");
                        auto* subnormal = LLVMBuildAnd(builder,
                            LLVMBuildICmp(builder, LLVMIntNE, magnitude, zero, "nonzero_operand"),
                            LLVMBuildICmp(builder, LLVMIntULT, magnitude,
                                LLVMConstInt(integer_type, word ? 0x00800000ULL : 0x0010000000000000ULL, 0),
                                "subnormal_operand"), "subnormal");
                        return LLVMBuildSelect(builder, LLVMBuildAnd(builder, fz, subnormal, "flush_operand"),
                            LLVMBuildAnd(builder, bits, sign, "signed_zero"), bits, "minmax_operand");
                    };
                    auto* lhs = flush(resolve(inst.GetArg(0), integer_type));
                    auto* rhs = flush(resolve(inst.GetArg(1), integer_type));
                    auto classify = [&](LLVMValueRef bits) {
                        auto* magnitude = LLVMBuildAnd(builder, bits, magnitude_mask, "nan_magnitude");
                        return LLVMBuildICmp(builder, LLVMIntUGT, magnitude,
                            LLVMConstInt(integer_type, word ? 0x7f800000ULL : 0x7ff0000000000000ULL, 0), "is_nan");
                    };
                    auto* lhs_nan = classify(lhs);
                    auto* rhs_nan = classify(rhs);
                    auto* lhs_snan = LLVMBuildAnd(builder, lhs_nan, LLVMBuildICmp(builder, LLVMIntEQ,
                        LLVMBuildAnd(builder, lhs, LLVMConstInt(integer_type,
                            word ? 0x00400000ULL : 0x0008000000000000ULL, 0), "lhs_quiet"), zero, "lhs_signaling"), "lhs_snan");
                    auto* rhs_snan = LLVMBuildAnd(builder, rhs_nan, LLVMBuildICmp(builder, LLVMIntEQ,
                        LLVMBuildAnd(builder, rhs, LLVMConstInt(integer_type,
                            word ? 0x00400000ULL : 0x0008000000000000ULL, 0), "rhs_quiet"), zero, "rhs_signaling"), "rhs_snan");
                    auto* invalid = LLVMBuildOr(builder, lhs_snan, rhs_snan, "minmax_invalid");
                    LLVMBuildStore(builder, LLVMBuildOr(builder,
                        LLVMBuildLoad2(builder, i64, fpsr_slot, "minmax_fpsr"),
                        LLVMBuildZExt(builder, invalid, i64, "minmax_ioc"), "minmax_updated_fpsr"), fpsr_slot);
                    auto order_key = [&](LLVMValueRef bits) {
                        auto* negative = LLVMBuildICmp(builder, LLVMIntNE,
                            LLVMBuildAnd(builder, bits, sign, "order_sign"), zero, "negative_operand");
                        return LLVMBuildSelect(builder, negative, LLVMBuildNot(builder, bits, "negative_key"),
                            LLVMBuildXor(builder, bits, sign, "positive_key"), "order_key");
                    };
                    auto* lhs_key = order_key(lhs);
                    auto* rhs_key = order_key(rhs);
                    auto* chosen = LLVMBuildSelect(builder, LLVMBuildICmp(builder,
                        maximum ? LLVMIntUGT : LLVMIntULT, lhs_key, rhs_key, "minmax_order"), lhs, rhs, "ordered_minmax");
                    auto* both_zero = LLVMBuildAnd(builder,
                        LLVMBuildICmp(builder, LLVMIntEQ,
                            LLVMBuildAnd(builder, lhs, magnitude_mask, "lhs_magnitude"), zero, "lhs_zero"),
                        LLVMBuildICmp(builder, LLVMIntEQ,
                            LLVMBuildAnd(builder, rhs, magnitude_mask, "rhs_magnitude"), zero, "rhs_zero"), "both_zero");
                    auto* numeric = LLVMBuildSelect(builder, both_zero,
                        maximum ? LLVMBuildAnd(builder, lhs, rhs, "positive_zero") :
                                  LLVMBuildOr(builder, lhs, rhs, "negative_zero"), chosen, "numeric_minmax");
                    auto* selected_nan = LLVMBuildSelect(builder, lhs_snan,
                            LLVMBuildOr(builder, lhs, LLVMConstInt(integer_type,
                                word ? 0x00400000ULL : 0x0008000000000000ULL, 0), "quiet_lhs"),
                        LLVMBuildSelect(builder, rhs_snan,
                            LLVMBuildOr(builder, rhs, LLVMConstInt(integer_type,
                                word ? 0x00400000ULL : 0x0008000000000000ULL, 0), "quiet_rhs"),
                            LLVMBuildSelect(builder, lhs_nan,
                                LLVMBuildSelect(builder, rhs_nan, lhs, rhs, "first_or_numeric"), lhs, "numeric_or_nan"),
                            "rhs_nan_priority"), "lhs_nan_priority");
                    auto* nan_case = LLVMBuildOr(builder, lhs_nan, rhs_nan, "nan_case");
                    auto* default_nan = LLVMBuildAnd(builder, dn,
                        LLVMBuildOr(builder, invalid, LLVMBuildAnd(builder, lhs_nan, rhs_nan, "two_nan"),
                            "default_nan_needed"), "dn_nan");
                    value = LLVMBuildSelect(builder, nan_case,
                        LLVMBuildSelect(builder, default_nan, LLVMConstInt(integer_type,
                            word ? 0x7fc00000ULL : 0x7ff8000000000000ULL, 0),
                            selected_nan, "nan_minmax"), numeric, "minmax_result");
                    break;
                }
                case IR::Opcode::FPSingleToDouble: {
                    auto* bits = resolve(inst.GetArg(0), i32);
                    const auto rounding = inst.GetArg(1).GetImmediateAsU64();
                    auto* fpcr = LLVMBuildLoad2(builder, i64, fpcr_slot, "fpcr");
                    auto* fz = LLVMBuildICmp(builder, LLVMIntNE,
                        LLVMBuildAnd(builder, fpcr, LLVMConstInt(i64, 1ULL << 24, 0), "fz_bit"),
                        LLVMConstInt(i64, 0, 0), "flush_to_zero");
                    auto* nonfinite = LLVMBuildICmp(builder, LLVMIntEQ,
                        LLVMBuildAnd(builder, bits, LLVMConstInt(i32, 0x7f800000, 0), "single_exponent"),
                        LLVMConstInt(i32, 0x7f800000, 0), "single_nonfinite");
                    auto* native = LLVMAppendBasicBlockInContext(ctx, function, "widen_native");
                    auto* fallback = LLVMAppendBasicBlockInContext(ctx, function, "widen_fallback");
                    auto* joined = LLVMAppendBasicBlockInContext(ctx, function, "widen_joined");
                    LLVMBuildCondBr(builder, LLVMBuildOr(builder, fz, nonfinite, "widen_fallback_needed"), fallback, native);

                    LLVMPositionBuilderAtEnd(builder, native);
                    auto* single_type = LLVMFloatTypeInContext(ctx);
                    auto* double_type = LLVMDoubleTypeInContext(ctx);
                    LLVMTypeRef fp_params[] = {single_type, LLVMMetadataTypeInContext(ctx)};
                    auto* fp_type = LLVMFunctionType(double_type, fp_params, 2, 0);
                    constexpr const char* intrinsic_name = "llvm.experimental.constrained.fpext.f64.f32";
                    auto* intrinsic = LLVMGetNamedFunction(module, intrinsic_name);
                    if (!intrinsic) intrinsic = LLVMAddFunction(module, intrinsic_name, fp_type);
                    LLVMValueRef fp_args[] = {
                        LLVMBuildBitCast(builder, bits, single_type, "single_value"),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "fpexcept.strict", 15)),
                    };
                    auto* converted = LLVMBuildCall2(builder, fp_type, intrinsic, fp_args, 2, "widened");
                    LLVMAddCallSiteAttribute(converted, LLVMAttributeFunctionIndex, strictfp);
                    auto* native_bits = LLVMBuildBitCast(builder, converted, i64, "widened_bits");
                    LLVMBuildBr(builder, joined);

                    LLVMPositionBuilderAtEnd(builder, fallback);
                    LLVMTypeRef fallback_params[] = {i32, pointer, i64};
                    auto* fallback_type = LLVMFunctionType(i64, fallback_params, 3, 0);
                    auto* callback = LLVMConstIntToPtr(LLVMConstInt(i64,
                        reinterpret_cast<std::uintptr_t>(&ProbeSingleToDoubleFallback), 0), pointer);
                    LLVMValueRef fallback_args[] = {bits, state, LLVMConstInt(i64, rounding, 0)};
                    auto* fallback_bits = LLVMBuildCall2(builder, fallback_type, callback, fallback_args, 3, "software_widen");
                    LLVMBuildBr(builder, joined);

                    LLVMPositionBuilderAtEnd(builder, joined);
                    value = LLVMBuildPhi(builder, i64, "widen_result");
                    LLVMValueRef incoming[] = {native_bits, fallback_bits};
                    LLVMBasicBlockRef blocks[] = {native, fallback};
                    LLVMAddIncoming(value, incoming, blocks, 2);
                    break;
                }
                case IR::Opcode::FPDoubleToSingle: {
                    auto* bits = resolve(inst.GetArg(0), i64);
                    auto* nonfinite = LLVMBuildICmp(builder, LLVMIntEQ,
                        LLVMBuildAnd(builder, bits, LLVMConstInt(i64, 0x7ff0000000000000ULL, 0), "double_exponent"),
                        LLVMConstInt(i64, 0x7ff0000000000000ULL, 0), "double_nonfinite");
                    auto* native = LLVMAppendBasicBlockInContext(ctx, function, "narrow_native");
                    auto* fallback = LLVMAppendBasicBlockInContext(ctx, function, "narrow_fallback");
                    auto* joined = LLVMAppendBasicBlockInContext(ctx, function, "narrow_joined");
                    LLVMBuildCondBr(builder, nonfinite, fallback, native);

                    LLVMPositionBuilderAtEnd(builder, native);
                    auto* double_type = LLVMDoubleTypeInContext(ctx);
                    auto* single_type = LLVMFloatTypeInContext(ctx);
                    LLVMTypeRef params[] = {double_type, LLVMMetadataTypeInContext(ctx), LLVMMetadataTypeInContext(ctx)};
                    auto* intrinsic_type = LLVMFunctionType(single_type, params, 3, 0);
                    constexpr const char* intrinsic_name = "llvm.experimental.constrained.fptrunc.f32.f64";
                    auto* intrinsic = LLVMGetNamedFunction(module, intrinsic_name);
                    if (!intrinsic) intrinsic = LLVMAddFunction(module, intrinsic_name, intrinsic_type);
                    LLVMValueRef args[] = {
                        LLVMBuildBitCast(builder, bits, double_type, "double_value"),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "round.tonearest", 15)),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "fpexcept.strict", 15)),
                    };
                    auto* converted = LLVMBuildCall2(builder, intrinsic_type, intrinsic, args, 3, "narrowed");
                    LLVMAddCallSiteAttribute(converted, LLVMAttributeFunctionIndex, strictfp);
                    auto* native_bits = LLVMBuildBitCast(builder, converted, i32, "narrowed_bits");
                    LLVMBuildBr(builder, joined);

                    LLVMPositionBuilderAtEnd(builder, fallback);
                    LLVMTypeRef fallback_params[] = {i64, pointer};
                    auto* fallback_type = LLVMFunctionType(i32, fallback_params, 2, 0);
                    auto* callback = LLVMConstIntToPtr(LLVMConstInt(i64,
                        reinterpret_cast<std::uintptr_t>(&ProbeDoubleToSingleFallback), 0), pointer);
                    LLVMValueRef fallback_args[] = {bits, state};
                    auto* fallback_bits = LLVMBuildCall2(builder, fallback_type, callback, fallback_args, 2, "software_narrow");
                    LLVMBuildBr(builder, joined);

                    LLVMPositionBuilderAtEnd(builder, joined);
                    value = LLVMBuildPhi(builder, i32, "narrow_result");
                    LLVMValueRef incoming[] = {native_bits, fallback_bits};
                    LLVMBasicBlockRef blocks[] = {native, fallback};
                    LLVMAddIncoming(value, incoming, blocks, 2);
                    break;
                }
                case IR::Opcode::FPAbs32:
                case IR::Opcode::FPAbs64:
                case IR::Opcode::FPNeg32:
                case IR::Opcode::FPNeg64: {
                    const bool word = inst.GetOpcode() == IR::Opcode::FPAbs32 ||
                                      inst.GetOpcode() == IR::Opcode::FPNeg32;
                    const bool negate = inst.GetOpcode() == IR::Opcode::FPNeg32 ||
                                        inst.GetOpcode() == IR::Opcode::FPNeg64;
                    const auto type = word ? i32 : i64;
                    const auto sign = LLVMConstInt(type, word ? 0x80000000ULL : 0x8000000000000000ULL, 0);
                    auto* bits = resolve(inst.GetArg(0), type);
                    value = negate ? LLVMBuildXor(builder, bits, sign, "fp_neg_bits") :
                        LLVMBuildAnd(builder, bits, LLVMBuildNot(builder, sign, "non_sign_bits"), "fp_abs_bits");
                    break;
                }
                case IR::Opcode::LeastSignificantWord:
                    value = LLVMBuildTrunc(builder, resolve(inst.GetArg(0), i64), i32, "low_word");
                    break;
                case IR::Opcode::MostSignificantWord:
                    value = LLVMBuildTrunc(builder, LLVMBuildLShr(builder, resolve(inst.GetArg(0), i64),
                        LLVMConstInt(i64, 32, 0), "high_word_shift"), i32, "high_word");
                    break;
                case IR::Opcode::LeastSignificantByte:
                    value = LLVMBuildTrunc(builder, resolve(inst.GetArg(0), i32), i8, "low_byte");
                    break;
                case IR::Opcode::LeastSignificantHalf:
                    value = LLVMBuildTrunc(builder, resolve(inst.GetArg(0), i32), i16, "low_half");
                    break;
                case IR::Opcode::LogicalShiftLeft64:
                    value = shift(resolve(inst.GetArg(0), i64), resolve(inst.GetArg(1), i8), i64, 64, false, false);
                    break;
                case IR::Opcode::LogicalShiftLeft32:
                    value = shift(resolve(inst.GetArg(0), i32), resolve(inst.GetArg(1), i8), i32, 32, false, false);
                    break;
                case IR::Opcode::LogicalShiftRight32:
                    value = shift(resolve(inst.GetArg(0), i32), resolve(inst.GetArg(1), i8), i32, 32, true, false);
                    break;
                case IR::Opcode::LogicalShiftRight64:
                    value = shift(resolve(inst.GetArg(0), i64), resolve(inst.GetArg(1), i8), i64, 64, true, false);
                    break;
                case IR::Opcode::ArithmeticShiftRight64: {
                    auto* amount = LLVMBuildZExt(builder, resolve(inst.GetArg(1), i8), i64, "asr_amount");
                    auto* limited = LLVMBuildSelect(builder,
                        LLVMBuildICmp(builder, LLVMIntULT, amount, LLVMConstInt(i64, 63, 0), "asr_in_range"),
                        amount, LLVMConstInt(i64, 63, 0), "asr_limited");
                    value = LLVMBuildAShr(builder, resolve(inst.GetArg(0), i64), limited, "asr64");
                    break;
                }
                case IR::Opcode::ArithmeticShiftRight32: {
                    auto* amount = LLVMBuildZExt(builder, resolve(inst.GetArg(1), i8), i32, "asr32_amount");
                    auto* limited = LLVMBuildSelect(builder,
                        LLVMBuildICmp(builder, LLVMIntULT, amount, LLVMConstInt(i32, 31, 0), "asr32_in_range"),
                        amount, LLVMConstInt(i32, 31, 0), "asr32_limited");
                    value = LLVMBuildAShr(builder, resolve(inst.GetArg(0), i32), limited, "asr32");
                    break;
                }
                case IR::Opcode::LogicalShiftRightMasked32: {
                    auto* amount = LLVMBuildTrunc(builder, resolve(inst.GetArg(1), i32), i8, "masked_amount");
                    value = shift(resolve(inst.GetArg(0), i32), amount, i32, 32, true, true);
                    break;
                }
                case IR::Opcode::LogicalShiftRightMasked64: {
                    auto* amount = LLVMBuildTrunc(builder, resolve(inst.GetArg(1), i64), i8, "masked_amount");
                    value = shift(resolve(inst.GetArg(0), i64), amount, i64, 64, true, true);
                    break;
                }
                case IR::Opcode::ArithmeticShiftRightMasked32:
                case IR::Opcode::ArithmeticShiftRightMasked64: {
                    const auto type = inst.GetOpcode() == IR::Opcode::ArithmeticShiftRightMasked32 ? i32 : i64;
                    const auto width = type == i32 ? 32 : 64;
                    auto* amount = LLVMBuildAnd(builder, resolve(inst.GetArg(1), type),
                                                LLVMConstInt(type, width - 1, 0), "asr_amount");
                    value = LLVMBuildAShr(builder, resolve(inst.GetArg(0), type), amount, "asr_masked");
                    break;
                }
                case IR::Opcode::LogicalShiftLeftMasked64: {
                    auto* amount = LLVMBuildTrunc(builder, resolve(inst.GetArg(1), i64), i8, "masked_amount");
                    value = shift(resolve(inst.GetArg(0), i64), amount, i64, 64, false, true);
                    break;
                }
                case IR::Opcode::LogicalShiftLeftMasked32: {
                    auto* amount = LLVMBuildTrunc(builder, resolve(inst.GetArg(1), i32), i8, "masked_amount");
                    value = shift(resolve(inst.GetArg(0), i32), amount, i32, 32, false, true);
                    break;
                }
                case IR::Opcode::A64WriteMemory8:
                case IR::Opcode::A64WriteMemory16:
                case IR::Opcode::A64WriteMemory32:
                case IR::Opcode::A64WriteMemory64: {
                    const bool ordered = inst.GetOpcode() == IR::Opcode::A64WriteMemory32 &&
                                         inst.GetArg(3).GetAccType() == IR::AccType::ORDERED;
                    const auto type = inst.GetOpcode() == IR::Opcode::A64WriteMemory8 ? i8 :
                                      inst.GetOpcode() == IR::Opcode::A64WriteMemory16 ? i16 :
                                      inst.GetOpcode() == IR::Opcode::A64WriteMemory32 ? i32 : i64;
                    const auto width = type == i8 ? 1ULL : type == i16 ? 2ULL : type == i32 ? 4ULL : 8ULL;
                    LLVMTypeRef write_params[] = {pointer, i64, i64, i64};
                    auto* write_type = LLVMFunctionType(LLVMVoidTypeInContext(ctx), write_params, 4, 0);
                    auto* written = resolve(inst.GetArg(2), type);
                    auto* address = resolve(inst.GetArg(1), i64);
                    auto call_write = [&] {
                        auto* callback = LLVMBuildLoad2(builder, pointer, slot(37), "write_callback");
                        LLVMValueRef args[] = {
                            LLVMBuildLoad2(builder, pointer, slot(34), "memory_context"),
                            address,
                            type == i64 ? written : LLVMBuildZExt(builder, written, i64, "write_value"),
                            LLVMConstInt(i64, width, 0),
                        };
                        LLVMBuildCall2(builder, write_type, callback, args, 4, "");
                    };
                    if (mapped_memory && !ordered) {
                        auto [eligible, data] = mapped_access(address, width);
                        auto* mapped = LLVMAppendBasicBlockInContext(ctx, function, "mapped_write");
                        auto* fallback = LLVMAppendBasicBlockInContext(ctx, function, "callback_write");
                        auto* joined = LLVMAppendBasicBlockInContext(ctx, function, "write_joined");
                        LLVMBuildCondBr(builder, eligible, mapped, fallback);
                        LLVMPositionBuilderAtEnd(builder, mapped);
                        auto* stored = LLVMBuildStore(builder, written, data);
                        LLVMSetAlignment(stored, 1);
                        LLVMBuildBr(builder, joined);
                        LLVMPositionBuilderAtEnd(builder, fallback);
                        call_write();
                        LLVMBuildBr(builder, joined);
                        LLVMPositionBuilderAtEnd(builder, joined);
                    } else {
                        call_write();
                    }
                    if (ordered) LLVMBuildFence(builder, LLVMAtomicOrderingSequentiallyConsistent, 0, "");
                    check_abort(inst);
                    break;
                }
                case IR::Opcode::A64WriteMemory128: {
                    LLVMTypeRef params[] = {pointer, i64, i64, i64};
                    auto* callback_type = LLVMFunctionType(LLVMVoidTypeInContext(ctx), params, 4, 0);
                    auto* callback = LLVMBuildLoad2(builder, pointer, slot(105), "write128_callback");
                    auto* written = resolve(inst.GetArg(2), i128);
                    LLVMValueRef args[] = {
                        LLVMBuildLoad2(builder, pointer, slot(34), "memory_context"),
                        resolve(inst.GetArg(1), i64),
                        LLVMBuildTrunc(builder, written, i64, "write_low"),
                        LLVMBuildTrunc(builder, LLVMBuildLShr(builder, written,
                            LLVMConstInt(i128, 64, 0), "write_high_shift"), i64, "write_high"),
                    };
                    LLVMBuildCall2(builder, callback_type, callback, args, 4, "");
                    check_abort(inst);
                    break;
                }
                case IR::Opcode::Add64: {
                    auto* lhs = resolve(inst.GetArg(0), i64);
                    auto* rhs = resolve(inst.GetArg(1), i64);
                    auto* carry = LLVMBuildZExt(builder, resolve(inst.GetArg(2), i1), i64, "carry");
                    value = LLVMBuildAdd(builder, LLVMBuildAdd(builder, lhs, rhs, "sum"), carry, "sum_carry");
                    break;
                }
                case IR::Opcode::Add32: {
                    auto* lhs = resolve(inst.GetArg(0), i32);
                    auto* rhs = resolve(inst.GetArg(1), i32);
                    auto* carry = LLVMBuildZExt(builder, resolve(inst.GetArg(2), i1), i32, "carry");
                    value = LLVMBuildAdd(builder, LLVMBuildAdd(builder, lhs, rhs, "sum32"), carry, "sum32_carry");
                    break;
                }
                case IR::Opcode::Sub64: {
                    auto* lhs = resolve(inst.GetArg(0), i64);
                    auto* rhs = resolve(inst.GetArg(1), i64);
                    auto* borrow = LLVMBuildZExt(builder, LLVMBuildNot(builder, resolve(inst.GetArg(2), i1), "borrow"), i64, "borrow64");
                    value = LLVMBuildSub(builder, LLVMBuildSub(builder, lhs, rhs, "difference"), borrow, "difference_borrow");
                    break;
                }
                case IR::Opcode::Sub32: {
                    auto* lhs = resolve(inst.GetArg(0), i32);
                    auto* rhs = resolve(inst.GetArg(1), i32);
                    auto* borrow = LLVMBuildZExt(builder, LLVMBuildNot(builder, resolve(inst.GetArg(2), i1), "borrow"), i32, "borrow32");
                    value = LLVMBuildSub(builder, LLVMBuildSub(builder, lhs, rhs, "difference32"), borrow, "difference32_borrow");
                    break;
                }
                case IR::Opcode::A64GetCFlag: {
                    auto* nzcv = LLVMBuildLoad2(builder, i64, nzcv_slot, "carry_nzcv");
                    value = LLVMBuildTrunc(builder, LLVMBuildLShr(builder, nzcv,
                        LLVMConstInt(i64, 29, 0), "carry_bit"), i1, "carry_flag");
                    break;
                }
                case IR::Opcode::ReplicateBit64: {
                    auto* input = resolve(inst.GetArg(0), i64);
                    auto* bit = LLVMBuildTrunc(builder, LLVMBuildLShr(builder, input,
                        LLVMConstInt(i64, inst.GetArg(1).GetImmediateAsU64(), 0), "replicate_shift"), i1, "replicate_bit");
                    value = LLVMBuildSub(builder, LLVMConstInt(i64, 0, 0),
                        LLVMBuildZExt(builder, bit, i64, "replicate_one"), "replicate_mask");
                    break;
                }
                case IR::Opcode::And64:
                case IR::Opcode::And32: {
                    const auto type = inst.GetOpcode() == IR::Opcode::And32 ? i32 : i64;
                    value = LLVMBuildAnd(builder, resolve(inst.GetArg(0), type), resolve(inst.GetArg(1), type), "and");
                    break;
                }
                case IR::Opcode::Eor64:
                case IR::Opcode::Eor32: {
                    const auto type = inst.GetOpcode() == IR::Opcode::Eor32 ? i32 : i64;
                    value = LLVMBuildXor(builder, resolve(inst.GetArg(0), type), resolve(inst.GetArg(1), type), "xor");
                    break;
                }
                case IR::Opcode::Or64:
                case IR::Opcode::Or32: {
                    const auto type = inst.GetOpcode() == IR::Opcode::Or32 ? i32 : i64;
                    value = LLVMBuildOr(builder, resolve(inst.GetArg(0), type), resolve(inst.GetArg(1), type), "or");
                    break;
                }
                case IR::Opcode::Mul64:
                case IR::Opcode::Mul32: {
                    const auto type = inst.GetOpcode() == IR::Opcode::Mul32 ? i32 : i64;
                    value = LLVMBuildMul(builder, resolve(inst.GetArg(0), type), resolve(inst.GetArg(1), type), "product");
                    break;
                }
                case IR::Opcode::Not32:
                    value = LLVMBuildNot(builder, resolve(inst.GetArg(0), i32), "not32");
                    break;
                case IR::Opcode::Not64:
                    value = LLVMBuildNot(builder, resolve(inst.GetArg(0), i64), "not64");
                    break;
                case IR::Opcode::SignExtendByteToWord:
                case IR::Opcode::SignExtendByteToLong:
                    value = LLVMBuildSExt(builder, resolve(inst.GetArg(0), i8),
                        inst.GetOpcode() == IR::Opcode::SignExtendByteToWord ? i32 : i64, "sign_extend_byte");
                    break;
                case IR::Opcode::SignExtendHalfToWord:
                case IR::Opcode::SignExtendHalfToLong:
                    value = LLVMBuildSExt(builder, resolve(inst.GetArg(0), i16),
                        inst.GetOpcode() == IR::Opcode::SignExtendHalfToWord ? i32 : i64, "sign_extend_half");
                    break;
                case IR::Opcode::SignExtendWordToLong:
                    value = LLVMBuildSExt(builder, resolve(inst.GetArg(0), i32), i64, "sign_extend_word");
                    break;
                case IR::Opcode::UnsignedDiv32:
                case IR::Opcode::UnsignedDiv64: {
                    const auto type = inst.GetOpcode() == IR::Opcode::UnsignedDiv32 ? i32 : i64;
                    auto* divisor = resolve(inst.GetArg(1), type);
                    auto* zero = LLVMConstInt(type, 0, 0);
                    auto* is_zero = LLVMBuildICmp(builder, LLVMIntEQ, divisor, zero, "divisor_zero");
                    auto* safe_divisor = LLVMBuildSelect(builder, is_zero, LLVMConstInt(type, 1, 0), divisor, "safe_divisor");
                    auto* quotient = LLVMBuildUDiv(builder, resolve(inst.GetArg(0), type), safe_divisor, "quotient");
                    value = LLVMBuildSelect(builder, is_zero, zero, quotient, "unsigned_div");
                    break;
                }
                case IR::Opcode::SignedDiv32:
                case IR::Opcode::SignedDiv64: {
                    const auto type = inst.GetOpcode() == IR::Opcode::SignedDiv32 ? i32 : i64;
                    const auto min = LLVMConstInt(type, type == i32 ? 0x80000000ULL : 0x8000000000000000ULL, 0);
                    auto* numerator = resolve(inst.GetArg(0), type);
                    auto* divisor = resolve(inst.GetArg(1), type);
                    auto* zero = LLVMConstInt(type, 0, 0);
                    auto* by_zero = LLVMBuildICmp(builder, LLVMIntEQ, divisor, zero, "signed_div_zero");
                    auto* overflow = LLVMBuildAnd(builder,
                        LLVMBuildICmp(builder, LLVMIntEQ, numerator, min, "signed_min"),
                        LLVMBuildICmp(builder, LLVMIntEQ, divisor,
                            LLVMConstInt(type, type == i32 ? 0xffffffffULL : ~std::uint64_t{0}, 0), "signed_minus_one"),
                        "signed_div_overflow");
                    auto* safe_divisor = LLVMBuildSelect(builder, LLVMBuildOr(builder, by_zero, overflow, "special_div"),
                        LLVMConstInt(type, 1, 0), divisor, "safe_signed_divisor");
                    auto* quotient = LLVMBuildSDiv(builder, numerator, safe_divisor, "signed_quotient");
                    value = LLVMBuildSelect(builder, by_zero, zero, quotient, "signed_div_result");
                    break;
                }
                case IR::Opcode::SignedMultiplyHigh64: {
                    auto* lhs = LLVMBuildSExt(builder, resolve(inst.GetArg(0), i64), i128, "signed_mul_lhs");
                    auto* rhs = LLVMBuildSExt(builder, resolve(inst.GetArg(1), i64), i128, "signed_mul_rhs");
                    auto* product = LLVMBuildMul(builder, lhs, rhs, "signed_product");
                    value = LLVMBuildTrunc(builder, LLVMBuildLShr(builder, product,
                        LLVMConstInt(i128, 64, 0), "product_high"), i64, "signed_high");
                    break;
                }
                case IR::Opcode::UnsignedMultiplyHigh64: {
                    auto* lhs = LLVMBuildZExt(builder, resolve(inst.GetArg(0), i64), i128, "unsigned_mul_lhs");
                    auto* rhs = LLVMBuildZExt(builder, resolve(inst.GetArg(1), i64), i128, "unsigned_mul_rhs");
                    auto* product = LLVMBuildMul(builder, lhs, rhs, "unsigned_product");
                    value = LLVMBuildTrunc(builder, LLVMBuildLShr(builder, product,
                        LLVMConstInt(i128, 64, 0), "unsigned_product_high"), i64, "unsigned_high");
                    break;
                }
                case IR::Opcode::AndNot32:
                case IR::Opcode::AndNot64: {
                    const auto type = inst.GetOpcode() == IR::Opcode::AndNot32 ? i32 : i64;
                    value = LLVMBuildAnd(builder, resolve(inst.GetArg(0), type),
                        LLVMBuildNot(builder, resolve(inst.GetArg(1), type), "not_rhs"), "and_not");
                    break;
                }
                case IR::Opcode::ByteReverseDual:
                case IR::Opcode::ByteReverseWord:
                case IR::Opcode::CountLeadingZeros64:
                case IR::Opcode::CountLeadingZeros32: {
                    const bool reverse = inst.GetOpcode() == IR::Opcode::ByteReverseDual ||
                                         inst.GetOpcode() == IR::Opcode::ByteReverseWord;
                    const auto type = inst.GetOpcode() == IR::Opcode::CountLeadingZeros32 ||
                                      inst.GetOpcode() == IR::Opcode::ByteReverseWord ? i32 : i64;
                    const char* name = reverse ? (type == i32 ? "llvm.bswap.i32" : "llvm.bswap.i64") :
                                       type == i32 ? "llvm.ctlz.i32" : "llvm.ctlz.i64";
                    LLVMTypeRef params[] = {type, i1};
                    auto* intrinsic_type = LLVMFunctionType(type, params, reverse ? 1 : 2, 0);
                    auto* intrinsic = LLVMGetNamedFunction(module, name);
                    if (!intrinsic) intrinsic = LLVMAddFunction(module, name, intrinsic_type);
                    LLVMValueRef args[] = {resolve(inst.GetArg(0), type), LLVMConstInt(i1, 0, 0)};
                    value = LLVMBuildCall2(builder, intrinsic_type, intrinsic, args, reverse ? 1 : 2,
                        reverse ? "byte_reverse" : "leading_zeros");
                    break;
                }
                case IR::Opcode::BitRotateRight64: {
                    const auto amount = inst.GetArg(1).GetImmediateAsU64() & 63;
                    auto* input = resolve(inst.GetArg(0), i64);
                    value = amount == 0 ? input : LLVMBuildOr(builder,
                        LLVMBuildLShr(builder, input, LLVMConstInt(i64, amount, 0), "shift_right"),
                        LLVMBuildShl(builder, input, LLVMConstInt(i64, 64 - amount, 0), "shift_left"), "rotate_right");
                    break;
                }
                case IR::Opcode::BitRotateRight32: {
                    const auto amount = inst.GetArg(1).GetImmediateAsU64() & 31;
                    auto* input = resolve(inst.GetArg(0), i32);
                    value = amount == 0 ? input : LLVMBuildOr(builder,
                        LLVMBuildLShr(builder, input, LLVMConstInt(i32, amount, 0), "shift_right32"),
                        LLVMBuildShl(builder, input, LLVMConstInt(i32, 32 - amount, 0), "shift_left32"), "rotate_right32");
                    break;
                }
                case IR::Opcode::ExtractRegister64: {
                    const auto amount = inst.GetArg(2).GetImmediateAsU64();
                    auto* low = resolve(inst.GetArg(0), i64);
                    auto* high = resolve(inst.GetArg(1), i64);
                    value = amount == 0 ? low : LLVMBuildOr(builder,
                        LLVMBuildLShr(builder, low, LLVMConstInt(i64, amount, 0), "extract_low"),
                        LLVMBuildShl(builder, high, LLVMConstInt(i64, 64 - amount, 0), "extract_high"), "extract");
                    break;
                }
                case IR::Opcode::ExtractRegister32: {
                    const auto amount = inst.GetArg(2).GetImmediateAsU64();
                    auto* low = resolve(inst.GetArg(0), i32);
                    auto* high = resolve(inst.GetArg(1), i32);
                    value = amount == 0 ? low : LLVMBuildOr(builder,
                        LLVMBuildLShr(builder, low, LLVMConstInt(i32, amount, 0), "extract_low32"),
                        LLVMBuildShl(builder, high, LLVMConstInt(i32, 32 - amount, 0), "extract_high32"), "extract32");
                    break;
                }
                case IR::Opcode::A64SetX: {
                    auto* address = slot(static_cast<std::size_t>(inst.GetArg(0).GetA64RegRef()));
                    LLVMBuildStore(builder, resolve(inst.GetArg(1), i64), address);
                    break;
                }
                case IR::Opcode::A64GetTPIDRRO:
                    value = LLVMBuildLoad2(builder, i64, slot(106), "tpidrro");
                    break;
                case IR::Opcode::A64GetDCZID:
                    value = LLVMConstInt(i32, *dczid_el0, 0);
                    break;
                case IR::Opcode::A64GetCNTPCT: {
                    LLVMTypeRef params[] = {pointer};
                    auto* callback_type = LLVMFunctionType(i64, params, 1, 0);
                    auto* callback = LLVMBuildLoad2(builder, pointer, slot(113), "cntpct_callback");
                    LLVMValueRef args[] = {LLVMBuildLoad2(builder, pointer, slot(34), "callback_context")};
                    value = LLVMBuildCall2(builder, callback_type, callback, args, 1, "cntpct");
                    break;
                }
                case IR::Opcode::A64SetW: {
                    auto* address = slot(static_cast<std::size_t>(inst.GetArg(0).GetA64RegRef()));
                    LLVMBuildStore(builder, LLVMBuildZExt(builder, resolve(inst.GetArg(1), i32), i64, "set_w"), address);
                    break;
                }
                case IR::Opcode::IsZero64:
                case IR::Opcode::IsZero32: {
                    const auto type = inst.GetOpcode() == IR::Opcode::IsZero32 ? i32 : i64;
                    value = LLVMBuildICmp(builder, LLVMIntEQ, resolve(inst.GetArg(0), type),
                                          LLVMConstInt(type, 0, 0), "is_zero");
                    break;
                }
                case IR::Opcode::TestBit: {
                    auto* masked = LLVMBuildAnd(builder, resolve(inst.GetArg(0), i64),
                        LLVMConstInt(i64, std::uint64_t{1} << inst.GetArg(1).GetImmediateAsU64(), 0), "test_bit");
                    value = LLVMBuildICmp(builder, LLVMIntNE, masked, LLVMConstInt(i64, 0, 0), "bit_set");
                    break;
                }
                case IR::Opcode::ConditionalSelect32:
                case IR::Opcode::ConditionalSelect64: {
                    const auto type = inst.GetOpcode() == IR::Opcode::ConditionalSelect32 ? i32 : i64;
                    value = LLVMBuildSelect(builder, condition_for(inst.GetArg(0).GetCond()),
                                            resolve(inst.GetArg(1), type), resolve(inst.GetArg(2), type), "conditional_select");
                    break;
                }
                case IR::Opcode::NZCVFromPackedFlags:
                    value = LLVMBuildZExt(builder, LLVMBuildAnd(builder, resolve(inst.GetArg(0), i32),
                        LLVMConstInt(i32, 0xf0000000ULL, 0), "packed_flags"), i64, "nzcv_from_packed");
                    break;
                case IR::Opcode::ConditionalSelectNZCV:
                    value = LLVMBuildSelect(builder, condition_for(inst.GetArg(0).GetCond()),
                        resolve(inst.GetArg(1), i64), resolve(inst.GetArg(2), i64), "conditional_nzcv");
                    break;
                case IR::Opcode::GetNZCVFromOp: {
                    const auto* source = inst.GetArg(0).GetInstRecursive();
                    const auto opcode = source->GetOpcode();
                    const bool word = opcode == IR::Opcode::Add32 || opcode == IR::Opcode::Sub32 ||
                                      opcode == IR::Opcode::And32 || opcode == IR::Opcode::AndNot32;
                    const auto type = word ? i32 : i64;
                    auto* result = resolve(inst.GetArg(0), type);
                    auto* zero = LLVMConstInt(type, 0, 0);
                    auto flag = [&](LLVMValueRef bit, unsigned shift) {
                        return LLVMBuildShl(builder, LLVMBuildZExt(builder, bit, i64, "flag"),
                                            LLVMConstInt(i64, shift, 0), "nzcv_bit");
                    };
                    auto* n = flag(LLVMBuildICmp(builder, LLVMIntSLT, result, zero, "negative"), 31);
                    auto* z = flag(LLVMBuildICmp(builder, LLVMIntEQ, result, zero, "zero"), 30);
                    LLVMValueRef carry = LLVMConstInt(i1, 0, 0);
                    LLVMValueRef overflow = LLVMConstInt(i1, 0, 0);
                    if (opcode != IR::Opcode::And32 && opcode != IR::Opcode::And64 &&
                        opcode != IR::Opcode::AndNot32 &&
                        opcode != IR::Opcode::AndNot64) {
                        auto* lhs = resolve(source->GetArg(0), type);
                        auto* rhs = resolve(source->GetArg(1), type);
                        const unsigned width = word ? 32 : 64;
                        const auto wide = LLVMIntTypeInContext(ctx, width + 1);
                        auto* lhs_wide = LLVMBuildZExt(builder, lhs, wide, "lhs_wide");
                        auto* rhs_wide = LLVMBuildZExt(builder, rhs, wide, "rhs_wide");
                        const bool add = opcode == IR::Opcode::Add32 || opcode == IR::Opcode::Add64;
                        auto* carry_in = resolve(source->GetArg(2), i1);
                        if (add) {
                            auto* sum = LLVMBuildAdd(builder, LLVMBuildAdd(builder, lhs_wide, rhs_wide, "sum_wide"),
                                                     LLVMBuildZExt(builder, carry_in, wide, "carry_in"), "sum_carry_wide");
                            carry = LLVMBuildTrunc(builder, LLVMBuildLShr(builder, sum,
                                LLVMConstInt(wide, width, 0), "carry_out"), i1, "carry");
                        } else {
                            auto* rhs_borrow = LLVMBuildAdd(builder, rhs_wide,
                                LLVMBuildZExt(builder, LLVMBuildNot(builder, carry_in, "borrow_in"), wide, "borrow_wide"),
                                "rhs_borrow");
                            carry = LLVMBuildICmp(builder, LLVMIntUGE, lhs_wide, rhs_borrow, "no_borrow");
                        }
                        auto* sign_bits = LLVMBuildAnd(builder,
                            add ? LLVMBuildNot(builder, LLVMBuildXor(builder, lhs, rhs, "lhs_rhs"), "same_sign") :
                                  LLVMBuildXor(builder, lhs, rhs, "different_sign"),
                            LLVMBuildXor(builder, lhs, result, "lhs_result"), "overflow_bits");
                        overflow = LLVMBuildICmp(builder, LLVMIntSLT, sign_bits, zero, "overflow");
                    }
                    auto* c = flag(carry, 29);
                    auto* v = flag(overflow, 28);
                    value = LLVMBuildOr(builder, LLVMBuildOr(builder, n, z, "nz"),
                                        LLVMBuildOr(builder, c, v, "cv"), "nzcv");
                    break;
                }
                case IR::Opcode::A64SetNZCV:
                    LLVMBuildStore(builder, resolve(inst.GetArg(0), i64), nzcv_slot);
                    break;
                case IR::Opcode::A64SetCheckBit:
                    check_bit = resolve(inst.GetArg(0), i1);
                    break;
                default:
                    throw std::runtime_error{"unsupported IR operation"};
                }
                if (value) {
                    values.emplace(&inst, value);
                }
            }
            if (check && !check_bit) {
                throw std::runtime_error{"missing branch condition"};
            }
            auto* cycles = LLVMConstInt(i64, block.CycleCount(), 0);
            auto* prior_consumed = LLVMBuildLoad2(builder, i64, consumed_cycles_slot, "prior_consumed");
            LLVMBuildStore(builder, LLVMBuildAdd(builder, prior_consumed, cycles, "consumed"),
                           consumed_cycles_slot);
            auto* enough = LLVMBuildICmp(builder, LLVMIntUGE, remaining, cycles, "enough");
            auto* after = LLVMBuildSelect(builder, enough,
                                          LLVMBuildSub(builder, remaining, cycles, "spent"),
                                          LLVMConstInt(i64, 0, 0), "after");
            LLVMBuildStore(builder, after, tick_slot);
            if (SingleInstructionSvcImmediate(block)) {
                LLVMBuildRetVoid(builder);
            } else if (leaf) {
                if (link || fast_link) {
                    const auto next = link ? link->next : fast_link->next;
                    LLVMBuildStore(builder, LLVMConstInt(i64, A64::LocationDescriptor{next}.PC(), 0), pc_slot);
                }
                LLVMBuildRetVoid(builder);
            } else if (conditional) {
                auto* next = LLVMBuildSelect(builder, condition_for(conditional->if_),
                    LLVMConstInt(i64, A64::LocationDescriptor{then_exit->next}.PC(), 0),
                    LLVMConstInt(i64, A64::LocationDescriptor{else_exit->next}.PC(), 0), "next_pc");
                LLVMBuildStore(builder, next, pc_slot);
                LLVMBuildRetVoid(builder);
            } else if (self_loop) {
                auto* should_exit = then_self_loop ? LLVMBuildNot(builder, check_bit, "exit_on_clear") : check_bit;
                LLVMBuildCondBr(builder, should_exit, completed, header);
                LLVMPositionBuilderAtEnd(builder, header);
                auto* can_continue = LLVMBuildICmp(builder, LLVMIntSGT, after, LLVMConstInt(i64, 0, 0), "can_continue");
                LLVMBuildCondBr(builder, can_continue, body, exhausted);
                LLVMPositionBuilderAtEnd(builder, exhausted);
                LLVMBuildStore(builder, LLVMConstInt(i64, A64::LocationDescriptor{block.Location()}.PC(), 0), pc_slot);
                LLVMBuildRetVoid(builder);
                LLVMPositionBuilderAtEnd(builder, completed);
                const auto* completed_target = then_self_loop ? loop_exit : exit;
                LLVMBuildStore(builder, LLVMConstInt(i64, A64::LocationDescriptor{completed_target->next}.PC(), 0), pc_slot);
                LLVMBuildRetVoid(builder);
            } else {
                auto* next = LLVMBuildSelect(builder, check_bit,
                    LLVMConstInt(i64, A64::LocationDescriptor{exit->next}.PC(), 0),
                    LLVMConstInt(i64, A64::LocationDescriptor{loop_exit->next}.PC(), 0), "next_pc");
                LLVMBuildStore(builder, next, pc_slot);
                LLVMBuildRetVoid(builder);
            }

            char* diagnostic = nullptr;
            if (LLVMVerifyModule(module, LLVMReturnStatusAction, &diagnostic)) {
                std::string detail{diagnostic};
                LLVMDisposeMessage(diagnostic);
                throw std::runtime_error{detail};
            }
            LLVMDisposeMessage(diagnostic);
            auto* options = LLVMCreatePassBuilderOptions();
            auto* pass_error = LLVMRunPasses(module, "default<O2>", nullptr, options);
            LLVMDisposePassBuilderOptions(options);
            CheckLLVM(pass_error);
            if (inspect_optimized_module) inspect_optimized_module(module, inspection_context);
            LLVMDisposeBuilder(builder);
            builder = nullptr;

            auto* thread_safe_module = LLVMOrcCreateNewThreadSafeModule(module, context);
            module = nullptr;
#ifdef DYNARMIC_LLVM_AOT_PILOT_TEST
            runtime_orc_modules.fetch_add(1, std::memory_order_relaxed);
#endif
            CheckLLVM(LLVMOrcLLJITAddLLVMIRModule(jit, LLVMOrcLLJITGetMainJITDylib(jit), thread_safe_module));
            LLVMOrcExecutorAddress address{};
            CheckLLVM(LLVMOrcLLJITLookup(jit, &address, symbol.c_str()));
            preparation_time = std::chrono::steady_clock::now() - preparation_start;
            this->entry = reinterpret_cast<Entry>(static_cast<std::uintptr_t>(address));
        } catch (...) {
            if (builder) LLVMDisposeBuilder(builder);
            if (module) LLVMDisposeModule(module);
            if (jit && !shared_session) LLVMConsumeError(LLVMOrcDisposeLLJIT(jit));
            if (context) LLVMOrcDisposeThreadSafeContext(context);
            throw;
        }
    }

    ~LLVMIntegerLoop() {
        if (jit && !shared_session) LLVMConsumeError(LLVMOrcDisposeLLJIT(jit));
        if (context) LLVMOrcDisposeThreadSafeContext(context);
    }

    LLVMIntegerLoop(const LLVMIntegerLoop&) = delete;
    LLVMIntegerLoop& operator=(const LLVMIntegerLoop&) = delete;

    void Run(ProbeState* state) const {
        if (!has_fp_arithmetic && !has_callback_memory) {
            entry(state);
            return;
        }
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
        struct HostMxcsrGuard {
            std::uint32_t saved;
            ~HostMxcsrGuard() { _mm_setcsr(saved); }
        } guard{host_mxcsr};
        constexpr std::array<std::uint32_t, 4> rounding{0, 0x4000, 0x2000, 0x6000};
        const auto initial_flags = static_cast<std::uint32_t>((state->fpsr & 1) | ((state->fpsr & 0x1e) << 1));
        const auto flush = state->fpcr & (1ULL << 24) ? 0x8040 : 0;
        _mm_setcsr(0x1f80 | rounding[(state->fpcr >> 22) & 3] | flush | initial_flags);
        entry(state);
        const auto result_mxcsr = _mm_getcsr();
        state->fpsr |= (result_mxcsr & 1) | ((result_mxcsr & 0x3c) >> 1);
#else
        throw std::runtime_error{"FP arithmetic probe requires an x86 host"};
#endif
    }

    Entry entry{};
    std::chrono::steady_clock::duration preparation_time{};
    std::uint32_t vector_reads{};
    std::uint32_t vector_writes{};
    std::uint64_t cycle_count{};

private:
    bool has_fp_arithmetic{};
    bool has_callback_memory{};
    LLVMCompileSession* shared_session{};
    LLVMOrcLLJITRef jit{};
    LLVMOrcThreadSafeContextRef context{};
};

} // namespace
