// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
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

#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>

#include <llvm-c/Analysis.h>
#include <llvm-c/Core.h>
#include <llvm-c/LLJIT.h>
#include <llvm-c/Target.h>
#include <llvm-c/Transforms/PassBuilder.h>

#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/translate/a64_translate.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/common/fp/fpsr.h"
#include "dynarmic/common/fp/info.h"
#include "dynarmic/common/fp/util.h"
#include "dynarmic/common/fp/op/FPMulAdd.h"
#include "dynarmic/common/fp/op/FPConvert.h"
#include "dynarmic/common/fp/op/FPToFixed.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/A64/hot_block_manifest.h"
#include "dynarmic/interface/A64/precompiled_blocks.h"
#include "dynarmic/ir/acc_type.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/cond.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opt_passes.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/tests/A64/testenv.h"

using namespace Dynarmic;

namespace {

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

struct RecordingA64TestEnv : A64TestEnv {
    bool contaminate_host_fp = false;
    bool record_memory = true;
    struct Event {
        char kind;
        std::uint64_t address;
        std::uint64_t value;
        std::size_t size;
        bool operator==(const Event&) const = default;
    };
    std::vector<Event> events;
    std::vector<std::pair<std::uint64_t, std::size_t>> reads;
    struct Write {
        std::uint64_t address;
        std::uint64_t value;
        std::size_t size;
        bool operator==(const Write&) const = default;
    };
    std::vector<Write> writes;

    std::uint64_t MemoryRead(std::uint64_t vaddr, std::size_t size) override {
        if (record_memory) {
            events.push_back({'r', vaddr, 0, size});
            reads.emplace_back(vaddr, size);
        }
        return A64TestEnv::MemoryRead(vaddr, size);
    }

    void MemoryWrite(std::uint64_t vaddr, std::uint64_t value, std::size_t size) override {
        if (record_memory) {
            events.push_back({'w', vaddr, value, size});
            writes.push_back({vaddr, value, size});
        }
        A64TestEnv::MemoryWrite(vaddr, value, size);
        if (contaminate_host_fp) _mm_setcsr(_mm_getcsr() | 0x20);
    }
};

struct MappedProbeEnv : RecordingA64TestEnv {
    static constexpr std::uint64_t start = 0x1000;
    std::array<std::uint8_t, 4096> mapped{};
    std::size_t mapped_reads{};
    std::size_t mapped_writes{};

    bool Contains(std::uint64_t address, std::size_t size) const {
        return address >= start && size <= mapped.size() && address - start <= mapped.size() - size;
    }

    std::uint64_t MemoryRead(std::uint64_t address, std::size_t size) override {
        if (!Contains(address, size)) return RecordingA64TestEnv::MemoryRead(address, size);
        ++mapped_reads;
        std::uint64_t result = 0;
        for (std::size_t i = 0; i < size; ++i) result |= std::uint64_t{mapped[address - start + i]} << (i * 8);
        return result;
    }

    void MemoryWrite(std::uint64_t address, std::uint64_t value, std::size_t size) override {
        if (!Contains(address, size)) return RecordingA64TestEnv::MemoryWrite(address, value, size);
        ++mapped_writes;
        for (std::size_t i = 0; i < size; ++i) mapped[address - start + i] = static_cast<std::uint8_t>(value >> (i * 8));
    }
};

struct ScopedProbeHostMxcsr {
    std::uint32_t guest_mxcsr = _mm_getcsr();
    ScopedProbeHostMxcsr() { _mm_setcsr(0x1f80); }
    ~ScopedProbeHostMxcsr() { _mm_setcsr(guest_mxcsr); }
};

std::uint64_t ProbeMemoryRead(void* context, std::uint64_t address, std::uint64_t size) {
    ScopedProbeHostMxcsr host_fp;
    return static_cast<RecordingA64TestEnv*>(context)->MemoryRead(address, static_cast<std::size_t>(size));
}

void ProbeMemoryWrite(void* context, std::uint64_t address, std::uint64_t value, std::uint64_t size) {
    ScopedProbeHostMxcsr host_fp;
    static_cast<RecordingA64TestEnv*>(context)->MemoryWrite(address, value, static_cast<std::size_t>(size));
}

void ProbeMemoryRead128(void* context, std::uint64_t address, std::uint64_t* out) {
    ScopedProbeHostMxcsr host_fp;
    const auto value = static_cast<RecordingA64TestEnv*>(context)->MemoryRead128(address);
    out[0] = value[0];
    out[1] = value[1];
}

void ProbeMemoryWrite128(void* context, std::uint64_t address, std::uint64_t low, std::uint64_t high) {
    ScopedProbeHostMxcsr host_fp;
    static_cast<RecordingA64TestEnv*>(context)->MemoryWrite128(address, {low, high});
}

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

bool SupportedOperation(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::A64GetTPIDRRO:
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
    case IR::Opcode::SignExtendWordToLong:
    case IR::Opcode::UnsignedDiv32:
    case IR::Opcode::SignedDiv32:
    case IR::Opcode::SignedDiv64:
    case IR::Opcode::SignedMultiplyHigh64:
    case IR::Opcode::AndNot64:
    case IR::Opcode::ByteReverseDual:
    case IR::Opcode::CountLeadingZeros64:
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
    case IR::Opcode::VectorBroadcastElement32:
    case IR::Opcode::VectorBroadcastElement64:
        return inst.GetArg(1).IsImmediate() && inst.GetArg(1).GetImmediateAsU64() <
            (inst.GetOpcode() == IR::Opcode::VectorBroadcastElement32 ? 4 : 2);
    case IR::Opcode::FPCompare32:
    case IR::Opcode::FPCompare64:
        return inst.GetArg(2).IsImmediate();
    case IR::Opcode::FPVectorGreater64:
        return inst.GetArg(2).IsImmediate() && inst.GetArg(2).GetImmediateAsU64() == 1;
    case IR::Opcode::FPVectorMulAdd64:
        return inst.GetArg(3).IsImmediate() && inst.GetArg(3).GetImmediateAsU64() == 1;
    case IR::Opcode::FPVectorSub64:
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
    case IR::Opcode::FPSqrt64:
    case IR::Opcode::FPMulAdd64:
    case IR::Opcode::FPMulSub64:
    case IR::Opcode::FPMulAdd32:
    case IR::Opcode::FPMulSub32:
    case IR::Opcode::FPMaxNumeric32:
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
    case IR::Opcode::FPFixedU32ToSingle:
    case IR::Opcode::FPFixedS32ToSingle:
        return inst.GetArg(1).IsImmediate() && inst.GetArg(1).GetImmediateAsU64() == 0 &&
               inst.GetArg(2).IsImmediate() &&
               inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::ToNearest_TieEven);
    case IR::Opcode::FPDoubleToFixedU32:
        return inst.GetArg(1).IsImmediate() && inst.GetArg(1).GetImmediateAsU64() == 0 &&
               inst.GetArg(2).IsImmediate() &&
               (inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::TowardsZero) ||
                inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::TowardsMinusInfinity));
    case IR::Opcode::FPSingleToFixedU32:
        return inst.GetArg(1).IsImmediate() && inst.GetArg(1).GetImmediateAsU64() == 0 &&
               inst.GetArg(2).IsImmediate() &&
               inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::TowardsMinusInfinity);
    case IR::Opcode::FPDoubleToFixedS64:
    case IR::Opcode::FPDoubleToFixedS32:
        return inst.GetArg(1).IsImmediate() && inst.GetArg(1).GetImmediateAsU64() == 0 &&
               inst.GetArg(2).IsImmediate() &&
               (inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::TowardsZero) ||
                (inst.GetOpcode() == IR::Opcode::FPDoubleToFixedS64 &&
                 inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::ToNearest_TieAwayFromZero)));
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
        case IR::Opcode::AndNot64:
            break;
        case IR::Opcode::Add32:
        case IR::Opcode::Add64:
            return source->GetArg(2).IsImmediate() && !source->GetArg(2).GetImmediateAsU64();
        case IR::Opcode::Sub32:
        case IR::Opcode::Sub64:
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
    case IR::Opcode::VectorBroadcast64:
    case IR::Opcode::VectorNarrow32:
    case IR::Opcode::VectorZeroExtend64:
        break;
    case IR::Opcode::A64ReadMemory8:
    case IR::Opcode::A64ReadMemory16:
    case IR::Opcode::A64ReadMemory32:
    case IR::Opcode::A64ReadMemory64:
    case IR::Opcode::A64ReadMemory128:
        return inst.GetArg(2).GetAccType() == IR::AccType::NORMAL ||
               inst.GetArg(2).GetAccType() == IR::AccType::VEC;
    case IR::Opcode::A64WriteMemory8:
    case IR::Opcode::A64WriteMemory16:
    case IR::Opcode::A64WriteMemory32:
    case IR::Opcode::A64WriteMemory64:
    case IR::Opcode::A64WriteMemory128:
        return inst.GetArg(3).GetAccType() == IR::AccType::NORMAL ||
               inst.GetArg(3).GetAccType() == IR::AccType::VEC;
    default:
        return false;
    }
    return true;
}

bool SupportedOperations(const IR::Block& block) {
    return std::all_of(block.instructions.begin(), block.instructions.end(), SupportedOperation);
}

bool SupportedTerminal(const IR::Block& block) {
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
           (exit && loop && A64::LocationDescriptor{exit->next}.PC() != A64::LocationDescriptor{block.Location()}.PC()) ||
           (conditional && then_exit && else_exit);
}

bool TextSpanFits(std::uint64_t pc, std::uint64_t load_base, std::uint32_t text_offset,
                  std::uint32_t text_size, std::uint32_t cycles) {
    if (pc < load_base || cycles == 0) return false;
    const auto relative = pc - load_base;
    const auto end = std::uint64_t{text_offset} + text_size;
    return relative >= text_offset && relative <= end && cycles <= (end - relative) / 4;
}

std::uint64_t ManifestChecksum(std::string_view bytes) {
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    for (unsigned char byte : bytes) {
        hash = (hash ^ byte) * 0x100000001b3ULL;
    }
    return hash;
}

IR::Block MakeLoop(A64TestEnv& env, A64::UserConfig& config, std::vector<std::uint32_t> code) {
    env.code_mem = std::move(code);
    config.callbacks = &env;
    const A64::LocationDescriptor location{0, {}};
    IR::Block block{location};
    A64::Translate(block, location, config);
    Optimization::Optimize(block, config, {});
    return block;
}

class LLVMIntegerLoop {
public:
    using Entry = void (*)(ProbeState*);

    explicit LLVMIntegerLoop(const IR::Block& block, LLVMCompileSession* session = nullptr,
                             bool mapped_memory = false)
        : shared_session{session} {
        if (!SupportedOperations(block) || block.CycleCount() == 0) {
            throw std::runtime_error{"unsupported IR operation"};
        }
        if (!SupportedTerminal(block)) {
            throw std::runtime_error{"unsupported terminal"};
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
                   inst.GetOpcode() == IR::Opcode::FPSqrt64 ||
                   inst.GetOpcode() == IR::Opcode::FPRoundInt32 || inst.GetOpcode() == IR::Opcode::FPRoundInt64 ||
                   inst.GetOpcode() == IR::Opcode::FPVectorGreater64 ||
                   inst.GetOpcode() == IR::Opcode::FPVectorMulAdd64 ||
                   inst.GetOpcode() == IR::Opcode::FPVectorSub64 ||
                   inst.GetOpcode() == IR::Opcode::FPMulAdd64 || inst.GetOpcode() == IR::Opcode::FPMulSub64 ||
                   inst.GetOpcode() == IR::Opcode::FPMulAdd32 || inst.GetOpcode() == IR::Opcode::FPMulSub32 ||
                   inst.GetOpcode() == IR::Opcode::FPMaxNumeric32 || inst.GetOpcode() == IR::Opcode::FPMinNumeric32 ||
                   inst.GetOpcode() == IR::Opcode::FPSingleToDouble || inst.GetOpcode() == IR::Opcode::FPDoubleToSingle ||
                   inst.GetOpcode() == IR::Opcode::FPDoubleToFixedU32 ||
                   inst.GetOpcode() == IR::Opcode::FPSingleToFixedU32 ||
                   inst.GetOpcode() == IR::Opcode::FPDoubleToFixedS64 ||
                   inst.GetOpcode() == IR::Opcode::FPDoubleToFixedS32;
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
        const bool self_loop = loop_exit && A64::LocationDescriptor{loop_exit->next}.PC() == A64::LocationDescriptor{block.Location()}.PC();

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
                case IR::Opcode::PushRSB:
                    break; // Guest-visible call state is in X30; the return stack is a JIT hint.
                case IR::Opcode::A64ReadMemory8:
                case IR::Opcode::A64ReadMemory16:
                case IR::Opcode::A64ReadMemory32:
                case IR::Opcode::A64ReadMemory64: {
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
                    if (mapped_memory) {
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
                case IR::Opcode::ZeroExtendLongToQuad:
                    value = LLVMBuildZExt(builder, resolve(inst.GetArg(0), i64), i128, "long_to_quad");
                    break;
                case IR::Opcode::VectorZeroUpper:
                case IR::Opcode::VectorZeroExtend64:
                    value = LLVMBuildZExt(builder, LLVMBuildTrunc(builder, resolve(inst.GetArg(0), i128), i64, "lower_lane"),
                                         i128, "zero_upper");
                    break;
                case IR::Opcode::ZeroVector:
                    value = LLVMConstInt(i128, 0, 0);
                    break;
                case IR::Opcode::VectorAnd:
                case IR::Opcode::VectorEor:
                    value = inst.GetOpcode() == IR::Opcode::VectorAnd ?
                        LLVMBuildAnd(builder, resolve(inst.GetArg(0), i128), resolve(inst.GetArg(1), i128), "vector_and") :
                        LLVMBuildXor(builder, resolve(inst.GetArg(0), i128), resolve(inst.GetArg(1), i128), "vector_eor");
                    break;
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
                case IR::Opcode::VectorNarrow32: {
                    auto* input = resolve(inst.GetArg(0), i128);
                    value = LLVMConstInt(i128, 0, 0);
                    for (unsigned index = 0; index < 4; ++index) {
                        auto* shifted = index == 0 ? input : LLVMBuildLShr(builder, input,
                            LLVMConstInt(i128, index * 32, 0), "narrow_source");
                        auto* element = LLVMBuildZExt(builder, LLVMBuildTrunc(builder, shifted, i16, "narrow_half"),
                            i128, "narrow_element");
                        if (index != 0) element = LLVMBuildShl(builder, element,
                            LLVMConstInt(i128, index * 16, 0), "narrow_position");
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
                case IR::Opcode::FPSqrt64: {
                    auto* source = resolve(inst.GetArg(0), i64);
                    auto* float_type = LLVMDoubleTypeInContext(ctx);
                    auto* intrinsic = LLVMGetNamedFunction(module, "llvm.experimental.constrained.sqrt.f64");
                    LLVMTypeRef params[] = {float_type, LLVMMetadataTypeInContext(ctx), LLVMMetadataTypeInContext(ctx)};
                    auto* intrinsic_type = LLVMFunctionType(float_type, params, 3, 0);
                    if (!intrinsic) intrinsic = LLVMAddFunction(module, "llvm.experimental.constrained.sqrt.f64", intrinsic_type);
                    LLVMValueRef args[] = {
                        LLVMBuildBitCast(builder, source, float_type, "sqrt_input"),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "round.dynamic", 13)),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "fpexcept.strict", 15)),
                    };
                    auto* computed = LLVMBuildCall2(builder, intrinsic_type, intrinsic, args, 3, "fp_sqrt");
                    LLVMAddCallSiteAttribute(computed, LLVMAttributeFunctionIndex, strictfp);
                    auto* bits = LLVMBuildBitCast(builder, computed, i64, "sqrt_bits");
                    auto* exponent = LLVMConstInt(i64, 0x7ff0000000000000ULL, 0);
                    auto* fraction = LLVMConstInt(i64, 0x000fffffffffffffULL, 0);
                    auto* quiet = LLVMConstInt(i64, 0x0008000000000000ULL, 0);
                    auto is_nan = [&](LLVMValueRef input) {
                        return LLVMBuildAnd(builder,
                            LLVMBuildICmp(builder, LLVMIntEQ, LLVMBuildAnd(builder, input, exponent, "sqrt_exponent"),
                                exponent, "sqrt_max_exponent"),
                            LLVMBuildICmp(builder, LLVMIntNE, LLVMBuildAnd(builder, input, fraction, "sqrt_fraction"),
                                LLVMConstInt(i64, 0, 0), "sqrt_fraction_nonzero"), "sqrt_is_nan");
                    };
                    auto* fpcr = LLVMBuildLoad2(builder, i64, fpcr_slot, "fpcr");
                    auto* default_nan = LLVMBuildICmp(builder, LLVMIntNE,
                        LLVMBuildAnd(builder, fpcr, LLVMConstInt(i64, 1ULL << 25, 0), "sqrt_dn_bit"),
                        LLVMConstInt(i64, 0, 0), "sqrt_default_nan");
                    value = LLVMBuildSelect(builder, is_nan(bits),
                        LLVMBuildSelect(builder, default_nan, LLVMConstInt(i64, 0x7ff8000000000000ULL, 0),
                            LLVMBuildSelect(builder, is_nan(source), LLVMBuildOr(builder, source, quiet, "sqrt_quiet_nan"),
                                LLVMConstInt(i64, 0x7ff8000000000000ULL, 0), "sqrt_nan_input"), "sqrt_nan_mode"),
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
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "round.tonearest", 15)),
                        LLVMMetadataAsValue(ctx, LLVMMDStringInContext2(ctx, "fpexcept.strict", 15)),
                    };
                    auto* converted = LLVMBuildCall2(builder, intrinsic_type, intrinsic, args, 3, "fixed_to_single");
                    LLVMAddCallSiteAttribute(converted, LLVMAttributeFunctionIndex, strictfp);
                    value = LLVMBuildBitCast(builder, converted, i32, "fixed_single_bits");
                    break;
                }
                case IR::Opcode::FPDoubleToFixedU32: {
                    auto* bits = resolve(inst.GetArg(0), i64);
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
                case IR::Opcode::FPDoubleToFixedS64:
                case IR::Opcode::FPDoubleToFixedS32: {
                    const bool word = inst.GetOpcode() == IR::Opcode::FPDoubleToFixedS32;
                    auto* result_type = word ? i32 : i64;
                    auto* bits = resolve(inst.GetArg(0), i64);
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
                case IR::Opcode::FPMinNumeric32: {
                    const bool maximum = inst.GetOpcode() == IR::Opcode::FPMaxNumeric32;
                    auto* fpcr = LLVMBuildLoad2(builder, i64, fpcr_slot, "fpcr");
                    auto* fz = LLVMBuildICmp(builder, LLVMIntNE,
                        LLVMBuildAnd(builder, fpcr, LLVMConstInt(i64, 1ULL << 24, 0), "fz_bit"),
                        LLVMConstInt(i64, 0, 0), "minmax_fz");
                    auto* dn = LLVMBuildICmp(builder, LLVMIntNE,
                        LLVMBuildAnd(builder, fpcr, LLVMConstInt(i64, 1ULL << 25, 0), "dn_bit"),
                        LLVMConstInt(i64, 0, 0), "minmax_dn");
                    auto* sign = LLVMConstInt(i32, 0x80000000, 0);
                    auto* magnitude_mask = LLVMConstInt(i32, 0x7fffffff, 0);
                    auto* zero = LLVMConstInt(i32, 0, 0);
                    auto flush = [&](LLVMValueRef bits) {
                        auto* magnitude = LLVMBuildAnd(builder, bits, magnitude_mask, "operand_magnitude");
                        auto* subnormal = LLVMBuildAnd(builder,
                            LLVMBuildICmp(builder, LLVMIntNE, magnitude, zero, "nonzero_operand"),
                            LLVMBuildICmp(builder, LLVMIntULT, magnitude,
                                LLVMConstInt(i32, 0x00800000, 0), "subnormal_operand"), "subnormal");
                        return LLVMBuildSelect(builder, LLVMBuildAnd(builder, fz, subnormal, "flush_operand"),
                            LLVMBuildAnd(builder, bits, sign, "signed_zero"), bits, "minmax_operand");
                    };
                    auto* lhs = flush(resolve(inst.GetArg(0), i32));
                    auto* rhs = flush(resolve(inst.GetArg(1), i32));
                    auto classify = [&](LLVMValueRef bits) {
                        auto* magnitude = LLVMBuildAnd(builder, bits, magnitude_mask, "nan_magnitude");
                        return LLVMBuildICmp(builder, LLVMIntUGT, magnitude,
                            LLVMConstInt(i32, 0x7f800000, 0), "is_nan");
                    };
                    auto* lhs_nan = classify(lhs);
                    auto* rhs_nan = classify(rhs);
                    auto* lhs_snan = LLVMBuildAnd(builder, lhs_nan, LLVMBuildICmp(builder, LLVMIntEQ,
                        LLVMBuildAnd(builder, lhs, LLVMConstInt(i32, 0x00400000, 0), "lhs_quiet"), zero, "lhs_signaling"), "lhs_snan");
                    auto* rhs_snan = LLVMBuildAnd(builder, rhs_nan, LLVMBuildICmp(builder, LLVMIntEQ,
                        LLVMBuildAnd(builder, rhs, LLVMConstInt(i32, 0x00400000, 0), "rhs_quiet"), zero, "rhs_signaling"), "rhs_snan");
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
                        LLVMBuildOr(builder, lhs, LLVMConstInt(i32, 0x00400000, 0), "quiet_lhs"),
                        LLVMBuildSelect(builder, rhs_snan,
                            LLVMBuildOr(builder, rhs, LLVMConstInt(i32, 0x00400000, 0), "quiet_rhs"),
                            LLVMBuildSelect(builder, lhs_nan,
                                LLVMBuildSelect(builder, rhs_nan, lhs, rhs, "first_or_numeric"), lhs, "numeric_or_nan"),
                            "rhs_nan_priority"), "lhs_nan_priority");
                    auto* nan_case = LLVMBuildOr(builder, lhs_nan, rhs_nan, "nan_case");
                    auto* default_nan = LLVMBuildAnd(builder, dn,
                        LLVMBuildOr(builder, invalid, LLVMBuildAnd(builder, lhs_nan, rhs_nan, "two_nan"),
                            "default_nan_needed"), "dn_nan");
                    value = LLVMBuildSelect(builder, nan_case,
                        LLVMBuildSelect(builder, default_nan, LLVMConstInt(i32, 0x7fc00000, 0),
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
                    if (mapped_memory) {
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
                case IR::Opcode::SignExtendWordToLong:
                    value = LLVMBuildSExt(builder, resolve(inst.GetArg(0), i32), i64, "sign_extend_word");
                    break;
                case IR::Opcode::UnsignedDiv32: {
                    auto* divisor = resolve(inst.GetArg(1), i32);
                    auto* zero = LLVMConstInt(i32, 0, 0);
                    auto* is_zero = LLVMBuildICmp(builder, LLVMIntEQ, divisor, zero, "divisor_zero");
                    auto* safe_divisor = LLVMBuildSelect(builder, is_zero, LLVMConstInt(i32, 1, 0), divisor, "safe_divisor");
                    auto* quotient = LLVMBuildUDiv(builder, resolve(inst.GetArg(0), i32), safe_divisor, "quotient");
                    value = LLVMBuildSelect(builder, is_zero, zero, quotient, "udiv32");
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
                case IR::Opcode::AndNot64:
                    value = LLVMBuildAnd(builder, resolve(inst.GetArg(0), i64),
                        LLVMBuildNot(builder, resolve(inst.GetArg(1), i64), "not_rhs"), "and_not");
                    break;
                case IR::Opcode::ByteReverseDual:
                case IR::Opcode::CountLeadingZeros64: {
                    const bool reverse = inst.GetOpcode() == IR::Opcode::ByteReverseDual;
                    const char* name = reverse ? "llvm.bswap.i64" : "llvm.ctlz.i64";
                    LLVMTypeRef params[] = {i64, i1};
                    auto* intrinsic_type = LLVMFunctionType(i64, params, reverse ? 1 : 2, 0);
                    auto* intrinsic = LLVMGetNamedFunction(module, name);
                    if (!intrinsic) intrinsic = LLVMAddFunction(module, name, intrinsic_type);
                    LLVMValueRef args[] = {resolve(inst.GetArg(0), i64), LLVMConstInt(i1, 0, 0)};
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
                    const bool word = opcode == IR::Opcode::Add32 || opcode == IR::Opcode::Sub32 || opcode == IR::Opcode::And32;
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
            if (leaf) {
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
                LLVMBuildCondBr(builder, check_bit, completed, header);
                LLVMPositionBuilderAtEnd(builder, header);
                auto* can_continue = LLVMBuildICmp(builder, LLVMIntSGT, after, LLVMConstInt(i64, 0, 0), "can_continue");
                LLVMBuildCondBr(builder, can_continue, body, exhausted);
                LLVMPositionBuilderAtEnd(builder, exhausted);
                LLVMBuildStore(builder, LLVMConstInt(i64, A64::LocationDescriptor{block.Location()}.PC(), 0), pc_slot);
                LLVMBuildRetVoid(builder);
                LLVMPositionBuilderAtEnd(builder, completed);
                LLVMBuildStore(builder, LLVMConstInt(i64, A64::LocationDescriptor{exit->next}.PC(), 0), pc_slot);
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
            LLVMDisposeBuilder(builder);
            builder = nullptr;

            auto* thread_safe_module = LLVMOrcCreateNewThreadSafeModule(module, context);
            module = nullptr;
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
        if (!has_fp_arithmetic) {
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

private:
    bool has_fp_arithmetic{};
    LLVMCompileSession* shared_session{};
    LLVMOrcLLJITRef jit{};
    LLVMOrcThreadSafeContextRef context{};
};

struct PreparedProbeBridge {
    std::shared_ptr<LLVMCompileSession> session;
    std::shared_ptr<LLVMIntegerLoop> compiled;
    RecordingA64TestEnv* memory{};
    std::uint64_t tpidrro{};
    std::uint64_t entries{};
    bool copy_all_vectors{};
};

void ExecutePreparedProbe(A64::Jit& jit, std::int64_t& remaining, void* context) noexcept {
    auto& bridge = *static_cast<PreparedProbeBridge*>(context);
    ++bridge.entries;
    if (bridge.entries > 8) {
        jit.HaltExecution(HaltReason::UserDefined1);
        return;
    }
    ProbeState state{};
    state.reg = jit.GetRegisters();
    state.sp = jit.GetSP();
    state.pc = jit.GetPC();
    state.nzcv = jit.GetPstate();
    state.ticks = remaining > 0 ? static_cast<std::uint64_t>(remaining) : 0;
    state.fpcr = jit.GetFpcr();
    state.fpsr = jit.GetFpsr();
    state.tpidrro = bridge.tpidrro;
    if (bridge.copy_all_vectors) {
        for (std::size_t i = 0; i < state.vector.size(); ++i) state.vector[i] = jit.GetVector(i);
    } else {
        for (auto mask = bridge.compiled->vector_reads; mask; mask &= mask - 1) {
            const auto i = std::countr_zero(mask);
            state.vector[i] = jit.GetVector(i);
        }
    }
    if (bridge.memory) {
        state.memory_context = bridge.memory;
        state.read_memory = ProbeMemoryRead;
        state.write_memory = ProbeMemoryWrite;
        state.read_memory128 = ProbeMemoryRead128;
        state.write_memory128 = ProbeMemoryWrite128;
    }
    bridge.compiled->Run(&state);
    jit.SetRegisters(state.reg);
    jit.SetSP(state.sp);
    jit.SetPC(state.pc);
    jit.SetPstate(static_cast<std::uint32_t>(state.nzcv));
    jit.SetFpcr(static_cast<std::uint32_t>(state.fpcr));
    jit.SetFpsr(static_cast<std::uint32_t>(state.fpsr));
    if (bridge.copy_all_vectors) {
        for (std::size_t i = 0; i < state.vector.size(); ++i) jit.SetVector(i, state.vector[i]);
    } else {
        for (auto mask = bridge.compiled->vector_writes; mask; mask &= mask - 1) {
            const auto i = std::countr_zero(mask);
            jit.SetVector(i, state.vector[i]);
        }
    }
    remaining -= static_cast<std::int64_t>(state.consumed_cycles);
}

} // namespace

TEST_CASE("A64: LLVM census rejects invalid text spans", "[a64][llvm-probe]") {
    REQUIRE(TextSpanFits(0x1040, 0x1000, 0x40, 0x10, 4));
    REQUIRE_FALSE(TextSpanFits(0x103c, 0x1000, 0x40, 0x10, 1));
    REQUIRE_FALSE(TextSpanFits(0x1044, 0x1000, 0x40, 0x10, 4));
    REQUIRE_FALSE(TextSpanFits(0x1040, 0x1000, 0x40, 0x10, 0));
    REQUIRE_FALSE(TextSpanFits(std::numeric_limits<std::uint64_t>::max(), 0x1000, 0x40, 0x10, 4));
    REQUIRE_FALSE(TextSpanFits(0x1040, std::numeric_limits<std::uint64_t>::max(), 0x40, 0x10, 1));
    REQUIRE(ManifestChecksum("abc") == 0xe71fa2190541574bULL);
    REQUIRE(ManifestChecksum("abd") != ManifestChecksum("abc"));
}

TEST_CASE("A64: LLVM compilation session retains distinct native entries", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {0x91000400, 0x14000000}); // ADD X0, X0, #1; B .
    LLVMCompileSession session;
    LLVMIntegerLoop first{block, &session};
    LLVMIntegerLoop second{block, &session};
    REQUIRE(first.entry != second.entry);
    for (const auto* probe : {&first, &second}) {
        ProbeState state{};
        state.reg[0] = 41;
        state.ticks = block.CycleCount();
        probe->Run(&state);
        REQUIRE(state.reg[0] == 42);
        REQUIRE(state.ticks == 0);
        REQUIRE(state.pc == 4);
    }
}

TEST_CASE("A64: pre-run LLVM integer block enters Dynarmic dispatcher", "[a64][llvm-probe][hot-block]") {
    struct CountingEnv : RecordingA64TestEnv {
        std::uint64_t total_ticks{};
        void AddTicks(std::uint64_t ticks) override {
            total_ticks += ticks;
            RecordingA64TestEnv::AddTicks(ticks);
        }
    } env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {0x91000400, 0x14000002, 0xd503201f, 0x91000800, 0x17fffffc};
    // Hot ADD +1 / B -> baseline ADD +2 / B -> hot.
    A64::UserConfig config{};
    config.callbacks = &env;
    const A64::LocationDescriptor location{0x1040, {}};
    IR::Block block{location};
    A64::Translate(block, location, config);
    Optimization::Optimize(block, config, {});
    REQUIRE(block.CycleCount() == 2);
    REQUIRE(SupportedOperations(block));
    auto bridge = std::make_shared<PreparedProbeBridge>();
    bridge->session = std::make_shared<LLVMCompileSession>();
    bridge->compiled = std::make_shared<LLVMIntegerLoop>(block, bridge->session.get());
    auto candidate = A64::HotBlockCandidate::FromProfile(0x1040, location.UniqueHash(),
                                                         0x1000, 0x40, 0x100,
                                                         {env.code_mem[0], env.code_mem[1]});
    REQUIRE(candidate);
    auto prepared = std::make_shared<A64::PrecompiledBlockSet>();
    prepared->load_base = 0x1000;
    prepared->blocks.push_back({*candidate, ExecutePreparedProbe, bridge.get(), bridge});
    config.precompiled_blocks = prepared;
    A64::Jit tier{config};
    config.precompiled_blocks.reset();
    config.optimizations &= ~(OptimizationFlag::BlockLinking | OptimizationFlag::FastDispatch |
                              OptimizationFlag::ReturnStackBuffer);
    A64::Jit baseline{config};
    std::mt19937_64 random{0xa4b119};
    for (int trial = 0; trial < 100; ++trial) {
        std::array<std::uint64_t, 31> initial{};
        for (auto& reg : initial) reg = random();
        const auto initial_sp = random();
        const auto initial_nzcv = static_cast<std::uint32_t>(random()) & 0xf0000000U;
        tier.SetRegisters(initial);
        tier.SetSP(initial_sp);
        tier.SetPstate(initial_nzcv);
        tier.SetPC(0x1040);
        const auto budget = std::array<std::uint64_t, 4>{0, 1, 2, 8}[trial % 4];
        bridge->entries = 0;
        env.ticks_left = budget;
        env.total_ticks = 0;
        tier.Run();
        const auto tier_ticks = env.ticks_left;
        const auto tier_consumed = env.total_ticks;
        baseline.SetRegisters(initial);
        baseline.SetSP(initial_sp);
        baseline.SetPstate(initial_nzcv);
        baseline.SetPC(0x1040);
        env.ticks_left = budget;
        env.total_ticks = 0;
        baseline.Run();
        INFO("trial=" << trial);
        REQUIRE(bridge->entries == (budget == 8 ? 2U : 1U));
        REQUIRE(tier.GetRegisters() == baseline.GetRegisters());
        REQUIRE(tier.GetSP() == baseline.GetSP());
        REQUIRE(tier.GetPC() == baseline.GetPC());
        REQUIRE(tier.GetPstate() == baseline.GetPstate());
        REQUIRE(tier_ticks == env.ticks_left);
        REQUIRE(tier_consumed == env.total_ticks);
    }
}

TEST_CASE("A64: LLVM integer loop differential", "[a64][llvm-probe]") {
    struct Program {
        const char* name;
        std::vector<std::uint32_t> code;
        bool countdown;
    };
    const std::array programs{
        Program{"increment", {0x91000400, 0xb5ffffe1}, false},
        Program{"register arithmetic and Boolean chain", {
            0x8b020000, // add x0, x0, x2
            0xca000063, // eor x3, x3, x0
            0x8a030084, // and x4, x4, x3
            0xaa0200a5, // orr x5, x5, x2
            0xcb0500c6, // sub x6, x6, x5
            0xb5ffff61, // cbnz x1, start
        }, false},
        Program{"bitfield shifts and dependent arithmetic", {
            0xd37be8e7, // lsl x7, x7, #5
            0xd343fd08, // lsr x8, x8, #3
            0x8b0800e9, // add x9, x7, x8
            0xca02012a, // eor x10, x9, x2
            0xb5ffff81, // cbnz x1, start
        }, false},
        Program{"countdown branch", {
            0x8b020000, // add x0, x0, x2
            0xd1000442, // sub x2, x2, #1
            0xb5ffffc2, // cbnz x2, start
        }, true},
        Program{"mixed integer kernel", {
            0x8b030000, // add x0, x0, x3
            0xca000084, // eor x4, x4, x0
            0x9b027c85, // mul x5, x4, x2
            0x93c534a6, // ror x6, x5, #13
            0x8a0300c7, // and x7, x6, x3
            0xaa0000e8, // orr x8, x7, x0
            0xcb050109, // sub x9, x8, x5
            0xd379e12a, // lsl x10, x9, #7
            0xd349fd4b, // lsr x11, x10, #9
            0xca00016c, // eor x12, x11, x0
            0x8b0c0063, // add x3, x3, x12
            0xd1000442, // sub x2, x2, #1
            0xb5fffe82, // cbnz x2, start
        }, true},
    };
    std::mt19937_64 random{0x41164};
    for (const auto& program : programs) {
        A64TestEnv env;
        A64::UserConfig config{};
        auto block = MakeLoop(env, config, program.code);
        REQUIRE(SupportedOperations(block));
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (int i = 0; i < 220; ++i) {
            ProbeState state{};
            for (auto& reg : state.reg) {
                reg = random();
            }
            state.reg[0] = i == 0 ? std::numeric_limits<std::uint64_t>::max() : random();
            state.reg[1] = i % 4 == 0 ? 0 : 1;
            if (program.countdown) {
                state.reg[2] = 1 + random() % 50;
            }
            const auto cycles = block.CycleCount();
            const auto iterations = program.countdown ? state.reg[2] : 1 + random() % 50;
            const auto available = program.countdown ? iterations * cycles :
                                   state.reg[1] == 0 ? cycles : std::uint64_t{50} * cycles;
            const auto requested = i < 20 ? static_cast<std::uint64_t>(i) :
                                   (1 + random() % iterations) * cycles - static_cast<unsigned>(i % 3 == 0);
            const auto ticks = i == 19 ? std::numeric_limits<std::uint64_t>::max() :
                               std::min(requested, available);
            state.ticks = ticks;
            const auto initial_regs = state.reg;
            state.nzcv = random() & 0xf0000000;
            const auto initial_nzcv = state.nzcv;
            probe.entry(&state);

            for (std::size_t reg = 0; reg < initial_regs.size(); ++reg) {
                baseline.SetRegister(reg, initial_regs[reg]);
            }
            baseline.SetPC(0);
            baseline.SetPstate(static_cast<std::uint32_t>(initial_nzcv));
            env.ticks_left = ticks;
            baseline.Run();
            INFO(program.name << " case=" << i << " budget=" << ticks);
            for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                INFO("register=" << reg);
                REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
            }
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
        }
    }

    A64TestEnv unsupported_env;
    unsupported_env.code_mem = {0xc85f7c20, 0x14000000}; // ldxr x0, [x1]; b .
    A64::UserConfig unsupported_config{};
    unsupported_config.callbacks = &unsupported_env;
    const A64::LocationDescriptor location{0, {}};
    IR::Block unsupported{location};
    A64::Translate(unsupported, location, unsupported_config);
    Optimization::Optimize(unsupported, unsupported_config, {});
    REQUIRE_FALSE(SupportedOperations(unsupported));
}

TEST_CASE("A64: LLVM conditional comparison differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x91001021, // add x1, x1, #4
        0x91004000, // add x0, x0, #16
        0xeb01005f, // cmp x2, x1
        0x54000041, // b.ne +8
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(block.CycleCount() == 4);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    std::mt19937_64 random{0xc04d1};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{4},
        std::uint64_t{0x7fffffffffffffff}, std::uint64_t{0x8000000000000000},
        std::numeric_limits<std::uint64_t>::max(),
    };
    for (int i = 0; i < 500; ++i) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        state.reg[1] = i < 36 ? boundaries[i / 6] : random();
        state.reg[2] = i < 36 ? boundaries[i % 6] + 4 :
                       i % 2 == 0 ? state.reg[1] + 4 : random();
        state.nzcv = random() & 0xf0000000;
        state.ticks = 1 + i % 4;
        const auto initial = state;
        probe.entry(&state);

        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
            baseline.SetRegister(reg, initial.reg[reg]);
        }
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("case=" << i << " budget=" << initial.ticks);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
    }
}

TEST_CASE("A64: LLVM arithmetic and logical NZCV differential", "[a64][llvm-probe]") {
    struct Program {
        const char* name;
        std::uint32_t instruction;
        unsigned lhs;
        unsigned rhs;
    };
    constexpr std::array programs{
        Program{"adds x", 0xab020020, 1, 2},
        Program{"adds w", 0x2b050083, 4, 5},
        Program{"subs x", 0xeb0800e6, 7, 8},
        Program{"subs w", 0x6b0800e6, 7, 8},
        Program{"ands x", 0xea0b0149, 10, 11},
        Program{"ands w", 0x6a0e01ac, 13, 14},
    };
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x7fffffff},
        std::uint64_t{0x80000000}, std::uint64_t{0x7fffffffffffffff},
        std::uint64_t{0x8000000000000000}, std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xf1a65};
    for (const auto& program : programs) {
        for (std::uint32_t cond = 0; cond < 16; ++cond) {
            A64TestEnv env;
            A64::UserConfig config{};
            auto block = MakeLoop(env, config, {
                program.instruction,
                0x9a9602b4 | cond << 12, // csel x20, x21, x22, cond
                0x54000040 | cond, // b.cond +8
            });
            INFO(program.name << " condition=" << cond);
            REQUIRE(SupportedOperations(block));
            REQUIRE(SupportedTerminal(block));
            REQUIRE(block.CycleCount() == 3);
            LLVMIntegerLoop probe{block};
            A64::Jit baseline{config};
            for (int trial = 0; trial < 112; ++trial) {
                ProbeState state{};
                for (auto& reg : state.reg) reg = random();
                if (trial < 49) {
                    state.reg[program.lhs] = boundaries[trial / 7];
                    state.reg[program.rhs] = boundaries[trial % 7];
                }
                state.nzcv = std::uint64_t{static_cast<unsigned>(trial) & 15} << 28;
                state.ticks = block.CycleCount();
                const auto initial = state;
                probe.entry(&state);
                for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
                    baseline.SetRegister(reg, initial.reg[reg]);
                }
                baseline.SetPC(0);
                baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
                env.ticks_left = initial.ticks;
                baseline.Run();
                INFO("trial=" << trial);
                for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                    INFO("register=" << reg);
                    REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
                }
                REQUIRE(state.pc == baseline.GetPC());
                REQUIRE(state.ticks == env.ticks_left);
                REQUIRE(state.nzcv == baseline.GetPstate());
            }
        }
    }
}

TEST_CASE("A64: LLVM conditional select differential", "[a64][llvm-probe]") {
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x7fffffff},
        std::uint64_t{0x80000000}, std::uint64_t{0x7fffffffffffffff},
        std::uint64_t{0x8000000000000000}, std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xc5e1ec7};
    for (bool compare : {false, true}) {
        for (std::uint32_t cond = 0; cond < 16; ++cond) {
            A64TestEnv env;
            A64::UserConfig config{};
            std::vector<std::uint32_t> code;
            if (compare) code.push_back(0xeb01001f); // cmp x0, x1
            code.push_back(0x1a840062 | cond << 12); // csel w2, w3, w4, cond
            code.push_back(0x9a8700c5 | cond << 12); // csel x5, x6, x7, cond
            code.push_back(0x4a050048); // eor w8, w2, w5
            code.push_back(0x8b0800aa); // add x10, x5, x8
            code.push_back(compare ? 0x54000041 : 0xb5ffff89); // b.ne +8 / cbnz x9, start
            auto block = MakeLoop(env, config, code);
            INFO("compare=" << compare << " condition=" << cond);
            REQUIRE(SupportedOperations(block));
            REQUIRE(SupportedTerminal(block));
            REQUIRE(block.CycleCount() == code.size());
            std::set<IR::Opcode> operations;
            for (const auto& inst : block.instructions) operations.insert(inst.GetOpcode());
            REQUIRE(operations.contains(IR::Opcode::ConditionalSelect32));
            REQUIRE(operations.contains(IR::Opcode::ConditionalSelect64));
            LLVMIntegerLoop probe{block};
            A64::Jit baseline{config};
            for (int trial = 0; trial < 96; ++trial) {
                ProbeState state{};
                for (auto& reg : state.reg) reg = random();
                if (trial < 49) {
                    state.reg[0] = boundaries[trial / 7];
                    state.reg[1] = boundaries[trial % 7];
                }
                state.reg[3] = trial % 2 ? std::numeric_limits<std::uint64_t>::max() : 0x80000000;
                state.reg[4] = trial % 2 ? 0x100000000 : 0x7fffffff;
                state.reg[6] = trial % 2 ? 0 : std::numeric_limits<std::uint64_t>::max();
                state.reg[7] = trial % 2 ? 0x8000000000000000 : 1;
                state.reg[9] = trial % 2;
                state.nzcv = std::uint64_t{static_cast<unsigned>(trial) & 15} << 28;
                state.ticks = block.CycleCount();
                const auto initial = state;
                probe.entry(&state);
                for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
                    baseline.SetRegister(reg, initial.reg[reg]);
                }
                baseline.SetPC(0);
                baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
                env.ticks_left = initial.ticks;
                baseline.Run();
                INFO("trial=" << trial);
                for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                    INFO("register=" << reg);
                    REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
                }
                REQUIRE(state.pc == baseline.GetPC());
                REQUIRE(state.ticks == env.ticks_left);
                REQUIRE(state.nzcv == baseline.GetPstate());
            }
        }
    }
}

TEST_CASE("A64: LLVM non-looping check-bit exits", "[a64][llvm-probe]") {
    std::mt19937_64 random{0xb17b4a};
    constexpr std::array bits{-1, 0, 1, 31, 32, 63};
    for (int variant = 0; variant < 24; ++variant) {
        const bool nonzero = variant & 1;
        const bool backward = variant & 2;
        const int bit = bits[variant / 4];
        const std::uint32_t displacement = backward ?
            (bit < 0 ? 0x00ffffe0 : 0x0007ffe0) : 0x40; // -4 / +8 bytes
        const std::uint32_t branch = bit < 0 ?
            ((nonzero ? 0xb5000001 : 0xb4000001) | displacement) :
            ((nonzero ? 0x37000001 : 0x36000001) |
             (static_cast<std::uint32_t>(bit >> 5) << 31) |
             (static_cast<std::uint32_t>(bit & 31) << 19) | displacement);
        A64TestEnv env;
        A64::UserConfig config{};
        auto block = MakeLoop(env, config, {
            0x91000400, // add x0, x0, #1
            0x4a030042, // eor w2, w2, w3
            branch, // cbz/cbnz/tbz/tbnz x1, +8 or -4
        });
        INFO("nonzero=" << nonzero << " bit=" << bit << " backward=" << backward);
        REQUIRE(SupportedOperations(block));
        REQUIRE(SupportedTerminal(block));
        REQUIRE(block.CycleCount() == 3);
        if (bit >= 0) {
            REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
                return inst.GetOpcode() == IR::Opcode::TestBit;
            }));
        }
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (int trial = 0; trial < 120; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            const auto mask = bit < 0 ? std::uint64_t{1} : std::uint64_t{1} << bit;
            switch (trial % 6) {
            case 0: state.reg[1] = 0; break;
            case 1: state.reg[1] = mask; break;
            case 2: state.reg[1] = ~mask; break;
            case 3: state.reg[1] = std::numeric_limits<std::uint64_t>::max(); break;
            case 4: state.reg[1] = bit < 32 ? 0x100000000 : 0x80000000; break;
            default:
                break;
            }
            state.nzcv = random() & 0xf0000000;
            state.ticks = 1 + trial % 3;
            const auto initial = state;
            probe.entry(&state);
            for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
                baseline.SetRegister(reg, initial.reg[reg]);
            }
            baseline.SetPC(0);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("trial=" << trial);
            for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                INFO("register=" << reg);
                REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
            }
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
        }
    }
}

TEST_CASE("A64: LLVM three-block memory and branch graph", "[a64][llvm-probe]") {
    RecordingA64TestEnv env;
    env.code_mem = {
        0x39400024, // ldrb w4, [x1]
        0x11000484, // add w4, w4, #1
        0x39000024, // strb w4, [x1]
        0x6b02009f, // cmp w4, w2
        0x54000041, // b.ne to PC 24, otherwise PC 20
        0xb5ffff63, // PC 20: cbnz x3, PC 0, otherwise PC 24
        0x91000400, // PC 24: add x0, x0, #1
        0xb5ffff23, // cbnz x3, PC 0, otherwise PC 32
    };
    A64::UserConfig config{};
    config.callbacks = &env;
    auto translate = [&](std::uint64_t pc) {
        const A64::LocationDescriptor location{pc, {}};
        IR::Block block{location};
        A64::Translate(block, location, config);
        Optimization::Optimize(block, config, {});
        return block;
    };
    const auto first = translate(0);
    const auto equal = translate(20);
    const auto unequal = translate(24);
    REQUIRE(first.CycleCount() == 5);
    REQUIRE(equal.CycleCount() == 1);
    REQUIRE(unequal.CycleCount() == 2);
    for (const auto* block : {&first, &equal, &unequal}) {
        REQUIRE(SupportedOperations(*block));
        REQUIRE(SupportedTerminal(*block));
    }
    LLVMIntegerLoop first_llvm{first};
    LLVMIntegerLoop equal_llvm{equal};
    LLVMIntegerLoop unequal_llvm{unequal};
    A64::Jit baseline{config};
    std::mt19937_64 random{0x3b10c};
    std::size_t equal_exits = 0;
    std::size_t unequal_exits = 0;
    for (int trial = 0; trial < 240; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        const auto initial_byte = static_cast<std::uint8_t>(random() % 240);
        state.reg[1] = 0x1000 + trial % 8;
        state.reg[2] = initial_byte + 1 + trial % 3;
        state.reg[3] = 1;
        state.pc = 0;
        state.ticks = 1 + trial % 51;
        state.nzcv = random() & 0xf0000000;
        state.sp = random();
        state.memory_context = &env;
        state.read_memory = ProbeMemoryRead;
        state.write_memory = ProbeMemoryWrite;
        env.modified_memory.clear();
        env.modified_memory[state.reg[1]] = initial_byte;
        const auto initial = state;
        const auto initial_memory = env.modified_memory;
        while (state.ticks) {
            switch (state.pc) {
            case 0: first_llvm.entry(&state); break;
            case 20: ++equal_exits; equal_llvm.entry(&state); break;
            case 24: ++unequal_exits; unequal_llvm.entry(&state); break;
            default: FAIL("unexpected LLVM graph exit");
            }
        }
        const auto probe_events = env.events;
        const auto probe_memory = env.modified_memory;
        env.events.clear();
        env.reads.clear();
        env.writes.clear();
        env.modified_memory = initial_memory;
        env.code_mem_modified_by_guest = false;
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
            baseline.SetRegister(reg, initial.reg[reg]);
        }
        baseline.SetSP(initial.sp);
        baseline.SetPC(initial.pc);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " initial ticks=" << initial.ticks);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(env.events == probe_events);
        REQUIRE(env.modified_memory == probe_memory);
        REQUIRE_FALSE(env.code_mem_modified_by_guest);
        env.events.clear();
        env.reads.clear();
        env.writes.clear();
    }
    REQUIRE(equal_exits > 0);
    REQUIRE(unequal_exits > 0);
}

TEST_CASE("A64: LLVM direct and indirect dispatch differential", "[a64][llvm-probe]") {
    struct Program {
        const char* name;
        std::uint32_t instruction;
    };
    constexpr std::array programs{
        Program{"b +8", 0x14000002},
        Program{"b self", 0x14000000},
        Program{"bl +8", 0x94000002},
        Program{"br x2", 0xd61f0040},
        Program{"blr x2", 0xd63f0040},
        Program{"br x30", 0xd61f03c0},
        Program{"blr x30", 0xd63f03c0},
        Program{"ret x2", 0xd65f0040},
        Program{"ret x30", 0xd65f03c0},
    };
    std::mt19937_64 random{0xd15ba7c};
    constexpr std::array targets{
        std::uint64_t{0}, std::uint64_t{4}, std::uint64_t{0x1000},
        std::uint64_t{0x801f3148}, std::uint64_t{0x7ffffffffffffc},
        std::uint64_t{0x3611ecc7a27d5830}, std::uint64_t{0x0080000000000000},
        std::uint64_t{0xff80000000000000},
    };
    for (const auto& program : programs) {
        A64TestEnv env;
        A64::UserConfig config{};
        config.optimizations &= ~OptimizationFlag::BlockLinking;
        config.optimizations &= ~OptimizationFlag::FastDispatch;
        config.optimizations &= ~OptimizationFlag::ReturnStackBuffer;
        auto block = MakeLoop(env, config, {program.instruction});
        INFO(program.name);
        REQUIRE(SupportedOperations(block));
        REQUIRE(SupportedTerminal(block));
        REQUIRE(block.CycleCount() == 1);
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (int trial = 0; trial < 120; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            const auto target = trial < 40 ? targets[trial % targets.size()] : random() & ~std::uint64_t{3};
            state.reg[2] = target;
            state.reg[30] = target ^ 0x1000;
            state.nzcv = random() & 0xf0000000;
            state.sp = random();
            state.ticks = 1;
            const auto initial = state;
            probe.entry(&state);
            for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
                baseline.SetRegister(reg, initial.reg[reg]);
            }
            baseline.SetSP(initial.sp);
            baseline.SetPC(0);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("trial=" << trial << " target=" << target);
            for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                INFO("register=" << reg);
                REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
            }
            REQUIRE(state.sp == baseline.GetSP());
            REQUIRE(state.pc == baseline.GetPC());
            if (std::string_view{program.name} == "ret x2") REQUIRE(state.pc == target);
            if (std::string_view{program.name} == "ret x30") REQUIRE(state.pc == (target ^ 0x1000));
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
        }
    }
}

TEST_CASE("A64: LLVM mixed-width arithmetic differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x2a0103e0, // mov w0, w1
        0x11000400, // add w0, w0, #1
        0x4a020003, // eor w3, w0, w2
        0x2a010064, // orr w4, w3, w1
        0x1b027c85, // mul w5, w4, w2
        0x510004a6, // sub w6, w5, #1
        0x35ffff47, // cbnz w7, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(block.CycleCount() == 7);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    std::mt19937_64 random{0x32a64};
    for (int i = 0; i < 250; ++i) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        state.reg[1] = i % 5 == 0 ? 0xffffffff : random();
        state.reg[7] = i % 3 == 0 ? 0x100000000 : 0x100000001;
        state.ticks = (i % 3 == 0 ? 1 : 1 + i % 11) * block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        const auto initial = state;
        probe.entry(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
            baseline.SetRegister(reg, initial.reg[reg]);
        }
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("case=" << i << " budget=" << initial.ticks);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
    }
}

TEST_CASE("A64: LLVM vector register transfer differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x9e670020, // fmov d0, x1
        0x9e660002, // fmov x2, d0
        0x1e604083, // fmov d3, d4
        0x4e183cc5, // mov x5, v6.d[1]
        0x4e181d07, // mov v7.d[1], x8
        0x4e1c1dac, // mov v12.s[3], w13
        0x0e1c3d8e, // mov w14, v12.s[3]
        0x1e270149, // fmov s9, w10
        0x1e26012b, // fmov w11, s9
        0x1e204251, // fmov s17, s18
        0x54000041, // b.ne +8
    });
    std::set<IR::Opcode> operations;
    for (const auto& inst : block.instructions) {
        operations.insert(inst.GetOpcode());
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(operations.contains(IR::Opcode::A64SetQ));
    REQUIRE(operations.contains(IR::Opcode::A64GetQ));
    REQUIRE(operations.contains(IR::Opcode::VectorGetElement32));
    REQUIRE(operations.contains(IR::Opcode::VectorGetElement64));
    REQUIRE(operations.contains(IR::Opcode::VectorSetElement32));
    REQUIRE(operations.contains(IR::Opcode::VectorSetElement64));
    REQUIRE(operations.contains(IR::Opcode::ZeroExtendLongToQuad));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 11);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    std::mt19937_64 random{0x128d64};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0xffffffff},
        std::uint64_t{0x8000000000000000}, std::numeric_limits<std::uint64_t>::max(),
    };
    for (int trial = 0; trial < 240; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 50) {
            state.reg[1] = boundaries[trial % boundaries.size()];
            state.vector[4][0] = boundaries[(trial / 5) % boundaries.size()];
            state.vector[4][1] = boundaries[(trial / 10) % boundaries.size()];
            state.vector[6][1] = boundaries[(trial / 2) % boundaries.size()];
            state.reg[8] = boundaries[(trial / 3) % boundaries.size()];
            state.reg[10] = boundaries[(trial / 4) % boundaries.size()];
            state.reg[13] = boundaries[(trial / 6) % boundaries.size()];
            state.vector[7][0] = boundaries[(trial / 7) % boundaries.size()];
            state.vector[7][1] = boundaries[(trial / 8) % boundaries.size()];
            state.vector[12][0] = boundaries[(trial / 9) % boundaries.size()];
            state.vector[12][1] = boundaries[(trial / 10) % boundaries.size()];
        }
        state.nzcv = trial % 2 ? 0 : 0x40000000;
        state.ticks = block.CycleCount();
        const auto initial = state;
        probe.entry(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
    }
}

TEST_CASE("A64: LLVM byte vector lane differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x4e1f1e30, // mov v16.b[15], w17
        0x0e1f3e12, // umov w18, v16.b[15]
        0x4e111e93, // mov v19.b[8], w20
        0x0e113e75, // umov w21, v19.b[8]
        0x4e0f1ef6, // mov v22.b[7], w23
        0x0e0f3ed8, // umov w24, v22.b[7]
        0xb5ffff59, // cbnz x25, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 7);
    REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::VectorSetElement8;
    }));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0xff},
        std::uint64_t{0x100}, std::uint64_t{0xffffffff},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xb1708e};
    for (int trial = 0; trial < 240; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        state.reg[17] = boundaries[trial % boundaries.size()];
        state.reg[20] = boundaries[(trial / 2) % boundaries.size()];
        state.reg[23] = boundaries[(trial / 3) % boundaries.size()];
        state.reg[25] = trial % 2;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        const auto initial = state;
        probe.entry(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
    }
}

TEST_CASE("A64: LLVM FP64 overwritten-result exceptions", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e622820, // fadd d0, d1, d2
        0x1e604060, // fmov d0, d3
        0xb5ffffc4, // cbnz x4, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPAdd64;
    }));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array pairs{
        std::array<std::uint64_t, 2>{0x7ff0000000000001ULL, 0x3ff0000000000000ULL},
        std::array<std::uint64_t, 2>{0x7fefffffffffffffULL, 0x7fefffffffffffffULL},
        std::array<std::uint64_t, 2>{0x3ff0000000000000ULL, 0x3ca0000000000000ULL},
        std::array<std::uint64_t, 2>{0x7ff0000000000000ULL, 0xfff0000000000000ULL},
    };
    for (std::size_t trial = 0; trial < pairs.size(); ++trial) {
        ProbeState state{};
        state.vector[1][0] = pairs[trial][0];
        state.vector[2][0] = pairs[trial][1];
        state.vector[3][0] = 0x3ff0000000000000ULL;
        state.ticks = block.CycleCount();
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetRegister(4, 0);
        baseline.SetPC(0);
        baseline.SetFpcr(0);
        baseline.SetFpsr(0);
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        REQUIRE(state.vector[0] == baseline.GetVector(0));
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
#if defined(__x86_64__) || defined(_M_X64)
    const auto original_entry = probe.entry;
    probe.entry = +[](ProbeState*) {
        _mm_setcsr(0x5f80);
        throw std::runtime_error{"forced probe failure"};
    };
    ProbeState interrupted{};
    const auto host_mxcsr = _mm_getcsr();
    REQUIRE_THROWS_AS(probe.Run(&interrupted), std::runtime_error);
    REQUIRE(_mm_getcsr() == host_mxcsr);
    probe.entry = original_entry;
#endif
}

TEST_CASE("A64: LLVM FP64 overwritten multiply exceptions", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e620820, // fmul d0, d1, d2
        0x1e604060, // fmov d0, d3
        0xb5ffffc4, // cbnz x4, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPMul64;
    }));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array pairs{
        std::array<std::uint64_t, 2>{0x7ff0000000000001ULL, 0x3ff0000000000000ULL},
        std::array<std::uint64_t, 2>{0, 0x7ff0000000000000ULL},
        std::array<std::uint64_t, 2>{0x7fefffffffffffffULL, 0x4000000000000000ULL},
        std::array<std::uint64_t, 2>{0x0010000000000000ULL, 0x0010000000000000ULL},
    };
    for (std::size_t trial = 0; trial < pairs.size(); ++trial) {
        ProbeState state{};
        state.vector[1][0] = pairs[trial][0];
        state.vector[2][0] = pairs[trial][1];
        state.vector[3][0] = 0x3ff0000000000000ULL;
        state.ticks = block.CycleCount();
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetRegister(4, 0);
        baseline.SetPC(0);
        baseline.SetFpcr(0);
        baseline.SetFpsr(0);
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        REQUIRE(state.vector[0] == baseline.GetVector(0));
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM FP64 multiply differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e620820, // fmul d0, d1, d2
        0x1e640803, // fmul d3, d0, d4
        0x1e6708c5, // fmul d5, d6, d7
        0xb5ffffab, // cbnz x11, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001},
        std::uint64_t{0x000fffffffffffff}, std::uint64_t{0x0010000000000000},
        std::uint64_t{0x3fe0000000000000}, std::uint64_t{0x3ff0000000000000},
        std::uint64_t{0x4000000000000000}, std::uint64_t{0xbff0000000000000},
        std::uint64_t{0x7fefffffffffffff}, std::uint64_t{0x7ff0000000000000},
        std::uint64_t{0xfff0000000000000}, std::uint64_t{0x7ff8000000000001},
        std::uint64_t{0xfff8000000000001}, std::uint64_t{0x7ff0000000000001},
        std::uint64_t{0xfff0000000000001}, std::uint64_t{0x3ca0000000000000},
    };
    constexpr std::array modes{
        std::uint64_t{0}, std::uint64_t{1} << 24,
        std::uint64_t{1} << 25, std::uint64_t{1} << 22,
        std::uint64_t{2} << 22, std::uint64_t{3} << 22,
        (std::uint64_t{1} << 24) | (std::uint64_t{1} << 25),
        (std::uint64_t{1} << 24) | (std::uint64_t{2} << 22),
    };
    std::mt19937_64 random{0xf6a164};
    constexpr int matrix_size = static_cast<int>(patterns.size() * patterns.size());
    for (int trial = 0; trial < matrix_size * static_cast<int>(modes.size()) + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < matrix_size * static_cast<int>(modes.size())) {
            const auto pair = trial % matrix_size;
            state.vector[1][0] = patterns[pair / patterns.size()];
            state.vector[2][0] = patterns[pair % patterns.size()];
            state.vector[4][0] = patterns[(pair / 7) % patterns.size()];
            state.vector[6][0] = patterns[(pair / 3) % patterns.size()];
            state.vector[7][0] = patterns[(pair / 5) % patterns.size()];
        }
        state.reg[11] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[11] ? 1 + trial % 4 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = modes[(trial / matrix_size) % modes.size()];
        state.fpsr = trial % 4 == 0 ? 0 : trial % 4 == 1 ? 1 : trial % 4 == 2 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM FP64 divide differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e621820, // fdiv d0, d1, d2
        0x1e641803, // fdiv d3, d0, d4
        0x1e6718c5, // fdiv d5, d6, d7
        0xb5ffffab, // cbnz x11, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001},
        std::uint64_t{0x000fffffffffffff}, std::uint64_t{0x0010000000000000},
        std::uint64_t{0x3fe0000000000000}, std::uint64_t{0x3ff0000000000000},
        std::uint64_t{0x4000000000000000}, std::uint64_t{0xbff0000000000000},
        std::uint64_t{0x7fefffffffffffff}, std::uint64_t{0x7ff0000000000000},
        std::uint64_t{0xfff0000000000000}, std::uint64_t{0x7ff8000000000001},
        std::uint64_t{0xfff8000000000001}, std::uint64_t{0x7ff0000000000001},
        std::uint64_t{0xfff0000000000001}, std::uint64_t{0x3ca0000000000000},
    };
    constexpr std::array modes{
        std::uint64_t{0}, std::uint64_t{1} << 24,
        std::uint64_t{1} << 25, std::uint64_t{1} << 22,
        std::uint64_t{2} << 22, std::uint64_t{3} << 22,
        (std::uint64_t{1} << 24) | (std::uint64_t{1} << 25),
        (std::uint64_t{1} << 24) | (std::uint64_t{2} << 22),
    };
    std::mt19937_64 random{0xf6d164};
    constexpr int matrix_size = static_cast<int>(patterns.size() * patterns.size());
    for (int trial = 0; trial < matrix_size * static_cast<int>(modes.size()) + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < matrix_size * static_cast<int>(modes.size())) {
            const auto pair = trial % matrix_size;
            state.vector[1][0] = patterns[pair / patterns.size()];
            state.vector[2][0] = patterns[pair % patterns.size()];
            state.vector[4][0] = patterns[(pair / 7) % patterns.size()];
            state.vector[6][0] = patterns[(pair / 3) % patterns.size()];
            state.vector[7][0] = patterns[(pair / 5) % patterns.size()];
        }
        state.reg[11] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[11] ? 1 + trial % 4 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = modes[(trial / matrix_size) % modes.size()];
        state.fpsr = trial % 4 == 0 ? 0 : trial % 4 == 1 ? 1 : trial % 4 == 2 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM FP64 overwritten divide exceptions", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e621820, // fdiv d0, d1, d2
        0x1e604060, // fmov d0, d3
        0xb5ffffc4, // cbnz x4, start
    });
    REQUIRE(SupportedOperations(block));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array pairs{
        std::array<std::uint64_t, 2>{0x7ff0000000000001ULL, 0x3ff0000000000000ULL},
        std::array<std::uint64_t, 2>{0, 0},
        std::array<std::uint64_t, 2>{0x3ff0000000000000ULL, 0},
        std::array<std::uint64_t, 2>{0x7fefffffffffffffULL, 1},
        std::array<std::uint64_t, 2>{1, 0x7fefffffffffffffULL},
        std::array<std::uint64_t, 2>{0x3ff0000000000000ULL, 0x4008000000000000ULL},
    };
    for (std::size_t trial = 0; trial < pairs.size(); ++trial) {
        ProbeState state{};
        state.vector[1][0] = pairs[trial][0];
        state.vector[2][0] = pairs[trial][1];
        state.vector[3][0] = 0x3ff0000000000000ULL;
        state.ticks = block.CycleCount();
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetRegister(4, 0);
        baseline.SetPC(0);
        baseline.SetFpcr(0);
        baseline.SetFpsr(0);
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        REQUIRE(state.vector[0] == baseline.GetVector(0));
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM FP64 add/sub differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e622820, // fadd d0, d1, d2
        0x1e643803, // fsub d3, d0, d4
        0x1e6728c5, // fadd d5, d6, d7
        0x1e6a3928, // fsub d8, d9, d10
        0xb5ffff8b, // cbnz x11, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 5);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001},
        std::uint64_t{0x0010000000000000}, std::uint64_t{0x3ff0000000000000},
        std::uint64_t{0xbff0000000000000}, std::uint64_t{0x7fefffffffffffff},
        std::uint64_t{0x7ff0000000000000}, std::uint64_t{0xfff0000000000000},
        std::uint64_t{0x7ff8000000000001}, std::uint64_t{0xfff8000000000001},
        std::uint64_t{0x7ff0000000000001}, std::uint64_t{0xfff0000000000001},
        std::uint64_t{0x000fffffffffffff}, std::uint64_t{0x3ca0000000000000},
        std::uint64_t{0x7fe0000000000000}, std::uint64_t{0xbca0000000000000},
    };
    constexpr std::array modes{
        std::uint64_t{0}, std::uint64_t{1} << 24,
        std::uint64_t{1} << 25, std::uint64_t{1} << 22,
        std::uint64_t{2} << 22, std::uint64_t{3} << 22,
        (std::uint64_t{1} << 24) | (std::uint64_t{1} << 25),
        (std::uint64_t{1} << 24) | (std::uint64_t{2} << 22),
    };
    std::mt19937_64 random{0xfadd64};
    constexpr int matrix_size = static_cast<int>(patterns.size() * patterns.size());
    for (int trial = 0; trial < matrix_size * static_cast<int>(modes.size()) + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < matrix_size * static_cast<int>(modes.size())) {
            const auto pair = trial % matrix_size;
            state.vector[1][0] = patterns[pair / patterns.size()];
            state.vector[2][0] = patterns[pair % patterns.size()];
            state.vector[4][0] = patterns[(pair / 7) % patterns.size()];
            state.vector[6][0] = patterns[(pair / 3) % patterns.size()];
            state.vector[7][0] = patterns[(pair / 5) % patterns.size()];
            state.vector[9][0] = patterns[(pair / 2) % patterns.size()];
            state.vector[10][0] = patterns[(pair / 11) % patterns.size()];
        }
        state.reg[11] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[11] ? 1 + trial % 4 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = modes[(trial / matrix_size) % modes.size()];
        state.fpsr = trial % 4 == 0 ? 0 : trial % 4 == 1 ? 1 : trial % 4 == 2 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM FP64 fused multiply-add/sub differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1f420c20, // fmadd d0, d1, d2, d3
        0x1f469ca4, // fmsub d4, d5, d6, d7
        0x1f442408, // fmadd d8, d0, d4, d9
        0x1f4bb10a, // fmsub d10, d8, d11, d12
        0xb5ffff8d, // cbnz x13, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 5);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001},
        std::uint64_t{0x000fffffffffffff}, std::uint64_t{0x0010000000000000},
        std::uint64_t{0x3fe0000000000000}, std::uint64_t{0x3ff0000000000000},
        std::uint64_t{0x4000000000000000}, std::uint64_t{0xbff0000000000000},
        std::uint64_t{0x7fefffffffffffff}, std::uint64_t{0x7ff0000000000000},
        std::uint64_t{0xfff0000000000000}, std::uint64_t{0x7ff8000000000001},
        std::uint64_t{0xfff8000000000001}, std::uint64_t{0x7ff0000000000001},
        std::uint64_t{0xfff0000000000001}, std::uint64_t{0x3ca0000000000000},
    };
    constexpr std::array modes{
        std::uint64_t{0},
        std::uint64_t{1} << 22,
        std::uint64_t{2} << 22, std::uint64_t{3} << 22,
    };
    std::mt19937_64 random{0xf6aadd64};
    constexpr int matrix_size = static_cast<int>(patterns.size() * patterns.size() * patterns.size());
    for (int trial = 0; trial < matrix_size * static_cast<int>(modes.size()) + 512; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < matrix_size * static_cast<int>(modes.size())) {
            const auto triple = trial % matrix_size;
            state.vector[1][0] = patterns[triple / (patterns.size() * patterns.size())];
            state.vector[2][0] = patterns[(triple / patterns.size()) % patterns.size()];
            state.vector[3][0] = patterns[triple % patterns.size()];
            state.vector[5][0] = patterns[(triple / 7) % patterns.size()];
            state.vector[6][0] = patterns[(triple / 13) % patterns.size()];
            state.vector[7][0] = patterns[(triple / 19) % patterns.size()];
            state.vector[9][0] = patterns[(triple / 23) % patterns.size()];
            state.vector[11][0] = patterns[(triple / 29) % patterns.size()];
            state.vector[12][0] = patterns[(triple / 31) % patterns.size()];
        }
        state.reg[13] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[13] ? 1 + trial % 4 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = modes[(trial / matrix_size) % modes.size()];
        state.fpsr = trial % 4 == 0 ? 0 : trial % 4 == 1 ? 1 : trial % 4 == 2 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM FP64 fused overwritten-result exceptions", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1f420c20, // fmadd d0, d1, d2, d3
        0x1e604080, // fmov d0, d4
        0xb5ffffc5, // cbnz x5, start
    });
    REQUIRE(SupportedOperations(block));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array inputs{
        std::array<std::uint64_t, 3>{0x7ff0000000000001ULL, 1, 1},
        std::array<std::uint64_t, 3>{0, 0x7ff0000000000000ULL, 0},
        std::array<std::uint64_t, 3>{0x7fefffffffffffffULL, 0x4000000000000000ULL, 0},
        std::array<std::uint64_t, 3>{0x3ff0000000000000ULL, 0x3ca0000000000000ULL, 0x3ff0000000000000ULL},
    };
    for (std::size_t trial = 0; trial < inputs.size(); ++trial) {
        ProbeState state{};
        state.vector[1][0] = inputs[trial][0];
        state.vector[2][0] = inputs[trial][1];
        state.vector[3][0] = inputs[trial][2];
        state.vector[4][0] = 0x3ff0000000000000ULL;
        state.ticks = block.CycleCount();
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetRegister(5, 0);
        baseline.SetPC(0);
        baseline.SetFpcr(0);
        baseline.SetFpsr(0);
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        REQUIRE(state.vector[0] == baseline.GetVector(0));
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM FP64 fused FZ fallback matches the software FP model", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1f420c20, // fmadd d0, d1, d2, d3
        0x1f469ca4, // fmsub d4, d5, d6, d7
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(block.CycleCount() == 3);
    LLVMIntegerLoop probe{block};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001},
        std::uint64_t{0x000fffffffffffff}, std::uint64_t{0x0010000000000000},
        std::uint64_t{0x3ff0000000000000}, std::uint64_t{0xbff0000000000000},
        std::uint64_t{0x7ff0000000000000}, std::uint64_t{0x7ff8000000000001},
        std::uint64_t{0x7ff0000000000001}, std::uint64_t{0x7fefffffffffffff},
    };
    for (int trial = 0; trial < 2400; ++trial) {
        ProbeState state{};
        state.vector[1][0] = patterns[trial % patterns.size()];
        state.vector[2][0] = patterns[(trial / patterns.size()) % patterns.size()];
        state.vector[3][0] = patterns[(trial / 7) % patterns.size()];
        state.vector[5][0] = patterns[(trial / 11) % patterns.size()];
        state.vector[6][0] = patterns[(trial / 13) % patterns.size()];
        state.vector[7][0] = patterns[(trial / 17) % patterns.size()];
        state.ticks = block.CycleCount();
        state.fpcr = (1ULL << 24) | ((trial / 600) << 22) | (trial % 2 ? 1ULL << 25 : 0);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        FP::FPSR expected_fpsr{static_cast<std::uint32_t>(initial.fpsr)};
        const FP::FPCR fpcr{static_cast<std::uint32_t>(initial.fpcr)};
        const auto expected_add = FP::FPMulAdd<std::uint64_t>(initial.vector[3][0], initial.vector[1][0],
                                                               initial.vector[2][0], fpcr, expected_fpsr);
        const auto expected_sub = FP::FPMulSub<std::uint64_t>(initial.vector[7][0], initial.vector[5][0],
                                                               initial.vector[6][0], fpcr, expected_fpsr);
        probe.Run(&state);
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        REQUIRE(state.vector[0] == (std::array<std::uint64_t, 2>{expected_add, 0}));
        REQUIRE(state.vector[4] == (std::array<std::uint64_t, 2>{expected_sub, 0}));
        REQUIRE(state.fpsr == expected_fpsr.Value());
        REQUIRE(state.fpcr == initial.fpcr);
        REQUIRE(state.pc == 12);
        REQUIRE(state.ticks == 0);
    }
}

TEST_CASE("A64: LLVM FP64 square root linked differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e61c020, // fsqrt d0, d1
        0x1e61c002, // fsqrt d2, d0
        0x1e61c083, // fsqrt d3, d4
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPSqrt64;
    }));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x800fffffffffffffULL},
        std::uint64_t{0x0010000000000000ULL}, std::bit_cast<std::uint64_t>(0.5),
        std::bit_cast<std::uint64_t>(1.0), std::bit_cast<std::uint64_t>(2.0),
        std::bit_cast<std::uint64_t>(4.0), std::bit_cast<std::uint64_t>(-1.0),
        std::bit_cast<std::uint64_t>(-4.0), std::uint64_t{0x7fefffffffffffffULL},
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0xfff8000000000001ULL},
        std::uint64_t{0x7ff0000000000001ULL}, std::uint64_t{0xfff0000000000001ULL},
    };
    std::mt19937_64 random{0xf5a474};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    for (std::size_t trial = 0; trial < matrix_size * 16 + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < matrix_size * 16) {
            state.vector[1][0] = patterns[(trial % matrix_size) / patterns.size()];
            state.vector[4][0] = patterns[(trial % matrix_size) % patterns.size()];
        }
        state.reg[9] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[9] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr << " source=0x" << std::hex << initial.vector[1][0]);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM double-to-unsigned-word conversion and callback isolation differential", "[a64][llvm-probe]") {
    RecordingA64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e6143ff, // fneg d31, d31
        0x1e7903e0, // fcvtzu w0, d31
        0x1e710062, // fcvtmu w2, d3
        0xb9000020, // str w0, [x1]
        0xb5ffff89, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x800fffffffffffffULL},
        std::bit_cast<std::uint64_t>(0.5), std::bit_cast<std::uint64_t>(1.5),
        std::bit_cast<std::uint64_t>(4294967295.0),
        std::bit_cast<std::uint64_t>(4294967295.5),
        std::bit_cast<std::uint64_t>(4294967296.0),
        std::bit_cast<std::uint64_t>(-0.5), std::bit_cast<std::uint64_t>(-1.0),
        std::bit_cast<std::uint64_t>(-1.5),
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0x7ff0000000000001ULL},
        std::uint64_t{0xfff8000000000001ULL}, std::uint64_t{0xd9efdbdbadf4cd86ULL},
    };
    std::mt19937_64 random{0xf2f32d64};
    for (std::size_t trial = 0; trial < patterns.size() * patterns.size() + 1024; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        state.reg[1] = 0x4000 + 4 * (trial % 8);
        state.reg[9] = 0;
        state.vector[31][0] = trial < patterns.size() * patterns.size() ? patterns[trial % patterns.size()] : random();
        state.vector[3][0] = trial < patterns.size() * patterns.size() ? patterns[trial / patterns.size()] : random();
        state.ticks = block.CycleCount();
        state.fpcr = (((trial / 4) % 4) << 22) | ((trial % 2) << 24) | (((trial / 2) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        state.memory_context = &env;
        state.read_memory = ProbeMemoryRead;
        state.write_memory = ProbeMemoryWrite;
        env.contaminate_host_fp = trial % 2 == 0;
        const auto initial = state;
        env.modified_memory.clear();
        env.events.clear();
        probe.Run(&state);
        if (trial == 0) REQUIRE(state.fpsr == 0);
        const auto probe_events = env.events;
        const auto probe_memory = env.modified_memory;
        env.events.clear();
        env.modified_memory.clear();
        env.contaminate_host_fp = false;
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr << " source=0x" << std::hex << initial.vector[31][0]);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(env.events == probe_events);
        REQUIRE(env.modified_memory == probe_memory);
    }
}

TEST_CASE("A64: LLVM FP64 square root linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e61c020, // fsqrt d0, d1
        0xd1000442, // sub x2, x2, #1
        0xb5ffffc2, // cbnz x2, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP64 sqrt LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    constexpr auto input = std::bit_cast<std::uint64_t>(2.0);
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[1][0] = input;
        state.reg[2] = iterations;
        state.ticks = iterations * 3;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(1, {input, 0});
        jit.SetRegister(2, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 3;
        jit.Run();
        return jit.GetVector(0);
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.reg[2] == 0);
    REQUIRE(probe_result.fpsr == 0x10);
    REQUIRE(probe_result.pc == 12);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == probe_result.vector[0]);
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(2) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled FP64 sqrt trace") {
        return run_probe().vector[0][0];
    };
    BENCHMARK("Dynarmic fresh FP64 sqrt JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh)[0];
    };
    BENCHMARK("Dynarmic warmed FP64 sqrt linked x64") {
        return run_baseline(warmed)[0];
    };
}

TEST_CASE("A64: LLVM double-to-signed-long conversion differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x9e780020, // fcvtzs x0, d1
        0x9e780062, // fcvtzs x2, d3
        0xb5ffffc9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 3);
    REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPDoubleToFixedS64;
    }));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x800fffffffffffffULL},
        std::bit_cast<std::uint64_t>(0.5), std::bit_cast<std::uint64_t>(1.5),
        std::bit_cast<std::uint64_t>(-0.5), std::bit_cast<std::uint64_t>(-1.5),
        std::bit_cast<std::uint64_t>(9223372036854774784.0),
        std::bit_cast<std::uint64_t>(9223372036854775808.0),
        std::bit_cast<std::uint64_t>(-9223372036854775808.0),
        std::bit_cast<std::uint64_t>(-9223372036854777856.0),
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0x7ff0000000000001ULL},
        std::uint64_t{0xfff8000000000001ULL}, std::uint64_t{0xfff0000000000001ULL},
    };
    std::mt19937_64 random{0xf2f364};
    for (std::size_t trial = 0; trial < patterns.size() * patterns.size() + 1024; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        state.vector[1][0] = trial < patterns.size() * patterns.size() ? patterns[trial % patterns.size()] : random();
        state.vector[3][0] = trial < patterns.size() * patterns.size() ? patterns[trial / patterns.size()] : random();
        state.reg[9] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[9] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = (((trial / 4) % 4) << 22) | ((trial % 2) << 24) | (((trial / 2) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr << " source=0x" << std::hex << initial.vector[1][0]);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM double-to-signed-word conversion differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e780020, // fcvtzs w0, d1
        0x1e780062, // fcvtzs w2, d3
        0xb5ffffc9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 3);
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPDoubleToFixedS32;
    }) == 2);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x800fffffffffffffULL},
        std::bit_cast<std::uint64_t>(0.5), std::bit_cast<std::uint64_t>(1.5),
        std::bit_cast<std::uint64_t>(-0.5), std::bit_cast<std::uint64_t>(-1.5),
        std::bit_cast<std::uint64_t>(2147483647.0),
        std::bit_cast<std::uint64_t>(2147483648.0),
        std::bit_cast<std::uint64_t>(-2147483648.0),
        std::bit_cast<std::uint64_t>(-2147483649.0),
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0x7ff0000000000001ULL},
        std::uint64_t{0xfff8000000000001ULL}, std::uint64_t{0xfff0000000000001ULL},
    };
    std::mt19937_64 random{0xf2f332};
    for (std::size_t trial = 0; trial < patterns.size() * patterns.size() + 1024; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        state.vector[1][0] = trial < patterns.size() * patterns.size() ? patterns[trial % patterns.size()] : random();
        state.vector[3][0] = trial < patterns.size() * patterns.size() ? patterns[trial / patterns.size()] : random();
        state.reg[9] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[9] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = (((trial / 4) % 4) << 22) | ((trial % 2) << 24) | (((trial / 2) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr << " source=0x" << std::hex << initial.vector[1][0]);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM FP32 and FP64 round-toward-minus-infinity differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e254020, // frintm s0, s1
        0x1e654062, // frintm d2, d3
        0xb5ffffc9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 3);
    for (const auto opcode : {IR::Opcode::FPRoundInt32, IR::Opcode::FPRoundInt64}) {
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [&](const auto& inst) {
            return inst.GetOpcode() == opcode && inst.GetArg(1).IsImmediate() &&
                   inst.GetArg(1).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::TowardsMinusInfinity) &&
                   inst.GetArg(2).IsImmediate() && inst.GetArg(2).GetImmediateAsU64() == 0;
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array single{
        std::uint32_t{0}, std::uint32_t{0x80000000}, std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x807fffff}, std::uint32_t{0x00800000},
        std::bit_cast<std::uint32_t>(0.5f), std::bit_cast<std::uint32_t>(1.5f),
        std::bit_cast<std::uint32_t>(-0.5f), std::bit_cast<std::uint32_t>(-1.5f),
        std::uint32_t{0x7f7fffff}, std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0xffc00001},
        std::uint32_t{0x7f800001}, std::uint32_t{0xff800001},
    };
    constexpr std::array double_bits{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x800fffffffffffffULL},
        std::uint64_t{0x0010000000000000ULL}, std::bit_cast<std::uint64_t>(0.5),
        std::bit_cast<std::uint64_t>(1.5), std::bit_cast<std::uint64_t>(-0.5),
        std::bit_cast<std::uint64_t>(-1.5), std::uint64_t{0x7fefffffffffffffULL},
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0xfff8000000000001ULL},
        std::uint64_t{0x7ff0000000000001ULL}, std::uint64_t{0xfff0000000000001ULL},
    };
    std::mt19937_64 random{0xf00323};
    constexpr auto matrix_size = single.size() * double_bits.size();
    for (std::size_t trial = 0; trial < matrix_size * 16 + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        if (trial < matrix_size * 16) {
            const auto pair = trial % matrix_size;
            state.vector[1][0] = (state.vector[1][0] & 0xffffffff00000000ULL) | single[pair / double_bits.size()];
            state.vector[3][0] = double_bits[pair % double_bits.size()];
        }
        state.reg[9] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[9] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM FP32 and FP64 floor linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e254020, // frintm s0, s1
        0x1e654062, // frintm d2, d3
        0xd1000484, // sub x4, x4, #1
        0xb5ffffa4, // cbnz x4, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP floor LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    const auto single = std::bit_cast<std::uint32_t>(-1.5f);
    const auto double_bits = std::bit_cast<std::uint64_t>(1.5);
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[1][0] = single;
        state.vector[3][0] = double_bits;
        state.reg[4] = iterations;
        state.ticks = iterations * 4;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(1, {single, 0});
        jit.SetVector(3, {double_bits, 0});
        jit.SetRegister(4, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 4;
        jit.Run();
        return std::array{jit.GetVector(0), jit.GetVector(2)};
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.vector[0] == (std::array<std::uint64_t, 2>{std::bit_cast<std::uint32_t>(-2.0f), 0}));
    REQUIRE(probe_result.vector[2] == (std::array<std::uint64_t, 2>{std::bit_cast<std::uint64_t>(1.0), 0}));
    REQUIRE(probe_result.reg[4] == 0);
    REQUIRE(probe_result.fpsr == 0);
    REQUIRE(probe_result.pc == 16);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == (std::array{probe_result.vector[0], probe_result.vector[2]}));
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(4) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled FP32/64 floor trace") {
        return run_probe().vector[0][0];
    };
    BENCHMARK("Dynarmic fresh FP32/64 floor JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh)[0][0];
    };
    BENCHMARK("Dynarmic warmed FP32/64 floor linked x64") {
        return run_baseline(warmed)[0][0];
    };
}

TEST_CASE("A64: LLVM tie-away round and signed-long conversion differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e664020, // frinta d0, d1
        0x9e640062, // fcvtas x2, d3
        0xb5ffffc9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    for (const auto opcode : {IR::Opcode::FPRoundInt64, IR::Opcode::FPDoubleToFixedS64}) {
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [&](const auto& inst) {
            return inst.GetOpcode() == opcode && inst.GetArg(1).IsImmediate() &&
                   (opcode == IR::Opcode::FPRoundInt64 ? inst.GetArg(1).GetImmediateAsU64() ==
                        static_cast<std::uint64_t>(FP::RoundingMode::ToNearest_TieAwayFromZero) :
                        inst.GetArg(1).GetImmediateAsU64() == 0) &&
                   inst.GetArg(2).IsImmediate() && inst.GetArg(2).GetImmediateAsU64() ==
                        (opcode == IR::Opcode::FPRoundInt64 ? 0 :
                            static_cast<std::uint64_t>(FP::RoundingMode::ToNearest_TieAwayFromZero));
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x800fffffffffffffULL},
        std::bit_cast<std::uint64_t>(0.5), std::bit_cast<std::uint64_t>(1.5),
        std::bit_cast<std::uint64_t>(-0.5), std::bit_cast<std::uint64_t>(-1.5),
        std::bit_cast<std::uint64_t>(9223372036854774784.0),
        std::bit_cast<std::uint64_t>(9223372036854775808.0),
        std::bit_cast<std::uint64_t>(-9223372036854775808.0),
        std::bit_cast<std::uint64_t>(-9223372036854777856.0),
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0xfff8000000000001ULL},
        std::uint64_t{0x7ff0000000000001ULL}, std::uint64_t{0xfff0000000000001ULL},
    };
    std::mt19937_64 random{0xf00324};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    for (std::size_t trial = 0; trial < matrix_size * 16 + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        if (trial < matrix_size * 16) {
            const auto pair = trial % matrix_size;
            state.vector[1][0] = patterns[pair / patterns.size()];
            state.vector[3][0] = patterns[pair % patterns.size()];
        }
        state.reg[9] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[9] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM tie-away mixed linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e664020, // frinta d0, d1
        0x9e640062, // fcvtas x2, d3
        0xd1000484, // sub x4, x4, #1
        0xb5ffffa4, // cbnz x4, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP tie-away LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 200'000;
    const auto lhs = std::bit_cast<std::uint64_t>(-1.5);
    const auto rhs = std::bit_cast<std::uint64_t>(1.5);
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[1][0] = lhs;
        state.vector[3][0] = rhs;
        state.reg[4] = iterations;
        state.ticks = iterations * 4;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(1, {lhs, 0});
        jit.SetVector(3, {rhs, 0});
        jit.SetRegister(4, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 4;
        jit.Run();
        return std::pair{jit.GetVector(0), jit.GetRegister(2)};
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.vector[0] == (std::array<std::uint64_t, 2>{std::bit_cast<std::uint64_t>(-2.0), 0}));
    REQUIRE(probe_result.reg[2] == 2);
    REQUIRE(probe_result.reg[4] == 0);
    REQUIRE(probe_result.fpsr == 0x10);
    REQUIRE(probe_result.pc == 16);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == (std::pair{probe_result.vector[0], probe_result.reg[2]}));
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(4) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled tie-away callback trace") {
        return run_probe().reg[2];
    };
    BENCHMARK("Dynarmic fresh tie-away JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh).second;
    };
    BENCHMARK("Dynarmic warmed tie-away linked x64") {
        return run_baseline(warmed).second;
    };
}

TEST_CASE("A64: LLVM double-to-unsigned-word linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e790020, // fcvtzu w0, d1
        0xd1000442, // sub x2, x2, #1
        0xb5ffffc2, // cbnz x2, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP64 to U32 LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    constexpr auto input = std::bit_cast<std::uint64_t>(12345.5);
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[1][0] = input;
        state.reg[2] = iterations;
        state.ticks = iterations * 3;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(1, {input, 0});
        jit.SetRegister(2, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 3;
        jit.Run();
        return jit.GetRegister(0);
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.reg[0] == 12345);
    REQUIRE(probe_result.reg[2] == 0);
    REQUIRE(probe_result.fpsr == 0x10);
    REQUIRE(probe_result.pc == 12);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == probe_result.reg[0]);
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(2) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled FP64 to U32 trace") {
        return run_probe().reg[0];
    };
    BENCHMARK("Dynarmic fresh FP64 to U32 JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh);
    };
    BENCHMARK("Dynarmic warmed FP64 to U32 linked x64") {
        return run_baseline(warmed);
    };
}

TEST_CASE("A64: LLVM double-to-signed-long linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x9e780020, // fcvtzs x0, d1
        0xd1000442, // sub x2, x2, #1
        0xb5ffffc2, // cbnz x2, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP64 to S64 LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    constexpr auto input = std::bit_cast<std::uint64_t>(-12345.5);
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[1][0] = input;
        state.reg[2] = iterations;
        state.ticks = iterations * 3;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(1, {input, 0});
        jit.SetRegister(2, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 3;
        jit.Run();
        return jit.GetRegister(0);
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.reg[0] == static_cast<std::uint64_t>(-12345LL));
    REQUIRE(probe_result.reg[2] == 0);
    REQUIRE(probe_result.fpsr == 0x10);
    REQUIRE(probe_result.pc == 12);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == probe_result.reg[0]);
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(2) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled FP64 to S64 trace") {
        return run_probe().reg[0];
    };
    BENCHMARK("Dynarmic fresh FP64 to S64 JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh);
    };
    BENCHMARK("Dynarmic warmed FP64 to S64 linked x64") {
        return run_baseline(warmed);
    };
}

TEST_CASE("A64: LLVM FP32 division and unsigned fixed-to-single differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e221820, // fdiv s0, s1, s2
        0x1e241803, // fdiv s3, s0, s4
        0x1e2300c5, // ucvtf s5, w6
        0x1e230107, // ucvtf s7, w8
        0xb5ffff89, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 5);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x00800000},
        std::bit_cast<std::uint32_t>(0.5f), std::bit_cast<std::uint32_t>(1.0f),
        std::bit_cast<std::uint32_t>(1.5f), std::bit_cast<std::uint32_t>(-1.0f),
        std::uint32_t{0x7f7fffff}, std::uint32_t{0xff7fffff},
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0x7f800001},
        std::uint32_t{0xffc00001},
    };
    constexpr std::array integers{
        std::uint32_t{0}, std::uint32_t{1}, std::uint32_t{0x00ffffff},
        std::uint32_t{0x01000001}, std::uint32_t{0x7fffffff},
        std::uint32_t{0x80000001}, std::uint32_t{0xffffffff},
    };
    std::mt19937_64 random{0xf32d1f32};
    for (std::size_t trial = 0; trial < patterns.size() * patterns.size() + 1024; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        state.vector[1][0] = trial < patterns.size() * patterns.size() ? patterns[trial % patterns.size()] : random();
        state.vector[2][0] = trial < patterns.size() * patterns.size() ? patterns[trial / patterns.size()] : random();
        state.vector[4][0] = patterns[(trial / 7) % patterns.size()];
        state.reg[6] = integers[trial % integers.size()];
        state.reg[8] = trial % 2 ? random() : integers[(trial / 3) % integers.size()];
        state.reg[9] = 0;
        state.ticks = block.CycleCount();
        state.fpcr = ((trial % 2) << 24) | (((trial / 2) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr << " lhs=0x" << std::hex << initial.vector[1][0]
                      << " rhs=0x" << initial.vector[2][0]);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM FP32 division rounding differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e221820, // fdiv s0, s1, s2
        0x1e241803, // fdiv s3, s0, s4
        0xb5ffffc9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x00800000},
        std::bit_cast<std::uint32_t>(0.5f), std::bit_cast<std::uint32_t>(1.0f),
        std::bit_cast<std::uint32_t>(1.5f), std::bit_cast<std::uint32_t>(-1.0f),
        std::uint32_t{0x7f7fffff}, std::uint32_t{0xff7fffff},
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0x7f800001},
    };
    std::mt19937_64 random{0xf32d1d1f};
    for (std::size_t trial = 0; trial < patterns.size() * patterns.size() + 1024; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        state.vector[1][0] = trial < patterns.size() * patterns.size() ? patterns[trial % patterns.size()] : random();
        state.vector[2][0] = trial < patterns.size() * patterns.size() ? patterns[trial / patterns.size()] : random();
        state.vector[4][0] = patterns[(trial / 7) % patterns.size()];
        state.reg[9] = 0;
        state.ticks = block.CycleCount();
        state.fpcr = (((trial / 4) % 4) << 22) | ((trial % 2) << 24) | (((trial / 2) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM double-to-single narrowing differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e6140a5, // fneg d5, d5
        0x1e6240a0, // fcvt s0, d5
        0x1e624062, // fcvt s2, d3
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x0010000000000000ULL},
        std::uint64_t{0x36a0000000000000ULL}, // 2^-149, smallest single subnormal
        std::bit_cast<std::uint64_t>(0.1),
        std::bit_cast<std::uint64_t>(1.0 + 0x1p-24), // halfway between single 1 and its successor
        std::bit_cast<std::uint64_t>(1.0),
        std::bit_cast<std::uint64_t>(static_cast<double>(std::numeric_limits<float>::max())),
        std::bit_cast<std::uint64_t>(0x1p128),
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0x7ff0000000000001ULL},
        std::uint64_t{0xfff8000000000001ULL},
    };
    std::mt19937_64 random{0xd64f32a5};
    for (std::size_t trial = 0; trial < patterns.size() * patterns.size() + 1024; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        state.vector[5][0] = trial < patterns.size() * patterns.size() ? patterns[trial % patterns.size()] : random();
        state.vector[3][0] = trial < patterns.size() * patterns.size() ? patterns[trial / patterns.size()] : random();
        state.reg[9] = 0;
        state.ticks = block.CycleCount();
        state.fpcr = ((trial % 2) << 24) | (((trial / 2) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr << " source=0x" << std::hex << initial.vector[5][0]);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM double-to-single linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e624020, // fcvt s0, d1
        0xd1000442, // sub x2, x2, #1
        0xb5ffffc2, // cbnz x2, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP64 to FP32 LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    constexpr auto input = std::bit_cast<std::uint64_t>(0.1);
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[1][0] = input;
        state.reg[2] = iterations;
        state.ticks = iterations * 3;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(1, {input, 0});
        jit.SetRegister(2, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 3;
        jit.Run();
        return jit.GetVector(0)[0];
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.vector[0][0] == std::bit_cast<std::uint32_t>(0.1f));
    REQUIRE(probe_result.reg[2] == 0);
    REQUIRE(probe_result.fpsr == 0x10);
    REQUIRE(probe_result.pc == 12);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == probe_result.vector[0][0]);
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(2) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled FP64-to-FP32 trace") {
        return run_probe().vector[0][0];
    };
    BENCHMARK("Dynarmic fresh FP64-to-FP32 JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh);
    };
    BENCHMARK("Dynarmic warmed FP64-to-FP32 linked x64") {
        return run_baseline(warmed);
    };
}

TEST_CASE("A64: LLVM FP32 divide and convert linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e221820, // fdiv s0, s1, s2
        0x1e230083, // ucvtf s3, w4
        0xd10004a5, // sub x5, x5, #1
        0xb5ffffa5, // cbnz x5, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP32 LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[1][0] = std::bit_cast<std::uint32_t>(1.5f);
        state.vector[2][0] = std::bit_cast<std::uint32_t>(0.5f);
        state.reg[4] = 0xffffffffULL;
        state.reg[5] = iterations;
        state.ticks = iterations * 4;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(1, {std::bit_cast<std::uint32_t>(1.5f), 0});
        jit.SetVector(2, {std::bit_cast<std::uint32_t>(0.5f), 0});
        jit.SetRegister(4, 0xffffffffULL);
        jit.SetRegister(5, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 4;
        jit.Run();
        return jit.GetVector(0)[0];
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.vector[0][0] == std::bit_cast<std::uint32_t>(3.0f));
    REQUIRE(probe_result.vector[3][0] == std::bit_cast<std::uint32_t>(4294967296.0f));
    REQUIRE(probe_result.reg[5] == 0);
    REQUIRE(probe_result.fpsr == 0x10);
    REQUIRE(probe_result.pc == 16);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == probe_result.vector[0][0]);
    REQUIRE(warmed.GetVector(3) == probe_result.vector[3]);
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(5) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled FP32 divide/convert trace") {
        return run_probe().vector[0][0];
    };
    BENCHMARK("Dynarmic fresh FP32 JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh);
    };
    BENCHMARK("Dynarmic warmed FP32 linked x64") {
        return run_baseline(warmed);
    };
}

TEST_CASE("A64: LLVM signed and unsigned fixed-to-double conversion differential", "[a64][llvm-probe]") {
    for (bool signed_conversion : {false, true}) {
        A64TestEnv env;
        A64::UserConfig config{};
        const std::vector<std::uint32_t> unsigned_code{
            0x1e438020,  // ucvtf d0, w1, #32
            0x1e43c022,  // ucvtf d2, w1, #16
            0x1e630024,  // ucvtf d4, w1
            0x1e43fc26,  // ucvtf d6, w1, #1
            0x11000421,  // add w1, w1, #1
            0xb5ffff69,  // cbnz x9, start
        };
        const std::vector<std::uint32_t> signed_code{
            0x1e428020,  // scvtf d0, w1, #32
            0x1e42c022,  // scvtf d2, w1, #16
            0x1e620024,  // scvtf d4, w1
            0x1e42fc26,  // scvtf d6, w1, #1
            0x11000421,  // add w1, w1, #1
            0xb5ffff69,  // cbnz x9, start
        };
        auto block = MakeLoop(env, config, signed_conversion ? signed_code : unsigned_code);
        for (const auto& inst : block.instructions) {
            INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
            REQUIRE(SupportedOperation(inst));
        }
        REQUIRE(SupportedTerminal(block));
        REQUIRE(block.CycleCount() == 6);
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        constexpr std::array inputs{
            std::uint32_t{0},
            std::uint32_t{1},
            std::uint32_t{0x7fff},
            std::uint32_t{0x7fffffff},
            std::uint32_t{0x80000000},
            std::uint32_t{0x80000001},
            std::uint32_t{0xfffffffe},
            std::uint32_t{0xffffffff},
        };
        constexpr std::array modes{
            std::uint64_t{0},
            std::uint64_t{1} << 22,
            std::uint64_t{2} << 22,
            std::uint64_t{3} << 22,
            std::uint64_t{1} << 24,
            std::uint64_t{1} << 25,
        };
        std::mt19937_64 random{0xf132d64};
        for (int trial = 0; trial < 400; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg)
                reg = random();
            for (auto& vec : state.vector)
                for (auto& lane : vec)
                    lane = random();
            state.reg[1] = trial < static_cast<int>(inputs.size() * modes.size()) ? inputs[trial % inputs.size()] : random();
            state.reg[9] = trial % 2;
            state.ticks = block.CycleCount() * (state.reg[9] ? 1 + trial % 3 : 1);
            state.nzcv = random() & 0xf0000000;
            state.fpcr = modes[(trial / inputs.size()) % modes.size()];
            state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10
                                                             : 0x08000000;
            const auto initial = state;
            probe.Run(&state);
            for (std::size_t reg = 0; reg < initial.reg.size(); ++reg)
                baseline.SetRegister(reg, initial.reg[reg]);
            for (std::size_t vec = 0; vec < initial.vector.size(); ++vec)
                baseline.SetVector(vec, initial.vector[vec]);
            baseline.SetPC(0);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
            baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("trial=" << trial << " signed=" << signed_conversion << " fpcr=" << initial.fpcr);
            for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                INFO("register=" << reg);
                REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
            }
            for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
                INFO("vector=" << vec);
                REQUIRE(state.vector[vec] == baseline.GetVector(vec));
            }
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
            REQUIRE(state.fpcr == baseline.GetFpcr());
            REQUIRE(state.fpsr == baseline.GetFpsr());
        }
    }
}

TEST_CASE("A64: LLVM single-to-double conversion differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e22c020, // fcvt d0, s1
        0x1e22c062, // fcvt d2, s3
        0x1e622804, // fadd d4, d0, d2
        0xb5ffffa9, // cbnz x9, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x00800000},
        std::uint32_t{0x3f800000}, std::uint32_t{0xbf800000},
        std::uint32_t{0x7f7fffff}, std::uint32_t{0xff7fffff},
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0xffc00001},
        std::uint32_t{0x7f800001}, std::uint32_t{0xff800001},
        std::uint32_t{0x3f000001}, std::uint32_t{0x7f000001},
    };
    constexpr std::array modes{
        std::uint64_t{0}, std::uint64_t{1} << 22,
        std::uint64_t{2} << 22, std::uint64_t{3} << 22,
        std::uint64_t{1} << 25,
    };
    std::mt19937_64 random{0xf32d64};
    constexpr int matrix_size = static_cast<int>(patterns.size() * patterns.size());
    for (int trial = 0; trial < matrix_size * static_cast<int>(modes.size()) + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < matrix_size * static_cast<int>(modes.size())) {
            const auto pair = trial % matrix_size;
            state.vector[1][0] = (state.vector[1][0] & 0xffffffff00000000ULL) | patterns[pair / patterns.size()];
            state.vector[3][0] = (state.vector[3][0] & 0xffffffff00000000ULL) | patterns[pair % patterns.size()];
        }
        state.reg[9] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[9] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = modes[(trial / matrix_size) % modes.size()];
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM single-to-double FZ fallback matches software model", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e22c020, // fcvt d0, s1
        0x1e22c062, // fcvt d2, s3
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    LLVMIntegerLoop probe{block};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x00800000},
        std::uint32_t{0x3f800000}, std::uint32_t{0x7f800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0x7f800001},
    };
    for (int trial = 0; trial < 1600; ++trial) {
        ProbeState state{};
        state.vector[1][0] = patterns[trial % patterns.size()];
        state.vector[3][0] = patterns[(trial / patterns.size()) % patterns.size()];
        state.ticks = block.CycleCount();
        state.fpcr = (1ULL << 24) | ((trial / 400) << 22) | (trial % 2 ? 1ULL << 25 : 0);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        FP::FPSR expected_fpsr{static_cast<std::uint32_t>(initial.fpsr)};
        const FP::FPCR fpcr{static_cast<std::uint32_t>(initial.fpcr)};
        const auto expected0 = FP::FPConvert<std::uint64_t, std::uint32_t>(
            static_cast<std::uint32_t>(initial.vector[1][0]), fpcr, fpcr.RMode(), expected_fpsr);
        const auto expected2 = FP::FPConvert<std::uint64_t, std::uint32_t>(
            static_cast<std::uint32_t>(initial.vector[3][0]), fpcr, fpcr.RMode(), expected_fpsr);
        probe.Run(&state);
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        REQUIRE(state.vector[0] == (std::array<std::uint64_t, 2>{expected0, 0}));
        REQUIRE(state.vector[2] == (std::array<std::uint64_t, 2>{expected2, 0}));
        REQUIRE(state.fpsr == expected_fpsr.Value());
        REQUIRE(state.pc == 12);
        REQUIRE(state.ticks == 0);
    }
}

TEST_CASE("A64: LLVM single-to-double overwritten-result exceptions", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e22c020, // fcvt d0, s1
        0x1e604080, // fmov d0, d4
        0xb5ffffc5, // cbnz x5, start
    });
    REQUIRE(SupportedOperations(block));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0x7f800001}, // signaling NaN raises IOC
        std::uint32_t{0xff800001},
        std::uint32_t{0x7fc00001}, // quiet NaN does not raise IOC
        std::uint32_t{1},          // finite subnormal widens exactly
    };
    for (std::size_t trial = 0; trial < patterns.size() * 2; ++trial) {
        ProbeState state{};
        state.vector[1][0] = patterns[trial / 2];
        state.vector[4][0] = 0x3ff0000000000000ULL;
        state.fpcr = trial % 2 ? 1ULL << 25 : 0;
        state.ticks = block.CycleCount();
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetRegister(5, 0);
        baseline.SetPC(0);
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(0);
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        REQUIRE(state.vector[0] == baseline.GetVector(0));
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM FP sign differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e60c020, // fabs d0, d1
        0x1e614002, // fneg d2, d0
        0x1e20c083, // fabs s3, s4
        0x1e214065, // fneg s5, s3
        0x1e614128, // fneg d8, d9
        0x1e21416a, // fneg s10, s11
        0xb5ffff46, // cbnz x6, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 7);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001},
        std::uint64_t{0x7ff0000000000000}, std::uint64_t{0xfff0000000000000},
        std::uint64_t{0x7ff8000000000001}, std::uint64_t{0xfff0000000000001},
        std::uint64_t{0xffffffffffffffff},
    };
    constexpr std::array single_patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0xff800001},
        std::uint32_t{0xffffffff},
    };
    std::mt19937_64 random{0xf51a64};
    for (int trial = 0; trial < 240; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 81) {
            state.vector[1][0] = patterns[trial / 9];
            state.vector[4][0] = (state.vector[4][0] & 0xffffffff00000000ULL) | single_patterns[trial % 9];
            state.vector[9][0] = patterns[trial % 9];
            state.vector[11][0] = (state.vector[11][0] & 0xffffffff00000000ULL) | single_patterns[trial / 9];
        }
        state.reg[6] = trial % 2;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        state.fpsr = trial % 3 == 0 ? 1 : trial % 3 == 1 ? 0x10 : 0x08000000;
        state.fpcr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 1ULL << 24 : 1ULL << 25;
        const auto initial = state;
        probe.entry(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.fpcr == baseline.GetFpcr());
    }
}

TEST_CASE("A64: LLVM FP compare differential", "[a64][llvm-probe]") {
    struct Program {
        const char* name;
        std::uint32_t instruction;
    };
    constexpr std::array programs{
        Program{"fcmp d0, d1", 0x1e612000},
        Program{"fcmpe d0, d1", 0x1e612010},
        Program{"fcmp s2, s3", 0x1e232040},
        Program{"fcmpe s2, s3", 0x1e232050},
        Program{"fcmp d4, zero", 0x1e602088},
    };
    struct Pattern {
        std::uint64_t double_bits;
        std::uint32_t single_bits;
    };
    constexpr std::array patterns{
        Pattern{0, 0}, Pattern{0x8000000000000000ULL, 0x80000000},
        Pattern{1, 1}, Pattern{0x8000000000000001ULL, 0x80000001},
        Pattern{0x000fffffffffffffULL, 0x007fffff},
        Pattern{0x0010000000000000ULL, 0x00800000},
        Pattern{0x3ff0000000000000ULL, 0x3f800000},
        Pattern{0xbff0000000000000ULL, 0xbf800000},
        Pattern{0x7ff0000000000000ULL, 0x7f800000},
        Pattern{0xfff0000000000000ULL, 0xff800000},
        Pattern{0x7ff8000000000001ULL, 0x7fc00001},
        Pattern{0xfff8000000000001ULL, 0xffc00001},
        Pattern{0x7ff0000000000001ULL, 0x7f800001},
        Pattern{0xfff0000000000001ULL, 0xff800001},
    };
    constexpr std::array fpcr_modes{std::uint64_t{0}, std::uint64_t{1} << 24,
                                    std::uint64_t{1} << 25, std::uint64_t{2} << 22};
    std::mt19937_64 random{0xf0c0a64};
    for (const auto& program : programs) {
        for (std::uint32_t cond = 0; cond < 16; ++cond) {
            A64TestEnv env;
            A64::UserConfig config{};
            auto block = MakeLoop(env, config, {program.instruction, 0x54000040 | cond});
            INFO(program.name << " condition=" << cond);
            REQUIRE(SupportedOperations(block));
            REQUIRE(SupportedTerminal(block));
            REQUIRE(block.CycleCount() == 2);
            LLVMIntegerLoop probe{block};
            A64::Jit baseline{config};
            for (int trial = 0; trial < 224; ++trial) {
                ProbeState state{};
                for (auto& reg : state.reg) reg = random();
                for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
                if (trial < 196) {
                    const auto& lhs = patterns[trial / 14];
                    const auto& rhs = patterns[trial % 14];
                    state.vector[0][0] = lhs.double_bits;
                    state.vector[1][0] = rhs.double_bits;
                    state.vector[2][0] = lhs.single_bits;
                    state.vector[3][0] = rhs.single_bits;
                    state.vector[4][0] = lhs.double_bits;
                }
                state.nzcv = random() & 0xf0000000;
                state.fpcr = fpcr_modes[trial % fpcr_modes.size()];
                state.fpsr = trial % 3 == 0 ? 0x08000000 : trial % 3 == 1 ? 1 : 0x10;
                state.ticks = block.CycleCount();
                const auto initial = state;
                probe.entry(&state);
                for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
                for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
                baseline.SetPC(0);
                baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
                baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
                baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
                env.ticks_left = initial.ticks;
                baseline.Run();
                INFO("trial=" << trial << " fpcr=" << initial.fpcr);
                for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                    INFO("register=" << reg);
                    REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
                }
                for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
                    INFO("vector=" << vec);
                    REQUIRE(state.vector[vec] == baseline.GetVector(vec));
                }
                REQUIRE(state.pc == baseline.GetPC());
                REQUIRE(state.ticks == env.ticks_left);
                REQUIRE(state.nzcv == baseline.GetPstate());
                REQUIRE(state.fpsr == baseline.GetFpsr());
                REQUIRE(state.fpcr == baseline.GetFpcr());
            }
        }
    }
}

TEST_CASE("A64: LLVM logical shift differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1ac22420, // lsrv w0, w1, w2
        0x53037ce6, // lsr w6, w7, #3
        0x9aca2128, // lslv x8, x9, x10
        0xd379e083, // lsl x3, x4, #7
        0xb5ffff8b, // cbnz x11, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 5);
    std::set<IR::Opcode> operations;
    for (const auto& inst : block.instructions) operations.insert(inst.GetOpcode());
    REQUIRE(operations.contains(IR::Opcode::LogicalShiftRightMasked32));
    REQUIRE(operations.contains(IR::Opcode::BitRotateRight32));
    REQUIRE(operations.contains(IR::Opcode::LogicalShiftLeftMasked64));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{31}, std::uint64_t{32},
        std::uint64_t{63}, std::uint64_t{64}, std::uint64_t{255},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xa4b117};
    for (int trial = 0; trial < 240; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        state.reg[2] = trial < 64 ? boundaries[trial % boundaries.size()] : random();
        state.reg[10] = trial < 64 ? boundaries[(trial / 8) % boundaries.size()] : random();
        state.reg[11] = trial % 2;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        const auto initial = state;
        probe.entry(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
            baseline.SetRegister(reg, initial.reg[reg]);
        }
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
    }
}

TEST_CASE("A64: LLVM masked arithmetic shift differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1ac22820, // asrv w0, w1, w2
        0x9ac52883, // asrv x3, x4, x5
        0x9ac22868, // asrv x8, x3, x2
        0x1ac52809, // asrv w9, w0, w5
        0xb5ffff86, // cbnz x6, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 5);
    std::set<IR::Opcode> operations;
    for (const auto& inst : block.instructions) operations.insert(inst.GetOpcode());
    REQUIRE(operations.contains(IR::Opcode::ArithmeticShiftRightMasked32));
    REQUIRE(operations.contains(IR::Opcode::ArithmeticShiftRightMasked64));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{31}, std::uint64_t{32},
        std::uint64_t{63}, std::uint64_t{64}, std::uint64_t{255},
        std::numeric_limits<std::uint64_t>::max(),
    };
    constexpr std::array signed_inputs{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x7fffffff},
        std::uint64_t{0x80000000}, std::uint64_t{0xffffffff},
        std::uint64_t{0x7fffffffffffffff}, std::uint64_t{0x8000000000000000},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xa4b119};
    for (int trial = 0; trial < 400; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 128) {
            state.reg[1] = signed_inputs[trial % signed_inputs.size()];
            state.reg[4] = signed_inputs[(trial / 8) % signed_inputs.size()];
            state.reg[2] = boundaries[trial % boundaries.size()];
            state.reg[5] = boundaries[(trial / 8) % boundaries.size()];
        }
        state.reg[6] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[6] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = trial % 2 ? 0 : 1ULL << 24;
        state.fpsr = trial % 3 == 0 ? 1 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM integer near-miss mixed block differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x9ac22420, // lsr x0, x1, x2
        0x1ac52083, // lsl w3, w4, w5
        0x138b0549, // extr w9, w10, w11, #1
        0x138e7dac, // extr w12, w13, w14, #31
        0x93407e0f, // sxtw x15, w16
        0x2a3203f1, // mvn w17, w18
        0x1ad50a93, // udiv w19, w20, w21
        0xb5ffff36, // cbnz x22, start
    });
    REQUIRE(std::holds_alternative<IR::Term::CheckBit>(block.terminal));
    const auto& terminal = std::get<IR::Term::CheckBit>(block.terminal);
    const auto then_pc = A64::LocationDescriptor{std::get<IR::Term::LinkBlock>(terminal.then_).next}.PC();
    const auto else_pc = A64::LocationDescriptor{std::get<IR::Term::LinkBlock>(terminal.else_).next}.PC();
    REQUIRE(then_pc == 32);
    REQUIRE(else_pc == 0);
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 8);
    std::set<IR::Opcode> operations;
    for (const auto& inst : block.instructions) operations.insert(inst.GetOpcode());
    REQUIRE(operations.contains(IR::Opcode::LogicalShiftRightMasked64));
    REQUIRE(operations.contains(IR::Opcode::LogicalShiftLeftMasked32));
    REQUIRE(operations.contains(IR::Opcode::ExtractRegister32));
    REQUIRE(operations.contains(IR::Opcode::SignExtendWordToLong));
    REQUIRE(operations.contains(IR::Opcode::Not32));
    REQUIRE(operations.contains(IR::Opcode::UnsignedDiv32));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{31}, std::uint64_t{32},
        std::uint64_t{63}, std::uint64_t{64}, std::uint64_t{255},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xa4b11a};
    for (int trial = 0; trial < 512; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 256) {
            state.reg[2] = boundaries[trial % boundaries.size()];
            state.reg[5] = boundaries[(trial / 8) % boundaries.size()];
            state.reg[16] = boundaries[(trial / 32) % boundaries.size()];
            state.reg[20] = boundaries[(trial / 64) % boundaries.size()];
            state.reg[21] = boundaries[(trial / 16) % boundaries.size()];
        }
        if (trial % 4 == 0) state.reg[21] = 0;
        state.reg[22] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[22] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = trial % 2 ? 0 : 1ULL << 24;
        state.fpsr = trial % 3 == 0 ? 1 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM TPIDRRO linked loop differential", "[a64][llvm-probe]") {
    std::mt19937_64 random{0x71d220};
    for (bool configured : {false, true}) {
        A64TestEnv env;
        A64::UserConfig config{};
        std::uint64_t tpidrro = 0;
        config.tpidrro_el0 = configured ? &tpidrro : nullptr;
        auto block = MakeLoop(env, config, {
            0xd53bd060, // mrs x0, tpidrro_el0
            0xca020001, // eor x1, x0, x2
            0xb5ffffc9, // cbnz x9, start
        });
        REQUIRE(SupportedOperations(block));
        REQUIRE(SupportedTerminal(block));
        REQUIRE(block.CycleCount() == 3);
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::A64GetTPIDRRO;
        }));
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (int trial = 0; trial < 256; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
            tpidrro = trial % 4 == 0 ? 0 : trial % 4 == 1 ? 0xffffffffffffffffULL : random();
            state.tpidrro = configured ? tpidrro : 0;
            state.reg[9] = trial % 2;
            state.ticks = block.CycleCount() * (state.reg[9] ? 1 + trial % 3 : 1);
            state.nzcv = random() & 0xf0000000;
            state.fpcr = trial % 2 ? 0 : 1ULL << 24;
            state.fpsr = trial % 3 == 0 ? 1 : trial % 3 == 1 ? 0x10 : 0x08000000;
            const auto initial = state;
            probe.Run(&state);
            for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
            for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
            baseline.SetPC(0);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
            baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("configured=" << configured << " trial=" << trial);
            for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                INFO("register=" << reg);
                REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
            }
            for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
                INFO("vector=" << vec);
                REQUIRE(state.vector[vec] == baseline.GetVector(vec));
            }
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
            REQUIRE(state.fpcr == baseline.GetFpcr());
            REQUIRE(state.fpsr == baseline.GetFpsr());
        }
    }
}

TEST_CASE("A64: LLVM integer tail mixed block differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x9b427c20, // smulh x0, x1, x2
        0x1ac50c83, // sdiv w3, w4, w5
        0x9ac80ce6, // sdiv x6, x7, x8
        0x8b9a1d6a, // add x10, x11, x26, asr #7
        0x8a2e01ac, // bic x12, x13, x14
        0xea31020f, // bics x15, x16, x17
        0xdac00e72, // rev x18, x19
        0xdac012d5, // clz x21, x22
        0x8b5b0f17, // add x23, x24, x27, lsr #3
        0xb5fffef9, // cbnz x25, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 10);
    std::set<IR::Opcode> operations;
    std::ostringstream opcode_names;
    for (const auto& inst : block.instructions) {
        operations.insert(inst.GetOpcode());
        opcode_names << IR::GetNameOf(inst.GetOpcode()) << ' ';
    }
    INFO(opcode_names.str());
    REQUIRE(operations.contains(IR::Opcode::SignedMultiplyHigh64));
    REQUIRE(operations.contains(IR::Opcode::SignedDiv32));
    REQUIRE(operations.contains(IR::Opcode::SignedDiv64));
    REQUIRE(operations.contains(IR::Opcode::ArithmeticShiftRight64));
    REQUIRE(operations.contains(IR::Opcode::AndNot64));
    REQUIRE(operations.contains(IR::Opcode::ByteReverseDual));
    REQUIRE(operations.contains(IR::Opcode::CountLeadingZeros64));
    REQUIRE(operations.contains(IR::Opcode::LogicalShiftRight64));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x7fffffff},
        std::uint64_t{0x80000000}, std::uint64_t{0xffffffff},
        std::uint64_t{0x7fffffffffffffffULL}, std::uint64_t{0x8000000000000000ULL},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0x1a67e7};
    for (int trial = 0; trial < 512; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 256) {
            state.reg[1] = boundaries[trial % boundaries.size()];
            state.reg[2] = boundaries[(trial / 8) % boundaries.size()];
            state.reg[4] = boundaries[(trial / 16) % boundaries.size()];
            state.reg[5] = boundaries[(trial / 32) % boundaries.size()];
            state.reg[7] = boundaries[(trial / 4) % boundaries.size()];
            state.reg[8] = boundaries[(trial / 64) % boundaries.size()];
            state.reg[11] = boundaries[(trial / 2) % boundaries.size()];
            state.reg[22] = boundaries[(trial / 8) % boundaries.size()];
        }
        if (trial % 4 == 0) {
            state.reg[5] = 0;
            state.reg[8] = 0;
        } else if (trial % 4 == 1) {
            state.reg[4] = 0x80000000;
            state.reg[5] = 0xffffffff;
            state.reg[7] = 0x8000000000000000ULL;
            state.reg[8] = 0xffffffffffffffffULL;
        }
        state.reg[25] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[25] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = trial % 2 ? 0 : 1ULL << 24;
        state.fpsr = trial % 3 == 0 ? 1 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM unmasked shift overshoot", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    const std::vector<std::uint32_t> code{
        0x8b021c20, // add x0, x1, x2, lsl #7
        0x0b450c83, // add w3, w4, w5, lsr #3
        0x0b091d07, // add w7, w8, w9, lsl #7
        0xb5ffffa6, // cbnz x6, start
    };
    auto block = MakeLoop(env, config, code);
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    auto left = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::LogicalShiftLeft64;
    });
    auto right = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::LogicalShiftRight32;
    });
    auto left32 = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::LogicalShiftLeft32;
    });
    REQUIRE(left != block.instructions.end());
    REQUIRE(right != block.instructions.end());
    REQUIRE(left32 != block.instructions.end());
    LLVMIntegerLoop original{block};
    A64::Jit baseline{config};
    std::mt19937_64 random{0xa4b118};
    for (int trial = 0; trial < 80; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        state.reg[6] = trial % 2;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        const auto initial = state;
        original.entry(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
            baseline.SetRegister(reg, initial.reg[reg]);
        }
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("legal shift trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
    }
    constexpr std::array<std::uint8_t, 9> amounts{0, 1, 7, 31, 32, 63, 64, 128, 255};
    for (auto amount : amounts) {
        auto modified = MakeLoop(env, config, code);
        auto left_inst = std::find_if(modified.instructions.begin(), modified.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::LogicalShiftLeft64;
        });
        auto right_inst = std::find_if(modified.instructions.begin(), modified.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::LogicalShiftRight32;
        });
        auto left32_inst = std::find_if(modified.instructions.begin(), modified.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::LogicalShiftLeft32;
        });
        REQUIRE(left_inst != modified.instructions.end());
        REQUIRE(right_inst != modified.instructions.end());
        REQUIRE(left32_inst != modified.instructions.end());
        left_inst->SetArg(1, IR::Value{amount});
        right_inst->SetArg(1, IR::Value{amount});
        left32_inst->SetArg(1, IR::Value{amount});
        LLVMIntegerLoop probe{modified};
        for (int trial = 0; trial < 20; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            state.reg[6] = trial % 2;
            state.nzcv = random() & 0xf0000000;
            state.ticks = modified.CycleCount();
            const auto initial = state;
            probe.entry(&state);
            const auto left_value = amount < 64 ? initial.reg[2] << amount : 0;
            const auto right_value = amount < 32 ? static_cast<std::uint32_t>(initial.reg[5]) >> amount : 0;
            const auto left32_value = amount < 32 ? static_cast<std::uint32_t>(initial.reg[9]) << amount : 0;
            INFO("IR-only shift amount=" << static_cast<unsigned>(amount) << " trial=" << trial);
            REQUIRE(state.reg[0] == initial.reg[1] + left_value);
            REQUIRE(state.reg[3] == static_cast<std::uint32_t>(initial.reg[4] + right_value));
            REQUIRE(state.reg[7] == static_cast<std::uint32_t>(initial.reg[8] + left32_value));
            REQUIRE(state.pc == (initial.reg[6] ? 0 : 16));
            REQUIRE(state.ticks == 0);
            REQUIRE(state.nzcv == initial.nzcv);
        }
    }
}

TEST_CASE("A64: LLVM unmasked 64-bit shift overshoot", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    const std::vector<std::uint32_t> code{
        0x8b821c20, // add x0, x1, x2, asr #7
        0x8b450c83, // add x3, x4, x5, lsr #3
        0xb5ffffc6, // cbnz x6, start
    };
    auto block = MakeLoop(env, config, code);
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 3);
    auto asr = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::ArithmeticShiftRight64;
    });
    auto lsr = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::LogicalShiftRight64;
    });
    REQUIRE(asr != block.instructions.end());
    REQUIRE(lsr != block.instructions.end());
    LLVMIntegerLoop original{block};
    A64::Jit baseline{config};
    std::mt19937_64 random{0xa4b120};
    for (int trial = 0; trial < 80; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        state.reg[6] = trial % 2;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        const auto initial = state;
        original.entry(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("legal shift trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
    }
    constexpr std::array<std::uint8_t, 9> amounts{0, 1, 7, 31, 32, 63, 64, 128, 255};
    for (auto amount : amounts) {
        auto modified = MakeLoop(env, config, code);
        auto asr_inst = std::find_if(modified.instructions.begin(), modified.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::ArithmeticShiftRight64;
        });
        auto lsr_inst = std::find_if(modified.instructions.begin(), modified.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::LogicalShiftRight64;
        });
        REQUIRE(asr_inst != modified.instructions.end());
        REQUIRE(lsr_inst != modified.instructions.end());
        asr_inst->SetArg(1, IR::Value{amount});
        lsr_inst->SetArg(1, IR::Value{amount});
        LLVMIntegerLoop probe{modified};
        for (int trial = 0; trial < 20; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            state.reg[6] = trial % 2;
            state.ticks = modified.CycleCount();
            state.nzcv = random() & 0xf0000000;
            const auto initial = state;
            probe.entry(&state);
            const auto arithmetic = static_cast<std::uint64_t>(std::bit_cast<std::int64_t>(initial.reg[2]) >>
                std::min<unsigned>(amount, 63));
            const auto logical = amount < 64 ? initial.reg[5] >> amount : 0;
            INFO("IR-only shift amount=" << static_cast<unsigned>(amount) << " trial=" << trial);
            REQUIRE(state.reg[0] == initial.reg[1] + arithmetic);
            REQUIRE(state.reg[3] == initial.reg[4] + logical);
            REQUIRE(state.pc == (initial.reg[6] ? 0 : 12));
            REQUIRE(state.ticks == 0);
            REQUIRE(state.nzcv == initial.nzcv);
        }
    }
}

TEST_CASE("A64: LLVM mixed-width memory read differential", "[a64][llvm-probe]") {
    RecordingA64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x39400020, // ldrb w0, [x1]
        0xb9400062, // ldr w2, [x3]
        0xf94000a4, // ldr x4, [x5]
        0xb5ffffa6, // cbnz x6, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    auto first_read = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::A64ReadMemory8;
    });
    REQUIRE(first_read != block.instructions.end());
    REQUIRE(first_read->GetArg(2).GetAccType() == IR::AccType::NORMAL);
    first_read->SetArg(2, IR::Value{IR::AccType::ORDERED});
    REQUIRE_FALSE(SupportedOperations(block));
    first_read->SetArg(2, IR::Value{IR::AccType::NORMAL});
    REQUIRE(SupportedOperations(block));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    for (std::uint64_t i = 0; i < 128; ++i) {
        env.modified_memory[0x1000 + i] = static_cast<std::uint8_t>(i * 37 + 11);
    }
    const std::array addresses{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x1000},
        std::uint64_t{0x1001}, std::uint64_t{0x1078},
        std::numeric_limits<std::uint64_t>::max() - 3,
    };
    std::mt19937_64 random{0xa4b114};
    for (int trial = 0; trial < 120; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        state.reg[1] = addresses[trial % addresses.size()];
        state.reg[3] = addresses[(trial / 2) % addresses.size()];
        state.reg[5] = addresses[(trial / 3) % addresses.size()];
        state.reg[6] = trial % 2;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        state.memory_context = &env;
        state.read_memory = ProbeMemoryRead;
        const auto initial = state;
        probe.entry(&state);
        const auto probe_reads = env.reads;
        env.reads.clear();
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
            baseline.SetRegister(reg, initial.reg[reg]);
        }
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(env.reads == probe_reads);
        for (std::size_t size : {1, 4, 8}) {
            REQUIRE(std::any_of(probe_reads.begin(), probe_reads.end(), [size](const auto& read) {
                return read.second == size;
            }));
        }
        env.reads.clear();
    }
}

TEST_CASE("A64: LLVM stack-pointer memory differential", "[a64][llvm-probe]") {
    RecordingA64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x910043ff, // add sp, sp, #16
        0xf94003e0, // ldr x0, [sp]
        0xb94007e1, // ldr w1, [sp, #4]
        0xb5ffffa2, // cbnz x2, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    for (std::uint64_t i = 0; i < 128; ++i) {
        env.modified_memory[0x1000 + i] = static_cast<std::uint8_t>(i * 13 + 19);
    }
    const std::array addresses{
        std::uint64_t{0}, std::uint64_t{0x1000}, std::uint64_t{0x1070},
        std::numeric_limits<std::uint64_t>::max() - 15,
    };
    std::mt19937_64 random{0xa4b115};
    for (int trial = 0; trial < 120; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        state.sp = trial < 40 ? addresses[(trial / 10) % addresses.size()] : random() & ~std::uint64_t{15};
        state.reg[2] = trial % 2;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        state.memory_context = &env;
        state.read_memory = ProbeMemoryRead;
        const auto initial = state;
        probe.entry(&state);
        const auto probe_reads = env.reads;
        env.reads.clear();
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
            baseline.SetRegister(reg, initial.reg[reg]);
        }
        baseline.SetSP(initial.sp);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        REQUIRE(state.sp == initial.sp + 16);
        REQUIRE(state.sp == baseline.GetSP());
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(env.reads == probe_reads);
        env.reads.clear();
    }
}

TEST_CASE("A64: LLVM vector128 memory and zero differential", "[a64][llvm-probe]") {
    RecordingA64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x3dc00020, // ldr q0, [x1]
        0x3d800040, // str q0, [x2]
        0x0e617883, // fcvtl v3.2d, v4.2s
        0x3d800443, // str q3, [x2, #16]
        0xb5ffff89, // cbnz x9, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    for (const auto opcode : {IR::Opcode::A64ReadMemory128, IR::Opcode::A64WriteMemory128, IR::Opcode::ZeroVector}) {
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [opcode](const auto& inst) {
            return inst.GetOpcode() == opcode;
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    std::mt19937_64 random{0x128a64};
    for (int trial = 0; trial < 240; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        state.vector[4][0] = (std::uint64_t{std::bit_cast<std::uint32_t>(1.5f)} << 32) |
                             std::bit_cast<std::uint32_t>(0.5f);
        state.reg[1] = 0x1000 + (trial % 8) * 16;
        state.reg[2] = 0x2000 + (trial % 8) * 32;
        state.reg[9] = 0;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        state.sp = random();
        state.fpsr = trial % 2 ? 0x10 : 0x08000000;
        state.memory_context = &env;
        state.read_memory = ProbeMemoryRead;
        state.write_memory = ProbeMemoryWrite;
        state.read_memory128 = ProbeMemoryRead128;
        state.write_memory128 = ProbeMemoryWrite128;
        env.modified_memory.clear();
        env.events.clear();
        env.reads.clear();
        env.writes.clear();
        for (std::size_t byte = 0; byte < 16; ++byte) {
            env.modified_memory[state.reg[1] + byte] = static_cast<std::uint8_t>(random());
        }
        const auto initial = state;
        const auto initial_memory = env.modified_memory;
        probe.Run(&state);
        const auto probe_events = env.events;
        const auto probe_memory = env.modified_memory;
        env.events.clear();
        env.reads.clear();
        env.writes.clear();
        env.modified_memory = initial_memory;
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetSP(initial.sp);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(0);
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.sp == baseline.GetSP());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(env.events == probe_events);
        REQUIRE(env.modified_memory == probe_memory);
        REQUIRE_FALSE(env.code_mem_modified_by_guest);
    }
}

TEST_CASE("A64: LLVM vector integer lane and bitwise differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x4e180420, // dup v0.2d, v1.d[1]
        0x4e140462, // dup v2.4s, v3.s[2]
        0x4e080ca4, // dup v4.2d, x5
        0x4e281ce6, // and v6.16b, v7.16b, v8.16b
        0x6e2b1d49, // eor v9.16b, v10.16b, v11.16b
        0x0e6129ac, // xtn v12.4h, v13.4s
        0x5e0805ee, // mov d14, v15.d[0]
        0x6ee0fa30, // fneg v16.2d, v17.2d
        0xb5ffff14, // cbnz x20, start
    });
    auto source = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::A64GetQ &&
               static_cast<std::size_t>(inst.GetArg(0).GetA64VecRef()) == 17;
    });
    auto destination = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::A64SetQ &&
               static_cast<std::size_t>(inst.GetArg(0).GetA64VecRef()) == 16;
    });
    REQUIRE(source != block.instructions.end());
    REQUIRE(destination != block.instructions.end());
    auto negate = block.PrependNewInst(destination, IR::Opcode::FPVectorNeg64, {IR::Value{&*source}});
    destination->SetArg(1, IR::Value{&*negate});
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 9);
    std::set<IR::Opcode> operations;
    for (const auto& inst : block.instructions) operations.insert(inst.GetOpcode());
    REQUIRE(operations.contains(IR::Opcode::VectorBroadcastElement32));
    REQUIRE(operations.contains(IR::Opcode::VectorBroadcastElement64));
    REQUIRE(operations.contains(IR::Opcode::VectorBroadcast64));
    REQUIRE(operations.contains(IR::Opcode::VectorAnd));
    REQUIRE(operations.contains(IR::Opcode::VectorEor));
    REQUIRE(operations.contains(IR::Opcode::VectorNarrow32));
    REQUIRE(operations.contains(IR::Opcode::VectorZeroExtend64));
    REQUIRE(operations.contains(IR::Opcode::FPVectorNeg64));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0xffff},
        std::uint64_t{0x80000000}, std::uint64_t{0xffffffff},
        std::uint64_t{0x8000000000000000ULL}, std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0x5eed123};
    for (int trial = 0; trial < 320; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 196) {
            state.reg[5] = boundaries[trial % boundaries.size()];
            state.vector[1] = {boundaries[trial % boundaries.size()], boundaries[(trial / 7) % boundaries.size()]};
            state.vector[3] = {boundaries[(trial / 7) % boundaries.size()], boundaries[trial % boundaries.size()]};
            state.vector[13] = {boundaries[trial % boundaries.size()], boundaries[(trial / 7) % boundaries.size()]};
            state.vector[17] = {trial % 2 ? 0x7ff8000000000001ULL : 0x8000000000000000ULL,
                                trial % 3 ? 0x7ff0000000000001ULL : 0xfff0000000000000ULL};
        }
        state.reg[20] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[20] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        state.fpcr = trial % 2 ? 0 : 1ULL << 24;
        state.fpsr = trial % 3 == 0 ? 1 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM FP64 vector greater-than differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x6ee2e420, // fcmgt v0.2d, v1.2d, v2.2d
        0x6ee5e483, // fcmgt v3.2d, v4.2d, v5.2d
        0xb5ffffc9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 3);
    REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPVectorGreater64 &&
               inst.GetArg(2).IsImmediate() && inst.GetArg(2).GetImmediateAsU64() == 1;
    }));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x800fffffffffffffULL},
        std::uint64_t{0x0010000000000000ULL}, std::bit_cast<std::uint64_t>(0.5),
        std::bit_cast<std::uint64_t>(1.0), std::bit_cast<std::uint64_t>(2.0),
        std::bit_cast<std::uint64_t>(-1.0), std::bit_cast<std::uint64_t>(-2.0),
        std::uint64_t{0x7fefffffffffffffULL}, std::uint64_t{0xffefffffffffffffULL},
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0xfff8000000000001ULL},
        std::uint64_t{0x7ff0000000000001ULL}, std::uint64_t{0xfff0000000000001ULL},
    };
    std::mt19937_64 random{0xf6c676};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    for (std::size_t trial = 0; trial < matrix_size * 16 + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < matrix_size * 16) {
            const auto pair = trial % matrix_size;
            state.vector[1] = {patterns[pair / patterns.size()], patterns[(pair / 7) % patterns.size()]};
            state.vector[2] = {patterns[pair % patterns.size()], patterns[(pair / 11) % patterns.size()]};
            state.vector[4] = {patterns[(pair / 13) % patterns.size()], patterns[(pair / 17) % patterns.size()]};
            state.vector[5] = {patterns[(pair / 19) % patterns.size()], patterns[(pair / 23) % patterns.size()]};
        }
        state.reg[9] = trial % 2;
        state.ticks = block.CycleCount() * (state.reg[9] ? 1 + trial % 3 : 1);
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM FP64 vector greater-than linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x6ee2e420, // fcmgt v0.2d, v1.2d, v2.2d
        0xd1000463, // sub x3, x3, #1
        0xb5ffffc3, // cbnz x3, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP64 vector compare LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    const std::array<std::uint64_t, 2> left{std::bit_cast<std::uint64_t>(2.0), std::bit_cast<std::uint64_t>(-1.0)};
    const std::array<std::uint64_t, 2> right{std::bit_cast<std::uint64_t>(1.0), std::bit_cast<std::uint64_t>(0.0)};
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[1] = left;
        state.vector[2] = right;
        state.reg[3] = iterations;
        state.ticks = iterations * 3;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(1, left);
        jit.SetVector(2, right);
        jit.SetRegister(3, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 3;
        jit.Run();
        return jit.GetVector(0);
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.vector[0] == (std::array<std::uint64_t, 2>{~std::uint64_t{0}, 0}));
    REQUIRE(probe_result.reg[3] == 0);
    REQUIRE(probe_result.fpsr == 0);
    REQUIRE(probe_result.pc == 12);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == probe_result.vector[0]);
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(3) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled FP64 vector compare trace") {
        return run_probe().vector[0][0];
    };
    BENCHMARK("Dynarmic fresh FP64 vector compare JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh)[0];
    };
    BENCHMARK("Dynarmic warmed FP64 vector compare linked x64") {
        return run_baseline(warmed)[0];
    };
}

TEST_CASE("A64: LLVM FP64 vector subtract differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x4ee2d420, // fsub v0.2d, v1.2d, v2.2d
        0x4ee5d483, // fsub v3.2d, v4.2d, v5.2d
        0xd1000529, // sub x9, x9, #1
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPVectorSub64 &&
               inst.GetArg(2).IsImmediate() && inst.GetArg(2).GetImmediateAsU64() == 1;
    }) == 2);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x800fffffffffffffULL},
        std::uint64_t{0x0010000000000000ULL}, std::bit_cast<std::uint64_t>(0.5),
        std::bit_cast<std::uint64_t>(1.0), std::bit_cast<std::uint64_t>(2.0),
        std::bit_cast<std::uint64_t>(-1.0), std::bit_cast<std::uint64_t>(-2.0),
        std::uint64_t{0x7fefffffffffffffULL}, std::uint64_t{0xffefffffffffffffULL},
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0xfff8000000000001ULL},
        std::uint64_t{0x7ff0000000000001ULL}, std::uint64_t{0xfff0000000000001ULL},
    };
    std::mt19937_64 random{0xf6b643};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    for (std::size_t trial = 0; trial < matrix_size * 16 + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < matrix_size * 16) {
            const auto pair = trial % matrix_size;
            state.vector[1] = {patterns[pair / patterns.size()], patterns[(pair / 7) % patterns.size()]};
            state.vector[2] = {patterns[pair % patterns.size()], patterns[(pair / 11) % patterns.size()]};
            state.vector[4] = {patterns[(pair / 13) % patterns.size()], patterns[(pair / 17) % patterns.size()]};
            state.vector[5] = {patterns[(pair / 19) % patterns.size()], patterns[(pair / 23) % patterns.size()]};
        }
        state.reg[9] = 1 + trial % 3;
        state.ticks = block.CycleCount() * state.reg[9];
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM scalar FP32 add subtract multiply differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e220820, // fmul s0, s1, s2
        0x1e253883, // fsub s3, s4, s5
        0x1e2828e6, // fadd s6, s7, s8
        0xd1000529, // sub x9, x9, #1
        0xb5ffff89, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 5);
    for (const auto opcode : {IR::Opcode::FPMul32, IR::Opcode::FPSub32, IR::Opcode::FPAdd32}) {
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [&](const auto& inst) {
            return inst.GetOpcode() == opcode;
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x807fffff},
        std::uint32_t{0x00800000}, std::bit_cast<std::uint32_t>(0.5f),
        std::bit_cast<std::uint32_t>(1.0f), std::bit_cast<std::uint32_t>(2.0f),
        std::bit_cast<std::uint32_t>(-1.0f), std::bit_cast<std::uint32_t>(-2.0f),
        std::uint32_t{0x7f7fffff}, std::uint32_t{0xff7fffff},
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0xffc00001},
        std::uint32_t{0x7f800001}, std::uint32_t{0xff800001},
    };
    std::mt19937_64 random{0xf32143};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    for (std::size_t trial = 0; trial < matrix_size * 16 + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < matrix_size * 16) {
            const auto pair = trial % matrix_size;
            const std::array<std::uint32_t, 6> inputs{
                patterns[pair / patterns.size()], patterns[pair % patterns.size()],
                patterns[(pair / 7) % patterns.size()], patterns[(pair / 11) % patterns.size()],
                patterns[(pair / 13) % patterns.size()], patterns[(pair / 17) % patterns.size()],
            };
            for (std::size_t i = 0; i < inputs.size(); ++i) {
                const auto reg = std::array<std::size_t, 6>{1, 2, 4, 5, 7, 8}[i];
                state.vector[reg][0] = (state.vector[reg][0] & 0xffffffff00000000ULL) | inputs[i];
            }
        }
        state.reg[9] = 1 + trial % 3;
        state.ticks = block.CycleCount() * state.reg[9];
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM carry, replicate-bit and word arithmetic shift differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x5a020020, // sbc w0, w1, w2
        0x934000c5, // sbfx x5, x6, #0, #1
        0x131f7c83, // asr w3, w4, #31
        0xd1000529, // sub x9, x9, #1
        0xb5ffff89, // cbnz x9, start
    });
    auto shift_source = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::A64GetW &&
               static_cast<std::size_t>(inst.GetArg(0).GetA64RegRef()) == 4;
    });
    auto shift_destination = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::A64SetW &&
               static_cast<std::size_t>(inst.GetArg(0).GetA64RegRef()) == 3;
    });
    REQUIRE(shift_source != block.instructions.end());
    REQUIRE(shift_destination != block.instructions.end());
    auto shift = block.PrependNewInst(shift_destination, IR::Opcode::ArithmeticShiftRight32,
        {IR::Value{&*shift_source}, IR::Value{static_cast<std::uint8_t>(31)}, IR::Value{false}});
    shift_destination->SetArg(1, IR::Value{&*shift});
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 5);
    for (const auto opcode : {IR::Opcode::A64GetCFlag, IR::Opcode::Sub32,
                              IR::Opcode::ReplicateBit64, IR::Opcode::ArithmeticShiftRight32}) {
        INFO("expected opcode=" << static_cast<int>(opcode));
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [&](const auto& inst) {
            return inst.GetOpcode() == opcode;
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{2},
        std::uint64_t{0x7fffffff}, std::uint64_t{0x80000000},
        std::uint64_t{0xffffffff}, std::uint64_t{0x8000000000000000ULL},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xcafef00d};
    for (std::size_t trial = 0; trial < 512; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 256) {
            state.reg[1] = boundaries[trial % boundaries.size()];
            state.reg[2] = boundaries[(trial / 8) % boundaries.size()];
            state.reg[4] = boundaries[(trial / 32) % boundaries.size()];
            state.reg[6] = boundaries[(trial / 4) % boundaries.size()];
        }
        state.reg[9] = 1 + trial % 3;
        state.ticks = block.CycleCount() * state.reg[9];
        state.nzcv = (trial % 16) << 28;
        state.fpcr = (trial % 4) << 22;
        state.fpsr = trial % 2 ? 0x10 : 0;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM unmasked word arithmetic overshift", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    constexpr std::array<std::uint8_t, 9> amounts{0, 1, 7, 31, 32, 63, 64, 128, 255};
    constexpr std::array<std::uint32_t, 7> inputs{0, 1, 0x7fffffff, 0x80000000,
                                                  0xffffffff, 0x80000001, 0x12345678};
    for (const auto amount : amounts) {
        auto block = MakeLoop(env, config, {
            0x131f7c83, // asr w3, w4, #31; replace only the optimized IR result
            0xd1000529, // sub x9, x9, #1
            0xb5ffffc9, // cbnz x9, start
        });
        auto source = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::A64GetW &&
                   static_cast<std::size_t>(inst.GetArg(0).GetA64RegRef()) == 4;
        });
        auto destination = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
            return inst.GetOpcode() == IR::Opcode::A64SetW &&
                   static_cast<std::size_t>(inst.GetArg(0).GetA64RegRef()) == 3;
        });
        REQUIRE(source != block.instructions.end());
        REQUIRE(destination != block.instructions.end());
        auto shift = block.PrependNewInst(destination, IR::Opcode::ArithmeticShiftRight32,
            {IR::Value{&*source}, IR::Value{amount}, IR::Value{false}});
        destination->SetArg(1, IR::Value{&*shift});
        REQUIRE(SupportedOperations(block));
        LLVMIntegerLoop probe{block};
        for (const auto input : inputs) {
            ProbeState state{};
            state.reg[4] = input;
            state.reg[9] = 1;
            state.ticks = block.CycleCount();
            probe.Run(&state);
            const auto signed_input = std::bit_cast<std::int32_t>(input);
            const auto expected = static_cast<std::uint32_t>(signed_input >> std::min<unsigned>(amount, 31));
            INFO("amount=" << static_cast<unsigned>(amount) << " input=" << input);
            REQUIRE(state.reg[3] == expected);
            REQUIRE(state.pc == 12);
            REQUIRE(state.ticks == 0);
        }
    }
}

TEST_CASE("A64: LLVM scalar FP32 fused multiply-add/subtract differential", "[a64][llvm-probe]") {
    scalar_fma32_corrections = 0;
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1f020c20, // fmadd s0, s1, s2, s3
        0x1f069ca4, // fmsub s4, s5, s6, s7
        0xd1000529, // sub x9, x9, #1
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    for (const auto opcode : {IR::Opcode::FPMulAdd32, IR::Opcode::FPMulSub32}) {
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [&](const auto& inst) {
            return inst.GetOpcode() == opcode;
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x807fffff},
        std::uint32_t{0x00800000}, std::bit_cast<std::uint32_t>(0.5f),
        std::bit_cast<std::uint32_t>(1.0f), std::bit_cast<std::uint32_t>(2.0f),
        std::bit_cast<std::uint32_t>(-1.0f), std::bit_cast<std::uint32_t>(-2.0f),
        std::uint32_t{0x7f7fffff}, std::uint32_t{0xff7fffff},
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0xffc00001},
        std::uint32_t{0x7f800001}, std::uint32_t{0xff800001},
    };
    std::mt19937_64 random{0xf3a643};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    for (std::size_t trial = 0; trial < matrix_size * 16 + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        if (trial < matrix_size * 16) {
            const auto pair = trial % matrix_size;
            const std::array<std::uint32_t, 6> inputs{
                patterns[pair / patterns.size()], patterns[pair % patterns.size()],
                patterns[(pair / 7) % patterns.size()], patterns[(pair / 11) % patterns.size()],
                patterns[(pair / 13) % patterns.size()], patterns[(pair / 17) % patterns.size()],
            };
            for (std::size_t i = 0; i < inputs.size(); ++i) {
                const auto reg = std::array<std::size_t, 6>{1, 2, 3, 5, 6, 7}[i];
                state.vector[reg][0] = (state.vector[reg][0] & 0xffffffff00000000ULL) | inputs[i];
            }
        }
        state.reg[9] = 1 + trial % 3;
        state.ticks = block.CycleCount() * state.reg[9];
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
    REQUIRE(scalar_fma32_corrections > 0);
}

TEST_CASE("A64: LLVM FP32 fused exceptional paths and callback boundaries", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1f020c20, // fmadd s0, s1, s2, s3
        0x1f069ca4, // fmsub s4, s5, s6, s7
        0xb5ffffc9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    struct Case {
        std::uint32_t addend, lhs, rhs;
        std::uint32_t fpcr;
        std::size_t corrections;
    };
    constexpr std::array cases{
        Case{0, 0, 1, 1U << 24, 0},
        Case{0x00800000, 1, 1, 1U << 24, 2},
        Case{0x00800000, 0x80000001, 1, 1U << 24, 2},
        Case{0x7fc00001, 0x7f800000, 0, 0, 2},
        Case{0x7fc00001, 0, 0x7f800000, 1U << 24, 2},
        Case{0x7fc00001, 0x7f800001, 0xffc00002, 0, 2},
        Case{0x7f800001, 0x7fc00002, 0xff800001, 1U << 25, 2},
        Case{0x3f800000, 0x3f000000, 0x3f000000, 3U << 22, 0},
    };
    for (std::size_t trial = 0; trial < cases.size(); ++trial) {
        const auto& input = cases[trial];
        ProbeState state{};
        state.vector[3][0] = input.addend;
        state.vector[1][0] = input.lhs;
        state.vector[2][0] = input.rhs;
        state.vector[7][0] = input.addend;
        state.vector[5][0] = input.lhs;
        state.vector[6][0] = input.rhs;
        state.reg[9] = 0;
        state.fpcr = input.fpcr;
        state.fpsr = trial % 2 ? 0x10 : 0;
        state.ticks = block.CycleCount();
        scalar_fma32_corrections = 0;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetRegister(9, 0);
        baseline.SetPC(0);
        baseline.SetFpcr(input.fpcr);
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        REQUIRE(scalar_fma32_corrections == input.corrections);
        REQUIRE(state.vector[0] == baseline.GetVector(0));
        REQUIRE(state.vector[4] == baseline.GetVector(4));
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM FP32 fused per-operation exception flags", "[a64][llvm-probe]") {
    struct Case {
        std::uint32_t addend, lhs, rhs, fpcr;
        std::size_t corrections;
    };
    constexpr std::array cases{
        Case{0, 0, 1, 1U << 24, 0},
        Case{0x00800000, 1, 1, 1U << 24, 1},
        Case{0x00800000, 0x80000001, 1, 1U << 24, 1},
        Case{0x7fc00001, 0x7f800000, 0, 0, 1},
        Case{0x7fc00001, 0, 0x7f800000, 1U << 24, 1},
        Case{0x7fc00001, 0x7f800001, 0xffc00002, 0, 1},
        Case{0x7f800001, 0x7fc00002, 0xff800001, 1U << 25, 1},
        Case{0x3f800000, 0x3f000000, 0x3f000000, 3U << 22, 0},
    };
    for (const bool subtract : {false, true}) {
        A64TestEnv env;
        A64::UserConfig config{};
        auto block = MakeLoop(env, config, {
            subtract ? 0x1f069ca4U : 0x1f020c20U,
            0xb5ffffe9, // cbnz x9, start
        });
        REQUIRE(SupportedOperations(block));
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (std::size_t trial = 0; trial < cases.size(); ++trial) {
            const auto& input = cases[trial];
            ProbeState state{};
            state.vector[subtract ? 7 : 3][0] = input.addend;
            state.vector[subtract ? 5 : 1][0] = input.lhs;
            state.vector[subtract ? 6 : 2][0] = input.rhs;
            state.reg[9] = 0;
            state.fpcr = input.fpcr;
            state.ticks = block.CycleCount();
            scalar_fma32_corrections = 0;
            const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
            const auto host_mxcsr = _mm_getcsr();
#endif
            probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
            REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
            for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
            baseline.SetRegister(9, 0);
            baseline.SetPC(0);
            baseline.SetFpcr(input.fpcr);
            baseline.SetFpsr(0);
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("subtract=" << subtract << " trial=" << trial);
            REQUIRE(scalar_fma32_corrections == input.corrections);
            REQUIRE(state.vector[subtract ? 4 : 0] == baseline.GetVector(subtract ? 4 : 0));
            REQUIRE(state.fpsr == baseline.GetFpsr());
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
        }
    }
}

TEST_CASE("A64: LLVM signed word-to-single differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e220020, // scvtf s0, w1
        0x1e220062, // scvtf s2, w3
        0xd1000529, // sub x9, x9, #1
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPFixedS32ToSingle && inst.GetArg(1).IsImmediate() &&
               inst.GetArg(1).GetImmediateAsU64() == 0 && inst.GetArg(2).IsImmediate() &&
               inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::ToNearest_TieEven);
    }) == 2);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{1}, std::uint32_t{0xffffffff},
        std::uint32_t{0x80000000}, std::uint32_t{0x7fffffff},
        std::uint32_t{0x00ffffff}, std::uint32_t{0x01000000},
        std::uint32_t{0x01000001}, std::uint32_t{0x01000002},
        std::uint32_t{0xfeffffff}, std::uint32_t{0xff000000},
        std::uint32_t{0xff000001}, std::uint32_t{0xff000002},
        std::uint32_t{0x3f800000}, std::uint32_t{0xc0800000},
        std::uint32_t{0x40000000},
    };
    std::mt19937_64 random{0xf32532};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    for (std::size_t trial = 0; trial < matrix_size * 4 + 512; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        if (trial < matrix_size * 4) {
            const auto pair = trial % matrix_size;
            state.reg[1] = (state.reg[1] & 0xffffffff00000000ULL) | patterns[pair / patterns.size()];
            state.reg[3] = (state.reg[3] & 0xffffffff00000000ULL) | patterns[pair % patterns.size()];
        }
        state.reg[9] = 1 + trial % 3;
        state.ticks = block.CycleCount() * state.reg[9];
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 4;
        state.fpcr = ((mode % 2) << 24) | ((mode / 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM FP32 numeric max/min differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e226820, // fmaxnm s0, s1, s2
        0x1e2678a4, // fminnm s4, s5, s6
        0xd1000529, // sub x9, x9, #1
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    for (const auto opcode : {IR::Opcode::FPMaxNumeric32, IR::Opcode::FPMinNumeric32}) {
        REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [&](const auto& inst) {
            return inst.GetOpcode() == opcode;
        }));
    }
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x807fffff},
        std::uint32_t{0x00800000}, std::uint32_t{0x80800000},
        std::bit_cast<std::uint32_t>(1.0f), std::bit_cast<std::uint32_t>(-1.0f),
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0xffc00002},
        std::uint32_t{0x7f800001}, std::uint32_t{0xff800002},
    };
    std::mt19937_64 random{0xf32a11};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    for (std::size_t trial = 0; trial < matrix_size * 16 + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        if (trial < matrix_size * 16) {
            const auto pair = trial % matrix_size;
            state.vector[1][0] = (state.vector[1][0] & 0xffffffff00000000ULL) | patterns[pair / patterns.size()];
            state.vector[2][0] = (state.vector[2][0] & 0xffffffff00000000ULL) | patterns[pair % patterns.size()];
            state.vector[5][0] = (state.vector[5][0] & 0xffffffff00000000ULL) | patterns[pair % patterns.size()];
            state.vector[6][0] = (state.vector[6][0] & 0xffffffff00000000ULL) | patterns[pair / patterns.size()];
        }
        state.reg[9] = 1 + trial % 3;
        state.ticks = block.CycleCount() * state.reg[9];
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 1 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM single-to-unsigned-word floor differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e310020, // fcvtmu w0, s1
        0x1e310062, // fcvtmu w2, s3
        0xd1000529, // sub x9, x9, #1
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(std::count_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPSingleToFixedU32 && inst.GetArg(1).IsImmediate() &&
               inst.GetArg(1).GetImmediateAsU64() == 0 && inst.GetArg(2).IsImmediate() &&
               inst.GetArg(2).GetImmediateAsU64() == static_cast<std::uint64_t>(FP::RoundingMode::TowardsMinusInfinity);
    }) == 2);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x807fffff},
        std::uint32_t{0x00800000}, std::uint32_t{0x80800000},
        std::bit_cast<std::uint32_t>(0.5f), std::bit_cast<std::uint32_t>(1.5f),
        std::bit_cast<std::uint32_t>(-0.5f), std::bit_cast<std::uint32_t>(-1.5f),
        std::uint32_t{0x4f7fffff}, std::uint32_t{0x4f800000},
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0xffc00001},
        std::uint32_t{0x7f800001}, std::uint32_t{0xff800001},
    };
    std::mt19937_64 random{0xf32532};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    for (std::size_t trial = 0; trial < matrix_size * 16 + 256; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) vec = {random(), random()};
        if (trial < matrix_size * 16) {
            const auto pair = trial % matrix_size;
            state.vector[1][0] = (state.vector[1][0] & 0xffffffff00000000ULL) | patterns[pair / patterns.size()];
            state.vector[3][0] = (state.vector[3][0] & 0xffffffff00000000ULL) | patterns[pair % patterns.size()];
        }
        state.reg[9] = 1 + trial % 3;
        state.ticks = block.CycleCount() * state.reg[9];
        state.nzcv = random() & 0xf0000000;
        const auto mode = (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM FP32 numeric per-operation exception flags", "[a64][llvm-probe]") {
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x807fffff},
        std::uint32_t{0x00800000}, std::uint32_t{0x80800000},
        std::bit_cast<std::uint32_t>(1.0f), std::bit_cast<std::uint32_t>(-1.0f),
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0xffc00002},
        std::uint32_t{0x7f800001}, std::uint32_t{0xff800002},
    };
    for (const bool maximum : {false, true}) {
        A64TestEnv env;
        A64::UserConfig config{};
        auto block = MakeLoop(env, config, {
            maximum ? 0x1e226820U : 0x1e227820U, // fmaxnm/fminnm s0, s1, s2
            0xb5ffffe9, // cbnz x9, start
        });
        REQUIRE(SupportedOperations(block));
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (std::size_t trial = 0; trial < patterns.size() * patterns.size() * 4; ++trial) {
            const auto pair = trial % (patterns.size() * patterns.size());
            const auto mode = trial / (patterns.size() * patterns.size());
            ProbeState state{};
            state.vector[1][0] = patterns[pair / patterns.size()];
            state.vector[2][0] = patterns[pair % patterns.size()];
            state.fpcr = ((mode % 2) << 24) | ((mode / 2) << 25);
            state.ticks = block.CycleCount();
#if defined(__x86_64__) || defined(_M_X64)
            const auto host_mxcsr = _mm_getcsr();
#endif
            probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
            REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
            baseline.SetVector(1, {patterns[pair / patterns.size()], 0});
            baseline.SetVector(2, {patterns[pair % patterns.size()], 0});
            baseline.SetRegister(9, 0);
            baseline.SetPC(0);
            baseline.SetFpcr(static_cast<std::uint32_t>(state.fpcr));
            baseline.SetFpsr(0);
            env.ticks_left = block.CycleCount();
            baseline.Run();
            INFO("maximum=" << maximum << " trial=" << trial);
            REQUIRE(state.vector[0] == baseline.GetVector(0));
            REQUIRE(state.fpsr == baseline.GetFpsr());
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
        }
    }
}

TEST_CASE("A64: LLVM unsigned floor per-operation exception flags", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {0x1e310020, 0xb5ffffe9}); // fcvtmu w0, s1; cbnz x9, start
    REQUIRE(SupportedOperations(block));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint32_t{0}, std::uint32_t{0x80000000},
        std::uint32_t{1}, std::uint32_t{0x80000001},
        std::uint32_t{0x007fffff}, std::uint32_t{0x807fffff},
        std::uint32_t{0x00800000}, std::uint32_t{0x80800000},
        std::bit_cast<std::uint32_t>(0.5f), std::bit_cast<std::uint32_t>(1.5f),
        std::bit_cast<std::uint32_t>(-0.5f), std::bit_cast<std::uint32_t>(-1.5f),
        std::uint32_t{0x4f7fffff}, std::uint32_t{0x4f800000},
        std::uint32_t{0x7f800000}, std::uint32_t{0xff800000},
        std::uint32_t{0x7fc00001}, std::uint32_t{0xffc00001},
        std::uint32_t{0x7f800001}, std::uint32_t{0xff800001},
    };
    for (std::size_t trial = 0; trial < patterns.size() * 4; ++trial) {
        const auto mode = trial / patterns.size();
        const auto input = patterns[trial % patterns.size()];
        ProbeState state{};
        state.vector[1][0] = input;
        state.fpcr = ((mode % 2) << 24) | ((mode / 2) << 25);
        state.ticks = block.CycleCount();
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        baseline.SetVector(1, {input, 0});
        baseline.SetRegister(9, 0);
        baseline.SetPC(0);
        baseline.SetFpcr(static_cast<std::uint32_t>(state.fpcr));
        baseline.SetFpsr(0);
        env.ticks_left = block.CycleCount();
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << state.fpcr);
        REQUIRE(state.reg[0] == baseline.GetRegister(0));
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
    }
}

TEST_CASE("A64: LLVM FP32 numeric and unsigned linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e226820, // fmaxnm s0, s1, s2
        0x1e2678a4, // fminnm s4, s5, s6
        0x1e310107, // fcvtmu w7, s8
        0xd1000529, // sub x9, x9, #1
        0xb5ffff89, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP32 numeric LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    constexpr auto one = std::bit_cast<std::uint32_t>(1.0f);
    constexpr auto two = std::bit_cast<std::uint32_t>(2.0f);
    constexpr auto half = std::bit_cast<std::uint32_t>(0.5f);
    constexpr auto one_half = std::bit_cast<std::uint32_t>(1.5f);
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[1][0] = one;
        state.vector[2][0] = two;
        state.vector[5][0] = one;
        state.vector[6][0] = half;
        state.vector[8][0] = one_half;
        state.reg[9] = iterations;
        state.ticks = iterations * 5;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(1, {one, 0});
        jit.SetVector(2, {two, 0});
        jit.SetVector(5, {one, 0});
        jit.SetVector(6, {half, 0});
        jit.SetVector(8, {one_half, 0});
        jit.SetRegister(9, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 5;
        jit.Run();
        return std::array{jit.GetVector(0)[0], jit.GetVector(4)[0], jit.GetRegister(7)};
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.vector[0][0] == two);
    REQUIRE(probe_result.vector[4][0] == half);
    REQUIRE(probe_result.reg[7] == 1);
    REQUIRE(probe_result.reg[9] == 0);
    REQUIRE(probe_result.fpsr == 0x10);
    REQUIRE(probe_result.pc == 20);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == (std::array{probe_result.vector[0][0], probe_result.vector[4][0], probe_result.reg[7]}));
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(9) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled FP32 numeric trace") {
        return run_probe().reg[7];
    };
    BENCHMARK("Dynarmic fresh FP32 numeric JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh)[2];
    };
    BENCHMARK("Dynarmic warmed FP32 numeric linked x64") {
        return run_baseline(warmed)[2];
    };
}

TEST_CASE("A64: LLVM signed word-to-single linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e220020, // scvtf s0, w1
        0x1e220062, // scvtf s2, w3
        0xd1000529, // sub x9, x9, #1
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "Signed word LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    auto run_probe = [&] {
        ProbeState state{};
        state.reg[1] = 0x01000001;
        state.reg[3] = 0xfeffffff;
        state.reg[9] = iterations;
        state.ticks = iterations * 4;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetRegister(1, 0x01000001);
        jit.SetRegister(3, 0xfeffffff);
        jit.SetRegister(9, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 4;
        jit.Run();
        return std::pair{jit.GetVector(0), jit.GetVector(2)};
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.vector[0] == (std::array<std::uint64_t, 2>{std::bit_cast<std::uint32_t>(16777216.0f), 0}));
    REQUIRE(probe_result.vector[2] == (std::array<std::uint64_t, 2>{std::bit_cast<std::uint32_t>(-16777216.0f), 0}));
    REQUIRE(probe_result.reg[9] == 0);
    REQUIRE(probe_result.fpsr == 0x10);
    REQUIRE(probe_result.pc == 16);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == (std::pair{probe_result.vector[0], probe_result.vector[2]}));
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(9) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled signed-word trace") {
        return run_probe().vector[0][0];
    };
    BENCHMARK("Dynarmic fresh signed-word JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh).first[0];
    };
    BENCHMARK("Dynarmic warmed signed-word linked x64") {
        return run_baseline(warmed).first[0];
    };
}

TEST_CASE("A64: LLVM scalar FP32 fused linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1f020c20, // fmadd s0, s1, s2, s3
        0x1f069ca4, // fmsub s4, s5, s6, s7
        0xd1000529, // sub x9, x9, #1
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP32 fused LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    constexpr auto one = std::bit_cast<std::uint32_t>(1.0f);
    constexpr auto half = std::bit_cast<std::uint32_t>(0.5f);
    constexpr auto two = std::bit_cast<std::uint32_t>(2.0f);
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[1][0] = one;
        state.vector[2][0] = half;
        state.vector[3][0] = one;
        state.vector[5][0] = one;
        state.vector[6][0] = half;
        state.vector[7][0] = two;
        state.reg[9] = iterations;
        state.ticks = iterations * 4;
        scalar_fma32_corrections = 0;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(1, {one, 0});
        jit.SetVector(2, {half, 0});
        jit.SetVector(3, {one, 0});
        jit.SetVector(5, {one, 0});
        jit.SetVector(6, {half, 0});
        jit.SetVector(7, {two, 0});
        jit.SetRegister(9, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 4;
        jit.Run();
        return std::pair{jit.GetVector(0), jit.GetVector(4)};
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.vector[0] == (std::array<std::uint64_t, 2>{std::bit_cast<std::uint32_t>(1.5f), 0}));
    REQUIRE(probe_result.vector[4] == (std::array<std::uint64_t, 2>{std::bit_cast<std::uint32_t>(1.5f), 0}));
    REQUIRE(probe_result.reg[9] == 0);
    REQUIRE(probe_result.fpsr == 0);
    REQUIRE(probe_result.pc == 16);
    REQUIRE(probe_result.ticks == 0);
    REQUIRE(scalar_fma32_corrections == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == (std::pair{probe_result.vector[0], probe_result.vector[4]}));
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(9) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled FP32 fused trace") {
        return run_probe().vector[0][0];
    };
    BENCHMARK("Dynarmic fresh FP32 fused JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh).first[0];
    };
    BENCHMARK("Dynarmic warmed FP32 fused linked x64") {
        return run_baseline(warmed).first[0];
    };
}

TEST_CASE("A64: LLVM scalar FP32 arithmetic linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e212800, // fadd s0, s0, s1
        0x1e223800, // fsub s0, s0, s2
        0x1e230800, // fmul s0, s0, s3
        0xd1000484, // sub x4, x4, #1
        0xb5ffff84, // cbnz x4, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP32 arithmetic LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    const std::array<std::uint32_t, 4> inputs{
        std::bit_cast<std::uint32_t>(1.0f), std::bit_cast<std::uint32_t>(0.5f),
        std::bit_cast<std::uint32_t>(0.25f), std::bit_cast<std::uint32_t>(1.0f),
    };
    auto run_probe = [&] {
        ProbeState state{};
        for (std::size_t reg = 0; reg < inputs.size(); ++reg) state.vector[reg][0] = inputs[reg];
        state.reg[4] = iterations;
        state.ticks = iterations * 5;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        for (std::size_t reg = 0; reg < inputs.size(); ++reg) jit.SetVector(reg, {inputs[reg], 0});
        jit.SetRegister(4, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 5;
        jit.Run();
        return jit.GetVector(0);
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.vector[0] == (std::array<std::uint64_t, 2>{std::bit_cast<std::uint32_t>(500'001.0f), 0}));
    REQUIRE(probe_result.reg[4] == 0);
    REQUIRE(probe_result.fpsr == 0);
    REQUIRE(probe_result.pc == 20);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == probe_result.vector[0]);
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(4) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled scalar FP32 arithmetic trace") {
        return run_probe().vector[0][0];
    };
    BENCHMARK("Dynarmic fresh scalar FP32 arithmetic JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh)[0];
    };
    BENCHMARK("Dynarmic warmed scalar FP32 arithmetic linked x64") {
        return run_baseline(warmed)[0];
    };
}

TEST_CASE("A64: LLVM FP64 vector subtract linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x4ee2d420, // fsub v0.2d, v1.2d, v2.2d
        0xd1000463, // sub x3, x3, #1
        0xb5ffffc3, // cbnz x3, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP64 vector subtract LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    const std::array<std::uint64_t, 2> left{std::bit_cast<std::uint64_t>(2.0), std::bit_cast<std::uint64_t>(-1.0)};
    const std::array<std::uint64_t, 2> right{std::bit_cast<std::uint64_t>(1.0), std::bit_cast<std::uint64_t>(0.5)};
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[1] = left;
        state.vector[2] = right;
        state.reg[3] = iterations;
        state.ticks = iterations * 3;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(1, left);
        jit.SetVector(2, right);
        jit.SetRegister(3, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 3;
        jit.Run();
        return jit.GetVector(0);
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.vector[0] == (std::array<std::uint64_t, 2>{
        std::bit_cast<std::uint64_t>(1.0), std::bit_cast<std::uint64_t>(-1.5)}));
    REQUIRE(probe_result.reg[3] == 0);
    REQUIRE(probe_result.fpsr == 0);
    REQUIRE(probe_result.pc == 12);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == probe_result.vector[0]);
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(3) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled FP64 vector subtract trace") {
        return run_probe().vector[0][0];
    };
    BENCHMARK("Dynarmic fresh FP64 vector subtract JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh)[0];
    };
    BENCHMARK("Dynarmic warmed FP64 vector subtract linked x64") {
        return run_baseline(warmed)[0];
    };
}

TEST_CASE("A64: LLVM FP64 vector fused multiply-add differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x4e62cc20, // fmla v0.2d, v1.2d, v2.2d
        0x4e65cc83, // fmla v3.2d, v4.2d, v5.2d
        0xd1000529, // sub x9, x9, #1
        0xb5ffffa9, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 4);
    REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::FPVectorMulAdd64 &&
               inst.GetArg(3).IsImmediate() && inst.GetArg(3).GetImmediateAsU64() == 1;
    }));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array patterns{
        std::uint64_t{0}, std::uint64_t{0x8000000000000000ULL},
        std::uint64_t{1}, std::uint64_t{0x8000000000000001ULL},
        std::uint64_t{0x000fffffffffffffULL}, std::uint64_t{0x800fffffffffffffULL},
        std::uint64_t{0x0010000000000000ULL}, std::bit_cast<std::uint64_t>(0.5),
        std::bit_cast<std::uint64_t>(1.0), std::bit_cast<std::uint64_t>(2.0),
        std::bit_cast<std::uint64_t>(-1.0), std::bit_cast<std::uint64_t>(-2.0),
        std::uint64_t{0x7fefffffffffffffULL}, std::uint64_t{0xffefffffffffffffULL},
        std::uint64_t{0x7ff0000000000000ULL}, std::uint64_t{0xfff0000000000000ULL},
        std::uint64_t{0x7ff8000000000001ULL}, std::uint64_t{0xfff8000000000001ULL},
        std::uint64_t{0x7ff0000000000001ULL}, std::uint64_t{0xfff0000000000001ULL},
    };
    std::mt19937_64 random{0xf6a643};
    constexpr auto matrix_size = patterns.size() * patterns.size();
    constexpr std::array directed{
        std::array<std::uint64_t, 3>{0x7ff8000000000001ULL, 0, 0x7ff0000000000000ULL},
        std::array<std::uint64_t, 3>{0x7ff8000000000001ULL, 0x7ff0000000000000ULL, 0},
        std::array<std::uint64_t, 3>{0, 0x0010000000000000ULL, 0x3fefffffffffffffULL},
        std::array<std::uint64_t, 3>{0, 0x8010000000000000ULL, 0x3fefffffffffffffULL},
        std::array<std::uint64_t, 3>{0x0010000000000000ULL, 0x8010000000000000ULL, 0x3ca0000000000000ULL},
        std::array<std::uint64_t, 3>{0, 0x0010000000000000ULL, std::bit_cast<std::uint64_t>(1.0)},
    };
    constexpr auto directed_start = matrix_size * 16 + 256;
    for (std::size_t trial = 0; trial < directed_start + directed.size() * 16; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < matrix_size * 16) {
            const auto pair = trial % matrix_size;
            state.vector[0] = {patterns[(pair / 3) % patterns.size()], patterns[(pair / 7) % patterns.size()]};
            state.vector[1] = {patterns[pair / patterns.size()], patterns[(pair / 11) % patterns.size()]};
            state.vector[2] = {patterns[pair % patterns.size()], patterns[(pair / 13) % patterns.size()]};
            state.vector[3] = {patterns[(pair / 17) % patterns.size()], patterns[(pair / 19) % patterns.size()]};
            state.vector[4] = {patterns[(pair / 23) % patterns.size()], patterns[(pair / 29) % patterns.size()]};
            state.vector[5] = {patterns[(pair / 31) % patterns.size()], patterns[(pair / 37) % patterns.size()]};
        } else if (trial >= directed_start) {
            const auto& operands = directed[(trial - directed_start) / 16];
            state.vector[0] = {operands[0], 0};
            state.vector[1] = {operands[1], std::bit_cast<std::uint64_t>(1.0)};
            state.vector[2] = {operands[2], std::bit_cast<std::uint64_t>(1.0)};
            state.vector[3] = {0, 0};
            state.vector[4] = {std::bit_cast<std::uint64_t>(1.0), std::bit_cast<std::uint64_t>(1.0)};
            state.vector[5] = {std::bit_cast<std::uint64_t>(1.0), std::bit_cast<std::uint64_t>(1.0)};
        }
        state.reg[9] = trial >= directed_start ? 1 : 1 + trial % 3;
        state.ticks = block.CycleCount() * state.reg[9];
        state.nzcv = random() & 0xf0000000;
        const auto mode = trial >= directed_start ? (trial - directed_start) % 16 : (trial / matrix_size) % 16;
        state.fpcr = ((mode % 4) << 22) | (((mode / 4) % 2) << 24) | (((mode / 8) % 2) << 25);
        state.fpsr = trial >= directed_start ? 0 : trial % 3 == 0 ? 0 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
#if defined(__x86_64__) || defined(_M_X64)
        const auto host_mxcsr = _mm_getcsr();
#endif
        if (trial >= directed_start) vector_fma_corrections = 0;
        probe.Run(&state);
#if defined(__x86_64__) || defined(_M_X64)
        REQUIRE(_mm_getcsr() == host_mxcsr);
#endif
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " fpcr=" << initial.fpcr);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        if (trial >= directed_start && trial < directed_start + 2 * 16) {
            REQUIRE((state.fpsr & 1) == 0);
        }
        if (trial >= directed_start + 2 * 16 && trial < directed_start + 3 * 16 && (mode / 4) % 2) {
            REQUIRE(state.vector[0][0] == 0);
        }
        if (trial >= directed_start + 5 * 16 && (mode / 4) % 2) {
            REQUIRE(state.vector[0][0] == 0x0010000000000000ULL);
            REQUIRE(vector_fma_corrections != 0);
        }
    }
}

TEST_CASE("A64: LLVM FP64 vector fused multiply-add linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x4e62cc20, // fmla v0.2d, v1.2d, v2.2d
        0xd1000463, // sub x3, x3, #1
        0xb5ffffc3, // cbnz x3, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP64 vector FMA LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 2'000'000;
    const std::array<std::uint64_t, 2> addend{std::bit_cast<std::uint64_t>(1.0), std::bit_cast<std::uint64_t>(-2.0)};
    const std::array<std::uint64_t, 2> lhs{std::bit_cast<std::uint64_t>(0.5), std::bit_cast<std::uint64_t>(-1.0)};
    const std::array<std::uint64_t, 2> rhs{std::bit_cast<std::uint64_t>(2.0), std::bit_cast<std::uint64_t>(0.5)};
    auto run_probe = [&] {
        ProbeState state{};
        state.vector[0] = addend;
        state.vector[1] = lhs;
        state.vector[2] = rhs;
        state.reg[3] = iterations;
        state.ticks = iterations * 3;
        probe.Run(&state);
        return state;
    };
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(0, addend);
        jit.SetVector(1, lhs);
        jit.SetVector(2, rhs);
        jit.SetRegister(3, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * 3;
        jit.Run();
        return jit.GetVector(0);
    };
    const auto probe_result = run_probe();
    REQUIRE(probe_result.vector[0] == (std::array<std::uint64_t, 2>{
        std::bit_cast<std::uint64_t>(2'000'001.0), std::bit_cast<std::uint64_t>(-1'000'002.0)}));
    REQUIRE(probe_result.reg[3] == 0);
    REQUIRE(probe_result.fpsr == 0);
    REQUIRE(probe_result.pc == 12);
    REQUIRE(probe_result.ticks == 0);
    A64::Jit warmed{config};
    REQUIRE(run_baseline(warmed) == probe_result.vector[0]);
    REQUIRE(warmed.GetFpsr() == probe_result.fpsr);
    REQUIRE(warmed.GetRegister(3) == 0);
    REQUIRE(warmed.GetPC() == probe_result.pc);
    REQUIRE(env.ticks_left == 0);
    BENCHMARK("LLVM O2 precompiled FP64 vector FMA trace") {
        return run_probe().vector[0][0];
    };
    BENCHMARK("Dynarmic fresh FP64 vector FMA JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh)[0];
    };
    BENCHMARK("Dynarmic warmed FP64 vector FMA linked x64") {
        return run_baseline(warmed)[0];
    };
}

TEST_CASE("A64: LLVM mixed-width memory write differential", "[a64][llvm-probe]") {
    RecordingA64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x39000020, // strb w0, [x1]
        0xb9000062, // str w2, [x3]
        0xf90000a4, // str x4, [x5]
        0x39400027, // ldrb w7, [x1]
        0xb5ffff86, // cbnz x6, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 5);
    auto first_write = std::find_if(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::A64WriteMemory8;
    });
    REQUIRE(first_write != block.instructions.end());
    first_write->SetArg(3, IR::Value{IR::AccType::ORDERED});
    REQUIRE_FALSE(SupportedOperations(block));
    first_write->SetArg(3, IR::Value{IR::AccType::NORMAL});
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    for (std::uint64_t i = 0; i < 128; ++i) {
        env.modified_memory[0x1000 + i] = static_cast<std::uint8_t>(i * 17 + 3);
    }
    const std::array addresses{
        std::uint64_t{0}, std::uint64_t{4}, std::uint64_t{0x1000},
        std::uint64_t{0x1001}, std::uint64_t{0x1078},
        std::numeric_limits<std::uint64_t>::max() - 7,
    };
    std::mt19937_64 random{0xa4b116};
    for (int trial = 0; trial < 120; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        state.reg[1] = addresses[trial % addresses.size()];
        state.reg[3] = addresses[(trial / 2) % addresses.size()];
        state.reg[5] = addresses[(trial / 3) % addresses.size()];
        state.reg[6] = trial % 2;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        state.memory_context = &env;
        state.read_memory = ProbeMemoryRead;
        state.write_memory = ProbeMemoryWrite;
        env.code_mem_modified_by_guest = false;
        const auto initial = state;
        const auto initial_memory = env.modified_memory;
        const auto initial_code_modified = env.code_mem_modified_by_guest;
        probe.entry(&state);
        const auto probe_events = env.events;
        const auto probe_reads = env.reads;
        const auto probe_writes = env.writes;
        const auto probe_memory = env.modified_memory;
        const auto probe_code_modified = env.code_mem_modified_by_guest;
        const bool expected_code_write = env.IsInCodeMem(initial.reg[1]) ||
                                         env.IsInCodeMem(initial.reg[3]) || env.IsInCodeMem(initial.reg[5]);
        REQUIRE(probe_code_modified == expected_code_write);
        env.events.clear();
        env.reads.clear();
        env.writes.clear();
        env.modified_memory = initial_memory;
        env.code_mem_modified_by_guest = initial_code_modified;
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
            baseline.SetRegister(reg, initial.reg[reg]);
        }
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(env.events == probe_events);
        REQUIRE(env.reads == probe_reads);
        REQUIRE(env.writes == probe_writes);
        REQUIRE(env.code_mem_modified_by_guest == probe_code_modified);
        REQUIRE(env.modified_memory.size() == probe_memory.size());
        for (const auto& [address, value] : probe_memory) {
            const auto found = env.modified_memory.find(address);
            REQUIRE(found != env.modified_memory.end());
            REQUIRE(found->second == value);
        }
        for (std::size_t size : {1, 4, 8}) {
            REQUIRE(std::any_of(probe_writes.begin(), probe_writes.end(), [size](const auto& write) {
                return write.size == size;
            }));
        }
        env.events.clear();
        env.reads.clear();
        env.writes.clear();
    }
}

TEST_CASE("A64: LLVM halfword memory and lane differential", "[a64][llvm-probe]") {
    RecordingA64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x79400020, // ldrh w0, [x1]
        0x79000040, // strh w0, [x2]
        0x7d400083, // ldr h3, [x4]
        0x7d0000a3, // str h3, [x5]
        0x4e1e1e30, // mov v16.h[7], w17
        0x0e1e3e12, // umov w18, v16.h[7]
        0x4e0e1e93, // mov v19.h[3], w20
        0x0e0e3e75, // umov w21, v19.h[3]
        0x4e121ef6, // mov v22.h[4], w23
        0x0e123ed8, // umov w24, v22.h[4]
        0xb5fffecd, // cbnz x13, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 11);
    REQUIRE(std::any_of(block.instructions.begin(), block.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::VectorSetElement16;
    }));
    auto rejected = MakeLoop(env, config, {
        0x79400020, 0x79000040, 0x7d400083, 0x7d0000a3,
        0x4e1e1e30, 0x0e1e3e12, 0x4e0e1e93, 0x0e0e3e75,
        0x4e121ef6, 0x0e123ed8, 0xb5fffecd,
    });
    auto half_read = std::find_if(rejected.instructions.begin(), rejected.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::A64ReadMemory16;
    });
    REQUIRE(half_read != rejected.instructions.end());
    half_read->SetArg(2, IR::Value{IR::AccType::ATOMIC});
    REQUIRE_FALSE(SupportedOperations(rejected));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    for (std::uint64_t i = 0; i < 128; ++i) {
        env.modified_memory[0x1000 + i] = static_cast<std::uint8_t>(i * 19 + 7);
    }
    constexpr std::array addresses{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x1000},
        std::uint64_t{0x1003}, std::uint64_t{0x107f},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xa4b11a};
    for (int trial = 0; trial < 240; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        state.reg[1] = addresses[trial % addresses.size()];
        state.reg[2] = addresses[(trial / 2) % addresses.size()];
        state.reg[4] = addresses[(trial / 3) % addresses.size()];
        state.reg[5] = addresses[(trial / 4) % addresses.size()];
        state.reg[13] = trial % 2;
        state.reg[17] = trial % 3 == 0 ? 0xffffffffffffffffULL : trial % 3 == 1 ? 0x10000 : random();
        state.reg[20] = trial % 3 == 0 ? 0xffffffffffffffffULL : trial % 3 == 1 ? 0x10000 : random();
        state.reg[23] = trial % 3 == 0 ? 0xffffffffffffffffULL : trial % 3 == 1 ? 0x10000 : random();
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        state.memory_context = &env;
        state.read_memory = ProbeMemoryRead;
        state.write_memory = ProbeMemoryWrite;
        env.code_mem_modified_by_guest = false;
        const auto initial = state;
        const auto initial_memory = env.modified_memory;
        probe.entry(&state);
        const auto probe_events = env.events;
        const auto probe_memory = env.modified_memory;
        const auto probe_code_modified = env.code_mem_modified_by_guest;
        env.events.clear();
        env.reads.clear();
        env.writes.clear();
        env.modified_memory = initial_memory;
        env.code_mem_modified_by_guest = false;
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(env.events == probe_events);
        REQUIRE(env.modified_memory == probe_memory);
        REQUIRE(env.code_mem_modified_by_guest == probe_code_modified);
        env.events.clear();
        env.reads.clear();
        env.writes.clear();
    }
}

TEST_CASE("A64: LLVM mixed scalar and vector memory differential", "[a64][llvm-probe]") {
    RecordingA64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0xfd400020, // ldr d0, [x1]
        0xfd000040, // str d0, [x2]
        0xbd400083, // ldr s3, [x4]
        0xbd0000a3, // str s3, [x5]
        0xf9400107, // ldr x7, [x8]
        0xf9000127, // str x7, [x9]
        0x3940016a, // ldrb w10, [x11]
        0x3900018a, // strb w10, [x12]
        0x3d4001d0, // ldr b16, [x14]
        0x3d0001f0, // str b16, [x15]
        0xb5fffecd, // cbnz x13, start
    });
    for (const auto& inst : block.instructions) {
        INFO("IR opcode=" << IR::GetNameOf(inst.GetOpcode()));
        REQUIRE(SupportedOperation(inst));
    }
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 11);
    std::size_t vec_reads = 0;
    std::size_t vec_writes = 0;
    for (auto& inst : block.instructions) {
        if (inst.GetOpcode() == IR::Opcode::A64ReadMemory8 ||
            inst.GetOpcode() == IR::Opcode::A64ReadMemory64 ||
            inst.GetOpcode() == IR::Opcode::A64ReadMemory32) {
            vec_reads += inst.GetArg(2).GetAccType() == IR::AccType::VEC;
        }
        if (inst.GetOpcode() == IR::Opcode::A64WriteMemory8 ||
            inst.GetOpcode() == IR::Opcode::A64WriteMemory64 ||
            inst.GetOpcode() == IR::Opcode::A64WriteMemory32) {
            vec_writes += inst.GetArg(3).GetAccType() == IR::AccType::VEC;
        }
    }
    REQUIRE(vec_reads == 3);
    REQUIRE(vec_writes == 3);
    auto rejected = MakeLoop(env, config, {
        0xfd400020, 0xfd000040, 0xbd400083, 0xbd0000a3,
        0xf9400107, 0xf9000127, 0x3940016a, 0x3900018a,
        0x3d4001d0, 0x3d0001f0, 0xb5fffecd,
    });
    auto vec_read = std::find_if(rejected.instructions.begin(), rejected.instructions.end(), [](const auto& inst) {
        return inst.GetOpcode() == IR::Opcode::A64ReadMemory64 &&
               inst.GetArg(2).GetAccType() == IR::AccType::VEC;
    });
    REQUIRE(vec_read != rejected.instructions.end());
    vec_read->SetArg(2, IR::Value{IR::AccType::VECSTREAM});
    REQUIRE_FALSE(SupportedOperations(rejected));

    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    for (std::uint64_t i = 0; i < 128; ++i) {
        env.modified_memory[0x1000 + i] = static_cast<std::uint8_t>(i * 43 + 17);
    }
    constexpr std::array addresses{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{0x1000},
        std::uint64_t{0x1003}, std::uint64_t{0x1078},
        std::numeric_limits<std::uint64_t>::max() - 3,
    };
    std::mt19937_64 random{0xa4b119};
    for (int trial = 0; trial < 240; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        state.reg[1] = addresses[trial % addresses.size()];
        state.reg[2] = addresses[(trial / 2) % addresses.size()];
        state.reg[4] = addresses[(trial / 3) % addresses.size()];
        state.reg[5] = addresses[(trial / 4) % addresses.size()];
        state.reg[8] = addresses[(trial / 5) % addresses.size()];
        state.reg[9] = addresses[(trial / 6) % addresses.size()];
        state.reg[11] = addresses[(trial / 7) % addresses.size()];
        state.reg[12] = addresses[(trial / 8) % addresses.size()];
        state.reg[14] = addresses[(trial / 9) % addresses.size()];
        state.reg[15] = addresses[(trial / 10) % addresses.size()];
        state.reg[13] = trial % 2;
        state.ticks = block.CycleCount();
        state.nzcv = random() & 0xf0000000;
        state.fpsr = random() & 0x0800001f;
        state.memory_context = &env;
        state.read_memory = ProbeMemoryRead;
        state.write_memory = ProbeMemoryWrite;
        env.code_mem_modified_by_guest = false;
        const auto initial = state;
        const auto initial_memory = env.modified_memory;
        probe.entry(&state);
        const auto probe_events = env.events;
        const auto probe_memory = env.modified_memory;
        const auto probe_code_modified = env.code_mem_modified_by_guest;
        env.events.clear();
        env.reads.clear();
        env.writes.clear();
        env.modified_memory = initial_memory;
        env.code_mem_modified_by_guest = false;
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(0);
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpsr == baseline.GetFpsr());
        REQUIRE(env.events == probe_events);
        REQUIRE(env.modified_memory == probe_memory);
        REQUIRE(env.code_mem_modified_by_guest == probe_code_modified);
        env.events.clear();
        env.reads.clear();
        env.writes.clear();
    }
}

TEST_CASE("A64: LLVM mapped scalar memory differential", "[a64][llvm-probe]") {
    constexpr std::array addresses{
        std::uint64_t{0x1000}, std::uint64_t{0x1003}, std::uint64_t{0x1ff8},
        std::uint64_t{0x1fff}, std::uint64_t{0x2000}, std::uint64_t{0},
        std::numeric_limits<std::uint64_t>::max() - 3,
    };
    const std::array programs{
        std::vector<std::uint32_t>{
            0xfd400020, 0xfd000040, 0xbd400083, 0xbd0000a3,
            0xf9400107, 0xf9000127, 0x3940016a, 0x3900018a,
            0x3d4001d0, 0x3d0001f0, 0xb5fffecd,
        },
        std::vector<std::uint32_t>{
            0x79400020, 0x79000040, 0x7d400083, 0x7d0000a3,
            0x4e1e1e30, 0x0e1e3e12, 0x4e0e1e93, 0x0e0e3e75,
            0x4e121ef6, 0x0e123ed8, 0xb5fffecd,
        },
        std::vector<std::uint32_t>{
            0x3dc00020, 0x3d800040, 0x0e617883, 0x3d800443,
            0xb5ffff89,
        },
    };
    std::mt19937_64 random{0xa4b120};
    for (std::size_t program = 0; program < programs.size(); ++program) {
        MappedProbeEnv env;
        A64::UserConfig config{};
        const auto block = MakeLoop(env, config, programs[program]);
        REQUIRE(SupportedOperations(block));
        REQUIRE(block.CycleCount() == programs[program].size());
        LLVMIntegerLoop probe{block, nullptr, true};
        A64::Jit baseline{config};
        for (int trial = 0; trial < 210; ++trial) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
            state.vector[4][0] = (std::uint64_t{std::bit_cast<std::uint32_t>(1.5f)} << 32) |
                                 std::bit_cast<std::uint32_t>(0.5f);
            for (auto& byte : env.mapped) byte = static_cast<std::uint8_t>(random());
            state.reg[1] = addresses[trial % addresses.size()];
            state.reg[2] = addresses[(trial / 2) % addresses.size()];
            state.reg[4] = addresses[(trial / 3) % addresses.size()];
            state.reg[5] = addresses[(trial / 4) % addresses.size()];
            state.reg[8] = addresses[(trial / 5) % addresses.size()];
            state.reg[9] = addresses[(trial / 6) % addresses.size()];
            state.reg[11] = addresses[(trial / 7) % addresses.size()];
            state.reg[12] = addresses[(trial / 8) % addresses.size()];
            state.reg[14] = addresses[(trial / 9) % addresses.size()];
            state.reg[15] = addresses[(trial / 10) % addresses.size()];
            if (trial == 3 || trial == 7) {
                const auto address = trial == 3 ? MappedProbeEnv::start + 8 : MappedProbeEnv::start + env.mapped.size();
                for (auto index : {1, 2, 4, 5, 8, 9, 11, 12, 14, 15}) state.reg[index] = address;
            }
            state.reg[13] = trial % 2;
            state.ticks = block.CycleCount();
            state.nzcv = random() & 0xf0000000;
            state.fpsr = random() & 0x0800001f;
            state.memory_context = &env;
            state.read_memory = ProbeMemoryRead;
            state.write_memory = ProbeMemoryWrite;
            state.read_memory128 = ProbeMemoryRead128;
            state.write_memory128 = ProbeMemoryWrite128;
            state.mapped_base = trial % 4 == 0 ? nullptr : env.mapped.data();
            state.mapped_start = MappedProbeEnv::start;
            state.mapped_size = trial % 4 == 1 ? 1 : env.mapped.size();
            const auto initial = state;
            const auto initial_mapped = env.mapped;
            const auto initial_memory = env.modified_memory;
            env.code_mem_modified_by_guest = false;
            probe.entry(&state);
            const auto probe_events = env.events;
            const auto probe_reads = env.reads;
            const auto probe_writes = env.writes;
            const auto probe_mapped = env.mapped;
            const auto probe_memory = env.modified_memory;
            const auto probe_code_modified = env.code_mem_modified_by_guest;
            const auto probe_mapped_reads = env.mapped_reads;
            const auto probe_mapped_writes = env.mapped_writes;
            env.events.clear();
            env.reads.clear();
            env.writes.clear();
            env.mapped = initial_mapped;
            env.modified_memory = initial_memory;
            env.code_mem_modified_by_guest = false;
            env.mapped_reads = 0;
            env.mapped_writes = 0;
            for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
            for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
            baseline.SetPC(0);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            baseline.SetFpcr(0);
            baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("program=" << program << " trial=" << trial);
            for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                INFO("register=" << reg);
                REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
            }
            for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
                INFO("vector=" << vec);
                REQUIRE(state.vector[vec] == baseline.GetVector(vec));
            }
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
            REQUIRE(state.fpsr == baseline.GetFpsr());
            REQUIRE(env.events == probe_events);
            REQUIRE(env.reads == probe_reads);
            REQUIRE(env.writes == probe_writes);
            REQUIRE(env.mapped == probe_mapped);
            REQUIRE(env.modified_memory == probe_memory);
            REQUIRE(env.code_mem_modified_by_guest == probe_code_modified);
            REQUIRE(env.mapped_reads >= probe_mapped_reads);
            REQUIRE(env.mapped_writes >= probe_mapped_writes);
            if (trial == 3 && program != 2) {
                REQUIRE(env.mapped_reads > probe_mapped_reads);
                REQUIRE(env.mapped_writes > probe_mapped_writes);
            }
            if (trial % 4 == 0 || trial == 7 || program == 2) {
                REQUIRE(env.mapped_reads == probe_mapped_reads);
                REQUIRE(env.mapped_writes == probe_mapped_writes);
            }
            env.events.clear();
            env.reads.clear();
            env.writes.clear();
            env.mapped_reads = 0;
            env.mapped_writes = 0;
        }
    }
}

TEST_CASE("A64: LLVM 32-bit NZCV differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x11001021, // add w1, w1, #4
        0x2a0103e0, // mov w0, w1
        0x6b01005f, // cmp w2, w1
        0x54000041, // b.ne +8
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(block.CycleCount() == 4);
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    std::mt19937_64 random{0x3241};
    constexpr std::array boundaries{
        std::uint32_t{0}, std::uint32_t{1}, std::uint32_t{0x7fffffff},
        std::uint32_t{0x80000000}, std::uint32_t{0xffffffff},
    };
    for (int i = 0; i < 300; ++i) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        state.reg[1] = i < 25 ? boundaries[i / 5] : random();
        state.reg[2] = i < 25 ? static_cast<std::uint32_t>(boundaries[i % 5] + 4) :
                       i % 2 == 0 ? static_cast<std::uint32_t>(state.reg[1] + 4) : random();
        state.nzcv = random() & 0xf0000000;
        state.ticks = 1 + i % 4;
        const auto initial = state;
        probe.entry(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
            baseline.SetRegister(reg, initial.reg[reg]);
        }
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("case=" << i << " budget=" << initial.ticks);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
    }
}

TEST_CASE("A64: LLVM condition flags differential", "[a64][llvm-probe]") {
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{3},
        std::uint64_t{0x7fffffffffffffff}, std::uint64_t{0x8000000000000000},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xc0ad17};
    for (unsigned condition = 0; condition < 16; ++condition) {
        A64TestEnv env;
        A64::UserConfig config{};
        auto block = MakeLoop(env, config, {0xeb01001f, 0x54000040 | condition}); // cmp x0, x1; b.cond +8
        REQUIRE(SupportedOperations(block));
        REQUIRE(std::holds_alternative<IR::Term::If>(block.terminal));
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        std::size_t taken = 0;
        std::size_t not_taken = 0;
        for (int i = 0; i < 80; ++i) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            state.reg[0] = i < 36 ? boundaries[i / 6] : random();
            state.reg[1] = i < 36 ? boundaries[i % 6] : random();
            state.nzcv = random() & 0xf0000000;
            state.ticks = block.CycleCount();
            const auto initial = state;
            probe.entry(&state);
            for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
                baseline.SetRegister(reg, initial.reg[reg]);
            }
            baseline.SetPC(0);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("condition=" << condition << " case=" << i);
            for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                INFO("register=" << reg);
                REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
            }
            REQUIRE(state.pc == baseline.GetPC());
            if (state.pc == 12) ++taken;
            else if (state.pc == 8) ++not_taken;
            else FAIL("Unexpected conditional branch target");
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
        }
        if (condition < 14) {
            REQUIRE(taken > 0);
            REQUIRE(not_taken > 0);
        } else {
            REQUIRE(taken == 80);
            REQUIRE(not_taken == 0);
        }
    }
}

TEST_CASE("A64: LLVM chained conditional NZCV differential", "[a64][llvm-probe]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0xfa420025, // ccmp x1, x2, #5, eq
        0xba47186a, // ccmn x3, #7, #10, ne
        0x7a454083, // ccmp w4, w5, #3, mi
        0x3a47a0cc, // ccmn w6, w7, #12, ge
        0x1a9f17e8, // cset w8, eq
        0xb5ffff69, // cbnz x9, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    REQUIRE(block.CycleCount() == 6);
    std::set<IR::Opcode> operations;
    for (const auto& inst : block.instructions) operations.insert(inst.GetOpcode());
    REQUIRE(operations.contains(IR::Opcode::NZCVFromPackedFlags));
    REQUIRE(operations.contains(IR::Opcode::ConditionalSelectNZCV));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    constexpr std::array boundaries{
        std::uint64_t{0}, std::uint64_t{1}, std::uint64_t{7},
        std::uint64_t{0x7fffffff}, std::uint64_t{0x80000000},
        std::uint64_t{0x7fffffffffffffffULL}, std::uint64_t{0x8000000000000000ULL},
        std::numeric_limits<std::uint64_t>::max(),
    };
    std::mt19937_64 random{0xcc0a0a};
    for (int trial = 0; trial < 512; ++trial) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
        if (trial < 256) {
            state.reg[1] = boundaries[trial % boundaries.size()];
            state.reg[2] = boundaries[(trial / 8) % boundaries.size()];
            state.reg[3] = boundaries[(trial / 16) % boundaries.size()];
            state.reg[4] = boundaries[(trial / 32) % boundaries.size()];
            state.reg[5] = boundaries[(trial / 4) % boundaries.size()];
            state.reg[6] = boundaries[(trial / 2) % boundaries.size()];
            state.reg[7] = boundaries[(trial / 64) % boundaries.size()];
        }
        state.reg[9] = trial % 2;
        state.nzcv = static_cast<std::uint64_t>(trial % 16) << 28;
        state.ticks = block.CycleCount() * (state.reg[9] ? 1 + trial % 3 : 1);
        state.fpcr = trial % 2 ? 0 : 1ULL << 24;
        state.fpsr = trial % 3 == 0 ? 1 : trial % 3 == 1 ? 0x10 : 0x08000000;
        const auto initial = state;
        probe.Run(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) baseline.SetRegister(reg, initial.reg[reg]);
        for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) baseline.SetVector(vec, initial.vector[vec]);
        baseline.SetPC(0);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
        baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("trial=" << trial << " initial_nzcv=" << initial.nzcv);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
            INFO("vector=" << vec);
            REQUIRE(state.vector[vec] == baseline.GetVector(vec));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        REQUIRE(state.fpcr == baseline.GetFpcr());
        REQUIRE(state.fpsr == baseline.GetFpsr());
    }
}

TEST_CASE("A64: LLVM Amberlith integer branch blocks", "[a64][llvm-probe][.amberlith]") {
    const char* path = std::getenv("EDEN_AMBERLITH_NRO");
    if (!path) {
        SKIP("Set EDEN_AMBERLITH_NRO to the locally supplied Amberlith 1.32.0 NRO");
    }
    std::ifstream file{path, std::ios::binary};
    REQUIRE(file.good());
    const std::vector<std::uint8_t> image{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
    REQUIRE(image.size() > 0x28);
    REQUIRE(std::string_view{reinterpret_cast<const char*>(image.data() + 0x10), 4} == "NRO0");
    auto word = [&](std::size_t address) -> std::uint32_t {
        return std::uint32_t{image[address]} | std::uint32_t{image[address + 1]} << 8 |
               std::uint32_t{image[address + 2]} << 16 | std::uint32_t{image[address + 3]} << 24;
    };
    REQUIRE(word(0x20) == 0);
    struct Case {
        std::uint64_t pc;
        std::vector<std::uint32_t> code;
    };
    const std::array cases{
        Case{0x801f1a88, {0x910043de, 0xeb1e027f, 0x54ffff21}},
        Case{0x801f3158, {0x110004c6, 0x910040a5, 0x6b06023f, 0x54fff721}},
        Case{0x801f93c0, {0x7100103f, 0x54000508}},
        Case{0x801f8708, {0x11000739, 0x91004318, 0x6b19005f, 0x54ffef28}},
        Case{0x801f0f88, {0xf1000d5f, 0x540000a0}},
        Case{0x801f7550, {0xeb1902bf, 0x5400006b}},
        Case{0x801f1e80, {0x11000673, 0x91004129, 0x6b16027f, 0x54fffb61}},
    };
    std::mt19937_64 random{0xa4b112};
    for (const auto& candidate : cases) {
        const auto offset = static_cast<std::size_t>(candidate.pc - 0x80171000);
        REQUIRE(offset + candidate.code.size() * 4 <= word(0x24));
        REQUIRE(offset + candidate.code.size() * 4 <= image.size());
        A64TestEnv env;
        env.code_mem_start_address = candidate.pc;
        for (std::size_t i = 0; i < candidate.code.size(); ++i) env.code_mem.push_back(word(offset + i * 4));
        REQUIRE(env.code_mem == candidate.code);
        A64::UserConfig config{};
        config.callbacks = &env;
        const A64::LocationDescriptor location{candidate.pc, {}};
        IR::Block block{location};
        A64::Translate(block, location, config);
        Optimization::Optimize(block, config, {});
        REQUIRE(block.CycleCount() == candidate.code.size());
        REQUIRE(SupportedOperations(block));
        const auto* branch = std::get_if<IR::Term::If>(&block.terminal);
        REQUIRE(branch);
        const auto* taken = std::get_if<IR::Term::LinkBlock>(&branch->then_);
        const auto* not_taken = std::get_if<IR::Term::LinkBlock>(&branch->else_);
        REQUIRE(taken);
        REQUIRE(not_taken);
        LLVMIntegerLoop probe{block};
        A64::Jit baseline{config};
        for (int i = 0; i < 120; ++i) {
            ProbeState state{};
            for (auto& reg : state.reg) reg = random();
            const bool take = i % 2 == 0;
            switch (candidate.pc) {
            case 0x801f1a88: state.reg[19] = state.reg[30] + 16 + take; break;
            case 0x801f3158: state.reg[17] = static_cast<std::uint32_t>(state.reg[6] + 1 + take); break;
            case 0x801f93c0: state.reg[1] = take ? 5 : 4; break;
            case 0x801f8708: state.reg[2] = static_cast<std::uint32_t>(state.reg[25] + 1 + take); break;
            case 0x801f0f88: state.reg[10] = take ? 3 : 4; break;
            case 0x801f7550: state.reg[21] = take ? 0x8000000000000000 : 0x7fffffffffffffff;
                                 state.reg[25] = 0; break;
            case 0x801f1e80: state.reg[22] = static_cast<std::uint32_t>(state.reg[19] + 1 + take); break;
            }
            state.pc = candidate.pc;
            state.nzcv = random() & 0xf0000000;
            state.ticks = block.CycleCount();
            const auto initial = state;
            probe.entry(&state);
            for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
                baseline.SetRegister(reg, initial.reg[reg]);
            }
            baseline.SetPC(candidate.pc);
            baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
            env.ticks_left = initial.ticks;
            baseline.Run();
            INFO("pc=" << candidate.pc << " case=" << i);
            for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                INFO("register=" << reg);
                REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
            }
            const auto expected = A64::LocationDescriptor{take ? taken->next : not_taken->next}.PC();
            REQUIRE(state.pc == expected);
            REQUIRE(state.pc == baseline.GetPC());
            REQUIRE(state.ticks == env.ticks_left);
            REQUIRE(state.nzcv == baseline.GetPstate());
        }
    }
}

TEST_CASE("A64: LLVM Amberlith hot block differential", "[a64][llvm-probe][.amberlith]") {
    const char* path = std::getenv("EDEN_AMBERLITH_NRO");
    if (!path) {
        SKIP("Set EDEN_AMBERLITH_NRO to the locally supplied Amberlith 1.32.0 NRO");
    }
    std::ifstream file{path, std::ios::binary};
    REQUIRE(file.good());
    const std::vector<std::uint8_t> image{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
    constexpr std::uint64_t load_base = 0x80171000;
    constexpr std::uint64_t guest_pc = 0x801f3148;
    const auto offset = static_cast<std::size_t>(guest_pc - load_base);
    REQUIRE(image.size() >= offset + 16);
    REQUIRE(std::string_view{reinterpret_cast<const char*>(image.data() + 0x10), 4} == "NRO0");
    auto word = [&](std::size_t address) -> std::uint32_t {
        return std::uint32_t{image[address]} | std::uint32_t{image[address + 1]} << 8 |
               std::uint32_t{image[address + 2]} << 16 | std::uint32_t{image[address + 3]} << 24;
    };
    REQUIRE(word(0x20) == 0); // This recorded image maps text from file offset zero.
    REQUIRE(offset + 16 <= word(0x24));

    A64TestEnv env;
    A64::UserConfig config{};
    config.callbacks = &env;
    env.code_mem_start_address = guest_pc;
    for (std::size_t i = 0; i < 4; ++i) {
        env.code_mem.push_back(word(offset + i * 4));
    }
    const std::vector<std::uint32_t> expected_code{0x91001021, 0x91004000, 0xeb01005f, 0x54fffb21};
    REQUIRE(env.code_mem == expected_code);
    const A64::LocationDescriptor location{guest_pc, {}};
    IR::Block block{location};
    A64::Translate(block, location, config);
    Optimization::Optimize(block, config, {});
    REQUIRE(block.CycleCount() == 4);
    REQUIRE(SupportedOperations(block));
    LLVMIntegerLoop probe{block};
    A64::Jit baseline{config};
    std::mt19937_64 random{0xa4b111};
    std::size_t taken = 0;
    std::size_t not_taken = 0;
    for (int i = 0; i < 400; ++i) {
        ProbeState state{};
        for (auto& reg : state.reg) reg = random();
        state.reg[1] = i % 2 == 0 ? state.reg[2] - 4 : state.reg[2] + 1;
        state.nzcv = random() & 0xf0000000;
        state.pc = guest_pc;
        state.ticks = 1 + i % 4;
        const auto initial = state;
        probe.entry(&state);
        for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
            baseline.SetRegister(reg, initial.reg[reg]);
        }
        baseline.SetPC(guest_pc);
        baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
        env.ticks_left = initial.ticks;
        baseline.Run();
        INFO("case=" << i << " budget=" << initial.ticks);
        for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
            INFO("register=" << reg);
            REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
        }
        REQUIRE(state.pc == baseline.GetPC());
        REQUIRE(state.ticks == env.ticks_left);
        REQUIRE(state.nzcv == baseline.GetPstate());
        if (state.pc == guest_pc + 16) {
            ++not_taken;
        } else {
            REQUIRE(state.pc == guest_pc - 0x90);
            ++taken;
        }
    }
    REQUIRE(taken > 0);
    REQUIRE(not_taken > 0);
}

TEST_CASE("A64: LLVM mapped memory loop benchmark", "[a64][llvm-probe][.benchmark]") {
    MappedProbeEnv env;
    env.record_memory = false;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0xf9400020, // ldr x0, [x1]
        0x91000400, // add x0, x0, #1
        0xf9000020, // str x0, [x1]
        0xb5ffffa2, // cbnz x2, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(block.CycleCount() == 4);
    LLVMIntegerLoop mapped{block, nullptr, true};
    LLVMIntegerLoop callback{block};
    std::cout << "LLVM mapped/callback preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(mapped.preparation_time).count() << "/"
              << std::chrono::duration<double, std::milli>(callback.preparation_time).count() << " ms\n";
    constexpr std::uint64_t iterations = 100'000;
    auto run_native = [&](LLVMIntegerLoop& probe) {
        env.mapped.fill(0);
        env.mapped_reads = 0;
        env.mapped_writes = 0;
        ProbeState state{};
        state.reg[1] = MappedProbeEnv::start + 8;
        state.reg[2] = 1;
        state.ticks = iterations * block.CycleCount();
        state.memory_context = &env;
        state.read_memory = ProbeMemoryRead;
        state.write_memory = ProbeMemoryWrite;
        state.mapped_base = env.mapped.data();
        state.mapped_start = MappedProbeEnv::start;
        state.mapped_size = env.mapped.size();
        probe.entry(&state);
        const auto reads = env.mapped_reads;
        const auto writes = env.mapped_writes;
        return std::array{state.reg[0], state.pc, state.ticks,
                          env.MemoryRead(MappedProbeEnv::start + 8, 8), reads, writes};
    };
    A64::Jit baseline{config};
    std::array<void*, 16> pages{};
    pages[MappedProbeEnv::start >> 12] = env.mapped.data();
    auto table_config = config;
    table_config.page_table = pages.data();
    table_config.page_table_address_space_bits = 16;
    table_config.absolute_offset_page_table = false;
    table_config.detect_misaligned_access_via_page_table = 16 | 32 | 64 | 128;
    table_config.only_detect_misalignment_via_page_table_on_page_boundary = true;
    A64::Jit table_baseline{table_config};
    auto run_baseline = [&](A64::Jit& jit) {
        env.mapped.fill(0);
        env.mapped_reads = 0;
        env.mapped_writes = 0;
        jit.SetRegister(1, MappedProbeEnv::start + 8);
        jit.SetRegister(2, 1);
        jit.SetPC(0);
        env.ticks_left = iterations * block.CycleCount();
        jit.Run();
        const auto reads = env.mapped_reads;
        const auto writes = env.mapped_writes;
        return std::array{jit.GetRegister(0), jit.GetPC(), env.ticks_left,
                          env.MemoryRead(MappedProbeEnv::start + 8, 8), reads, writes};
    };
    const std::array expected_direct{iterations, std::uint64_t{0}, std::uint64_t{0}, iterations,
                                     std::uint64_t{0}, std::uint64_t{0}};
    const std::array expected_callback{iterations, std::uint64_t{0}, std::uint64_t{0}, iterations,
                                       iterations, iterations};
    REQUIRE(run_native(mapped) == expected_direct);
    REQUIRE(run_native(callback) == expected_callback);
    REQUIRE(run_baseline(baseline) == expected_callback);
    REQUIRE(run_baseline(table_baseline) == expected_direct);
    BENCHMARK("LLVM mapped memory precompiled x64") {
        return run_native(mapped)[0];
    };
    BENCHMARK("LLVM callback memory precompiled x64") {
        return run_native(callback)[0];
    };
    BENCHMARK("Dynarmic fresh JIT plus first Run mapped callbacks") {
        A64::Jit fresh{config};
        return run_baseline(fresh)[0];
    };
    BENCHMARK("Dynarmic warmed x64 mapped callbacks") {
        return run_baseline(baseline)[0];
    };
    BENCHMARK("Dynarmic fresh JIT plus first Run page table") {
        A64::Jit fresh{table_config};
        return run_baseline(fresh)[0];
    };
    BENCHMARK("Dynarmic warmed x64 page table") {
        return run_baseline(table_baseline)[0];
    };
}

TEST_CASE("A64: LLVM integer loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {0x91000400, 0xb5ffffe1});
    LLVMIntegerLoop probe{block};
    std::cout << "LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count()
              << " ms\n";
    A64::Jit baseline{config};
    auto run_baseline = [&] {
        baseline.SetRegister(0, 0);
        baseline.SetRegister(1, 1);
        baseline.SetPC(0);
        env.ticks_left = 2'000'000;
        baseline.Run();
        return baseline.GetRegister(0);
    };
    REQUIRE(run_baseline() == 1'000'000);

    BENCHMARK("LLVM O2 trace") {
        ProbeState state{};
        state.reg[1] = 1;
        state.ticks = 2'000'000;
        probe.entry(&state);
        return state.reg[0];
    };
    BENCHMARK("Dynarmic fresh JIT plus first Run") {
        A64::Jit fresh{config};
        fresh.SetRegister(0, 0);
        fresh.SetRegister(1, 1);
        fresh.SetPC(0);
        env.ticks_left = 2'000'000;
        fresh.Run();
        return fresh.GetRegister(0);
    };
    BENCHMARK("Dynarmic warmed linked x64") {
        return run_baseline();
    };
}

TEST_CASE("A64: LLVM FP64 linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e612800, // fadd d0, d0, d1
        0xd1000442, // sub x2, x2, #1
        0xb5ffffc2, // cbnz x2, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP64 LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count()
              << " ms\n";
    constexpr std::uint64_t iterations = 1'000'000;
    constexpr auto increment = std::bit_cast<std::uint64_t>(1.5);
    constexpr auto expected = std::bit_cast<std::uint64_t>(1'500'000.0);
    A64::Jit baseline{config};
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(0, {0, 0});
        jit.SetVector(1, {increment, 0});
        jit.SetRegister(2, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * block.CycleCount();
        jit.Run();
        return jit.GetVector(0)[0];
    };
    REQUIRE(run_baseline(baseline) == expected);
    ProbeState checked{};
    checked.vector[1][0] = increment;
    checked.reg[2] = iterations;
    checked.ticks = iterations * block.CycleCount();
    probe.Run(&checked);
    REQUIRE(checked.vector[0][0] == expected);
    REQUIRE(checked.reg[2] == 0);
    REQUIRE(checked.ticks == 0);
    REQUIRE(checked.pc == block.CycleCount() * 4);

    BENCHMARK("LLVM O2 strict FP64 trace") {
        ProbeState state{};
        state.vector[1][0] = increment;
        state.reg[2] = iterations;
        state.ticks = iterations * block.CycleCount();
        probe.Run(&state);
        return state.vector[0][0];
    };
    BENCHMARK("Dynarmic fresh FP64 JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh);
    };
    BENCHMARK("Dynarmic warmed linked FP64 x64") {
        return run_baseline(baseline);
    };
}

TEST_CASE("A64: LLVM FP64 fused linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1f410800, // fmadd d0, d0, d1, d2
        0xd1000463, // sub x3, x3, #1
        0xb5ffffc3, // cbnz x3, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP64 fused LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count()
              << " ms\n";
    constexpr std::uint64_t iterations = 1'000'000;
    constexpr auto multiplicand = std::bit_cast<std::uint64_t>(1.0);
    constexpr auto addend = std::bit_cast<std::uint64_t>(1.5);
    constexpr auto expected = std::bit_cast<std::uint64_t>(1'500'000.0);
    A64::Jit baseline{config};
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(0, {0, 0});
        jit.SetVector(1, {multiplicand, 0});
        jit.SetVector(2, {addend, 0});
        jit.SetRegister(3, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * block.CycleCount();
        jit.Run();
        return jit.GetVector(0)[0];
    };
    REQUIRE(run_baseline(baseline) == expected);
    ProbeState checked{};
    checked.vector[1][0] = multiplicand;
    checked.vector[2][0] = addend;
    checked.reg[3] = iterations;
    checked.ticks = iterations * block.CycleCount();
    probe.Run(&checked);
    REQUIRE(checked.vector[0][0] == expected);
    REQUIRE(checked.reg[3] == 0);
    REQUIRE(checked.ticks == 0);
    REQUIRE(checked.pc == block.CycleCount() * 4);
    REQUIRE(checked.fpsr == baseline.GetFpsr());

    BENCHMARK("LLVM O2 strict FP64 fused trace") {
        ProbeState state{};
        state.vector[1][0] = multiplicand;
        state.vector[2][0] = addend;
        state.reg[3] = iterations;
        state.ticks = iterations * block.CycleCount();
        probe.Run(&state);
        return state.vector[0][0];
    };
    BENCHMARK("Dynarmic fresh fused JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh);
    };
    BENCHMARK("Dynarmic warmed linked fused x64") {
        return run_baseline(baseline);
    };
}

TEST_CASE("A64: LLVM FP64 divide linked loop benchmark", "[a64][llvm-probe][.benchmark]") {
    A64TestEnv env;
    A64::UserConfig config{};
    auto block = MakeLoop(env, config, {
        0x1e611800, // fdiv d0, d0, d1
        0xd1000442, // sub x2, x2, #1
        0xb5ffffc2, // cbnz x2, start
    });
    REQUIRE(SupportedOperations(block));
    REQUIRE(SupportedTerminal(block));
    LLVMIntegerLoop probe{block};
    std::cout << "FP64 divide LLVM preparation (outside benchmark): "
              << std::chrono::duration<double, std::milli>(probe.preparation_time).count()
              << " ms\n";
    constexpr std::uint64_t iterations = 1'000'000;
    constexpr auto numerator = std::bit_cast<std::uint64_t>(1.5);
    constexpr auto denominator = std::bit_cast<std::uint64_t>(1.0);
    A64::Jit baseline{config};
    auto run_baseline = [&](A64::Jit& jit) {
        jit.SetVector(0, {numerator, 0});
        jit.SetVector(1, {denominator, 0});
        jit.SetRegister(2, iterations);
        jit.SetPC(0);
        jit.SetFpcr(0);
        jit.SetFpsr(0);
        env.ticks_left = iterations * block.CycleCount();
        jit.Run();
        return jit.GetVector(0)[0];
    };
    REQUIRE(run_baseline(baseline) == numerator);
    ProbeState checked{};
    checked.vector[0][0] = numerator;
    checked.vector[1][0] = denominator;
    checked.reg[2] = iterations;
    checked.ticks = iterations * block.CycleCount();
    probe.Run(&checked);
    REQUIRE(checked.vector[0][0] == numerator);
    REQUIRE(checked.reg[2] == 0);
    REQUIRE(checked.ticks == 0);
    REQUIRE(checked.pc == block.CycleCount() * 4);
    REQUIRE(checked.fpsr == baseline.GetFpsr());

    BENCHMARK("LLVM O2 strict FP64 divide trace") {
        ProbeState state{};
        state.vector[0][0] = numerator;
        state.vector[1][0] = denominator;
        state.reg[2] = iterations;
        state.ticks = iterations * block.CycleCount();
        probe.Run(&state);
        return state.vector[0][0];
    };
    BENCHMARK("Dynarmic fresh divide JIT plus first Run") {
        A64::Jit fresh{config};
        return run_baseline(fresh);
    };
    BENCHMARK("Dynarmic warmed linked divide x64") {
        return run_baseline(baseline);
    };
}

TEST_CASE("A64: LLVM Amberlith optimized IR census", "[a64][llvm-probe][.amberlith]") {
    const char* nro_path = std::getenv("EDEN_AMBERLITH_NRO");
    const char* manifest_path = std::getenv("EDEN_AMBERLITH_IR_CANDIDATES");
    if (!nro_path || !manifest_path) {
        SKIP("Set EDEN_AMBERLITH_NRO and EDEN_AMBERLITH_IR_CANDIDATES to matching local inputs");
    }
    std::ifstream image_file{nro_path, std::ios::binary};
    std::ifstream manifest_file{manifest_path, std::ios::binary};
    REQUIRE(image_file.good());
    REQUIRE(manifest_file.good());
    const std::string manifest_bytes{std::istreambuf_iterator<char>{manifest_file},
                                     std::istreambuf_iterator<char>{}};
    REQUIRE(ManifestChecksum(manifest_bytes) == 0x121d239c1e9eede1ULL);
    std::istringstream manifest{manifest_bytes};
    const std::vector<std::uint8_t> image{std::istreambuf_iterator<char>{image_file},
                                          std::istreambuf_iterator<char>{}};
    REQUIRE(image.size() >= 0x28);
    REQUIRE(std::string_view{reinterpret_cast<const char*>(image.data() + 0x10), 4} == "NRO0");
    auto word = [&](std::size_t offset) -> std::uint32_t {
        return std::uint32_t{image[offset]} | std::uint32_t{image[offset + 1]} << 8 |
               std::uint32_t{image[offset + 2]} << 16 | std::uint32_t{image[offset + 3]} << 24;
    };
    const auto text_offset = word(0x20);
    const auto text_size = word(0x24);
    REQUIRE(text_size > 0);
    REQUIRE(std::uint64_t{text_offset} + text_size <= image.size());
    std::string magic;
    std::string base_text;
    std::uint32_t version = 0;
    std::uint64_t full_work = 0;
    std::uint32_t manifest_text_offset = 0;
    std::uint32_t manifest_text_size = 0;
    std::size_t count = 0;
    std::string profile_sha256;
    REQUIRE(static_cast<bool>(manifest >> magic >> version >> base_text >> full_work >>
                              manifest_text_offset >> manifest_text_size >> count >> profile_sha256));
    REQUIRE(magic == "EDEN_A64_IR_CANDIDATES");
    REQUIRE(version == 3);
    REQUIRE(profile_sha256 == "2f5f954589ec01fa7ab9efaaf96b1b5235bee283703672d0a35a959a49a54ef5");
    REQUIRE(full_work == 418216379757ULL); // Recorded profile, not a user-supplied denominator.
    REQUIRE(manifest_text_offset == text_offset);
    REQUIRE(manifest_text_size == text_size);
    REQUIRE(count == 1000);
    const auto load_base = std::stoull(base_text, nullptr, 0);
    REQUIRE(load_base == 0x80171000);
    struct Candidate {
        std::uint64_t pc;
        std::uint32_t cycles;
        std::uint64_t weight;
        A64::HotBlockCandidate identity;
    };
    std::vector<Candidate> candidates;
    std::set<std::uint64_t> seen_pcs;
    std::uint64_t previous_weight = std::numeric_limits<std::uint64_t>::max();
    for (std::size_t i = 0; i < count; ++i) {
        std::string pc_text;
        std::string descriptor;
        std::uint32_t cycles = 0;
        std::uint64_t executions = 0;
        REQUIRE(static_cast<bool>(manifest >> pc_text >> descriptor >> cycles >> executions));
        REQUIRE(descriptor == pc_text); // Only default A64 descriptors match this probe state.
        const auto pc = std::stoull(pc_text, nullptr, 0);
        REQUIRE(TextSpanFits(pc, load_base, text_offset, text_size, cycles));
        const auto relative = pc - load_base;
        REQUIRE(executions <= std::numeric_limits<std::uint64_t>::max() / cycles);
        const auto weight = executions * cycles;
        REQUIRE(weight <= previous_weight);
        REQUIRE(seen_pcs.insert(pc).second);
        previous_weight = weight;
        const auto offset = static_cast<std::size_t>(relative);
        std::vector<std::uint32_t> expected_words;
        for (std::uint32_t j = 0; j < cycles; ++j) {
            std::string expected_text;
            REQUIRE(static_cast<bool>(manifest >> expected_text));
            const auto expected = std::stoull(expected_text, nullptr, 0);
            REQUIRE(expected == word(offset + j * 4));
            expected_words.push_back(static_cast<std::uint32_t>(expected));
        }
        auto identity = A64::HotBlockCandidate::FromProfile(pc, std::stoull(descriptor, nullptr, 0),
                                                            load_base, text_offset, text_size,
                                                            std::move(expected_words));
        REQUIRE(identity);
        candidates.push_back({pc, cycles, weight, std::move(*identity)});
    }
    std::string trailing;
    REQUIRE_FALSE(static_cast<bool>(manifest >> trailing));
    REQUIRE(full_work > 0);

    std::shared_ptr<LLVMCompileSession> compile_session;
    std::vector<std::shared_ptr<LLVMIntegerLoop>> prepared;
    if (const char* batch = std::getenv("EDEN_AMBERLITH_PRECOMPILE_COUNT")) {
        const auto batch_count = std::stoull(batch);
        REQUIRE(batch_count <= candidates.size());
        const auto start = std::chrono::steady_clock::now();
        compile_session = std::make_shared<LLVMCompileSession>();
        for (std::size_t i = 0; i < batch_count; ++i) {
            const auto& candidate = candidates[i];
            RecordingA64TestEnv env;
            env.code_mem_start_address = load_base + candidate.identity.ImageOffset();
            const auto offset = static_cast<std::size_t>(candidate.identity.ImageOffset());
            for (std::size_t j = 0; j < candidate.cycles; ++j) {
                env.code_mem.push_back(word(offset + j * 4));
            }
            const auto location = candidate.identity.Validate(env, load_base);
            REQUIRE(location);
            A64::UserConfig config{};
            config.optimizations &= ~OptimizationFlag::BlockLinking;
            config.optimizations &= ~OptimizationFlag::FastDispatch;
            config.optimizations &= ~OptimizationFlag::ReturnStackBuffer;
            config.callbacks = &env;
            IR::Block block{*location};
            A64::Translate(block, *location, config);
            Optimization::Optimize(block, config, {});
            REQUIRE(block.CycleCount() == candidate.cycles);
            REQUIRE(SupportedOperations(block));
            REQUIRE(SupportedTerminal(block));
            prepared.emplace_back(std::make_shared<LLVMIntegerLoop>(block, compile_session.get()));
        }
        const auto elapsed = std::chrono::steady_clock::now() - start;
        std::cout << "Amberlith pre-run prepared=" << prepared.size() << " elapsed_ms="
                  << std::chrono::duration<double, std::milli>(elapsed).count() << '\n';
    }

    if (prepared.size() >= 3) {
        std::mt19937_64 bridge_random{0xa4b114};
        for (std::size_t rank = 0; rank < 3; ++rank) {
            const auto& candidate = candidates[rank];
            RecordingA64TestEnv env;
            env.code_mem_start_address = load_base + candidate.identity.ImageOffset();
            const auto offset = static_cast<std::size_t>(candidate.identity.ImageOffset());
            for (std::size_t i = 0; i < candidate.cycles; ++i) {
                env.code_mem.push_back(word(offset + i * 4));
            }
            for (std::uint64_t i = 0; i < 128; ++i) {
                env.modified_memory[0x1000 + i] = static_cast<std::uint8_t>(i * 37 + 11);
            }
            const auto location = candidate.identity.Validate(env, load_base);
            REQUIRE(location);
            A64::UserConfig config{};
            config.callbacks = &env;
            config.optimizations &= ~(OptimizationFlag::BlockLinking | OptimizationFlag::FastDispatch |
                                      OptimizationFlag::ReturnStackBuffer);
            IR::Block block{*location};
            A64::Translate(block, *location, config);
            Optimization::Optimize(block, config, {});
            REQUIRE(block.CycleCount() == candidate.cycles);
            REQUIRE(SupportedOperations(block));
            REQUIRE(SupportedTerminal(block));
            auto bridge = std::make_shared<PreparedProbeBridge>();
            bridge->session = compile_session;
            bridge->compiled = prepared[rank];
            bridge->memory = &env;
            auto blocks = std::make_shared<A64::PrecompiledBlockSet>();
            blocks->load_base = load_base;
            blocks->blocks.push_back({candidate.identity, ExecutePreparedProbe, bridge.get(), bridge});
            config.precompiled_blocks = blocks;
            A64::Jit tier{config};
            config.precompiled_blocks.reset();
            A64::Jit baseline{config};

            if (std::getenv("EDEN_AMBERLITH_BRIDGE_BENCH")) {
                struct BenchResult {
                    std::array<std::uint64_t, 31> regs{};
                    std::array<std::array<std::uint64_t, 2>, 32> vectors{};
                    std::uint64_t sp{};
                    std::uint64_t pc{};
                    std::uint32_t pstate{};
                    std::uint32_t fpcr{};
                    std::uint32_t fpsr{};
                    std::uint64_t ticks{};
                    decltype(env.modified_memory) memory;
                    std::vector<RecordingA64TestEnv::Event> events;
                    bool operator==(const BenchResult&) const = default;
                };
                std::array<std::uint64_t, 31> bench_regs{};
                for (std::size_t i = 0; i < bench_regs.size(); ++i) bench_regs[i] = 0x1000 + i * 4;
                const auto bench_memory = env.modified_memory;
                auto time_one_block = [&](A64::Jit& jit, BenchResult* result = nullptr) {
                    jit.SetRegisters(bench_regs);
                    jit.SetSP(0x1080);
                    jit.SetPC(location->PC());
                    jit.SetPstate(0);
                    jit.SetFpcr(0);
                    jit.SetFpsr(0);
                    for (std::size_t i = 0; i < 32; ++i) jit.SetVector(i, {0, 0});
                    env.ticks_left = candidate.cycles;
                    bridge->entries = 0;
                    const auto start = std::chrono::steady_clock::now();
                    const auto reason = jit.Run();
                    const auto elapsed = std::chrono::steady_clock::now() - start;
                    REQUIRE(!reason);
                    REQUIRE(env.ticks_left == 0);
                    if (&jit == &tier) REQUIRE(bridge->entries == 1);
                    if (result) {
                        result->regs = jit.GetRegisters();
                        for (std::size_t i = 0; i < 32; ++i) result->vectors[i] = jit.GetVector(i);
                        result->sp = jit.GetSP();
                        result->pc = jit.GetPC();
                        result->pstate = jit.GetPstate();
                        result->fpcr = jit.GetFpcr();
                        result->fpsr = jit.GetFpsr();
                        result->ticks = env.ticks_left;
                        result->memory = env.modified_memory;
                        result->events = env.events;
                    }
                    env.events.clear();
                    env.reads.clear();
                    env.writes.clear();
                    env.modified_memory = bench_memory;
                    return std::chrono::duration<double, std::nano>(elapsed).count();
                };
                // LLVM preparation preceded this timer; Dynarmic's first run compiles here.
                BenchResult prepared_result;
                BenchResult dynarmic_result;
                const double prepared_first_ns = time_one_block(tier, &prepared_result);
                const double dynarmic_first_ns = time_one_block(baseline, &dynarmic_result);
                REQUIRE(prepared_result == dynarmic_result);
                auto time_full_vector_copy = [&](BenchResult* result = nullptr) {
                    bridge->copy_all_vectors = true;
                    const auto elapsed = time_one_block(tier, result);
                    bridge->copy_all_vectors = false;
                    return elapsed;
                };
                BenchResult full_vector_result;
                time_full_vector_copy(&full_vector_result);
                REQUIRE(full_vector_result == prepared_result);
                auto time_native_entry = [&](BenchResult* result = nullptr) {
                    ProbeState state{};
                    state.reg = bench_regs;
                    state.sp = 0x1080;
                    state.pc = location->PC();
                    state.ticks = candidate.cycles;
                    state.memory_context = &env;
                    state.read_memory = ProbeMemoryRead;
                    state.write_memory = ProbeMemoryWrite;
                    state.read_memory128 = ProbeMemoryRead128;
                    state.write_memory128 = ProbeMemoryWrite128;
                    const auto start = std::chrono::steady_clock::now();
                    bridge->compiled->Run(&state);
                    const auto elapsed = std::chrono::steady_clock::now() - start;
                    REQUIRE(state.ticks == 0);
                    if (result) {
                        result->regs = state.reg;
                        result->vectors = state.vector;
                        result->sp = state.sp;
                        result->pc = state.pc;
                        result->pstate = static_cast<std::uint32_t>(state.nzcv);
                        result->fpcr = static_cast<std::uint32_t>(state.fpcr);
                        result->fpsr = static_cast<std::uint32_t>(state.fpsr);
                        result->ticks = state.ticks;
                        result->memory = env.modified_memory;
                        result->events = env.events;
                    }
                    env.events.clear();
                    env.reads.clear();
                    env.writes.clear();
                    env.modified_memory = bench_memory;
                    return std::chrono::duration<double, std::nano>(elapsed).count();
                };
                BenchResult native_result;
                time_native_entry(&native_result);
                REQUIRE(native_result == prepared_result);
                std::array<double, 7> prepared_samples{};
                std::array<double, 7> full_vector_samples{};
                std::array<double, 7> dynarmic_samples{};
                std::array<double, 7> native_samples{};
                for (std::size_t sample = 0; sample < prepared_samples.size(); ++sample) {
                    constexpr int repeats = 64;
                    for (int repeat = 0; repeat < repeats; ++repeat) {
                        if (sample % 2 == 0) {
                            prepared_samples[sample] += time_one_block(tier);
                            full_vector_samples[sample] += time_full_vector_copy();
                            dynarmic_samples[sample] += time_one_block(baseline);
                            native_samples[sample] += time_native_entry();
                        } else {
                            native_samples[sample] += time_native_entry();
                            dynarmic_samples[sample] += time_one_block(baseline);
                            full_vector_samples[sample] += time_full_vector_copy();
                            prepared_samples[sample] += time_one_block(tier);
                        }
                    }
                    prepared_samples[sample] /= repeats;
                    full_vector_samples[sample] /= repeats;
                    dynarmic_samples[sample] /= repeats;
                    native_samples[sample] /= repeats;
                }
                std::sort(prepared_samples.begin(), prepared_samples.end());
                std::sort(full_vector_samples.begin(), full_vector_samples.end());
                std::sort(dynarmic_samples.begin(), dynarmic_samples.end());
                std::sort(native_samples.begin(), native_samples.end());
                const auto recorded_events = prepared_result.events.size();
                env.record_memory = false;
                BenchResult prepared_light_result;
                BenchResult dynarmic_light_result;
                BenchResult native_light_result;
                time_one_block(tier, &prepared_light_result);
                time_one_block(baseline, &dynarmic_light_result);
                time_native_entry(&native_light_result);
                REQUIRE(prepared_light_result == dynarmic_light_result);
                REQUIRE(native_light_result == prepared_light_result);
                std::array<double, 7> prepared_light_samples{};
                std::array<double, 7> dynarmic_light_samples{};
                std::array<double, 7> native_light_samples{};
                for (std::size_t sample = 0; sample < prepared_light_samples.size(); ++sample) {
                    constexpr int repeats = 64;
                    for (int repeat = 0; repeat < repeats; ++repeat) {
                        if (sample % 2 == 0) {
                            prepared_light_samples[sample] += time_one_block(tier);
                            dynarmic_light_samples[sample] += time_one_block(baseline);
                            native_light_samples[sample] += time_native_entry();
                        } else {
                            native_light_samples[sample] += time_native_entry();
                            dynarmic_light_samples[sample] += time_one_block(baseline);
                            prepared_light_samples[sample] += time_one_block(tier);
                        }
                    }
                    prepared_light_samples[sample] /= repeats;
                    dynarmic_light_samples[sample] /= repeats;
                    native_light_samples[sample] /= repeats;
                }
                std::sort(prepared_light_samples.begin(), prepared_light_samples.end());
                std::sort(dynarmic_light_samples.begin(), dynarmic_light_samples.end());
                std::sort(native_light_samples.begin(), native_light_samples.end());
                env.record_memory = true;
                std::cout << "Amberlith bridge rank=" << rank
                          << " vector_reads=" << std::popcount(bridge->compiled->vector_reads)
                          << " vector_writes=" << std::popcount(bridge->compiled->vector_writes)
                          << " prepared_first_ns=" << prepared_first_ns
                          << " dynarmic_first_with_jit_ns=" << dynarmic_first_ns
                          << " prepared_warm_median_ns=" << prepared_samples[3]
                          << " full_vector_warm_median_ns=" << full_vector_samples[3]
                          << " dynarmic_warm_median_ns=" << dynarmic_samples[3]
                          << " native_entry_median_ns=" << native_samples[3]
                          << " recorded_events=" << recorded_events
                          << " prepared_light_median_ns=" << prepared_light_samples[3]
                          << " dynarmic_light_median_ns=" << dynarmic_light_samples[3]
                          << " native_light_median_ns=" << native_light_samples[3] << '\n';
            }

            for (int trial = 0; trial < 12; ++trial) {
                std::array<std::uint64_t, 31> regs{};
                for (auto& reg : regs) reg = trial % 3 == 0 ? 0x1000 + bridge_random() % 96 : bridge_random();
                std::array<std::array<std::uint64_t, 2>, 32> vectors{};
                for (auto& vec : vectors) for (auto& lane : vec) lane = bridge_random();
                const auto sp = trial % 3 == 0 ? 0x1000 + trial * 8 : bridge_random();
                const auto nzcv = static_cast<std::uint32_t>(bridge_random()) & 0xf0000000U;
                const auto fpsr = std::array<std::uint32_t, 3>{1, 0x10, 0x08000000}[trial % 3];
                auto initialize = [&](A64::Jit& jit) {
                    jit.SetRegisters(regs);
                    jit.SetSP(sp);
                    jit.SetPC(location->PC());
                    jit.SetPstate(nzcv);
                    jit.SetFpcr(0);
                    jit.SetFpsr(fpsr);
                    for (std::size_t i = 0; i < vectors.size(); ++i) jit.SetVector(i, vectors[i]);
                };
                const auto initial_memory = env.modified_memory;
                bridge->entries = 0;
                initialize(tier);
                env.ticks_left = candidate.cycles;
                REQUIRE(!tier.Run());
                const auto tier_ticks = env.ticks_left;
                const auto tier_events = env.events;
                const auto tier_memory = env.modified_memory;
                env.events.clear();
                env.reads.clear();
                env.writes.clear();
                env.modified_memory = initial_memory;
                initialize(baseline);
                env.ticks_left = candidate.cycles;
                REQUIRE(!baseline.Run());
                INFO("prepared bridge rank=" << rank << " trial=" << trial);
                REQUIRE(bridge->entries == 1);
                REQUIRE(tier.GetRegisters() == baseline.GetRegisters());
                REQUIRE(tier.GetSP() == baseline.GetSP());
                REQUIRE(tier.GetPC() == baseline.GetPC());
                REQUIRE(tier.GetPstate() == baseline.GetPstate());
                REQUIRE(tier.GetFpcr() == baseline.GetFpcr());
                REQUIRE(tier.GetFpsr() == baseline.GetFpsr());
                for (std::size_t i = 0; i < vectors.size(); ++i) {
                    INFO("vector=" << i);
                    REQUIRE(tier.GetVector(i) == baseline.GetVector(i));
                }
                REQUIRE(tier_ticks == env.ticks_left);
                REQUIRE(tier_events == env.events);
                REQUIRE(tier_memory == env.modified_memory);
                env.events.clear();
                env.reads.clear();
                env.writes.clear();
                env.modified_memory = initial_memory;
            }
        }
    }

    if (prepared.size() == candidates.size()) {
        struct CensusEnv : RecordingA64TestEnv {
            std::size_t compiles{};
            void CompileBegin() override { ++compiles; }
        } env;
        env.events.reserve(4096);
        env.reads.reserve(4096);
        env.writes.reserve(4096);
        env.modified_memory.reserve(8192);
        env.code_mem_start_address = load_base;
        REQUIRE(text_size % 4 == 0);
        env.code_mem.reserve(text_size / 4);
        for (std::size_t offset = 0; offset < text_size; offset += 4) {
            env.code_mem.push_back(word(offset));
        }
        for (std::uint64_t i = 0; i < 128; ++i) {
            env.modified_memory[0x1000 + i] = static_cast<std::uint8_t>(i * 37 + 11);
        }
        auto table = std::make_shared<A64::PrecompiledBlockSet>();
        table->load_base = load_base;
        std::vector<std::shared_ptr<PreparedProbeBridge>> bridges;
        for (std::size_t rank = 0; rank < candidates.size(); ++rank) {
            auto bridge = std::make_shared<PreparedProbeBridge>();
            bridge->session = compile_session;
            bridge->compiled = prepared[rank];
            bridge->memory = &env;
            table->blocks.push_back({candidates[rank].identity, ExecutePreparedProbe, bridge.get(), bridge});
            bridges.push_back(std::move(bridge));
        }
        A64::UserConfig config{};
        config.callbacks = &env;
        config.optimizations &= ~(OptimizationFlag::BlockLinking | OptimizationFlag::FastDispatch |
                                  OptimizationFlag::ReturnStackBuffer);
        config.precompiled_blocks = table;
        A64::Jit tier{config};
        config.precompiled_blocks.reset();
        A64::Jit baseline{config};
        std::mt19937_64 dispatch_random{0xa4b115};
        std::size_t dispatched = 0;
        for (std::size_t rank = 0; rank < candidates.size(); ++rank) {
            const auto& candidate = candidates[rank];
            std::array<std::uint64_t, 31> regs{};
            for (auto& reg : regs) {
                reg = rank % 3 == 0 ? 0x1000 + dispatch_random() % 96 :
                      dispatch_random() & 0x0000fffffffffffcULL;
            }
            std::array<std::array<std::uint64_t, 2>, 32> vectors{};
            for (auto& vec : vectors) for (auto& lane : vec) lane = dispatch_random();
            const auto sp = rank % 3 == 0 ? 0x1000 + rank % 96 : dispatch_random();
            const auto nzcv = static_cast<std::uint32_t>(dispatch_random()) & 0xf0000000U;
            const auto fpsr = std::array<std::uint32_t, 3>{1, 0x10, 0x08000000}[rank % 3];
            auto initialize = [&](A64::Jit& jit) {
                jit.SetRegisters(regs);
                jit.SetSP(sp);
                jit.SetPC(candidate.pc);
                jit.SetPstate(nzcv);
                jit.SetFpcr(0);
                jit.SetFpsr(fpsr);
                for (std::size_t i = 0; i < vectors.size(); ++i) jit.SetVector(i, vectors[i]);
            };
            const auto initial_memory = env.modified_memory;
            env.code_mem_modified_by_guest = false;
            initialize(tier);
            env.ticks_left = candidate.cycles;
            REQUIRE(!tier.Run());
            const auto tier_ticks = env.ticks_left;
            const auto tier_events = env.events;
            const auto tier_memory = env.modified_memory;
            const auto tier_code_modified = env.code_mem_modified_by_guest;
            env.events.clear();
            env.reads.clear();
            env.writes.clear();
            env.modified_memory = initial_memory;
            env.code_mem_modified_by_guest = false;
            initialize(baseline);
            env.ticks_left = candidate.cycles;
            REQUIRE(!baseline.Run());
            INFO("batch dispatcher rank=" << rank << " pc=" << candidate.pc);
            REQUIRE(bridges[rank]->entries == 1);
            ++dispatched;
            REQUIRE(tier.GetRegisters() == baseline.GetRegisters());
            REQUIRE(tier.GetSP() == baseline.GetSP());
            REQUIRE(tier.GetPC() == baseline.GetPC());
            REQUIRE(tier.GetPstate() == baseline.GetPstate());
            REQUIRE(tier.GetFpcr() == baseline.GetFpcr());
            REQUIRE(tier.GetFpsr() == baseline.GetFpsr());
            for (std::size_t i = 0; i < vectors.size(); ++i) {
                INFO("vector=" << i);
                REQUIRE(tier.GetVector(i) == baseline.GetVector(i));
            }
            REQUIRE(tier_ticks == env.ticks_left);
            REQUIRE(tier_events == env.events);
            REQUIRE(tier_memory == env.modified_memory);
            REQUIRE(tier_code_modified == env.code_mem_modified_by_guest);
            env.events.clear();
            env.reads.clear();
            env.writes.clear();
            env.modified_memory = initial_memory;
        }
        REQUIRE(dispatched == 1000);
        std::cout << "Amberlith prepared dispatcher entries=" << dispatched << '\n';

        for (auto& bridge : bridges) bridge->entries = 0;
        std::mt19937_64 mixed_random{0xa4b116};
        std::size_t distinct_prepared_followups = 0;
        std::size_t compiled_fallback_followups = 0;
        std::size_t unclassified_followups = 0;
        for (std::size_t rank = 0; rank < candidates.size() &&
                                   (distinct_prepared_followups < 10 || compiled_fallback_followups < 10); ++rank) {
            const auto& candidate = candidates[rank];
            std::array<std::uint64_t, 31> regs{};
            for (auto& reg : regs) reg = 0x1000 + mixed_random() % 96;
            std::array<std::array<std::uint64_t, 2>, 32> vectors{};
            for (auto& vec : vectors) for (auto& lane : vec) lane = mixed_random();
            const auto nzcv = static_cast<std::uint32_t>(mixed_random()) & 0xf0000000U;
            auto initialize = [&](A64::Jit& jit) {
                jit.SetRegisters(regs);
                jit.SetSP(0x1040);
                jit.SetPC(candidate.pc);
                jit.SetPstate(nzcv);
                jit.SetFpcr(0);
                jit.SetFpsr(0);
                for (std::size_t i = 0; i < vectors.size(); ++i) jit.SetVector(i, vectors[i]);
            };
            const auto initial_memory = env.modified_memory;
            const auto before_entries = std::accumulate(bridges.begin(), bridges.end(), std::size_t{0},
                [](std::size_t total, const auto& bridge) { return total + bridge->entries; });
            std::vector<std::size_t> entry_counts;
            entry_counts.reserve(bridges.size());
            for (const auto& bridge : bridges) entry_counts.push_back(bridge->entries);
            const auto before_compiles = env.compiles;
            env.code_mem_modified_by_guest = false;
            initialize(tier);
            env.ticks_left = candidate.cycles + 1;
            const auto tier_reason = tier.Run();
            const auto tier_ticks = env.ticks_left;
            const auto tier_events = env.events;
            const auto tier_memory = env.modified_memory;
            const auto tier_code_modified = env.code_mem_modified_by_guest;
            const auto after_entries = std::accumulate(bridges.begin(), bridges.end(), std::size_t{0},
                [](std::size_t total, const auto& bridge) { return total + bridge->entries; });
            const auto compiled_fallback = env.compiles > before_compiles;
            bool distinct_prepared = false;
            for (std::size_t i = 0; i < bridges.size(); ++i) {
                if (i != rank && bridges[i]->entries > entry_counts[i]) distinct_prepared = true;
            }
            env.events.clear();
            env.reads.clear();
            env.writes.clear();
            env.modified_memory = initial_memory;
            env.code_mem_modified_by_guest = false;
            initialize(baseline);
            env.ticks_left = candidate.cycles + 1;
            const auto baseline_reason = baseline.Run();
            INFO("mixed dispatcher rank=" << rank << " pc=" << candidate.pc);
            REQUIRE(tier_reason == baseline_reason);
            REQUIRE(after_entries > before_entries);
            REQUIRE(bridges[rank]->entries > entry_counts[rank]);
            REQUIRE(tier_ticks == 0);
            REQUIRE(tier.GetRegisters() == baseline.GetRegisters());
            REQUIRE(tier.GetSP() == baseline.GetSP());
            REQUIRE(tier.GetPC() == baseline.GetPC());
            REQUIRE(tier.GetPstate() == baseline.GetPstate());
            REQUIRE(tier.GetFpcr() == baseline.GetFpcr());
            REQUIRE(tier.GetFpsr() == baseline.GetFpsr());
            for (std::size_t i = 0; i < vectors.size(); ++i) {
                INFO("vector=" << i);
                REQUIRE(tier.GetVector(i) == baseline.GetVector(i));
            }
            REQUIRE(tier_ticks == env.ticks_left);
            REQUIRE(tier_events == env.events);
            REQUIRE(tier_memory == env.modified_memory);
            REQUIRE(tier_code_modified == env.code_mem_modified_by_guest);
            if (distinct_prepared) ++distinct_prepared_followups;
            if (compiled_fallback) ++compiled_fallback_followups;
            if (!distinct_prepared && !compiled_fallback) ++unclassified_followups;
            env.events.clear();
            env.reads.clear();
            env.writes.clear();
            env.modified_memory = initial_memory;
        }
        REQUIRE(distinct_prepared_followups >= 10);
        REQUIRE(compiled_fallback_followups >= 10);
        std::cout << "Amberlith mixed dispatcher distinct_prepared=" << distinct_prepared_followups
                  << " compiled_fallback=" << compiled_fallback_followups
                  << " unclassified=" << unclassified_followups << '\n';
    }

    std::uint64_t selected_work = 0;
    std::uint64_t eligible_work = 0;
    std::size_t eligible_count = 0;
    std::size_t span_mismatches = 0;
    std::map<std::string, std::uint64_t> blockers;
    std::map<std::string, std::pair<std::size_t, std::uint64_t>> near_misses;
    std::vector<std::uint64_t> eligible_pcs;
    std::mt19937_64 random{0xa4b113};
    for (std::size_t index = 0; index < 1003; ++index) {
        const bool relocated = index >= 1000;
        const auto& candidate = candidates[index % 1000];
        if (!relocated) selected_work += candidate.weight;
        RecordingA64TestEnv env;
        const std::uint64_t actual_base = relocated ? 0x90171000 : load_base;
        env.code_mem_start_address = actual_base + candidate.identity.ImageOffset();
        for (std::uint64_t i = 0; i < 128; ++i) {
            env.modified_memory[0x1000 + i] = static_cast<std::uint8_t>(i * 37 + 11);
        }
        const auto offset = static_cast<std::size_t>(candidate.pc - load_base);
        for (std::size_t i = 0; i < candidate.cycles; ++i) {
            env.code_mem.push_back(word(offset + i * 4));
        }
        const auto verified_location = candidate.identity.Validate(env, actual_base);
        REQUIRE(verified_location);
        REQUIRE(verified_location->PC() == env.code_mem_start_address);
        A64::UserConfig config{};
        config.optimizations &= ~OptimizationFlag::BlockLinking;
        config.optimizations &= ~OptimizationFlag::FastDispatch;
        config.optimizations &= ~OptimizationFlag::ReturnStackBuffer;
        config.callbacks = &env;
        const A64::LocationDescriptor location = *verified_location;
        IR::Block block{location};
        A64::Translate(block, location, config);
        Optimization::Optimize(block, config, {});
        if (block.CycleCount() != candidate.cycles) {
            ++span_mismatches;
            continue;
        }
        if (const char* inspect = std::getenv("EDEN_AMBERLITH_IR_INSPECT_OPCODE")) {
            for (const auto& inst : block.instructions) {
                if (std::string_view{inspect} != IR::GetNameOf(inst.GetOpcode())) continue;
                std::cout << "IR inspect rank=" << index << " pc=0x" << std::hex << candidate.pc
                          << std::dec << " work=" << candidate.weight;
                for (std::size_t arg = 0; arg < inst.NumArgs(); ++arg) {
                    std::cout << " arg" << arg << '=';
                    const auto value = inst.GetArg(arg);
                    if (!value.IsImmediate()) {
                        std::cout << "dynamic";
                    } else {
                        switch (value.GetType()) {
                        case IR::Type::U1:
                        case IR::Type::U8:
                        case IR::Type::U16:
                        case IR::Type::U32:
                        case IR::Type::U64:
                            std::cout << value.GetImmediateAsU64();
                            break;
                        case IR::Type::AccType:
                            std::cout << "AccType(" << static_cast<unsigned>(value.GetAccType()) << ')';
                            break;
                        default:
                            std::cout << IR::GetNameOf(value.GetType());
                            break;
                        }
                    }
                }
                std::cout << '\n';
            }
        }
        std::set<std::string> missing;
        for (const auto& inst : block.instructions) {
            if (!SupportedOperation(inst))
                missing.emplace(IR::GetNameOf(inst.GetOpcode()));
        }
        if (!SupportedTerminal(block)) {
            const auto& terminal = block.terminal;
            const char* kind = "Other";
            if (std::holds_alternative<IR::Term::CheckBit>(terminal)) kind = "CheckBit";
            if (std::holds_alternative<IR::Term::If>(terminal)) kind = "If";
            if (std::holds_alternative<IR::Term::CheckHalt>(terminal)) kind = "CheckHalt";
            if (const auto* leaf = std::get_if<IR::Term::LeafTerminal>(&terminal)) {
                if (std::holds_alternative<IR::Term::ReturnToDispatch>(*leaf)) kind = "ReturnToDispatch";
                if (std::holds_alternative<IR::Term::PopRSBHint>(*leaf)) kind = "PopRSBHint";
                if (std::holds_alternative<IR::Term::FastDispatchHint>(*leaf)) kind = "FastDispatchHint";
                if (std::holds_alternative<std::monostate>(*leaf)) kind = "EmptyLeaf";
            }
            missing.emplace(std::string{"terminal/"} + kind);
        }
        if (missing.empty()) {
            std::unique_ptr<LLVMIntegerLoop> transient;
            const LLVMIntegerLoop* probe = nullptr;
            if (index < prepared.size()) {
                probe = prepared[index].get();
            } else {
                transient = std::make_unique<LLVMIntegerLoop>(block);
                probe = transient.get();
            }
            A64::Jit baseline{config};
            const auto* leaf = std::get_if<IR::Term::LeafTerminal>(&block.terminal);
            const bool indirect = leaf &&
                (std::holds_alternative<IR::Term::FastDispatchHint>(*leaf) ||
                 std::holds_alternative<IR::Term::PopRSBHint>(*leaf));
            for (int trial = 0; trial < 24; ++trial) {
                ProbeState state{};
                for (auto& reg : state.reg) reg = random();
                if (trial % 3 == 0) {
                    for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                        state.reg[reg] = 0x1000 + (trial + reg * 3) % 96;
                    }
                } else {
                    state.reg[trial % state.reg.size()] = trial % 3 == 1 ? 0 :
                        std::numeric_limits<std::uint64_t>::max();
                }
                if (indirect) {
                    for (auto& reg : state.reg) reg &= 0x0000fffffffffffcULL;
                }
                state.pc = location.PC();
                state.ticks = block.CycleCount();
                state.nzcv = random() & 0xf0000000;
                state.sp = trial % 3 == 0 ? 0x1000 + trial * 8 : random();
                for (auto& vec : state.vector) for (auto& lane : vec) lane = random();
                state.fpcr = 0;
                state.fpsr = trial % 3 == 0 ? 1 : trial % 3 == 1 ? 0x10 : 0x08000000;
                state.memory_context = &env;
                state.read_memory = ProbeMemoryRead;
                state.write_memory = ProbeMemoryWrite;
                state.read_memory128 = ProbeMemoryRead128;
                state.write_memory128 = ProbeMemoryWrite128;
                env.code_mem_modified_by_guest = false;
                const auto initial = state;
                const auto initial_memory = env.modified_memory;
                const auto initial_code_modified = env.code_mem_modified_by_guest;
                probe->Run(&state);
                const auto probe_events = env.events;
                const auto probe_reads = env.reads;
                const auto probe_writes = env.writes;
                const auto probe_memory = env.modified_memory;
                const auto probe_code_modified = env.code_mem_modified_by_guest;
                env.events.clear();
                env.reads.clear();
                env.writes.clear();
                env.modified_memory = initial_memory;
                env.code_mem_modified_by_guest = initial_code_modified;
                for (std::size_t reg = 0; reg < initial.reg.size(); ++reg) {
                    baseline.SetRegister(reg, initial.reg[reg]);
                }
                baseline.SetPC(initial.pc);
                baseline.SetPstate(static_cast<std::uint32_t>(initial.nzcv));
                baseline.SetSP(initial.sp);
                baseline.SetFpcr(static_cast<std::uint32_t>(initial.fpcr));
                baseline.SetFpsr(static_cast<std::uint32_t>(initial.fpsr));
                for (std::size_t vec = 0; vec < initial.vector.size(); ++vec) {
                    baseline.SetVector(vec, initial.vector[vec]);
                }
                env.ticks_left = initial.ticks;
                baseline.Run();
                INFO("pc=" << location.PC() << " rank=" << index << " trial=" << trial);
                for (std::size_t reg = 0; reg < state.reg.size(); ++reg) {
                    INFO("register=" << reg);
                    REQUIRE(state.reg[reg] == baseline.GetRegister(reg));
                }
                REQUIRE(state.pc == baseline.GetPC());
                REQUIRE(state.ticks == env.ticks_left);
                REQUIRE(state.nzcv == baseline.GetPstate());
                REQUIRE(state.sp == baseline.GetSP());
                REQUIRE(state.fpcr == baseline.GetFpcr());
                REQUIRE(state.fpsr == baseline.GetFpsr());
                for (std::size_t vec = 0; vec < state.vector.size(); ++vec) {
                    INFO("vector=" << vec);
                    REQUIRE(state.vector[vec] == baseline.GetVector(vec));
                }
                REQUIRE(env.events == probe_events);
                REQUIRE(env.reads == probe_reads);
                REQUIRE(env.writes == probe_writes);
                REQUIRE(env.code_mem_modified_by_guest == probe_code_modified);
                REQUIRE(env.modified_memory.size() == probe_memory.size());
                for (const auto& [address, value] : probe_memory) {
                    const auto found = env.modified_memory.find(address);
                    REQUIRE(found != env.modified_memory.end());
                    REQUIRE(found->second == value);
                }
                env.events.clear();
                env.reads.clear();
                env.writes.clear();
            }
            if (!relocated) {
                ++eligible_count;
                eligible_work += candidate.weight;
                eligible_pcs.push_back(candidate.pc);
            }
        } else {
            for (const auto& name : missing)
                blockers[name] += candidate.weight;
            if (missing.size() <= 2) {
                std::string group;
                for (const auto& name : missing) {
                    if (!group.empty()) group += " + ";
                    group += name;
                }
                auto& [count, weight] = near_misses[group];
                ++count;
                weight += candidate.weight;
            }
        }
    }
    std::vector<std::pair<std::string, std::uint64_t>> ordered{blockers.begin(), blockers.end()};
    std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) {
        return a.second != b.second ? a.second > b.second : a.first < b.first;
    });
    auto percent = [&](std::uint64_t weight) { return 100.0 * static_cast<double>(weight) / full_work; };
    std::cout << "Amberlith optimized IR census: selected=" << selected_work << " ("
              << percent(selected_work) << "%), eligible=" << eligible_count << "/1000, work="
              << eligible_work << " (" << percent(eligible_work) << "%), span mismatches="
              << span_mismatches << "\n";
    for (std::size_t i = 0; i < std::min<std::size_t>(20, ordered.size()); ++i) {
        std::cout << "  blocker " << ordered[i].first << ": " << percent(ordered[i].second)
                  << "% of full guest-work proxy\n";
    }
    std::vector<std::pair<std::string, std::pair<std::size_t, std::uint64_t>>> near_ordered{
        near_misses.begin(), near_misses.end()};
    std::sort(near_ordered.begin(), near_ordered.end(), [](const auto& a, const auto& b) {
        return a.second.second != b.second.second ? a.second.second > b.second.second : a.first < b.first;
    });
    for (std::size_t i = 0; i < std::min<std::size_t>(12, near_ordered.size()); ++i) {
        std::cout << "  near miss " << near_ordered[i].first << ": " << near_ordered[i].second.first
                  << " blocks, " << percent(near_ordered[i].second.second) << "% of full guest-work proxy\n";
    }
    std::cout << "  first eligible PCs:";
    for (std::size_t i = 0; i < std::min<std::size_t>(12, eligible_pcs.size()); ++i)
        std::cout << " 0x" << std::hex << eligible_pcs[i] << std::dec;
    std::cout << "\n";
    REQUIRE(span_mismatches == 0);
    REQUIRE(selected_work == 415522334812ULL); // Exact top-1,000 weight in the pinned profile.
}
