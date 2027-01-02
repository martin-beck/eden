// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <Windows.h>
#include <bcrypt.h>
#include <llvm-c/TargetMachine.h>

#include "dynarmic/backend/x64/aot_batch_fixture.h"
#include "dynarmic/backend/x64/llvm_hot_tier.h"
#include "dynarmic/tests/A64/testenv.h"

#ifndef DYNARMIC_LLVM_AOT_PILOT_TEST
#error "Batch emitter must share LLVMIntegerLoop layout with the test build"
#endif

namespace {
namespace Batch = Dynarmic::A64::HotTier::BatchPilot;

std::array<std::uint8_t, 32> CodeHash(const Batch::Spec& spec) {
    std::array<std::uint8_t, 16> bytes{};
    for (std::size_t i = 0; i < spec.count; ++i) {
        for (std::size_t byte = 0; byte < 4; ++byte) {
            bytes[i * 4 + byte] = static_cast<std::uint8_t>(spec.words[i] >> (byte * 8));
        }
    }
    std::array<std::uint8_t, 32> hash{};
    if (BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, bytes.data(), spec.count * 4,
                   hash.data(), static_cast<ULONG>(hash.size())) < 0) {
        throw std::runtime_error{"Cannot hash A64 code bytes"};
    }
    return hash;
}

std::uint64_t Parse(std::string_view text) {
    std::size_t end{};
    const auto value = std::stoull(std::string{text}, &end, 0);
    if (end != text.size()) throw std::runtime_error{"Invalid manifest number"};
    return value;
}

void CheckManifest(const std::filesystem::path& path) {
    if (!path.is_absolute()) throw std::runtime_error{"Manifest path must be absolute"};
    std::ifstream input{path, std::ios::binary};
    if (!input) throw std::runtime_error{"Cannot read pinned manifest"};
    const std::string bytes{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
    if (bytes.size() > 2 * 1024 * 1024 || ManifestChecksum(bytes) != Batch::manifest_fnv) {
        throw std::runtime_error{"Pinned manifest identity mismatch"};
    }
    static constexpr std::array<std::uint8_t, 32> expected_sha{
        0xca, 0xbb, 0xe5, 0xc1, 0x17, 0xde, 0xcd, 0xd2,
        0xfd, 0x18, 0xf6, 0xdd, 0x47, 0x06, 0xd2, 0x56,
        0xd2, 0xe6, 0x80, 0xf3, 0x14, 0xff, 0x45, 0x96,
        0x44, 0x81, 0xa1, 0xb6, 0xfb, 0xc3, 0x22, 0x1d,
    };
    std::array<std::uint8_t, 32> actual_sha{};
    if (BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0,
                   const_cast<std::uint8_t*>(reinterpret_cast<const std::uint8_t*>(bytes.data())),
                   static_cast<ULONG>(bytes.size()),
                   actual_sha.data(), static_cast<ULONG>(actual_sha.size())) < 0 ||
        actual_sha != expected_sha) {
        throw std::runtime_error{"Pinned manifest SHA-256 mismatch"};
    }
    std::istringstream rows{bytes};
    std::string line;
    if (!std::getline(rows, line) ||
        line != "EDEN_A64_IR_CANDIDATES 3 0x80171000 418216379757 0 2150400 10000 "
                "2f5f954589ec01fa7ab9efaaf96b1b5235bee283703672d0a35a959a49a54ef5") {
        throw std::runtime_error{"Pinned manifest header mismatch"};
    }
    std::size_t selected{};
    for (std::size_t rank = 1; rank <= 10000; ++rank) {
        if (!std::getline(rows, line)) throw std::runtime_error{"Missing manifest row"};
        if (selected == Batch::blocks.size() || rank != Batch::blocks[selected].rank) continue;
        const auto& spec = Batch::blocks[selected++];
        std::istringstream row{line};
        std::string pc, descriptor, cycles, executions, word, trailing;
        if (!(row >> pc >> descriptor >> cycles >> executions) ||
            Parse(pc) != spec.pc || Parse(descriptor) != spec.pc ||
            Parse(cycles) != spec.count || Parse(executions) != spec.executions) {
            throw std::runtime_error{"Pinned row identity mismatch"};
        }
        for (std::size_t i = 0; i < spec.count; ++i) {
            if (!(row >> word) || Parse(word) != spec.words[i]) {
                throw std::runtime_error{"Pinned A64 bytes mismatch"};
            }
        }
        if (row >> trailing) throw std::runtime_error{"Unexpected pinned A64 word"};
    }
    if (selected != Batch::blocks.size() || std::getline(rows, line)) {
        throw std::runtime_error{"Pinned row count mismatch"};
    }
}

bool PureInteger(const Dynarmic::IR::Block& block) {
    using Dynarmic::IR::Opcode;
    for (const auto& inst : block.instructions) {
        switch (inst.GetOpcode()) {
        case Opcode::A64GetX: case Opcode::A64SetX:
        case Opcode::A64GetW: case Opcode::A64SetW:
        case Opcode::A64GetSP: case Opcode::A64SetSP:
        case Opcode::A64SetNZCV: case Opcode::A64SetCheckBit:
        case Opcode::GetNZCVFromOp: case Opcode::PushRSB:
        case Opcode::Add32: case Opcode::Add64:
        case Opcode::Sub32: case Opcode::Sub64:
        case Opcode::ZeroExtendWordToLong: case Opcode::LeastSignificantWord:
        case Opcode::IsZero32: case Opcode::IsZero64:
        case Opcode::And32: case Opcode::And64:
            break;
        default:
            return false;
        }
    }
    return true;
}

struct Output {
    std::string path;
    const Batch::Spec* spec{};
    bool emitted{};
};

void EmitObject(LLVMModuleRef module, void* opaque) {
    auto& output = *static_cast<Output*>(opaque);
    LLVMTargetRef target{};
    char* error{};
    if (LLVMGetTargetFromTriple(LLVMGetTarget(module), &target, &error)) {
        const std::string message{error};
        LLVMDisposeMessage(error);
        throw std::runtime_error{message};
    }
    auto* machine = LLVMCreateTargetMachine(target, LLVMGetTarget(module), "x86-64", "",
                                             LLVMCodeGenLevelDefault, LLVMRelocPIC, LLVMCodeModelDefault);
    if (!machine) throw std::runtime_error{"Cannot create x64 target machine"};
    auto* copy = LLVMCloneModule(module);
    auto* entry = LLVMGetNamedFunction(copy, "a64_integer_loop");
    if (!entry) throw std::runtime_error{"Missing A64 entry"};
    LLVMSetValueName2(entry, output.spec->entry, std::string_view{output.spec->entry}.size());
    Batch::Metadata values{Batch::magic, Batch::version, Batch::base, output.spec->pc,
                           output.spec->rank, output.spec->count, output.spec->executions,
                           sizeof(ProbeState), Batch::blocks.size(), Batch::manifest_fnv,
                           Batch::StateAbi<ProbeState>(), Batch::required_host_features};
    const auto hash = CodeHash(*output.spec);
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j < 8; ++j) {
            values[12 + i] |= std::uint64_t{hash[i * 8 + j]} << (j * 8);
        }
    }
    auto* i64 = LLVMInt64TypeInContext(LLVMGetModuleContext(copy));
    std::array<LLVMValueRef, values.size()> constants{};
    for (std::size_t i = 0; i < values.size(); ++i) constants[i] = LLVMConstInt(i64, values[i], 0);
    auto* metadata = LLVMAddGlobal(copy, LLVMArrayType(i64, constants.size()), output.spec->metadata);
    LLVMSetInitializer(metadata, LLVMConstArray(i64, constants.data(), constants.size()));
    LLVMSetGlobalConstant(metadata, 1);
    if (LLVMTargetMachineEmitToFile(machine, copy, output.path.data(), LLVMObjectFile, &error)) {
        const std::string message{error};
        LLVMDisposeMessage(error);
        LLVMDisposeModule(copy);
        LLVMDisposeTargetMachine(machine);
        throw std::runtime_error{message};
    }
    LLVMDisposeModule(copy);
    LLVMDisposeTargetMachine(machine);
    output.emitted = true;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    try {
        CheckManifest(argv[1]);
        const std::filesystem::path output_dir{argv[2]};
        if (!output_dir.is_absolute()) throw std::runtime_error{"Output path must be absolute"};
        for (const auto& spec : Batch::blocks) {
            A64TestEnv env;
            env.code_mem_start_address = spec.pc;
            env.code_mem.assign(spec.words.begin(), spec.words.begin() + spec.count);
            Dynarmic::A64::UserConfig config{};
            config.callbacks = &env;
            const Dynarmic::A64::LocationDescriptor location{spec.pc, {}};
            Dynarmic::IR::Block block{location};
            Dynarmic::A64::Translate(block, location, config);
            if (block.CycleCount() != spec.count) throw std::runtime_error{"Translated span mismatch"};
            Dynarmic::Optimization::Optimize(block, config, {});
            if (!PureInteger(block) || !SupportedOperations(block) || !SupportedTerminal(block)) {
                throw std::runtime_error{"Selected block is not pure supported integer/control IR"};
            }
            Output output{(output_dir / ("amberlith_batch_" + std::to_string(spec.rank) + ".obj")).string(), &spec};
            LLVMIntegerLoop compiled{block, nullptr, false, false, config.dczid_el0, EmitObject, &output};
            if (!output.emitted || compiled.cycle_count != spec.count ||
                compiled.vector_reads || compiled.vector_writes) {
                throw std::runtime_error{"Export validation failed"};
            }
            std::cout << "Emitted rank " << spec.rank << " PC 0x" << std::hex << spec.pc << std::dec << '\n';
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
