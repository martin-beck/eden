// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

#include <llvm-c/TargetMachine.h>

#include "dynarmic/backend/x64/aot_pilot_fixture.h"
#include "dynarmic/backend/x64/llvm_hot_tier.h"
#include "dynarmic/tests/A64/testenv.h"

#ifndef DYNARMIC_LLVM_AOT_PILOT_TEST
#error "AOT pilot emitter must use the same LLVMIntegerLoop definition as Dynarmic"
#endif

namespace {

struct Output {
    std::string path;
    const Dynarmic::A64::HotTier::Pilot::BlockSpec* spec;
    bool emitted{};
};

void EmitObject(LLVMModuleRef module, void* opaque) {
    auto& output = *static_cast<Output*>(opaque);
    LLVMTargetRef target{};
    char* error{};
    if (LLVMGetTargetFromTriple(LLVMGetTarget(module), &target, &error)) {
        std::string message{error};
        LLVMDisposeMessage(error);
        throw std::runtime_error{message};
    }
    auto* machine = LLVMCreateTargetMachine(target, LLVMGetTarget(module), "x86-64", "",
                                             LLVMCodeGenLevelDefault, LLVMRelocPIC, LLVMCodeModelDefault);
    if (!machine) throw std::runtime_error{"Cannot create x64 target machine"};
    LLVMModuleRef copy = LLVMCloneModule(module);
    const auto* spec = output.spec;
    auto* entry = LLVMGetNamedFunction(copy, "a64_integer_loop");
    if (!entry) throw std::runtime_error{"Missing A64 entry"};
    LLVMSetValueName2(entry, spec->entry, std::string_view{spec->entry}.size());
    const auto values = Dynarmic::A64::HotTier::Pilot::ExpectedMetadata(*spec, sizeof(ProbeState));
    auto* i64 = LLVMInt64TypeInContext(LLVMGetModuleContext(copy));
    std::array<LLVMValueRef, values.size()> constants{};
    for (std::size_t i = 0; i < values.size(); ++i) {
        constants[i] = LLVMConstInt(i64, values[i], 0);
    }
    auto* metadata = LLVMAddGlobal(copy, LLVMArrayType(i64, constants.size()), spec->metadata);
    LLVMSetInitializer(metadata, LLVMConstArray(i64, constants.data(), constants.size()));
    LLVMSetGlobalConstant(metadata, 1);
    if (LLVMTargetMachineEmitToFile(machine, copy, output.path.data(), LLVMObjectFile, &error)) {
        std::string message{error};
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
    if (argc != 2) return 2;
    try {
        for (std::size_t i = 0; i < Dynarmic::A64::HotTier::Pilot::blocks.size(); ++i) {
            const auto& spec = Dynarmic::A64::HotTier::Pilot::blocks[i];
            A64TestEnv env;
            env.code_mem_start_address = spec.pc;
            env.code_mem.assign(spec.words.begin(), spec.words.end());
            Dynarmic::A64::UserConfig config{};
            config.callbacks = &env;
            const Dynarmic::A64::LocationDescriptor location{spec.pc, {}};
            Dynarmic::IR::Block block{location};
            Dynarmic::A64::Translate(block, location, config);
            if (block.CycleCount() != spec.words.size()) return 3;
            Dynarmic::Optimization::Optimize(block, config, {});
            Output output{(std::filesystem::path{argv[1]} / ("aot_pilot_" + std::to_string(i) + ".obj")).string(), &spec};
            // ORC is used only while generating local fixture objects, never in the guest loader.
            LLVMIntegerLoop compiled{block, nullptr, false, false, config.dczid_el0, EmitObject, &output};
            if (!output.emitted || compiled.cycle_count != spec.words.size() ||
                compiled.vector_reads || compiled.vector_writes) return 4;
            std::cout << "Emitted fixed-base A64 pilot COFF: " << output.path << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
