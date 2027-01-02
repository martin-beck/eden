// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <iostream>
#include <stdexcept>
#include <string>

#include <llvm-c/TargetMachine.h>

#include "dynarmic/backend/x64/llvm_hot_tier.h"
#include "dynarmic/tests/A64/testenv.h"

#ifndef DYNARMIC_LLVM_AOT_PILOT_TEST
#error "AOT pilot emitter must use the same LLVMIntegerLoop definition as Dynarmic"
#endif

namespace {

struct Output {
    std::string path;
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
        A64TestEnv env;
        env.code_mem_start_address = 0x1040;
        env.code_mem = {0x91000400, 0x17ffffff}; // ADD X0,#1; B .
        Dynarmic::A64::UserConfig config{};
        config.callbacks = &env;
        const Dynarmic::A64::LocationDescriptor location{0x1040, {}};
        Dynarmic::IR::Block block{location};
        Dynarmic::A64::Translate(block, location, config);
        if (block.CycleCount() != 2) return 3;
        Dynarmic::Optimization::Optimize(block, config, {});
        Output output{argv[1]};
        // This tool runs only during the local build; its ORC path is never used by the loader.
        LLVMIntegerLoop compiled{block, nullptr, false, false, config.dczid_el0, EmitObject, &output};
        if (!output.emitted || compiled.cycle_count != 2) return 4;
        std::cout << "Emitted fixed-base A64 pilot COFF: " << output.path << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
