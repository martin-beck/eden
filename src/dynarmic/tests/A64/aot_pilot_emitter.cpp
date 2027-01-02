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

#include <llvm-c/TargetMachine.h>

#include "dynarmic/backend/x64/aot_pilot_fixture.h"
#include "dynarmic/backend/x64/llvm_hot_tier.h"
#include "dynarmic/interface/A64/hot_block_manifest.h"
#include "dynarmic/tests/A64/testenv.h"

#ifndef DYNARMIC_LLVM_AOT_PILOT_TEST
#error "AOT pilot emitter must use the same LLVMIntegerLoop definition as Dynarmic"
#endif

namespace {

struct Output {
    std::string path;
    const Dynarmic::A64::HotTier::Pilot::BlockSpec* spec;
    std::uint64_t load_base;
    std::size_t block_count;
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
    const auto values = Dynarmic::A64::HotTier::Pilot::ExpectedMetadata(
        *spec, sizeof(ProbeState), output.load_base, output.block_count);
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

std::array<std::uint32_t, 2> ReadPinnedWords(const std::filesystem::path& path) {
    namespace Pilot = Dynarmic::A64::HotTier::Pilot;
    if (!path.is_absolute()) throw std::runtime_error{"Manifest path must be absolute"};
    std::ifstream input{path, std::ios::binary};
    if (!input) throw std::runtime_error{"Cannot open pinned manifest"};
    const std::string bytes{std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
    if (bytes.size() > 2 * 1024 * 1024 ||
        ManifestChecksum(bytes) != 0xc089ddb91819928bULL) {
        throw std::runtime_error{"Pinned manifest identity mismatch"};
    }
    std::istringstream manifest{bytes};
    std::string magic, base_text, profile_hash;
    std::uint32_t version{}, text_offset{}, text_size{};
    std::uint64_t total_work{};
    std::size_t count{};
    if (!(manifest >> magic >> version >> base_text >> total_work >> text_offset >> text_size >> count >> profile_hash) ||
        magic != "EDEN_A64_IR_CANDIDATES" || version != 3 || base_text != "0x80171000" ||
        total_work != 418216379757ULL || text_offset != 0 || text_size != 2150400 || count != 10000 ||
        profile_hash != "2f5f954589ec01fa7ab9efaaf96b1b5235bee283703672d0a35a959a49a54ef5") {
        throw std::runtime_error{"Pinned manifest header mismatch"};
    }
    std::string line;
    std::getline(manifest, line);
    std::array<std::uint32_t, 2> words{};
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::getline(manifest, line)) throw std::runtime_error{"Missing manifest row"};
        if (i != 123) continue;
        std::istringstream row{line};
        std::string pc, descriptor, first, second, trailing;
        std::uint32_t cycles{};
        std::uint64_t executions{};
        if (!(row >> pc >> descriptor >> cycles >> executions >> first >> second) ||
            (row >> trailing) || pc != "0x801f93c0" || descriptor != pc || cycles != 2 ||
            executions != 397920859ULL) {
            throw std::runtime_error{"Pinned rank-124 row mismatch"};
        }
        const auto parse_word = [](const std::string& value) {
            std::size_t end{};
            const auto number = std::stoull(value, &end, 0);
            if (end != value.size() || number > UINT32_MAX) throw std::runtime_error{"Invalid A64 word"};
            return static_cast<std::uint32_t>(number);
        };
        words = {parse_word(first), parse_word(second)};
    }
    if (std::getline(manifest, line)) throw std::runtime_error{"Trailing manifest rows"};
    if (words != Pilot::amberlith_rank124[0].words) throw std::runtime_error{"Pinned A64 words mismatch"};
    return words;
}

int EmitPinned(const std::filesystem::path& manifest, const std::filesystem::path& object_path) {
    namespace Pilot = Dynarmic::A64::HotTier::Pilot;
    if (!object_path.is_absolute()) throw std::runtime_error{"Object path must be absolute"};
    const auto words = ReadPinnedWords(manifest);
    const auto& spec = Pilot::amberlith_rank124[0];
    A64TestEnv env;
    env.code_mem_start_address = spec.pc;
    env.code_mem.assign(words.begin(), words.end());
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        spec.pc, spec.pc, Pilot::amberlith_base, static_cast<std::uint32_t>(spec.pc - Pilot::amberlith_base),
        static_cast<std::uint32_t>(words.size() * 4), std::vector<std::uint32_t>{words.begin(), words.end()});
    if (!candidate || !candidate->Validate(env, Pilot::amberlith_base)) {
        throw std::runtime_error{"Pinned candidate identity mismatch"};
    }
    const Dynarmic::A64::LocationDescriptor location{spec.pc, {}};
    Dynarmic::IR::Block block{location};
    Dynarmic::A64::Translate(block, location, config);
    if (block.CycleCount() != words.size()) throw std::runtime_error{"Pinned block length mismatch"};
    Dynarmic::Optimization::Optimize(block, config, {});
    if (!SupportedOperations(block) || !SupportedTerminal(block)) {
        throw std::runtime_error{"Pinned optimized IR is not supported"};
    }
    Output output{object_path.string(), &spec, Pilot::amberlith_base, Pilot::amberlith_rank124.size()};
    // ORC runs only in the local producer, not in the artifact loader.
    LLVMIntegerLoop compiled{block, nullptr, false, false, config.dczid_el0, EmitObject, &output};
    if (!output.emitted || compiled.cycle_count != words.size() || compiled.vector_reads || compiled.vector_writes) {
        throw std::runtime_error{"Pinned export validation failed"};
    }
    std::cout << "Emitted pinned Amberlith rank-124 COFF: " << output.path << '\n';
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2 && !(argc == 4 && std::string_view{argv[1]} == "--amberlith-rank124")) return 2;
    try {
        if (argc == 4) return EmitPinned(argv[2], argv[3]);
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
            Output output{(std::filesystem::path{argv[1]} / ("aot_pilot_" + std::to_string(i) + ".obj")).string(),
                          &spec, Dynarmic::A64::HotTier::Pilot::load_base,
                          Dynarmic::A64::HotTier::Pilot::blocks.size()};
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
