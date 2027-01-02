// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <bit>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#if defined(DYNARMIC_LLVM_AOT_PILOT_TEST) || defined(DYNARMIC_LLVM_AOT_NRO_EXPERIMENT)
#include <string>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <bcrypt.h>
#include "dynarmic/backend/x64/aot_batch_fixture.h"
#include "dynarmic/backend/x64/aot_pilot_fixture.h"
#endif

#include "dynarmic/backend/x64/llvm_hot_tier.h"
#include "dynarmic/backend/x64/hot_tier_liveness.h"
#include "dynarmic/backend/x64/llvm_hot_tier_runtime.h"

namespace Dynarmic::A64::HotTier {
namespace {

#if defined(DYNARMIC_LLVM_AOT_PILOT_TEST) || defined(DYNARMIC_LLVM_AOT_NRO_EXPERIMENT)
static_assert(offsetof(ProbeState, reg) + sizeof(std::uint64_t) == 0x8);
static_assert(offsetof(ProbeState, pc) == 0xf8);
static_assert(offsetof(ProbeState, ticks) == 0x100);
static_assert(offsetof(ProbeState, nzcv) == 0x108);
static_assert(offsetof(ProbeState, consumed_cycles) == 0x358);
#endif

bool HasGuestMemoryWrite(const IR::Block& block) {
    return std::any_of(block.instructions.begin(), block.instructions.end(), [](const IR::Inst& inst) {
        switch (inst.GetOpcode()) {
        case IR::Opcode::A64WriteMemory8:
        case IR::Opcode::A64WriteMemory16:
        case IR::Opcode::A64WriteMemory32:
        case IR::Opcode::A64WriteMemory64:
        case IR::Opcode::A64WriteMemory128:
        case IR::Opcode::A64ExclusiveWriteMemory8:
        case IR::Opcode::A64ExclusiveWriteMemory16:
        case IR::Opcode::A64ExclusiveWriteMemory32:
        case IR::Opcode::A64ExclusiveWriteMemory64:
        case IR::Opcode::A64ExclusiveWriteMemory128:
            return true;
        default:
            return false;
        }
    });
}

struct Bridge {
    std::shared_ptr<LLVMCompileSession> session;
    std::shared_ptr<LLVMIntegerLoop> compiled;
    UserCallbacks* callbacks;
    const std::uint64_t* tpidrro;
    bool check_memory_abort;
    bool enable_cycle_counting;
    bool page_table_reads;
    std::shared_ptr<Liveness> liveness;
    std::uint64_t descriptor;
    std::uint8_t core;
#if defined(DYNARMIC_LLVM_AOT_PILOT_TEST) || defined(DYNARMIC_LLVM_AOT_NRO_EXPERIMENT)
    LLVMIntegerLoop::Entry aot_entry{};
    std::uint64_t aot_cycles{};
    std::shared_ptr<void> module_owner{};
    bool sparse_rank124{};
#endif
};

struct CallbackContext {
    UserCallbacks* callbacks;
    Jit* jit;
    ProbeState* state;
    bool check_memory_abort;
    bool page_table_reads;
    Liveness* liveness;

    void CheckAbort() const noexcept {
        if (check_memory_abort && jit->HasHaltReason(HaltReason::MemoryAbort)) {
            state->memory_aborted = 1;
        }
    }
};

std::uint64_t ReadMemory(void* context, std::uint64_t address, std::uint64_t size) noexcept {
    const auto& bridge = *static_cast<CallbackContext*>(context);
    try {
        std::uint64_t direct{};
        if (bridge.page_table_reads && bridge.callbacks->TryReadHotTierScalar(address, static_cast<std::size_t>(size), direct)) {
            if (bridge.liveness) bridge.liveness->PageTableHit();
            bridge.CheckAbort();
            return direct;
        }
        if (bridge.liveness) {
            if (bridge.page_table_reads) bridge.liveness->PageTableFallback();
            bridge.liveness->ScalarCallbackRead();
        }
        const auto value = bridge.callbacks->MemoryRead(address, static_cast<std::size_t>(size));
        bridge.CheckAbort();
        return value;
    } catch (...) {
        std::terminate();
    }
}

void WriteMemory(void* context, std::uint64_t address, std::uint64_t value, std::uint64_t size) noexcept {
    const auto& bridge = *static_cast<CallbackContext*>(context);
    try {
        if (bridge.liveness) bridge.liveness->ScalarCallbackWrite();
        bridge.callbacks->MemoryWrite(address, value, static_cast<std::size_t>(size));
        bridge.CheckAbort();
    } catch (...) {
        std::terminate();
    }
}

void ReadMemory128(void* context, std::uint64_t address, std::uint64_t* out) noexcept {
    const auto& bridge = *static_cast<CallbackContext*>(context);
    try {
        const auto value = bridge.callbacks->MemoryRead128(address);
        out[0] = value[0];
        out[1] = value[1];
        bridge.CheckAbort();
    } catch (...) {
        std::terminate();
    }
}

void WriteMemory128(void* context, std::uint64_t address, std::uint64_t low, std::uint64_t high) noexcept {
    const auto& bridge = *static_cast<CallbackContext*>(context);
    try {
        bridge.callbacks->MemoryWrite128(address, {low, high});
        bridge.CheckAbort();
    } catch (...) {
        std::terminate();
    }
}

std::uint64_t ReadCNTPCT(void* context) noexcept {
    const auto& bridge = *static_cast<CallbackContext*>(context);
    try {
        return bridge.callbacks->GetCNTPCT();
    } catch (...) {
        std::terminate();
    }
}

void Execute(Jit& jit, std::int64_t& remaining, void* context) noexcept {
    const auto& bridge = *static_cast<Bridge*>(context);
    Liveness* const liveness = bridge.liveness.get();
    const auto active_slot = liveness ? liveness->BridgeEnter(bridge.core, bridge.descriptor) : std::uint8_t{};
    struct Exit {
        Liveness* liveness;
        std::uint8_t slot;
        ~Exit() { if (liveness) liveness->BridgeExit(slot); }
    } exit{liveness, active_slot};
    try {
#if defined(DYNARMIC_LLVM_AOT_PILOT_TEST) || defined(DYNARMIC_LLVM_AOT_NRO_EXPERIMENT)
        if (bridge.sparse_rank124) {
            // Only this digest-pinned export's observed ProbeState accesses are admitted.
            ProbeState state{};
            state.reg[1] = static_cast<std::uint32_t>(jit.GetRegister(1));
            state.ticks = bridge.enable_cycle_counting
                              ? (remaining > 0 ? std::min(static_cast<std::uint64_t>(remaining), bridge.aot_cycles) : 0)
                              : bridge.aot_cycles;
            bridge.aot_entry(&state);
            jit.SetPC(state.pc);
            jit.SetPstate(static_cast<std::uint32_t>(state.nzcv));
            if (bridge.enable_cycle_counting) remaining -= static_cast<std::int64_t>(state.consumed_cycles);
            return;
        }
#endif
        ProbeState state{};
        state.reg = jit.GetRegisters();
        state.sp = jit.GetSP();
        state.pc = jit.GetPC();
        state.nzcv = jit.GetPstate();
        // Return to Dynarmic after each block so halt and cache invalidation
        // requests are observed at the same dispatch boundary as JIT blocks.
#if defined(DYNARMIC_LLVM_AOT_PILOT_TEST) || defined(DYNARMIC_LLVM_AOT_NRO_EXPERIMENT)
        const auto cycles = bridge.compiled ? bridge.compiled->cycle_count : bridge.aot_cycles;
#else
        const auto cycles = bridge.compiled->cycle_count;
#endif
        state.ticks = bridge.enable_cycle_counting
                          ? (remaining > 0 ? std::min(static_cast<std::uint64_t>(remaining), cycles) : 0)
                          : cycles;
        state.fpcr = jit.GetFpcr();
        state.fpsr = jit.GetFpsr();
        state.tpidrro = bridge.tpidrro ? *bridge.tpidrro : 0;
#if defined(DYNARMIC_LLVM_AOT_PILOT_TEST) || defined(DYNARMIC_LLVM_AOT_NRO_EXPERIMENT)
        const auto vector_reads = bridge.compiled ? bridge.compiled->vector_reads : 0U;
#else
        const auto vector_reads = bridge.compiled->vector_reads;
#endif
        for (auto mask = vector_reads; mask; mask &= mask - 1) {
            state.vector[std::countr_zero(mask)] = jit.GetVector(std::countr_zero(mask));
        }
        CallbackContext memory{bridge.callbacks, &jit, &state, bridge.check_memory_abort,
                               bridge.page_table_reads, liveness};
        state.memory_context = &memory;
        state.read_memory = ReadMemory;
        state.write_memory = WriteMemory;
        state.read_memory128 = ReadMemory128;
        state.write_memory128 = WriteMemory128;
        state.get_cntpct = ReadCNTPCT;
#if defined(DYNARMIC_LLVM_AOT_PILOT_TEST) || defined(DYNARMIC_LLVM_AOT_NRO_EXPERIMENT)
        if (bridge.compiled) bridge.compiled->Run(&state);
        else bridge.aot_entry(&state);
#else
        bridge.compiled->Run(&state);
#endif
        jit.SetRegisters(state.reg);
        jit.SetSP(state.sp);
        jit.SetPC(state.pc);
        jit.SetPstate(static_cast<std::uint32_t>(state.nzcv));
        jit.SetFpcr(static_cast<std::uint32_t>(state.fpcr));
        jit.SetFpsr(static_cast<std::uint32_t>(state.fpsr));
#if defined(DYNARMIC_LLVM_AOT_PILOT_TEST) || defined(DYNARMIC_LLVM_AOT_NRO_EXPERIMENT)
        const auto vector_writes = bridge.compiled ? bridge.compiled->vector_writes : 0U;
#else
        const auto vector_writes = bridge.compiled->vector_writes;
#endif
        for (auto mask = vector_writes; mask; mask &= mask - 1) {
            jit.SetVector(std::countr_zero(mask), state.vector[std::countr_zero(mask)]);
        }
        if (state.pending_svc) {
            bridge.callbacks->CallSVC(static_cast<std::uint32_t>(state.pending_svc));
            jit.ClearExclusiveState();
        }
        if (bridge.enable_cycle_counting) remaining -= static_cast<std::int64_t>(state.consumed_cycles);
    } catch (...) {
        // A native entry must not silently replay a partially executed block.
        std::terminate();
    }
}

} // namespace

PreparedBatch Prepare(const std::vector<HotBlockCandidate>& candidates, std::uint64_t load_base,
                      const UserConfig& config) {
    auto blocks = std::make_shared<PrecompiledBlockSet>();
    blocks->load_base = load_base;
    blocks->callbacks = config.callbacks;
    blocks->tpidrro_el0 = config.tpidrro_el0;
    blocks->dczid_el0 = config.dczid_el0;
    blocks->check_halt_on_memory_access = config.check_halt_on_memory_access;
    blocks->enable_cycle_counting = config.enable_cycle_counting;
    blocks->wall_clock_cntpct = config.wall_clock_cntpct;
    if (!config.callbacks) return {blocks, candidates.size()};
    const char* page_table_reads_env = std::getenv("EDEN_A64_HOT_TIER_PAGE_TABLE_READS");
    const bool page_table_reads = page_table_reads_env && std::strcmp(page_table_reads_env, "1") == 0;
    const auto liveness = Liveness::AcquireFromEnv();
    const char* skip_writes_env = std::getenv("EDEN_A64_HOT_TIER_SKIP_WRITES");
    const char* virtual_cntpct_env = std::getenv("EDEN_A64_HOT_TIER_VIRTUAL_CNTPCT");
    const bool virtual_cntpct_opt_in = virtual_cntpct_env && std::strcmp(virtual_cntpct_env, "1") == 0;
    const bool skip_writes = skip_writes_env && std::strcmp(skip_writes_env, "1") == 0;
    if (skip_writes_env && !skip_writes && std::strcmp(skip_writes_env, "0") != 0) {
        return {blocks, candidates.size()};
    }
    std::uint32_t min_words = 0;
    if (const char* text = std::getenv("EDEN_A64_HOT_TIER_MIN_WORDS")) {
        const char* end = text + std::strlen(text);
        const auto [parsed_end, error] = std::from_chars(text, end, min_words, 10);
        // A malformed opt-in must not accidentally install the unfiltered set.
        if (error != std::errc{} || parsed_end != end || min_words == 0 || min_words > 1024) {
            return {blocks, candidates.size()};
        }
    }
    auto session = std::make_shared<LLVMCompileSession>();
    std::size_t rejected = 0;
    for (const auto& candidate : candidates) {
        if (candidate.ByteSize() / sizeof(std::uint32_t) < min_words) {
            ++rejected;
            continue;
        }
        const auto location = candidate.Validate(*config.callbacks, load_base);
        if (!location) {
            ++rejected;
            continue;
        }
        try {
            IR::Block block{*location};
            Translate(block, *location, config);
            // JIT construction and cache invalidation validate exactly this span.
            if (block.CycleCount() != candidate.ByteSize() / sizeof(std::uint32_t)) {
                ++rejected;
                continue;
            }
            Optimization::Optimize(block, config, {});
            const bool wall_clock_cntpct = config.wall_clock_cntpct && !config.enable_cycle_counting;
            const auto cntpct_count = std::count_if(block.instructions.begin(), block.instructions.end(), [](const IR::Inst& inst) {
                return inst.GetOpcode() == IR::Opcode::A64GetCNTPCT;
            });
            const bool has_cntpct = cntpct_count != 0;
            bool first_cntpct = false;
            if (cntpct_count == 1 && virtual_cntpct_opt_in) {
                const auto first_word = config.callbacks->MemoryReadCode(location->PC());
                first_cntpct = first_word && (*first_word & 0xffffffe0U) == 0xd53be020U;
            }
            // Entry-only tick synchronization cannot preserve later or repeated counter callbacks.
            const bool virtual_cntpct = virtual_cntpct_opt_in && config.enable_cycle_counting &&
                                        !config.wall_clock_cntpct && first_cntpct;
            if (has_cntpct && !wall_clock_cntpct && !virtual_cntpct) {
                ++rejected;
                continue;
            }
            if (SingleInstructionSvcImmediate(block)) {
                if (candidate.ByteSize() != 4) {
                    ++rejected;
                    continue;
                }
            }
            if (skip_writes && HasGuestMemoryWrite(block)) {
                ++rejected;
                continue;
            }
            const bool ordered_write = std::any_of(block.instructions.begin(), block.instructions.end(), [](const IR::Inst& inst) {
                return inst.GetOpcode() == IR::Opcode::A64WriteMemory32 &&
                       inst.GetArg(3).GetAccType() == IR::AccType::ORDERED;
            });
            // The callback plus fence matches the JIT fallback, not its mapped atomic xchg.
            if (ordered_write && (config.page_table || config.fastmem_pointer)) {
                ++rejected;
                continue;
            }
            const bool ordered_read = std::any_of(block.instructions.begin(), block.instructions.end(), [](const IR::Inst& inst) {
                return inst.GetOpcode() == IR::Opcode::A64ReadMemory32 &&
                       inst.GetArg(2).GetAccType() == IR::AccType::ORDERED;
            });
            auto compiled = std::make_shared<LLVMIntegerLoop>(block, session.get(), false,
                                                               config.check_halt_on_memory_access,
                                                               config.dczid_el0, nullptr, nullptr,
                                                               wall_clock_cntpct || virtual_cntpct);
            auto bridge = std::make_shared<Bridge>(session, std::move(compiled), config.callbacks,
                                                   config.tpidrro_el0, config.check_halt_on_memory_access,
                                                   config.enable_cycle_counting, page_table_reads && !ordered_read,
                                                   liveness, location->UniqueHash(), config.processor_id);
            blocks->blocks.push_back({candidate, Execute, bridge.get(), std::move(bridge), virtual_cntpct});
            blocks->requires_callback_only_memory |= ordered_write;
        } catch (...) {
            ++rejected;
        }
    }
    return {std::move(blocks), rejected};
}

#ifdef DYNARMIC_LLVM_AOT_PILOT_TEST
std::uint64_t RuntimeOrcModuleCount() {
    return runtime_orc_modules.load(std::memory_order_relaxed);
}
#endif

#if defined(DYNARMIC_LLVM_AOT_PILOT_TEST) || defined(DYNARMIC_LLVM_AOT_NRO_EXPERIMENT)
template <typename Spec, typename WordCount, typename ExpectedMetadata>
static PreparedBatch LoadTrustedArtifact(const std::vector<HotBlockCandidate>& candidates, std::uint64_t load_base,
                                         std::span<const Spec> specs, std::uint64_t expected_base,
                                         const UserConfig& config, const std::filesystem::path& dll_path,
                                         const std::array<std::uint8_t, 32>& expected_sha256,
                                         bool allow_wall_clock, bool sparse_rank124,
                                         WordCount word_count, ExpectedMetadata expected_metadata) {
    auto blocks = std::make_shared<PrecompiledBlockSet>();
    blocks->load_base = load_base;
    blocks->callbacks = config.callbacks;
    blocks->tpidrro_el0 = config.tpidrro_el0;
    blocks->dczid_el0 = config.dczid_el0;
    blocks->check_halt_on_memory_access = config.check_halt_on_memory_access;
    blocks->enable_cycle_counting = config.enable_cycle_counting;
    blocks->wall_clock_cntpct = config.wall_clock_cntpct;
    const bool cycle_mode = config.enable_cycle_counting && !config.wall_clock_cntpct;
    const bool wall_mode = allow_wall_clock && !config.enable_cycle_counting && config.wall_clock_cntpct;
    if (!config.callbacks || load_base != expected_base || candidates.size() != specs.size() ||
        (!cycle_mode && !wall_mode) || config.check_halt_on_memory_access) {
        return {blocks, candidates.size()};
    }
    const auto reject_artifact = [&] {
        blocks->blocks.clear();
        return PreparedBatch{blocks, candidates.size()};
    };
    try {
        if (!dll_path.is_absolute()) return reject_artifact();
        const HANDLE file = CreateFileW(dll_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) return reject_artifact();
        struct CloseFile {
            HANDLE file;
            ~CloseFile() { CloseHandle(file); }
        } close_file{file};
        FILE_ID_INFO verified_id{};
        if (!GetFileInformationByHandleEx(file, FileIdInfo, &verified_id, sizeof(verified_id))) {
            return reject_artifact();
        }
        LARGE_INTEGER size{};
        if (!GetFileSizeEx(file, &size) || size.QuadPart <= 0 || size.QuadPart > 8 * 1024 * 1024) {
            return reject_artifact();
        }
        std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size.QuadPart));
        DWORD read{};
        if (!ReadFile(file, bytes.data(), static_cast<DWORD>(bytes.size()), &read, nullptr) || read != bytes.size()) {
            return reject_artifact();
        }
        std::array<std::uint8_t, 32> digest{};
        if (BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, bytes.data(), static_cast<ULONG>(bytes.size()),
                       digest.data(), static_cast<ULONG>(digest.size())) < 0 || digest != expected_sha256) {
            return reject_artifact();
        }
        const HMODULE module = LoadLibraryExW(dll_path.c_str(), nullptr,
                                              LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!module) return reject_artifact();
        std::shared_ptr<void> owner{module, [](void* handle) { FreeLibrary(static_cast<HMODULE>(handle)); }};
        std::wstring loaded_path(32768, L'\0');
        const DWORD length = GetModuleFileNameW(module, loaded_path.data(), static_cast<DWORD>(loaded_path.size()));
        if (length == 0 || length == loaded_path.size()) return reject_artifact();
        loaded_path.resize(length);
        const HANDLE loaded_file = CreateFileW(loaded_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (loaded_file == INVALID_HANDLE_VALUE) return reject_artifact();
        CloseFile close_loaded{loaded_file};
        FILE_ID_INFO loaded_id{};
        if (!GetFileInformationByHandleEx(loaded_file, FileIdInfo, &loaded_id, sizeof(loaded_id)) ||
            loaded_id.VolumeSerialNumber != verified_id.VolumeSerialNumber ||
            std::memcmp(loaded_id.FileId.Identifier, verified_id.FileId.Identifier,
                        sizeof(verified_id.FileId.Identifier)) != 0) {
            return reject_artifact();
        }
        std::vector<LLVMIntegerLoop::Entry> entries(specs.size());
        for (std::size_t i = 0; i < specs.size(); ++i) {
            const auto& spec = specs[i];
            const auto exported = GetProcAddress(module, spec.metadata);
            const auto entry = GetProcAddress(module, spec.entry);
            if (!exported || !entry) return reject_artifact();
            decltype(expected_metadata(spec)) actual{};
            std::memcpy(actual.data(), exported, sizeof(actual));
            if (actual != expected_metadata(spec)) {
                return reject_artifact();
            }
            entries[i] = reinterpret_cast<LLVMIntegerLoop::Entry>(entry);
        }
        const auto liveness = Liveness::AcquireFromEnv();
        std::size_t rejected = 0;
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            const auto& candidate = candidates[i];
            const auto& spec = specs[i];
            const auto count = word_count(spec);
            if (candidate.ImageOffset() != spec.pc - expected_base ||
                candidate.ByteSize() != count * sizeof(std::uint32_t)) {
                ++rejected;
                continue;
            }
            const auto location = candidate.Validate(*config.callbacks, load_base);
            if (!location || location->UniqueHash() != spec.pc) {
                ++rejected;
                continue;
            }
            bool exact_words = true;
            for (std::size_t word = 0; word < count; ++word) {
                if (config.callbacks->MemoryReadCode(spec.pc + word * 4) != spec.words[word]) {
                    exact_words = false;
                    break;
                }
            }
            if (!exact_words) {
                ++rejected;
                continue;
            }
            auto bridge = std::make_shared<Bridge>(nullptr, nullptr, config.callbacks, config.tpidrro_el0,
                                                   false, config.enable_cycle_counting, false, liveness,
                                                   location->UniqueHash(), config.processor_id);
            bridge->aot_entry = entries[i];
            bridge->aot_cycles = count;
            bridge->module_owner = owner;
            bridge->sparse_rank124 = sparse_rank124;
            blocks->blocks.push_back({candidate, Execute, bridge.get(), std::move(bridge)});
        }
        return {std::move(blocks), rejected};
    } catch (...) {
        return reject_artifact();
    }
}

static auto PilotWords = [](const Pilot::BlockSpec& spec) { return spec.words.size(); };
static auto PilotMetadata = [](const Pilot::BlockSpec& spec) {
    return Pilot::ExpectedMetadata(spec, sizeof(ProbeState), Pilot::amberlith_base, Pilot::amberlith_rank124.size());
};

static bool IsFixedLocalArtifact(const std::filesystem::path& path) {
    try {
        const auto root = path.root_name().wstring();
        if (!path.is_absolute() || path != path.lexically_normal() ||
            root.size() != 2 || root[1] != L':' ||
            GetDriveTypeW((root + L"\\").c_str()) != DRIVE_FIXED) {
            return false;
        }
        auto current = path.root_path();
        for (const auto& part : path.relative_path()) {
            current /= part;
            const auto attributes = GetFileAttributesW(current.c_str());
            if (attributes == INVALID_FILE_ATTRIBUTES ||
                (attributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
                return false;
            }
        }
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

#ifdef DYNARMIC_LLVM_AOT_PILOT_TEST
PreparedBatch LoadFixedBaseIntegerBatch(const std::vector<HotBlockCandidate>& candidates, std::uint64_t load_base,
                                        const UserConfig& config, const std::filesystem::path& dll_path,
                                        const std::array<std::uint8_t, 32>& expected_sha256) {
    return LoadTrustedArtifact(candidates, load_base, std::span<const Pilot::BlockSpec>{Pilot::blocks},
        Pilot::load_base, config, dll_path, expected_sha256, false, false, PilotWords,
        [](const Pilot::BlockSpec& spec) {
            return Pilot::ExpectedMetadata(spec, sizeof(ProbeState), Pilot::load_base, Pilot::blocks.size());
        });
}
#endif

PreparedBatch LoadPinnedAmberlithRank124(const HotBlockCandidate& candidate, std::uint64_t load_base,
                                         const UserConfig& config, const std::filesystem::path& dll_path,
                                         const std::array<std::uint8_t, 32>& expected_sha256,
                                         Rank124Transfer transfer) {
    constexpr const char* flag = "EDEN_A64_AOT_RANK124_SPARSE";
    char sparse_env[2]{};
    SetLastError(ERROR_SUCCESS);
    const DWORD length = GetEnvironmentVariableA(flag, sparse_env, sizeof(sparse_env));
    const bool absent = length == 0 && GetLastError() == ERROR_ENVVAR_NOT_FOUND;
    if ((!absent && (length != 1 || (sparse_env[0] != '0' && sparse_env[0] != '1'))) ||
        (transfer != Rank124Transfer::Generic && transfer != Rank124Transfer::Sparse)) {
        return {std::make_shared<PrecompiledBlockSet>(), 1};
    }
    const bool sparse = transfer == Rank124Transfer::Sparse || (!absent && sparse_env[0] == '1');
    if (sparse && expected_sha256 != Pilot::amberlith_rank124_sha256) {
        return {std::make_shared<PrecompiledBlockSet>(), 1};
    }
    return LoadTrustedArtifact(std::vector<HotBlockCandidate>{candidate}, load_base,
        std::span<const Pilot::BlockSpec>{Pilot::amberlith_rank124}, Pilot::amberlith_base,
        config, dll_path, expected_sha256, true, sparse, PilotWords, PilotMetadata);
}

std::optional<std::vector<HotBlockCandidate>> PinnedAmberlithBatch7Candidates(
    std::uint64_t load_base, std::uint32_t text_size) {
    if (load_base != BatchPilot::base || text_size != 2150400) return std::nullopt;
    std::vector<HotBlockCandidate> candidates;
    candidates.reserve(BatchPilot::blocks.size());
    for (const auto& spec : BatchPilot::blocks) {
        auto candidate = HotBlockCandidate::FromProfile(spec.pc, spec.pc, load_base, 0, text_size,
            std::vector<std::uint32_t>(spec.words.begin(), spec.words.begin() + spec.count));
        if (!candidate) return std::nullopt;
        candidates.push_back(std::move(*candidate));
    }
    return candidates;
}

PreparedBatch LoadPinnedAmberlithBatch7(const std::vector<HotBlockCandidate>& candidates,
                                        std::uint64_t load_base, const UserConfig& config,
                                        const std::filesystem::path& dll_path,
                                        const std::array<std::uint8_t, 32>& image_sha256) {
    const auto rejected = [&] {
        return PreparedBatch{std::make_shared<PrecompiledBlockSet>(), candidates.size()};
    };
    const char* opt_in = std::getenv("EDEN_A64_AOT_BATCH7");
    if (!opt_in || std::strcmp(opt_in, "1") != 0 ||
        image_sha256 != BatchPilot::image_sha256 || load_base != BatchPilot::base ||
        candidates.size() != BatchPilot::blocks.size() || sizeof(void*) != 8 ||
        !IsProcessorFeaturePresent(PF_XMMI64_INSTRUCTIONS_AVAILABLE) ||
        (static_cast<std::uint64_t>(Backend::X64::GetHostFeatures()) &
         BatchPilot::required_host_features) != BatchPilot::required_host_features) {
        return rejected();
    }
    if (!IsFixedLocalArtifact(dll_path)) {
        return rejected();
    }
    const auto metadata = [](const BatchPilot::Spec& spec) {
        BatchPilot::Metadata expected{BatchPilot::magic, BatchPilot::version, BatchPilot::base,
            spec.pc, spec.rank, spec.count, spec.executions, sizeof(ProbeState),
            BatchPilot::blocks.size(), BatchPilot::manifest_fnv,
            BatchPilot::StateAbi<ProbeState>(), BatchPilot::required_host_features};
        std::array<std::uint8_t, 16> bytes{};
        for (std::size_t i = 0; i < spec.count; ++i) {
            for (std::size_t j = 0; j < 4; ++j) {
                bytes[i * 4 + j] = static_cast<std::uint8_t>(spec.words[i] >> (j * 8));
            }
        }
        std::array<std::uint8_t, 32> hash{};
        if (BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, bytes.data(), spec.count * 4,
                       hash.data(), static_cast<ULONG>(hash.size())) < 0) {
            throw std::runtime_error{"Cannot hash pinned instruction bytes"};
        }
        for (std::size_t i = 0; i < hash.size(); ++i) {
            expected[12 + i / 8] |= std::uint64_t{hash[i]} << ((i % 8) * 8);
        }
        return expected;
    };
    return LoadTrustedArtifact(candidates, load_base,
        std::span<const BatchPilot::Spec>{BatchPilot::blocks}, BatchPilot::base,
        config, dll_path, BatchPilot::artifact_sha256, true, false,
        [](const BatchPilot::Spec& spec) { return spec.count; }, metadata);
}
#endif

} // namespace Dynarmic::A64::HotTier
