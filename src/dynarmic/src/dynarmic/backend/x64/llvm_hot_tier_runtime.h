// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#if defined(DYNARMIC_LLVM_AOT_PILOT_TEST) || defined(DYNARMIC_LLVM_AOT_NRO_EXPERIMENT)
#include <array>
#include <filesystem>
#endif

#include "dynarmic/interface/A64/config.h"
#include "dynarmic/interface/A64/precompiled_blocks.h"

namespace Dynarmic::A64::HotTier {

struct PreparedBatch {
    std::shared_ptr<const PrecompiledBlockSet> blocks;
    std::size_t rejected = 0;
};

// The callbacks and system-register pointers in config must outlive every Jit
// constructed from this batch. The caller must prepare before guest execution.
PreparedBatch Prepare(const std::vector<HotBlockCandidate>& candidates, std::uint64_t load_base,
                      const UserConfig& config);

#ifdef DYNARMIC_LLVM_AOT_PILOT_TEST
// Trusted local test fixture only, not a production artifact loader. The digest
// detects fixture mismatch; it does not attest the mapped image or its ABI.
// No translation or ORC compilation occurs in this loader.
PreparedBatch LoadFixedBaseIntegerBatch(const std::vector<HotBlockCandidate>& candidates, std::uint64_t load_base,
                                        const UserConfig& config, const std::filesystem::path& dll_path,
                                        const std::array<std::uint8_t, 32>& expected_sha256);
std::uint64_t RuntimeOrcModuleCount();
#endif

#if defined(DYNARMIC_LLVM_AOT_PILOT_TEST) || defined(DYNARMIC_LLVM_AOT_NRO_EXPERIMENT)
// Exact original guest PC/base and words only; requires a trusted local artifact.
// No translation or ORC compilation occurs in this loader.
enum class Rank124Transfer { Generic, Sparse };
PreparedBatch LoadPinnedAmberlithRank124(const HotBlockCandidate& candidate, std::uint64_t load_base,
                                         const UserConfig& config, const std::filesystem::path& dll_path,
                                         const std::array<std::uint8_t, 32>& expected_sha256,
                                         Rank124Transfer transfer = Rank124Transfer::Generic);

// Testable, explicit opt-in only. The caller must hash the original NRO bytes
// before passing image_sha256; Dynarmic cannot attest an NRO from callbacks.
std::optional<std::vector<HotBlockCandidate>> PinnedAmberlithBatch7Candidates(
    std::uint64_t load_base, std::uint32_t text_size);
PreparedBatch LoadPinnedAmberlithBatch7(const std::vector<HotBlockCandidate>& candidates,
                                        std::uint64_t load_base, const UserConfig& config,
                                        const std::filesystem::path& dll_path,
                                        const std::array<std::uint8_t, 32>& image_sha256);
#endif

} // namespace Dynarmic::A64::HotTier
