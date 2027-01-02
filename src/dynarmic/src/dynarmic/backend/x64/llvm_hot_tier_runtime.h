// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#ifdef DYNARMIC_LLVM_AOT_PILOT_TEST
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
// Exact original guest PC/base and words only; still a trusted local test fixture.
PreparedBatch LoadPinnedAmberlithRank124(const HotBlockCandidate& candidate, std::uint64_t load_base,
                                         const UserConfig& config, const std::filesystem::path& dll_path,
                                         const std::array<std::uint8_t, 32>& expected_sha256);
std::uint64_t RuntimeOrcModuleCount();
#endif

} // namespace Dynarmic::A64::HotTier
