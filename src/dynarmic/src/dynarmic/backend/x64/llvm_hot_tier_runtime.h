// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstddef>
#include <cstdint>
#include <array>
#include <filesystem>
#include <memory>
#include <vector>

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

#ifdef _WIN32
// Fixed-base, single-block AOT pilot. No translation or ORC compilation occurs here.
// The caller must pin the digest of a locally built artifact independently of the DLL.
PreparedBatch LoadFixedBaseIntegerPilot(const HotBlockCandidate& candidate, std::uint64_t load_base,
                                        const UserConfig& config, const std::filesystem::path& dll_path,
                                        const std::array<std::uint8_t, 32>& expected_sha256);
std::uint64_t RuntimeOrcModuleCount();
#endif

} // namespace Dynarmic::A64::HotTier
