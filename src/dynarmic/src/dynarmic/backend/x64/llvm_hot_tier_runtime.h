// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstddef>
#include <cstdint>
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

} // namespace Dynarmic::A64::HotTier
