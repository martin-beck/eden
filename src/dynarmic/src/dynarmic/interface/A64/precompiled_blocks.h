// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "dynarmic/interface/A64/hot_block_manifest.h"

namespace Dynarmic::A64 {

class Jit;

// Experimental x64 entry ABI. The handler must be pure compute, must not throw,
// and must materialize PC, guest state and consumed cycles before returning.
// The owner keeps generated code and the context alive for the lifetime of Jit.
struct PrecompiledBlock {
    HotBlockCandidate candidate;
    void (*execute)(Jit&, std::int64_t& cycles_remaining, void* context) noexcept;
    void* context;
    std::shared_ptr<void> owner;
};

struct PrecompiledBlockSet {
    std::uint64_t load_base;
    std::vector<PrecompiledBlock> blocks;
};

}  // namespace Dynarmic::A64
