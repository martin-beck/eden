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
    bool sync_virtual_ticks_on_entry{};
};

struct PrecompiledBlockSet {
    std::uint64_t load_base;
    std::vector<PrecompiledBlock> blocks;
    // A prepared memory bridge is tied to the callbacks that own its address space.
    UserCallbacks* callbacks{};
    const std::uint64_t* tpidrro_el0{};
    std::uint32_t dczid_el0{4};
    bool check_halt_on_memory_access{};
    bool enable_cycle_counting{true};
    bool wall_clock_cntpct{};
    bool requires_callback_only_memory{};
};

}  // namespace Dynarmic::A64
