// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <cstdint>

#include <catch2/catch_test_macros.hpp>

#include "core/arm/dynarmic/hot_tier_page_table.h"

import common.memory;

TEST_CASE("Hot-tier scalar page-table reads follow live ordinary entries", "[core][hot-block]") {
    Common::PageTable table;
    table.Resize(16, 12);
    alignas(4096) std::array<std::uint8_t, 4096> first{}, second{};
    for (std::size_t i = 0; i < first.size(); ++i) {
        first[i] = static_cast<std::uint8_t>(i);
        second[i] = static_cast<std::uint8_t>(i + 1);
    }
    auto& entry = table.entries.GetAndFault(1);
    const auto offset = [](const auto& data) {
        return reinterpret_cast<std::uintptr_t>(data.data()) - 0x1000;
    };
    entry.Store(false, Common::PageType::Memory, 0, offset(first));
    table.entries.GetAndFault(2).Store(false, Common::PageType::Memory, 0,
                                       reinterpret_cast<std::uintptr_t>(second.data()) - 0x2000);
    std::uint64_t value = 0;
    REQUIRE(Core::Memory::TryReadHotTierScalar(table, 0x1000, 1, value));
    REQUIRE(value == 0);
    REQUIRE(Core::Memory::TryReadHotTierScalar(table, 0x1001, 2, value));
    REQUIRE(value == 0x0201);
    REQUIRE(Core::Memory::TryReadHotTierScalar(table, 0x1001, 4, value));
    REQUIRE(value == 0x04030201);
    REQUIRE(Core::Memory::TryReadHotTierScalar(table, 0x1001, 8, value));
    REQUIRE(value == 0x0807060504030201ULL);
    REQUIRE(Core::Memory::TryReadHotTierScalar(table, 0x1ff8, 8, value));
    REQUIRE_FALSE(Core::Memory::TryReadHotTierScalar(table, 0x1ff9, 8, value));
    REQUIRE_FALSE(Core::Memory::TryReadHotTierScalar(table, 0x10000, 1, value));
    REQUIRE_FALSE(Core::Memory::TryReadHotTierScalar(table, 0xffff000000001000ULL, 1, value));
    REQUIRE_FALSE(Core::Memory::TryReadHotTierScalar(table, 0x1000, 16, value));

    entry.Store(false, Common::PageType::Memory, 0, offset(second));
    REQUIRE(Core::Memory::TryReadHotTierScalar(table, 0x1001, 4, value));
    REQUIRE(value == 0x05040302);
    entry.Store(false, Common::PageType::Unmapped, 0, 0);
    REQUIRE_FALSE(Core::Memory::TryReadHotTierScalar(table, 0x1001, 4, value));
    entry.Store(true, Common::PageType::Memory, 0, offset(first));
    REQUIRE_FALSE(Core::Memory::TryReadHotTierScalar(table, 0x1001, 4, value));
    entry.MarkDebug(offset(first), 0);
    REQUIRE_FALSE(Core::Memory::TryReadHotTierScalar(table, 0x1001, 4, value));
    entry.Store(true, Common::PageType::RasterizerCachedMemory, 0, offset(first));
    REQUIRE_FALSE(Core::Memory::TryReadHotTierScalar(table, 0x1001, 4, value));
    entry.Store(false, Common::PageType::Memory, 0, offset(first));
    REQUIRE(Core::Memory::TryReadHotTierScalar(table, 0x1001, 4, value));
    REQUIRE(value == 0x04030201);
}
