// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

import common.memory;

namespace Core::Memory {

inline bool TryReadHotTierScalar(const Common::PageTable& table, std::uint64_t address,
                                 std::size_t width, std::uint64_t& value) noexcept {
    if (std::endian::native != std::endian::little || table.current_page_bits != 12 ||
        table.GetAddressSpaceBits() == 0 || table.GetAddressSpaceBits() > 48 ||
        (width != 1 && width != 2 && width != 4 && width != 8)) {
        return false;
    }
    const std::uint64_t limit = 1ULL << table.GetAddressSpaceBits();
    if (address >= limit || width > limit - address || width > 4096 - (address & 4095)) {
        return false;
    }
    const auto page = address >> 12;
    if (page >= table.entries.size()) return false;
    const auto [pointer, type, _] = table.entries[page].PointerTypeBlock();
    if (type != Common::PageType::Memory || !pointer) return false;
    value = 0;
    std::memcpy(&value, reinterpret_cast<const void*>(pointer + address), width);
    return true;
}

} // namespace Core::Memory
