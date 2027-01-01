// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstdint>

#include "core/file_sys/vfs/vfs_types.h"

namespace Core {

// amberlith-1.32.0-dbbecac.nro; accepted under any filename.
inline constexpr std::array<std::uint8_t, 32> PinnedAmberlithNroSha256{
    0x22, 0x30, 0x00, 0xec, 0x2f, 0xa8, 0x07, 0xeb, 0x84, 0xa9, 0x4f,
    0xe4, 0x8c, 0x18, 0xd9, 0x5d, 0xea, 0x7d, 0xb0, 0xc2, 0x95, 0xd8,
    0xec, 0xf7, 0x6b, 0x2a, 0xc4, 0xd9, 0x4d, 0x2f, 0xfd, 0xba,
};

bool IsAmberlithCpuTimerNro(const FileSys::VirtualFile& file, bool enabled,
                            const std::array<std::uint8_t, 32>& expected = PinnedAmberlithNroSha256);

} // namespace Core
