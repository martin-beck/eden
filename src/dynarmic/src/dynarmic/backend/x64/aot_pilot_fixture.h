// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstdint>

namespace Dynarmic::A64::HotTier::Pilot {

inline constexpr std::uint64_t load_base = 0x1000;
inline constexpr std::uint64_t magic = 0x41544f5f41363431;
inline constexpr std::uint64_t version = 1;

struct BlockSpec {
    std::uint64_t pc;
    std::array<std::uint32_t, 2> words;
    const char* entry;
    const char* metadata;
};

inline constexpr std::array<BlockSpec, 3> blocks{{
    {0x1040, {0x91000400, 0x17ffffff}, "aot_integer_0", "aot_metadata_0"}, // ADD X0,#1; B to ADD
    {0x1080, {0xca020021, 0x14000000}, "aot_integer_1", "aot_metadata_1"}, // EOR X1,X1,X2; B .
    {0x10c0, {0x7100103f, 0x54000508}, "aot_integer_2", "aot_metadata_2"}, // Amberlith rank 124, rebased CMP W1,#4; B.HI
}};

inline constexpr std::uint64_t amberlith_base = 0x80171000;
inline constexpr std::array<BlockSpec, 1> amberlith_rank124{{
    {0x801f93c0, {0x7100103f, 0x54000508}, "aot_amberlith_124", "aot_metadata_amberlith_124"},
}};
inline constexpr std::array<std::uint8_t, 32> amberlith_rank124_sha256{
    0x7b, 0x15, 0x45, 0x81, 0x74, 0x60, 0x58, 0x97,
    0xf1, 0x2d, 0x81, 0x37, 0xb7, 0xe9, 0xfa, 0x26,
    0x72, 0xf1, 0x55, 0xf5, 0xd0, 0x88, 0x02, 0x6c,
    0x88, 0x56, 0x1d, 0x60, 0x59, 0x13, 0xf6, 0x87,
};

using Metadata = std::array<std::uint64_t, 9>;

constexpr Metadata ExpectedMetadata(const BlockSpec& spec, std::uint64_t state_size,
                                    std::uint64_t base, std::uint64_t block_count) {
    return {magic, version, base, spec.pc, spec.words.size(),
            spec.words[0], spec.words[1], state_size, block_count};
}

} // namespace Dynarmic::A64::HotTier::Pilot
