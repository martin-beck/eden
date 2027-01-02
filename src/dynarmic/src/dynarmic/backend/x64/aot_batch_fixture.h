// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once
#include <array>
#include <cstdint>

namespace Dynarmic::A64::HotTier::BatchPilot {
inline constexpr std::uint64_t base = 0x80171000;
inline constexpr std::uint64_t manifest_fnv = 0xc089ddb91819928bULL;
inline constexpr std::uint64_t magic = 0x4136344241544348ULL; // A64BATCH
inline constexpr std::uint64_t version = 1;
struct Spec {
    std::uint32_t rank;
    std::uint64_t pc;
    std::uint64_t executions;
    std::uint32_t count;
    std::array<std::uint32_t, 4> words;
    const char* entry;
    const char* metadata;
};
inline constexpr std::array<Spec, 7> blocks{{
    {19, 0x801f3148, 1185526240, 4, {0x91001021, 0x91004000, 0xeb01005f, 0x54fffb21}, "aot_batch_19", "aot_batch_meta_19"},
    {56, 0x801f1a88, 587729000, 3, {0x910043de, 0xeb1e027f, 0x54ffff21, 0}, "aot_batch_56", "aot_batch_meta_56"},
    {124, 0x801f93c0, 397920859, 2, {0x7100103f, 0x54000508, 0, 0}, "aot_batch_124", "aot_batch_meta_124"},
    {139, 0x801f0f88, 332005920, 2, {0xf1000d5f, 0x540000a0, 0, 0}, "aot_batch_139", "aot_batch_meta_139"},
    {141, 0x801f7550, 331138491, 2, {0xeb1902bf, 0x5400006b, 0, 0}, "aot_batch_141", "aot_batch_meta_141"},
    {213, 0x801f7558, 175319783, 2, {0x91000739, 0x17ffffe9, 0, 0}, "aot_batch_213", "aot_batch_meta_213"},
    {230, 0x801f7560, 155818708, 2, {0xeb1a027f, 0x540002cc, 0, 0}, "aot_batch_230", "aot_batch_meta_230"},
}};
// DLL exports are 64-bit values; the last four contain SHA-256 of exact
// little-endian A64 instruction bytes in digest byte order.
using Metadata = std::array<std::uint64_t, 14>;
} // namespace Dynarmic::A64::HotTier::BatchPilot
