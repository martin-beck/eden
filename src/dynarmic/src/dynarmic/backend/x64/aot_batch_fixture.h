// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once
#include <array>
#include <cstddef>
#include <cstdint>

namespace Dynarmic::A64::HotTier::BatchPilot {
inline constexpr std::uint64_t base = 0x80171000;
inline constexpr std::uint64_t manifest_fnv = 0xc089ddb91819928bULL;
inline constexpr std::uint64_t magic = 0x4136344241544348ULL; // A64BATCH
inline constexpr std::uint64_t version = 2;
// The emitted objects target baseline Windows x64; zero means no optional ISA features.
inline constexpr std::uint64_t required_host_features = 0;
// Original NRO SHA-256, not the normalized corpus/text hash in the manifest header.
inline constexpr std::array<std::uint8_t, 32> image_sha256{
    0x22, 0x30, 0x00, 0xec, 0x2f, 0xa8, 0x07, 0xeb,
    0x84, 0xa9, 0x4f, 0xe4, 0x8c, 0x18, 0xd9, 0x5d,
    0xea, 0x7d, 0xb0, 0xc2, 0x95, 0xd8, 0xec, 0xf7,
    0x6b, 0x2a, 0xc4, 0xd9, 0x4d, 0x2f, 0xfd, 0xba,
};
inline constexpr std::array<std::uint8_t, 32> artifact_sha256{
    0x14, 0x6e, 0x32, 0x1f, 0x2c, 0x97, 0xe4, 0xd4,
    0x87, 0x5f, 0x0d, 0x44, 0x88, 0x05, 0x10, 0xc8,
    0x83, 0xa7, 0xae, 0xe6, 0x7e, 0xc1, 0x9f, 0xef,
    0x15, 0x8f, 0x3c, 0x9b, 0x6a, 0x3f, 0x92, 0x7d,
};

template <typename State>
consteval std::uint64_t StateAbi() {
    constexpr std::array offsets{
        std::uint64_t{sizeof(State)}, std::uint64_t{alignof(State)},
        std::uint64_t{sizeof(void*)}, std::uint64_t{offsetof(State, reg)},
        std::uint64_t{offsetof(State, pc)}, std::uint64_t{offsetof(State, ticks)},
        std::uint64_t{offsetof(State, nzcv)}, std::uint64_t{offsetof(State, memory_context)},
        std::uint64_t{offsetof(State, read_memory)}, std::uint64_t{offsetof(State, sp)},
        std::uint64_t{offsetof(State, write_memory)}, std::uint64_t{offsetof(State, vector)},
        std::uint64_t{offsetof(State, fpsr)}, std::uint64_t{offsetof(State, fpcr)},
        std::uint64_t{offsetof(State, read_memory128)}, std::uint64_t{offsetof(State, write_memory128)},
        std::uint64_t{offsetof(State, tpidrro)}, std::uint64_t{offsetof(State, consumed_cycles)},
        std::uint64_t{offsetof(State, mapped_base)}, std::uint64_t{offsetof(State, mapped_start)},
        std::uint64_t{offsetof(State, mapped_size)}, std::uint64_t{offsetof(State, memory_aborted)},
        std::uint64_t{offsetof(State, pending_svc)}, std::uint64_t{offsetof(State, get_cntpct)},
    };
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    for (const auto offset : offsets) hash = (hash ^ offset) * 0x100000001b3ULL;
    // The exported entry uses the Windows x64 void(ProbeState*) calling convention.
    return (hash ^ 0x7836345f656e7472ULL) * 0x100000001b3ULL;
}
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
// DLL exports are 64-bit values; slots 10-11 pin ABI and host features,
// and the last four contain SHA-256 of exact
// little-endian A64 instruction bytes in digest byte order.
using Metadata = std::array<std::uint64_t, 16>;
} // namespace Dynarmic::A64::HotTier::BatchPilot
