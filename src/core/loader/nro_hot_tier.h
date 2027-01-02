// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstdint>
#include <span>

#ifdef DYNARMIC_LLVM_AOT_NRO_EXPERIMENT
#include <openssl/evp.h>
#endif

namespace Loader {

enum class NroHotTierMode { None, Rank124, Batch7, Manifest };

constexpr NroHotTierMode SelectNroHotTierMode(const char* rank124, const char* batch7,
                                              const char* manifest) {
    // A malformed or conflicting AOT request must not fall through to a manifest.
    if (rank124 && batch7) return NroHotTierMode::None;
    if (rank124) return rank124[0] == '1' && rank124[1] == '\0'
                            ? NroHotTierMode::Rank124 : NroHotTierMode::None;
    if (batch7) return batch7[0] == '1' && batch7[1] == '\0' && !(manifest && *manifest)
                          ? NroHotTierMode::Batch7 : NroHotTierMode::None;
    return manifest && *manifest ? NroHotTierMode::Manifest : NroHotTierMode::None;
}

constexpr bool IsPinnedAmberlithNroLayout(std::uint64_t base, std::uint32_t text_offset,
                                          std::uint32_t text_size) {
    return base == 0x80171000 && text_offset == 0 && text_size == 2150400;
}

#ifdef DYNARMIC_LLVM_AOT_NRO_EXPERIMENT
inline bool MatchesNroImageSha256(std::span<const std::uint8_t> image,
                                  const std::array<std::uint8_t, 32>& expected) {
    std::array<std::uint8_t, 32> digest{};
    unsigned int length{};
    return EVP_Digest(image.data(), image.size(), digest.data(), &length, EVP_sha256(), nullptr) == 1 &&
           length == digest.size() && digest == expected;
}
#endif

} // namespace Loader
