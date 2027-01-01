// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/interface/A64/config.h"
#include "dynarmic/ir/location_descriptor.h"

namespace Dynarmic::A64 {

// A profile address is only meaningful relative to the image it was recorded from.
// This validates individual code spans; the caller must still revoke an installed
// entry on instruction-cache invalidation or a change to the mapped image.
class HotBlockCandidate {
public:
    static std::optional<HotBlockCandidate> FromProfile(std::uint64_t pc,
                                                         std::uint64_t descriptor,
                                                         std::uint64_t recorded_base,
                                                         std::uint32_t text_offset,
                                                         std::uint32_t text_size,
                                                         std::vector<std::uint32_t> words) {
        if (pc < recorded_base || words.empty() || words.size() > 1024 || (pc & 3) != 0) {
            return std::nullopt;
        }
        const auto location = LocationDescriptor{IR::LocationDescriptor{descriptor}};
        if (location.PC() != pc || location.SingleStepping() || location.UniqueHash() != descriptor) {
            return std::nullopt;
        }
        const std::uint64_t offset = pc - recorded_base;
        const std::uint64_t text_end = std::uint64_t{text_offset} + text_size;
        if (offset < text_offset || offset >= text_end || words.size() > (text_end - offset) / 4) {
            return std::nullopt;
        }
        return HotBlockCandidate{offset, descriptor & ~LocationDescriptor::pc_mask, std::move(words)};
    }

    std::uint64_t ImageOffset() const { return image_offset; }
    std::size_t ByteSize() const { return words.size() * sizeof(std::uint32_t); }

    // Validate before precompilation at a new load address. A later code write
    // requires invalidation even if this method previously succeeded.
    std::optional<LocationDescriptor> Validate(UserCallbacks& callbacks, std::uint64_t load_base) const {
        if (image_offset > UINT64_MAX - load_base || words.empty() || words.size() > 1024) {
            return std::nullopt;
        }
        const std::uint64_t pc = load_base + image_offset;
        if ((pc & 3) != 0 || pc > UINT64_MAX - (words.size() - 1) * 4) {
            return std::nullopt;
        }
        const std::uint64_t descriptor = (pc & LocationDescriptor::pc_mask) | descriptor_flags;
        const auto location = LocationDescriptor{IR::LocationDescriptor{descriptor}};
        if (location.PC() != pc || location.SingleStepping() || location.UniqueHash() != descriptor) {
            return std::nullopt;
        }
        for (std::size_t i = 0; i < words.size(); ++i) {
            const auto code = callbacks.MemoryReadCode(pc + i * 4);
            if (!code || *code != words[i]) {
                return std::nullopt;
            }
        }
        return location;
    }

private:
    HotBlockCandidate(std::uint64_t image_offset, std::uint64_t descriptor_flags,
                      std::vector<std::uint32_t> words)
        : image_offset{image_offset}, descriptor_flags{descriptor_flags}, words{std::move(words)} {}

    std::uint64_t image_offset;
    std::uint64_t descriptor_flags;
    std::vector<std::uint32_t> words;
};

}  // namespace Dynarmic::A64
