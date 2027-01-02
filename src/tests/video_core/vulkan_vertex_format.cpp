// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/fixed_pipeline_state.h"
#include "video_core/renderer_vulkan/maxwell_to_vk.h"

TEST_CASE("BGRA vertex input has a distinct packed pipeline key", "[video_core]") {
    Vulkan::FixedPipelineState::VertexAttribute rgba{};
    rgba.raw = 0;
    rgba.enabled.Assign(1);
    rgba.size.Assign(static_cast<u32>(Vulkan::Maxwell::VertexAttribute::Size::Size_R8_G8_B8_A8));
    rgba.type.Assign(static_cast<u32>(Vulkan::Maxwell::VertexAttribute::Type::UNorm));

    auto bgra = rgba;
    bgra.bgra.Assign(1);
    REQUIRE(bgra.raw != rgba.raw);
    REQUIRE(bgra.Type() == rgba.Type());
    REQUIRE(bgra.Size() == rgba.Size());
    REQUIRE(bgra.bgra == 1);
    REQUIRE(rgba.bgra == 0);
}

TEST_CASE("BGRA vertex format selection is limited to RGBA8 UNorm", "[video_core]") {
    using Attribute = Vulkan::Maxwell::VertexAttribute;
    using Vulkan::MaxwellToVK::BgraVertexFormat;

    REQUIRE(BgraVertexFormat(Attribute::Type::UNorm, Attribute::Size::Size_R8_G8_B8_A8,
                             true) == VK_FORMAT_B8G8R8A8_UNORM);
    REQUIRE(BgraVertexFormat(Attribute::Type::UNorm, Attribute::Size::Size_R8_G8_B8_A8,
                             false) == VK_FORMAT_UNDEFINED);
    REQUIRE(BgraVertexFormat(Attribute::Type::SNorm, Attribute::Size::Size_R8_G8_B8_A8,
                             true) == VK_FORMAT_UNDEFINED);
    REQUIRE(BgraVertexFormat(Attribute::Type::UNorm, Attribute::Size::Size_R8_G8_B8,
                             true) == VK_FORMAT_UNDEFINED);
}
