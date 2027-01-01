// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <span>

#include "shader_recompiler/shader_info.h"
#include "video_core/engines/maxwell_3d.h"

namespace VideoCommon {

[[nodiscard]] inline bool CanAdvanceDeferredInstance(
    std::span<const Shader::Info> infos, const Tegra::Engines::Maxwell3D::Regs& regs) noexcept {
    if (infos.empty() || std::any_of(infos.begin(), infos.end(), [](const Shader::Info& info) {
            return info.loads[Shader::IR::Attribute::InstanceId] ||
                   info.loads[Shader::IR::Attribute::BaseInstance];
        })) {
        return false;
    }
    for (size_t index = 0; index < Tegra::Engines::Maxwell3D::Regs::NumVertexAttributes; ++index) {
        if (!infos.front().loads.Generic(index)) {
            continue;
        }
        const auto& attribute = regs.vertex_attrib_format[index];
        const size_t binding = attribute.buffer;
        if (!attribute.constant && regs.vertex_stream_instances.IsInstancingEnabled(binding) &&
            regs.vertex_streams[binding].frequency != 1) {
            return false;
        }
    }
    return true;
}

} // namespace VideoCommon
