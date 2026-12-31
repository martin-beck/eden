// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <memory>

namespace Tegra {

struct CompositeBufferOwner {
    std::shared_ptr<void> buffer;
    const void* consumer{};
};

} // namespace Tegra
