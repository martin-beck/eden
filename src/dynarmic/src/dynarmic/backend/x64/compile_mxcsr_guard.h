// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <xmmintrin.h>

import common.types;

namespace Dynarmic::Backend::X64 {

class ScopedCompileGuestMxcsr {
public:
    ScopedCompileGuestMxcsr(u32& guest_mxcsr, bool in_jit_code)
            : guest_mxcsr(guest_mxcsr), previous_mxcsr(_mm_getcsr()), in_jit_code(in_jit_code) {
        if (in_jit_code) {
            // Capture guest flags before compilation; callbacks may subsequently update FPCR/FPSR.
            guest_mxcsr = previous_mxcsr;
        }
    }

    ~ScopedCompileGuestMxcsr() {
        _mm_setcsr(in_jit_code ? guest_mxcsr : previous_mxcsr);
    }

    ScopedCompileGuestMxcsr(const ScopedCompileGuestMxcsr&) = delete;
    ScopedCompileGuestMxcsr& operator=(const ScopedCompileGuestMxcsr&) = delete;

private:
    u32& guest_mxcsr;
    u32 previous_mxcsr;
    bool in_jit_code;
};

}  // namespace Dynarmic::Backend::X64
