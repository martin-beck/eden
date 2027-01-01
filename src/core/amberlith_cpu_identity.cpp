// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "core/amberlith_cpu_identity.h"

#include <algorithm>
#include <array>
#include <memory>

#include <openssl/evp.h>

#include "core/file_sys/vfs/vfs.h"

namespace Core {

bool IsAmberlithCpuTimerNro(const FileSys::VirtualFile& file, bool enabled,
                            const std::array<std::uint8_t, 32>& expected) {
    constexpr std::size_t MaxNroSize = 64 * 1024 * 1024;
    constexpr std::size_t ChunkSize = 64 * 1024;
    if (!enabled || !file || file->GetSize() == 0 || file->GetSize() > MaxNroSize) {
        return false;
    }

    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx{EVP_MD_CTX_new(), EVP_MD_CTX_free};
    if (!ctx || EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr) != 1) {
        return false;
    }

    std::array<std::uint8_t, ChunkSize> buffer{};
    const auto size = file->GetSize();
    for (std::size_t offset = 0; offset < size;) {
        const auto requested = (std::min)(buffer.size(), size - offset);
        const auto read = file->Read(buffer.data(), requested, offset);
        if (read == 0 || read > requested || EVP_DigestUpdate(ctx.get(), buffer.data(), read) != 1) {
            return false;
        }
        offset += read;
    }

    std::array<std::uint8_t, 32> actual{};
    unsigned int length{};
    return EVP_DigestFinal_ex(ctx.get(), actual.data(), &length) == 1 &&
           length == actual.size() && actual == expected;
}

} // namespace Core
