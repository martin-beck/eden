// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/common_funcs.h"
#include "common/logging.h"
#include "common/performance_profile.h"
#include "core/amberlith_cpu_identity.h"
#include "core/core.h"
#include "core/file_sys/control_metadata.h"
#include "core/file_sys/romfs_factory.h"
#include "core/file_sys/vfs/vfs_offset.h"
#include "core/hle/kernel/code_set.h"
#include "core/hle/kernel/k_page_table.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/service/filesystem/filesystem.h"
#include "core/loader/nro.h"
#include "core/loader/nro_hot_tier.h"
#include "core/memory.h"

#ifdef DYNARMIC_LLVM_HOT_TIER_RUNTIME
#include "dynarmic/interface/A64/hot_block_manifest.h"
#endif
#ifdef DYNARMIC_LLVM_AOT_NRO_EXPERIMENT
#include "dynarmic/backend/x64/llvm_hot_tier_runtime.h"
#endif

#ifdef HAS_NCE
#include "core/arm/nce/patcher.h"
#endif

import common.alignment;
import common.memory;
import common.types;
import common;
import common.settings;

namespace Loader {

struct NroSegmentHeader {
    u32_le offset;
    u32_le size;
};
static_assert(sizeof(NroSegmentHeader) == 0x8, "NroSegmentHeader has incorrect size.");

struct NroHeader {
    INSERT_PADDING_BYTES(0x4);
    u32_le module_header_offset;
    u32 magic_ext1;
    u32 magic_ext2;
    u32_le magic;
    INSERT_PADDING_BYTES(0x4);
    u32_le file_size;
    INSERT_PADDING_BYTES(0x4);
    std::array<NroSegmentHeader, 3> segments; // Text, RoData, Data (in that order)
    u32_le bss_size;
    INSERT_PADDING_BYTES(0x44);
};
static_assert(sizeof(NroHeader) == 0x80, "NroHeader has incorrect size.");

struct ModHeader {
    u32_le magic;
    u32_le dynamic_offset;
    u32_le bss_start_offset;
    u32_le bss_end_offset;
    u32_le unwind_start_offset;
    u32_le unwind_end_offset;
    u32_le module_offset; // Offset to runtime-generated module object. typically equal to .bss base
};
static_assert(sizeof(ModHeader) == 0x1c, "ModHeader has incorrect size.");

struct AssetSection {
    u64_le offset;
    u64_le size;
};
static_assert(sizeof(AssetSection) == 0x10, "AssetSection has incorrect size.");

struct AssetHeader {
    u32_le magic;
    u32_le format_version;
    AssetSection icon;
    AssetSection nacp;
    AssetSection romfs;
};
static_assert(sizeof(AssetHeader) == 0x38, "AssetHeader has incorrect size.");

AppLoader_NRO::AppLoader_NRO(FileSys::VirtualFile file_) : AppLoader(std::move(file_)) {
    NroHeader nro_header{};
    if (file->ReadObject(&nro_header) != sizeof(NroHeader)) {
        return;
    }

    if (file->GetSize() >= nro_header.file_size + sizeof(AssetHeader)) {
        const u64 offset = nro_header.file_size;
        AssetHeader asset_header{};
        if (file->ReadObject(&asset_header, offset) != sizeof(AssetHeader)) {
            return;
        }

        if (asset_header.format_version != 0) {
            LOG_WARNING(Loader,
                        "NRO Asset Header has format {}, currently supported format is 0. If "
                        "strange glitches occur with metadata, check NRO assets.",
                        asset_header.format_version);
        }

        if (asset_header.magic != Common::MakeMagic('A', 'S', 'E', 'T')) {
            return;
        }

        if (asset_header.nacp.size > 0) {
            nacp = std::make_unique<FileSys::NACP>(std::make_shared<FileSys::OffsetVfsFile>(
                file, asset_header.nacp.size, offset + asset_header.nacp.offset, "Control.nacp"));
        }

        if (asset_header.romfs.size > 0) {
            romfs = std::make_shared<FileSys::OffsetVfsFile>(
                file, asset_header.romfs.size, offset + asset_header.romfs.offset, "game.romfs");
        }

        if (asset_header.icon.size > 0) {
            icon_data = file->ReadBytes(asset_header.icon.size, offset + asset_header.icon.offset);
        }
    }
}

AppLoader_NRO::~AppLoader_NRO() = default;

FileType AppLoader_NRO::IdentifyType(const FileSys::VirtualFile& nro_file) {
    // Read NSO header
    NroHeader nro_header{};
    if (sizeof(NroHeader) != nro_file->ReadObject(&nro_header)) {
        return FileType::Error;
    }
    if (nro_header.magic == Common::MakeMagic('N', 'R', 'O', '0')) {
        return FileType::NRO;
    }
    return FileType::Error;
}

bool AppLoader_NRO::IsHomebrew() {
    // Read NSO header
    NroHeader nro_header{};
    if (sizeof(NroHeader) != file->ReadObject(&nro_header)) {
        return false;
    }
    return nro_header.magic_ext1 == Common::MakeMagic('H', 'O', 'M', 'E') &&
           nro_header.magic_ext2 == Common::MakeMagic('B', 'R', 'E', 'W');
}

static constexpr u32 PageAlignSize(u32 size) {
    return static_cast<u32>((size + Core::Memory::YUZU_PAGEMASK) & ~Core::Memory::YUZU_PAGEMASK);
}

#ifdef DYNARMIC_LLVM_HOT_TIER_RUNTIME
static std::optional<std::vector<Dynarmic::A64::HotBlockCandidate>> ReadHotTierManifest(
    const std::string& path, const std::vector<u8>& image, const NroHeader& header) try {
    const auto file_path = std::filesystem::u8path(path);
    if (std::filesystem::file_size(file_path) > 16 * 1024 * 1024) return std::nullopt;
    std::ifstream input{file_path};
    if (!input) return std::nullopt;
    const auto number = [](std::string_view text, int base) -> std::optional<u64> {
        if (base == 16 && text.starts_with("0x")) text.remove_prefix(2);
        u64 value{};
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, base);
        if (text.empty() || error != std::errc{} || end != text.data() + text.size()) return std::nullopt;
        return value;
    };
    std::string line, magic, version, base_text, work_text, offset_text, size_text, count_text, hash, extra;
    if (!std::getline(input, line)) return std::nullopt;
    std::istringstream fields{line};
    if (!(fields >> magic >> version >> base_text >> work_text >> offset_text >> size_text >> count_text >> hash) ||
        fields >> extra || magic != "EDEN_A64_IR_CANDIDATES" || version != "3" || hash.size() != 64) {
        return std::nullopt;
    }
    const auto base = number(base_text, 16), work = number(work_text, 10);
    const auto offset = number(offset_text, 10), size = number(size_text, 10), count = number(count_text, 10);
    const u64 text_offset = header.segments[0].offset;
    const u64 text_size = header.segments[0].size;
    if (!base || !work || *work == 0 || !offset || !size || !count || *count == 0 || *count > 16384 ||
        *offset != text_offset || *size != text_size || text_offset > image.size() ||
        text_size > image.size() - text_offset ||
        !std::ranges::all_of(hash, [](unsigned char ch) { return (ch >= '0' && ch <= '9') ||
                                                             (ch >= 'a' && ch <= 'f'); })) {
        return std::nullopt;
    }
    std::vector<Dynarmic::A64::HotBlockCandidate> candidates;
    candidates.reserve(static_cast<std::size_t>(*count));
    std::unordered_set<u64> seen;
    for (u64 i = 0; i < *count; ++i) {
        std::string pc_text, descriptor_text, cycles_text, executions_text;
        if (!std::getline(input, line)) return std::nullopt;
        std::istringstream entry{line};
        if (!(entry >> pc_text >> descriptor_text >> cycles_text >> executions_text)) return std::nullopt;
        const auto pc = number(pc_text, 16), descriptor = number(descriptor_text, 16);
        const auto cycles = number(cycles_text, 10), executions = number(executions_text, 10);
        if (!pc || !descriptor || !cycles || *cycles == 0 || *cycles > 1024 || !executions || *executions == 0) {
            return std::nullopt;
        }
        std::vector<u32> words;
        words.reserve(static_cast<std::size_t>(*cycles));
        for (u64 j = 0; j < *cycles; ++j) {
            std::string encoded;
            if (!(entry >> encoded)) return std::nullopt;
            const auto word = number(encoded, 16);
            if (!word || *word > UINT32_MAX) return std::nullopt;
            words.push_back(static_cast<u32>(*word));
        }
        if (entry >> extra) return std::nullopt;
        auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
            *pc, *descriptor, *base, static_cast<u32>(text_offset), static_cast<u32>(text_size), words);
        if (!candidate || !seen.insert(candidate->ImageOffset()).second) return std::nullopt;
        for (u64 j = 0; j < *cycles; ++j) {
            u32 encoded{};
            std::memcpy(&encoded, image.data() + candidate->ImageOffset() + j * 4, sizeof(encoded));
            if (encoded != words[j]) return std::nullopt;
        }
        candidates.push_back(std::move(*candidate));
    }
    while (std::getline(input, line)) if (!line.empty()) return std::nullopt;
    return candidates;
} catch (...) {
    return std::nullopt;
}
#endif

#ifdef DYNARMIC_LLVM_AOT_NRO_EXPERIMENT
static bool IsPinnedAmberlithImage(const std::vector<u8>& image) {
    return MatchesNroImageSha256(image, Core::PinnedAmberlithNroSha256);
}

static constexpr std::array<u8, 32> PinnedAmberlithRank124DllSha256{
    0x7b, 0x15, 0x45, 0x81, 0x74, 0x60, 0x58, 0x97, 0xf1, 0x2d, 0x81,
    0x37, 0xb7, 0xe9, 0xfa, 0x26, 0x72, 0xf1, 0x55, 0xf5, 0xd0, 0x88,
    0x02, 0x6c, 0x88, 0x56, 0x1d, 0x60, 0x59, 0x13, 0xf6, 0x87,
};
#endif

static bool LoadNroImpl(Core::System& system, Kernel::KProcess& process,
                        const std::vector<u8>& data) {
    if (data.size() < sizeof(NroHeader)) {
        return {};
    }

    // Read NSO header
    NroHeader nro_header{};
    std::memcpy(&nro_header, data.data(), sizeof(NroHeader));
    if (nro_header.magic != Common::MakeMagic('N', 'R', 'O', '0')) {
        return {};
    }

    // Build program image
    std::vector<u8> program_image(PageAlignSize(nro_header.file_size));
    std::memcpy(program_image.data(), data.data(), program_image.size());
    if (program_image.size() != PageAlignSize(nro_header.file_size)) {
        return {};
    }

    Kernel::CodeSet codeset;
    for (std::size_t i = 0; i < nro_header.segments.size(); ++i) {
        codeset.segments[i].addr = nro_header.segments[i].offset;
        codeset.segments[i].offset = nro_header.segments[i].offset;
        codeset.segments[i].size = PageAlignSize(nro_header.segments[i].size);
    }

    // Default .bss to NRO header bss size if MOD0 section doesn't exist
    u32 bss_size{PageAlignSize(nro_header.bss_size)};

    // Read MOD header
    ModHeader mod_header{};
    std::memcpy(&mod_header, program_image.data() + nro_header.module_header_offset,
                sizeof(ModHeader));

    const bool has_mod_header{mod_header.magic == Common::MakeMagic('M', 'O', 'D', '0')};
    if (has_mod_header) {
        // Resize program image to include .bss section and page align each section
        bss_size = PageAlignSize(mod_header.bss_end_offset - mod_header.bss_start_offset);
    }

    codeset.DataSegment().size += bss_size;
    program_image.resize(static_cast<u32>(program_image.size()) + bss_size);
    struct ConfigEntry {
        u32_le key;
        u32_le flags;
        u64_le value[2];
    };
    static_assert(sizeof(ConfigEntry) == 0x18);
    // AArch64 encoding for svc #0x7 (ExitProcess).
    constexpr u32 kSvcExitProcessInstruction = 0xD40000E1;
    constexpr size_t kNumEntries = 4; // MainThreadHandle, AppletType, Argv, EndOfList
    constexpr size_t kConfigTableSize = kNumEntries * sizeof(ConfigEntry);
    std::string argv_string;
    size_t args_offset_in_image = 0;
    std::optional<size_t> exit_process_offset_in_image;
    const auto& program_args = Settings::values.program_args.GetValue();
    if (!program_args.empty()) {
        argv_string = "homebrew ";
        argv_string += program_args;
        argv_string.push_back('\0');

        const auto& code = codeset.CodeSegment();
        const size_t code_end = (std::min)(program_image.size(), code.offset + code.size);
        for (size_t offset = code.offset; offset + sizeof(u32) <= code_end; offset += sizeof(u32)) {
            u32 instruction{};
            std::memcpy(&instruction, program_image.data() + offset, sizeof(instruction));
            if (instruction == kSvcExitProcessInstruction) {
                exit_process_offset_in_image = offset;
                break;
            }
        }
        if (!exit_process_offset_in_image) {
            LOG_WARNING(Loader,
                        "Unable to find svcExitProcess in NRO; returning from main may fault");
        }

        const size_t entries_and_argv =
            Common::AlignUp(kConfigTableSize + argv_string.size(), Core::Memory::YUZU_PAGESIZE);

        args_offset_in_image = program_image.size();
        codeset.DataSegment().size += static_cast<u32>(entries_and_argv);
        program_image.resize(args_offset_in_image + entries_and_argv);
    }
    size_t image_size = program_image.size();

#ifdef HAS_NCE
    const auto& code = codeset.CodeSegment();

    // NROs always have a 39-bit address space.
    Settings::SetNceEnabled(true);

    // Create NCE patcher
    Core::NCE::Patcher patch{};

    if (Settings::IsNceEnabled()) {
        // Patch SVCs and MRS calls in the guest code
        patch.PatchText(program_image, code);

        // We only support PostData patching for NROs.
        ASSERT(patch.GetPatchMode() == Core::NCE::PatchMode::PostData);

        // Update patch section.
        auto& patch_segment = codeset.PatchSegment();
        patch_segment.addr = image_size;
        patch_segment.size = static_cast<u32>(patch.GetSectionSize());

        // Add patch section size to the module size.
        image_size += patch_segment.size;
    }
#endif

    // Enable direct memory mapping in case of NCE.
    const u64 fastmem_base = [&]() -> size_t {
        if (Settings::IsNceEnabled()) {
            auto& buffer = system.DeviceMemory().buffer;
            buffer.EnableDirectMappedAddress();
            return reinterpret_cast<u64>(buffer.VirtualBasePointer());
        }
        return 0;
    }();

    // TODO: this is bad form of ASLR, it sucks
    std::uintptr_t aslr_offset = ((::Settings::values.rng_seed_enabled.GetValue()
        ? ::Settings::values.rng_seed.GetValue() : Common::Random::Random64(0)) << 12) & 0xfff000;

    // Setup the process code layout
    if (process
            .LoadFromMetadata(system.Kernel(), FileSys::ProgramMetadata::GetDefault(), image_size, fastmem_base, aslr_offset)
            .IsError()) {
        return false;
    }

    // Relocate code patch and copy to the program_image if running under NCE.
    // This needs to be after LoadFromMetadata so we can use the process entry point.
#ifdef HAS_NCE
    if (Settings::IsNceEnabled()) {
        patch.RelocateAndCopy(process.GetEntryPoint(), code, program_image,
                              &process.GetPostHandlers());
    }
#endif

    // Load codeset for current process
    codeset.memory = std::move(program_image);
    process.LoadModule(system.Kernel(), std::move(codeset), process.GetEntryPoint());
#ifdef DYNARMIC_LLVM_HOT_TIER_RUNTIME
    const char* aot_opt_in = std::getenv("EDEN_A64_AOT_NRO_ONLY");
    const char* batch_opt_in = std::getenv("EDEN_A64_AOT_BATCH7");
    const char* manifest_path = std::getenv("EDEN_A64_HOT_TIER_MANIFEST");
    const auto hot_tier_mode = SelectNroHotTierMode(aot_opt_in, batch_opt_in, manifest_path);
    if (hot_tier_mode == NroHotTierMode::None && (aot_opt_in || batch_opt_in)) {
        LOG_WARNING(Loader, "Pinned Amberlith NRO AOT rejected: conflicting or malformed opt-in");
    } else if (hot_tier_mode == NroHotTierMode::Rank124) {
#ifdef DYNARMIC_LLVM_AOT_NRO_EXPERIMENT
            constexpr u64 pinned_base = 0x80171000;
            constexpr u64 pinned_pc = 0x801f93c0;
            constexpr u32 pinned_text_size = 2150400;
            const char* dll_path = std::getenv("EDEN_A64_AOT_NRO_DLL");
            if (!IsPinnedAmberlithNroLayout(GetInteger(process.GetEntryPoint()),
                                            nro_header.segments[0].offset, nro_header.segments[0].size) ||
                !IsPinnedAmberlithImage(data) || !dll_path || !*dll_path) {
                LOG_WARNING(Loader, "Pinned Amberlith NRO AOT rejected: image, base or DLL path mismatch");
            } else {
                const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
                    pinned_pc, pinned_pc, pinned_base, 0, pinned_text_size,
                    {0x7100103f, 0x54000508});
                if (!candidate) {
                    LOG_WARNING(Loader, "Pinned Amberlith NRO AOT candidate is invalid");
                } else {
                    std::optional<std::filesystem::path> artifact_path;
                    try {
                        artifact_path = std::filesystem::u8path(dll_path);
                    } catch (const std::exception&) {
                        LOG_WARNING(Loader, "Pinned Amberlith NRO AOT rejected: invalid DLL path");
                    }
                    if (artifact_path) {
                        const bool installed = process.InstallPinnedAmberlithAot(*candidate, pinned_base,
                            *artifact_path, PinnedAmberlithRank124DllSha256);
                        LOG_INFO(Loader, "Pinned Amberlith NRO AOT {}", installed ? "installed" : "rejected");
                    }
                }
            }
#else
            LOG_WARNING(Loader, "Pinned Amberlith NRO AOT requested but not built");
#endif
    } else if (hot_tier_mode == NroHotTierMode::Batch7) {
#ifdef DYNARMIC_LLVM_AOT_NRO_EXPERIMENT
        const char* dll_path = std::getenv("EDEN_A64_AOT_BATCH7_DLL");
        const u64 load_base = GetInteger(process.GetEntryPoint());
        if (!IsPinnedAmberlithNroLayout(load_base, nro_header.segments[0].offset,
                                        nro_header.segments[0].size) ||
            !process.Is64Bit() || Settings::IsNceEnabled() || !IsPinnedAmberlithImage(data) ||
            !dll_path || !*dll_path) {
            LOG_WARNING(Loader, "Pinned Amberlith batch-seven AOT rejected: image, CPU, base or DLL path mismatch");
        } else {
            const auto candidates = Dynarmic::A64::HotTier::PinnedAmberlithBatch7Candidates(
                load_base, nro_header.segments[0].size);
            std::optional<std::filesystem::path> artifact_path;
            try {
                artifact_path = std::filesystem::u8path(dll_path);
            } catch (const std::exception&) {
                LOG_WARNING(Loader, "Pinned Amberlith batch-seven AOT rejected: invalid DLL path");
            }
            if (candidates && artifact_path) {
                const bool installed = process.InstallPinnedAmberlithBatch7(
                    *candidates, load_base, *artifact_path, Core::PinnedAmberlithNroSha256);
                LOG_INFO(Loader, "Pinned Amberlith batch-seven AOT {}", installed ? "installed" : "rejected");
            }
        }
#else
        LOG_WARNING(Loader, "Pinned Amberlith batch-seven AOT requested but not built");
#endif
    } else if (hot_tier_mode == NroHotTierMode::Manifest) {
        const auto candidates = ReadHotTierManifest(manifest_path, data, nro_header);
        if (!candidates) {
            LOG_WARNING(Loader, "Invalid A64 hot-tier manifest for this NRO: {}", manifest_path);
        } else {
            const auto prepared = process.InstallHotTier(*candidates, GetInteger(process.GetEntryPoint()));
            LOG_INFO(Loader, "Prepared {} of {} A64 hot-tier NRO blocks", prepared, candidates->size());
        }
    }
#endif
    if (!Common::PerformanceProfile::SetCandidateLoadBase(GetInteger(process.GetEntryPoint()))) {
        LOG_ERROR(Loader, "Unable to load performance-profile candidates for NRO base {:#x}",
                  GetInteger(process.GetEntryPoint()));
    }
    if (!argv_string.empty()) {
        constexpr u32 kEntryEndOfList = 0;
        constexpr u32 kEntryMainThreadHandle = 1;
        constexpr u32 kEntryArgv = 5;
        constexpr u32 kEntryAppletType = 7;
        constexpr u32 kAppletTypeApplication = 0;

        const u64 base = GetInteger(process.GetEntryPoint());
        const u64 config_addr = base + args_offset_in_image;
        const u64 argv_addr = config_addr + kConfigTableSize;

        const ConfigEntry entries[kNumEntries] = {
            {kEntryMainThreadHandle, 0, {0, 0}}, // Value[0] patched in Run()
            {kEntryAppletType,       0, {kAppletTypeApplication, 0}},
            {kEntryArgv,             0, {0, argv_addr}},
            {kEntryEndOfList,        0, {0, 0}},
        };
        process.GetMemory().WriteBlock(Common::ProcessAddress{config_addr}, entries, sizeof(entries));
        process.GetMemory().WriteBlock(Common::ProcessAddress{argv_addr}, argv_string.data(), argv_string.size());
        constexpr size_t kMainThreadHandleValueOffset = offsetof(ConfigEntry, value);
        process.SetArgPointer(Kernel::KProcessAddress{config_addr});
        if (exit_process_offset_in_image) {
            process.SetArgReturnAddress(Kernel::KProcessAddress{base + *exit_process_offset_in_image});
        }
        process.SetMainThreadHandleAddr(Kernel::KProcessAddress{config_addr + kMainThreadHandleValueOffset});
    }

    return true;
}

bool AppLoader_NRO::LoadNro(Core::System& system, Kernel::KProcess& process,
                            const FileSys::VfsFile& nro_file) {
    return LoadNroImpl(system, process, nro_file.ReadAllBytes());
}

AppLoader_NRO::LoadResult AppLoader_NRO::Load(Kernel::KProcess& process, Core::System& system) {
    if (is_loaded) {
        return {ResultStatus::ErrorAlreadyLoaded, {}};
    }

    if (!LoadNro(system, process, *file)) {
        return {ResultStatus::ErrorLoadingNRO, {}};
    }

    u64 program_id{};
    ReadProgramId(program_id);
    system.GetFileSystemController().RegisterProcess(
        process.GetProcessId(), program_id,
        std::make_unique<FileSys::RomFSFactory>(*this, system.GetContentProvider(),
                                                system.GetFileSystemController()));

    is_loaded = true;
    return {ResultStatus::Success, LoadParameters{Kernel::KThread::DefaultThreadPriority,
                                                  Core::Memory::DEFAULT_STACK_SIZE}};
}

ResultStatus AppLoader_NRO::ReadIcon(std::vector<u8>& buffer) {
    if (icon_data.empty()) {
        return ResultStatus::ErrorNoIcon;
    }

    buffer = icon_data;
    return ResultStatus::Success;
}

ResultStatus AppLoader_NRO::ReadProgramId(u64& out_program_id) {
    if (nacp == nullptr) {
        return ResultStatus::ErrorNoControl;
    }

    out_program_id = nacp->GetTitleId();
    return ResultStatus::Success;
}

ResultStatus AppLoader_NRO::ReadRomFS(FileSys::VirtualFile& dir) {
    if (romfs == nullptr) {
        return ResultStatus::ErrorNoRomFS;
    }

    dir = romfs;
    return ResultStatus::Success;
}

ResultStatus AppLoader_NRO::ReadTitle(std::string& title) {
    if (nacp == nullptr) {
        return ResultStatus::ErrorNoControl;
    }

    title = nacp->GetApplicationName();
    return ResultStatus::Success;
}

ResultStatus AppLoader_NRO::ReadControlData(FileSys::NACP& control) {
    if (nacp == nullptr) {
        return ResultStatus::ErrorNoControl;
    }

    control = *nacp;
    return ResultStatus::Success;
}

bool AppLoader_NRO::IsRomFSUpdatable() const {
    return false;
}

} // namespace Loader
