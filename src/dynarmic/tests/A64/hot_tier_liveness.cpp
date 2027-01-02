// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#ifdef _WIN32
#include <windows.h>
#endif

#include "dynarmic/backend/x64/hot_tier_liveness.h"
#include "dynarmic/backend/x64/llvm_hot_tier_runtime.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/A64/precompiled_blocks.h"
#include "dynarmic/tests/A64/testenv.h"

namespace {

struct ScopedLivenessPath {
    std::optional<std::string> previous;

    ScopedLivenessPath() {
        if (const char* value = std::getenv("EDEN_A64_HOT_TIER_LIVENESS_JSONL")) previous = value;
    }
    ~ScopedLivenessPath() { Set(previous ? previous->c_str() : nullptr); }

    static void Set(const char* value) {
#ifdef _WIN32
        _putenv_s("EDEN_A64_HOT_TIER_LIVENESS_JSONL", value ? value : "");
#else
        if (value) setenv("EDEN_A64_HOT_TIER_LIVENESS_JSONL", value, 1);
        else unsetenv("EDEN_A64_HOT_TIER_LIVENESS_JSONL");
#endif
    }
};

struct ScopedRoutePath {
    std::optional<std::string> previous;

    ScopedRoutePath() {
        if (const char* value = std::getenv("EDEN_A64_HOT_TIER_ROUTE_JSONL")) previous = value;
    }
    ~ScopedRoutePath() { Set(previous ? previous->c_str() : nullptr); }

    static void Set(const char* value) {
#ifdef _WIN32
        _putenv_s("EDEN_A64_HOT_TIER_ROUTE_JSONL", value ? value : "");
#else
        if (value) setenv("EDEN_A64_HOT_TIER_ROUTE_JSONL", value, 1);
        else unsetenv("EDEN_A64_HOT_TIER_ROUTE_JSONL");
#endif
    }
};

struct ScopedPageTableReads {
    std::optional<std::string> previous;

    ScopedPageTableReads() {
        if (const char* value = std::getenv("EDEN_A64_HOT_TIER_PAGE_TABLE_READS")) previous = value;
        Set("1");
    }
    ~ScopedPageTableReads() {
#ifdef _WIN32
        _putenv_s("EDEN_A64_HOT_TIER_PAGE_TABLE_READS", previous ? previous->c_str() : "");
#else
        if (previous) setenv("EDEN_A64_HOT_TIER_PAGE_TABLE_READS", previous->c_str(), 1);
        else unsetenv("EDEN_A64_HOT_TIER_PAGE_TABLE_READS");
#endif
    }

    static void Set(const char* value) {
#ifdef _WIN32
        _putenv_s("EDEN_A64_HOT_TIER_PAGE_TABLE_READS", value);
#else
        setenv("EDEN_A64_HOT_TIER_PAGE_TABLE_READS", value, 1);
#endif
    }
};

struct ScopedMinWords {
    std::optional<std::string> previous;

    ScopedMinWords() {
        if (const char* value = std::getenv("EDEN_A64_HOT_TIER_MIN_WORDS")) previous = value;
#ifdef _WIN32
        _putenv_s("EDEN_A64_HOT_TIER_MIN_WORDS", "");
#else
        unsetenv("EDEN_A64_HOT_TIER_MIN_WORDS");
#endif
    }
    ~ScopedMinWords() {
#ifdef _WIN32
        _putenv_s("EDEN_A64_HOT_TIER_MIN_WORDS", previous ? previous->c_str() : "");
#else
        if (previous) setenv("EDEN_A64_HOT_TIER_MIN_WORDS", previous->c_str(), 1);
        else unsetenv("EDEN_A64_HOT_TIER_MIN_WORDS");
#endif
    }
};

struct ScopedLinkExperiment {
    std::optional<std::string> previous;

    explicit ScopedLinkExperiment(bool enabled) {
        if (const char* value = std::getenv("EDEN_A64_PRECOMPILED_LINK_EXPERIMENT")) previous = value;
        Set(enabled ? "1" : "");
    }
    ~ScopedLinkExperiment() { Set(previous ? previous->c_str() : ""); }

    static void Set(const char* value) {
#ifdef _WIN32
        _putenv_s("EDEN_A64_PRECOMPILED_LINK_EXPERIMENT", value);
#else
        if (*value) setenv("EDEN_A64_PRECOMPILED_LINK_EXPERIMENT", value, 1);
        else unsetenv("EDEN_A64_PRECOMPILED_LINK_EXPERIMENT");
#endif
    }
};

struct ScopedRsbExperiment {
    std::optional<std::string> previous;

    explicit ScopedRsbExperiment(const char* value) {
        if (const char* old = std::getenv("EDEN_A64_PRECOMPILED_RSB_EXPERIMENT")) previous = old;
        Set(value);
    }
    ~ScopedRsbExperiment() { Set(previous ? previous->c_str() : ""); }

    static void Set(const char* value) {
#ifdef _WIN32
        _putenv_s("EDEN_A64_PRECOMPILED_RSB_EXPERIMENT", value);
#else
        if (*value) setenv("EDEN_A64_PRECOMPILED_RSB_EXPERIMENT", value, 1);
        else unsetenv("EDEN_A64_PRECOMPILED_RSB_EXPERIMENT");
#endif
    }
};

struct ScopedFastDispatchExperiment {
    std::optional<std::string> previous;

    explicit ScopedFastDispatchExperiment(const char* value) {
        if (const char* old = std::getenv("EDEN_A64_PRECOMPILED_FAST_DISPATCH_EXPERIMENT")) previous = old;
        Set(value);
    }
    ~ScopedFastDispatchExperiment() { Set(previous ? previous->c_str() : ""); }

    static void Set(const char* value) {
#ifdef _WIN32
        _putenv_s("EDEN_A64_PRECOMPILED_FAST_DISPATCH_EXPERIMENT", value);
#else
        if (*value) setenv("EDEN_A64_PRECOMPILED_FAST_DISPATCH_EXPERIMENT", value, 1);
        else unsetenv("EDEN_A64_PRECOMPILED_FAST_DISPATCH_EXPERIMENT");
#endif
    }
};

struct TemporaryJsonl {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("eden-hot-liveness-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".jsonl");

    ~TemporaryJsonl() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }
};

struct RouteSinkFixture {
    std::string output;
    std::size_t calls{};
    bool partial{};

    static bool Write(std::string_view text, void* context) noexcept {
        auto& self = *static_cast<RouteSinkFixture*>(context);
        ++self.calls;
        self.output.append(text.substr(0, self.partial ? 3 : text.size()));
        return !self.partial;
    }
};

struct Snapshot {
    bool final{};
    std::uint64_t selected_dispatches{};
    std::uint64_t jit_dispatches{};
    std::uint64_t precompiled_entries{};
    std::uint64_t jit_entries{};
    std::uint64_t precompiled_to_jit{};
    std::uint64_t jit_to_precompiled{};
    std::string last_descriptor;
    std::string last_pc;
    std::uint64_t bridge_entries{};
    std::uint64_t bridge_exits{};
    std::uint64_t bridge_in_flight{};
    std::string last_bridge_descriptor;
    std::string last_bridge_pc;
    struct Active {
        std::uint64_t core{};
        std::string descriptor;
        std::string pc;
    };
    std::vector<Active> active;
    std::uint64_t active_untracked{};
    std::uint64_t scalar_callback_reads{};
    std::uint64_t scalar_callback_writes{};
    std::uint64_t page_table_hits{};
    std::uint64_t page_table_fallbacks{};
};

// The reporter emits a fixed, whitespace-free schema; reject partial or changed records.
struct SnapshotReader {
    std::string_view text;

    bool Consume(std::string_view token) {
        if (!text.starts_with(token)) return false;
        text.remove_prefix(token.size());
        return true;
    }
    bool UInt(std::uint64_t& value) {
        const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
        if (result.ec != std::errc{} || result.ptr == text.data()) return false;
        text.remove_prefix(result.ptr - text.data());
        return true;
    }
    bool String(std::string& value) {
        if (!Consume("\"")) return false;
        const auto end = text.find('"');
        if (end == text.npos) return false;
        value.assign(text.substr(0, end));
        text.remove_prefix(end + 1);
        return true;
    }
    bool Field(std::string_view name) {
        return Consume(",\"") && Consume(name) && Consume("\":");
    }
    bool Field(std::string_view name, std::uint64_t& value) { return Field(name) && UInt(value); }
    bool Field(std::string_view name, std::string& value) { return Field(name) && String(value); }
};

struct RouteSnapshot {
    bool final{};
    std::uint64_t segment_overflow{};
    struct Row {
        std::string descriptor;
        std::string tier;
        std::uint64_t entries{};
        std::uint64_t incoming{};
    };
    struct Segment {
        std::uint64_t id{}, core{}, registered{};
        std::vector<Row> rows;
        std::uint64_t overflow_precompiled_entries{}, overflow_precompiled_incoming{};
        std::uint64_t overflow_jit_entries{}, overflow_jit_incoming{};
    };
    std::vector<Segment> segments;
};

std::optional<RouteSnapshot> ParseRouteSnapshot(std::string_view line) {
    SnapshotReader r{line};
    RouteSnapshot s;
    std::uint64_t ignored{};
    std::string scope;
    if (!r.Consume("{\"schema\":") || !r.UInt(ignored) || ignored != 1 ||
        !r.Field("session_start_unix_ms", ignored) || !r.Field("seq", ignored) ||
        !r.Field("final") || !(r.Consume("true") ? (s.final = true) : r.Consume("false")) ||
        !r.Field("scope", scope) || scope != "executed_block_entry" ||
        !r.Field("edge_scope", scope) || scope != "incoming_other_tier_by_destination_descriptor" ||
        !r.Field("sample_consistency", scope) || scope != "relaxed" ||
        !r.Field("segment_overflow", s.segment_overflow) || !r.Field("segments") || !r.Consume("[")) return {};
    while (!r.Consume("]")) {
        RouteSnapshot::Segment segment;
        if ((!s.segments.empty() && !r.Consume(",")) || !r.Consume("{\"id\":") || !r.UInt(segment.id) ||
            !r.Field("core", segment.core) || !r.Field("registered", segment.registered) ||
            !r.Field("rows") || !r.Consume("[")) return {};
        while (!r.Consume("]")) {
            RouteSnapshot::Row row;
            if ((!segment.rows.empty() && !r.Consume(",")) || !r.Consume("{\"descriptor\":") ||
                !r.String(row.descriptor) || !r.Field("tier", row.tier) ||
                !r.Field("entries", row.entries) || !r.Field("incoming_other_tier", row.incoming) ||
                !r.Consume("}")) return {};
            segment.rows.push_back(std::move(row));
        }
        if (!r.Field("overflow_precompiled_entries", segment.overflow_precompiled_entries) ||
            !r.Field("overflow_precompiled_incoming", segment.overflow_precompiled_incoming) ||
            !r.Field("overflow_jit_entries", segment.overflow_jit_entries) ||
            !r.Field("overflow_jit_incoming", segment.overflow_jit_incoming) || !r.Consume("}")) return {};
        s.segments.push_back(std::move(segment));
    }
    if (!r.Consume("}") || !r.text.empty()) return {};
    return s;
}

std::optional<Snapshot> ParseSnapshot(std::string_view line) {
    SnapshotReader r{line};
    Snapshot s;
    std::uint64_t ignored{};
    std::string scope;
    std::string consistency;
    if (!r.Consume("{\"schema\":") || !r.UInt(ignored) || ignored != 2 ||
        !r.Field("session_start_unix_ms", ignored) || !r.Field("seq", ignored) ||
        !r.Field("final") || !(r.Consume("true") ? (s.final = true) : r.Consume("false")) ||
        !r.Field("dispatch_scope", scope) || scope != "lookup" ||
        !r.Field("sample_consistency", consistency) || consistency != "relaxed" ||
        !r.Field("selected_dispatches", s.selected_dispatches) ||
        !r.Field("jit_dispatches", s.jit_dispatches) ||
        !r.Field("native_scope", scope) || scope != "executed_block_entry" ||
        !r.Field("precompiled_entries", s.precompiled_entries) ||
        !r.Field("jit_entries", s.jit_entries) ||
        !r.Field("precompiled_to_jit", s.precompiled_to_jit) ||
        !r.Field("jit_to_precompiled", s.jit_to_precompiled) ||
        !r.Field("last_descriptor", s.last_descriptor) || !r.Field("last_pc", s.last_pc) ||
        !r.Field("bridge_entries", s.bridge_entries) || !r.Field("bridge_exits", s.bridge_exits) ||
        !r.Field("bridge_in_flight", s.bridge_in_flight) ||
        !r.Field("last_bridge_descriptor", s.last_bridge_descriptor) ||
        !r.Field("last_bridge_pc", s.last_bridge_pc) || !r.Field("active") || !r.Consume("[")) return {};
    while (!r.Consume("]")) {
        Snapshot::Active entry;
        if ((!s.active.empty() && !r.Consume(",")) || !r.Consume("{\"core\":") || !r.UInt(entry.core) ||
            !r.Field("descriptor", entry.descriptor) || !r.Field("pc", entry.pc) || !r.Consume("}")) return {};
        s.active.push_back(std::move(entry));
    }
    if (!r.Field("active_untracked", s.active_untracked) ||
        !r.Field("scalar_callback_reads", s.scalar_callback_reads) ||
        !r.Field("scalar_callback_writes", s.scalar_callback_writes) ||
        !r.Field("page_table_hits", s.page_table_hits) ||
        !r.Field("page_table_fallbacks", s.page_table_fallbacks) || !r.Consume("}") || !r.text.empty()) return {};
    return s;
}

std::optional<Snapshot> FindSnapshot(const std::filesystem::path& path,
                                     std::uint64_t selected, std::uint64_t in_flight) {
    std::ifstream input{path};
    std::string line;
    std::optional<Snapshot> found;
    while (std::getline(input, line)) {
        auto snapshot = ParseSnapshot(line);
        if (snapshot && snapshot->selected_dispatches == selected &&
            snapshot->bridge_in_flight == in_flight) found = std::move(snapshot);
    }
    return found;
}

std::string LastLine(const std::filesystem::path& path) {
    std::ifstream input{path};
    std::string line, last;
    while (std::getline(input, line)) last = std::move(line);
    return last;
}

void SelectedEntry(Dynarmic::A64::Jit& jit, std::int64_t& remaining, void* context) noexcept {
    ++*static_cast<int*>(context);
    jit.SetPC(0x1044);
    remaining -= 2;
}

void AlternateToJit(Dynarmic::A64::Jit& jit, std::int64_t& remaining, void* context) noexcept {
    ++*static_cast<int*>(context);
    jit.SetPC(0x1048);
    remaining -= 2;
}

void ReturnToJit(Dynarmic::A64::Jit& jit, std::int64_t& remaining, void* context) noexcept {
    ++*static_cast<int*>(context);
    jit.SetPC(jit.GetRegister(30));
    --remaining;
}

} // namespace

TEST_CASE("A64 hot-tier liveness requires an absolute opt-in path", "[a64][hot-block][liveness]") {
    ScopedLivenessPath setting;
    ScopedRoutePath route_setting;
    ScopedRoutePath::Set(nullptr);
    TemporaryJsonl output;
    const auto relative = output.path.filename().string();
    ScopedLivenessPath::Set(nullptr);
    REQUIRE_FALSE(Dynarmic::A64::HotTier::Liveness::AcquireFromEnv());
    ScopedLivenessPath::Set(relative.c_str());
    REQUIRE_FALSE(Dynarmic::A64::HotTier::Liveness::AcquireFromEnv());
    REQUIRE_FALSE(std::filesystem::exists(relative));
#ifdef _WIN32
    ScopedLivenessPath::Set(R"(\\localhost\unreachable\snapshot.jsonl)");
    REQUIRE_FALSE(Dynarmic::A64::HotTier::Liveness::AcquireFromEnv());
#endif
    const auto path = output.path.string();
    ScopedLivenessPath::Set(path.c_str());
    ScopedRoutePath::Set(relative.c_str());
    REQUIRE_FALSE(Dynarmic::A64::HotTier::Liveness::AcquireFromEnv());
    ScopedRoutePath::Set(path.c_str());
    REQUIRE_FALSE(Dynarmic::A64::HotTier::Liveness::AcquireFromEnv());
    ScopedRoutePath::Set(nullptr);
    auto reporter = Dynarmic::A64::HotTier::Liveness::AcquireFromEnv();
    REQUIRE(reporter);
    reporter.reset();
    REQUIRE(ParseSnapshot(LastLine(output.path)));
}

TEST_CASE("A64 route sidecar rejects an opened hard-link alias of schema-2 output", "[a64][hot-block][liveness]") {
    ScopedLivenessPath setting;
    ScopedRoutePath route_setting;
    TemporaryJsonl output, alias;
    {
        std::ofstream initial{output.path};
        REQUIRE(initial.good());
        initial << "seed\n";
    }
#ifdef _WIN32
    REQUIRE(CreateHardLinkW(alias.path.c_str(), output.path.c_str(), nullptr));
#else
    std::filesystem::create_hard_link(output.path, alias.path);
#endif
    const auto path = output.path.string();
    const auto alias_path = alias.path.string();
    ScopedLivenessPath::Set(path.c_str());
    ScopedRoutePath::Set(alias_path.c_str());
    REQUIRE_FALSE(Dynarmic::A64::HotTier::Liveness::AcquireFromEnv());
    REQUIRE(LastLine(output.path) == "seed");
    REQUIRE(LastLine(alias.path) == "seed");
}

TEST_CASE("A64 bounded route writer never resumes after partial write or truncation", "[a64][hot-block][liveness]") {
    using Dynarmic::A64::HotTier::BoundedRouteWriter;
    RouteSinkFixture sink;
    BoundedRouteWriter writer;
    REQUIRE(writer.WriteLine("first\n", &sink, RouteSinkFixture::Write, 128));
    sink.partial = true;
    REQUIRE_FALSE(writer.WriteLine("second\n", &sink, RouteSinkFixture::Write, 128));
    REQUIRE(writer.Stopped());
    REQUIRE(sink.output == "first\nsec");
    sink.partial = false;
    REQUIRE_FALSE(writer.WriteLine("{\"final\":true}\n", &sink, RouteSinkFixture::Write, 128));
    REQUIRE(sink.calls == 2);
    REQUIRE(sink.output == "first\nsec");

    RouteSinkFixture capped;
    BoundedRouteWriter bounded;
    constexpr std::string_view marker = "{\"schema\":1,\"truncated\":true,\"reason\":\"byte_limit\"}\n";
    REQUIRE(bounded.WriteLine("first\n", &capped, RouteSinkFixture::Write, marker.size() + 8));
    REQUIRE_FALSE(bounded.WriteLine("second-record\n", &capped, RouteSinkFixture::Write, marker.size() + 8));
    REQUIRE(bounded.Stopped());
    REQUIRE(capped.output == std::string{"first\n"} + std::string{marker});
    REQUIRE_FALSE(bounded.WriteLine("{\"final\":true}\n", &capped, RouteSinkFixture::Write, marker.size() + 8));
    REQUIRE(capped.calls == 2);
}

TEST_CASE("A64 hot-tier liveness finalizes an immediately released reporter", "[a64][hot-block][liveness]") {
    ScopedLivenessPath setting;
    for (int attempt = 0; attempt < 16; ++attempt) {
        TemporaryJsonl output;
        const auto path = output.path.string();
        ScopedLivenessPath::Set(path.c_str());
        auto reporter = Dynarmic::A64::HotTier::Liveness::AcquireFromEnv();
        REQUIRE(reporter);
        reporter.reset();
        INFO(path);
        const auto final = FindSnapshot(output.path, 0, 0);
        REQUIRE(final);
        REQUIRE(final->final);
    }
}

TEST_CASE("A64 hot-tier liveness snapshots dispatcher and concurrent bridge state", "[a64][hot-block][liveness]") {
    ScopedLivenessPath setting;
    TemporaryJsonl output;
    const auto path = output.path.string();
    ScopedLivenessPath::Set(path.c_str());
    auto reporter = Dynarmic::A64::HotTier::Liveness::AcquireFromEnv();
    REQUIRE(reporter);
    auto second = Dynarmic::A64::HotTier::Liveness::AcquireFromEnv();
    REQUIRE(second == reporter);

    A64TestEnv env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {0x91000400, 0x14000000};
    const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1040, 0x1040, 0x1000, 0x40, 0x100, env.code_mem);
    REQUIRE(candidate);
    int calls = 0;
    auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
    prepared->load_base = 0x1000;
    prepared->blocks.push_back({*candidate, SelectedEntry, &calls, {}});
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.precompiled_blocks = prepared;
    {
        Dynarmic::A64::Jit jit{config};
        jit.SetPC(0x1040);
        env.ticks_left = 2;
        REQUIRE_FALSE(jit.Run());
        REQUIRE(calls == 1);
        jit.SetPC(0x1044);
        env.ticks_left = 1;
        REQUIRE_FALSE(jit.Run());
    }

    constexpr std::uint64_t high_dispatch = 0xa500000000001040ULL;
    constexpr std::uint64_t high_bridge = 0xff00000000001080ULL;
    reporter->Dispatch(high_dispatch, false);
    std::uint8_t slot0{}, slot1{};
    std::thread core0{[&] {
        slot0 = reporter->BridgeEnter(0, high_dispatch);
        for (int i = 0; i < 1000; ++i) reporter->ScalarCallbackRead();
    }};
    std::thread core1{[&] {
        slot1 = second->BridgeEnter(0, high_bridge);
        for (int i = 0; i < 1000; ++i) second->PageTableHit();
    }};
    core0.join();
    core1.join();
    REQUIRE(slot0 != slot1);
    reporter->PageTableFallback();
    reporter->ScalarCallbackWrite();

    std::optional<Snapshot> snapshot;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{3};
    do {
        snapshot = FindSnapshot(output.path, 1, 2);
        if (snapshot && snapshot->scalar_callback_reads == 1000 && snapshot->page_table_hits == 1000) break;
        std::this_thread::sleep_for(std::chrono::milliseconds{25});
    } while (std::chrono::steady_clock::now() < deadline);
    INFO(output.path.string() << ": " << LastLine(output.path));
    REQUIRE(snapshot);
    REQUIRE(snapshot->jit_dispatches >= 2);
    REQUIRE(snapshot->last_descriptor == "0xa500000000001040");
    REQUIRE(snapshot->last_pc == "0x0000000000001040");
    REQUIRE(((snapshot->last_bridge_descriptor == "0xa500000000001040" &&
              snapshot->last_bridge_pc == "0x0000000000001040") ||
             (snapshot->last_bridge_descriptor == "0xff00000000001080" &&
              snapshot->last_bridge_pc == "0x0000000000001080")));
    REQUIRE(snapshot->bridge_entries == 2);
    REQUIRE(snapshot->bridge_exits == 0);
    REQUIRE(snapshot->scalar_callback_reads == 1000);
    REQUIRE(snapshot->scalar_callback_writes == 1);
    REQUIRE(snapshot->page_table_hits == 1000);
    REQUIRE(snapshot->page_table_fallbacks == 1);
    REQUIRE(snapshot->active.size() == 2);
    REQUIRE(snapshot->active_untracked == 0);
    bool saw_dispatch = false;
    bool saw_bridge = false;
    for (const auto& entry : snapshot->active) {
        REQUIRE(entry.core == 0);
        const bool is_dispatch = entry.descriptor == "0xa500000000001040" && entry.pc == "0x0000000000001040";
        const bool is_bridge = entry.descriptor == "0xff00000000001080" && entry.pc == "0x0000000000001080";
        REQUIRE((is_dispatch || is_bridge));
        REQUIRE_FALSE((is_dispatch && saw_dispatch));
        REQUIRE_FALSE((is_bridge && saw_bridge));
        saw_dispatch |= is_dispatch;
        saw_bridge |= is_bridge;
    }
    REQUIRE(saw_dispatch);
    REQUIRE(saw_bridge);

    reporter->BridgeExit(slot0);
    reporter.reset();
    REQUIRE(Dynarmic::A64::HotTier::Liveness::AcquireFromEnv() == second);
    second->BridgeExit(slot1);
    second.reset();
    const auto final = FindSnapshot(output.path, 1, 0);
    REQUIRE(final);
    REQUIRE(final->final);
    REQUIRE(final->bridge_exits == 2);
}

TEST_CASE("A64 hot-tier liveness records real prepared scalar bridge calls", "[a64][hot-block][liveness][llvm]") {
    struct ReadEnv : A64TestEnv {
        bool direct{true};
        int callbacks{};
        int writes{};

        bool TryReadHotTierScalar(std::uint64_t address, std::size_t size, std::uint64_t& value) override {
            if (!direct || address != 0x2000 || size != 8) return false;
            value = 0x1234;
            return true;
        }
        std::uint64_t MemoryRead(std::uint64_t address, std::size_t size) override {
            if (address == 0x2000 && size == 8) ++callbacks;
            return A64TestEnv::MemoryRead(address, size);
        }
        void MemoryWrite(std::uint64_t address, std::uint64_t value, std::size_t size) override {
            if (address == 0x2008 && size == 8) ++writes;
            A64TestEnv::MemoryWrite(address, value, size);
        }
    } env;
    ScopedLivenessPath setting;
    ScopedPageTableReads page_reads;
    ScopedMinWords min_words;
    TemporaryJsonl output;
    const auto path = output.path.string();
    ScopedLivenessPath::Set(path.c_str());
    env.code_mem_start_address = 0x1040;
    env.code_mem = {0xf9400020, 0xf9000420, 0x14000000}; // LDR X0, [X1]; STR X0, [X1,#8]; B .
    const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1040, 0x1040, 0x1000, 0x40, 0x100, env.code_mem);
    REQUIRE(candidate);
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.processor_id = 2;
    auto batch = Dynarmic::A64::HotTier::Prepare({*candidate}, 0x1000, config);
    REQUIRE(batch.blocks->blocks.size() == 1);
    config.precompiled_blocks = batch.blocks;
    {
        Dynarmic::A64::Jit jit{config};
        for (int i = 0; i < 2; ++i) {
            env.direct = i == 0;
            jit.SetPC(0x1040);
            jit.SetRegister(1, 0x2000);
            env.ticks_left = 3;
            REQUIRE_FALSE(jit.Run());
        }
    }
    REQUIRE(env.callbacks == 1);
    REQUIRE(env.writes == 2);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{3};
    std::optional<Snapshot> snapshot;
    do {
        snapshot = FindSnapshot(output.path, 2, 0);
        if (snapshot && snapshot->bridge_exits == 2) break;
        std::this_thread::sleep_for(std::chrono::milliseconds{25});
    } while (std::chrono::steady_clock::now() < deadline);
    INFO(output.path.string() << ": " << LastLine(output.path));
    REQUIRE(snapshot);
    REQUIRE(snapshot->bridge_entries == 2);
    REQUIRE(snapshot->bridge_exits == 2);
    REQUIRE(snapshot->scalar_callback_reads == 1);
    REQUIRE(snapshot->scalar_callback_writes == 2);
    REQUIRE(snapshot->page_table_hits == 1);
    REQUIRE(snapshot->page_table_fallbacks == 1);
    REQUIRE(snapshot->precompiled_entries == 2);
    REQUIRE(snapshot->jit_entries == 0);
    REQUIRE(snapshot->precompiled_to_jit == 0);
    REQUIRE(snapshot->jit_to_precompiled == 0);
}

TEST_CASE("A64 hot-tier liveness measures executed tier edges across dispatch modes", "[a64][hot-block][liveness]") {
    ScopedLivenessPath setting;
    ScopedRoutePath route_setting;
    for (bool linked : {false, true}) {
        ScopedLinkExperiment experiment{linked};
        TemporaryJsonl output;
        TemporaryJsonl route_output;
        const auto path = output.path.string();
        const auto route_path = route_output.path.string();
        ScopedLivenessPath::Set(path.c_str());
        ScopedRoutePath::Set(route_path.c_str());
        auto reporter = Dynarmic::A64::HotTier::Liveness::AcquireFromEnv();
        REQUIRE(reporter);

        A64TestEnv env;
        env.code_mem_start_address = 0x1040;
        env.code_mem = {
            0x91000400, 0x14000001, // prepared 0x1040 -> 0x1048
            0x91000421, 0x14000001, // JIT 0x1048 -> 0x1050
            0xd61f0040,             // JIT indirect 0x1050 -> prepared
        };
        const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
            0x1040, 0x1040, 0x1000, 0x40, 0x20, {env.code_mem[0], env.code_mem[1]});
        REQUIRE(candidate);
        int calls = 0;
        auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
        prepared->load_base = 0x1000;
        prepared->blocks.push_back({*candidate, AlternateToJit, &calls, {}});
        Dynarmic::A64::UserConfig config{};
        config.callbacks = &env;
        config.precompiled_blocks = prepared;
        {
            Dynarmic::A64::Jit jit{config};
            jit.SetRegister(2, 0x1040);
            for (int i = 0; i < 2; ++i) {
                jit.SetPC(0x1040);
                env.ticks_left = 10;
                REQUIRE_FALSE(jit.Run());
                REQUIRE(jit.GetPC() == 0x1040);
            }
            REQUIRE(calls == 4);
            jit.SetPC(0x1048);
            env.ticks_left = 2;
            REQUIRE_FALSE(jit.Run()); // A new Run begins at JIT, not an edge from the last prepared block.
            jit.SetPC(0x1048);
            env.ticks_left = 1;
            REQUIRE(jit.Step() == Dynarmic::HaltReason::Step); // Single-step has its own tier-history boundary.
        }
        reporter.reset();
        INFO("linked=" << linked << " " << path << ": " << LastLine(output.path));
        const auto final = ParseSnapshot(LastLine(output.path));
        REQUIRE(final);
        REQUIRE(final->final);
        REQUIRE(final->precompiled_entries == 4);
        // Linked dispatch may enter the terminal JIT block once more before observing exhausted cycles.
        REQUIRE(final->jit_entries == (linked ? 11 : 10));
        REQUIRE(final->precompiled_to_jit == 4);
        REQUIRE(final->jit_to_precompiled == 2);
        const auto routes = ParseRouteSnapshot(LastLine(route_output.path));
        REQUIRE(routes);
        REQUIRE(routes->final);
        REQUIRE(routes->segment_overflow == 0);
        REQUIRE(routes->segments.size() == 1);
        const auto& segment = routes->segments.front();
        REQUIRE(segment.core == 0);
        REQUIRE(segment.overflow_precompiled_entries == 0);
        REQUIRE(segment.overflow_jit_entries == 0);
        std::uint64_t prepared_entries{}, jit_entries{}, prepared_incoming{}, jit_incoming{};
        for (const auto& row : segment.rows) {
            if (row.tier == "precompiled") {
                prepared_entries += row.entries;
                prepared_incoming += row.incoming;
            } else {
                REQUIRE(row.tier == "jit");
                jit_entries += row.entries;
                jit_incoming += row.incoming;
            }
        }
        REQUIRE(prepared_entries == final->precompiled_entries);
        REQUIRE(jit_entries == final->jit_entries);
        REQUIRE(prepared_incoming == final->jit_to_precompiled);
        REQUIRE(jit_incoming == final->precompiled_to_jit);
        if (linked) {
            REQUIRE(final->selected_dispatches < final->precompiled_entries);
            REQUIRE(final->jit_dispatches < final->jit_entries);
        }
    }
}

TEST_CASE("A64 route rows distinguish FPCR descriptors and survive invalidation", "[a64][hot-block][liveness]") {
    ScopedLivenessPath setting;
    ScopedRoutePath route_setting;
    TemporaryJsonl output, route_output;
    const auto path = output.path.string();
    const auto route_path = route_output.path.string();
    ScopedLivenessPath::Set(path.c_str());
    ScopedRoutePath::Set(route_path.c_str());
    auto reporter = Dynarmic::A64::HotTier::Liveness::AcquireFromEnv();
    REQUIRE(reporter);

    A64TestEnv env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {0x91000400, 0x14000000, 0xd503201f, 0xd503201f, 0xd65f03c0}; // ADD; B .; NOP; NOP; RET
    const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1050, 0x1050, 0x1000, 0x40, 0x20, {env.code_mem[4]});
    REQUIRE(candidate);
    int calls = 0;
    auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
    prepared->load_base = 0x1000;
    prepared->blocks.push_back({*candidate, ReturnToJit, &calls, {}});
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    config.precompiled_blocks = prepared;
    {
        Dynarmic::A64::Jit jit{config};
        for (const auto fpcr : {0u, 0x00400000u, 0u}) {
            jit.SetFpcr(fpcr);
            jit.SetPC(0x1040);
            env.ticks_left = 1;
            REQUIRE_FALSE(jit.Run());
        }
        REQUIRE(jit.GetRegister(0) == 3);
        env.code_mem[0] = 0x91000800; // ADD X0, X0, #2
        jit.InvalidateCacheRange(0x1040, 8);
        jit.SetFpcr(0);
        jit.SetPC(0x1040);
        env.ticks_left = 1;
        REQUIRE_FALSE(jit.Run());
        REQUIRE(jit.GetRegister(0) == 5);
        jit.ClearCache();
        jit.SetPC(0x1040);
        env.ticks_left = 1;
        REQUIRE_FALSE(jit.Run());
        REQUIRE(jit.GetRegister(0) == 7);
    }
    reporter.reset();
    const auto routes = ParseRouteSnapshot(LastLine(route_output.path));
    REQUIRE(routes);
    REQUIRE(routes->final);
    REQUIRE(routes->segments.size() == 1);
    std::uint64_t same_pc_count{}, entries{};
    for (const auto& row : routes->segments.front().rows) {
        if (row.tier != "jit" || (std::stoull(row.descriptor, nullptr, 16) & 0x00ff'ffff'ffff'ffffull) != 0x1040) continue;
        ++same_pc_count;
        entries += row.entries;
        REQUIRE(row.incoming == 0); // Run resets tier history.
    }
    REQUIRE(same_pc_count == 2);
    REQUIRE(entries == 5);
}

TEST_CASE("A64 route registration has bounded rows and segments", "[a64][hot-block][liveness]") {
    ScopedLivenessPath setting;
    ScopedRoutePath route_setting;
    TemporaryJsonl output, route_output;
    const auto path = output.path.string();
    const auto route_path = route_output.path.string();
    ScopedLivenessPath::Set(path.c_str());
    ScopedRoutePath::Set(route_path.c_str());
    auto reporter = Dynarmic::A64::HotTier::Liveness::AcquireFromEnv();
    REQUIRE(reporter);
    auto* segment = reporter->NewRouteSegment(7);
    REQUIRE(segment);
    for (std::size_t i = 0; i < segment->row_limit; ++i) {
        auto* row = reporter->RegisterRouteRow(segment, 0x1000 + i * 4, false);
        REQUIRE(row == &segment->rows[i]);
    }
    REQUIRE(reporter->RegisterRouteRow(segment, 0x1000, false) == &segment->rows[0]);
    auto* overflow = reporter->RegisterRouteRow(segment, 0x9000, false);
    REQUIRE(overflow == &segment->overflow_jit);
    overflow->entries.fetch_add(1);
    reporter->RegisterRouteRow(segment, 0x9004, true)->incoming_other_tier.fetch_add(1);
    for (int i = 1; i < 16; ++i) REQUIRE(reporter->NewRouteSegment(static_cast<std::uint8_t>(i)));
    REQUIRE_FALSE(reporter->NewRouteSegment(17));
    reporter.reset();
    const auto routes = ParseRouteSnapshot(LastLine(route_output.path));
    REQUIRE(routes);
    REQUIRE(routes->final);
    REQUIRE(routes->segment_overflow == 1);
    REQUIRE(routes->segments.size() == 16);
    REQUIRE(routes->segments[0].registered == Dynarmic::A64::HotTier::Liveness::RouteSegment::row_limit);
    REQUIRE(routes->segments[0].overflow_jit_entries == 1);
    REQUIRE(routes->segments[0].overflow_precompiled_incoming == 1);
}

TEST_CASE("A64 hybrid RSB opt-in bypasses lookup and resets on invalidation", "[a64][hot-block][liveness]") {
    const char* fast_dispatch = "";
    SECTION("default fast dispatch") { fast_dispatch = ""; }
    SECTION("opt-in fast dispatch") { fast_dispatch = "1"; }
    ScopedFastDispatchExperiment fast{fast_dispatch};
    ScopedLivenessPath setting;
    ScopedRoutePath route_setting;
    ScopedLinkExperiment no_linking{false};
    for (const char* rsb_setting : {"", "invalid", "1"}) {
        ScopedRsbExperiment rsb{rsb_setting};
        TemporaryJsonl output;
        TemporaryJsonl route_output;
        const auto path = output.path.string();
        const auto route_path = route_output.path.string();
        ScopedLivenessPath::Set(path.c_str());
        ScopedRoutePath::Set(route_path.c_str());
        auto reporter = Dynarmic::A64::HotTier::Liveness::AcquireFromEnv();
        REQUIRE(reporter);

        A64TestEnv env;
        env.code_mem_start_address = 0x1040;
        env.code_mem = {
            0x94000004, // BL 0x1050; return target 0x1044 is JIT.
            0x91000400, // ADD X0, X0, #1
            0x14000003, // B 0x1054
            0xd503201f, // NOP
            0xd65f03c0, // RET X30, prepared at 0x1050
            0xd61f0040, // BR X2, indirect self-loop at 0x1054.
        };
        const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
            0x1050, 0x1050, 0x1000, 0x40, 0x20, {env.code_mem[4]});
        REQUIRE(candidate);
        int calls = 0;
        auto prepared = std::make_shared<Dynarmic::A64::PrecompiledBlockSet>();
        prepared->load_base = 0x1000;
        prepared->blocks.push_back({*candidate, ReturnToJit, &calls, {}});
        Dynarmic::A64::UserConfig config{};
        config.callbacks = &env;
        config.precompiled_blocks = prepared;
        {
            Dynarmic::A64::Jit jit{config};
            auto run = [&](std::uint64_t pc, std::uint64_t ticks) {
                jit.SetPC(pc);
                env.ticks_left = ticks;
                REQUIRE_FALSE(jit.Run());
            };
            run(0x1044, 2); // Compile the JIT return target first.
            run(0x1040, 1); // Push its code pointer into the RSB.
            REQUIRE(jit.GetPC() == 0x1050);
            run(0x1050, 1); // Prepared return leaves PC at the JIT return target.
            REQUIRE(jit.GetPC() == 0x1044);
            run(0x1044, 2); // Only the opt-in RSB can bypass this initial lookup.
            REQUIRE(jit.GetRegister(0) == 2);
            REQUIRE(calls == 1);

            jit.SetRegister(2, 0x1054);
            run(0x1054, 3);
            REQUIRE(jit.GetPC() == 0x1054);
            REQUIRE(env.ticks_left == 0);
            run(0x1054, 3);
            REQUIRE(jit.GetPC() == 0x1054);
            REQUIRE(env.ticks_left == 0);

            run(0x1040, 1);
            run(0x1050, 1);
            REQUIRE(jit.GetPC() == 0x1044);
            REQUIRE(calls == 2);
            env.code_mem[1] = 0x91000c00; // ADD X0, X0, #3
            jit.InvalidateCacheRange(0x1044, 4); // A return slot still points to the old JIT code.
            run(0x1044, 2);
            REQUIRE(jit.GetRegister(0) == 5);

            run(0x1040, 1);
            run(0x1050, 1);
            REQUIRE(jit.GetPC() == 0x1044);
            REQUIRE(calls == 3);
            env.code_mem[1] = 0x91001400; // ADD X0, X0, #5
            jit.ClearCache();
            run(0x1044, 2);
            REQUIRE(jit.GetRegister(0) == 10);

            run(0x1040, 1);
            REQUIRE(jit.GetPC() == 0x1050);
            env.code_mem[4] = 0x91000821; // ADD X1, X1, #2; RET now at 0x1054.
            env.code_mem[5] = 0xd65f03c0;
            jit.InvalidateCacheRange(0x1050, 8);
            run(0x1050, 2);
            REQUIRE(calls == 3); // Revoked prepared entry is never reused.
            REQUIRE(jit.GetRegister(1) == 2);
            REQUIRE(jit.GetPC() == 0x1044);
        }
        reporter.reset();
        INFO("RSB=" << rsb_setting << " " << path << ": " << LastLine(output.path));
        const auto final = ParseSnapshot(LastLine(output.path));
        REQUIRE(final);
        REQUIRE(final->final);
        REQUIRE(final->selected_dispatches == 3);
        REQUIRE(final->precompiled_entries == 3);
        REQUIRE(final->jit_entries == 15);
        REQUIRE(final->precompiled_to_jit == 0);
        REQUIRE(final->jit_to_precompiled == 0); // Each Run starts a fresh tier history.
        const auto routes = ParseRouteSnapshot(LastLine(route_output.path));
        REQUIRE(routes);
        REQUIRE(routes->final);
        REQUIRE(routes->segments.size() == 1);
        std::uint64_t jit_entries{}, prepared_entries{};
        for (const auto& row : routes->segments.front().rows) {
            REQUIRE(row.incoming == 0);
            (row.tier == "jit" ? jit_entries : prepared_entries) += row.entries;
        }
        REQUIRE(jit_entries == final->jit_entries);
        REQUIRE(prepared_entries == final->precompiled_entries);
        REQUIRE(final->jit_dispatches == (std::string_view{rsb_setting} == "1" ? 8 : 9) +
                    (std::string_view{fast_dispatch} == "1" ? 3 : 6));
    }
}

TEST_CASE("A64 LLVM and JIT linked RSB routing survives invalidation", "[a64][hot-block][liveness][llvm]") {
    ScopedLivenessPath setting;
    ScopedMinWords min_words;
    ScopedLinkExperiment linking{true};
    ScopedRsbExperiment rsb{"1"};
    TemporaryJsonl output;
    const auto path = output.path.string();
    ScopedLivenessPath::Set(path.c_str());
    auto reporter = Dynarmic::A64::HotTier::Liveness::AcquireFromEnv();
    REQUIRE(reporter);

    A64TestEnv env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {
        0x91000400, 0x14000001, // LLVM: ADD X0, X0, #1; B 0x1048
        0x94000004,             // JIT: BL 0x1058, return target 0x104c
        0x91000463, 0x14000004, // JIT return target: ADD X3, X3, #1; B 0x1060
        0xd503201f,             // padding
        0x91000421, 0xd65f03c0, // JIT: ADD X1, X1, #1; RET X30
        0xd61f0040,             // JIT: BR X2 to LLVM 0x1040
    };
    const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
        0x1040, 0x1040, 0x1000, 0x40, 0x40, {env.code_mem[0], env.code_mem[1]});
    REQUIRE(candidate);
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    auto batch = Dynarmic::A64::HotTier::Prepare({*candidate}, 0x1000, config);
    REQUIRE(batch.blocks->blocks.size() == 1);
    config.precompiled_blocks = batch.blocks;
    {
        Dynarmic::A64::Jit jit{config};
        jit.SetRegister(2, 0x1040);
        auto two_loops = [&] {
            jit.SetPC(0x1040);
            env.ticks_left = 16;
            for (int attempts = 0; attempts < 32 && env.ticks_left; ++attempts) {
                REQUIRE_FALSE(jit.Run());
            }
            REQUIRE(env.ticks_left == 0);
            REQUIRE(jit.GetPC() == 0x1040);
        };

        two_loops();
        REQUIRE(jit.GetRegister(0) == 2);
        REQUIRE(jit.GetRegister(1) == 2);
        REQUIRE(jit.GetRegister(3) == 2);

        env.code_mem[3] = 0x91000c63; // Warmed RSB return target adds three.
        jit.InvalidateCacheRange(0x104c, 4);
        two_loops();
        REQUIRE(jit.GetRegister(0) == 4);
        REQUIRE(jit.GetRegister(1) == 4);
        REQUIRE(jit.GetRegister(3) == 8);

        env.code_mem[0] = 0x91000800; // Revoke LLVM; JIT fallback adds two.
        jit.InvalidateCacheRange(0x1040, 4);
        two_loops();
        REQUIRE(jit.GetRegister(0) == 8);
        REQUIRE(jit.GetRegister(1) == 6);
        REQUIRE(jit.GetRegister(3) == 14);

        jit.ClearCache(); // The changed candidate must not reinstall.
        two_loops();
        REQUIRE(jit.GetRegister(0) == 12);
        REQUIRE(jit.GetRegister(1) == 8);
        REQUIRE(jit.GetRegister(3) == 20);

        env.code_mem[0] = 0x91000400;
        env.code_mem[3] = 0x91000463;
        jit.ClearCache(); // The original LLVM candidate can be revalidated.
        two_loops();
        REQUIRE(jit.GetRegister(0) == 14);
        REQUIRE(jit.GetRegister(1) == 10);
        REQUIRE(jit.GetRegister(3) == 22);
    }
    config.precompiled_blocks.reset();
    batch.blocks.reset();
    reporter.reset();
    INFO(path << ": " << LastLine(output.path));
    const auto final = ParseSnapshot(LastLine(output.path));
    REQUIRE(final);
    REQUIRE(final->final);
    REQUIRE(final->precompiled_entries == 6);
    REQUIRE(final->bridge_entries == final->precompiled_entries);
    REQUIRE(final->bridge_exits == final->bridge_entries);
    REQUIRE(final->jit_entries > final->jit_dispatches); // Native entries include dispatch bypasses.
    REQUIRE(final->precompiled_to_jit > 0);
    REQUIRE(final->jit_to_precompiled > 0);
}

TEST_CASE("A64 linked hybrid warmed return has an RSB-specific lookup hit", "[a64][hot-block][liveness][llvm]") {
    ScopedLivenessPath setting;
    ScopedMinWords min_words;
    ScopedLinkExperiment linking{true};
    const auto trace = [&](bool rsb_enabled) {
        ScopedRsbExperiment rsb{rsb_enabled ? "1" : ""};
        TemporaryJsonl output;
        const auto path = output.path.string();
        ScopedLivenessPath::Set(path.c_str());
        auto reporter = Dynarmic::A64::HotTier::Liveness::AcquireFromEnv();
        REQUIRE(reporter);

        A64TestEnv env;
        env.code_mem_start_address = 0x1040;
        env.code_mem = {
            0x94000004, // JIT BL 0x1050; return target 0x1044
            0x91000400, // JIT ADD X0, X0, #1
            0x14000000, // B .
            0xd503201f, // padding
            0xd65f03c0, // LLVM RET X30
        };
        const auto candidate = Dynarmic::A64::HotBlockCandidate::FromProfile(
            0x1050, 0x1050, 0x1000, 0x40, 0x20, {env.code_mem[4]});
        REQUIRE(candidate);
        Dynarmic::A64::UserConfig config{};
        config.callbacks = &env;
        auto batch = Dynarmic::A64::HotTier::Prepare({*candidate}, 0x1000, config);
        REQUIRE(batch.blocks->blocks.size() == 1);
        config.precompiled_blocks = batch.blocks;
        {
            Dynarmic::A64::Jit jit{config};
            auto run = [&](std::uint64_t pc, std::uint64_t ticks) {
                jit.SetPC(pc);
                env.ticks_left = ticks;
                REQUIRE_FALSE(jit.Run());
            };
            run(0x1044, 2); // Compile the return target before BL pushes its code pointer.
            run(0x1040, 1);
            REQUIRE(jit.GetPC() == 0x1050);
            run(0x1050, 1);
            REQUIRE(jit.GetPC() == 0x1044);
            run(0x1044, 2); // Only RSB=1 bypasses the initial hybrid lookup here.
            REQUIRE(jit.GetRegister(0) == 2);

            run(0x1040, 1);
            REQUIRE(jit.GetPC() == 0x1050);
            run(0x1050, 1);
            REQUIRE(jit.GetPC() == 0x1044);
            env.code_mem[1] = 0x91000c00; // Change the pending RSB target to ADD #3.
            jit.InvalidateCacheRange(0x1044, 4);
            run(0x1044, 2);
            REQUIRE(jit.GetRegister(0) == 5);

            run(0x1040, 1);
            REQUIRE(jit.GetPC() == 0x1050);
            run(0x1050, 1);
            REQUIRE(jit.GetPC() == 0x1044);
            env.code_mem[1] = 0x91001400; // Change another pending target to ADD #5.
            jit.ClearCache();
            run(0x1044, 2);
            REQUIRE(jit.GetRegister(0) == 10);
        }
        config.precompiled_blocks.reset();
        batch.blocks.reset();
        reporter.reset();
        INFO("RSB=" << rsb_enabled << " " << path << ": " << LastLine(output.path));
        const auto final = ParseSnapshot(LastLine(output.path));
        REQUIRE(final);
        REQUIRE(final->final);
        return *final;
    };

    const auto disabled = trace(false);
    const auto enabled = trace(true);
    REQUIRE(enabled.precompiled_entries == 3);
    REQUIRE(enabled.precompiled_entries == disabled.precompiled_entries);
    REQUIRE(enabled.jit_entries == disabled.jit_entries);
    REQUIRE(enabled.selected_dispatches == disabled.selected_dispatches);
    REQUIRE(enabled.jit_dispatches + 1 == disabled.jit_dispatches);
}
