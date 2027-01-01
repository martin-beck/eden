// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <charconv>
#include <chrono>
#include <cstdint>
#include <initializer_list>
#include <mutex>
#include <optional>
#include <string_view>

namespace Core {

class AmberlithCpuTimer {
public:
    using Clock = std::chrono::steady_clock;

    void Configure(bool enabled) {
        std::scoped_lock lock{mutex};
        state = enabled ? State::Armed : State::Disabled;
        process_id = 0;
    }

    bool Start(std::uint64_t id) {
        std::scoped_lock lock{mutex};
        if (state != State::Armed) {
            return false;
        }
        return StartLocked(id, Clock::now());
    }

    bool Start(std::uint64_t id, Clock::time_point now) {
        std::scoped_lock lock{mutex};
        if (state != State::Armed) {
            return false;
        }
        return StartLocked(id, now);
    }

    void Cancel(std::uint64_t id) {
        std::scoped_lock lock{mutex};
        if (state == State::Running && process_id == id) {
            state = State::Armed;
            process_id = 0;
        }
    }

    std::optional<std::int64_t> Finish(std::uint64_t id, std::string_view message) {
        std::scoped_lock lock{mutex};
        if (state != State::Running || process_id != id || !IsDone(message)) {
            return std::nullopt;
        }
        return FinishLocked(Clock::now());
    }

    std::optional<std::int64_t> Finish(std::uint64_t id, std::string_view message,
                                       Clock::time_point now) {
        std::scoped_lock lock{mutex};
        if (state != State::Running || process_id != id || !IsDone(message)) {
            return std::nullopt;
        }
        return FinishLocked(now);
    }

private:
    enum class State { Disabled, Armed, Running, Complete };

    bool StartLocked(std::uint64_t id, Clock::time_point now) {
        process_id = id;
        start = now;
        state = State::Running;
        return true;
    }

    std::optional<std::int64_t> FinishLocked(Clock::time_point now) {
        if (now < start) {
            return std::nullopt;
        }
        state = State::Complete;
        return std::chrono::duration_cast<std::chrono::nanoseconds>(now - start).count();
    }

    static bool IsDone(std::string_view message) {
        for (const std::string_view field : {"AMBERLITH DONE passed=", " failed=", " skipped=",
                                             " crashed="}) {
            if (!message.starts_with(field)) {
                return false;
            }
            message.remove_prefix(field.size());
            std::uint64_t count{};
            const auto* begin = message.data();
            const auto result = std::from_chars(begin, begin + message.size(), count);
            if (result.ec != std::errc{} || result.ptr == begin) {
                return false;
            }
            message.remove_prefix(static_cast<std::size_t>(result.ptr - begin));
        }
        return message.empty();
    }

    std::mutex mutex;
    State state{State::Disabled};
    std::uint64_t process_id{};
    Clock::time_point start{};
};

} // namespace Core
