// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/translate/a64_translate.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/terminal.h"
#include "dynarmic/tests/A64/testenv.h"

TEST_CASE("A64 backward direct branch observes cycle budget", "[a64][link-budget]") {
    struct CountingEnv : A64TestEnv {
        std::uint64_t consumed{};
        void AddTicks(std::uint64_t ticks) override {
            consumed += ticks;
            A64TestEnv::AddTicks(ticks);
        }
    } env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {
        0x91000400, // ADD X0, X0, #1
        0x14000002, // B 0x104c
        0xd503201f, // NOP
        0x91000800, // ADD X0, X0, #2
        0x17fffffc, // B 0x1040
    };
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    Dynarmic::A64::Jit jit{config};
    for (std::uint64_t budget : {8ULL, 16ULL, 0ULL, 1ULL, 2ULL}) {
        jit.SetPC(0x1040);
        jit.SetRegister(0, 0);
        env.ticks_left = budget;
        env.consumed = 0;
        REQUIRE(!jit.Run());
        // A warmed fast forward link may consume one extra block before the
        // backward edge tests the budget; it must still return to the host.
        const auto blocks = budget <= 2 ? 2ULL : budget / 2;
        const auto hot_blocks = (blocks + 1) / 2;
        const auto baseline_blocks = blocks / 2;
        REQUIRE(jit.GetRegister(0) == hot_blocks + 2 * baseline_blocks);
        REQUIRE(jit.GetPC() == (blocks % 2 ? 0x104c : 0x1040));
        REQUIRE(env.ticks_left == 0);
        REQUIRE(env.consumed == blocks * 2);
    }
}

TEST_CASE("A64 backward BL translates to a guarded link", "[a64][link-budget]") {
    A64TestEnv env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {0x97fffffe}; // BL 0x1038
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    const Dynarmic::A64::LocationDescriptor location{0x1040, {}};
    Dynarmic::IR::Block block{location};
    Dynarmic::A64::Translate(block, location, config);
    const auto* leaf = std::get_if<Dynarmic::IR::Term::LeafTerminal>(&block.terminal);
    REQUIRE(leaf);
    const auto* link = std::get_if<Dynarmic::IR::Term::LinkBlock>(leaf);
    REQUIRE(link);
    REQUIRE(Dynarmic::A64::LocationDescriptor{link->next}.PC() == 0x1038);
}

TEST_CASE("A64 indirect branch fast dispatch observes cycle budget", "[a64][link-budget]") {
    struct CountingEnv : A64TestEnv {
        std::uint64_t consumed{};
        void AddTicks(std::uint64_t ticks) override {
            consumed += ticks;
            A64TestEnv::AddTicks(ticks);
        }
    } env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {0xd61f0000}; // BR X0
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    Dynarmic::A64::Jit jit{config};

    for (std::uint64_t budget : {1ULL, 8ULL, 0ULL, 2ULL}) {
        jit.SetPC(0x1040);
        jit.SetRegister(0, 0x1040);
        env.ticks_left = budget;
        env.consumed = 0;
        REQUIRE(!jit.Run());
        REQUIRE(jit.GetPC() == 0x1040);
        REQUIRE(jit.GetRegister(0) == 0x1040);
        REQUIRE(env.consumed == (budget == 0 ? 1 : budget));
        REQUIRE(env.ticks_left == 0);
    }
}

TEST_CASE("A64 return stack hit observes cycle budget", "[a64][link-budget]") {
    struct CountingEnv : A64TestEnv {
        std::uint64_t consumed{};
        void AddTicks(std::uint64_t ticks) override {
            consumed += ticks;
            A64TestEnv::AddTicks(ticks);
        }
    } env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {
        0x94000002, // BL 0x1048
        0x14000000, // B .
        0xd65f03c0, // RET X30
    };
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    Dynarmic::A64::Jit jit{config};

    for (std::uint64_t budget : {8ULL, 1ULL, 2ULL, 0ULL}) {
        jit.SetPC(0x1040);
        env.ticks_left = budget;
        env.consumed = 0;
        REQUIRE(!jit.Run());
        REQUIRE(jit.GetPC() == 0x1044);
        REQUIRE(jit.GetRegister(30) == 0x1044);
        REQUIRE(env.consumed == (budget <= 2 ? 2 : budget));
        REQUIRE(env.ticks_left == 0);
    }
}

TEST_CASE("A64 fast dispatch observes a halt requested by a memory callback", "[a64][link-budget]") {
    struct HaltingEnv : A64TestEnv {
        Dynarmic::A64::Jit* jit{};
        bool halt{};
        unsigned reads{};
        u64 MemoryRead(u64 address, size_t size) override {
            if (address == 0x3000) {
                ++reads;
                if (halt) jit->HaltExecution();
            }
            return A64TestEnv::MemoryRead(address, size);
        }
    } env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {
        0x39400041, // LDRB W1, [X2]
        0xd61f0000, // BR X0
    };
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    Dynarmic::A64::Jit jit{config};
    env.jit = &jit;
    jit.SetRegister(0, 0x1040);
    jit.SetRegister(2, 0x3000);
    jit.SetPC(0x1040);
    env.ticks_left = 8;
    REQUIRE(!jit.Run()); // Populate the fast-dispatch entry.

    env.halt = true;
    env.reads = 0;
    env.ticks_left = 20;
    jit.SetPC(0x1040);
    REQUIRE(jit.Run() == Dynarmic::HaltReason::UserDefined1);
    REQUIRE(env.reads == 1);
    REQUIRE(jit.GetPC() == 0x1040);
    REQUIRE(env.ticks_left == 18);
}

TEST_CASE("A64 return stack hit observes a halt requested by a memory callback", "[a64][link-budget]") {
    struct HaltingEnv : A64TestEnv {
        Dynarmic::A64::Jit* jit{};
        bool halt{};
        unsigned reads{};
        u64 MemoryRead(u64 address, size_t size) override {
            if (address == 0x3000) {
                ++reads;
                if (halt) jit->HaltExecution();
            }
            return A64TestEnv::MemoryRead(address, size);
        }
    } env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {
        0x94000002, // BL 0x1048
        0x14000000, // B .
        0x39400041, // LDRB W1, [X2]
        0xd65f03c0, // RET X30
    };
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    Dynarmic::A64::Jit jit{config};
    env.jit = &jit;
    jit.SetRegister(2, 0x3000);
    jit.SetPC(0x1040);
    env.ticks_left = 8;
    REQUIRE(!jit.Run()); // Compile the return target for the RSB hit.

    env.halt = true;
    env.reads = 0;
    env.ticks_left = 20;
    jit.SetPC(0x1040);
    REQUIRE(jit.Run() == Dynarmic::HaltReason::UserDefined1);
    REQUIRE(env.reads == 1);
    REQUIRE(jit.GetPC() == 0x1044);
    REQUIRE(env.ticks_left == 17);
}

TEST_CASE("A64 linked backward edge observes a halt requested by a memory callback", "[a64][link-budget]") {
    struct HaltingEnv : A64TestEnv {
        Dynarmic::A64::Jit* jit{};
        bool halt{};
        unsigned reads{};
        u64 MemoryRead(u64 address, size_t size) override {
            if (address == 0x3000) {
                ++reads;
                if (halt) jit->HaltExecution();
            }
            return A64TestEnv::MemoryRead(address, size);
        }
    } env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {
        0x14000002, // B 0x1048 (fast forward edge)
        0xd503201f, // NOP
        0x39400041, // LDRB W1, [X2]
        0x17fffffd, // B 0x1040 (guarded backward edge)
    };
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    Dynarmic::A64::Jit jit{config};
    env.jit = &jit;
    jit.SetRegister(2, 0x3000);
    jit.SetPC(0x1040);
    env.ticks_left = 12;
    REQUIRE(!jit.Run());

    env.halt = true;
    env.reads = 0;
    env.ticks_left = 20;
    jit.SetPC(0x1040);
    REQUIRE(jit.Run() == Dynarmic::HaltReason::UserDefined1);
    REQUIRE(env.reads == 1);
    REQUIRE(jit.GetPC() == 0x1040);
    REQUIRE(env.ticks_left == 17);
}

TEST_CASE("A64 fast forward link does not execute its target after a halt", "[a64][link-budget]") {
    struct HaltingEnv : A64TestEnv {
        Dynarmic::A64::Jit* jit{};
        bool halt{};
        u64 MemoryRead(u64 address, size_t size) override {
            if (halt && address == 0x3000) jit->HaltExecution();
            return A64TestEnv::MemoryRead(address, size);
        }
    } env;
    env.code_mem_start_address = 0x1040;
    env.code_mem = {
        0x39400041, // LDRB W1, [X2]
        0x14000002, // B 0x104c
        0xd503201f, // NOP
        0x91000463, // ADD X3, X3, #1
        0x14000000, // B .
    };
    Dynarmic::A64::UserConfig config{};
    config.callbacks = &env;
    Dynarmic::A64::Jit jit{config};
    env.jit = &jit;
    jit.SetRegister(2, 0x3000);
    jit.SetPC(0x1040);
    env.ticks_left = 8;
    REQUIRE(!jit.Run()); // Warm the forward link and its target.

    env.halt = true;
    env.ticks_left = 20;
    jit.SetRegister(3, 0);
    jit.SetPC(0x1040);
    REQUIRE(jit.Run() == Dynarmic::HaltReason::UserDefined1);
    REQUIRE(jit.GetPC() == 0x104c);
    REQUIRE(jit.GetRegister(3) == 0);
    REQUIRE(env.ticks_left == 18);
}
