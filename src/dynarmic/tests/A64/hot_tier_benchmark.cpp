// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/benchmark/catch_benchmark.hpp>
#include <catch2/catch_test_macros.hpp>

#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/tests/A64/testenv.h"

using namespace Dynarmic;

TEST_CASE("A64: linked arithmetic loop benchmark", "[a64][.benchmark]") {
    A64TestEnv linked_env;
    linked_env.code_mem = {0x91000400, 0xb5ffffe1}; // add x0, x0, #1; cbnz x1, back to add
    A64::UserConfig linked_config{};
    linked_config.callbacks = &linked_env;
    A64::Jit linked{linked_config};

    A64TestEnv unlinked_env;
    unlinked_env.code_mem = linked_env.code_mem;
    A64::UserConfig unlinked_config{};
    unlinked_config.callbacks = &unlinked_env;
    unlinked_config.optimizations &= ~OptimizationFlag::BlockLinking;
    A64::Jit unlinked{unlinked_config};

    auto run = [](A64::Jit& jit, A64TestEnv& env, std::uint64_t ticks) {
        jit.SetPC(0);
        jit.SetRegister(0, 0);
        jit.SetRegister(1, 1);
        env.ticks_left = ticks;
        jit.Run();
        return jit.GetRegister(0);
    };

    REQUIRE(run(linked, linked_env, 20) == 10);
    REQUIRE(run(unlinked, unlinked_env, 20) == 10);

    BENCHMARK("linked x64") {
        return run(linked, linked_env, 2'000'000);
    };
    BENCHMARK("unlinked x64") {
        return run(unlinked, unlinked_env, 2'000'000);
    };
}
