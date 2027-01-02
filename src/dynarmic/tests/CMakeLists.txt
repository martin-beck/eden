# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later
add_executable(dynarmic_tests
    fp/FPToFixed.cpp
    fp/FPValue.cpp
    fp/mantissa_util_tests.cpp
    fp/unpacked_tests.cpp
    rand_int.h
    # A32
    A32/test_arm_instructions.cpp
    A32/test_coprocessor.cpp
    A32/test_invalidation.cpp
    A32/test_mem_abort_context.cpp
    A32/test_svc.cpp
    A32/test_thumb_instructions.cpp
    A32/testenv.h
    decoder_tests.cpp
    # A64
    A64/a64.cpp
    A64/fibonacci.cpp
    A64/fp_min_max.cpp
    A64/hot_block_manifest.cpp
    A64/misaligned_page_table.cpp
    A64/test_invalidation.cpp
    A64/real_world.cpp
    A64/testenv.h
)
target_link_libraries(dynarmic_tests PRIVATE merry::oaknut)

if (DYNARMIC_TESTS_USE_UNICORN)
    target_link_libraries(dynarmic_tests PRIVATE Unicorn::Unicorn)
    target_sources(dynarmic_tests PRIVATE
        fuzz_util.cpp
        fuzz_util.h
        # A32
        A32/fuzz_arm.cpp
        A32/fuzz_thumb.cpp
        unicorn_emu/a32_unicorn.cpp
        unicorn_emu/a32_unicorn.h
        # A64
        A64/fuzz_with_unicorn.cpp
        A64/verify_unicorn.cpp
        unicorn_emu/a64_unicorn.cpp
        unicorn_emu/a64_unicorn.h
    )
endif()

if (ARCHITECTURE_riscv64)
    target_link_libraries(dynarmic_tests PRIVATE biscuit::biscuit)
endif()

if (ARCHITECTURE_x86_64)
    target_link_libraries(dynarmic_tests PRIVATE xbyak::xbyak)
    target_sources(dynarmic_tests PRIVATE
        A64/fp_fused_nan.cpp
        A64/backward_fast_link.cpp
        A64/fp_to_fixed_flags.cpp
        A64/hot_tier_benchmark.cpp
        A64/precompiled_block_dispatch.cpp
        x64_cpu_info.cpp
        native/preserve_xmm.cpp
    )

    if (NOT MSVC AND NOT MULTIARCH_BUILD)
        target_sources(dynarmic_tests PRIVATE
            rsqrt_test.cpp
            rsqrt_test_fn.s
        )
    endif()
endif()

option(DYNARMIC_LLVM_HOT_TIER_PROBE "Build the experimental LLVM A64 integer trace test" OFF)
if (DYNARMIC_LLVM_HOT_TIER_RUNTIME)
    target_sources(dynarmic_tests PRIVATE A64/hot_tier_liveness.cpp)
endif()
if (DYNARMIC_LLVM_HOT_TIER_PROBE)
    if (NOT ARCHITECTURE_x86_64)
        message(FATAL_ERROR "The LLVM hot-tier probe currently requires x86-64")
    endif()
    find_path(LLVM_C_INCLUDE_DIR llvm-c/LLJIT.h REQUIRED)
    find_library(LLVM_C_LIBRARY NAMES LLVM-C REQUIRED)
    target_sources(dynarmic_tests PRIVATE A64/llvm_hot_tier_probe.cpp)
    if (NOT DYNARMIC_LLVM_HOT_TIER_RUNTIME)
        target_sources(dynarmic_tests PRIVATE
            ../src/dynarmic/backend/x64/hot_tier_liveness.cpp
            ../src/dynarmic/backend/x64/llvm_hot_tier_runtime.cpp)
    endif()
    target_include_directories(dynarmic_tests PRIVATE ${LLVM_C_INCLUDE_DIR})
    target_link_libraries(dynarmic_tests PRIVATE ${LLVM_C_LIBRARY})
    if (WIN32)
        find_file(LLVM_C_DLL NAMES LLVM-C.dll REQUIRED)
        add_custom_command(TARGET dynarmic_tests POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${LLVM_C_DLL} $<TARGET_FILE_DIR:dynarmic_tests>)
    endif()
endif()

if (DYNARMIC_LLVM_AOT_PILOT_TEST)
    if (NOT DYNARMIC_LLVM_HOT_TIER_PROBE)
        message(FATAL_ERROR "The AOT pilot test requires DYNARMIC_LLVM_HOT_TIER_PROBE")
    endif()
    get_filename_component(LLVM_TOOL_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
    find_program(LLVM_LLD_LINK NAMES lld-link HINTS "${LLVM_TOOL_DIR}" REQUIRED)
    add_executable(dynarmic_aot_pilot_emitter A64/aot_pilot_emitter.cpp)
    target_compile_definitions(dynarmic_aot_pilot_emitter PRIVATE DYNARMIC_LLVM_AOT_PILOT_TEST=1)
    target_include_directories(dynarmic_aot_pilot_emitter PRIVATE . ../src ${LLVM_C_INCLUDE_DIR})
    target_link_libraries(dynarmic_aot_pilot_emitter PRIVATE dynarmic ${LLVM_C_LIBRARY})
    target_compile_options(dynarmic_aot_pilot_emitter PRIVATE ${DYNARMIC_CXX_FLAGS})
    if (MSVC AND CXX_CLANG AND ARCHITECTURE_x86_64)
        target_compile_options(dynarmic_aot_pilot_emitter PRIVATE /volatile:ms)
    endif()

    set(AOT_PILOT_OBJECTS
        "${CMAKE_CURRENT_BINARY_DIR}/aot_pilot_0.obj"
        "${CMAKE_CURRENT_BINARY_DIR}/aot_pilot_1.obj"
        "${CMAKE_CURRENT_BINARY_DIR}/aot_pilot_2.obj")
    set(AOT_PILOT_DLL "${CMAKE_CURRENT_BINARY_DIR}/aot_pilot.dll")
    add_custom_command(OUTPUT "${AOT_PILOT_DLL}" BYPRODUCTS ${AOT_PILOT_OBJECTS}
        COMMAND $<TARGET_FILE:dynarmic_aot_pilot_emitter> "${CMAKE_CURRENT_BINARY_DIR}"
        COMMAND "${LLVM_LLD_LINK}" /dll /noentry /Brepro /machine:x64
                /export:aot_integer_0 /export:aot_integer_1 /export:aot_integer_2
                /export:aot_metadata_0 /export:aot_metadata_1 /export:aot_metadata_2
                "/out:${AOT_PILOT_DLL}" ${AOT_PILOT_OBJECTS}
        DEPENDS dynarmic_aot_pilot_emitter
        VERBATIM)
    add_custom_target(dynarmic_aot_pilot_fixture DEPENDS "${AOT_PILOT_DLL}")
    add_dependencies(dynarmic_tests dynarmic_aot_pilot_fixture)
    target_sources(dynarmic_tests PRIVATE A64/aot_pilot.cpp)
    target_compile_definitions(dynarmic_tests PRIVATE DYNARMIC_LLVM_AOT_PILOT_TEST=1 DYNARMIC_AOT_PILOT_DLL_PATH="${AOT_PILOT_DLL}")

    set(DYNARMIC_AOT_PINNED_MANIFEST "" CACHE FILEPATH "Local pinned Amberlith IR candidates manifest for opt-in AOT fixture")
    if (DYNARMIC_AOT_PINNED_MANIFEST)
        get_filename_component(DYNARMIC_AOT_PINNED_MANIFEST "${DYNARMIC_AOT_PINNED_MANIFEST}" ABSOLUTE)
        if (NOT EXISTS "${DYNARMIC_AOT_PINNED_MANIFEST}")
            message(FATAL_ERROR "Pinned Amberlith manifest does not exist")
        endif()
        set(AOT_PINNED_OBJECT "${CMAKE_CURRENT_BINARY_DIR}/amberlith_rank124.obj")
        set(AOT_PINNED_DLL "${CMAKE_CURRENT_BINARY_DIR}/amberlith_rank124.dll")
        set(AOT_PINNED_HASH "${CMAKE_CURRENT_BINARY_DIR}/amberlith_rank124.sha256")
        add_custom_command(OUTPUT "${AOT_PINNED_DLL}" BYPRODUCTS "${AOT_PINNED_OBJECT}" "${AOT_PINNED_HASH}"
            COMMAND ${CMAKE_COMMAND}
                "-DEMITTER=$<TARGET_FILE:dynarmic_aot_pilot_emitter>"
                "-DLINKER=${LLVM_LLD_LINK}"
                "-DMANIFEST=${DYNARMIC_AOT_PINNED_MANIFEST}"
                "-DOBJECT=${AOT_PINNED_OBJECT}"
                "-DDLL=${AOT_PINNED_DLL}"
                "-DHASH_FILE=${AOT_PINNED_HASH}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/A64/aot_pilot_produce.cmake"
            DEPENDS dynarmic_aot_pilot_emitter "${DYNARMIC_AOT_PINNED_MANIFEST}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/A64/aot_pilot_produce.cmake"
            VERBATIM)
        add_custom_target(dynarmic_aot_pinned_fixture DEPENDS "${AOT_PINNED_DLL}")
        add_dependencies(dynarmic_tests dynarmic_aot_pinned_fixture)
        target_sources(dynarmic_tests PRIVATE A64/aot_pilot_pinned.cpp)
        target_compile_definitions(dynarmic_tests PRIVATE
            DYNARMIC_AOT_PINNED_DLL_PATH="${AOT_PINNED_DLL}"
            DYNARMIC_AOT_PINNED_HASH_PATH="${AOT_PINNED_HASH}")

        add_executable(dynarmic_aot_pinned_benchmark A64/aot_pinned_benchmark.cpp)
        target_compile_definitions(dynarmic_aot_pinned_benchmark PRIVATE
            DYNARMIC_LLVM_AOT_PILOT_TEST=1 DYNARMIC_AOT_PINNED_DLL_PATH="${AOT_PINNED_DLL}")
        target_include_directories(dynarmic_aot_pinned_benchmark PRIVATE . ../src)
        target_link_libraries(dynarmic_aot_pinned_benchmark PRIVATE dynarmic)
        target_compile_options(dynarmic_aot_pinned_benchmark PRIVATE ${DYNARMIC_CXX_FLAGS})
        if (MSVC AND CXX_CLANG AND ARCHITECTURE_x86_64)
            target_compile_options(dynarmic_aot_pinned_benchmark PRIVATE /volatile:ms)
        endif()
        add_dependencies(dynarmic_aot_pinned_benchmark dynarmic_aot_pinned_fixture)
        add_custom_command(TARGET dynarmic_aot_pinned_benchmark POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${LLVM_C_DLL}
                    $<TARGET_FILE_DIR:dynarmic_aot_pinned_benchmark>)
        add_test(NAME dynarmic_aot_pinned_smoke COMMAND dynarmic_aot_pinned_benchmark --smoke)

        add_executable(dynarmic_aot_batch_emitter A64/aot_batch_emitter.cpp)
        target_compile_definitions(dynarmic_aot_batch_emitter PRIVATE DYNARMIC_LLVM_AOT_PILOT_TEST=1)
        target_include_directories(dynarmic_aot_batch_emitter PRIVATE . ../src ${LLVM_C_INCLUDE_DIR})
        target_link_libraries(dynarmic_aot_batch_emitter PRIVATE dynarmic ${LLVM_C_LIBRARY} bcrypt)
        target_compile_options(dynarmic_aot_batch_emitter PRIVATE ${DYNARMIC_CXX_FLAGS})
        add_custom_command(TARGET dynarmic_aot_batch_emitter POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${LLVM_C_DLL}
                    $<TARGET_FILE_DIR:dynarmic_aot_batch_emitter>)
        if (MSVC AND CXX_CLANG AND ARCHITECTURE_x86_64)
            target_compile_options(dynarmic_aot_batch_emitter PRIVATE /volatile:ms)
        endif()
        set(AOT_BATCH_DLL "${CMAKE_CURRENT_BINARY_DIR}/amberlith_batch_v1.dll")
        set(AOT_BATCH_HASH "${CMAKE_CURRENT_BINARY_DIR}/amberlith_batch_v1.sha256")
        set(AOT_BATCH_OBJECTS)
        foreach(rank IN ITEMS 19 56 124 139 141 213 230)
            list(APPEND AOT_BATCH_OBJECTS "${CMAKE_CURRENT_BINARY_DIR}/amberlith_batch_${rank}.obj")
        endforeach()
        add_custom_command(OUTPUT "${AOT_BATCH_DLL}" BYPRODUCTS ${AOT_BATCH_OBJECTS} "${AOT_BATCH_HASH}"
            COMMAND ${CMAKE_COMMAND}
                "-DEMITTER=$<TARGET_FILE:dynarmic_aot_batch_emitter>"
                "-DLINKER=${LLVM_LLD_LINK}"
                "-DMANIFEST=${DYNARMIC_AOT_PINNED_MANIFEST}"
                "-DOUTPUT_DIR=${CMAKE_CURRENT_BINARY_DIR}"
                "-DDLL=${AOT_BATCH_DLL}"
                "-DHASH_FILE=${AOT_BATCH_HASH}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/A64/aot_batch_produce.cmake"
            DEPENDS dynarmic_aot_batch_emitter "${DYNARMIC_AOT_PINNED_MANIFEST}"
                    "${CMAKE_CURRENT_SOURCE_DIR}/A64/aot_batch_produce.cmake"
            VERBATIM)
        add_custom_target(dynarmic_aot_batch_fixture DEPENDS "${AOT_BATCH_DLL}")
        add_dependencies(dynarmic_tests dynarmic_aot_batch_fixture)
        target_sources(dynarmic_tests PRIVATE A64/aot_batch.cpp)
        target_compile_definitions(dynarmic_tests PRIVATE
            DYNARMIC_AOT_BATCH_DLL_PATH="${AOT_BATCH_DLL}"
            DYNARMIC_AOT_BATCH_HASH_PATH="${AOT_BATCH_HASH}")
    endif()
endif()

include(CreateDirectoryGroups)

#
# dynarmic_print_info
#
add_executable(dynarmic_print_info
    print_info.cpp
)
create_target_directory_groups(dynarmic_print_info)
target_link_libraries(dynarmic_print_info PRIVATE dynarmic)
if (BOOST_NO_HEADERS)
    target_link_libraries(dynarmic_print_info PRIVATE Boost::variant Boost::icl Boost::pool)
else()
    target_link_libraries(dynarmic_print_info PRIVATE Boost::headers)
endif()
target_include_directories(dynarmic_print_info PRIVATE . ../src)
target_compile_options(dynarmic_print_info PRIVATE ${DYNARMIC_CXX_FLAGS})

#
# dynarmic_test_generator
#
add_executable(dynarmic_test_generator
    fuzz_util.cpp
    fuzz_util.h
    test_generator.cpp
)

create_target_directory_groups(dynarmic_test_generator)

target_link_libraries(dynarmic_test_generator PRIVATE dynarmic)
if (BOOST_NO_HEADERS)
    target_link_libraries(dynarmic_test_generator PRIVATE Boost::variant Boost::icl Boost::pool)
else()
    target_link_libraries(dynarmic_test_generator PRIVATE Boost::headers)
endif()
target_include_directories(dynarmic_test_generator PRIVATE . ../src)
target_compile_options(dynarmic_test_generator PRIVATE ${DYNARMIC_CXX_FLAGS})

#
# dynarmic_test_reader
#
add_executable(dynarmic_test_reader
    test_reader.cpp
)
create_target_directory_groups(dynarmic_test_reader)
target_link_libraries(dynarmic_test_reader PRIVATE dynarmic)
if (BOOST_NO_HEADERS)
    target_link_libraries(dynarmic_test_reader PRIVATE Boost::variant Boost::icl Boost::pool)
else()
    target_link_libraries(dynarmic_test_reader PRIVATE Boost::headers)
endif()
target_include_directories(dynarmic_test_reader PRIVATE . ../src)
target_compile_options(dynarmic_test_reader PRIVATE ${DYNARMIC_CXX_FLAGS})

#
create_target_directory_groups(dynarmic_tests)

target_link_libraries(dynarmic_tests PRIVATE dynarmic Catch2::Catch2WithMain)
if (BOOST_NO_HEADERS)
    target_link_libraries(dynarmic_tests PRIVATE Boost::variant Boost::icl Boost::pool)
else()
    target_link_libraries(dynarmic_tests PRIVATE Boost::headers)
endif()
target_include_directories(dynarmic_tests PRIVATE . ../src)
target_compile_options(dynarmic_tests PRIVATE ${DYNARMIC_CXX_FLAGS})
if (MSVC AND CXX_CLANG AND ARCHITECTURE_x86_64)
    # Match the volatile mode of Eden's shared C++ module precompiled files.
    foreach(test_target IN ITEMS dynarmic_print_info dynarmic_test_generator
                                 dynarmic_test_reader dynarmic_tests)
        target_compile_options(${test_target} PRIVATE /volatile:ms)
    endforeach()
endif()

add_test(NAME dynarmic_tests COMMAND dynarmic_tests --durations yes)
if (DYNARMIC_HOST_FEATURE_OVERRIDE AND "x86_64" IN_LIST ARCHITECTURE)
    # Every host feature hidden, as on an SSE2-only host, so the x64 fallbacks run.
    add_test(NAME dynarmic_tests_sse2 COMMAND dynarmic_tests "~[unicorn]" --durations yes)
    set_tests_properties(dynarmic_tests_sse2 PROPERTIES ENVIRONMENT DYNARMIC_HOST_FEATURES=0)
endif()
