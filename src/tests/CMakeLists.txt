# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# SPDX-FileCopyrightText: 2018 yuzu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

add_executable(tests
    common/bit_field.cpp
    common/cityhash.cpp
    common/container_hash.cpp
    common/fibers.cpp
    common/host_memory.cpp
    common/param_package.cpp
    common/performance_profile.cpp
    common/range_map.cpp
    common/ring_buffer.cpp
    common/scratch_buffer.cpp
    common/undefined_fix.cpp
    common/unique_function.cpp
    core/amberlith_cpu_timer.cpp
    core/arm_hot_tier_page_table.cpp
    core/amiibo_crypto.cpp
    core/arm_simd_round_narrow.cpp
    core/arm_simd_round_int.cpp
    core/arm_simd_rsqrt_estimate.cpp
    core/arm_simd_saturating_doubling_multiply.cpp
    core/arm_simd_saturating_rounding_shift.cpp
    core/core_timing.cpp
    core/file_sys/nca_metadata.cpp
    core/file_sys/program_metadata.cpp
    core/loader/extracted_nsp.cpp
    core/internal_network/network.cpp
    video_core/memory_tracker.cpp
    video_core/sw_blitter.cpp
    input_common/calibration_configuration_job.cpp
    shader_recompiler/maxwell_control_flow.cpp
    video_core/draw_manager.cpp
)

create_target_directory_groups(tests)

target_link_libraries(tests PRIVATE common core dynarmic::dynarmic input_common shader_recompiler video_core)
target_link_libraries(tests PRIVATE ${PLATFORM_LIBRARIES} Catch2::Catch2WithMain
    Threads::Threads OpenSSL::SSL OpenSSL::Crypto)

add_test(NAME tests COMMAND tests)

if (DYNARMIC_LLVM_AOT_NRO_EXPERIMENT)
    add_executable(nro_aot_gate_tests core/loader/nro_hot_tier.cpp)
    target_include_directories(nro_aot_gate_tests PRIVATE ${CMAKE_SOURCE_DIR}/src)
    target_link_libraries(nro_aot_gate_tests PRIVATE dynarmic::dynarmic Catch2::Catch2WithMain OpenSSL::Crypto)
    add_test(NAME nro_aot_gate_tests COMMAND nro_aot_gate_tests)
endif()

# needed for vma
if (NOT MSVC)
    target_compile_options(tests PRIVATE
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-conversion>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-unused-variable>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-unused-parameter>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-missing-field-initializers>)
endif()
