# SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

foreach(name EMITTER LINKER MANIFEST OUTPUT_DIR DLL HASH_FILE)
    if(NOT DEFINED ${name} OR "${${name}}" STREQUAL "")
        message(FATAL_ERROR "Missing ${name}")
    endif()
endforeach()

execute_process(COMMAND "${EMITTER}" "${MANIFEST}" "${OUTPUT_DIR}"
    RESULT_VARIABLE emitted OUTPUT_VARIABLE emitter_output ERROR_VARIABLE emitter_error)
if(NOT emitted EQUAL 0)
    message(FATAL_ERROR "Batch AOT emission failed: ${emitter_output}${emitter_error}")
endif()

set(objects)
set(exports)
foreach(rank IN ITEMS 19 56 124 139 141 213 230)
    list(APPEND objects "${OUTPUT_DIR}/amberlith_batch_${rank}.obj")
    list(APPEND exports "/export:aot_batch_${rank}" "/export:aot_batch_meta_${rank}")
endforeach()
execute_process(COMMAND "${LINKER}" /dll /noentry /Brepro /machine:x64
    ${exports} "/out:${DLL}" ${objects}
    RESULT_VARIABLE linked OUTPUT_VARIABLE linker_output ERROR_VARIABLE linker_error)
if(NOT linked EQUAL 0)
    message(FATAL_ERROR "Batch AOT link failed: ${linker_output}${linker_error}")
endif()
file(SHA256 "${DLL}" digest)
get_filename_component(dll_name "${DLL}" NAME)
file(WRITE "${HASH_FILE}" "${digest}  ${dll_name}\n")
message(STATUS "Batch Amberlith artifact SHA-256: ${digest}")
