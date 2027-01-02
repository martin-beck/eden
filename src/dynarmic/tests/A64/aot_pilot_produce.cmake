# SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

foreach(name EMITTER LINKER MANIFEST OBJECT DLL HASH_FILE)
    if(NOT DEFINED ${name} OR "${${name}}" STREQUAL "")
        message(FATAL_ERROR "Missing ${name}")
    endif()
endforeach()

execute_process(COMMAND "${EMITTER}" --amberlith-rank124 "${MANIFEST}" "${OBJECT}"
    RESULT_VARIABLE emitted OUTPUT_VARIABLE emitter_output ERROR_VARIABLE emitter_error)
if(NOT emitted EQUAL 0)
    message(FATAL_ERROR "Pinned AOT emission failed: ${emitter_output}${emitter_error}")
endif()

execute_process(COMMAND "${LINKER}" /dll /noentry /Brepro /machine:x64
    /export:aot_amberlith_124 /export:aot_metadata_amberlith_124
    "/out:${DLL}" "${OBJECT}"
    RESULT_VARIABLE linked OUTPUT_VARIABLE linker_output ERROR_VARIABLE linker_error)
if(NOT linked EQUAL 0)
    message(FATAL_ERROR "Pinned AOT link failed: ${linker_output}${linker_error}")
endif()

file(SHA256 "${DLL}" digest)
file(WRITE "${HASH_FILE}" "${digest}  amberlith_rank124.dll\n")
message(STATUS "Pinned Amberlith rank-124 artifact SHA-256: ${digest}")
