cmake_minimum_required(VERSION 3.25)

if (NOT EXISTS "${NEMO_STAGE_BUILD_DIR}/CMakeCache.txt")
    message(FATAL_ERROR "Stage requires a configured build directory")
endif ()
file(REAL_PATH "${NEMO_STAGE_BUILD_DIR}" build)
file(LOCK "${build}/.nemo-stage.lock" GUARD PROCESS TIMEOUT 60)
set(stage "${build}/stage")
if (IS_SYMLINK "${stage}" OR (EXISTS "${stage}" AND NOT IS_DIRECTORY "${stage}"))
    message(FATAL_ERROR "Stage destination must be a directory, not a file or symlink: ${stage}")
endif ()

# Only the build-local stage is owned by this target. A normal cmake --install
# retains the caller's install prefix and additive installation semantics.
string(RANDOM LENGTH 16 ALPHABET 0123456789abcdef id)
set(snapshot "${build}/.nemo-stage-${id}")
set(backup "${build}/.nemo-stage-previous-${id}")
file(MAKE_DIRECTORY "${snapshot}")
# runtime/ is what an application redistributes. sdk/ adds headers, import and
# static libraries, CMake packages and tools to the same runtime tree, so the
# exported shared-library locations resolve inside the SDK prefix.
foreach (tree_component IN ITEMS
        runtime:Runtime sdk:Runtime sdk:Development sdk:Unspecified)
    string(REPLACE ":" ";" tree_component "${tree_component}")
    list(GET tree_component 0 tree)
    list(GET tree_component 1 component)
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env --unset=DESTDIR
            "${CMAKE_COMMAND}" --install "${build}" --config "${NEMO_STAGE_CONFIG}"
            --prefix "${snapshot}/${tree}" --component "${component}"
            RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if (NOT result EQUAL 0)
        file(REMOVE_RECURSE "${snapshot}")
        message(FATAL_ERROR "Stage installation failed; previous stage preserved:\n${output}${error}")
    endif ()
endforeach ()
if (NEMO_STAGE_SYMBOLS)
    # symbols/ mirrors runtime/: PDBs on Windows, dSYM bundles or .debug files
    # split from the runtime binaries elsewhere. sdk/ then receives the same
    # stripped runtime files, so both trees ship identical binaries.
    execute_process(COMMAND "${CMAKE_COMMAND}" -E env --unset=DESTDIR
            "${CMAKE_COMMAND}" --install "${build}" --config "${NEMO_STAGE_CONFIG}"
            --prefix "${snapshot}/symbols" --component Symbols
            RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if (result EQUAL 0)
        execute_process(COMMAND "${CMAKE_COMMAND}" "-DRUNTIME_ROOT=${snapshot}/runtime"
                "-DSYMBOLS_ROOT=${snapshot}/symbols"
                -P "${CMAKE_CURRENT_LIST_DIR}/NeMo2SplitDebugSymbols.cmake"
                RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    endif ()
    if (result EQUAL 0)
        file(COPY "${snapshot}/runtime/" DESTINATION "${snapshot}/sdk")
    endif ()
    if (NOT result EQUAL 0)
        file(REMOVE_RECURSE "${snapshot}")
        message(FATAL_ERROR "Symbol separation failed; previous stage preserved:\n${output}${error}")
    endif ()
endif ()
if (EXISTS "${stage}")
    file(RENAME "${stage}" "${backup}" RESULT result)
    if (NOT result STREQUAL "0")
        file(REMOVE_RECURSE "${snapshot}")
        message(FATAL_ERROR "Cannot move previous stage: ${result}")
    endif ()
endif ()
file(RENAME "${snapshot}" "${stage}" RESULT result)
if (NOT result STREQUAL "0")
    if (EXISTS "${backup}")
        file(RENAME "${backup}" "${stage}")
    endif ()
    file(REMOVE_RECURSE "${snapshot}")
    message(FATAL_ERROR "Cannot publish stage: ${result}")
endif ()
file(REMOVE_RECURSE "${backup}")
message(STATUS "Staged NeMo2 to ${stage}")
