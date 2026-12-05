# Writes Bin/NeMo2-manifest.json describing the configured engine: version,
# component revisions, platform, linkage and selected runtime modules. Bug
# reports and application "about" screens can quote it verbatim.
#
# Revisions are read when CMake configures; reconfigure after committing to
# refresh them.
include_guard(GLOBAL)

set(_nemo_root "${CMAKE_CURRENT_LIST_DIR}/..")
get_filename_component(_nemo_root "${_nemo_root}" ABSOLUTE)

find_package(Git QUIET)

function(nemo_component_revision directory out_revision out_dirty)
    set(${out_revision} "" PARENT_SCOPE)
    set(${out_dirty} false PARENT_SCOPE)
    if (NOT GIT_FOUND OR NOT EXISTS "${directory}/.git")
        return()
    endif ()
    execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${directory}" rev-parse HEAD
            RESULT_VARIABLE result OUTPUT_VARIABLE revision ERROR_QUIET
            OUTPUT_STRIP_TRAILING_WHITESPACE)
    if (NOT result EQUAL 0)
        return()
    endif ()
    execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${directory}" status --porcelain
            --untracked-files=no --ignore-submodules=all
            RESULT_VARIABLE result OUTPUT_VARIABLE changes ERROR_QUIET)
    set(${out_revision} "${revision}" PARENT_SCOPE)
    if (result EQUAL 0 AND NOT changes STREQUAL "")
        set(${out_dirty} true PARENT_SCOPE)
    endif ()
endfunction()

function(nemo_json_array out_var)
    set(json "[]")
    set(index 0)
    foreach (value IN LISTS ARGN)
        string(JSON json SET "${json}" ${index} "\"${value}\"")
        math(EXPR index "${index} + 1")
    endforeach ()
    set(${out_var} "${json}" PARENT_SCOPE)
endfunction()

function(nemo_write_manifest)
    set(arch "${NEMO_TARGET_ARCH}")
    if (NOT arch AND CMAKE_OSX_ARCHITECTURES)
        string(REPLACE ";" "+" arch "${CMAKE_OSX_ARCHITECTURES}")
    endif ()
    if (NOT arch AND CMAKE_GENERATOR_PLATFORM)
        set(arch "${CMAKE_GENERATOR_PLATFORM}")
    endif ()
    if (NOT arch)
        set(arch "${CMAKE_SYSTEM_PROCESSOR}")
    endif ()
    string(TOLOWER "${arch}" arch)

    set(linkage shared)
    get_target_property(ck2_type CK2 TYPE)
    get_target_property(ck2_alias CK2 ALIASED_TARGET)
    if (ck2_alias)
        get_target_property(ck2_type ${ck2_alias} TYPE)
    endif ()
    if (ck2_type STREQUAL "STATIC_LIBRARY")
        set(linkage static)
    endif ()

    set(json "{}")
    string(JSON json SET "${json}" name "\"NeMo2\"")
    string(JSON json SET "${json}" version "\"${NeMo2_VERSION}\"")
    string(JSON json SET "${json}" configuration "\"$<CONFIG>\"")
    string(JSON json SET "${json}" system "\"${CMAKE_SYSTEM_NAME}\"")
    string(JSON json SET "${json}" architecture "\"${arch}\"")
    string(JSON json SET "${json}" linkage "\"${linkage}\"")

    set(components "{}")
    set(directories "NeMo2=.")
    file(STRINGS "${_nemo_root}/.gitmodules" paths REGEX "^[\t ]*path[\t ]*=")
    foreach (line IN LISTS paths)
        string(REGEX REPLACE "^[\t ]*path[\t ]*=[\t ]*" "" path "${line}")
        get_filename_component(name "${path}" NAME)
        list(APPEND directories "${name}=${path}")
    endforeach ()
    foreach (entry IN LISTS directories)
        string(REPLACE "=" ";" entry "${entry}")
        list(GET entry 0 name)
        list(GET entry 1 path)
        nemo_component_revision("${_nemo_root}/${path}" revision dirty)
        if (revision STREQUAL "")
            continue()
        endif ()
        string(JSON components SET "${components}" "${name}"
                "{\"revision\":\"${revision}\",\"modified\":${dirty}}")
    endforeach ()
    string(JSON json SET "${json}" components "${components}")

    set(modules "{}")
    foreach (group IN ITEMS CORE RENDER_ENGINE MANAGER PLUGIN BUILDING_BLOCK)
        string(TOLOWER "${group}" key)
        nemo_json_array(values ${NEMO_${group}_RUNTIME_TARGETS})
        string(JSON modules SET "${modules}" "${key}" "${values}")
    endforeach ()
    string(JSON json SET "${json}" modules "${modules}")

    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/NeMo2-manifest-$<CONFIG>.json"
            CONTENT "${json}\n")
    if (CK2_INSTALL)
        install(FILES "${CMAKE_CURRENT_BINARY_DIR}/NeMo2-manifest-$<CONFIG>.json"
                DESTINATION Bin RENAME NeMo2-manifest.json COMPONENT Runtime)
    endif ()
endfunction()

nemo_write_manifest()
