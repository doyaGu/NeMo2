# Moves debug information out of an installed runtime tree.
#
#   cmake -DRUNTIME_ROOT=<runtime> -DSYMBOLS_ROOT=<symbols> -P NeMo2SplitDebugSymbols.cmake
#
# Every Mach-O or ELF file below RUNTIME_ROOT (symlinks excluded) is split:
# macOS writes <symbols>/<relative path>.dSYM and strips debug sections, then
# re-signs ad hoc because stripping invalidates the signature; Linux writes
# <symbols>/<relative path>.debug and adds a .gnu_debuglink to the stripped
# file. Windows symbols are PDB files installed by the Symbols component.
cmake_minimum_required(VERSION 3.25)

if (NOT RUNTIME_ROOT OR NOT IS_DIRECTORY "${RUNTIME_ROOT}")
    message(FATAL_ERROR "RUNTIME_ROOT must name an installed runtime directory")
endif ()
if (NOT SYMBOLS_ROOT)
    message(FATAL_ERROR "SYMBOLS_ROOT is required")
endif ()
get_filename_component(RUNTIME_ROOT "${RUNTIME_ROOT}" ABSOLUTE)
get_filename_component(SYMBOLS_ROOT "${SYMBOLS_ROOT}" ABSOLUTE)

if (CMAKE_HOST_APPLE)
    find_program(_dsymutil dsymutil REQUIRED)
    find_program(_strip strip REQUIRED)
    find_program(_codesign codesign REQUIRED)
elseif (CMAKE_HOST_UNIX)
    find_program(_objcopy NAMES objcopy llvm-objcopy REQUIRED)
else ()
    message(STATUS "[Symbols] Windows symbols are installed with the Symbols component")
    return()
endif ()

file(GLOB_RECURSE _candidates LIST_DIRECTORIES FALSE "${RUNTIME_ROOT}/*")
set(_count 0)
foreach (_file IN LISTS _candidates)
    if (IS_SYMLINK "${_file}")
        continue()
    endif ()
    file(READ "${_file}" _magic LIMIT 4 HEX)
    file(RELATIVE_PATH _relative "${RUNTIME_ROOT}" "${_file}")
    get_filename_component(_relative_dir "${_relative}" DIRECTORY)
    file(MAKE_DIRECTORY "${SYMBOLS_ROOT}/${_relative_dir}")

    if (CMAKE_HOST_APPLE AND _magic MATCHES "^(cffaedfe|cefaedfe|cafebabe|feedfacf|feedface)$")
        execute_process(COMMAND "${_dsymutil}" "${_file}" -o "${SYMBOLS_ROOT}/${_relative}.dSYM"
                COMMAND_ERROR_IS_FATAL ANY OUTPUT_QUIET)
        execute_process(COMMAND "${_strip}" -S "${_file}" COMMAND_ERROR_IS_FATAL ANY)
        execute_process(COMMAND "${_codesign}" --force --sign - "${_file}"
                COMMAND_ERROR_IS_FATAL ANY OUTPUT_QUIET ERROR_QUIET)
    elseif (NOT CMAKE_HOST_APPLE AND _magic STREQUAL "7f454c46")
        set(_debug "${SYMBOLS_ROOT}/${_relative}.debug")
        execute_process(COMMAND "${_objcopy}" --only-keep-debug "${_file}" "${_debug}"
                COMMAND_ERROR_IS_FATAL ANY)
        execute_process(COMMAND "${_objcopy}" --strip-debug "--add-gnu-debuglink=${_debug}" "${_file}"
                COMMAND_ERROR_IS_FATAL ANY)
    else ()
        continue()
    endif ()
    math(EXPR _count "${_count} + 1")
endforeach ()
message(STATUS "[Symbols] Split debug information from ${_count} binaries into ${SYMBOLS_ROOT}")
