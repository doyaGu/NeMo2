# Separate debug symbols for release builds.
#
# With NEMO_SEPARATE_DEBUG_SYMBOLS=ON, Release objects carry debug information.
# The redistributed runtime stays stripped; symbols go to a parallel tree that
# release workflows publish for crash analysis:
#
#   Windows  <symbols>/<runtime path>.pdb   (installed with the Symbols component)
#   macOS    <symbols>/<runtime path>.dSYM  (NeMo2SplitDebugSymbols.cmake)
#   Linux    <symbols>/<runtime path>.debug (NeMo2SplitDebugSymbols.cmake, with
#            a .gnu_debuglink in the stripped binary)
include_guard(GLOBAL)

option(NEMO_SEPARATE_DEBUG_SYMBOLS
        "Build Release with debug information and publish it apart from the runtime" OFF)

# nemo_enable_release_debug_info() - call before adding the targets.
macro(nemo_enable_release_debug_info)
    if (NEMO_SEPARATE_DEBUG_SYMBOLS)
        if (MSVC)
            set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT
                    "$<$<CONFIG:Debug,RelWithDebInfo,Release>:ProgramDatabase>")
            add_link_options("$<$<CONFIG:Release>:/DEBUG;/OPT:REF;/OPT:ICF>")
        else ()
            add_compile_options("$<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:C,CXX,OBJC,OBJCXX>>:-g>")
        endif ()
    endif ()
endmacro()

# nemo_install_debug_symbols() - call after the runtime registry is resolved.
function(nemo_install_debug_symbols)
    if (NOT NEMO_SEPARATE_DEBUG_SYMBOLS OR NOT MSVC)
        return()
    endif ()
    foreach (group_destination IN ITEMS CORE:Bin RENDER_ENGINE:RenderEngines
            MANAGER:Managers PLUGIN:Plugins BUILDING_BLOCK:BuildingBlocks)
        string(REPLACE ":" ";" group_destination "${group_destination}")
        list(GET group_destination 0 group)
        list(GET group_destination 1 destination)
        foreach (module IN LISTS NEMO_${group}_RUNTIME_TARGETS)
            if (NOT TARGET ${module})
                continue()
            endif ()
            get_target_property(aliased ${module} ALIASED_TARGET)
            if (aliased)
                continue()
            endif ()
            get_target_property(type ${module} TYPE)
            if (type STREQUAL "SHARED_LIBRARY" OR type STREQUAL "MODULE_LIBRARY")
                install(FILES "$<TARGET_PDB_FILE:${module}>" DESTINATION "${destination}"
                        COMPONENT Symbols OPTIONAL)
            endif ()
        endforeach ()
    endforeach ()
endfunction()
