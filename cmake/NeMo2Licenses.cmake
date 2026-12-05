# Installs the license texts of NeMo2 and the third-party code compiled into
# the configured runtime, plus a generated Licenses/THIRD_PARTY_NOTICES.txt.
# Everything goes to the Runtime component so redistributed applications carry
# the notices with the binaries.
include_guard(GLOBAL)

set(_nemo_root "${CMAKE_CURRENT_LIST_DIR}/..")
get_filename_component(_nemo_root "${_nemo_root}" ABSOLUTE)

set(_nemo_license_names "")

# nemo_add_license(<name> <spdx> <homepage> <file>...)
function(nemo_add_license name spdx homepage)
    set(files "")
    foreach (file IN LISTS ARGN)
        if (NOT EXISTS "${file}")
            message(FATAL_ERROR "License file for ${name} not found: ${file}")
        endif ()
        list(APPEND files "${file}")
    endforeach ()
    set(_nemo_license_${name}_spdx "${spdx}" PARENT_SCOPE)
    set(_nemo_license_${name}_homepage "${homepage}" PARENT_SCOPE)
    set(_nemo_license_${name}_files "${files}" PARENT_SCOPE)
    set(names ${_nemo_license_names} ${name})
    set(_nemo_license_names "${names}" PARENT_SCOPE)
endfunction()

function(nemo_find_sdl3_license out_var)
    set(candidates "")
    if (SDL3_DIR)
        # Package layouts: <prefix>/lib/cmake/SDL3, <prefix>/cmake (Windows VC).
        foreach (up IN ITEMS ../../.. ..)
            list(APPEND candidates "${SDL3_DIR}/${up}/share/licenses/SDL3/LICENSE.txt"
                    "${SDL3_DIR}/${up}/LICENSE.txt")
        endforeach ()
    endif ()
    foreach (candidate IN LISTS candidates)
        if (EXISTS "${candidate}")
            get_filename_component(candidate "${candidate}" ABSOLUTE)
            set(${out_var} "${candidate}" PARENT_SCOPE)
            return()
        endif ()
    endforeach ()
    # SDL3 is zlib-licensed; ship the bundled copy when the package omits it.
    set(${out_var} "${_nemo_root}/LICENSES/SDL3-LICENSE.txt" PARENT_SCOPE)
endfunction()

nemo_add_license(NeMo2 Apache-2.0 "https://github.com/doyaGu/NeMo2"
        "${_nemo_root}/LICENSE")
if (TARGET SDL3::SDL3)
    nemo_find_sdl3_license(_nemo_sdl3_license)
    nemo_add_license(SDL3 Zlib "https://libsdl.org" "${_nemo_sdl3_license}")
endif ()
if (TARGET stb)
    nemo_add_license(stb "MIT OR Unlicense" "https://github.com/nothings/stb"
            "${_nemo_root}/Source/VxMath/deps/stb/LICENSE")
endif ()
if (VXMATH_SIMDE_ENABLED)
    nemo_add_license(SIMDe MIT "https://github.com/simd-everywhere/simde"
            "${_nemo_root}/Source/VxMath/deps/simde/COPYING")
endif ()
if (TARGET miniz)
    nemo_add_license(miniz MIT "https://github.com/richgel999/miniz"
            "${_nemo_root}/Source/CK2/deps/miniz/LICENSE")
endif ()
# Components declare the notices of code they own privately:
#   set_property(GLOBAL APPEND PROPERTY NEMO_COMPONENT_LICENSES <name>)
#   set_property(GLOBAL PROPERTY NEMO_COMPONENT_LICENSE_<name>_SPDX <expression>)
#   set_property(GLOBAL PROPERTY NEMO_COMPONENT_LICENSE_<name>_HOMEPAGE <url>)
#   set_property(GLOBAL PROPERTY NEMO_COMPONENT_LICENSE_<name>_FILES <file>...)
get_property(_nemo_component_licenses GLOBAL PROPERTY NEMO_COMPONENT_LICENSES)
list(REMOVE_DUPLICATES _nemo_component_licenses)
foreach (_name IN LISTS _nemo_component_licenses)
    get_property(_spdx GLOBAL PROPERTY NEMO_COMPONENT_LICENSE_${_name}_SPDX)
    get_property(_homepage GLOBAL PROPERTY NEMO_COMPONENT_LICENSE_${_name}_HOMEPAGE)
    get_property(_files GLOBAL PROPERTY NEMO_COMPONENT_LICENSE_${_name}_FILES)
    nemo_add_license("${_name}" "${_spdx}" "${_homepage}" ${_files})
endforeach ()
if (TARGET 3DTrans OR TARGET 3DTransStatic)
    nemo_add_license(Qhull Qhull "http://www.qhull.org"
            "${_nemo_root}/Source/BuildingBlocks/3DTrans/qhull/COPYING.txt")
endif ()

set(_nemo_notices
        "Third-party notices\n"
        "===================\n\n"
        "This runtime contains NeMo2 and the components listed below. Each\n"
        "component's license text is in the directory named after it.\n")
foreach (_name IN LISTS _nemo_license_names)
    string(APPEND _nemo_notices "\n${_name}\n  License: ${_nemo_license_${_name}_spdx}\n"
            "  Source: ${_nemo_license_${_name}_homepage}\n")
    foreach (_file IN LISTS _nemo_license_${_name}_files)
        get_filename_component(_file_name "${_file}" NAME)
        string(APPEND _nemo_notices "  Text: Licenses/${_name}/${_file_name}\n")
    endforeach ()
endforeach ()
if (VXMATH_INSTALL)
    string(APPEND _nemo_notices "\nNoto Sans fonts\n  License: OFL-1.1\n"
            "  Source: https://github.com/notofonts\n"
            "  Text: Fonts/OFL.txt, Fonts/OFL-NotoSans.txt\n")
endif ()

if (CK2_INSTALL)
    foreach (_name IN LISTS _nemo_license_names)
        install(FILES ${_nemo_license_${_name}_files}
                DESTINATION "Licenses/${_name}" COMPONENT Runtime)
    endforeach ()
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/THIRD_PARTY_NOTICES.txt" ${_nemo_notices})
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/THIRD_PARTY_NOTICES.txt"
            DESTINATION Licenses COMPONENT Runtime)
endif ()
