# Installs the umbrella NeMo2 CMake package next to the per-module packages.
include_guard(GLOBAL)
include(CMakePackageConfigHelpers)

if (CK2_INSTALL)
    set(NEMO2_PACKAGE_LINKAGE shared)
    get_target_property(_nemo_ck2_alias CK2 ALIASED_TARGET)
    if (_nemo_ck2_alias)
        get_target_property(_nemo_ck2_type ${_nemo_ck2_alias} TYPE)
    else ()
        get_target_property(_nemo_ck2_type CK2 TYPE)
    endif ()
    if (_nemo_ck2_type STREQUAL "STATIC_LIBRARY")
        set(NEMO2_PACKAGE_LINKAGE static)
    endif ()

    set(_nemo_package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/NeMo2")
    configure_package_config_file(
            "${CMAKE_CURRENT_LIST_DIR}/NeMo2Config.cmake.in"
            "${CMAKE_CURRENT_BINARY_DIR}/package/NeMo2Config.cmake"
            INSTALL_DESTINATION "${_nemo_package_dir}")
    write_basic_package_version_file(
            "${CMAKE_CURRENT_BINARY_DIR}/package/NeMo2ConfigVersion.cmake"
            VERSION "${NeMo2_VERSION}"
            COMPATIBILITY SameMinorVersion)
    install(FILES
            "${CMAKE_CURRENT_BINARY_DIR}/package/NeMo2Config.cmake"
            "${CMAKE_CURRENT_BINARY_DIR}/package/NeMo2ConfigVersion.cmake"
            DESTINATION "${_nemo_package_dir}"
            COMPONENT Development)
endif ()
