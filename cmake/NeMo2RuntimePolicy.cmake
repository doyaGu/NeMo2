# File naming for loadable engine modules assembled by the aggregator.
#
# CK2 discovers render engines, managers, readers and building blocks by
# scanning their directories, so each module ships as exactly one file with the
# same base name on every platform: CK2_3D.dll, CK2_3D.dylib and CK2_3D.so.
# The linked core libraries (VxMath, CK2) follow the platform convention, like
# SDL3: one file named by its major version, libCK2.0.dylib or libCK2.so.0. The
# unversioned libCK2.dylib and libCK2.so name links belong to the SDK.
include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/NeMo2Modules.cmake")

function(nemo_apply_loadable_module_naming)
    foreach (module IN LISTS _nemo_render_modules _nemo_manager_modules
            _nemo_plugin_modules _nemo_bb_modules)
        if (NOT TARGET ${module})
            continue()
        endif ()
        get_target_property(aliased ${module} ALIASED_TARGET)
        if (aliased)
            continue()
        endif ()
        get_target_property(type ${module} TYPE)
        if (NOT type MATCHES "^(SHARED|MODULE)_LIBRARY$")
            continue()
        endif ()
        if (ANDROID)
            # APK native libraries must have the form lib<name>.so.
            set_target_properties(${module} PROPERTIES PREFIX "lib")
        else ()
            set_target_properties(${module} PROPERTIES PREFIX "")
        endif ()
        # Without VERSION/SOVERSION no versioned files or symlinks are produced.
        set_property(TARGET ${module} PROPERTY VERSION)
        set_property(TARGET ${module} PROPERTY SOVERSION)
    endforeach ()
endfunction()

function(nemo_apply_core_library_naming)
    foreach (library IN ITEMS VxMath CK2)
        if (NOT TARGET ${library})
            continue()
        endif ()
        get_target_property(aliased ${library} ALIASED_TARGET)
        get_target_property(type ${library} TYPE)
        if (aliased OR NOT type STREQUAL "SHARED_LIBRARY")
            continue()
        endif ()
        if (ANDROID)
            set_property(TARGET ${library} PROPERTY VERSION)
            set_property(TARGET ${library} PROPERTY SOVERSION)
            continue()
        endif ()
        # VERSION equal to SOVERSION builds the file under its SONAME, so no
        # second, fully versioned copy or symlink is produced.
        get_target_property(soversion ${library} SOVERSION)
        # SOVERSION is 0 for the 0.x releases, which if() would read as false.
        if (NOT soversion MATCHES "NOTFOUND$" AND NOT soversion STREQUAL "")
            set_target_properties(${library} PROPERTIES VERSION ${soversion})
        endif ()
    endforeach ()
endfunction()

nemo_apply_loadable_module_naming()
nemo_apply_core_library_naming()
